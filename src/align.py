"""Forced-alignment pipeline and optional Groq Whisper benchmark."""

from __future__ import annotations

import re
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import torch
import torchaudio
from sqlalchemy.orm import Session

from src.config import settings
from src.db import SessionLocal
from src.models import RecitationLog, WordTimestamp
from src.preprocess import TARGET_CHANNELS, TARGET_SAMPLE_RATE, _read_wav_metadata

CTC_ALIGNER_INSTALL_HINT = (
    "ctc-forced-aligner is not installed. On Windows, install Microsoft C++ Build Tools "
    "(Desktop development with C++), then run:\n"
    "  pip install ctc-forced-aligner"
)

# Phonetic romanization mapping from Arabic letters & harakat to MMS_FA Latin labels.
_ARABIC_TO_MMS: dict[str, str] = {
    "\u0621": "'",  # hamza
    "\u0622": "a",  # alif madda
    "\u0623": "a",  # alif hamza above
    "\u0624": "u",  # waw hamza
    "\u0625": "i",  # alif hamza below
    "\u0626": "y",  # ya hamza
    "\u0627": "a",  # alif
    "\u0628": "b",  # ba
    "\u0629": "t",  # ta marbuta
    "\u062a": "t",  # ta
    "\u062b": "s",  # tha
    "\u062c": "j",  # jim
    "\u062d": "h",  # ha
    "\u062e": "k",  # kha
    "\u062f": "d",  # dal
    "\u0630": "z",  # dhal
    "\u0631": "r",  # ra
    "\u0632": "z",  # zay
    "\u0633": "s",  # sin
    "\u0634": "s",  # shin
    "\u0635": "s",  # sad
    "\u0636": "d",  # dad
    "\u0637": "t",  # ta
    "\u0638": "z",  # za
    "\u0639": "a",  # ayn
    "\u063a": "g",  # ghayn
    "\u0641": "f",  # fa
    "\u0642": "q",  # qaf
    "\u0643": "k",  # kaf
    "\u0644": "l",  # lam
    "\u0645": "m",  # mim
    "\u0646": "n",  # nun
    "\u0647": "h",  # ha
    "\u0648": "w",  # waw
    "\u0649": "a",  # alif maqsura
    "\u064a": "y",  # ya
    "\u0671": "a",  # alif wasla
    "\u064e": "a",  # fatha
    "\u064f": "u",  # damma
    "\u0650": "i",  # kasra
    "\u0670": "a",  # superscript alif
}
_MMS_ALLOWED_CHARS = set("abcdefghijklmnopqrstuvwxyz'")


def _normalize_arabic_for_mms(word: str) -> str:
    """Romanize Arabic Uthmani word into MMS_FA label characters."""
    out: list[str] = []
    for ch in word:
        if ch in _ARABIC_TO_MMS:
            out.append(_ARABIC_TO_MMS[ch])
        elif ch.lower() in _MMS_ALLOWED_CHARS:
            out.append(ch.lower())
    return "".join(out)


def _load_mono_wav_tensor(wav_path: Path) -> tuple[torch.Tensor, int]:
    """Load a 16-bit PCM WAV file into a float32 tensor of shape (1, samples)."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)
    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    waveform = torch.from_numpy(samples).unsqueeze(0)
    return waveform, sample_rate


@dataclass(frozen=True)
class AlignedWord:
    """Aligned word timing produced by a forced-alignment backend."""

    word_index: int
    word_text: str
    start_ms: int
    end_ms: int
    score: float


@dataclass(frozen=True)
class AlignmentResult:
    """Summary of an alignment run persisted to the database."""

    ayah_id: UUID
    model_version: str
    audio_duration_ms: int
    latency_ms: int
    accuracy_score: float
    words: list[AlignedWord]


def _validate_wav(wav_path: Path) -> int:
    """Verify the WAV is 16 kHz mono and return its duration in milliseconds."""
    if not wav_path.is_file():
        raise FileNotFoundError(f"Preprocessed WAV file not found: {wav_path}")
    sample_rate, channels, duration_ms = _read_wav_metadata(wav_path)
    if sample_rate != TARGET_SAMPLE_RATE or channels != TARGET_CHANNELS:
        raise ValueError(
            f"Expected {TARGET_SAMPLE_RATE} Hz mono WAV, got {sample_rate} Hz, {channels} ch."
        )
    return duration_ms


def _align_with_torchaudio(
    wav_path: Path,
    text_uthmani: str,
    device: str = "cpu",
) -> tuple[list[AlignedWord], str, float]:
    """Run forced alignment using torchaudio's MMS_FA pipeline."""
    bundle = torchaudio.pipelines.MMS_FA
    model_version = "torchaudio:MMS_FA"

    model = bundle.get_model(with_star=False).to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    waveform, sample_rate = _load_mono_wav_tensor(wav_path)
    if sample_rate != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, bundle.sample_rate)

    raw_words = [w for w in text_uthmani.split() if w.strip()]
    paired = [(raw, _normalize_arabic_for_mms(raw)) for raw in raw_words]
    paired = [(raw, norm) for raw, norm in paired if norm]
    if not paired:
        raise ValueError("No alignable words found in text_uthmani.")

    raw_words = [raw for raw, _ in paired]
    normalized_words = [norm for _, norm in paired]

    with torch.inference_mode():
        emission, _ = model(waveform.to(device))
        tokens = tokenizer(normalized_words)
        token_spans = aligner(emission[0], tokens)

    num_frames = emission.size(1)
    audio_seconds = waveform.size(1) / bundle.sample_rate
    ms_per_frame = (audio_seconds * 1000.0) / max(num_frames, 1)

    aligned_words: list[AlignedWord] = []
    scores: list[float] = []
    for idx, (raw_word, word_spans) in enumerate(zip(raw_words, token_spans)):
        if not word_spans:
            continue
        start_ms = int(round(word_spans[0].start * ms_per_frame))
        end_ms = int(round(word_spans[-1].end * ms_per_frame))
        avg_score = sum(span.score for span in word_spans) / len(word_spans)
        scores.append(avg_score)
        aligned_words.append(
            AlignedWord(
                word_index=idx,
                word_text=raw_word,
                start_ms=start_ms,
                end_ms=end_ms,
                score=float(avg_score),
            )
        )

    accuracy_score = float(sum(scores) / len(scores)) if scores else 0.0
    return aligned_words, model_version, accuracy_score


def _align_with_ctc_forced_aligner(
    wav_path: Path,
    text_uthmani: str,
    device: str = "cpu",
) -> tuple[list[AlignedWord], str, float]:
    """Run forced alignment using ctc-forced-aligner when installed."""
    try:
        from ctc_forced_aligner import (
            generate_emissions,
            get_alignments,
            get_spans,
            load_alignment_model,
            load_audio,
            postprocess_results,
            preprocess_text,
        )
    except ImportError as exc:
        raise RuntimeError(CTC_ALIGNER_INSTALL_HINT) from exc

    model_name = "MahmoudAshraf/mms-300m-1130-forced-aligner"
    model_version = f"ctc_forced_aligner:{model_name}"

    alignment_model, alignment_tokenizer = load_alignment_model(
        device,
        model_path=model_name,
        dtype=torch.float32,
    )
    audio_waveform = load_audio(str(wav_path), alignment_model.dtype, alignment_model.device)
    emissions, stride = generate_emissions(alignment_model, audio_waveform, batch_size=8)
    tokens_starred, text_starred = preprocess_text(
        text_uthmani,
        romanize=True,
        language="ara",
    )
    segments, scores, blank_token = get_alignments(emissions, tokens_starred, alignment_tokenizer)
    spans = get_spans(tokens_starred, segments, blank_token)
    word_timestamps = postprocess_results(text_starred, spans, stride, scores)

    aligned_words: list[AlignedWord] = []
    word_scores: list[float] = []
    for idx, item in enumerate(word_timestamps):
        score = float(item.get("score", 0.0))
        word_scores.append(score)
        aligned_words.append(
            AlignedWord(
                word_index=idx,
                word_text=str(item["text"]),
                start_ms=int(round(float(item["start"]) * 1000)),
                end_ms=int(round(float(item["end"]) * 1000)),
                score=score,
            )
        )

    accuracy_score = float(sum(word_scores) / len(word_scores)) if word_scores else 0.0
    return aligned_words, model_version, accuracy_score


def align_ayah(
    wav_path: str | Path,
    text_uthmani: str,
    ayah_id: UUID | str,
    *,
    backend: str = "torchaudio",
    device: str = "cpu",
    notes: str | None = None,
    session: Session | None = None,
) -> AlignmentResult:
    """Align a preprocessed 16 kHz mono WAV against expected Ayah text and persist results."""
    path = Path(wav_path)
    audio_duration_ms = _validate_wav(path)
    ayah_uuid = ayah_id if isinstance(ayah_id, UUID) else UUID(str(ayah_id))

    started = time.perf_counter()
    if backend == "torchaudio":
        aligned_words, model_version, accuracy_score = _align_with_torchaudio(
            path, text_uthmani, device=device
        )
    elif backend == "ctc_forced_aligner":
        aligned_words, model_version, accuracy_score = _align_with_ctc_forced_aligner(
            path, text_uthmani, device=device
        )
    else:
        raise ValueError(
            f"Unsupported alignment backend '{backend}'. Use 'torchaudio' or 'ctc_forced_aligner'."
        )
    latency_ms = int(round((time.perf_counter() - started) * 1000))

    def _persist(db: Session) -> None:
        for word in aligned_words:
            db.add(
                WordTimestamp(
                    ayah_id=ayah_uuid,
                    word_index=word.word_index,
                    word_text=word.word_text,
                    start_ms=word.start_ms,
                    end_ms=word.end_ms,
                    model_version=model_version,
                )
            )
        db.add(
            RecitationLog(
                ayah_id=ayah_uuid,
                model_version=model_version,
                audio_duration_ms=audio_duration_ms,
                latency_ms=latency_ms,
                accuracy_score=accuracy_score,
                notes=notes,
            )
        )

    if session is not None:
        _persist(session)
        session.flush()
    else:
        with SessionLocal() as owned_session:
            _persist(owned_session)
            owned_session.commit()

    return AlignmentResult(
        ayah_id=ayah_uuid,
        model_version=model_version,
        audio_duration_ms=audio_duration_ms,
        latency_ms=latency_ms,
        accuracy_score=accuracy_score,
        words=aligned_words,
    )


def benchmark_with_groq(
    wav_path: str | Path,
    *,
    model: str = "whisper-large-v3",
) -> dict[str, Any] | None:
    """Optionally transcribe audio with Groq Whisper when GROQ_API_KEY is configured."""
    api_key = settings.groq_api_key.strip()
    if not api_key or api_key == "your_groq_api_key_here":
        return None

    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found for Groq benchmark: {path}")

    from groq import Groq

    client = Groq(api_key=api_key)
    started = time.perf_counter()
    with path.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=(path.name, audio_file.read()),
            model=model,
            language="ar",
            response_format="json",
        )
    latency_ms = int(round((time.perf_counter() - started) * 1000))

    return {
        "model": model,
        "text": getattr(transcription, "text", ""),
        "latency_ms": latency_ms,
    }
