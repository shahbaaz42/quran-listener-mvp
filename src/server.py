"""FastAPI + WebSocket server for live microphone Quran recitation feedback."""

from __future__ import annotations

import re
import tempfile
import wave
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.align import benchmark_with_groq
from src.db import SessionLocal, get_session
from src.models import Ayah, Surah
from src.preprocess import TARGET_CHANNELS, TARGET_SAMPLE_RATE

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "static"

_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_NON_ARABIC_WORD_RE = re.compile(r"[^\u0621-\u064A\u0671\s]")

# Transcribe every ~1.5 seconds of 16 kHz 16-bit mono PCM (48,000 bytes).
PCM_CHUNK_THRESHOLD_BYTES = TARGET_SAMPLE_RATE * 2 * 3 // 2

app = FastAPI(title="quran-listener-mvp", version="0.1.0")


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic text by stripping tashkeel and unifying hamza/alif variants."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text)
    cleaned = (
        cleaned.replace("\u0622", "\u0627")  # آ -> ا
        .replace("\u0623", "\u0627")  # أ -> ا
        .replace("\u0625", "\u0627")  # إ -> ا
        .replace("\u0671", "\u0627")  # ٱ -> ا
        .replace("\u0649", "\u064a")  # ى -> ي
        .replace("\u0629", "\u0647")  # ة -> ه
    )
    cleaned = _NON_ARABIC_WORD_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def evaluate_transcript(expected_uthmani: str, transcript: str) -> dict[str, Any]:
    """Compare live Arabic transcript against expected Uthmani words."""
    expected_words = [w for w in expected_uthmani.split() if w.strip()]
    spoken_words = normalize_arabic_text(transcript).split()

    word_feedback: list[dict[str, Any]] = []
    matched_count = 0
    spoken_idx = 0

    for idx, expected_word in enumerate(expected_words):
        norm_expected = normalize_arabic_text(expected_word)
        if not spoken_words or spoken_idx >= len(spoken_words):
            status = "pending"
        elif norm_expected == spoken_words[spoken_idx]:
            status = "matched"
            matched_count += 1
            spoken_idx += 1
        elif norm_expected in spoken_words[spoken_idx : spoken_idx + 2]:
            status = "matched"
            matched_count += 1
            spoken_idx = spoken_words.index(norm_expected, spoken_idx) + 1
        else:
            status = "missed"
            spoken_idx += 1

        word_feedback.append(
            {
                "index": idx,
                "expected": expected_word,
                "status": status,
            }
        )

    progress = round(matched_count / len(expected_words), 3) if expected_words else 0.0
    return {
        "transcript": transcript,
        "words": word_feedback,
        "progress": progress,
    }


def _write_pcm_to_wav(pcm_bytes: bytes, wav_path: Path) -> None:
    """Write raw 16 kHz mono 16-bit PCM bytes to a WAV file."""
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(pcm_bytes)


@app.get("/health")
def health() -> dict[str, str]:
    """Simple service health check."""
    return {"status": "ok"}


@app.get("/api/ayah/{surah_number}/{ayah_number}")
def get_ayah(
    surah_number: int,
    ayah_number: int,
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    """Fetch Ayah metadata and Uthmani text from the database."""
    ayah = session.scalar(
        select(Ayah)
        .join(Surah, Ayah.surah_id == Surah.id)
        .where(Surah.number == surah_number, Ayah.number_in_surah == ayah_number)
    )
    if ayah is None:
        raise HTTPException(
            status_code=404,
            detail=f"Ayah {surah_number}:{ayah_number} not found.",
        )
    return {
        "id": str(ayah.id),
        "surah_number": surah_number,
        "ayah_number": ayah.number_in_surah,
        "text_uthmani": ayah.text_uthmani,
    }


@app.websocket("/ws/listen/{surah_number}/{ayah_number}")
async def listen_websocket(
    websocket: WebSocket,
    surah_number: int,
    ayah_number: int,
) -> None:
    """Stream live 16 kHz mono PCM chunks and return word-by-word recitation feedback."""
    await websocket.accept()

    with SessionLocal() as session:
        ayah = session.scalar(
            select(Ayah)
            .join(Surah, Ayah.surah_id == Surah.id)
            .where(Surah.number == surah_number, Ayah.number_in_surah == ayah_number)
        )
        if ayah is None:
            await websocket.send_json({"error": f"Ayah {surah_number}:{ayah_number} not found."})
            await websocket.close(code=1008)
            return
        expected_uthmani = ayah.text_uthmani

    pcm_buffer = bytearray()

    async def _flush_and_evaluate() -> None:
        if not pcm_buffer:
            return
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            _write_pcm_to_wav(bytes(pcm_buffer), tmp_path)
            result = benchmark_with_groq(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        if result is None:
            feedback = evaluate_transcript(expected_uthmani, "")
            feedback["notice"] = "GROQ_API_KEY is not configured; live transcription disabled."
            await websocket.send_json(feedback)
            return

        feedback = evaluate_transcript(expected_uthmani, result.get("text", ""))
        await websocket.send_json(feedback)

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "bytes" in message and message["bytes"]:
                pcm_buffer.extend(message["bytes"])
                if len(pcm_buffer) >= PCM_CHUNK_THRESHOLD_BYTES:
                    await _flush_and_evaluate()
            elif "text" in message and message["text"] in {"flush", "stop"}:
                await _flush_and_evaluate()
                pcm_buffer.clear()
    except WebSocketDisconnect:
        pass


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
