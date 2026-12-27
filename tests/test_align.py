"""Tests for src.align."""

from __future__ import annotations

import struct
import wave
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from src.align import AlignedWord, align_ayah, benchmark_with_groq
from src.config import Settings
from src.db import Base
from src.models import Ayah, RecitationLog, Surah, WordTimestamp


def _write_pcm_wav(path: Path, sample_rate: int, channels: int, duration_ms: int = 400) -> None:
    """Create a 16-bit PCM WAV file for testing."""
    n_frames = int(sample_rate * duration_ms / 1000)
    frame_bytes = struct.pack("<h", 0) * channels
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frame_bytes * n_frames)


def test_align_ayah_rejects_non_16khz_or_stereo_wav(tmp_path: Path) -> None:
    """align_ayah rejects WAV files that are not 16 kHz mono."""
    bad_wav = tmp_path / "stereo_44k.wav"
    _write_pcm_wav(bad_wav, sample_rate=44100, channels=2)

    with pytest.raises(ValueError, match="Expected 16000 Hz mono WAV"):
        align_ayah(bad_wav, "بِسْمِ اللَّهِ", uuid4())


def test_align_ayah_monotonic_timestamps_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """align_ayah persists monotonic word_timestamps and recitations_log."""
    wav_path = tmp_path / "ayah_16k.wav"
    _write_pcm_wav(wav_path, sample_rate=16000, channels=1, duration_ms=1000)

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    fake_words = [
        AlignedWord(word_index=0, word_text="بِسْمِ", start_ms=50, end_ms=260, score=0.92),
        AlignedWord(word_index=1, word_text="اللَّهِ", start_ms=270, end_ms=540, score=0.89),
        AlignedWord(word_index=2, word_text="الرَّحْمَٰنِ", start_ms=560, end_ms=920, score=0.91),
    ]
    monkeypatch.setattr(
        "src.align._align_with_torchaudio",
        lambda _p, _t, device="cpu": (fake_words, "torchaudio:MMS_FA", 0.9067),
    )

    with Session(engine) as session:
        surah = Surah(
            number=1,
            name_ar="سُورَةُ ٱلْفَاتِحَةِ",
            name_en="Al-Faatiha",
            revelation_type="Meccan",
            ayah_count=7,
        )
        session.add(surah)
        session.flush()

        ayah = Ayah(
            surah_id=surah.id,
            number_in_surah=1,
            text_uthmani="بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
        )
        session.add(ayah)
        session.flush()

        result = align_ayah(wav_path, ayah.text_uthmani, ayah.id, session=session)
        session.commit()

        assert result.audio_duration_ms == 1000
        assert len(result.words) == 3

        prev_start = 0
        for word in result.words:
            assert 0 <= word.start_ms <= word.end_ms
            assert word.start_ms >= prev_start
            prev_start = word.start_ms

        persisted_words = session.scalars(
            select(WordTimestamp)
            .where(WordTimestamp.ayah_id == ayah.id)
            .order_by(WordTimestamp.word_index)
        ).all()
        assert len(persisted_words) == 3

        logs = session.scalars(
            select(RecitationLog).where(RecitationLog.ayah_id == ayah.id)
        ).all()
        assert len(logs) == 1
        assert logs[0].audio_duration_ms == 1000
        assert logs[0].model_version == "torchaudio:MMS_FA"


@pytest.mark.parametrize("api_key", ["", "   ", "your_groq_api_key_here"])
def test_benchmark_with_groq_returns_none_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_key: str
) -> None:
    """benchmark_with_groq returns None when GROQ_API_KEY is unset or placeholder."""
    wav_path = tmp_path / "ayah.wav"
    _write_pcm_wav(wav_path, sample_rate=16000, channels=1, duration_ms=200)

    monkeypatch.setattr(
        "src.align.settings",
        Settings(database_url="sqlite:///:memory:", groq_api_key=api_key),
    )

    assert benchmark_with_groq(wav_path) is None
