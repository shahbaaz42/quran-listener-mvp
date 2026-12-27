"""Tests for src.preprocess."""

from __future__ import annotations

import shutil
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.preprocess import (
    TARGET_CHANNELS,
    TARGET_SAMPLE_RATE,
    FFmpegNotFoundError,
    preprocess_audio,
)


def _write_pcm_wav(path: Path, sample_rate: int, channels: int, duration_ms: int = 200) -> None:
    """Create a valid 16-bit PCM WAV file for testing."""
    n_frames = int(sample_rate * duration_ms / 1000)
    frame_bytes = struct.pack("<h", 0) * channels
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(frame_bytes * n_frames)


def test_preprocess_audio_missing_ffmpeg_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preprocess_audio raises FFmpegNotFoundError with Windows install hint when missing."""
    input_file = tmp_path / "sample.mp3"
    input_file.write_bytes(b"fake mp3")

    monkeypatch.setattr("src.preprocess.shutil.which", lambda _name: None)

    with pytest.raises(FFmpegNotFoundError) as exc_info:
        preprocess_audio(input_file, tmp_path / "out.wav")

    assert "winget install Gyan.FFmpeg" in str(exc_info.value)


def test_preprocess_audio_normalizes_with_mocked_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """preprocess_audio invokes ffmpeg with 16 kHz mono PCM args and returns WAV metadata."""
    src = tmp_path / "input.mp3"
    src.write_bytes(b"fake audio")
    dst = tmp_path / "output.wav"

    captured_cmd: list[str] = []

    def _fake_run(cmd: list[str], **_kwargs) -> SimpleNamespace:
        captured_cmd.extend(cmd)
        _write_pcm_wav(Path(cmd[-1]), TARGET_SAMPLE_RATE, TARGET_CHANNELS, duration_ms=250)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("src.preprocess.shutil.which", lambda _name: "ffmpeg")
    monkeypatch.setattr("src.preprocess.subprocess.run", _fake_run)

    result = preprocess_audio(src, dst, trim_silence=True)

    assert result.output_path == dst
    assert result.sample_rate == 16000
    assert result.channels == 1
    assert result.duration_ms == 250
    assert "-ar" in captured_cmd and "16000" in captured_cmd
    assert "-ac" in captured_cmd and "1" in captured_cmd
    assert "pcm_s16le" in captured_cmd
    assert any("silenceremove=" in arg for arg in captured_cmd)

    with wave.open(str(dst), "rb") as wf:
        assert wf.getframerate() == 16000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed on PATH")
def test_preprocess_audio_real_ffmpeg(tmp_path: Path) -> None:
    """Integration test using real ffmpeg binary when installed on PATH."""
    src = tmp_path / "stereo_44k.wav"
    dst = tmp_path / "mono_16k.wav"
    _write_pcm_wav(src, sample_rate=44100, channels=2, duration_ms=300)

    result = preprocess_audio(src, dst)

    assert result.output_path == dst
    assert result.sample_rate == 16000
    assert result.channels == 1
    assert result.duration_ms > 0
