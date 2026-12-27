"""Audio normalization and preprocessing using ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM

FFMPEG_INSTALL_HINT = (
    "ffmpeg is not installed or not on PATH. Install it on Windows with:\n"
    "  winget install Gyan.FFmpeg\n"
    "or:\n"
    "  choco install ffmpeg\n"
    "Then restart your terminal and verify with `ffmpeg -version`."
)


class FFmpegNotFoundError(RuntimeError):
    """Raised when the ffmpeg binary cannot be located on PATH."""


@dataclass(frozen=True)
class PreprocessResult:
    """Normalized WAV metadata returned by audio preprocessing."""

    output_path: Path
    sample_rate: int
    channels: int
    duration_ms: int

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data


def _require_ffmpeg() -> str:
    """Return the resolved ffmpeg executable path or raise a helpful error."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise FFmpegNotFoundError(FFMPEG_INSTALL_HINT)
    return ffmpeg_path


def _read_wav_metadata(wav_path: Path) -> tuple[int, int, int]:
    """Read (sample_rate, channels, duration_ms) from a PCM WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        n_frames = wf.getnframes()
        duration_ms = int(round((n_frames / sample_rate) * 1000)) if sample_rate > 0 else 0
    return sample_rate, channels, duration_ms


def preprocess_audio(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    trim_silence: bool = False,
    silence_threshold_db: float = -40.0,
) -> PreprocessResult:
    """Convert any supported audio file (MP3, WAV, M4A, OGG) to 16 kHz mono 16-bit PCM WAV."""
    ffmpeg_bin = _require_ffmpeg()

    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input audio file not found: {src}")

    dst = Path(output_path) if output_path is not None else src.with_suffix(".16k.wav")
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
    ]

    if trim_silence:
        threshold = f"{silence_threshold_db}dB"
        cmd.extend(
            [
                "-af",
                (
                    f"silenceremove=start_periods=1:start_silence=0.1:start_threshold={threshold}:"
                    f"stop_periods=-1:stop_duration=0.3:stop_threshold={threshold}"
                ),
            ]
        )

    cmd.extend(
        [
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "-ac",
            str(TARGET_CHANNELS),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
    )

    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FFmpegNotFoundError(FFMPEG_INSTALL_HINT) from exc

    if completed.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit code {completed.returncode}): {completed.stderr.strip()}"
        )

    sample_rate, channels, duration_ms = _read_wav_metadata(dst)
    return PreprocessResult(
        output_path=dst,
        sample_rate=sample_rate,
        channels=channels,
        duration_ms=duration_ms,
    )
