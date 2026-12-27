"""Download sample Ayah MP3 fixtures from seeded AlQuran Cloud URLs and preprocess to WAV."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.db import SessionLocal
from src.models import Ayah, Surah
from src.preprocess import FFmpegNotFoundError, preprocess_audio

FIXTURE_TARGETS: list[tuple[int, int]] = [
    (1, 1),
    (112, 1),
    (112, 2),
    (112, 3),
    (112, 4),
]

FIXTURES_DIR = REPO_ROOT / "fixtures" / "audio"


def download_and_preprocess(targets: list[tuple[int, int]] = FIXTURE_TARGETS) -> None:
    """Download seeded audio_url MP3s into fixtures/audio/ and normalize to 16 kHz mono WAV."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    with SessionLocal() as session, httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for surah_num, ayah_num in targets:
            ayah = session.scalar(
                select(Ayah)
                .join(Surah, Ayah.surah_id == Surah.id)
                .where(Surah.number == surah_num, Ayah.number_in_surah == ayah_num)
            )
            if ayah is None or not ayah.audio_url:
                raise RuntimeError(
                    f"Missing seeded Ayah {surah_num}:{ayah_num} or audio_url. "
                    f"Run `python scripts/seed_quran.py --surah {surah_num}` first."
                )

            mp3_path = FIXTURES_DIR / f"surah_{surah_num:03d}_ayah_{ayah_num:03d}.mp3"
            if not mp3_path.exists():
                resp = client.get(ayah.audio_url)
                resp.raise_for_status()
                mp3_path.write_bytes(resp.content)
                print(f"Downloaded {mp3_path.name} ({len(resp.content)} bytes)")
            else:
                print(f"Already exists: {mp3_path.name}")
            downloaded.append(mp3_path)

    for mp3_path in downloaded:
        wav_path = mp3_path.with_suffix(".wav")
        result = preprocess_audio(mp3_path, wav_path)
        print(
            f"Preprocessed {wav_path.name}: "
            f"{result.sample_rate} Hz, {result.channels} ch, {result.duration_ms} ms"
        )


def main() -> None:
    """CLI entrypoint."""
    try:
        download_and_preprocess()
    except FFmpegNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
