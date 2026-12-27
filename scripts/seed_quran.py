"""Idempotent CLI seeder for Surah and Ayah reference data from AlQuran Cloud."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

# Allow running directly via `python scripts/seed_quran.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.db import SessionLocal
from src.models import Ayah, Surah

ALQURAN_API_BASE = "https://api.alquran.cloud/v1"
EDITIONS = "quran-uthmani,quran-tajweed,ar.alafasy"
TOTAL_SURAHS = 114


def fetch_surah_editions(client: httpx.Client, surah_number: int) -> list[dict[str, Any]]:
    """Fetch Uthmani text, Tajweed markup, and Alafasy audio for a Surah."""
    url = f"{ALQURAN_API_BASE}/surah/{surah_number}/editions/{EDITIONS}"
    response = client.get(url)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError(f"Unexpected API response for surah {surah_number}: {payload}")
    return data


def _index_ayahs_by_number(editions: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    """Map edition identifier -> {numberInSurah: ayah_payload}."""
    indexed: dict[str, dict[int, dict[str, Any]]] = {}
    for edition_data in editions:
        edition_id = edition_data.get("edition", {}).get("identifier", "")
        ayahs = edition_data.get("ayahs", [])
        indexed[edition_id] = {
            int(item["numberInSurah"]): item for item in ayahs if "numberInSurah" in item
        }
    return indexed


def upsert_surah(session: Session, editions: list[dict[str, Any]]) -> tuple[Surah, int]:
    """Idempotently insert or update a Surah and all of its Ayahs."""
    primary = editions[0]
    surah_number = int(primary["number"])

    surah = session.scalar(select(Surah).where(Surah.number == surah_number))
    if surah is None:
        surah = Surah(
            number=surah_number,
            name_ar=primary["name"],
            name_en=primary["englishName"],
            revelation_type=primary["revelationType"],
            ayah_count=int(primary["numberOfAyahs"]),
        )
        session.add(surah)
    else:
        surah.name_ar = primary["name"]
        surah.name_en = primary["englishName"]
        surah.revelation_type = primary["revelationType"]
        surah.ayah_count = int(primary["numberOfAyahs"])

    session.flush()

    by_edition = _index_ayahs_by_number(editions)
    uthmani_map = by_edition.get("quran-uthmani", {})
    tajweed_map = by_edition.get("quran-tajweed", {})
    audio_map = by_edition.get("ar.alafasy", {})

    existing_ayahs = {
        ayah.number_in_surah: ayah
        for ayah in session.scalars(select(Ayah).where(Ayah.surah_id == surah.id))
    }

    ayah_count = 0
    for number_in_surah, uthmani_item in sorted(uthmani_map.items()):
        text_uthmani = uthmani_item["text"]
        tajweed_markup = tajweed_map.get(number_in_surah, {}).get("text")
        audio_url = audio_map.get(number_in_surah, {}).get("audio")

        ayah = existing_ayahs.get(number_in_surah)
        if ayah is None:
            session.add(
                Ayah(
                    surah_id=surah.id,
                    number_in_surah=number_in_surah,
                    text_uthmani=text_uthmani,
                    tajweed_markup=tajweed_markup,
                    audio_url=audio_url,
                )
            )
        else:
            ayah.text_uthmani = text_uthmani
            ayah.tajweed_markup = tajweed_markup
            ayah.audio_url = audio_url

        ayah_count += 1

    return surah, ayah_count


def seed_surahs(surah_numbers: list[int], timeout: float = 30.0) -> None:
    """Seed one or more Surahs idempotently into the configured database."""
    with httpx.Client(timeout=timeout) as client, SessionLocal() as session:
        for surah_number in surah_numbers:
            editions = fetch_surah_editions(client, surah_number)
            surah, ayah_count = upsert_surah(session, editions)
            session.commit()
            print(f"Seeded Surah {surah.number} ({surah.name_en}): {ayah_count} ayahs")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-surah or full-Quran seeding."""
    parser = argparse.ArgumentParser(
        description="Seed Surah and Ayah data from AlQuran Cloud API."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--surah",
        type=int,
        help="Surah number to seed (1-114).",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Seed all 114 Surahs.",
    )
    args = parser.parse_args(argv)
    if args.surah is not None and not (1 <= args.surah <= TOTAL_SURAHS):
        parser.error(f"--surah must be between 1 and {TOTAL_SURAHS}.")
    return args


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    targets = list(range(1, TOTAL_SURAHS + 1)) if args.all else [args.surah]
    seed_surahs(targets)


if __name__ == "__main__":
    main()
