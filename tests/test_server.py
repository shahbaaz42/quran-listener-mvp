"""Tests for src.server FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.db import Base, get_session
from src.models import Ayah, Surah
from src.server import app


def test_health_endpoint() -> None:
    """GET /health returns status ok."""
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_get_ayah_112_1_with_in_memory_db() -> None:
    """GET /api/ayah/112/1 returns seeded Ayah metadata from overridden DB session."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    with TestingSessionLocal() as seed_session:
        surah = Surah(
            number=112,
            name_ar="سُورَةُ ٱلْإِخْلَاصِ",
            name_en="Al-Ikhlaas",
            revelation_type="Meccan",
            ayah_count=4,
        )
        seed_session.add(surah)
        seed_session.flush()
        ayah = Ayah(
            surah_id=surah.id,
            number_in_surah=1,
            text_uthmani="قُلْ هُوَ اللَّهُ أَحَدٌ",
        )
        seed_session.add(ayah)
        seed_session.commit()
        expected_id = str(ayah.id)

    def _override_get_session():
        db: Session = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_session] = _override_get_session
    try:
        client = TestClient(app)
        resp = client.get("/api/ayah/112/1")
        assert resp.status_code == 200
        assert resp.json() == {
            "id": expected_id,
            "surah_number": 112,
            "ayah_number": 1,
            "text_uthmani": "قُلْ هُوَ اللَّهُ أَحَدٌ",
        }
    finally:
        app.dependency_overrides.clear()
