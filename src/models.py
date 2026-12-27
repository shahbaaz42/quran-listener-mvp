"""SQLAlchemy ORM models for Quran reference data and recitation logs."""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db import Base


def _utcnow() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class TimestampMixin:
    """Shared timezone-aware creation and update timestamps."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        nullable=False,
    )


class Surah(TimestampMixin, Base):
    """Quran chapter metadata."""

    __tablename__ = "surahs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    number: Mapped[int] = mapped_column(Integer, unique=True, nullable=False, index=True)
    name_ar: Mapped[str] = mapped_column(String(255), nullable=False)
    name_en: Mapped[str] = mapped_column(String(255), nullable=False)
    revelation_type: Mapped[str] = mapped_column(String(32), nullable=False)
    ayah_count: Mapped[int] = mapped_column(Integer, nullable=False)

    ayahs: Mapped[list["Ayah"]] = relationship(
        back_populates="surah",
        cascade="all, delete-orphan",
    )


class Ayah(TimestampMixin, Base):
    """Individual Quran verse belonging to a Surah."""

    __tablename__ = "ayahs"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    surah_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("surahs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    number_in_surah: Mapped[int] = mapped_column(Integer, nullable=False)
    text_uthmani: Mapped[str] = mapped_column(Text, nullable=False)
    tajweed_markup: Mapped[str | None] = mapped_column(Text, nullable=True)
    audio_url: Mapped[str | None] = mapped_column(String(512), nullable=True)

    surah: Mapped["Surah"] = relationship(back_populates="ayahs")
    word_timestamps: Mapped[list["WordTimestamp"]] = relationship(
        back_populates="ayah",
        cascade="all, delete-orphan",
    )
    recitations: Mapped[list["RecitationLog"]] = relationship(
        back_populates="ayah",
        cascade="all, delete-orphan",
    )


class WordTimestamp(TimestampMixin, Base):
    """Forced-alignment word timing for an Ayah."""

    __tablename__ = "word_timestamps"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    ayah_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("ayahs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    word_index: Mapped[int] = mapped_column(Integer, nullable=False)
    word_text: Mapped[str] = mapped_column(String(255), nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)

    ayah: Mapped["Ayah"] = relationship(back_populates="word_timestamps")


class RecitationLog(TimestampMixin, Base):
    """Stateless recitation evaluation telemetry log."""

    __tablename__ = "recitations_log"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    ayah_id: Mapped[UUID] = mapped_column(
        Uuid,
        ForeignKey("ayahs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    audio_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    accuracy_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    ayah: Mapped["Ayah"] = relationship(back_populates="recitations")
