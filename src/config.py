"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

DEFAULT_DATABASE_URL = "sqlite:///./quran_listener.db"


@dataclass(frozen=True)
class Settings:
    """Stateless service configuration."""

    database_url: str
    groq_api_key: str


def get_settings() -> Settings:
    """Load settings from environment variables with safe local defaults."""
    return Settings(
        database_url=os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
    )


settings = get_settings()
