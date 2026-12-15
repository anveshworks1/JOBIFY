"""Application configuration and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_environment() -> None:
    """Load environment variables from a local .env file if present."""
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_PDF_SIZE_MB = 5
_RETIRED_GEMINI_MODELS = {
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
}


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime configuration for JOBIFY."""

    app_name: str = "JOBIFY"
    app_tagline: str = "AI-Powered Resume Analysis & Job Matching System"
    version: str = "0.2.0 (Phase 2)"
    max_pdf_size_mb: int = MAX_PDF_SIZE_MB
    explicit_weight: float = 1.0
    default_inferred_weight: float = 0.7
    chroma_persist_dir: str = "./.chroma_db"
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_configured: bool = False


def get_config() -> AppConfig:
    """Build and return the current application configuration without exposing secrets."""
    _load_environment()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    is_valid_key = bool(gemini_key and gemini_key != "your_gemini_api_key_here")
    chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./.chroma_db").strip() or "./.chroma_db"
    raw_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    gemini_model = (
        DEFAULT_GEMINI_MODEL
        if raw_model.lower() in _RETIRED_GEMINI_MODELS
        else raw_model
    )

    return AppConfig(
        chroma_persist_dir=chroma_dir,
        gemini_model=gemini_model,
        gemini_configured=is_valid_key,
    )
