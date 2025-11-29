"""Configuration management for DeepLemma Library."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


@dataclass(slots=True)
class Settings:
    """Application settings with environment overrides."""

    books_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DEEPLEMMA_BOOKS_DIR", "./books")
        ).expanduser()
    )
    persist_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DEEPLEMMA_PERSIST_DIR", "./data/chroma")
        ).expanduser()
    )
    metadata_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DEEPLEMMA_METADATA_PATH", "./data/metadata.db")
        ).expanduser()
    )
    gemini_model_name: str = os.environ.get(
        "GEMINI_MODEL_NAME", "gemini-3.0-pro"
    )
    gemini_embedding_model_name: str = os.environ.get(
        "GEMINI_EMBEDDING_MODEL_NAME", "gemini-embedding-001"
    )
    google_api_key: str = field(default_factory=lambda: os.environ.get("GOOGLE_API_KEY", ""))

    def __post_init__(self) -> None:
        """Validate configuration and prepare directories."""
        if not self.google_api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY is required. Export it in your environment."
            )
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(
        cls,
        books_dir: str | Path | None = None,
        persist_dir: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> "Settings":
        """Create settings from environment with optional overrides."""
        instance = cls()
        if books_dir:
            instance.books_dir = Path(books_dir).expanduser()
        if persist_dir:
            instance.persist_dir = Path(persist_dir).expanduser()
        if metadata_path:
            instance.metadata_path = Path(metadata_path).expanduser()
        instance.persist_dir.mkdir(parents=True, exist_ok=True)
        instance.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        return instance


__all__ = ["Settings", "configure_logging"]
