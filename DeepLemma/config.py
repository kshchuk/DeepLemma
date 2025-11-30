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
        "GEMINI_MODEL_NAME", "gemini-3-pro-preview"
    )
    gemini_embedding_model_name: str = os.environ.get(
        "GEMINI_EMBEDDING_MODEL_NAME", "gemini-embedding-001"
    )
    disable_kg: bool = os.environ.get("DEEPLEMMA_DISABLE_KG", "false").lower() in {
        "1", "true", "yes",
    }
    local_llm_endpoint: str | None = os.environ.get("LOCAL_LLM_ENDPOINT")
    local_llm_model: str | None = os.environ.get("LOCAL_LLM_MODEL")
    google_api_key: str = field(default_factory=lambda: os.environ.get("GOOGLE_API_KEY", ""))

    def __post_init__(self) -> None:
        """Validate configuration and prepare directories."""
        if not self.google_api_key and not self.local_llm_endpoint:
            raise EnvironmentError(
                "GOOGLE_API_KEY is required unless a LOCAL_LLM_ENDPOINT is provided."
            )
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(
        cls,
        books_dir: str | Path | None = None,
        persist_dir: str | Path | None = None,
        metadata_path: str | Path | None = None,
        disable_kg: bool | None = None,
        local_llm_endpoint: str | Path | None = None,
        local_llm_model: str | None = None,
    ) -> "Settings":
        """Create settings from environment with optional overrides."""
        instance = cls()
        if books_dir:
            instance.books_dir = Path(books_dir).expanduser()
        if persist_dir:
            instance.persist_dir = Path(persist_dir).expanduser()
        if metadata_path:
            instance.metadata_path = Path(metadata_path).expanduser()
        if disable_kg is not None:
            instance.disable_kg = disable_kg
        if local_llm_endpoint:
            instance.local_llm_endpoint = str(local_llm_endpoint)
        if local_llm_model:
            instance.local_llm_model = local_llm_model
        instance.persist_dir.mkdir(parents=True, exist_ok=True)
        instance.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        return instance


__all__ = ["Settings", "configure_logging"]
