"""Metadata persistence for ingested documents."""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DocumentMetadata:
    """Metadata describing an ingested document."""

    id: str
    title: str
    file_path: Path
    authors: Optional[str] = None
    language: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def normalized_path(self) -> str:
        """Normalized absolute file path string."""
        return str(self.file_path.expanduser().resolve())


class MetadataStore:
    """SQLite-backed metadata repository."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    authors TEXT,
                    language TEXT,
                    extra JSON,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def upsert_document(self, metadata: DocumentMetadata) -> None:
        """Insert or replace a document record."""
        payload = asdict(metadata)
        payload["file_path"] = metadata.normalized_path
        payload["created_at"] = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (id, title, file_path, authors, language, extra, created_at)
                VALUES (:id, :title, :file_path, :authors, :language, :extra, :created_at)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    file_path=excluded.file_path,
                    authors=excluded.authors,
                    language=excluded.language,
                    extra=excluded.extra
                """,
                {
                    "id": payload["id"],
                    "title": payload["title"],
                    "file_path": payload["file_path"],
                    "authors": payload.get("authors"),
                    "language": payload.get("language"),
                    "extra": json.dumps(payload.get("extra", {})),
                    "created_at": payload["created_at"],
                },
            )
            conn.commit()

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        """Retrieve a document by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, file_path, authors, language, extra FROM documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
        if not row:
            return None
        return DocumentMetadata(
            id=row["id"],
            title=row["title"],
            file_path=Path(row["file_path"]),
            authors=row["authors"],
            language=row["language"],
            extra=json.loads(row["extra"] or "{}"),
        )

    def list_documents(self) -> Iterable[DocumentMetadata]:
        """List all stored documents."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, title, file_path, authors, language, extra FROM documents"
            ).fetchall()
        for row in rows:
            yield DocumentMetadata(
                id=row["id"],
                title=row["title"],
                file_path=Path(row["file_path"]),
                authors=row["authors"],
                language=row["language"],
                extra=json.loads(row["extra"] or "{}"),
            )


__all__ = ["DocumentMetadata", "MetadataStore"]
