"""Document preprocessing, OCR, and text extraction pipeline."""

from __future__ import annotations

import hashlib
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PageText:
    """Represents extracted text for a single page."""

    book_id: str
    page_number: int
    text: str
    language: Optional[str] = None


def is_scanned_pdf(path: Path, sample_pages: int = 5, min_chars: int = 30) -> bool:
    """Heuristically determine if a PDF is scanned (lacks text layer).

    Args:
        path: Path to PDF.
        sample_pages: Number of pages to sample for text.
        min_chars: Minimum characters per page to consider searchable.

    Returns:
        True if the PDF appears to require OCR, False otherwise.
    """
    try:
        with fitz.open(path) as doc:
            if doc.page_count == 0:
                return True
            pages_to_sample = min(sample_pages, doc.page_count)
            pages_with_text = 0
            for page_index in range(pages_to_sample):
                page = doc.load_page(page_index)
                text = page.get_text().strip()
                if len(text) >= min_chars:
                    pages_with_text += 1
            return pages_with_text == 0
    except Exception as exc:
        logger.exception("Failed to inspect PDF %s", path)
        raise RuntimeError(f"Could not inspect PDF {path}") from exc


def convert_djvu_to_pdf(input_path: Path) -> Path:
    """Convert a DjVu file to PDF using ddjvu."""
    if input_path.suffix.lower() != ".djvu":
        raise ValueError(f"Expected .djvu file, got {input_path.suffix}")

    output_path = Path(tempfile.gettempdir()) / f"{input_path.stem}.pdf"
    logger.info("Converting DjVu to PDF: %s -> %s", input_path, output_path)
    try:
        result = subprocess.run(
            ["ddjvu", "-format=pdf", str(input_path), str(output_path)],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"ddjvu failed for {input_path} (code {result.returncode}): {stderr}"
            )
        return output_path
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ddjvu not found. Install it via Homebrew: `brew install djvulibre`."
        ) from exc


def ocr_pdf_if_needed(pdf_path: Path, lang: str = "eng+rus+ukr") -> Path:
    """Run OCR on a PDF using ocrmypdf."""
    output_path = pdf_path.with_name(f"{pdf_path.stem}_ocr.pdf")
    logger.info("Running OCR for %s", pdf_path)
    try:
        result = subprocess.run(
            [
                "ocrmypdf",
                "--force-ocr",
                "-l",
                lang,
                str(pdf_path),
                str(output_path),
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(
                f"ocrmypdf failed for {pdf_path} (code {result.returncode}): {stderr}"
            )
        return output_path
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ocrmypdf not found. Install it via Homebrew: `brew install ocrmypdf tesseract`."
        ) from exc


def extract_pages(pdf_path: Path, book_id: str) -> List[PageText]:
    """Extract text for each page of a PDF."""
    page_texts: list[PageText] = []
    try:
        with fitz.open(pdf_path) as doc:
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                text = page.get_text("text")
                page_texts.append(
                    PageText(
                        book_id=book_id,
                        page_number=idx + 1,
                        text=text or "",
                        language=None,
                    )
                )
        return page_texts
    except Exception as exc:
        logger.exception("Failed to extract text from %s", pdf_path)
        raise RuntimeError(f"Failed to extract pages from {pdf_path}") from exc


class DocumentPreprocessor:
    """Handles document preparation, OCR, and text extraction."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir or Path(tempfile.gettempdir())
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _normalize_input(self, path: Path) -> Path:
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() == ".djvu":
            return convert_djvu_to_pdf(path)
        return path

    def prepare_document(self, path: Path) -> list[PageText]:
        """Prepare a document: convert, OCR if needed, and extract pages."""
        logger.info("Preparing document %s", path)
        normalized = self._normalize_input(path)
        working_pdf = normalized
        if normalized.suffix.lower() == ".pdf" and is_scanned_pdf(normalized):
            working_pdf = ocr_pdf_if_needed(normalized)
        book_id = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
        return extract_pages(working_pdf, book_id=book_id)


def prepare_document(path: Path) -> list[PageText]:
    """Convenience wrapper to prepare a document with default settings."""
    preprocessor = DocumentPreprocessor()
    return preprocessor.prepare_document(path)


__all__ = [
    "PageText",
    "DocumentPreprocessor",
    "is_scanned_pdf",
    "convert_djvu_to_pdf",
    "ocr_pdf_if_needed",
    "extract_pages",
    "prepare_document",
]
