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
import requests

from DeepLemma.config import Settings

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


class DocumentPreprocessor:
    """Handles document preparation, OCR, math OCR, and text extraction."""

    def __init__(self, settings: Settings | None = None, cache_dir: Path | None = None) -> None:
        if settings is None:
            # Minimal stub settings to avoid env requirements when called directly.
            stub = Settings.__new__(Settings)
            stub.math_ocr_enabled = False
            stub.texo_endpoint = None
            stub.texo_timeout = 120.0
            stub.texo_cache_dir = Path(tempfile.gettempdir())
            stub.texo_save_images = False
            self._settings = stub
        else:
            self._settings = settings
        self._cache_dir = cache_dir or Path(tempfile.gettempdir())
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _normalize_input(self, path: Path) -> Path:
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")
        if path.suffix.lower() == ".djvu":
            return convert_djvu_to_pdf(path)
        return path

    def _extract_math_snippets(self, page: fitz.Page, book_id: str, page_number: int) -> list[str]:
        """Extract math formulas via Texo (optional)."""
        snippets: list[str] = []
        if not self._settings.math_ocr_enabled:
            return snippets
        if not self._settings.texo_endpoint:
            logger.debug("Math OCR enabled but TEXO_ENDPOINT not set; skipping math OCR")
            return snippets
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                rects = page.get_image_rects(xref)
            except Exception:
                rects = []
            for rect in rects:
                try:
                    pix = page.get_pixmap(clip=rect, alpha=False)
                except Exception:
                    continue
                img_hash = hashlib.sha256(pix.samples).hexdigest()[:16]
                img_path = self._settings.texo_cache_dir / f"{book_id}_p{page_number}_{img_hash}.png"
                if self._settings.texo_save_images or not img_path.exists():
                    try:
                        pix.save(img_path)
                    except Exception:
                        pass
                latex = None
                try:
                    files = {"file": (img_path.name, pix.tobytes(), "image/png")}
                    resp = requests.post(
                        self._settings.texo_endpoint,
                        files=files,
                        timeout=self._settings.texo_timeout,
                    )
                    resp.raise_for_status()
                    ctype = resp.headers.get("content-type", "")
                    data = resp.json() if ctype.startswith("application/json") else {}
                    latex = data.get("latex") or data.get("result") or data.get("text")
                except Exception:
                    logger.debug("Texo request failed for page %s xref %s", page_number, xref)
                marker = latex or f"[formula_image_{img_hash}]"
                snippets.append(f"[[MATH:{marker}]]")
        return snippets

    def prepare_document(self, path: Path) -> list[PageText]:
        """Prepare a document: convert, OCR if needed, and extract pages."""
        logger.info("Preparing document %s", path)
        normalized = self._normalize_input(path)
        working_pdf = normalized
        if normalized.suffix.lower() == ".pdf" and is_scanned_pdf(normalized):
            working_pdf = ocr_pdf_if_needed(normalized)
        book_id = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
        pages: list[PageText] = []
        try:
            with fitz.open(working_pdf) as doc:
                for idx in range(doc.page_count):
                    page = doc.load_page(idx)
                    text = page.get_text("text") or ""
                    math_snippets = self._extract_math_snippets(page, book_id, idx + 1)
                    if math_snippets:
                        text = text + "\n\n" + "\n".join(math_snippets)
                    pages.append(PageText(book_id=book_id, page_number=idx + 1, text=text, language=None))
        except Exception as exc:
            logger.exception("Failed to extract text from %s", working_pdf)
            raise RuntimeError(f"Failed to extract pages from {working_pdf}") from exc
        return pages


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
    "prepare_document",
]
