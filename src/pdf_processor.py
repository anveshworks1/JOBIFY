"""PDF resume validation and text extraction powered by PyMuPDF."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pymupdf

from src.config import MAX_PDF_SIZE_MB
from src.utils import clean_extracted_text, count_words

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured outcome of extracting text and metadata from an uploaded PDF."""

    success: bool
    text: str = ""
    page_count: int = 0
    pages_with_text: int = 0
    word_count: int = 0
    char_count: int = 0
    metadata: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error_message: str | None = None


def _is_valid_pdf_header(pdf_bytes: bytes) -> bool:
    """Check whether the byte payload starts with a standard PDF signature."""
    # Allow small leading whitespace before %PDF- per permissive PDF readers.
    return b"%PDF-" in pdf_bytes[:1024]


def extract_text_from_pdf(
    pdf_bytes: bytes,
    filename: str = "resume.pdf",
    max_size_mb: int = MAX_PDF_SIZE_MB,
) -> PDFExtractionResult:
    """Validate a PDF byte buffer and extract clean, readable text using PyMuPDF.

    Handles empty files, oversized files, non-PDF payloads, encrypted PDFs,
    corrupted streams, and scanned/image-only PDFs without raising raw exceptions.
    """
    if not pdf_bytes:
        return PDFExtractionResult(
            success=False,
            error_message="This PDF has no readable text. Please upload a text-based PDF, not a scanned image.",
        )

    max_bytes = max_size_mb * 1024 * 1024
    if len(pdf_bytes) > max_bytes:
        return PDFExtractionResult(
            success=False,
            error_message=f"File is larger than {max_size_mb} MB.",
        )

    if not _is_valid_pdf_header(pdf_bytes):
        return PDFExtractionResult(
            success=False,
            error_message="Please upload a PDF file.",
        )

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            if getattr(doc, "needs_pass", False):
                return PDFExtractionResult(
                    success=False,
                    page_count=doc.page_count,
                    error_message=(
                        f"'{filename}' is password-protected or encrypted. "
                        "Please upload an unlocked PDF resume."
                    ),
                )

            page_count = doc.page_count
            if page_count == 0:
                return PDFExtractionResult(
                    success=False,
                    error_message=f"'{filename}' contains 0 pages.",
                )

            page_texts: list[str] = []
            pages_with_text = 0
            for page in doc:
                raw_page_text = page.get_text("text", sort=True)
                cleaned_page = clean_extracted_text(raw_page_text)
                if cleaned_page:
                    pages_with_text += 1
                    page_texts.append(cleaned_page)

            combined_text = clean_extracted_text("\n\n".join(page_texts))
            raw_meta = doc.metadata or {}
            metadata = {
                key: str(val).strip()
                for key, val in raw_meta.items()
                if val and str(val).strip()
            }

    except (pymupdf.EmptyFileError, pymupdf.FileDataError, RuntimeError, ValueError):
        logger.exception("Failed to read uploaded PDF '%s'", filename)
        return PDFExtractionResult(
            success=False,
            error_message="Unable to read this PDF. Please upload a valid, uncorrupted text-based PDF file.",
        )

    if not combined_text or len(combined_text) < 15:
        return PDFExtractionResult(
            success=False,
            page_count=page_count,
            pages_with_text=pages_with_text,
            metadata=metadata,
            error_message="This PDF has no readable text. Please upload a text-based PDF, not a scanned image.",
        )

    warnings: list[str] = []
    if pages_with_text < page_count:
        empty_pages = page_count - pages_with_text
        warnings.append(
            f"{empty_pages} of {page_count} page(s) had no extractable text "
            "(possibly embedded images or scanned pages)."
        )

    return PDFExtractionResult(
        success=True,
        text=combined_text,
        page_count=page_count,
        pages_with_text=pages_with_text,
        word_count=count_words(combined_text),
        char_count=len(combined_text),
        metadata=metadata,
        warnings=warnings,
    )
