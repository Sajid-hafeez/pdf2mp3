"""Utilities for reading and chunking research papers."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Iterable, List, Union

from pypdf import PdfReader


PdfSource = Union[str, Path, BinaryIO]


def extract_text_from_pdf(source: PdfSource) -> str:
    """Return the normalized text content of a PDF document.

    Args:
        source: Path to a PDF file or a binary file-like object positioned at the start.

    Returns:
        A single string containing all extracted text with normalized whitespace.
    """
    file_handle: BinaryIO
    should_close = False

    if isinstance(source, (str, Path)):
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")
        file_handle = file_path.open("rb")
        should_close = True
    else:
        file_handle = source

    try:
        reader = PdfReader(file_handle)
        pages_text = []
        for page_number, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            pages_text.append(page_text)
        combined = "\n".join(pages_text)
        return normalize_whitespace(combined)
    finally:
        if should_close:
            file_handle.close()


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph breaks."""
    if not text:
        return ""

    lines = [" ".join(part.strip() for part in line.split()) for line in text.splitlines()]
    # Remove empty lines but keep paragraph spacing where meaningful.
    cleaned_lines = [line for line in lines if line]
    return "\n\n".join(cleaned_lines)


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> List[str]:
    """Split text into overlapping word chunks suitable for LLM ingestion.

    Args:
        text: The input text to segment.
        chunk_size: Approximate number of words per chunk.
        overlap: Number of words to overlap between consecutive chunks.

    Returns:
        List of text segments.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0
    step = max(chunk_size - overlap, 1)

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        if end == len(words):
            break
        start += step

    return chunks


def iter_chunks(text: str, chunk_size: int = 1200, overlap: int = 200) -> Iterable[str]:
    """Yield chunks lazily. Helper around :func:`chunk_text`."""
    for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
        yield chunk