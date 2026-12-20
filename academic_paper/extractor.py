"""PDF text extraction and file hashing.

Extracts text content from PDF files with page tracking,
and provides file integrity verification via SHA-256 hashing.
"""

import hashlib

import pdfplumber

from academic_paper.config import get_settings


class PageLimitExceededError(Exception):
    """The PDF has more pages than PDF_MAX_PAGES allows (#1032).

    Deliberately not a ValueError so classify_error does not fold it into 400.
    """

    def __init__(self, pages: int, limit: int):
        super().__init__(f"PDF has {pages} pages, limit is {limit}")
        self.pages = pages
        self.limit = limit


def extract_text(pdf_path: str) -> list[dict]:
    """Extract text from PDF with page numbers.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of dicts with "page" (int) and "text" (str) keys.
        Pages with no text are skipped.

    Raises:
        PageLimitExceededError: more pages than ``PDF_MAX_PAGES`` (0 = unlimited),
            raised before any page text is read.
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        limit = get_settings().pdf_max_pages
        if limit > 0 and len(pdf.pages) > limit:
            raise PageLimitExceededError(len(pdf.pages), limit)
        for page_num, page in enumerate(pdf.pages, start=1):
            # extract_words() guarantees a space between every token, which avoids
            # the word-merging artefact that extract_text() produces on 2-column PDFs
            # (e.g. 'KVcachesprecomputedoffline' instead of 'KV caches precomputed offline').
            words = page.extract_words(x_tolerance=3, y_tolerance=3)
            text = " ".join(w["text"] for w in words)
            if text.strip():
                pages.append({"page": page_num, "text": text})
            # Release pdfplumber's per-page objects/chars cache immediately; without
            # this, memory usage grows with the whole PDF even though only one
            # page's data is needed at a time (issue #273).
            page.flush_cache()
    return pages


def hash_file(path: str) -> str:
    """Calculate SHA-256 hash of a file for duplicate detection.

    Args:
        path: Path to the file.

    Returns:
        Hexadecimal SHA-256 hash string.
    """
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
