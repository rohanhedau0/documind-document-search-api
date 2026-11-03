
from pathlib import Path

from pypdf import PdfReader


def extract_text(pdf_path: str | Path) -> list[dict]:
    """
    Extract text from a PDF.

    Returns one dictionary per page, containing:
    - page_number: 1-based page number
    - text: extracted text
    """
    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not supported.")

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append(
                {
                    "page_number": page_number,
                    "text": text.strip(),
                }
            )

    return pages
