
from pathlib import Path

from app.services.chunker import chunk_text
from app.services.pdf_extractor import extract_text


def process_pdf(pdf_path: str | Path) -> list[dict]:
    """
    Extract a PDF's text and return searchable chunks
    with their source page numbers.
    """
    pages = extract_text(pdf_path)
    results = []

    for page in pages:
        chunks = chunk_text(page["text"])

        for chunk_index, chunk in enumerate(chunks):
            results.append(
                {
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "text": chunk,
                }
            )

    return results
