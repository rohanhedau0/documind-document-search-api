
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from app.models import Document
from app.services.chunk_storage import store_chunks
from app.services.embeddings import embed_texts
from app.services.processing import process_pdf


def ingest_document(
    db: Session,
    document_id: UUID,
    pdf_path: str | Path,
) -> int:
    """Extract, embed, and store a document's searchable chunks."""

    document = db.get(Document, document_id)

    if document is None:
        raise ValueError(f"Document {document_id} was not found.")

    document.status = "processing"
    document.error_message = None
    db.flush()

    try:
        # 1. Extract PDF text and split it into chunks.
        chunks = process_pdf(pdf_path)

        if not chunks:
            raise ValueError(
                "No extractable text found in the PDF."
            )

        # 2. Generate an embedding for every chunk.
        texts = [chunk["text"] for chunk in chunks]
        embeddings = embed_texts(texts)

        # 3. Store chunks and embeddings.
        stored_count = store_chunks(
            db=db,
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

        document.status = "processed"
        document.error_message = None
        db.commit()

        return stored_count

    except Exception as exc:
        db.rollback()

        # Record failure separately, after rolling back partial work.
        try:
            failed_document = db.get(Document, document_id)

            if failed_document is not None:
                failed_document.status = "failed"
                failed_document.error_message = str(exc)[:2000]
                db.commit()
        except Exception:
            db.rollback()

        raise
