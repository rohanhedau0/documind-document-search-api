from uuid import UUID

from sqlalchemy.orm import Session
from torch import chunk

from app.models import DocumentChunk



def store_chunks(
    db: Session,
    document_id: UUID,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> int:
    """Store processed text chunks and their embeddings in the database."""

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    if not chunks:
        return 0

    records = []

    for chunk, embedding in zip(chunks, embeddings):
        if not chunk.get("text", "").strip():
            raise ValueError("Chunk text must not be empty.")

        if len(embedding) != 384:
            raise ValueError(
                "Each embedding must contain exactly 384 dimensions."
            )

        records.append(
            DocumentChunk(
                document_id=document_id,
                page_number=chunk["page_number"],
                chunk_index=chunk["chunk_index"],
                text=chunk["text"],
                embedding=embedding,
            )
        )

    db.add_all(records)
    db.flush()
    db.commit()

    return len(records)
