
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.models import DocumentChunk
from app.services.embeddings import embed_texts

BATCH_SIZE = 32


def main() -> None:
    if settings.embedding_provider != "local":
        raise RuntimeError(
            "Set EMBEDDING_PROVIDER=local in your .env file first."
        )

    with SessionLocal() as db:
        chunks = db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.embedding.is_(None))
            .order_by(
                DocumentChunk.document_id,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
            )
        ).all()

        print(f"Chunks needing embeddings: {len(chunks)}")

        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            texts = [chunk.text for chunk in batch]
            vectors = embed_texts(texts)

            for chunk, vector in zip(batch, vectors):
                if len(vector) != 384:
                    raise ValueError(
                        f"Expected 384 dimensions, got {len(vector)}."
                    )
                chunk.embedding = vector

            db.commit()
            print(
                f"Processed {min(start + len(batch), len(chunks))}"
                f"/{len(chunks)} chunks"
            )

        remaining = db.scalar(
            select(DocumentChunk.id)
            .where(DocumentChunk.embedding.is_(None))
            .limit(1)
        )

        if remaining is not None:
            raise RuntimeError("Some chunks still have no embeddings.")

        print("All embeddings generated successfully.")


if __name__ == "__main__":
    main()
