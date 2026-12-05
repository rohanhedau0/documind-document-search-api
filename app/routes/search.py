
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Document, DocumentChunk, User
from app.auth import current_user
from app.services.embeddings import embed_texts

router = APIRouter(prefix="/v1/search", tags=["search"])
from uuid import UUID

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=20)
    document_id: UUID | None = None

@router.post("")
def search_documents(
    request: SearchRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    if not request.query.strip():
        raise HTTPException(
            status_code=422,
            detail="Search query cannot be empty.",
        )

    # Convert the query into a vector.
    query_embedding = embed_texts([request.query])[0]

    # Calculate cosine distance between the query and stored vectors.
    distance = DocumentChunk.embedding.cosine_distance(
        query_embedding
    ).label("cosine_distance")

    statement = (
        select(DocumentChunk, Document.filename, distance)
        .join(
            Document,
            Document.id == DocumentChunk.document_id,
        )
        .where(DocumentChunk.embedding.is_not(None), Document.owner_id == user.id)
        .order_by(distance)
        .limit(request.limit)
    )
    
    if request.document_id is not None:
        statement = statement.where(
            DocumentChunk.document_id == request.document_id
        )

    rows = db.execute(statement).all()

    results = []
    for chunk, filename, cosine_distance in rows:
        results.append(
            {
                "document_id": str(chunk.document_id),
                "filename": filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "cosine_distance": float(cosine_distance),
            }
        )

    return {
        "query": request.query,
        "results_count": len(results),
        "results": results,
    }
