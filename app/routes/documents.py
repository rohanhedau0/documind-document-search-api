from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import current_user
from app.database import get_db
from app.models import Document, User
from app.services.ingestion import ingest_document

router = APIRouter(prefix="/v1/documents", tags=["documents"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPLOAD_DIR = PROJECT_ROOT / "uploads"
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MiB


@router.post("", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    filename = Path(file.filename or "").name

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail="Only PDF files are supported.",
        )

    # Read file content in one go (max 10 MiB + 1 byte for header check).
    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MiB upload limit.",
        )

    # Verify PDF magic bytes and content type.
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=415,
            detail="The uploaded file is not recognized as a PDF.",
        )

    if file.content_type != "application/pdf":
        raise HTTPException(
            status_code=415,
            detail="File content type must be application/pdf.",
        )

    document_id = uuid4()
    stored_path = UPLOAD_DIR / f"{document_id}.pdf"

    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(content)

        document = Document(
            id=document_id,
            owner_id=user.id,
            filename=filename[:255],
            storage_key=str(stored_path),
            status="uploaded",
        )

        db.add(document)
        db.commit()
        db.refresh(document)

    except Exception:
        db.rollback()
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Could not save the uploaded document.",
        )

    finally:
        await file.close()

    try:
        chunk_count = ingest_document(
            db=db,
            document_id=document_id,
            pdf_path=stored_path,
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail=(
                "PDF was uploaded, but processing failed. "
                "Check the document record and server logs."
            ),
        )

    return {
        "id": str(document.id),
        "filename": document.filename,
        "status": document.status,
        "chunks_created": chunk_count,
        "message": "PDF uploaded and processed successfully.",
    }


@router.get("")
def list_documents(
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    docs = db.scalars(
        select(Document)
        .where(Document.owner_id == user.id)
        .order_by(Document.created_at.desc())
    ).all()
    return [
        {
            "id": str(d.id),
            "filename": d.filename,
            "status": d.status,
            "error_message": d.error_message,
        }
        for d in docs
    ]


@router.delete("/{document_id}")
def delete_document(
    document_id: UUID,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    document = db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.owner_id == user.id,
        )
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    stored_path = Path(document.storage_key)
    db.delete(document)
    db.commit()
    stored_path.unlink(missing_ok=True)
    return {"ok": True, "deleted_id": str(document_id)}