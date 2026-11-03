
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Document
from app.services.ingestion import ingest_document

router = APIRouter(prefix="/v1/documents", tags=["documents"])

UPLOAD_DIR = Path("uploads")
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MiB


@router.post("", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    filename = Path(file.filename or "").name

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=415,
            detail="Only PDF files are supported.",
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 10 MiB upload limit.",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=415,
            detail="The uploaded file is not recognized as a PDF.",
        )

    document_id = uuid4()
    stored_path = UPLOAD_DIR / f"{document_id}.pdf"

    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(content)

        document = Document(
            id=document_id,
            owner_id=None,  # Temporary until authentication is implemented.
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
        # The ingestion service records the failure status when possible.
        # Keep the uploaded PDF so the failure can be investigated.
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
