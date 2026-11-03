
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from app.models import Document
from app.services.ingestion import ingest_document


@pytest.fixture
def db():
    session = MagicMock()
    document = Document(
        filename="sample.pdf",
        storage_key="test/sample.pdf",
        status="uploaded",
    )
    document.id = uuid4()
    session.get.return_value = document
    return session, document


@pytest.fixture
def sample_chunks():
    return [
        {
            "page_number": 1,
            "chunk_index": 0,
            "text": "DocuMind makes PDF content searchable.",
        },
        {
            "page_number": 2,
            "chunk_index": 0,
            "text": "Embeddings enable semantic search.",
        },
    ]


@patch("app.services.ingestion.store_chunks", return_value=2)
@patch(
    "app.services.ingestion.embed_texts",
    return_value=[[0.1] * 1536, [0.2] * 1536],
)
@patch("app.services.ingestion.process_pdf")
def test_ingest_document_success(
    mock_process, mock_embed, mock_store, db, sample_chunks
):
    session, document = db
    mock_process.return_value = sample_chunks

    count = ingest_document(session, document.id, "sample.pdf")

    assert count == 2
    mock_process.assert_called_once_with("sample.pdf")
    mock_embed.assert_called_once_with(
        [chunk["text"] for chunk in sample_chunks]
    )
    mock_store.assert_called_once()
    assert document.status == "processed"
    session.commit.assert_called_once()


@patch("app.services.ingestion.process_pdf", return_value=[])
def test_ingest_document_rejects_empty_pdf(mock_process, db):
    session, document = db

    with pytest.raises(ValueError, match="No extractable text"):
        ingest_document(session, document.id, "empty.pdf")

    session.rollback.assert_called_once()
    assert document.status == "failed"
    session.commit.assert_called_once()


def test_ingest_document_rejects_missing_document(db):
    session, document = db
    session.get.return_value = None

    with pytest.raises(ValueError, match="was not found"):
        ingest_document(session, document.id, "sample.pdf")

    session.commit.assert_not_called()
