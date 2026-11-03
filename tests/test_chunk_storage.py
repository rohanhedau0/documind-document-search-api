
from uuid import uuid4
from unittest.mock import MagicMock

import pytest

from app.services.chunk_storage import store_chunks


@pytest.fixture
def db():
    return MagicMock()


@pytest.fixture
def document_id():
    return uuid4()


@pytest.fixture
def chunks():
    return [
        {
            "page_number": 1,
            "chunk_index": 0,
            "text": "DocuMind stores searchable document text.",
        },
        {
            "page_number": 1,
            "chunk_index": 1,
            "text": "Embeddings enable semantic search.",
        },
    ]


@pytest.fixture
def embeddings():
    return [
        [0.1] * 384,
        [0.2] * 384,
    ]

def test_store_chunks_success(db, document_id, chunks, embeddings):
    count = store_chunks(db, document_id, chunks, embeddings)

    assert count == 2
    db.add_all.assert_called_once()
    db.flush.assert_called_once()

    records = db.add_all.call_args.args[0]
    assert records[0].document_id == document_id
    assert records[0].page_number == 1
    assert records[0].chunk_index == 0
    assert records[0].text == chunks[0]["text"]
    assert len(records[0].embedding) == 384


def test_store_chunks_rejects_mismatched_counts(
    db, document_id, chunks, embeddings
):
    with pytest.raises(ValueError, match="number of chunks"):
        store_chunks(db, document_id, chunks, embeddings[:1])

    db.add_all.assert_not_called()
    db.flush.assert_not_called()


def test_store_chunks_rejects_wrong_embedding_dimensions(
    db, document_id, chunks, embeddings
):
    embeddings[0] = [0.1] * 10

    with pytest.raises(ValueError, match="384 dimensions"):
        store_chunks(db, document_id, chunks, embeddings)

    db.add_all.assert_not_called()
    db.flush.assert_not_called()


def test_store_chunks_returns_zero_for_empty_input(db, document_id):
    count = store_chunks(db, document_id, [], [])

    assert count == 0
    db.add_all.assert_not_called()
    db.flush.assert_not_called()


def test_store_chunks_rejects_empty_text(
    db, document_id, chunks, embeddings
):
    chunks[0]["text"] = "   "

    with pytest.raises(ValueError, match="Chunk text"):
        store_chunks(db, document_id, chunks, embeddings)

    db.add_all.assert_not_called()
    db.flush.assert_not_called()
