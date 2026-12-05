from unittest.mock import MagicMock
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.sql import Select

from app.auth import current_user
from app.database import get_db
from app.main import app
from app.models import DocumentChunk, User


def override_dependencies(rows):
    db = MagicMock()
    db.execute.return_value.all.return_value = rows
    fake_user = User(
        id=uuid4(),
        email="tester@example.com",
        password_hash="hashed",
    )

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[current_user] = lambda: fake_user
    return db


def test_search_returns_matching_chunks(monkeypatch):
    document_id = uuid4()
    chunk = DocumentChunk(
        id=uuid4(),
        document_id=document_id,
        page_number=3,
        chunk_index=0,
        text="The system monitors appliance energy consumption.",
        embedding=[1.0] + [0.0] * 383,
    )

    override_dependencies([(chunk, "sample.pdf", 0.15)])
    monkeypatch.setattr(
        "app.routes.search.embed_texts",
        lambda texts: [[1.0] + [0.0] * 383],
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/search",
                json={"query": "energy consumption", "limit": 5},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["results_count"] == 1
        assert data["results"][0]["filename"] == "sample.pdf"
        assert data["results"][0]["page_number"] == 3
        assert data["results"][0]["cosine_distance"] == 0.15
    finally:
        app.dependency_overrides.clear()


def test_search_rejects_empty_query():
    override_dependencies([])
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/search",
                json={"query": "   ", "limit": 5},
            )
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_search_filters_by_document_id(monkeypatch):
    document_id = uuid4()
    chunk = DocumentChunk(
        id=uuid4(),
        document_id=document_id,
        page_number=4,
        chunk_index=0,
        text="The sensor node collects electrical measurements.",
        embedding=[1.0] + [0.0] * 383,
    )

    db = override_dependencies([(chunk, "study.pdf", 0.12)])
    monkeypatch.setattr(
        "app.routes.search.embed_texts",
        lambda texts: [[1.0] + [0.0] * 383],
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/search",
                json={
                    "query": "electrical measurements",
                    "limit": 5,
                    "document_id": str(document_id),
                },
            )

        assert response.status_code == 200
        assert response.json()["results_count"] == 1
        assert response.json()["results"][0]["document_id"] == str(document_id)

        statement = db.execute.call_args.args[0]
        assert isinstance(statement, Select)
        assert "document_chunks.document_id" in str(statement)
    finally:
        app.dependency_overrides.clear()


def test_search_returns_closest_result_first(monkeypatch):
    document_id = uuid4()
    first_chunk = DocumentChunk(
        id=uuid4(),
        document_id=document_id,
        page_number=10,
        chunk_index=0,
        text="Detailed energy monitoring measurements.",
        embedding=[1.0] + [0.0] * 383,
    )
    second_chunk = DocumentChunk(
        id=uuid4(),
        document_id=document_id,
        page_number=2,
        chunk_index=0,
        text="General introduction to the project.",
        embedding=[0.0] * 384,
    )

    override_dependencies([
        (first_chunk, "study.pdf", 0.10),
        (second_chunk, "study.pdf", 0.45),
    ])
    monkeypatch.setattr(
        "app.routes.search.embed_texts",
        lambda texts: [[1.0] + [0.0] * 383],
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/search",
                json={"query": "energy monitoring", "limit": 5},
            )

        assert response.status_code == 200
        results = response.json()["results"]
        assert len(results) == 2
        assert results[0]["cosine_distance"] == 0.10
        assert results[1]["cosine_distance"] == 0.45
    finally:
        app.dependency_overrides.clear()