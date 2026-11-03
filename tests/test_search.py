
from sqlalchemy.sql import Select

from app.main import app
from app.database import get_db
from app.models import DocumentChunk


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

    db = MagicMock()
    db.execute.return_value.all.return_value = [
        (chunk, "sample.pdf", 0.15)
    ]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    monkeypatch.setattr(
        "app.routes.search.embed_texts",
        lambda texts: [[1.0] + [0.0] * 1535],
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/search",
                json={
                    "query": "energy consumption",
                    "limit": 5,
                },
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
    with TestClient(app) as client:
        response = client.post(
            "/v1/search",
            json={"query": "   ", "limit": 5},
        )

    assert response.status_code == 422



from uuid import uuid4
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.sql import Select

from app.main import app
from app.database import get_db
from app.models import DocumentChunk


def test_search_filters_by_document_id(monkeypatch):
    document_id = uuid4()

    chunk = DocumentChunk(
        id=uuid4(),
        document_id=document_id,
        page_number=4,
        chunk_index=0,
        text="The ESP32 collects electrical measurements.",
        embedding=[1.0] + [0.0] * 383,
    )

    db = MagicMock()
    db.execute.return_value.all.return_value = [
        (chunk, "Project Thesis.pdf", 0.12)
    ]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

    monkeypatch.setattr(
        "app.routes.search.embed_texts",
        lambda texts: [[1.0] + [0.0] * 383],
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/search",
                json={
                    "query": "ESP32 measurements",
                    "limit": 5,
                    "document_id": str(document_id),
                },
            )

        assert response.status_code == 200
        assert response.json()["results_count"] == 1
        assert (
            response.json()["results"][0]["document_id"]
            == str(document_id)
        )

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

    db = MagicMock()
    db.execute.return_value.all.return_value = [
        (first_chunk, "Project Thesis.pdf", 0.10),
        (second_chunk, "Project Thesis.pdf", 0.45),
    ]

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db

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
