from uuid import uuid4
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from sqlalchemy.sql import Select

from app.database import get_db
from app.main import app
from app.models import DocumentChunk


def make_chunk(
    *,
    document_id,
    text,
    page_number=1,
    chunk_index=0,
):
    return DocumentChunk(
        id=uuid4(),
        document_id=document_id,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        embedding=[1.0] + [0.0] * 383,
    )


def override_database(rows):
    db = MagicMock()
    db.execute.return_value.all.return_value = rows

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    return db


def mock_embedding(monkeypatch):
    monkeypatch.setattr(
        "app.routes.ask.embed_texts",
        lambda texts: [[1.0] + [0.0] * 383],
    )


def test_ask_returns_grounded_answer(monkeypatch):
    document_id = uuid4()

    chunk = make_chunk(
        document_id=document_id,
        page_number=3,
        text=(
            "Solar panels convert sunlight into electrical energy. "
            "An inverter converts the generated DC electricity into AC "
            "electricity for use in the building."
        ),
    )

    override_database([
        (chunk, "solar_system.pdf", 0.15),
    ])
    mock_embedding(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/ask",
                json={
                    "question": "How is solar energy converted?",
                    "limit": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["question"] == "How is solar energy converted?"
        assert data["answer"]
        assert "solar" in data["answer"].lower()

        assert len(data["sources"]) == 1
        assert data["sources"][0]["filename"] == "solar_system.pdf"
        assert data["sources"][0]["page_number"] == 3
        assert data["sources"][0]["document_id"] == str(document_id)
        assert data["sources"][0]["cosine_distance"] == 0.15

    finally:
        app.dependency_overrides.clear()


def test_ask_rejects_whitespace_question():
    with TestClient(app) as client:
        response = client.post(
            "/v1/ask",
            json={
                "question": "   ",
                "limit": 5,
            },
        )

    assert response.status_code == 422


def test_ask_filters_by_document_id(monkeypatch):
    document_id = uuid4()

    chunk = make_chunk(
        document_id=document_id,
        page_number=7,
        text=(
            "The experiment measures battery efficiency under "
            "different temperature conditions."
        ),
    )

    db = override_database([
        (chunk, "battery_study.pdf", 0.18),
    ])
    mock_embedding(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/ask",
                json={
                    "question": "How is battery efficiency measured?",
                    "limit": 5,
                    "document_id": str(document_id),
                },
            )

        assert response.status_code == 200

        statement = db.execute.call_args.args[0]

        assert isinstance(statement, Select)
        assert "document_chunks.document_id" in str(statement)

        data = response.json()
        assert len(data["sources"]) == 1
        assert data["sources"][0]["document_id"] == str(document_id)

    finally:
        app.dependency_overrides.clear()


def test_ask_filters_navigation_chunks(monkeypatch):
    document_id = uuid4()

    toc_chunk = make_chunk(
        document_id=document_id,
        page_number=2,
        text=(
            "LIST OF FIGURES Figure Title Page No. "
            "Figure 1.1 System Architecture 10 "
            "Figure 2.1 Experimental Results 20"
        ),
    )

    content_chunk = make_chunk(
        document_id=document_id,
        page_number=10,
        chunk_index=1,
        text=(
            "The system architecture contains a sensing layer, "
            "a processing layer, and a communication layer."
        ),
    )

    override_database([
        (toc_chunk, "architecture.pdf", 0.12),
        (content_chunk, "architecture.pdf", 0.20),
    ])
    mock_embedding(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/ask",
                json={
                    "question": "What layers are in the system architecture?",
                    "limit": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert len(data["sources"]) == 1
        assert data["sources"][0]["page_number"] == 10
        assert "sensing" in data["answer"].lower()
        assert "processing" in data["answer"].lower()

    finally:
        app.dependency_overrides.clear()


def test_ask_rejects_weak_retrieval(monkeypatch):
    document_id = uuid4()

    chunk = make_chunk(
        document_id=document_id,
        text=(
            "This passage discusses agricultural irrigation "
            "and seasonal crop management techniques."
        ),
    )

    override_database([
        (chunk, "agriculture.pdf", 0.95),
    ])
    mock_embedding(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/ask",
                json={
                    "question": "How does quantum encryption work?",
                    "limit": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["sources"] == []
        assert "couldn't find sufficiently relevant" in data["answer"].lower()

    finally:
        app.dependency_overrides.clear()


def test_ask_handles_no_results(monkeypatch):
    override_database([])
    mock_embedding(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/ask",
                json={
                    "question": "What conclusions does the document reach?",
                    "limit": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["sources"] == []
        assert "couldn't find sufficiently relevant" in data["answer"].lower()

    finally:
        app.dependency_overrides.clear()


def test_ask_is_not_hardcoded_to_project_thesis(monkeypatch):
    document_id = uuid4()

    chunk = make_chunk(
        document_id=document_id,
        page_number=12,
        text=(
            "The water treatment system uses activated carbon filtration "
            "to remove organic contaminants from the water supply."
        ),
    )

    override_database([
        (chunk, "water_treatment.pdf", 0.16),
    ])
    mock_embedding(monkeypatch)

    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/ask",
                json={
                    "question": (
                        "How does the water treatment system "
                        "remove contaminants?"
                    ),
                    "limit": 5,
                },
            )

        assert response.status_code == 200

        data = response.json()

        answer = data["answer"].lower()

        assert "activated carbon" in answer
        assert "contaminants" in answer

        # Guard against accidentally reintroducing thesis-specific answers.
        assert "esp32" not in answer
        assert "pzem" not in answer
        assert "blynk" not in answer

    finally:
        app.dependency_overrides.clear()