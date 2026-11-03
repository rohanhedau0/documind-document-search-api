
import pytest

from app.services.embeddings import embed_texts


def test_empty_list_returns_empty_list():
    assert embed_texts([]) == []


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        embed_texts(["hello", "  "])



def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.setattr(
        "app.services.embeddings.settings.embedding_provider",
        "openai",
    )
    monkeypatch.setattr(
        "app.services.embeddings.settings.openai_api_key",
        None,
    )

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        embed_texts(["test text"])
