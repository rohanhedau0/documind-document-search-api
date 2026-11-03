
import pytest

from app.services.chunker import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("   ") == []


def test_short_text_returns_one_chunk():
    assert chunk_text("Hello DocuMind") == ["Hello DocuMind"]


def test_chunks_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"

    chunks = chunk_text(text, chunk_size=10, overlap=3)

    assert chunks == [
        "abcdefghij",
        "hijklmnopq",
        "opqrstuvwx",
        "vwxyz",
    ]


def test_invalid_chunk_size_raises_error():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0)


def test_invalid_overlap_raises_error():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)
