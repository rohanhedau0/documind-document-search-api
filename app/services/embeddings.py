from functools import lru_cache
from typing import Any

from openai import OpenAI

from app.config import settings

VECTOR_DIMENSIONS = 384

# Simple per-process cache: text -> embedding vector.
# Keeps recent embeddings in memory so identical texts don't require
# a repeated API/model call.  Safe for single-worker setups; in a
# multi-worker deployment each process gets its own cache.
_embedding_cache: dict[str, list[float]] = {}


def _cached_embed(text: str) -> list[float]:
    """Return a cached embedding for *text* if present, otherwise None."""
    return _embedding_cache.get(text)


@lru_cache(maxsize=1)
def get_local_model() -> Any:
    """Load the lightweight ONNX embedding model once and reuse it."""
    from fastembed import TextEmbedding

    model_name = settings.local_embedding_model
    if "all-MiniLM-L6-v2" in model_name:
        model_name = "BAAI/bge-small-en-v1.5"
    return TextEmbedding(model_name=model_name)


@lru_cache(maxsize=1)
def get_gemini_embed_client():
    from google import genai

    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options={"api_version": "v1beta"},
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert text strings into embeddings using the configured provider."""

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Texts must not contain empty strings.")

    # ------------------------------------------------------------------
    # Helper: resolve which texts need embedding (ones not in cache yet).
    # ------------------------------------------------------------------
    def _needs_embedding(t: str) -> bool:
        return t.strip() and t not in _embedding_cache

    # ------------------------------------------------------------------
    # 1️⃣ Mock — fastest, no API key, deterministic vector.
    # ------------------------------------------------------------------
    if settings.embedding_provider == "mock":
        mock_vector = [1.0] + [0.0] * (VECTOR_DIMENSIONS - 1)
        # Cache the mock vector for any non-empty text.
        for text in texts:
            if text.strip() and text not in _embedding_cache:
                _embedding_cache[text] = mock_vector.copy()
        return [mock_vector.copy() for _ in texts]

    # ------------------------------------------------------------------
    # 2️⃣ Local — ONNX model running in-process, no external API call.
    # ------------------------------------------------------------------
    if settings.embedding_provider == "local":
        model = get_local_model()
        # Only embed texts that aren't already cached.
        to_embed = [text for text in texts if _needs_embedding(text)]
        if to_embed:
            vectors = list(model.embed(to_embed, batch_size=512))
            for text, vec in zip(to_embed, [v.tolist() for v in vectors]):
                _embedding_cache[text] = vec
        # Return cached (or freshly embedded) vectors in original order.
        return [_embedding_cache[text] for text in texts]

    # ------------------------------------------------------------------
    # 3️⃣ Gemini — Google's embedding API.
    # ------------------------------------------------------------------
    if settings.embedding_provider == "gemini":
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is missing.")
        from google.genai import types

        to_embed = [text for text in texts if _needs_embedding(text)]
        if to_embed:
            client = get_gemini_embed_client()
            response = client.models.embed_content(
                model="gemini-embedding-001",
                contents=to_embed,
                config=types.EmbedContentConfig(output_dimensionality=VECTOR_DIMENSIONS),
            )
            new_vecs = [item.values for item in response.embeddings]
            # Cache each new vector keyed by its text.
            for text, vec in zip(to_embed, new_vecs):
                _embedding_cache[text] = vec

        # Build result: cached vector for each text, preserving order.
        return [_embedding_cache[text] for text in texts]

    # ------------------------------------------------------------------
    # 4️⃣ OpenAI — the default provider; may require an API key.
    # ------------------------------------------------------------------
    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it in your .env file."
        )

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
        dimensions=VECTOR_DIMENSIONS,
    )
    # OpenAI may return results in a different order; sort by index.
    ordered = sorted(response.data, key=lambda item: item.index)
    # Cache each newly-embedded text.
    for item in ordered:
        _embedding_cache[item.input[0] if isinstance(item.input, str) else str(item.input)[0:50]] = item.embedding  # type: ignore[attr-exposed]
    return [item.embedding for item in ordered]