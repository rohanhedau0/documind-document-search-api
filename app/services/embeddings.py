from functools import lru_cache
from typing import Any

from openai import OpenAI

from app.config import settings

VECTOR_DIMENSIONS = 384


@lru_cache(maxsize=1)
def get_local_model() -> Any:
    """Load the lightweight ONNX embedding model once and reuse it."""
    from fastembed import TextEmbedding

    model_name = settings.local_embedding_model
    if "all-MiniLM-L6-v2" in model_name:
        model_name = "BAAI/bge-small-en-v1.5"
    return TextEmbedding(model_name=model_name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert text strings into embeddings using the configured provider."""
    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Texts must not contain empty strings.")

    if settings.embedding_provider == "mock":
        mock_vector = [1.0] + [0.0] * (VECTOR_DIMENSIONS - 1)
        return [mock_vector.copy() for _ in texts]

    if settings.embedding_provider == "local":
        model = get_local_model()
        vectors = list(model.embed(texts))
        return [vec.tolist() for vec in vectors]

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
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]