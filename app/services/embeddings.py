
from functools import lru_cache

from openai import OpenAI
from sentence_transformers import SentenceTransformer

from app.config import settings

VECTOR_DIMENSIONS = 384


@lru_cache(maxsize=1)
def get_local_model() -> SentenceTransformer:
    """Load the local embedding model once and reuse it."""
    return SentenceTransformer(settings.local_embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert text strings into embeddings using the configured provider."""
    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Texts must not contain empty strings.")

    if settings.embedding_provider == "mock":
        mock_vector = [1.0] + [0.0] * VECTOR_DIMENSIONS
        return [mock_vector.copy() for _ in texts]

    if settings.embedding_provider == "local":
        model = get_local_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vectors.tolist()

    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing. Configure it in your .env file."
        )

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]
