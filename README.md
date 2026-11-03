# DocuMind — Document Search API

A document intelligence REST API that lets users upload PDF files, perform semantic searches, and ask questions grounded in document content.

Built with **FastAPI, PostgreSQL, pgvector, SQLAlchemy, and Sentence Transformers**.

## Features

- PDF upload and text extraction
- Automatic text chunking with overlapping segments
- Local sentence embeddings using `all-MiniLM-L6-v2`
- Vector similarity search powered by PostgreSQL and pgvector
- Extractive question answering with source references
- Document-specific search and question answering
- Abstention when sufficient supporting evidence is unavailable
- Interactive API documentation using Swagger UI

## Tech Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| Database | PostgreSQL (Neon) |
| Vector Search | pgvector |
| ORM | SQLAlchemy |
| Migrations | Alembic |
| Embeddings | Sentence Transformers |
| PDF Processing | PDF text extraction |
| Testing | pytest |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/v1/documents` | Upload and process a PDF |
| POST | `/v1/search` | Search document content semantically |
| POST | `/v1/ask` | Answer questions using document evidence |

## Example: Semantic Search

```json
{
  "query": "GPU memory specifications",
  "limit": 5
}
```

## Example: Document Question Answering

Request:

```json
{
  "question": "What GPU does this system use?",
  "limit": 5,
  "document_id": "c2061e97-85bf-4511-9535-778556647cab"
}
```

Example answer excerpt:

```json
{
  "answer": "CUDA Device Vendor NVIDIA Corporation Device Name NVIDIA GeForce RTX 4050 Laptop GPU Compute Units 20 Maximum Frequency 2055 MHz Device Memory 6.00 GB GPU"
}
```

The actual API response also includes retrieved source information.

## How It Works

1. A user uploads a PDF.
2. The API extracts text and divides it into overlapping chunks.
3. A local embedding model converts chunks into vectors.
4. PostgreSQL stores the document metadata, chunks, and embeddings.
5. Semantic search retrieves relevant chunks using vector similarity.
6. Extractive question answering selects supporting passages and returns an answer.

## Running Locally

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies from the project's requirements file.
4. Configure database credentials and embedding settings in `.env`.
5. Apply Alembic database migrations.
6. Start the API:

```bash
python -m uvicorn app.main:app --reload
```

7. Open Swagger UI at `http://127.0.0.1:8000/docs`.

## Testing

```bash
python -m pytest -q
```

## Current Limitations

- Supports text-based PDFs; scanned documents may require OCR.
- Uses extractive answers rather than generated natural-language summaries.
- Complex PDF tables may lose formatting during text extraction.
- Answer selection may miss information spread across multiple passages.
- Semantic relevance checks are heuristic and do not guarantee answer correctness.

## Project Purpose

DocuMind demonstrates practical backend engineering, vector databases, document processing, semantic retrieval, REST API design, and evidence-grounded question answering.