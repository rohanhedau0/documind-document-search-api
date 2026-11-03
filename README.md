# DocuMind — Document Search API

**AI-powered PDF semantic search and evidence-grounded question answering using FastAPI, PostgreSQL, pgvector, and Sentence Transformers.**

DocuMind is a Python REST API that enables users to upload PDF documents, search their contents using natural-language queries, and extract answers supported by relevant document passages.

The project demonstrates backend API development, document processing, vector embeddings, similarity search, and retrieval-based question answering.

## Key Features

- **PDF ingestion:** Upload PDFs and automatically extract their text.
- **Intelligent chunking:** Split extracted text into overlapping chunks for improved retrieval.
- **Semantic search:** Find relevant passages based on meaning rather than exact keyword matching.
- **Local embeddings:** Generate 384-dimensional vectors using `all-MiniLM-L6-v2`.
- **Vector database:** Store and search embeddings using PostgreSQL and pgvector.
- **Document-specific queries:** Search or ask questions within a selected document.
- **Extractive question answering:** Return relevant passages grounded in uploaded documents.
- **Evidence references:** Include document filenames, page numbers, and chunk information.
- **Insufficient-evidence handling:** Abstain when the available content does not meet the relevance threshold.
- **Interactive API documentation:** Test endpoints through FastAPI's Swagger UI.

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Web Framework | FastAPI |
| Database | PostgreSQL (Neon) |
| Vector Similarity Search | pgvector |
| ORM | SQLAlchemy |
| Database Migrations | Alembic |
| Embedding Model | Sentence Transformers (`all-MiniLM-L6-v2`) |
| PDF Processing | Text extraction and chunking |
| Testing | pytest |
| API Documentation | OpenAPI / Swagger UI |

## System Architecture

```text
                PDF Document
                     |
                     v
              FastAPI Upload
                     |
                     v
              Text Extraction
                     |
                     v
             Overlapping Chunks
                     |
                     v
          Sentence Transformers
                     |
                     v
            Vector Embeddings
                     |
                     v
           PostgreSQL + pgvector
                     |
          +----------+----------+
          |                     |
          v                     v
    Semantic Search      Question Answering
          |                     |
          v                     v
    Ranked Passages       Evidence Selection
          |                     |
          v                     v
    Search Results        Extractive Answer
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/v1/documents` | Upload and process a PDF document |
| `POST` | `/v1/search` | Retrieve semantically relevant document chunks |
| `POST` | `/v1/ask` | Answer questions using document evidence |

### 1. Upload a PDF

**Endpoint:** `POST /v1/documents`

Upload a PDF using multipart form data.

The API processes the document and returns document information, including an identifier that can be used for subsequent searches.

### 2. Semantic Search

**Endpoint:** `POST /v1/search`

Example request:

```json
{
  "query": "GPU memory specifications",
  "limit": 5
}
```

An optional `document_id` can restrict results to a specific uploaded document.

The API returns matching document passages and associated source metadata.

### 3. Document Question Answering

**Endpoint:** `POST /v1/ask`

Example request:

```json
{
  "question": "What GPU does this system use?",
  "limit": 5,
  "document_id": "c2061e97-85bf-4511-9535-778556647cab"
}
```

Example response excerpt:

```json
{
  "answer": "CUDA Device Vendor NVIDIA Corporation Device Name NVIDIA GeForce RTX 4050 Laptop GPU Compute Units 20 Maximum Frequency 2055 MHz Device Memory 6.00 GB GPU"
}
```

The complete response also includes supporting source information.

When sufficient supporting evidence cannot be identified, the API returns an abstention message instead of inventing an answer.

*Note: The document ID above is an example from a local test. Replace it with an ID returned by your own upload.*

## Getting Started

### Prerequisites

- Python 3.13 or a compatible Python version
- PostgreSQL database with the pgvector extension
- Git
- Internet access for the initial embedding model download

### 1. Clone the Repository

```powershell
git clone https://github.com/rohanhedau0/documind-document-search-api.git
cd documind-document-search-api
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Example:

```dotenv
DATABASE_URL=postgresql+psycopg://USERNAME:PASSWORD@HOST/DATABASE?sslmode=require
EMBEDDING_PROVIDER=local
```

Replace the placeholder database URL with your own PostgreSQL connection string.

**Security:** Never commit `.env`, database passwords, or API keys to GitHub.

### 5. Apply Database Migrations

```powershell
python -m alembic upgrade head
```

Ensure the database connection is configured correctly and pgvector is available.

### 6. Start the API

```powershell
python -m uvicorn app.main:app --reload
```

Open the interactive API documentation:

**http://127.0.0.1:8000/docs**

The first embedding request may take longer while the model is downloaded and initialized.

## Project Structure

```text
documind-document-search-api/
├── app/
│   ├── routes/
│   │   ├── ask.py
│   │   ├── documents.py
│   │   └── search.py
│   ├── services/
│   │   ├── chunker.py
│   │   ├── chunk_storage.py
│   │   ├── embeddings.py
│   │   ├── ingestion.py
│   │   ├── pdf_extractor.py
│   │   └── processing.py
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   └── models.py
├── migrations/
│   └── versions/
├── tests/
├── .env.example
├── .gitignore
├── alembic.ini
├── requirements.txt
└── README.md
```

## Testing

Run the automated test suite:

```powershell
python -m pytest -q
```

The project includes tests covering document processing, chunking, embeddings, semantic search, and question answering.

Manual API checks have also been performed using Swagger UI, including successful factual retrieval and abstention for unavailable information.

## Current Limitations

- Text-based PDFs are supported; scanned PDFs may require OCR.
- Complex tables can lose row or column structure during text extraction.
- Question answering is extractive, not generative.
- A single selected passage may not fully answer questions requiring multiple sources.
- Relevance thresholds and answer selection are heuristic, so accuracy is not guaranteed.
- Production-grade authentication, rate limiting, and deployment hardening are outside the current MVP scope.

## Future Improvements

- OCR support for scanned PDFs
- Improved extraction of structured tables
- Multi-passage question answering
- Stronger evidence reranking and answer validation
- Authentication and per-user document access
- Rate limiting and production deployment
- Automated evaluation across more document types

## Project Purpose

DocuMind was developed as a backend-focused portfolio project to demonstrate:

- REST API design with FastAPI
- Relational database modeling and migrations
- Vector database integration
- Local machine-learning inference
- PDF ingestion pipelines
- Semantic information retrieval
- Evidence-grounded question answering
- Automated backend testing

The goal is to provide a practical foundation for building document intelligence and retrieval-based applications.