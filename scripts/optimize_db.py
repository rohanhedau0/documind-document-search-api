"""One-time database index optimization script for PostgreSQL + pgvector."""
from sqlalchemy import text

from app.database import engine

INDEX_STATEMENTS = [
    "CREATE INDEX IF NOT EXISTS ix_documents_owner_created ON documents (owner_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_document_chunks_doc_page_chunk ON document_chunks (document_id, page_number, chunk_index)",
    "CREATE INDEX IF NOT EXISTS ix_auth_sessions_expires_at ON auth_sessions (expires_at)",
    "CREATE INDEX IF NOT EXISTS ix_question_history_user_doc_created ON question_history (user_id, document_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)",
    "ANALYZE documents",
    "ANALYZE document_chunks",
    "ANALYZE auth_sessions",
    "ANALYZE question_history",
]

with engine.begin() as conn:
    for stmt in INDEX_STATEMENTS:
        conn.execute(text(stmt))
        print("Applied:", stmt)

print("Database optimization complete.")