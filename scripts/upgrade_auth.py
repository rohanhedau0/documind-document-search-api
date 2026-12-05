"""One-time additive database migration. Back up your database first."""
from sqlalchemy import text
from app.database import engine

with engine.begin() as conn:
    conn.execute(text("ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash VARCHAR(255)"))
    conn.execute(text("CREATE TABLE IF NOT EXISTS auth_sessions (token_hash VARCHAR(64) PRIMARY KEY, user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE, expires_at TIMESTAMPTZ NOT NULL)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_auth_sessions_user_id ON auth_sessions(user_id)"))
    conn.execute(text("CREATE TABLE IF NOT EXISTS question_history (id UUID PRIMARY KEY, user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE, document_id UUID REFERENCES documents(id) ON DELETE CASCADE, question TEXT NOT NULL, answer TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now())"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_question_history_user_id ON question_history(user_id)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS ix_question_history_document_id ON question_history(document_id)"))
print("Auth schema ready. Existing users without password hashes must register a new account or be migrated separately.")
