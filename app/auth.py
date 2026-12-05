import hashlib
import secrets
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

from fastapi import Cookie, Depends, HTTPException, Request
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import AuthSession, User

COOKIE = "documind_session"
SESSION_TTL_DAYS = 7

_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def check_rate_limit(key: str, max_requests: int = 10, window_seconds: int = 60) -> None:
    """Simple sliding-window in-memory rate limiter for auth endpoints."""
    if settings.environment == "test":
        return
    now = time.monotonic()
    bucket = _rate_buckets[key]
    while bucket and bucket[0] <= now - window_seconds:
        bucket.popleft()
    if len(bucket) >= max_requests:
        raise HTTPException(429, "Too many attempts. Please try again shortly.")
    bucket.append(now)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def prune_expired_sessions(db: Session) -> None:
    db.execute(
        delete(AuthSession).where(AuthSession.expires_at <= datetime.now(timezone.utc))
    )


def create_session(db: Session, user: User) -> str:
    prune_expired_sessions(db)
    token = secrets.token_urlsafe(48)
    db.add(
        AuthSession(
            token_hash=hash_token(token),
            user_id=user.id,
            expires_at=datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS),
        )
    )
    db.commit()
    return token


def revoke_all_user_sessions(db: Session, user_id) -> None:
    db.execute(delete(AuthSession).where(AuthSession.user_id == user_id))
    db.commit()


def verify_same_origin(request: Request) -> None:
    """Protect cookie-authenticated state-changing endpoints against CSRF."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    origin = request.headers.get("origin")
    if not origin:
        return  # Non-browser API clients (curl, pytest TestClient) omit Origin
    allowed = {o.strip() for o in settings.allowed_origins.split(",") if o.strip()}
    base = str(request.base_url).rstrip("/")
    allowed.add(base)
    if origin.rstrip("/") not in allowed:
        raise HTTPException(403, "Cross-origin request blocked")


def current_user(
    request: Request,
    session: str | None = Cookie(default=None, alias=COOKIE),
    db: Session = Depends(get_db),
) -> User:
    verify_same_origin(request)
    if not session:
        raise HTTPException(401, "Sign in required")
    record = db.get(AuthSession, hash_token(session))
    if not record:
        raise HTTPException(401, "Session expired or invalid")
    expires_at = record.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at <= datetime.now(timezone.utc):
        db.delete(record)
        db.commit()
        raise HTTPException(401, "Session expired or invalid")
    user = db.get(User, record.user_id)
    if not user:
        raise HTTPException(401, "Account not found")
    return user