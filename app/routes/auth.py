import re

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Response
from pwdlib import PasswordHash
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import (
    COOKIE,
    SESSION_TTL_DAYS,
    check_rate_limit,
    create_session,
    current_user,
    hash_token,
    revoke_all_user_sessions,
)
from app.config import settings
from app.database import get_db
from app.models import AuthSession, User

router = APIRouter(prefix="/auth", tags=["authentication"])
password_hash = PasswordHash.recommended()


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=10, max_length=128)


def _validate_password_strength(password: str) -> None:
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise HTTPException(
            422,
            "Password must include at least one letter and one number.",
        )


def set_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        COOKIE,
        token,
        httponly=True,
        secure=(settings.environment == "production"),
        samesite="lax",
        max_age=SESSION_TTL_DAYS * 86400,
        path="/",
    )


@router.post("/register", status_code=201)
def register(
    data: Credentials,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(f"register:{client_ip}", max_requests=5, window_seconds=60)

    email = data.email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(422, "Invalid email")
    _validate_password_strength(data.password)

    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "Account already exists")

    user = User(email=email, password_hash=password_hash.hash(data.password))
    db.add(user)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise HTTPException(409, "Unable to create account")
    db.refresh(user)
    set_cookie(response, create_session(db, user))
    return {"id": str(user.id), "email": user.email}


@router.post("/login")
def login(
    data: Credentials,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(f"login:{client_ip}", max_requests=10, window_seconds=60)

    user = db.scalar(select(User).where(User.email == data.email.strip().lower()))
    if not user or not password_hash.verify(data.password, user.password_hash):
        raise HTTPException(401, "Invalid email or password")
    set_cookie(response, create_session(db, user))
    return {"id": str(user.id), "email": user.email}


@router.get("/me")
def me(user: User = Depends(current_user)):
    return {"id": str(user.id), "email": user.email}


@router.post("/logout")
def logout(
    response: Response,
    session: str | None = Cookie(default=None, alias=COOKIE),
    db: Session = Depends(get_db),
):
    if session:
        record = db.get(AuthSession, hash_token(session))
        if record:
            db.delete(record)
            db.commit()
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.post("/logout-all")
def logout_all(
    response: Response,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    revoke_all_user_sessions(db, user.id)
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}