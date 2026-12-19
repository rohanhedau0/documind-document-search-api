from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from app.config import settings
from app.routes.ask import router as ask_router
from app.routes.auth import router as auth_router
from app.routes.documents import router as documents_router
from app.routes.search import router as search_router
from app.services.embeddings import get_local_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.embedding_provider == "local":
        get_local_model()
    yield


app = FastAPI(
    title="DocuMind API",
    description="Upload, search, and ask questions about PDF documents.",
    version="0.2.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/app", include_in_schema=False)
def web_app():
    return FileResponse(STATIC_DIR / "index.html")


app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(search_router)
app.include_router(ask_router)


@app.get("/")
async def root():
    return {
        "service": "DocuMind",
        "version": "0.2.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}