from fastapi import FastAPI
from app.routes.search import router as search_router
from app.routes.documents import router as documents_router
from app.routes.ask import router as ask_router

app = FastAPI(
    title="DocuMind API",
    description="Upload, search, and ask questions about PDF documents.",
    version="0.1.0",
)

app.include_router(documents_router)
app.include_router(search_router)
app.include_router(ask_router)

@app.get("/")
async def root():
    return {
        "service": "DocuMind",
        "version": "0.1.0",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}