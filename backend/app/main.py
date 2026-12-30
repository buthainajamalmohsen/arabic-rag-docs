"""ArabicRAG Docs — FastAPI REST API."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .retriever import RagStore
from .synthesizer import synthesize_answer
from .text_utils import chunk_pages, extract_pages_from_bytes

DB_PATH = os.getenv("ARABIC_RAG_DB", "data/arabic_rag.db")
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

store = RagStore(DB_PATH)


def _seed_sample_docs_if_empty() -> None:
    if store.list_documents() or not SAMPLE_DIR.exists():
        return
    for sample in sorted(SAMPLE_DIR.glob("*.md")):
        pages = extract_pages_from_bytes(sample.name, sample.read_bytes())
        chunks = chunk_pages(pages)
        title = sample.stem.replace("_", " ").title()
        store.add_document(title=title, filename=sample.name, chunks=chunks)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _seed_sample_docs_if_empty()
    yield


app = FastAPI(
    title="ArabicRAG Docs API",
    version="0.1.0",
    description="Grounded bilingual (Arabic / English) document RAG with page-level citations and strict refusals.",
    lifespan=lifespan,
)

allowed_origins = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=600)
    document_id: Optional[str] = None
    top_k: int = Field(default=4, ge=1, le=8)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": "llm-groq" if os.getenv("GROQ_API_KEY") else "extractive-local",
        "documents": len(store.list_documents()),
    }


@app.get("/api/documents")
def list_documents():
    return {
        "documents": [
            {
                "id": d.id,
                "title": d.title,
                "filename": d.filename,
                "language": d.language,
                "page_count": d.page_count,
                "chunk_count": d.chunk_count,
                "created_at": d.created_at,
            }
            for d in store.list_documents()
        ]
    }


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
):
    filename = file.filename or "document.txt"
    if not filename.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(status_code=400, detail="Only .pdf, .txt, and .md files are supported.")

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")

    try:
        pages = extract_pages_from_bytes(filename, data)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse document: {exc}") from exc

    chunks = chunk_pages(pages)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text found in document.")

    doc = store.add_document(title=title or Path(filename).stem, filename=filename, chunks=chunks)
    return {
        "document": {
            "id": doc.id,
            "title": doc.title,
            "filename": doc.filename,
            "language": doc.language,
            "page_count": doc.page_count,
            "chunk_count": doc.chunk_count,
            "created_at": doc.created_at,
        }
    }


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if not store.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "id": doc_id}


@app.post("/api/chat")
def chat(req: ChatRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    hits = store.search(query, top_k=req.top_k, document_id=req.document_id)
    result = synthesize_answer(query, hits)
    return {
        "answer": result.answer,
        "language": result.language,
        "grounded": result.grounded,
        "refused": result.refused,
        "mode": result.mode,
        "confidence": result.confidence,
        "citations": [
            {
                "document_id": c.document_id,
                "document_title": c.document_title,
                "filename": c.filename,
                "page_number": c.page_number,
                "quote": c.quote,
                "score": c.score,
            }
            for c in result.citations
        ],
    }
