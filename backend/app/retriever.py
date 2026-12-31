"""Hybrid BM25 + Character N-Gram Cosine Retriever & SQLite Document Store."""

from __future__ import annotations

from contextlib import closing
import math
import sqlite3
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .text_utils import PageChunk, detect_language, normalize_text, tokenize


@dataclass
class DocumentRecord:
    id: str
    title: str
    filename: str
    language: str
    page_count: int
    chunk_count: int
    created_at: str


@dataclass
class RetrievalHit:
    chunk_id: str
    document_id: str
    document_title: str
    filename: str
    page_number: int
    chunk_index: int
    content: str
    bm25_score: float
    ngram_score: float
    score: float


def _char_ngrams(text: str, n: int = 3) -> Counter[str]:
    norm = normalize_text(text)
    if len(norm) < n:
        return Counter([norm]) if norm else Counter()
    return Counter(norm[i : i + n] for i in range(len(norm) - n + 1))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    mag_a = math.sqrt(sum(v * v for v in a.values()))
    mag_b = math.sqrt(sum(v * v for v in b.values()))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


class RagStore:
    """SQLite-backed document & chunk store with offline hybrid retrieval (BM25 + char n-gram cosine)."""

    def __init__(self, db_path: str | Path = "data/arabic_rag.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        language TEXT NOT NULL,
                        page_count INTEGER NOT NULL,
                        chunk_count INTEGER NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS chunks (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        page_number INTEGER NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                    );
                    """
                )

    def add_document(self, title: str, filename: str, chunks: list[PageChunk]) -> DocumentRecord:
        if not chunks:
            raise ValueError("Document contains no extractable text.")
        doc_id = str(uuid.uuid4())[:12]
        full_sample = " ".join(c.content for c in chunks[:5])
        lang = detect_language(full_sample)
        page_count = max(c.page_number for c in chunks)
        created_at = datetime.now(timezone.utc).isoformat()

        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO documents (id, title, filename, language, page_count, chunk_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (doc_id, title.strip() or filename, filename, lang, page_count, len(chunks), created_at),
                )
                conn.executemany(
                    """
                    INSERT INTO chunks (id, document_id, page_number, chunk_index, content)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [(f"{doc_id}-{c.chunk_index}", doc_id, c.page_number, c.chunk_index, c.content) for c in chunks],
                )

        return DocumentRecord(
            id=doc_id,
            title=title.strip() or filename,
            filename=filename,
            language=lang,
            page_count=page_count,
            chunk_count=len(chunks),
            created_at=created_at,
        )

    def list_documents(self) -> list[DocumentRecord]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, title, filename, language, page_count, chunk_count, created_at FROM documents ORDER BY created_at DESC"
            ).fetchall()
        return [DocumentRecord(**dict(r)) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
                return cur.rowcount > 0

    def search(
        self,
        query: str,
        top_k: int = 4,
        document_id: str | None = None,
    ) -> list[RetrievalHit]:
        q_tokens = tokenize(query)
        q_ngrams = _char_ngrams(query, n=3)
        if not q_tokens and not q_ngrams:
            return []

        with closing(self._connect()) as conn:
            if document_id:
                rows = conn.execute(
                    """
                    SELECT c.id, c.document_id, d.title AS document_title, d.filename,
                           c.page_number, c.chunk_index, c.content
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE c.document_id = ?
                    """,
                    (document_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id, c.document_id, d.title AS document_title, d.filename,
                           c.page_number, c.chunk_index, c.content
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    """
                ).fetchall()

        if not rows:
            return []

        docs_tokens = [tokenize(r["content"]) for r in rows]
        n_docs = len(docs_tokens)
        avgdl = sum(len(t) for t in docs_tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for tok in set(toks):
                df[tok] += 1

        k1 = 1.5
        b = 0.45
        raw_bm25: list[float] = []
        ngram_scores: list[float] = []
        bigram_scores: list[float] = []
        q_bigrams = [
            f"{q_tokens[i]} {q_tokens[i + 1]}"
            for i in range(len(q_tokens) - 1)
        ]

        # Precompute IDF per unique query token so rare topic words (e.g. "التعليم", "RMAN", "VLAN")
        # outweigh repeated boilerplate terms (e.g. "مادة", "حق", "لكل", "مواطن").
        q_unique = list(dict.fromkeys(q_tokens))
        q_idf = {
            qt: math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
            for qt in q_unique
        }
        total_q_idf = sum(q_idf.values()) or 1.0
        idf_coverages: list[float] = []

        for r, toks in zip(rows, docs_tokens):
            tf = Counter(toks)
            dl = len(toks) or 1
            bm25 = 0.0
            for qt in q_tokens:
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                idf = q_idf[qt]
                denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl))
                bm25 += idf * (freq * (k1 + 1.0)) / denom
            raw_bm25.append(bm25)
            matched_idf = sum(q_idf[qt] for qt in q_unique if tf.get(qt, 0) > 0)
            idf_coverages.append(matched_idf / total_q_idf)
            ngram_scores.append(_cosine(q_ngrams, _char_ngrams(r["content"], n=3)))
            if q_bigrams:
                doc_bigrams = {
                    f"{toks[i]} {toks[i + 1]}"
                    for i in range(len(toks) - 1)
                }
                hits_bg = sum(1 for bg in q_bigrams if bg in doc_bigrams)
                bigram_scores.append(hits_bg / len(q_bigrams))
            else:
                bigram_scores.append(0.0)

        max_bm25 = max(raw_bm25) if raw_bm25 else 0.0
        hits: list[RetrievalHit] = []
        for r, bm25, ng, bg, cov in zip(rows, raw_bm25, ngram_scores, bigram_scores, idf_coverages):
            norm_bm25 = (bm25 / max_bm25) if max_bm25 > 0 else 0.0
            # Blend BM25, IDF-weighted term coverage, char n-gram cosine, and adjacent bigram phrase boost
            combined = (0.40 * norm_bm25 + 0.30 * cov + 0.18 * ng + 0.12 * bg) if max_bm25 > 0 else ng * 0.4
            hits.append(
                RetrievalHit(
                    chunk_id=r["id"],
                    document_id=r["document_id"],
                    document_title=r["document_title"],
                    filename=r["filename"],
                    page_number=r["page_number"],
                    chunk_index=r["chunk_index"],
                    content=r["content"],
                    bm25_score=round(bm25, 4),
                    ngram_score=round(ng, 4),
                    score=round(combined, 4),
                )
            )

        hits.sort(key=lambda h: (-h.score, -h.bm25_score, h.page_number))
        return hits[:top_k]
