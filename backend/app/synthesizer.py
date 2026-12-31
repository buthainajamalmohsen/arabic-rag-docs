"""Grounded answer synthesizer (optional Groq / OpenAI LLM with strict offline extractive fallback)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import httpx

from .retriever import RetrievalHit
from .text_utils import detect_language, tokenize

MIN_CONFIDENCE_BM25 = 0.50
MIN_CONFIDENCE_NGRAM = 0.30


@dataclass
class Citation:
    document_id: str
    document_title: str
    filename: str
    page_number: int
    quote: str
    score: float


@dataclass
class AnswerPayload:
    answer: str
    language: str
    grounded: bool
    refused: bool
    mode: str  # "llm-groq" | "extractive-local" | "refusal"
    confidence: float
    citations: list[Citation]


_ARTICLE_HEAD_RE = re.compile(r"^\s*(?:المادة|مادة|article|section)\s*[\(\s]*\d+", re.IGNORECASE)


def _pick_best_sentences(query: str, text: str, max_sentences: int = 3) -> str:
    q_set = set(tokenize(query))
    parts = [p.strip() for p in re.split(r"(?<=[.!?؟])\s+|\n+", text) if p.strip()]
    if not parts:
        return text[:420].strip()

    # If the chunk starts with an article/section heading (e.g. "مادة (24)"),
    # always preserve the heading so the answer is never detached from its article number.
    if _ARTICLE_HEAD_RE.match(parts[0]):
        return re.sub(r"\s+", " ", text).strip()[:560]

    scored = []
    for idx, sent in enumerate(parts):
        s_set = set(tokenize(sent))
        overlap = len(q_set & s_set)
        scored.append((overlap, -idx, sent))
    scored.sort(reverse=True)
    chosen = [s for _, _, s in sorted(scored[:max_sentences], key=lambda x: -x[1])]
    return " ".join(chosen)[:560].strip()


def _refusal_message(lang: str) -> str:
    if lang == "ar":
        return (
            "لا أملك معلومات كافية في المستندات المرفوعة للإجابة عن هذا السؤال ولا أخترع إجابات. "
            "يرجى رفع المستند المناسب أو إعادة صياغة السؤال ضمن محتوى الملفات المفهرسة."
        )
    return (
        "I don't have enough information in the uploaded documents to answer that question. "
        "Please upload the relevant document or rephrase your question based on the indexed files."
    )


def _try_groq_synthesis(query: str, hits: list[RetrievalHit], lang: str) -> str | None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    context = "\n\n".join(
        f"[Source {i} | {h.document_title} | Page {h.page_number}]\n{h.content}"
        for i, h in enumerate(hits, start=1)
    )
    system = (
        "You are ArabicRAG Docs, a strictly grounded enterprise assistant. "
        "Answer ONLY from the provided sources and cite page numbers like [Page X]. "
        "If the sources do not contain the answer, say clearly that you don't have that information. "
        f"Respond in {'Arabic' if lang == 'ar' else 'English'}."
    )
    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {query}"},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return (data["choices"][0]["message"]["content"] or "").strip() or None
    except Exception:
        return None


def synthesize_answer(query: str, hits: list[RetrievalHit]) -> AnswerPayload:
    lang = detect_language(query)
    if not hits:
        return AnswerPayload(
            answer=_refusal_message(lang),
            language=lang,
            grounded=False,
            refused=True,
            mode="refusal",
            confidence=0.0,
            citations=[],
        )

    top = hits[0]
    if top.bm25_score < MIN_CONFIDENCE_BM25 and top.ngram_score < MIN_CONFIDENCE_NGRAM:
        return AnswerPayload(
            answer=_refusal_message(lang),
            language=lang,
            grounded=False,
            refused=True,
            mode="refusal",
            confidence=round(top.ngram_score, 3),
            citations=[],
        )

    citations = [
        Citation(
            document_id=h.document_id,
            document_title=h.document_title,
            filename=h.filename,
            page_number=h.page_number,
            quote=h.content[:320].strip() + ("…" if len(h.content) > 320 else ""),
            score=h.score,
        )
        for h in hits
        if h.score >= 0.25 or h is top
    ]

    llm_answer = _try_groq_synthesis(query, hits, lang)
    if llm_answer:
        return AnswerPayload(
            answer=llm_answer,
            language=lang,
            grounded=True,
            refused=False,
            mode="llm-groq",
            confidence=round(min(0.99, top.score), 3),
            citations=citations,
        )

    # Zero-hallucination local extractive answer
    extract = _pick_best_sentences(query, top.content, max_sentences=3)
    if lang == "ar":
        answer = f"{extract} [صفحة {top.page_number} — {top.document_title}]"
    else:
        answer = f"{extract} [Page {top.page_number} — {top.document_title}]"

    return AnswerPayload(
        answer=answer,
        language=lang,
        grounded=True,
        refused=False,
        mode="extractive-local",
        confidence=round(min(0.99, top.score), 3),
        citations=citations,
    )
