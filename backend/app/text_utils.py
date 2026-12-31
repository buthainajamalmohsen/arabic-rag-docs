"""Arabic & English text normalization, tokenization, and page-preserving chunking."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass

_AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_AR_PRES_FORMS = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
_AR_PUNCT_RE = re.compile(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4]+")
_PUNCT_RE = re.compile(r"[^\w\u0600-\u06FF\s]+", re.UNICODE)
_LEADING_LIST_NUM = re.compile(r"^\s*\d{1,3}\s*[.)\-–:]\s+")
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:\)\s*)?(?:المادة|مادة|article|section)\s*[\(\s]*\d+",
    re.IGNORECASE,
)
_FIX_ARTICLE_HEADER_RE = re.compile(r"\)\s*(المادة|مادة)\s*\(\s*(\d+)\s*")

STOPWORDS: set[str] = {
    # English
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "at", "for", "with", "by", "from", "as", "and", "or", "if",
    "it", "this", "that", "these", "those", "what", "which", "who", "how",
    "when", "where", "why", "can", "could", "would", "should", "do", "does",
    "did", "about", "into", "their", "there", "have", "has", "had", "my",
    "me", "i", "we", "you", "your", "our", "they", "them",
    # Arabic (normalized)
    "في", "من", "الي", "على", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "ما", "ماذا", "من", "هل", "كيف", "متي", "اين",
    "لماذا", "كم", "او", "و", "ثم", "لكن", "ان", "أن", "كان", "كانت",
    "يكون", "تكون", "هو", "هي", "هم", "هن", "انا", "نحن", "انت", "لي",
    "لها", "له", "لهم", "كل", "بعض", "غير", "عند", "بين", "قد", "لقد",
    "تم", "شو", "ايش", "بدي", "عطيني", "اعطيني",
}


def detect_language(text: str) -> str:
    return "ar" if re.search(r"[\u0600-\u06FF]", text or "") else "en"


def strip_arabic_proclitic(token: str) -> str:
    if not re.fullmatch(r"[\u0600-\u06FF]{4,}", token):
        return token
    if token.startswith("لل"):
        return "ال" + token[2:]
    if len(token) >= 5 and token[0] in "وبلفك" and token[1:3] == "ال":
        return token[1:]
    if len(token) >= 5 and token[0] in "وبلفك":
        return token[1:]
    return token


def _swap_parens(token: str) -> str:
    return token.translate(str.maketrans("()[]{}", ")(][}{"))


def fix_arabic_pdf_line(raw_line: str) -> str:
    """Normalize Arabic Presentation Forms (NFKC) and reverse word order for visual-LTR Arabic PDFs."""
    if not raw_line:
        return ""
    has_pres = len(_AR_PRES_FORMS.findall(raw_line)) >= 3
    normalized = unicodedata.normalize("NFKC", raw_line)
    normalized = re.sub(r"[ \t]+", " ", normalized).strip()
    if not has_pres or not normalized:
        return normalized
    # Visual-order Arabic PDFs emit words left-to-right and mirror brackets
    tokens = [_swap_parens(tok) for tok in normalized.split(" ")]
    tokens.reverse()
    fixed = " ".join(tokens)
    fixed = _FIX_ARTICLE_HEADER_RE.sub(r"\1 (\2) ", fixed).strip()
    return re.sub(r"\s+", " ", fixed)


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = _AR_DIACRITICS.sub("", s)
    s = _AR_PUNCT_RE.sub(" ", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = s.replace("ة", "ه").replace("ى", "ي")
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    # Strip leading list numbering like "1. ما رقم المادة..." so "1" doesn't skew BM25
    cleaned = _LEADING_LIST_NUM.sub("", text or "")
    norm = normalize_text(cleaned)
    if not norm:
        return []
    tokens: list[str] = []
    for raw in norm.split():
        if not raw or (len(raw) == 1 and not raw.isdigit()):
            continue
        stripped = strip_arabic_proclitic(raw)
        # Strip leading definite article "ال" for better Arabic stem matching
        stem = stripped[2:] if re.fullmatch(r"ال[\u0600-\u06FF]{3,}", stripped) else stripped
        if remove_stopwords and (raw in STOPWORDS or stripped in STOPWORDS):
            continue
        tokens.append(stem)
    return tokens


@dataclass
class PageChunk:
    page_number: int
    chunk_index: int
    content: str
    char_count: int


def extract_pages_from_bytes(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF, TXT, or Markdown uploads."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support requires 'pypdf'. Install requirements.txt.") from exc
        reader = PdfReader(io.BytesIO(data))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue
            fixed_lines = [fix_arabic_pdf_line(line) for line in raw_text.splitlines()]
            text = "\n".join(line for line in fixed_lines if line).strip()
            if text:
                pages.append((idx, text))
        return pages

    # Plain text / Markdown: split on form-feed or "---page---" marker if present
    decoded = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    raw_pages = re.split(r"\f|\n-{3,}\s*page\s*-{3,}\n", decoded, flags=re.IGNORECASE)
    pages = []
    for idx, chunk in enumerate(raw_pages, start=1):
        cleaned = chunk.strip()
        if cleaned:
            pages.append((idx, cleaned))
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 520,
    overlap: int = 80,
) -> list[PageChunk]:
    """Split each page into chunks respecting article/section boundaries and keeping exact page numbers."""
    chunks: list[PageChunk] = []
    global_idx = 0

    for page_num, text in pages:
        cleaned = re.sub(r"[ \t]+", " ", text).strip()
        if not cleaned:
            continue

        # Normalize inverted visual-order article headers if present
        cleaned = _FIX_ARTICLE_HEADER_RE.sub(r"\1 (\2) ", cleaned)

        # First split by structural section/article headings so distinct articles never mix in one chunk
        raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        has_headings = any(_SECTION_HEADING_RE.match(ln) for ln in raw_lines)

        if has_headings:
            sections: list[str] = []
            cur_lines: list[str] = []
            for ln in raw_lines:
                if _SECTION_HEADING_RE.match(ln) and cur_lines:
                    sections.append("\n".join(cur_lines).strip())
                    cur_lines = [ln]
                else:
                    cur_lines.append(ln)
            if cur_lines:
                sections.append("\n".join(cur_lines).strip())
        else:
            sections = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]

        buf = ""

        def flush(content: str) -> None:
            nonlocal global_idx
            c = content.strip()
            if c:
                chunks.append(PageChunk(page_number=page_num, chunk_index=global_idx, content=c, char_count=len(c)))
                global_idx += 1

        for para in sections:
            is_heading_block = _SECTION_HEADING_RE.match(para) is not None
            if is_heading_block:
                if buf:
                    flush(buf)
                    buf = ""
                if len(para) <= chunk_size * 1.6:
                    flush(para)
                else:
                    start = 0
                    while start < len(para):
                        end = min(len(para), start + chunk_size)
                        flush(para[start:end])
                        if end == len(para):
                            break
                        start = max(start + 1, end - overlap)
                continue

            if len(para) <= chunk_size:
                candidate = f"{buf}\n{para}".strip() if buf else para
                if len(candidate) <= chunk_size:
                    buf = candidate
                else:
                    flush(buf)
                    tail = buf[-overlap:].strip() if overlap and len(buf) > overlap else ""
                    buf = f"{tail} {para}".strip() if tail else para
            else:
                if buf:
                    flush(buf)
                    buf = ""
                start = 0
                while start < len(para):
                    end = min(len(para), start + chunk_size)
                    flush(para[start:end])
                    if end == len(para):
                        break
                    start = max(start + 1, end - overlap)

        if buf:
            flush(buf)

    return chunks
