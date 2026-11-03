import re
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Document, DocumentChunk
from app.services.embeddings import embed_texts


router = APIRouter(prefix="/v1/ask", tags=["question answering"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=5, ge=1, le=10)
    document_id: UUID | None = None


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "he", "her", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
    "ours", "she", "should", "so", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your", "yours", "document", "documents", "according",
    "based", "please", "tell", "explain", "describe", "discuss", "says",
    "say", "about", "mentioned", "mentions", "state", "states","system", "device", "laptop", "computer", "machine",
}

NAVIGATION_MARKERS = (
    "table of contents",
    "list of figures",
    "list of tables",
    "list of photographs",
    "list of illustrations",
)

PAGE_FURNITURE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z&.-]+\s+){0,3}Page\s+\d+\b",
    flags=re.IGNORECASE,
)

FIGURE_OR_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:figure|fig\.|table|plate|photo|photograph)\s+\d+(?:\.\d+)*\s*[:.-]",
    flags=re.IGNORECASE,
)


def normalize_pdf_text(text: str) -> str:
    """Normalize common PDF extraction artifacts without changing meaning."""
    text = re.sub(r"https?://\S+", " ", text or "", flags=re.IGNORECASE)
    text = PAGE_FURNITURE_RE.sub(" ", text or "")
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_navigation_chunk(text: str) -> bool:
    """Detect obvious indexes and contents pages."""
    lowered = (text or "").lower()
    if any(marker in lowered for marker in NAVIGATION_MARKERS):
        return True

    # Many PDF contents pages contain many short dotted/numbered entries.
    words = re.findall(r"\b[\w'-]+\b", lowered)
    page_number_hits = len(re.findall(r"\b\d{1,3}\s*$", lowered))
    dotted_leaders = len(re.findall(r"\.{3,}", lowered))
    return len(words) > 20 and (dotted_leaders >= 2 or page_number_hits >= 3)


def tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {
        token for token in tokens
        if len(token) > 1 and token not in STOP_WORDS
    }


def clean_sentence(sentence: str) -> str:
    sentence = normalize_pdf_text(sentence)
    sentence = sentence.strip(" \t\n-•|;")
    sentence = re.sub(r"\s+([,.;:!?])", r"\1", sentence)
    sentence = re.sub(r"([,;:])(?=\S)", r"\1 ", sentence)
    return sentence.strip()


def split_passage(text: str) -> list[str]:
    """Split prose into candidate sentences while retaining table-like chunks."""
    text = normalize_pdf_text(text)
    if not text:
        return []

    # PDF tables are often extracted as a single line without sentence punctuation.
    # Keep the full passage as a candidate as well as sentence-sized candidates.
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text)
    cleaned = [clean_sentence(sentence) for sentence in sentences]
    cleaned = [
        sentence for sentence in cleaned
        if len(sentence) >= 35
        and not FIGURE_OR_TABLE_CAPTION_RE.match(sentence)
    ]

    if len(text) >= 50 and not any(text == item for item in cleaned):
        cleaned.append(clean_sentence(text))

    return list(dict.fromkeys(item for item in cleaned if item))


def score_candidate(
    question_terms: set[str],
    candidate_terms: set[str],
    retrieval_distance: float,
) -> float:
    if not candidate_terms or not question_terms:
        return 0.0

    overlap = question_terms & candidate_terms
    if not overlap:
        return 0.0

    coverage = len(overlap) / len(question_terms)
    precision = len(overlap) / len(candidate_terms)

    retrieval_score = 1.0 - min(
        max(retrieval_distance, 0.0),
        2.0,
    ) / 2.0

    # Prioritize matching the actual question over vector distance.
    return (
        0.75 * coverage
        + 0.15 * precision
        + 0.10 * retrieval_score
    )

def extract_relevant_window(
    text: str,
    question_terms: set[str],
    window_words: int = 12,
) -> str:
    """
    Extract a compact region around question terms from flattened PDF text.

    Useful for tables/forms where PDF extraction removes row boundaries and
    turns an entire page into one long line.
    """
    text = normalize_pdf_text(text)
    words = text.split()

    if not words or not question_terms:
        return text

    matching_indexes = []

    for index, word in enumerate(words):
        normalized = re.sub(r"[^a-z0-9]", "", word.lower())
        if normalized in question_terms:
            matching_indexes.append(index)

    if not matching_indexes:
        return text

    # Prefer the densest cluster of question-term matches.
    best_start = matching_indexes[0]
    best_score = -1

    for index in matching_indexes:
        start = max(0, index - window_words)
        end = min(len(words), index + window_words + 1)

        window_terms = tokenize(" ".join(words[start:end]))
        score = len(window_terms & question_terms)

        if score > best_score:
            best_score = score
            best_start = index

    start = max(0, best_start - window_words)
    end = min(len(words), best_start + window_words + 1)

    return clean_sentence(" ".join(words[start:end]))

def is_website_navigation(text: str) -> bool:
    """Detect navigation menus in PDFs captured from web pages."""
    lowered = (text or "").lower()

    markers = (
        "top single-core results",
        "top multi-core results",
        "benchmark charts",
        "sign up log in",
        "privacy policy terms of use",
    )

    return sum(marker in lowered for marker in markers) >= 2

def build_extractive_answer(question: str, sources: list[dict]) -> str:
    """
    Build a grounded extractive answer from retrieved PDF passages.

    This is deliberately model/provider agnostic: it does not assume a
    particular thesis, topic, hardware list, or document structure.
    """
    if not sources:
        return (
            "I couldn't find relevant passages to answer this question. "
            "Try rephrasing it or searching within a specific document."
        )

    question_terms = tokenize(question)
    if not question_terms:
        return (
            "Please ask a more specific question so I can identify relevant "
            "passages in the document."
        )

    candidates: list[dict] = []
    seen: set[str] = set()

    for source_index, source in enumerate(sources):
        raw_text = source.get("text", "")
        if (
            not raw_text
            or is_navigation_chunk(raw_text)
         or is_website_navigation(raw_text)
        ):
            continue
        raw_text = extract_relevant_window(
                raw_text,
                question_terms,
             )
        try:
            distance = float(source.get("cosine_distance", 1.0))
        except (TypeError, ValueError):
            distance = 1.0

        for sentence_index, sentence in enumerate(split_passage(raw_text)):
            lowered = sentence.lower()
            if any(marker in lowered for marker in NAVIGATION_MARKERS):
                continue

            terms = tokenize(sentence)
            score = score_candidate(question_terms, terms, distance)
            if score <= 0:
                continue

            normalized = re.sub(r"\W+", " ", lowered).strip()
            if normalized in seen:
                continue
            seen.add(normalized)

            candidates.append({
                "score": score,
                "source_index": source_index,
                "sentence_index": sentence_index,
                "sentence": sentence,
                "terms": terms,
            })

    if not candidates:
        return (
            "I found related passages, but couldn't identify a clear answer "
            "from them. Try rephrasing the question or using more specific terms."
        )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    # Return the strongest evidence passage only.
    best = candidates[0]

    return best["sentence"]
    selected: list[dict] = []

    for candidate in candidates:
        duplicate = False

        for existing in selected:
            overlap = len(candidate["terms"] & existing["terms"])
            smallest = max(
                1,
                min(len(candidate["terms"]), len(existing["terms"]))
            )

            if overlap / smallest >= 0.85:
                duplicate = True
                break

        if not duplicate:
            selected.append(candidate)

        if len(selected) >= 2:
            break

    # Drop substantially weaker evidence once a strong candidate exists.
    if selected:
        best_score = max(item["score"] for item in selected)
        selected = [
            item for item in selected
            if item["score"] >= best_score * 0.75
        ]

    selected.sort(
        key=lambda item: (
            item["source_index"],
            item["sentence_index"],
        )
    )

    return "\n\n".join(
        item["sentence"] for item in selected
    )


def filter_sources(sources: list[dict]) -> list[dict]:
    """Remove navigation and index chunks from returned evidence."""
    return [
        source
        for source in sources
        if source.get("text")
        and not is_navigation_chunk(source["text"])
        and not is_website_navigation(source["text"])
    ]


def is_relevant_enough(question: str, sources: list[dict]) -> bool:
    """
    Require both semantic retrieval quality and lexical evidence.

    Vector similarity finds semantically related chunks, while token overlap
    prevents unrelated nearby chunks from being treated as answers.
    """
    meaningful = [
        source for source in filter_sources(sources)
        if len((source.get("text") or "").split()) >= 8
    ]
    if not meaningful:
        return False

    question_terms = tokenize(question)
    if not question_terms:
        return False

    for source in meaningful:
        try:
            distance = float(source.get("cosine_distance", 1.0))
        except (TypeError, ValueError):
            continue

        source_terms = tokenize(source.get("text", ""))
        overlap = question_terms & source_terms

        # Strong semantic match plus at least one meaningful shared term.
        if distance <= 0.60 and overlap:
            return True

        # Slightly weaker semantic matches need stronger lexical evidence.
        coverage = len(overlap) / max(len(question_terms), 1)
        if distance <= 0.75 and coverage >= 0.50:
            return True

    return False


@router.post("")
def ask_question(
    request: AskRequest,
    db: Session = Depends(get_db),
):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    query_embedding = embed_texts([question])[0]
    distance = DocumentChunk.embedding.cosine_distance(
        query_embedding
    ).label("cosine_distance")

    statement = (
        select(DocumentChunk, Document.filename, distance)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(DocumentChunk.embedding.is_not(None))
    )

    if request.document_id is not None:
        statement = statement.where(
            DocumentChunk.document_id == request.document_id
        )

    statement = statement.order_by(distance).limit(request.limit)
    rows = db.execute(statement).all()

    retrieved_sources = [
        {
            "document_id": str(chunk.document_id),
            "filename": filename,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "cosine_distance": float(cosine_distance),
        }
        for chunk, filename, cosine_distance in rows
    ]

    sources = filter_sources(retrieved_sources)

    if not is_relevant_enough(question, sources):
        return {
            "question": question,
            "answer": (
                "I couldn't find sufficiently relevant information in the "
                "available documents to answer this question."
            ),
            "sources": [],
        }

    answer = build_extractive_answer(question, sources)

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }
