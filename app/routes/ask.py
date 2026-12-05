from functools import lru_cache
import re
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import current_user
from app.config import settings
from app.database import get_db
from app.models import Document, DocumentChunk, QuestionHistory, User
from app.services.document_summary import is_summary_request, summarize_document
from app.services.embeddings import embed_texts

router = APIRouter(prefix="/v1/ask", tags=["question answering"])


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=8, ge=1, le=15)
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
    "say", "about", "mentioned", "mentions", "state", "states",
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

PAGE_QUERY_RE = re.compile(
    r"\bpage\s*(?:no\.?|number)?\s*(\d+)\b",
    flags=re.IGNORECASE,
)

FIGURE_OR_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:figure|fig\.|table|plate|photo|photograph)\s+\d+(?:\.\d+)*\s*[:.-]",
    flags=re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _get_gemini_client():
    from google import genai

    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options={"api_version": "v1beta"},
    )


@lru_cache(maxsize=1)
def _get_openai_client():
    return OpenAI(api_key=settings.openai_api_key)


def extract_requested_page(question: str) -> int | None:
    match = PAGE_QUERY_RE.search(question)
    if not match:
        return None
    page_num = int(match.group(1))
    return page_num if page_num >= 1 else None


def normalize_pdf_text(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text or "", flags=re.IGNORECASE)
    text = PAGE_FURNITURE_RE.sub(" ", text or "")
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s+(?=[a-z])", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_navigation_chunk(text: str) -> bool:
    lowered = (text or "").lower()
    if any(marker in lowered for marker in NAVIGATION_MARKERS):
        return True

    words = re.findall(r"\b[\w'-]+\b", lowered)
    page_number_hits = len(re.findall(r"\b\d{1,3}\s*$", lowered))
    dotted_leaders = len(re.findall(r"\.{3,}", lowered))
    return len(words) > 20 and (dotted_leaders >= 2 or page_number_hits >= 3)


def is_website_navigation(text: str) -> bool:
    lowered = (text or "").lower()
    markers = (
        "top single-core results",
        "top multi-core results",
        "benchmark charts",
        "sign up log in",
        "privacy policy terms of use",
    )
    return sum(marker in lowered for marker in markers) >= 2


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
    text = normalize_pdf_text(text)
    if not text:
        return []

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
    retrieval_score = 1.0 - min(max(retrieval_distance, 0.0), 2.0) / 2.0

    return 0.75 * coverage + 0.15 * precision + 0.10 * retrieval_score


def extract_relevant_window(
    text: str,
    question_terms: set[str],
    window_words: int = 16,
) -> str:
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


def build_extractive_answer(question: str, sources: list[dict]) -> str:
    if not sources:
        return (
            "I couldn't find relevant passages to answer this question. "
            "Try rephrasing it or searching within a specific document."
        )

    question_terms = tokenize(question)
    if not question_terms:
        return clean_sentence(sources[0].get("text", ""))[:500]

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

        windowed_text = extract_relevant_window(raw_text, question_terms)
        try:
            distance = float(source.get("cosine_distance", 1.0))
        except (TypeError, ValueError):
            distance = 1.0

        for sentence_index, sentence in enumerate(split_passage(windowed_text)):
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
    return candidates[0]["sentence"]


def synthesize_llm_answer(
    question: str,
    sources: list[dict],
    recent_history: list[tuple[str, str]] | None = None,
) -> str | None:
    """Generate a cited answer using Gemini or OpenAI if configured."""
    if settings.llm_provider not in ("openai", "gemini"):
        return None

    context_blocks = []
    for idx, src in enumerate(sources, start=1):
        context_blocks.append(
            f"[Source {idx} | {src['filename']} | Page {src['page_number']}]\n{src['text']}"
        )

    history_block = ""
    if recent_history:
        turns = [
            f"User: {q}\nAssistant: {a[:400]}"
            for q, a in recent_history
        ]
        history_block = "Recent conversation:\n" + "\n---\n".join(turns) + "\n\n"

    system_prompt = (
        "You are DocuMind, a helpful and precise document assistant. "
        "Answer the user's question thoroughly using ONLY the provided document excerpts. "
        "Cite page numbers inline like [Page 3]. Use clear plain text or simple '-' bullets "
        "(avoid '**' markdown asterisks). If the document excerpts genuinely do not contain "
        "information to answer the question, state clearly what is missing without inventing facts."
    )
    joined_context = "\n\n".join(context_blocks)
    user_prompt = (
        f"{history_block}"
        f"Document Excerpts:\n\n{joined_context}\n\n"
        f"Current Question: {question}"
    )

    try:
        if settings.llm_provider == "gemini":
            if not settings.gemini_api_key:
                return None
            from google.genai import types

            client = _get_gemini_client()
            response = client.models.generate_content(
                model=settings.llm_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=settings.llm_temperature,
                ),
            )
            return response.text.strip() if response.text else None

        if settings.llm_provider == "openai":
            if not settings.openai_api_key:
                return None
            client = _get_openai_client()
            response = client.chat.completions.create(
                model=settings.llm_model,
                temperature=settings.llm_temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            return content.strip() if content else None

        return None
    except Exception as exc:
        print("LLM ASK ERROR:", repr(exc))
        return None


def filter_sources(sources: list[dict]) -> list[dict]:
    return [
        source
        for source in sources
        if source.get("text")
        and not is_navigation_chunk(source["text"])
        and not is_website_navigation(source["text"])
    ]


def is_relevant_enough(question: str, sources: list[dict]) -> bool:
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

        if distance <= 0.60 and overlap:
            return True

        coverage = len(overlap) / max(len(question_terms), 1)
        if distance <= 0.75 and coverage >= 0.50:
            return True

    return False


def _save_and_return(
    db: Session,
    user: User,
    document_id: UUID | None,
    question: str,
    answer: str,
    sources: list[dict],
) -> dict:
    db.add(
        QuestionHistory(
            user_id=user.id,
            document_id=document_id,
            question=question,
            answer=answer,
        )
    )
    db.commit()
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }


@router.post("")
def ask_question(
    request: AskRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    # Verify tenant ownership if a specific document_id is requested
    if request.document_id is not None:
        owned_doc = db.scalar(
            select(Document.id).where(
                Document.id == request.document_id,
                Document.owner_id == user.id,
            )
        )
        if owned_doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")

    # 1. Handle explicit page lookups FIRST (e.g. "what is on page 2?" or "summarize page 2")
    requested_page = extract_requested_page(question)
    if requested_page is not None:
        page_stmt = (
            select(DocumentChunk, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                Document.owner_id == user.id,
                DocumentChunk.page_number == requested_page,
            )
            .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index)
            .limit(20)
        )
        if request.document_id is not None:
            page_stmt = page_stmt.where(
                DocumentChunk.document_id == request.document_id
            )

        page_rows = db.execute(page_stmt).all()
        if not page_rows:
            answer = (
                f"I couldn't find any content on page {requested_page} "
                "of the selected document."
            )
            return _save_and_return(
                db, user, request.document_id, question, answer, []
            )

        page_sources = [
            {
                "document_id": str(chunk.document_id),
                "filename": filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "cosine_distance": 0.0,
            }
            for chunk, filename in page_rows
        ]
        answer = synthesize_llm_answer(question, page_sources) or "\n\n".join(
            src["text"] for src in page_sources
        )
        return _save_and_return(
            db, user, request.document_id, question, answer, page_sources
        )

    # 2. Handle document-wide summary or general overview questions
    if is_summary_request(question):
        summary_stmt = (
            select(DocumentChunk, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.owner_id == user.id)
            .order_by(
                DocumentChunk.document_id,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
            )
            .limit(80)
        )
        if request.document_id is not None:
            summary_stmt = summary_stmt.where(
                DocumentChunk.document_id == request.document_id
            )

        summary_rows = db.execute(summary_stmt).all()
        ordered_chunks = [
            {
                "document_id": str(chunk.document_id),
                "filename": filename,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            }
            for chunk, filename in summary_rows
        ]
        answer = summarize_document(ordered_chunks)
        return _save_and_return(
            db, user, request.document_id, question, answer, ordered_chunks[:4]
        )

    # 3. Fetch recent conversation turns to support follow-up questions
    hist_stmt = select(QuestionHistory).where(QuestionHistory.user_id == user.id)
    if request.document_id is not None:
        hist_stmt = hist_stmt.where(
            QuestionHistory.document_id == request.document_id
        )
    recent_records = db.scalars(
        hist_stmt.order_by(QuestionHistory.created_at.desc()).limit(2)
    ).all()
    recent_history = [
        (rec.question, rec.answer) for rec in reversed(recent_records)
    ]

    # Enrich short follow-up queries with the last user question for better retrieval
    retrieval_query = question
    if recent_history and len(question.split()) <= 8:
        retrieval_query = f"{recent_history[-1][0]} {question}"

    # 4. Semantic vector retrieval across user's document chunks
    query_embedding = embed_texts([retrieval_query])[0]
    distance = DocumentChunk.embedding.cosine_distance(
        query_embedding
    ).label("cosine_distance")

    statement = (
        select(DocumentChunk, Document.filename, distance)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            DocumentChunk.embedding.is_not(None),
            Document.owner_id == user.id,
        )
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

    sources = filter_sources(retrieved_sources) or retrieved_sources

    if not sources:
        answer = (
            "I couldn't find any uploaded document content to answer this "
            "question. Please upload a PDF first."
        )
        return _save_and_return(
            db, user, request.document_id, question, answer, []
        )

    # 5. If an LLM (Gemini/OpenAI) is active, let it synthesize from top retrieved chunks
    if settings.llm_provider in ("gemini", "openai"):
        llm_answer = synthesize_llm_answer(
            question, sources, recent_history=recent_history
        )
        if llm_answer:
            return _save_and_return(
                db, user, request.document_id, question, llm_answer, sources
            )

    # 6. Offline/mock fallback: enforce lexical + distance gate and extract best sentence
    if not is_relevant_enough(question, sources):
        answer = (
            "I couldn't find sufficiently relevant information in the "
            "available documents to answer this question."
        )
        return _save_and_return(
            db, user, request.document_id, question, answer, []
        )

    answer = build_extractive_answer(question, sources)
    return _save_and_return(
        db, user, request.document_id, question, answer, sources
    )


@router.get("/history")
def history(
    document_id: UUID | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    statement = select(QuestionHistory).where(QuestionHistory.user_id == user.id)
    if document_id is not None:
        statement = statement.where(QuestionHistory.document_id == document_id)
    records = db.scalars(
        statement.order_by(QuestionHistory.created_at.desc()).limit(100)
    ).all()
    return [
        {
            "question": item.question,
            "answer": item.answer,
            "document_id": str(item.document_id) if item.document_id else None,
        }
        for item in reversed(records)
    ]