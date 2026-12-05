"""Document summarization with LLM synthesis and extractive fallback."""
from __future__ import annotations

import math
import re
from collections import Counter

from openai import OpenAI

from app.config import settings

STOP = set(
    "the a an and or but of to in on at by for with from as is are was were be been "
    "this that these those it its they their he she we you your document page section "
    "figure table also can may has have had into than then about using used based "
    "between such which where when who what how not".split()
)


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z0-9'-]{2,}", text.lower()) if w not in STOP]


def _sentences(text: str) -> list[str]:
    text = re.sub(r"https?://\S+", " ", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    out = []
    for part in parts:
        part = part.strip(" -•|;")
        if len(part) < 45 or len(_words(part)) < 6:
            continue
        if len(part) > 440:
            part = part[:440].rsplit(" ", 1)[0].rstrip(",;:") + "…"
        out.append(part)
    return out


def _llm_summary(chunks: list[dict]) -> str | None:
    """Synthesize a clean, structured summary using Gemini or OpenAI when configured."""
    if settings.llm_provider not in ("openai", "gemini"):
        return None

    excerpts = []
    total_chars = 0
    for chunk in chunks:
        snippet = f"[Page {chunk.get('page_number', '?')}] {chunk.get('text', '').strip()}"
        if total_chars + len(snippet) > 12000:
            break
        excerpts.append(snippet)
        total_chars += len(snippet)

    if not excerpts:
        return None

    system_prompt = (
        "You are DocuMind. Summarize the provided document excerpts clearly "
        "and concisely using bullet points. Identify what type of document "
        "it is (e.g., study guide, research paper, technical manual) and its "
        "main topics/sections. Rely strictly on the provided text."
    )
    user_prompt = "Summarize this document:\n\n" + "\n\n".join(excerpts)

    try:
        if settings.llm_provider == "gemini":
            if not settings.gemini_api_key:
                return None
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
            response = client.models.generate_content(
                model=settings.llm_model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )
            return response.text.strip() if response.text else None

        if settings.llm_provider == "openai":
            if not settings.openai_api_key:
                return None
            client = OpenAI(api_key=settings.openai_api_key)
            response = client.chat.completions.create(
                model=settings.llm_model,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = response.choices[0].message.content
            return content.strip() if content else None

        return None
    except Exception as exc:
        print("GEMINI SUMMARY ERROR:", repr(exc))
        return None


def summarize_document(chunks: list[dict], max_sentences: int = 5) -> str:
    """Summarize ordered chunks via LLM if available, else extractive fallback."""
    if not chunks:
        return "This document has no extracted text available to summarize."

    llm_result = _llm_summary(chunks)
    if llm_result:
        return llm_result

    candidates = []
    for idx, chunk in enumerate(chunks):
        text = chunk.get("text") or ""
        for sentence in _sentences(text):
            terms = set(_words(sentence))
            if not terms:
                continue
            if re.search(
                r"\b(table of contents|all rights reserved|privacy policy|sign up|log in)\b",
                sentence,
                re.I,
            ):
                continue
            candidates.append((idx, sentence, terms))

    if not candidates:
        return (
            "I found text in this document, but could not identify enough readable "
            "sentences for a reliable summary. It may be a scanned PDF or a table-heavy file."
        )

    frequencies = Counter()
    for _, _, terms in candidates:
        frequencies.update(terms)
    n = len(candidates)
    scored = []
    for idx, sentence, terms in candidates:
        salience = sum(math.log1p(n / (1 + frequencies[t])) for t in terms) / math.sqrt(
            len(terms)
        )
        salience += 0.25 / (1 + idx)
        scored.append((salience, idx, sentence, terms))

    selected = []
    used_terms = set()
    for _ in range(min(max_sentences, len(scored))):
        best = None
        best_utility = -1e9
        for item in scored:
            if item in selected:
                continue
            score, idx, sentence, terms = item
            overlap = len(terms & used_terms) / max(1, len(terms))
            if overlap > 0.8 and selected:
                continue
            section_penalty = sum(0.35 for prev in selected if abs(idx - prev[1]) <= 1)
            utility = score - 1.5 * overlap - section_penalty
            if utility > best_utility:
                best, best_utility = item, utility
        if best is None:
            break
        selected.append(best)
        used_terms.update(best[3])

    selected.sort(key=lambda item: item[1])
    return "Document overview (extracted from the PDF):\n\n" + "\n\n".join(
        "• " + item[2] for item in selected
    )


def is_summary_request(question: str) -> bool:
    q = re.sub(r"\s+", " ", question.lower()).strip(" ?.!")
    return bool(
        re.search(
            r"\b(summarize|summarise|summary|overview|"
            r"what (?:is|does) (?:this|the) (?:document|pdf|file) (?:about|say|contain|cover)|"
            r"(?:tell me about|explain|describe) (?:this|the) (?:document|pdf|file)|"
            r"main points|key points|key takeaways)\b",
            q,
        )
    )