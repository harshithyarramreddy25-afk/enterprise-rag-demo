"""Local retrieval-augmented generation (RAG) core.

Pure-Python TF-IDF retrieval over chunked documents with extractive,
cited answers. No external API or API key is required, which keeps the
demo runnable anywhere and makes every answer traceable to its source.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "i", "in", "is", "it", "of", "on", "or", "the", "to",
    "what", "when", "where", "who", "with",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stopwords removed."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Document:
    title: str
    text: str


@dataclass
class Chunk:
    doc_title: str
    index: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.doc_title} #{self.index + 1}]"


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


def chunk_document(doc: Document, max_chars: int = 420, overlap_sentences: int = 1) -> list[Chunk]:
    """Split a document into sentence-aware chunks with small overlap."""
    sentences = [s.strip() for s in SENTENCE_RE.split(doc.text.strip()) if s.strip()]
    chunks: list[Chunk] = []
    current: list[str] = []
    length = 0

    for sentence in sentences:
        if current and length + len(sentence) > max_chars:
            chunks.append(Chunk(doc.title, len(chunks), " ".join(current)))
            current = current[-overlap_sentences:] if overlap_sentences else []
            length = sum(len(s) for s in current)
        current.append(sentence)
        length += len(sentence)

    if current:
        chunks.append(Chunk(doc.title, len(chunks), " ".join(current)))
    return chunks


class TfidfIndex:
    """Minimal TF-IDF index with cosine-similarity search."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._doc_freq: Counter[str] = Counter()
        tokenized = [tokenize(c.text) for c in chunks]
        for tokens in tokenized:
            self._doc_freq.update(set(tokens))
        self._vectors = [self._vectorize(tokens) for tokens in tokenized]

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        return math.log((1 + n) / (1 + self._doc_freq.get(term, 0))) + 1.0

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vector = {t: (1 + math.log(c)) * self._idf(t) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {t: v / norm for t, v in vector.items()}

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        query_vector = self._vectorize(tokenize(query))
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self._vectors):
            score = sum(query_vector[t] * vector.get(t, 0.0) for t in query_vector)
            if score > 0:
                scored.append(RetrievedChunk(chunk, score))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]


def answer_question(index: TfidfIndex, question: str, top_k: int = 3,
                    min_score: float = 0.05) -> dict:
    """Return an extractive answer built only from retrieved chunks.

    If nothing relevant is retrieved, the system says so instead of
    inventing an answer.
    """
    results = [r for r in index.search(question, top_k=top_k) if r.score >= min_score]
    if not results:
        return {
            "answer": "I could not find anything relevant in the provided documents.",
            "sources": [],
            "grounded": False,
        }

    query_terms = set(tokenize(question))
    picked: list[str] = []
    for result in results:
        sentences = [s.strip() for s in SENTENCE_RE.split(result.chunk.text) if s.strip()]
        ranked = sorted(
            sentences,
            key=lambda s: len(query_terms & set(tokenize(s))),
            reverse=True,
        )
        for sentence in ranked[:2]:
            if len(query_terms & set(tokenize(sentence))) > 0:
                picked.append(f"{sentence} {result.chunk.citation}")

    return {
        "answer": " ".join(picked) if picked else results[0].chunk.text,
        "sources": [
            {"citation": r.chunk.citation, "score": round(r.score, 3),
             "text": r.chunk.text}
            for r in results
        ],
        "grounded": True,
    }


SAMPLE_DOCUMENTS = [
    Document(
        "Remote Work Policy",
        "Employees may work remotely up to three days per week after their "
        "probation period. Remote work requests must be approved by the line "
        "manager at least one week in advance. Core collaboration hours are "
        "10:00 to 15:00 Central European Time. The company provides a laptop "
        "and a monthly internet allowance of 40 euros for remote employees.",
    ),
    Document(
        "Annual Leave Policy",
        "Full-time employees receive 28 days of annual leave per calendar "
        "year, in addition to public holidays. Leave requests longer than "
        "five consecutive days require approval at least four weeks in "
        "advance. Unused leave of up to five days may be carried into the "
        "first quarter of the following year.",
    ),
    Document(
        "IT Security Guidelines",
        "All employees must enable multi-factor authentication on company "
        "accounts. Passwords must be at least 14 characters and stored in "
        "the approved password manager. Suspected phishing emails should be "
        "reported to the security team within one hour. Company data must "
        "never be uploaded to personal cloud storage.",
    ),
    Document(
        "Expense Policy",
        "Business travel expenses are reimbursed when receipts are submitted "
        "within 30 days of the trip. Hotel costs are covered up to 140 euros "
        "per night in Germany. Meals during business travel are reimbursed "
        "at a flat rate of 28 euros per full day. Expenses above 500 euros "
        "require prior written approval from the department head.",
    ),
    Document(
        "Onboarding Guide",
        "New employees receive their laptop and accounts on their first "
        "working day. Every new joiner is assigned an onboarding buddy for "
        "the first three months. Mandatory compliance training must be "
        "completed within the first two weeks. The probation period is "
        "six months unless stated otherwise in the contract.",
    ),
]


def build_sample_index() -> TfidfIndex:
    chunks: list[Chunk] = []
    for doc in SAMPLE_DOCUMENTS:
        chunks.extend(chunk_document(doc))
    return TfidfIndex(chunks)
