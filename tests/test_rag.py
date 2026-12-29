import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag import Document, answer_question, build_sample_index, chunk_document, tokenize


def test_tokenize_removes_stopwords():
    assert tokenize("What is the Remote Work policy?") == ["remote", "work", "policy"]


def test_chunking_keeps_document_title():
    doc = Document("Guide", "First sentence here. Second sentence follows. Third one ends it.")
    chunks = chunk_document(doc, max_chars=40)
    assert len(chunks) >= 2
    assert all(c.doc_title == "Guide" for c in chunks)


def test_retrieval_finds_remote_work_policy():
    index = build_sample_index()
    results = index.search("How many days can I work remotely?", top_k=3)
    assert results
    assert results[0].chunk.doc_title == "Remote Work Policy"


def test_answer_is_grounded_and_cited():
    index = build_sample_index()
    result = answer_question(index, "How much annual leave do I get?")
    assert result["grounded"] is True
    assert "28 days" in result["answer"]
    assert "Annual Leave Policy" in result["answer"]
    assert result["sources"]


def test_unknown_question_is_not_invented():
    index = build_sample_index()
    result = answer_question(index, "What is the company stock price forecast?")
    assert result["grounded"] is False
    assert result["sources"] == []


def test_hotel_limit_answer():
    index = build_sample_index()
    result = answer_question(index, "What is the hotel limit for business travel?")
    assert result["grounded"] is True
    assert "140 euros" in result["answer"]
