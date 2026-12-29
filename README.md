# Enterprise RAG Demo

Ask questions about company policy documents and get answers built **only** from retrieved passages, with citations — no API key and no invented text.



![Tests](https://github.com/harshithyarramreddy25-afk/enterprise-rag-demo/actions/workflows/tests.yml/badge.svg)

## What it does

- Chunks documents into sentence-aware passages with overlap
- Indexes them with a pure-Python TF-IDF index (no external services)
- Retrieves the most relevant passages for a question by cosine similarity
- Builds an extractive answer from those passages, each sentence cited like `[Remote Work Policy #1]`
- Says "I could not find anything relevant" instead of guessing when retrieval is weak
- Lets you paste your own document in the sidebar and query it immediately

Sample documents cover remote work, annual leave, IT security, expenses and onboarding. They are illustrative examples written for this demo, not real company policies.

## Architecture

```text
Documents ──► chunk_document() ──► TfidfIndex ──► search(question)
                                                      │
Question ─────────────────────────────────────────────┘
                                                      ▼
                              answer_question() ──► cited extractive answer
```

| File | Purpose |
| --- | --- |
| `src/rag.py` | Chunking, TF-IDF index, retrieval, cited answers, sample documents |
| `app.py` | Streamlit user interface |
| `tests/test_rag.py` | Pytest suite for tokenising, chunking, retrieval and grounding |
| `.github/workflows/tests.yml` | CI: runs the tests on every push |

## Run locally

```bash
git clone https://github.com/harshithyarramreddy25-afk/enterprise-rag-demo.git
cd enterprise-rag-demo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run the tests

```bash
pytest -q
```

## Honest limitations

- TF-IDF matches words, not meaning: a question phrased very differently from the document may retrieve poorly. A production version would use embedding models (as in my [german-job-match-ai](https://github.com/harshithyarramreddy25-afk/german-job-match-ai) project) and a vector store.
- Answers are extractive (copied sentences), not generated prose. That is deliberate here: it makes grounding easy to verify.
- No accuracy metrics are claimed; the test suite checks behaviour on the sample documents only.

## Learning notes

See [LEARNING.md](LEARNING.md) for a walkthrough of how the code works and how to extend it.
This demo deliberately uses no LLM, LangChain or FAISS: retrieval and answer assembly are plain Python (TF-IDF + cosine similarity), so every answer is extractive and traceable to a cited passage.
