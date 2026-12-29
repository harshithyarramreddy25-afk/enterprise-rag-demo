# Learning notes — Enterprise RAG Demo

How this project works, how to run it, and what to study to understand it deeply.

## Run it

```bash
git clone https://github.com/harshithyarramreddy25-afk/enterprise-rag-demo.git
cd enterprise-rag-demo
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py        # opens http://localhost:8501
pytest -q                   # run the test suite
```

Try: “How many days can I work remotely?”, then an unanswerable one like
“What is the stock price?” and notice the refusal instead of a guess.

## The idea: RAG in one paragraph

Retrieval-augmented generation answers questions in two steps: first
**retrieve** the passages most relevant to the question, then **generate**
an answer using only those passages. Grounding the answer in retrieved
text (with citations) is what stops the system inventing facts. This demo
uses extractive generation (copying the best sentences) so grounding is
easy to verify; production systems usually pass the passages to an LLM.

## Code walkthrough (`src/rag.py`)

1. `tokenize()` — lowercases text, extracts word tokens with a regex and
   drops stopwords (“the”, “what”, …) that carry no topic signal.
2. `chunk_document()` — splits a document into sentence-aware chunks of
   about 420 characters, keeping one sentence of overlap so context is not
   cut at chunk boundaries. Each chunk remembers its document title, which
   becomes its citation.
3. `TfidfIndex` — builds a TF-IDF vector per chunk. TF rewards words that
   appear often in a chunk; IDF rewards words that are rare across all
   chunks (so “remote” matters more than “employees”). Vectors are
   length-normalised so cosine similarity is a simple dot product.
4. `search()` — vectorises the question the same way and ranks chunks by
   cosine similarity.
5. `answer_question()` — drops weak matches (`min_score`), picks the
   sentences sharing most terms with the question, appends citations, and
   returns `grounded: False` when nothing relevant was found.
6. `SAMPLE_DOCUMENTS` — five short illustrative policies. Replace these
   with real documents to reuse the pipeline unchanged.

`app.py` is only the Streamlit shell: sidebar document list, optional
custom document, example-question buttons, answer and expandable sources.
All logic lives in `src/rag.py`, which is why the tests need no UI.

## Tests (`tests/test_rag.py`)

- Tokenising removes stopwords.
- Chunking preserves the document title for citations.
- Retrieval ranks the Remote Work Policy first for a remote-work question.
- Answers contain the expected fact (“28 days”) and a citation.
- An off-topic question is refused, not invented.

CI (`.github/workflows/tests.yml`) runs `pytest -q` on every push.

## Concepts to learn next

- **Embeddings vs TF-IDF:** TF-IDF matches exact words; embeddings match
  meaning. Compare with the sentence-transformers approach in
  `german-job-match-ai`.
- **Chunk size trade-offs:** smaller chunks retrieve precisely but lose
  context; larger chunks keep context but dilute relevance.
- **Evaluation:** build a small set of question/expected-source pairs and
  measure recall@k before claiming any quality number.
- **Extensions:** PDF ingestion, a vector store (FAISS/Chroma), hybrid
  keyword+embedding search, then an LLM generation step with the same
  citation discipline.
