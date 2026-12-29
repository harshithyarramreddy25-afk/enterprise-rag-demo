"""Streamlit UI for the Enterprise RAG demo."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag import SAMPLE_DOCUMENTS, Document, TfidfIndex, answer_question, chunk_document

st.set_page_config(page_title="Enterprise RAG Demo", page_icon="🧠", layout="wide")

st.title("🧠 Enterprise RAG Demo")
st.caption(
    "Ask questions about company policy documents. Answers are built only "
    "from retrieved passages and always show their sources — no API key, "
    "no invented text."
)

with st.sidebar:
    st.header("Documents")
    for doc in SAMPLE_DOCUMENTS:
        st.markdown(f"- {doc.title}")
    st.divider()
    st.subheader("Add your own document")
    custom_title = st.text_input("Title", placeholder="e.g. Travel Policy")
    custom_text = st.text_area("Paste document text", height=160)
    top_k = st.slider("Passages to retrieve", 1, 5, 3)


documents = list(SAMPLE_DOCUMENTS)
if custom_title.strip() and custom_text.strip():
    documents.append(Document(custom_title.strip(), custom_text.strip()))

chunks = []
for document in documents:
    chunks.extend(chunk_document(document))
index = TfidfIndex(chunks)

st.markdown(f"Indexed **{len(documents)} documents** into **{len(chunks)} chunks**.")

examples = [
    "How many days can I work remotely?",
    "How much annual leave do I get?",
    "What is the hotel limit for business travel?",
    "How long is the probation period?",
]
cols = st.columns(len(examples))
question = st.session_state.get("question", "")
for col, example in zip(cols, examples):
    if col.button(example):
        question = example

question = st.text_input("Ask a question", value=question,
                         placeholder="e.g. What must I do about phishing emails?")

if question.strip():
    result = answer_question(index, question, top_k=top_k)
    st.subheader("Answer")
    if result["grounded"]:
        st.success(result["answer"])
        st.subheader("Sources")
        for source in result["sources"]:
            with st.expander(f"{source['citation']} · relevance {source['score']}"):
                st.write(source["text"])
    else:
        st.warning(result["answer"])
        st.info("Try rephrasing, or add a document that covers this topic in the sidebar.")
