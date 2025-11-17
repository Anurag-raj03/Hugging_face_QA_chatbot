# streamlit_app/app.py
import os
import streamlit as st
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import requests
from dotenv import load_dotenv
from config.settings import FASTAPI_URL, USE_LOCAL_RAG, APP_TITLE

load_dotenv()

st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.markdown("BM25 + embedding rerank (HF) — Streamlit UI")

question = st.text_input("Ask a question:", "")

col1, col2 = st.columns(2)
with col1:
    mode = st.radio("Mode", ["API Mode"], index=0)
with col2:
    top_k = st.slider("Top K (retrieval)", 1, 10, 4)

if st.button("Get Answer"):
    if not question.strip():
        st.warning("Enter a question")
        st.stop()

    with st.spinner("Retrieving..."):
        if mode == "API Mode":
            resp = requests.post(FASTAPI_URL, json={"question": question})
            if resp.status_code != 200:
                st.error(f"API Error: {resp.status_code} {resp.text}")
                st.stop()
            data = resp.json()
        else:
            # Local mode: import local objects (requires same project in PYTHONPATH)
            from src.retriever.bm25_retriever import BM25Retriever
            from src.retriever.embedding_retriever import EmbeddingReranker
            from src.retriever.hybrid_retriever import hybridRetriever
            from src.service.rag_service import RAGService
            from config.settings import BM25_DIR, EMBED_MODEL

            bm25 = BM25Retriever.load(BM25_DIR)
            reranker = EmbeddingReranker(EMBED_MODEL)
            retriever = hybridRetriever(bm25, reranker)
            rag = RAGService(retriever)
            data = rag.answer(question)

        st.subheader("Answer")
        st.write(data["answer"])
        st.subheader("Sources")
        for s in set(data.get("sources", [])):
            st.write("-", s)
