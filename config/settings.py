import os
from dotenv import load_dotenv
load_dotenv()
EMBED_MODEL= os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEN_MODEL= os.getenv("GEN_MODEL", "google/flan-t5-base")
PERSIST_DIR= os.getenv("PERSIST_DIR", "vectorstore/chroma/")
BM25_DIR= os.getenv("BM25_DIR", "bm25_store/index.pkl")
FASTAPI_URL= os.getenv("FASTAPI_URL", "http://127.0.0.1:8000/api/ask")
USE_LOCAL_RAG=os.getenv("USE_LOCAL_RAG", "false").lower() == "true"
APP_TITLE=os.getenv("APP_TITLE", "RAG Chatbot – HF CPU")
