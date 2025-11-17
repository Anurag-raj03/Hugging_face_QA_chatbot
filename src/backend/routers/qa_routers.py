from fastapi import APIRouter
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.backend.models.request import QARequest
from src.backend.models.response import QAResponse
from config.settings import BM25_DIR, EMBED_MODEL
from src.retriever.bm25_retriever import BM25Retriever
from src.retriever.embedding_retriever import EmbeddingReranker
from src.retriever.hybrid_retriever import hybridRetriever
from src.service.rag_service import RAGService
bm25=BM25Retriever.load(BM25_DIR)
reranker=EmbeddingReranker(EMBED_MODEL)
retriever=hybridRetriever(bm25,reranker)
rag=RAGService(retriever)
router=APIRouter()
@router.post("/ask",response_model=QAResponse)
def ask(req:QARequest):
    res = rag.answer(req.question)
    return QAResponse(answer=res["answer"], sources=res["sources"])