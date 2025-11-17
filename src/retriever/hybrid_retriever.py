import pickle
from rank_bm25 import BM25Okapi
class hybridRetriever:
    def __init__(self, bm25_retriever, embedding_reranker):
        self.bm25 = bm25_retriever
        self.reranker = embedding_reranker
    def get_relevant_documents(self, query, k=5):
        candidates = self.bm25.search(query, k=5)
        final_docs = self.reranker.rerank(query, candidates, k=k)
        return final_docs