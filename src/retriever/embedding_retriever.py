# src/retriever/embedding_retriever.py
from sentence_transformers import SentenceTransformer
import numpy as np
class EmbeddingReranker:
    def __init__(self, model_name):
        self.embedder = SentenceTransformer(model_name)

    def rerank(self, query, docs, k=5):
        texts = [d.page_content for d in docs]
        q_emb = self.embedder.encode(query, convert_to_numpy=True)
        d_embs = self.embedder.encode(texts, convert_to_numpy=True)
        def cosine(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

        scored = []
        for doc, emb in zip(docs, d_embs):
            score = cosine(q_emb, emb)
            scored.append((score, doc))
        scored.sort(reverse=True, key=lambda x: x[0])
        return [doc for _, doc in scored[:k]]
