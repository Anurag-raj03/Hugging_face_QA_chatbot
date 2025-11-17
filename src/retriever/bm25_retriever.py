import pickle
from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, docs, save_path=None):
        self.docs = docs
        self.corpus = [d.page_content.split() for d in docs]
        self.bm25 = BM25Okapi(self.corpus)

        if save_path:
            with open(save_path, "wb") as f:
                pickle.dump((self.docs, self.bm25), f) 
            
            print(f"BM25 index saved successfully to {save_path}")

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            docs, bm25 = pickle.load(f)
        
        retr = BM25Retriever(docs)
        retr.bm25 = bm25
        return retr
        
    def search(self, query, k=10):
        tokens = query.split()
        scores = self.bm25.get_scores(tokens)
        top_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.docs[i] for i in top_ids]