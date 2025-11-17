# src/service/rag_service.py
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config.settings import GEN_MODEL, EMBED_MODEL
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer

# load generator (seq2seq)
# on CPU: device=-1 default; if you have torch installed it will use CPU
tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL, device_map="auto" if False else None)

# embedder for optional re-ranking / similarity if needed
embedder = SentenceTransformer(EMBED_MODEL)

class RAGService:
    def __init__(self, retriever, max_length=200):
        self.retriever = retriever
        self.max_length = max_length

    def generate(self, prompt):
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        outputs = model.generate(**inputs, max_length=self.max_length, num_beams=4, early_stopping=True)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text

    def answer(self, question):
        docs = self.retriever.get_relevant_documents(question, k=4)
        context = "\n\n".join([d.page_content for d in docs])

        prompt = f"Answer the question using ONLY the context below.\n\nCONTEXT:\n{context}\n\nQUESTION: {question}\n\nShort answer and list sources."
        answer = self.generate(prompt)
        sources = [d.metadata.get("source", "") for d in docs]
        return {"answer": answer, "sources": sources}
