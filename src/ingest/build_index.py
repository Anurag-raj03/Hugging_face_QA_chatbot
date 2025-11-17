import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import pickle
from pathlib import Path
from tqdm import tqdm
from config.settings import EMBED_MODEL, PERSIST_DIR, BM25_DIR
from src.ingest.load_data import load_squad_dataset
from src.ingest.chunk import chunk_documentss
from src.retriever.bm25_retriever import BM25Retriever
from sentence_transformers import SentenceTransformer
import chromadb
import json

def build():
    docs = load_squad_dataset()
    print(f"Loaded {len(docs)} docs")

    docs = chunk_documentss(docs)
    print(f"After chunking: {len(docs)} chunks")

    Path(BM25_DIR).parent.mkdir(parents=True, exist_ok=True)
    bm25 = BM25Retriever(docs, save_path=BM25_DIR)
    print(f"Saved BM25 idx -> {BM25_DIR}")

    print("Loading embedding model:", EMBED_MODEL)
    embedder = SentenceTransformer(EMBED_MODEL)

    Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    
    client = chromadb.PersistentClient(path=PERSIST_DIR)

    collection_name = "squad_docs"
    
    try:
        client.delete_collection(name=collection_name)
    except:
        pass

    collection = client.create_collection(name=collection_name)

    texts = [d.page_content for d in docs]
    
    metadatas = []
    for d in docs:
        meta = d.metadata.copy()
        if 'qas' in meta:
            meta['qas'] = json.dumps(meta['qas'])
        metadatas.append(meta)
    
    ids = [str(i) for i in range(len(texts))]

    print("Computing embeddings (this may take a while on CPU)...")
    vectors = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    
    BATCH_SIZE = 5000
    total_chunks = len(texts)
    
    print(f"Adding {total_chunks} vectors to Chroma in batches of {BATCH_SIZE}...")
    
    for i in tqdm(range(0, total_chunks, BATCH_SIZE), desc="Adding batches"):
        end_idx = i + BATCH_SIZE
        
        current_vectors = vectors[i:end_idx]
        if hasattr(current_vectors, "tolist"):
            current_vectors = current_vectors.tolist()

        collection.add(
            documents=texts[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx],
            embeddings=current_vectors
        )

    # client.persist() -- THIS LINE IS REMOVED
    print("Chroma vectorstore saved to:", PERSIST_DIR)

if __name__ == "__main__":
    build()