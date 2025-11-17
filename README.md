Below is your **FULL, POLISHED, PROFESSIONAL README.md** — GitHub-ready, recruiter-ready, and formatted beautifully with working Mermaid diagrams.

You can **copy-paste this entire file into your README.md**.

---

# 🚀 Hugging Face RAG QA Chatbot

A **Retrieval-Augmented Generation (RAG)** chatbot using:

* **BM25 lexical retrieval**
* **Embedding-based reranking (MiniLM)**
* **Hybrid retrieval**
* **FLAN-T5 generator (CPU-friendly)**
* **Chroma vector store**
* **FastAPI backend**
* **Streamlit UI**

Built with **LangChain**, **HuggingFace**, and **local CPU-friendly models**.

---

# 📌 Features

✅ Preprocesses SQuAD v1.1 dataset
✅ Chunking + embedding + vector store indexing
✅ BM25 + Embedding Hybrid Retrieval
✅ HuggingFace FLAN-T5 generation
✅ FastAPI backend (`/api/ask`)
✅ Streamlit Chat UI
✅ Works fully on **CPU, 16GB RAM**
✅ Clean folder structure (production-like)
✅ Fully modular RAG pipeline

---

# 🛠️ Running Command Steps

```
uv init
.venv\Scripts\activate
uv add requirements.txt

python src/ingest/preprocess.py
python src/ingest/build_index.py

uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --reload

streamlit run streamlit_app/app.py
```

---

# 🤖 Models Used

| Component     | Model                                    |
| ------------- | ---------------------------------------- |
| Embeddings    | `sentence-transformers/all-MiniLM-L6-v2` |
| Generator LLM | `google/flan-t5-base`                    |
| BM25          | `rank_bm25`                              |
| Vector DB     | Chroma (DuckDB + Parquet)                |

All chosen for **CPU compatibility** with good accuracy.

---

# 📚 Dataset Used

SQuAD v1.1 (`train-v1.1.json`), stored in:

```
data/train-v1.1.json
```

---

# 💡 Future Improvements

* Add RRF (Reciprocal Rank Fusion) Hybrid Retrieval
* Semantic Chunking / Topic-based splitting
* Self-Query Retriever (query rewriting using LLM)
* Quantized HF models for faster CPU inference
* Multi-turn conversational memory
* Hallucination detection / groundedness checks
* Docker-based deployment + CI/CD
* RAG evaluation (RAGAS, ROUGE, BLEU)
* Move vector DB to Pinecone
* Caching & performance optimizations

---

# 🗂 Folder Structure (Mermaid Diagram)

```mermaid
flowchart TD

    A[project root] --> B[env file]
    A --> C[readme]
    A --> D[requirements]

    A --> E[data]
    E --> E1[train v1.1 json]

    A --> F[config]
    F --> F1[settings py]

    A --> G[src]

    G --> G1[ingest]
    G1 --> L1[load_data py]
    G1 --> L2[build_index py]
    G1 --> L3[chunk py]

    G --> G2[retriever]
    G2 --> R1[bm25_retriever py]
    G2 --> R2[embedding_retriever py]
    G2 --> R3[hybrid_retriever py]

    G --> G3[service]
    G3 --> S1[rag_service py]

    G --> G4[backend]
    G4 --> B1[main py]
    G4 --> B2[routers]
    B2 --> B21[qa_router py]
    G4 --> B3[models]
    B3 --> M1[request py]
    B3 --> M2[response py]

    G --> G5[utils]
    G5 --> U1[helpers py]

    G --> G6[note md]

    A --> H[streamlit_app]
    H --> H1[app py]

    A --> I[vectorstore]
    I --> I1[chroma folder]

    A --> J[bm25_store]
    J --> J1[index pkl]

    A --> K[gitignore]
```

---

# 🏗 Architecture Diagram (Mermaid)

```mermaid
flowchart LR

    subgraph DataLayer
        A[train v1.1 json dataset]
        B[preprocessing]
        C[chunking]
    end

    subgraph Indexing
        D[bm25 index file]
        E[embedding model MiniLM]
        F[chroma vectorstore]
    end

    subgraph Retrieval
        H1[bm25 retriever]
        H2[embedding reranker]
        H3[hybrid retriever]
    end

    subgraph Generation
        G[flan t5 base]
    end

    subgraph API
        P[fastapi endpoint]
    end

    subgraph UI
        S[streamlit ui]
    end

    A --> B --> C
    C --> D
    C --> E --> F

    S --> P
    P --> H1
    P --> H2

    H1 --> H3
    H2 --> H3

    H3 --> G
    G --> P --> S
```

---

# 🔄 RAG Pipeline Flow (Mermaid)

```mermaid
flowchart TD

    A[train v1.1 json] --> B[preprocess]
    B --> C[chunking]

    C --> D[bm25 index]
    C --> E[embeddings]

    E --> F[chroma vectorstore]

    G[user query] --> H[bm25 retriever]
    G --> I[embedding reranker]

    H --> J[bm25 candidates]
    J --> I

    I --> K[top k docs]

    K --> L[build context]

    L --> M[flan t5 generator]

    M --> N[final answer]

    G --- O[fastapi backend]
    N --- O

    O --- P[streamlit ui]
```

---

# 🚀 How the System Works

### 1. Preprocess Stage

* Clean and normalize dataset
* Lowercase normalization
* Remove non-ASCII chars
* Save as `preprocessed_train.json`

### 2. Chunking

Chunks the dataset into manageable sections using RecursiveCharacterSplitter.

### 3. Indexing

* BM25 lexical index
* MiniLM embeddings stored in Chroma

### 4. Hybrid Retrieval

Uses BM25 + Embeddings to get best possible documents.

### 5. Generation

FLAN-T5 takes:

* Retrieved docs
* User question
  and produces grounded answer.

### 6. Backend

FastAPI exposes `/api/ask`.

### 7. Streamlit UI

Simple, clean chat-like frontend.

---

# ▶️ How to Use

### **Start the backend**

```
uvicorn src.backend.main:app --reload
```

### **Start the Streamlit UI**

```
streamlit run streamlit_app/app.py
```

### Ask questions like:

* "Who built the University of Notre Dame’s grotto?"
* "What is in front of the Main Building?"

The model retrieves the relevant context and answers grounded in data.

---

# 🧑‍💻 Author

**Anurag Raj**
💼 Generative AI / MLOps
📧 [anuragraj4483@gmail.com](mailto:anuragraj4483@gmail.com)
🔗 GitHub: [https://github.com/Anurag-raj03](https://github.com/Anurag-raj03)

---

# 📜 License

MIT License

---

