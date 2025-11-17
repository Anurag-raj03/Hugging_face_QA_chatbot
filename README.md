# Running command steps
uv init
.venv\Scripts\activate
uv add requirements.txt
python src\ingest\preprocess.py
python src/ingest/build_index.py 
uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --reload
streamlit run streamlit_app/app.py
# Models Used
Embeddings: sentence-transformers/all-MiniLM-L6-v2  
Generator (LLM): google/flan-t5-base  
Vector Store: Chroma (CPU, DuckDB+parquet)
BM25: rank_bm25

# Future improvements
Add advanced retrieval: RRF, semantic chunking, self-query retrievers
Use quantized HF models for faster CPU inference
Add multi-turn conversational memory
Add hallucination detection / answer verification
Deploy using Docker + CI/CD
Add evaluation metrics (RAGAS,ROUGE,BLEU)
Upgrade vector DB to Pinecone.
Implement caching and performance optimizations


flowchart TD

    A[langchain-rag-bm25-genai] --> B[.env]
    A --> C[README.md]
    A --> D[requirements.txt]

    A --> E[data]
    E --> E1[train-v1.1.json]

    A --> F[config]
    F --> F1[settings.py]

    A --> G[src]

    G --> G1[ingest]
    G1 --> L1[load_data.py]
    G1 --> L2[build_index.py]
    G1 --> L3[chunk.py]

    G --> G2[retriever]
    G2 --> R1[bm25_retriever.py]
    G2 --> R2[embedding_retriever.py]
    G2 --> R3[hybrid_retriever.py]

    G --> G3[service]
    G3 --> S1[rag_service.py]

    G --> G4[backend]
    G4 --> B1[main.py]
    G4 --> B2[routers]
    B2 --> B21[qa_router.py]
    G4 --> B3[models]
    B3 --> M1[request.py]
    B3 --> M2[response.py]

    G --> G5[utils]
    G5 --> U1[helpers.py]

    G --> G6[note.md]

    A --> H[streamlit_app]
    H --> H1[app.py]

    A --> I[vectorstore]
    I --> I1[chroma/]

    A --> J[bm25_store]
    J --> J1[index.pkl]

    A --> K[.gitignore]




flowchart LR

    subgraph DataLayer[Data Layer]
        A[train-v1.1.json<br>SQuAD Dataset]
        B[Preprocessing<br>(cleaning, lowercasing)]
        C[Chunking<br>RecursiveCharacterSplitter]
    end

    subgraph Indexing[Indexing Layer]
        D[BM25 Index<br>rank_bm25 → index.pkl]
        E[Embedding Model<br>all-MiniLM-L6-v2]
        F[Chroma Vector Store<br>Parquet + DuckDB]
    end

    subgraph Retrieval[Hybrid Retrieval Layer]
        H1[BM25 Retriever]
        H2[Embedding Reranker<br>Sentence Transformers]
        H3[Hybrid Retriever<br>Top-k Docs]
    end

    subgraph Generation[Generation Layer]
        G[FLAN-T5 Base<br>HF Transformers CPU]
    end

    subgraph API[Backend Layer]
        P[FastAPI<br>/api/ask]
    end

    subgraph UI[Frontend Layer]
        S[Streamlit UI<br>Chat Interface]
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





flowchart TD

    %% ===================
    %% DATA & INGESTION
    %% ===================

    A[train-v1.1.json<br>SQuAD Dataset] --> B[Preprocessing<br>- lowercasing<br>- cleaning<br>- normalization]

    B --> C[Semantic Chunking<br>(RecursiveCharacterSplitter)]
    
    C --> D[BM25 Index<br>(rank_bm25)]
    C --> E[Embedding Model<br>(all-MiniLM-L6-v2)]

    E --> F[Chroma Vectorstore<br>(local CPU)]

    %% ===================
    %% HYBRID RETRIEVAL
    %% ===================

    G[User Query] --> H[BM25 Retriever]
    G --> I[Embedding Reranker<br>(Sentence Transformers)]

    H --> J[Candidate Docs (k=20)]
    J --> I

    I --> K[Hybrid Retriever Output<br>(Top k=4 Docs)]

    %% ===================
    %% GENERATION PIPELINE
    %% ===================

    K --> L[Build Final Context]

    L --> M[LLM Generator<br>FLAN-T5 (CPU)]

    M --> N[Final Answer]

    %% ===================
    %% BACKEND + UI
    %% ===================

    G --- O[FastAPI /api/ask<br>Backend]
    N --- O

    O --- P[Streamlit UI]
