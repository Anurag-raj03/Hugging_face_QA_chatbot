from fastapi import FastAPI
from src.backend.routers.qa_routers import router
app=FastAPI(title="RAG API-BM25+Embeddings")
app.include_router(router,prefix="/api")
@app.get("/")
def root():
    return {"status":"running"}
