from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documentss(docs, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for d in docs:
        for chunk in splitter.split_documents([d]):
            chunks.append(chunk)
    return chunks