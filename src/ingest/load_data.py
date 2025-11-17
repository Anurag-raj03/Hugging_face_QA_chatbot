import pandas as pd
from pathlib import Path
from langchain_core.documents import Document
import json
import os
def load_squad_dataset(path="data/preprocessed_train.json"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SQuAD file not found at {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    docs = []
    for article in raw["data"]:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            context = para["context"]
            qas = []
            for qa in para.get("qas", []):
                qas.append({"question": qa.get("question", ""), "answers": qa.get("answers", [])})
            docs.append(Document(page_content=context, metadata={"source": title, "qas": qas}))
    return docs
