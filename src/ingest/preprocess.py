import json
import re
from pathlib import Path
from tqdm import tqdm

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
def preprocess_squad(input_path="data/train-v1.1.json",output_path="data/preprocessed_train.json",include_qa=True):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"SQuAD file not found: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    processed_docs = []
    print("Preprocessing SQuAD dataset...")
    for article in tqdm(raw["data"]):
        title = clean_text(article.get("title", ""))
        for para in article["paragraphs"]:
            context = clean_text(para["context"])
            entry = {
                "title": title,
                "context": context,
                "qas": []
            }
            if include_qa:
                for qa in para["qas"]:
                    q = clean_text(qa["question"])
                    answers = [clean_text(a["text"]) for a in qa["answers"]]

                    entry["qas"].append({
                        "question": q,
                        "answers": answers
                    })
            processed_docs.append(entry)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"data": processed_docs}, f, indent=2)

    print(f"Preprocessing completed! Saved to: {output_path}")
if __name__ == "__main__":
    preprocess_squad()
