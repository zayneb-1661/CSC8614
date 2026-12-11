"""
eval_recall.py
Retrieval-only evaluation using a Hit@k / Recall@k proxy.
"""

import os
import json

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

CHROMA_DIR = os.path.join("TP4", "chroma_db")
COLLECTION_NAME = "tp4_rag"
QUESTIONS_PATH = os.path.join("TP4", "eval", "questions.json")

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
TOP_K = 5
PORT = "11551"


def main():

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    emb = OllamaEmbeddings(
        base_url=f"http://127.0.0.1:{PORT}",
        model=EMBEDDING_MODEL
    )

    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=emb,
        persist_directory=CHROMA_DIR
    )

    retriever = vectordb.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    ok = 0
    total = len(dataset)

    print("=" * 80)
    print(f"[EVAL] Hit@{TOP_K} (expected document type in top-k)")
    print("=" * 80)

    for ex in dataset:

        qid = ex["id"]
        question = ex["question"]
        expected = ex["expected_doc_type"]

        docs = retriever.invoke(question)

        types = [
            d.metadata.get("doc_type", "unknown")
            for d in docs
        ]

        hit = expected in types
        ok += int(hit)

        print(f"\n[{qid}] {question}")
        print(f"    Expected: {expected}")
        print(f"    Retrieved: {types}")
        print(f"    Hit: {hit}")

    score = ok / total if total else 0.0

    print("\n" + "=" * 80)
    print(f"[FINAL SCORE] {ok}/{total} = {score:.2%}")
    print("=" * 80)


if __name__ == "__main__":
    main()
