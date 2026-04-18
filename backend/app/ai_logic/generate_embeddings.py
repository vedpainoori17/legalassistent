from services.vector_store import vector_store
from utils.logger import logger
import argparse
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))


def load_cases(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info("Loaded %d cases from %s", len(data), path)
    return data


def run(source: str, batch_size: int = 64) -> None:
    vector_store.init()
    cases = load_cases(source)

    texts, metadatas, ids = [], [], []

    for case in cases:
        doc_text = f"{case['case_name']} {case.get('topic', '')} {case['summary']}"
        texts.append(doc_text)
        metadatas.append({
            "case_name": case["case_name"],
            "topic": case.get("topic", ""),
            "year": str(case.get("year", "")),
            "summary": case["summary"][:500],
        })
        ids.append(str(case.get("id", len(ids))))

        if len(texts) >= batch_size:
            vector_store.add_documents(texts, metadatas, ids)
            logger.info("Indexed batch of %d", len(texts))
            texts, metadatas, ids = [], [], []

    if texts:
        vector_store.add_documents(texts, metadatas, ids)
        logger.info("Indexed final batch of %d", len(texts))

    logger.info("Done. All cases indexed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/processed/cases.json")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    run(args.source, args.batch_size)
