"""Combine pretraining documents with an instruction training split."""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    documents = [json.loads(line) for line in args.corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    for line in args.instructions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        messages = row["messages"]
        if [item["role"] for item in messages] != ["system", "user", "assistant"]:
            raise ValueError("instruction examples must contain system, user and assistant messages")
        documents.append({
            "text": messages[1]["content"] + "\n" + messages[2]["content"],
            "source": row["source"], "revision": row["revision"], "license": row["license"],
        })
    random.Random(args.seed).shuffle(documents)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for document in documents:
            output.write(json.dumps(document, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
