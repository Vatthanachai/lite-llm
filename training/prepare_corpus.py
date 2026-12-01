"""Deduplicate and split a JSONL corpus while retaining source metadata."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = []
    seen = set()
    for number, line in enumerate(args.input.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for field in ("text", "source", "revision", "license"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"line {number}: missing {field}")
        text = " ".join(row["text"].split())
        fingerprint = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
        if fingerprint not in seen:
            seen.add(fingerprint)
            rows.append({**row, "sha256": fingerprint})
    if len(rows) < 10:
        raise ValueError("at least 10 distinct documents are needed for train, validation and test")
    random.Random(args.seed).shuffle(rows)
    size = max(1, len(rows) // 10)
    splits = {"test": rows[:size], "validation": rows[size:2 * size], "train": rows[2 * size:]}
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.output / f"{split}.jsonl" for split in splits]
    if any(path.exists() for path in paths) or (args.output / "manifest.json").exists():
        raise ValueError("output already contains a corpus split or manifest")
    for (split, items), path in zip(splits.items(), paths, strict=True):
        path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    manifest = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(), "seed": args.seed,
        "distinct_documents": len(rows), "splits": {split: len(items) for split, items in splits.items()},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
