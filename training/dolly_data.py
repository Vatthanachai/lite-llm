"""Prepare a pinned third-party mirror of Databricks' CC BY-SA 3.0 Dolly dataset."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from urllib.request import urlopen

from light_llm.client import SYSTEM


URL = "https://raw.githubusercontent.com/zinccat/dolly_chinese/main/databricks-dolly-15k.jsonl"
SHA256 = "4b4981dc65a58e530ec86c0074ea2bd4e465615c0e80cec5218853e6ac512a9a"


def normalize(value):
    return " ".join(value.casefold().split())


def main():
    from transformers import LlamaTokenizerFast

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output directory already exists")
    with urlopen(URL, timeout=60) as response:
        data = response.read(15_000_001)
    if len(data) > 15_000_000 or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Dolly mirror hash does not match the pinned version")
    tokenizer = LlamaTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    context_length = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))["max_position_embeddings"]
    evaluation = json.loads(Path("eval/english_chat.json").read_text(encoding="utf-8"))
    evaluation_prompts = [normalize(turn[0]) for case in evaluation for turn in case["turns"]]
    seen = set()
    rows = []
    rejected = {"invalid": 0, "duplicate": 0, "evaluation_overlap": 0, "too_long": 0}
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        instruction, context, answer = (row.get(name, "") for name in ("instruction", "context", "response"))
        if not all(isinstance(value, str) for value in (instruction, context, answer)) or not instruction.strip() or not answer.strip():
            rejected["invalid"] += 1
            continue
        key = normalize(instruction)
        if key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(key)
        if any(len(prompt) >= 20 and (prompt in key or key in prompt) for prompt in evaluation_prompts):
            rejected["evaluation_overlap"] += 1
            continue
        prompt = instruction.strip()
        if context.strip():
            prompt += "\n\nContext:\n" + context.strip()
        if any(token in value for value in (prompt, answer) for token in ("<s>", "</s>", "<unk>", "<pad>")):
            rejected["invalid"] += 1
            continue
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer.strip()}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=True)
        if len(rendered) > context_length:
            rejected["too_long"] += 1
            continue
        rows.append({"messages": messages, "category": row.get("category", ""),
                     "source": URL, "revision": f"sha256:{SHA256}", "license": "CC-BY-SA-3.0"})
    random.Random(args.seed).shuffle(rows)
    validation_count = max(1, len(rows) // 10)
    splits = {"validation": rows[:validation_count], "train": rows[validation_count:]}
    args.output.mkdir(parents=True)
    for name, records in splits.items():
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8"
        )
    manifest = {"source": URL, "sha256": SHA256, "seed": args.seed, "rejected": rejected,
                "splits": {name: len(records) for name, records in splits.items()},
                "upstream": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
                "license": "CC-BY-SA-3.0", "note": "Third-party mirror differs from the current upstream file hash."}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
