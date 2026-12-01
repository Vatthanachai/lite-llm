"""Filter a previously split SFT dataset for a checkpoint's context window."""
import argparse
import json
from pathlib import Path

from .__main__ import chat_messages


def main():
    from transformers import LlamaTokenizerFast

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("output already exists")
    tokenizer = LlamaTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
    length = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))["max_position_embeddings"]
    kept = []
    rejected = 0
    for line in args.data.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        messages = chat_messages(row, args.data)
        if len(tokenizer.apply_chat_template(messages, tokenize=True)) > length:
            rejected += 1
        else:
            kept.append(row)
    if not kept:
        raise ValueError("no examples fit the checkpoint context")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for row in kept:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)}, excluded {rejected} examples")


if __name__ == "__main__":
    main()
