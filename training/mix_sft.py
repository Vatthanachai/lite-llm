"""Combine instruction data with repeated conversational examples."""
import argparse
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--conversation", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.output.exists():
        raise ValueError("repeat must be positive and output must not exist")
    def read(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    instructions = read(args.instructions)
    conversations = read(args.conversation)
    if not instructions or not conversations:
        raise ValueError("both training inputs must contain examples")
    rows = instructions + conversations * args.repeat
    random.Random(args.seed).shuffle(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"mixed {len(instructions)} instructions with {len(conversations)} conversations repeated {args.repeat} times")


if __name__ == "__main__":
    main()
