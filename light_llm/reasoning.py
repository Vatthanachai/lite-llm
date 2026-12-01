import argparse
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path
from statistics import median

from .client import ChatError, Client


def main():
    parser = argparse.ArgumentParser(description="Compare reasoning modes on a JSONL evaluation split")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="light-llm")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    client = Client(args.base_url, args.model, os.getenv("LIGHT_LLM_API_KEY"))
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("evaluation split is empty")
    results = []
    for row in rows:
        for mode in ("direct", "thinking"):
            instruction = "Answer only." if mode == "direct" else "Explain briefly, then answer."
            messages = [*row["history"], {"role": "user", "content": f"{row['prompt']}\n{instruction}"}]
            try:
                reply = client.chat(messages, temperature=0, max_tokens=args.max_tokens, usage=True)
            except ChatError as error:
                raise SystemExit(f"{row['id']} ({mode}): {error}") from error
            answer = reply.text.strip()
            if mode == "thinking":
                match = re.search(r"(?i)\banswer\s*:\s*(.+?)\s*$", answer)
                answer = match.group(1) if match else ""
            expected = row["answer"]
            if row["category"] == "ordering":
                correct = bool(re.fullmatch(r"\s*\d+\s*,\s*\d+\s*,\s*\d+\s*[.]?\s*", answer)) and [
                    int(value) for value in re.findall(r"\d+", answer)
                ] == [int(value) for value in re.findall(r"\d+", expected)]
            else:
                correct = bool(re.fullmatch(r"\s*\d+\s*[.]?\s*", answer)) and int(re.search(r"\d+", answer).group()) == int(expected)
            results.append({
                "id": row["id"], "category": row["category"], "mode": mode, "expected": expected,
                "response": reply.text, "correct": correct, "ttft_seconds": reply.first_token_seconds,
                "elapsed_seconds": reply.elapsed_seconds, "generation_seconds": reply.generation_seconds,
                "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
            })
            print(f"{row['id']} {mode}: {'pass' if correct else 'fail'}", flush=True)
    summary = {}
    for mode in ("direct", "thinking"):
        subset = [row for row in results if row["mode"] == mode]
        totals = Counter(row["category"] for row in subset)
        passed = Counter(row["category"] for row in subset if row["correct"])
        times = sorted(row["ttft_seconds"] for row in subset)
        rates = [
            (row["completion_tokens"] - 1) / row["generation_seconds"]
            for row in subset
            if row["completion_tokens"] is not None and row["completion_tokens"] > 1 and row["generation_seconds"] > 0
        ]
        summary[mode] = {
            "correct": sum(passed.values()), "total": len(subset),
            "categories": {key: {"correct": passed[key], "total": total} for key, total in totals.items()},
            "median_elapsed_seconds": median(row["elapsed_seconds"] for row in subset) if subset else None,
            "p95_ttft_seconds": times[math.ceil(0.95 * len(times)) - 1],
            "median_generation_tokens_per_second": median(rates) if len(rates) == len(subset) else None,
        }
    review = []
    rng = random.Random(42)
    for mode in ("direct", "thinking"):
        for category in ("arithmetic", "ordering", "memory"):
            pool = [row["id"] for row in results if row["mode"] == mode and row["category"] == category]
            review.extend({"mode": mode, "id": key} for key in rng.sample(pool, min(10, len(pool))))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "summary": summary, "review_sample_seed": 42,
                                      "review_sample": review, "results": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
