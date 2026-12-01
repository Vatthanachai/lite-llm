"""Generate reproducible, split-specific reasoning examples."""
import argparse
import json
import random
from pathlib import Path

from light_llm.client import SYSTEM


def cases(split, count, seed):
    rng = random.Random(seed)
    ranges = {"train": range(1, 10), "validation": range(11, 20), "test": range(21, 40)}
    values = list(ranges[split])
    if split == "test":
        arithmetic = "A shelf held {a} books. Another {b} books were added. How many books are on the shelf?"
        ordering = "Arrange these values from smallest to largest: {a}, {b}, {c}. Separate them with commas."
        memory = "A parcel has label {a}. A second parcel has label {b}. Remember both labels."
        question = "What is the label of the first parcel? Reply with the number."
    elif split == "validation":
        arithmetic = "There were {a} birds. Then {b} more landed. How many birds are there?"
        ordering = "Put these numbers in increasing order: {a}, {b}, {c}."
        memory = "The blue box has number {a} and the red box has number {b}. Remember the numbers."
        question = "What number is on the blue box? Reply with the number."
    else:
        arithmetic = "I have {a} pencils and get {b} more. How many pencils do I have?"
        ordering = "Sort these numbers from low to high: {a}, {b}, {c}."
        memory = "The green card says {a} and the yellow card says {b}. Remember the numbers."
        question = "What number is on the green card? Reply with the number."
    for category in ("arithmetic", "ordering", "memory"):
        seen = set()
        while len(seen) < count:
            a, b, c = rng.sample(values, 3)
            key = (a, b) if category != "ordering" else (a, b, c)
            if key in seen:
                continue
            seen.add(key)
            if category == "arithmetic":
                prompt = arithmetic.format(a=a, b=b)
                answer = str(a + b)
                explanation = f"{a} + {b} = {answer}."
                history = []
            elif category == "ordering":
                prompt = ordering.format(a=a, b=b, c=c)
                answer = ", ".join(map(str, sorted((a, b, c))))
                explanation = f"From smallest to largest, the numbers are {answer}."
                history = []
            else:
                history = [
                    {"role": "user", "content": memory.format(a=a, b=b)},
                    {"role": "assistant", "content": "I will remember both numbers."},
                ]
                prompt = question
                answer = str(a)
                explanation = f"The first item has number {answer}."
            yield {"id": f"{split}-{category}-{len(seen):03d}", "category": category,
                   "history": history, "prompt": prompt, "answer": answer, "explanation": explanation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 60), ("validation", 60), ("test", 60)):
        path = args.output / f"{split}.jsonl"
        if path.exists():
            raise ValueError(f"output already exists: {path}")
        rows = list(cases(split, count, args.seed))
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        if split == "train":
            training = []
            for row in rows:
                for mode in ("direct", "thinking"):
                    instruction = "Answer only." if mode == "direct" else "Explain briefly, then answer."
                    prompt = f"{row['prompt']}\n{instruction}"
                    answer = row["answer"] if mode == "direct" else f"{row['explanation']} Answer: {row['answer']}"
                    messages = [{"role": "system", "content": SYSTEM}, *row["history"],
                                {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
                    training.append({"messages": messages})
            (args.output / "sft.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in training), encoding="utf-8"
            )
    (args.output / "manifest.json").write_text(
        json.dumps({"seed": args.seed, "generator": "training.reasoning_data", "cases_per_category": 60}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
