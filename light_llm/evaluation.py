import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from .client import ChatError


CASES = Path(__file__).resolve().parent.parent / "eval" / "english_chat.json"
BENCHMARK_PROMPTS = (
    "Explain to a beginner how a bicycle's gears work. Write at least 120 words.",
    "Write a short guide to planning a weekend picnic. Write at least 120 words.",
    "Explain how to organize a small bookshelf. Write at least 120 words.",
    "Describe how to care for a houseplant. Write at least 120 words.",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(report, path=None):
    output = json.dumps(report, indent=2, ensure_ascii=True)
    if path is None:
        print(output)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n", encoding="utf-8")


def message(role, content):
    return {"role": role, "content": content}


def smoke(args, client):
    history = [message("user", "Remember that my favorite color is blue. Reply only with OK.")]
    for expected in ("ok", "blue"):
        chunks = []
        reply = client.chat(history, max_tokens=16, temperature=0, on_text=chunks.append)
        if not chunks or "".join(chunks) != reply.text:
            raise ChatError("Streaming did not deliver the complete reply")
        if reply.text.strip().casefold() != expected:
            raise ChatError(f"Expected {expected!r}, got {reply.text!r}")
        history.extend([
            message("assistant", reply.text),
            message("user", "What is my favorite color? Reply with only the color."),
        ])
    print("PASS: single-turn, multi-turn and streaming")


def collect(args, client):
    results = []
    for case in read_json(CASES):
        history = []
        turns = []
        for prompt, rubric in case["turns"]:
            history.append(message("user", prompt))
            reply = client.chat(history, max_tokens=256, temperature=0)
            history.append(message("assistant", reply.text))
            turns.append({"prompt": prompt, "answer": reply.text, "rubric": rubric})
        results.append({"id": case["id"], "category": case["category"], "turns": turns})
    emit({"model": client.model, "results": results}, args.output)


def score(args):
    cases = read_json(CASES)
    decisions = read_json(args.reviews)
    expected = {case["id"] for case in cases}
    if not isinstance(decisions, dict) or set(decisions) != expected:
        raise ValueError("Reviews must contain exactly one true or false per case ID")
    if any(type(decision) is not bool for decision in decisions.values()):
        raise ValueError("Every review decision must be true or false")
    passed = sum(decisions.values())
    totals = Counter(case["category"] for case in cases)
    successes = Counter(case["category"] for case in cases if decisions[case["id"]])
    emit({
        "passed": passed, "total": len(cases), "required": 32,
        "categories": {name: {"passed": successes[name], "total": total} for name, total in totals.items()},
    })
    return int(passed < 32)


def benchmark(args, client):
    warmup = client.chat([message("user", "Reply in English with just the word Hello.")], max_tokens=8, temperature=0)
    samples = []
    for index in range(args.samples):
        task = BENCHMARK_PROMPTS[index % len(BENCHMARK_PROMPTS)]
        prompt = f"Exercise {index + 1}. {task}"
        reply = client.chat([message("user", prompt)], max_tokens=96, temperature=0, usage=True)
        if not reply.prompt_tokens or not reply.completion_tokens:
            raise ChatError("Benchmark requires prompt and completion token usage in the stream")
        if reply.prompt_tokens > 512 or reply.completion_tokens < 2 or reply.generation_seconds <= 0:
            raise ChatError("Benchmark reply fell outside the prompt or generation limits")
        samples.append({
            "prompt_tokens": reply.prompt_tokens,
            "completion_tokens": reply.completion_tokens,
            "ttft_seconds": reply.first_token_seconds,
            "tokens_per_second": (reply.completion_tokens - 1) / reply.generation_seconds,
        })
    times = sorted(sample["ttft_seconds"] for sample in samples)
    p95 = times[math.ceil(0.95 * len(times)) - 1]
    throughput = median(sample["tokens_per_second"] for sample in samples)
    passed = p95 <= 4 and throughput >= 8
    emit({
        "model": client.model, "warmup_request_seconds": warmup.elapsed_seconds,
        "p95_ttft_seconds": p95, "median_tokens_per_second": throughput,
        "meets_windows_target": passed, "samples": samples,
    }, args.output)
    return int(not passed)


def add_evaluation_commands(commands, connection, positive_int):
    smoke_parser = commands.add_parser("smoke", parents=[connection], help="Check the chat API contract")
    smoke_parser.set_defaults(run=smoke, needs_client=True)
    collect_parser = commands.add_parser("collect", parents=[connection], help="Collect answers for manual review")
    collect_parser.add_argument("--output", type=Path)
    collect_parser.set_defaults(run=collect, needs_client=True)
    score_parser = commands.add_parser("score", help="Check completed manual reviews against the quality gate")
    score_parser.add_argument("reviews", type=Path)
    score_parser.set_defaults(run=score, needs_client=False)
    benchmark_parser = commands.add_parser("benchmark", parents=[connection], help="Measure warm chat performance")
    benchmark_parser.add_argument("--samples", type=positive_int, default=20)
    benchmark_parser.add_argument("--output", type=Path)
    benchmark_parser.set_defaults(run=benchmark, needs_client=True)
