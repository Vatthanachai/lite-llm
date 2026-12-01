import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from light_llm import reasoning


class ReasoningEvaluationTests(unittest.TestCase):
    def test_scores_modes_and_records_review_sample(self):
        rows = [
            {"id": "math", "category": "arithmetic", "history": [], "prompt": "Add 2 and 3.", "answer": "5"},
            {"id": "order", "category": "ordering", "history": [], "prompt": "Sort 3, 1, 2.", "answer": "1, 2, 3"},
            {"id": "memory", "category": "memory", "history": [], "prompt": "Recall 4.", "answer": "4"},
        ]
        replies = iter(("5", "2 + 3 = 5. Answer: 5", "1, 2, 3", "Answer: 1, 2, 3", "wrong", "The answer is 4."))

        class Client:
            def __init__(self, *args):
                pass

            def chat(self, *args, **kwargs):
                return SimpleNamespace(text=next(replies), first_token_seconds=0.2, elapsed_seconds=0.5,
                                       generation_seconds=0.3, prompt_tokens=10, completion_tokens=3)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "cases.jsonl"
            output = root / "report.json"
            data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with patch("sys.argv", ["reasoning", "--data", str(data), "--output", str(output)]), patch.object(reasoning, "Client", Client):
                reasoning.main()
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["direct"]["correct"], 2)
            self.assertEqual(report["summary"]["thinking"]["correct"], 2)
            self.assertEqual(len(report["review_sample"]), 6)
