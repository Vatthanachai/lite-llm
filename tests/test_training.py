import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from training.__main__ import IGNORE, build_tokenizer, chat_examples


DEMO = Path(__file__).resolve().parent.parent / "training" / "demo"
TOKENIZER_DEPS = all(find_spec(name) for name in ("transformers", "sentencepiece", "google", "google.protobuf"))


@unittest.skipUnless(TOKENIZER_DEPS, "training dependencies are required")
class TrainingTests(unittest.TestCase):
    def test_inference_prefix_matches_sft_and_only_assistant_targets_are_scored(self):
        with tempfile.TemporaryDirectory() as work:
            tokenizer = build_tokenizer(DEMO / "pretrain.jsonl", 512, Path(work))
            path = DEMO / "sft.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            for row, (ids, labels) in zip(rows, chat_examples(path, tokenizer, 256), strict=True):
                messages = row["messages"]
                prefix = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
                prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
                self.assertEqual(ids[:len(prefix_ids)], prefix_ids)
                self.assertTrue(all(label == IGNORE for label in labels[:len(prefix_ids)]))
                answers = "".join(
                    message["content"] + tokenizer.eos_token for message in messages if message["role"] == "assistant"
                )
                self.assertEqual(tokenizer.decode([label for label in labels if label != IGNORE]), answers)
