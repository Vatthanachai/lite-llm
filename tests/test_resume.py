import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


HAS_TRAINING_DEPS = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "sentencepiece"))


@unittest.skipUnless(HAS_TRAINING_DEPS, "training dependencies are required")
class ResumeTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_training(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from training.__main__ import train

        class Tokenizer:
            pad_token_id = 0

            def save_pretrained(self, path):
                (path / "test-tokenizer").write_text("fixture")

        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        ))
        examples = [([1, 3, 4, 2], [1, 3, 4, 2]), ([1, 5, 6, 2], [1, 5, 6, 2])]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common = dict(steps=4, batch_size=1, seed=42, learning_rate=0.001,
                          signature={"fixture": True}, max_seconds=10, save_every=2, stage="pretrain")
            full = SimpleNamespace(**common, output=root / "full", resume=None)
            train(full, model, Tokenizer(), examples, None, "cpu")
            checkpoint = root / "full-step-00000002"
            resumed_model = LlamaForCausalLM.from_pretrained(checkpoint, local_files_only=True)
            resume = SimpleNamespace(**common, output=root / "resumed", resume=checkpoint)
            train(resume, resumed_model, Tokenizer(), examples, None, "cpu")
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, resumed_model.state_dict()[name]), name)
