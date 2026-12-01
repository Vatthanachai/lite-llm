"""Measure held-out loss for one or more training checkpoints."""
import argparse
import json
import math
from pathlib import Path

from .__main__ import IGNORE, batch, chat_examples, pretraining_examples


def main():
    import torch
    from transformers import LlamaForCausalLM, LlamaTokenizerFast

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and thread count must be positive")
    torch.set_num_threads(args.threads)
    results = []
    for checkpoint in args.checkpoints:
        metadata = json.loads((checkpoint / "training.json").read_text(encoding="utf-8"))
        if metadata.get("stage") != args.stage:
            raise ValueError(f"{checkpoint}: checkpoint stage does not match")
        tokenizer = LlamaTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
        model = LlamaForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
        loader = pretraining_examples if args.stage == "pretrain" else chat_examples
        examples = list(loader(args.data, tokenizer, model.config.max_position_embeddings))
        if not examples:
            raise ValueError("validation data contains no examples")
        loss_sum = targets = 0
        with torch.no_grad():
            for index in range(0, len(examples), args.batch_size):
                inputs = batch(examples[index:index + args.batch_size], tokenizer.pad_token_id, "cpu")
                count = (inputs["labels"][:, 1:] != IGNORE).sum().item()
                loss_sum += model(**inputs, use_cache=False).loss.item() * count
                targets += count
        if not targets:
            raise ValueError("validation has no targets")
        if not math.isfinite(loss_sum):
            raise ValueError(f"{checkpoint}: non-finite validation loss")
        result = {"checkpoint": str(checkpoint), "validation_loss": loss_sum / targets, "targets": targets}
        print(json.dumps(result), flush=True)
        results.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
