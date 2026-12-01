import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from light_llm.__main__ import positive_int, positive_seconds


CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'system' %}System:"
    "{% elif message['role'] == 'user' %}User:{% else %}Assistant:{% endif %}"
    "{{ '\\n' }}{{ message['content'] }}"
    "{% if message['role'] == 'assistant' %}{{ eos_token }}{% endif %}{{ '\\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:\\n' }}{% endif %}"
)
IGNORE = -100


def records(path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
                yield record
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def documents(path):
    for row in records(path):
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}: every pretraining record needs nonempty text")
        yield text.strip()


def build_tokenizer(path, vocab_size, work):
    import sentencepiece as spm
    from transformers import LlamaTokenizerFast

    model_prefix = work / "tokenizer"
    spm.SentencePieceTrainer.train(
        sentence_iterator=tokenizer_lines(path),
        model_prefix=str(model_prefix), model_type="bpe", vocab_size=vocab_size,
        byte_fallback=True, hard_vocab_limit=False, character_coverage=1.0,
        normalization_rule_name="identity", remove_extra_whitespaces=False,
        unk_id=0, bos_id=1, eos_id=2, pad_id=3, pad_piece="<pad>",
        num_threads=1, minloglevel=1,
    )
    tokenizer = LlamaTokenizerFast(
        vocab_file=str(model_prefix.with_suffix(".model")), pad_token="<pad>", legacy=True,
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def tokenizer_lines(path):
    for document in documents(path):
        for line in document.splitlines():
            for start in range(0, len(line), 1000):
                excerpt = line[start:start + 1000]
                if excerpt.strip():
                    yield excerpt


def pretraining_examples(path, tokenizer, context):
    pending = []
    for doc in documents(path):
        pending.extend([tokenizer.bos_token_id, *tokenizer.encode(doc, add_special_tokens=False), tokenizer.eos_token_id])
        for start in range(0, len(pending) - context + 1, context):
            chunk = pending[start:start + context]
            yield chunk, chunk
        pending = pending[len(pending) // context * context:]
    if len(pending) > 1:
        yield pending, pending


def chat_messages(row, path):
    messages = row.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{path}: each chat record needs a messages list")
    roles = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError(f"{path}: each message needs a role and nonempty text content")
        if any(token in message["content"] for token in ("<s>", "</s>", "<unk>", "<pad>")):
            raise ValueError(f"{path}: message contains a reserved tokenizer token")
        roles.append(message.get("role"))
    turns = roles[1:] if roles[0] == "system" else roles
    if not turns or len(turns) % 2 or turns != ["user", "assistant"] * (len(turns) // 2):
        raise ValueError(f"{path}: expected optional system followed by user/assistant pairs")
    return messages


def chat_examples(path, tokenizer, context):
    for row in records(path):
        messages = chat_messages(row, path)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.input_ids
        if len(ids) > context:
            raise ValueError(f"{path}: a chat contains {len(ids)} tokens and exceeds context {context}")
        spans = []
        for index, message in enumerate(messages):
            if message["role"] == "assistant":
                prefix = tokenizer.apply_chat_template(messages[:index], tokenize=False, add_generation_prompt=True)
                end = len(prefix) + len(message["content"]) + len(tokenizer.eos_token)
                spans.append((len(prefix), end))
        labels = [
            token if any(begin < end and stop > start for start, end in spans) else IGNORE
            for token, (begin, stop) in zip(ids, encoded.offset_mapping, strict=True)
        ]
        if not any(label != IGNORE for label in labels[1:]):
            raise ValueError(f"{path}: tokenization yielded no assistant targets")
        yield ids, labels


def batch(examples, pad_id, device):
    import torch

    width = max(len(ids) for ids, _ in examples)
    return {
        "input_ids": torch.tensor([ids + [pad_id] * (width - len(ids)) for ids, _ in examples], device=device),
        "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in examples], device=device),
        "labels": torch.tensor([labels + [IGNORE] * (width - len(labels)) for _, labels in examples], device=device),
    }


def train(args, model, tokenizer, examples, validation, device):
    import torch

    if not examples or validation == []:
        raise ValueError("train and validation inputs must each provide trainable examples")
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    sampler = torch.Generator().manual_seed(args.seed)
    losses = []
    for step in range(args.steps):
        indices = torch.randint(len(examples), (args.batch_size,), generator=sampler).tolist()
        inputs = batch([examples[index] for index in indices], tokenizer.pad_token_id, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**inputs, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite training loss at step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.steps:
            print(f"step {step + 1}/{args.steps} loss={losses[-1]:.4f}", flush=True)

    metrics = {"first_batch_loss": losses[0], "last_batch_loss": losses[-1]}
    if validation is not None:
        model.eval()
        total_loss = targets = 0
        with torch.no_grad():
            for start in range(0, len(validation), args.batch_size):
                inputs = batch(validation[start:start + args.batch_size], tokenizer.pad_token_id, device)
                count = (inputs["labels"][:, 1:] != IGNORE).sum().item()
                total_loss += model(**inputs, use_cache=False).loss.item() * count
                targets += count
        metrics["validation_loss"] = total_loss / targets
        if not math.isfinite(metrics["validation_loss"]):
            raise ValueError("non-finite validation loss")
    return metrics


def save_checkpoint(output, model, tokenizer, report):
    # Stage next to the output so it inherits the parent's access permissions.
    # Windows temporary directories restrict access from WSL and Docker.
    staging = output.parent / f".{output.name}-{uuid4().hex}.tmp"
    staging.mkdir()
    try:
        model.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        (staging / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def execute(args):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizerFast

    if args.output.exists():
        raise ValueError(f"output already exists: {args.output}")
    if args.validation and args.data.resolve() == args.validation.resolve():
        raise ValueError("use a separate file for validation")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
        work = Path(scratch)
        if args.stage == "pretrain":
            if args.context < 2 or args.hidden_size % (2 * args.heads):
                raise ValueError("context must be at least 2 and each attention head must have an even width")
            tokenizer = build_tokenizer(args.data, args.vocab_size, work)
            config = LlamaConfig(
                vocab_size=len(tokenizer), hidden_size=args.hidden_size, intermediate_size=args.intermediate_size,
                num_hidden_layers=args.layers, num_attention_heads=args.heads, num_key_value_heads=args.heads,
                max_position_embeddings=args.context, tie_word_embeddings=True,
                bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
            model = LlamaForCausalLM(config)
            load_examples = pretraining_examples
        else:
            if not args.checkpoint.is_dir():
                raise ValueError("SFT requires a checkpoint directory created by pretrain")
            metadata = json.loads((args.checkpoint / "training.json").read_text(encoding="utf-8"))
            if metadata.get("stage") != "pretrain":
                raise ValueError("SFT requires a checkpoint created by pretrain")
            tokenizer = LlamaTokenizerFast.from_pretrained(args.checkpoint, local_files_only=True)
            model = LlamaForCausalLM.from_pretrained(args.checkpoint, local_files_only=True)
            load_examples = chat_examples
        context = model.config.max_position_embeddings
        examples = list(load_examples(args.data, tokenizer, context))
        validation = list(load_examples(args.validation, tokenizer, context)) if args.validation else None
        parameters = sum(param.numel() for param in model.parameters())
        print(f"{args.stage}: {parameters:,} parameters, {len(examples):,} training examples on {device}", flush=True)
        metrics = train(args, model, tokenizer, examples, validation, device)
        report = {
            "stage": args.stage, "parameters": parameters, "vocab_size": len(tokenizer), "context": context,
            "seed": args.seed, "steps": args.steps, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "device": device, **metrics,
        }
        save_checkpoint(args.output, model, tokenizer, report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train light-llm from randomly initialized weights")
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("pretrain", "sft"):
        command = commands.add_parser(stage)
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--validation", type=Path)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--steps", type=positive_int, default=30)
        command.add_argument("--batch-size", type=positive_int, default=4)
        command.add_argument("--learning-rate", type=positive_seconds, default=0.001 if stage == "pretrain" else 0.0005)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--threads", type=positive_int, default=4)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        if stage == "pretrain":
            command.add_argument("--vocab-size", type=positive_int, default=512)
            command.add_argument("--context", type=positive_int, default=256)
            command.add_argument("--hidden-size", type=positive_int, default=64)
            command.add_argument("--intermediate-size", type=positive_int, default=128)
            command.add_argument("--layers", type=positive_int, default=2)
            command.add_argument("--heads", type=positive_int, default=2)
        else:
            command.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    try:
        execute(args)
    except ImportError as error:
        parser.exit(1, f"Missing training dependency: {error}. Install requirements-training.txt.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
