import argparse
import math
import os
import sys

from .client import ChatError, Client
from .evaluation import add_evaluation_commands


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def positive_seconds(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def chat(args, client):
    history = []
    if args.prompt is not None:
        send(client, history, args.prompt, args.max_tokens)
        return
    print("English chat. Type /reset to clear history or /quit to exit.")
    while True:
        try:
            prompt = input("You: ").strip()
        except EOFError:
            return
        if prompt == "/quit":
            return
        if prompt == "/reset":
            history.clear()
        elif prompt:
            print("Assistant: ", end="", flush=True)
            try:
                send(client, history, prompt, args.max_tokens)
            except ChatError as error:
                print(f"Error: {error}", file=sys.stderr)


def send(client, history, prompt, max_tokens):
    message = {"role": "user", "content": prompt}
    try:
        reply = client.chat(
            [*history, message], max_tokens=max_tokens,
            on_text=lambda text: print(text, end="", flush=True),
        )
    finally:
        print()
    history.extend([message, {"role": "assistant", "content": reply.text}])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m light_llm")
    connection = argparse.ArgumentParser(add_help=False)
    connection.add_argument("--base-url", default=os.getenv("LIGHT_LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    connection.add_argument("--model", default=os.getenv("LIGHT_LLM_MODEL", "light-llm"))
    connection.add_argument("--timeout", type=positive_seconds, default=120)
    commands = parser.add_subparsers(dest="command", required=True)
    chat_parser = commands.add_parser("chat", parents=[connection], help="Start an English chat")
    chat_parser.add_argument("--prompt", help="Run a single chat turn")
    chat_parser.add_argument("--max-tokens", type=positive_int, default=256)
    chat_parser.set_defaults(run=chat, needs_client=True)
    add_evaluation_commands(commands, connection, positive_int)
    args = parser.parse_args(argv)
    try:
        if args.needs_client:
            client = Client(args.base_url, args.model, os.getenv("LIGHT_LLM_API_KEY"), args.timeout)
            return args.run(args, client)
        return args.run(args)
    except (ChatError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
