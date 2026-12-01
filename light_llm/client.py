import json
from dataclasses import dataclass
from http.client import HTTPException
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


SYSTEM = "You are a helpful assistant. Respond in English. Follow the user's instructions."


class ChatError(Exception):
    pass


@dataclass(frozen=True)
class Reply:
    text: str
    first_token_seconds: float
    generation_seconds: float
    elapsed_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None


class Client:
    def __init__(self, base_url, model, api_key=None, timeout=120):
        url = urlsplit(base_url)
        if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
            raise ValueError("Base URL must be an HTTP(S) API URL such as http://127.0.0.1:8080/v1")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages, *, max_tokens=256, temperature=0.2, on_text=None, usage=False):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": SYSTEM}, *messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if usage:
            body["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, json.dumps(body).encode(), headers)
        try:
            start = perf_counter()
            with urlopen(request, timeout=self.timeout) as response:
                return read_stream(response, start, on_text)
        except HTTPError as error:
            with error:
                detail = error.read(4096).decode(errors="replace").strip()
            raise ChatError(f"HTTP {error.code}: {detail or error.reason}") from error
        except (URLError, OSError, HTTPException) as error:
            raise ChatError(f"Could not complete chat request: {error}") from error
        except (ValueError, TypeError, AttributeError) as error:
            raise ChatError("Invalid chat stream from the server") from error


def read_stream(response, start, on_text):
    parts = []
    first = last = None
    usage = {}
    finished = False
    data_lines = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            data_lines.append(line[5:].removeprefix(b" "))
        if line or not data_lines:
            continue
        payload = b"\n".join(data_lines)
        data_lines.clear()
        if payload == b"[DONE]":
            finished = True
            break
        event = json.loads(payload)
        if event.get("error"):
            raise ChatError(f"Server interrupted chat: {event['error']}")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            content = (choice.get("delta") or {}).get("content")
            if content:
                last = perf_counter()
                if first is None:
                    first = last
                parts.append(content)
                if on_text:
                    on_text(content)
            if choice.get("finish_reason") is not None:
                finished = True
    if not finished:
        raise ChatError("Chat stream ended before completion")
    if first is None:
        raise ChatError("The server completed the stream without a text reply")
    return Reply(
        "".join(parts), first - start, last - first, perf_counter() - start,
        usage.get("prompt_tokens"), usage.get("completion_tokens"),
    )
