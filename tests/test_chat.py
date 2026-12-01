import io
import unittest
from contextlib import redirect_stdout
from time import perf_counter
from unittest.mock import Mock

from light_llm.__main__ import send
from light_llm.client import ChatError, read_stream


class ChatTests(unittest.TestCase):
    def test_stream_handles_role_usage_and_text_events(self):
        stream = io.BytesIO(
            b': keepalive\r\n\r\n'
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\r\n\r\n'
            b'data: {"choices":[\r\n'
            b'data: {"delta":{"content":"Hello"}}]}\r\n\r\n'
            b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
            b'data: {"choices":[{"finish_reason":"stop","delta":{}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":2}}\n\n'
            b'data: [DONE]\n\n'
        )
        chunks = []
        reply = read_stream(stream, perf_counter(), chunks.append)
        self.assertEqual(chunks, ["Hello", " world"])
        self.assertEqual(reply.text, "Hello world")
        self.assertEqual((reply.prompt_tokens, reply.completion_tokens), (20, 2))

    def test_partial_stream_does_not_update_history(self):
        def interrupted_chat(messages, *, max_tokens, on_text):
            stream = io.BytesIO(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
            return read_stream(stream, perf_counter(), on_text)

        client = Mock()
        client.chat.side_effect = interrupted_chat
        previous = {"role": "assistant", "content": "Earlier reply"}
        history = [previous]
        with redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(ChatError, "before completion"):
                send(client, history, "New question", 256)
        self.assertEqual(history, [previous])
        self.assertEqual(output.getvalue(), "partial\n")
