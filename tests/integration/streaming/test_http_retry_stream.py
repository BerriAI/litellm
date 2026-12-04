import json
import select
import socket
import socketserver
import ssl
import struct
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from itertools import chain
from pathlib import Path
from queue import SimpleQueue
from typing import Final

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, object_value, string_value
from integration._support.ports import allocate_port
from integration._support.process import owned_proxy
from integration._support.responses_stream import completed, created, data_frames, delta, frame, sse_events
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import read_body
from pydantic import JsonValue

_MODEL: Final = "retry-stream"
_PIECES: Final = ("first part", " and final part")
_ANSWER: Final = "".join(_PIECES)
_MESSAGES: Final = [{"role": "user", "content": "Test the stream after a connection reset."}]


def _chat_frame(body: Mapping[str, JsonValue], content: str, finish_reason: str | None = None) -> bytes:
    chunk: Final = {
        "id": "chatcmpl-retry",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content} if finish_reason is None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _upstream_frames(path: str, body: Mapping[str, JsonValue]) -> tuple[bytes, bytes]:
    if path.endswith("/responses"):
        identity: Final = "resp_retry"
        return (
            frame(created(identity)) + frame(delta(identity, _PIECES[0])),
            frame(delta(identity, _PIECES[1])) + frame(completed(identity, _ANSWER)),
        )
    return (
        _chat_frame(body, _PIECES[0]),
        _chat_frame(body, _PIECES[1]) + _chat_frame(body, "", "stop") + b"data: [DONE]\n\n",
    )


@contextmanager
def _upstream(
    tls: ssl.SSLContext, port: int
) -> Iterator[tuple[SimpleQueue[None], SimpleQueue[tuple[str, str, Mapping[str, JsonValue]]]]]:
    connections: Final[SimpleQueue[None]] = SimpleQueue()
    requests: Final[SimpleQueue[tuple[str, str, Mapping[str, JsonValue]]]] = SimpleQueue()

    class Handler(socketserver.BaseRequestHandler):
        request: socket.socket

        def handle(self) -> None:
            self.request.settimeout(5)
            if connections.qsize() == 1:
                self.request.recv(1, socket.MSG_PEEK)
                self.request.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.request.close()
                return
            with tls.wrap_socket(self.request, server_side=True) as peer, peer.makefile("rb") as incoming:
                method, path, _version = incoming.readline().decode().split()
                headers: Final = dict(
                    (name.lower(), value.strip())
                    for name, _, value in (line.decode().partition(":") for line in iter(incoming.readline, b"\r\n"))
                )
                body: Final = JSON_OBJECT.validate_json(read_body(headers, incoming))
                requests.put((method, path, body))
                head, tail = _upstream_frames(path, body)
                peer.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    + f"Content-Length: {len(head) + len(tail)}\r\nConnection: close\r\n\r\n".encode()
                )
                if not select.select((peer,), (), (), 0.25)[0]:
                    with suppress(ConnectionError, ssl.SSLEOFError):
                        peer.sendall(head)
                        peer.sendall(tail)

    class Server(socketserver.ThreadingTCPServer):
        def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
            connections.put(None)
            super().process_request(request, client_address)

    with Server(("127.0.0.1", port), Handler) as server:
        thread: Final = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield connections, requests
        finally:
            server.shutdown()
            thread.join()


def _stream_result(endpoint: str, text: str) -> tuple[str, bool]:
    if endpoint == "/v1/messages":
        events: Final = sse_events(text)
        return (
            "".join(
                string_value(object_value(event["delta"]).get("text") or "")
                for name, event in events
                if name == "content_block_delta"
            ),
            any(name == "message_stop" for name, _ in events),
        )
    frames: Final = data_frames(text)
    if endpoint == "/v1/responses":
        return (
            "".join(string_value(event["delta"]) for event in frames if event["type"] == "response.output_text.delta"),
            any(event["type"] == "response.completed" for event in frames),
        )
    choice_lists: Final = tuple(group for event in frames if isinstance(group := event.get("choices"), list))
    choices: Final = tuple(choice for choice in chain.from_iterable(choice_lists) if isinstance(choice, dict))
    return (
        "".join(string_value(object_value(choice["delta"]).get("content") or "") for choice in choices),
        any(choice.get("finish_reason") == "stop" for choice in choices) and text.rstrip().endswith("data: [DONE]"),
    )


@pytest.mark.parametrize(
    ("endpoint", "model", "upstream_path", "payload"),
    (
        ("/v1/chat/completions", "hosted_vllm/gpt-5.6", "/chat/completions", {"messages": _MESSAGES}),
        ("/v1/messages", "hosted_vllm/gpt-5.6", "/chat/completions", {"messages": _MESSAGES, "max_tokens": 32}),
        ("/v1/responses", "openai/gpt-6", "/responses", {"input": "Test the stream after a connection reset."}),
    ),
    ids=("chat-completions", "messages", "responses"),
)
def test_stream_finishes_after_a_connection_reset(
    gateway: Gateway, tmp_path: Path, endpoint: str, model: str, upstream_path: str, payload: Mapping[str, JsonValue]
) -> None:
    port: Final = allocate_port()
    cert, key = write_self_signed_cert(tmp_path)
    config: Final = tmp_path / "retry.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [
                    {
                        "model_name": _MODEL,
                        "litellm_params": {
                            "model": model,
                            "api_base": f"https://127.0.0.1:{port}",
                            "api_key": "synthetic-upstream-key",
                        },
                    }
                ],
                "router_settings": {"num_retries": 0, "disable_cooldowns": True},
            }
        )
    )
    with (
        owned_proxy(gateway, tmp_path, {"SSL_CERT_FILE": str(cert)}, config=config, workers=2) as proxy,
        _upstream(server_context(cert, key), port) as (connections, requests),
    ):
        response: Final = proxy.request("POST", endpoint, {"model": _MODEL, "stream": True, **payload})
        observed: Final = tuple(requests.get_nowait() for _ in range(requests.qsize()))
        assert connections.qsize() == 2, response.text
        assert tuple((method, path, body["stream"]) for method, path, body in observed) == (
            ("POST", upstream_path, True),
        ), response.text
        assert response.status_code == 200 and _stream_result(endpoint, response.text) == (_ANSWER, True), (
            response.status_code,
            response.text,
        )
