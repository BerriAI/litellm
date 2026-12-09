import json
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
from typing import Final, Literal, TypeAlias

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, object_value, string_value
from integration._support.ports import allocate_port
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.responses_stream import completed, created, data_frames, delta, frame, sse_events
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import read_body
from pydantic import JsonValue

_MODEL: Final = "retry-stream"
_PIECES: Final = ("first part", " and final part")
_ANSWER: Final = "".join(_PIECES)
_MESSAGES: Final = [{"role": "user", "content": "Test the stream after a connection reset."}]
_REJECTION: Final = "The upstream rejected the retried request."
_Outcome: TypeAlias = Literal["complete", "buffered", "retry-reset", "retry-rejected", "truncated"]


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


def _buffered_reply(body: Mapping[str, JsonValue]) -> bytes:
    completion: Final = {
        "id": "chatcmpl-retry",
        "object": "chat.completion",
        "created": 1,
        "model": body["model"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": _ANSWER}, "finish_reason": "stop"}],
    }
    return json.dumps(completion).encode()


@contextmanager
def _upstream(
    tls: ssl.SSLContext, port: int, outcome: _Outcome, first_delta_seen: threading.Event
) -> Iterator[tuple[SimpleQueue[None], SimpleQueue[tuple[str, str, Mapping[str, JsonValue]]]]]:
    connections: Final[SimpleQueue[None]] = SimpleQueue()
    requests: Final[SimpleQueue[tuple[str, str, Mapping[str, JsonValue]]]] = SimpleQueue()

    class Handler(socketserver.BaseRequestHandler):
        request: socket.socket

        def handle(self) -> None:
            self.request.settimeout(5)
            if connections.qsize() == 1 or outcome == "retry-reset":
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
                if outcome in ("buffered", "retry-rejected"):
                    rejected: Final = outcome == "retry-rejected"
                    status: Final = b"400 Bad Request" if rejected else b"200 OK"
                    payload: Final = (
                        json.dumps({"error": {"message": _REJECTION, "type": "invalid_request_error"}}).encode()
                        if rejected
                        else _buffered_reply(body)
                    )
                    peer.sendall(
                        b"HTTP/1.1 "
                        + status
                        + b"\r\nContent-Type: application/json"
                        + f"\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                        + payload
                    )
                    return
                head, tail = _upstream_frames(path, body)
                peer.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                    + f"Content-Length: {len(head) + len(tail)}\r\nConnection: close\r\n\r\n".encode()
                )
                with suppress(ConnectionError, ssl.SSLEOFError):
                    peer.sendall(head)
                    first_delta_seen.wait()
                    if outcome != "truncated":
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


def _read_stream(
    proxy: Gateway, endpoint: str, payload: Mapping[str, JsonValue], first_delta_seen: threading.Event
) -> tuple[int, str, bool]:
    try:
        with proxy.client.stream(
            "POST", endpoint, json=payload, headers={"Authorization": f"Bearer {proxy.key}"}
        ) as response:
            def observe(line: str) -> str:
                if line.startswith("data: ") and _PIECES[0] in line:
                    first_delta_seen.set()
                return line

            return response.status_code, "\n".join(map(observe, response.iter_lines())), first_delta_seen.is_set()
    finally:
        first_delta_seen.set()


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize(
    ("endpoint", "model", "upstream_path", "payload", "outcome"),
    (
        ("/v1/chat/completions", "hosted_vllm/gpt-5.6", "/chat/completions", {"messages": _MESSAGES}, "complete"),
        (
            "/v1/messages",
            "hosted_vllm/gpt-5.6",
            "/chat/completions",
            {"messages": _MESSAGES, "max_tokens": 32},
            "complete",
        ),
        (
            "/v1/responses",
            "openai/gpt-6",
            "/responses",
            {"input": "Test the stream after a connection reset."},
            "complete",
        ),
        ("/v1/chat/completions", "hosted_vllm/gpt-5.6", "/chat/completions", {"messages": _MESSAGES}, "buffered"),
        ("/v1/chat/completions", "hosted_vllm/gpt-5.6", "/chat/completions", {"messages": _MESSAGES}, "retry-reset"),
        ("/v1/chat/completions", "hosted_vllm/gpt-5.6", "/chat/completions", {"messages": _MESSAGES}, "retry-rejected"),
        ("/v1/responses", "openai/gpt-6", "/responses", {"input": "Send one delta, then close."}, "truncated"),
    ),
    ids=("chat-completions", "messages", "responses", "buffered", "retry-reset", "retry-rejected", "truncated"),
)
def test_response_after_a_connection_reset(
    gateway: Gateway,
    tmp_path: Path,
    endpoint: str,
    model: str,
    upstream_path: str,
    payload: Mapping[str, JsonValue],
    outcome: _Outcome,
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
    first_delta_seen: Final = threading.Event()
    with (
        owned_proxy(gateway, tmp_path, {"SSL_CERT_FILE": str(cert)}, config=config, workers=2) as proxy,
        _upstream(server_context(cert, key), port, outcome, first_delta_seen) as (connections, requests),
    ):
        stream: Final = outcome != "buffered"
        body: Final = {"model": _MODEL, "stream": stream, **payload}
        if outcome in ("complete", "truncated"):
            status, text, first_delta_observed = _read_stream(proxy, endpoint, body, first_delta_seen)
            assert first_delta_observed, text
        else:
            response: Final = proxy.request("POST", endpoint, body)
            status, text = response.status_code, response.text
        observed: Final = tuple(requests.get_nowait() for _ in range(requests.qsize()))
        assert connections.qsize() == 2, text
        if outcome == "retry-reset":
            assert observed == (), observed
            assert status == 500, text
            error: Final = object_value(JSON_OBJECT.validate_json(text)["error"])
            assert (error["type"], error["code"]) == ("internal_server_error", "500"), text
            return
        assert tuple((method, path, body["stream"]) for method, path, body in observed) == (
            ("POST", upstream_path, stream),
        ), text
        if outcome == "buffered":
            assert status == 200, text
            choice: Final = json.loads(text)["choices"][0]
            assert (choice["message"]["content"], choice["finish_reason"]) == (_ANSWER, "stop"), text
            return
        if outcome == "retry-rejected":
            assert status == 400 and _REJECTION in json.loads(text)["error"]["message"], text
            return
        if outcome == "truncated":
            assert status == 200 and _stream_result(endpoint, text) == (_PIECES[0], False), (status, text)
            assert sum(event["type"] == "response.failed" for event in data_frames(text)) == 1, text
            return
        assert status == 200 and _stream_result(endpoint, text) == (_ANSWER, True), (status, text)
