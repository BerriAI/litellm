import json
import os
import socket
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server

RESPONSE_SECONDS: Final = 30
# How long a guarded proxy may take to reset the connection once the stacked request lands.
RESET_WINDOW_SECONDS: Final = 2
MODEL: Final = "pipelined-request-model"


def _config(directory: Path, upstream: str) -> Path:
    config: Final = directory / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": MODEL,
                        "litellm_params": {
                            "model": "openai/gpt-4o-mini",
                            "api_base": upstream + "/v1",
                            "api_key": "<API_KEY>",
                        },
                    }
                ],
                "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"},
            }
        )
    )
    return config


def _chat_request(key: str, prompt: str) -> bytes:
    body: Final = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}]}).encode()
    head: Final = (
        "POST /v1/chat/completions HTTP/1.1\r\nHost: proxy\r\n"
        f"Authorization: Bearer {key}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    )
    return head.encode() + body


def _completion(prompt: str) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"answer to: {prompt}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    ).encode()


def _prompt(request: Request) -> str:
    """The chat prompt, or an empty string for a request the proxy sends on its own with no chat body."""
    return json.loads(request.body)["messages"][0]["content"] if request.body else ""


def _read_response(conn: socket.socket, timeout: float) -> bytes:
    """Read one Content-Length-framed response, as a load balancer would for its next request.

    A reset or close counts as no response: the load balancer turns it into a 502.
    """
    conn.settimeout(timeout)
    data: Final = bytearray()

    def receive_until(done: Callable[[], bool]) -> bool:
        if done():
            return True
        for chunk in iter(lambda: conn.recv(65536), b""):
            data.extend(chunk)
            if done():
                return True
        return False

    try:
        if not receive_until(lambda: b"\r\n\r\n" in data):
            return bytes(data)
        head: Final = bytes(data).partition(b"\r\n\r\n")[0]
        length: Final = next(
            int(line.split(b":", 1)[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length:")
        )
        end: Final = len(head) + 4 + length
        receive_until(lambda: len(data) >= end)
        return bytes(data[:end])
    except (ConnectionResetError, BrokenPipeError):
        return bytes(data)


def _response_after_stacking(conn: socket.socket, release_pending: threading.Event) -> bytes:
    try:
        # A proxy that refuses the stacked request resets the connection right away.
        return _read_response(conn, RESET_WINDOW_SECONDS)
    except TimeoutError:
        # Otherwise the stacked request is queued behind the pending one; let that finish and see what comes back.
        release_pending.set()
        return _read_response(conn, RESPONSE_SECONDS)


def _answer(response: bytes) -> str:
    if not response.startswith(b"HTTP/1.1 200"):
        pytest.fail(f"sequential request failed: {response[:500]!r}")
    return json.loads(response.partition(b"\r\n\r\n")[2])["choices"][0]["message"]["content"]


def _owned_environment(root: Path) -> dict[str, str]:
    return {
        "PYTHONPATH": os.pathsep.join((str(root), str(root / "tests"), os.environ.get("PYTHONPATH", ""))),
        "STORE_MODEL_IN_DB": "False",
        # The option's environment variable, the same setting as the --reset_pipelined_requests flag
        "RESET_PIPELINED_REQUESTS": "true",
    }


def test_request_stacked_behind_a_pending_response_never_receives_that_response(
    gateway: Gateway, tmp_path: Path
) -> None:
    caller_a: Final = "caller A " + uuid.uuid4().hex
    caller_b: Final = "caller B " + uuid.uuid4().hex
    a_reached_upstream: Final = threading.Event()
    release_a: Final = threading.Event()

    def respond(request: Request) -> Reply:
        prompt: Final = _prompt(request)
        if prompt == caller_a:
            a_reached_upstream.set()
            release_a.wait(timeout=RESPONSE_SECONDS)
        return Reply(body=_completion(prompt))

    with (
        wire_server(respond) as wire,
        owned_proxy_process(
            gateway,
            tmp_path,
            _owned_environment(Path(__file__).resolve().parents[3]),
            config=_config(tmp_path, wire.url),
            remove_environment=("DATABASE_URL", "DATABASE_URL_READ_REPLICA"),
            database_setup=(),
        ) as owned,
    ):
        proxy: Final = owned.gateway.client.base_url
        try:
            with socket.create_connection((proxy.host, proxy.port), timeout=RESPONSE_SECONDS) as conn:
                conn.sendall(_chat_request(owned.gateway.key, caller_a))
                if not a_reached_upstream.wait(timeout=RESPONSE_SECONDS):
                    pytest.fail("caller A's request never reached the upstream")
                # A load balancer has now given up on caller A and reuses the connection for caller B.
                conn.sendall(_chat_request(owned.gateway.key, caller_b))
                handed_to_b: Final = _response_after_stacking(conn, release_a)
        finally:
            release_a.set()

    assert caller_a.encode() not in handed_to_b, handed_to_b.decode(errors="replace")


def test_sequential_requests_on_one_connection_get_their_own_answers(gateway: Gateway, tmp_path: Path) -> None:
    prompts: Final = ("first " + uuid.uuid4().hex, "second " + uuid.uuid4().hex)
    with (
        wire_server(lambda request: Reply(body=_completion(_prompt(request)))) as wire,
        owned_proxy_process(
            gateway,
            tmp_path,
            _owned_environment(Path(__file__).resolve().parents[3]),
            config=_config(tmp_path, wire.url),
            remove_environment=("DATABASE_URL", "DATABASE_URL_READ_REPLICA"),
            database_setup=(),
        ) as owned,
    ):
        proxy: Final = owned.gateway.client.base_url
        with socket.create_connection((proxy.host, proxy.port), timeout=RESPONSE_SECONDS) as conn:
            for prompt in prompts:
                conn.sendall(_chat_request(owned.gateway.key, prompt))
                assert _answer(_read_response(conn, RESPONSE_SECONDS)) == f"answer to: {prompt}"
