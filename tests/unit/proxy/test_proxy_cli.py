import asyncio
import gc
import importlib
import inspect
import json
import logging
import logging.handlers
import os
import queue
import re
import runpy
import sys
import threading
import types
import urllib.parse as urlparse
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import click
import httpx
import pytest
import respx
import uvicorn
import yaml
from click.testing import CliRunner
from fastapi.testclient import TestClient
from gunicorn.app.base import BaseApplication as GunicornApplication
from gunicorn.config import Config as GunicornConfig
from pydantic import SecretStr, TypeAdapter
from uvicorn.config import LOOP_FACTORIES
from uvicorn.importer import import_from_string

import litellm
from litellm._logging import turn_on_json
from litellm.constants import (
    DEFAULT_MAX_REQUEST_HEADER_SIZE,
    GRACEFUL_SHUTDOWN_TEARDOWN_HEADROOM_SECONDS,
    HEALTH_CHECK_TIMEOUT_SECONDS,
)
from litellm.proxy import proxy_cli
from litellm.proxy.control_plane.main import serve as serve_control_plane
from litellm.proxy.control_plane.settings import ControlPlaneSettings
from litellm.proxy.db.connection_budget import RUST_READER_CONNECTIONS_ENV_VAR, RUST_WRITER_CONNECTIONS_ENV_VAR
from litellm.proxy.db.db_url_settings import PRISMA_APPLICATION_NAME
from litellm.proxy.proxy_cli import CliDependencies, ProxyInitializationHelpers, run_server
from litellm.proxy.rust_forward.mode import Supervised, supervised_environment
from litellm.proxy.rust_forward.server import Listener, Server
from litellm.proxy.server_listener import AssignedPort, InheritedFd
from litellm.proxy.shutdown.graceful_shutdown_manager import DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT, GracefulShutdownManager
from tests.unit.proxy.control_plane.support import MASTER_KEY, Licensed


@pytest.fixture(autouse=True)
def fork_reservation():
    """Reserving is irreversible: it would forbid native routes in this pytest worker for good"""
    with (
        patch(  # test-quality-ok: process-global native state, a real reservation would poison every later test in the worker
            "litellm.rust_bridge.fork_guard.reserve_process_for_forking"
        ) as reserve
    ):
        yield reserve


@pytest.mark.parametrize(
    ("cli_value", "env_value", "expected"),
    [(None, None, None), (None, "131072", 131072), ("65536", "131072", 65536)],
)
def test_max_request_header_size_cli_precedence(
    monkeypatch: pytest.MonkeyPatch, cli_value: str | None, env_value: str | None, expected: int | None
) -> None:
    monkeypatch.delenv("MAX_REQUEST_HEADER_SIZE", raising=False)
    if env_value is not None:
        monkeypatch.setenv("MAX_REQUEST_HEADER_SIZE", env_value)
    args: Final = [] if cli_value is None else ["--max_request_header_size", cli_value]
    with run_server.make_context("litellm", args) as context:
        assert context.params["max_request_header_size"] == expected


@pytest.mark.parametrize("value", ["0", "-1", "invalid"])
@pytest.mark.parametrize("source", ["cli", "env"])
def test_max_request_header_size_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, value: str, source: str
) -> None:
    monkeypatch.delenv("MAX_REQUEST_HEADER_SIZE", raising=False)
    if source == "env":
        monkeypatch.setenv("MAX_REQUEST_HEADER_SIZE", value)
    args: Final = ["--max_request_header_size", value] if source == "cli" else []
    with pytest.raises(click.BadParameter):
        run_server.make_context("litellm", args)


def _request_header_test_config(server: str, limit: int | None) -> uvicorn.Config:
    from starlette.responses import PlainTextResponse

    app: Final = PlainTextResponse("ok")
    if server == "uvicorn":
        args: Final = ProxyInitializationHelpers.get_default_unvicorn_init_args(
            "127.0.0.1", 4000, max_request_header_size=limit
        )
        return uvicorn.Config(**{**args, "app": app, "log_config": None})

    import gunicorn.config
    import gunicorn.glogging

    from litellm.proxy.shutdown.graceful_uvicorn_worker import build_graceful_shutdown_uvicorn_worker

    gunicorn_config: Final = gunicorn.config.Config()
    worker: Final = build_graceful_shutdown_uvicorn_worker(7.5, limit)(
        0, os.getpid(), [], MagicMock(), 30, gunicorn_config, gunicorn.glogging.Logger(gunicorn_config)
    )
    worker.config.app = app
    return worker.config


@pytest.mark.parametrize("server", ["uvicorn", "gunicorn"])
@pytest.mark.parametrize("limit", [None, DEFAULT_MAX_REQUEST_HEADER_SIZE, 128 * 1024])
def test_request_header_size_preserves_parser_selection(server: str, limit: int | None) -> None:
    config: Final = _request_header_test_config(server, limit)
    assert config.http == "auto"
    assert config.h11_max_incomplete_event_size == (limit if limit is not None else DEFAULT_MAX_REQUEST_HEADER_SIZE)


@pytest.mark.parametrize("server", ["uvicorn", "gunicorn"])
def test_server_access_line_stays_on_by_default(server: str) -> None:
    assert _request_header_test_config(server, None).access_log is True


@pytest.mark.asyncio
@pytest.mark.parametrize("server", ["uvicorn", "gunicorn"])
@pytest.mark.parametrize("parser", ["h11", "httptools"])
@pytest.mark.parametrize(
    ("limit", "header_bytes", "expected_status"),
    [(16384, 16384, 200), (16384, 16896, 400), (16384, 39936, 400), (131072, 39936, 200), (131072, 131073, 400)],
)
async def test_segmented_request_headers(
    monkeypatch: pytest.MonkeyPatch, server: str, parser: str, limit: int, header_bytes: int, expected_status: int
) -> None:
    from uvicorn.protocols.http.h11_impl import H11Protocol
    from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    from uvicorn.server import ServerState

    selected_protocol: Final = H11Protocol if parser == "h11" else HttpToolsProtocol
    monkeypatch.setattr("uvicorn.protocols.http.auto.AutoHTTPProtocol", selected_protocol)
    config: Final = _request_header_test_config(server, limit)
    config.load()
    assert config.http_protocol_class is selected_protocol
    protocol: Final = config.http_protocol_class(config, ServerState(), {}, _loop=asyncio.get_running_loop())
    transport: Final = MagicMock(spec=asyncio.Transport)
    transport.get_extra_info.return_value = None
    transport.is_closing.return_value = False
    protocol.connection_made(transport)
    prefix: Final = b"GET /health/liveliness HTTP/1.1\r\nHost: localhost\r\nX-Large: "
    pending_headers: Final = prefix + b"x" * (header_bytes - len(prefix))
    try:
        for offset in range(0, len(pending_headers), 4096):
            protocol.data_received(pending_headers[offset : offset + 4096])
            if transport.close.called:
                break
        if not transport.close.called:
            protocol.data_received(b"\r\n\r\n")
        await asyncio.gather(*protocol.tasks)
        response: Final = b"".join(call.args[0] for call in transport.write.call_args_list)
        assert response.startswith(f"HTTP/1.1 {expected_status if parser == 'h11' else 200} ".encode())
    finally:
        protocol.connection_lost(None)


_CLI_TEST_PROXY: Final = "http://127.0.0.1:24871"
_CLI_TEST_PROXY_ARGS: Final = ("--host", "127.0.0.1", "--port", "24871")


def _cli_test_completion_reply(request: httpx.Request) -> httpx.Response:
    body: Final = json.loads(request.content)
    if "max_tokens" in body:
        return httpx.Response(
            400, json={"error": {"message": "Unsupported parameter: 'max_tokens' is not supported with this model."}}
        )
    if request.url.path == "/completions":
        return httpx.Response(
            200,
            json={"id": "cmpl-1", "object": "text_completion", "created": 1, "model": body["model"], "choices": []},
        )
    if body.get("stream"):
        chunk: Final = {
            "id": "chunk-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": body["model"],
            "choices": [],
        }
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )
    return httpx.Response(
        200, json={"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body["model"], "choices": []}
    )


def _mock_cli_test_completions(proxy: str = _CLI_TEST_PROXY) -> Sequence[respx.models.Call]:
    return (
        respx.post(url__regex=rf"^{re.escape(proxy)}/(chat/)?completions$")
        .mock(side_effect=_cli_test_completion_reply)
        .calls
    )


def _mock_cli_test_model_list(models_response: httpx.Response, proxy: str = _CLI_TEST_PROXY) -> respx.Route:
    return respx.get(f"{proxy}/v1/models", params={"return_wildcard_routes": "true"}).mock(return_value=models_response)


def _rejecting_proxy(request_lines: "queue.SimpleQueue[tuple[str, str]]") -> ThreadingHTTPServer:
    class RejectEveryRequest(BaseHTTPRequestHandler):
        def reject(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            request_lines.put((self.path, self.headers.get("Authorization", "")))
            body: Final = b'{"error": {"message": "rejected"}}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = reject

        def log_message(self, format: str, *args: object) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", 0), RejectEveryRequest)


@pytest.mark.xdist_group("proxy_cli")
class TestProxyInitializationHelpers:
    @pytest.mark.parametrize("record", ["0.0.1", None], ids=["stale install record", "no install record"])
    def test_version_flag_reports_the_imported_sdk_release(self, record: str | None) -> None:
        lookup: Final = {"side_effect": PackageNotFoundError("litellm")} if record is None else {"return_value": record}
        with patch("importlib.metadata.version", **lookup):
            result: Final = CliRunner().invoke(run_server, ["--version"])

        assert result.exit_code == 0, result.output
        assert result.stdout.strip() == f"LiteLLM: Current Version = {litellm._version.version}"

    @pytest.mark.parametrize(
        ("host", "sends_master_key"),
        [
            pytest.param("127.0.0.1", True, id="loopback"),
            pytest.param("localhost", True, id="localhost"),
            pytest.param("0.0.0.0", True, id="unspecified"),
            pytest.param("10.20.30.40", False, id="private-network"),
            pytest.param("proxy.example.com", False, id="remote-name"),
            pytest.param("app.localhost", False, id="localhost-subdomain"),
        ],
    )
    @respx.mock
    def test_health_flag_sends_the_master_key_only_to_a_local_host(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], host: str, sends_master_key: bool
    ) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-cli-master")
        health: Final = respx.get(f"http://{host}:24871/health").respond(json={"healthy_count": 1})

        run_server.main(["--health", "--host", host, "--port", "24871"], standalone_mode=False)

        assert ("sk-cli-master" in health.calls.last.request.headers["Authorization"]) is sends_master_key
        assert '"healthy_count": 1' in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("status_code", "names_the_master_key"),
        [
            pytest.param(401, True, id="unauthorized"),
            pytest.param(403, True, id="forbidden"),
            pytest.param(503, False, id="server-error"),
        ],
    )
    @respx.mock
    def test_health_flag_fails_when_the_proxy_answers_an_error(
        self, capsys: pytest.CaptureFixture[str], status_code: int, names_the_master_key: bool
    ) -> None:
        respx.get(f"{_CLI_TEST_PROXY}/health").respond(status_code, text="proxy said no")

        with pytest.raises(click.ClickException) as raised:
            run_server.main(["--health", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert f"/health answered {status_code}: proxy said no" in raised.value.message
        assert ("LITELLM_MASTER_KEY" in raised.value.message) is names_the_master_key
        assert "proxy said no" not in capsys.readouterr().out

    @respx.mock
    def test_health_flag_waits_out_a_model_check_that_takes_the_proxy_default_timeout(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def slow_proxy(request: httpx.Request) -> httpx.Response:
            read_timeout: Final = request.extensions["timeout"]["read"]
            if read_timeout is not None and read_timeout <= HEALTH_CHECK_TIMEOUT_SECONDS:
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(200, json={"healthy_count": 2})

        respx.get(f"{_CLI_TEST_PROXY}/health").mock(side_effect=slow_proxy)

        run_server.main(["--health", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert '"healthy_count": 2' in capsys.readouterr().out

    @respx.mock
    def test_health_flag_gives_up_on_a_proxy_that_never_answers(self) -> None:
        def silent_proxy(request: httpx.Request) -> httpx.Response:
            if request.extensions["timeout"]["read"] is None:
                pytest.fail("--health would wait forever on a proxy that never answers")
            raise httpx.ReadTimeout("timed out", request=request)

        respx.get(f"{_CLI_TEST_PROXY}/health").mock(side_effect=silent_proxy)

        with pytest.raises(httpx.ReadTimeout):
            run_server.main(["--health", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

    @pytest.mark.parametrize(
        ("listed_models", "expected_model"),
        [
            pytest.param(
                [
                    {"id": "speech-model", "mode": "audio_speech"},
                    {"id": "retired-chat-model", "mode": "chat"},
                    {"id": "served-chat-model", "mode": "chat"},
                ],
                "served-chat-model",
                id="skips-non-chat-and-retired",
            ),
            pytest.param(
                [{"id": "retired-chat-model", "mode": "chat"}, {"id": "unlabeled-model"}],
                "unlabeled-model",
                id="unlabeled-counts-as-chat",
            ),
            pytest.param(
                [{"id": "embedding-model", "mode": "embedding"}, {"id": "retired-chat-model", "mode": "chat"}],
                "retired-chat-model",
                id="every-chat-model-retired",
            ),
            pytest.param(
                [
                    {"id": "retired-chat-model", "mode": "chat"},
                    {"id": "*"},
                    {"id": "wildcard-expanded-chat-model", "mode": "chat"},
                ],
                "retired-chat-model",
                id="never-a-wildcard-expansion",
            ),
            pytest.param(
                [{"id": "openai/retired-chat-model", "mode": "chat"}, {"id": "served-chat-model", "mode": "chat"}],
                "served-chat-model",
                id="skips-a-retired-model-behind-a-provider-prefix",
            ),
            pytest.param(
                [{"id": "team-a/retired-chat-model", "mode": "chat"}, {"id": "served-chat-model", "mode": "chat"}],
                "team-a/retired-chat-model",
                id="a-non-provider-prefix-is-part-of-the-name",
            ),
            pytest.param(
                [{"id": "azure/retired-chat-model", "mode": "chat"}, {"id": "served-chat-model", "mode": "chat"}],
                "azure/retired-chat-model",
                id="a-current-provider-entry-wins-over-the-retired-bare-name",
            ),
            pytest.param(
                [{"id": "embedding-model", "mode": "embedding"}, {"id": "responses-only-model", "mode": "responses"}],
                "responses-only-model",
                id="responses-mode-counts-as-chat",
            ),
        ],
    )
    @respx.mock
    def test_test_flag_sends_every_request_for_a_model_the_proxy_serves(
        self,
        monkeypatch: pytest.MonkeyPatch,
        listed_models: list[dict[str, str]],
        expected_model: str,
    ) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-cli-master")
        monkeypatch.setitem(litellm.model_cost, "retired-chat-model", {"deprecation_date": "2000-01-01"})
        monkeypatch.setitem(litellm.model_cost, "azure/retired-chat-model", {"mode": "chat"})
        models: Final = _mock_cli_test_model_list(httpx.Response(200, json={"data": listed_models}))
        completions: Final = _mock_cli_test_completions()

        run_server.main(["--test", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert models.called
        assert [json.loads(call.request.content)["model"] for call in completions] == [expected_model] * 3
        assert {call.request.headers["Authorization"] for call in respx.calls} == {"Bearer sk-cli-master"}

    @respx.mock
    def test_test_flag_moves_past_a_listed_model_that_answers_streaming_requests_only(self) -> None:
        _mock_cli_test_model_list(
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "streaming-only-model", "mode": "chat"},
                        {"id": "served-chat-model", "mode": "chat"},
                    ]
                },
            )
        )

        def reply(request: httpx.Request) -> httpx.Response:
            body: Final = json.loads(request.content)
            if body["model"] == "streaming-only-model" and not body.get("stream"):
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": 'This model only supports streaming. Set "stream": true.',
                            "type": "invalid_request_error",
                            "param": "stream",
                            "code": "400",
                        }
                    },
                )
            return _cli_test_completion_reply(request)

        completions: Final = (
            respx.post(url__regex=rf"^{re.escape(_CLI_TEST_PROXY)}/(chat/)?completions$").mock(side_effect=reply).calls
        )

        run_server.main(["--test", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert [json.loads(call.request.content)["model"] for call in completions] == [
            "streaming-only-model",
            "served-chat-model",
            "served-chat-model",
            "served-chat-model",
        ]

    @respx.mock
    def test_test_flag_fails_on_a_listed_model_that_refuses_the_streaming_request(self) -> None:
        _mock_cli_test_model_list(
            httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "no-streaming-model", "mode": "chat"},
                        {"id": "served-chat-model", "mode": "chat"},
                    ]
                },
            )
        )

        def reply(request: httpx.Request) -> httpx.Response:
            body: Final = json.loads(request.content)
            if body["model"] == "no-streaming-model" and body.get("stream"):
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "message": 'This model does not support streaming. Set "stream": false.',
                            "type": "invalid_request_error",
                            "param": "stream",
                            "code": "400",
                        }
                    },
                )
            return _cli_test_completion_reply(request)

        completions: Final = (
            respx.post(url__regex=rf"^{re.escape(_CLI_TEST_PROXY)}/(chat/)?completions$").mock(side_effect=reply).calls
        )

        with pytest.raises(click.ClickException) as raised:
            run_server.main(["--test", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert "answered 400" in raised.value.message
        assert "does not support streaming" in raised.value.message
        assert [json.loads(call.request.content)["model"] for call in completions] == ["no-streaming-model"] * 2

    @pytest.mark.parametrize(
        ("flags", "listed_models"),
        [
            pytest.param(("--model", "streaming-only-model"), [], id="the-model-the-user-passed"),
            pytest.param((), [{"id": "streaming-only-model", "mode": "chat"}], id="the-only-listed-model"),
        ],
    )
    @respx.mock
    def test_test_flag_fails_on_a_streaming_only_model_with_no_other_model_to_try(
        self, flags: tuple[str, ...], listed_models: list[dict[str, str]]
    ) -> None:
        _mock_cli_test_model_list(httpx.Response(200, json={"data": listed_models}))
        respx.post(f"{_CLI_TEST_PROXY}/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": {"message": "streaming only", "param": "stream"}})
        )

        with pytest.raises(click.ClickException) as raised:
            run_server.main(["--test", *flags, *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert "answered 400" in raised.value.message

    @respx.mock
    def test_test_flag_with_a_model_skips_the_model_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-cli-master")
        models: Final = respx.get(f"{_CLI_TEST_PROXY}/v1/models")
        completions: Final = _mock_cli_test_completions()

        run_server.main(["--test", "--model", "picked-by-user", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert not models.called
        assert [json.loads(call.request.content)["model"] for call in completions] == ["picked-by-user"] * 3

    @respx.mock
    def test_test_flag_never_sends_the_openai_key_to_the_proxy(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-upstream")
        _mock_cli_test_model_list(httpx.Response(200, json={"data": [{"id": "served-chat-model", "mode": "chat"}]}))
        _mock_cli_test_completions()

        run_server.main(["--test", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert len(respx.calls) == 4
        assert all("sk-openai-upstream" not in call.request.headers["Authorization"] for call in respx.calls)

    @pytest.mark.parametrize(
        ("host", "proxy"),
        [
            pytest.param("::", "http://[::]:24871", id="unspecified"),
            pytest.param("::1", "http://[::1]:24871", id="loopback"),
            pytest.param("[::1]", "http://[::1]:24871", id="bracketed-loopback"),
        ],
    )
    @respx.mock
    def test_test_and_health_flags_reach_an_ipv6_host(
        self, monkeypatch: pytest.MonkeyPatch, host: str, proxy: str
    ) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-cli-master")
        health: Final = respx.get(f"{proxy}/health").respond(json={"healthy_count": 1})
        _mock_cli_test_model_list(httpx.Response(200, json={"data": [{"id": "served-chat-model"}]}), proxy)
        completions: Final = _mock_cli_test_completions(proxy)

        run_server.main(["--health", "--host", host, "--port", "24871"], standalone_mode=False)
        run_server.main(["--test", "--host", host, "--port", "24871"], standalone_mode=False)

        assert health.called
        assert len(completions) == 3
        assert {call.request.headers["Authorization"] for call in respx.calls} == {"Bearer sk-cli-master"}

    @pytest.mark.parametrize(
        ("command", "first_path"),
        [
            pytest.param(("--health",), "/health", id="health"),
            pytest.param(("--test",), "/v1/models?return_wildcard_routes=true", id="test-model-list"),
            pytest.param(("--test", "--model", "picked-by-user"), "/chat/completions", id="test-completion"),
        ],
    )
    def test_requests_to_a_local_proxy_skip_the_proxy_set_in_the_environment(
        self, monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...], first_path: str
    ) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-cli-master")
        request_lines: Final = queue.SimpleQueue[tuple[str, str]]()
        server: Final = _rejecting_proxy(request_lines)
        port: Final = server.server_address[1]
        for proxy_variable in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(proxy_variable, f"http://127.0.0.1:{port}")
        for bypass_variable in ("NO_PROXY", "no_proxy"):
            monkeypatch.delenv(bypass_variable, raising=False)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        try:
            with pytest.raises(click.ClickException) as raised:
                run_server.main([*command, "--host", "127.0.0.1", "--port", str(port)], standalone_mode=False)
        finally:
            server.shutdown()
            server.server_close()

        assert "LITELLM_MASTER_KEY" in raised.value.message
        assert request_lines.get_nowait() == (first_path, "Bearer sk-cli-master")

    @pytest.mark.parametrize(
        "master_key",
        [
            pytest.param("sk-cli-master\n", id="trailing-newline"),
            pytest.param("sk-cli-master ", id="trailing-space"),
            pytest.param("sk-cli-mäster", id="non-ascii"),
        ],
    )
    @pytest.mark.parametrize(
        "command",
        [
            pytest.param(("--health",), id="health"),
            pytest.param(("--test",), id="test"),
            pytest.param(("--test", "--model", "picked-by-user"), id="test-with-model"),
        ],
    )
    @respx.mock
    def test_a_master_key_no_header_can_carry_is_named_before_any_request(
        self, monkeypatch: pytest.MonkeyPatch, master_key: str, command: tuple[str, ...]
    ) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", master_key)

        with pytest.raises(click.ClickException) as raised:
            run_server.main([*command, *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert "LITELLM_MASTER_KEY" in raised.value.message
        assert respx.calls.call_count == 0

    @respx.mock
    def test_test_flag_with_a_model_names_the_master_key_when_the_proxy_rejects_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
        respx.post(f"{_CLI_TEST_PROXY}/chat/completions").respond(401, text="proxy said no")

        with pytest.raises(click.ClickException) as raised:
            run_server.main(["--test", "--model", "picked-by-user", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert raised.value.message == (
            f"POST {_CLI_TEST_PROXY}/chat/completions answered 401: proxy said no. "
            "--test and --health send LITELLM_MASTER_KEY as the key, and only to a local --host"
        )

    @respx.mock
    def test_test_flag_never_sends_the_master_key_to_a_remote_host(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-cli-master")
        remote_proxy: Final = "http://proxy.example.com:24871"
        _mock_cli_test_model_list(httpx.Response(401, text="Invalid proxy server token passed"), remote_proxy)
        completions: Final = _mock_cli_test_completions(remote_proxy)

        with pytest.raises(click.ClickException) as raised:
            run_server.main(["--test", "--host", "proxy.example.com", "--port", "24871"], standalone_mode=False)

        assert "LITELLM_MASTER_KEY" in raised.value.message
        assert [call.request.headers["Authorization"] for call in respx.calls] == ["Bearer My API Key"]
        assert completions == []

    @pytest.mark.parametrize(
        ("models_response", "expected_message"),
        [
            pytest.param(
                httpx.Response(401, text="Invalid proxy server token passed"),
                "/v1/models?return_wildcard_routes=true answered 401: Invalid proxy server token passed. "
                "--test and --health send LITELLM_MASTER_KEY as the key, and only to a local --host",
                id="rejected-key",
            ),
            pytest.param(
                httpx.Response(200, json={"data": [{"id": "embedding-model", "mode": "embedding"}]}),
                "lists no chat model by name, pass one with --model",
                id="no-chat-model",
            ),
            pytest.param(
                httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": "embedding-model", "mode": "embedding"},
                            {"id": "openai/*"},
                            {"id": "wildcard-expanded-chat-model", "mode": "chat"},
                        ]
                    },
                ),
                "lists no chat model by name, pass one with --model",
                id="only-wildcard-routes-serve-chat",
            ),
        ],
    )
    @respx.mock
    def test_test_flag_stops_before_any_completion_when_no_model_can_be_picked(
        self, models_response: httpx.Response, expected_message: str
    ) -> None:
        _mock_cli_test_model_list(models_response)
        completions: Final = _mock_cli_test_completions()

        with pytest.raises(click.ClickException) as raised:
            run_server.main(["--test", *_CLI_TEST_PROXY_ARGS], standalone_mode=False)

        assert expected_message in raised.value.message
        assert completions == []

    def test_get_default_unvicorn_init_args(self):
        # Test without log_config
        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000)
        assert args["app"] == "litellm.proxy.proxy_server:app"
        assert args["host"] == "localhost"
        assert args["port"] == 8000
        assert args["server_header"] is False

        # Test with log_config
        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000, "log_config.json")
        assert args["log_config"] == "log_config.json"

        # Test with json_logs=True
        with patch("litellm.json_logs", True):
            args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000)
            # When json_logs is True, log_config should be set to the JSON log config dict
            assert args["log_config"] is not None
            assert isinstance(args["log_config"], dict)
            assert "version" in args["log_config"]
            assert "formatters" in args["log_config"]

        # Test with keepalive_timeout
        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000, None, 60)
        assert args["timeout_keep_alive"] == 60

        # Test with both log_config and keepalive_timeout
        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000, "log_config.json", 120)
        assert args["log_config"] == "log_config.json"
        assert args["timeout_keep_alive"] == 120

        class _FakeUvicornConfig:
            def __init__(self, timeout_worker_healthcheck=None):
                pass

        with patch("uvicorn.Config", _FakeUvicornConfig):
            args = ProxyInitializationHelpers._get_default_unvicorn_init_args(
                "localhost", 8000, timeout_worker_healthcheck=15
            )
            assert args["timeout_worker_healthcheck"] == 15

    @pytest.mark.parametrize(
        ("raw_timeout", "expected"),
        [("7.5", 7.5), ("0", 0.0), (None, DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT)],
    )
    def test_uvicorn_graceful_shutdown_is_bounded_by_graceful_shutdown_timeout(
        self, monkeypatch, raw_timeout, expected
    ):
        if raw_timeout is None:
            monkeypatch.delenv("GRACEFUL_SHUTDOWN_TIMEOUT", raising=False)
        else:
            monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", raw_timeout)

        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000)

        assert uvicorn.Config(**args).timeout_graceful_shutdown == expected

    @staticmethod
    def _uvicorn_access_info_enabled(args: dict) -> bool:
        import logging

        loggers = tuple(logging.getLogger(n) for n in ("uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi"))
        saved = tuple((lg, lg.handlers[:], lg.level, lg.propagate) for lg in loggers)
        try:
            uvicorn.Config(**args).configure_logging()
            return logging.getLogger("uvicorn.access").isEnabledFor(logging.INFO)
        finally:
            for lg, handlers, level, propagate in saved:
                lg.handlers[:] = handlers
                lg.setLevel(level)
                lg.propagate = propagate

    def test_litellm_log_error_silences_uvicorn_info_lines(self, monkeypatch):
        monkeypatch.setenv("LITELLM_LOG", "ERROR")
        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000)

        assert "log_config" not in args
        assert self._uvicorn_access_info_enabled(args) is False

    def test_unset_litellm_log_keeps_uvicorn_default_info_lines(self, monkeypatch):
        monkeypatch.delenv("LITELLM_LOG", raising=False)
        args = ProxyInitializationHelpers._get_default_unvicorn_init_args("localhost", 8000)

        assert "log_level" not in args
        assert self._uvicorn_access_info_enabled(args) is True

    def test_installed_uvicorn_supports_worker_flags(self):
        params = inspect.signature(uvicorn.Config.__init__).parameters
        assert "timeout_worker_healthcheck" in params
        assert "limit_max_requests_jitter" in params

        args = ProxyInitializationHelpers._get_default_unvicorn_init_args(
            "localhost", 8000, timeout_worker_healthcheck=30
        )
        assert args["timeout_worker_healthcheck"] == 30

    def test_an_old_uvicorn_drops_worker_healthcheck_and_warns_with_startup_output_suppressed(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        class _UvicornConfigWithoutWorkerHealthcheck:
            def __init__(self, app=None):
                pass

        monkeypatch.setattr(litellm, "suppress_startup_output", True)
        monkeypatch.setattr(litellm, "json_logs", False)
        with patch("uvicorn.Config", _UvicornConfigWithoutWorkerHealthcheck):
            args: Final = ProxyInitializationHelpers._get_default_unvicorn_init_args(
                "localhost", 8000, timeout_worker_healthcheck=15
            )

        assert "timeout_worker_healthcheck" not in args
        assert "--timeout_worker_healthcheck requires uvicorn>=0.37.0" in capsys.readouterr().out

    def test_get_reload_options_no_config_still_watches_env(self):
        opts = ProxyInitializationHelpers._get_reload_options(None)
        assert opts["reload"] is True
        assert opts["reload_dirs"] == [os.path.abspath(os.getcwd())]
        assert opts["reload_includes"] == ["*.py", ".env"]

    def test_get_reload_options_with_config_in_cwd(self, tmp_path, monkeypatch):
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model_list: []\n")
        monkeypatch.chdir(tmp_path)

        opts = ProxyInitializationHelpers._get_reload_options("config.yaml")

        assert opts["reload"] is True
        assert opts["reload_dirs"] == [str(tmp_path)]
        assert opts["reload_includes"] == ["*.py", ".env", "config.yaml"]

    def test_get_reload_options_with_config_outside_cwd(self, tmp_path, monkeypatch):
        cwd_dir = tmp_path / "work"
        cwd_dir.mkdir()
        elsewhere = tmp_path / "configs"
        elsewhere.mkdir()
        config_file = elsewhere / "proxy.yaml"
        config_file.write_text("model_list: []\n")
        monkeypatch.chdir(cwd_dir)

        opts = ProxyInitializationHelpers._get_reload_options(str(config_file))

        assert opts["reload"] is True
        assert opts["reload_dirs"] == [str(cwd_dir), str(elsewhere)]
        assert opts["reload_includes"] == ["*.py", ".env", "proxy.yaml"]

    def test_patch_statreload_extra_paths_yields_config_and_py(self, tmp_path):
        from pathlib import Path

        from uvicorn.supervisors.statreload import StatReload

        if hasattr(StatReload, "_litellm_patched_config_paths"):
            StatReload._litellm_patched_config_paths.clear()

        config_file = tmp_path / "config.yaml"
        config_file.write_text("model_list: []\n")
        py_file = tmp_path / "module.py"
        py_file.write_text("x = 1\n")

        applied: Final = ProxyInitializationHelpers._patch_statreload_extra_paths([str(config_file)])
        assert applied is True

        fake_self: Final = types.SimpleNamespace(config=types.SimpleNamespace(reload_dirs=[tmp_path]))
        yielded_paths = {Path(p).resolve() for p in StatReload.iter_py_files(fake_self)}

        assert config_file.resolve() in yielded_paths
        assert py_file.resolve() in yielded_paths

    def test_patch_statreload_extra_paths_yields_env(self, tmp_path):
        from pathlib import Path

        from uvicorn.supervisors.statreload import StatReload

        if hasattr(StatReload, "_litellm_patched_config_paths"):
            StatReload._litellm_patched_config_paths.clear()

        env_file = tmp_path / ".env"
        env_file.write_text("FOO=bar\n")

        applied: Final = ProxyInitializationHelpers._patch_statreload_extra_paths([str(env_file)])
        assert applied is True

        fake_self: Final = types.SimpleNamespace(config=types.SimpleNamespace(reload_dirs=[tmp_path]))
        yielded_paths = {Path(p).resolve() for p in StatReload.iter_py_files(fake_self)}

        assert env_file.resolve() in yielded_paths

    def test_patch_statreload_extra_paths_skips_falsy(self, tmp_path):
        from uvicorn.supervisors.statreload import StatReload

        if hasattr(StatReload, "_litellm_patched_config_paths"):
            StatReload._litellm_patched_config_paths.clear()

        assert ProxyInitializationHelpers._patch_statreload_extra_paths([]) is False
        assert ProxyInitializationHelpers._patch_statreload_extra_paths([None, ""]) is False

    def test_patch_statreload_extra_paths_is_idempotent(self, tmp_path):
        from pathlib import Path

        from uvicorn.supervisors.statreload import StatReload

        if hasattr(StatReload, "_litellm_patched_config_paths"):
            StatReload._litellm_patched_config_paths.clear()

        config_file = tmp_path / "config.yaml"
        config_file.write_text("model_list: []\n")
        py_file = tmp_path / "only.py"
        py_file.write_text("x = 1\n")

        for _ in range(3):
            ProxyInitializationHelpers._patch_statreload_extra_paths([str(config_file)])

        fake_self: Final = types.SimpleNamespace(config=types.SimpleNamespace(reload_dirs=[tmp_path]))
        yielded = list(StatReload.iter_py_files(fake_self))
        assert len(yielded) == len(set(map(str, yielded)))
        yielded_paths = {Path(p).resolve() for p in yielded}
        assert config_file.resolve() in yielded_paths
        assert py_file.resolve() in yielded_paths

    def test_configure_dev_reload_watches_env_and_sets_override_flag(self, tmp_path, monkeypatch):
        from pathlib import Path

        from uvicorn.supervisors.statreload import StatReload

        if hasattr(StatReload, "_litellm_patched_config_paths"):
            StatReload._litellm_patched_config_paths.clear()
        monkeypatch.delenv("LITELLM_DEV_ENV_HOT_RELOAD", raising=False)

        config_file = tmp_path / "config.yaml"
        config_file.write_text("model_list: []\n")
        env_file = tmp_path / ".env"
        env_file.write_text("FOO=bar\n")
        monkeypatch.chdir(tmp_path)

        uvicorn_args: dict = {}
        with patch("litellm._logging.verbose_proxy_logger.warning") as mock_warning:
            ProxyInitializationHelpers._configure_dev_reload(uvicorn_args, str(config_file))

        assert os.environ["LITELLM_DEV_ENV_HOT_RELOAD"] == "True"
        assert uvicorn_args["reload"] is True
        assert ".env" in uvicorn_args["reload_includes"]

        mock_warning.assert_called_once()
        warning_text = mock_warning.call_args.args[0].lower()
        assert "override" in warning_text
        assert ".env" in warning_text

        fake_self: Final = types.SimpleNamespace(config=types.SimpleNamespace(reload_dirs=[tmp_path]))
        yielded_paths = {Path(p).resolve() for p in StatReload.iter_py_files(fake_self)}
        assert env_file.resolve() in yielded_paths
        assert config_file.resolve() in yielded_paths

    def test_dev_env_hot_reload_enabled_reads_flag(self, monkeypatch):
        from litellm._process_defaults import _dev_env_hot_reload_enabled

        monkeypatch.setenv("LITELLM_DEV_ENV_HOT_RELOAD", "True")
        assert _dev_env_hot_reload_enabled() is True

        monkeypatch.setenv("LITELLM_DEV_ENV_HOT_RELOAD", "false")
        assert _dev_env_hot_reload_enabled() is False

        monkeypatch.delenv("LITELLM_DEV_ENV_HOT_RELOAD", raising=False)
        assert _dev_env_hot_reload_enabled() is False

    @patch("asyncio.run")
    @patch("builtins.print")
    def test_init_hypercorn_server(self, mock_print, mock_asyncio_run):
        # Setup
        mock_app = MagicMock()

        # Execute
        ProxyInitializationHelpers._init_hypercorn_server(mock_app, "localhost", 8000, None, None, None)

        # Assert
        mock_asyncio_run.assert_called_once()

        # Test with SSL
        ProxyInitializationHelpers._init_hypercorn_server(mock_app, "localhost", 8000, "cert.pem", "key.pem", "ECDHE")

    @patch("granian.Granian")
    @patch("builtins.print")
    def test_init_granian_server(self, mock_print, mock_granian_cls):
        pytest.importorskip("granian")
        mock_server = MagicMock()
        mock_granian_cls.return_value = mock_server
        fake_interfaces = SimpleNamespace(ASGI="asgi")
        with patch("granian.constants.Interfaces", fake_interfaces):
            ProxyInitializationHelpers._init_granian_server(
                host="0.0.0.0",
                port=4000,
                num_workers=2,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
                max_requests_before_restart=None,
                ciphers=None,
                granian_runtime_threads=None,
            )
        mock_granian_cls.assert_called_once()
        call_kwargs = mock_granian_cls.call_args.kwargs
        assert call_kwargs["target"] == "litellm.proxy.proxy_server:app"
        assert call_kwargs["address"] == "0.0.0.0"
        assert call_kwargs["port"] == 4000
        assert call_kwargs["workers"] == 2
        assert call_kwargs["interface"] == "asgi"
        assert call_kwargs["websockets"] is True
        assert "runtime_threads" not in call_kwargs
        mock_server.serve.assert_called_once()

    @patch("granian.Granian")
    @patch("builtins.print")
    def test_init_granian_server_runtime_threads(self, mock_print, mock_granian_cls):
        pytest.importorskip("granian")
        mock_server = MagicMock()
        mock_granian_cls.return_value = mock_server
        fake_interfaces = SimpleNamespace(ASGI="asgi")
        with patch("granian.constants.Interfaces", fake_interfaces):
            ProxyInitializationHelpers._init_granian_server(
                host="0.0.0.0",
                port=4000,
                num_workers=1,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
                max_requests_before_restart=None,
                ciphers=None,
                granian_runtime_threads=4,
            )
        assert mock_granian_cls.call_args.kwargs["runtime_threads"] == 4

    @patch("granian.Granian")
    @patch("builtins.print")
    def test_init_granian_server_ssl(self, mock_print, mock_granian_cls):
        pytest.importorskip("granian")
        mock_server = MagicMock()
        mock_granian_cls.return_value = mock_server
        fake_interfaces = SimpleNamespace(ASGI="asgi")
        with patch("granian.constants.Interfaces", fake_interfaces):
            ProxyInitializationHelpers._init_granian_server(
                host="0.0.0.0",
                port=4000,
                num_workers=1,
                ssl_certfile_path="/path/to/cert.pem",
                ssl_keyfile_path="/path/to/key.pem",
                max_requests_before_restart=None,
                ciphers=None,
                granian_runtime_threads=None,
            )
        call_kwargs = mock_granian_cls.call_args.kwargs
        assert call_kwargs["ssl_cert"] == Path("/path/to/cert.pem")
        assert call_kwargs["ssl_key"] == Path("/path/to/key.pem")
        mock_server.serve.assert_called_once()

    @patch("granian.Granian")
    def test_init_granian_server_ssl_requires_cert_and_key(self, mock_granian_cls):
        pytest.importorskip("granian")
        fake_interfaces = SimpleNamespace(ASGI="asgi")
        with patch("granian.constants.Interfaces", fake_interfaces):
            with pytest.raises(click.ClickException, match="Both --ssl_certfile_path"):
                ProxyInitializationHelpers._init_granian_server(
                    host="0.0.0.0",
                    port=4000,
                    num_workers=1,
                    ssl_certfile_path="/path/to/cert.pem",
                    ssl_keyfile_path=None,
                    max_requests_before_restart=None,
                    ciphers=None,
                    granian_runtime_threads=None,
                )
        mock_granian_cls.assert_not_called()

    @patch("subprocess.Popen")
    def test_run_ollama_serve(self, mock_popen):
        # Execute
        ProxyInitializationHelpers._run_ollama_serve()

        # Assert
        mock_popen.assert_called_once()

        # Test exception handling
        mock_popen.side_effect = Exception("Test exception")
        ProxyInitializationHelpers._run_ollama_serve()  # Should not raise

    @patch("socket.socket")
    def test_is_port_in_use(self, mock_socket):
        # Setup for port in use
        mock_socket_instance = MagicMock()
        mock_socket_instance.connect_ex.return_value = 0
        mock_socket.return_value.__enter__.return_value = mock_socket_instance

        # Execute and Assert
        assert ProxyInitializationHelpers._is_port_in_use(8000) is True

        # Setup for port not in use
        mock_socket_instance.connect_ex.return_value = 1

        # Execute and Assert
        assert ProxyInitializationHelpers._is_port_in_use(8000) is False

    def test_get_loop_type(self):
        # Test on Windows
        with patch("sys.platform", "win32"):
            assert ProxyInitializationHelpers._get_loop_type() is None

        # Test on Linux
        with patch("sys.platform", "linux"):
            assert ProxyInitializationHelpers._get_loop_type() == "uvloop"

    @pytest.mark.parametrize(("env_value", "expected"), [("asyncio", "asyncio"), ("uvloop", "uvloop"), ("", "uvloop")])
    def test_get_loop_type_honors_litellm_event_loop_env(self, env_value: str, expected: str, monkeypatch) -> None:
        monkeypatch.setattr("sys.platform", "linux")
        monkeypatch.setenv("LITELLM_EVENT_LOOP", env_value)
        assert ProxyInitializationHelpers._get_loop_type() == expected

    def test_selected_loop_factory_imports_on_this_interpreter(self):
        loop_type = ProxyInitializationHelpers._get_loop_type()
        if loop_type is None:
            pytest.skip("uvicorn picks the loop itself on this platform")
        assert callable(import_from_string(LOOP_FACTORIES[loop_type]))

    @patch.dict(os.environ, {}, clear=True)
    def test_database_url_construction_with_special_characters(self):
        # Setup environment variables with special characters that need escaping
        test_env = {
            "DATABASE_HOST": "localhost:5432",
            "DATABASE_USERNAME": "user@with+special",
            "DATABASE_PASSWORD": "test-password-special-chars",
            "DATABASE_NAME": "db_name/test",
        }

        with patch.dict(os.environ, test_env):
            # Call the relevant function - we'll need to extract the database URL construction logic
            # This is simulating what happens in the run_server function when database_url is None
            import urllib.parse

            from litellm.proxy.proxy_cli import append_query_params

            database_host = os.environ["DATABASE_HOST"]
            database_username = os.environ["DATABASE_USERNAME"]
            database_password = os.environ["DATABASE_PASSWORD"]
            database_name = os.environ["DATABASE_NAME"]

            # Test the URL encoding part
            database_username_enc = urllib.parse.quote_plus(database_username)
            database_password_enc = urllib.parse.quote_plus(database_password)
            database_name_enc = urllib.parse.quote_plus(database_name)

            # Construct DATABASE_URL from the provided variables
            database_url: Final = (
                f"postgresql://{database_username_enc}:{database_password_enc}@{database_host}/{database_name_enc}"
            )

            # Assert the correct URL was constructed with properly escaped characters
            expected_url: Final = (
                "postgresql://user%40with%2Bspecial:test-password-special-chars@localhost:5432/db_name%2Ftest"
            )
            assert database_url == expected_url

            # Test appending query parameters
            params = {"connection_limit": 10, "pool_timeout": 60}
            modified_url = append_query_params(database_url, params)
            assert "connection_limit=10" in modified_url
            assert "pool_timeout=60" in modified_url

    def test_append_query_params_handles_missing_url(self):
        from litellm.proxy.proxy_cli import append_query_params

        modified_url = append_query_params(None, {"connection_limit": 10})
        assert modified_url == ""

    @patch("uvicorn.run")
    @patch("atexit.register")  # critical
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_skip_server_startup(
        self, mock_should_update, mock_setup_db, mock_atexit_register, mock_uvicorn_run, tmp_path: Path
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        # Remove DATABASE_URL/DIRECT_URL so the CLI doesn't attempt
        # real prisma operations when these are set in CI.
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["PROMETHEUS_MULTIPROC_DIR"] = str(tmp_path)
        live_proxy_samples = tmp_path / "counter_123.db"
        live_proxy_samples.write_bytes(b"samples of a proxy that is still running")
        with (
            patch.dict(
                os.environ,
                clean_env,
                clear=True,
            ),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    # Prevent real import of proxy_server inside Click's
                    # isolation context (heavy side effects cause stream
                    # lifecycle issues with Click 8.2+)
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            # --- skip startup ---
            result = runner.invoke(run_server, ["--skip_server_startup"])

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            assert "Skipping server startup" in result.output
            mock_uvicorn_run.assert_not_called()

            result = runner.invoke(run_server, ["--skip_server_startup", "--telemetry", "False"])
            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            assert "Skipping server startup" in result.output
            assert "telemetry" not in runner.invoke(run_server, ["--help"]).output
            assert live_proxy_samples.exists()

            # --- normal startup ---
            mock_uvicorn_run.reset_mock()

            result = runner.invoke(run_server, [])

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_uvicorn_run.assert_called_once()
            assert not live_proxy_samples.exists()

    @patch("uvicorn.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_script_boot_imports_the_package_proxy_server(
        self, mock_should_update, mock_setup_db, mock_atexit_register, mock_uvicorn_run
    ):
        package_proxy_server = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        sibling_proxy_server = types.ModuleType("proxy_server")
        clean_env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": sibling_proxy_server, "litellm.proxy.proxy_server": package_proxy_server},
            ),
            patch.object(sys, "argv", ["proxy_cli.py", "--skip_server_startup"]),
            patch.object(sys, "path", list(sys.path)),
            pytest.raises(SystemExit) as exit_info,
        ):
            runpy.run_path(proxy_cli.__file__, run_name="__main__")

        assert exit_info.value.code == 0
        package_proxy_server.save_worker_config.assert_called_once()

    @patch("uvicorn.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_limit_concurrency_passed_to_uvicorn(
        self, mock_should_update, mock_setup_db, mock_atexit_register, mock_uvicorn_run
    ):
        """--limit_concurrency must reach uvicorn.run so uvicorn sheds load with 503
        past the cap; omitted values stay absent and non-positive values are rejected."""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.side_effect = lambda *a, **k: {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(run_server, ["--limit_concurrency", "250"])
            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_uvicorn_run.assert_called_once()
            assert mock_uvicorn_run.call_args.kwargs.get("limit_concurrency") == 250

            mock_uvicorn_run.reset_mock()
            result = runner.invoke(run_server, [])
            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_uvicorn_run.assert_called_once()
            assert "limit_concurrency" not in mock_uvicorn_run.call_args.kwargs

            for invalid_value in ("0", "-1"):
                mock_uvicorn_run.reset_mock()
                result = runner.invoke(
                    run_server,
                    ["--limit_concurrency", invalid_value],
                )
                assert result.exit_code == 2
                assert "Invalid value for '--limit_concurrency'" in result.output
                mock_uvicorn_run.assert_not_called()

    @patch("uvicorn.run")
    @patch("httpx.HTTPTransport.handle_request")
    @patch("atexit.register")
    @patch("subprocess.Popen")
    @patch(
        "litellm.proxy.db.prisma_client.PrismaManager.setup_database"
    )  # test-quality-ok: run_server always wires the DB; same isolation as the sibling CLI tests above
    @patch(  # test-quality-ok: run_server always wires the DB; same isolation as the sibling CLI tests above
        "litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False
    )
    def test_prometheus_metrics_port_starts_separate_metrics_process(
        self,
        mock_should_update,
        mock_setup_db,
        mock_popen,
        mock_atexit_register,
        mock_handle_request,
        mock_uvicorn_run,
        tmp_path,
    ):
        """--prometheus_metrics_port must spawn `python -m litellm.proxy.prometheus_metrics_server` on --host
        with the shared multiproc dir, wait for its /metrics response, and only then start uvicorn. It must stay off by
        default, refuse to share --port, and abort the proxy when the child dies before serving."""
        import httpx
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_popen.return_value = MagicMock(pid=4242, **{"poll.return_value": None})
        probed_urls: list[str] = []

        def child_metrics(request: httpx.Request) -> httpx.Response:
            probed_urls.append(str(request.url))
            return httpx.Response(200, headers={"x-litellm-metrics-pid": "4242"}, content=b"")

        mock_handle_request.side_effect = child_metrics
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env = {
            k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL", "PROMETHEUS_METRICS_PORT")
        }
        clean_env["PROMETHEUS_MULTIPROC_DIR"] = str(tmp_path)
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch(  # test-quality-ok: same isolation as the sibling CLI tests above
                "litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args"
            ) as mock_get_args,
        ):
            mock_get_args.side_effect = lambda *a, **k: {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--host", "127.0.0.1", "--port", "4000", "--prometheus_metrics_port", "4001"],
            )
            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_popen.assert_called_once()
            spawned = list(mock_popen.call_args.args[0])
            assert spawned[1:3] == ["-m", "litellm.proxy.prometheus_metrics_server"]
            assert spawned[3:] == ["--host", "127.0.0.1", "--port", "4001", "--multiproc_dir", str(tmp_path)]
            assert probed_urls == ["http://127.0.0.1:4001/metrics"]
            assert "Serving Prometheus metrics on 127.0.0.1:4001/metrics (pid 4242)" in result.output
            mock_uvicorn_run.assert_called_once()

            mock_popen.reset_mock()
            mock_uvicorn_run.reset_mock()
            mock_popen.return_value = MagicMock(pid=4243, **{"poll.return_value": 1})
            result = runner.invoke(
                run_server,
                ["--port", "4000", "--prometheus_metrics_port", "4001"],
            )
            assert result.exit_code == 1, f"exit_code={result.exit_code}, output={result.output}"
            assert "Prometheus metrics server exited with code 1 before serving 0.0.0.0:4001" in result.output
            mock_uvicorn_run.assert_not_called()

            mock_popen.reset_mock()
            mock_uvicorn_run.reset_mock()
            result = runner.invoke(run_server, [])
            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_popen.assert_not_called()
            mock_uvicorn_run.assert_called_once()

            mock_uvicorn_run.reset_mock()
            result = runner.invoke(
                run_server,
                ["--port", "4000", "--prometheus_metrics_port", "4000"],
            )
            assert result.exit_code == 2
            assert "--prometheus_metrics_port must differ from --port" in result.output
            mock_popen.assert_not_called()
            mock_uvicorn_run.assert_not_called()

            result = runner.invoke(run_server, ["--prometheus_metrics_port", "0"])
            assert result.exit_code == 2
            assert "Invalid value for '--prometheus_metrics_port'" in result.output
            mock_popen.assert_not_called()

    @pytest.mark.parametrize(
        "timeout_config,expected_timeout",
        [
            ({"database_connection_timeout": 30}, 30),
            ({"database_connection_pool_timeout": 45}, 45),
            (
                {
                    "database_connection_timeout": 30,
                    "database_connection_pool_timeout": 45,
                },
                30,
            ),
        ],
    )
    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_db_timeout_settings_are_forwarded_to_pool_timeout(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_subprocess_run,
        timeout_config,
        expected_timeout,
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_subprocess_run.return_value = MagicMock(returncode=0)

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        mock_proxy_module.ProxyConfig.return_value.get_config = AsyncMock(
            return_value={
                "general_settings": {
                    "database_url": "postgresql://test:test@localhost:5432/test",
                    "database_connection_pool_limit": 5,
                    "use_spend_logs_ledger": False,
                    **timeout_config,
                }
            }
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.append_query_params",
                side_effect=lambda url, params: (
                    f"{url}?connection_limit={params['connection_limit']}&pool_timeout={params['pool_timeout']}"
                ),
            ) as mock_append_query_params,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--config", "test-config.yaml", "--skip_server_startup"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_append_query_params.assert_called()
            appended_params = mock_append_query_params.call_args.args[1]
            # The writer's limit of 5 is split, 2 of them going to the Rust pool beside Prisma
            assert appended_params["connection_limit"] == 3
            assert appended_params["pool_timeout"] == expected_timeout

    def test_build_db_connection_url_params_defaults(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(connection_limit=10, pool_timeout=60)
        assert params == {"connection_limit": 10, "pool_timeout": 60}

    def test_build_db_connection_url_params_omits_none_timeouts(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(
            connection_limit=10,
            pool_timeout=60,
            connect_timeout=None,
            socket_timeout=None,
        )
        assert "connect_timeout" not in params
        assert "socket_timeout" not in params

    def test_build_db_connection_url_params_includes_optional_timeouts(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(
            connection_limit=10,
            pool_timeout=60,
            connect_timeout=15,
            socket_timeout=120,
        )
        assert params["connect_timeout"] == 15
        assert params["socket_timeout"] == 120

    def test_build_db_connection_url_params_extras_override_defaults(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(
            connection_limit=10,
            pool_timeout=60,
            extra_params={
                "pgbouncer": "true",
                "statement_cache_size": 0,
                "pool_timeout": 5,
            },
        )
        assert params["pgbouncer"] == "true"
        assert params["statement_cache_size"] == 0
        assert params["pool_timeout"] == 5

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_db_connection_extra_params_forwarded_to_url(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_subprocess_run,
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_subprocess_run.return_value = MagicMock(returncode=0)

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        mock_proxy_module.ProxyConfig.return_value.get_config = AsyncMock(
            return_value={
                "general_settings": {
                    "database_url": "postgresql://test:test@localhost:5432/test",
                    "database_connect_timeout": 15,
                    "database_socket_timeout": 120,
                    "database_extra_connection_params": {
                        "pgbouncer": "true",
                        "statement_cache_size": 0,
                    },
                }
            }
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.append_query_params",
                side_effect=lambda url, params: str(url),
            ) as mock_append_query_params,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--config", "test-config.yaml", "--skip_server_startup"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_append_query_params.assert_called()
            appended_params = mock_append_query_params.call_args.args[1]
            assert appended_params["connect_timeout"] == 15
            assert appended_params["socket_timeout"] == 120
            assert appended_params["pgbouncer"] == "true"
            assert appended_params["statement_cache_size"] == 0

    def test_build_db_connection_url_params_disable_prepared_statements(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(
            connection_limit=10,
            pool_timeout=60,
            disable_prepared_statements=True,
        )
        assert params["pgbouncer"] == "true"

    def test_build_db_connection_url_params_no_pgbouncer_by_default(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(
            connection_limit=10,
            pool_timeout=60,
        )
        assert "pgbouncer" not in params

    def test_build_db_connection_url_params_extra_pgbouncer_overrides_flag(self):
        from litellm.proxy.proxy_cli import _build_db_connection_url_params

        params = _build_db_connection_url_params(
            connection_limit=10,
            pool_timeout=60,
            disable_prepared_statements=True,
            extra_params={"pgbouncer": "false"},
        )
        assert params["pgbouncer"] == "false"

    @pytest.mark.parametrize(
        "config_value, expect_pgbouncer",
        [
            (True, True),
            (False, False),
            ("true", True),
            ("false", False),
            ("not-a-bool", False),
        ],
    )
    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_disable_prepared_statements_forwarded_to_url(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_subprocess_run,
        config_value,
        expect_pgbouncer,
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_subprocess_run.return_value = MagicMock(returncode=0)

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        mock_proxy_module.ProxyConfig.return_value.get_config = AsyncMock(
            return_value={
                "general_settings": {
                    "database_url": "postgresql://test:test@localhost:5432/test",
                    "database_disable_prepared_statements": config_value,
                }
            }
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.append_query_params",
                side_effect=lambda url, params: str(url),
            ) as mock_append_query_params,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--config", "test-config.yaml", "--skip_server_startup"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_append_query_params.assert_called()
            appended_params = mock_append_query_params.call_args.args[1]
            if expect_pgbouncer:
                assert appended_params["pgbouncer"] == "true"
            else:
                assert "pgbouncer" not in appended_params

    @pytest.mark.parametrize(
        "env_value, config_value, expect_pgbouncer",
        [
            ("true", None, True),
            ("1", None, True),
            ("false", None, False),
            (None, None, False),
            ("true", False, True),
            ("false", True, True),
        ],
    )
    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_disable_prepared_statements_env_var_forwarded_to_url(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_subprocess_run,
        env_value,
        config_value,
        expect_pgbouncer,
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_subprocess_run.return_value = MagicMock(returncode=0)

        general_settings = {"database_url": "postgresql://test:test@localhost:5432/test"}
        if config_value is not None:
            general_settings["database_disable_prepared_statements"] = config_value
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        mock_proxy_module.ProxyConfig.return_value.get_config = AsyncMock(
            return_value={"general_settings": general_settings}
        )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DATABASE_URL", "DIRECT_URL", "DATABASE_DISABLE_PREPARED_STATEMENTS")
        }
        if env_value is not None:
            clean_env["DATABASE_DISABLE_PREPARED_STATEMENTS"] = env_value

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.append_query_params",
                side_effect=lambda url, params: str(url),
            ) as mock_append_query_params,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--config", "test-config.yaml", "--skip_server_startup"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            appended_params = mock_append_query_params.call_args.args[1]
            if expect_pgbouncer:
                assert appended_params["pgbouncer"] == "true", appended_params
            else:
                assert "pgbouncer" not in appended_params, appended_params

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_malformed_disable_prepared_statements_env_var_is_rejected_even_when_config_enables_it(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_subprocess_run,
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_subprocess_run.return_value = MagicMock(returncode=0)

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        mock_proxy_module.ProxyConfig.return_value.get_config = AsyncMock(
            return_value={
                "general_settings": {
                    "database_url": "postgresql://test:test@localhost:5432/test",
                    "database_disable_prepared_statements": True,
                }
            }
        )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DATABASE_URL", "DIRECT_URL", "DATABASE_DISABLE_PREPARED_STATEMENTS")
        }
        clean_env["DATABASE_DISABLE_PREPARED_STATEMENTS"] = "enabled"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.append_query_params",
                side_effect=lambda url, params: str(url),
            ) as mock_append_query_params,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--config", "test-config.yaml", "--skip_server_startup"],
            )

            assert isinstance(result.exception, ValueError), f"exit_code={result.exit_code}, output={result.output}"
            assert "DATABASE_DISABLE_PREPARED_STATEMENTS" in str(result.exception), result.exception
            mock_append_query_params.assert_not_called()

    @patch("uvicorn.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_proxy_default_api_version_uses_azure_default(
        self, mock_should_update, mock_setup_db, mock_atexit_register, mock_uvicorn_run
    ):
        """Proxy default api_version should match litellm.AZURE_DEFAULT_API_VERSION for consistency."""
        from click.testing import CliRunner

        import litellm
        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }
            result = runner.invoke(run_server, ["--skip_server_startup"])
            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_proxy_module.save_worker_config.assert_called_once()
            call_kwargs = mock_proxy_module.save_worker_config.call_args[1]
            assert call_kwargs["api_version"] == litellm.AZURE_DEFAULT_API_VERSION

    @patch("uvicorn.run")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_keepalive_timeout_flag(self, mock_should_update, mock_setup_db, mock_print, mock_uvicorn_run):
        """Test that the keepalive_timeout flag is properly passed to uvicorn"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()

        mock_app = MagicMock()
        mock_proxy_config = MagicMock()
        mock_key_mgmt = MagicMock()
        mock_save_worker_config = MagicMock()

        # Strip DATABASE_URL/DIRECT_URL so run_server doesn't enter the prisma
        # DB-setup block (un-timeout'd `subprocess.run(["prisma"])` +
        # migrate-deploy retry loop) — same isolation every other run_server
        # test in this file uses.
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=mock_app,
                        ProxyConfig=mock_proxy_config,
                        KeyManagementSettings=mock_key_mgmt,
                        save_worker_config=mock_save_worker_config,
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.ProxyInitializationHelpers.is_port_in_use",
                return_value=False,
            ),
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
                "timeout_keep_alive": 30,
            }

            result = runner.invoke(run_server, ["--keepalive_timeout", "30"])

            assert result.exit_code == 0
            mock_get_args.assert_called_once_with(
                host="0.0.0.0",
                port=4000,
                log_config=None,
                keepalive_timeout=30,
                timeout_worker_healthcheck=None,
                max_request_header_size=None,
            )
            mock_uvicorn_run.assert_called_once()

            # Check that the uvicorn.run was called with the timeout_keep_alive parameter
            call_args = mock_uvicorn_run.call_args
            assert call_args[1]["timeout_keep_alive"] == 30

    @patch("uvicorn.run")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    def test_timeout_worker_healthcheck_flag(self, mock_should_update, mock_setup_db, mock_print, mock_uvicorn_run):
        """Test that the --timeout_worker_healthcheck flag is threaded through to the uvicorn init helper."""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()

        mock_app = MagicMock()
        mock_proxy_config = MagicMock()
        mock_key_mgmt = MagicMock()
        mock_save_worker_config = MagicMock()

        # Strip DATABASE_URL/DIRECT_URL so run_server doesn't enter the prisma
        # DB-setup block (un-timeout'd `subprocess.run(["prisma"])` +
        # migrate-deploy retry loop) — same isolation every other run_server
        # test in this file uses.
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=mock_app,
                        ProxyConfig=mock_proxy_config,
                        KeyManagementSettings=mock_key_mgmt,
                        save_worker_config=mock_save_worker_config,
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            patch(
                "litellm.proxy.proxy_cli.ProxyInitializationHelpers.is_port_in_use",
                return_value=False,
            ),
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result: Final = runner.invoke(run_server, ["--timeout_worker_healthcheck", "15"])

            assert result.exit_code == 0
            mock_get_args.assert_called_once_with(
                host="0.0.0.0",
                port=4000,
                log_config=None,
                keepalive_timeout=None,
                timeout_worker_healthcheck=15,
                max_request_header_size=None,
            )

    @patch("litellm.proxy.dev_reload.run_uvicorn_with_recycling")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_max_requests_before_restart_flag(self, mock_setup_db, mock_print, mock_run_with_recycling):
        """Test that the max_requests_before_restart flag is passed to uvicorn as limit_max_requests"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()

        mock_app = MagicMock()
        mock_proxy_config = MagicMock()
        mock_key_mgmt = MagicMock()
        mock_save_worker_config = MagicMock()

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(
                os.environ,
                clean_env,
                clear=True,
            ),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=mock_app,
                        ProxyConfig=mock_proxy_config,
                        KeyManagementSettings=mock_key_mgmt,
                        save_worker_config=mock_save_worker_config,
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result: Final = runner.invoke(run_server, ["--max_requests_before_restart", "123"])

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_run_with_recycling.assert_called_once()
            assert mock_run_with_recycling.call_args.args[0]["limit_max_requests"] == 123

    @patch("litellm.proxy.dev_reload.run_uvicorn_with_recycling")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_max_requests_before_restart_jitter_flag(self, mock_setup_db, mock_print, mock_run_with_recycling):
        """--max_requests_before_restart_jitter maps to uvicorn limit_max_requests_jitter"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        class _NewUvicornConfig:
            def __init__(self, limit_max_requests=None, limit_max_requests_jitter=0):
                pass

        runner = CliRunner()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch("uvicorn.Config", _NewUvicornConfig),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                [
                    "--max_requests_before_restart",
                    "1000",
                    "--max_requests_before_restart_jitter",
                    "50",
                ],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_run_with_recycling.assert_called_once()
            options: Final = mock_run_with_recycling.call_args.args[0]
            assert options["limit_max_requests"] == 1000
            assert options["limit_max_requests_jitter"] == 50

    @patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.run_gunicorn_server")
    @patch("uvicorn.run")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_run_gunicorn_passes_max_requests_jitter(
        self, mock_setup_db, mock_print, mock_uvicorn_run, mock_run_gunicorn
    ):
        """--run_gunicorn threads jitter into _run_gunicorn_server, not uvicorn.run"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                [
                    "--run_gunicorn",
                    "--max_requests_before_restart",
                    "900",
                    "--max_requests_before_restart_jitter",
                    "75",
                ],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_uvicorn_run.assert_not_called()
            mock_run_gunicorn.assert_called_once()
            g_kwargs = mock_run_gunicorn.call_args[1]
            assert g_kwargs["max_requests_before_restart"] == 900
            assert g_kwargs["max_requests_before_restart_jitter"] == 75

    @pytest.mark.parametrize("run_gunicorn", [False, True])
    @pytest.mark.parametrize(
        "num_workers,max_requests_before_restart",
        [(1, None), (2, 5)],
    )
    def test_single_worker_max_requests_warning_returns_none(
        self, num_workers, max_requests_before_restart, run_gunicorn
    ):
        """no warning when the flag is unset or more than one worker serves"""
        warning = ProxyInitializationHelpers.single_worker_max_requests_warning(
            num_workers=num_workers,
            max_requests_before_restart=max_requests_before_restart,
            run_gunicorn=run_gunicorn,
        )
        assert warning is None

    def test_single_worker_max_requests_warning_uvicorn(self):
        warning = ProxyInitializationHelpers.single_worker_max_requests_warning(
            num_workers=1,
            max_requests_before_restart=5,
            run_gunicorn=False,
        )
        assert warning is not None
        assert "--max_requests_before_restart 5" in warning
        assert "--num_workers 1" in warning
        assert "uvicorn exits the process" in warning

    def test_single_worker_max_requests_warning_gunicorn(self):
        warning = ProxyInitializationHelpers.single_worker_max_requests_warning(
            num_workers=1,
            max_requests_before_restart=5,
            run_gunicorn=True,
        )
        assert warning is not None
        assert "gunicorn accepts no connections" in warning
        assert "uvicorn exits" not in warning

    @patch("litellm.proxy.dev_reload.run_uvicorn_with_recycling")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_single_worker_max_requests_warning_printed_on_uvicorn(self, mock_setup_db, mock_run_with_recycling):
        """uvicorn single-worker startup prints the does-not-recycle warning"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result: Final = runner.invoke(run_server, ["--max_requests_before_restart", "123"])

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            assert "--max_requests_before_restart 123 with --num_workers 1" in result.output
            assert "uvicorn exits the process" in result.output

    @patch("litellm.proxy.proxy_cli.start_query_engine_reaper")
    @patch("litellm.proxy.dev_reload.run_uvicorn_with_recycling")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_single_worker_max_requests_no_warning_with_two_workers(
        self, mock_setup_db, mock_print, mock_run_with_recycling, mock_start_reaper
    ):
        """num_workers 2 with --max_requests_before_restart prints no warning"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--num_workers", "2", "--max_requests_before_restart", "123"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            assert not any("does not recycle a worker" in str(c) for c in mock_print.call_args_list)

    @patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.run_gunicorn_server")
    @patch("uvicorn.run")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_single_worker_max_requests_warning_printed_on_gunicorn(
        self, mock_setup_db, mock_uvicorn_run, mock_run_gunicorn
    ):
        """--run_gunicorn single-worker startup prints the gunicorn warning variant"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--run_gunicorn", "--max_requests_before_restart", "123"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            assert "--max_requests_before_restart 123 with --num_workers 1" in result.output
            assert "gunicorn accepts no connections" in result.output

    @patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.init_hypercorn_server")
    @patch("uvicorn.run")
    @patch("builtins.print")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    def test_single_worker_max_requests_no_warning_on_hypercorn(
        self, mock_setup_db, mock_print, mock_uvicorn_run, mock_init_hypercorn
    ):
        """hypercorn ignores --max_requests_before_restart, so no warning prints"""
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            result = runner.invoke(
                run_server,
                ["--run_hypercorn", "--max_requests_before_restart", "5"],
            )

            assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
            mock_init_hypercorn.assert_called_once()
            assert not any("does not recycle a worker" in str(c) for c in mock_print.call_args_list)

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_options_include_max_requests_jitter(self):
        """_run_gunicorn_server puts max_requests_jitter into the gunicorn options"""
        pytest.importorskip("gunicorn")

        captured: dict = {}

        def capture_run(self):
            captured["options"] = dict(self.options)

        with (
            patch("gunicorn.app.base.BaseApplication.run", capture_run),
            patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
                "litellm.proxy.proxy_cli.start_query_engine_reaper"
            ),
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="127.0.0.1",
                port=4010,
                app=MagicMock(),
                num_workers=2,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
                max_requests_before_restart=1000,
                max_requests_before_restart_jitter=50,
            )

        assert captured["options"]["max_requests"] == 1000
        assert captured["options"]["max_requests_jitter"] == 50

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_banner_curl_authenticates_and_names_no_model(self, capsys: pytest.CaptureFixture[str]) -> None:
        pytest.importorskip("gunicorn")

        with (
            patch("gunicorn.app.base.BaseApplication.run"),
            patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
                "litellm.proxy.proxy_cli.start_query_engine_reaper"
            ),
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="127.0.0.1",
                port=4012,
                app=MagicMock(),
                num_workers=1,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
            )

        banner: Final = capsys.readouterr().out
        assert "curl --location --noproxy '*' 'http://0.0.0.0:4012/chat/completions'" in banner
        assert '--header "Authorization: Bearer $LITELLM_MASTER_KEY"' in banner
        assert '"model": "<your-model-name>"' in banner

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    @pytest.mark.parametrize("max_request_header_size", [DEFAULT_MAX_REQUEST_HEADER_SIZE, 128 * 1024])
    def test_gunicorn_workers_bound_graceful_shutdown_by_graceful_shutdown_timeout(
        self, monkeypatch, max_request_header_size: int
    ):
        pytest.importorskip("gunicorn")
        import gunicorn.config
        import gunicorn.glogging
        from uvicorn.workers import UvicornWorker

        monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "7.5")
        captured: dict = {}

        def capture_run(self):
            captured["options"] = dict(self.options)

        with (
            patch("gunicorn.app.base.BaseApplication.run", capture_run),
            patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
                "litellm.proxy.proxy_cli.start_query_engine_reaper"
            ),
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="127.0.0.1",
                port=4011,
                app=MagicMock(),
                num_workers=2,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
                max_request_header_size=max_request_header_size,
            )

        for name in ("uvicorn.error", "uvicorn.access"):
            uvicorn_logger = logging.getLogger(name)
            for attr in ("handlers", "level", "propagate"):
                monkeypatch.setattr(uvicorn_logger, attr, getattr(uvicorn_logger, attr))
        gunicorn_cfg = gunicorn.config.Config()
        worker = captured["options"]["worker_class"](
            0, os.getpid(), [], MagicMock(), 30, gunicorn_cfg, gunicorn.glogging.Logger(gunicorn_cfg)
        )

        assert isinstance(worker, UvicornWorker)
        assert worker.config.timeout_graceful_shutdown == 7.5
        assert worker.config.loop == UvicornWorker.CONFIG_KWARGS["loop"]
        assert worker.config.http == UvicornWorker.CONFIG_KWARGS["http"]
        assert worker.config.h11_max_incomplete_event_size == max_request_header_size
        assert captured["options"]["graceful_timeout"] == 8 + GRACEFUL_SHUTDOWN_TEARDOWN_HEADROOM_SECONDS

    @staticmethod
    def _gunicorn_application(**listener: object):
        captured: Final[list] = []

        def capture_run(application) -> None:
            captured.append(application)

        with (
            patch("gunicorn.app.base.BaseApplication.run", capture_run),
            patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
                "litellm.proxy.proxy_cli.start_query_engine_reaper"
            ),
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="0.0.0.0",
                port=4012,
                app=MagicMock(),
                num_workers=2,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
                **listener,
            )
        return captured[0]

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_serving_clients_directly_keeps_its_host_port_and_its_own_trusted_proxies(self):
        pytest.importorskip("gunicorn")
        import gunicorn.config

        config: Final = self._gunicorn_application().cfg
        assert (config.address, config.forwarded_allow_ips) == (
            [("0.0.0.0", 4012)],
            gunicorn.config.Config().forwarded_allow_ips,
        )

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_listens_on_the_socket_it_is_handed_instead_of_its_host_and_port(self):
        pytest.importorskip("gunicorn")
        import socket

        import gunicorn.glogging
        import gunicorn.sock

        with socket.socket() as handed:
            handed.bind(("127.0.0.1", 0))
            handed.listen()
            config: Final = self._gunicorn_application(private_listener=InheritedFd(os.dup(handed.fileno()))).cfg
            listeners: Final = gunicorn.sock.create_sockets(config, gunicorn.glogging.Logger(config))
            try:
                assert [listener.getsockname() for listener in listeners] == [handed.getsockname()]
            finally:
                gunicorn.sock.close_sockets(listeners, unlink=False)

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_workers_on_a_private_listener_ignore_a_forwarded_client(self, monkeypatch):
        pytest.importorskip("gunicorn")
        import gunicorn.config
        import gunicorn.glogging

        for name in ("uvicorn.error", "uvicorn.access"):
            uvicorn_logger = logging.getLogger(name)
            for attr in ("handlers", "level", "propagate"):
                monkeypatch.setattr(uvicorn_logger, attr, getattr(uvicorn_logger, attr))
        application: Final = self._gunicorn_application(private_listener=AssignedPort(45556))
        worker: Final = application.options["worker_class"](
            0, os.getpid(), [], MagicMock(), 30, application.cfg, gunicorn.glogging.Logger(gunicorn.config.Config())
        )
        seen: Final[list[str]] = []

        async def probe(scope, receive, send) -> None:
            seen.append(scope["client"][0])

        worker.config.app = probe
        worker.config.load()
        request_from_loopback: Final = {
            "type": "http",
            "client": ("127.0.0.1", 51234),
            "headers": [(b"x-forwarded-for", b"203.0.113.9")],
        }
        asyncio.run(worker.config.loaded_app(request_from_loopback, AsyncMock(), AsyncMock()))

        assert seen == ["127.0.0.1"]

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_master_is_reserved_for_forking_before_it_runs(self, fork_reservation):
        """preload forks workers from the master, so native routes are forbidden there first"""
        pytest.importorskip("gunicorn")
        reserved_before_run: list = []

        def capture_run(self):
            reserved_before_run.append(fork_reservation.call_args)

        with (
            patch("gunicorn.app.base.BaseApplication.run", capture_run),
            patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
                "litellm.proxy.proxy_cli.start_query_engine_reaper"
            ),
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="127.0.0.1",
                port=4012,
                app=MagicMock(),
                num_workers=2,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
            )

        assert [call.args for call in reserved_before_run] == [("the gunicorn master",)]

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_jitter_without_base_warns(self, capsys: pytest.CaptureFixture[str]):
        """gunicorn path warns when jitter is set without --max_requests_before_restart"""
        pytest.importorskip("gunicorn")

        captured: dict = {}

        def capture_run(self):
            captured["options"] = dict(self.options)

        with (
            patch("gunicorn.app.base.BaseApplication.run", capture_run),
            patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
                "litellm.proxy.proxy_cli.start_query_engine_reaper"
            ),
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="127.0.0.1",
                port=4011,
                app=MagicMock(),
                num_workers=2,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
                max_requests_before_restart=None,
                max_requests_before_restart_jitter=50,
            )

        assert "max_requests" not in captured["options"]
        assert "max_requests_jitter" not in captured["options"]
        assert "has no effect" in capsys.readouterr().out

    def test_apply_uvicorn_jitter_sets_arg_when_supported(self):
        class _NewUvicornConfig:
            def __init__(self, limit_max_requests=None, limit_max_requests_jitter=0):
                pass

        uvicorn_args: dict = {}
        with patch("uvicorn.Config", _NewUvicornConfig):
            ProxyInitializationHelpers._apply_uvicorn_max_requests_jitter(
                uvicorn_args=uvicorn_args,
                max_requests_before_restart=1000,
                jitter=50,
            )
        assert uvicorn_args["limit_max_requests_jitter"] == 50

    def test_apply_uvicorn_jitter_skipped_on_old_uvicorn(self, capsys: pytest.CaptureFixture[str]):
        class _FakeUvicornConfig:
            def __init__(self, limit_max_requests=None):
                pass

        uvicorn_args: dict = {}
        with patch("uvicorn.Config", _FakeUvicornConfig):
            ProxyInitializationHelpers._apply_uvicorn_max_requests_jitter(
                uvicorn_args=uvicorn_args,
                max_requests_before_restart=1000,
                jitter=50,
            )

        assert "limit_max_requests_jitter" not in uvicorn_args
        assert "0.41.0" in capsys.readouterr().out

    def test_apply_uvicorn_jitter_without_base_warns(self, capsys: pytest.CaptureFixture[str]):
        uvicorn_args: dict = {}
        ProxyInitializationHelpers._apply_uvicorn_max_requests_jitter(
            uvicorn_args=uvicorn_args,
            max_requests_before_restart=None,
            jitter=50,
        )

        assert "limit_max_requests_jitter" not in uvicorn_args
        assert "has no effect" in capsys.readouterr().out

    @patch.dict(os.environ, {}, clear=True)
    def test_construct_database_url_from_env_vars(self):
        """Test the construct_database_url_from_env_vars function with various scenarios"""
        from litellm.proxy.utils import construct_database_url_from_env_vars

        # Test with all required variables present
        test_env = {
            "DATABASE_HOST": "localhost:5432",
            "DATABASE_USERNAME": "testuser",
            "DATABASE_PASSWORD": "testpass",
            "DATABASE_NAME": "testdb",
        }

        with patch.dict(os.environ, test_env):
            result = construct_database_url_from_env_vars()
            expected_url = "postgresql://testuser:testpass@localhost:5432/testdb"
            assert result == expected_url

        # Test with special characters that need URL encoding
        test_env_special = {
            "DATABASE_HOST": "localhost:5432",
            "DATABASE_USERNAME": "user@with+special",
            "DATABASE_PASSWORD": "test-password-special-chars",
            "DATABASE_NAME": "db_name/test",
        }

        with patch.dict(os.environ, test_env_special):
            result = construct_database_url_from_env_vars()
            expected_url = (
                "postgresql://user%40with%2Bspecial:test-password-special-chars@localhost:5432/db_name%2Ftest"
            )
            assert result == expected_url

        # Test without password (should still work)
        test_env_no_password = {
            "DATABASE_HOST": "localhost:5432",
            "DATABASE_USERNAME": "testuser",
            "DATABASE_NAME": "testdb",
        }

        with patch.dict(os.environ, test_env_no_password):
            result = construct_database_url_from_env_vars()
            expected_url = "postgresql://testuser@localhost:5432/testdb"
            assert result == expected_url

        # Test with missing required variables (should return None)
        test_env_missing = {
            "DATABASE_HOST": "localhost:5432",
            "DATABASE_USERNAME": "testuser",
            # Missing DATABASE_NAME
        }

        with patch.dict(os.environ, test_env_missing):
            result = construct_database_url_from_env_vars()
            assert result is None

        # Test with empty environment (should return None)
        with patch.dict(os.environ, {}, clear=True):
            result = construct_database_url_from_env_vars()
            assert result is None

    @patch("uvicorn.run")
    @patch("builtins.print")
    def test_run_server_no_config_passed(self, mock_print, mock_uvicorn_run):
        """Test that run_server properly handles the case when no config is passed"""

        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()

        mock_app = MagicMock()
        mock_proxy_config = MagicMock()
        mock_key_mgmt = MagicMock()
        mock_save_worker_config = MagicMock()

        # Mock the ProxyConfig.get_config method to return a proper async config
        async def mock_get_config(config_file_path=None):
            return {"general_settings": {}, "litellm_settings": {}}

        mock_proxy_config_instance = MagicMock()
        mock_proxy_config_instance.get_config = mock_get_config
        mock_proxy_config.return_value = mock_proxy_config_instance

        mock_proxy_server_module = MagicMock(
            app=mock_app,
            ProxyConfig=mock_proxy_config,
            KeyManagementSettings=mock_key_mgmt,
            save_worker_config=mock_save_worker_config,
        )

        # Only remove DATABASE_URL and DIRECT_URL to prevent the database setup
        # code path from running. Do NOT use clear=True as it removes PATH, HOME,
        # etc., which causes imports inside run_server to break in CI (the real
        # litellm.proxy.proxy_server import has heavy side effects that fail
        # without a proper environment).
        env_overrides = {
            "DATABASE_URL": "",
            "DIRECT_URL": "",
            "IAM_TOKEN_DB_AUTH": "",
            "AZURE_POSTGRESQL_AUTH": "",
            "USE_AWS_KMS": "",
        }
        with patch.dict(os.environ, env_overrides):
            # Remove DATABASE_URL entirely so the DB setup block is skipped
            os.environ.pop("DATABASE_URL", None)
            os.environ.pop("DIRECT_URL", None)

            with (
                patch.dict(
                    "sys.modules",
                    {"litellm.proxy.proxy_server": mock_proxy_server_module},
                ),
                patch(
                    "litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args"
                ) as mock_get_args,
            ):
                mock_get_args.return_value = {
                    "app": "litellm.proxy.proxy_server:app",
                    "host": "localhost",
                    "port": 8000,
                }

                # Test with no config parameter (config=None)
                result = runner.invoke(run_server, [])

                assert result.exit_code == 0, (
                    f"run_server failed with exit_code={result.exit_code}, "
                    f"output={result.output}, exception={result.exception}"
                )

                # Verify that uvicorn.run was called
                mock_uvicorn_run.assert_called_once()

                # Reset mocks for second test
                mock_uvicorn_run.reset_mock()

                # Test with explicit --config None (should behave the same)
                result = runner.invoke(run_server, ["--config", "None"])

                assert result.exit_code == 0, (
                    f"run_server failed with exit_code={result.exit_code}, "
                    f"output={result.output}, exception={result.exception}"
                )

                # Verify that uvicorn.run was called again
                mock_uvicorn_run.assert_called_once()


class TestQueryEngineReaperWiring:
    def _invoke_run_server(self, args, env: dict[str, str] | None = None):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        runner = CliRunner()
        clean_env: Final = {
            k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL", "NUM_WORKERS")
        }
        if env:
            clean_env.update(env)
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": MagicMock(
                        app=MagicMock(),
                        ProxyConfig=MagicMock(),
                        KeyManagementSettings=MagicMock(),
                        save_worker_config=MagicMock(),
                    )
                },
            ),
            patch("uvicorn.run") as mock_uvicorn_run,
            patch("litellm.proxy.proxy_cli.start_query_engine_reaper") as mock_start_reaper,
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }
            result = runner.invoke(run_server, args)
        return result, mock_uvicorn_run, mock_start_reaper

    def test_multi_worker_uvicorn_starts_reaper(self):
        result, mock_uvicorn_run, mock_start_reaper = self._invoke_run_server(["--num_workers", "2"])
        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        mock_uvicorn_run.assert_called_once()
        mock_start_reaper.assert_called_once()

    def test_single_worker_uvicorn_does_not_start_reaper(self):
        result, mock_uvicorn_run, mock_start_reaper = self._invoke_run_server(["--num_workers", "1"])
        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        mock_uvicorn_run.assert_called_once()
        mock_start_reaper.assert_not_called()

    def test_num_workers_env_var_sets_uvicorn_workers(self):
        result, mock_uvicorn_run, _ = self._invoke_run_server([], env={"NUM_WORKERS": "3"})
        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        mock_uvicorn_run.assert_called_once()
        assert mock_uvicorn_run.call_args.kwargs["workers"] == 3

    def test_num_workers_flag_beats_env_var(self):
        result, mock_uvicorn_run, _ = self._invoke_run_server(["--num_workers", "2"], env={"NUM_WORKERS": "3"})
        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        mock_uvicorn_run.assert_called_once()
        assert mock_uvicorn_run.call_args.kwargs["workers"] == 2

    @pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
    def test_gunicorn_arbiter_starts_reaper(self):
        pytest.importorskip("gunicorn")

        with (
            patch("gunicorn.app.base.BaseApplication.run"),
            patch("litellm.proxy.proxy_cli.start_query_engine_reaper") as mock_start_reaper,
        ):
            ProxyInitializationHelpers._run_gunicorn_server(
                host="127.0.0.1",
                port=4010,
                app=MagicMock(),
                num_workers=1,
                ssl_certfile_path=None,
                ssl_keyfile_path=None,
            )

        mock_start_reaper.assert_called_once()


class TestRunServerDbSetup:
    """Tests for run_server's prisma setup_database behavior."""

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes")
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema")
    def test_use_prisma_db_push_flag_behavior(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
    ):
        """Test that use_prisma_db_push flag correctly controls PrismaManager.setup_database use_migrate parameter"""
        from litellm.proxy.proxy_cli import run_server

        # Mock subprocess.run to simulate prisma being available
        mock_subprocess_run.return_value = MagicMock(returncode=0)

        # Mock should_update_prisma_schema to return True (so setup_database gets called)
        mock_should_update_schema.return_value = True

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            # Use standalone_mode=False to bypass Click's CliRunner stream
            # isolation which causes flaky "I/O operation on closed file"
            # errors in CI environments (Click 8.3.x stream lifecycle issue).

            # Test 1: Without --use_prisma_db_push flag (default behavior)
            # use_prisma_db_push should be False (default), so use_migrate should be True
            run_server.main(["--skip_server_startup"], standalone_mode=False)
            mock_setup_database.assert_called_with(use_migrate=True, use_v2_resolver=True)

            # Reset mocks
            mock_setup_database.reset_mock()
            mock_should_update_schema.reset_mock()
            mock_should_update_schema.return_value = True

            # Test 2: With --use_prisma_db_push flag set
            # use_prisma_db_push should be True, so use_migrate should be False
            run_server.main(
                ["--skip_server_startup", "--use_prisma_db_push"],
                standalone_mode=False,
            )
            mock_setup_database.assert_called_with(use_migrate=False, use_v2_resolver=True)

    @patch("atexit.register")
    @patch(
        "litellm.proxy.db.prisma_client.PrismaManager.setup_database"
    )  # test-quality-ok: run_server always wires the DB; same isolation as the sibling CLI tests above
    @patch(
        "litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes"
    )  # test-quality-ok: run_server always wires the DB; same isolation as the sibling CLI tests above
    @patch(
        "litellm.proxy.db.check_migration.check_prisma_schema_diff"
    )  # test-quality-ok: run_server always wires the DB; same isolation as the sibling CLI tests above
    @patch(
        "litellm.proxy.db.prisma_client.should_update_prisma_schema"
    )  # test-quality-ok: run_server always wires the DB; same isolation as the sibling CLI tests above
    def test_migrations_run_when_the_prisma_cli_is_not_on_path(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        tmp_path,
        capsys,
    ):
        from litellm.proxy.proxy_cli import run_server

        mock_should_update_schema.return_value = True
        empty_bin = tmp_path / "emptybin"
        empty_bin.mkdir()

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        clean_env["PATH"] = str(empty_bin)

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch(  # test-quality-ok: same isolation as the sibling CLI tests above
                "litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args"
            ) as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            run_server.main(["--skip_server_startup"], standalone_mode=False)

        assert "prisma CLI is neither on PATH" not in capsys.readouterr().out
        mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=True)

    @pytest.mark.parametrize(
        ("database_url", "exits"),
        (("postgresql://test:test@localhost:5432/test", True), (None, False)),
        ids=("database-url-set", "no-database-url"),
    )
    @patch("atexit.register")
    def test_startup_exits_when_the_prisma_toolchain_is_missing_only_if_a_database_is_configured(
        self,
        mock_atexit_register,
        database_url,
        exits,
        tmp_path,
        capsys,
    ):
        """A DATABASE_URL with no way to run the Prisma CLI is fatal; no DATABASE_URL needs no Prisma at all."""
        from litellm_proxy_extras import prisma_toolchain

        from litellm.proxy.proxy_cli import run_server

        empty_bin = tmp_path / "emptybin"
        empty_bin.mkdir()
        real_find_spec = prisma_toolchain.importlib.util.find_spec

        def hide_prisma(name, package=None):
            return None if name == "prisma" else real_find_spec(name, package)

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["PATH"] = str(empty_bin)
        if database_url is not None:
            clean_env["DATABASE_URL"] = database_url

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
            patch.object(prisma_toolchain.importlib.util, "find_spec", side_effect=hide_prisma),
            pytest.raises(SystemExit) if exits else nullcontext() as exit_info,
        ):
            run_server.main(["--skip_server_startup"], standalone_mode=False)

        out = capsys.readouterr().out
        if exits:
            assert exit_info.value.code == 1
            assert "a database URL is set but the prisma CLI is neither on PATH nor importable" in out
            assert "pip install 'litellm[extra_proxy]'" in out
            assert "\x1b[" not in out
        else:
            assert "prisma CLI" not in out
            assert "Setup complete" in out

    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database", return_value=True)
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes", return_value=True)
    def test_a_pgbouncer_that_cannot_start_stops_the_cli_with_an_uncolored_error_off_a_terminal(
        self,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from litellm.proxy.proxy_server import ProxyConfig

        mock_proxy_module: Final = MagicMock(
            app=MagicMock(),
            ProxyConfig=ProxyConfig,
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env: Final = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("DATABASE_URL", "DIRECT_URL", "LITELLM_PGBOUNCER_", "DISABLE_SCHEMA_UPDATE"))
        }
        pgbouncer_env: Final = {
            "DATABASE_URL": "postgresql://test:test@localhost:5432/test",
            "LITELLM_PGBOUNCER_ENABLED": "true",
            "LITELLM_PGBOUNCER_BINARY": str(tmp_path / "missing-pgbouncer"),
        }

        with (
            patch.dict(os.environ, {**clean_env, **pgbouncer_env}, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
            pytest.raises(SystemExit) as exit_info,
        ):
            run_server.main(["--skip_server_startup"], standalone_mode=False)

        error: Final = capsys.readouterr().err
        assert exit_info.value.code == 1
        assert "LITELLM_PGBOUNCER_ENABLED is set but the in-container pgbouncer could not start" in error
        assert "\x1b[" not in error

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes")
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema")
    def test_startup_fails_when_db_setup_fails(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
    ):
        """Test that proxy exits with code 1 when PrismaManager.setup_database returns False, with no opt-in flag"""
        from litellm.proxy.proxy_cli import run_server

        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_should_update_schema.return_value = True
        mock_setup_database.return_value = False

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }

            with pytest.raises(SystemExit) as exc_info:
                run_server.main(["--skip_server_startup"], standalone_mode=False)
            assert exc_info.value.code == 1
            mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=True)

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes")
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema")
    def test_startup_exits_on_non_postgres_database_url(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
        capsys,
    ):
        """A sqlite DATABASE_URL must exit immediately, before any prisma call,
        instead of stalling on a migration against the postgresql-only schema."""
        from litellm.proxy.proxy_cli import run_server

        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_should_update_schema.return_value = True

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "sqlite:///data/litellm.db"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
        ):
            with pytest.raises(SystemExit) as exc_info:
                run_server.main(["--skip_server_startup"], standalone_mode=False)
            assert exc_info.value.code == 1
            mock_setup_database.assert_not_called()
        err: Final = capsys.readouterr().err
        assert "sqlite" in err
        assert "\x1b[" not in err

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes")
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema")
    def test_v2_migration_resolver_opts_in_via_env_var(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
        capsys,
    ):
        """USE_V2_MIGRATION_RESOLVER=true must select the v2 resolver.

        The Helm migrations Job runs `python litellm/proxy/prisma_migration.py`,
        which calls run_server with a fixed argv, so a deployment reaches the
        resolver through the env var rather than a CLI flag.
        """
        from litellm.proxy.proxy_cli import run_server

        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_should_update_schema.return_value = True
        mock_setup_database.return_value = True

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )

        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        clean_env["USE_V2_MIGRATION_RESOLVER"] = "true"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
        ):
            run_server.main(["--skip_server_startup"], standalone_mode=False)

        mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=True)
        assert "--use_v2_migration_resolver is deprecated" not in capsys.readouterr().out

    @patch("subprocess.run", return_value=MagicMock(returncode=0))
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database", return_value=True)
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes")
    def test_the_deprecated_v2_resolver_flag_warns_with_startup_output_suppressed(
        self,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from litellm.proxy.proxy_server import ProxyConfig

        mock_proxy_module: Final = MagicMock(
            app=MagicMock(),
            ProxyConfig=ProxyConfig,
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env: Final = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DATABASE_URL", "DIRECT_URL", "USE_V2_MIGRATION_RESOLVER", "DISABLE_SCHEMA_UPDATE")
        }
        monkeypatch.setattr(litellm, "suppress_startup_output", True)
        monkeypatch.setattr(litellm, "json_logs", False)

        with (
            patch.dict(
                os.environ, {**clean_env, "DATABASE_URL": "postgresql://test:test@localhost:5432/test"}, clear=True
            ),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
        ):
            run_server.main(["--skip_server_startup", "--use_v2_migration_resolver"], standalone_mode=False)

        mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=True)
        assert "--use_v2_migration_resolver is deprecated and has no effect" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("arguments", "environment", "warned"),
        (
            (("--skip_server_startup", "--enforce_prisma_migration_check"), {}, True),
            (("--skip_server_startup",), {"ENFORCE_PRISMA_MIGRATION_CHECK": "true"}, False),
            (("--skip_server_startup",), {"ENFORCE_PRISMA_MIGRATION_CHECK": "false"}, False),
        ),
        ids=("cli-flag", "env-true", "env-false"),
    )
    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database", return_value=True)
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes", return_value=True)
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=True)
    def test_the_retired_enforce_prisma_migration_check_opt_in_still_parses_and_changes_nothing(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
        arguments,
        environment,
        warned,
        capsys,
    ):
        """Deployments still pass the flag or set the env var; the flag is accepted with a
        deprecation line and the env var is ignored, and a successful setup boots either way."""
        from litellm.proxy.proxy_cli import run_server

        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"

        with (
            patch.dict(os.environ, {**clean_env, **environment}, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
        ):
            run_server.main(list(arguments), standalone_mode=False)

        mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=True)
        assert ("--enforce_prisma_migration_check is deprecated and has no effect" in capsys.readouterr().out) is warned

    def test_the_retired_enforce_prisma_migration_check_opt_in_warns_on_health(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`--health` returns before the config is read, where a server start emits the deprecation line;
        it still prints it, as it did when the notice came before that return."""
        with patch("httpx.get", return_value=httpx.Response(200, json={})) as mock_get:
            run_server.main(["--health", "--enforce_prisma_migration_check"], standalone_mode=False)

        assert mock_get.call_args.kwargs["url"] == "http://0.0.0.0:4000/health"
        assert "--enforce_prisma_migration_check is deprecated and has no effect" in capsys.readouterr().out

    def test_the_retired_enforce_prisma_migration_check_opt_in_warns_on_test(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`--test` returns before the config is read too, and prints the deprecation line before its request."""
        with respx.mock:
            respx.get("http://0.0.0.0:4000/v1/models").respond(json={"data": [{"id": "served-chat-model"}]})
            _mock_cli_test_completions("http://0.0.0.0:4000")
            run_server.main(["--test", "--enforce_prisma_migration_check"], standalone_mode=False)

        assert "--enforce_prisma_migration_check is deprecated and has no effect" in capsys.readouterr().out

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database", return_value=True)
    def test_the_retired_enforce_prisma_migration_check_opt_in_warns_without_a_database(
        self,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
        capsys,
    ):
        """The deprecation line does not depend on reaching database setup: a deployment that
        passes the flag with no DATABASE_URL still learns the flag is dead."""
        from litellm.proxy.proxy_cli import run_server

        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
        ):
            run_server.main(
                ["--skip_server_startup", "--enforce_prisma_migration_check"],
                standalone_mode=False,
            )

        mock_setup_database.assert_not_called()
        assert "--enforce_prisma_migration_check is deprecated and has no effect" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "use_legacy_flag, env_value, expected",
        [
            (False, None, True),
            (False, "true", True),
            (False, "false", False),
            (True, None, False),
            (True, "true", False),
        ],
        ids=[
            "unset-env-defaults-to-v2",
            "env-true-selects-v2",
            "env-false-selects-v1",
            "legacy-flag-selects-v1",
            "legacy-flag-beats-env-true",
        ],
    )
    def test_resolve_v2_migration_resolver(self, use_legacy_flag, env_value, expected):
        from litellm.proxy.proxy_cli import resolve_v2_migration_resolver

        assert resolve_v2_migration_resolver(use_legacy_flag=use_legacy_flag, env_value=env_value) is expected

    def test_deprecated_v2_flag_not_reported_outside_a_cli_invocation(self):
        from litellm.proxy.proxy_cli import deprecated_v2_flag_passed_on_cli

        assert deprecated_v2_flag_passed_on_cli() is False

    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes")
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema")
    def test_legacy_resolver_flag_reaches_database_setup(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
    ):
        """--use_legacy_migration_resolver must reach the database setup call.

        The resolver decision itself is covered mock-free above; this is the
        one wiring check that the flag is threaded through run_server.
        """
        from litellm.proxy.proxy_cli import run_server

        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_should_update_schema.return_value = True
        mock_setup_database.return_value = True

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )

        clean_env = {
            k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL", "USE_V2_MIGRATION_RESOLVER")
        }
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
        ):
            run_server.main(
                [
                    "--skip_server_startup",
                    "--use_legacy_migration_resolver",
                ],
                standalone_mode=False,
            )

        mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=False)

    @pytest.mark.parametrize(
        ("arguments", "migrated", "exits", "waits_for_the_build"),
        (
            (("--skip_server_startup",), True, True, True),
            ((), True, False, False),
            ((), False, True, False),
        ),
        ids=("migration-job", "serving-proxy", "serving-proxy-whose-migrations-failed"),
    )
    @patch("uvicorn.run")
    @patch("subprocess.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database", return_value=True)
    @patch("litellm.proxy.db.prisma_client.PrismaManager.build_request_log_indexes", return_value=False)
    @patch("litellm.proxy.db.prisma_client.PrismaManager.start_request_log_index_build")
    @patch("litellm.proxy.db.check_migration.check_prisma_schema_diff")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=True)
    def test_the_migration_job_waits_for_the_index_build_and_a_serving_proxy_starts_it_in_the_background(
        self,
        mock_should_update_schema,
        mock_check_schema_diff,
        mock_start_build,
        mock_build_indexes,
        mock_setup_database,
        mock_atexit_register,
        mock_subprocess_run,
        mock_uvicorn_run,
        arguments,
        migrated,
        exits,
        waits_for_the_build,
    ):
        """`--skip_server_startup` is the migration job: it waits for the index build after the
        migrations and exits 1 when one could not be built. A serving proxy that ran the
        migrations starts the build in the background and serves whatever the build does; one
        whose migrations failed exits 1 and starts no build."""
        from litellm.proxy.proxy_cli import run_server

        mock_setup_database.return_value = migrated
        mock_subprocess_run.return_value = MagicMock(returncode=0)
        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env["DATABASE_URL"] = "postgresql://test:test@localhost:5432/test"
        outcome = pytest.raises(SystemExit) if exits else nullcontext()

        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
            outcome as exc_info,
        ):
            mock_get_args.return_value = {"app": "litellm.proxy.proxy_server:app", "host": "localhost", "port": 8000}
            run_server.main(list(arguments), standalone_mode=False)

        assert (exc_info is not None and exc_info.value.code == 1) is exits
        mock_setup_database.assert_called_once_with(use_migrate=True, use_v2_resolver=True)
        assert mock_build_indexes.call_count == int(migrated and waits_for_the_build)
        assert mock_start_build.call_count == int(migrated and not waits_for_the_build)


# --- Module-level helpers for worker startup hook tests ---

_dummy_hook_called = False


def _dummy_hook():
    """A simple sync hook used by test_should_run_worker_startup_hooks."""
    global _dummy_hook_called
    _dummy_hook_called = True


_dummy_async_hook_called = False


async def _dummy_async_hook():
    """A simple async hook used by test_should_run_async_worker_startup_hook."""
    global _dummy_async_hook_called
    _dummy_async_hook_called = True


def _failing_hook():
    """A hook that always raises, used by test_should_raise_on_failing_hook."""
    raise RuntimeError("Hook failed on purpose")


def _exiting_hook():
    sys.exit(3)


class TestWorkerStartupHooks:
    """Tests for the LITELLM_WORKER_STARTUP_HOOKS mechanism in proxy_startup_event."""

    @pytest.mark.asyncio
    async def test_should_run_worker_startup_hooks(self):
        """Sync worker startup hook is called during proxy_startup_event."""
        global _dummy_hook_called
        _dummy_hook_called = False

        from litellm.proxy.proxy_server import proxy_startup_event

        env_overrides = {
            "LITELLM_WORKER_STARTUP_HOOKS": "tests.unit.proxy.test_proxy_cli:_dummy_hook",
        }
        # Remove DATABASE_URL to avoid real DB setup
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env.update(env_overrides)

        with patch.dict(os.environ, clean_env, clear=True):
            try:
                async with proxy_startup_event(app=None) as _:
                    pass
            except Exception:
                pass  # We expect errors after the hook (no DB, etc.)

        assert _dummy_hook_called is True, "Sync startup hook was not called"

    @pytest.mark.asyncio
    async def test_should_run_async_worker_startup_hook(self):
        """Async worker startup hook is awaited during proxy_startup_event."""
        global _dummy_async_hook_called
        _dummy_async_hook_called = False

        from litellm.proxy.proxy_server import proxy_startup_event

        env_overrides = {
            "LITELLM_WORKER_STARTUP_HOOKS": "tests.unit.proxy.test_proxy_cli:_dummy_async_hook",
        }
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env.update(env_overrides)

        with patch.dict(os.environ, clean_env, clear=True):
            try:
                async with proxy_startup_event(app=None) as _:
                    pass
            except Exception:
                pass

        assert _dummy_async_hook_called is True, "Async startup hook was not called"

    @pytest.mark.asyncio
    async def test_a_hook_that_calls_sys_exit_stops_granian_replacing_workers(self):
        from litellm.proxy.granian_respawn import report_worker_started, respawn_after_startup
        from litellm.proxy.proxy_server import proxy_startup_event

        on, off = threading.Event(), threading.Event()
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        hook_env: Final = {"LITELLM_WORKER_STARTUP_HOOKS": "tests.unit.proxy.test_proxy_cli:_exiting_hook"}

        with (
            patch.dict(os.environ, {**clean_env, **hook_env}, clear=True),
            respawn_after_startup(lambda enabled: (on if enabled else off).set(), lambda: False, lambda: False),
        ):
            report_worker_started()
            assert on.wait(timeout=10)
            with pytest.raises(SystemExit):
                async with proxy_startup_event(app=None) as _:
                    pass
            assert off.wait(timeout=10)

    @pytest.mark.asyncio
    async def test_should_raise_on_failing_worker_startup_hook(self):
        """A failing worker startup hook propagates the error."""
        from litellm.proxy.proxy_server import proxy_startup_event

        env_overrides = {
            "LITELLM_WORKER_STARTUP_HOOKS": "tests.unit.proxy.test_proxy_cli:_failing_hook",
        }
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env.update(env_overrides)

        with patch.dict(os.environ, clean_env, clear=True):
            with pytest.raises(RuntimeError, match="Hook failed on purpose"):
                async with proxy_startup_event(app=None) as _:
                    pass

    @pytest.mark.asyncio
    async def test_should_run_multiple_hooks(self):
        """Multiple comma-separated hooks are all called."""
        global _dummy_hook_called, _dummy_async_hook_called
        _dummy_hook_called = False
        _dummy_async_hook_called = False

        from litellm.proxy.proxy_server import proxy_startup_event

        hooks: Final = "tests.unit.proxy.test_proxy_cli:_dummy_hook,tests.unit.proxy.test_proxy_cli:_dummy_async_hook"
        env_overrides = {
            "LITELLM_WORKER_STARTUP_HOOKS": hooks,
        }
        clean_env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL")}
        clean_env.update(env_overrides)

        with patch.dict(os.environ, clean_env, clear=True):
            try:
                async with proxy_startup_event(app=None) as _:
                    pass
            except Exception:
                pass

        assert _dummy_hook_called is True, "First hook was not called"
        assert _dummy_async_hook_called is True, "Second hook was not called"


@pytest.mark.xdist_group("proxy_cli")
class TestPostgresStatementTimeoutOptions:
    """A batch that outlives the Prisma client's HTTP read timeout keeps running
    server side and holds its row locks until the database finishes it. Postgres
    `statement_timeout` / `lock_timeout` are the only bound that ends that wait,
    so they must survive the trip from general_settings into the connection URL.
    """

    @pytest.mark.parametrize(
        "existing, statement_timeout, lock_timeout, expected",
        [
            ("", 60, 15, "-c statement_timeout=60000 -c lock_timeout=15000"),
            ("", 60, None, "-c statement_timeout=60000"),
            ("", None, 15, "-c lock_timeout=15000"),
            ("", None, None, ""),
            ("", 0.25, None, "-c statement_timeout=250"),
            (
                "-c search_path=app",
                60,
                15,
                "-c search_path=app -c statement_timeout=60000 -c lock_timeout=15000",
            ),
            (
                "-c statement_timeout=5000",
                60,
                15,
                "-c statement_timeout=5000 -c lock_timeout=15000",
            ),
            (
                "-cstatement_timeout=5000",
                60,
                15,
                "-cstatement_timeout=5000 -c lock_timeout=15000",
            ),
            (
                "--statement_timeout=5000",
                60,
                15,
                "--statement_timeout=5000 -c lock_timeout=15000",
            ),
            (
                "-c  statement_timeout=5000",
                60,
                15,
                "-c  statement_timeout=5000 -c lock_timeout=15000",
            ),
        ],
        ids=[
            "both",
            "statement_only",
            "lock_only",
            "neither",
            "fractional_seconds",
            "preserves_unrelated_option",
            "pinned_spaced_wins",
            "pinned_compact_wins",
            "pinned_double_dash_wins",
            "pinned_extra_spaces_wins",
        ],
    )
    def test_pg_options_with_timeouts(self, existing, statement_timeout, lock_timeout, expected):
        from litellm.proxy.proxy_cli import _pg_options_with_timeouts

        assert _pg_options_with_timeouts(existing, statement_timeout, lock_timeout) == expected

    @pytest.mark.parametrize(
        "existing, idle_timeout, expected",
        [
            ("", 30, "-c statement_timeout=60000 -c lock_timeout=15000 -c idle_in_transaction_session_timeout=30000"),
            ("", None, "-c statement_timeout=60000 -c lock_timeout=15000"),
            (
                "-c idle_in_transaction_session_timeout=5000",
                30,
                "-c idle_in_transaction_session_timeout=5000 -c statement_timeout=60000 -c lock_timeout=15000",
            ),
        ],
        ids=["idle_set", "idle_unset", "pinned_idle_wins"],
    )
    def test_pg_options_with_idle_in_transaction_timeout(
        self,
        existing: str,
        idle_timeout: int | None,
        expected: str,
    ) -> None:
        """A transaction that opened and then stalled holds its connection and its
        locks for as long as the client stays silent; ``idle_in_transaction_session_timeout``
        is the only server-side bound on that, so it rides the same ``options`` string."""
        from litellm.proxy.proxy_cli import _pg_options_with_timeouts

        assert _pg_options_with_timeouts(existing, 60, 15, idle_timeout) == expected

    def test_timeouts_reach_the_database_url_from_general_settings(self, tmp_path):
        """The whole point of the setting: it has to land on DATABASE_URL."""
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "database_statement_timeout": 60,
                        "database_lock_timeout": 15,
                        "database_idle_in_transaction_session_timeout": 30,
                    },
                }
            )
        )

        modified_url = self._run_server_and_capture_database_url(str(config_path))

        options = urlparse.parse_qs(urlparse.urlparse(modified_url).query)["options"][0]
        assert "-c statement_timeout=60000" in options
        assert "-c lock_timeout=15000" in options
        assert "-c idle_in_transaction_session_timeout=30000" in options

    def test_no_options_param_when_unset(self, tmp_path):
        """Unset must mean today's behavior, not an empty options string."""
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": {}}))

        modified_url = self._run_server_and_capture_database_url(str(config_path))

        assert "options" not in urlparse.parse_qs(urlparse.urlparse(modified_url).query)

    def test_direct_url_is_never_bounded(self, tmp_path):
        """DIRECT_URL serves migrations, which must not be cancelled mid-way."""
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": {"database_statement_timeout": 60}}))

        captured: Final = _run_server_and_capture_urls(str(config_path), direct_url="postgresql://t:t@localhost:5432/t")

        assert "options" in urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert "options" not in urlparse.parse_qs(urlparse.urlparse(captured["DIRECT_URL"]).query)

    def test_non_numeric_timeout_fails_fast(self, tmp_path):
        """A mistyped value must fail at startup, not deep inside URL assembly."""
        import yaml
        from pydantic import ValidationError

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump({"model_list": [], "general_settings": {"database_statement_timeout": "sixty"}})
        )

        with pytest.raises(ValidationError):
            self._run_server_and_capture_database_url(str(config_path))

    def test_operator_pinned_url_options_are_preserved(self, tmp_path):
        """An operator's own `options` on DATABASE_URL must not be clobbered."""
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {"database_statement_timeout": 60},
                }
            )
        )

        modified_url = self._run_server_and_capture_database_url(
            str(config_path),
            database_url="postgresql://t:t@localhost:5432/t?options=-c%20search_path%3Dapp",
        )

        options = urlparse.parse_qs(urlparse.urlparse(modified_url).query)["options"][0]
        assert "-c search_path=app" in options
        assert "-c statement_timeout=60000" in options

    @staticmethod
    def _run_server_and_capture_database_url(
        config_path: str,
        database_url: str = "postgresql://t:t@localhost:5432/t",
    ) -> str:
        return _run_server_and_capture_urls(config_path, database_url=database_url)["DATABASE_URL"]


_CAPTURED_DB_ENV_VARS = (
    "DATABASE_URL",
    "DIRECT_URL",
    "DATABASE_URL_READ_REPLICA",
    RUST_WRITER_CONNECTIONS_ENV_VAR,
    RUST_READER_CONNECTIONS_ENV_VAR,
)


def _run_server_and_capture_urls(
    config_path: str,
    database_url: str = "postgresql://t:t@localhost:5432/t",
    direct_url: str | None = None,
    read_replica_url: str | None = None,
    extra_args: tuple[str, ...] = (),
) -> dict:
    loaded_config = yaml.safe_load(Path(config_path).read_text())
    mock_proxy_config = MagicMock()
    mock_proxy_config.return_value.get_config = AsyncMock(return_value=loaded_config)
    mock_proxy_module = MagicMock(
        app=MagicMock(),
        ProxyConfig=mock_proxy_config,
        KeyManagementSettings=MagicMock(),
        save_worker_config=MagicMock(),
    )
    clean_env = {k: v for k, v in os.environ.items() if k not in _CAPTURED_DB_ENV_VARS}
    clean_env["DATABASE_URL"] = database_url
    if direct_url is not None:
        clean_env["DIRECT_URL"] = direct_url
    if read_replica_url is not None:
        clean_env["DATABASE_URL_READ_REPLICA"] = read_replica_url

    with (
        patch.dict(os.environ, clean_env, clear=True),
        patch.dict(
            "sys.modules",
            {
                "proxy_server": mock_proxy_module,
                "litellm.proxy.proxy_server": mock_proxy_module,
            },
        ),
        patch("subprocess.run", return_value=MagicMock(returncode=0)),
        patch("atexit.register"),
        patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False),
        patch("litellm.proxy.db.check_migration.check_prisma_schema_diff"),
    ):
        run_server.main(
            ["--config", config_path, "--skip_server_startup", *extra_args],
            standalone_mode=False,
        )
        return {k: os.environ[k] for k in _CAPTURED_DB_ENV_VARS if k in os.environ}


_CAPTURED_URLS: Final = TypeAdapter(dict[str, str])


@pytest.mark.parametrize(
    "general_settings, database_url, expected_limit, expected_name, configured_limit, expected_rust",
    [
        pytest.param(
            {}, "postgresql://t:t@localhost:5432/t", "8", PRISMA_APPLICATION_NAME, "10", "2", id="default_limit"
        ),
        pytest.param(
            {"database_connection_pool_limit": 30},
            "postgresql://t:t@localhost:5432/t?application_name=ops",
            "28",
            "ops",
            "30",
            "2",
            id="configured_limit_and_operator_name",
        ),
        pytest.param(
            {"database_extra_connection_params": {"connection_limit": 5}},
            "postgresql://t:t@localhost:5432/t",
            "3",
            PRISMA_APPLICATION_NAME,
            "5",
            "2",
            id="extra_params_limit",
        ),
        pytest.param(
            {"database_connection_pool_limit": 2},
            "postgresql://t:t@localhost:5432/t",
            "1",
            PRISMA_APPLICATION_NAME,
            "2",
            "1",
            id="two_connections_split_one_each",
        ),
    ],
)
def test_prisma_writer_gives_the_rust_pool_its_share_and_keeps_its_name(
    tmp_path: Path,
    general_settings: dict[str, object],
    database_url: str,
    expected_limit: str,
    expected_name: str | None,
    configured_limit: str,
    expected_rust: str,
) -> None:
    """The writer limit loses the Rust pool's share, which the worker reads back, and gets Prisma's
    application_name unless the operator named it. DIRECT_URL (migrations) keeps the whole configured limit."""
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.dump({"model_list": [], "general_settings": {**general_settings, "use_spend_logs_ledger": False}})
    )

    captured: Final = _CAPTURED_URLS.validate_python(
        _run_server_and_capture_urls(
            str(config_path), database_url=database_url, direct_url="postgresql://t:t@localhost:5432/t"
        )
    )

    writer: Final = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
    direct: Final = urlparse.parse_qs(urlparse.urlparse(captured["DIRECT_URL"]).query)
    assert (writer["connection_limit"], writer.get("application_name")) == (
        [expected_limit],
        None if expected_name is None else [expected_name],
    )
    assert direct["connection_limit"] == [configured_limit]
    assert captured[RUST_WRITER_CONNECTIONS_ENV_VAR] == expected_rust
    assert RUST_READER_CONNECTIONS_ENV_VAR not in captured


@pytest.mark.parametrize(
    "general_settings",
    [
        pytest.param({"database_connection_pool_limit": 1}, id="single_connection"),
        pytest.param({"database_connection_pool_limit": 0}, id="zero"),
        pytest.param({"database_extra_connection_params": {"connection_limit": "abc"}}, id="not_a_number"),
        pytest.param({"database_connection_pool_limit": 10.5}, id="fraction"),
    ],
)
def test_a_writer_limit_with_no_room_for_the_rust_pool_refuses_to_start(
    tmp_path: Path, general_settings: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump({"model_list": [], "general_settings": general_settings}))

    with pytest.raises(SystemExit) as exit_info:
        _run_server_and_capture_urls(str(config_path))

    assert exit_info.value.code == 1
    assert "DATABASE_URL connection_limit" in capsys.readouterr().err


@pytest.mark.parametrize(
    "general_settings, expected_writer, expected_rust_writer, expected_line",
    [
        pytest.param(
            {},
            "8",
            "2",
            "1 worker(s) x (writer connection_limit 8 + rust writer pool 2 + reader connection_limit 48"
            " + rust reader pool 2) = up to 60 connections",
            id="ledger_off_by_default",
        ),
        pytest.param(
            {"use_spend_logs_ledger": True},
            "6",
            "4",
            "1 worker(s) x (writer connection_limit 6 + rust writer pool 4 + reader connection_limit 48"
            " + rust reader pool 2) = up to 60 connections",
            id="ledger_on",
        ),
        pytest.param(
            {"database_connection_pool_limit": 30, "use_spend_logs_ledger": True},
            "26",
            "4",
            "1 worker(s) x (writer connection_limit 26 + rust writer pool 4 + reader connection_limit 48"
            " + rust reader pool 2) = up to 80 connections",
            id="ledger_on_with_a_configured_limit",
        ),
        pytest.param(
            {"use_spend_logs_ledger": False},
            "8",
            "2",
            "1 worker(s) x (writer connection_limit 8 + rust writer pool 2 + reader connection_limit 48"
            " + rust reader pool 2) = up to 60 connections",
            id="ledger_off",
        ),
    ],
)
def test_the_ledger_carves_two_more_rust_writer_connections_out_of_the_writer_limit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    general_settings: dict[str, object],
    expected_writer: str,
    expected_rust_writer: str,
    expected_line: str,
) -> None:
    """The spend log writer writes only on the writer, so the reader keeps the base reserve."""
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump({"model_list": [], "general_settings": general_settings}))

    captured: Final = _CAPTURED_URLS.validate_python(
        _run_server_and_capture_urls(
            str(config_path),
            direct_url="postgresql://t:t@localhost:5432/t",
            read_replica_url="postgresql://t:t@reader:5432/t?connection_limit=50",
        )
    )

    def limit(name: str) -> list[str]:
        return urlparse.parse_qs(urlparse.urlparse(captured[name]).query)["connection_limit"]

    assert (limit("DATABASE_URL"), captured[RUST_WRITER_CONNECTIONS_ENV_VAR]) == (
        [expected_writer],
        expected_rust_writer,
    )
    assert (limit("DATABASE_URL_READ_REPLICA"), captured[RUST_READER_CONNECTIONS_ENV_VAR]) == (["48"], "2")
    assert limit("DIRECT_URL") == ["30" if "database_connection_pool_limit" in general_settings else "10"]
    assert expected_line in capsys.readouterr().out


class TestReadReplicaConnectionParams:
    """The reader is a second Prisma client with its own pool. Without the
    configured params on DATABASE_URL_READ_REPLICA it sizes itself from Prisma's
    `num_physical_cpus * 2 + 1` default, so an operator's cap is not the cap that
    gets enforced.
    """

    def test_pool_settings_reach_the_read_replica_url(self, tmp_path):
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "database_connection_pool_limit": 3,
                        "database_connection_pool_timeout": 20,
                        "database_connect_timeout": 15,
                        "database_socket_timeout": 120,
                        "database_disable_prepared_statements": True,
                        "database_statement_timeout": 60,
                        "use_spend_logs_ledger": False,
                    },
                }
            )
        )

        captured = _run_server_and_capture_urls(
            str(config_path),
            read_replica_url="postgresql://t:t@reader:5432/t",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        # The configured 3 less the Rust reader pool's 2
        assert query["connection_limit"] == ["1"]
        assert query["application_name"] == [PRISMA_APPLICATION_NAME]
        assert query["pool_timeout"] == ["20"]
        assert query["connect_timeout"] == ["15"]
        assert query["socket_timeout"] == ["120"]
        assert query["pgbouncer"] == ["true"]
        assert "-c statement_timeout=60000" in query["options"][0]

    def test_operator_pinned_replica_params_win(self, tmp_path):
        """The documented workaround (params pinned on the replica URL) must keep
        working, so an operator who tuned the reader separately is not overridden.
        """
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "database_connection_pool_limit": 3,
                        "database_connection_pool_timeout": 20,
                        "use_spend_logs_ledger": False,
                    },
                }
            )
        )

        captured = _run_server_and_capture_urls(
            str(config_path),
            read_replica_url="postgresql://t:t@reader:5432/t?connection_limit=50",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        # The pinned 50 is the reader's whole budget, which the Rust reader pool's 2 come out of
        assert query["connection_limit"] == ["48"]
        assert query["pool_timeout"] == ["20"]

    @pytest.mark.parametrize("pinned_limit", ["1", "0", "abc"])
    def test_a_replica_limit_with_no_room_for_the_rust_pool_refuses_to_start(
        self, tmp_path: Path, pinned_limit: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": {}}))

        with pytest.raises(SystemExit) as exit_info:
            _run_server_and_capture_urls(
                str(config_path),
                read_replica_url=f"postgresql://t:t@reader:5432/t?connection_limit={pinned_limit}",
            )

        assert exit_info.value.code == 1
        assert f"DATABASE_URL_READ_REPLICA connection_limit '{pinned_limit}'" in capsys.readouterr().err

    def test_writer_and_reader_each_give_their_own_rust_pool_its_share(self, tmp_path: Path) -> None:
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {"database_connection_pool_limit": 10, "use_spend_logs_ledger": False},
                }
            )
        )

        captured: Final = _CAPTURED_URLS.validate_python(
            _run_server_and_capture_urls(
                str(config_path), read_replica_url="postgresql://t:t@reader:5432/t?connection_limit=2"
            )
        )

        writer: Final = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        reader: Final = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        assert (writer["connection_limit"], captured[RUST_WRITER_CONNECTIONS_ENV_VAR]) == (["8"], "2")
        assert (reader["connection_limit"], captured[RUST_READER_CONNECTIONS_ENV_VAR]) == (["1"], "1")

    def test_connection_budget_line_counts_the_limits_the_final_urls_carry(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import yaml

        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {"database_connection_pool_limit": 3, "use_spend_logs_ledger": False},
                }
            )
        )

        _run_server_and_capture_urls(
            str(config_path),
            read_replica_url="postgresql://t:t@reader:5432/t?connection_limit=50",
        )

        assert (
            "1 worker(s) x (writer connection_limit 1 + rust writer pool 2 + reader connection_limit 48"
            " + rust reader pool 2) = up to 53 connections" in capsys.readouterr().out
        )

    def test_connection_budget_line_counts_each_pool_its_own_rust_share(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": {"database_connection_pool_limit": 2}}))

        _run_server_and_capture_urls(
            str(config_path),
            read_replica_url="postgresql://t:t@reader:5432/t?connection_limit=50",
        )

        assert (
            "1 worker(s) x (writer connection_limit 1 + rust writer pool 1 + reader connection_limit 48"
            " + rust reader pool 2) = up to 52 connections" in capsys.readouterr().out
        )

    def test_connection_budget_line_counts_one_worker_under_hypercorn(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import yaml

        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {"database_connection_pool_limit": 3, "use_spend_logs_ledger": False},
                }
            )
        )

        _run_server_and_capture_urls(
            str(config_path),
            extra_args=("--run_hypercorn", "--num_workers", "4"),
        )

        assert (
            "1 worker(s) x (writer connection_limit 1 + rust writer pool 2) = up to 3 connections"
            in capsys.readouterr().out
        )

    def test_extra_connection_params_never_carry_a_schema_override_to_the_reader(self, tmp_path):
        """database_extra_connection_params is an untyped passthrough, so it can carry a
        search_path. The writer keeps it, the reader must not inherit it, or replica
        queries resolve against the writer's schema.
        """
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "database_connection_pool_limit": 3,
                        "use_spend_logs_ledger": False,
                        "database_extra_connection_params": {
                            "options": "-c search_path=writer_schema",
                            "schema": "writer_schema",
                            "socket_timeout": 90,
                        },
                    },
                }
            )
        )

        captured = _run_server_and_capture_urls(
            str(config_path),
            read_replica_url="postgresql://t:t@reader:5432/t",
        )

        writer_query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert writer_query["options"] == ["-c search_path=writer_schema"]
        assert writer_query["schema"] == ["writer_schema"]

        reader_query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        assert reader_query["connection_limit"] == ["1"]
        assert reader_query["socket_timeout"] == ["90"]
        assert "options" not in reader_query
        assert "schema" not in reader_query

    def test_replica_url_untouched_when_unset(self, tmp_path):
        import yaml

        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": {}}))

        captured = _run_server_and_capture_urls(str(config_path))

        assert "DATABASE_URL_READ_REPLICA" not in captured


class TestMaxIdleConnectionLifetimeDefault:
    """The proxy defaults `max_idle_connection_lifetime` below common infra idle
    timeouts so stale pooled connections are recycled instead of failing requests."""

    def _config(self, tmp_path, general_settings):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": general_settings}))
        return str(config_path)

    def test_default_applied_to_database_and_direct_url(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {}),
            direct_url="postgresql://t:t@localhost:5432/t",
        )

        for env_var in ("DATABASE_URL", "DIRECT_URL"):
            query = urlparse.parse_qs(urlparse.urlparse(captured[env_var]).query)
            assert query["max_idle_connection_lifetime"] == ["60"], env_var

    def test_url_pinned_value_wins_over_default(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {}),
            database_url="postgresql://t:t@localhost:5432/t?max_idle_connection_lifetime=300",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert query["max_idle_connection_lifetime"] == ["300"]

    def test_url_pinned_value_wins_over_config_key(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {"database_max_idle_connection_lifetime": 45}),
            database_url="postgresql://t:t@localhost:5432/t?max_idle_connection_lifetime=300",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert query["max_idle_connection_lifetime"] == ["300"]

    def test_config_key_overrides_default(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {"database_max_idle_connection_lifetime": 45}),
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert query["max_idle_connection_lifetime"] == ["45"]

    def test_extra_connection_params_override_default(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(
                tmp_path,
                {"database_extra_connection_params": {"max_idle_connection_lifetime": 120}},
            ),
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert query["max_idle_connection_lifetime"] == ["120"]

    def test_read_replica_gets_the_default(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {}),
            read_replica_url="postgresql://t:t@reader:5432/t",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        assert query["max_idle_connection_lifetime"] == ["60"]

    def test_replica_pinned_value_wins(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {"database_max_idle_connection_lifetime": 45}),
            read_replica_url="postgresql://t:t@reader:5432/t?max_idle_connection_lifetime=200",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        assert query["max_idle_connection_lifetime"] == ["200"]

    def test_config_key_reaches_the_read_replica(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {"database_max_idle_connection_lifetime": 45}),
            read_replica_url="postgresql://t:t@reader:5432/t",
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL_READ_REPLICA"]).query)
        assert query["max_idle_connection_lifetime"] == ["45"]

    def test_idle_lifetime_params_prefers_configured_value(self):
        from litellm.proxy.db.db_url_settings import idle_lifetime_params

        assert dict(idle_lifetime_params(45)) == {"max_idle_connection_lifetime": 45}
        assert dict(idle_lifetime_params(None)) == {"max_idle_connection_lifetime": 60}


class TestTokenAuthCliFlags:
    """`--azure_postgresql_auth` has to reach the URL assembly the same way the env var does."""

    def _invoke_with_azure_host(self, args):
        from click.testing import CliRunner

        from litellm.proxy.db.token_auth import build_azure_entra_token_provider
        from litellm.proxy.proxy_cli import run_server

        build_azure_entra_token_provider.cache_clear()
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "DATABASE_URL",
                "DIRECT_URL",
                "IAM_TOKEN_DB_AUTH",
                "AZURE_POSTGRESQL_AUTH",
                "DATABASE_URL_READ_REPLICA",
            )
        }
        clean_env["DATABASE_HOST"] = "writer.postgres.database.azure.com"
        clean_env["DATABASE_USER"] = "litellm@contoso.onmicrosoft.com"
        clean_env["DATABASE_NAME"] = "litellm_db"

        mock_proxy_module = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "proxy_server": mock_proxy_module,
                    "litellm.proxy.proxy_server": mock_proxy_module,
                },
            ),
            patch(
                "litellm.secret_managers.get_azure_ad_token_provider.get_azure_ad_token_provider",
                return_value=lambda: "ENTRA_TOKEN",
            ),
            patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False),
            patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database"),
            patch("uvicorn.run"),
            patch("litellm.proxy.proxy_cli.ProxyInitializationHelpers.get_default_unvicorn_init_args") as mock_get_args,
        ):
            mock_get_args.return_value = {
                "app": "litellm.proxy.proxy_server:app",
                "host": "localhost",
                "port": 8000,
            }
            result = CliRunner().invoke(run_server, args)
            database_url = os.getenv("DATABASE_URL")
            toggle = os.getenv("AZURE_POSTGRESQL_AUTH")
        build_azure_entra_token_provider.cache_clear()
        return result, database_url, toggle

    def test_azure_flag_assembles_a_token_bearing_database_url(self):
        result, database_url, toggle = self._invoke_with_azure_host(["--azure_postgresql_auth"])

        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        assert database_url is not None
        assert "ENTRA_TOKEN" in database_url
        assert "writer.postgres.database.azure.com" in database_url
        assert toggle == "True"

    def test_without_the_flag_no_token_is_minted(self):
        result, database_url, toggle = self._invoke_with_azure_host([])

        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        assert "ENTRA_TOKEN" not in (database_url or "")
        assert toggle is None


class TestLibpqSslParamTranslation:
    """Prisma ignores ``sslrootcert`` and treats ``sslmode=verify-full`` as
    ``prefer``, so the URL handed to it must carry Prisma's own strict dialect."""

    @staticmethod
    def _config(tmp_path, general_settings):
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "general_settings": general_settings}))
        return str(config_path)

    def test_libpq_url_is_translated_on_every_prisma_url(self, tmp_path):
        libpq = "?sslmode=verify-full&sslrootcert=/certs/rds-bundle.pem"
        captured = _run_server_and_capture_urls(
            self._config(tmp_path, {}),
            database_url=f"postgresql://t:t@localhost:5432/t{libpq}",
            direct_url=f"postgresql://t:t@direct:5432/t{libpq}",
            read_replica_url=f"postgresql://t:t@reader:5432/t{libpq}",
        )

        for env_var in ("DATABASE_URL", "DIRECT_URL", "DATABASE_URL_READ_REPLICA"):
            query = urlparse.parse_qs(urlparse.urlparse(captured[env_var]).query)
            assert "sslrootcert" not in query, env_var
            assert query["sslmode"] == ["require"], env_var
            assert query["sslcert"] == ["/certs/rds-bundle.pem"], env_var
            assert query["sslaccept"] == ["strict"], env_var

    def test_libpq_params_from_extra_connection_params_are_translated(self, tmp_path):
        captured = _run_server_and_capture_urls(
            self._config(
                tmp_path,
                {
                    "database_extra_connection_params": {
                        "sslmode": "verify-full",
                        "sslrootcert": "/certs/rds-bundle.pem",
                    }
                },
            ),
        )

        query = urlparse.parse_qs(urlparse.urlparse(captured["DATABASE_URL"]).query)
        assert "sslrootcert" not in query
        assert query["sslmode"] == ["require"]
        assert query["sslcert"] == ["/certs/rds-bundle.pem"]
        assert query["sslaccept"] == ["strict"]


@pytest.mark.xdist_group("proxy_cli")
class TestValidateConfigFlag:
    def test_validate_config_valid_config_exits_zero(self, tmp_path, monkeypatch):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": "gpt-4o",
                            "litellm_params": {
                                "model": "openai/gpt-4o",
                                "api_key": "sk-fake",
                            },
                        }
                    ]
                }
            )
        )

        result = CliRunner().invoke(run_server, ["--config", str(config_path), "--validate_config"])

        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        assert "config OK" in result.output

    def test_validate_config_invalid_mcp_server_exits_one(self, tmp_path, monkeypatch):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "mcp_servers": {
                        "zapier": {
                            "url": "https://example.com/mcp",
                            "transport": "http",
                            "per_server_oauth_discovery": "yes",
                        }
                    }
                }
            )
        )

        result = CliRunner().invoke(run_server, ["--config", str(config_path), "--validate_config"])

        assert result.exit_code == 1, f"exit_code={result.exit_code}, output={result.output}"
        assert "per_server_oauth_discovery must be a boolean" in result.output

    @pytest.mark.parametrize(
        ("default_internal_user_params", "expected_error"),
        [
            ({"budget_duration": "1 day"}, "Invalid budget_duration '1 day'"),
            ({"budget_limits": [{"budget_duration": "banana", "max_budget": 5}]}, "Invalid budget_duration 'banana'"),
            ([], "default_internal_user_params: Input should be an object"),
        ],
        ids=["scalar", "window", "not-an-object"],
    )
    def test_validate_config_refuses_a_default_user_budget_user_new_refuses(
        self, tmp_path, monkeypatch, default_internal_user_params, expected_error
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {"model_list": [], "litellm_settings": {"default_internal_user_params": default_internal_user_params}}
            )
        )

        result: Final = CliRunner().invoke(run_server, ["--config", str(config_path), "--validate_config"])

        assert result.exit_code == 1, f"exit_code={result.exit_code}, output={result.output}"
        assert expected_error in result.output

    @pytest.mark.parametrize(
        ("environment_duration", "expected_exit", "expected_output"),
        [("30d", 0, "config OK"), ("1 day", 1, "Invalid budget_duration '1 day'")],
        ids=["resolves-to-valid", "resolves-to-refused"],
    )
    def test_validate_config_checks_a_default_user_budget_after_resolving_environment_references(
        self, tmp_path, monkeypatch, environment_duration, expected_exit, expected_output
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        monkeypatch.setenv("QA_DEFAULT_BUDGET_DURATION", environment_duration)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "litellm_settings": {
                        "default_internal_user_params": {
                            "budget_duration": "os.environ/QA_DEFAULT_BUDGET_DURATION",
                            "budget_limits": [
                                {"budget_duration": "os.environ/QA_DEFAULT_BUDGET_DURATION", "max_budget": 5}
                            ],
                        }
                    },
                }
            )
        )

        result: Final = CliRunner().invoke(run_server, ["--config", str(config_path), "--validate_config"])

        assert result.exit_code == expected_exit, f"exit_code={result.exit_code}, output={result.output}"
        assert expected_output in result.output

    @pytest.mark.parametrize("config_source", ["flag", "env"])
    @patch("uvicorn.run")
    def test_start_refuses_a_default_user_budget_user_new_refuses_before_any_worker_starts(
        self, mock_uvicorn_run, tmp_path, monkeypatch, config_source
    ):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
        config_path: Final = tmp_path / "config.yaml"
        monkeypatch.setenv("QA_DEFAULT_BUDGET_DURATION", "24H")
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "litellm_settings": {
                        "default_internal_user_params": {"budget_duration": "os.environ/QA_DEFAULT_BUDGET_DURATION"}
                    },
                }
            )
        )
        if config_source == "env":
            monkeypatch.setenv("CONFIG_FILE_PATH", str(config_path))
        else:
            monkeypatch.delenv("CONFIG_FILE_PATH", raising=False)
        args: Final = ["--config", str(config_path)] if config_source == "flag" else []

        result: Final = CliRunner().invoke(run_server, args)

        assert result.exit_code == 1, f"exit_code={result.exit_code}, output={result.output}"
        assert "Invalid budget_duration '24H'" in result.output
        mock_uvicorn_run.assert_not_called()

    def test_validate_config_without_config_is_usage_error(self, monkeypatch):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        result = CliRunner().invoke(run_server, ["--validate_config"])

        assert result.exit_code != 0
        assert "--validate_config requires --config" in result.output

    @patch("subprocess.Popen")
    def test_validate_config_with_ollama_model_does_not_start_ollama(self, mock_popen, tmp_path, monkeypatch):
        from click.testing import CliRunner

        from litellm.proxy.proxy_cli import run_server

        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("DIRECT_URL", raising=False)
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": "gpt-4o",
                            "litellm_params": {
                                "model": "openai/gpt-4o",
                                "api_key": "sk-fake",
                            },
                        }
                    ]
                }
            )
        )

        result = CliRunner().invoke(
            run_server,
            ["--config", str(config_path), "--model", "ollama/llama3", "--validate_config"],
        )

        assert result.exit_code == 0, f"exit_code={result.exit_code}, output={result.output}"
        assert "config OK" in result.output
        mock_popen.assert_not_called()


def _boot_from_config_file(config_path: Path, *flags: str) -> str | None:
    env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL", "JSON_LOGS")}
    with patch.dict(os.environ, env, clear=True):
        run_server.main(["--config", str(config_path), "--skip_server_startup", *flags], standalone_mode=False)
        return os.environ.get("JSON_LOGS")


@pytest.mark.parametrize("via_config_file_path_env", [False, True])
def test_the_cli_process_applies_logging_settings_to_its_own_lines_before_starting_workers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, via_config_file_path_env: bool
) -> None:
    from litellm._logging import verbose_db_logger
    from litellm._logging_facilities import configure_logging_facilities

    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump({"model_list": [], "logging_settings": {"facilities": {"database": "ERROR"}}}))
    unrelated: Final = ("DATABASE_URL", "DIRECT_URL", "JSON_LOGS", "CONFIG_FILE_PATH")
    env: Final = {k: v for k, v in os.environ.items() if k not in unrelated}
    config_env: Final = {"CONFIG_FILE_PATH": str(config_path)} if via_config_file_path_env else {}
    config_args: Final = [] if via_config_file_path_env else ["--config", str(config_path)]
    caplog.set_level(logging.WARNING)
    try:
        with patch.dict(os.environ, {**env, **config_env}, clear=True):
            run_server.main([*config_args, "--skip_server_startup"], standalone_mode=False)
        verbose_db_logger.warning("reaped an orphaned query engine")
        verbose_db_logger.error("could not reap a query engine")
    finally:
        verbose_db_logger.setLevel(logging.NOTSET)
        configure_logging_facilities(None)

    assert [r.getMessage() for r in caplog.records if "query engine" in r.getMessage()] == [
        "could not reap a query engine"
    ]


def test_a_worker_process_applies_the_cli_logging_settings_before_the_server_logs(tmp_path: Path) -> None:
    from litellm._logging_facilities import configure_logging_facilities
    from litellm.proxy.proxy_cli import WORKER_LOGGING_SETTINGS_ENV

    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump({"model_list": [], "logging_settings": {"facilities": {"server": "ERROR"}}}))
    env: Final = {k: v for k, v in os.environ.items() if k not in ("DATABASE_URL", "DIRECT_URL", "JSON_LOGS")}
    with patch.dict(os.environ, env, clear=True):
        run_server.main(["--config", str(config_path), "--skip_server_startup"], standalone_mode=False)
        worker_environ: Final = {WORKER_LOGGING_SETTINGS_ENV: os.environ[WORKER_LOGGING_SETTINGS_ENV]}
    configure_logging_facilities(None)
    server: Final = logging.getLogger("uvicorn.error")
    handler: Final = logging.handlers.BufferingHandler(capacity=100)
    server.addHandler(handler)
    try:
        ProxyInitializationHelpers.apply_worker_logging_settings(worker_environ)
        server.setLevel(logging.INFO)
        server.info("Started server process")
        server.error("worker crashed")
    finally:
        server.removeHandler(handler)
        server.setLevel(logging.NOTSET)
        configure_logging_facilities(None)

    assert [record.getMessage() for record in handler.buffer] == ["worker crashed"]


def _server_level_environ(level: str) -> dict[str, str]:
    from litellm.proxy.proxy_cli import WORKER_LOGGING_SETTINGS_ENV

    env: Final = {k: v for k, v in os.environ.items() if k != "LITELLM_LOG"}
    return {**env, WORKER_LOGGING_SETTINGS_ENV: json.dumps({"facilities": {"server": level}})}


@pytest.fixture
def server_logger_state() -> Iterator[None]:
    names: Final = ("uvicorn.error", "uvicorn.access", "uvicorn.asgi", "hypercorn.error")
    saved: Final = {name: (logging.getLogger(name).level, list(logging.getLogger(name).handlers)) for name in names}
    yield
    for name, (level, handlers) in saved.items():
        logging.getLogger(name).setLevel(level)
        logging.getLogger(name).handlers = handlers


@pytest.mark.parametrize(
    ("server_level", "logger_name", "shown_level"),
    [("DEBUG", "uvicorn.error", logging.DEBUG), ("ERROR", "uvicorn.access", logging.INFO)],
)
def test_uvicorn_sets_up_its_loggers_for_a_debug_server_level_and_keeps_its_access_line_for_any_other(
    server_logger_state: None, server_level: str, logger_name: str, shown_level: int
) -> None:
    with patch.dict(os.environ, _server_level_environ(server_level), clear=True):
        args: Final = ProxyInitializationHelpers.get_default_unvicorn_init_args("127.0.0.1", 4000)
    for name in ("uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).setLevel(logging.INFO)
    uvicorn.Config(**{**args, "log_config": None})

    assert logging.getLogger(logger_name).isEnabledFor(shown_level)


def test_hypercorn_sets_up_its_error_logger_for_a_debug_server_level(server_logger_state: None) -> None:
    from hypercorn.logging import Logger

    with (
        patch.dict(os.environ, _server_level_environ("DEBUG"), clear=True),
        patch("asyncio.run"),
        patch("hypercorn.asyncio.serve") as serve,
    ):
        ProxyInitializationHelpers.init_hypercorn_server(MagicMock(), "127.0.0.1", 4000, None, None)
    Logger(serve.call_args.args[1])

    assert logging.getLogger("hypercorn.error").isEnabledFor(logging.DEBUG)


def test_granian_sets_up_its_logger_for_a_debug_server_level() -> None:
    granian = pytest.importorskip("granian")
    from granian.log import log_levels_map

    served: Final[list[object]] = []

    def serve(server: object) -> None:
        served.append(server)

    with (
        patch.dict(os.environ, _server_level_environ("DEBUG"), clear=True),
        patch.object(granian.Granian, "serve", serve),
    ):
        ProxyInitializationHelpers.init_granian_server("127.0.0.1", 4000, 2, None, None, None, None)

    assert [log_levels_map[server.log_level] for server in served] == [logging.DEBUG]


@pytest.mark.skipif(os.name == "nt", reason="gunicorn server path skips Windows")
def test_gunicorn_sets_up_its_error_logger_for_a_debug_server_level() -> None:
    captured: Final[dict[str, str]] = {}

    def capture_run(self: GunicornApplication) -> None:
        captured["loglevel"] = self.cfg.loglevel

    with (
        patch.dict(os.environ, _server_level_environ("DEBUG"), clear=True),
        patch("gunicorn.app.base.BaseApplication.run", capture_run),
        patch(  # test-quality-ok: option tests must not start a thread or change the pytest worker's child ownership
            "litellm.proxy.proxy_cli.start_query_engine_reaper"
        ),
    ):
        ProxyInitializationHelpers.run_gunicorn_server(
            host="127.0.0.1",
            port=4010,
            app=MagicMock(),
            num_workers=2,
            ssl_certfile_path=None,
            ssl_keyfile_path=None,
        )

    assert captured == {"loglevel": "debug"}


COUNTING_SECRET_MANAGER_MODULE: Final = """
import os

from litellm.integrations.custom_secret_manager import CustomSecretManager


class CountingSecretManager(CustomSecretManager):
    def __init__(self):
        super().__init__()
        self._log("constructed")

    @staticmethod
    def _log(event):
        with open(os.environ["SECRET_READ_LOG"], "a") as f:
            f.write(event + "\\n")

    def sync_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        self._log(secret_name)
        return "from-secret-manager"

    async def async_read_secret(self, secret_name, optional_params=None, timeout=None, **kwargs):
        self._log(secret_name)
        return "from-secret-manager"
"""

SECRET_MANAGER_BACKED_CONFIG: Final = """
model_list:
  - model_name: my-model
    litellm_params:
      model: openai/gpt-5.4-mini
      api_key: os.environ/MY_PROVIDER_KEY

litellm_settings:
  suppress_startup_output: true

general_settings:
  key_management_system: custom
  key_management_settings:
    custom_secret_manager: counting_secret_manager.CountingSecretManager
    hosted_keys:
      - MY_PROVIDER_KEY
"""


_PROBE_LOGGER: Final = "litellm-test-worker-log-config"


@pytest.fixture
def probe_logger() -> Iterator[logging.Logger]:
    logger: Final = logging.getLogger(_PROBE_LOGGER)
    yield logger
    logger.setLevel(logging.NOTSET)
    gc.unfreeze()


def _log_config_source(kind: str, tmp_path: Path) -> str | dict[str, object]:
    config: Final[dict[str, object]] = {
        "version": 1,
        "incremental": True,
        "loggers": {_PROBE_LOGGER: {"level": "ERROR"}},
    }
    if kind == "dict":
        return config
    written: Final = tmp_path / f"log_config.{kind}"
    written.write_text(json.dumps(config) if kind == "json" else yaml.dump(config))
    return str(written)


@pytest.mark.parametrize("kind", ["dict", "json", "yaml"])
def test_a_spawned_worker_applies_the_log_config_in_the_app_factory_not_in_uvicorn(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe_logger: logging.Logger
) -> None:
    monkeypatch.setenv(proxy_cli.WORKER_LOG_CONFIG_ENV, "")
    log_config: Final = _log_config_source(kind, tmp_path)
    worker_args: Final = {
        "app": "litellm.proxy.proxy_server:app",
        "log_config": log_config,
        **ProxyInitializationHelpers.child_process_uvicorn_overrides(log_config),
    }
    assert probe_logger.level == logging.ERROR

    probe_logger.setLevel(logging.NOTSET)
    uvicorn.Config(**worker_args)
    assert probe_logger.level == logging.NOTSET

    served: Final = import_from_string(worker_args["app"])()
    assert served is importlib.import_module("litellm.proxy.proxy_server").app
    assert probe_logger.level == logging.ERROR


class TestJsonLogsConfigReachesSpawnedWorkers:
    """`litellm_settings.json_logs: true` turns JSON on inside the CLI process, but the workers that
    uvicorn or granian spawn are fresh interpreters that pick plain or JSON from the JSON_LOGS
    environment variable at import. The CLI has to export it, or every worker logs plain text until
    its own load_config reaches the key. `suppress_startup_output` has the same problem with the banner
    each worker prints before its load_config."""

    @staticmethod
    def _write_config(path: Path, litellm_settings: dict[str, object]) -> Path:
        path.write_text(yaml.dump({"model_list": [], "litellm_settings": litellm_settings}))
        return path

    @staticmethod
    def _env_after_boot(
        name: str,
        config: Path | None = None,
        config_file_path_env: Path | None = None,
        extra_env: dict[str, str] | None = None,
        proxy_config_class: object = None,
    ) -> str | None:
        from litellm.proxy.proxy_server import ProxyConfig

        mock_proxy_module: Final = MagicMock(
            app=MagicMock(),
            ProxyConfig=proxy_config_class or ProxyConfig,
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        clean_env: Final = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "DATABASE_URL",
                "DIRECT_URL",
                "JSON_LOGS",
                "LITELLM_SUPPRESS_STARTUP_OUTPUT",
                "CONFIG_FILE_PATH",
                "LITELLM_CONFIG_BUCKET_NAME",
            )
        }
        config_env: Final = {} if config_file_path_env is None else {"CONFIG_FILE_PATH": str(config_file_path_env)}
        config_args: Final = [] if config is None else ["--config", str(config)]
        with (
            patch.dict(os.environ, {**clean_env, **config_env, **(extra_env or {})}, clear=True),
            patch.dict(
                "sys.modules",
                {"proxy_server": mock_proxy_module, "litellm.proxy.proxy_server": mock_proxy_module},
            ),
            patch("atexit.register"),
            patch("litellm.turn_on_json"),  # test-quality-ok: it swaps every logger handler in this pytest worker
        ):
            run_server.main([*config_args, "--skip_server_startup"], standalone_mode=False)
            return os.environ.get(name)

    def test_json_logs_true_exports_json_logs_to_spawned_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "json_logs", False)
        monkeypatch.setattr(sys, "excepthook", sys.excepthook)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "litellm_settings": {"json_logs": True}}))

        assert _boot_from_config_file(config_path) == "true"

    def test_plain_logs_config_leaves_json_logs_unset(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "json_logs", False)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "litellm_settings": {}}))

        assert _boot_from_config_file(config_path) is None

    @pytest.mark.parametrize("litellm_settings", [[], "", 0, False])
    @pytest.mark.parametrize("via_config_file_path_env", [False, True])
    def test_an_empty_litellm_settings_still_boots(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, litellm_settings: object, via_config_file_path_env: bool
    ) -> None:
        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        config_file: Final = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({"model_list": [], "litellm_settings": litellm_settings}))
        exported: Final = (
            self._env_after_boot("LITELLM_SUPPRESS_STARTUP_OUTPUT", config_file_path_env=config_file)
            if via_config_file_path_env
            else self._env_after_boot("LITELLM_SUPPRESS_STARTUP_OUTPUT", config=config_file)
        )
        assert exported is None

    @pytest.mark.parametrize(("setting", "exported"), [(True, "true"), ("true", None), (False, None)])
    def test_only_a_boolean_suppress_startup_output_reaches_spawned_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: object, exported: str | None
    ) -> None:
        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        config: Final = self._write_config(tmp_path / "config.yaml", {"suppress_startup_output": setting})
        assert self._env_after_boot("LITELLM_SUPPRESS_STARTUP_OUTPUT", config=config) == exported

    @pytest.mark.parametrize(("name", "exported"), [("LITELLM_SUPPRESS_STARTUP_OUTPUT", "true"), ("JSON_LOGS", None)])
    def test_a_config_named_by_CONFIG_FILE_PATH_passes_only_suppress_startup_output_to_spawned_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, exported: str | None
    ) -> None:
        """Its json_logs stays the workers' own to read, as before, so uvicorn's lines keep their plain format."""
        monkeypatch.setattr(litellm, "json_logs", False)
        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        settings: Final[dict[str, object]] = {"json_logs": True, "suppress_startup_output": True}
        config_file: Final = self._write_config(tmp_path / "config.yaml", settings)
        assert self._env_after_boot(name, config_file_path_env=config_file) == exported

    def test_a_CONFIG_FILE_PATH_quiet_config_wins_over_a_cli_config_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Workers load CONFIG_FILE_PATH ahead of --config, so its key quiets the CLI when both are set."""
        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        cli_config: Final = self._write_config(tmp_path / "cli.yaml", {})
        env_config: Final = self._write_config(tmp_path / "env.yaml", {"suppress_startup_output": True})
        exported: Final = self._env_after_boot(
            "LITELLM_SUPPRESS_STARTUP_OUTPUT", config=cli_config, config_file_path_env=env_config
        )
        assert exported == "true"

    @pytest.mark.parametrize(
        ("config_file", "env_file", "extra_env"),
        [
            ("config.yaml", "missing.yaml", {}),
            ("config.json", "config.json", {}),
            ("config.yaml", "config.yaml", {"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"}),
        ],
        ids=["missing-file", "not-yaml", "bucket-config"],
    )
    def test_a_CONFIG_FILE_PATH_workers_skip_is_skipped_by_the_cli_too(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        config_file: str,
        env_file: str,
        extra_env: dict[str, str],
    ) -> None:
        """Workers load CONFIG_FILE_PATH only when it names a YAML file and no config bucket is set, and a boot
        with any other value starts, so the CLI reads nothing from it either instead of failing the boot."""
        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        self._write_config(tmp_path / config_file, {"suppress_startup_output": True})
        exported: Final = self._env_after_boot(
            "LITELLM_SUPPRESS_STARTUP_OUTPUT", config_file_path_env=tmp_path / env_file, extra_env=extra_env
        )
        assert exported is None

    def test_a_CONFIG_FILE_PATH_boot_reads_no_secret_before_the_workers_do(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The CLI takes only the suppress key from CONFIG_FILE_PATH, so a config backed by a secret manager is
        read from it once per worker, as before, not once more by the CLI."""
        from litellm.proxy.proxy_server import ProxyConfig

        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        monkeypatch.setattr(litellm, "secret_manager_client", None)
        monkeypatch.setattr(litellm, "_key_management_system", None)
        monkeypatch.setattr(litellm, "_key_management_settings", litellm._key_management_settings)
        reads: Final = tmp_path / "secret_reads.log"
        (tmp_path / "counting_secret_manager.py").write_text(COUNTING_SECRET_MANAGER_MODULE)
        config_file: Final = tmp_path / "config.yaml"
        config_file.write_text(SECRET_MANAGER_BACKED_CONFIG)

        exported: Final = self._env_after_boot(
            "LITELLM_SUPPRESS_STARTUP_OUTPUT",
            config_file_path_env=config_file,
            extra_env={"SECRET_READ_LOG": str(reads)},
            proxy_config_class=ProxyConfig,
        )

        assert exported == "true"
        assert not reads.exists(), reads.read_text()

    def test_a_CONFIG_FILE_PATH_key_set_in_an_included_file_reaches_spawned_workers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.proxy.proxy_server import ProxyConfig

        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        self._write_config(tmp_path / "quiet.yaml", {"suppress_startup_output": True})
        config_file: Final = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump({"include": ["quiet.yaml"], "model_list": []}))

        exported: Final = self._env_after_boot(
            "LITELLM_SUPPRESS_STARTUP_OUTPUT", config_file_path_env=config_file, proxy_config_class=ProxyConfig
        )

        assert exported == "true"


class TestEnforcePrismaMigrationCheckNoticeAroundTheConfigRead:
    """With a config file, the `--enforce_prisma_migration_check` deprecation notice waits until the config
    is read, so a `json_logs: true` set only there makes it a JSON record, while `suppress_startup_output: true`
    leaves it, since it is a warning. Otherwise it is printed once, and a boot whose config read fails still
    prints it before the error, as it did before the wait."""

    NOTICE: Final = "--enforce_prisma_migration_check is deprecated and has no effect"
    FLAG: Final = "--enforce_prisma_migration_check"

    def test_a_config_read_that_fails_still_prints_the_notice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(litellm, "json_logs", False)

        with pytest.raises(Exception, match="Config file not found"):
            _boot_from_config_file(tmp_path / "missing.yaml", self.FLAG)

        assert capsys.readouterr().out.count(self.NOTICE) == 1

    def test_a_plain_config_prints_the_notice_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(litellm, "json_logs", False)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "litellm_settings": {}}))

        _boot_from_config_file(config_path, self.FLAG)

        assert capsys.readouterr().out.count(self.NOTICE) == 1

    def test_a_config_only_json_logs_makes_the_notice_one_json_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(litellm, "json_logs", False)
        monkeypatch.setattr(sys, "excepthook", sys.excepthook)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "litellm_settings": {"json_logs": True}}))

        _boot_from_config_file(config_path, self.FLAG)

        notice_lines: Final = [line for line in capsys.readouterr().out.splitlines() if self.NOTICE in line]
        assert len(notice_lines) == 1, notice_lines
        assert self.NOTICE in json.loads(notice_lines[0])["message"]

    @pytest.mark.parametrize("json_logs", [False, True])
    def test_a_config_only_suppress_startup_output_keeps_the_notice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], json_logs: bool
    ) -> None:
        monkeypatch.setattr(litellm, "json_logs", json_logs)
        monkeypatch.setattr(litellm, "suppress_startup_output", False)
        config_path: Final = tmp_path / "config.yaml"
        config_path.write_text(yaml.dump({"model_list": [], "litellm_settings": {"suppress_startup_output": True}}))

        _boot_from_config_file(config_path, self.FLAG)

        assert capsys.readouterr().out.count(self.NOTICE) == 1


def test_granian_flag_notices_are_json_records_in_json_mode(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """The yellow notices for the flags Granian ignores (`--max_requests_before_restart`, `--ciphers`) are
    printed while the launcher starts; with json_logs on they are WARNING records on stdout after the INFO
    start line, not plaintext between the records."""
    pytest.importorskip("granian")
    monkeypatch.setattr(litellm, "json_logs", True)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    turn_on_json()

    with (
        patch("granian.Granian") as mock_granian_cls,
        patch("granian.constants.Interfaces", SimpleNamespace(ASGI="asgi")),
    ):
        ProxyInitializationHelpers._init_granian_server(
            host="0.0.0.0",
            port=4000,
            num_workers=2,
            ssl_certfile_path=None,
            ssl_keyfile_path=None,
            max_requests_before_restart=100,
            ciphers="ECDHE",
            granian_runtime_threads=None,
        )

    mock_granian_cls.return_value.serve.assert_called_once()
    out, err = capfd.readouterr()
    assert err == ""
    records: Final = [json.loads(raw) for raw in out.splitlines() if raw.strip()]
    assert [record["message"] for record in records] == [
        "LiteLLM Proxy: Starting server on 0.0.0.0:4000 using Granian",
        "LiteLLM: --max_requests_before_restart is not supported by Granian "
        "(Granian uses workers_lifetime in seconds, not a per-request limit).",
        "LiteLLM: --ciphers is not applied when using --run_granian.",
    ]
    assert [record["level"] for record in records] == ["INFO", "WARNING", "WARNING"]


def test_migration_data_check_exits_zero_when_there_is_nothing_to_dry_run(monkeypatch, capfd):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@db.example/litellm")

    assert ProxyInitializationHelpers.run_migration_data_check(use_migrate=False) == 0

    out, err = capfd.readouterr()
    assert out == "LiteLLM Proxy: The schema is pushed rather than migrated, there is nothing to dry-run.\n"
    assert err == ""


def test_migration_data_check_requires_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(click.UsageError, match="requires DATABASE_URL"):
        ProxyInitializationHelpers.run_migration_data_check(use_migrate=True)


class TestRustForwardServer:
    """The public listener ``run_server`` reports to the Rust supervisor matches what it would serve itself."""

    @staticmethod
    def _server(argv: list[str]):
        params: Final = run_server.make_context("litellm", ["--port", "45999", *argv]).params
        return params, ProxyInitializationHelpers.python_server(
            str(params["host"]),
            int(str(params["port"])),
            params["keepalive_timeout"],
            run_gunicorn=params["run_gunicorn"] is True,
            run_hypercorn=params["run_hypercorn"] is True,
            run_granian=params["run_granian"] is True,
            tls=None not in (params["ssl_keyfile_path"], params["ssl_certfile_path"]),
            config=params["config"],
        )

    def test_the_supervisor_sees_the_config_file_python_would_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONFIG_FILE_PATH", raising=False)
        monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
        config: Final = tmp_path / "config.yaml"
        config.write_text("model_list: []\n")
        _, described = self._server(["--config", str(config)])
        assert described.config_path == str(config)

    def test_the_supervisor_sees_no_config_file_when_python_loads_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CONFIG_FILE_PATH", raising=False)
        _, described = self._server([])
        assert described.config_path is None

    @pytest.mark.parametrize(
        ("argv", "server", "listener"),
        [
            ([], Server.UVICORN, Listener.TCP),
            (["--run_gunicorn"], Server.GUNICORN, Listener.TCP),
            (["--run_hypercorn"], Server.HYPERCORN, Listener.TCP),
            (["--run_granian"], Server.GRANIAN, Listener.TCP),
            (["--ssl_keyfile_path", "key.pem", "--ssl_certfile_path", "cert.pem"], Server.UVICORN, Listener.TLS),
        ],
    )
    def test_the_supervisor_sees_the_server_and_listener_python_would_use(
        self, argv: list[str], server: Server, listener: Listener
    ) -> None:
        _, described = self._server(argv)
        assert (described.server, described.listener) == (server, listener)

    def test_uvicorn_is_described_where_gunicorn_cannot_be_imported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, with_gunicorn = self._server([])
        monkeypatch.setitem(sys.modules, "gunicorn.config", None)
        _, without_gunicorn = self._server([])
        assert without_gunicorn == with_gunicorn

    @patch("uvicorn.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    @pytest.mark.parametrize(
        ("argv", "reason", "served_keyfile"),
        [
            (
                ["--ssl_keyfile_path", "key.pem", "--ssl_certfile_path", "cert.pem"],
                "does not support TLS on the public port",
                "key.pem",
            ),
            (["--ssl_keyfile_path", "key.pem"], "requires the litellm-gateway binary", None),
            (["--ssl_certfile_path", "cert.pem"], "requires the litellm-gateway binary", None),
            (["--ciphers", "ECDHE"], "requires the litellm-gateway binary", None),
        ],
    )
    def test_a_refused_forwarding_start_serves_from_python_alone(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_uvicorn_run,
        argv: list[str],
        reason: str,
        served_keyfile: str | None,
    ) -> None:
        from click.testing import CliRunner

        proxy_module: Final = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        environ: Final = {
            **{
                k: v
                for k, v in os.environ.items()
                if k not in ("DATABASE_URL", "DIRECT_URL", "_LITELLM_GATEWAY_SUPERVISED")
            },
            "LITELLM_RUST_FIRST": "true",
        }
        with (
            patch.dict(os.environ, environ, clear=True),
            patch.dict("sys.modules", {"proxy_server": proxy_module, "litellm.proxy.proxy_server": proxy_module}),
            patch("litellm.proxy.rust_forward.supervisor.gateway_binary", return_value=None),
        ):
            result: Final = CliRunner().invoke(run_server, ["--port", "45999", *argv])
        assert result.exit_code == 0, result.output
        assert f"LITELLM_RUST_FIRST {reason}" in result.output
        assert "so Python serves the public port without Rust forwarding" in result.output
        mock_uvicorn_run.assert_called_once()
        assert mock_uvicorn_run.call_args.kwargs.get("ssl_keyfile") == served_keyfile
        assert mock_uvicorn_run.call_args.kwargs["port"] == 45999

    def test_an_invalid_rust_switch_stops_startup_with_one_line_naming_it(self) -> None:
        from click.testing import CliRunner

        with patch.dict(os.environ, {"LITELLM_RUST_FIRST": "sometimes"}):
            result: Final = CliRunner().invoke(run_server, ["--port", "45999"])
        lines: Final = result.output.splitlines()
        assert (result.exit_code, len(lines)) == (1, 1)
        assert lines[0].startswith("Error: LITELLM_RUST_FIRST is invalid: ")

    def test_a_metrics_port_on_the_public_port_is_refused_before_forwarding_starts(self) -> None:
        from click.testing import CliRunner

        with (
            patch.dict(os.environ, {"LITELLM_RUST_FIRST": "true"}),
            patch("litellm.proxy.rust_forward.supervisor.supervise") as supervise,
        ):
            result: Final = CliRunner().invoke(run_server, ["--port", "45999", "--prometheus_metrics_port", "45999"])
        assert result.exit_code == 2
        assert "--prometheus_metrics_port must differ from --port" in result.output
        supervise.assert_not_called()

    @staticmethod
    def _served_by_python(params: dict[str, object]) -> tuple[object, ...]:
        if params["run_gunicorn"]:
            gunicorn: Final = GunicornConfig()
            return gunicorn.keepalive, GracefulShutdownManager.get_timeout(), ",".join(gunicorn.forwarded_allow_ips)
        served: Final = uvicorn.Config(
            **ProxyInitializationHelpers.get_default_unvicorn_init_args(
                "127.0.0.1", 45555, keepalive_timeout=params["keepalive_timeout"]
            )
        )
        return served.timeout_keep_alive, served.timeout_graceful_shutdown, served.forwarded_allow_ips

    @pytest.mark.parametrize(
        ("argv", "environ"),
        [
            ([], {}),
            (["--keepalive_timeout", "2"], {"GRACEFUL_SHUTDOWN_TIMEOUT": "12.5"}),
            ([], {"KEEPALIVE_TIMEOUT": "7", "FORWARDED_ALLOW_IPS": "10.0.0.5"}),
            (["--run_gunicorn", "--keepalive_timeout", "9"], {}),
        ],
    )
    def test_rust_follows_the_keepalive_drain_and_trust_python_serves_with(
        self, argv: list[str], environ: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("KEEPALIVE_TIMEOUT", "GRACEFUL_SHUTDOWN_TIMEOUT", "FORWARDED_ALLOW_IPS"):
            monkeypatch.delenv(name, raising=False)
        for name, value in environ.items():
            monkeypatch.setenv(name, value)
        params, server = self._server(argv)
        assert (
            server.keepalive_seconds,
            server.graceful_timeout_seconds,
            server.trusted_proxies,
        ) == self._served_by_python(params)

    @patch("uvicorn.run")
    @patch("atexit.register")
    @patch("litellm.proxy.db.prisma_client.PrismaManager.setup_database")
    @patch("litellm.proxy.db.prisma_client.should_update_prisma_schema", return_value=False)
    @pytest.mark.parametrize(
        ("supervised", "keeps_samples"),
        [
            (None, False),
            (Supervised(AssignedPort(45999), "127.0.0.1"), False),
            (Supervised(AssignedPort(45999), "127.0.0.1", "prepared"), True),
        ],
    )
    def test_a_single_worker_keeps_the_multiproc_dir_only_the_supervisor_prepared(
        self,
        mock_should_update,
        mock_setup_db,
        mock_atexit_register,
        mock_uvicorn_run,
        supervised: Supervised | None,
        keeps_samples: bool,
        tmp_path: Path,
    ) -> None:
        multiproc_dir: Final = tmp_path / "prepared"
        multiproc_dir.mkdir()
        samples: Final = multiproc_dir / "counter_123.db"
        samples.write_bytes(b"samples Rust already wrote")
        proxy_module: Final = MagicMock(
            app=MagicMock(),
            ProxyConfig=MagicMock(),
            KeyManagementSettings=MagicMock(),
            save_worker_config=MagicMock(),
        )
        handed: Final = (
            {}
            if supervised is None
            else supervised_environment(
                Supervised(
                    supervised.listener,
                    supervised.trusted_proxies,
                    None if supervised.prometheus_multiproc_dir is None else str(multiproc_dir),
                )
            )
        )
        environ: Final = {
            **{
                k: v
                for k, v in os.environ.items()
                if k
                not in (
                    "DATABASE_URL",
                    "DIRECT_URL",
                    "LITELLM_RUST_FIRST",
                    "_LITELLM_GATEWAY_SUPERVISED",
                    "prometheus_multiproc_dir",
                )
            },
            "PROMETHEUS_MULTIPROC_DIR": str(multiproc_dir),
            **handed,
        }
        with (
            patch.dict(os.environ, environ, clear=True),
            patch.dict("sys.modules", {"proxy_server": proxy_module, "litellm.proxy.proxy_server": proxy_module}),
            patch("litellm.proxy.rust_forward.mode.stop_with_supervisor"),
        ):
            result: Final = CliRunner().invoke(run_server, ["--port", "45999", "--num_workers", "1"])
            served_with: Final = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        assert result.exit_code == 0, result.output
        mock_uvicorn_run.assert_called_once()
        assert (samples.exists(), served_with) == (keeps_samples, str(multiproc_dir))


def test_control_plane_rejects_multiple_workers() -> None:
    from litellm.proxy.proxy_cli import run_server

    result: Final = CliRunner().invoke(run_server, ["--control-plane", "--port", "8100", "--num_workers", "3"])
    assert result.exit_code == 2
    assert "scale the control plane with replicas." in result.output


@patch("uvicorn.run")
def test_migration_data_check_precedes_control_plane_startup(
    mock_uvicorn_run: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("USE_AWS_KMS", raising=False)
    from litellm.proxy.proxy_cli import run_server

    result: Final = CliRunner().invoke(run_server, ["--control-plane", "--check_migrations_against_existing_data"])
    assert result.exit_code == 2
    assert "requires DATABASE_URL" in result.output
    mock_uvicorn_run.assert_not_called()


def test_control_plane_cli_uses_decrypted_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("USE_AWS_KMS", "True")
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    monkeypatch.delenv("KMS_TEST_SETTING", raising=False)

    def decrypt_env() -> dict[str, str]:
        return {"LITELLM_MASTER_KEY": MASTER_KEY, "KMS_TEST_SETTING": "decrypted"}

    with patch("uvicorn.run") as uvicorn_run:
        result: Final = CliRunner().invoke(
            run_server,
            ["--control-plane", "--host", "127.0.0.1", "--port", "8100"],
            obj=CliDependencies(decrypt_env=decrypt_env, license_check=Licensed),
        )

    assert result.exit_code == 0, result.output
    assert os.environ["KMS_TEST_SETTING"] == "decrypted"
    assert os.environ["LITELLM_MASTER_KEY"] == MASTER_KEY
    app: Final = uvicorn_run.call_args.kwargs["app"]
    assert TestClient(app).get("/healthz").status_code == 200


def test_control_plane_cli_serves_the_real_app_with_uvicorn_options(monkeypatch: pytest.MonkeyPatch) -> None:
    context: Final = run_server.make_context(
        "litellm",
        [
            "--control-plane",
            "--host",
            "127.0.0.1",
            "--port",
            "8100",
            "--log_config",
            "logging.yaml",
            "--keepalive_timeout",
            "30",
            "--max_request_header_size",
            "8192",
            "--limit_concurrency",
            "250",
        ],
    )
    params: Final = TypeAdapter(dict[str, object]).validate_python(context.params)
    host: Final = params["host"]
    port: Final = params["port"]
    limit_concurrency: Final = params["limit_concurrency"]
    log_config: Final = params["log_config"]
    keepalive_timeout: Final = params["keepalive_timeout"]
    max_request_header_size: Final = params["max_request_header_size"]
    assert params["control_plane"] is True
    assert isinstance(host, str) and isinstance(port, int)
    assert limit_concurrency == 250
    assert log_config == "logging.yaml" and isinstance(log_config, str)
    assert keepalive_timeout == 30 and isinstance(keepalive_timeout, int)
    assert max_request_header_size == 8192 and isinstance(max_request_header_size, int)
    settings: Final = ControlPlaneSettings.model_validate({"LITELLM_MASTER_KEY": MASTER_KEY})
    uvicorn_run: Final = MagicMock()
    with patch("uvicorn.run", uvicorn_run):
        serve_control_plane(
            host=host,
            port=port,
            settings=lambda: settings,
            license_check=Licensed,
            limit_concurrency=limit_concurrency,
            log_config=log_config,
            keepalive_timeout=keepalive_timeout,
            max_request_header_size=max_request_header_size,
        )

    call: Final = uvicorn_run.call_args.kwargs
    assert (call["host"], call["port"]) == (host, port)
    assert (call["log_config"], call["timeout_keep_alive"], call["h11_max_incomplete_event_size"]) == (
        "logging.yaml",
        30,
        8192,
    )
    assert call["limit_concurrency"] == 250
    response: Final = TestClient(call["app"]).get("/healthz")
    assert (response.status_code, response.json()) == (200, {"status": "ok"})


@pytest.mark.parametrize(
    ("argv", "env_timeout", "expected"),
    [
        ([], None, 95),
        ([], "0", 0),
        ([], "5", 5),
        (["--keepalive_timeout", "0"], "5", 0),
        (["--keepalive_timeout", "5"], "0", 5),
    ],
)
def test_uvicorn_serves_the_effective_keepalive_timeout(
    argv: list[str], env_timeout: str | None, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("DATABASE_URL", "DIRECT_URL", "KEEPALIVE_TIMEOUT", "LITELLM_RUST_FIRST"):
        monkeypatch.delenv(name, raising=False)
    if env_timeout is not None:
        monkeypatch.setenv("KEEPALIVE_TIMEOUT", env_timeout)

    with patch("uvicorn.run") as serve:
        result: Final = CliRunner().invoke(run_server, ["--port", "45999", *argv])

    assert result.exit_code == 0, result.output
    serve.assert_called_once()
    assert serve.call_args.kwargs["timeout_keep_alive"] == expected


def test_limit_concurrency_environment_reaches_control_plane_serve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIMIT_CONCURRENCY", "321")
    context: Final = run_server.make_context("litellm", ["--control-plane"])
    params: Final = TypeAdapter(dict[str, object]).validate_python(context.params)
    host: Final = params["host"]
    port: Final = params["port"]
    limit_concurrency: Final = params["limit_concurrency"]
    assert isinstance(host, str) and isinstance(port, int)
    assert limit_concurrency == 321 and isinstance(limit_concurrency, int)
    settings: Final = ControlPlaneSettings.model_validate({"LITELLM_MASTER_KEY": MASTER_KEY})
    uvicorn_run: Final = MagicMock()
    with patch("uvicorn.run", uvicorn_run):
        serve_control_plane(
            host=host,
            port=port,
            settings=lambda: settings,
            license_check=Licensed,
            limit_concurrency=limit_concurrency,
        )
    assert uvicorn_run.call_args.kwargs["limit_concurrency"] == 321
    assert TestClient(uvicorn_run.call_args.kwargs["app"]).get("/healthz").status_code == 200


@pytest.mark.parametrize("args", [("--control-plane", "--version"), ("--control-plane", "--health")])
def test_utility_commands_do_not_decrypt_kms_environment(
    args: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("USE_AWS_KMS", "True")

    def fail_if_called() -> dict[str, str]:
        raise AssertionError("utility command called the decryptor")

    with patch(
        "httpx.get",
        return_value=httpx.Response(
            200,
            json={"status": "ok"},
            request=httpx.Request("GET", "http://localhost/health"),
        ),
    ):
        result: Final = CliRunner().invoke(
            run_server,
            args,
            obj=CliDependencies(decrypt_env=fail_if_called),
        )

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("control_plane", "skip_server_startup", "utility_command", "expected"),
    [
        (True, False, False, True),
        (True, True, False, True),
        (True, False, True, False),
        (False, False, False, False),
        (False, True, True, False),
    ],
)
def test_migrations_and_utility_commands_win_over_an_inherited_control_plane_flag(
    control_plane: bool, skip_server_startup: bool, utility_command: bool, expected: bool
) -> None:
    from litellm.proxy.proxy_cli import control_plane_requested

    assert control_plane_requested(control_plane, skip_server_startup, utility_command) is expected


@patch("uvicorn.run")
def test_version_prints_the_version_even_with_the_control_plane_flag(mock_uvicorn_run: MagicMock) -> None:
    result: Final = CliRunner().invoke(run_server, ["--control-plane", "--version"])
    assert result.exit_code == 0, result.output
    assert "version" in result.output.lower() and mock_uvicorn_run.call_count == 0


@pytest.mark.parametrize("flag", ["--run_hypercorn", "--run_gunicorn", "--run_granian", "--reload"])
def test_other_servers_and_reload_are_a_usage_error_with_the_control_plane_flag(flag: str) -> None:
    from litellm.proxy.proxy_cli import run_server

    result: Final = CliRunner().invoke(run_server, ["--control-plane", flag])
    assert result.exit_code == 2 and "plain uvicorn" in result.output


def test_control_plane_rejects_a_lone_tls_file() -> None:
    result: Final = CliRunner().invoke(run_server, ["--control-plane", "--ssl_keyfile_path", "/c/tls.key"])
    assert result.exit_code == 2 and "both" in result.output


def test_control_plane_migration_job_needs_only_its_own_database_and_never_starts_prisma_or_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.control_plane.store.migrate import migrate_from_environment

    monkeypatch.setenv("CONTROL_PLANE_DATABASE_URL", "postgresql://dedicated/control")
    monkeypatch.setenv("DATABASE_URL", "invalid-proxy-database")
    monkeypatch.delenv("CONTROL_PLANE_REDIS_URL", raising=False)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    monkeypatch.delenv("USE_AWS_KMS", raising=False)
    migrated: Final[list[str]] = []  # mutable-ok: records the one-shot invocation

    def upgrade(url: SecretStr) -> None:
        migrated.append(url.get_secret_value())

    result: Final = CliRunner().invoke(
        run_server,
        ["--control-plane", "--skip_server_startup"],
        obj=CliDependencies(migrate_control_plane=lambda: migrate_from_environment(upgrade)),
    )
    assert result.exit_code == 0, result.output
    assert migrated == ["postgresql://dedicated/control"]
    assert "migrations are current" in result.output


def test_control_plane_migration_job_rejects_missing_dedicated_database_instead_of_using_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONTROL_PLANE_DATABASE_URL", raising=False)
    monkeypatch.delenv("USE_AWS_KMS", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://proxy/should-not-be-used")
    result: Final = CliRunner().invoke(run_server, ["--control-plane", "--skip_server_startup"])
    assert result.exit_code != 0
    assert "CONTROL_PLANE_DATABASE_URL is required" in result.output


def test_control_plane_migration_failure_is_nonzero_and_does_not_disclose_dsn(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.control_plane.store.migrate import migrate_from_environment

    monkeypatch.setenv("CONTROL_PLANE_DATABASE_URL", "postgresql://private-password@dedicated/control")
    monkeypatch.delenv("USE_AWS_KMS", raising=False)

    def upgrade(_url: SecretStr) -> None:
        raise RuntimeError("private-password")

    result: Final = CliRunner().invoke(
        run_server,
        ["--control-plane", "--skip_server_startup"],
        obj=CliDependencies(migrate_control_plane=lambda: migrate_from_environment(upgrade)),
    )
    assert result.exit_code != 0
    assert "Control-plane migration failed" in result.output
    assert "private-password" not in result.output


@pytest.mark.parametrize(
    ("flags", "litellm_log", "expected"),
    [
        pytest.param([], None, logging.ERROR, id="config alone"),
        pytest.param(["--detailed_debug"], None, logging.DEBUG, id="--detailed_debug beats the config level"),
        pytest.param(["--debug"], None, logging.INFO, id="--debug beats the config level"),
        pytest.param([], "DEBUG", logging.DEBUG, id="LITELLM_LOG beats the config level"),
        pytest.param([], "CRITICAL", logging.ERROR, id="a quieter LITELLM_LOG leaves the config level"),
    ],
)
def test_debug_flags_and_litellm_log_beat_a_quieter_logging_settings_level(
    tmp_path: Path, flags: list[str], litellm_log: str | None, expected: int
) -> None:
    from litellm._logging import verbose_db_logger, verbose_logger, verbose_proxy_logger, verbose_router_logger
    from litellm._logging_facilities import configure_logging_facilities

    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump({"model_list": [], "logging_settings": {"facilities": {"database": "ERROR"}}}))
    unrelated: Final = ("DATABASE_URL", "DIRECT_URL", "JSON_LOGS", "CONFIG_FILE_PATH", "LITELLM_LOG", "WORKER_CONFIG")
    env: Final = {k: v for k, v in os.environ.items() if k not in unrelated}
    litellm_log_env: Final = {} if litellm_log is None else {"LITELLM_LOG": litellm_log}
    restored: Final = [(lg, lg.level) for lg in (verbose_logger, verbose_router_logger, verbose_proxy_logger)]
    try:
        with patch.dict(os.environ, env | litellm_log_env, clear=True):
            run_server.main(["--config", str(config_path), *flags, "--skip_server_startup"], standalone_mode=False)
        assert verbose_db_logger.level == expected
    finally:
        for restored_logger, level in restored:
            restored_logger.setLevel(level)
        configure_logging_facilities(None, environ={})


def test_cli_records_forwarded_allow_ips_after_kms_decryption_so_the_allowlist_warning_matches_the_server(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from starlette.requests import Request

    from litellm.proxy.auth.auth_utils import (
        _check_valid_ip,
        _warn_ip_allowlist_trusts_loopback_forwarders,
        record_forwarded_allow_ips_at_server_start,
    )

    monkeypatch.setenv("USE_AWS_KMS", "True")
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    record_forwarded_allow_ips_at_server_start()
    _warn_ip_allowlist_trusts_loopback_forwarders.cache_clear()

    with patch("uvicorn.run") as uvicorn_run:
        result: Final = CliRunner().invoke(
            run_server,
            ["--host", "127.0.0.1", "--port", "8100"],
            obj=CliDependencies(decrypt_env=lambda: {"FORWARDED_ALLOW_IPS": ""}, license_check=Licensed),
        )
    assert result.exit_code == 0, result.output
    uvicorn_run.assert_called_once()

    request: Final = Request({"type": "http", "client": ("192.0.2.7", 8000), "headers": []})
    try:
        with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
            assert _check_valid_ip(["192.0.2.7"], request, False)[0] is True
        assert [record.message for record in caplog.records if "FORWARDED_ALLOW_IPS" in record.message] == []
    finally:
        monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
        record_forwarded_allow_ips_at_server_start()
