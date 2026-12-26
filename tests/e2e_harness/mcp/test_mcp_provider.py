from __future__ import annotations

import socket
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final

import pytest
from mcp_native_read import ToolRequest
from mcp_provider import (
    Answer,
    Ask,
    Different,
    Equal,
    NotCompared,
    Provider,
    ProviderSetupError,
    ProviderUnavailable,
    compare,
    read_directly,
    refused_directly,
)

RIGHT: Final[Answer] = {"tools": {"read": {"title": "Read"}}, "result": {"content": "right"}}
WRONG: Final[Answer] = {"tools": {"read": {}}, "result": {"content": "wrong"}}
DOWN: Final = ProviderUnavailable("HTTP 503")


def _asks(*outcomes: Answer | Exception) -> Ask:
    remaining: Final = iter(outcomes)

    def ask() -> Answer:
        outcome: Final = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return ask


def test_a_gateway_that_is_wrong_twice_is_different_and_the_detail_says_where_without_the_values() -> None:
    verdict: Final = compare(_asks(RIGHT, RIGHT, RIGHT, RIGHT), _asks(WRONG, WRONG))
    assert verdict == Different("result.content changed, tools.read.title missing")


@pytest.mark.parametrize("failure", [DOWN, ProviderSetupError("HTTP 401"), RuntimeError("broken")])
def test_a_gateway_that_fails_twice_is_different_whatever_the_failure_looks_like(failure: Exception) -> None:
    verdict: Final = compare(_asks(RIGHT, RIGHT, RIGHT, RIGHT), _asks(failure, failure))
    assert verdict == Different(f"the gateway failed: {failure}")


def test_a_gateway_that_recovers_is_equal_and_names_what_it_recovered_from() -> None:
    verdict: Final = compare(_asks(RIGHT, RIGHT, RIGHT, RIGHT), _asks(DOWN, RIGHT))
    assert verdict == Equal(recovered_from="the gateway failed: HTTP 503")


def test_a_provider_that_is_down_is_not_compared_even_when_the_gateway_is_wrong_too() -> None:
    assert compare(_asks(DOWN, DOWN), _asks()) == NotCompared("HTTP 503")
    assert compare(_asks(RIGHT, DOWN, RIGHT, DOWN), _asks(WRONG, WRONG)) == NotCompared("HTTP 503")


def test_a_provider_that_disagrees_with_itself_is_not_compared() -> None:
    verdict: Final = compare(_asks(RIGHT, WRONG, RIGHT, WRONG), _asks(RIGHT, RIGHT))
    assert verdict == NotCompared("its own answers disagree: result.content changed, tools.read.title missing")


def test_an_outage_between_two_wrong_answers_does_not_hide_them() -> None:
    assert isinstance(compare(_asks(RIGHT, RIGHT, DOWN, RIGHT, RIGHT), _asks(WRONG, WRONG)), Different)


def test_a_setup_failure_is_raised_and_not_reported_as_an_outage() -> None:
    with pytest.raises(ProviderSetupError, match="HTTP 401"):
        compare(_asks(ProviderSetupError("HTTP 401")), _asks())


@contextmanager
def _answering(status: int | None) -> Generator[str]:
    """A provider that answers every request with `status`, or hangs up when there is none."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            if status is not None:
                self.send_response(status)
                self.send_header("content-length", "0")
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def silent() -> Iterator[str]:
    with socket.create_server(("127.0.0.1", 0)) as listener:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}/mcp"


def _provider(url: str) -> Provider:
    return Provider("provider", url, ToolRequest("read", {}))


@pytest.mark.parametrize("status", [401, 403, 404])
def test_a_refused_or_missing_provider_is_a_setup_failure(status: int) -> None:
    with _answering(status) as url, pytest.raises(ProviderSetupError, match=f"HTTP {status}"):
        read_directly(_provider(url))


@pytest.mark.parametrize("status", [408, 429, 500, 503, None])
def test_a_failing_or_unreachable_provider_is_an_outage(status: int | None) -> None:
    with _answering(status) as url:
        with pytest.raises(ProviderUnavailable):
            read_directly(_provider(url))
        with pytest.raises(ProviderUnavailable):
            refused_directly(url)


def test_a_provider_that_never_answers_is_an_outage(silent: str) -> None:
    with pytest.raises(ProviderUnavailable, match="TimeoutError"):
        read_directly(_provider(silent), deadline=0.5)


def test_a_provider_that_stops_refusing_callers_without_a_token_is_a_setup_failure() -> None:
    with _answering(200) as url, pytest.raises(ProviderSetupError, match="HTTP 200 where 401 was expected"):
        refused_directly(url)
