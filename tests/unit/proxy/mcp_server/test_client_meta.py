from types import SimpleNamespace

import pytest

from litellm.proxy.mcp_server.client_meta import (
    MAX_FORWARDED_META_BYTES,
    client_meta_for_upstream,
)


def _server(forward: bool) -> SimpleNamespace:
    return SimpleNamespace(name="srv", forward_client_meta=forward)


CLIENT_META = {
    "openai/session": "v1/abc",
    "openai/userLocation": {"city": "London"},
    "progressToken": 7,
    "traceparent": "00-aaaa-bbbb-01",
    "tracestate": "x=y",
    "baggage": "litellm.team.id=spoof",
    "io.modelcontextprotocol/clientInfo": {"name": "chatgpt", "version": "1"},
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
}


def test_off_by_default():
    assert client_meta_for_upstream(_server(False), SimpleNamespace(meta=CLIENT_META)) is None


def test_forwards_only_custom_keys():
    assert client_meta_for_upstream(_server(True), SimpleNamespace(meta=CLIENT_META)) == {
        "openai/session": "v1/abc",
        "openai/userLocation": {"city": "London"},
    }


@pytest.mark.parametrize("ctx", [None, SimpleNamespace(meta=None), SimpleNamespace(meta={})])
def test_no_request_or_no_meta(ctx):
    assert client_meta_for_upstream(_server(True), ctx) is None


def test_only_reserved_keys_gives_none():
    ctx = SimpleNamespace(meta={"progressToken": 1, "io.modelcontextprotocol/clientInfo": {}})
    assert client_meta_for_upstream(_server(True), ctx) is None


def test_reads_pydantic_style_meta():
    meta = SimpleNamespace(model_extra={"openai/session": "v1/abc", "progressToken": 3})
    assert client_meta_for_upstream(_server(True), SimpleNamespace(meta=meta)) == {"openai/session": "v1/abc"}


def test_oversized_meta_is_dropped_whole():
    big = {"openai/blob": "x" * (MAX_FORWARDED_META_BYTES + 1), "openai/session": "v1/abc"}
    assert client_meta_for_upstream(_server(True), SimpleNamespace(meta=big)) is None


def test_result_is_a_copy():
    meta = {"openai/session": "v1/abc"}
    out = client_meta_for_upstream(_server(True), SimpleNamespace(meta=meta))
    out["openai/session"] = "changed"
    assert meta["openai/session"] == "v1/abc"
