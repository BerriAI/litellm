import asyncio
import functools
import gzip
import importlib
import io
import json
import math
import os
import sys
import tracemalloc
from collections.abc import Awaitable, Callable, Mapping
from typing import Final, Literal, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import meteorjson
import pytest
from fastapi import HTTPException
from fastapi import Request as Request_http_parsing
from fastapi.testclient import TestClient
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData, Headers, UploadFile
from starlette.requests import Request
from starlette.types import Message
from starlette.websockets import WebSocket

import litellm
import litellm.proxy.common_utils.http_parsing_utils as http_parsing_utils
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.http_parsing_utils import (
    OPENAI_ENCRYPTED_EDIT_STATE_MAX_LENGTH,
    _safe_get_request_parsed_body,
    coerce_numeric_form_fields,
    convert_upload_files_to_file_data,
    get_form_data,
    get_request_body,
    get_tags_from_request_body,
    is_form_content_type,
    numeric_form_fields,
    populate_request_with_path_params,
    read_json_route_body,
    read_raw_json_body,
    read_request_body,
    read_request_path_params,
    rewrite_request_model,
    safe_get_request_headers,
    safe_get_request_query_params,
    safe_set_request_parsed_body,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


def _starlette_request(
    body: bytes,
    content_type: str,
    path: str = "/v1/messages",
    content_encoding: str = "",
    content_length: str = "",
) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": [
            *(((b"content-type", content_type.encode()),) if content_type else ()),
            (b"content-encoding", content_encoding.encode()),
            (b"content-length", content_length.encode()),
        ],
        "query_string": b"",
    }
    chunks = iter((body,))

    async def receive():
        return {"type": "http.request", "body": next(chunks, b""), "more_body": False}

    return Request(scope, receive)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, path_params",
    [
        ("/claude-code/plugins/skill/archive/digest.zip", {"plugin_name": "skill"}),
        ("/vector_stores/vs-safe/files", {}),
    ],
)
async def test_request_vector_store_values_cannot_forge_debug_log_lines(
    path: str,
    path_params: Mapping[str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    untrusted: Final = "private-value\r\nFORGED LOG LINE"
    request: Final = _starlette_request(b"{}", "application/json", path)
    request.scope["path_params"] = dict(path_params)
    with caplog.at_level("DEBUG", logger=http_parsing_utils.verbose_proxy_logger.name):
        result: Final = populate_request_with_path_params({"vector_store_ids": [untrusted]}, request)
    assert untrusted in result["vector_store_ids"]
    assert "private-value" not in caplog.text
    assert "FORGED LOG LINE" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [b"[]", b'[["model", "test"]]', b"null", b'"s"', b"1", b"true", b"false"],
)
@pytest.mark.parametrize("path", ["/v1/messages", "/vertex_ai/v1/messages", "/lens/datasets"])
async def test_read_request_body_rejects_non_object_json(body: bytes, path: str) -> None:
    request: Final = _starlette_request(body, "application/json", path)

    for _ in range(2):
        with pytest.raises(ProxyException) as exc_info:
            await read_request_body(request)
        assert exc_info.value.code == "400"
        assert exc_info.value.type == "invalid_request_error"
        assert exc_info.value.param == "request_body"
        assert exc_info.value.message == "Invalid JSON payload: expected an object"
        assert _safe_get_request_parsed_body(request) is None
    assert await request.body() == body


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"[1e400]", b"1e400", b"[NaN]"])
async def test_read_request_body_rejects_non_objects_from_json_fallback(body: bytes) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_starlette_request(body, "application/json"))
    assert exc_info.value.code == "400"
    assert exc_info.value.message == "Invalid JSON payload: expected an object"


def _json_body_nested(depth: int, fallback_only_token: bytes = b"") -> bytes:
    inner_depth: Final = depth - 1
    return b'{"model":"m",' + fallback_only_token + b'"x":' + b"[" * inner_depth + b"]" * inner_depth + b"}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "depth, fallback_only_token",
    [
        pytest.param(http_parsing_utils.MAX_JSON_NESTING + 1, b"", id="just-past-the-limit"),
        pytest.param(http_parsing_utils.MAX_JSON_NESTING + 1, b'"n":NaN,', id="past-the-limit-with-nan"),
        pytest.param(3 * http_parsing_utils.MAX_JSON_NESTING, b"", id="far-past-the-limit"),
        pytest.param(2500, b'"n":NaN,', id="where-the-native-bridge-runs-out-of-stack"),
        pytest.param(50_000, b"", id="past-the-stdlib-recursion-limit"),
    ],
)
async def test_json_body_nested_past_the_limit_is_rejected_by_the_fallback_parser_too(
    depth: int, fallback_only_token: bytes
) -> None:
    """A body nested deeper than the limit must never come back parsed, since request handling walks it recursively
    and the native bridge's stack overflow kills the worker on one such request."""
    request: Final = _starlette_request(_json_body_nested(depth, fallback_only_token), "application/json")
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(request)
    assert exc_info.value.code == "400"
    assert exc_info.value.type == "invalid_request_error"
    assert exc_info.value.message == (
        f"Invalid JSON payload: nested deeper than {http_parsing_utils.MAX_JSON_NESTING} levels"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["application/x-protobuf", "application/protobuf"])
@pytest.mark.parametrize("depth", [http_parsing_utils.MAX_JSON_NESTING + 1, 2500, 50_000])
async def test_json_body_nested_past_the_limit_under_a_protobuf_label_is_rejected(
    depth: int, content_type: str
) -> None:
    """Routes that decode the raw body themselves would otherwise get the deep body the binary path reads as empty."""
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_starlette_request(_json_body_nested(depth), content_type))
    assert exc_info.value.code == "400"
    assert exc_info.value.message == (
        f"Invalid JSON payload: nested deeper than {http_parsing_utils.MAX_JSON_NESTING} levels"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("parses_like_route", [True, False])
@pytest.mark.parametrize("content_type", ["application/json", "application/x-protobuf"])
@pytest.mark.parametrize("encoding", ["utf-16", "utf-32"])
@pytest.mark.parametrize("depth", [http_parsing_utils.MAX_JSON_NESTING + 1, 50_000])
async def test_json_body_nested_past_the_limit_in_a_non_utf8_encoding_is_rejected(
    depth: int, encoding: str, content_type: str, parses_like_route: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Routes that decode the raw body themselves read it the way ``json.loads`` does, in any of its encodings."""
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"parse_request_body_like_route": parses_like_route}
    )
    body: Final = _json_body_nested(depth).decode().encode(encoding)
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_starlette_request(body, content_type))
    assert exc_info.value.code == "400"
    assert exc_info.value.message == (
        f"Invalid JSON payload: nested deeper than {http_parsing_utils.MAX_JSON_NESTING} levels"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("over_the_limit", [False, True], ids=["at-the-repair-limit", "one-code-unit-over"])
async def test_deep_protobuf_labelled_body_is_checked_up_to_the_repair_limit_with_route_like_parsing_off(
    over_the_limit: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Above the repair limit the body reads as empty unchecked, as on main, since parsing a large body costs seconds
    before the key check."""
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"parse_request_body_like_route": False})
    limit_mb: Final = 0.25
    monkeypatch.setattr(http_parsing_utils, "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB", limit_mb)
    deep: Final = _json_body_nested(http_parsing_utils.MAX_JSON_NESTING + 1).decode().encode("utf-16")
    padding_units: Final = (int(limit_mb * 1024 * 1024) - len(deep)) // 2 + over_the_limit
    request: Final = _starlette_request(deep + " ".encode("utf-16-le") * padding_units, "application/x-protobuf")
    if over_the_limit:
        assert await read_request_body(request) == {}
        return
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(request)
    assert exc_info.value.message == (
        f"Invalid JSON payload: nested deeper than {http_parsing_utils.MAX_JSON_NESTING} levels"
    )


@pytest.mark.asyncio
async def test_form_data_metadata_holding_a_number_python_cannot_convert_is_rejected() -> None:
    mock_request = MagicMock()
    mock_request.form = AsyncMock(return_value=FormData({"model": "whisper-1", "metadata": "[" + "7" * 5000 + "]"}))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(mock_request)

    assert exc_info.value.code == "400"
    assert exc_info.value.param == "metadata"


@pytest.mark.asyncio
@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="json.loads counts nesting against the Python recursion limit before 3.12 (What's New in Python 3.12)",
)
async def test_json_body_at_the_nesting_limit_still_parses_through_the_fallback() -> None:
    depth: Final = http_parsing_utils.MAX_JSON_NESTING
    request: Final = _starlette_request(_json_body_nested(depth, b'"n":NaN,'), "application/json")
    parsed: Final = await read_request_body(request)
    assert parsed["model"] == "m"
    assert math.isnan(parsed["n"])
    innermost: Final = functools.reduce(lambda level, _: level[0], range(depth - 2), parsed["x"])
    assert innermost == []


def _python_calls_to_decode(text: str) -> int:
    calls: Final[list[object]] = []
    sys.setprofile(lambda _frame, event, _arg: calls.append(event) if event == "call" else None)
    try:
        decoded: Final = http_parsing_utils.decode_json_within_nesting_limit(text)
    finally:
        sys.setprofile(None)
    assert isinstance(decoded, http_parsing_utils.DecodedJson), decoded
    return len(calls)


def test_decoding_shallow_json_does_not_cost_python_calls_per_member() -> None:
    """A large metadata string or spend-logs header is decoded on every request that carries one, so the depth
    check must not walk each member in Python when the text is already within the limit."""
    few_members: Final = json.dumps([{"a": [i]} for i in range(10)])
    many_members: Final = json.dumps([{"a": [i]} for i in range(5_000)])

    assert _python_calls_to_decode(many_members) == _python_calls_to_decode(few_members)


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="json.loads counts nesting against the Python recursion limit before 3.12 (What's New in Python 3.12)",
)
@pytest.mark.parametrize(
    "member",
    [
        pytest.param("NaN", id="non-finite-number"),
        pytest.param(json.dumps("[{" * 2000), id="string-of-opening-brackets"),
        pytest.param(json.dumps('"]}' * 2000), id="string-of-quotes-and-closing-brackets"),
        pytest.param(json.dumps("\\") + "," + json.dumps('\\"[') + ',"\\u005b"', id="strings-of-backslashes"),
        pytest.param(",".join(["[[]]", "{}"] * 2000), id="many-shallow-siblings"),
    ],
)
def test_nesting_limit_counts_only_the_brackets_that_nest(member: str) -> None:
    limit: Final = http_parsing_utils.MAX_JSON_NESTING
    at_limit: Final = '{"a":[' * ((limit - 2) // 2) + member + "]}" * ((limit - 2) // 2)
    past_limit: Final = "[[[" + at_limit + "]]]"

    assert http_parsing_utils.decode_json_within_nesting_limit(at_limit) == http_parsing_utils.DecodedJson(
        json.loads(at_limit)
    )
    assert http_parsing_utils.decode_json_within_nesting_limit(past_limit) == http_parsing_utils.JsonNestedTooDeep()


def _stdlib_parser_out_of_stack(_text: str) -> object:
    raise RecursionError("maximum recursion depth exceeded while decoding a JSON array from a unicode string")


def test_json_within_the_limit_that_the_stdlib_parser_cannot_recurse_through_is_not_reported_as_past_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before Python 3.12 ``json.loads`` runs out of stack at about 994 levels, under the 1024-level limit."""
    limit: Final = http_parsing_utils.MAX_JSON_NESTING
    monkeypatch.setattr(json, "loads", _stdlib_parser_out_of_stack)

    assert http_parsing_utils.decode_json_within_nesting_limit("[" * limit + "]" * limit) == (
        http_parsing_utils.JsonNestedTooDeep(reason="nested too deep for this Python version to decode")
    )
    assert http_parsing_utils.decode_json_within_nesting_limit("[" * (limit + 1) + "]" * (limit + 1)) == (
        http_parsing_utils.JsonNestedTooDeep()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, invalid_unicode",
    [
        (b"[]", False),
        (b"null", False),
        (b'"value"', False),
        (b"[1e400]", False),
        (b'"\\ud800"', True),
        (b'["\\ud800"]', True),
        (b'{"value":"\\ud800"}', True),
    ],
)
@pytest.mark.parametrize("dispatch", ["custom", "provider", "lens"])
async def test_pass_through_body_validation_preserves_bytes(dispatch: str, body: bytes, invalid_unicode: bool) -> None:
    from fastapi.routing import APIRoute

    from litellm.integrations.lens.proxy.buffering import LensRoute
    from litellm.integrations.lens.proxy.pages import lens_request
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import vertex_proxy_route
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import create_pass_through_route

    path: Final = {"custom": "/v1/messages", "provider": "/vertex_ai/predict", "lens": "/lens/datasets"}[dispatch]
    route: Final = {
        "custom": APIRoute(path, create_pass_through_route(path, "https://upstream.test"), methods=["POST"]),
        "provider": APIRoute("/vertex_ai/{endpoint:path}", vertex_proxy_route, methods=["POST"]),
        "lens": LensRoute("/lens/{path:path}", lens_request, methods=["POST"]),
    }[dispatch]
    incoming: Final = _starlette_request(body, "application/json", path)
    _, dispatched_scope = route.matches(incoming.scope)
    request: Final = Request({**incoming.scope, **dispatched_scope}, incoming.receive)

    for _ in range(2):
        if invalid_unicode:
            with pytest.raises(ProxyException) as exc_info:
                await read_request_body(request)
            assert exc_info.value.code == "400"
        else:
            assert await read_request_body(request) == {}
    assert await request.body() == body


@pytest.mark.asyncio
@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("body", [b"null", b" \nnull\t", b"[]", b'"value"'])
async def test_null_body_respects_the_dispatched_body_requirement(optional: bool, body: bytes) -> None:
    from fastapi.routing import APIRoute

    from litellm.proxy.management_endpoints.key_management_endpoints import generate_key_fn
    from litellm.proxy.spend_tracking.spend_management_endpoints import global_spend_end_users

    endpoint: Final = global_spend_end_users if optional else generate_key_fn
    route: Final = APIRoute("/audit", endpoint, methods=["POST"])
    incoming: Final = _starlette_request(body, "application/json", "/audit")
    _, dispatched_scope = route.matches(incoming.scope)
    request: Final = Request({**incoming.scope, **dispatched_scope}, incoming.receive)

    if optional and body.strip() == b"null":
        assert await read_request_body(request) == {}
        assert await request.json() is None
    else:
        with pytest.raises(ProxyException) as exc_info:
            await read_request_body(request)
        assert exc_info.value.code == "400"
    assert await request.body() == body


@pytest.mark.asyncio
async def test_read_request_body_marks_body_received_once_with_its_size(monkeypatch: pytest.MonkeyPatch):
    events: list[tuple[str, dict[str, str | int]]] = []  # mutable-ok: recorder for the injected phase_event double

    def record(name: str, attributes: dict[str, str | int]) -> None:
        events.append((name, dict(attributes)))

    monkeypatch.setattr(http_parsing_utils, "phase_event", record)
    body: Final = meteorjson.dumps(
        {"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "x" * 4096}]}
    )
    request: Final = _starlette_request(body, "application/json")

    assert await read_request_body(request) == meteorjson.loads(body)
    assert await read_request_body(request) == meteorjson.loads(body)

    assert events == [("litellm.request.body_received", {"litellm.request.body_bytes": len(body)})]


@pytest.mark.asyncio
async def test_read_request_body_marks_body_received_for_binary_and_form_bodies(monkeypatch: pytest.MonkeyPatch):
    events: list[tuple[str, dict[str, str | int] | None]] = []  # mutable-ok: recorder for the phase_event double

    def record(name: str, attributes: dict[str, str | int] | None) -> None:
        events.append((name, None if attributes is None else dict(attributes)))

    monkeypatch.setattr(http_parsing_utils, "phase_event", record)
    protobuf: Final = b"\x08\x96\x01" * 50
    form: Final = b"model=whisper-1&language=en"
    form_type: Final = "application/x-www-form-urlencoded"

    await read_request_body(_starlette_request(protobuf, "application/x-protobuf"))
    await read_request_body(_starlette_request(form, form_type, content_length=str(len(form))))
    await read_request_body(_starlette_request(form, form_type))

    assert events == [
        ("litellm.request.body_received", {"litellm.request.body_bytes": len(protobuf)}),
        ("litellm.request.body_received", {"litellm.request.body_bytes": len(form)}),
        ("litellm.request.body_received", None),
    ]


@pytest.mark.asyncio
async def test_read_raw_json_body_returns_the_bytes_the_parsed_body_came_from():
    body = b'{"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}]}'
    request = _starlette_request(body, "application/json")

    assert await read_request_body(request) == meteorjson.loads(body)
    assert await read_raw_json_body(request) == body


@pytest.mark.asyncio
async def test_read_raw_json_body_is_none_until_the_body_has_been_parsed():
    request = _starlette_request(b'{"model": "claude-sonnet-4-5"}', "application/json")

    assert await read_raw_json_body(request) is None
    assert await read_raw_json_body(None) is None


@pytest.mark.asyncio
async def test_a_body_sent_without_a_content_type_is_parsed_as_json() -> None:
    body: Final = b'{"model": "claude-sonnet-5"}'
    request: Final = _starlette_request(body, "")

    assert await read_request_body(request) == {"model": "claude-sonnet-5"}
    assert await read_raw_json_body(request) == body


@pytest.mark.asyncio
async def test_read_raw_json_body_is_none_for_form_bodies():
    request = _starlette_request(b"model=claude-sonnet-4-5", "application/x-www-form-urlencoded")

    assert await read_request_body(request) == {"model": "claude-sonnet-4-5"}
    assert await read_raw_json_body(request) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["application/x-protobuf", "application/protobuf; charset=binary"])
@pytest.mark.parametrize(
    "body",
    [
        b"\n\xa2\x01\n\x1c\n\x0cservice.name\x12\x0c\n\nswarm\xed\xa0\x80\xff",
        pytest.param(b"100000000", id="protobuf-also-json-number"),
    ],
)
async def test_protobuf_body_is_not_parsed_as_json(content_type: str, body: bytes) -> None:
    request: Final = _starlette_request(body, content_type)

    assert await read_request_body(request) == {}
    assert await read_request_body(request) == {}
    assert await read_raw_json_body(request) == body
    assert await request.body() == body


@pytest.mark.asyncio
async def test_gzipped_json_trace_body_survives_auth_pre_read():
    body = gzip.compress(b'{"resourceSpans": []}')
    request = _starlette_request(body, "application/json", "/v1/traces", "gzip")
    assert await read_request_body(request) == {}
    assert await request.body() == body


@pytest.mark.asyncio
async def test_read_raw_json_body_is_none_for_a_request_that_only_mocks_the_parsed_body_path():
    mock_request = MagicMock()

    assert await read_raw_json_body(mock_request) is None


@pytest.mark.asyncio
async def test_request_body_caching():
    """
    Test that the request body is cached after the first read and subsequent
    calls use the cached version instead of parsing again.
    """
    # Create a mock request with a JSON body
    mock_request = MagicMock()
    test_data = {"key": "value"}
    # Use AsyncMock for the body method
    mock_request.body = AsyncMock(return_value=meteorjson.dumps(test_data))
    mock_request.headers = {"content-type": "application/json"}
    mock_request.scope = {}

    # First call should parse the body
    result1 = await read_request_body(mock_request)
    assert result1 == test_data
    assert "parsed_body" in mock_request.scope
    assert mock_request.scope["parsed_body"] == (("key",), {"key": "value"})

    # Verify the body was read once
    mock_request.body.assert_called_once()

    # Reset the mock to track the second call
    mock_request.body.reset_mock()

    # Second call should use the cached body
    result2 = await read_request_body(mock_request)
    assert result2 == {"key": "value"}

    # Verify the body was not read again
    mock_request.body.assert_not_called()


@pytest.mark.asyncio
async def test_form_data_parsing():
    """
    Test that form data is correctly parsed from the request.
    """
    # Create a mock request with form data
    mock_request = MagicMock()
    test_data = {"name": "test_user", "message": "hello world"}

    # Mock the form method to return the test data as an awaitable
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "application/x-www-form-urlencoded"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    # Parse the form data
    result = await read_request_body(mock_request)

    # Verify the form data was correctly parsed
    assert result == test_data
    assert "parsed_body" in mock_request.scope
    assert mock_request.scope["parsed_body"] == (
        ("name", "message"),
        {"name": "test_user", "message": "hello world"},
    )

    # Verify form() was called
    mock_request.form.assert_called_once()

    # The body method should not be called for form data
    assert not hasattr(mock_request, "body") or not mock_request.body.called


@pytest.mark.asyncio
async def test_form_data_with_json_metadata():
    """
    Test that form data with a JSON-encoded metadata field is correctly parsed.

    When form data includes a 'metadata' field, it comes as a JSON string that needs
    to be parsed into a Python dictionary (lines 42-43 of http_parsing_utils.py).
    """
    # Create a mock request with form data containing JSON metadata
    mock_request = MagicMock()

    # Metadata is sent as a JSON string in form data
    metadata_json_string = json.dumps(
        {
            "user_id": "12345",
            "request_type": "audio_transcription",
            "tags": ["urgent", "production"],
            "custom_field": {"nested": "value"},
        }
    )

    test_data = {
        "model": "whisper-1",
        "file": "audio.mp3",
        "metadata": metadata_json_string,  # This is a JSON string, not a dict
    }

    # Mock the form method to return the test data as an awaitable
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    # Parse the form data
    result = await read_request_body(mock_request)

    # Verify the metadata was parsed from JSON string to dict
    assert "metadata" in result
    assert isinstance(result["metadata"], dict)
    assert result["metadata"]["user_id"] == "12345"
    assert result["metadata"]["request_type"] == "audio_transcription"
    assert result["metadata"]["tags"] == ["urgent", "production"]
    assert result["metadata"]["custom_field"] == {"nested": "value"}

    # Verify other fields remain unchanged
    assert result["model"] == "whisper-1"
    assert result["file"] == "audio.mp3"

    # Verify form() was called
    mock_request.form.assert_called_once()


@pytest.mark.asyncio
async def test_form_data_with_invalid_json_metadata() -> None:
    """
    Test that form data with invalid JSON in metadata field raises an exception.

    This tests error handling when the metadata field contains malformed JSON.
    """
    # Create a mock request with form data containing invalid JSON metadata
    mock_request = MagicMock()

    test_data = {
        "model": "whisper-1",
        "file": "audio.mp3",
        "metadata": '{"invalid": json}',  # Invalid JSON - unquoted value
    }

    # Mock the form method to return the test data
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(mock_request)
    assert exc_info.value.code == "400"
    assert exc_info.value.param == "metadata"


def _multipart_request(fields: Mapping[str, str]) -> MagicMock:
    request: Final = MagicMock()
    request.form = AsyncMock(return_value=FormData(fields))
    request.headers = {"content-type": "multipart/form-data"}
    request.scope = {}
    request.state._cached_headers = None
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        ("fallbacks", '["backup"]', ["backup"]),
        ("fallbacks", '[{"primary": ["backup"]}]', [{"primary": ["backup"]}]),
        ("context_window_fallbacks", '[{"primary": ["backup"]}]', [{"primary": ["backup"]}]),
        ("content_policy_fallbacks", '[{"primary": ["backup"]}]', [{"primary": ["backup"]}]),
    ],
)
async def test_form_data_fallback_fields_are_decoded_to_lists(field: str, raw: str, expected: list[object]) -> None:
    result: Final = await read_request_body(_multipart_request({"model": "primary", field: raw}))
    assert result == {"model": "primary", field: expected}, result


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["backup", '"backup"', '{"primary": ["backup"]}', '["backup"', "null", ""])
async def test_form_data_fallbacks_that_are_not_a_json_array_stay_as_sent(raw: str) -> None:
    result: Final = await read_request_body(_multipart_request({"model": "primary", "fallbacks": raw}))
    assert result == {"model": "primary", "fallbacks": raw}, result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        ("num_retries", "1", 1),
        ("num_retries", "0", 0),
        ("max_retries", "2", 2),
        ("cooldown_time", "0", 0.0),
        ("cooldown_time", "1.5", 1.5),
    ],
)
async def test_form_data_numeric_routing_fields_are_decoded_to_numbers(field: str, raw: str, expected: float) -> None:
    result: Final = await read_request_body(_multipart_request({"model": "primary", "prompt": "1", field: raw}))
    assert result == {"model": "primary", "prompt": "1", field: expected}, result
    assert type(result[field]) is type(expected), result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "raw"),
    [
        ("num_retries", "soon"),
        ("num_retries", "1.5"),
        ("num_retries", ""),
        ("num_retries", "-1"),
        ("max_retries", "soon"),
        ("max_retries", "-1"),
        ("cooldown_time", "soon"),
        ("cooldown_time", "-5"),
        ("cooldown_time", "nan"),
        ("cooldown_time", "inf"),
    ],
)
async def test_form_data_numeric_routing_field_that_is_not_a_number_is_a_400_naming_the_field(
    field: str, raw: str
) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_multipart_request({"model": "primary", field: raw}))
    assert exc_info.value.code == "400"
    assert exc_info.value.param == field
    assert field in exc_info.value.message


@pytest.mark.asyncio
async def test_form_data_without_metadata():
    """
    Test that form data without metadata field works correctly.

    Ensures the metadata parsing logic doesn't break when metadata is absent.
    """
    # Create a mock request with form data without metadata
    mock_request = MagicMock()

    test_data = {"model": "whisper-1", "file": "audio.mp3", "language": "en"}

    # Mock the form method to return the test data
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "application/x-www-form-urlencoded"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    # Parse the form data
    result = await read_request_body(mock_request)

    # Verify all fields are preserved as-is
    assert result == test_data
    assert "metadata" not in result
    assert result["model"] == "whisper-1"
    assert result["file"] == "audio.mp3"
    assert result["language"] == "en"


@pytest.mark.asyncio
async def test_form_data_with_empty_metadata():
    """
    Test that form data with empty JSON object in metadata field is parsed correctly.
    """
    # Create a mock request with form data containing empty metadata
    mock_request = MagicMock()

    test_data = {
        "model": "whisper-1",
        "file": "audio.mp3",
        "metadata": "{}",  # Empty JSON object as string
    }

    # Mock the form method to return the test data
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    # Parse the form data
    result = await read_request_body(mock_request)

    # Verify the metadata was parsed to an empty dict
    assert "metadata" in result
    assert isinstance(result["metadata"], dict)
    assert result["metadata"] == {}
    assert result["model"] == "whisper-1"


@pytest.mark.asyncio
async def test_form_data_with_dict_metadata():
    """
    Test that form data with metadata already as a dict is not parsed again.

    This handles edge cases where metadata might already be a dictionary
    (shouldn't happen in normal form data, but defensive coding).
    """
    # Create a mock request with form data where metadata is already a dict
    mock_request = MagicMock()

    metadata_dict = {"user_id": "12345", "tags": ["test"]}

    test_data = {
        "model": "whisper-1",
        "file": "audio.mp3",
        "metadata": metadata_dict,  # Already a dict, not a string
    }

    # Mock the form method to return the test data
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    # Parse the form data
    result = await read_request_body(mock_request)

    # Verify the metadata remains as a dict and is not parsed
    assert "metadata" in result
    assert isinstance(result["metadata"], dict)
    assert result["metadata"] == metadata_dict
    assert result["metadata"]["user_id"] == "12345"
    assert result["model"] == "whisper-1"


@pytest.mark.asyncio
async def test_form_data_with_none_metadata():
    """
    Test that form data with None metadata value is handled gracefully.
    """
    # Create a mock request with form data where metadata is None
    mock_request = MagicMock()

    test_data = {
        "model": "whisper-1",
        "file": "audio.mp3",
        "metadata": None,  # None value
    }

    # Mock the form method to return the test data
    mock_request.form = AsyncMock(return_value=FormData(test_data))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    # Parse the form data
    result = await read_request_body(mock_request)

    # Verify the metadata remains None (not parsed)
    assert "metadata" in result
    assert result["metadata"] is None
    assert result["model"] == "whisper-1"


@pytest.mark.asyncio
async def test_empty_request_body():
    """
    Test handling of empty request bodies.
    """
    # Create a mock request with an empty body
    mock_request = MagicMock()
    mock_request.body = AsyncMock(return_value=b"")  # Empty bytes as an awaitable
    mock_request.headers = {"content-type": "application/json"}
    mock_request.scope = {}

    # Parse the empty body
    result = await read_request_body(mock_request)

    # Verify an empty dict is returned
    assert result == {}
    assert "parsed_body" in mock_request.scope
    assert mock_request.scope["parsed_body"] == ((), {})

    # Verify the body was read
    mock_request.body.assert_called_once()


@pytest.mark.asyncio
async def test_circular_reference_handling():
    """
    Test that cached request body isn't modified when the returned result is modified.
    Demonstrates the mutable dictionary reference issue.
    """
    # Create a mock request with initial data
    mock_request = MagicMock()
    initial_body = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    mock_request.body = AsyncMock(return_value=meteorjson.dumps(initial_body))
    mock_request.headers = {"content-type": "application/json"}
    mock_request.scope = {}

    # First parse
    result = await read_request_body(mock_request)

    # Verify initial parse
    assert result["model"] == "gpt-4"
    assert result["messages"] == [{"role": "user", "content": "Hello"}]

    # Modify the result by adding proxy_server_request
    result["proxy_server_request"] = {
        "url": "http://0.0.0.0:4000/v1/chat/completions",
        "method": "POST",
        "headers": {"content-type": "application/json"},
        "body": result,  # Creates circular reference
    }

    # Second parse using the same request - will use the modified cached value
    result2 = await read_request_body(mock_request)
    assert "proxy_server_request" not in result2  # This will pass, showing the cache pollution


@pytest.mark.asyncio
async def test_json_parsing_error_handling():
    """
    Test that JSON parsing errors are properly handled and raise ProxyException
    with appropriate error messages.
    """
    # Test case 1: Trailing comma error
    mock_request = MagicMock()
    invalid_json_with_trailing_comma = b"""{
        "model": "gpt-4o",
        "tools": [
            {
                "type": "mcp",
                "server_label": "litellm",
                "headers": {
                    "x-litellm-api-key": "Bearer sk-9876",
                }
            }
        ],
        "input": "Run available tools"
    }"""

    mock_request.body = AsyncMock(return_value=invalid_json_with_trailing_comma)
    mock_request.headers = {"content-type": "application/json"}
    mock_request.scope = {}

    # Should raise ProxyException for trailing comma
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(mock_request)

    assert exc_info.value.code == "400"
    assert "Invalid JSON payload" in exc_info.value.message
    assert "trailing comma" in exc_info.value.message

    # Test case 2: Unquoted property name error
    mock_request2 = MagicMock()
    invalid_json_unquoted_property = b"""{
        "model": "gpt-4o",
        "tools": [
            {
                type: "mcp",
                "server_label": "litellm"
            }
        ],
        "input": "Run available tools"
    }"""

    mock_request2.body = AsyncMock(return_value=invalid_json_unquoted_property)
    mock_request2.headers = {"content-type": "application/json"}
    mock_request2.scope = {}

    # Should raise ProxyException for unquoted property
    with pytest.raises(ProxyException) as exc_info2:
        await read_request_body(mock_request2)

    assert exc_info2.value.code == "400"
    assert "Invalid JSON payload" in exc_info2.value.message

    # Test case 3: Valid JSON should work normally
    mock_request3 = MagicMock()
    valid_json = b"""{
        "model": "gpt-4o",
        "tools": [
            {
                "type": "mcp",
                "server_label": "litellm",
                "headers": {
                    "x-litellm-api-key": "Bearer sk-9876"
                }
            }
        ],
        "input": "Run available tools"
    }"""

    mock_request3.body = AsyncMock(return_value=valid_json)
    mock_request3.headers = {"content-type": "application/json"}
    mock_request3.scope = {}

    # Should parse successfully
    result = await read_request_body(mock_request3)
    assert result["model"] == "gpt-4o"
    assert result["input"] == "Run available tools"
    assert len(result["tools"]) == 1
    assert result["tools"][0]["type"] == "mcp"


def _make_json_request(body: bytes) -> MagicMock:
    mock_request = MagicMock()
    mock_request.body = AsyncMock(return_value=body)
    mock_request.headers = {"content-type": "application/json"}
    mock_request.scope = {}
    return mock_request


@pytest.mark.asyncio
async def test_surrogate_repair_skipped_above_size_limit(monkeypatch):
    """
    The surrogate-repair fallback runs two full-body re.sub passes that block the
    event loop on multi-MB malformed bodies. Above MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB
    the repair must be skipped and the existing 400 raised immediately, while bodies
    at or below the limit still get repaired.

    `NaN` is rejected by meteorjson and accepted by the json fallback, so a body containing
    it is only salvaged when the repair path runs.
    """
    import litellm.proxy.common_utils.http_parsing_utils as http_parsing_utils

    # Cap the repair at ~100 bytes so the test stays fast and independent of the default.
    monkeypatch.setattr(http_parsing_utils, "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB", 100 / (1024 * 1024))

    small_body = b'{"model":"gpt-4o","x":NaN}'
    assert len(small_body) <= 100
    repaired = await read_request_body(_make_json_request(small_body))
    assert repaired["model"] == "gpt-4o"

    padding = "a" * 200
    large_body = b'{"model":"gpt-4o","pad":"' + padding.encode() + b'","x":NaN}'
    assert len(large_body) > 100
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_make_json_request(large_body))
    assert exc_info.value.code == "400"
    assert "Invalid JSON payload" in exc_info.value.message

    # Disabling the cap (0) restores repair for the same large body, proving the cap
    # — not the malformed content — is what short-circuits the repair.
    monkeypatch.setattr(http_parsing_utils, "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB", 0)
    repaired_large = await read_request_body(_make_json_request(large_body))
    assert repaired_large["model"] == "gpt-4o"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"say ok \\ud83d", id="lone-high-surrogate"),
        pytest.param(b"say ok \\ude00", id="lone-low-surrogate"),
        pytest.param(b"\\ud83d\\ud83d\\ude00", id="lone-high-before-valid-pair"),
    ],
)
async def test_lone_surrogate_escape_is_rejected_with_400(content: bytes):
    """
    meteorjson rejects a lone surrogate escape, and the json fallback accepts it, so the
    parsed body used to carry a code point no provider request can UTF-8 encode. That
    surfaced as a 500 from the provider handler instead of a 400 for the bad input.
    """
    body = b'{"model":"gpt-4o","messages":[{"role":"user","content":"' + content + b'"}]}'
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_make_json_request(body))
    assert exc_info.value.code == "400"
    assert exc_info.value.type == "invalid_request_error"
    assert "Invalid JSON payload" in exc_info.value.message

    paired = body.replace(content, b"say ok \\ud83d\\ude00")
    parsed = await read_request_body(_make_json_request(paired))
    assert parsed["messages"][0]["content"] == "say ok \U0001f600"


@pytest.mark.asyncio
@pytest.mark.parametrize("media_type", ["application/x-protobuf", "application/protobuf", "application/octet-stream"])
async def test_json_body_under_a_binary_content_type_is_still_parsed(media_type: str):
    request = _starlette_request(b'{"model": "claude-sonnet-5"}', media_type)
    assert await read_request_body(request) == {"model": "claude-sonnet-5"}


_LONG_DIGIT_BODIES: Final = (
    pytest.param(
        b'{"schema":{"maximum":12345678901234567890123,"minimum":-9223372036854775809,'
        b'"enum":[18446744073709551616,-123456789012345678901234567890]}}',
        id="integers-beyond-64-bits",
    ),
    pytest.param(
        b'{"enum":[18446744073709551615,-9223372036854775808,9007199254740993,1234567890123456789]}',
        id="integers-meteorjson-keeps",
    ),
    pytest.param(
        b'{"float":1.2345678901234568e22,"decimal":12345678901234567890123.0,"exponent":12345678901234567890e0,'
        b'"mantissa":0.12345678901234567890123,"negative_zero":-0.0}',
        id="floats-with-long-digit-runs",
    ),
    pytest.param(
        b'{"spaced": 12345678901234567890123, "list":[18446744073709551616 ,\n18446744073709551617,\t'
        b"-9223372036854775809,\r\n -12345678901234567890 ]}",
        id="integers-beyond-64-bits-after-each-separator",
    ),
    pytest.param(
        '{"text":"id 12345678901234567890123 \\ud83d\\ude00 \\"quoted\\" café","12345678901234567890123":1}'.encode(),
        id="digits-inside-strings",
    ),
    pytest.param(
        b'{"n":1,"n":12345678901234567890123,"deep":' + b"[" * 400 + b"12345678901234567890123" + b"]" * 400 + b"}",
        id="duplicate-key-and-deep-nesting",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type", ["application/json", "application/x-protobuf"])
@pytest.mark.parametrize("body", _LONG_DIGIT_BODIES)
async def test_json_numbers_keep_the_digits_and_type_the_client_sent(body: bytes, content_type: str):
    """meteorjson reads an integer beyond 64 bits as a float, so the provider used to get a rounded schema bound."""
    request = _starlette_request(body, content_type)

    parsed = await read_request_body(request)

    assert json.dumps(parsed) == json.dumps(json.loads(body))
    assert json.dumps(await read_request_body(request)) == json.dumps(parsed)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [pytest.param(b'{"n":12345678901234567890123,"text":"\\ud800"}', id="lone-surrogate")],
)
@pytest.mark.parametrize("content_type", ["application/json", "application/x-protobuf"])
async def test_invalid_json_holding_a_large_integer_is_still_rejected(body: bytes, content_type: str):
    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_starlette_request(body, content_type))
    assert exc_info.value.code == "400"


@pytest.mark.asyncio
async def test_escape_heavy_body_with_a_long_digit_run_parses_in_memory_proportional_to_its_size():
    """Looking for large integers by tokenizing every string once cost many times the body in memory (#48289)."""
    payload = {"text": "1234567890123456789" + '"' * 2_000_000, "n": 12345678901234567890123}
    body = json.dumps(payload).encode()
    request = _starlette_request(body, "application/json")

    tracemalloc.start()
    try:
        parsed = await read_request_body(request)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert json.dumps(parsed) == json.dumps(payload)
    assert peak < 16 * len(body)


@pytest.mark.asyncio
async def test_model_rewrite_keeps_large_integers_for_every_later_body_reader():
    """meteorjson cannot serialize an integer beyond 64 bits, so re-encoding the body for an aliased model must not fail."""
    request = _starlette_request(
        b'{"model":"alias","maximum":12345678901234567890123,"text":"caf\xc3\xa9"}', "application/json"
    )
    request_data = await read_request_body(request)

    rewrite_request_model(request_data, request, "target")

    expected = {"model": "target", "maximum": 12345678901234567890123, "text": "café"}
    assert json.dumps(json.loads(await request.body())) == json.dumps(expected)
    assert json.dumps(await request.json()) == json.dumps(expected)
    assert json.dumps(await read_request_body(request)) == json.dumps(expected)


@pytest.mark.asyncio
async def test_get_form_data():
    """
    A repeated `foo[]` key is how the OpenAI SDKs send a list, so every value has to
    survive. `FormData`, not a dict: a dict cannot even hold the duplicate key.
    """
    mock_request = MagicMock()
    mock_request.form = AsyncMock(
        return_value=FormData(
            [
                ("file", "file_object"),
                ("model", "gpt-4o-transcribe"),
                ("include[]", "logprobs"),
                ("language", "en"),
                ("prompt", "Transcribe this audio file"),
                ("response_format", "json"),
                ("stream", "false"),
                ("temperature", "0.2"),
                ("timestamp_granularities[]", "word"),
                ("timestamp_granularities[]", "segment"),
            ]
        )
    )

    result = await get_form_data(mock_request)

    assert result["file"] == "file_object"
    assert result["model"] == "gpt-4o-transcribe"
    assert result["language"] == "en"
    assert result["prompt"] == "Transcribe this audio file"
    assert result["response_format"] == "json"
    assert result["stream"] == "false"
    assert result["temperature"] == "0.2"
    assert result["include"] == ["logprobs"]
    assert result["timestamp_granularities"] == ["word", "segment"]
    assert tuple(result) == (
        "file",
        "model",
        "include",
        "language",
        "prompt",
        "response_format",
        "stream",
        "temperature",
        "timestamp_granularities",
    )


def test_get_tags_from_request_body_with_metadata_tags():
    """
    Test that tags are correctly extracted from request body metadata.
    """
    request_body = {"model": "gpt-4", "metadata": {"tags": ["tag1", "tag2", "tag3"]}}

    result = get_tags_from_request_body(request_body=request_body)

    assert result == ["tag1", "tag2", "tag3"]


def test_get_tags_from_request_body_reads_no_tags_from_a_metadata_string_nested_too_deep():
    deep_metadata = '{"tags":["litellm:probe","ok"],"a":' + '{"a":' * 1099 + "1" + "}" * 1099 + "}"

    assert get_tags_from_request_body(request_body={"model": "gpt-4", "metadata": deep_metadata}) == []


def test_get_tags_from_request_body_with_litellm_metadata_tags():
    """
    Test that tags are correctly extracted from request body when using litellm_metadata.
    """
    request_body = {
        "model": "gpt-4",
        "litellm_metadata": {"tags": ["tag1", "tag2", "tag3"]},
    }

    result = get_tags_from_request_body(request_body=request_body)

    assert result == ["tag1", "tag2", "tag3"]


def test_get_tags_from_request_body_with_root_tags():
    """
    Test that tags are correctly extracted from root level of request body.
    """
    request_body = {"model": "gpt-4", "tags": ["tag1", "tag2"]}

    result = get_tags_from_request_body(request_body=request_body)

    assert result == ["tag1", "tag2"]


def test_get_tags_from_request_body_with_combined_tags():
    """
    Test that tags from both metadata and root level are combined.
    """
    request_body = {
        "model": "gpt-4",
        "metadata": {"tags": ["tag1", "tag2"]},
        "tags": ["tag3", "tag4"],
    }

    result = get_tags_from_request_body(request_body=request_body)

    assert result == ["tag1", "tag2", "tag3", "tag4"]


def test_get_tags_from_request_body_filters_non_strings():
    """
    Test that non-string values in tags list are filtered out.
    """
    request_body = {
        "model": "gpt-4",
        "metadata": {"tags": ["tag1", 123, "tag2", None, "tag3", {"nested": "dict"}]},
    }

    result = get_tags_from_request_body(request_body=request_body)

    assert result == ["tag1", "tag2", "tag3"]


def test_get_tags_from_request_body_no_tags():
    """
    Test that empty list is returned when no tags are present.
    """
    request_body = {"model": "gpt-4", "metadata": {}}

    result = get_tags_from_request_body(request_body=request_body)

    assert result == []


def test_get_tags_from_request_body_with_dict_tags():
    """
    Test that function handles dict tags gracefully without crashing.
    When tags is a dict instead of a list, it should be ignored and return empty list.
    """
    request_body = {
        "model": "aws/anthropic/bedrock-claude-3-5-sonnet-v1",
        "messages": [{"role": "user", "content": "aloha"}],
        "metadata": {
            "tags": {
                "litellm_id": "litellm_ratelimit_test",
                "llm_id": "llmid_ratelimit_test",
            }
        },
    }

    result = get_tags_from_request_body(request_body=request_body)

    assert result == []
    assert isinstance(result, list)


def test_get_tags_from_request_body_with_null_metadata():
    """
    Test that function handles null metadata gracefully without crashing.

    This is a regression test for https://github.com/BerriAI/litellm/issues/17263
    When metadata is explicitly set to null/None, the function should return
    an empty list instead of raising AttributeError.
    """
    request_body = {
        "model": "gpt-4",
        "metadata": None,  # OpenAI API accepts metadata: null
    }

    result = get_tags_from_request_body(request_body=request_body)

    assert result == []
    assert isinstance(result, list)


def test_populate_request_with_path_params_adds_query_params():
    """
    Test that populate_request_with_path_params correctly adds query parameters
    like organization_id to the request data.
    """
    # Create a mock request with query parameters
    mock_request = MagicMock()
    # Mock query_params as a dict-like object that can be converted to dict
    mock_request.query_params = {"organization_id": "org-123", "user_id": "user-456"}
    mock_request.path_params = {}
    # Mock url.path to avoid errors in _add_vector_store_id_from_path
    mock_request.url.path = "/v1/chat/completions"

    # Initial request data without query params
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Call the function
    result = populate_request_with_path_params(request_data, mock_request)

    # Verify query params were added
    assert result["organization_id"] == "org-123"
    assert result["user_id"] == "user-456"
    # Verify original data is preserved
    assert result["model"] == "gpt-4"
    assert result["messages"] == [{"role": "user", "content": "Hello"}]


def test_populate_request_with_path_params_does_not_overwrite_existing_values():
    """
    Test that populate_request_with_path_params does not overwrite existing values
    in request_data when query params contain the same keys.
    """
    # Create a mock request with query parameters
    mock_request = MagicMock()
    # Mock query_params as a dict-like object that can be converted to dict
    mock_request.query_params = {
        "organization_id": "org-query-param",
        "model": "gpt-3.5-turbo",
    }
    mock_request.path_params = {}
    # Mock url.path to avoid errors in _add_vector_store_id_from_path
    mock_request.url.path = "/v1/chat/completions"

    # Initial request data with existing values
    request_data = {
        "model": "gpt-4",  # This should NOT be overwritten
        "organization_id": "org-existing",  # This should NOT be overwritten
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Call the function
    result = populate_request_with_path_params(request_data, mock_request)

    # Verify existing values were NOT overwritten
    assert result["model"] == "gpt-4"  # Should keep original, not "gpt-3.5-turbo"
    assert result["organization_id"] == "org-existing"  # Should keep original, not "org-query-param"
    # Verify other data is preserved
    assert result["messages"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_request_body_with_html_script_tags():
    """
    Test that JSON request bodies containing HTML tags like <script> are
    parsed correctly without being blocked or modified.

    Regression test for GitHub issue #20441:
    https://github.com/BerriAI/litellm/issues/20441

    LLM message content frequently contains HTML/code snippets.
    The HTTP parsing layer must not interfere with such content.
    """
    test_messages = [
        {
            "role": "user",
            "content": "<script>alert('hello')</script>",
        },
        {
            "role": "user",
            "content": "<script> test </script>",
        },
        {
            "role": "user",
            "content": "Can you explain what <script> tags do in HTML?",
        },
        {
            "role": "user",
            "content": "Here is code: <div><script src='app.js'></script></div>",
        },
        {
            "role": "user",
            "content": "<img onerror='alert(1)' src='x'>",
        },
        {
            "role": "user",
            "content": "<iframe src='https://example.com'></iframe>",
        },
    ]

    for msg in test_messages:
        test_payload = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hello! How can I help?"},
                msg,
            ],
        }

        mock_request = MagicMock()
        mock_request.body = AsyncMock(return_value=meteorjson.dumps(test_payload))
        mock_request.headers = {"content-type": "application/json"}
        mock_request.scope = {}

        result = await read_request_body(mock_request)

        assert result["model"] == "gpt-4o"
        assert len(result["messages"]) == 3
        assert result["messages"][2]["content"] == msg["content"], (
            f"Message content with HTML was modified during parsing: "
            f"expected={msg['content']!r}, got={result['messages'][2]['content']!r}"
        )


def test_safe_get_request_headers_caches_on_request_state():
    """
    Test that _safe_get_request_headers caches the result on request.state
    and returns the same object on subsequent calls.
    """
    mock_request = MagicMock()
    mock_request.headers = {
        "content-type": "application/json",
        "authorization": "Bearer sk-123",
    }
    mock_request.state = MagicMock(spec=[])  # empty spec so getattr returns default

    # First call — should create and cache
    result1 = safe_get_request_headers(mock_request)
    assert result1 == {
        "content-type": "application/json",
        "authorization": "Bearer sk-123",
    }
    assert mock_request.state._cached_headers is result1

    # Second call — should return the cached object (same identity)
    result2 = safe_get_request_headers(mock_request)
    assert result2 is result1


def test_safe_get_request_headers_none_request():
    """
    Test that _safe_get_request_headers returns empty dict for None request.
    """
    result = safe_get_request_headers(None)
    assert result == {}


def test_safe_get_request_headers_copy_protects_cache():
    """
    Test that callers using .copy() before mutation do not corrupt the cache.
    """
    mock_request = MagicMock()
    mock_request.headers = {"authorization": "Bearer sk-123", "host": "localhost"}
    mock_request.state = MagicMock(spec=[])

    original = safe_get_request_headers(mock_request)

    # Simulate what mutation call sites do: copy then pop
    mutable = safe_get_request_headers(mock_request).copy()
    mutable.pop("authorization", None)

    # Cache must be unaffected
    assert "authorization" in safe_get_request_headers(mock_request)
    assert safe_get_request_headers(mock_request) is original


def test_safe_get_request_headers_state_unavailable():
    """
    Test that _safe_get_request_headers still returns headers when
    request.state rejects attribute writes (the except path on the cache-write).
    """

    class ReadOnlyState:
        """State object that allows reads but raises on writes."""

        def __setattr__(self, name, value):
            raise AttributeError("read-only state")

        def __getattr__(self, name):
            return None  # _cached_headers not found → triggers fresh read

    mock_request = MagicMock()
    mock_request.headers = {"content-type": "application/json"}
    mock_request.state = ReadOnlyState()

    result = safe_get_request_headers(mock_request)
    assert result == {"content-type": "application/json"}


class TestGetTagsFromRequestBodyStringCoerce:
    """Regression: the auth-time tag helper used `metadata.get("tags", ...)`
    directly, which raised AttributeError when metadata arrived as a JSON
    string (multipart/form-data or extra_body). That turned into a DoS at
    auth time and potentially bypassed tag-based RBAC if the caller caught
    the exception and fell through with empty tags.
    """

    def test_json_string_metadata_is_coerced_to_dict(self):
        from litellm.proxy.common_utils.http_parsing_utils import (
            get_tags_from_request_body,
        )

        metadata_json = json.dumps({"tags": ["a", "b"]})
        # Must not raise
        tags = get_tags_from_request_body({"metadata": metadata_json})
        assert tags == ["a", "b"]

    def test_unparseable_string_metadata_is_ignored(self):
        from litellm.proxy.common_utils.http_parsing_utils import (
            get_tags_from_request_body,
        )

        # Must not raise; must yield no metadata tags but keep root tags
        tags = get_tags_from_request_body({"metadata": "not-json", "tags": ["root-only"]})
        assert tags == ["root-only"]

    def test_dict_metadata_still_works(self):
        from litellm.proxy.common_utils.http_parsing_utils import (
            get_tags_from_request_body,
        )

        tags = get_tags_from_request_body({"metadata": {"tags": ["x"]}})
        assert tags == ["x"]


class TestIsFormContentType:
    @pytest.mark.parametrize(
        "content_type",
        [
            "application/x-www-form-urlencoded",
            "multipart/form-data",
            "multipart/form-data; boundary=----WebKitFormBoundary",
            "Application/X-WWW-Form-Urlencoded",
            "  multipart/form-data  ",
            "application/x-www-form-urlencoded; charset=utf-8",
        ],
    )
    def test_form_types_match(self, content_type):
        assert is_form_content_type(content_type) is True

    @pytest.mark.parametrize(
        "content_type",
        [
            "",
            "application/json",
            "application/json; charset=utf-8",
            "application/form-json",
            "multiform/anything",
            "application/json; xform=1",
            "application/xml-with-form-data-but-not-actually",
            "text/plain",
            "form",
        ],
    )
    def test_non_form_types_rejected(self, content_type):
        assert is_form_content_type(content_type) is False


class TestReadRequestBodyNonCanonicalContentType:
    """A JSON body with a ``"form"``-substring Content-Type must parse as JSON."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content_type",
        [
            "application/form-json",
            "application/json; xform=1",
            "multiform/anything",
        ],
    )
    async def test_json_body_with_formlike_content_type_parses_as_json(self, content_type):
        payload = {"user_config": {"model_list": []}, "model": "x"}

        mock_request = MagicMock()
        mock_request.body = AsyncMock(return_value=meteorjson.dumps(payload))
        mock_request.form = AsyncMock(return_value=FormData({}))
        mock_request.headers = {"content-type": content_type}
        mock_request.scope = {}

        result = await read_request_body(mock_request)
        assert result == payload
        mock_request.form.assert_not_called()

    @pytest.mark.asyncio
    async def test_real_form_post_still_parsed_as_form(self):
        mock_request = MagicMock()
        mock_request.form = AsyncMock(return_value=FormData({"k": "v"}))
        mock_request.body = AsyncMock(return_value=b"")
        mock_request.headers = {"content-type": "application/x-www-form-urlencoded"}
        mock_request.scope = {}

        result = await read_request_body(mock_request)
        assert result == {"k": "v"}
        mock_request.form.assert_awaited_once()


class TestReadRequestBodyFormParseFailure:
    """
    A failed ``request.form()`` parse (e.g. multipart with missing boundary)
    must surface as a 400, not silently return ``{}`` — otherwise the
    auth-time pre-read sees an empty body while a later raw-body re-read
    sees the original payload, defeating every banned-param check.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "raised_exception",
        [
            ValueError("Missing boundary in multipart."),
            AssertionError("malformed chunk"),
            RuntimeError("form parser exploded"),
        ],
    )
    async def test_form_parse_failure_raises_400(self, raised_exception):
        mock_request = MagicMock()
        mock_request.form = AsyncMock(side_effect=raised_exception)
        mock_request.headers = {"content-type": "multipart/form-data"}
        mock_request.scope = {}

        with pytest.raises(ProxyException) as exc_info:
            await read_request_body(mock_request)
        assert str(exc_info.value.code) == "400"

    @pytest.mark.asyncio
    async def test_a_malformed_form_body_fails_with_its_parse_error_on_every_read(self):
        delivered: Final = asyncio.Event()

        async def receive() -> Message:
            if delivered.is_set():
                return {"type": "http.disconnect"}
            delivered.set()
            return {"type": "http.request", "body": b"--xyz\r\nnot a header\r\n\r\n{}\r\n--xyz--\r\n"}

        request: Final = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/systemone",
                "headers": [(b"content-type", b"multipart/form-data; boundary=xyz")],
            },
            receive,
        )

        with pytest.raises(ProxyException) as first_read:
            await read_request_body(request)
        with pytest.raises(ProxyException) as second_read:
            await read_request_body(request)

        assert "invalid character" in first_read.value.message
        assert (second_read.value.code, second_read.value.message) == (first_read.value.code, first_read.value.message)


class TestGetRequestBody:
    @pytest.mark.asyncio
    async def test_json_with_charset_param_parses_as_json(self):
        payload = {"k": "v"}
        mock_request = MagicMock()
        mock_request.method = "POST"
        mock_request.body = AsyncMock(return_value=meteorjson.dumps(payload))
        mock_request.headers = {"content-type": "application/json; charset=utf-8"}
        mock_request.scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}

        result = await get_request_body(mock_request)
        assert result == payload

    @pytest.mark.asyncio
    async def test_form_post_routes_to_form_data(self):
        mock_request = MagicMock()
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "multipart/form-data; boundary=x"}
        mock_request.form = AsyncMock(return_value=FormData({"k": "v"}))
        mock_request.scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}

        result = await get_request_body(mock_request)
        assert result == {"k": "v"}

    @pytest.mark.asyncio
    async def test_substring_match_no_longer_accepted(self):
        mock_request = MagicMock()
        mock_request.method = "POST"
        mock_request.headers = {"content-type": "application/form-json"}
        mock_request.scope = {}

        with pytest.raises(ValueError, match="Unsupported content type"):
            await get_request_body(mock_request)

    @pytest.mark.asyncio
    async def test_non_post_returns_empty(self):
        mock_request = MagicMock()
        mock_request.method = "GET"
        assert await get_request_body(mock_request) == {}


class TestNumericFormFields:
    def test_image_edit_schema_yields_only_n(self):
        from litellm.types.images.main import ImageEditRequestParams

        assert dict(numeric_form_fields(get_type_hints(ImageEditRequestParams))) == {"n": int}

    def test_qualifiers_and_optionality_are_unwrapped(self):
        from typing import Optional

        from typing_extensions import Annotated, NotRequired, ReadOnly, Required, TypedDict

        class Schema(TypedDict, total=False):
            plain: int
            optional: Optional[int]
            piped: int | None
            read_only: ReadOnly[int | None]
            not_required: NotRequired[ReadOnly[int]]
            required: Required[ReadOnly[Annotated[float, "meta"]]]
            read_only_not_required: ReadOnly[NotRequired[int]]
            read_only_required: ReadOnly[Required[float]]

        assert dict(numeric_form_fields(get_type_hints(Schema))) == {
            "plain": int,
            "optional": int,
            "piped": int,
            "read_only": int,
            "not_required": int,
            "required": float,
            "read_only_not_required": int,
            "read_only_required": float,
        }

    def test_qualifiers_are_unwrapped_when_get_type_hints_keeps_extras(self):
        from typing_extensions import Annotated, NotRequired, ReadOnly, Required, TypedDict

        class Schema(TypedDict, total=False):
            annotated: ReadOnly[Annotated[int, "meta"]]
            not_required: NotRequired[ReadOnly[int]]
            required: Required[ReadOnly[Annotated[float, "meta"]]]

        assert dict(numeric_form_fields(get_type_hints(Schema, include_extras=True))) == {
            "annotated": int,
            "not_required": int,
            "required": float,
        }

    def test_non_scalar_and_bool_fields_are_skipped(self):
        from typing import Any, Literal, Optional, Union

        from typing_extensions import TypedDict

        class Schema(TypedDict, total=False):
            flag: bool
            optional_flag: Optional[bool]
            text: str
            choice: Optional[Literal["high", "low"]]
            numbers: list[int]
            mapping: Optional[dict[str, Any]]
            ambiguous: Union[int, str]

        assert dict(numeric_form_fields(get_type_hints(Schema))) == {}


class TestCoerceNumericFormFields:
    numeric_fields = {"n": int, "temperature": float}

    def test_numeric_strings_are_parsed(self):
        assert coerce_numeric_form_fields(
            parsed_body={"n": "2", "temperature": "0.5"},
            numeric_fields=self.numeric_fields,
        ) == {"n": 2, "temperature": 0.5}

    def test_other_fields_keep_their_string_values(self):
        result = coerce_numeric_form_fields(
            parsed_body={"size": "1024x1024", "prompt": "2", "quality": "high"},
            numeric_fields=self.numeric_fields,
        )
        assert result == {"size": "1024x1024", "prompt": "2", "quality": "high"}

    def test_unparseable_value_is_left_for_the_provider_to_reject(self):
        assert coerce_numeric_form_fields(
            parsed_body={"n": "two", "temperature": ""},
            numeric_fields=self.numeric_fields,
        ) == {"n": "two", "temperature": ""}

    def test_already_typed_and_non_string_values_pass_through(self):
        buffer = io.BytesIO(b"png")
        result = coerce_numeric_form_fields(
            parsed_body={"n": 3, "temperature": None, "image": buffer},
            numeric_fields=self.numeric_fields,
        )
        assert result == {"n": 3, "temperature": None, "image": buffer}


@pytest.mark.parametrize(
    "kind,settings,cli,path,body,expected",
    [
        ("completion", {"completion_model": "default"}, "cli", "path", "body", "default"),
        ("completion", {}, "cli", "path", "body", "cli"),
        ("completion", {}, None, "path", "body", "path"),
        ("completion", {}, None, None, "body", "body"),
        (
            "image_generation",
            {"completion_model": "text", "image_generation_model": "image"},
            None,
            None,
            "body",
            "image",
        ),
        ("image_generation", {"image_generation_model": "image"}, "cli", "path", "body", "cli"),
        ("image_generation", {"image_generation_model": "image"}, None, "path", "body", "path"),
        ("image_edit", {"completion_model": "text", "image_generation_model": "image"}, None, None, "body", "text"),
        ("image_edit", {"image_generation_model": "image"}, None, "path", "body", "path"),
        ("image_edit", {"image_generation_model": "image"}, None, None, "body", "image"),
        ("moderation", {"moderation_model": "mod"}, "cli", None, "body", "cli"),
        ("speech", {"completion_model": "text"}, None, None, "body", "body"),
        ("body", {"completion_model": "text"}, "cli", None, "body", "body"),
        ("path", {"completion_model": "text"}, "cli", "path", "body", "path"),
        ("path", {"completion_model": "text"}, "cli", None, "body", "body"),
    ],
)
def test_shared_inference_model_selection_preserves_handler_precedence(
    kind: Literal["completion", "image_generation", "image_edit", "moderation", "speech", "body", "path"],
    settings: Mapping[str, object],
    cli: str | None,
    path: str | None,
    body: str,
    expected: str,
) -> None:
    from litellm.proxy.common_utils.http_parsing_utils import resolve_inference_model

    assert resolve_inference_model(body, settings, cli, path, kind=kind) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,path,skip_parse",
    [
        ("POST", "/v1/traces", True),
        ("POST", "/v1/logs", True),
        ("GET", "/v1/logs", False),
        ("GET", "/v1/traces", False),
        ("POST", "/v1/messages", False),
        ("POST", "/v1/traces/other", False),
    ],
)
@pytest.mark.parametrize("root_path", ["", "/tenant-a"])
async def test_only_trace_ingest_skips_json_body(method: str, path: str, skip_parse: bool, root_path: str) -> None:
    body: Final = b'{"key":"value"}'
    receive: Final = AsyncMock(return_value={"type": "http.request", "body": body, "more_body": False})
    request: Final = Request(
        {
            "type": "http",
            "method": method,
            "path": root_path + path,
            "root_path": root_path,
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )

    parsed: Final = await read_request_body(request)
    if skip_parse:
        assert parsed == {}
        receive.assert_not_awaited()
    else:
        assert parsed == {"key": "value"}
        receive.assert_awaited_once()


@pytest.mark.parametrize("path", ["/v1/traces", "/v1/logs"])
@pytest.mark.asyncio
async def test_auth_never_consumes_an_otlp_upload_body(path: str) -> None:
    from litellm.constants import OTLP_MAX_BODY_BYTES
    from litellm.proxy.auth.user_api_key_auth import _read_request_body_deferring_parse_failure

    chunk: Final = b"x" * (OTLP_MAX_BODY_BYTES // 2 + 1)
    receive: Final = AsyncMock(side_effect=[{"type": "http.request", "body": chunk, "more_body": True}] * 2)
    request: Final = Request(
        {"type": "http", "method": "POST", "path": path, "headers": [(b"content-type", b"application/json")]},
        receive,
    )
    parsed, parse_error = await _read_request_body_deferring_parse_failure(request)
    assert parsed == {}
    assert parse_error is None
    receive.assert_not_awaited()


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    publish(litellm.model_cost)


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


def _request(receive: Callable[[], Awaitable[Message]]) -> Request_http_parsing:
    return Request_http_parsing(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-type", b"application/json")],
        },
        receive,
    )


def _request_with_body(body: bytes) -> Request_http_parsing:
    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    return _request(receive)


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_read_request_body_valid_json():
    result = await read_request_body(_request_with_body(b'{"key": "value"}'))
    assert result == {"key": "value"}


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_read_request_body_empty_body():
    result = await read_request_body(_request_with_body(b""))
    assert result == {}


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_read_request_body_invalid_json():
    with pytest.raises(ProxyException):
        await read_request_body(_request_with_body(b'{"key": value}'))


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_read_request_body_large_payload():
    large_payload = '{"key":' + '"a"' * 10**6 + "}"
    with pytest.raises(ProxyException):
        await read_request_body(_request_with_body(large_payload.encode()))


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_read_request_body_unexpected_error():
    async def receive() -> Message:
        raise ValueError("Unexpected error")

    result = await read_request_body(_request(receive))
    assert result == {}


async def _never_receive() -> Message:
    raise AssertionError("the OTLP route check never reads the body")


async def _never_send(message: Message) -> None:
    raise AssertionError("the OTLP route check never sends")


@pytest.mark.parametrize(
    ("scope", "expected"),
    [
        ({"type": "http", "method": "POST", "path": "/v1/traces"}, True),
        ({"type": "http", "method": "POST", "path": "/v1/logs"}, True),
        ({"type": "http", "method": "GET", "path": "/v1/traces"}, False),
        ({"type": "http", "method": "POST", "path": "/v1/responses"}, False),
        ({"type": "http", "path": "/v1/traces"}, False),
        ({"type": "websocket", "path": "/v1/traces"}, False),
        ({"type": "websocket", "path": "/v1/responses"}, False),
    ],
)
def test_is_otlp_trace_request_matches_only_http_posts_to_the_otlp_routes(
    scope: dict[str, object], expected: bool
) -> None:
    full_scope: Final[dict[str, object]] = {**scope, "headers": [], "query_string": b""}
    connection: Final = (
        WebSocket(full_scope, _never_receive, _never_send)
        if scope["type"] == "websocket"
        else Request(full_scope, _never_receive)
    )

    assert http_parsing_utils.is_otlp_trace_request(connection) is expected


@pytest.mark.asyncio
async def test_form_data_metadata_with_lone_surrogate_escape_is_rejected_like_a_json_body():
    """``json.loads`` accepts ``"\\ud800"`` and yields a lone surrogate that no
    provider or database can utf-8 encode. The JSON body path already answers
    400, so the multipart ``metadata`` field must too, instead of letting the
    value through to the spend log writers."""
    mock_request = MagicMock()
    mock_request.form = AsyncMock(
        return_value=FormData({"model": "whisper-1", "metadata": '{"tags": ["poison-\\ud800-tag"]}'})
    )
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(mock_request)

    assert exc_info.value.code == "400"
    assert "metadata" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("depth", [http_parsing_utils.MAX_JSON_NESTING + 1, 2500, 50_000])
async def test_form_data_metadata_nested_past_the_limit_is_rejected(depth: int) -> None:
    mock_request = MagicMock()
    mock_request.form = AsyncMock(return_value=FormData({"model": "whisper-1", "metadata": "[" * depth + "]" * depth}))
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(mock_request)

    assert exc_info.value.code == "400"
    assert exc_info.value.message == (
        f"Invalid form payload: metadata nested deeper than {http_parsing_utils.MAX_JSON_NESTING} levels"
    )


@pytest.mark.asyncio
async def test_form_data_metadata_keeps_non_ascii_and_valid_surrogate_pairs():
    mock_request = MagicMock()
    mock_request.form = AsyncMock(
        return_value=FormData({"model": "whisper-1", "metadata": '{"tags": ["caf\\u00e9", "\\ud83d\\ude00"]}'})
    )
    mock_request.headers = {"content-type": "multipart/form-data"}
    mock_request.scope = {}
    mock_request.state._cached_headers = None

    result = await read_request_body(mock_request)

    assert result["metadata"]["tags"] == ["café", "😀"]


def _request_whose_client_disconnects_mid_upload(content_type: str) -> Request:
    scope: Final = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [(b"content-type", content_type.encode()), (b"content-length", b"96")],
        "query_string": b"",
    }

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    return Request(scope, receive)


@pytest.mark.parametrize(
    "content_type",
    ("application/json", "multipart/form-data; boundary=synthetic-boundary", "application/x-protobuf"),
)
async def test_read_request_body_aborts_with_499_when_the_client_disconnects_mid_upload(content_type: str) -> None:
    request: Final = _request_whose_client_disconnects_mid_upload(content_type)
    with pytest.raises(HTTPException) as raised:
        await read_request_body(request)
    assert (raised.value.status_code, raised.value.detail) == (499, "Client disconnected the request")
    assert _safe_get_request_parsed_body(request) is None, "a half-received body must never be cached as {}"


async def test_read_request_body_closes_the_otel_server_span_when_the_client_disconnects_mid_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server

    span: Final = MagicMock()
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", MagicMock(), raising=False)
    request: Final = _request_whose_client_disconnects_mid_upload("application/json")
    request.state.parent_otel_span = span
    with pytest.raises(HTTPException):
        await read_request_body(request)
    assert (span.end.called, request.state.parent_otel_span) == (True, None), "the auth-time span must not dangle"


def _upload(filename: str, content: bytes, content_type: str) -> UploadFile:
    return UploadFile(file=io.BytesIO(content), filename=filename, headers=Headers({"content-type": content_type}))


@pytest.mark.asyncio
async def test_convert_upload_files_to_file_data_reads_every_upload_into_file_tuples():
    form_data: Final = {
        "files": [_upload("a.txt", b"alpha", "text/plain"), _upload("b.json", b"{}", "application/json")],
        "file": _upload("skill.zip", b"PK", "application/zip"),
        "tags": ["red", "blue"],
        "display_title": "My skill",
    }

    assert await convert_upload_files_to_file_data(form_data) == {
        "files": [("a.txt", b"alpha", "text/plain"), ("b.json", b"{}", "application/json")],
        "file": [("skill.zip", b"PK", "application/zip")],
        "tags": ["red", "blue"],
        "display_title": "My skill",
    }


@pytest.mark.parametrize(
    "scope_path_params, expected",
    [
        ({"model": "deployment/name"}, {"model": "deployment/name"}),
        ({}, {}),
        (None, None),
    ],
)
def test_read_request_path_params_returns_mappings_and_drops_non_mapping_metadata(
    scope_path_params: Mapping[str, object] | None, expected: Mapping[str, object] | None
) -> None:
    request: Final = Request({"type": "http", "path_params": scope_path_params})
    assert read_request_path_params(request) == expected


def test_read_request_path_params_without_request_is_none() -> None:
    assert read_request_path_params(None) is None


@pytest.mark.asyncio
async def test_a_json_route_body_read_that_fails_under_a_json_label_keeps_its_own_error() -> None:
    request: Final = _starlette_request(b'{"model": "m"}', "application/json")
    async for _ in request.stream():
        pass

    with pytest.raises(RuntimeError, match="Stream consumed"):
        await read_json_route_body(request)


@pytest.mark.asyncio
async def test_a_form_labelled_json_route_body_auth_did_not_read_is_returned_as_sent() -> None:
    body: Final = b'{"model": "m"}'

    assert await read_json_route_body(_starlette_request(body, "application/x-www-form-urlencoded")) == body


_CHECKED_FIELDS: Final = {"model": "model-a", "api_base": "http://other-host"}
_CHECKED_JSON: Final = json.dumps(_CHECKED_FIELDS)
_CHECKED_BOUNDARY: Final = "checked-boundary"
_REFUSED: Final = "400"
_STARLETTE_FORM_TYPES: Final = (b"multipart/form-data", b"application/x-www-form-urlencoded")


def _multipart_body(boundary: str) -> bytes:
    fields: Final = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in _CHECKED_FIELDS.items()
    )
    return f"{fields}--{boundary}--\r\n".encode()


_FORM_BODY: Final = _multipart_body(_CHECKED_BOUNDARY)
_JSON_WITH_NAN: Final = b'{"model": "model-a", "api_base": "http://other-host", "score": NaN}'
_JSON_WITH_ENCODED_SURROGATE: Final = b'{"model": "model-a", "api_base": "http://other-host", "note": "x\xed\xa0\x80y"}'
_JSON_WITH_ESCAPED_SURROGATE: Final = b'{"model": "model-a", "api_base": "http://other-host", "note": "x\\ud800y"}'
_JSON_WITH_ENCODED_SURROGATE_PAIR: Final = (
    b'{"model": "model-a", "api_base": "http://other-host", "note": "\xed\xa0\xbd\xed\xb8\x80"}'
)
_JSON_WITH_COLLIDING_KEYS: Final = b'{"model": "model-a", "mo\xed\xa0\x80del": "model-b"}'
_MISLABELLED_BINARY: Final = b"\x00\x01\x00\x00\x00\x0a\x00\x80\x00\x03\xff\xfe\x80\x81"
_OVER_THE_REPAIR_LIMIT_MB: Final = 100 / (1024 * 1024)
_PADDING: Final = b"x" * 100
_PADDED_NAN_JSON: Final = _JSON_WITH_NAN.replace(b"NaN", b'NaN, "pad": "' + _PADDING + b'"')
_PADDED_JSON: Final = _CHECKED_JSON.replace("}", f', "pad": "{_PADDING.decode()}"' + "}")
_UNDECLARED_ENCODINGS: Final = {
    "utf-8-bom": b"\xef\xbb\xbf" + _CHECKED_JSON.encode(),
    "utf-16-le-without-bom": _CHECKED_JSON.encode("utf-16-le"),
    "utf-32-le-without-bom": _CHECKED_JSON.encode("utf-32-le"),
}


def _undeclared_encoding_rows(label: str, label_id: str) -> tuple[object, ...]:
    return tuple(
        pytest.param(label, body, _CHECKED_FIELDS, None, id=f"{name}-under-{label_id}")
        for name, body in _UNDECLARED_ENCODINGS.items()
    )


def _request_with(body: bytes, content_type: str | None, path: str = "/v1/rerank") -> Request:
    headers: Final = [] if content_type is None else [(b"content-type", content_type.encode())]
    chunks: Final = iter((body,))

    async def receive() -> Message:
        return {"type": "http.request", "body": next(chunks, b""), "more_body": False}

    scope: Final = {
        "type": "http",
        "method": "POST",
        "path": path,
        "headers": headers,
        "query_string": b"",
    }
    return Request(scope, receive)


_ONE_MEBIBYTE_AND_MORE: Final = "edit-state-" * 100_000
_PASS_THROUGH_IMAGE_EDIT_PATH: Final = "/openai/v1/images/edits"


def _multipart_edit_body(fields: Mapping[str, str | list[str]]) -> tuple[bytes, str]:
    encoded: Final = httpx.Request(
        "POST",
        "http://proxy.test/openai/v1/images/edits",
        data=dict(fields),
        files={"image": ("fox.png", b"\x89PNG\r\n\x1a\nfox", "image/png")},
    )
    return encoded.read(), encoded.headers["content-type"]


@pytest.mark.asyncio
async def test_form_body_keeps_an_openai_image_edit_state_over_one_mebibyte() -> None:
    body, content_type = _multipart_edit_body(
        {"model": "gpt-image-2.6-sunburst", "encrypted_edit_state": _ONE_MEBIBYTE_AND_MORE}
    )

    result: Final = await read_request_body(_request_with(body, content_type, _PASS_THROUGH_IMAGE_EDIT_PATH))

    assert result["encrypted_edit_state"] == _ONE_MEBIBYTE_AND_MORE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"prompt": _ONE_MEBIBYTE_AND_MORE}, id="other-field-over-one-mebibyte"),
        pytest.param(
            {"encrypted_edit_state": "s" * (OPENAI_ENCRYPTED_EDIT_STATE_MAX_LENGTH + 1)}, id="edit-state-past-maximum"
        ),
        pytest.param(
            {"encrypted_edit_state": ["s" * (OPENAI_ENCRYPTED_EDIT_STATE_MAX_LENGTH // 2 + 1)] * 2},
            id="repeated-edit-state-past-maximum-together",
        ),
    ],
)
async def test_form_body_refuses_a_text_field_past_its_limit(fields: Mapping[str, str | list[str]]) -> None:
    body, content_type = _multipart_edit_body({"model": "gpt-image-2.6-sunburst", **fields})

    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_request_with(body, content_type, _PASS_THROUGH_IMAGE_EDIT_PATH))

    assert exc_info.value.code == "400"


@pytest.mark.asyncio
async def test_form_body_keeps_the_one_mebibyte_limit_on_an_edit_state_sent_to_another_route() -> None:
    body, content_type = _multipart_edit_body(
        {"model": "gpt-4o-transcribe", "encrypted_edit_state": _ONE_MEBIBYTE_AND_MORE}
    )

    with pytest.raises(ProxyException) as exc_info:
        await read_request_body(_request_with(body, content_type, "/openai/v1/audio/transcriptions"))

    assert exc_info.value.code == "400"


async def _form_values(body: bytes, content_type: str | None) -> object:
    try:
        return dict(await _request_with(body, content_type).form())
    except Exception:
        return None


def _json_values(reader: Callable[[bytes], object], body: bytes) -> object:
    try:
        return reader(body)
    except (ValueError, RecursionError):
        return None


async def _handler_values(body: bytes, content_type: str | None) -> Mapping[str, object]:
    raw_bytes_survive_sign_in: Final = parse_options_header(content_type)[0] not in _STARLETTE_FORM_TYPES
    raw_readers: Final = {"meteorjson.loads": meteorjson.loads, "json.loads": json.loads}
    readings: Final = {
        "request.form": await _form_values(body, content_type),
        **{name: _json_values(reader, body) for name, reader in raw_readers.items() if raw_bytes_survive_sign_in},
    }
    return {name: value for name, value in readings.items() if isinstance(value, dict) and value}


async def _signed_in(request: Request) -> Mapping[str, object] | str:
    try:
        return await read_request_body(request)
    except ProxyException as refused:
        return str(refused.code)


def _stable(parsed: object) -> str:
    return json.dumps(parsed, sort_keys=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type, body, expected, repair_limit_mb",
    [
        pytest.param(
            "Multipart/Form-data; boundary=x",
            _CHECKED_JSON.encode(),
            _CHECKED_FIELDS,
            None,
            id="mixed-case-form-label-with-parameter",
        ),
        pytest.param(
            "application/json",
            _CHECKED_JSON.encode("utf-16"),
            _CHECKED_FIELDS,
            None,
            id="utf-16-with-bom",
        ),
        pytest.param(
            "application/json",
            _CHECKED_JSON.encode("utf-16-le"),
            _REFUSED,
            None,
            id="utf-16-le-without-bom",
        ),
        pytest.param(
            "application/json",
            _CHECKED_JSON.encode("utf-32"),
            _CHECKED_FIELDS,
            None,
            id="utf-32-with-bom",
        ),
        pytest.param(
            "application/json",
            b"\xef\xbb\xbf" + _CHECKED_JSON.encode(),
            _REFUSED,
            None,
            id="utf-8-with-bom",
        ),
        pytest.param(
            "application/json",
            _JSON_WITH_ENCODED_SURROGATE,
            _REFUSED,
            None,
            id="utf-8-with-encoded-lone-surrogate",
        ),
        pytest.param(
            "application/x-protobuf",
            _JSON_WITH_ENCODED_SURROGATE,
            _REFUSED,
            None,
            id="encoded-lone-surrogate-under-x-protobuf",
        ),
        pytest.param(
            "application/x-protobuf",
            _JSON_WITH_ESCAPED_SURROGATE,
            _REFUSED,
            None,
            id="escaped-lone-surrogate-under-x-protobuf",
        ),
        pytest.param(
            "application/json",
            _JSON_WITH_ENCODED_SURROGATE_PAIR,
            _REFUSED,
            None,
            id="encoded-surrogate-pair-under-json",
        ),
        pytest.param(
            "application/json",
            _JSON_WITH_ESCAPED_SURROGATE.decode().encode("utf-16"),
            _REFUSED,
            None,
            id="utf-16-escaped-lone-surrogate-under-json",
        ),
        pytest.param(
            "application/json",
            _JSON_WITH_COLLIDING_KEYS,
            _REFUSED,
            None,
            id="key-colliding-after-surrogate-removal",
        ),
        *_undeclared_encoding_rows("application/x-protobuf", "x-protobuf"),
        *_undeclared_encoding_rows("Multipart/Form-Data; boundary=x", "unparsed-form-label"),
        pytest.param("application/json", _MISLABELLED_BINARY, {}, None, id="mislabelled-binary-under-json"),
        pytest.param(
            "Application/X-WWW-Form-Urlencoded; charset=UTF-8",
            _CHECKED_JSON.encode(),
            _CHECKED_FIELDS,
            None,
            id="mixed-case-urlencoded-label-with-parameter",
        ),
        pytest.param(
            "Multipart/Form-data; boundary=x",
            _multipart_body("x"),
            {},
            None,
            id="mixed-case-form-label-with-parameter-real-multipart",
        ),
        pytest.param(
            "application/x-protobuf",
            _JSON_WITH_NAN,
            {**_CHECKED_FIELDS, "score": float("nan")},
            None,
            id="nan-json-under-x-protobuf",
        ),
        pytest.param(
            "application/protobuf",
            _CHECKED_JSON.encode("utf-16"),
            _CHECKED_FIELDS,
            None,
            id="utf-16-json-under-protobuf",
        ),
        pytest.param(
            f"multipart/form-data; boundary={_CHECKED_BOUNDARY}",
            _FORM_BODY,
            _CHECKED_FIELDS,
            None,
            id="lowercase-form-label-real-multipart",
        ),
        pytest.param(
            "application/x-www-form-urlencoded",
            b"model=model-a&api_base=http%3A%2F%2Fother-host",
            _CHECKED_FIELDS,
            None,
            id="urlencoded-form",
        ),
        pytest.param(
            "Multipart/Form-Data",
            _FORM_BODY,
            _REFUSED,
            None,
            id="mixed-case-form-label-without-parameter",
        ),
        pytest.param(
            "application/json",
            _CHECKED_JSON.encode(),
            _CHECKED_FIELDS,
            None,
            id="utf-8-json",
        ),
        pytest.param(
            "text/plain",
            _CHECKED_JSON.encode(),
            _CHECKED_FIELDS,
            None,
            id="utf-8-json-as-text",
        ),
        pytest.param(
            None,
            _CHECKED_JSON.encode(),
            _CHECKED_FIELDS,
            None,
            id="utf-8-json-without-content-type",
        ),
        pytest.param(
            "application/x-protobuf",
            b"\x0a\x05hello\x10\x96\x01",
            {},
            None,
            id="real-protobuf-bytes",
        ),
        pytest.param(
            "application/x-protobuf",
            _CHECKED_JSON.encode(),
            _CHECKED_FIELDS,
            None,
            id="strict-json-under-x-protobuf",
        ),
        pytest.param(
            "application/json",
            _PADDED_NAN_JSON,
            _REFUSED,
            _OVER_THE_REPAIR_LIMIT_MB,
            id="rejected-body-over-the-repair-limit",
        ),
        pytest.param(
            "application/x-protobuf",
            _PADDED_NAN_JSON,
            _REFUSED,
            _OVER_THE_REPAIR_LIMIT_MB,
            id="nan-json-over-the-limit-under-x-protobuf",
        ),
        pytest.param(
            "application/x-protobuf",
            b" " * 80 + _PADDED_NAN_JSON,
            _REFUSED,
            _OVER_THE_REPAIR_LIMIT_MB,
            id="leading-whitespace-nan-json-over-the-limit-under-x-protobuf",
        ),
        pytest.param(
            "application/x-protobuf",
            b"\xef\xbb\xbf" + b" " * 80 + _PADDED_JSON.encode(),
            _REFUSED,
            _OVER_THE_REPAIR_LIMIT_MB,
            id="leading-whitespace-utf-8-bom-over-the-limit-under-x-protobuf",
        ),
        pytest.param(
            "Multipart/Form-Data; boundary=x",
            _PADDED_JSON.encode("utf-16"),
            _REFUSED,
            _OVER_THE_REPAIR_LIMIT_MB,
            id="utf-16-json-over-the-limit-under-unparsed-form-label",
        ),
        pytest.param(
            "Multipart/Form-Data; boundary=x",
            (" " * 40 + _PADDED_JSON).encode("utf-16"),
            _REFUSED,
            _OVER_THE_REPAIR_LIMIT_MB,
            id="leading-whitespace-utf-16-over-the-limit-under-unparsed-form-label",
        ),
        pytest.param(
            "application/x-protobuf",
            b"\x0a\x08\x08\x96\x01\x12\x03abc" + _PADDING,
            {},
            _OVER_THE_REPAIR_LIMIT_MB,
            id="binary-protobuf-over-the-limit",
        ),
        pytest.param(
            "application/x-protobuf",
            _PADDED_JSON.encode(),
            {**_CHECKED_FIELDS, "pad": _PADDING.decode()},
            _OVER_THE_REPAIR_LIMIT_MB,
            id="strict-json-over-the-limit-under-x-protobuf",
        ),
        pytest.param("application/json", b"\x80\x81\x82{", {}, None, id="undecodable-bytes"),
    ],
)
async def test_sign_in_reads_a_body_with_the_fields_its_handler_reads(
    content_type: str | None,
    body: bytes,
    expected: Mapping[str, object] | str,
    repair_limit_mb: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if repair_limit_mb is not None:
        monkeypatch.setattr(http_parsing_utils, "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB", repair_limit_mb)

    signed_in: Final = await _signed_in(_request_with(body, content_type))

    assert _stable(signed_in) == _stable(expected), f"{content_type!r} {body!r}"
    if signed_in == _REFUSED:
        return
    for reader_name, handler_value in (await _handler_values(body, content_type)).items():
        assert _stable(handler_value) == _stable(signed_in), f"{reader_name} reads a body that differs from sign-in's"


async def test_get_request_body_keeps_the_empty_form_for_a_mixed_case_form_label() -> None:
    request: Final = _request_with(_CHECKED_JSON.encode(), "Multipart/Form-Data; boundary=x")
    assert await get_request_body(request) == {}


@pytest.mark.parametrize(
    "content_type, body, expected",
    [
        pytest.param(
            "Multipart/Form-Data; boundary=x", _CHECKED_JSON.encode(), _CHECKED_JSON.encode(), id="unparsed-form-label"
        ),
        pytest.param(f"multipart/form-data; boundary={_CHECKED_BOUNDARY}", _FORM_BODY, None, id="parsed-form-label"),
    ],
)
async def test_read_raw_json_body_returns_the_body_unless_starlette_parses_the_form(
    content_type: str, body: bytes, expected: bytes | None
) -> None:
    request: Final = _request_with(body, content_type)
    await read_request_body(request)
    assert await read_raw_json_body(request) == expected


@pytest.mark.parametrize(
    "content_type, body, repair_limit_mb, expected_read, expected_cached, expected_raw",
    [
        pytest.param(
            "Multipart/Form-data; boundary=x", _CHECKED_JSON.encode(), None, {}, True, None, id="mixed-case-form-label"
        ),
        pytest.param("application/json", _CHECKED_JSON.encode("utf-16"), None, {}, False, None, id="utf-16-json"),
        pytest.param(
            "application/json",
            _JSON_WITH_ESCAPED_SURROGATE.decode().encode("utf-16"),
            None,
            {},
            False,
            None,
            id="utf-16-escaped-lone-surrogate-under-json",
        ),
        pytest.param(
            "application/x-protobuf", _JSON_WITH_NAN, None, {}, True, _JSON_WITH_NAN, id="nan-json-under-x-protobuf"
        ),
        pytest.param(
            "application/x-protobuf",
            _PADDED_NAN_JSON,
            _OVER_THE_REPAIR_LIMIT_MB,
            {},
            True,
            _PADDED_NAN_JSON,
            id="nan-json-over-the-limit-under-x-protobuf",
        ),
    ],
)
async def test_parse_request_body_like_route_false_keeps_the_previous_sign_in_read(
    content_type: str,
    body: bytes,
    repair_limit_mb: float | None,
    expected_read: dict[str, object],
    expected_cached: bool,
    expected_raw: bytes | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"parse_request_body_like_route": False})
    if repair_limit_mb is not None:
        monkeypatch.setattr(http_parsing_utils, "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB", repair_limit_mb)
    request: Final = _request_with(body, content_type)

    assert await read_request_body(request) == expected_read
    assert (_safe_get_request_parsed_body(request) is not None) == expected_cached
    assert await read_raw_json_body(request) == expected_raw


_CHUNK: Final = 4096
_OVER_THE_DEFAULT_LIMIT: Final = 1024 * 1024 + 1


def _over_the_default_limit(text: str, encoding: str = "utf-8") -> bytes:
    """A meteorjson-rejected JSON object larger than the default repair limit."""
    padded: Final = f'{text}"pad": "{"x" * _OVER_THE_DEFAULT_LIMIT}", "score": NaN}}'
    return padded.encode(encoding)


_BINARY_TAIL: Final = b"\xff\xfe\x80\x81\x00\x01" * (_OVER_THE_DEFAULT_LIMIT // 6 + 1)
_BOUNDARY_PADDING: Final = " " * (_CHUNK - 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, expected",
    [
        pytest.param(b"\x0a\x7b" + _BINARY_TAIL, {}, id="protobuf-length-123-prefix"),
        pytest.param(
            b"\x0a\x7b\x08\x96\x01" + b"x" * _OVER_THE_DEFAULT_LIMIT,
            {},
            id="protobuf-prefix-then-varint",
        ),
        pytest.param(b"{\x08" + _BINARY_TAIL, {}, id="brace-then-control-byte"),
        pytest.param(
            b"{'a': 1, 'pad': '" + b"x" * _OVER_THE_DEFAULT_LIMIT + b"'}",
            {},
            id="brace-then-single-quote",
        ),
        pytest.param(b"{ \n\t\x08" + _BINARY_TAIL, {}, id="brace-whitespace-then-control-byte"),
        pytest.param(b"{" + _BINARY_TAIL, {}, id="brace-then-binary"),
        pytest.param(_over_the_default_limit('{"a": NaN, '), _REFUSED, id="nan-utf-8"),
        pytest.param(
            _over_the_default_limit('{"a": 1, '),
            _REFUSED,
            id="object-key-directly-after-brace",
        ),
        pytest.param(
            _over_the_default_limit('{\n  \t\r "a": 1, '),
            _REFUSED,
            id="whitespace-between-brace-and-key",
        ),
        pytest.param(
            _over_the_default_limit(' \n\t\r{"a": 1, '),
            _REFUSED,
            id="whitespace-before-brace",
        ),
        pytest.param(
            b"{ \n " + b"x" * _OVER_THE_DEFAULT_LIMIT + b"}",
            {},
            id="brace-whitespace-then-non-key-text",
        ),
        pytest.param(
            b"{ }" + b"x" * _OVER_THE_DEFAULT_LIMIT,
            _REFUSED,
            id="brace-whitespace-close-brace",
        ),
        pytest.param(
            b"{}" + b"x" * _OVER_THE_DEFAULT_LIMIT,
            _REFUSED,
            id="empty-object-then-trailing-bytes",
        ),
        pytest.param(
            b"\xef\xbb\xbf" + _over_the_default_limit('{"a": 1, '),
            _REFUSED,
            id="utf-8-bom",
        ),
        pytest.param(
            _over_the_default_limit('{"a": 1, ', "utf-16-le"),
            _REFUSED,
            id="utf-16-le-without-bom",
        ),
        pytest.param(
            _over_the_default_limit('{"a": 1, ', "utf-16-be"),
            _REFUSED,
            id="utf-16-be-without-bom",
        ),
        pytest.param(
            _over_the_default_limit('{"a": 1, ', "utf-16"),
            _REFUSED,
            id="utf-16-le-with-bom",
        ),
        pytest.param(
            b"\xfe\xff" + _over_the_default_limit('{"a": 1, ', "utf-16-be"),
            _REFUSED,
            id="utf-16-be-with-bom",
        ),
        pytest.param(
            _over_the_default_limit('{"a": 1, ', "utf-32-le"),
            _REFUSED,
            id="utf-32-le-without-bom",
        ),
        pytest.param(
            _over_the_default_limit('{"a": 1, ', "utf-32"),
            _REFUSED,
            id="utf-32-with-bom",
        ),
        pytest.param(
            _over_the_default_limit(f'{" " * (_CHUNK + 10)}{{"a": 1, '),
            _REFUSED,
            id="whitespace-longer-than-a-chunk",
        ),
        pytest.param(
            _over_the_default_limit(f'{_BOUNDARY_PADDING}{{"a": 1, '),
            _REFUSED,
            id="brace-last-byte-of-a-chunk",
        ),
        pytest.param(
            _over_the_default_limit(f'{_BOUNDARY_PADDING[:-5]}{{{" " * _CHUNK}"a": 1, '),
            _REFUSED,
            id="whitespace-run-after-brace-spans-a-chunk",
        ),
        pytest.param(
            _over_the_default_limit(f'{" " * (_CHUNK // 2 - 1)}{{"a": 1, ', "utf-16-le"),
            _REFUSED,
            id="utf-16-brace-last-code-unit-of-a-chunk",
        ),
        pytest.param(
            _BOUNDARY_PADDING.encode() + b"{\x08" + _BINARY_TAIL,
            {},
            id="brace-last-byte-of-a-chunk-then-control-byte",
        ),
    ],
)
async def test_sign_in_over_the_default_repair_limit_refuses_only_what_json_loads_could_read_as_an_object(
    body: bytes, expected: Mapping[str, object] | str
) -> None:
    assert len(body) > 1024 * 1024
    assert _stable(await _signed_in(_request_with(body, "application/x-protobuf"))) == _stable(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content_type",
    [
        "application/x-protobuf",
        "application/protobuf",
        "Multipart/Form-Data; boundary=x",
    ],
)
async def test_large_binary_body_starting_like_a_json_object_is_not_refused(
    content_type: str,
) -> None:
    body: Final = b"\x0a\x7b" + _BINARY_TAIL
    request: Final = _request_with(body, content_type)
    assert await read_request_body(request) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, expected",
    [
        pytest.param(b"\x0a\x7b" + b"\xff\xfe\x80" * 40, {}, id="binary-prefix-at-the-limit"),
        pytest.param(
            b'{"a": NaN, "pad": "' + b"x" * 80 + b'"}',
            {"a": float("nan"), "pad": "x" * 80},
            id="nan-at-the-limit",
        ),
    ],
)
async def test_body_at_the_repair_limit_takes_the_json_read(
    body: bytes, expected: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        http_parsing_utils,
        "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB",
        len(body) / (1024 * 1024),
    )
    assert _stable(await _signed_in(_request_with(body, "application/x-protobuf"))) == _stable(expected)

    monkeypatch.setattr(
        http_parsing_utils,
        "MAX_REQUEST_BODY_SIZE_TO_REPAIR_MB",
        (len(body) - 1) / (1024 * 1024),
    )
    over_by_one: Final = await _signed_in(_request_with(body, "application/x-protobuf"))
    assert over_by_one == (_REFUSED if body.startswith(b'{"') else {})
