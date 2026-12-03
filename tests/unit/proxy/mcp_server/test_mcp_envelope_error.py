import json

import pytest
from mcp.server.streamable_http import StreamableHTTPServerTransport
from mcp.types import INVALID_PARAMS, PARSE_ERROR
from starlette.responses import Response

from litellm.proxy.mcp_server.server import _normalize_sdk_envelope_error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "detail", "expected_code", "expected_message"),
    [
        (INVALID_PARAMS, "Validation error: internal detail", -32600, "Invalid Request"),
        (INVALID_PARAMS, "Invalid method parameters", INVALID_PARAMS, "Invalid method parameters"),
        (PARSE_ERROR, "Parse error", PARSE_ERROR, "Parse error"),
    ],
)
async def test_sdk_error_response(code, detail, expected_code, expected_message):
    transport = StreamableHTTPServerTransport(mcp_session_id="example")
    response: Response = transport._create_error_response(detail, 400, code)
    events = []

    async def capture(message):
        events.append(message)

    async def receive():
        raise AssertionError("Response should not read the request")

    await response({"type": "http"}, receive, _normalize_sdk_envelope_error(capture))
    start, body = events
    assert start["status"] == 400
    headers = dict(start["headers"])
    assert headers[b"mcp-session-id"] == b"example"
    assert int(headers[b"content-length"]) == len(body["body"])
    assert json.loads(body["body"]) == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": expected_code, "message": expected_message},
    }
