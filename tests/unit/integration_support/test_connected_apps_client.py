import json
import time
from typing import Final

import httpx
import pytest

from tests.integration.authorization.connected_apps_client import verify_mcp_permission_change


def test_mcp_permission_update_waits_for_both_callers_to_be_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "monotonic", lambda: 0)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    expected: Final = iter(
        (
            ("POST", "/team/update", "admin", 200),
            ("GET", "/mcp-rest/tools/list", "ordinary", 403),
            ("GET", "/mcp-rest/tools/list", "connected-first", 200),
            ("GET", "/mcp-rest/tools/list", "ordinary", 403),
            ("GET", "/mcp-rest/tools/list", "connected-second", 403),
        )
    )
    connected_callers: Final = iter(("connected-first", "connected-second"))

    def respond(request: httpx.Request) -> httpx.Response:
        method, path, caller, status = next(expected)
        assert (request.method, request.url.path, request.headers["x-test-caller"]) == (method, path, caller)
        if method == "POST":
            assert json.loads(request.content) == {
                "team_id": "qualification-team",
                "object_permission": {"mcp_servers": ["no-mcp-servers"]},
            }
        return httpx.Response(status)

    with httpx.Client(base_url="https://gateway.test", transport=httpx.MockTransport(respond)) as http:
        verify_mcp_permission_change(
            http,
            "qualification-team",
            {"x-test-caller": "admin"},
            {"x-test-caller": "ordinary"},
            lambda: {"x-test-caller": next(connected_callers)},
        )
    assert next(expected, None) is None
