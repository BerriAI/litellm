import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import pytest

from litellm.proxy.agent_discovery.cloud import read_page
from litellm.proxy.agent_discovery.contracts import Source


@pytest.mark.parametrize("first_protocol", ["A2A", "HTTP", "AGUI", None, "changed", "absent", "empty", "null"])
def test_agentcore_signs_lists_and_filters_mcp(monkeypatch: pytest.MonkeyPatch, first_protocol: str | None) -> None:
    calls = []
    ids = ["support-abcdefghij", "tools-0123456789"]

    class Cloud(BaseHTTPRequestHandler):
        def send(self, body: object) -> None:
            calls.append(
                (self.command, self.path, self.headers.get("Authorization", "").startswith("AWS4-HMAC-SHA256"))
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_POST(self) -> None:
            body = parse_qs(urlsplit(self.path).query)
            assert body == {"maxResults": ["4"], "nextToken": ["next"]}
            if first_protocol in ("absent", "empty"):
                self.send({} if first_protocol == "absent" else {"agentRuntimes": []})
                return
            self.send(
                {
                    "agentRuntimes": [
                        {"agentRuntimeId": key, "agentRuntimeName": key.split("-")[0], "agentRuntimeVersion": "1"}
                        for key in ids
                    ]
                }
            )

        def do_GET(self) -> None:
            key = ids[0] if ids[0] in self.path else ids[1]
            protocol = first_protocol if key == ids[0] else "MCP"
            if protocol is None:
                self.send({})
                return
            self.send(
                {
                    "agentRuntimeId": key,
                    "agentRuntimeVersion": "2" if protocol == "changed" else "1",
                    "protocolConfiguration": None if protocol == "null" else {"serverProtocol": protocol},
                }
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Cloud) as server:
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", secrets.token_hex(10))
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", secrets.token_hex(20))
        monkeypatch.setenv("AWS_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            source = Source(provider="aws_agentcore", region="us-east-1")
            if first_protocol == "null":
                with pytest.raises(ValueError, match="unknown agent runtime protocol"):
                    read_page(source, "next")
                assert len(calls) == 2
                return
            if first_protocol in (None, "changed", "absent"):
                with pytest.raises(ValueError, match=r"invalid runtime|runtime changed|unknown agent runtime"):
                    read_page(source, "next")
                return
            page = read_page(source, "next")
        finally:
            server.shutdown()
            thread.join()
    if first_protocol == "empty":
        assert not page.agents and page.cursor is None
        assert len(calls) == 1
        return
    assert [agent.external_id for agent in page.agents] == [ids[0]]
    assert [(method, signed) for method, _, signed in calls] == [("POST", True), ("GET", True), ("GET", True)]
    assert all(path.startswith("/runtimes/") for _, path, _ in calls)


@pytest.mark.parametrize(
    "row",
    [
        None,
        {},
        1,
        {"agentRuntimeId": "demo-abcdefghij"},
        {"agentRuntimeId": 2, "agentRuntimeVersion": "1"},
        {"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "0"},
        {"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": True},
        {"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "123456"},
    ],
)
def test_invalid_listing_never_starts_detail_reads(row: object) -> None:
    from litellm.proxy.agent_discovery.cloud import _runtimes

    class Client:
        def list_agent_runtimes(self, **kwargs: object) -> object:
            return {"agentRuntimes": [{"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "1"}, row]}

        def get_agent_runtime(self, **kwargs: object) -> object:
            pytest.fail("detail read before validating the full listing")

    with pytest.raises(ValueError, match=r"invalid runtime"):
        _runtimes(Client(), None)
