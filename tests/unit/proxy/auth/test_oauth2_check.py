import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Final

import pytest

from litellm.proxy.auth.oauth2_check import Oauth2Handler


class _TokenInfo(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body: Final = json.dumps({"sub": "a1_example", "team_id": "t1_example"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def token_info_endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    server: Final = HTTPServer(("127.0.0.1", 0), _TokenInfo)
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("OAUTH_TOKEN_INFO_ENDPOINT", f"http://127.0.0.1:{server.server_port}/tokeninfo")
    monkeypatch.delenv("OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("OAUTH_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("OAUTH_USER_ID_FIELD_NAME", raising=False)
    monkeypatch.delenv("OAUTH_USER_TEAM_ID_FIELD_NAME", raising=False)
    yield
    server.shutdown()
    thread.join()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "user_id", "original_user_id"),
    [
        ({"strip_user_id_affixes": [{"suffix": "_example"}]}, "a1", "a1_example"),
        ({}, "a1_example", None),
    ],
    ids=["rule_set", "rule_unset"],
)
async def test_an_introspected_user_id_loses_its_configured_suffix_and_the_team_keeps_its_own(
    token_info_endpoint: None,
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    user_id: str,
    original_user_id: str | None,
) -> None:
    from litellm.proxy import proxy_server

    loaded: Final = proxy_server.ProxyConfig()
    loaded._load_yaml_settings_stores({"general_settings": general_settings})
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "proxy_config", loaded)

    auth: Final = await Oauth2Handler.check_oauth2_token(token="opaque-token")

    assert (auth.user_id, auth.original_user_id, auth.team_id) == (user_id, original_user_id, "t1_example")
