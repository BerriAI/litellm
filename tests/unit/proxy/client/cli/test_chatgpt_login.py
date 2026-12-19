import hashlib
import json
from base64 import urlsafe_b64encode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from typing import Final
from urllib.parse import parse_qs, urlparse

import click
import httpx
import pytest
import respx

from litellm.llms.chatgpt.common_utils import CHATGPT_OAUTH_TOKEN_URL
from litellm.proxy.client.cli.commands.chatgpt_login import login


def test_browser_sign_in_binds_the_code_to_the_original_challenge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target: Final = tmp_path / "second.json"
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("CHATGPT_AUTH_FILE", target.name)
    urls: Final = Queue[str]()

    def open_browser(url: str) -> bool:
        urls.put(url)
        return True

    with ThreadPoolExecutor() as pool, respx.mock as transport:
        exchange: Final = transport.post(CHATGPT_OAUTH_TOKEN_URL).respond(
            json={"access_token": "access", "refresh_token": "refresh", "id_token": "identity"}
        )
        result: Final = pool.submit(login, open_browser)
        query: Final = parse_qs(urlparse(urls.get(timeout=5)).query)
        redirect: Final = query["redirect_uri"][0]
        transport.get(url__startswith=redirect).pass_through()
        assert httpx.get(redirect, params={"state": "wrong", "code": "other"}).status_code == 400
        assert httpx.get(redirect, params={"state": query["state"][0], "code": "one+&two"}).status_code == 200
        result.result(timeout=5)

    form: Final = parse_qs(exchange.calls.last.request.content.decode())
    digest: Final = hashlib.sha256(form["code_verifier"][0].encode()).digest()
    assert query["code_challenge_method"] == ["S256"]
    assert query["code_challenge"] == [urlsafe_b64encode(digest).rstrip(b"=").decode()]
    assert "code_verifier" not in query
    assert form["redirect_uri"] == [redirect]
    assert form["code"] == ["one+&two"]
    assert json.loads(target.read_text())["refresh_token"] == "refresh"
    assert target.stat().st_mode & 0o077 == 0


def test_denied_sign_in_preserves_the_previous_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target: Final = tmp_path / "auth.json"
    target.write_text("previous login")
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("CHATGPT_AUTH_FILE", target.name)
    urls: Final = Queue[str]()

    def open_browser(url: str) -> bool:
        urls.put(url)
        return True

    with ThreadPoolExecutor() as pool:
        result: Final = pool.submit(login, open_browser)
        query: Final = parse_qs(urlparse(urls.get(timeout=5)).query)
        response: Final = httpx.get(
            query["redirect_uri"][0], params={"state": query["state"][0], "error": "access_denied"}
        )
        assert response.status_code == 200
        with pytest.raises(click.ClickException, match="not approved"):
            result.result(timeout=5)
    assert target.read_text() == "previous login"
