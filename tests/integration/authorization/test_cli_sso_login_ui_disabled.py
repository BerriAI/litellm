from __future__ import annotations

import base64
import json
import os
import pty
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import jwt
import psutil
import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import (
    JSON_OBJECT,
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from tests.integration._support.database import read_rows
from tests.integration._support.process import OwnedProxy, group_members, owned_proxy_process, stop_child
from tests.integration._support.provider import SharedProvider
from tests.integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = [pytest.mark.timeout(300), pytest.mark.shares_worker_state]

CLI_SOURCE: Final = "litellm-cli"
CLI_STATE_PREFIX: Final = "litellm-session-token"
DEVICE_CODE_GRANT: Final = "urn:ietf:params:oauth:grant-type:device_code"
POLL_SECRET_HEADER: Final = "x-litellm-cli-poll-secret"
DISABLED_PAGE_TITLE: Final = "<title>Admin UI Disabled</title>"
CLI_LOGIN_PAGE_TITLE: Final = "<title>LiteLLM CLI Login</title>"
CLI_SUCCESS_PAGE_TITLE: Final = "<title>CLI Authentication Successful - LiteLLM</title>"
SESSION_GONE: Final = "CLI login session not found or expired"
SUBJECT: Final = "cli-sso-audit-subject"
SUBJECT_EMAIL: Final = "cli-sso-audit-subject@example.com"
CLIENT_ID: Final = "integration-oidc-client"
CLIENT_SECRET: Final = "integration-oidc-secret"
MESSAGE_MODEL: Final = "anthropic/claude-haiku-4-5"
BURST: Final = 8
COMPLETE_TOKEN_FIELD: Final = re.compile(r'name="browser_complete_token" value="([^"]+)"')
COMPLETE_FORM_ACTION: Final = re.compile(r'action="([^"]+/sso/cli/complete/[^"]+)"')


@dataclass(frozen=True, slots=True)
class Idp:
    wire: Wire
    token_outage: threading.Event
    subject: str


@dataclass(frozen=True, slots=True)
class CliSession:
    login_id: str
    poll_secret: str
    user_code: str


@dataclass(frozen=True, slots=True)
class DeviceGrant:
    device_code: str
    user_code: str
    verification_uri: str


@dataclass(frozen=True, slots=True)
class OneWorkerProxy:
    idp: Idp
    owned: OwnedProxy


def _subject_inside(value: str, prefix: str) -> str:
    return value.removeprefix(prefix).rsplit("-", 1)[0]


def _idp_reply(request: Request, token_outage: threading.Event, subject: str) -> Reply:
    target: Final = urlparse(request.target)
    if target.path == "/authorize":
        query: Final = parse_qs(target.query)
        issued: Final = f"code-{query.get('login_hint', [subject])[0]}-{uuid.uuid4().hex}"
        location: Final = f"{query['redirect_uri'][0]}?{urlencode({'code': issued, 'state': query['state'][0]})}"
        return Reply(status=302, body=b"", headers={"location": location})
    if target.path == "/token":
        if token_outage.is_set():
            return Reply(status=503, body=b'{"error": "temporarily_unavailable"}')
        expected: Final = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
        if request.headers.get("authorization") != f"Basic {expected}":
            return Reply(status=401, body=b'{"error": "invalid_client"}')
        form: Final = parse_qs(request.body.decode())
        code: Final = form.get("code", [""])[0]
        if form.get("grant_type") != ["authorization_code"] or not code.startswith("code-"):
            return Reply(status=400, body=b'{"error": "invalid_grant"}')
        access_token: Final = f"idp-access-{_subject_inside(code, 'code-')}-{uuid.uuid4().hex}"
        return Reply(
            body=json.dumps({"access_token": access_token, "token_type": "Bearer", "expires_in": 3600}).encode()
        )
    if target.path == "/userinfo":
        bearer: Final = request.headers.get("authorization", "")
        if not bearer.startswith("Bearer idp-access-"):
            return Reply(status=401, body=b'{"error": "invalid_token"}')
        signed_in: Final = _subject_inside(bearer, "Bearer idp-access-")
        return Reply(
            body=json.dumps(
                {"sub": signed_in, "preferred_username": signed_in, "email": f"{signed_in}@example.com"}
            ).encode()
        )
    return Reply(status=404, body=b'{"error": "not_found"}')


def _sso_environment(idp_url: str) -> Mapping[str, str]:
    return {
        "GENERIC_CLIENT_ID": CLIENT_ID,
        "GENERIC_CLIENT_SECRET": CLIENT_SECRET,
        "GENERIC_AUTHORIZATION_ENDPOINT": f"{idp_url}/authorize",
        "GENERIC_TOKEN_ENDPOINT": f"{idp_url}/token",
        "GENERIC_USERINFO_ENDPOINT": f"{idp_url}/userinfo",
        "OAUTHLIB_INSECURE_TRANSPORT": "1",
    }


def _gateway_enabled_config(directory: Path) -> Path:
    stock: Final = yaml.safe_load((Path(__file__).resolve().parents[1] / "proxy_config.yaml").read_text())
    config: Final = directory / f"cli_sso_{uuid.uuid4().hex}.yaml"
    config.write_text(
        json.dumps({**stock, "general_settings": {**stock["general_settings"], "enable_claude_code_gateway": True}})
    )
    return config


@contextmanager
def _fake_idp(subject: str) -> Iterator[Idp]:
    outage: Final = threading.Event()
    with wire_server(lambda request: _idp_reply(request, outage, subject)) as wire:
        yield Idp(wire, outage, subject)


@pytest.fixture(scope="module")
def idp() -> Iterator[Idp]:
    with _fake_idp(SUBJECT) as fake:
        yield fake


@pytest.fixture(scope="module")
def ui_disabled(idp: Idp, tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("cli-sso-ui-disabled")
    with (
        gateway_from_environment() as rig,
        owned_proxy_process(
            rig,
            directory,
            {"DISABLE_ADMIN_UI": "true", **_sso_environment(idp.wire.url)},
            config=_gateway_enabled_config(directory),
            remove_environment=("PROXY_BASE_URL",),
            workers=2,
        ) as owned,
    ):
        yield owned


@pytest.fixture(scope="module")
def one_worker(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OneWorkerProxy]:
    directory: Final = tmp_path_factory.mktemp("cli-sso-one-worker")
    with (
        _fake_idp(f"cli-sso-first-sign-in-{uuid.uuid4().hex[:12]}") as idp,
        gateway_from_environment() as rig,
        owned_proxy_process(
            rig,
            directory,
            {"DISABLE_ADMIN_UI": "true", **_sso_environment(idp.wire.url)},
            remove_environment=("PROXY_BASE_URL",),
            workers=1,
        ) as owned,
    ):
        yield OneWorkerProxy(idp, owned)


def _proxy_url(proxy: Gateway) -> str:
    return str(proxy.client.base_url).rstrip("/")


def _browser() -> httpx.Client:
    return httpx.Client(follow_redirects=False, trust_env=False, timeout=30)


def _start_lite_login(proxy: Gateway) -> CliSession:
    response: Final = proxy.client.post("/sso/cli/start")
    assert response.status_code == 200, response.text
    body: Final = JSON_OBJECT.validate_json(response.content)
    return CliSession(
        string_value(body["login_id"]), string_value(body["poll_secret"]), string_value(body["user_code"])
    )


def _cli_link(proxy: Gateway, login_id: str) -> str:
    return f"{_proxy_url(proxy)}/sso/key/generate?{urlencode({'source': CLI_SOURCE, 'key': login_id})}"


def _assert_idp_redirect(proxy: Gateway, idp: Idp, link: httpx.Response, login_id: str) -> str:
    assert DISABLED_PAGE_TITLE not in link.text, link.text
    assert link.is_redirect, f"{link.status_code} {link.text}"
    location: Final = link.headers["location"]
    parsed: Final = urlparse(location)
    query: Final = parse_qs(parsed.query)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == f"{idp.wire.url}/authorize", location
    assert query["state"] == [f"{CLI_STATE_PREFIX}:{login_id}"], location
    assert query["redirect_uri"] == [f"{_proxy_url(proxy)}/sso/callback"], location
    assert query["client_id"] == [CLIENT_ID], location
    return location


def _walk_idp(browser: httpx.Client, authorize_url: str) -> httpx.Response:
    at_idp: Final = browser.get(authorize_url)
    assert at_idp.status_code == 302, f"{at_idp.status_code} {at_idp.text}"
    return browser.get(at_idp.headers["location"])


def _complete_in_browser(browser: httpx.Client, callback: httpx.Response, user_code: str) -> httpx.Response:
    assert callback.status_code == 200, f"{callback.status_code} {callback.text}"
    assert CLI_LOGIN_PAGE_TITLE in callback.text, callback.text
    token: Final = COMPLETE_TOKEN_FIELD.search(callback.text)
    action: Final = COMPLETE_FORM_ACTION.search(callback.text)
    assert token is not None and action is not None, callback.text
    return browser.post(action.group(1), data={"user_code": user_code, "browser_complete_token": token.group(1)})


def _poll(proxy: Gateway, session: CliSession, *, poll_secret: str | None = None) -> httpx.Response:
    return proxy.client.get(
        f"/sso/cli/poll/{session.login_id}",
        headers={POLL_SECRET_HEADER: session.poll_secret if poll_secret is None else poll_secret},
    )


def _sign_in(
    proxy: Gateway, idp: Idp, browser: httpx.Client, session: CliSession, *, subject: str | None = None
) -> None:
    link: Final = browser.get(_cli_link(proxy, session.login_id))
    authorize: Final = _assert_idp_redirect(proxy, idp, link, session.login_id)
    hinted: Final = authorize if subject is None else f"{authorize}&{urlencode({'login_hint': subject})}"
    callback: Final = _walk_idp(browser, hinted)
    done: Final = _complete_in_browser(browser, callback, session.user_code)
    assert done.status_code == 200 and CLI_SUCCESS_PAGE_TITLE in done.text, f"{done.status_code} {done.text}"


def _ready_key(proxy: Gateway, session: CliSession, *, subject: str = SUBJECT) -> str:
    ready: Final = _poll(proxy, session)
    assert ready.status_code == 200, f"{ready.status_code} {ready.text}"
    body: Final = JSON_OBJECT.validate_json(ready.content)
    assert body["status"] == "ready" and body["user_id"] == subject, ready.text
    return string_value(body["key"])


def _send_message(proxy: Gateway, provider: SharedProvider, key: str) -> str:
    message_id: Final = f"msg_{uuid.uuid4().hex}"
    marker: Final = f"audit-{uuid.uuid4().hex}"
    provider.expect(
        Reply(
            body=json.dumps(
                {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-haiku-4-5",
                    "content": [{"type": "text", "text": "scripted reply"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 9, "output_tokens": 5},
                }
            ).encode()
        )
    )
    response: Final = proxy.request(
        "POST",
        "/v1/messages",
        {"model": MESSAGE_MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": marker}]},
        key=key,
    )
    assert response.status_code == 200, response.text
    assert JSON_OBJECT.validate_json(response.content)["id"] == message_id, response.text
    upstream: Final = provider.received()
    assert len(upstream) == 1 and upstream[0].target == "/v1/messages", [item.target for item in upstream]
    assert marker in upstream[0].body.decode(), upstream[0].body
    return message_id


def _user_rows() -> Sequence[Mapping[str, JsonValue]]:
    return read_rows('SELECT user_id, user_email FROM "LiteLLM_UserTable" WHERE user_id = %s', (SUBJECT,))


def _worker_pids(root_pid: int) -> frozenset[int]:
    def is_worker(process: psutil.Process) -> bool:
        try:
            return "spawn_main" in " ".join(process.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return False

    return frozenset(process.pid for process in group_members(root_pid) if is_worker(process))


def test_cli_login_link_redirects_to_the_idp_when_the_ui_is_disabled(ui_disabled: OwnedProxy, idp: Idp) -> None:
    proxy: Final = ui_disabled.gateway
    session: Final = _start_lite_login(proxy)
    with _browser() as browser:
        link: Final = browser.get(_cli_link(proxy, session.login_id))
    _assert_idp_redirect(proxy, idp, link, session.login_id)


def test_lite_login_completes_and_the_key_serves_messages(
    ui_disabled: OwnedProxy, idp: Idp, provider: SharedProvider
) -> None:
    proxy: Final = ui_disabled.gateway
    session: Final = _start_lite_login(proxy)
    with _browser() as browser:
        early: Final = browser.post(
            f"{_proxy_url(proxy)}/sso/cli/complete/{session.login_id}",
            data={"user_code": session.user_code, "browser_complete_token": "x"},
        )
        assert early.status_code == 400 and "CLI login is not ready" in early.text, f"{early.status_code} {early.text}"
        assert JSON_OBJECT.validate_json(_poll(proxy, session).content) == {"status": "pending"}
        _sign_in(proxy, idp, browser, session)
    forged: Final = _poll(proxy, session, poll_secret="not-the-poll-secret")
    assert forged.status_code == 403, f"{forged.status_code} {forged.text}"
    key: Final = _ready_key(proxy, session)
    users: Final = _user_rows()
    assert [(row["user_id"], row["user_email"]) for row in users] == [(SUBJECT, SUBJECT_EMAIL)], users
    message_id: Final = _send_message(proxy, provider, key)
    spend: Final = eventually(
        lambda: read_rows('SELECT "user" FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (message_id,)),
        lambda rows: len(rows) == 1,
        seconds=70,
    )
    assert spend[0]["user"] == SUBJECT, spend


def _device_authorization(proxy: Gateway) -> DeviceGrant:
    response: Final = proxy.client.post("/claude_code_gateway/oauth/device_authorization")
    assert response.status_code == 200, response.text
    body: Final = JSON_OBJECT.validate_json(response.content)
    return DeviceGrant(
        string_value(body["device_code"]), string_value(body["user_code"]), string_value(body["verification_uri"])
    )


def _device_token(proxy: Gateway, grant: DeviceGrant) -> httpx.Response:
    return proxy.client.post(
        "/claude_code_gateway/oauth/token", data={"grant_type": DEVICE_CODE_GRANT, "device_code": grant.device_code}
    )


def test_claude_code_device_flow_completes_when_the_ui_is_disabled(
    ui_disabled: OwnedProxy, idp: Idp, provider: SharedProvider
) -> None:
    proxy: Final = ui_disabled.gateway
    grant: Final = _device_authorization(proxy)
    login_id: Final = parse_qs(urlparse(grant.verification_uri).query)["key"][0]
    pending: Final = _device_token(proxy, grant)
    assert pending.status_code == 400, f"{pending.status_code} {pending.text}"
    assert JSON_OBJECT.validate_json(pending.content)["error"] == "authorization_pending", pending.text
    with _browser() as browser:
        link: Final = browser.get(grant.verification_uri)
        callback: Final = _walk_idp(browser, _assert_idp_redirect(proxy, idp, link, login_id))
        done: Final = _complete_in_browser(browser, callback, grant.user_code)
    assert done.status_code == 200 and CLI_SUCCESS_PAGE_TITLE in done.text, f"{done.status_code} {done.text}"
    issued: Final = _device_token(proxy, grant)
    assert issued.status_code == 200, f"{issued.status_code} {issued.text}"
    access_token: Final = string_value(JSON_OBJECT.validate_json(issued.content)["access_token"])
    replay: Final = _device_token(proxy, grant)
    assert replay.status_code == 400, f"{replay.status_code} {replay.text}"
    assert JSON_OBJECT.validate_json(replay.content)["error"] == "expired_token", replay.text
    _send_message(proxy, provider, access_token)


@pytest.mark.parametrize(
    ("method", "path", "params"),
    (
        ("GET", "/sso/key/generate", ()),
        ("GET", "/sso/key/generate", (("source", "1"),)),
        ("GET", "/sso/key/generate", (("source", ""),)),
        ("GET", "/sso/key/generate", (("source", "LITELLM-CLI"), ("key", f"cli-{'a' * 32}"))),
        ("GET", "/sso/key/generate", (("return_to", "/mcp/"),)),
        ("GET", "/sso/saml/login", ()),
        ("POST", "/sso/saml/callback", ()),
    ),
    ids=("no-source", "source-int", "source-empty", "source-case", "return-to", "saml-login", "saml-callback"),
)
def test_non_cli_entries_stay_refused_when_the_ui_is_disabled(
    ui_disabled: OwnedProxy, method: str, path: str, params: tuple[tuple[str, str], ...]
) -> None:
    response: Final = ui_disabled.gateway.client.request(method, path, params=params)
    assert response.status_code == 200 and DISABLED_PAGE_TITLE in response.text, (
        f"{response.status_code} {response.text}"
    )


@pytest.mark.parametrize(
    ("params", "detail"),
    (
        ((("source", CLI_SOURCE),), "Invalid CLI login session id"),
        ((("source", CLI_SOURCE), ("key", "1")), "Invalid CLI login session id"),
        ((("source", CLI_SOURCE), ("key", "cli-" + "k" * 5000)), "Invalid CLI login session id"),
        ((("source", CLI_SOURCE), ("key", f"cli-{'a' * 32}"), ("key", f"cli-{'b' * 32}")), SESSION_GONE),
        ((("source", CLI_SOURCE), ("key", "sk-legacy-cli-key")), "Your litellm CLI is out of date"),
        ((("source", CLI_SOURCE), ("key", f"cli-{secrets.token_urlsafe(24)}")), SESSION_GONE),
        ((("source", CLI_SOURCE), ("source", CLI_SOURCE), ("key", f"cli-{secrets.token_urlsafe(24)}")), SESSION_GONE),
    ),
    ids=("missing", "int", "five-kb", "twice", "legacy-sk", "unknown", "source-twice"),
)
def test_malformed_cli_keys_answer_400_when_the_ui_is_disabled(
    ui_disabled: OwnedProxy, params: tuple[tuple[str, str], ...], detail: str
) -> None:
    response: Final = ui_disabled.gateway.client.get("/sso/key/generate", params=params)
    assert response.status_code == 400, f"{response.status_code} {response.text}"
    assert DISABLED_PAGE_TITLE not in response.text, response.text
    assert detail in string_value(JSON_OBJECT.validate_json(response.content)["detail"]), response.text


def test_login_form_and_cli_validation_when_the_flag_is_unset(gateway: Gateway) -> None:
    login: Final = gateway.client.get("/sso/key/generate", follow_redirects=False)
    assert login.status_code == 303, f"{login.status_code} {login.text}"
    assert login.headers["location"] == str(gateway.client.base_url.join("/ui/login"))
    unknown: Final = gateway.client.get(
        "/sso/key/generate", params={"source": CLI_SOURCE, "key": f"cli-{secrets.token_urlsafe(24)}"}
    )
    assert unknown.status_code == 400 and SESSION_GONE in unknown.text, f"{unknown.status_code} {unknown.text}"
    for method, path in (("GET", "/sso/saml/login"), ("POST", "/sso/saml/callback")):
        saml: Final = gateway.client.request(method, path)
        assert DISABLED_PAGE_TITLE not in saml.text and saml.status_code != 200, (
            f"{path}: {saml.status_code} {saml.text}"
        )


def test_cli_link_is_reentrant_until_the_poll_consumes_the_session(ui_disabled: OwnedProxy, idp: Idp) -> None:
    proxy: Final = ui_disabled.gateway
    session: Final = _start_lite_login(proxy)
    with _browser() as browser:
        first: Final = _assert_idp_redirect(
            proxy, idp, browser.get(_cli_link(proxy, session.login_id)), session.login_id
        )
        second: Final = _assert_idp_redirect(
            proxy, idp, browser.get(_cli_link(proxy, session.login_id)), session.login_id
        )
        assert parse_qs(urlparse(first).query)["state"] == parse_qs(urlparse(second).query)["state"]
        done: Final = _complete_in_browser(browser, _walk_idp(browser, second), session.user_code)
        assert done.status_code == 200, f"{done.status_code} {done.text}"
        _ready_key(proxy, session)
        gone: Final = browser.get(_cli_link(proxy, session.login_id))
    assert gone.status_code == 400 and SESSION_GONE in gone.text, f"{gone.status_code} {gone.text}"
    consumed: Final = _poll(proxy, session)
    assert consumed.status_code == 400 and SESSION_GONE in consumed.text, f"{consumed.status_code} {consumed.text}"


def test_burst_of_logins_recovers_from_an_idp_token_outage(ui_disabled: OwnedProxy, idp: Idp) -> None:
    proxy: Final = ui_disabled.gateway
    sessions: Final = tuple(_start_lite_login(proxy) for _ in range(BURST))

    def failed_exchange(session: CliSession) -> httpx.Response:
        with _browser() as browser:
            link: Final = browser.get(_cli_link(proxy, session.login_id))
            return _walk_idp(browser, _assert_idp_redirect(proxy, idp, link, session.login_id))

    def liveliness() -> int:
        return proxy.client.get("/health/liveliness").status_code

    idp.wire.drain()
    idp.token_outage.set()
    try:
        with ThreadPoolExecutor(max_workers=BURST + 1) as pool:
            probe: Final = pool.submit(liveliness)
            failures: Final = tuple(pool.map(failed_exchange, sessions))
        assert probe.result() == 200
    finally:
        idp.token_outage.clear()
    token_attempts: Final = tuple(request for request in idp.wire.drain() if request.target == "/token")
    assert len(token_attempts) == BURST, len(token_attempts)
    for failure in failures:
        assert failure.status_code >= 400, f"{failure.status_code} {failure.text!r}"
        assert CLI_LOGIN_PAGE_TITLE not in failure.text, failure.text
    for session in sessions:
        assert JSON_OBJECT.validate_json(_poll(proxy, session).content) == {"status": "pending"}, session.login_id

    def recovered_login(session: CliSession) -> str:
        with _browser() as browser:
            _sign_in(proxy, idp, browser, session)
        return _ready_key(proxy, session)

    with ThreadPoolExecutor(max_workers=BURST) as pool:
        keys: Final = tuple(pool.map(recovered_login, sessions))
    assert len(set(keys)) == BURST, keys
    for session in sessions:
        again: Final = _poll(proxy, session)
        assert again.status_code == 400 and SESSION_GONE in again.text, f"{again.status_code} {again.text}"
    assert [row["user_id"] for row in _user_rows()] == [SUBJECT]


def test_login_survives_a_worker_kill(idp: Idp, tmp_path: Path) -> None:
    with (
        gateway_from_environment() as rig,
        owned_proxy_process(
            rig,
            tmp_path,
            {"DISABLE_ADMIN_UI": "true", **_sso_environment(idp.wire.url)},
            remove_environment=("PROXY_BASE_URL",),
            workers=2,
        ) as owned,
    ):
        proxy: Final = owned.gateway
        workers: Final = eventually(lambda: _worker_pids(owned.process.pid), lambda pids: len(pids) == 2, seconds=30)
        victim: Final = min(workers)
        session: Final = _start_lite_login(proxy)
        with _browser() as browser:
            link: Final = browser.get(_cli_link(proxy, session.login_id))
            at_idp: Final = browser.get(_assert_idp_redirect(proxy, idp, link, session.login_id))
            assert at_idp.status_code == 302, f"{at_idp.status_code} {at_idp.text}"

            def callback_attempt() -> httpx.Response | None:
                try:
                    return browser.get(at_idp.headers["location"])
                except httpx.TransportError:
                    return None

            with owned.replacing_worker(victim) as kill:
                kill()
                callback: Final = eventually(
                    callback_attempt, lambda response: response is not None and response.status_code == 200, seconds=60
                )
            assert callback is not None
            done: Final = _complete_in_browser(browser, callback, session.user_code)
            assert done.status_code == 200 and CLI_SUCCESS_PAGE_TITLE in done.text, f"{done.status_code} {done.text}"
        _ready_key(proxy, session)
        respawned: Final = eventually(
            lambda: _worker_pids(owned.process.pid), lambda pids: len(pids) == 2 and victim not in pids, seconds=60
        )
        assert victim not in respawned, respawned


def test_first_sign_in_user_serves_messages_and_signs_in_again_on_one_worker(
    one_worker: OneWorkerProxy, provider: SharedProvider
) -> None:
    proxy: Final = one_worker.owned.gateway
    idp: Final = one_worker.idp
    first: Final = _start_lite_login(proxy)
    with _browser() as browser:
        _sign_in(proxy, idp, browser, first)
    _send_message(proxy, provider, _ready_key(proxy, first, subject=idp.subject))
    again: Final = _start_lite_login(proxy)
    with _browser() as browser:
        _sign_in(proxy, idp, browser, again)
    _ready_key(proxy, again, subject=idp.subject)


def test_a_user_created_after_a_missed_lookup_is_budgeted_at_once_on_that_worker(
    one_worker: OneWorkerProxy, provider: SharedProvider
) -> None:
    proxy: Final = one_worker.owned.gateway
    user_id: Final = f"cli-sso-late-user-{uuid.uuid4().hex[:12]}"
    with proxy.scenario() as scenario:
        key: Final = scenario.key(user_id=user_id, models=[MESSAGE_MODEL])
        _send_message(proxy, provider, key)
        created: Final = proxy.request("POST", "/user/new", {"user_id": user_id, "max_budget": 0})
        assert created.status_code == 200, created.text
        refused: Final = proxy.request(
            "POST",
            "/v1/messages",
            {"model": MESSAGE_MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "over budget"}]},
            key=key,
        )
        assert refused.status_code == 422 and f"ExceededBudget: User={user_id}" in refused.text, (
            f"{refused.status_code} {refused.text}"
        )
        assert provider.received() == ()


def test_a_user_an_admin_created_after_a_missed_lookup_signs_in_at_once_on_that_worker(
    one_worker: OneWorkerProxy, provider: SharedProvider
) -> None:
    proxy: Final = one_worker.owned.gateway
    subject: Final = f"cli-sso-admin-created-{uuid.uuid4().hex[:12]}"
    with proxy.scenario() as scenario:
        _send_message(proxy, provider, scenario.key(user_id=subject, models=[MESSAGE_MODEL]))
        created: Final = proxy.request(
            "POST",
            "/user/new",
            {"user_id": subject, "user_email": f"{subject}@example.com", "user_role": "internal_user"},
        )
        assert created.status_code == 200, created.text
        session: Final = _start_lite_login(proxy)
        with _browser() as browser:
            _sign_in(proxy, one_worker.idp, browser, session, subject=subject)
        _send_message(proxy, provider, _ready_key(proxy, session, subject=subject))
        rows: Final = read_rows('SELECT user_email FROM "LiteLLM_UserTable" WHERE user_id = %s', (subject,))
        assert [row["user_email"] for row in rows] == [f"{subject}@example.com"], rows


def test_dashboard_sign_in_creates_the_user_and_hands_the_browser_a_session(tmp_path: Path) -> None:
    subject: Final = f"ui-sso-first-sign-in-{uuid.uuid4().hex[:12]}"
    with (
        _fake_idp(subject) as idp,
        gateway_from_environment() as rig,
        owned_proxy_process(
            rig,
            tmp_path,
            _sso_environment(idp.wire.url),
            remove_environment=("PROXY_BASE_URL", "DISABLE_ADMIN_UI"),
            workers=1,
        ) as owned,
    ):
        proxy: Final = owned.gateway
        with _browser() as browser:
            entry: Final = browser.get(f"{_proxy_url(proxy)}/sso/key/generate")
            assert entry.is_redirect, f"{entry.status_code} {entry.text}"
            signed_in: Final = _walk_idp(browser, entry.headers["location"])
        assert signed_in.status_code == 303, f"{signed_in.status_code} {signed_in.text}"
        assert urlparse(signed_in.headers["location"]).query == "login=success", signed_in.headers["location"]
        session: Final = JSON_OBJECT.validate_python(
            jwt.decode(signed_in.cookies["token"], rig.key, algorithms=["HS256"])
        )
        assert session["user_id"] == subject and session["login_method"] == "sso", session
        me: Final = proxy.request("GET", "/user/info", key=string_value(session["key"]))
        assert me.status_code == 200, f"{me.status_code} {me.text}"
        assert JSON_OBJECT.validate_json(me.content)["user_id"] == subject, me.text
        rows: Final = read_rows('SELECT user_email FROM "LiteLLM_UserTable" WHERE user_id = %s', (subject,))
        assert [row["user_email"] for row in rows] == [f"{subject}@example.com"], rows


@pytest.mark.parametrize("flag", ("false", ""), ids=("false", "empty"))
def test_flag_values_that_do_not_disable_keep_the_gates_open(idp: Idp, tmp_path: Path, flag: str) -> None:
    with (
        gateway_from_environment() as rig,
        owned_proxy_process(
            rig,
            tmp_path,
            {"DISABLE_ADMIN_UI": flag, **_sso_environment(idp.wire.url)},
            remove_environment=("PROXY_BASE_URL",),
            workers=2,
        ) as owned,
    ):
        proxy: Final = owned.gateway
        form_entry: Final = proxy.client.get("/sso/key/generate")
        assert form_entry.is_redirect, f"{form_entry.status_code} {form_entry.text}"
        assert urlparse(form_entry.headers["location"]).path == "/authorize", form_entry.headers["location"]
        session: Final = _start_lite_login(proxy)
        with _browser() as browser:
            _assert_idp_redirect(proxy, idp, browser.get(_cli_link(proxy, session.login_id)), session.login_id)
        for method, path in (("GET", "/sso/saml/login"), ("POST", "/sso/saml/callback")):
            saml: Final = proxy.client.request(method, path)
            assert DISABLED_PAGE_TITLE not in saml.text and saml.status_code != 200, f"{path}: {saml.status_code}"


def test_cli_session_token_is_denied_once_its_team_budget_is_exhausted(
    one_worker: OneWorkerProxy, provider: SharedProvider
) -> None:
    proxy: Final = one_worker.owned.gateway
    subject: Final = f"cli-sso-team-budget-{uuid.uuid4().hex[:12]}"
    budget: Final = 0.0000000005
    with proxy.scenario() as scenario:
        team: Final = scenario.team(max_budget=budget, models=[MESSAGE_MODEL])
        scenario.user(user_id=subject, user_email=f"{subject}@example.com", user_role="internal_user")
        added: Final = proxy.request(
            "POST", "/team/member_add", {"team_id": team, "member": {"user_id": subject, "role": "user"}}
        )
        assert added.status_code == 200, added.text
        session: Final = _start_lite_login(proxy)
        with _browser() as browser:
            _sign_in(proxy, one_worker.idp, browser, session, subject=subject)
        ready: Final = proxy.client.get(
            f"/sso/cli/poll/{session.login_id}",
            params={"team_id": team},
            headers={POLL_SECRET_HEADER: session.poll_secret},
        )
        assert ready.status_code == 200, f"{ready.status_code} {ready.text}"
        body: Final = JSON_OBJECT.validate_json(ready.content)
        assert body["status"] == "ready" and body["user_id"] == subject, ready.text
        key: Final = string_value(body["key"])
        assert not key.startswith("sk-"), key
        _send_message(proxy, provider, key)
        eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = %s', (team,)),
            lambda rows: len(rows) == 1 and float(str(rows[0]["spend"])) > budget,
            seconds=70,
        )
        refused: Final = proxy.request(
            "POST",
            "/v1/messages",
            {"model": MESSAGE_MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "over team budget"}]},
            key=key,
        )
        assert refused.status_code == 422, f"{refused.status_code} {refused.text}"
        body: Final = JSON_OBJECT.validate_json(refused.content)
        assert body["type"] == "error", refused.text
        error: Final = object_value(body["error"])
        assert error["type"] == "invalid_request_error", refused.text
        assert "param" not in error and "code" not in error, refused.text
        message: Final = string_value(error["message"])
        assert "Budget has been exceeded!" in message, refused.text
        assert f"Team={team}" in message, refused.text
        assert "Current cost:" in message and f"Max budget: {budget}" in message, refused.text
        assert provider.received() == ()


TEAM_PROMPT: Final = "Select a team by entering the index number"
LITE: Final = (sys.executable, "-P", "-c", "from litellm.proxy.client.cli import cli; cli()")


@dataclass(frozen=True, slots=True)
class LiteRun:
    process: subprocess.Popen[bytes]
    output: Path

    def printed(self) -> str:
        return self.output.read_text()

    def printed_once_exited(self) -> str:
        eventually(self.process.poll, lambda code: code is not None, seconds=60, return_last_on_timeout=True)
        return self.printed()


@contextmanager
def _lite(
    proxy: Gateway,
    home: Path,
    arguments: Sequence[str],
    environment: Mapping[str, str],
    *,
    typed: bytes | None = None,
    terminal: bool = False,
) -> Iterator[LiteRun]:
    output: Final = home / f"lite-{uuid.uuid4().hex}.out"
    terminal_ends: Final = pty.openpty() if terminal else ()
    piped: Final = subprocess.DEVNULL if typed is None else subprocess.PIPE
    with output.open("w") as sink:
        process: Final = subprocess.Popen(
            [*LITE, *arguments],
            env={
                **os.environ,
                "HOME": str(home),
                "BROWSER": "true",
                "PYTHONUNBUFFERED": "1",
                "LITELLM_CLI_DISABLE_KEYRING": "1",
                "LITELLM_PROXY_URL": _proxy_url(proxy),
                **environment,
            },
            stdin=terminal_ends[1] if terminal_ends else piped,
            stdout=sink,
            stderr=subprocess.STDOUT,
        )
    try:
        if typed is not None and process.stdin is not None:
            process.stdin.write(typed)
            process.stdin.close()
        yield LiteRun(process, output)
    finally:
        stop_child(process)
        for end in terminal_ends:
            os.close(end)


def _subject_in_teams(proxy: Gateway, scenario: Scenario, teams: Sequence[str]) -> str:
    subject: Final = f"cli-sso-team-hint-{uuid.uuid4().hex[:12]}"
    scenario.user(user_id=subject, user_email=f"{subject}@example.com", user_role="internal_user")
    for team in teams:
        added = proxy.request(
            "POST", "/team/member_add", {"team_id": team, "member": {"user_id": subject, "role": "user"}}
        )
        assert added.status_code == 200, added.text
    return subject


def _sign_in_from_the_terminal(one_worker: OneWorkerProxy, run: LiteRun, subject: str) -> None:
    started: Final = eventually(
        lambda: re.search(r"Verification code: (\S+).*\nSession ID: (\S+)", run.printed()),
        lambda match: match is not None or run.process.poll() is not None,
        seconds=60,
    )
    assert started is not None, run.printed()
    with _browser() as browser:
        _sign_in(
            one_worker.owned.gateway,
            one_worker.idp,
            browser,
            CliSession(started.group(2), "", started.group(1)),
            subject=subject,
        )


def _claude_on_the_path(home: Path) -> Mapping[str, str]:
    directory: Final = home / "bin"
    directory.mkdir(exist_ok=True)
    claude: Final = directory / "claude"
    claude.write_text("#!/bin/sh\nexit 0\n")
    claude.chmod(0o755)
    return {"PATH": f"{directory}{os.pathsep}{os.environ.get('PATH', '')}"}


def test_lite_login_with_a_team_env_var_skips_the_terminal_team_pick(
    one_worker: OneWorkerProxy, tmp_path: Path
) -> None:
    proxy: Final = one_worker.owned.gateway
    with proxy.scenario() as scenario:
        hinted_alias: Final = f"hinted-{uuid.uuid4().hex}"
        hinted_team: Final = scenario.team(team_alias=hinted_alias)
        subject: Final = _subject_in_teams(proxy, scenario, (scenario.team(), hinted_team))
        with _lite(proxy, tmp_path, ("login",), {"LITELLM_PROXY_TEAM": hinted_alias}) as run:
            _sign_in_from_the_terminal(one_worker, run, subject)
            printed: Final = run.printed_once_exited()
        assert f"Successfully generated JWT for team: {hinted_team}" in printed, printed
        assert TEAM_PROMPT not in printed, printed


def test_lite_login_team_flag_beats_the_env_var_and_the_spend_lands_on_that_team(
    one_worker: OneWorkerProxy, provider: SharedProvider, tmp_path: Path
) -> None:
    proxy: Final = one_worker.owned.gateway
    with proxy.scenario() as scenario:
        env_team: Final = scenario.team()
        flag_team: Final = scenario.team()
        subject: Final = _subject_in_teams(proxy, scenario, (env_team, flag_team))
        with _lite(proxy, tmp_path, ("login", "--team", flag_team), {"LITELLM_PROXY_TEAM": env_team}) as run:
            _sign_in_from_the_terminal(one_worker, run, subject)
            printed: Final = run.printed_once_exited()
        assert f"Successfully generated JWT for team: {flag_team}" in printed, printed
        assert TEAM_PROMPT not in printed, printed
        with _lite(proxy, tmp_path, ("auth", "print-token"), {}) as helper:
            token: Final = helper.printed_once_exited().strip()
            assert helper.process.poll() == 0, token
        message_id: Final = _send_message(proxy, provider, token)
        rows: Final = eventually(
            lambda: read_rows('SELECT team_id, "user" FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (message_id,)),
            lambda values: len(values) == 1,
            seconds=70,
        )
        assert rows == [{"team_id": flag_team, "user": subject}], rows


@pytest.mark.parametrize("hint", ("a_team_the_user_is_not_in", "an_alias_two_of_the_users_teams_share"))
def test_lite_login_with_a_team_that_names_no_single_team_of_the_user_still_asks(
    one_worker: OneWorkerProxy, tmp_path: Path, hint: str
) -> None:
    proxy: Final = one_worker.owned.gateway
    with proxy.scenario() as scenario:
        shared_alias: Final = f"shared-{uuid.uuid4().hex}"
        teams: Final = (scenario.team(team_alias=shared_alias), scenario.team(team_alias=shared_alias))
        requested: Final = scenario.team() if hint == "a_team_the_user_is_not_in" else shared_alias
        subject: Final = _subject_in_teams(proxy, scenario, teams)
        with _lite(proxy, tmp_path, ("login", "--team", requested), {}, typed=b"1\n") as run:
            _sign_in_from_the_terminal(one_worker, run, subject)
            printed: Final = run.printed_once_exited()
        assert f"Team '{requested}' was not found among your teams, pick one below." in printed, printed
        assert TEAM_PROMPT in printed, printed
        signed_in_to: Final = re.search(r"Successfully generated JWT for team: (\S+)", printed)
        assert signed_in_to is not None and signed_in_to.group(1) in teams, printed


def _dashboard_cookies(gateway: Gateway, scenario: Scenario, subject: str) -> dict[str, str]:
    return _dashboard_session_cookies(gateway, subject, scenario.key(user_id=subject, duration="10m"))


def _dashboard_session_cookies(gateway: Gateway, subject: str, key: str) -> dict[str, str]:
    session: Final = {
        "user_id": subject,
        "key": key,
        "login_method": "username_password",
        "exp": int(time.time()) + 600,
    }
    return {"token": jwt.encode(session, gateway.key, algorithm="HS256")}


def _dashboard_cookies_the_user_delete_removes(gateway: Gateway, subject: str) -> dict[str, str]:
    key: Final = string_value(gateway.post("/key/generate", {"user_id": subject, "duration": "10m"})["key"])
    return _dashboard_session_cookies(gateway, subject, key)


def _authorize_url(run: LiteRun) -> str:
    opened: Final = eventually(
        lambda: re.search(r"Opening browser to: (\S+)", run.printed()),
        lambda match: match is not None or run.process.poll() is not None,
        seconds=60,
    )
    assert opened is not None, run.printed()
    return opened.group(1)


def _approve_consent(gateway: Gateway, authorize: str, cookies: Mapping[str, str], team_id: str) -> list[str]:
    with _browser() as browser:
        consent: Final = browser.get(authorize, cookies=cookies)
        assert consent.status_code == 200, consent.text
        approved: Final = browser.post(
            f"{_proxy_url(gateway)}/authorize/complete",
            data={
                **dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)">', consent.text)),
                "team_id": team_id,
                "decision": "approve",
            },
            cookies={**cookies, **dict(consent.cookies)},
        )
        assert approved.status_code == 303, approved.text
        delivered: Final = browser.get(approved.headers["location"])
        assert delivered.status_code == 200, delivered.text
        return re.findall(r'<option value="([^"]*)" selected>', consent.text)


def test_lite_login_pkce_env_var_opens_the_consent_page_on_the_team_env_var(gateway: Gateway, tmp_path: Path) -> None:
    with gateway.scenario() as scenario:
        hinted_alias: Final = f"hinted-{uuid.uuid4().hex}"
        hinted_team: Final = scenario.team(team_alias=hinted_alias)
        subject: Final = _subject_in_teams(gateway, scenario, (scenario.team(), hinted_team))
        cookies: Final = _dashboard_cookies(gateway, scenario, subject)
        environment: Final = {"LITELLM_PROXY_LOGIN_PKCE": "true", "LITELLM_PROXY_TEAM": hinted_alias}
        with _lite(gateway, tmp_path, ("login",), environment) as run:
            authorize: Final = _authorize_url(run)
            assert urlparse(authorize).path == "/authorize", authorize
            assert parse_qs(urlparse(authorize).query).get("team") == [hinted_alias], authorize
            preselected: Final = _approve_consent(gateway, authorize, cookies, hinted_team)
            assert preselected == [hinted_team], preselected
            printed: Final = run.printed_once_exited()
        assert "Login successful!" in printed, printed
        assert f"Requested team '{hinted_alias}'. This login is for team ID '{hinted_team}'." in printed, printed
        stored: Final = JSON_OBJECT.validate_json((tmp_path / ".litellm" / "token.json").read_bytes())
        assert (stored["user_id"], stored["team_id"]) == (subject, hinted_team), stored


def test_lite_login_pkce_without_a_requested_team_prints_no_requested_team_line(
    gateway: Gateway, tmp_path: Path
) -> None:
    with gateway.scenario() as scenario:
        picked_team: Final = scenario.team()
        subject: Final = _subject_in_teams(gateway, scenario, (scenario.team(), picked_team))
        cookies: Final = _dashboard_cookies(gateway, scenario, subject)
        with _lite(gateway, tmp_path, ("login", "--pkce"), {}) as run:
            authorize: Final = _authorize_url(run)
            assert "team" not in parse_qs(urlparse(authorize).query), authorize
            _approve_consent(gateway, authorize, cookies, picked_team)
            printed: Final = run.printed_once_exited()
        assert "Login successful!" in printed, printed
        assert "Requested team" not in printed, printed
        stored: Final = JSON_OBJECT.validate_json((tmp_path / ".litellm" / "token.json").read_bytes())
        assert (stored["user_id"], stored["team_id"]) == (subject, picked_team), stored


def test_no_pkce_flag_beats_the_pkce_env_var(one_worker: OneWorkerProxy, tmp_path: Path) -> None:
    proxy: Final = one_worker.owned.gateway
    with _lite(proxy, tmp_path, ("login", "--no-pkce"), {"LITELLM_PROXY_LOGIN_PKCE": "true"}) as run:
        printed: Final = eventually(
            run.printed,
            lambda text: "Verification code:" in text or run.process.poll() is not None,
            seconds=60,
            return_last_on_timeout=True,
        )
    assert "Verification code:" in printed and "/authorize?" not in printed, printed


@pytest.mark.parametrize("command", ("login", "up", "claude"))
def test_a_pkce_env_var_that_is_not_a_boolean_is_refused_as_a_usage_error(
    one_worker: OneWorkerProxy, tmp_path: Path, command: str
) -> None:
    proxy: Final = one_worker.owned.gateway
    environment: Final = {"LITELLM_PROXY_LOGIN_PKCE": "sometimes", **_claude_on_the_path(tmp_path)}
    with _lite(proxy, tmp_path, (command,), environment) as run:
        printed: Final = run.printed_once_exited()
        exit_code: Final = run.process.poll()
    assert exit_code == 2, printed
    assert "sometimes" in printed and "Verification code:" not in printed, printed


@pytest.mark.parametrize(
    ("command", "pkce", "login_command"),
    (("up", "true", "lite login --pkce"), ("up", "false", "lite login"), ("claude", "true", "lite login --pkce")),
)
def test_auto_login_without_a_terminal_names_the_login_the_pkce_env_var_selects(
    one_worker: OneWorkerProxy, tmp_path: Path, command: str, pkce: str, login_command: str
) -> None:
    proxy: Final = one_worker.owned.gateway
    environment: Final = {"LITELLM_PROXY_LOGIN_PKCE": pkce, **_claude_on_the_path(tmp_path)}
    with _lite(proxy, tmp_path, (command,), environment) as run:
        printed: Final = run.printed_once_exited()
        exit_code: Final = run.process.poll()
    assert exit_code == 1, printed
    assert f"`{login_command}`" in printed, printed


@pytest.mark.parametrize("command", ("up", "claude"))
def test_auto_login_from_a_terminal_signs_in_to_the_team_env_var_without_a_team_pick(
    one_worker: OneWorkerProxy, tmp_path: Path, command: str
) -> None:
    proxy: Final = one_worker.owned.gateway
    with proxy.scenario() as scenario:
        hinted_alias: Final = f"hinted-{uuid.uuid4().hex}"
        hinted_team: Final = scenario.team(team_alias=hinted_alias)
        subject: Final = _subject_in_teams(proxy, scenario, (scenario.team(), hinted_team))
        environment: Final = {"LITELLM_PROXY_TEAM": hinted_alias, **_claude_on_the_path(tmp_path)}
        with _lite(proxy, tmp_path, (command,), environment, terminal=True) as run:
            _sign_in_from_the_terminal(one_worker, run, subject)
            printed: Final = eventually(
                run.printed,
                lambda text: (
                    "Successfully generated JWT" in text or TEAM_PROMPT in text or run.process.poll() is not None
                ),
                seconds=60,
                return_last_on_timeout=True,
            )
        assert f"Successfully generated JWT for team: {hinted_team}" in printed, printed
        assert TEAM_PROMPT not in printed, printed


def _stored_key(home: Path) -> str:
    return string_value(JSON_OBJECT.validate_json((home / ".litellm" / "token.json").read_bytes())["key"])


def _lite_login_key(proxy: OwnedProxy, idp: Idp, home: Path, subject: str) -> str:
    home.mkdir()
    with _lite(proxy.gateway, home, ("login",), {}) as run:
        _sign_in_from_the_terminal(OneWorkerProxy(idp, proxy), run, subject)
        printed: Final = run.printed_once_exited()
    assert run.process.poll() == 0, printed
    return _stored_key(home)


def _claude_code_key(proxy: OwnedProxy, idp: Idp, subject: str) -> str:
    gateway: Final = proxy.gateway
    grant: Final = _device_authorization(gateway)
    login_id: Final = parse_qs(urlparse(grant.verification_uri).query)["key"][0]
    with _browser() as browser:
        authorize: Final = _assert_idp_redirect(gateway, idp, browser.get(grant.verification_uri), login_id)
        callback: Final = _walk_idp(browser, f"{authorize}&{urlencode({'login_hint': subject})}")
        done: Final = _complete_in_browser(browser, callback, grant.user_code)
    assert done.status_code == 200 and CLI_SUCCESS_PAGE_TITLE in done.text, f"{done.status_code} {done.text}"
    issued: Final = _device_token(gateway, grant)
    assert issued.status_code == 200, f"{issued.status_code} {issued.text}"
    return string_value(JSON_OBJECT.validate_json(issued.content)["access_token"])


def _signed_in_key(route: str, proxy: OwnedProxy, idp: Idp, home: Path, subject: str) -> str:
    match route:
        case "lite-login":
            return _lite_login_key(proxy, idp, home, subject)
        case _:
            return _claude_code_key(proxy, idp, subject)


def _message_status(proxy: Gateway, key: str) -> int:
    return proxy.request(
        "POST",
        "/v1/messages",
        {"model": MESSAGE_MODEL, "max_tokens": 16, "messages": [{"role": "user", "content": "refused"}]},
        key=key,
    ).status_code


@pytest.mark.timeout(600)
@pytest.mark.parametrize("route", ("lite-login", "claude-code"))
@pytest.mark.parametrize("recreated_by", ("user-new", "sso-sign-in"))
def test_a_login_key_stays_refused_once_its_user_is_deleted_and_created_again(
    ui_disabled: OwnedProxy, idp: Idp, provider: SharedProvider, tmp_path: Path, route: str, recreated_by: str
) -> None:
    proxy: Final = ui_disabled.gateway
    subject: Final = f"cli-sso-recreated-{uuid.uuid4().hex[:12]}"
    first_key: Final = _signed_in_key(route, ui_disabled, idp, tmp_path / "first", subject)
    _send_message(proxy, provider, first_key)

    deleted: Final = proxy.request("POST", "/user/delete", {"user_ids": [subject]})
    assert deleted.status_code == 200, deleted.text
    assert eventually(lambda: _message_status(proxy, first_key), lambda status: status == 401, seconds=10) == 401
    if recreated_by == "user-new":
        created: Final = proxy.request(
            "POST",
            "/user/new",
            {"user_id": subject, "user_email": f"{subject}@example.com", "user_role": "internal_user"},
        )
        assert created.status_code == 200, created.text
    second_key: Final = _signed_in_key(route, ui_disabled, idp, tmp_path / "again", subject)

    assert [_message_status(proxy, first_key) for _ in range(4)] == [401] * 4
    assert provider.received() == ()
    _send_message(proxy, provider, second_key)


def _dashboard_session_key(gateway: Gateway, subject: str) -> str:
    session: Final = _start_lite_login(gateway)
    with _browser() as browser:
        page: Final = browser.get(
            _cli_link(gateway, session.login_id), cookies=_dashboard_cookies_the_user_delete_removes(gateway, subject)
        )
        done: Final = _complete_in_browser(browser, page, session.user_code)
    assert done.status_code == 200 and CLI_SUCCESS_PAGE_TITLE in done.text, f"{done.status_code} {done.text}"
    return _ready_key(gateway, session, subject=subject)


def _pkce_key(gateway: Gateway, subject: str, home: Path, team_id: str) -> str:
    home.mkdir()
    with _lite(gateway, home, ("login", "--pkce"), {}) as run:
        cookies: Final = _dashboard_cookies_the_user_delete_removes(gateway, subject)
        _approve_consent(gateway, _authorize_url(run), cookies, team_id)
        printed: Final = run.printed_once_exited()
    assert "Login successful!" in printed, printed
    return _stored_key(home)


def _browser_signed_in_key(route: str, gateway: Gateway, subject: str, home: Path, team: str) -> str:
    match route:
        case "dashboard-session":
            return _dashboard_session_key(gateway, subject)
        case _:
            return _pkce_key(gateway, subject, home, team)


@pytest.mark.parametrize("route", ("dashboard-session", "pkce"))
def test_a_browser_approved_login_key_stays_refused_once_its_user_is_deleted_and_created_again(
    gateway: Gateway, provider: SharedProvider, tmp_path: Path, route: str
) -> None:
    with gateway.scenario() as scenario:
        team: Final = scenario.team(models=[MESSAGE_MODEL])
        subject: Final = _subject_in_teams(gateway, scenario, (team,))
        first_key: Final = _browser_signed_in_key(route, gateway, subject, tmp_path / "first", team)
        _send_message(gateway, provider, first_key)

        deleted: Final = gateway.request("POST", "/user/delete", {"user_ids": [subject]})
        assert deleted.status_code == 200, deleted.text
        assert eventually(lambda: _message_status(gateway, first_key), lambda status: status == 401, seconds=10) == 401
        created: Final = gateway.request(
            "POST",
            "/user/new",
            {"user_id": subject, "user_email": f"{subject}@example.com", "user_role": "internal_user", "teams": [team]},
        )
        assert created.status_code == 200, created.text
        second_key: Final = _browser_signed_in_key(route, gateway, subject, tmp_path / "again", team)

        assert [_message_status(gateway, first_key) for _ in range(4)] == [401] * 4
        assert provider.received() == ()
        _send_message(gateway, provider, second_key)
