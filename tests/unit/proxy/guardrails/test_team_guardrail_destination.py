import socket
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_endpoints import RegisterGuardrailRequest, register_guardrail
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler

pytestmark = pytest.mark.usefixtures("row_stores")

PUBLIC_IP: Final = "93.184.216.34"
CALLBACK_URL: Final = "https://callback.example.com"


def _addresses(address: str):
    family: Final = socket.AF_INET6 if ":" in address else socket.AF_INET
    return [(family, socket.SOCK_STREAM, 6, "", (address, 0))]


@pytest.fixture
def dns(monkeypatch):
    """Resolve `callback.example.com` to whatever the test sets; IP literals resolve to themselves."""
    names: dict[str, str | None] = {"callback.example.com": PUBLIC_IP}

    def getaddrinfo(host, port, *args, **kwargs):
        address: Final = names.get(host, host)
        if address is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return _addresses(address)

    monkeypatch.setattr("litellm.litellm_core_utils.url_utils.socket.getaddrinfo", getaddrinfo)
    return names


@pytest.fixture(autouse=True)
def url_settings(monkeypatch, mocker):
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])
    monkeypatch.setattr(litellm, "callbacks", [])
    mocker.patch("litellm.proxy.proxy_server.general_settings", {})


def _register_request(api_base: str) -> RegisterGuardrailRequest:
    return RegisterGuardrailRequest(
        guardrail_name="n",
        litellm_params={"guardrail": "generic_guardrail_api", "mode": "pre_call", "api_base": api_base},
    )


def _prisma(mocker):
    prisma = mocker.Mock()
    prisma.db.litellm_guardrailstable.find_unique = AsyncMock(return_value=None)
    prisma.db.litellm_guardrailstable.create = AsyncMock(
        return_value=mocker.Mock(guardrail_id="g", guardrail_name="n", status="pending_review", submitted_at=None)
    )
    mocker.patch("litellm.proxy.proxy_server.prisma_client", prisma)
    return prisma


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "api_base",
    ["http://127.0.0.1:8080/hook", "http://169.254.169.254/latest", "http://10.0.0.5/hook", "http://[::1]:9000/"],
    ids=["loopback", "link-local", "private", "ipv6-loopback"],
)
async def test_register_refuses_a_callback_url_that_resolves_to_the_proxy_network(mocker, dns, api_base):
    prisma = _prisma(mocker)

    with pytest.raises(HTTPException) as refused:
        await register_guardrail(_register_request(api_base), UserAPIKeyAuth(user_id="u", team_id="team-a"))

    assert refused.value.status_code == 400
    assert "URL targets a blocked address" in refused.value.detail
    assert prisma.db.litellm_guardrailstable.create.await_count == 0


@pytest.mark.asyncio
async def test_register_refuses_a_callback_name_that_resolves_to_a_private_address(mocker, dns):
    dns["callback.example.com"] = "10.0.0.5"
    _prisma(mocker)

    with pytest.raises(HTTPException) as refused:
        await register_guardrail(_register_request(CALLBACK_URL), UserAPIKeyAuth(user_id="u", team_id="team-a"))

    assert refused.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("validation", "allowed_hosts"),
    [(True, ["10.0.0.5"]), (False, [])],
    ids=["allowlisted-host", "validation-off"],
)
async def test_register_accepts_a_private_callback_when_the_operator_allows_it(
    mocker, monkeypatch, dns, validation, allowed_hosts
):
    monkeypatch.setattr(litellm, "user_url_validation", validation)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", allowed_hosts)
    _prisma(mocker)

    result = await register_guardrail(
        _register_request("http://10.0.0.5/hook"), UserAPIKeyAuth(user_id="u", team_id="team-a")
    )

    assert result.status == "pending_review"


def _guardrail_row(team_id: str | None, api_base: str = CALLBACK_URL, **params: object) -> dict[str, object]:
    row: dict[str, object] = {
        "guardrail_id": "g-1",
        "guardrail_name": "g-1",
        "litellm_params": {
            "guardrail": "generic_guardrail_api",
            "mode": "pre_call",
            "api_base": api_base,
            "default_on": True,
            **params,
        },
        "guardrail_info": {},
    }
    if team_id is not None:
        row["team_id"] = team_id
    return row


def _callback_calling(handler: InMemoryGuardrailHandler, respond):
    callback = handler.guardrail_id_to_custom_guardrail["g-1"]
    callback.async_handler = AsyncHTTPHandler(
        client=httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True)
    )
    return callback


async def _call(callback) -> None:
    try:
        await callback.apply_guardrail(inputs={"texts": ["CHECKED_BODY"]}, request_data={}, input_type="request")
    except Exception:  # noqa: BLE001
        pass


def _recording_upstream(seen: list[httpx.Request], redirect_to: str | None = None):
    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if redirect_to is not None and len(seen) == 1:
            return httpx.Response(302, headers={"location": redirect_to})
        return httpx.Response(200, json={"action": "NONE"})

    return respond


@pytest.mark.asyncio
@pytest.mark.parametrize("api_base", ["http://169.254.169.254", "http://127.0.0.1:9000", "http://[::1]:9000"])
async def test_a_team_guardrail_is_not_called_at_an_address_on_the_proxy_network(dns, api_base):
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", api_base), source="db")
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert seen == []


@pytest.mark.asyncio
async def test_a_team_guardrail_is_not_called_once_its_name_resolves_to_a_private_address(dns):
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a"), source="db")
    seen: list[httpx.Request] = []
    callback = _callback_calling(handler, _recording_upstream(seen))
    await _call(callback)
    assert len(seen) == 1

    dns["callback.example.com"] = "10.0.0.5"
    await _call(callback)

    assert len(seen) == 1


@pytest.mark.asyncio
async def test_a_team_guardrail_is_called_at_its_validated_public_address(dns):
    dns["callback.example.com"] = PUBLIC_IP
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", "http://callback.example.com"), source="db")
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert [(request.url.host, request.headers["host"]) for request in seen] == [(PUBLIC_IP, "callback.example.com")]


@pytest.mark.asyncio
async def test_a_team_guardrail_does_not_follow_a_redirect_to_the_proxy_network(dns):
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", f"http://{PUBLIC_IP}"), source="db")
    seen: list[httpx.Request] = []
    upstream = _recording_upstream(seen, redirect_to="http://169.254.169.254/latest")

    await _call(_callback_calling(handler, upstream))

    assert [request.url.host for request in seen] == [PUBLIC_IP]


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, "team-a"], ids=["admin-created", "team-submitted"])
async def test_validation_off_calls_a_private_address_for_every_guardrail(monkeypatch, dns, team_id):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(
        guardrail=_guardrail_row(team_id, "http://127.0.0.1:9000"), source="db" if team_id else "config"
    )
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert [request.url.host for request in seen] == ["127.0.0.1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "source"),
    [(None, "db"), ("team-a", "config")],
    ids=["admin-created", "config-file"],
)
async def test_a_guardrail_not_submitted_by_a_team_is_called_where_it_is_configured(dns, team_id, source):
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row(team_id, "http://127.0.0.1:9000"), source=source)
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert [request.url.host for request in seen] == ["127.0.0.1"]


@pytest.mark.asyncio
async def test_a_team_guardrail_applied_to_all_teams_is_still_checked(mocker, dns):
    mocker.patch("litellm.proxy.proxy_server.general_settings", {"team_guardrails_apply_to_all_teams": True})
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", "http://169.254.169.254"), source="db")
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert seen == []


@pytest.mark.asyncio
async def test_a_guardrail_whose_database_row_loses_its_team_is_called_where_it_is_configured(dns):
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", "http://127.0.0.1:9000"), source="db")
    seen: list[httpx.Request] = []
    callback = _callback_calling(handler, _recording_upstream(seen))
    await _call(callback)
    assert seen == []

    handler.sync_guardrail_from_db(_guardrail_row(None, "http://127.0.0.1:9000"))
    await _call(callback)

    assert [request.url.host for request in seen] == ["127.0.0.1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("fallback", "passes"), [("fail_open", True), ("fail_closed", False)])
async def test_a_team_guardrail_whose_name_does_not_resolve_follows_its_unreachable_fallback(dns, fallback, passes):
    dns["callback.example.com"] = None
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", unreachable_fallback=fallback), source="db")
    callback = _callback_calling(handler, _recording_upstream([]))

    try:
        await callback.apply_guardrail(inputs={"texts": ["CHECKED_BODY"]}, request_data={}, input_type="request")
        passed = True
    except Exception:  # noqa: BLE001
        passed = False

    assert passed is passes


@pytest.mark.asyncio
async def test_a_team_guardrail_over_unverified_https_keeps_its_server_name(monkeypatch, dns):
    monkeypatch.delenv("SSL_VERIFY", raising=False)
    monkeypatch.setattr(litellm, "ssl_verify", False)
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a"), source="db")
    seen: list[httpx.Request] = []
    callback = _callback_calling(handler, _recording_upstream(seen))
    callback.async_handler.timeout = httpx.Timeout(30.0)

    await _call(callback)

    assert [(r.url.host, r.headers["host"], r.extensions.get("sni_hostname")) for r in seen] == [
        (PUBLIC_IP, "callback.example.com", "callback.example.com")
    ]
    assert seen[0].extensions["timeout"]["read"] == 30.0


@pytest.mark.asyncio
async def test_a_team_guardrail_sends_one_host_header_when_its_headers_name_one(dns):
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(
        guardrail=_guardrail_row("team-a", "http://callback.example.com/check", headers={"host": "ingress.corp"}),
        source="db",
    )
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert [[v for k, v in r.headers.multi_items() if k.lower() == "host"] for r in seen] == [["ingress.corp"]]


@pytest.mark.asyncio
async def test_a_team_guardrail_on_an_internationalized_name_sends_its_punycode_host(dns):
    dns["bücher.example"] = PUBLIC_IP
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", "http://bücher.example/check"), source="db")
    seen: list[httpx.Request] = []

    await _call(_callback_calling(handler, _recording_upstream(seen)))

    assert [(r.url.host, r.headers["host"]) for r in seen] == [(PUBLIC_IP, "xn--bcher-kva.example")]


@pytest.mark.asyncio
@pytest.mark.parametrize(("fallback", "passes"), [("fail_open", True), ("fail_closed", False)])
async def test_a_slow_callback_address_lookup_follows_the_unreachable_fallback(monkeypatch, dns, fallback, passes):
    import time

    from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api import generic_guardrail_api

    def slow_validate(url: str) -> tuple[str, str]:
        time.sleep(1)
        return url, "callback.example.com"

    monkeypatch.setattr(generic_guardrail_api, "validate_url", slow_validate)
    handler = InMemoryGuardrailHandler()
    handler.initialize_guardrail(guardrail=_guardrail_row("team-a", unreachable_fallback=fallback), source="db")
    seen: list[httpx.Request] = []
    callback = _callback_calling(handler, _recording_upstream(seen))
    callback.timeout = 0.05
    started = time.monotonic()

    try:
        await callback.apply_guardrail(inputs={"texts": ["CHECKED_BODY"]}, request_data={}, input_type="request")
        passed = True
    except Exception:  # noqa: BLE001
        passed = False

    assert (passed, seen) == (passes, [])
    assert time.monotonic() - started < 0.9
