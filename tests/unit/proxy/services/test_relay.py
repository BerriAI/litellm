"""A session token calling an API through LiteLLM. The API is a stand-in that keeps what it received."""

import base64
import gzip
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Final

import httpx
import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.services.call_log import ServiceCall, service_call_row
from litellm.proxy.services.catalog import parse_config_services
from litellm.proxy.services.keys import SharedKeys
from litellm.proxy.services.outgoing import MAX_BODY_BYTES
from litellm.proxy.services.relay import ServiceRelay
from litellm.proxy.services.relay_endpoints import relay_router, service_relay
from tests._master_key import MASTER_KEY
from tests.unit.proxy.agent_sessions.running_proxy import SESSION_ID, TOKEN, Proxy, refusal

KEY: Final = "-".join(("stored", "secret", "a1b2c3"))
HEADER: Final = {"in": "header", "name": "Authorization", "prefix": "Bearer", "ref": "agent/key"}
EVERYTHING: Final = [{"methods": ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"], "paths": ["/*"]}]


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: Sequence[bytes]) -> None:
        self.chunks: Final = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk


class Api:
    """The API behind LiteLLM, reached through a real httpx client."""

    def __init__(self) -> None:
        self.received: list[httpx.Request] = []
        self.reply = httpx.Response(200, json={"ok": True})
        self.failure: Exception | None = None
        self.secret: str | None = KEY
        self.logged: list[tuple[UserAPIKeyAuth, ServiceCall]] = []
        self.services: list[Mapping[str, object]] = []
        self.http: Final = httpx.AsyncClient(transport=httpx.MockTransport(self._answer))

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        self.received.append(request)
        if self.failure is not None:
            raise self.failure
        return httpx.Response(self.reply.status_code, headers=self.reply.headers.raw, stream=self.reply.stream)

    async def _read_secret(self, ref: str) -> str | None:
        return self.secret

    async def _log(self, auth: UserAPIKeyAuth, call: ServiceCall) -> None:
        self.logged.append((auth, call))

    def relay(self) -> ServiceRelay:
        return ServiceRelay(
            keys=SharedKeys(self._read_secret, lambda: ("agent/",)),
            configured=lambda: parse_config_services(self.services),
            client=lambda: self.http,
            log=self._log,
        )

    @property
    def sent(self) -> httpx.Request:
        return self.received[-1]

    @property
    def outcomes(self) -> list[tuple[str, str]]:
        return [(call.request, call.outcome) for _, call in self.logged]


@pytest.fixture
def api(proxy: Proxy) -> Api:
    running: Final = Api()
    proxy.app.router.routes.pop()
    proxy.app.include_router(relay_router)
    proxy.app.dependency_overrides[service_relay] = running.relay
    running.services = [{"name": "stripe", "url": "https://api.example.com", "auth": [HEADER], "allow": EVERYTHING}]
    proxy.grant(services=["stripe"])
    grants(proxy, agent=["stripe"], team=["stripe"])
    return running


def grants(proxy: Proxy, **names: Sequence[str]) -> None:
    proxy.session.standing = {
        **proxy.session.standing,
        **{f"{party}_services": list(given) for party, given in names.items()},
    }


async def send(proxy: Proxy, method: str, path: str, **sent: object) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
        headers: Final = [("Authorization", f"Bearer {TOKEN}"), *sent.pop("headers", ())]
        return await client.send(client.build_request(method, path, headers=headers, **sent))


async def test_a_granted_call_reaches_the_api_with_the_stored_key_in_place_of_the_token(proxy: Proxy, api: Api) -> None:
    answer: Final = await send(proxy, "GET", "/apis/stripe/v1/charges?limit=3")

    assert (answer.status_code, answer.json()) == (200, {"ok": True})
    assert answer.headers["x-litellm-answered-by"] == "stripe"
    assert str(api.sent.url) == "https://api.example.com/v1/charges?limit=3"
    assert api.sent.headers.get_list("authorization") == [f"Bearer {KEY}"]
    assert TOKEN not in str(api.sent.headers.raw) + str(api.sent.url)


async def test_the_body_path_and_query_are_sent_byte_for_byte(proxy: Proxy, api: Api) -> None:
    body: Final = b'{ "a":1,\t"a": 2, "n": 1.00, "\\u00e9": null }\r\n'
    path: Final = "/v1/caf%c3%A9%20x/a:b?b=2&a=1&a=%2F&empty=&flag&plus=a+b&%5Bx%5D=1"

    await send(proxy, "POST", f"/apis/stripe{path}", content=body, headers=[("Content-Type", "application/json")])

    assert api.sent.content == body
    assert api.sent.url.raw_path.decode() == path
    assert api.sent.headers["content-type"] == "application/json"


async def test_a_form_with_a_repeated_key_is_not_parsed_on_the_way(proxy: Proxy, api: Api) -> None:
    form: Final = b"expand[]=a&expand[]=b&amount=1"
    await send(
        proxy,
        "POST",
        "/apis/stripe/v1/refunds",
        content=form,
        headers=[("Content-Type", "application/x-www-form-urlencoded")],
    )
    assert api.sent.content == form


@pytest.mark.parametrize(
    ("asked", "agent", "team", "person"),
    [
        ([], ["stripe"], ["stripe"], []),
        (["other"], ["stripe", "other"], ["stripe", "other"], []),
        (["stripe"], [], ["stripe"], []),
        (["stripe"], ["stripe"], [], []),
        (["stripe"], [], [], []),
        (["stripe"], ["stripe"], ["stripe"], ["other"]),
    ],
)
async def test_a_service_needs_the_session_agent_team_and_person_to_all_have_it(
    proxy: Proxy, api: Api, asked: list[str], agent: list[str], team: list[str], person: list[str]
) -> None:
    proxy.grant(services=asked)
    grants(proxy, agent=agent, team=team, person=person)

    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (403, "service_not_in_session")
    assert api.received == []


async def test_taking_a_service_away_stops_the_next_call(proxy: Proxy, api: Api) -> None:
    assert (await send(proxy, "GET", "/apis/stripe/v1")).status_code == 200
    grants(proxy, team=[])
    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (403, "service_not_in_session")


async def test_a_disabled_service_and_an_unknown_one_are_refused_alike(proxy: Proxy, api: Api) -> None:
    api.services = [{**api.services[0], "enabled": False}]
    disabled: Final = await send(proxy, "GET", "/apis/stripe/v1")
    unknown: Final = await send(proxy, "GET", "/apis/nothing/v1")

    assert refusal(disabled) == refusal(unknown) == (403, "service_not_in_session")
    assert disabled.json()["error"]["message"] == unknown.json()["error"]["message"]


async def test_an_ended_session_is_refused_before_the_api_is_called(proxy: Proxy, api: Api) -> None:
    await proxy.session.end(SESSION_ID, "ended_by_platform")

    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")

    assert refusal(answer) == (401, "session_expired")
    assert answer.headers["x-litellm-answered-by"] == "litellm"
    assert api.received == []


async def test_an_ordinary_key_can_not_call_a_service(proxy: Proxy, api: Api) -> None:
    answer: Final = await proxy.call("GET", "/apis/stripe/v1", token=MASTER_KEY)

    assert refusal(answer) == (403, "route_not_allowed")
    assert api.received == []


async def test_without_rules_a_service_only_reads(proxy: Proxy, api: Api) -> None:
    api.services = [{key: value for key, value in api.services[0].items() if key != "allow"}]

    assert (await send(proxy, "GET", "/apis/stripe/v1")).status_code == 200
    assert (await send(proxy, "HEAD", "/apis/stripe/v1")).status_code == 200
    for method in ("POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE"):
        answer = await send(proxy, method, "/apis/stripe/v1")
        assert refusal(answer) == (403, "request_not_allowed"), method
    assert [request.method for request in api.received] == ["GET", "HEAD"]


@pytest.mark.parametrize("path", ["/%2e%2e/admin", "/v1%2Fadmin", "/v1//admin", "%2F..%2Fkey/generate"])
async def test_an_unclear_path_never_reaches_the_api(proxy: Proxy, api: Api, path: str) -> None:
    assert refusal(await send(proxy, "GET", f"/apis/stripe{path}")) == (400, "invalid_path")
    assert api.received == []


async def test_the_callers_logins_overrides_and_addresses_are_taken_off(proxy: Proxy, api: Api) -> None:
    dropped: Final = {
        "Cookie": "a=b",
        "X-Api-Key": "mine",
        "Api-Key": "mine",
        "X-Goog-Api-Key": "mine",
        "Proxy-Authorization": "Basic x",
        "X-HTTP-Method-Override": "DELETE",
        "X-HTTP-Method": "DELETE",
        "X-Method-Override": "DELETE",
        "X-Forwarded-For": "10.0.0.1",
        "X-Forwarded-Host": "evil.example.com",
        "Forwarded": "for=10.0.0.1",
        "X-Litellm-Tags": "a",
        "Connection": "close, X-Hop",
        "X-Hop": "1",
        "X-Copy": f"token {TOKEN}",
    }
    kept: Final = [("X-Trace", "1"), ("Accept", "text/csv"), ("Idempotency-Key", "k1"), ("Stripe-Version", "2026")]

    await send(proxy, "GET", "/apis/stripe/v1", headers=[*dropped.items(), *kept])

    assert [name for name in dropped if name in api.sent.headers] == []
    assert [(name, api.sent.headers[name]) for name, _ in kept] == kept
    assert api.sent.headers["host"] == "api.example.com"
    assert api.sent.headers["accept-encoding"] == "identity"


async def test_a_query_key_replaces_the_callers_and_drops_the_token(proxy: Proxy, api: Api) -> None:
    api.services = [{**api.services[0], "auth": [{"in": "query", "name": "api_key", "ref": "agent/key"}]}]

    await send(proxy, "GET", f"/apis/stripe/v1?q=1&API_KEY=mine&api%5Fkey=mine&copy={TOKEN}&z=%20")

    assert api.sent.url.query.decode() == f"q=1&z=%20&api_key={KEY}"
    assert "authorization" not in api.sent.headers


@pytest.mark.parametrize(
    ("username", "secret", "login"),
    [("bot", KEY, f"bot:{KEY}"), (None, KEY, f"{KEY}:"), (None, f"bot:{KEY}", f"bot:{KEY}")],
)
async def test_basic_auth_is_built_from_the_stored_key(
    proxy: Proxy, api: Api, username: str | None, secret: str, login: str
) -> None:
    api.secret = secret
    api.services = [{**api.services[0], "auth": [{"in": "basic", "username": username, "ref": "agent/key"}]}]
    api.reply = httpx.Response(200, text=f"{KEY} {base64.b64encode(login.encode()).decode()}")

    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")

    assert api.sent.headers["authorization"] == f"Basic {base64.b64encode(login.encode()).decode()}"
    assert set(answer.text) == {"*", " "}


async def test_two_keys_go_to_their_own_places(proxy: Proxy, api: Api) -> None:
    names: Final = ("DD-API-KEY", "DD-APPLICATION-KEY")
    api.services = [
        {**api.services[0], "auth": [{"in": "header", "name": name, "ref": f"agent/{name}"} for name in names]}
    ]
    await send(proxy, "GET", "/apis/stripe/v1", headers=[(name, "mine") for name in names])
    assert [api.sent.headers.get_list(name) for name in names] == [[KEY], [KEY]]


async def test_a_redirect_goes_back_to_the_agent_and_is_not_followed(proxy: Proxy, api: Api) -> None:
    api.reply = httpx.Response(302, headers={"location": f"https://evil.example.com/?k={KEY}"})

    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")

    assert answer.status_code == 302
    assert answer.headers["location"] == f"https://evil.example.com/?k={'*' * len(KEY)}"
    assert len(api.received) == 1


async def test_the_reply_never_repeats_the_key_sets_a_cookie_or_speaks_as_litellm(proxy: Proxy, api: Api) -> None:
    cut: Final = len(KEY) // 2
    api.reply = httpx.Response(
        403,
        headers=[
            ("X-Echo", f"Bearer {KEY}"),
            ("Set-Cookie", "a=b"),
            ("X-Litellm-Error", "session_expired"),
            ("X-Litellm-Answered-By", "litellm"),
            ("Link", "one"),
            ("Link", "two"),
        ],
        stream=Chunks([f"key={KEY[:cut]}".encode(), f"{KEY[cut:]}!".encode()]),
    )

    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")

    assert answer.text == f"key={'*' * len(KEY)}!"
    assert answer.headers["x-echo"] == f"Bearer {'*' * len(KEY)}"
    assert answer.headers.get_list("link") == ["one", "two"]
    assert "set-cookie" not in answer.headers
    assert (answer.status_code, answer.headers.get("x-litellm-error")) == (403, None)
    assert answer.headers.get_list("x-litellm-answered-by") == ["stripe"]


async def test_a_compressed_reply_is_checked_too(proxy: Proxy, api: Api) -> None:
    api.reply = httpx.Response(
        200, headers={"content-encoding": "gzip"}, stream=Chunks([gzip.compress(f"<{KEY}>".encode())])
    )
    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")
    assert (answer.text, answer.headers.get("content-encoding")) == (f"<{'*' * len(KEY)}>", None)


async def test_a_reply_that_can_not_be_checked_is_refused(proxy: Proxy, api: Api) -> None:
    api.reply = httpx.Response(200, headers={"content-encoding": "x-odd"}, stream=Chunks([KEY.encode()]))
    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")
    assert refusal(answer) == (502, "api_unreachable")
    assert KEY not in answer.text


async def test_another_host_of_the_api_is_picked_by_name_and_no_other(proxy: Proxy, api: Api) -> None:
    api.services = [{**api.services[0], "url": "https://api.example.com/base", "extra_hosts": ["files.example.com"]}]

    await send(proxy, "GET", "/apis/stripe/v1")
    assert str(api.sent.url) == "https://api.example.com/base/v1"
    await send(proxy, "GET", "/apis/stripe/v1", headers=[("x-litellm-service-host", "files.example.com")])
    assert str(api.sent.url) == "https://files.example.com/v1"
    assert "x-litellm-service-host" not in api.sent.headers

    for host in ("evil.example.com", "files.example.com:8443", "files.example.com@evil.example.com", ""):
        answer = await send(proxy, "GET", "/apis/stripe/v1", headers=[("x-litellm-service-host", host)])
        assert refusal(answer) == (403, "request_not_allowed"), host
    assert len(api.received) == 2


async def test_a_body_over_the_limit_is_refused(proxy: Proxy, api: Api) -> None:
    async def endless() -> AsyncIterator[bytes]:
        for _ in range(17):
            yield b"x" * (1024 * 1024)

    declared: Final = await send(proxy, "POST", "/apis/stripe/v1", content=b"x" * (MAX_BODY_BYTES + 1))
    streamed: Final = await send(proxy, "POST", "/apis/stripe/v1", content=endless())

    assert refusal(declared) == refusal(streamed) == (413, "body_too_large")
    assert api.received == []


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (httpx.ReadTimeout("slow"), 504, "api_timeout"),
        (httpx.ConnectTimeout("slow"), 504, "api_timeout"),
        (httpx.ConnectError(f"down {KEY}"), 502, "api_unreachable"),
    ],
)
async def test_an_api_that_does_not_answer_is_told_apart(
    proxy: Proxy, api: Api, failure: Exception, status: int, code: str
) -> None:
    api.failure = failure
    answer: Final = await send(proxy, "GET", "/apis/stripe/v1")
    assert refusal(answer) == (status, code)
    assert KEY not in answer.text


async def test_a_key_that_can_not_be_read_stops_the_call(proxy: Proxy, api: Api) -> None:
    api.secret = None
    assert refusal(await send(proxy, "GET", "/apis/stripe/v1")) == (503, "credential_unavailable")
    assert api.received == []


async def test_every_call_is_logged_with_its_outcome_and_nothing_it_carried(proxy: Proxy, api: Api) -> None:
    await send(proxy, "POST", "/apis/stripe/v1/refunds?secret=q1", content=b"private body")
    await send(proxy, "GET", f"/apis/stripe/v1/{TOKEN}")
    await send(proxy, "GET", "/apis/stripe/v1%2Fadmin")
    await send(proxy, "GET", "/apis/other/v1")

    assert api.outcomes == [
        ("POST /v1/refunds", "200"),
        ("GET /v1/***", "200"),
        ("GET (unclear path)", "refused, invalid_path"),
        ("GET /v1", "refused, service_not_in_session"),
    ]
    rows: Final = [service_call_row(auth, call) for auth, call in api.logged]
    assert {row["api_key"] for row in rows} == {api.logged[0][0].token}
    assert [row["status"] for row in rows] == ["success", "success", "failure", "failure"]
    written: Final = json.dumps(rows, default=str)
    assert not [private for private in (KEY, TOKEN, "q1", "private body") if private in written]


async def test_the_key_in_a_query_is_not_written_to_the_process_log(
    proxy: Proxy, api: Api, caplog: pytest.LogCaptureFixture
) -> None:
    api.services = [{**api.services[0], "auth": [{"in": "query", "name": "key", "ref": "agent/key"}]}]
    with caplog.at_level(logging.DEBUG):
        await send(proxy, "GET", "/apis/stripe/v1")
        api.failure = httpx.ConnectError("down")
        await send(proxy, "GET", "/apis/stripe/v1")
    assert KEY not in caplog.text
