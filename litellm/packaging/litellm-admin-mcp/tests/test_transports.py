import asyncio
from contextlib import asynccontextmanager
import json
import os
import subprocess
import sys
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from aiohttp import web
from aiohttp.test_utils import TestServer
import httpx2
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.auth import OAuthClientProvider
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import AuthorizationCodeResult, OAuthClientMetadata
import uvicorn

from conftest import SignInGateway, data
from litellm_admin_mcp.config import Config
from litellm_admin_mcp.gateway import Gateway, HELPERS
from litellm_admin_mcp.server import MISCONFIGURED, TOKEN_REQUEST_LIMIT, create_http_app
from litellm_admin_mcp.signin import DiscoveryElsewhere, discover


GATEWAY = "https://gateway.example.com"


@asynccontextmanager
async def serve(app):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", access_log=False))
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(10):
            while not server.started:
                if task.done():
                    await task
                await asyncio.sleep(.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


@pytest.mark.parametrize("schema_mode", ["full", "discovery"])
async def test_streamable_http_rejects_anonymous_and_keeps_callers_separate(stub, schema_mode):
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(stub.handle)) as upstream:
        app = create_http_app(Gateway(Config("https://gateway.example.com", schema_mode=schema_mode), upstream))
        async with serve(app) as base:
            async with httpx2.AsyncClient() as anonymous:
                assert (await anonymous.get(base + "/healthz")).status_code == 200
                assert (await anonymous.post(base + "/mcp", json={})).status_code == 401
                assert (await anonymous.post(base + "/mcp", json={}, headers={"Authorization": "Bearer " + "invalid"})).status_code == 401
            for credential in ("alice-admin", "bob-admin"):
                async with httpx2.AsyncClient(headers={"Authorization": "Bearer " + credential}) as client:
                    async with streamable_http_client(base + "/mcp", http_client=client) as (read, write):
                        async with ClientSession(read, write) as session:
                            await session.initialize()
                            assert "create_key" in {t.name for t in (await session.list_tools()).tools}
                            result = data(await session.call_tool("create_key", {"body": {"key_alias": credential}}))
                            assert result["key"] == "sk-" + "created-for-[credential redacted]"
                            if credential == "alice-admin":
                                stub.keys = [{"metadata": "x" * 25000}]
                                saved = data(await session.call_tool("list_keys", {}))
                                assert data(await session.call_tool("read_admin_result", saved["full_read"])) == {"keys": stub.keys}
                            else:
                                assert (await session.call_tool("read_admin_result", saved["full_read"])).is_error
    assert [r.headers["Authorization"] for r in stub.writes] == ["Bearer " + "alice-admin", "Bearer " + "bob-admin"]


class MemoryTokens:
    def __init__(self):
        self.tokens = self.client_info = None

    async def get_tokens(self):
        return self.tokens

    async def set_tokens(self, tokens):
        self.tokens = tokens

    async def get_client_info(self):
        return self.client_info

    async def set_client_info(self, client_info):
        self.client_info = client_info


async def test_http_client_given_only_the_url_signs_in_through_the_gateway():
    gateway = SignInGateway()
    to_gateway = {GATEWAY: httpx2.MockTransport(gateway.handle)}
    returned = asyncio.get_running_loop().create_future()

    async def browse(url):
        async with httpx2.AsyncClient(mounts=to_gateway) as browser:
            forwarded = await browser.get(url)
            approved = await browser.get(forwarded.headers["location"])
        returned.set_result(parse_qs(urlsplit(approved.headers["location"]).query))

    async def callback():
        params = await returned
        return AuthorizationCodeResult(code=params["code"][0], state=params["state"][0])

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handle)) as upstream:
        async with serve(create_http_app(Gateway(Config(GATEWAY), upstream), sign_in=True)) as base:
            auth = OAuthClientProvider(base + "/mcp", OAuthClientMetadata(
                redirect_uris=["http://127.0.0.1:1/callback"], token_endpoint_auth_method="none"), MemoryTokens(), browse, callback)
            async with httpx2.AsyncClient(auth=auth, mounts=to_gateway) as client:
                async with streamable_http_client(base + "/mcp", http_client=client) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        assert "create_key" in {t.name for t in (await session.list_tools()).tools}
                        created = data(await session.call_tool("create_key", {"body": {"key_alias": "signed-in"}}))
    assert created["key_alias"] == "signed-in"
    assert [r.headers["Authorization"] for r in gateway.writes] == ["Bearer " + "signed-in-admin-1"]


async def test_sign_in_documents_and_challenge_name_the_public_url():
    gateway, public = SignInGateway(), "https://admin-mcp.example.com"
    sign_in_grants = ["authorization_code", "refresh_token"]
    gateway.contract = {"response_types_supported": ["code"],
                        "grant_types_supported": [*sign_in_grants, "urn:ietf:params:oauth:grant-type:token-exchange"],
                        "token_endpoint_auth_methods_supported": ["none"], "revocation_endpoint_auth_methods_supported": ["none"]}
    config = Config(GATEWAY, public_url=public)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handle)) as upstream:
        async with serve(create_http_app(Gateway(config, upstream), sign_in=True)) as base, httpx2.AsyncClient() as anonymous:
            challenged = await anonymous.post(base + "/mcp", json={})
            assert challenged.status_code == 401
            assert challenged.headers["www-authenticate"] == (
                f'Bearer resource_metadata="{public}/.well-known/oauth-protected-resource/mcp"')
            for path in ("/.well-known/oauth-protected-resource/mcp", "/.well-known/oauth-protected-resource"):
                assert (await anonymous.get(base + path)).json() == {
                    "resource": public + "/mcp", "authorization_servers": [public], "bearer_methods_supported": ["header"]}
            assert (await anonymous.get(base + "/.well-known/oauth-authorization-server")).json() == {
                "issuer": public, "authorization_endpoint": public + "/authorize", "token_endpoint": public + "/token",
                "registration_endpoint": GATEWAY + "/register", "revocation_endpoint": GATEWAY + "/revoke",
                **gateway.contract, "grant_types_supported": sign_in_grants, "code_challenge_methods_supported": ["S256"]}
            redirected = await anonymous.get(base + "/authorize?client_id=c&state=s&resource=" + quote(public + "/mcp", safe=""))
            assert (redirected.status_code, redirected.headers["cache-control"]) == (302, "no-store")
            assert redirected.headers["location"] == GATEWAY + "/authorize?" + urlencode(
                {"client_id": "c", "state": "s", "resource": GATEWAY})
            registered = await anonymous.post(base + "/register", json={"redirect_uris": ["http://127.0.0.1:1/callback"]})
            assert (registered.status_code, registered.headers["location"]) == (307, GATEWAY + "/register")
        async with serve(create_http_app(Gateway(config, upstream))) as base, httpx2.AsyncClient() as anonymous:
            embedded = await anonymous.get(base + "/.well-known/oauth-protected-resource/mcp")
            assert (embedded.status_code, embedded.headers["www-authenticate"]) == (401, "Bearer")


async def test_gateway_without_browser_sign_in_still_serves_bearer_clients(stub):
    def handle(request):
        if request.url.path == "/.well-known/litellm-cli-auth":
            return httpx2.Response(404, json={})
        return stub.handle(request)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as upstream:
        async with serve(create_http_app(Gateway(Config(GATEWAY), upstream), sign_in=True)) as base:
            async with httpx2.AsyncClient() as anonymous:
                unavailable = await anonymous.get(base + "/.well-known/oauth-authorization-server")
                registration = await anonymous.post(base + "/register", json={"redirect_uris": ["http://127.0.0.1:1/callback"]})
            hint = {"error": "This gateway does not offer browser sign-in; upgrade LiteLLM or send a gateway key as the "
                             "Authorization bearer header."}
            assert (unavailable.status_code, unavailable.headers["cache-control"], unavailable.json()) == (404, "no-store", hint)
            assert (registration.status_code, registration.json()) == (503, hint)
            async with httpx2.AsyncClient(headers={"Authorization": "Bearer " + "alice-admin"}) as client:
                async with streamable_http_client(base + "/mcp", http_client=client) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        assert "create_key" in {t.name for t in (await session.list_tools()).tools}


async def test_misconfigured_sign_in_names_no_gateway_address_to_anonymous_callers(caplog):
    gateway = SignInGateway()
    gateway.contract = {"issuer": "https://internal-gateway.example.com"}
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handle)) as upstream:
        async with serve(create_http_app(Gateway(Config(GATEWAY), upstream), sign_in=True)) as base, httpx2.AsyncClient() as anonymous:
            metadata = await anonymous.get(base + "/.well-known/oauth-authorization-server")
            registration = await anonymous.post(base + "/register", json={})
        with pytest.raises(DiscoveryElsewhere) as elsewhere:
            await discover(upstream, Config(GATEWAY).base_url, "send a key")
    assert (metadata.status_code, registration.status_code) == (404, 502)
    assert metadata.json() == registration.json() == {"error": MISCONFIGURED}
    assert caplog.messages == [str(elsewhere.value)] * 2


async def test_connector_reached_by_a_name_it_does_not_serve_refuses_before_sign_in():
    gateway = SignInGateway()
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(gateway.handle)) as upstream:
        async with serve(create_http_app(Gateway(Config(GATEWAY), upstream), sign_in=True)) as base, httpx2.AsyncClient(
                headers={"Host": "admin-mcp.lan:8080"}) as lan:
            answers = [await lan.get(base + "/.well-known/oauth-protected-resource/mcp"),
                       await lan.get(base + "/.well-known/oauth-authorization-server"),
                       await lan.get(base + "/authorize?client_id=c&state=s"),
                       await lan.post(base + "/token", data={"grant_type": "refresh_token", "refresh_token": "r"}),
                       await lan.post(base + "/register", json={}),
                       await lan.post(base + "/mcp", json={})]
            health = await lan.get(base + "/healthz")
    assert [answer.status_code for answer in answers] == [421] * 6
    assert health.status_code == 200
    assert gateway.requests == []


async def test_embedded_app_answers_a_name_or_origin_it_does_not_serve_as_before(stub):
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(stub.handle)) as upstream:
        async with serve(create_http_app(Gateway(Config(GATEWAY), upstream))) as base, httpx2.AsyncClient() as anonymous:
            answers = [await anonymous.post(base + "/mcp", json={}, headers={"Host": "gateway.example.com"}),
                       await anonymous.post(base + "/mcp", json={}, headers={"Origin": "https://elsewhere.example.com"})]
    assert [(answer.status_code, answer.headers["www-authenticate"]) for answer in answers] == [(401, "Bearer")] * 2


async def test_token_relay_renews_a_sign_in_without_other_callers_cookies():
    gateway = SignInGateway()
    gateway.refresh_tokens.update({"refresh-0": "client-1", "refresh-unreachable": "client-1"})

    def handle(request):
        if request.url.path == "/token" and b"unreachable" in request.content:
            raise httpx2.ConnectError("connection refused")
        if request.url.path == "/token" and b"busy" in request.content:
            return httpx2.Response(429, json={"error": "slow_down"}, headers={"Retry-After": "30", "Pragma": "no-cache"})
        return gateway.handle(request)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as upstream:
        upstream.cookies.set("session", "another-callers-session", domain="gateway.example.com")
        async with serve(create_http_app(Gateway(Config(GATEWAY), upstream), sign_in=True)) as base, httpx2.AsyncClient() as client:
            def renew(refresh_token):
                return client.post(base + "/token", data={"grant_type": "refresh_token", "refresh_token": refresh_token,
                                                          "client_id": "client-1", "resource": base + "/mcp"})
            renewed, unreachable, busy = await renew("refresh-0"), await renew("refresh-unreachable"), await renew("busy")
            oversized = await client.post(base + "/token", content=b"x" * (TOKEN_REQUEST_LIMIT + 1))
            exchanged = await client.post(base + "/token", data={
                "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange", "subject_token": "signed-in-admin-1",
                "subject_token_type": "urn:ietf:params:oauth:token-type:access_token"})
    assert (renewed.status_code, renewed.json()["access_token"]) == (200, "signed-in-admin-1")
    assert unreachable.status_code == 504
    assert (busy.status_code, busy.headers["retry-after"], busy.headers["pragma"]) == (429, "30", "no-cache")
    assert oversized.status_code == 413
    assert (exchanged.status_code, exchanged.json()) == (400, {"error": "unsupported_grant_type"})
    relayed = [r for r in gateway.requests if r.url.path == "/token"]
    assert len(relayed) == 1
    assert "another-callers-session" not in relayed[0].headers.get("cookie", "")


async def test_packaged_stdio_process_uses_only_explicit_gateway_credential(stub, monkeypatch):
    async def handler(request):
        body = await request.read()
        incoming = httpx2.Request(request.method, "https://gateway.example.com" + str(request.rel_url),
                                  headers=dict(request.headers), content=body)
        result = stub.handle(incoming)
        return web.Response(status=result.status_code, body=result.content, content_type="application/json")
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    monkeypatch.setenv("SLACK_BOT_TOKEN", "unrelated-slack-secret")
    async with TestServer(app) as gateway:
        params = StdioServerParameters(command=sys.executable, args=["-m", "litellm_admin_mcp"], env={
            "LITELLM_BASE_URL": str(gateway.make_url("/")).rstrip("/"), "LITELLM_API_KEY": "alice-admin",
            "LITELLM_ADMIN_TOOLS": "list_keys,create_key",
        })
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                assert {t.name for t in (await session.list_tools()).tools} == {"list_keys", "create_key"} | HELPERS.keys()
                created = data(await session.call_tool("create_key", {"body": {"key_alias": "stdio"}}))
                assert created["key_alias"] == "stdio"
                stub.keys = [{"metadata": "x" * 25000}]
                saved = data(await session.call_tool("list_keys", {}))
                assert data(await session.call_tool("read_admin_result", saved["full_read"])) == {"keys": stub.keys}
    assert len(stub.writes) == 1
    assert "unrelated-slack-secret" not in json.dumps([dict(r.headers) for r in stub.requests])


def test_stdio_start_with_a_malformed_key_says_why():
    started = subprocess.run([sys.executable, "-m", "litellm_admin_mcp"], capture_output=True, text=True, timeout=30, env={
        **os.environ, "LITELLM_BASE_URL": "https://gateway.example.com", "LITELLM_API_KEY": "pasted with spaces"})
    assert started.returncode == 1
    assert "A LiteLLM bearer credential is required." in started.stderr
    assert "pasted with spaces" not in started.stderr
