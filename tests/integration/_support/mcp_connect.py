import asyncio
import base64
import hashlib
import queue
import secrets
import uuid
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Final, Literal
from urllib.parse import parse_qs, urlsplit

import httpx
import httpx2
import jwt
from integration._support.asgi import asgi_server
from integration._support.client import JSON_OBJECT, Gateway, Scenario, string_value
from integration._support.mcp import McpPeer, register_mcp
from integration._support.oauth_server import AuthorizationServer, Consent, oauth_server
from integration._support.wire import Reply, Wire, wire_server
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent
from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.types import Receive, Scope, Send


@dataclass(frozen=True, slots=True)
class ProtectedServer:
    url: str
    alias: str
    identity: str
    consent: Consent
    issuer: AuthorizationServer = field(repr=False)
    executions: queue.SimpleQueue[str]

    @property
    def tool(self) -> str:
        return f"{self.alias}-add"


def _assert_removed(gateway: Gateway, alias: str) -> None:
    assert not gateway.rows('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE alias = %s', (alias,))


def _disconnect(gateway: Gateway, identity: str, subject: str) -> None:
    response: Final = gateway.request(
        "DELETE", f"/v1/mcp/server/{identity}/oauth-user-credential", params={"user_id": subject}
    )
    assert response.status_code == 200
    assert not gateway.rows('SELECT 1 FROM "LiteLLM_MCPUserCredentials" WHERE server_id = %s', (identity,))


def protected_server(
    scenario: Scenario,
    subject: str,
    *,
    registration: Literal["preconfigured", "dynamic"] = "preconfigured",
) -> ProtectedServer:
    alias: Final = "connect" + uuid.uuid4().hex[:10]
    base: Final = str(scenario.gateway.client.base_url).rstrip("/")
    dynamic: Final = registration == "dynamic"
    consent: Final = (
        Consent(None, f"{base}/callback", subject, secret=None)
        if dynamic
        else Consent(alias, f"{base}/callback", subject)
    )
    executions: Final[queue.SimpleQueue[str]] = queue.SimpleQueue()
    service: Final = MCPServer(alias)

    def add(a: int, b: int) -> str:
        executions.put(alias)
        return f"{alias}: {a + b}"

    service.add_tool(add)
    app: Final = service.streamable_http_app(stateless_http=True, json_response=True)
    issuer: Final = scenario.cleanups.enter_context(oauth_server(consent=consent))

    async def protected(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            scheme, _, token = Headers(scope=scope).get("authorization", "").partition(" ")
            with issuer.lock:
                grant: Final = issuer.access_tokens.get(token)
                expected_client_id: Final = (
                    consent.client_id
                    if consent.client_id is not None
                    else next(iter(issuer.clients))
                    if len(issuer.clients) == 1
                    else None
                )
                allowed: Final = (
                    scheme == "Bearer"
                    and expected_client_id is not None
                    and len(issuer.access_tokens) == 1
                    and token not in issuer.revoked
                    and grant
                    == {
                        "client_id": expected_client_id,
                        "subject": subject,
                        "scope": "tools.call",
                        "grant": "authorization_code",
                    }
                )
            if not allowed:
                await Response(status_code=401)(scope, receive, send)
                return
        await app(scope, receive, send)

    url: Final = scenario.cleanups.enter_context(asgi_server(protected))
    scenario.cleanups.callback(_assert_removed, scenario.gateway, alias)
    credentials: Final[dict[str, object]] = (
        {"scopes": ["tools.call"], "token_endpoint_auth_method": consent.auth_method}
        if dynamic
        else {
            "client_id": alias,
            "client_secret": consent.secret,
            "scopes": ["tools.call"],
            "token_endpoint_auth_method": consent.auth_method,
        }
    )
    identity: Final = register_mcp(
        scenario,
        McpPeer(url + "/mcp", queue.Queue()),
        alias,
        issuer=issuer.issuer,
        authorization_url=issuer.issuer + "/authorize",
        token_url=issuer.issuer + "/token",
        **({"registration_url": issuer.issuer + "/register"} if dynamic else {}),
        auth_type="oauth2",
        oauth2_flow="authorization_code",
        credentials=credentials,
    )
    scenario.cleanups.callback(_disconnect, scenario.gateway, identity, subject)
    return ProtectedServer(url, alias, identity, consent, issuer, executions)


@dataclass(frozen=True, slots=True)
class Authorization:
    client_id: str
    redirect_uri: str
    client_secret: str | None = field(default=None, repr=False)
    verifier: str = field(default_factory=lambda: secrets.token_urlsafe(48), repr=False)
    state: str = field(default_factory=lambda: secrets.token_urlsafe(24), repr=False)

    def _params(self, **extra: str) -> dict[str, str]:
        digest: Final = hashlib.sha256(self.verifier.encode()).digest()
        return {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "response_type": "code",
            "state": self.state,
            "code_challenge": base64.urlsafe_b64encode(digest).rstrip(b"=").decode(),
            "code_challenge_method": "S256",
            **extra,
        }

    def url(self, endpoint: str, **extra: str) -> httpx.URL:
        return httpx.URL(endpoint).copy_merge_params(self._params(**extra))

    def start(self, client: httpx.Client, endpoint: str, **extra: str) -> httpx.Response:
        return client.get(endpoint, params=self._params(**extra))

    def exchange(self, client: httpx.Client, endpoint: str, callback: str) -> str:
        response: Final = self.redeem(client, endpoint, callback, verifier=self.verifier)
        assert response.status_code == 200
        return string_value(JSON_OBJECT.validate_json(response.content)["access_token"])

    def redeem(self, client: httpx.Client, endpoint: str, callback: str, *, verifier: str) -> httpx.Response:
        assert callback.partition("?")[0] == self.redirect_uri
        params: Final = parse_qs(urlsplit(callback).query, keep_blank_values=True)
        assert set(params) == {"state", "code"}
        assert params["state"] == [self.state]
        (code,) = params["code"]
        assert code
        payload: Final[dict[str, str]] = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": verifier,
        }
        if self.client_secret is not None:
            payload["client_secret"] = self.client_secret
        return client.post(endpoint, data=payload)


@dataclass(frozen=True, slots=True)
class Desktop:
    listener: Wire
    authorization: Authorization
    authorize_url: str
    token_url: str

    def exchange(self) -> str:
        (callback,) = self.listener.drain()
        assert callback.method == "GET"
        with httpx.Client(trust_env=False) as client:
            return self.authorization.exchange(client, self.token_url, self.listener.url + callback.target)


@contextmanager
def desktop(base: str, *, alias: str | None = None) -> Generator[Desktop]:
    resource_path: Final = "/mcp" if alias is None else f"/mcp/{alias}"
    with wire_server(lambda _: Reply(), port=None) as listener, httpx.Client(trust_env=False) as client:
        resource: Final = JSON_OBJECT.validate_json(
            client.get(base + "/.well-known/oauth-protected-resource" + resource_path).raise_for_status().content
        )
        assert resource["resource"] == base + resource_path
        assert resource["authorization_servers"] == [base + "/mcp"]
        metadata: Final = JSON_OBJECT.validate_json(
            client.get(base + "/.well-known/oauth-authorization-server/mcp").raise_for_status().content
        )
        assert metadata["issuer"] == base + "/mcp"
        assert string_value(metadata["registration_endpoint"]) == base + "/register"
        assert string_value(metadata["authorization_endpoint"]) == base + "/authorize/mcp-session"
        assert string_value(metadata["token_endpoint"]) == base + "/token"
        redirect: Final = listener.url + "/callback"
        registered: Final = client.post(
            string_value(metadata["registration_endpoint"]),
            json={
                "client_name": "integration",
                "redirect_uris": [redirect],
            },
        )
        assert registered.status_code in (200, 201)
        authorization: Final = Authorization(
            string_value(JSON_OBJECT.validate_json(registered.content)["client_id"]), redirect
        )
        yield Desktop(
            listener,
            authorization,
            string_value(metadata["authorization_endpoint"]),
            string_value(metadata["token_endpoint"]),
        )


@asynccontextmanager
async def sdk(base: str, session_token: str) -> AsyncGenerator[ClientSession]:

    client: Final = httpx2.AsyncClient(headers={"Authorization": f"Bearer {session_token}"}, trust_env=False)
    async with asyncio.timeout(15), client, streamable_http_client(base + "/mcp", http_client=client) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            yield session
    assert client.is_closed


@dataclass(frozen=True, slots=True)
class SessionCall:
    tools: tuple[str, ...]
    is_error: bool
    text: str


async def invoke_add(base: str, session_token: str, tool: str) -> SessionCall:
    async with sdk(base, session_token) as session:
        listing: Final = await session.list_tools()
        tools: Final = tuple(item.name for item in listing.tools)
        result: Final = await session.call_tool(tool, {"a": 20, "b": 22})
        (content,) = result.content
        assert isinstance(content, TextContent)
        return SessionCall(tools, bool(result.is_error), content.text)


async def call_add(base: str, session_token: str, tool: str) -> str:
    outcome: Final = await invoke_add(base, session_token, tool)
    assert outcome.tools.count(tool) == 1
    assert not outcome.is_error
    return outcome.text


@dataclass(frozen=True, slots=True)
class Member:
    identity: str
    email: str
    password: str = field(repr=False)


def create_member(scenario: Scenario) -> Member:
    from integration._support.database import write_rows

    from litellm.proxy.utils import hash_password

    email: Final = f"member-{uuid.uuid4().hex}@example.invalid"
    user: Final = scenario.user(user_role="internal_user", user_email=email)
    password: Final = "Test-only-1!" + secrets.token_urlsafe(16)
    write_rows(
        'UPDATE "LiteLLM_UserTable" SET password = %s, last_breach_check_at = NOW() WHERE user_id = %s',
        (hash_password(password), user),
        database_url=scenario.gateway.database_url,
    )
    return Member(user, email, password)


def login_member(scenario: Scenario, browser: httpx.Client) -> str:
    member: Final = create_member(scenario)
    login: Final = browser.post("/login", data={"username": member.email, "password": member.password})
    assert login.status_code in (200, 303)
    claims: Final = jwt.decode(browser.cookies["token"], scenario.gateway.key, algorithms=["HS256"])
    assert claims["user_id"] == member.identity
    return member.identity
