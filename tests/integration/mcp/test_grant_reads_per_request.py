import json
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final
from uuid import uuid4

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey, generate_private_key
from integration._support.client import Gateway, gateway_from_environment
from integration._support.database import read_rows, scratch_database, write_rows
from integration._support.database_relay import ExecutionCountingRelay, execution_counting_relay
from integration._support.mcp import McpPeer, mcp_peer, tool_calls
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.process import CONFIGURATION, owned_proxy
from integration._support.redis_process import owned_redis
from integration._support.wire import Reply, Request, wire_server
from pydantic import TypeAdapter

_DEFAULTS: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_GRANT_READS: Final = (b"mcp_auth_profiles", b'SELECT * FROM "LiteLLM_ObjectPermissionTable"')
_PLAIN: Final = "plain-stable"
_PROFILED: Final = "profiled-stable"
_AUDIENCE: Final = "litellm"
_SECRET_ENV: Final = "TEST_MACHINE_SECRET"
_SECRET: Final = "stub-machine"
_SESSION_PROTOCOL: Final = "2025-11-25"
_LISTEN_PROTOCOL: Final = "2026-07-28"
_ADVERTISED: Final = ("2024-11-05", "2025-03-26", "2025-06-18", _SESSION_PROTOCOL, _LISTEN_PROTOCOL)


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    peer: McpPeer
    issuer: AuthorizationServer
    relay: ExecutionCountingRelay
    database_url: str
    permission_id: str
    token: str
    plain_agent: tuple[str, str]

    def reaching_only_plain_servers(self) -> "_Rig":
        permission_id, token = self.plain_agent
        return replace(self, permission_id=permission_id, token=token)

    def post(
        self, path: str, method: str, params: Mapping[str, object], headers: Mapping[str, str] | None = None
    ) -> str:
        response: Final = self.gateway.client.post(
            path,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": dict(params)},
            headers={**self.headers(), **(headers or {})},
        )
        return response.text

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}", "Accept": "application/json, text/event-stream"}

    def call(self, server: str, headers: Mapping[str, str] | None = None, path: str | None = None) -> str:
        return self.post(
            path or f"/{server}/mcp",
            "tools/call",
            {"name": f"{server}-add", "arguments": {"a": 2, "b": 3}},
            headers,
        )

    def upstream_client(self) -> str:
        (call,) = tool_calls(self.peer.drain())
        return self._client_of(call)

    def upstream_clients(self) -> frozenset[str]:
        return frozenset(self._client_of(call) for call in self.peer.drain())

    def _client_of(self, call: Mapping[str, object]) -> str:
        bearer: Final = TypeAdapter(dict[bytes, bytes]).validate_python(call["headers"])[b"authorization"]
        with self.issuer.lock:
            return self.issuer.access_tokens[bearer.decode().removeprefix("Bearer ")]["client_id"]

    @contextmanager
    def granted(self, grants: Mapping[str, str]) -> Iterator[None]:
        self.grant(grants)
        try:
            yield
        finally:
            self.grant({})

    def grant(self, grants: Mapping[str, str], permission_id: str | None = None) -> None:
        write_rows(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = %s',
            (json.dumps(dict(grants)), permission_id or self.permission_id),
            database_url=self.database_url,
        )


def _machine(issuer: AuthorizationServer, client: str) -> dict[str, str]:
    return {
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": client,
        "client_secret": f"os.environ/{_SECRET_ENV}",
        "token_url": issuer.issuer + "/token",
    }


def _agent(
    gateway: Gateway, database_url: str, private_key: RSAPrivateKey, tenant: str, servers: tuple[str, ...]
) -> tuple[str, str]:
    """An identity-bound agent that reaches `servers`: its permission row's id and a token that signs it in."""
    client, principal = str(uuid4()), str(uuid4())
    name: Final = f"grant-reads-{uuid4().hex}"
    gateway.post(
        "/v1/agents",
        {
            "agent_name": name,
            "agent_card_params": {
                "protocolVersion": "0.3.0",
                "name": name,
                "description": "d",
                "url": "http://127.0.0.1/agent",
                "version": "1.0.0",
                "capabilities": {},
                "defaultInputModes": ["text"],
                "defaultOutputModes": ["text"],
                "skills": [],
            },
            "litellm_params": {},
            "execution_mode": "autonomous",
            "object_permission": {"mcp_servers": list(servers)},
            "identity": {
                "provider": "microsoft_entra",
                "tenant_id": tenant,
                "client_id": client,
                "service_principal_id": principal,
            },
        },
    )
    (agent,) = read_rows(
        'SELECT object_permission_id FROM "LiteLLM_AgentsTable" WHERE agent_name = %s',
        (name,),
        database_url=database_url,
    )
    now: Final = int(time.time())
    token: Final = jwt.encode(
        {
            "iss": f"https://login.microsoftonline.com/{tenant}/v2.0",
            "tid": tenant,
            "azp": client,
            "oid": principal,
            "sub": principal,
            "idtyp": "app",
            "aud": _AUDIENCE,
            "iat": now,
            "exp": now + 3600,
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "grant-reads"},
    )
    return str(agent["object_permission_id"]), token


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("grant-reads")
    tenant: Final = str(uuid4())
    issuer: Final = f"https://login.microsoftonline.com/{tenant}/v2.0"
    private_key: Final = generate_private_key(public_exponent=65537, key_size=2048)
    jwk: Final = TypeAdapter(dict[str, object]).validate_python(
        json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    )
    keys: Final = json.dumps({"keys": [{**jwk, "kid": "grant-reads", "alg": "RS256"}]})

    def jwks(_: Request) -> Reply:
        return Reply(body=keys.encode())

    with (
        mcp_peer(rich=True) as peer,
        oauth_server() as authorization,
        wire_server(jwks) as identity_provider,
        gateway_from_environment() as shared,
        owned_redis(directory) as cache,
        scratch_database("grant_reads") as database_url,
        execution_counting_relay(database_url, _GRANT_READS) as (relay, relayed_url),
    ):
        settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
        config: Final = directory / "config.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    **settings,
                    "general_settings": {
                        **CONFIGURATION.validate_python(settings["general_settings"]),
                        "enable_jwt_auth": True,
                        "mcp_advertised_versions": list(_ADVERTISED),
                    },
                    "mcp_servers": {
                        "plain": {
                            **peer.registration(),
                            "server_id": _PLAIN,
                            "auth_type": "bearer_token",
                            "auth_value": "plain-default-stub",
                        },
                        "profiled": {
                            **peer.registration(),
                            **_machine(authorization, "ordinary"),
                            "server_id": _PROFILED,
                            "additional_auth": [
                                {**_machine(authorization, profile.lower()), "id": profile}
                                for profile in ("Reader", "Writer")
                            ],
                        },
                    },
                }
            )
        )
        with authorization.lock:
            authorization.clients.update(dict.fromkeys(("ordinary", "reader", "writer"), _SECRET))
        environment: Final = {
            _SECRET_ENV: _SECRET,
            "DATABASE_URL": relayed_url,
            "REDIS_HOST": cache.host,
            "REDIS_PORT": str(cache.port),
            "JWT_PUBLIC_KEY_URL": identity_provider.url + "/jwks",
            "JWT_AUDIENCE": _AUDIENCE,
            "JWT_ISSUER": issuer,
        }
        with owned_proxy(shared, directory, environment, config=config) as gateway:
            permission_id, token = _agent(gateway, database_url, private_key, tenant, (_PLAIN, _PROFILED))
            plain_agent: Final = _agent(gateway, database_url, private_key, tenant, (_PLAIN,))
            yield _Rig(gateway, peer, authorization, relay, database_url, permission_id, token, plain_agent)


@pytest.mark.parametrize("path", ["/mcp", "/plain/mcp"], ids=["aggregate", "one-server"])
@pytest.mark.parametrize(
    ("method", "params", "answer"),
    [
        ("tools/call", {"name": "plain-add", "arguments": {"a": 2, "b": 3}}, "5"),
        ("tools/list", {}, "plain-add"),
        ("prompts/list", {}, "plain-greeting"),
    ],
    ids=["call", "tools", "prompts"],
)
def test_one_request_reads_the_grants_once(
    rig: _Rig, path: str, method: str, params: dict[str, object], answer: str
) -> None:
    plain: Final = rig.reaching_only_plain_servers()
    plain.post(path, method, params)
    before: Final = rig.relay.executions
    response: Final = plain.post(path, method, params)
    assert answer in response, response
    assert rig.relay.executions - before == 1


@pytest.mark.parametrize(
    ("method", "params", "row_reads"),
    [
        ("tools/call", {"name": "plain-add", "arguments": {"a": 2, "b": 3}}, 0),
        ("tools/list", {}, 1),
        ("prompts/list", {}, 1),
    ],
    ids=["call", "tools", "prompts"],
)
@pytest.mark.parametrize("path", ["/mcp", "/plain/mcp"], ids=["aggregate", "one-server"])
def test_a_key_with_its_own_row_reads_the_database_only_to_list(
    rig: _Rig, path: str, method: str, params: Mapping[str, object], row_reads: int
) -> None:
    """A call takes the cached row; a listing audits the cache, so it reads the row once more."""
    key: Final = str(
        rig.gateway.post("/key/generate", {"object_permission": {"mcp_servers": [_PLAIN], "mcp_auth_profiles": {}}})[
            "key"
        ]
    )
    headers: Final = {"Authorization": f"Bearer {key}"}
    rig.post(path, method, params, headers)
    before: Final = rig.relay.executions

    answered: Final = rig.post(path, method, params, headers)

    assert '"error"' not in answered, answered
    assert rig.relay.executions - before == row_reads


def test_the_next_request_sees_a_changed_grant(rig: _Rig) -> None:
    rig.peer.drain()
    rig.call("profiled")
    assert rig.upstream_client() == "ordinary"
    for profile in ("Reader", "Writer"):
        with rig.granted({_PROFILED: profile}):
            rig.call("profiled")
            assert rig.upstream_client() == profile.lower()


def test_a_grant_to_a_deleted_profile_is_refused(rig: _Rig) -> None:
    plain: Final = rig.reaching_only_plain_servers()
    rig.peer.drain()
    with plain.granted({_PLAIN: "gone"}):
        response: Final = plain.call("plain")
        assert "gone" in response and "does not exist" in response, response
        assert not tool_calls(rig.peer.drain())


@contextmanager
def _session(rig: _Rig, path: str) -> Iterator[dict[str, str]]:
    opened: Final = rig.gateway.client.post(
        path,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": _SESSION_PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "grant-reads", "version": "1"},
            },
        },
        headers=rig.headers(),
    )
    assert opened.status_code == 200, opened.text
    session: Final = {"Mcp-Session-Id": opened.headers["mcp-session-id"], "MCP-Protocol-Version": _SESSION_PROTOCOL}
    accepted: Final = rig.gateway.client.post(
        path,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers={**rig.headers(), **session},
    )
    assert accepted.status_code == 202, accepted.text
    rig.peer.drain()
    try:
        yield session
    finally:
        rig.gateway.client.delete(path, headers={**rig.headers(), **session})


def test_a_session_reads_the_grants_for_each_message(rig: _Rig) -> None:
    with _session(rig, "/profiled/mcp") as session:
        for profile in ("Reader", "Writer"):
            with rig.granted({_PROFILED: profile}):
                rig.call("profiled", session)
                assert rig.upstream_client() == profile.lower()
        with rig.granted({_PROFILED: "gone"}):
            refused: Final = rig.call("profiled", session)
            assert "gone" in refused and "does not exist" in refused, refused
            assert not tool_calls(rig.peer.drain())


def test_a_message_does_not_reuse_the_grants_of_the_one_before_it(rig: _Rig) -> None:
    plain: Final = rig.reaching_only_plain_servers()
    with _session(plain, "/plain/mcp") as session:
        for _ in range(3):
            plain.call("plain", session)
            assert tool_calls(rig.peer.drain())
            with plain.granted({_PLAIN: "gone"}):
                refused: Final = plain.call("plain", session)
                assert "gone" in refused and "does not exist" in refused, refused
                assert not tool_calls(rig.peer.drain())


@pytest.mark.parametrize("method", ["tools/list", "prompts/list"], ids=["tools", "prompts"])
def test_a_listing_does_not_use_a_stale_cached_grant(rig: _Rig, method: str) -> None:
    team: Final = str(
        rig.gateway.post("/team/new", {"team_alias": uuid4().hex, "object_permission": {"mcp_servers": [_PROFILED]}})[
            "team_id"
        ]
    )
    first, second = (str(rig.gateway.post("/key/generate", {"team_id": team})["key"]) for _ in range(2))
    (row,) = read_rows(
        'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = %s',
        (team,),
        database_url=rig.database_url,
    )
    permission: Final = str(row["object_permission_id"])

    def listed_as(key: str) -> frozenset[str]:
        rig.peer.drain()
        rig.post("/profiled/mcp", method, {}, {"Authorization": f"Bearer {key}"})
        return rig.upstream_clients()

    rig.grant({_PROFILED: "Reader"}, permission)
    listed_as(first)
    listed_as(first)
    rig.grant({_PROFILED: "Writer"}, permission)
    listed_as(second)
    rig.grant({_PROFILED: "Reader"}, permission)

    assert listed_as(first) == {"reader"}


@dataclass(frozen=True, slots=True)
class _SlowUpstream:
    """An MCP server that can hold its answer to `initialize`."""

    holding: threading.Event
    reached: threading.Event
    released: threading.Event

    def __call__(self, request: Request) -> Reply:
        message: Final = TypeAdapter(dict[str, object]).validate_json(request.body or b"{}")
        if "id" not in message:
            return Reply(status=202 if request.method == "POST" else 405, body=b"")
        if message.get("method") == "initialize" and self.holding.is_set():
            self.reached.set()
            self.released.wait(timeout=8)
        result: Final = {
            "protocolVersion": _SESSION_PROTOCOL,
            "capabilities": {},
            "serverInfo": {"name": "slow", "version": "1"},
        }
        return Reply(body=json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}).encode())


def test_a_server_added_during_the_call_uses_its_granted_account(rig: _Rig) -> None:
    upstream: Final = _SlowUpstream(threading.Event(), threading.Event(), threading.Event())
    with wire_server(upstream) as slow, ThreadPoolExecutor(max_workers=1) as background:
        registered: Final = rig.gateway.client.post(
            "/v1/mcp/server",
            json={"server_name": f"slow_{uuid4().hex}", "url": slow.url, "transport": "http"},
            headers={"Authorization": f"Bearer {rig.gateway.key}"},
        )
        assert registered.status_code == 201, registered.text
        slow_server: Final = str(registered.json()["server_id"])
        team: Final = str(
            rig.gateway.post(
                "/team/new", {"team_alias": uuid4().hex, "object_permission": {"mcp_servers": [slow_server]}}
            )["team_id"]
        )
        key: Final = str(rig.gateway.post("/key/generate", {"team_id": team})["key"])
        (row,) = read_rows(
            'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = %s',
            (team,),
            database_url=rig.database_url,
        )
        rig.peer.drain()
        upstream.holding.set()

        calling: Final = background.submit(rig.call, "profiled", {"Authorization": f"Bearer {key}"}, "/mcp")
        # The connect checks have read the grants and now wait for this server; the call has not started.
        assert upstream.reached.wait(timeout=30), calling.result(timeout=30)
        # The API takes profile grants only with a new key, so the grant is written to the row; adding the server
        # through the API then drops the cached row.
        rig.grant({_PROFILED: "Reader"}, str(row["object_permission_id"]))
        rig.gateway.post(
            "/team/update", {"team_id": team, "object_permission": {"mcp_servers": [slow_server, _PROFILED]}}
        )
        upstream.released.set()
        response: Final = calling.result(timeout=30)

    assert "5" in response and '"error"' not in response, response
    assert rig.upstream_client() == "reader"


def test_a_server_gained_with_a_deleted_profile_is_refused(rig: _Rig) -> None:
    upstream: Final = _SlowUpstream(threading.Event(), threading.Event(), threading.Event())
    with wire_server(upstream) as slow, ThreadPoolExecutor(max_workers=1) as background:
        registered: Final = rig.gateway.client.post(
            "/v1/mcp/server",
            json={"server_name": f"slow_{uuid4().hex}", "url": slow.url, "transport": "http"},
            headers={"Authorization": f"Bearer {rig.gateway.key}"},
        )
        assert registered.status_code == 201, registered.text
        slow_server: Final = str(registered.json()["server_id"])
        team: Final = str(
            rig.gateway.post(
                "/team/new", {"team_alias": uuid4().hex, "object_permission": {"mcp_servers": [slow_server]}}
            )["team_id"]
        )
        key: Final = str(rig.gateway.post("/key/generate", {"team_id": team})["key"])
        (row,) = read_rows(
            'SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = %s',
            (team,),
            database_url=rig.database_url,
        )
        rig.peer.drain()
        upstream.holding.set()

        calling: Final = background.submit(rig.call, "plain", {"Authorization": f"Bearer {key}"}, "/mcp")
        assert upstream.reached.wait(timeout=30), calling.result(timeout=30)
        rig.grant({_PLAIN: "gone"}, str(row["object_permission_id"]))
        rig.gateway.post("/team/update", {"team_id": team, "object_permission": {"mcp_servers": [slow_server, _PLAIN]}})
        upstream.released.set()
        response: Final = calling.result(timeout=30)

    assert "gone" in response and "does not exist" in response, response
    assert not tool_calls(rig.peer.drain())


_CUSTOM_AUTH: Final = """
import numpy

from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth


async def authenticate(request, api_key):
    permission = LiteLLM_ObjectPermissionTable(object_permission_id="arrayed", mcp_servers=["plain-stable"])
    metadata = {"embedding": numpy.array([0.1, 0.2])}
    return UserAPIKeyAuth(api_key=api_key, user_id="arrayed", object_permission=permission, metadata=metadata)
"""


def test_custom_auth_values_that_cannot_be_compared_still_list_and_call(rig: _Rig, tmp_path: Path) -> None:
    (tmp_path / "array_auth.py").write_text(_CUSTOM_AUTH)
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    config: Final = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **settings,
                "general_settings": {
                    **CONFIGURATION.validate_python(settings["general_settings"]),
                    "custom_auth": "array_auth.authenticate",
                },
                "mcp_servers": {
                    "plain": {
                        **rig.peer.registration(),
                        "server_id": _PLAIN,
                        "auth_type": "bearer_token",
                        "auth_value": "plain-default-stub",
                        "allow_all_keys": True,
                    }
                },
            }
        )
    )
    with gateway_from_environment() as shared, owned_proxy(shared, tmp_path, {}, config=config) as gateway:
        answers: Final = tuple(
            gateway.client.post(
                "/plain/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                headers={"Authorization": f"Bearer {uuid4().hex}", "Accept": "application/json, text/event-stream"},
            ).text
            for method, params in (
                ("tools/list", {}),
                ("tools/call", {"name": "plain-add", "arguments": {"a": 2, "b": 3}}),
            )
        )

    assert "plain-add" in answers[0] and '"error"' not in answers[0], answers[0]
    assert "5" in answers[1] and '"error"' not in answers[1], answers[1]


def test_a_listener_rechecks_the_grants(rig: _Rig) -> None:
    before: Final = rig.relay.executions
    with rig.gateway.client.stream(
        "POST",
        "/profiled/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "subscriptions/listen",
            "params": {
                "notifications": {"toolsListChanged": True},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": _LISTEN_PROTOCOL,
                    "io.modelcontextprotocol/clientInfo": {"name": "grant-reads", "version": "1"},
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            },
        },
        headers={**rig.headers(), "MCP-Protocol-Version": _LISTEN_PROTOCOL, "Mcp-Method": "subscriptions/listen"},
        timeout=60,
    ) as listening:
        lines: Final = listening.iter_lines()
        first: Final = next(line for line in lines if line.startswith("data:"))
        assert "subscriptions/acknowledged" in first, first
        # One read for each step of opening it; a reused read would lower the count.
        assert rig.relay.executions - before == 5
        with rig.granted({_PROFILED: "Reader"}):
            rest: Final = "\n".join(lines)
        assert "Subscription authorization or upstream configuration changed" in rest, rest
