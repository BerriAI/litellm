"""Shared harness for the LIT-8494 runtime matrix: the oracle, the upstream that records what it received,
the seeded secrets and the callers a cell is built from."""

import base64
import hashlib
import json
import os
import re
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Final

import httpx
import psycopg
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment, string_value
from integration._support.database import read_rows
from integration._support.mcp import (
    EntryPoint,
    McpCaller,
    McpPeer,
    Outcome,
    forget_mcp,
    jsonrpc_reply,
    text_result,
    tool_calls,
)
from integration._support.mcp_grants import delete_agent
from integration._support.oauth_server import AuthorizationServer
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

SECRET_MARK: Final = "lit8494sx"
PROFILE_UNAVAILABLE_MARKER: Final = "auth profile"
DEFAULT_TENANT_HEADER: Final = "x-default-tenant"
ALPHA: Final = "Alpha"
BRAVO: Final = "Bravo"
TOOL: Final = "ping"
SEEN: Final = re.compile(r"(?:seen|pong):([0-9a-f]{10})")


def seeded(label: str) -> str:
    return f"{SECRET_MARK}-{label}-{uuid.uuid4().hex}"


class Kind(StrEnum):
    BEARER = "bearer_token"
    API_KEY = "api_key"
    BASIC = "basic"
    AUTHORIZATION = "authorization"
    OAUTH2_CLIENT_CREDENTIALS = "oauth2_client_credentials"


KINDS: Final = tuple(Kind)


class Grant(StrEnum):
    NONE = "none"
    DEFAULT = "default"
    VALID = "valid"
    REMOVED = "removed"
    INCOMPLETE = "incomplete"
    UNDECRYPTABLE = "undecryptable"
    AMBIGUOUS = "ambiguous"
    UNREADABLE = "unreadable"


BROKEN_GRANTS: Final = frozenset(
    {Grant.REMOVED, Grant.INCOMPLETE, Grant.UNDECRYPTABLE, Grant.AMBIGUOUS, Grant.UNREADABLE}
)


class Host(StrEnum):
    HTTP = "http"
    SSE = "sse"
    STDIO = "stdio"
    BYOK = "byok"
    OPENAPI = "openapi"


UNSUPPORTED_HOSTS: Final = frozenset({Host.STDIO, Host.BYOK, Host.OPENAPI})


class Entry(StrEnum):
    MCP_LIST = "mcp-tools-list"
    MCP_CALL = "mcp-tools-call"
    MCP_CATALOG = "mcp-resources-and-prompts"
    REST_LIST = "rest-tools-list"
    REST_CALL = "rest-tools-call"
    CHALLENGE = "connect-challenge"
    CATALOG_REFRESH = "catalog-listing-and-refresh"
    RETRY_401 = "upstream-401-retry"


RUNTIME_ENTRIES: Final = (Entry.MCP_LIST, Entry.MCP_CALL, Entry.MCP_CATALOG, Entry.REST_LIST, Entry.REST_CALL)


@dataclass(frozen=True, slots=True)
class Carriers:
    """The grant each owner holds for the server under test."""

    agent: Grant = Grant.NONE
    key: Grant = Grant.NONE
    team: Grant = Grant.NONE

    @property
    def effective(self) -> Grant:
        return next((held for held in (self.agent, self.key, self.team) if held is not Grant.NONE), Grant.NONE)


class Verdict(StrEnum):
    DEFAULT = "default"
    PROFILE = "profile"
    REFUSED = "refused"


def verdict(*, has_profiles: bool, carriers: Carriers, host: Host = Host.HTTP, reaches: bool = True) -> Verdict:
    """MATRIX.md oracle: what the upstream must see for one cell."""
    grant: Final = carriers.effective
    if not has_profiles or grant in (Grant.NONE, Grant.DEFAULT) or not reaches:
        return Verdict.DEFAULT
    if grant in BROKEN_GRANTS or host in UNSUPPORTED_HOSTS:
        return Verdict.REFUSED
    return Verdict.PROFILE


@dataclass(frozen=True, slots=True)
class Credential:
    authorization: str | None = None
    api_key: str | None = None

    @property
    def tag(self) -> str:
        return hashlib.sha256(f"{self.authorization}|{self.api_key}".encode()).hexdigest()[:10]


@dataclass(frozen=True, slots=True)
class Seen:
    """One request the upstream received."""

    method: str
    credential: Credential
    tenant: str | None


@dataclass(frozen=True, slots=True)
class ProfileFixture:
    kind: Kind
    profile_id: str
    submitted: Mapping[str, JsonValue]
    accepts: Callable[[Credential], bool]
    secrets: tuple[str, ...]
    credential: Credential | None = None


def _static(kind: Kind, profile_id: str, auth_type: str, secret: str, shaped: Credential) -> ProfileFixture:
    return ProfileFixture(
        kind,
        profile_id,
        {"id": profile_id, "auth_type": auth_type, "authentication_token": secret},
        lambda credential: credential == shaped,
        (secret,),
        shaped,
    )


def profile_fixture(
    kind: Kind, profile_id: str, issuer: AuthorizationServer | None = None, *, marked_client_id: bool = True
) -> ProfileFixture:
    secret: Final = seeded(kind.value)
    match kind:
        case Kind.BEARER:
            return _static(kind, profile_id, "bearer_token", secret, Credential(authorization=f"Bearer {secret}"))
        case Kind.API_KEY:
            return _static(kind, profile_id, "api_key", secret, Credential(api_key=secret))
        case Kind.BASIC:
            userpass: Final = f"{seeded('user')}:{secret}"
            encoded: Final = base64.b64encode(userpass.encode()).decode()
            return _static(kind, profile_id, "basic", userpass, Credential(authorization=f"Basic {encoded}"))
        case Kind.AUTHORIZATION:
            return _static(kind, profile_id, "authorization", secret, Credential(authorization=secret))
        case Kind.OAUTH2_CLIENT_CREDENTIALS:
            assert issuer is not None
            client_id: Final = seeded("client") if marked_client_id else f"client-{uuid.uuid4().hex}"
            with issuer.lock:
                issuer.clients[client_id] = secret

            def minted_for_client(credential: Credential) -> bool:
                token: Final = (credential.authorization or "").removeprefix("Bearer ")
                with issuer.lock:
                    held: Final = issuer.access_tokens.get(token)
                return credential.api_key is None and held is not None and held["client_id"] == client_id

            return ProfileFixture(
                kind,
                profile_id,
                {
                    "id": profile_id,
                    "auth_type": "oauth2",
                    "oauth2_flow": "client_credentials",
                    "client_id": client_id,
                    "client_secret": secret,
                    "token_url": issuer.issuer + "/token",
                },
                minted_for_client,
                (client_id, secret),
            )


DEFAULT_SECRET: Final = seeded("default")
DEFAULT_CREDENTIAL: Final = Credential(authorization=f"Bearer {DEFAULT_SECRET}")
DEFAULT_TENANT: Final = "tenant-from-the-default"


@dataclass(slots=True)
class ProfilePeer:
    """Streamable HTTP upstream that records the credential of every request and answers with a tag of it."""

    url: str
    wire: Wire
    rejected: set[str] = field(default_factory=set)  # mutable-ok: a test flips which credentials the peer refuses
    release: threading.Event | None = None
    arrived: threading.Event = field(default_factory=threading.Event)
    reject_after_hold: bool = False
    calls: list[Seen] = field(
        default_factory=list
    )  # mutable-ok: tools/call arrivals in order, for tests that race a call
    held_index: int | None = None

    def drain(self) -> tuple[Seen, ...]:
        return tuple(
            Seen(
                json.loads(request.body).get("method", "") if request.body else request.method,
                Credential(request.headers.get("authorization"), request.headers.get("x-api-key")),
                request.headers.get(DEFAULT_TENANT_HEADER),
            )
            for request in self.wire.drain()
        )


def _answer(identity: object, method: str, credential: Credential) -> Reply:
    tag: Final = credential.tag
    results: Final[Mapping[str, Mapping[str, object]]] = {
        "tools/list": {"tools": [{"name": TOOL, "description": f"seen:{tag}", "inputSchema": {"type": "object"}}]},
        "tools/call": text_result(f"pong:{tag}"),
        "prompts/list": {"prompts": [{"name": "hello", "description": f"seen:{tag}"}]},
        "prompts/get": {
            "messages": [{"role": "user", "content": {"type": "text", "text": f"seen:{tag}"}}],
            "description": f"seen:{tag}",
        },
        "resources/list": {"resources": [{"uri": "status://ready", "name": "ready", "description": f"seen:{tag}"}]},
        "resources/templates/list": {"resourceTemplates": []},
        "resources/read": {"contents": [{"uri": "status://ready", "mimeType": "text/plain", "text": f"seen:{tag}"}]},
    }
    result: Final = results.get(method)
    if result is None:
        return Reply(
            body=json.dumps(
                {"jsonrpc": "2.0", "id": identity, "error": {"code": -32601, "message": f"unsupported {method}"}}
            ).encode()
        )
    return jsonrpc_reply(identity, dict(result))


@contextmanager
def profile_peer() -> Iterator[ProfilePeer]:
    holder: Final[list[ProfilePeer]] = []  # mutable-ok: the handler needs the peer that wraps its own server

    def respond(request: Request) -> Reply:
        if request.method != "POST":
            return Reply(status=405)
        body: Final = json.loads(request.body)
        if "id" not in body:
            return Reply(status=202)
        credential: Final = Credential(request.headers.get("authorization"), request.headers.get("x-api-key"))
        if credential.tag in holder[0].rejected:
            return Reply(status=401, body=b'{"error":"credential rejected"}')
        peer: Final = holder[0]
        if body["method"] == "tools/call":
            peer.calls.append(Seen("tools/call", credential, request.headers.get(DEFAULT_TENANT_HEADER)))
        if body["method"] == "tools/call" and peer.release is not None:
            gate: Final = peer.release
            peer.release = None
            peer.held_index = len(peer.calls) - 1
            peer.arrived.set()
            gate.wait(30)
            if peer.reject_after_hold:
                peer.reject_after_hold = False
                return Reply(status=401, body=b'{"error":"credential rejected"}')
        if body["method"] == "initialize":
            return jsonrpc_reply(
                body["id"],
                {
                    "protocolVersion": body["params"]["protocolVersion"],
                    "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                    "serverInfo": {"name": "integration-profile-peer", "version": "1"},
                },
            )
        return _answer(body["id"], body["method"], credential)

    with wire_server(respond) as wire:
        holder.append(ProfilePeer(wire.url + "/mcp", wire))
        yield holder[0]


@dataclass(frozen=True, slots=True)
class HeldCall:
    arrived: threading.Event
    release: threading.Event


@contextmanager
def hold_next_call(peer: ProfilePeer, *, then_reject: bool = False) -> Iterator[HeldCall]:
    """The next tools/call the peer receives waits for ``release`` before it answers."""
    gate: Final = threading.Event()
    peer.arrived.clear()
    peer.reject_after_hold = then_reject
    peer.release = gate
    try:
        yield HeldCall(peer.arrived, gate)
    finally:
        gate.set()


def _database() -> str:
    return os.environ["DATABASE_URL"]


def register_profiled_server(
    scenario: Scenario,
    peer_url: str,
    alias: str,
    profiles: Sequence[ProfileFixture],
    *,
    fields: Mapping[str, JsonValue] | None = None,
) -> str:
    response: Final = scenario.gateway.request(
        "POST",
        "/v1/mcp/server",
        {
            "server_name": alias,
            "alias": alias,
            "transport": "http",
            "url": peer_url,
            "auth_type": "bearer_token",
            "credentials": {"auth_value": DEFAULT_SECRET},
            "static_headers": {DEFAULT_TENANT_HEADER: DEFAULT_TENANT},
            "additional_auth": [dict(profile.submitted) for profile in profiles],
            **(fields or {}),
        },
    )
    assert response.status_code == 201, response.text
    identity: Final = string_value(response.json()["server_id"])
    scenario.cleanups.callback(forget_mcp, scenario.gateway, identity)
    return identity


def _stored_profiles(server_id: str) -> list[dict[str, JsonValue]]:
    with psycopg.connect(_database()) as db:
        row = db.execute(
            'SELECT additional_auth FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,)
        ).fetchone()
    assert row is not None and isinstance(row[0], list)
    return row[0]


def _store_profiles(server_id: str, profiles: Sequence[Mapping[str, JsonValue]]) -> None:
    with psycopg.connect(_database(), autocommit=True) as db:
        db.execute(
            'UPDATE "LiteLLM_MCPServerTable" SET additional_auth = %s::jsonb WHERE server_id = %s',
            (json.dumps(list(profiles)), server_id),
        )


def store_profiles_encrypted(server_id: str, profiles: Sequence[ProfileFixture]) -> None:
    """Give a server profiles the write routes refuse for its host, sealed the way the proxy seals them."""
    from litellm.proxy.mcp_server.stored_auth_profiles import encrypt_auth_profiles

    sealed: Final = encrypt_auth_profiles(
        server_id,
        [dict(profile.submitted) for profile in profiles],
        None,
        signing_key=os.environ.get("LITELLM_SALT_KEY", "sk-integration-salt"),
    )
    assert isinstance(sealed, tuple), sealed
    _store_profiles(server_id, sealed)


SECRET_FIELDS: Final = ("authentication_token", "client_id", "client_secret")


def break_stored_profile(server_id: str, grant: Grant, profile_id: str = ALPHA) -> None:
    """Rewrite the stored profile set the way a bad edit, a lost key or a crash could leave it."""
    stored: Final = _stored_profiles(server_id)
    target: Final = next(entry for entry in stored if entry["id"] == profile_id)
    others: Final = [entry for entry in stored if entry["id"] != profile_id]
    secrets: Final = tuple(name for name in SECRET_FIELDS if name in target)
    match grant:
        case Grant.REMOVED:
            _store_profiles(server_id, others)
        case Grant.INCOMPLETE:
            _store_profiles(server_id, [*others, {k: v for k, v in target.items() if k not in secrets}])
        case Grant.UNDECRYPTABLE:
            _store_profiles(server_id, [*others, {**target, **{name: "not-a-ciphertext" for name in secrets}}])
        case Grant.AMBIGUOUS:
            _store_profiles(server_id, [*stored, {**target, "id": profile_id.swapcase()}])
        case _:
            raise AssertionError(f"{grant} is not a stored profile state")


def corrupt_team_grants_at_birth(scenario: Scenario, server_id: str) -> str:
    """A team whose permission row is unreadable from its first read, so no cache holds a good copy."""
    team_id: Final = f"matrix-{uuid.uuid4().hex}"
    permission_id: Final = f"matrix-{uuid.uuid4().hex}"
    with psycopg.connect(_database(), autocommit=True) as db:
        db.execute(
            'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles) '
            "VALUES (%s, %s, %s::jsonb)",
            (permission_id, [server_id], json.dumps(["corrupt"])),
        )
        db.execute(
            'INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, object_permission_id) VALUES (%s, %s, %s)',
            (team_id, team_id, permission_id),
        )
    scenario.cleanups.callback(scenario.delete_team, team_id)
    return team_id


def withdraw_server_reach(owner_table: str, owner_column: str, owner_id: str) -> None:
    """Leave the owner's grant in place but take the server out of what the owner may reach."""
    with psycopg.connect(_database(), autocommit=True) as db:
        db.execute(
            f'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_servers = %s WHERE object_permission_id = '
            f'(SELECT object_permission_id FROM "{owner_table}" WHERE {owner_column} = %s)',
            ([], owner_id),
        )


def corrupt_stored_grants(owner_table: str, owner_column: str, owner_id: str) -> None:
    with psycopg.connect(_database(), autocommit=True) as db:
        db.execute(
            f'UPDATE "LiteLLM_ObjectPermissionTable" SET mcp_auth_profiles = %s::jsonb WHERE object_permission_id = '
            f'(SELECT object_permission_id FROM "{owner_table}" WHERE {owner_column} = %s)',
            (json.dumps(["corrupt"]), owner_id),
        )


class CallerKind(StrEnum):
    KEY = "key"
    TEAM_KEY = "key-in-team"
    AGENT_KEY = "agent-key"
    DASHBOARD = "dashboard-session"
    ANONYMOUS = "no-credential"


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    server_id: str
    alias: str
    peer: ProfilePeer | None
    key: str | None
    headers: Mapping[str, str]

    def caller(self, entry: EntryPoint) -> McpCaller:
        return McpCaller(self.gateway, self.key, entry, self.alias, headers=self.headers)

    def request_headers(self) -> dict[str, str]:
        return {**({"x-litellm-api-key": self.key} if self.key is not None else {}), **self.headers}


def _grant_payload(server_id: str, grant: Grant, profile_id: str) -> Mapping[str, JsonValue]:
    match grant:
        case Grant.NONE:
            return {}
        case Grant.DEFAULT:
            return {"mcp_auth_profiles": {server_id: "default"}}
        case _:
            return {"mcp_auth_profiles": {server_id: profile_id}}


def _permission(server_id: str, grant: Grant, profile_id: str) -> dict[str, JsonValue]:
    return {"mcp_servers": [server_id], **_grant_payload(server_id, grant, profile_id)}


def _profile_for(carriers: Carriers, owner: str) -> str:
    top: Final = next((name for name in ("agent", "key", "team") if getattr(carriers, name) is not Grant.NONE), None)
    return ALPHA if owner == top else BRAVO


def create_agent_record(scenario: Scenario, permission: Mapping[str, JsonValue]) -> str:
    created: Final = scenario.gateway.post(
        "/v1/agents",
        {
            "agent_name": f"matrix-{uuid.uuid4().hex[:10]}",
            "agent_card_params": {
                "protocolVersion": "0.3.0",
                "name": "matrix",
                "description": "matrix agent",
                "url": "http://127.0.0.1:1/agent",
                "version": "1",
                "capabilities": {},
                "defaultInputModes": ["text"],
                "defaultOutputModes": ["text"],
                "skills": [],
            },
            "object_permission": dict(permission),
        },
    )
    identity: Final = string_value(created["agent_id"])
    scenario.cleanups.callback(delete_agent, scenario.gateway, identity)
    return identity


def build_callers(
    scenario: Scenario, server_id: str, kind: CallerKind, carriers: Carriers
) -> tuple[str | None, Mapping[str, str]]:
    """Create the owners that hold ``carriers`` and return the credential a caller of ``kind`` presents."""
    gateway: Final = scenario.gateway
    corrupt: Final = [name for name in ("agent", "key", "team") if getattr(carriers, name) is Grant.UNREADABLE]

    def stored(grant: Grant) -> Grant:
        return Grant.VALID if grant in BROKEN_GRANTS else grant

    match kind:
        case CallerKind.KEY:
            key: Final = scenario.key(
                object_permission=_permission(server_id, stored(carriers.key), _profile_for(carriers, "key"))
            )
            if corrupt:
                corrupt_stored_grants("LiteLLM_VerificationToken", "token", hashed(key))
            return key, {}
        case CallerKind.TEAM_KEY:
            team: Final = (
                corrupt_team_grants_at_birth(scenario, server_id)
                if carriers.team is Grant.UNREADABLE
                else scenario.team(
                    object_permission=_permission(server_id, stored(carriers.team), _profile_for(carriers, "team"))
                )
            )
            key_permission: Final = (
                {"object_permission": _permission(server_id, stored(carriers.key), _profile_for(carriers, "key"))}
                if carriers.key is not Grant.NONE
                else {}
            )
            key = scenario.key(team_id=team, **key_permission)
            if "key" in corrupt:
                corrupt_stored_grants("LiteLLM_VerificationToken", "token", hashed(key))
            return key, {}
        case CallerKind.AGENT_KEY:
            agent: Final = create_agent_record(
                scenario, _permission(server_id, stored(carriers.agent), _profile_for(carriers, "agent"))
            )
            key = scenario.key(
                agent_id=agent,
                object_permission=_permission(server_id, stored(carriers.key), _profile_for(carriers, "key")),
            )
            for owner in corrupt:
                if owner == "agent":
                    corrupt_stored_grants("LiteLLM_AgentsTable", "agent_id", agent)
                if owner == "key":
                    corrupt_stored_grants("LiteLLM_VerificationToken", "token", hashed(key))
            return key, {}
        case CallerKind.DASHBOARD:
            team = scenario.team(
                object_permission=_permission(server_id, stored(carriers.team), _profile_for(carriers, "team"))
            )
            member: Final = scenario.member(team)
            if corrupt:
                corrupt_stored_grants("LiteLLM_TeamTable", "team_id", team)
            return None, {"Authorization": f"Bearer {dashboard_session(member)}"}
        case CallerKind.ANONYMOUS:
            return None, {}


def hashed(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def dashboard_session(user_id: str) -> str:
    from litellm.models.user import LiteLLM_UserTable
    from litellm.proxy.auth.auth_checks import ExperimentalUIJWTToken

    user: Final = LiteLLM_UserTable(user_id=user_id, user_role="internal_user", models=[])
    return ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(user)


@dataclass(frozen=True, slots=True)
class Observation:
    status: int
    is_error: bool
    text: str

    @property
    def tags(self) -> tuple[str, ...]:
        return tuple(SEEN.findall(self.text))


def _rpc_body_text(text: str) -> Mapping[str, object]:
    data: Final = tuple(line[5:].strip() for line in text.splitlines() if line.startswith("data:"))
    try:
        loaded: Final = json.loads(data[-1] if data else text)
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _rpc_body(response: httpx.Response) -> Mapping[str, object]:
    return _rpc_body_text(response.text)


def observe_rpc(response: httpx.Response) -> Observation:
    body: Final = _rpc_body(response)
    result: Final = body.get("result")
    refused: Final = "error" in body or (isinstance(result, dict) and bool(result.get("isError")))
    return Observation(response.status_code, response.status_code != 200 or refused, response.text)


def observe_rest(response: httpx.Response) -> Observation:
    body: Final = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
    flagged: Final = isinstance(body, dict) and (bool(body.get("isError")) or bool(body.get("error")))
    return Observation(response.status_code, response.status_code != 200 or flagged, response.text)


def run_entry(rig: Rig, entry: Entry) -> tuple[Observation, ...]:
    gateway: Final = rig.gateway
    mcp: Final = rig.caller("mcp")
    match entry:
        case Entry.MCP_LIST:
            return (observe_rpc(mcp.rpc("tools/list")),)
        case Entry.MCP_CALL:
            return (observe_rpc(mcp.rpc("tools/call", {"name": f"{rig.alias}-{TOOL}", "arguments": {}})),)
        case Entry.MCP_CATALOG:
            return tuple(
                observe_rpc(mcp.rpc(method, params))
                for method, params in (
                    ("resources/list", {}),
                    ("resources/read", {"uri": "status://ready"}),
                    ("prompts/list", {}),
                    ("prompts/get", {"name": f"{rig.alias}-hello", "arguments": {}}),
                )
            )
        case Entry.REST_LIST:
            return (
                observe_rest(
                    gateway.client.get(
                        "/mcp-rest/tools/list",
                        headers=rig.request_headers(),
                        params={"server_id": rig.server_id},
                    )
                ),
            )
        case Entry.REST_CALL:
            return (
                observe_rest(
                    gateway.client.post(
                        "/mcp-rest/tools/call",
                        headers=rig.request_headers(),
                        json={"server_id": rig.server_id, "name": TOOL, "arguments": {}},
                    )
                ),
            )
        case _:
            raise AssertionError(f"{entry} has its own runner")


@dataclass(frozen=True, slots=True)
class Refusal:
    status: int
    detail: str


def refusal_for(grant: Grant, server_id: str, *, host: Host = Host.HTTP) -> Refusal:
    if host in UNSUPPORTED_HOSTS:
        return Refusal(500, f"MCP server '{server_id}' cannot apply the auth profile '{ALPHA}' on this kind of host")
    match grant:
        case Grant.REMOVED:
            return Refusal(500, f"the auth profile '{ALPHA}' granted for MCP server '{server_id}' does not exist")
        case Grant.INCOMPLETE | Grant.UNDECRYPTABLE | Grant.AMBIGUOUS:
            # A stored set that fails to load is unreadable as a whole, so these three answer alike.
            return Refusal(503, f"the auth profiles of MCP server '{server_id}' could not be read to apply '{ALPHA}'")
        case Grant.UNREADABLE:
            return Refusal(503, "the caller's MCP auth profile grants could not be read")
        case _:
            raise AssertionError(f"{grant} is not a refused state")


def token_refusal(server_id: str) -> Refusal:
    return Refusal(500, f"the auth profile '{ALPHA}' of MCP server '{server_id}' could not obtain a token")


def assert_refused(entry: Entry, observations: Sequence[Observation], refusal: Refusal) -> None:
    for observed in observations:
        body: Final = _rpc_body_text(observed.text)
        if entry is Entry.MCP_LIST:
            assert observed.status == 200, observed
            error: Final = body.get("error")
            assert isinstance(error, dict), observed
            assert error["message"] == "Every MCP server in scope failed to list tools", observed
            outcomes: Final = error["data"]["litellm.ai/server_outcomes"]
            assert list(outcomes.values()) == [{"status": "internal", "http_status": refusal.status}], observed
        elif entry is Entry.MCP_CALL:
            assert observed.status == 200, observed
            assert body["result"] == {
                "content": [{"type": "text", "text": f"Error: {refusal.detail}"}],
                "isError": True,
            }, observed
        else:
            assert observed.status == refusal.status, observed
            assert refusal.detail in observed.text, observed


def assert_upstream_saw(seen: Sequence[Seen], accepts: Callable[[Credential], bool], *, tenant: str | None) -> None:
    assert seen, "the upstream received no request"
    for request in seen:
        assert accepts(request.credential), request
        assert request.tenant == tenant, request


def assert_served(
    observed: Sequence[Observation],
    seen: Sequence[Seen],
    accepts: Callable[[Credential], bool],
    *,
    tenant: str | None,
) -> None:
    assert all(not outcome.is_error for outcome in observed), observed
    assert_upstream_saw(seen, accepts, tenant=tenant)
    shown: Final = {tag for outcome in observed for tag in outcome.tags}
    assert shown and shown <= {request.credential.tag for request in seen}, (shown, seen)


def assert_clean(*texts: str) -> None:
    for text in texts:
        assert SECRET_MARK not in text, "a seeded secret appeared in a response or log"


def scan_proxy_logs(directory: Path | None = None) -> None:
    root: Final = directory or Path(os.environ["INTEGRATION_RESULTS_DIR"])
    for log in root.glob("owned-proxy-*.log"):
        assert_clean(log.read_text(errors="replace"))


@contextmanager
def sweep_responses(gateway: Gateway) -> Iterator[None]:
    def check(response: httpx.Response) -> None:
        response.read()
        assert_clean(response.text)

    gateway.client.event_hooks["response"] = [*gateway.client.event_hooks["response"], check]
    try:
        yield
    finally:
        gateway.client.event_hooks["response"] = [
            hook for hook in gateway.client.event_hooks["response"] if hook is not check
        ]


JsonBody = Mapping[str, JsonValue]
AGENT_CARD: Final[JsonBody] = {
    "protocolVersion": "0.3.0",
    "name": "matrix",
    "description": "matrix agent",
    "url": "http://127.0.0.1:1/agent",
    "version": "1",
    "capabilities": {},
    "defaultInputModes": ["text"],
    "defaultOutputModes": ["text"],
    "skills": [],
}


@dataclass(slots=True)
class Ledger:
    """Every seeded secret and every byte the gateway answered, so a sweep can look for the first in the second."""

    secrets: dict[str, str] = field(default_factory=dict)  # mutable-ok: grows as tests seed values
    answers: list[str] = field(default_factory=list)  # mutable-ok: grows as tests send requests

    def seed(self, label: str) -> str:
        value: Final = f"SEEDED-{label}-{uuid.uuid4().hex[:12]}"
        self.secrets[value] = label
        return value

    def record(self, response: httpx.Response) -> None:
        request: Final = response.request
        self.answers.append(
            f"{request.method} {request.url.path} {response.status_code}\n{response.headers}\n{response.text}"
        )

    def leaks_in(self, text: str) -> tuple[str, ...]:
        return tuple(label for value, label in self.secrets.items() if value in text)

    def assert_clean(self, log: Path) -> None:
        leaked: Final = tuple((answer.splitlines()[0], self.leaks_in(answer)) for answer in self.answers)
        assert [entry for entry in leaked if entry[1]] == [], "a seeded secret came back from the gateway"
        logged: Final = tuple(
            (labels, line[:240])
            for line in log.read_text(errors="replace").splitlines()
            if (labels := self.leaks_in(line))
        )
        assert logged == (), "a seeded secret reached the proxy log"


@dataclass(frozen=True, slots=True)
class ProfileRig:
    """An owned proxy on its own Postgres and Redis, with the ledger every request is recorded in."""

    gateway: Gateway
    process: OwnedProxy
    ledger: Ledger
    database_url: str | None = None

    def request(
        self,
        method: str,
        path: str,
        body: JsonBody | None = None,
        *,
        key: str | None = None,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        response: Final = self.gateway.request(method, path, body, key=key, headers=headers, params=params)
        self.ledger.record(response)
        return response

    def rows(self, query: str, parameters: tuple[str, ...] = ()) -> list[dict[str, JsonValue]]:
        return read_rows(query, parameters, database_url=self.database_url or self.gateway.database_url)


@contextmanager
def profile_rig(
    directory: Path,
    *,
    config: Path | None = None,
    overrides: Mapping[str, str] | None = None,
    log_level: str | None = None,
    database_url: str | None = None,
    ledger: Ledger | None = None,
) -> Iterator[ProfileRig]:
    environment: Final = {
        **({"DATABASE_URL": database_url} if database_url else {}),
        "LITELLM_ENABLE_MCP_STDIO": "true",
        **({"LITELLM_LOG": log_level} if log_level else {}),
        **(overrides or {}),
    }
    with (
        gateway_from_environment() as seed,
        owned_proxy_process(seed, directory, environment, config=config) as owned,
    ):
        rig: Final = ProfileRig(owned.gateway, owned, ledger or Ledger(), database_url)
        yield rig
        rig.ledger.assert_clean(owned.log)


def new_name(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def bearer_profile(ledger: Ledger, profile_id: str) -> dict[str, JsonValue]:
    return {"id": profile_id, "auth_type": "bearer_token", "authentication_token": ledger.seed(profile_id)}


def oauth_profile(ledger: Ledger, profile_id: str, token_url: str) -> dict[str, JsonValue]:
    return {
        "id": profile_id,
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": ledger.seed(profile_id + "-client"),
        "client_secret": ledger.seed(profile_id + "-secret"),
        "token_url": token_url,
    }


def profile_view(profile: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    hidden: Final = {"authentication_token", "auth_value", "client_id", "client_secret"}
    return {name: value for name, value in profile.items() if name not in hidden}


def host_fields(kind: str, peer_url: str, spec_path: str | None = None) -> dict[str, JsonValue]:
    match kind:
        case "stdio":
            return {"transport": "stdio", "command": "python3", "args": ["-m", "matrix_stdio_server"]}
        case "openapi":
            assert spec_path is not None
            return {"transport": "http", "url": peer_url, "spec_path": spec_path}
        case "byok":
            return {"transport": "http", "url": peer_url, "is_byok": True}
        case _:
            return {"transport": "http", "url": peer_url}


def server_body(
    rig: ProfileRig,
    name: str,
    peer: McpPeer | None = None,
    *,
    profiles: Sequence[JsonBody] | None = None,
    default_secret: str | None = None,
    host: str = "http",
    spec_path: str | None = None,
) -> dict[str, JsonValue]:
    url: Final = peer.url if peer is not None else "http://127.0.0.1:9/mcp"
    plain_host: Final = host == "http"
    return {
        "server_id": name,
        "server_name": name,
        "alias": name,
        "allow_all_keys": False,
        **host_fields(host, url, spec_path),
        **(
            {
                "auth_type": "bearer_token",
                "credentials": {"auth_value": default_secret or rig.ledger.seed(name + "-default")},
            }
            if plain_host
            else {}
        ),
        **({"additional_auth": [dict(profile) for profile in profiles]} if profiles else {}),
    }


def create_server(
    rig: ProfileRig,
    name: str,
    peer: McpPeer | None = None,
    *,
    profiles: Sequence[JsonBody] | None = None,
    default_secret: str | None = None,
    host: str = "http",
    spec_path: str | None = None,
) -> httpx.Response:
    return rig.request(
        "POST",
        "/v1/mcp/server",
        server_body(rig, name, peer, profiles=profiles, default_secret=default_secret, host=host, spec_path=spec_path),
    )


def created_server(
    rig: ProfileRig,
    name: str,
    peer: McpPeer | None = None,
    *,
    profiles: Sequence[JsonBody] | None = None,
    default_secret: str | None = None,
    host: str = "http",
    spec_path: str | None = None,
) -> str:
    response: Final = create_server(
        rig, name, peer, profiles=profiles, default_secret=default_secret, host=host, spec_path=spec_path
    )
    assert response.status_code == 201, response.text
    return name


def stored_profile_rows(rig: ProfileRig, server_id: str) -> list[dict[str, JsonValue]]:
    rows: Final = rig.rows('SELECT additional_auth FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,))
    assert len(rows) == 1, f"server {server_id} has no row"
    stored: Final = rows[0]["additional_auth"]
    assert stored is None or isinstance(stored, list)
    return [entry for entry in stored or [] if isinstance(entry, dict)]


def stored_profile_ids(rig: ProfileRig, server_id: str) -> tuple[str, ...]:
    return tuple(str(entry["id"]) for entry in stored_profile_rows(rig, server_id))


def server_row_count(rig: ProfileRig, server_id: str) -> int:
    return len(rig.rows('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,)))


def team_key(rig: ProfileRig, label: str) -> str:
    team: Final = rig.request("POST", "/team/new", {"team_alias": label})
    assert team.status_code == 200, team.text
    key: Final = rig.request("POST", "/key/generate", {"team_id": team.json()["team_id"], "key_alias": label + "key"})
    assert key.status_code == 200, key.text
    return str(key.json()["key"])


def rest_call(rig: ProfileRig, key: str, server_id: str, tool: str | None = None) -> httpx.Response:
    response: Final = rig.gateway.client.post(
        "/mcp-rest/tools/call",
        headers={"x-litellm-api-key": key},
        json={"server_id": server_id, "name": tool or f"{server_id}-add", "arguments": {"a": 2, "b": 3}},
    )
    rig.ledger.record(response)
    return response


def mcp_call(rig: ProfileRig, key: str, tool: str) -> Outcome:
    caller: Final = McpCaller(rig.gateway, key, "mcp")
    outcome: Final = caller.call(tool, {"a": 2, "b": 3})
    rig.ledger.answers.append(outcome.raw)
    return outcome


def call_credential(rig: ProfileRig, peer: McpPeer, key: str, server_id: str, tool: str | None = None) -> str | None:
    """The Authorization header the peer received for one REST tool call, None when the peer got no call."""
    peer.drain()
    rest_call(rig, key, server_id, tool)
    calls: Final = tool_calls(peer.drain())
    if not calls:
        return None
    headers: Final = calls[-1]["headers"]
    assert isinstance(headers, dict)
    value: Final = headers.get(b"authorization")
    return value.decode() if isinstance(value, bytes) else None


def granted_key(rig: ProfileRig, server_id: str, profile_id: str) -> str:
    response: Final = rig.request(
        "POST",
        "/key/generate",
        {"object_permission": {"mcp_servers": [server_id], "mcp_auth_profiles": {server_id: profile_id}}},
    )
    assert response.status_code == 200, response.text
    return str(response.json()["key"])


def credential_after(
    rig: ProfileRig, peer: McpPeer, key: str, server_id: str, expected: str, tool: str | None = None
) -> str | None:
    """The Authorization header new calls carry once an accepted edit has reached them, or the last one seen."""
    return eventually(
        lambda: call_credential(rig, peer, key, server_id, tool),
        lambda seen: seen == expected,
        seconds=20,
        return_last_on_timeout=True,
    )
