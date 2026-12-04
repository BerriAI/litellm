import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
from integration._support.mcp import (
    INITIALIZE,
    McpCaller,
    McpPeer,
    ScriptedTool,
    mcp_peer,
    scripted_peer,
    text_result,
)
from integration._support.mcp_profile_matrix import ProfileRig, observe_rpc, profile_rig
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.wire import Reply
from pydantic import JsonValue

from litellm.proxy._types import NewMCPServerRequest

GOLDEN_PATH: Final = Path(__file__).with_name("auth_profiles_matrix_parity_golden.json")
RECORD_PATH: Final = os.environ.get("MATRIX_RECORD_GOLDEN")
GOLDEN: Final[Mapping[str, JsonValue]] = json.loads(GOLDEN_PATH.read_text()) if GOLDEN_PATH.exists() else {}
PROFILES_EXIST: Final = "additional_auth" in NewMCPServerRequest.model_fields
VARIANTS: Final = ("plain", "profiled-no-grant") if PROFILES_EXIST else ("plain",)
AUTH_TYPES: Final = (
    "none",
    "static-header",
    "oauth2-client-credentials",
    "oauth2-pkce",
    "oauth-delegate",
    "delegate-flag",
    "true-passthrough",
    "token-exchange",
    "id-jag",
    "sigv4",
)
ENTRIES: Final = (
    "mcp-tools-list",
    "mcp-tools-call",
    "mcp-resources-prompts",
    "rest-tools-list",
    "rest-tools-call",
    "connect-challenge",
    "catalog-listing",
    "upstream-401-retry",
)
ADD: Final = {"a": 2, "b": 3}
ACCEPT: Final = {"Accept": "application/json, text/event-stream"}
CALLER_TOKEN: Final = "p1-caller-token"
PROFILE_SECRET: Final = "p1-profile-secret"
SEEDED: Final = ("p1-static-credential", "p1-client-secret", "p1-aws-secret", PROFILE_SECRET, "p1-per-server")
CREDENTIAL_HEADERS: Final = ("authorization", "x-api-key", "proxy-authorization")
VOLATILE_SERVER_FIELDS: Final = frozenset(
    {"created_at", "updated_at", "last_health_check", "status", "health_check_error"}
)
_SUBSTITUTIONS: Final = (
    (re.compile(r"http://127\.0\.0\.1:\d+"), "http://<LOCAL>"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "<UUID>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?"), "<TS>"),
    (re.compile(r"Credential=([^/,\s]+)/\d{8}/"), r"Credential=\1/<DATE>/"),
    (re.compile(r"Signature=[0-9a-f]{64}"), "Signature=<SIGNATURE>"),
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "<KEY>"),
)


@dataclass(frozen=True, slots=True)
class Cell:
    auth: str
    entry: str
    variant: str

    @property
    def identity(self) -> str:
        return f"{self.auth}:{self.entry}"

    @property
    def alias(self) -> str:
        return f"p1_{AUTH_TYPES.index(self.auth)}_{ENTRIES.index(self.entry)}_{'n' if self.variant == 'plain' else 'g'}"


CELLS: Final = [
    pytest.param(Cell(auth, entry, variant), id=f"{variant}:{auth}:{entry}")
    for variant in VARIANTS
    for auth in AUTH_TYPES
    for entry in ENTRIES
    if variant == "plain" or auth == "static-header" or entry == "connect-challenge"
]
GRANTED_AUTH_TYPES: Final = ("oauth-delegate", "delegate-flag", "true-passthrough", "token-exchange", "id-jag", "sigv4")
PROFILE_KINDS: Final = ("static", "client-credentials")
GRANTED_METHODS: Final = ("tools/call", "tools/list")
GRANTED_CELLS: Final = [
    pytest.param(auth, kind, method, id=f"profiled-granted:{auth}:{kind}:{method}")
    for auth in (GRANTED_AUTH_TYPES if PROFILES_EXIST else ())
    for kind in PROFILE_KINDS
    for method in GRANTED_METHODS
]


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ProfileRig]:
    with profile_rig(tmp_path_factory.mktemp("matrix-parity")) as value:
        yield value


def _normalized(text: str, *, alias: str, key: str) -> str:
    replaced: Final = text.replace(key, "<KEY>").replace(alias, "<ALIAS>")
    result = replaced
    for pattern, substitute in _SUBSTITUTIONS:
        result = pattern.sub(substitute, result)
    return result


def _body_text(response: httpx.Response, *, alias: str, key: str, variant: str) -> str:
    try:
        parsed: object = response.json()
    except ValueError:
        return _normalized(response.text, alias=alias, key=key)
    if isinstance(parsed, dict):
        hidden: Final = VOLATILE_SERVER_FIELDS | ({"additional_auth"} if variant != "plain" else frozenset())
        parsed = {name: value for name, value in parsed.items() if name not in hidden}
    return _normalized(json.dumps(parsed, sort_keys=True), alias=alias, key=key)


def _server_fields(auth: str, issuer: AuthorizationServer) -> dict[str, JsonValue]:
    client: Final = {"client_id": "p1-client", "client_secret": "p1-client-secret"}
    match auth:
        case "static-header":
            return {"auth_type": "bearer_token", "credentials": {"auth_value": "p1-static-credential"}}
        case "oauth2-client-credentials":
            return {
                "auth_type": "oauth2",
                "oauth2_flow": "client_credentials",
                "token_url": issuer.issuer + "/token",
                "credentials": client,
            }
        case "oauth2-pkce":
            return {
                "auth_type": "oauth2",
                "oauth2_flow": "authorization_code",
                "issuer": issuer.issuer,
                "authorization_url": issuer.issuer + "/authorize",
                "token_url": issuer.issuer + "/token",
                "registration_url": issuer.issuer + "/register",
                "credentials": {**client, "scopes": ["tools.call"]},
            }
        case "oauth-delegate":
            return {"auth_type": "oauth_delegate"}
        case "delegate-flag":
            return {"auth_type": "oauth2", "delegate_auth_to_upstream": True}
        case "true-passthrough":
            return {"auth_type": "true_passthrough"}
        case "token-exchange" | "id-jag":
            return {
                "auth_type": "oauth2_token_exchange" if auth == "token-exchange" else "oauth2_id_jag",
                "token_exchange_endpoint": issuer.issuer + "/token",
                "audience": "urn:p1:peer",
                "credentials": client,
            }
        case "sigv4":
            return {
                "auth_type": "aws_sigv4",
                "credentials": {
                    "aws_access_key_id": "AKIDP1EXAMPLE",
                    "aws_secret_access_key": "p1-aws-secret",
                    "aws_region_name": "us-east-1",
                    "aws_service_name": "bedrock-agentcore",
                },
            }
        case _:
            return {}


def _caller_headers(auth: str, alias: str) -> dict[str, str]:
    if auth == "true-passthrough":
        return {"Authorization": f"Bearer {CALLER_TOKEN}", f"x-mcp-{alias}-authorization": "Bearer p1-per-server"}
    if auth in ("oauth-delegate", "delegate-flag", "token-exchange", "id-jag"):
        return {"Authorization": f"Bearer {CALLER_TOKEN}"}
    return {}


def _upstream_credentials(peer: McpPeer, *, alias: str, key: str) -> list[dict[str, JsonValue]]:
    """Each distinct (method, credential) pair the peer saw, which keeps background refreshes out of the record."""
    seen: dict[str, dict[str, JsonValue]] = {}  # mutable-ok: built once per cell from the peer's record
    for request in peer.drain():
        body: Final = request["body"]
        headers: Final = request["headers"]
        assert isinstance(body, dict) and isinstance(headers, dict)
        named: Final = {
            (name.decode() if isinstance(name, bytes) else name).lower(): value.decode()
            if isinstance(value, bytes)
            else value
            for name, value in headers.items()
        }
        entry = {
            "method": str(body.get("method")),
            "credentials": {
                name: _normalized(str(named[name]), alias=alias, key=key)
                for name in CREDENTIAL_HEADERS
                if name in named
            },
        }
        seen[json.dumps(entry, sort_keys=True)] = entry
    return [seen[name] for name in sorted(seen)]


def _operate(
    rig: ProfileRig, cell: Cell, peer: McpPeer, key: str, headers: Mapping[str, str]
) -> list[tuple[str, httpx.Response]]:
    client: Final = rig.gateway.client
    mcp: Final = McpCaller(rig.gateway, key, "mcp", cell.alias, headers=headers)
    rest_headers: Final = {"x-litellm-api-key": key, **headers}
    match cell.entry:
        case "mcp-tools-list":
            return [("tools/list", mcp.rpc("tools/list"))]
        case "mcp-tools-call":
            return [("tools/call", mcp.rpc("tools/call", {"name": f"{cell.alias}-add", "arguments": ADD}))]
        case "mcp-resources-prompts":
            return [("resources/list", mcp.rpc("resources/list")), ("prompts/list", mcp.rpc("prompts/list"))]
        case "rest-tools-list":
            return [
                (
                    "rest list",
                    client.get("/mcp-rest/tools/list", headers=rest_headers, params={"server_id": cell.alias}),
                )
            ]
        case "connect-challenge":
            return [
                (
                    "anonymous initialize",
                    client.post(
                        f"/{cell.alias}/mcp",
                        headers=ACCEPT,
                        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": INITIALIZE},
                    ),
                ),
                ("discovery", client.get(f"/.well-known/oauth-protected-resource/{cell.alias}/mcp")),
            ]
        case "catalog-listing":
            return [
                ("server", rig.gateway.request("GET", f"/v1/mcp/server/{cell.alias}")),
                ("health", rig.gateway.request("GET", "/v1/mcp/server/health", params={"server_ids": cell.alias})),
            ]
        case _:
            return [
                (
                    "rest call",
                    client.post(
                        "/mcp-rest/tools/call",
                        headers=rest_headers,
                        json={"name": f"{cell.alias}-add", "arguments": ADD, "server_id": cell.alias},
                    ),
                )
            ]


def _observe(rig: ProfileRig, cell: Cell) -> dict[str, JsonValue]:
    unauthorized_once: Final = [True]  # mutable-ok: the peer answers its first tool call with 401

    def add_once_unauthorized(_: Mapping[str, object]) -> Reply | Mapping[str, object]:
        if unauthorized_once[0]:
            unauthorized_once[0] = False
            return Reply(
                status=401, body=b'{"error":"unauthorized"}', headers={"WWW-Authenticate": 'Bearer realm="p1"'}
            )
        return text_result("5")

    for secret in SEEDED:
        rig.ledger.secrets.setdefault(secret, secret)
    with ExitStack() as stack:
        peer: Final = (
            stack.enter_context(scripted_peer(ScriptedTool("add", add_once_unauthorized)))
            if cell.entry == "upstream-401-retry"
            else stack.enter_context(mcp_peer(rich=True))
        )
        issuer: Final = stack.enter_context(oauth_server(mint=lambda grant: f"p1-minted-{grant}"))
        body: Final = {
            "server_id": cell.alias,
            "server_name": cell.alias,
            "alias": cell.alias,
            "allow_all_keys": False,
            **peer.registration(),
            **_server_fields(cell.auth, issuer),
            **(
                {
                    "additional_auth": [
                        {"id": "bots", "auth_type": "bearer_token", "authentication_token": PROFILE_SECRET}
                    ]
                }
                if cell.variant != "plain"
                else {}
            ),
        }
        created: Final = rig.request("POST", "/v1/mcp/server", body)
        assert created.status_code == 201, created.text
        user: Final = f"p1user_{cell.alias}"
        assert rig.request("POST", "/user/new", {"user_id": user, "auto_create_key": False}).status_code == 200
        key_response: Final = rig.request(
            "POST", "/key/generate", {"user_id": user, "object_permission": {"mcp_servers": [cell.alias]}}
        )
        assert key_response.status_code == 200, key_response.text
        key: Final = str(key_response.json()["key"])
        peer.drain()
        issuer.drain()
        answers: Final = _operate(rig, cell, peer, key, _caller_headers(cell.auth, cell.alias))
        for _, response in answers:
            rig.ledger.record(response)
        return {
            "responses": [
                {
                    "step": step,
                    "status": response.status_code,
                    "www-authenticate": _normalized(
                        response.headers.get("www-authenticate", ""), alias=cell.alias, key=key
                    ),
                    "body": _body_text(response, alias=cell.alias, key=key, variant=cell.variant),
                }
                for step, response in answers
            ],
            "upstream": _upstream_credentials(peer, alias=cell.alias, key=key),
        }


@pytest.mark.parametrize("cell", CELLS)
def test_a_server_without_a_grant_answers_exactly_as_main_does(rig: ProfileRig, cell: Cell) -> None:
    observed: Final = _observe(rig, cell)

    if RECORD_PATH is not None:
        with Path(RECORD_PATH).open("a") as record:
            record.write(json.dumps({cell.identity: observed}, sort_keys=True) + "\n")
        return
    assert observed == GOLDEN[cell.identity]


def _granted_profile(kind: str, issuer: AuthorizationServer) -> dict[str, JsonValue]:
    if kind == "static":
        return {"id": "bots", "auth_type": "bearer_token", "authentication_token": PROFILE_SECRET}
    return {
        "id": "bots",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "p1-profile-client",
        "client_secret": PROFILE_SECRET,
        "token_url": issuer.issuer + "/token",
    }


def _header_names_and_authorization(request: Mapping[str, object]) -> tuple[frozenset[str], str | None]:
    headers: Final = request["headers"]
    assert isinstance(headers, dict)
    named: Final = {
        (name.decode() if isinstance(name, bytes) else str(name)).lower(): (
            value.decode() if isinstance(value, bytes) else str(value)
        )
        for name, value in headers.items()
    }
    return frozenset(named), named.get("authorization")


@pytest.mark.parametrize(("auth", "kind", "method"), GRANTED_CELLS)
def test_a_granted_profile_replaces_the_default_auth_type_with_no_challenge_exchange_or_signing(
    rig: ProfileRig, auth: str, kind: str, method: str
) -> None:
    alias: Final = f"p1_{AUTH_TYPES.index(auth)}_{PROFILE_KINDS.index(kind)}_{GRANTED_METHODS.index(method)}_p"
    for secret in SEEDED:
        rig.ledger.secrets.setdefault(secret, secret)
    with mcp_peer(rich=True) as peer, oauth_server(mint=lambda grant: f"p1-minted-{grant}") as issuer:
        created: Final = rig.request(
            "POST",
            "/v1/mcp/server",
            {
                "server_id": alias,
                "server_name": alias,
                "alias": alias,
                "allow_all_keys": False,
                **peer.registration(),
                **_server_fields(auth, issuer),
                "additional_auth": [_granted_profile(kind, issuer)],
            },
        )
        assert created.status_code == 201, created.text
        granted: Final = rig.request(
            "POST",
            "/key/generate",
            {"object_permission": {"mcp_servers": [alias], "mcp_auth_profiles": {alias: "bots"}}},
        )
        assert granted.status_code == 200, granted.text
        peer.drain()
        issuer.drain()

        response: Final = McpCaller(rig.gateway, str(granted.json()["key"]), "server_mcp", alias).rpc(
            method, {"name": f"{alias}-add", "arguments": ADD} if method == "tools/call" else None
        )
        rig.ledger.record(response)
        seen: Final = tuple(_header_names_and_authorization(request) for request in peer.drain())
        minted: Final = issuer.token_requests()

    expected: Final = (
        "Bearer p1-minted-client_credentials" if kind == "client-credentials" else f"Bearer {PROFILE_SECRET}"
    )
    assert response.status_code == 200 and "www-authenticate" not in response.headers, response.text
    assert not observe_rpc(response).is_error, response.text
    assert ('"text":"5"' if method == "tools/call" else f'"name":"{alias}-add"') in response.text, response.text
    assert seen and {authorization for _, authorization in seen} == {expected}, seen
    assert not any(name.startswith("x-amz-") for names, _ in seen for name in names), seen
    assert {request["grant_type"] for request in minted} == (
        {"client_credentials"} if kind == "client-credentials" else set()
    ), minted
