"""The token checks a proxy admin saves on an MCP server, through the API of a running gateway."""

import json
import os
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import httpx
import jwt
import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, Scenario, eventually, held, list_value, object_value
from integration._support.database import read_rows
from integration._support.mcp import McpPeer, mcp_peer, register_mcp
from integration._support.mcp_roles import holder
from integration._support.process import OwnedState, owned_proxy
from integration._support.roles import roles_on
from integration._support.wire import Reply, Request, wire_server

AUDIENCE: Final = "api://billing-mcp"
SCOPES: Final = ("Billing.Read", "Billing.Write")
ISSUERS: Final = MappingProxyType({name: f"https://idp-{name}.example/tenant" for name in ("own", "peer")})
ROW: Final = 'SELECT to_jsonb(s) AS stored FROM "LiteLLM_MCPServerTable" s WHERE server_id = %s'
NAMED: Final = 'SELECT server_id FROM "LiteLLM_MCPServerTable" WHERE server_name LIKE %s'
NO_CHECKS: Final = MappingProxyType(
    {
        "accepted_audiences": [],
        "accepted_issuers": [],
        "accepted_scopes": [],
        "required_scopes": [],
        "scopes_jwt_field": None,
    }
)


@dataclass(frozen=True, slots=True)
class Idps:
    """Two identity providers, each publishing its own keys."""

    url: str
    keys: Mapping[str, rsa.RSAPrivateKey]

    def issuers(self, name: str) -> list[dict[str, str]]:
        return [{"issuer": ISSUERS[name], "jwks_url": f"{self.url}/{name}"}]

    def checks(self) -> dict[str, object]:
        return {
            "accepted_audiences": [AUDIENCE],
            "accepted_issuers": self.issuers("own"),
            "accepted_scopes": [SCOPES[0]],
            "required_scopes": [SCOPES[1]],
            "scopes_jwt_field": "roles",
        }

    def token(self, name: str, scopes: tuple[str, ...] = SCOPES) -> str:
        claims: Final = {
            "iss": ISSUERS[name],
            "aud": AUDIENCE,
            "exp": 4_102_444_800,
            "sub": "agent-1",
            "roles": list(scopes),
        }
        signed: Final = jwt.encode(claims, self.keys[name], algorithm="RS256", headers={"kid": name})
        return f"Bearer {signed}"


@pytest.fixture(scope="module")
def idps() -> Iterator[Idps]:
    keys: Final = {name: rsa.generate_private_key(public_exponent=65537, key_size=2048) for name in ISSUERS}

    def respond(request: Request) -> Reply:
        name: Final = request.target.rsplit("/", 1)[-1]
        public: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(keys[name].public_key()))
        return Reply(body=json.dumps({"keys": [{**public, "kid": name}]}).encode())

    with wire_server(respond) as wire:
        yield Idps(wire.url, keys)


@pytest.fixture(scope="module")
def role_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    with owned_proxy(
        session_gateway,
        tmp_path_factory.mktemp("token-checks"),
        {},
        config=roles_on(tmp_path_factory.mktemp("token-checks-config")),
        state=OwnedState.SHARED_WITH_WORKER,
    ) as proxy:
        yield proxy


def _alias() -> str:
    return f"tc{uuid.uuid4().hex[:10]}"


def _body(alias: str, url: str = "https://upstream.example/mcp", **fields: object) -> dict[str, object]:
    return {
        "server_name": alias,
        "alias": alias,
        "transport": "http",
        "url": url,
        "auth_type": "true_passthrough",
        **fields,
    }


def _server(scenario: Scenario, peer: McpPeer, alias: str, **fields: object) -> str:
    return register_mcp(scenario, peer, alias, **{"auth_type": "true_passthrough", "allow_all_keys": True, **fields})


def _read(gateway: Gateway, server_id: str, key: str | None = None) -> dict[str, object]:
    response: Final = gateway.request("GET", f"/v1/mcp/server/{server_id}", key=key)
    assert response.status_code == 200, response.text
    return object_value(response.json())


def _put(gateway: Gateway, server_id: str, fields: Mapping[str, object], key: str | None = None) -> httpx.Response:
    return gateway.request("PUT", "/v1/mcp/server", {"server_id": server_id, **fields}, key=key)


def _checks_of(server: Mapping[str, object]) -> dict[str, object]:
    return {name: server.get(name) for name in NO_CHECKS}


def _row(server_id: str) -> dict[str, object]:
    (row,) = read_rows(ROW, (server_id,))
    return object_value(row["stored"])


def _answer(gateway: Gateway, alias: str, key: str, token: str) -> int:
    """The status of a tool call that forwards ``token``."""
    return gateway.client.post(
        f"/{alias}/mcp",
        headers={
            "x-litellm-api-key": key,
            "Authorization": token,
            "Accept": "application/json, text/event-stream",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": f"{alias}-add", "arguments": {"a": 2, "b": 3}},
        },
    ).status_code


def test_token_checks_round_trip(scenario: Scenario, peer: Gateway, idps: Idps) -> None:
    """A second proxy knows the server only from its row."""
    with mcp_peer() as upstream:
        alias: Final = _alias()
        _server(scenario, upstream, alias, **idps.checks())
        key: Final = scenario.key()
        tokens: Final = (
            idps.token("own"),
            idps.token("peer"),
            idps.token("own", SCOPES[:1]),
            idps.token("own", SCOPES[1:]),
        )

        answers: Final = eventually(
            lambda: [_answer(peer, alias, key, token) for token in tokens],
            lambda seen: seen == [200, 401, 403, 403],
            seconds=60,
        )

        assert answers == [200, 401, 403, 403]


def test_token_checks_through_the_api(scenario: Scenario, idps: Idps) -> None:
    with mcp_peer() as upstream:
        gateway: Final = scenario.gateway
        alias: Final = _alias()
        checks: Final = idps.checks()
        server_id: Final = _server(scenario, upstream, alias, **checks)
        key: Final = scenario.key()
        own, other = idps.token("own"), idps.token("peer")

        assert _checks_of(_read(gateway, server_id)) == checks
        assert [_answer(gateway, alias, key, token) for token in (own, other)] == [200, 401]

        edited: Final = _put(gateway, server_id, {"accepted_issuers": idps.issuers("peer")})
        assert edited.status_code == 202, edited.text
        assert _checks_of(edited.json()) == {**checks, "accepted_issuers": idps.issuers("peer")}
        assert [_answer(gateway, alias, key, token) for token in (own, other)] == [401, 200]

        cleared: Final = _put(gateway, server_id, dict.fromkeys(NO_CHECKS))
        assert cleared.status_code == 202, cleared.text
        assert _checks_of(cleared.json()) == NO_CHECKS
        assert _checks_of(_read(gateway, server_id)) == NO_CHECKS


GOOD: Final = MappingProxyType(
    {
        "accepted_audiences": [AUDIENCE],
        "accepted_issuers": [{"issuer": ISSUERS["own"], "jwks_url": "https://idp-own.example/keys"}],
    }
)


@pytest.mark.parametrize(
    ("created", "stored", "edit"),
    [
        *(
            pytest.param(fields, {}, {"auth_type": "true_passthrough", **fields}, id=name)
            for name, fields in (
                ("scope", {**GOOD, "accepted_scopes": ["two words"]}),
                ("issuer-without-keys", {**GOOD, "accepted_issuers": [{"issuer": "billing-idp"}]}),
                ("issuer-twice", {**GOOD, "accepted_issuers": [*GOOD["accepted_issuers"]] * 2}),
                ("issuers-no-audience", {"accepted_issuers": GOOD["accepted_issuers"]}),
                ("scopes-no-audience", {"required_scopes": ["Billing.Write"]}),
                ("auth-type", {**GOOD, "auth_type": "api_key"}),
            )
        ),
        pytest.param(
            {**GOOD, "auth_type": "api_key"},
            {"auth_type": "api_key"},
            {"accepted_issuers": GOOD["accepted_issuers"]},
            id="issuers-on-a-stored-api-key-server",
        ),
    ],
)
def test_bad_token_checks_are_refused(
    scenario: Scenario, created: Mapping[str, object], stored: Mapping[str, object], edit: Mapping[str, object]
) -> None:
    gateway: Final = scenario.gateway
    refused_alias: Final = _alias()
    refused: Final = gateway.request("POST", "/v1/mcp/server", _body(refused_alias, **created))

    assert refused.status_code in (400, 422), refused.text
    assert read_rows(NAMED, (refused_alias,)) == []

    with mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), **stored)
        before: Final = _row(server_id)

        edited: Final = _put(gateway, server_id, edit)

        assert edited.status_code in (400, 422), edited.text
        assert _row(server_id) == before


def test_a_dashboard_edit_keeps_token_checks(scenario: Scenario, idps: Idps) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as upstream:
        alias: Final = _alias()
        server_id: Final = _server(scenario, upstream, alias, **idps.checks())

        for auth_type in ("true_passthrough", "oauth_delegate", "api_key"):
            dashboard: dict[str, object] = {
                **_body(alias, upstream.url, auth_type=auth_type),
                "description": "billing",
                "mcp_info": {"server_name": alias, "description": "billing"},
                "mcp_access_groups": [],
                "allowed_tools": [],
                "extra_headers": [],
                "static_headers": {},
                "oauth_passthrough": False,
                "delegate_auth_to_upstream": False,
                "allow_all_keys": False,
                "available_on_public_internet": True,
            }
            edited: httpx.Response = _put(gateway, server_id, dashboard)

            assert edited.status_code == 202, edited.text
            assert edited.json()["auth_type"] == auth_type
            assert _checks_of(_read(gateway, server_id)) == idps.checks()


@pytest.mark.parametrize("reader", ["internal-user", "virtual-key", "role"])
def test_token_checks_are_hidden_from_non_admins(role_proxy: Gateway, idps: Idps, reader: str) -> None:
    with role_proxy.scenario() as scenario, mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), **idps.checks())
        key: Final = (
            holder(scenario, "mcp.server.read")
            if reader == "role"
            else scenario.key(
                user_id=scenario.user(user_role="internal_user"),
                **({"allowed_routes": ["/v1/mcp/server"]} if reader == "virtual-key" else {}),
            )
        )
        listed: Final = role_proxy.request("GET", "/v1/mcp/server", key=key)
        assert listed.status_code == 200, listed.text

        (shown,) = [
            server for server in map(object_value, list_value(listed.json())) if server["server_id"] == server_id
        ]

        assert _checks_of(_read(role_proxy, server_id)) == idps.checks()
        assert _checks_of(shown) == NO_CHECKS


@pytest.mark.parametrize("field", sorted(NO_CHECKS))
def test_token_checks_need_a_proxy_admin(role_proxy: Gateway, idps: Idps, field: str) -> None:
    with role_proxy.scenario() as scenario, mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), auth_type="none", allow_all_keys=False)
        role: Final = holder(scenario, "mcp.server.create", "mcp.server.connection.update", "mcp.server.read")
        member: Final = scenario.key(team_id=scenario.team())
        sent: Final = {field: idps.checks()[field]}
        alias: Final = _alias()
        body: Final = _body(alias, auth_type="none", **sent)

        refused: Final = (
            role_proxy.request("POST", "/v1/mcp/server", body, key=role),
            _put(role_proxy, server_id, sent, key=role),
            role_proxy.request("POST", "/v1/mcp/server/register", body, key=member),
        )

        assert [response.status_code for response in refused] == [403, 403, 403], [r.text for r in refused]
        assert read_rows(NAMED, (alias,)) == []
        assert _checks_of(_read(role_proxy, server_id)) == NO_CHECKS


def test_a_preview_applies_token_checks(scenario: Scenario, idps: Idps) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as upstream:
        alias: Final = _alias()
        server_id: Final = _server(scenario, upstream, alias, **idps.checks())
        other: Final = {"accepted_issuers": idps.issuers("peer")}

        def reaches_upstream(sent: Mapping[str, object], token_idp: str) -> bool:
            upstream.drain()
            preview: Final = gateway.client.post(
                "/mcp-rest/test/tools/list",
                json={**_body(alias, upstream.url), "server_id": server_id, **sent},
                headers={"x-litellm-api-key": gateway.key, "Authorization": idps.token(token_idp)},
            )
            assert preview.status_code in (200, 401), preview.text
            return any(call["body"].get("method") == "tools/list" for call in upstream.drain())

        reached: Final = [
            reaches_upstream(sent, token_idp)
            for sent, token_idp in (({}, "own"), ({}, "peer"), (other, "own"), (other, "peer"))
        ]

        assert reached == [True, False, False, True]


def test_a_preview_without_token_checks_uses_the_saved_server(scenario: Scenario) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as saved, mcp_peer() as typed:
        alias: Final = _alias()
        server_id: Final = _server(scenario, saved, alias)
        saved.drain()

        preview: Final = gateway.client.post(
            "/mcp-rest/test/tools/list",
            json={**_body(alias, typed.url), "server_id": server_id},
            headers={"x-litellm-api-key": gateway.key, "Authorization": " ".join(("Bearer", "upstream-token"))},
        )

        assert preview.status_code == 200, preview.text
        assert "tools/list" in [call["body"].get("method") for call in saved.drain()]
        assert typed.drain() == ()


@pytest.mark.parametrize(
    "switch",
    [
        {"auth_type": "none", "extra_headers": ["Authorization"]},
        {"auth_type": "none", "oauth_passthrough": True},
        {"auth_type": "oauth2", "delegate_auth_to_upstream": True},
    ],
    ids=["forwarded-header", "passthrough", "delegated"],
)
def test_a_switch_cannot_forward_unchecked(scenario: Scenario, idps: Idps, switch: Mapping[str, object]) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), **idps.checks())
        before: Final = _row(server_id)

        refused: Final = _put(gateway, server_id, switch)

        assert refused.status_code == 400, refused.text
        assert "token checks need" in refused.text
        assert _row(server_id) == before


@pytest.mark.parametrize("reverse", [False, True], ids=["first-then-second", "second-then-first"])
@pytest.mark.parametrize(
    ("stored", "first", "second"),
    [
        (
            {"accepted_audiences": [AUDIENCE]},
            {"accepted_issuers": GOOD["accepted_issuers"]},
            {"accepted_audiences": []},
        ),
        ({"accepted_audiences": [AUDIENCE]}, {"required_scopes": ["Billing.Read"]}, {"accepted_audiences": []}),
        ({}, {"accepted_audiences": [AUDIENCE]}, {"auth_type": "none", "extra_headers": ["Authorization"]}),
        ({"accepted_audiences": [AUDIENCE]}, {"auth_type": "none"}, {"extra_headers": ["Authorization"]}),
    ],
    ids=["issuers", "scopes", "auth-type", "forwarded-header"],
)
def test_overlapping_edits_keep_an_audience(
    scenario: Scenario,
    stored: Mapping[str, object],
    first: Mapping[str, object],
    second: Mapping[str, object],
    reverse: bool,
) -> None:
    gateway: Final = scenario.gateway
    queued: Final = (
        "WITH RECURSIVE queued(pid) AS (SELECT %s::int UNION SELECT a.pid FROM pg_stat_activity a, queued q "
        "WHERE q.pid = ANY(pg_blocking_pids(a.pid))) SELECT count(*)::int - 1 AS n FROM queued"
    )
    with mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), **stored)
        ordered: Final = (second, first) if reverse else (first, second)
        before: Final = _row(server_id)

        with ThreadPoolExecutor(max_workers=2) as senders:
            with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
                lock.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', (server_id,))
                pid: Final = str(lock.info.backend_pid)

                def wait_for(count: int) -> None:
                    eventually(lambda: read_rows(queued, (pid,)), lambda rows: rows[0]["n"] >= count)

                earlier: Final = senders.submit(_put, gateway, server_id, ordered[0])
                wait_for(1)
                later: Final = senders.submit(_put, gateway, server_id, ordered[1])
                wait_for(2)
            statuses: Final = [earlier.result().status_code, later.result().status_code]

        row: Final = _row(server_id)
        assert statuses == [202, 400]
        assert all(row[name] != before[name] for name in ordered[0])
        assert {name: row[name] for name in ordered[1]} == {name: before[name] for name in ordered[1]}


def test_a_server_without_token_checks_is_unchanged(scenario: Scenario) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), auth_type="none")

        for fields in (
            {"extra_headers": ["Authorization"]},
            {"oauth_passthrough": True},
            {"auth_type": "oauth2", "delegate_auth_to_upstream": True},
            {"auth_type": "api_key", "delegate_auth_to_upstream": False},
        ):
            saved: httpx.Response = _put(gateway, server_id, fields)

            assert saved.status_code == 202, saved.text
            assert {name: saved.json()[name] for name in fields} == fields

        row: Final = _row(server_id)
        assert (row["accepted_issuers"], row["scopes_jwt_field"]) == (None, None)
        assert [row[name] for name in ("accepted_audiences", "accepted_scopes", "required_scopes")] == [[], [], []]


def test_empty_token_checks_need_no_admin(role_proxy: Gateway) -> None:
    """A read returns the fields empty, so a copy of what a non-admin read carries them."""
    with role_proxy.scenario() as scenario:
        role: Final = holder(scenario, "mcp.server.create", "mcp.server.read")
        member: Final = scenario.key(team_id=scenario.team())

        copies: Final = tuple(
            role_proxy.request("POST", path, _body(_alias(), auth_type="none", **NO_CHECKS), key=key)
            for path, key in (("/v1/mcp/server", role), ("/v1/mcp/server/register", member))
        )
        for copy in copies:
            if copy.status_code == 201:
                scenario.cleanups.callback(role_proxy.request, "DELETE", f"/v1/mcp/server/{copy.json()['server_id']}")

        assert [copy.status_code for copy in copies] == [201, 201], [copy.text for copy in copies]


@pytest.mark.parametrize(
    "edit",
    [{"extra_headers": ["X-Trace"]}, {"oauth_passthrough": True}],
    ids=["extra-headers", "passthrough"],
)
def test_an_edit_waits_for_a_busy_row(scenario: Scenario, edit: Mapping[str, object]) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), auth_type="none")

        with ThreadPoolExecutor(max_workers=1) as sender:
            with psycopg.connect(os.environ["DATABASE_URL"]) as lock:
                lock.execute('SELECT 1 FROM "LiteLLM_MCPServerTable" WHERE server_id = %s FOR UPDATE', (server_id,))
                waiting: Final = sender.submit(_put, gateway, server_id, edit)
                # Longer than the database client's own limits for a transaction.
                held(waiting.done, lambda done: not done, holding=7, seconds=12)

            saved: Final = waiting.result()

        assert saved.status_code == 202, saved.text
        assert {name: saved.json()[name] for name in edit} == edit


@pytest.mark.parametrize("field", ["alias", "is_byok"], ids=["rename", "kind"])
def test_an_edit_of_something_else_keeps_the_token_checks(scenario: Scenario, field: str) -> None:
    gateway: Final = scenario.gateway
    with mcp_peer() as upstream:
        server_id: Final = _server(scenario, upstream, _alias(), accepted_audiences=["billing-api"])
        edit: Final = {field: _alias() if field == "alias" else False}

        saved: Final = _put(gateway, server_id, edit)

        assert saved.status_code == 202, saved.text
        assert saved.json()["accepted_audiences"] == ["billing-api"]


def test_token_checks_save_on_a_row_whose_env_vars_are_json_text(scenario: Scenario) -> None:
    with mcp_peer() as upstream:
        env_vars: Final = [{"name": "REGION", "value": "", "scope": "user"}]
        server_id: Final = _server(scenario, upstream, _alias(), env_vars=env_vars)
        with psycopg.connect(os.environ["DATABASE_URL"]) as rows:
            rows.execute(
                'UPDATE "LiteLLM_MCPServerTable" SET env_vars = to_jsonb(env_vars::text) WHERE server_id = %s',
                (server_id,),
            )
        assert isinstance(_row(server_id)["env_vars"], str)

        saved: Final = _put(scenario.gateway, server_id, {"accepted_audiences": ["billing-api"]})

        assert saved.status_code == 202, saved.text
        assert saved.json()["accepted_audiences"] == ["billing-api"]


def test_null_token_checks_are_unset_on_create(scenario: Scenario) -> None:
    gateway: Final = scenario.gateway
    member: Final = scenario.key(team_id=scenario.team())
    lists: Final = tuple(name for name, empty in NO_CHECKS.items() if empty == [])

    created: Final = tuple(
        gateway.request("POST", path, _body(_alias(), auth_type="none", **dict.fromkeys(lists)), key=key)
        for path, key in (("/v1/mcp/server", None), ("/v1/mcp/server/register", member))
    )
    for response in created:
        if response.status_code == 201:
            scenario.cleanups.callback(gateway.request, "DELETE", f"/v1/mcp/server/{response.json()['server_id']}")

    assert [response.status_code for response in created] == [201, 201], [response.text for response in created]
    for response in created:
        saved: dict[str, object] = _read(gateway, response.json()["server_id"])
        assert not any(saved.get(name) for name in lists), saved
