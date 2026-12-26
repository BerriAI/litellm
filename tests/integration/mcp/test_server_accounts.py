"""``additional_auth`` on POST and PUT /v1/mcp/server, and what the server reads show of it."""

import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import httpx
import pytest
from integration._support.auth_accounts import (
    Cluster,
    account_cluster,
    bearer,
    grants_of,
    joined_pod,
    key_hash,
    key_holder,
    refused_writes,
    rows_of_server,
    seed_accounts,
    tickets_server,
    use_cluster_database,
    user_key,
    write_grants,
)
from integration._support.auth_profiles import (
    SIGNING_VALUE,
    bearer_profile,
    machine_profile,
    stored_profiles,
)
from integration._support.client import Gateway, Scenario, eventually, list_value, object_value, string_value
from integration._support.database import read_rows, write_rows
from integration._support.mcp import call_tool, mcp_peer, tool_calls
from integration._support.oauth_server import oauth_server
from integration._support.process import owned_proxy_process
from psycopg import sql
from pydantic import JsonValue, TypeAdapter

from litellm.proxy.mcp_server.stored_auth_profiles import decrypt_auth_profiles

_SERVERS: Final = "LiteLLM_MCPServerTable"
_CONFIGURED: Final = "configured-tickets"
_YAML_TOKEN_URL: Final = "https://issuer.invalid/token?tenant=yaml-query"


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    configured: Final = {
        "url": "https://upstream.invalid/mcp",
        "transport": "http",
        "server_id": _CONFIGURED,
        "additional_auth": [
            bearer_profile("yaml-build", "yaml-token"),
            {
                **machine_profile("yaml-robot", _YAML_TOKEN_URL, client_secret="yaml-secret"),
                "client_id": "yaml-client",
            },
        ],
    }
    with account_cluster(
        tmp_path_factory.mktemp("server-accounts"), sections={"mcp_servers": {"configured": configured}}
    ) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


def _view(identity: str, auth_type: str = "bearer_token", **settings: object) -> dict[str, object]:
    return {"id": identity, "auth_type": auth_type, **settings}


def _without_token_urls(views: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{name: value for name, value in view.items() if name != "token_url"} for view in views]


def _secrets(server_id: str) -> dict[str, tuple[str | None, ...]]:
    stored: Final = stored_profiles(server_id)
    profiles: Final = decrypt_auth_profiles(server_id, stored, signing_key=SIGNING_VALUE)
    assert isinstance(profiles, tuple), profiles
    return {
        profile.id: tuple(
            secret.get_secret_value() if secret else None
            for secret in (
                (profile.authentication_token,)
                if profile.auth_type == "bearer_token"
                else (profile.client_id, profile.client_secret)
            )
        )
        for profile in profiles
    }


def _body(url: str, server_id: str, **fields: JsonValue) -> dict[str, JsonValue]:
    name: Final = "accounts" + uuid.uuid4().hex[:8]
    return {"server_id": server_id, "server_name": name, "alias": name, "transport": "http", "url": url, **fields}


def _put(pod: Gateway, server_id: str, **fields: JsonValue) -> dict[str, JsonValue]:
    response: Final = pod.request("PUT", "/v1/mcp/server", {"server_id": server_id, **fields})
    assert response.status_code == 202, response.text
    return object_value(response.json())


def _shown(pod: Gateway, server_id: str, key: str) -> tuple[object, object]:
    one: Final = pod.request("GET", f"/v1/mcp/server/{server_id}", key=key)
    every: Final = pod.request("GET", "/v1/mcp/server", key=key)
    assert (one.status_code, every.status_code) == (200, 200), f"{one.text} {every.text}"
    (entry,) = [item for item in list_value(every.json()) if object_value(item)["server_id"] == server_id]
    return one.json().get("additional_auth"), object_value(entry).get("additional_auth")


def test_create_with_accounts(pod: Gateway, scenario: Scenario) -> None:
    with mcp_peer() as peer, oauth_server() as issuer:
        server: Final = str(uuid.uuid4())
        token_url: Final = issuer.issuer + "/token?tenant=stored-query"
        machine: Final = {
            **machine_profile("robot", token_url),
            "scopes": ["read"],
            "token_endpoint_auth_method": "client_secret_basic",
        }
        body: Final = _body(
            peer.url,
            server,
            description="as sent",
            additional_auth=[bearer_profile("build", "build-token"), machine],
        )
        created: Final = pod.request("POST", "/v1/mcp/server", body)
        scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{server}")
        assert created.status_code == 201, created.text
        expected: Final = [
            _view("build"),
            _view(
                "robot",
                "oauth2",
                oauth2_flow="client_credentials",
                token_url=token_url,
                scopes=["read"],
                token_endpoint_auth_method="client_secret_basic",
            ),
        ]

        assert created.json()["additional_auth"] == expected
        for name in ("server_name", "alias", "transport", "url", "description"):
            assert created.json()[name] == body[name], name
        written: Final = str(stored_profiles(server))
        assert not any(secret in written for secret in ("build-token", "stub-secret", "stub-client"))
        secrets: Final = {"build": ("build-token",), "robot": ("stub-client", "stub-secret")}
        assert _secrets(server) == secrets
        for shown in _shown(pod, server, pod.key):
            assert shown == expected
        for shown in _shown(pod, server, user_key(scenario, "proxy_admin_viewer")):
            assert shown == _without_token_urls(expected)
        member: Final = user_key(scenario, "internal_user", object_permission={"mcp_servers": [server]})
        assert _shown(pod, server, member) == (None, None)

        read_back: Final = _shown(pod, server, pod.key)[0]
        assert isinstance(read_back, list)
        assert _put(pod, server, additional_auth=read_back)["additional_auth"] == expected
        assert _secrets(server) == secrets


def test_yaml_server_accounts(pod: Gateway, scenario: Scenario) -> None:
    expected: Final = [
        _view("yaml-build"),
        _view("yaml-robot", "oauth2", oauth2_flow="client_credentials", token_url=_YAML_TOKEN_URL),
    ]
    viewer: Final = user_key(scenario, "proxy_admin_viewer")
    for key, seen in ((pod.key, expected), (viewer, _without_token_urls(expected))):
        for shown in _shown(pod, _CONFIGURED, key):
            assert shown == seen
        answers: Final = tuple(
            pod.request("GET", path, key=key).text for path in (f"/v1/mcp/server/{_CONFIGURED}", "/v1/mcp/server")
        )
        for answer in answers:
            assert not any(value in answer for value in ("yaml-token", "yaml-secret", "yaml-client"))
    member: Final = user_key(scenario, "internal_user", object_permission={"mcp_servers": [_CONFIGURED]})
    virtual: Final = scenario.key(object_permission={"mcp_servers": [_CONFIGURED]})
    for key in (member, virtual):
        assert _shown(pod, _CONFIGURED, key) == (None, None)

    write_rows(
        "INSERT INTO \"LiteLLM_MCPServerTable\" (server_id, transport, url) VALUES (%s, 'http', %s)",
        (_CONFIGURED, "https://upstream.invalid/mcp"),
    )
    scenario.cleanups.callback(write_rows, 'DELETE FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (_CONFIGURED,))
    assert _shown(pod, _CONFIGURED, pod.key) == (None, None)
    seed_accounts(_CONFIGURED, "row")
    assert _shown(pod, _CONFIGURED, pod.key) == ([_view("row")], [_view("row")])


def test_update_meanings(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario, "keep", "change", "drop") as tickets, oauth_server() as issuer:
        server: Final = tickets.server
        before: Final = stored_profiles(server)

        unchanged: Final = _put(pod, server, description="edited")
        assert unchanged.get("additional_auth") == [_view("keep"), _view("change"), _view("drop")]
        assert stored_profiles(server) == before

        answer: Final = _put(
            pod,
            server,
            additional_auth=[
                bearer_profile("keep", None),
                bearer_profile("change", "changed-token"),
                bearer_profile("add", "add-token"),
            ],
        )
        assert answer["additional_auth"] == [_view("keep"), _view("change"), _view("add")]
        assert _secrets(server) == {"keep": ("keep-token",), "change": ("changed-token",), "add": ("add-token",)}

        machine: Final = {**machine_profile("robot", issuer.issuer + "/token"), "scopes": ["read"]}
        _put(pod, server, additional_auth=[bearer_profile("keep", None), machine])
        read_back: Final = _shown(pod, server, pod.key)[0]
        assert isinstance(read_back, list)
        secrets: Final = _secrets(server)
        assert _put(pod, server, additional_auth=read_back)["additional_auth"] == read_back
        assert _secrets(server) == secrets

        for emptied in (None, []):
            _put(pod, server, additional_auth=[bearer_profile("again", "again-token")])
            assert _secrets(server) == {"again": ("again-token",)}
            assert _put(pod, server, additional_auth=emptied)["additional_auth"] == []
            assert _shown(pod, server, pod.key) == ([], [])
            assert stored_profiles(server) == []

    with tickets_server(scenario) as plain:
        assert "additional_auth" not in _put(pod, plain.server, additional_auth=[])
        assert stored_profiles(plain.server) is None


_KINDS_WITHOUT_ACCOUNTS: Final = pytest.mark.parametrize(
    "kind",
    (
        {"transport": "stdio", "command": "python3", "args": ["-V"]},
        {"is_byok": True},
        {"spec_path": "https://upstream.invalid/openapi.json"},
        {"auth_type": "true_passthrough"},
    ),
    ids=("stdio", "byok", "openapi", "true_passthrough"),
)


@_KINDS_WITHOUT_ACCOUNTS
def test_wrong_server_kind(pod: Gateway, scenario: Scenario, kind: Mapping[str, JsonValue]) -> None:
    accounts: Final[list[JsonValue]] = [bearer_profile("build", "build-token")]
    created: Final = str(uuid.uuid4())
    scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{created}")
    posted: Final = pod.request(
        "POST",
        "/v1/mcp/server",
        _body("https://upstream.invalid/mcp", created, **kind, additional_auth=accounts),
    )
    assert posted.status_code == 400 and "additional_auth" in posted.text, posted.text
    assert not rows_of_server(created)

    with tickets_server(scenario) as tickets:
        before: Final = rows_of_server(tickets.server)
        turned: Final = pod.request(
            "PUT",
            "/v1/mcp/server",
            {"server_id": tickets.server, "description": "edited", **kind, "additional_auth": accounts},
        )
        assert turned.status_code == 400 and "additional_auth" in turned.text, turned.text
        assert rows_of_server(tickets.server) == before
    for missing in (f"unknown-{uuid.uuid4().hex}", _CONFIGURED):
        absent = pod.request("PUT", "/v1/mcp/server", {"server_id": missing, "additional_auth": accounts})
        assert absent.status_code == 404, absent.text


@_KINDS_WITHOUT_ACCOUNTS
def test_accounts_keep_a_server_a_kind_that_takes_them(
    pod: Gateway, scenario: Scenario, kind: Mapping[str, JsonValue], tmp_path: Path
) -> None:
    # A spec that loads, so that the edits which are allowed answer 202.
    spec: Final = tmp_path / "openapi.json"
    spec.write_text('{"openapi": "3.0.0", "info": {"title": "t", "version": "1"}, "paths": {}}')
    sent: Final[Mapping[str, JsonValue]] = {**kind, "spec_path": str(spec)} if "spec_path" in kind else kind
    with tickets_server(scenario, "build") as holding, tickets_server(scenario) as plain:
        before: Final = rows_of_server(holding.server)
        kept: Final = pod.request(
            "PUT", "/v1/mcp/server", {"server_id": holding.server, "description": "edited", **sent}
        )
        assert kept.status_code == 400 and "additional_auth" in kept.text, kept.text
        assert rows_of_server(holding.server) == before

        _put(pod, plain.server, **sent)
        _put(pod, holding.server, **sent, additional_auth=[])
        assert stored_profiles(holding.server) == []
        _put(pod, holding.server, **sent)


def test_a_key_with_an_account_never_reaches_the_servers_own_login(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario, "build", static_headers={"X-Api-Key": "static-value"}) as tickets:
        server: Final = tickets.server
        key: Final = scenario.key(object_permission={"mcp_servers": [server]})
        write_grants(key_holder(key), {server: "build"})
        tickets.settles((pod,), key, bearer("build-token"))

        switched: Final = pod.request("PUT", "/v1/mcp/server", {"server_id": server, "auth_type": "true_passthrough"})

        assert switched.status_code == 400, switched.text
        tickets.peer.drain()
        called: Final = pod.client.post(
            "/mcp-rest/tools/call",
            headers={"Authorization": f"Bearer {key}"},
            json={"server_id": server, "name": f"{tickets.alias}-add", "arguments": {"a": 2, "b": 3}},
        )
        assert called.status_code == 200, called.text
        headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(tool_calls(tickets.peer.drain())[0]["headers"])
        assert headers[b"authorization"] == b"Bearer build-token"


def test_a_renamed_account_keeps_its_holders(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario, "Build") as tickets:
        server: Final = tickets.server
        key: Final = scenario.key(object_permission={"mcp_servers": [server]})
        write_grants(key_holder(key), {server: "Build"})
        tickets.settles((pod,), key, bearer("Build-token"))

        renamed: Final = _put(pod, server, additional_auth=[bearer_profile("build", None)])

        assert renamed["additional_auth"] == [_view("build")]
        assert "broken_assignments" not in renamed
        assert _secrets(server) == {"build": ("Build-token",)}
        tickets.settles((pod,), key, bearer("Build-token"))


def _generate(pod: Gateway, server: str, account: str) -> httpx.Response:
    permission: Final = {"mcp_servers": [server], "mcp_auth_profiles": {server: account}}
    return pod.request("POST", "/key/generate", {"object_permission": permission})


@pytest.mark.parametrize(
    "account, sent",
    (
        (bearer_profile("build", "build-token"), b"Bearer build-token"),
        ({"id": "build", "auth_type": "api_key", "authentication_token": "build-token"}, None),
    ),
    ids=("bearer", "api-key"),
)
def test_a_new_key_uses_an_account_saved_through_the_api(
    pod: Gateway, scenario: Scenario, account: dict[str, JsonValue], sent: bytes | None
) -> None:
    with tickets_server(scenario) as tickets:
        server: Final = tickets.server
        _put(pod, server, additional_auth=[account])
        generated: Final = eventually(
            lambda: _generate(pod, server, "BUILD"), lambda answer: answer.status_code == 200, seconds=30
        )
        key: Final = string_value(generated.json()["key"])
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
        assert grants_of(key_holder(key)) == {server: "build"}
        tickets.peer.drain()
        called: Final = call_tool(pod, key, server, f"{tickets.alias}-add", {"a": 2, "b": 3})
        assert called.status_code == 200, called.text
        headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(tool_calls(tickets.peer.drain())[0]["headers"])
        assert (headers.get(b"authorization") or headers[b"x-api-key"]) == (sent or b"build-token")
        assert _generate(pod, server, "absent").status_code == 400


def test_a_pod_with_a_stale_server_never_uses_the_default_account(
    pod: Gateway, scenario: Scenario, cluster: Cluster, tmp_path: Path
) -> None:
    with (
        tickets_server(scenario) as tickets,
        joined_pod(cluster, tmp_path, {"PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": "3600"}) as stale,
    ):
        server: Final = tickets.server
        plain: Final = scenario.key(object_permission={"mcp_servers": [server]})
        tickets.settles((pod, stale), plain, bearer("default-bearer"))

        # Written by SQL, so nothing tells the other pod to reload.
        seed_accounts(server, "new")

        generated: Final = eventually(
            lambda: _generate(pod, server, "new"), lambda answer: answer.status_code == 200, seconds=30
        )
        key: Final = string_value(generated.json()["key"])
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
        tickets.settles((pod,), key, bearer("new-token"))
        # A call may refresh the server first. Either way it never carries the default credential.
        assert tickets.credential(stale, key) in ((500, None), bearer("new-token"))
        # A key request reads the servers as a call does, so this pod now accepts the account.
        again: Final = _generate(stale, server, "new")
        assert again.status_code == 200, again.text
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [again.json()["key"]]})


def test_another_pod_makes_the_key_at_once(pod: Gateway, scenario: Scenario, cluster: Cluster, tmp_path: Path) -> None:
    with (
        tickets_server(scenario) as tickets,
        joined_pod(cluster, tmp_path, {"PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": "3600"}) as other,
    ):
        _put(pod, tickets.server, additional_auth=[bearer_profile("build", "build-token")])
        added: Final = _generate(other, tickets.server, "build")
        assert added.status_code == 200, added.text
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [added.json()["key"]]})

        server: Final = str(uuid.uuid4())
        body: Final = _body(
            "https://upstream.invalid/mcp", server, additional_auth=[bearer_profile("build", "build-token")]
        )
        created: Final = pod.request("POST", "/v1/mcp/server", body)
        assert created.status_code == 201, created.text
        scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{server}")
        made: Final = _generate(other, server, "build")
        assert made.status_code == 200, made.text
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [made.json()["key"]]})


def test_a_saved_account_gets_a_token_from_a_private_token_url(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario) as tickets, oauth_server(mint=lambda _: "robot-token") as issuer:
        _put(pod, tickets.server, additional_auth=[machine_profile("robot", issuer.issuer + "/token")])
        generated: Final = _generate(pod, tickets.server, "robot")
        assert generated.status_code == 200, generated.text
        key: Final = string_value(generated.json()["key"])
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
        tickets.settles((pod,), key, bearer("robot-token"))


_MANY_HOLDERS: Final = """WITH made AS (
    INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers, mcp_auth_profiles)
    SELECT %s || n, ARRAY[%s], jsonb_build_object(%s::text, 'used') FROM generate_series(1, 101) n
    RETURNING object_permission_id
)
INSERT INTO "LiteLLM_VerificationToken" (token, object_permission_id)
SELECT object_permission_id, object_permission_id FROM made"""


def test_remove_in_use(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario, "used", "unused") as tickets:
        server: Final = tickets.server
        key: Final = scenario.key(object_permission={"mcp_servers": [server]})
        write_grants(key_holder(key), {server: "used"})
        tickets.settles((pod,), key, bearer("used-token"))

        assert "broken_assignments" not in _put(pod, server, additional_auth=[bearer_profile("used", None)])
        broken: Final = _put(pod, server, additional_auth=[])["broken_assignments"]

        assert broken == {"holders": [{"kind": "key", "id": key_hash(key)}], "total": 1}
        assert grants_of(key_holder(key)) == {server: "used"}
        tickets.settles((pod,), key, (500, None))
        refused: Final = call_tool(pod, key, server, f"{tickets.alias}-add", {"a": 2, "b": 3})
        assert "auth profile 'used' granted for MCP server" in refused.text and "does not exist" in refused.text, (
            refused.text
        )
        assert not tool_calls(tickets.peer.drain())

        prefix: Final = f"holder-{uuid.uuid4().hex}-"
        write_rows(_MANY_HOLDERS, (prefix, server, server))
        _put(pod, server, additional_auth=[bearer_profile("used", "used-token")])
        crowd: Final = object_value(_put(pod, server, additional_auth=None)["broken_assignments"])
        assert (len(list_value(crowd["holders"])), crowd["total"]) == (100, 102)


@pytest.mark.parametrize("failing", ("server-row", "accounts", "commit"))
def test_all_or_nothing(pod: Gateway, scenario: Scenario, failing: str) -> None:
    accounts: Final[list[JsonValue]] = [bearer_profile("build", "build-token")]
    created: Final = str(uuid.uuid4())
    scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{created}")

    def condition(server_id: str) -> sql.Composable:
        identity: Final = sql.SQL("NEW.server_id = {}").format(sql.Literal(server_id))
        if failing == "server-row":
            return identity
        return sql.SQL("{} AND NEW.additional_auth IS NOT NULL").format(identity)

    with mcp_peer() as peer:
        body: Final = _body(peer.url, created, additional_auth=accounts)
        with refused_writes(_SERVERS, condition(created), at_commit=failing == "commit"):
            refused: Final = pod.request("POST", "/v1/mcp/server", body)
        assert refused.status_code >= 400, refused.text
        assert not rows_of_server(created)
        saved: Final = pod.request("POST", "/v1/mcp/server", body)
        assert saved.status_code == 201, saved.text
        assert _secrets(created) == {"build": ("build-token",)}

    with tickets_server(scenario, "old") as tickets:
        server: Final = tickets.server
        before: Final = rows_of_server(server)
        edit: Final[dict[str, JsonValue]] = {"server_id": server, "description": "edited", "additional_auth": accounts}
        with refused_writes(_SERVERS, condition(server), at_commit=failing == "commit"):
            # As on main, a PUT that hits a database error drops its connection, so it must not be reused.
            rejected: Final = pod.request("PUT", "/v1/mcp/server", edit, headers={"Connection": "close"})
        assert rejected.status_code >= 400, rejected.text
        assert rows_of_server(server) == before
        accepted: Final = pod.request("PUT", "/v1/mcp/server", edit)
        assert accepted.status_code == 202, accepted.text
        assert _secrets(server) == {"build": ("build-token",)}


def test_requests_without_the_field(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario, "kept") as tickets:
        server: Final = tickets.server
        before: Final = stored_profiles(server)
        team: Final = scenario.team()
        member: Final = scenario.key(team_id=team)
        suffix: Final = uuid.uuid4().hex[:8]
        sent: Final = (
            (pod.request("PUT", "/v1/mcp/server", {"server_id": server, "description": "edited"}), 202),
            (pod.request("POST", f"/v1/mcp/server/{server}/pin"), 200),
            (pod.request("DELETE", f"/v1/mcp/server/{server}/pin"), 200),
            (
                pod.request("POST", "/v1/mcp/server/register", _body(tickets.peer.url, str(uuid.uuid4())), key=member),
                201,
            ),
            (
                pod.request(
                    "POST", "/v1/mcp/server/import", {"mcpServers": {"imported" + suffix: {"url": tickets.peer.url}}}
                ),
                200,
            ),
            (
                pod.request("POST", "/v1/mcp/server/oauth/session", _body(tickets.peer.url, str(uuid.uuid4()))),
                200,
            ),
        )
        for response, status in sent:
            assert response.status_code == status, response.text
            assert "broken_assignments" not in response.text
        for response, _ in sent[3:]:
            assert "additional_auth" not in response.text
        assert stored_profiles(server) == before
        key: Final = scenario.key(object_permission={"mcp_servers": [server]})
        assert call_tool(pod, key, server, f"{tickets.alias}-add", {"a": 2, "b": 3}).status_code == 200
        assert tool_calls(tickets.peer.drain())


_CANARIES: Final = ("canary-token", "canary-secret", "canary-client")


def _secret_accounts(**changes: JsonValue) -> list[JsonValue]:
    machine: Final = {**machine_profile("robot", client_secret="canary-secret"), "client_id": "canary-client"}
    return [bearer_profile("build", "canary-token"), {**machine, **changes}]


def test_no_secret_leaves(pod: Gateway, scenario: Scenario, cluster: Cluster, tmp_path: Path) -> None:
    with owned_proxy_process(pod, tmp_path, cluster.environment) as owned, mcp_peer() as peer:
        candidate: Final = owned.gateway
        server: Final = str(uuid.uuid4())
        scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{server}")
        valid: Final = _body(peer.url, server, additional_auth=_secret_accounts())
        answers: Final = [
            candidate.request("POST", "/v1/mcp/server", valid),
            candidate.request("POST", "/v1/mcp/server", {**valid, "transport": "canary"}),
            *(
                candidate.request("PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": refused})
                for refused in (
                    _secret_accounts(token_url="not-a-url"),
                    _secret_accounts(id="build"),
                    _secret_accounts(unknown="canary-secret"),
                    {"accounts": _secret_accounts()},
                )
            ),
            candidate.request("PUT", "/v1/mcp/server", {"server_id": server, "additional_auth": _secret_accounts()}),
            candidate.request("GET", f"/v1/mcp/server/{server}"),
        ]
        assert [answer.status_code for answer in answers] == [201, 422, 400, 400, 400, 400, 202, 200], [
            answer.text for answer in answers
        ]
        assert [object_value(entry)["id"] for entry in list_value(answers[-1].json()["additional_auth"])] == [
            "build",
            "robot",
        ]
        audit: Final = read_rows(
            'SELECT before_value::text AS before, updated_values::text AS after FROM "LiteLLM_AuditLog" '
            "WHERE object_id = %s",
            (server,),
        )
        seen: Final = "".join((*(answer.text for answer in answers), str(audit), owned.log.read_text(errors="replace")))
        assert not [canary for canary in _CANARIES if canary in seen]


def _updated_at(server_id: str) -> object:
    (row,) = read_rows('SELECT updated_at::text FROM "LiteLLM_MCPServerTable" WHERE server_id = %s', (server_id,))
    return row["updated_at"]


def test_accounts_only_edits(pod: Gateway, scenario: Scenario) -> None:
    """Other pods reload a row only when updated_at moves, and null or [] resets a server that takes no accounts."""
    with tickets_server(scenario) as tickets:
        server: Final = tickets.server
        before: Final = _updated_at(server)
        _put(pod, server, additional_auth=[bearer_profile("build", "build-token")])
        assert _updated_at(server) != before
        assert _secrets(server) == {"build": ("build-token",)}
        turned: Final = _put(pod, server, transport="stdio", command="python3", args=["-V"], additional_auth=None)
        assert turned["additional_auth"] == []
        assert _put(pod, server, additional_auth=[])["additional_auth"] == []
        assert stored_profiles(server) == []


def _renamed(table: str, column: str) -> tuple[str, str]:
    alter: Final = f'ALTER TABLE "{table}" RENAME COLUMN'
    return f"{alter} {column} TO {column}_away", f"{alter} {column}_away TO {column}"


def test_failed_reads_after_a_save(pod: Gateway, scenario: Scenario) -> None:
    with tickets_server(scenario, "used") as tickets:
        server: Final = tickets.server
        away, back = _renamed("LiteLLM_AgentsTable", "agent_id")
        write_rows(away, ())
        try:
            saved: Final = _put(pod, server, additional_auth=[])
        finally:
            write_rows(back, ())
        assert "broken_assignments" not in saved
        assert stored_profiles(server) in (None, [])

        away_accounts, back_accounts = _renamed("LiteLLM_MCPServerTable", "additional_auth")
        write_rows(away_accounts, ())
        try:
            every: Final = pod.request("GET", "/v1/mcp/server")
        finally:
            write_rows(back_accounts, ())
        assert every.status_code == 200, every.text
        shown: Final = {
            object_value(entry)["server_id"]: object_value(entry).get("additional_auth")
            for entry in list_value(every.json())
        }
        assert shown[server] == "unreadable", every.text


@pytest.mark.parametrize("path", ("/mcp-rest/test/connection", "/mcp-rest/test/tools/list"))
def test_a_server_test_refuses_accounts(pod: Gateway, path: str) -> None:
    with mcp_peer() as peer:
        body: Final = _body(peer.url, str(uuid.uuid4()), additional_auth=[bearer_profile("build", "build-token")])
        refused: Final = pod.request("POST", path, body)
        assert refused.status_code == 400, refused.text
        assert "POST or PUT /v1/mcp/server" in refused.text and "build-token" not in refused.text
        assert not peer.drain()
