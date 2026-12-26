from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Final
from uuid import uuid4

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, Scenario, gateway_from_environment, string_value
from integration._support.database import write_rows
from integration._support.mcp import McpPeer, call_tool, mcp_peer, tool_calls
from integration._support.oauth_server import AuthorizationServer, oauth_server
from integration._support.process import CONFIGURATION, OwnedState, owned_proxy
from pydantic import JsonValue, TypeAdapter

_SERVER: Final = "tickets-stable"
_PLAIN: Final = "archive-stable"
_SHARED: Final = "shared-stable"
_DEFAULTS: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
_ENV: Final = {"TEST_MACHINE_SECRET": "stub-machine", "TEST_INTERACTIVE_SECRET": "stub-interactive"}


def _archive(peer: McpPeer, issuer: AuthorizationServer) -> dict[str, object]:
    return {
        **peer.registration(),
        "server_id": _PLAIN,
        "alias": "archive",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "client_id": "ordinary",
        "client_secret": "os.environ/TEST_MACHINE_SECRET",
        "token_url": issuer.issuer + "/token",
    }


@pytest.fixture(scope="module")
def tickets(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, McpPeer, AuthorizationServer]]:
    directory: Final = tmp_path_factory.mktemp("profile-keys")
    config: Final = directory / "config.yaml"
    with mcp_peer() as peer, oauth_server() as issuer, gateway_from_environment() as gateway:
        machine: Final = {
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "client_secret": "os.environ/TEST_MACHINE_SECRET",
            "token_url": issuer.issuer + "/token",
        }
        archive: Final = {
            **_archive(peer, issuer),
            "additional_auth": [{**machine, "id": "Reader", "client_id": "reader"}],
        }
        servers: Final = {
            "tickets": {
                **peer.registration(),
                "server_id": _SERVER,
                "alias": "tickets",
                "auth_type": "oauth2",
                "oauth2_flow": "authorization_code",
                "client_id": "interactive",
                "client_secret": "os.environ/TEST_INTERACTIVE_SECRET",
                "authorization_url": issuer.issuer + "/authorize",
                "token_url": issuer.issuer + "/token",
                "additional_auth": [
                    {**machine, "client_id": name.lower(), "id": name} for name in ("Reader", "Writer")
                ],
            },
            "archive": archive,
            "shared": {**archive, "server_id": _SHARED, "alias": "shared", "allow_all_keys": True},
        }
        config.write_text(_DEFAULTS.read_text() + "\n" + yaml.safe_dump({"mcp_servers": servers}))
        with issuer.lock:
            issuer.clients.update(dict.fromkeys(("reader", "writer", "ordinary"), _ENV["TEST_MACHINE_SECRET"]))
        with owned_proxy(gateway, directory, _ENV, config=config, workers=2, state=OwnedState.PRIVATE) as active:
            yield active, peer, issuer


def _permission(server: str, profile: str) -> dict[str, JsonValue]:
    return {"mcp_servers": [server], "mcp_auth_profiles": {server: profile}}


def _access_group(gateway: Gateway, scenario: Scenario) -> str:
    result: Final = gateway.request("POST", "/v1/access_group", {"access_group_name": uuid4().hex})
    assert result.status_code == 201, result.text
    group: Final = string_value(JSON_OBJECT.validate_json(result.content)["access_group_id"])
    scenario.cleanups.callback(gateway.request, "DELETE", f"/v1/access_group/{group}")
    return group


def _saved_grant(gateway: Gateway, key: str) -> list[dict[str, JsonValue]]:
    return gateway.rows(
        'SELECT p.mcp_auth_profiles, b.soft_budget FROM "LiteLLM_VerificationToken" k '
        'JOIN "LiteLLM_ObjectPermissionTable" p USING (object_permission_id) '
        'LEFT JOIN "LiteLLM_BudgetTable" b USING (budget_id) WHERE k.token=%s',
        (sha256(key.encode()).hexdigest(),),
    )


def _row_counts(gateway: Gateway) -> list[dict[str, JsonValue]]:
    return gateway.rows(
        'SELECT (SELECT count(*) FROM "LiteLLM_VerificationToken") AS keys, '
        '(SELECT count(*) FROM "LiteLLM_ObjectPermissionTable") AS permissions, '
        '(SELECT count(*) FROM "LiteLLM_BudgetTable") AS budgets',
        (),
    )


def _upstream_client(peer: McpPeer, issuer: AuthorizationServer) -> str:
    (call,) = tool_calls(peer.drain())
    headers: Final = TypeAdapter(dict[bytes, bytes]).validate_python(call["headers"])
    bearer: Final = headers.get(b"authorization")
    assert isinstance(bearer, bytes) and bearer.startswith(b"Bearer ")
    token: Final = bearer.decode().removeprefix("Bearer ")
    assert issuer.is_live(token)
    with issuer.lock:
        return issuer.access_tokens[token]["client_id"]


def test_each_key_selects_its_own_machine_on_the_interactive_server(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, peer, issuer = tickets
    with gateway.scenario() as scenario:
        reader: Final = scenario.key(object_permission=_permission(_SERVER, "reader"), soft_budget=17)
        writer: Final = scenario.key(object_permission=_permission(_SERVER, "Writer"))
        assert _saved_grant(gateway, reader) == [{"mcp_auth_profiles": {_SERVER: "Reader"}, "soft_budget": 17}]
        assert _saved_grant(gateway, writer) == [{"mcp_auth_profiles": {_SERVER: "Writer"}, "soft_budget": None}]
        peer.drain()
        for key, expected in ((reader, "reader"), (writer, "writer"), (reader, "reader")):
            response = call_tool(gateway, key, _SERVER, "tickets-add", {"a": 2, "b": 3})
            assert response.status_code == 200, response.text
            assert _upstream_client(peer, issuer) == expected


@pytest.mark.parametrize("grants", [{}, {"mcp_auth_profiles": None}, {"mcp_auth_profiles": {}}])
def test_unpinned_keys_keep_the_original_identity_and_soft_budget(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer], grants: dict[str, JsonValue]
) -> None:
    gateway, peer, issuer = tickets
    with gateway.scenario() as scenario:
        key: Final = scenario.key(object_permission={"mcp_servers": [_PLAIN], **grants}, soft_budget=10)
        assert _saved_grant(gateway, key) == [{"mcp_auth_profiles": None, "soft_budget": 10}]
        peer.drain()
        response: Final = call_tool(gateway, key, _PLAIN, "archive-add", {"a": 2, "b": 3})
        assert response.status_code == 200, response.text
        assert _upstream_client(peer, issuer) == "ordinary"


@pytest.mark.parametrize("profile", ["", "Missing"])
def test_unknown_profile_leaves_no_key_permission_or_soft_budget(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer], profile: str
) -> None:
    gateway, _, _ = tickets
    before: Final = _row_counts(gateway)
    result: Final = gateway.request(
        "POST", "/key/generate", {"object_permission": _permission(_SERVER, profile), "soft_budget": 18}
    )
    assert result.status_code == 400, result.text
    assert _row_counts(gateway) == before


def test_every_grant_requires_an_explicit_server_on_the_key(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, _, _ = tickets
    before: Final = _row_counts(gateway)
    permission: Final[dict[str, JsonValue]] = {
        "mcp_servers": [_PLAIN],
        "mcp_auth_profiles": {_PLAIN: "Reader", _SERVER: "Writer"},
    }
    response: Final = gateway.request("POST", "/key/generate", {"object_permission": permission, "soft_budget": 20})
    assert response.status_code == 400, response.text
    assert "mcp_servers" in response.text
    assert _row_counts(gateway) == before


@pytest.mark.parametrize(("profile", "client"), [("Reader", "reader"), ("default", "ordinary")])
def test_team_key_can_select_a_profile_on_an_open_server_outside_the_team_list(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer], profile: str, client: str
) -> None:
    gateway, peer, issuer = tickets
    with gateway.scenario() as scenario:
        team: Final = scenario.team(object_permission={"mcp_servers": [_SERVER]})
        key: Final = scenario.key(team_id=team, object_permission=_permission(_SHARED, profile))
        assert _saved_grant(gateway, key) == [{"mcp_auth_profiles": {_SHARED: profile}, "soft_budget": None}]
        peer.drain()
        response: Final = call_tool(gateway, key, _SHARED, "shared-add", {"a": 2, "b": 3})
        assert response.status_code == 200, response.text
        assert _upstream_client(peer, issuer) == client


def test_strict_scope_blocks_an_open_server_grant_outside_the_team_list(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer], tmp_path: Path
) -> None:
    gateway, peer, issuer = tickets
    config: Final = tmp_path / "strict.yaml"
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    settings["general_settings"] = {
        **CONFIGURATION.validate_python(settings["general_settings"]),
        "mcp_allow_all_keys_respects_mcp_scope": True,
    }
    settings["mcp_servers"] = {
        "archive": {**_archive(peer, issuer), "allow_all_keys": True},
        "tickets": {**peer.registration(), "server_id": _SERVER, "alias": "tickets"},
    }
    config.write_text(yaml.safe_dump(settings))
    with owned_proxy(gateway, tmp_path, _ENV, config=config, workers=2, state=OwnedState.PRIVATE) as strict:
        with strict.scenario() as scenario:
            team: Final = scenario.team(object_permission={"mcp_servers": [_SERVER]})
            before: Final = _row_counts(strict)
            response: Final = strict.request(
                "POST", "/key/generate", {"team_id": team, "object_permission": _permission(_PLAIN, "default")}
            )
            assert response.status_code == 400, response.text
            assert "accessible server ID" in response.text
            assert _row_counts(strict) == before


@pytest.fixture(scope="module")
def inherited_scope(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("inherited-scope")
    config: Final = directory / "config.yaml"
    settings: Final = CONFIGURATION.validate_python(yaml.safe_load(_DEFAULTS.read_text()))
    settings["litellm_settings"] = {
        **CONFIGURATION.validate_python(settings["litellm_settings"]),
        "personal_key_model_access_from_teams": True,
        "default_key_generate_params": {"team_id": "default-team"},
    }
    with mcp_peer() as peer, oauth_server() as issuer, gateway_from_environment() as gateway:
        settings["mcp_servers"] = {
            "archive": _archive(peer, issuer),
            "tickets": {**peer.registration(), "server_id": _SERVER, "alias": "tickets"},
        }
        config.write_text(yaml.safe_dump(settings))
        with owned_proxy(gateway, directory, _ENV, config=config, workers=2, state=OwnedState.PRIVATE) as active:
            yield active


@pytest.mark.parametrize("personal", [True, False], ids=["personal-key", "default-team"])
def test_profile_grant_respects_inherited_scope(inherited_scope: Gateway, personal: bool) -> None:
    gateway: Final = inherited_scope
    with gateway.scenario() as scenario:
        fields: Final[dict[str, JsonValue]] = {}
        if personal:
            team: Final = scenario.team(object_permission={"mcp_servers": [_SERVER]})
            fields.update(user_id=scenario.member(team), team_id=None)
        else:
            assert gateway.database_url is not None
            write_rows(
                'WITH budget AS (INSERT INTO "LiteLLM_BudgetTable" (budget_id, created_by, updated_by) '
                "VALUES ('budget', 'test', 'test') RETURNING budget_id), "
                'scope AS (INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, mcp_servers) '
                "VALUES ('scope', ARRAY[%s]) RETURNING object_permission_id) "
                'INSERT INTO "LiteLLM_OrganizationTable" '
                "(organization_id, organization_alias, budget_id, object_permission_id, created_by, updated_by) "
                "SELECT 'org', 'org', budget_id, object_permission_id, 'test', 'test' FROM budget, scope",
                (_SERVER,),
                database_url=gateway.database_url,
            )
            scenario.team(team_id="default-team", organization_id="org")
        before: Final = _row_counts(gateway)
        result: Final = gateway.request(
            "POST", "/key/generate", {**fields, "object_permission": _permission(_PLAIN, "default")}
        )
        assert result.status_code == 400, result.status_code
        assert "accessible server ID" in result.text
        assert _row_counts(gateway) == before
        key: Final = scenario.key(**fields, object_permission=_permission(_SERVER, "default"))
        response: Final = call_tool(gateway, key, _SERVER, "tickets-add", {"a": 2, "b": 3})
        assert response.status_code == 200, response.text


def test_admin_personal_key_does_not_require_team_membership(inherited_scope: Gateway) -> None:
    with inherited_scope.scenario() as scenario:
        owner: Final = scenario.user(user_role="proxy_admin")
        key: Final = scenario.key(user_id=owner, team_id=None, object_permission=_permission(_SERVER, "default"))
        response: Final = call_tool(inherited_scope, key, _SERVER, "tickets-add", {"a": 2, "b": 3})
        assert response.status_code == 200, response.text


def test_profile_grant_cannot_exceed_team_scope(tickets: tuple[Gateway, McpPeer, AuthorizationServer]) -> None:
    gateway, _, _ = tickets
    with gateway.scenario() as scenario:
        team: Final = scenario.team(object_permission={"mcp_servers": [_PLAIN]})
        before: Final = _row_counts(gateway)
        response: Final = gateway.request(
            "POST",
            "/key/generate",
            {"team_id": team, "object_permission": _permission(_SERVER, "Reader"), "soft_budget": 10},
        )
        assert response.status_code == 403, response.text
        assert _row_counts(gateway) == before


def test_new_key_and_access_group_link_to_each_other(tickets: tuple[Gateway, McpPeer, AuthorizationServer]) -> None:
    gateway, _, _ = tickets
    with gateway.scenario() as scenario:
        group: Final = _access_group(gateway, scenario)
        key: Final = scenario.key(object_permission=_permission(_SERVER, "Reader"), access_group_ids=[group, group])
        rows: Final = gateway.rows(
            "SELECT k.access_group_ids, g.assigned_key_ids = ARRAY[k.token] AS linked "
            'FROM "LiteLLM_VerificationToken" k JOIN "LiteLLM_AccessGroupTable" g '
            "ON g.access_group_id = ANY(k.access_group_ids) WHERE k.token = %s",
            (sha256(key.encode()).hexdigest(),),
        )
        assert rows == [{"access_group_ids": [group], "linked": True}]


def test_missing_groups_are_named_and_nothing_is_saved(tickets: tuple[Gateway, McpPeer, AuthorizationServer]) -> None:
    gateway, _, _ = tickets
    with gateway.scenario() as scenario:
        group: Final = _access_group(gateway, scenario)
        missing: Final = sorted((uuid4().hex, uuid4().hex))
        before: Final = _row_counts(gateway)
        response: Final = gateway.request(
            "POST",
            "/key/generate",
            {
                "object_permission": _permission(_SERVER, "Reader"),
                "access_group_ids": [missing[1], group, missing[0]],
                "soft_budget": 12,
            },
        )
        assert response.status_code == 400, response.text
        assert f"Access group(s) not found: {missing[0]}, {missing[1]}" in response.text
        assert _row_counts(gateway) == before


def test_group_deleted_during_the_save_rolls_back_the_entire_granted_key(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, _, _ = tickets
    assert gateway.database_url is not None
    with gateway.scenario() as scenario:
        group: Final = _access_group(gateway, scenario)
        before: Final = _row_counts(gateway)
        write_rows(
            "CREATE FUNCTION drop_groups() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
            'DELETE FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = ANY(NEW.access_group_ids); '
            "RETURN NEW; END; $$",
            (),
            database_url=gateway.database_url,
        )
        try:
            write_rows(
                'CREATE TRIGGER drop_groups BEFORE INSERT ON "LiteLLM_VerificationToken" '
                "FOR EACH ROW EXECUTE FUNCTION drop_groups()",
                (),
                database_url=gateway.database_url,
            )
            response: Final = gateway.request(
                "POST",
                "/key/generate",
                {"object_permission": _permission(_SERVER, "Reader"), "access_group_ids": [group], "soft_budget": 12},
            )
            assert response.status_code == 409, response.text
            assert _row_counts(gateway) == before
        finally:
            write_rows("DROP FUNCTION drop_groups() CASCADE", (), database_url=gateway.database_url)


def test_a_group_that_still_lists_a_deleted_key_accepts_the_same_key_again(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, _, _ = tickets
    assert gateway.database_url is not None
    with gateway.scenario() as scenario:
        group: Final = _access_group(gateway, scenario)
        value: Final = string_value(gateway.post("/key/generate", {})["key"])
        gateway.post("/key/delete", {"keys": [value]})
        token: Final = sha256(value.encode()).hexdigest()
        write_rows(
            'UPDATE "LiteLLM_AccessGroupTable" SET assigned_key_ids = ARRAY[%s] WHERE access_group_id = %s',
            (token, group),
            database_url=gateway.database_url,
        )
        scenario.key(key=value, object_permission=_permission(_SERVER, "Reader"), access_group_ids=[group])
        assert gateway.rows(
            'SELECT assigned_key_ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = %s', (group,)
        ) == [{"assigned_key_ids": [token]}]


def test_transient_conflict_retries_the_entire_granted_key(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, _, _ = tickets
    assert gateway.database_url is not None
    write_rows("CREATE SEQUENCE grant_attempt", (), database_url=gateway.database_url)
    try:
        write_rows(
            "CREATE FUNCTION fail_first_grant() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
            "IF nextval('grant_attempt') = 1 THEN RAISE serialization_failure; END IF; RETURN NEW; END; $$",
            (),
            database_url=gateway.database_url,
        )
        write_rows(
            'CREATE TRIGGER fail_first_grant BEFORE INSERT ON "LiteLLM_VerificationToken" '
            "FOR EACH ROW EXECUTE FUNCTION fail_first_grant()",
            (),
            database_url=gateway.database_url,
        )
        with gateway.scenario() as scenario:
            key: Final = scenario.key(object_permission=_permission(_SERVER, "Reader"), soft_budget=12)
            assert gateway.rows("SELECT last_value FROM grant_attempt", ()) == [{"last_value": 2}]
            assert _saved_grant(gateway, key) == [{"mcp_auth_profiles": {_SERVER: "Reader"}, "soft_budget": 12}]
    finally:
        write_rows("DROP FUNCTION IF EXISTS fail_first_grant() CASCADE", (), database_url=gateway.database_url)
        write_rows("DROP SEQUENCE grant_attempt", (), database_url=gateway.database_url)


def test_skipped_grant_update_rolls_back_permission(tickets: tuple[Gateway, McpPeer, AuthorizationServer]) -> None:
    gateway, _, _ = tickets
    before: Final = _row_counts(gateway)
    assert gateway.database_url is not None
    write_rows(
        "CREATE FUNCTION skip_grant() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END; $$",
        (),
        database_url=gateway.database_url,
    )
    try:
        write_rows(
            'CREATE TRIGGER skip_grant BEFORE UPDATE OF mcp_auth_profiles ON "LiteLLM_ObjectPermissionTable" '
            "FOR EACH ROW EXECUTE FUNCTION skip_grant()",
            (),
            database_url=gateway.database_url,
        )
        response: Final = gateway.request(
            "POST", "/key/generate", {"object_permission": _permission(_SERVER, "Writer"), "soft_budget": 12}
        )
        assert response.status_code == 409, response.text
        assert _row_counts(gateway) == before
    finally:
        write_rows("DROP FUNCTION skip_grant() CASCADE", (), database_url=gateway.database_url)


def test_duplicate_key_rolls_back_its_new_permission_and_budget(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
) -> None:
    gateway, _, _ = tickets
    with gateway.scenario() as scenario:
        original: Final = scenario.key(object_permission=_permission(_SERVER, "Reader"), soft_budget=19)
        before: Final = _row_counts(gateway)
        duplicate: Final = gateway.request(
            "POST",
            "/key/generate",
            {"key": original, "object_permission": _permission(_SERVER, "Writer"), "soft_budget": 21},
        )
        assert duplicate.status_code == 409, duplicate.text
        assert _row_counts(gateway) == before
        assert _saved_grant(gateway, original) == [{"mcp_auth_profiles": {_SERVER: "Reader"}, "soft_budget": 19}]


def test_missing_last_profile_stops_dispatch_even_when_the_server_has_a_working_default(
    tickets: tuple[Gateway, McpPeer, AuthorizationServer],
    tmp_path: Path,
) -> None:
    gateway, peer, issuer = tickets
    with gateway.scenario() as scenario:
        default: Final = scenario.key(object_permission=_permission(_PLAIN, "default"))
        reader: Final = scenario.key(object_permission=_permission(_PLAIN, "Reader"))
        peer.drain()
        initial: Final = call_tool(gateway, reader, _PLAIN, "archive-add", {"a": 2, "b": 3})
        assert initial.status_code == 200, initial.text
        assert _upstream_client(peer, issuer) == "reader"

        config: Final = tmp_path / "config.yaml"
        removed: Final = {"mcp_servers": {"archive": _archive(peer, issuer)}}
        config.write_text(_DEFAULTS.read_text() + "\n" + yaml.safe_dump(removed))
        assert gateway.database_url is not None
        environment: Final = {**_ENV, "DATABASE_URL": gateway.database_url}
        with owned_proxy(gateway, tmp_path, environment, config=config, workers=2) as updated:
            allowed: Final = call_tool(updated, default, _PLAIN, "archive-add", {"a": 2, "b": 3})
            assert allowed.status_code == 200, allowed.text
            assert _upstream_client(peer, issuer) == "ordinary"
            refused: Final = call_tool(updated, reader, _PLAIN, "archive-add", {"a": 2, "b": 3})
            assert refused.status_code == 500, refused.text
            assert "Reader" in refused.text and "does not exist" in refused.text
            assert not tool_calls(peer.drain())


_OTHER_DEFAULTS: Final = {
    "open": {"auth_type": "none"},
    "header": {"auth_type": "bearer_token", "auth_value": "default-bearer"},
    "delegate": {"auth_type": "oauth_delegate"},
    "upstream": {
        "auth_type": "oauth2",
        "delegate_auth_to_upstream": True,
        "oauth2_flow": "authorization_code",
        "authorization_url": "https://issuer.invalid/authorize",
        "token_url": "https://issuer.invalid/token",
    },
    "interactive": {
        "auth_type": "oauth2",
        "oauth2_flow": "authorization_code",
        "client_id": "interactive",
        "client_secret": "os.environ/TEST_INTERACTIVE_SECRET",
        "authorization_url": "https://issuer.invalid/authorize",
        "token_url": "https://issuer.invalid/token",
    },
}


def test_every_default_auth(tmp_path: Path) -> None:
    config: Final = tmp_path / "config.yaml"
    with mcp_peer() as peer, oauth_server() as issuer, gateway_from_environment() as gateway:
        machine: Final = {
            "id": "machine",
            "auth_type": "oauth2",
            "oauth2_flow": "client_credentials",
            "client_id": "reader",
            "client_secret": "os.environ/TEST_MACHINE_SECRET",
            "token_url": issuer.issuer + "/token",
        }
        static: Final = {"id": "static", "auth_type": "bearer_token", "authentication_token": "stub-static"}
        servers: Final = {
            name: {
                **peer.registration(),
                **default,
                "server_id": f"{name}-stable",
                "alias": name,
                "additional_auth": [machine, static],
            }
            for name, default in _OTHER_DEFAULTS.items()
        }
        config.write_text(_DEFAULTS.read_text() + "\n" + yaml.safe_dump({"mcp_servers": servers}))
        with issuer.lock:
            issuer.clients["reader"] = _ENV["TEST_MACHINE_SECRET"]
        with owned_proxy(gateway, tmp_path, _ENV, config=config) as active, active.scenario() as scenario:
            for name in servers:
                server = f"{name}-stable"
                for profile in ("static", "machine"):
                    key = scenario.key(object_permission=_permission(server, profile))
                    peer.drain()
                    response = call_tool(active, key, server, f"{name}-add", {"a": 2, "b": 3})
                    assert response.status_code == 200, (name, profile, response.text)
                    if profile == "machine":
                        assert _upstream_client(peer, issuer) == "reader"
                        continue
                    (call,) = tool_calls(peer.drain())
                    headers = TypeAdapter(dict[bytes, bytes]).validate_python(call["headers"])
                    assert headers[b"authorization"] == b"Bearer stub-static"
