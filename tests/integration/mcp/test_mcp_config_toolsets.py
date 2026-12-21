import json
import uuid
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import (
    Gateway,
    Scenario,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from integration._support.database import scratch_database, write_rows
from integration._support.mcp import McpCaller, McpPeer, Outcome, mcp_peer, tool_calls
from integration._support.mcp_grants import create_toolset, delete_toolset
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.redis_process import OwnedRedis, owned_redis
from integration._support.wire import wire_server
from integration.database.test_migration_entrypoint import deploy_pending_migrations
from integration.mcp.test_mcp_llm_endpoints import AUTO, _fixed_turn, _model_double, _tool_names
from redis import Redis

CONFIG_A: Final = "cfgts_a"
CONFIG_B: Final = "cfgts_b"
CONFIG_B_ID: Final = "cfgts-b-pinned"
DB_SERVER_ID: Final = "cfgts-db-server"
DB_SERVER_NAME: Final = "cfgts_db"
DB_SERVER_ALIAS: Final = "cfgts_dbalias"
CLASH: Final = "cfgts_clash"
PINNED: Final = "cfgts_pinned"
PINNED_ID: Final = "incident-v1"
ADD: Final = {"a": 4, "b": 5}


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    log: Path
    first: McpPeer
    second: McpPeer
    database_peer: McpPeer
    database: str
    cache: OwnedRedis
    clash_toolset_id: str
    pinned_toolset_id: str


def _database_toolset(gateway: Gateway, name: str, tool: str) -> str:
    response: Final = gateway.request(
        "POST", "/v1/mcp/toolset", {"toolset_name": name, "tools": [{"server_id": DB_SERVER_ID, "tool_name": tool}]}
    )
    assert response.status_code == 201, response.text
    return string_value(object_value(response.json())["toolset_id"])


def _seed_database(gateway: Gateway, database_peer: McpPeer) -> tuple[str, str]:
    created: Final = gateway.request(
        "POST",
        "/v1/mcp/server",
        {
            "server_id": DB_SERVER_ID,
            "server_name": DB_SERVER_NAME,
            "alias": DB_SERVER_ALIAS,
            **database_peer.registration(),
        },
    )
    assert created.status_code == 201, created.text
    return _database_toolset(gateway, CLASH, "add"), _database_toolset(gateway, "cfgts_pinned_db", "multiply")


def _config(base: Path, first: McpPeer, second: McpPeer, pinned_database_id: str) -> dict[str, object]:
    return {
        **yaml.safe_load(base.read_text()),
        "mcp_servers": {
            CONFIG_A: first.registration(),
            CONFIG_B: {**second.registration(), "server_id": CONFIG_B_ID, "allowed_tools": ["add", "multiply"]},
        },
        "mcp_toolsets": {
            "triage": {"description": "add on a, multiply on b", "tools": {CONFIG_A: ["add"], CONFIG_B: ["multiply"]}},
            "incident": {"toolset_id": PINNED_ID, "tools": {CONFIG_A: ["multiply"]}},
            "parity": {"tools": {"nowhere": ["add"], CONFIG_A: ["subtract"], CONFIG_B: ["fail", "add"]}},
            "dbnames": {"tools": {DB_SERVER_NAME: ["add"], DB_SERVER_ALIAS: ["multiply"], DB_SERVER_ID: ["fail"]}},
            CLASH: {"tools": {CONFIG_A: ["multiply"]}},
            PINNED: {"toolset_id": pinned_database_id, "tools": {CONFIG_A: ["add"]}},
        },
    }


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("config-toolsets")
    base: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
    with ExitStack() as stack:
        first: Final = stack.enter_context(mcp_peer())
        second: Final = stack.enter_context(mcp_peer())
        database_peer: Final = stack.enter_context(mcp_peer())
        cache: Final = stack.enter_context(owned_redis(directory / "redis"))
        database: Final = stack.enter_context(scratch_database("config_toolsets"))
        shared: Final = stack.enter_context(gateway_from_environment())
        overrides: Final = {"DATABASE_URL": database, "REDIS_HOST": cache.host, "REDIS_PORT": str(cache.port)}
        with owned_proxy_process(shared, directory / "seed", overrides, config=base) as seeding:
            clash_id, pinned_id = _seed_database(seeding.gateway, database_peer)
        config: Final = directory / "config_toolsets.yaml"
        config.write_text(yaml.safe_dump(_config(base, first, second, pinned_id), sort_keys=False))
        owned: Final = stack.enter_context(
            owned_proxy_process(shared, directory / "rig", overrides, config=config, workers=2)
        )
        yield Rig(owned.gateway, owned.log, first, second, database_peer, database, cache, clash_id, pinned_id)


def _caller(rig: Rig, key: str, route: str | None) -> McpCaller:
    if route is None:
        return McpCaller(rig.gateway, key, "mcp")
    return McpCaller(rig.gateway, key, "server_mcp", alias=route)


def _routes(name: str) -> tuple[str | None, ...]:
    return (f"toolset/{name}", name, None)


def _listing(rig: Rig, key: str, route: str | None) -> Outcome:
    caller: Final = _caller(rig, key, route)
    initialized: Final = caller.initialize()
    return caller.list_tools() if initialized.ok else initialized


def _call(rig: Rig, key: str, route: str | None, name: str) -> Outcome:
    caller: Final = _caller(rig, key, route)
    initialized: Final = caller.initialize()
    return caller.call(name, ADD) if initialized.ok else initialized


def _tools(outcome: Outcome) -> tuple[str, ...]:
    assert outcome.ok, outcome.raw
    return tuple(sorted(tool for tool in outcome.tools if tool.startswith("cfgts_")))


def _seen(outcome: Outcome) -> tuple[int, tuple[str, ...]]:
    return outcome.status, tuple(sorted(tool for tool in outcome.tools if tool.startswith("cfgts_")))


def _toolsets(gateway: Gateway, key: str) -> tuple[dict[str, object], ...]:
    response: Final = gateway.request("GET", "/v1/mcp/toolset", key=key)
    assert response.status_code == 200, response.text
    return tuple(object_value(row) for row in response.json())


def _config_toolset_id(rig: Rig, name: str) -> str:
    rows: Final = tuple(
        row for row in _toolsets(rig.gateway, rig.gateway.key) if row["toolset_name"] == name and row["is_config"]
    )
    assert len(rows) == 1, rows
    return string_value(rows[0]["toolset_id"])


def _config_server_id(rig: Rig, name: str) -> str:
    response: Final = rig.gateway.request("GET", "/v1/mcp/server")
    assert response.status_code == 200, response.text
    found: Final = tuple(server["server_id"] for server in response.json() if server["server_name"] == name)
    assert len(found) == 1, response.text
    return string_value(found[0])


def _team_key(scenario: Scenario, **permission: list[str]) -> str:
    return scenario.key(team_id=scenario.team(object_permission=dict(permission)))


def test_a_config_toolset_is_served_by_its_derived_and_pinned_id_on_every_toolset_route(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(object_permission={"mcp_toolsets": [_config_toolset_id(rig, "triage")]})
        team_key: Final = _team_key(scenario, mcp_toolsets=[PINNED_ID])

        for route in _routes("triage"):
            assert _tools(_listing(rig, key, route)) == (f"{CONFIG_A}-add", f"{CONFIG_B}-multiply"), route
        for route in _routes("incident"):
            assert _tools(_listing(rig, team_key, route)) == (f"{CONFIG_A}-multiply",), route


def test_a_tool_outside_the_config_toolset_is_refused_and_never_reaches_the_peer(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(object_permission={"mcp_toolsets": [_config_toolset_id(rig, "triage")]})
        rig.first.drain()

        served: Final = _call(rig, key, "toolset/triage", f"{CONFIG_A}-add")
        refused: Final = tuple(_call(rig, key, route, f"{CONFIG_A}-multiply") for route in _routes("triage"))

        assert served.ok and served.text == "9", served.raw
        assert not any(outcome.ok for outcome in refused), refused
        assert len(tool_calls(rig.first.drain())) == 1


def test_the_toolset_listing_marks_config_rows_and_shows_them_only_to_granted_callers(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        triage_id: Final = _config_toolset_id(rig, "triage")
        granted: Final = scenario.key(object_permission={"mcp_toolsets": [triage_id]})
        ungranted: Final = scenario.key()

        admin_rows: Final = {
            (row["toolset_name"], row["is_config"]) for row in _toolsets(rig.gateway, rig.gateway.key)
        }
        detail: Final = rig.gateway.request("GET", f"/v1/mcp/toolset/{PINNED_ID}")
        hidden: Final = rig.gateway.request("GET", f"/v1/mcp/toolset/{PINNED_ID}", key=ungranted)

        assert {
            ("triage", True),
            ("incident", True),
            ("parity", True),
            ("dbnames", True),
            (CLASH, True),
            (CLASH, False),
            ("cfgts_pinned_db", False),
        } <= admin_rows, admin_rows
        assert detail.status_code == 200 and object_value(detail.json())["is_config"] is True, detail.text
        assert [row["toolset_id"] for row in _toolsets(rig.gateway, granted)] == [triage_id]
        assert _toolsets(rig.gateway, ungranted) == ()
        assert hidden.status_code == 403, hidden.text


def test_config_toolsets_refuse_api_writes_and_keep_their_name(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        before: Final = rig.gateway.request("GET", f"/v1/mcp/toolset/{PINNED_ID}")
        edited: Final = rig.gateway.request("PUT", "/v1/mcp/toolset", {"toolset_id": PINNED_ID, "tools": []})
        deleted: Final = rig.gateway.request("DELETE", f"/v1/mcp/toolset/{PINNED_ID}")
        created: Final = rig.gateway.request("POST", "/v1/mcp/toolset", {"toolset_name": "triage", "tools": []})
        renamable_name: Final = "cfgts_renamable_" + uuid.uuid4().hex[:8]
        renamable: Final = create_toolset(scenario, (), toolset_name=renamable_name)
        renamed: Final = rig.gateway.request(
            "PUT", "/v1/mcp/toolset", {"toolset_id": renamable, "toolset_name": "triage"}
        )
        after: Final = rig.gateway.request("GET", f"/v1/mcp/toolset/{PINNED_ID}")
        kept: Final = rig.gateway.request("GET", f"/v1/mcp/toolset/{renamable}")

        assert (edited.status_code, deleted.status_code) == (400, 400), (edited.text, deleted.text)
        assert "config.yaml" in edited.text and "config.yaml" in deleted.text, (edited.text, deleted.text)
        assert (created.status_code, renamed.status_code) == (409, 409), (created.text, renamed.text)
        assert before.status_code == 200 and after.json() == before.json(), (before.text, after.text)
        assert object_value(kept.json())["toolset_name"] == renamable_name, kept.text


def test_database_toolsets_cannot_take_a_config_toolset_id_as_their_name(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        created: Final = rig.gateway.request("POST", "/v1/mcp/toolset", {"toolset_name": PINNED_ID, "tools": []})
        if created.status_code == 201:
            scenario.cleanups.callback(delete_toolset, rig.gateway, string_value(created.json()["toolset_id"]))
        renamable_name: Final = "cfgts_renamable_" + uuid.uuid4().hex[:8]
        renamable: Final = create_toolset(scenario, (), toolset_name=renamable_name)
        renamed: Final = rig.gateway.request(
            "PUT", "/v1/mcp/toolset", {"toolset_id": renamable, "toolset_name": PINNED_ID}
        )
        kept: Final = rig.gateway.request("GET", f"/v1/mcp/toolset/{renamable}")
        holders: Final = tuple(
            (row["toolset_id"], row["is_config"])
            for row in _toolsets(rig.gateway, rig.gateway.key)
            if PINNED_ID in (row["toolset_id"], row["toolset_name"])
        )

        assert (created.status_code, renamed.status_code) == (409, 409), (created.text, renamed.text)
        assert "toolset_id" in created.text and "toolset_id" in renamed.text, (created.text, renamed.text)
        assert object_value(kept.json())["toolset_name"] == renamable_name, kept.text
        assert holders == ((PINNED_ID, True),), holders


def _observed(rig: Rig, scenario: Scenario, toolset_id: str, name: str) -> tuple[object, ...]:
    key: Final = scenario.key(object_permission={"mcp_toolsets": [toolset_id]})
    team_key: Final = _team_key(scenario, mcp_toolsets=[toolset_id])
    excluded: Final = _call(rig, key, f"toolset/{name}", f"{CONFIG_B}-fail")
    unserved: Final = _call(rig, key, f"toolset/{name}", f"{CONFIG_A}-subtract")
    return (
        tuple(_tools(_listing(rig, key, route)) for route in _routes(name)),
        _tools(_listing(rig, team_key, None)),
        (excluded.status, excluded.ok),
        (unserved.status, unserved.ok, unserved.error),
    )


def test_unknown_unserved_and_excluded_entries_behave_like_the_same_database_toolset(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        first_id: Final = _config_server_id(rig, CONFIG_A)
        database_name: Final = "cfgts_parity_db_" + uuid.uuid4().hex[:8]
        database_id: Final = create_toolset(
            scenario,
            (("nowhere", "add"), (first_id, "subtract"), (CONFIG_B_ID, "fail"), (CONFIG_B_ID, "add")),
            toolset_name=database_name,
        )
        rig.second.drain()

        from_config: Final = _observed(rig, scenario, _config_toolset_id(rig, "parity"), "parity")
        from_database: Final = _observed(rig, scenario, database_id, database_name)
        parity_key: Final = scenario.key(object_permission={"mcp_toolsets": [_config_toolset_id(rig, "parity")]})
        servers: Final = rig.gateway.request("GET", "/v1/mcp/server", key=parity_key)
        eventually(lambda: b"not-a-config-mcp-server" in rig.log.read_bytes(), bool)
        log: Final = rig.log.read_bytes()
        raw_nul_bytes: Final = log.count(b"\x00")
        repr_warnings: Final = log.count(b"MCP Server '\\x00not-a-config-mcp-server' not found")

        assert from_config == from_database
        assert from_config[0] == ((f"{CONFIG_B}-add",),) * 3, from_config
        assert from_config[1] == (f"{CONFIG_B}-add",), "a team holding the toolset must not lose all MCP access"
        assert from_config[2] == (200, False), from_config
        assert tool_calls(rig.second.drain()) == ()
        assert "MCP toolset 'parity' in config.yaml names nowhere," in rig.log.read_text()
        assert servers.status_code == 200, servers.text
        assert raw_nul_bytes == 0
        assert repr_warnings > 0


def test_a_config_toolset_never_reaches_a_database_server_named_in_its_tools(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        dbnames_id: Final = _config_toolset_id(rig, "dbnames")
        direct: Final = scenario.key(object_permission={"mcp_servers": [DB_SERVER_ID]})
        key: Final = scenario.key(object_permission={"mcp_toolsets": [dbnames_id]})
        team_key: Final = _team_key(
            scenario, mcp_toolsets=[dbnames_id], mcp_servers=[_config_server_id(rig, CONFIG_A)]
        )
        database_tools: Final = tuple(f"{DB_SERVER_ALIAS}-{tool}" for tool in ("add", "fail", "multiply"))
        assert _tools(_listing(rig, direct, None)) == database_tools, "the database server must be served"
        rig.database_peer.drain()

        listings: Final = (
            (caller, route, _listing(rig, caller, route))
            for caller, route in product((key, team_key), _routes("dbnames"))
        )
        for caller, route, listed in listings:
            assert not set(listed.tools) & set(database_tools), (route, listed.raw)
            assert not any(_call(rig, caller, route, tool).ok for tool in database_tools), route
        assert _tools(_listing(rig, team_key, None)) == tuple(
            f"{CONFIG_A}-{tool}" for tool in ("add", "fail", "multiply")
        ), "the team key must keep its direct server grant"
        assert tool_calls(rig.database_peer.drain()) == ()
        assert (
            f"MCP toolset 'dbnames' in config.yaml names {DB_SERVER_ID}, {DB_SERVER_NAME}, {DB_SERVER_ALIAS},"
            in rig.log.read_text()
        )


def test_a_database_toolset_storing_a_server_name_keeps_its_behavior(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        name: Final = "cfgts_by_name_" + uuid.uuid4().hex[:8]
        toolset_id: Final = create_toolset(scenario, ((DB_SERVER_NAME, "add"),), toolset_name=name)
        key: Final = scenario.key(object_permission={"mcp_toolsets": [toolset_id]})

        seen: Final = tuple(_seen(_listing(rig, key, route)) for route in _routes(name))

        assert seen == ((200, (f"{DB_SERVER_ALIAS}-add",)), (200, (f"{DB_SERVER_ALIAS}-add",)), (403, ())), seen


def test_the_config_toolset_answers_a_name_a_database_toolset_also_holds(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        config_key: Final = scenario.key(object_permission={"mcp_toolsets": [_config_toolset_id(rig, CLASH)]})
        database_key: Final = scenario.key(object_permission={"mcp_toolsets": [rig.clash_toolset_id]})

        assert _tools(_listing(rig, config_key, f"toolset/{CLASH}")) == (f"{CONFIG_A}-multiply",)
        assert _tools(_listing(rig, database_key, None)) == (f"{DB_SERVER_ALIAS}-add",)
        assert f"MCP toolset name(s) {CLASH} are used by config.yaml and by a database toolset" in rig.log.read_text()


def test_a_database_toolset_wins_the_id_a_config_toolset_pins(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(object_permission={"mcp_toolsets": [rig.pinned_toolset_id]})

        listed: Final = _tools(_listing(rig, key, None))
        unreachable: Final = _listing(rig, key, f"toolset/{PINNED}")
        config_rows: Final = tuple(
            row for row in _toolsets(rig.gateway, rig.gateway.key) if row["toolset_id"] == rig.pinned_toolset_id
        )

        assert listed == (f"{DB_SERVER_ALIAS}-multiply",)
        assert unreachable.status == 404, unreachable.raw
        assert [row["is_config"] for row in config_rows] == [False], config_rows
        assert (
            f"config.yaml MCP toolset_id(s) {rig.pinned_toolset_id} are also database toolsets" in rig.log.read_text()
        )


@contextmanager
def _toolset_table_offline(database: str) -> Iterator[None]:
    write_rows('ALTER TABLE "LiteLLM_MCPToolsetTable" RENAME TO "cfgts_offline"', (), database_url=database)
    try:
        yield
    finally:
        write_rows('ALTER TABLE "cfgts_offline" RENAME TO "LiteLLM_MCPToolsetTable"', (), database_url=database)


def test_a_database_fault_denies_a_team_mixing_config_and_database_toolsets_until_it_recovers(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        database_id: Final = create_toolset(
            scenario, ((DB_SERVER_ID, "add"),), toolset_name="cfgts_fault_" + uuid.uuid4().hex[:8]
        )
        team_key: Final = _team_key(
            scenario, mcp_servers=[DB_SERVER_ID], mcp_toolsets=[_config_toolset_id(rig, "triage"), database_id]
        )
        rig.database_peer.drain()

        with _toolset_table_offline(rig.database):
            during: Final = _seen(_listing(rig, team_key, None))
            refused: Final = _call(rig, team_key, None, f"{DB_SERVER_ALIAS}-multiply")
        recovered: Final = _seen(_listing(rig, team_key, None))
        still_refused: Final = _call(rig, team_key, None, f"{DB_SERVER_ALIAS}-multiply")
        served: Final = _call(rig, team_key, None, f"{DB_SERVER_ALIAS}-add")

        assert during[1] == (), during
        assert not refused.ok and not still_refused.ok, (refused.raw, still_refused.raw)
        assert recovered == (200, (f"{CONFIG_A}-add", f"{CONFIG_B}-multiply", f"{DB_SERVER_ALIAS}-add")), recovered
        assert served.ok and served.text == "9", served.raw
        assert len(tool_calls(rig.database_peer.drain())) == 1


def test_a_stale_empty_cache_entry_never_widens_a_team_mixing_config_and_database_toolsets(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        database_id: Final = create_toolset(
            scenario, ((DB_SERVER_ID, "add"),), toolset_name="cfgts_stale_" + uuid.uuid4().hex[:8]
        )
        team_key: Final = _team_key(
            scenario, mcp_servers=[DB_SERVER_ID], mcp_toolsets=[_config_toolset_id(rig, "triage"), database_id]
        )
        with Redis(host=rig.cache.host, port=rig.cache.port) as cache:
            cache.set(f"toolset_perms:{database_id}", "{}", ex=3600)
        rig.database_peer.drain()

        with _toolset_table_offline(rig.database):
            listed: Final = _seen(_listing(rig, team_key, None))
            refused: Final = _call(rig, team_key, None, f"{DB_SERVER_ALIAS}-multiply")

        assert listed[1] == (), listed
        assert not refused.ok, refused.raw
        assert tool_calls(rig.database_peer.drain()) == ()


def _pinned_id_call(gateway: Gateway, key: str, name: str | None) -> Outcome:
    caller: Final = McpCaller(gateway, key, "mcp")
    initialized: Final = caller.initialize()
    if not initialized.ok:
        return initialized
    return caller.list_tools() if name is None else caller.call(name, ADD)


@dataclass(frozen=True, slots=True)
class PinnedIdProxy:
    proxy: OwnedProxy
    first: McpPeer
    second: McpPeer
    toolset_id: str


@contextmanager
def _pinned_id_proxy(
    tmp_path: Path, settings: Mapping[str, object], environment: Mapping[str, str], *, boot_offline: bool
) -> Iterator[PinnedIdProxy]:
    base: Final = Path(__file__).resolve().parents[1] / "proxy_config.yaml"
    toolset_id: Final = str(uuid.uuid4())
    with ExitStack() as stack:
        first: Final = stack.enter_context(mcp_peer())
        second: Final = stack.enter_context(mcp_peer())
        cache: Final = stack.enter_context(owned_redis(tmp_path / "redis"))
        database: Final = stack.enter_context(scratch_database("config_toolsets_pinned_id"))
        shared: Final = stack.enter_context(gateway_from_environment())
        deploy_pending_migrations(database)
        write_rows(
            'INSERT INTO "LiteLLM_MCPToolsetTable" (toolset_id, toolset_name, tools) VALUES (%s, %s, %s::jsonb)',
            (toolset_id, "cfgts_pinned_db", json.dumps([{"server_id": CONFIG_B_ID, "tool_name": "multiply"}])),
            database_url=database,
        )
        general_settings: Final = object_value(object_value(yaml.safe_load(base.read_text()))["general_settings"])
        config: Final = tmp_path / "pinned_id.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    **_config(base, first, second, toolset_id),
                    "general_settings": {**general_settings, "proxy_config_reload_interval_seconds": 3, **settings},
                },
                sort_keys=False,
            )
        )
        overrides: Final = {
            "DATABASE_URL": database,
            "REDIS_HOST": cache.host,
            "REDIS_PORT": str(cache.port),
            "DISABLE_SCHEMA_UPDATE": "true",
            **environment,
        }
        with _toolset_table_offline(database) if boot_offline else nullcontext():
            owned: Final = stack.enter_context(
                owned_proxy_process(shared, tmp_path / "proxy", overrides, config=config, database_setup=())
            )
        yield PinnedIdProxy(owned, first, second, toolset_id)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize(
    ("settings", "environment"),
    (
        pytest.param({}, {}, id="default"),
        pytest.param({"supported_db_objects": ["models"]}, {}, id="mcp_not_a_db_object"),
        pytest.param({"store_model_in_db": False}, {"STORE_MODEL_IN_DB": "False"}, id="store_model_in_db_off"),
    ),
)
def test_a_failed_boot_read_hands_the_pinned_id_to_the_database_toolset_once_the_database_recovers(
    tmp_path: Path, settings: Mapping[str, object], environment: Mapping[str, str]
) -> None:
    with _pinned_id_proxy(tmp_path, settings, environment, boot_offline=True) as pinned:
        with pinned.proxy.gateway.scenario() as scenario:
            key: Final = scenario.key(object_permission={"mcp_toolsets": [pinned.toolset_id]})
            pinned.first.drain()
            pinned.second.drain()

            eventually(
                lambda: _seen(_pinned_id_call(pinned.proxy.gateway, key, None)),
                lambda seen: seen == (200, (f"{CONFIG_B}-multiply",)),
                seconds=60,
            )
            served: Final = _pinned_id_call(pinned.proxy.gateway, key, f"{CONFIG_B}-multiply")
            refused: Final = _pinned_id_call(pinned.proxy.gateway, key, f"{CONFIG_A}-add")

        assert served.ok and served.text == "20", served.raw
        assert not refused.ok, refused.raw
        assert len(tool_calls(pinned.second.drain())) == 1
        assert tool_calls(pinned.first.drain()) == ()
        assert "Could not check the config.yaml MCP toolset_id(s)" in pinned.proxy.log.read_text()


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_deleting_the_database_toolset_hands_its_id_back_to_the_config_toolset_that_pins_it(tmp_path: Path) -> None:
    with _pinned_id_proxy(tmp_path, {}, {}, boot_offline=False) as pinned:
        gateway: Final = pinned.proxy.gateway
        path: Final = f"/v1/mcp/toolset/{pinned.toolset_id}"
        with gateway.scenario() as scenario:
            key: Final = scenario.key(object_permission={"mcp_toolsets": [pinned.toolset_id]})
            held: Final = _seen(_pinned_id_call(gateway, key, None))
            name_taken: Final = gateway.request("POST", "/v1/mcp/toolset", {"toolset_name": PINNED, "tools": []})
            edited: Final = gateway.request(
                "PUT", "/v1/mcp/toolset", {"toolset_id": pinned.toolset_id, "description": "edited"}
            )
            deleted: Final = gateway.request("DELETE", path)
            eventually(
                lambda: _seen(_pinned_id_call(gateway, key, None)),
                lambda seen: seen == (200, (f"{CONFIG_A}-add",)),
                seconds=60,
            )
            refused: Final = gateway.request("DELETE", path)
            detail: Final = gateway.request("GET", path)

        assert held == (200, (f"{CONFIG_B}-multiply",)), held
        assert name_taken.status_code == 409 and "config.yaml" in name_taken.text, name_taken.text
        assert edited.status_code == 200 and object_value(edited.json())["description"] == "edited", edited.text
        assert deleted.status_code == 202, deleted.text
        assert refused.status_code == 400 and "config.yaml" in refused.text, refused.text
        assert object_value(detail.json())["is_config"] is True, detail.text


def test_the_llm_gateway_offers_a_config_toolset_by_name_and_never_runs_a_tool_outside_it(rig: Rig) -> None:
    with wire_server(_model_double(_fixed_turn(f"{CONFIG_A}-add"))) as wire, rig.gateway.scenario() as scenario:
        model: Final = scenario.model(model="openai/responses/gpt-4o-mini", api_base=wire.url + "/v1")
        key: Final = scenario.key(object_permission={"mcp_toolsets": [PINNED_ID]})
        rig.first.drain()

        response: Final = rig.gateway.client.post(
            "/v1/responses",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "input": "add", "tools": [{**AUTO, "server_url": "litellm_proxy/mcp/incident"}]},
            timeout=90,
        )
        offered: Final = tuple(
            _tool_names(json.loads(request.body)) for request in wire.drain() if request.method == "POST"
        )

        assert offered and all(names == (f"{CONFIG_A}-multiply",) for names in offered), (offered, response.text)
        assert tool_calls(rig.first.drain()) == (), response.text


def _rest_call(rig: Rig, key: str, server_id: str, name: str) -> httpx.Response:
    return rig.gateway.request(
        "POST", "/mcp-rest/tools/call", {"server_id": server_id, "name": name, "arguments": ADD}, key=key
    )


def test_the_rest_routes_list_and_call_only_the_tools_of_a_config_toolset_named_in_the_request(rig: Rig) -> None:
    with rig.gateway.scenario() as scenario:
        key: Final = scenario.key(object_permission={"mcp_toolsets": [PINNED_ID]})
        first_id: Final = _config_server_id(rig, CONFIG_A)
        rig.first.drain()

        listed: Final = rig.gateway.request("GET", "/mcp-rest/tools/list", key=key, params={"toolset_name": "incident"})
        served: Final = _rest_call(rig, key, first_id, f"{CONFIG_A}-multiply")
        refused: Final = _rest_call(rig, key, first_id, f"{CONFIG_A}-add")

        assert listed.status_code == 200, listed.text
        assert [(tool["mcp_info"]["server_id"], tool["name"]) for tool in listed.json()["tools"]] == [
            (first_id, "multiply")
        ], listed.text
        assert served.status_code == 200 and not refused.is_success, (served.text, refused.text)
        assert [call["body"]["params"]["name"] for call in tool_calls(rig.first.drain())] == ["multiply"]
