"""Every acceptance case of agent change requests, sent to a real proxy on a migrated Postgres.

``agent_change_contract.jsonl`` holds one case per line: the operation, what is unusual about it, and the
status, code, and stored effect it must have. ``_effect`` names the effect from database rows alone."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from tests.integration._support.agent_changes import (
    CONFIGURED_AGENT,
    REDACTED,
    ROOT,
    Fleet,
    Person,
    Row,
    Site,
    State,
    World,
    card,
    delta,
    differing,
    fleet,
    world,
)
from tests.integration._support.client import (
    JSON_OBJECT,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from tests.integration._support.database_relay import StatementFault
from tests.integration._support.process import graceful_stop_seconds

pytestmark: Final = pytest.mark.timeout(8 * graceful_stop_seconds() + 120)

TRANSACTION: Final = b"SET LOCAL lock_timeout"
# An approval's last transaction begins by locking the proposal, after every check made outside one.
BEFORE_THE_SAVE: Final = (b"FOR UPDATE",)
_ITEMS: Final = TypeAdapter(tuple[dict[str, JsonValue], ...])


@dataclass(frozen=True)
class Case:
    id: str
    operation: str
    fixture: Mapping[str, JsonValue]
    http: int
    code: str
    effect: str

    def text(self, name: str) -> str | None:
        value: Final = self.fixture.get(name)
        return None if value is None else str(value)


@dataclass(frozen=True)
class Seen:
    before: State
    response: httpx.Response
    note: str | None = None


CASES: Final = tuple(
    Case(**json.loads(line))
    for line in Path(__file__).with_name("agent_change_contract.jsonl").read_text().splitlines()
)
# No request can reach these on a running proxy, which refuses to start with a salt key it cannot encode.
# test_agent_snapshot.py covers the policy directly.
UNREACHABLE: Final = frozenset({"P.create.cipher_failure", "P.edit.cipher_failure"})


@pytest.fixture(scope="module")
def booted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Fleet]:
    with gateway_from_environment() as shared, fleet(shared, tmp_path_factory.mktemp("change_contract")) as running:
        yield running


def _code(response: httpx.Response) -> str:
    if response.is_success:
        return "ok"
    detail: Final = JSON_OBJECT.validate_json(response.content).get("detail")
    assert detail is not None, response.text
    return "not_found" if detail == "Not Found" else string_value(object_value(detail)["code"])


def _while_held(
    world: World, steps: tuple[bytes, ...], act: Callable[[], object], call: Callable[[], httpx.Response]
) -> tuple[State, httpx.Response]:
    world.fleet.relay.arm(StatementFault(steps, hold=True))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: Final = pool.submit(call)
        try:
            world.fleet.relay.wait()
            act()
            before: Final = world.state()
        finally:
            world.fleet.relay.release()
        return before, pending.result(timeout=20)


def _unreadable(world: World, query: str, *args: object) -> None:
    changed: Final = world.execute(
        f"UPDATE \"LiteLLM_AgentRevision\" SET config='v1:acr-gcm:unreadable' WHERE {query}", *args
    )
    assert changed == 1


def _admin_save(world: World, **fields: JsonValue) -> None:
    world.admin("PATCH", f"/v1/agents/{world.agent}", fields)


def _sized(world: World, create: bool, size: int) -> dict[str, JsonValue]:
    def change(description: str) -> dict[str, JsonValue]:
        return (
            {"agent_name": name, "agent_card_params": card(name, description, world.fleet.peer.url + "/")}
            if create
            else {"agent_card_params": {"description": description}}
        )

    name: Final = "sized-" + uuid.uuid4().hex
    smallest: Final = world.propose("owner", change("x"), made_from=None if create else 3)
    stored: Final = world.config(
        world.row('SELECT * FROM "LiteLLM_AgentRevision" WHERE id=%s', string_value(smallest["id"]))
    )
    used: Final = len(json.dumps(stored, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
    padding: Final = size - used + 1
    return change("\u00e9" * (padding // 2) + "x" * (padding % 2))


FIELD_VALUES: Final[Mapping[str, JsonValue]] = {
    "kill_switch": None,
    "enabled": False,
    "execution_mode": "autonomous",
    "identity_managed": False,
    "identity": None,
    "access_group_ids": [],
    "agent_access_groups": [],
    "object_permission": {},
    "object_permission_id": "",
    "rpm_limit": 0,
    "tpm_limit": 0,
    "session_rpm_limit": 0,
    "session_tpm_limit": 0,
    "version": 0,
    "spend": 0,
    "agent_id": "chosen",
    "created_by": "",
    "updated_by": "",
}


def _propose(world: World, case: Case) -> Seen:
    create: Final = case.operation == "propose_create"
    variation, supplied = case.text("variation"), case.text("supplied")
    name: Final = "proposed-" + uuid.uuid4().hex
    description: Final[dict[str, JsonValue]] = {"agent_card_params": {"description": "proposed"}}
    change: dict[str, JsonValue] = {"agent_name": name} if create else dict(description)  # rebind-ok: cases replace it
    body: Final[dict[str, JsonValue]] = {
        "resource_type": "agent",
        "team_id": world.team,
        **({} if create else {"resource_id": world.agent, "made_from": 3}),
    }
    actor = "owner"  # rebind-ok: cases replace it
    site: Site = "on"  # rebind-ok: cases replace it
    fault: AbstractContextManager[None] = nullcontext()  # rebind-ok: cases replace it
    if supplied is not None:
        change[supplied] = name if supplied == "agent_name" else FIELD_VALUES[supplied]
    match variation:
        case None | "team_member" | "admin_member":
            pass
        case "nonmember":
            world.execute("UPDATE \"LiteLLM_TeamTable\" SET members_with_roles='[]' WHERE team_id=%s", world.team)
        case "no_user":
            key: Final = world.fleet.at("on").post("/key/generate", {"team_id": world.team})["key"]
            world.people["nobody"], actor = Person("", string_value(key)), "nobody"
        case "blocked_team":
            world.propose("owner", {"agent_card_params": {"description": "while open"}})
            world.execute('UPDATE "LiteLLM_TeamTable" SET blocked=true WHERE team_id=%s', world.team)
        case "other_team":
            body["team_id"] = world.other_team
        case "membership_io" | "access_io":
            # Authentication reads the same tables and keeps what it read, so only the proposal's own read is left.
            world.propose("owner", {"agent_card_params": {"description": "warm"}})
            table: Final = b'"LiteLLM_TeamTable"' if variation == "membership_io" else b'"LiteLLM_AgentIdentity"'
            fault = world.failing_statement(table)
        case "agent_io":
            fault = nullcontext()
        case "no_settings":
            site = "absent"
        case "no_key_material":
            site = "keyless"
        case "invalid_url":
            change["litellm_params"] = {"api_base": "ftp://example.org/agent"}
        case "environment_ref":
            change["litellm_params"] = {"api_base": "os.environ/AGENT_URL"}
        case "unknown_field":
            change["unheard_of"] = 1
        case "empty_change":
            change = {}
        case "wrong_resource_type":
            body["resource_type"] = "mcp_server"
        case "normalized_262143" | "normalized_262144" | "normalized_262145":
            change = _sized(world, create, int(variation.rpartition("_")[2]))
        case "marker":
            change["litellm_params"] = {"api_key": REDACTED}
        case "unresolved_marker":
            change["litellm_params"] = {"client_secret": REDACTED}
        case "nested_secret_omitted":
            nested: Final[dict[str, JsonValue]] = {"visible": 2, **({"password": world.marker} if create else {})}
            change["litellm_params"] = {"extra_body": nested}
        case "insert_failure":
            fault = world.failing_write("LiteLLM_AgentRevision", "INSERT")
        case "zero_cost":
            change["litellm_params"] = {"cost_per_query": 0}
        case "fractional_cost":
            change["litellm_params"] = {"cost_per_query": 0.125}
        case "db_absent":
            _unlink(world)
            body["resource_id"] = str(uuid.uuid4())
        case "yaml":
            agents: Final = _ITEMS.validate_json(world.send("reviewer", "GET", "/v1/agents").content)
            (configured,) = (item["agent_id"] for item in agents if item["agent_name"] == CONFIGURED_AGENT)
            _unlink(world)
            body["resource_id"] = configured
        case "wrong_base":
            body["made_from"] = 2
        case "missing_base":
            del body["made_from"]
        case "negative_base":
            body["made_from"] = -1
        case "team_no_reach":
            _direct_agents(world, "unrelated")
        case "key_ceiling":
            narrow: Final = world.fleet.at("on").post(
                "/key/generate",
                {
                    "user_id": world.people["owner"].user_id,
                    "team_id": world.team,
                    "object_permission": {"agents": ["unrelated"]},
                },
            )
            world.people["owner"] = Person(world.people["owner"].user_id, string_value(narrow["key"]))
        case "unrestricted_allow" | "unrestricted_deny":
            _unlink(world)
            site = "on" if variation == "unrestricted_allow" else "deny"
        case "legacy_zero":
            _make_legacy(world)
            body["made_from"] = 0
        case "cardless_description":
            _make_legacy(world)
            body["made_from"] = 0
            world.execute("UPDATE \"LiteLLM_AgentsTable\" SET agent_card_params='{}' WHERE agent_id=%s", world.agent)
        case "header_add":
            change["static_headers"] = {"X-Added": "public"}
        case "unchanged_private_destination":
            site = "strict"
        case "destination_incompatible":
            change["agent_card_params"] = {"url": "https://example.org/elsewhere"}
        case "supplied_id":
            body["resource_id"] = str(uuid.uuid4())
        case "supplied_base":
            body["made_from"] = 0
        case "missing_name":
            change = {"agent_card_params": card("nameless", "proposed")}
        case _:
            raise AssertionError(f"Unknown proposal variation {variation}")
    before: Final = world.state()
    sent: Final = {**body, "change": change}
    if variation == "agent_io":
        return Seen(before, _losing_the_database(world, lambda: world.send(actor, "POST", ROOT, sent, site)))
    with fault:
        response: Final = world.send(actor, "POST", ROOT, sent, site)
    return Seen(before, response)


AGENT_READ: Final = (TRANSACTION, b'"LiteLLM_AgentsTable" WHERE agent_id')


def _losing_the_database(
    world: World, call: Callable[[], httpx.Response], steps: tuple[bytes, ...] = AGENT_READ
) -> httpx.Response:
    """The database drops the request's connection while it waits to send the last of ``steps``."""
    world.fleet.relay.arm(StatementFault(steps, hold=True))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: Final = pool.submit(call)
        try:
            world.fleet.relay.wait()
            world.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname=current_database() AND state='idle in transaction'"
            )
        finally:
            world.fleet.relay.release()
        return pending.result(timeout=30)


def _direct_agents(world: World, *agents: str) -> None:
    changed: Final = world.execute(
        'UPDATE "LiteLLM_ObjectPermissionTable" SET agents=%s WHERE object_permission_id='
        '(SELECT object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id=%s)',
        list(agents),
        world.team,
    )
    assert changed == 1


def _make_legacy(world: World) -> None:
    world.execute('UPDATE "LiteLLM_AgentsTable" SET version=0 WHERE agent_id=%s', world.agent)
    world.execute('DELETE FROM "LiteLLM_AgentRevision" WHERE resource_id=%s', world.agent)


def _unlink(world: World) -> None:
    world.execute('UPDATE "LiteLLM_TeamTable" SET object_permission_id=NULL WHERE team_id=%s', world.team)


def _state_of_proposal(world: World, state: str) -> str:
    if state == "missing":
        return str(uuid.uuid4())
    proposal: Final = string_value(world.propose("owner", {"agent_card_params": {"description": "proposed"}})["id"])
    action: Final[Mapping[str, tuple[str, str, dict[str, JsonValue]]]] = {
        "deployed": ("reviewer", "decide", {"deploy": True}),
        "rejected": ("reviewer", "decide", {"deploy": False, "note": "Please revise"}),
        "withdrawn": ("owner", "withdraw", {}),
    }
    if state in action:
        actor, verb, body = action[state]
        moved: Final = world.send(actor, "POST", f"{ROOT}/{proposal}/{verb}", body)
        assert moved.status_code == 200, moved.text
    return proposal


def _identity(world: World, case: Case) -> tuple[str, Mapping[str, str]]:
    """Who sends a request about one change, and with which extra headers."""
    actor: Final = case.text("actor") or "owner"
    match case.text("caller"):
        case None:
            return actor, {}
        case "agent_key":
            user: Final = world.people[actor].user_id
            key: Final = world.fleet.at("on").post(
                "/key/generate", {"user_id": user, "team_id": world.team, "agent_id": world.agent}
            )["key"]
            world.people["agents_own"] = Person(user, string_value(key))
            return "agents_own", {}
        case "impersonating":
            world.people["gateway"] = Person("", world.fleet.shared.key)
            return "gateway", {"X-LiteLLM-Impersonate-User": world.people[actor].user_id}
        case other:
            raise AssertionError(f"Unknown caller {other}")


def _read_one(world: World, case: Case) -> Seen:
    proposal: Final = _state_of_proposal(world, case.text("state") or "proposed")
    actor, headers = _identity(world, case)
    before: Final = world.state()
    return Seen(before, world.send(actor, "GET", f"{ROOT}/{proposal}", headers=headers))


def _listed(world: World, case: Case) -> Seen:
    _state_of_proposal(world, "proposed")
    actor, headers = _identity(world, case)
    filters: Final = case.fixture.get("query") or {"status": "proposed", "resource_id": world.agent}
    assert isinstance(filters, Mapping)
    before: Final = world.state()
    params: Final = {name: str(value) for name, value in filters.items()}
    return Seen(before, world.send(actor, "GET", ROOT, params=params, headers=headers))


def _withdraw(world: World, case: Case) -> Seen:
    path: Final = f"{ROOT}/{_state_of_proposal(world, case.text('state') or 'proposed')}/withdraw"
    actor, headers = _identity(world, case)
    site: Final[Site] = "keyless" if case.text("site") == "keyless" else "on"
    before: Final = world.state()
    raw: Final[Mapping[str | None, tuple[bytes, str]]] = {
        None: (b"{}", "application/json"),
        "object": (b"{}", "application/json"),
        "empty": (b"", "application/json"),
        "empty_form": (b"", "application/x-www-form-urlencoded"),
        "null": (b"null", "application/json"),
        "array": (b"[]", "application/json"),
        "extra": (b'{"note":"done"}', "application/json"),
        "malformed": (b"{", "application/json"),
    }
    return Seen(before, world.raw(actor, path, *raw[case.text("body")], site, headers=headers))


def _decide(world: World, case: Case) -> Seen:
    deploy: Final = case.operation == "deploy"
    variation, codepoints = case.text("variation"), case.fixture.get("note_codepoints")
    actor: Final = case.text("actor") or "reviewer"
    note: Final = (
        "\U00010348" * codepoints
        if isinstance(codepoints, int)
        else "Reviewed and approved"
        if variation == "note_saved"
        else None
        if deploy
        else "Please revise"
    )
    url: Final = world.fleet.peer.url + "/moved"
    if variation == "legacy_v0":
        _make_legacy(world)
    destination: Final = variation in ("changed_policy", "denied_destination")
    proposal: Final = (
        string_value(
            world.propose(
                "owner",
                {"agent_card_params": {"url": url} if destination else {"description": "proposed"}},
                made_from=0 if variation == "legacy_v0" else 3,
            )["id"]
        )
        if variation
        else _state_of_proposal(world, case.text("state") or "proposed")
    )
    body: Final[dict[str, JsonValue]] = {"deploy": deploy, **({} if note is None else {"note": note})}

    sender, headers = _identity(world, case) if case.text("caller") else (actor, {})

    def call(site: Site = "on") -> httpx.Response:
        return world.send(sender, "POST", f"{ROOT}/{proposal}/decide", body, site, headers=headers)

    site: Site = "on"  # rebind-ok: cases replace it
    fault: AbstractContextManager[object] = nullcontext()  # rebind-ok: cases replace it
    match variation:
        case None | "note_saved" | "legacy_v0":
            pass
        case "v4" | "unrelated_admin_change":
            _admin_save(world, **({"rpm_limit": 7} if variation == "v4" else {"tpm_limit": 9}))
        case "missing_live":
            world.admin("DELETE", f"/v1/agents/{world.agent}")
        case "unreadable":
            _unreadable(world, "id=%s", proposal)
        case "changed_policy" | "denied_destination":
            site = "strict"
        case "lock_timeout":
            fault = world.locked('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', world.agent)
        case "db_unavailable" | "proposal_io":
            pass
        case "postimage_mismatch":
            fault = world.rewritten_card()
        case "after_commit_error":
            fault = world.failing_cache_deletes()
        case "lost_membership":
            world.execute("UPDATE \"LiteLLM_TeamTable\" SET members_with_roles='[]' WHERE team_id=%s", world.team)
        case "lost_reach":
            _direct_agents(world, "unrelated")
        case "team_deleted":
            world.admin("POST", "/team/delete", {"team_ids": [world.team]})
        case "already_withdrawn":
            assert world.send("owner", "POST", f"{ROOT}/{proposal}/withdraw", {}).status_code == 200
        case _:
            raise AssertionError(f"Unknown decision variation {variation}")
    lost: Final[Mapping[str | None, tuple[bytes, ...]]] = {
        "db_unavailable": (TRANSACTION,),
        "proposal_io": (TRANSACTION, b'"LiteLLM_AgentRevision"'),
    }
    before: Final = world.state()
    if variation in lost:
        return Seen(before, _losing_the_database(world, lambda: call(site), lost[variation]), note)
    with fault:
        response: Final = call(site)
    if variation == "after_commit_error":
        _assert_refreshed(world)
    return Seen(before, response, note)


def _assert_refreshed(world: World) -> None:
    """The card a caller gets comes from the proxy's memory, so this fails until that holds the saved agent."""
    card_path: Final = f"/a2a/{world.agent}/.well-known/agent-card.json"
    served: Final = JSON_OBJECT.validate_json(world.send("owner", "GET", card_path).content)
    assert served["description"] == object_value(world.live()["agent_card_params"])["description"]


def _permission_of_team(world: World) -> str:
    return string_value(
        world.row('SELECT * FROM "LiteLLM_TeamTable" WHERE team_id=%s', world.team)["object_permission_id"]
    )


def _access_group(world: World, *agents: str) -> str:
    identity: Final = "group-" + uuid.uuid4().hex
    world.execute(
        'INSERT INTO "LiteLLM_AccessGroupTable" (access_group_id, access_group_name, access_agent_ids) VALUES (%s,%s,%s)',
        identity,
        identity,
        list(agents),
    )
    return identity


def _link(world: World, *agents: str) -> str:
    identity: Final = str(uuid.uuid4())
    world.execute(
        'INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id, agents) VALUES (%s,%s)',
        identity,
        list(agents),
    )
    world.execute('UPDATE "LiteLLM_TeamTable" SET object_permission_id=%s WHERE team_id=%s', identity, world.team)
    return identity


def _shape_team(world: World, shape: str, reserved: str) -> None:
    permission: Final = _permission_of_team(world)

    def declare(agents: tuple[str, ...] = (), groups: tuple[str, ...] = ()) -> None:
        world.execute(
            'UPDATE "LiteLLM_ObjectPermissionTable" SET agents=%s, agent_access_groups=%s WHERE object_permission_id=%s',
            list(agents),
            list(groups),
            permission,
        )

    def unify(*agents: str) -> None:
        declare()
        world.execute(
            'UPDATE "LiteLLM_TeamTable" SET access_group_ids=%s WHERE team_id=%s',
            [_access_group(world, *agents)],
            world.team,
        )

    match shape:
        case "absent":
            _unlink(world)
        case "empty_arrays":
            declare()
        case "direct_other":
            declare(agents=(world.agent,))
        case "direct_has":
            declare(agents=(world.agent, reserved))
        case "group_misses":
            world.execute(
                "UPDATE \"LiteLLM_AgentsTable\" SET agent_access_groups='{legacy}' WHERE agent_id=%s", world.agent
            )
            declare(groups=("legacy",))
        case "declared_no_members":
            declare(groups=("empty",))
        case "unified_hits":
            unify(world.agent, reserved)
        case "unified_misses":
            unify(world.agent)
        case _:
            raise AssertionError(f"Unknown team shape {shape}")


def _deploy_create(world: World, case: Case) -> Seen:
    site: Final[Site] = "deny" if case.fixture.get("default_deny") else "on"
    variation, broken, after_commit = case.text("variation"), case.text("fault"), case.text("after_commit")
    name: Final = "created-" + uuid.uuid4().hex
    change: Final[dict[str, JsonValue]] = {
        "agent_name": name,
        "agent_card_params": card(name, "created", world.fleet.peer.url + "/"),
        "litellm_params": {"cost_per_query": 0.5},
    }
    proposal: Final = world.propose("owner", change, made_from=None)
    reserved: Final = string_value(proposal["resource_id"])
    path: Final = f"{ROOT}/{string_value(proposal['id'])}/decide"
    shape: Final = case.text("shape")
    if shape is not None:
        _shape_team(world, shape, reserved)

    def call(where: Site = site) -> httpx.Response:
        return world.send("reviewer", "POST", path, {"deploy": True}, where)

    meanwhile: Final[Mapping[str, Callable[[], object]]] = {
        "link_replaced": lambda: _link(world, world.agent),
        "lost_link_insert": lambda: _link(world, world.agent),
        "unified_changed": lambda: world.execute(
            'UPDATE "LiteLLM_TeamTable" SET access_group_ids=%s WHERE team_id=%s',
            [_access_group(world, reserved)],
            world.team,
        ),
        "direct_changed": lambda: _direct_agents(world, world.agent, reserved),
        "group_changed": lambda: world.execute(
            "UPDATE \"LiteLLM_ObjectPermissionTable\" SET agent_access_groups='{late}' WHERE object_permission_id=%s",
            _permission_of_team(world),
        ),
    }
    if variation in meanwhile:
        if variation == "lost_link_insert":
            _unlink(world)
            world.execute(
                'UPDATE "LiteLLM_TeamTable" SET access_group_ids=%s WHERE team_id=%s',
                [_access_group(world)],
                world.team,
            )
        return Seen(*_while_held(world, BEFORE_THE_SAVE, meanwhile[variation], call))
    match variation:
        case None:
            pass
        case "team_recreated" | "team_deleted":
            world.admin("POST", "/team/delete", {"team_ids": [world.team]})
            if variation == "team_recreated":
                world.admin("POST", "/team/new", {"team_id": world.team, "team_alias": "recreated-" + world.team})
                member: Final[dict[str, JsonValue]] = {"role": "user", "user_id": world.people["owner"].user_id}
                world.admin("POST", "/team/member_add", {"team_id": world.team, "member": member})
        case "team_blocked":
            world.admin("POST", "/team/block", {"team_id": world.team})
        case "member_removed":
            world.admin(
                "POST", "/team/member_delete", {"team_id": world.team, "user_id": world.people["owner"].user_id}
            )
        case "duplicate_name":
            world.admin("POST", "/v1/agents", {"agent_name": name, "agent_card_params": card(name, "taken")})
        case _:
            raise AssertionError(f"Unknown create variation {variation}")
    if broken in ("link_insert", "link_update"):
        _unlink(world)
        world.execute(
            'UPDATE "LiteLLM_TeamTable" SET access_group_ids=%s WHERE team_id=%s', [_access_group(world)], world.team
        )
    faults: Final[Mapping[str | None, Callable[[], AbstractContextManager[None]]]] = {
        None: nullcontext,
        "grant_update": lambda: world.failing_write("LiteLLM_ObjectPermissionTable", "UPDATE"),
        "link_insert": lambda: world.failing_write("LiteLLM_ObjectPermissionTable", "INSERT"),
        "link_update": lambda: world.failing_write("LiteLLM_TeamTable", "UPDATE"),
        "commit_aborted": lambda: world.failing_write("LiteLLM_AgentRevision", "UPDATE", at_commit=True),
        "cache": world.failing_cache_deletes,
    }
    reads: Final = {
        "read_team": b'FROM "LiteLLM_TeamTable"',
        "read_permission": b'FROM "LiteLLM_ObjectPermissionTable"',
    }
    before: Final = world.state()
    if broken in reads:
        return Seen(before, _losing_the_database(world, call, (*BEFORE_THE_SAVE, reads[broken])))
    with faults[broken or after_commit]():
        response: Final = call()
    return Seen(before, response)


def _restore(world: World, case: Case) -> Seen:
    """An admin brings an earlier version back. The agent is at version 3, and version 1 is what it was first."""
    variation: Final = case.text("variation")
    version: Final = {"current": 3, "unknown": 9, "legacy_zero": 0}.get(variation or "", 1)
    body: Final[dict[str, JsonValue]] = {
        "version": version,
        "expected_version": {"behind": 2, "legacy_zero": 0}.get(variation or "", 3),
        **({"force": True} if variation == "extra_field" else {}),
    }
    agent: str = world.agent  # rebind-ok: cases replace it
    fault: AbstractContextManager[object] = nullcontext()  # rebind-ok: cases replace it
    match variation:
        case None | "current" | "unknown" | "behind" | "extra_field" | "db_unavailable":
            pass
        case "legacy_zero":
            _make_legacy(world)
        case "missing_agent":
            agent = str(uuid.uuid4())
        case "yaml":
            agents: Final = _ITEMS.validate_json(world.send("reviewer", "GET", "/v1/agents").content)
            (agent,) = (str(item["agent_id"]) for item in agents if item["agent_name"] == CONFIGURED_AGENT)
        case "unreadable":
            _unreadable(world, "resource_id=%s AND version=1", world.agent)
        case "lock_timeout":
            fault = world.locked('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', world.agent)
        case "commit_aborted":
            fault = world.failing_write("LiteLLM_AgentRevision", "INSERT", at_commit=True)
        case "after_commit_error":
            fault = world.failing_cache_deletes()
        case _:
            raise AssertionError(f"Unknown restore variation {variation}")
    sender, headers = _identity(world, case) if case.text("caller") else (case.text("actor") or "reviewer", {})

    def call() -> httpx.Response:
        return world.send(sender, "POST", f"/v1/agents/{agent}/rollback", body, headers=headers)

    before: Final = world.state()
    if variation == "db_unavailable":
        return Seen(before, _losing_the_database(world, call, (TRANSACTION,)))
    with fault:
        response: Final = call()
    if variation == "after_commit_error":
        _assert_refreshed(world)
    return Seen(before, response)


def _gated(world: World, case: Case) -> Seen:
    mode: Final = case.text("gate") or ""
    site: Final[Site] = "unreadable" if mode == "unreadable" else "off"
    proposal: Final = _state_of_proposal(world, "proposed")
    edit: Final[dict[str, JsonValue]] = {
        "resource_id": world.agent,
        "made_from": 3,
        "change": {"agent_card_params": {"description": "unseen"}},
    }
    create: Final[dict[str, JsonValue]] = {"change": {"agent_name": "unseen-" + world.name}}
    posts: Final[Mapping[str, tuple[str, dict[str, JsonValue]]]] = {
        "propose_edit": (ROOT, {"resource_type": "agent", "team_id": world.team, **edit}),
        "propose_create": (ROOT, {"resource_type": "agent", "team_id": world.team, **create}),
        "withdraw": (f"{ROOT}/{proposal}/withdraw", {}),
        "deploy": (f"{ROOT}/{proposal}/decide", {"deploy": True}),
        "reject": (f"{ROOT}/{proposal}/decide", {"deploy": False, "note": "Please revise"}),
        "restore": (f"/v1/agents/{world.agent}/rollback", {"version": 1, "expected_version": 3}),
    }
    before: Final = world.state()
    read: Final = ROOT if case.operation == "list" else f"{ROOT}/{proposal}"
    response, unknown = _beside_an_unknown_route(world, posts.get(case.operation), read, mode == "off_bad_input", site)
    assert (response.status_code, response.json()) == (unknown.status_code, unknown.json())
    return Seen(before, response)


def _beside_an_unknown_route(
    world: World, posted: tuple[str, dict[str, JsonValue]] | None, change: str, bad_input: bool, site: Site
) -> tuple[httpx.Response, httpx.Response]:
    """What a gated request answers, and what the same request to a route that does not exist answers."""
    if posted is None:
        return world.send("owner", "GET", change, site=site), world.send("owner", "GET", "/v1/unheard_of", site=site)
    content: Final = b"{" if bad_input else json.dumps(posted[1]).encode()
    return (
        world.raw("owner", posted[0], content, "application/json", site),
        world.raw("owner", "/v1/unheard_of", b"{}", "application/json", site),
    )


def _effect(world: World, case: Case, seen: Seen) -> str:
    after: Final = world.state()
    agents, revisions, teams, permissions, groups = (
        delta(seen.before, after, table) for table in ("agents", "revisions", "teams", "permissions", "groups")
    )
    access: Final = (teams.shape, permissions.shape, groups.shape)
    untouched: Final = ((0, 0, 0),) * 3
    body: Final = _fields(seen.response)
    assert revisions.removed == ()
    match agents.shape, revisions.shape:
        case (0, 0, 1), ((0, 0, 1) | (1, 0, 1)) if access == untouched:
            return _deployed(world, seen, agents.changed[0], revisions.changed[0], after, body)
        case (0, 0, 1), (1, 0, 0) if access == untouched:
            return _restored(world, seen, agents.changed[0], revisions.added[0], body)
        case (1, 0, 0), (0, 0, 1) if groups.shape == (0, 0, 0):
            _assert_promoted(world, seen, *revisions.changed[0], 1)
            _assert_matches_live(world, revisions.changed[0][1], agents.added[0])
            return "create_" + _grant(world, string_value(agents.added[0]["agent_id"]), seen.before, after)
        case _:
            pass
    assert agents.shape == (0, 0, 0) and access == untouched, seen.response.text
    if revisions.changed:
        assert revisions.added == () and len(revisions.changed) == 1
        return _closed(world, seen, *revisions.changed[0])
    proposals: Final = tuple(row for row in revisions.added if row["status"] == "proposed")
    # An agent whose history is behind gets what it is recorded first, whatever the request is then answered.
    for recorded in revisions.added:
        if recorded["status"] == "deployed":
            assert (recorded["kind"], recorded["version"], recorded["resource_id"]) == ("baseline", 0, world.agent)
    if case.operation == "list":
        assert revisions.added == ()
        return (
            f"listed_{len(_ITEMS.validate_python(_fields(seen.response)['items']))}"
            if seen.response.is_success
            else "none"
        )
    if case.operation in ("get", "withdraw"):
        assert revisions.added == ()
        return f"read_{body['status']}" if seen.response.is_success else "none"
    if not proposals or case.operation in ("deploy", "reject", "deploy_create"):
        assert case.operation in ("deploy", "reject", "deploy_create") or not proposals
        return "none"
    (proposal,) = proposals
    return _proposed(world, case, proposal, body)


def _assert_matches_live(world: World, revision: Row, live: Row) -> None:
    config: Final = world.config(revision)
    for column in (
        "agent_name",
        "agent_card_params",
        "litellm_params",
        "static_headers",
        "enabled",
        "execution_mode",
        "rpm_limit",
        "tpm_limit",
    ):
        assert (config[column] or None) == (live[column] or None), column


def _closed(world: World, seen: Seen, old: Row, new: Row) -> str:
    status: Final = string_value(new["status"])
    withdrawn: Final = status == "withdrawn"
    assert old["status"] == "proposed" and status in ("withdrawn", "rejected")
    assert differing(old, new) == {"status", "decided_by", "decided_at"} | (set() if withdrawn else {"note"})
    assert new["decided_by"] == world.people["owner" if withdrawn else "reviewer"].user_id
    assert new["note"] == seen.note
    assert _fields(seen.response)["status"] == status
    return status


def _assert_promoted(world: World, seen: Seen, old: Row, new: Row, version: int) -> None:
    assert old["status"] == "proposed" and new["status"] == "deployed"
    assert differing(old, new) <= {"status", "version", "decided_by", "decided_at", "note"}
    assert (new["version"], new["decided_by"], new["note"]) == (
        version,
        world.people["reviewer"].user_id,
        seen.note,
    )


def _deployed(
    world: World, seen: Seen, agent: tuple[Row, Row], promoted: tuple[Row, Row], after: State, body: Row
) -> str:
    (old, new), version = agent, agent[1]["version"]
    assert isinstance(version, int) and version == body["version"]
    _assert_promoted(world, seen, *promoted, version)
    _assert_matches_live(world, promoted[1], new)
    assert differing(old, new) <= {"version", "agent_card_params", "litellm_params", "updated_at", "updated_by"} | {
        "static_headers"
    }
    assert object_value(new["agent_card_params"])["description"] == "proposed"
    assert object_value(world.config(promoted[1])["litellm_params"])["api_key"] == world.marker
    _assert_baseline(world, old, after)
    return f"deploy{version}"


def _restored(world: World, seen: Seen, agent: tuple[Row, Row], added: Row, body: Row) -> str:
    old, new = agent
    version: Final = new["version"]
    assert isinstance(version, int) and version == body["version"] == old["version"] + 1
    assert (added["kind"], added["status"], added["version"], added["restored_from"]) == (
        "rollback",
        "deployed",
        version,
        1,
    )
    assert added["created_by"] == added["decided_by"] == world.people["reviewer"].user_id
    _assert_matches_live(world, added, new)
    assert differing(old, new) <= {"version", "agent_card_params", "litellm_params", "updated_at", "updated_by"}
    assert object_value(new["agent_card_params"])["description"] == "first"
    assert object_value(world.config(added)["litellm_params"])["api_key"] == world.marker
    return f"restore{version}"


def _assert_baseline(world: World, old: Row, after: State) -> None:
    """An agent saved before versions existed has version 0 recorded as what it was."""
    baselines: Final = tuple(
        row for row in after["revisions"].values() if row["kind"] == "baseline" and row["resource_id"] == world.agent
    )
    if old["version"] == 0:
        (baseline,) = baselines
        assert baseline["version"] == 0
        _assert_matches_live(world, baseline, old)


def _grant(world: World, agent: str, before: State, after: State) -> str:
    teams, permissions = delta(before, after, "teams"), delta(before, after, "permissions")
    if teams.shape == permissions.shape == (0, 0, 0):
        return "keep"
    if teams.shape == (0, 0, 0) and permissions.shape == (0, 0, 1):
        ((old, new),) = permissions.changed
        assert differing(old, new) == {"agents"}
        assert new["agents"] == [*list_value(old["agents"] or []), agent]
        return "append"
    assert teams.shape == (0, 0, 1) and permissions.shape == (1, 0, 0)
    ((unlinked, linked),), (permission,) = teams.changed, permissions.added
    assert differing(unlinked, linked) <= {"object_permission_id", "updated_at"}
    assert (linked["team_id"], linked["object_permission_id"]) == (world.team, permission["object_permission_id"])
    assert permission["agents"] == [agent]
    return "link"


def _fields(response: httpx.Response) -> Mapping[str, JsonValue]:
    value: Final = response.json() if response.content else {}
    return value if isinstance(value, dict) else {}


def _proposed(world: World, case: Case, row: Row, body: Mapping[str, JsonValue]) -> str:
    create: Final = row["kind"] == "proposal_create"
    assert row["status"] == body["status"] == "proposed"
    assert row["id"] == body["id"]
    assert row["resource_id"] == body["resource_id"] != ""
    assert (row["resource_id"] == world.agent) != create
    assert (row["version"], row["restored_from"], row["decided_by"], row["decided_at"], row["note"]) == (None,) * 5
    assert (row["created_by"], row["team_id"]) == (world.people["owner"].user_id, world.team)
    assert row["made_from"] == (None if create else 0 if case.text("variation") == "legacy_zero" else 3)
    config: Final = world.config(row)
    if not create:
        assert object_value(config["litellm_params"])["api_key"] == world.marker
        assert object_value(object_value(config["litellm_params"])["extra_body"])["password"] == world.marker
        expected_headers: Final = {"X-Added": "public"} if case.text("variation") == "header_add" else {}
        assert config["static_headers"] == {"X-Protected": world.marker, **expected_headers}
        assert (config["rpm_limit"], config["extra_headers"]) == (500, ["x-forwarded"])
    expected_cost: Final = {"zero_cost": 0, "fractional_cost": 0.125}.get(case.text("variation") or "")
    if expected_cost is not None:
        assert object_value(config["litellm_params"])["cost_per_query"] == expected_cost
    return "proposed_create" if create else "proposed_edit"


def _is_change_route(reply: httpx.Response) -> bool:
    path: Final = reply.request.url.path
    return path.startswith(ROOT)


OPERATIONS: Final[Mapping[str, Callable[[World, Case], Seen]]] = {
    "propose_create": _propose,
    "propose_edit": _propose,
    "get": _read_one,
    "withdraw": _withdraw,
    "deploy": _decide,
    "reject": _decide,
    "list": _listed,
    "deploy_create": _deploy_create,
    "restore": _restore,
}


@pytest.mark.parametrize("case", [pytest.param(case, id=case.id) for case in CASES if case.id not in UNREACHABLE])
def test_each_request_has_its_agreed_status_code_and_stored_effect(booted: Fleet, case: Case) -> None:
    as_admin: Final = case.text("actor") == "owner_admin" or case.text("variation") == "admin_member"
    with world(booted, owner_is_admin=as_admin) as people:
        perform: Final = _gated if case.text("gate") else OPERATIONS[case.operation]
        seen: Final = perform(people, case)
        observed: Final = (seen.response.status_code, _code(seen.response), _effect(people, case, seen))
        assert observed == (case.http, case.code, case.effect), seen.response.text
        leaks: Final = tuple(
            reply.request.url.path for reply in people.sent if _is_change_route(reply) and people.marker in reply.text
        )
        assert leaks == (), "A protected value was returned"
