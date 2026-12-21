"""Every acceptance case of agent change requests, sent to a real proxy on a migrated Postgres.

``agent_change_contract.jsonl`` holds one case per line: the operation, what is unusual about it, and the
status, code, and stored effect it must have. ``_effect`` names the effect from database rows alone."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

from tests.integration._support.agent_changes import (
    CONFIGURED_AGENT,
    REDACTED,
    ROOT,
    TRUSTED_TENANT,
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
    eventually,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from tests.integration._support.database_relay import StatementFault
from tests.integration._support.process import graceful_stop_seconds

pytestmark: Final = pytest.mark.timeout(8 * graceful_stop_seconds() + 120)

TRANSACTION: Final = b"SET LOCAL lock_timeout"
BETWEEN_PLAN_AND_COMMIT: Final = (b'"LiteLLM_AgentRevision"', b"COMMIT", TRANSACTION)
BUMP: Final = b"SET version = version + 1"
REFRESH: Final = (BUMP, b"COMMIT", b'"LiteLLM_AgentsTable"')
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
    competitors: frozenset[str] = field(default_factory=frozenset)


CASES: Final = tuple(
    Case(**json.loads(line))
    for line in Path(__file__).with_name("agent_change_contract.jsonl").read_text().splitlines()
)
# No request can reach these on a running proxy. A legacy access group lists agents by a column on the agent's own row,
# so it can never name an agent that does not exist yet, and a proxy refuses to start with a salt key it cannot encode.
# test_agent_history_real_io.py and test_agent_snapshot.py cover both policies directly.
UNREACHABLE: Final = frozenset({"G.group_hits.0", "G.group_hits.1", "P.create.cipher_failure", "P.edit.cipher_failure"})


@pytest.fixture(scope="module")
def booted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Fleet]:
    with gateway_from_environment() as shared, fleet(shared, tmp_path_factory.mktemp("change_contract")) as running:
        yield running


def _code(response: httpx.Response) -> str:
    if response.is_success:
        return "ok"
    detail: Final = JSON_OBJECT.validate_json(response.content).get("detail")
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


def test_a_new_hold_does_not_consume_an_unclaimed_fault(booted: Fleet) -> None:
    with world(booted) as people:
        booted.relay.arm(StatementFault((TRANSACTION,)))
        response: Final = people.send(
            "reviewer", "POST", f"/v1/agents/{people.agent}/rollback", {"version": 2, "expected_version": 3}
        )
        assert (response.status_code, _code(response)) == (503, "store_unavailable")
        booted.relay.arm(StatementFault((BUMP,), hold=True))
        with pytest.raises(AssertionError, match="never sent"):
            booted.relay.wait(seconds=0)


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
            assert world.send("owner", "GET", ROOT).status_code == 200
            world.execute('UPDATE "LiteLLM_TeamTable" SET blocked=true WHERE team_id=%s', world.team)
        case "other_team":
            body["team_id"] = world.other_team
        case "membership_io":
            fault = world.failing_statement(TRANSACTION, b'"LiteLLM_TeamTable"')
        case "access_io":
            fault = world.failing_statement(TRANSACTION, b'"LiteLLM_ObjectPermissionTable"')
        case "agent_io":
            fault = world.failing_statement(TRANSACTION, b'"LiteLLM_AgentsTable" WHERE agent_id')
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
        case "alert_failure":
            fault = world.failing_alerts()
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
    with fault:
        response: Final = world.send(actor, "POST", ROOT, {**body, "change": change}, site)
    return Seen(before, response)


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


def _unreadable(world: World, query: str, *args: object) -> None:
    changed: Final = world.execute(
        f"UPDATE \"LiteLLM_AgentRevision\" SET config='v1:acr-gcm:unreadable' WHERE {query}", *args
    )
    assert changed == 1


def _admin_save(world: World, **fields: JsonValue) -> None:
    world.admin("PATCH", f"/v1/agents/{world.agent}", fields)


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


def _read_one(world: World, case: Case) -> Seen:
    proposal: Final = _state_of_proposal(world, case.text("state") or "proposed")
    before: Final = world.state()
    return Seen(before, world.send(case.text("actor") or "owner", "GET", f"{ROOT}/{proposal}"))


def _withdraw(world: World, case: Case) -> Seen:
    path: Final = f"{ROOT}/{_state_of_proposal(world, case.text('state') or 'proposed')}/withdraw"
    before: Final = world.state()
    actor: Final = case.text("actor") or "owner"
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
    return Seen(before, world.raw(actor, path, *raw[case.text("body")]))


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

    def call(site: Site = "on") -> httpx.Response:
        return world.send(actor, "POST", f"{ROOT}/{proposal}/decide", body, site)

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
        case "db_unavailable":
            fault = world.failing_statement(TRANSACTION)
        case "proposal_io":
            fault = world.failing_statement(TRANSACTION, b'"LiteLLM_AgentRevision"')
        case "postimage_mismatch":
            fault = world.rewritten_card()
        case "after_commit_error":
            fault = world.failing_statement(*REFRESH)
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
    before: Final = world.state()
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


def _unlink(world: World) -> None:
    world.execute('UPDATE "LiteLLM_TeamTable" SET object_permission_id=NULL WHERE team_id=%s', world.team)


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
        return Seen(*_while_held(world, BETWEEN_PLAN_AND_COMMIT, meanwhile[variation], call))
    match variation:
        case None:
            pass
        case "shared_permission":
            world.execute(
                'UPDATE "LiteLLM_TeamTable" SET object_permission_id=%s WHERE team_id=%s',
                _permission_of_team(world),
                world.other_team,
            )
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
        "read_team": lambda: world.failing_statement(TRANSACTION, b'"LiteLLM_TeamTable"'),
        "read_permission": lambda: world.failing_statement(TRANSACTION, b'"LiteLLM_ObjectPermissionTable"'),
        "grant_update": lambda: world.failing_write("LiteLLM_ObjectPermissionTable", "UPDATE"),
        "link_insert": lambda: world.failing_write("LiteLLM_ObjectPermissionTable", "INSERT"),
        "link_update": lambda: world.failing_write("LiteLLM_TeamTable", "UPDATE"),
        "commit_aborted": lambda: world.failing_write("LiteLLM_AgentRevision", "UPDATE", at_commit=True),
        "cache": world.failing_cache_deletes,
        "alert": world.failing_alerts,
        "refresh": lambda: world.failing_statement(*REFRESH),
    }
    before: Final = world.state()
    with faults[broken or after_commit]():
        response: Final = call()
    return Seen(before, response)


def _rollback(world: World, case: Case) -> Seen:
    variation: Final = case.text("variation")
    body: dict[str, JsonValue] = {"version": 2, "expected_version": 3}  # rebind-ok: cases replace it
    site: Site = "on"  # rebind-ok: cases replace it
    fault: AbstractContextManager[object] = nullcontext()  # rebind-ok: cases replace it

    def call() -> httpx.Response:
        return world.send(case.text("actor") or "reviewer", "POST", f"/v1/agents/{world.agent}/rollback", body, site)

    def move_agent(url: str) -> None:
        live: Final = object_value(world.live()["agent_card_params"])
        _admin_save(world, agent_card_params={**live, "url": url})
        world.execute('DELETE FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=1', world.agent)
        # The contract restores v2 over v3, so the move takes the place of v3.
        world.execute('DELETE FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=3', world.agent)
        world.execute(
            'UPDATE "LiteLLM_AgentRevision" SET version=3, made_from=2 WHERE resource_id=%s AND version=4', world.agent
        )
        world.execute('UPDATE "LiteLLM_AgentsTable" SET version=3 WHERE agent_id=%s', world.agent)

    match variation:
        case None:
            pass
        case "v4":
            _admin_save(world, rpm_limit=7)
        case "missing_live":
            return Seen(
                *_while_held(
                    world,
                    BETWEEN_PLAN_AND_COMMIT,
                    lambda: world.admin("DELETE", f"/v1/agents/{world.agent}"),
                    call,
                )
            )
        case "unreadable":
            _unreadable(world, "resource_id=%s AND version=2", world.agent)
        case "changed_policy":
            world.execute(
                "UPDATE \"LiteLLM_AgentsTable\" SET agent_card_params=jsonb_set(agent_card_params,'{url}',%s::jsonb) "
                "WHERE agent_id=%s",
                json.dumps(world.fleet.peer.url + "/newer"),
                world.agent,
            )
            site = "strict"
        case "incompatible_destination":
            move_agent("https://example.org/agent")
        case "lock_timeout":
            fault = world.locked('SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', world.agent)
        case "db_unavailable":
            fault = world.failing_statement(TRANSACTION)
        case "postimage_mismatch":
            fault = world.rewritten_card()
        case "after_commit_error":
            fault = world.failing_statement(*REFRESH)
        case "old_config":
            body["version"] = 1
        case "credential_changed":
            rotated: Final = world.marker + "-rotated"
            _admin_save(world, litellm_params={"api_key": rotated}, static_headers={"X-Protected": rotated})
            body = {"version": 2, "expected_version": 4}
            world.execute('DELETE FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=3', world.agent)
            world.execute(
                'UPDATE "LiteLLM_AgentRevision" SET version=3, made_from=2 WHERE resource_id=%s AND version=4',
                world.agent,
            )
            world.execute('UPDATE "LiteLLM_AgentsTable" SET version=3 WHERE agent_id=%s', world.agent)
            body = {"version": 2, "expected_version": 3}
        case "tombstone":
            world.execute(
                "UPDATE \"LiteLLM_AgentRevision\" SET kind='delete', config=NULL WHERE resource_id=%s AND version=2",
                world.agent,
            )
        case "different_agent":
            other: Final = world.admin(
                "POST", "/v1/agents", {"agent_name": "other-" + world.name, "agent_card_params": card("other", "x")}
            )
            world.admin("PATCH", f"/v1/agents/{string_value(other['agent_id'])}", {"rpm_limit": 1})
            world.execute('DELETE FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=2', world.agent)
        case "missing_source":
            world.execute('DELETE FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND version=2', world.agent)
        case "current":
            body["version"] = 3
        case "future":
            body["version"] = 9
        case "baseline_zero":
            _make_legacy(world)
            for description in ("second", "third", "fourth"):
                _admin_save(
                    world,
                    agent_card_params={**object_value(world.live()["agent_card_params"]), "description": description},
                )
            body["version"] = 0
        case "missing_expected":
            del body["expected_version"]
        case _:
            raise AssertionError(f"Unknown rollback variation {variation}")
    before: Final = world.state()
    with fault:
        response: Final = call()
    if variation == "after_commit_error":
        _assert_refreshed(world)
    return Seen(before, response)


def _admin(world: World, case: Case) -> Seen:
    site: Final[Site] = "off" if case.text("switch") == "off" else "on"
    path: Final = f"/v1/agents/{world.agent}"
    if case.text("base") == "legacy":
        _make_legacy(world)
    fault_name, variation = case.text("fault"), case.text("variation")
    live: Final = object_value(world.live()["agent_card_params"])
    created: Final = "admin-" + uuid.uuid4().hex
    requests: Final[Mapping[str, tuple[str, str, dict[str, JsonValue] | None]]] = {
        "admin_create": ("POST", "/v1/agents", {"agent_name": created, "agent_card_params": card(created, "admin")}),
        "admin_put": (
            "PUT",
            path,
            {"agent_name": world.name, "agent_card_params": {**live, "description": "saved"}, "tpm_limit": 77},
        ),
        "admin_patch": ("PATCH", path, {"tpm_limit": 77}),
        "admin_delete": ("DELETE", path, None),
    }
    method, target, body = requests[case.operation]

    def call(at: Site = site, sent: dict[str, JsonValue] | None = body) -> httpx.Response:
        return world.send("reviewer", method, target, sent, at)

    if variation in ("one_conflict", "two_conflicts"):
        return _conflicting_patch(world, call, rounds=1 if variation == "one_conflict" else 2)
    writer: Final = {"admin_create": "INSERT", "admin_delete": "DELETE"}.get(case.operation, "UPDATE")
    before: Final = world.state()
    if variation == "deadlock_victim":
        return Seen(before, _deadlocked_patch(world, path))
    if variation == "history_key_missing":
        return Seen(before, call("keyless"))
    if variation == "identity_failure":
        identity: Final[dict[str, JsonValue]] = {
            "identity": {
                "provider": "microsoft_entra",
                "tenant_id": TRUSTED_TENANT,
                "client_id": str(uuid.uuid4()),
                "service_principal_id": str(uuid.uuid4()),
            }
        }
        with world.failing_statement(b'"LiteLLM_RetiredAgentIdentity"'):
            return Seen(before, call(site, identity))
    faults: Final[Mapping[str | None, Callable[[], AbstractContextManager[object]]]] = {
        None: nullcontext,
        "ok": nullcontext,
        "snapshot": lambda: world.failing_write("LiteLLM_AgentRevision", "INSERT"),
        "writer": lambda: world.failing_write("LiteLLM_AgentsTable", writer),
        "lock_timeout": lambda: world.locked(
            'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE', world.agent
        ),
        "refresh_failed": lambda: world.failing_statement(*REFRESH),
    }
    with faults[variation or fault_name]():
        response: Final = call()
    return Seen(before, response)


def _conflicting_patch(world: World, call: Callable[[], httpx.Response], *, rounds: int) -> Seen:
    relay: Final = world.fleet.relay
    before: Final = world.state()
    relay.arm(*(StatementFault((BUMP,), hold=True),) * rounds)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: Final = pool.submit(call)
        for round_number in range(rounds):
            relay.wait()
            _admin_save(world, rpm_limit=600 + round_number)
            relay.release()
        return Seen(before, pending.result(timeout=20), competitors=frozenset({"rpm_limit"}))


def _deadlocked_patch(world: World, path: str) -> httpx.Response:
    permission: Final = str(uuid.uuid4())
    world.execute('INSERT INTO "LiteLLM_ObjectPermissionTable" (object_permission_id) VALUES (%s)', permission)
    world.execute('UPDATE "LiteLLM_AgentsTable" SET object_permission_id=%s WHERE agent_id=%s', permission, world.agent)
    lock_agent: Final = 'SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=%s FOR UPDATE'
    with ThreadPoolExecutor(max_workers=1) as pool, world.locked(lock_agent, world.agent) as competitor:
        competitor.execute("SET LOCAL deadlock_timeout = '30s'")
        pending: Final = pool.submit(
            world.send, "reviewer", "PATCH", path, {"object_permission": {"agents": ["another"]}}
        )
        world.wait_until_blocked()
        competitor.execute(
            'SELECT 1 FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id=%s FOR UPDATE', (permission,)
        )
        response: Final = pending.result(timeout=20)
    world.execute('UPDATE "LiteLLM_AgentsTable" SET object_permission_id=NULL WHERE agent_id=%s', world.agent)
    world.execute('DELETE FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id=%s', permission)
    return response


def _call_agent(world: World, case: Case) -> Seen:
    site: Final[Site] = "off" if case.text("switch") == "off" else "on"
    base: Final = case.text("base")
    if base == "legacy":
        _make_legacy(world)
    if base == "yaml":
        _unlink(world)
    target: Final = CONFIGURED_AGENT if base == "yaml" else world.agent
    message: Final[dict[str, JsonValue]] = {
        "kind": "message",
        "role": "user",
        "messageId": uuid.uuid4().hex,
        "parts": [{"kind": "text", "text": "ping"}],
    }
    body: Final[dict[str, JsonValue]] = {
        "jsonrpc": "2.0",
        "id": uuid.uuid4().hex,
        "method": "message/send",
        "params": {"message": message},
    }
    before: Final = world.state()
    response: Final = eventually(
        lambda: world.send("owner", "POST", f"/a2a/{target}", body, site),
        lambda reply: reply.status_code != 404,
        seconds=30,
    )
    assert response.status_code == 200, response.text
    assert object_value(response.json()["result"])["parts"] == [{"kind": "text", "text": "pong"}]
    if case.operation == "spend":
        eventually(lambda: world.live()["spend"], lambda spend: spend == 0.25, seconds=70)
    return Seen(before, response)


def _fill_queue(world: World) -> None:
    for author, copies in (("owner", 104), ("peer", 9)):
        source: Final = string_value(world.propose(author, {"agent_card_params": {"description": author}})["id"])
        inserted = world.execute(
            'INSERT INTO "LiteLLM_AgentRevision" SELECT (jsonb_populate_record(r, jsonb_build_object('
            "'id', md5(r.id || n)))).* FROM \"LiteLLM_AgentRevision\" r, generate_series(1, %s) n WHERE r.id=%s",
            copies,
            source,
        )
        assert inserted == copies
    world.execute(
        "UPDATE \"LiteLLM_AgentRevision\" SET created_at=now() WHERE status='proposed' AND team_id=%s",
        world.team,
    )


def _fill_history(world: World) -> None:
    for resource, last in ((world.agent, 105), ("unrelated-" + world.agent, 13)):
        world.execute(
            'INSERT INTO "LiteLLM_AgentRevision" SELECT (jsonb_populate_record(r, jsonb_build_object('
            "'id', md5(r.id || %s || n), 'resource_id', %s::text, 'version', n, 'made_from', n - 1))).* "
            'FROM "LiteLLM_AgentRevision" r, generate_series(4, %s) n WHERE r.resource_id=%s AND r.version=3',
            resource,
            resource,
            last,
            world.agent,
        )
    world.execute('UPDATE "LiteLLM_AgentsTable" SET version=105 WHERE agent_id=%s', world.agent)


def _list(world: World, case: Case) -> Seen:
    history: Final = case.operation == "history"
    actor: Final = case.text("actor") or ("reviewer" if history else "owner")
    filters: Final[dict[str, str]] = {"status": "deployed", "resource_id": world.agent} if history else {}
    size, cursor = case.text("size"), case.text("cursor")
    if size is not None:
        (_fill_history if history else _fill_queue)(world)
    elif cursor is None:
        for author, state in (("owner", "withdraw"), ("owner", None), ("peer", None)):
            proposal = string_value(world.propose(author, {"agent_card_params": {"description": author}})["id"])
            if state:
                assert world.send(author, "POST", f"{ROOT}/{proposal}/{state}", {}).status_code == 200
    else:
        world.propose("owner", {"agent_card_params": {"description": "one"}})
        world.propose("owner", {"agent_card_params": {"description": "two"}})
    before: Final = world.state()
    if cursor is None:
        limit: Final = {} if size in (None, "default") else {"limit": size or ""}
        return Seen(before, world.send(actor, "GET", ROOT, params={**filters, **limit}))
    if cursor == "malformed":
        return Seen(before, world.send(actor, "GET", ROOT, params={**filters, "cursor": "malformed"}))
    first: Final = world.send(actor, "GET", ROOT, params={**filters, "limit": "1"})
    position: Final = string_value(JSON_OBJECT.validate_json(first.content)["next_cursor"])
    if cursor == "different_scope":
        return Seen(before, _as_someone_else(world, history, {**filters, "cursor": position}))
    changed: Final = {"resource_id": "another"} if history else {"status": "proposed"}
    return Seen(before, world.send(actor, "GET", ROOT, params={**filters, **changed, "cursor": position}))


def _as_someone_else(world: World, admin: bool, params: Mapping[str, str]) -> httpx.Response:
    if not admin:
        return world.send("peer", "GET", ROOT, params=params)
    gateway: Final = world.fleet.at("on")
    identity: Final = string_value(
        gateway.post(
            "/user/new", {"user_id": f"second-{uuid.uuid4().hex}", "user_role": "proxy_admin", "auto_create_key": False}
        )["user_id"]
    )
    key: Final = string_value(gateway.post("/key/generate", {"user_id": identity})["key"])
    world.people["second_admin"] = Person(identity, key)
    return world.send("second_admin", "GET", ROOT, params=params)


def _gated(world: World, case: Case) -> Seen:
    mode, operation = case.text("gate") or "", case.operation
    site: Final[Site] = "unreadable" if mode == "unreadable" else "off"
    proposal: Final = _state_of_proposal(world, "proposed")
    reviewer: Final = operation in ("deploy", "reject", "rollback", "history")
    actor: Final = "reviewer" if reviewer else "owner"
    edit: Final[dict[str, JsonValue]] = {
        "resource_type": "agent",
        "team_id": world.team,
        "resource_id": world.agent,
        "made_from": 3,
        "change": {"agent_card_params": {"description": "unseen"}},
    }
    create: Final[dict[str, JsonValue]] = {
        "resource_type": "agent",
        "team_id": world.team,
        "change": {"agent_name": "unseen-" + world.name},
    }
    posts: Final[Mapping[str, tuple[str, dict[str, JsonValue]]]] = {
        "propose_edit": (ROOT, edit),
        "propose_create": (ROOT, create),
        "withdraw": (f"{ROOT}/{proposal}/withdraw", {}),
        "deploy": (f"{ROOT}/{proposal}/decide", {"deploy": True}),
        "reject": (f"{ROOT}/{proposal}/decide", {"deploy": False, "note": "no"}),
        "rollback": (f"/v1/agents/{world.agent}/rollback", {"version": 2, "expected_version": 3}),
    }
    before: Final = world.state()
    bad: Final = mode == "off_bad_input"
    if operation in posts:
        path, body = posts[operation]
        response = world.raw(actor, path, b"{" if bad else json.dumps(body).encode(), "application/json", site)
        unknown = world.raw(actor, "/v1/unheard_of", b"{}", "application/json", site)
    else:
        path = f"{ROOT}/{proposal}" if operation == "get" else ROOT
        filters: Final = {"status": "deployed", "resource_id": world.agent} if operation == "history" else {}
        response = world.send(actor, "GET", path, site=site, params={**filters, **({"limit": "bad"} if bad else {})})
        unknown = world.send(actor, "GET", "/v1/unheard_of", site=site)
    assert (response.status_code, response.json()) == (unknown.status_code, unknown.json())
    return Seen(before, response)


OPERATIONS: Final[Mapping[str, Callable[[World, Case], Seen]]] = {
    "propose_create": _propose,
    "propose_edit": _propose,
    "get": _read_one,
    "withdraw": _withdraw,
    "deploy": _decide,
    "reject": _decide,
    "deploy_create": _deploy_create,
    "rollback": _rollback,
    "admin_create": _admin,
    "admin_put": _admin,
    "admin_patch": _admin,
    "admin_delete": _admin,
    "spend": _call_agent,
    "invoke": _call_agent,
    "list": _list,
    "history": _list,
}


def _effect(world: World, case: Case, seen: Seen) -> str:
    after: Final = world.state()
    agents, revisions, teams, permissions, groups = (
        delta(seen.before, after, table) for table in ("agents", "revisions", "teams", "permissions", "groups")
    )
    access: Final = (teams.shape, permissions.shape, groups.shape)
    untouched: Final = ((0, 0, 0),) * 3
    body: Final = _fields(seen.response)
    match agents.shape, revisions.shape:
        case (0, 0, 0), (0, 0, 0) if access == untouched:
            return _reading(world, case, seen) if seen.response.is_success else "none"
        case (0, 0, 0), (1, 0, 0) if access == untouched:
            return _proposed(world, case, revisions.added[0], body)
        case (0, 0, 0), (0, 0, 1) if access == untouched:
            return _closed(world, seen, *revisions.changed[0])
        case (0, 0, 1), ((0, 0, 1) | (1, 0, 1)) if access == untouched:
            return _deployed(world, seen, agents.changed[0], revisions.changed[0], revisions.added, body)
        case (1, 0, 0), (0, 0, 1) if groups.shape == (0, 0, 0):
            _assert_promoted(world, seen, *revisions.changed[0], 1)
            _assert_matches_live(world, revisions.changed[0][1], agents.added[0])
            return "create_" + _grant(world, string_value(agents.added[0]["agent_id"]), seen.before, after)
        case (1, 0, 0), (1, 0, 0) if access == untouched:
            (created,), (recorded,) = agents.added, revisions.added
            assert (created["version"], recorded["version"], recorded["kind"]) == (1, 1, "admin_create")
            assert (body["version"], body["agent_id"]) == (1, created["agent_id"])
            _assert_matches_live(world, recorded, created)
            return "admin_create_absent"
        case (0, 0, 1), (count, 0, 0) if access == untouched and count in (1, 2):
            return _saved(world, case, seen, agents.changed[0], revisions.added, body)
        case (0, 1, 0), (count, 0, 0) if access == untouched and count in (1, 2):
            return _removed(world, agents.removed[0], revisions.added, body)
        case shape:
            raise AssertionError(f"Unexpected stored change {shape} {access}: {seen.response.text}")


def _fields(response: httpx.Response) -> Mapping[str, JsonValue]:
    value: Final = response.json() if response.content else {}
    return value if isinstance(value, dict) else {}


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


def _closed(world: World, seen: Seen, old: Row, new: Row) -> str:
    withdrawn: Final = new["status"] == "withdrawn"
    assert differing(old, new) == {"status", "decided_by", "decided_at"} | (set() if withdrawn else {"note"})
    assert new["decided_by"] == world.people["owner" if withdrawn else "reviewer"].user_id
    assert new["note"] == seen.note
    return string_value(new["status"])


def _assert_promoted(world: World, seen: Seen, old: Row, new: Row, version: int) -> None:
    assert old["status"] == "proposed" and new["status"] == "deployed"
    assert differing(old, new) <= {"status", "version", "decided_by", "decided_at", "note"}
    assert (new["version"], new["decided_by"], new["note"]) == (
        version,
        world.people["reviewer"].user_id,
        seen.note,
    )


def _deployed(
    world: World, seen: Seen, agent: tuple[Row, Row], promoted: tuple[Row, Row], added: tuple[Row, ...], body: Row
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
    _assert_baseline(world, old, added)
    return f"deploy{version}"


def _assert_baseline(world: World, old: Row, added: tuple[Row, ...]) -> None:
    baselines: Final = tuple(row for row in added if row["kind"] == "baseline")
    assert len(baselines) == int(old["version"] == 0)
    for baseline in baselines:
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


def _saved(world: World, case: Case, seen: Seen, agent: tuple[Row, Row], added: tuple[Row, ...], body: Row) -> str:
    old, new = agent
    ordered: Final = sorted(added, key=lambda row: str(row["version"]))
    last: Final = ordered[-1]
    _assert_matches_live(world, last, new)
    if seen.competitors:
        assert [row["version"] for row in ordered] == [4, 5]
        kept: Final = differing(old, new) & {"rpm_limit", "tpm_limit"}
        if seen.response.is_success:
            assert (new["rpm_limit"], new["tpm_limit"]) == (600, 77)
            return "both_patches"
        assert kept == seen.competitors and new["rpm_limit"] == 601
        return "competitors_only"
    previous: Final = old["version"]
    assert isinstance(previous, int)
    assert last["version"] == new["version"] == body["version"] == previous + 1
    actor: Final = world.people[case.text("actor") or "reviewer"].user_id
    assert new["updated_by"] == last["created_by"] == actor
    if last["kind"] == "rollback":
        source: Final = case.fixture.get("variation")
        restored: Final = {"old_config": (1, "first"), "baseline_zero": (0, "third")}.get(str(source), (2, "second"))
        assert len(added) == 1 and last["restored_from"] == body["restored_from"] == restored[0]
        assert object_value(new["agent_card_params"])["description"] == restored[1]
        assert differing(old, new) <= {"version", "agent_card_params", "litellm_params", "updated_at", "updated_by"}
        secret: Final = world.marker + ("-rotated" if source == "credential_changed" else "")
        config: Final = world.config(last)
        assert object_value(config["litellm_params"])["api_key"] == secret
        assert config["static_headers"] == {"X-Protected": secret}
        return f"restore{new['version']}"
    assert last["kind"] == "admin_edit" and new["tpm_limit"] == 77
    if case.operation == "admin_put":
        assert object_value(new["agent_card_params"])["description"] == "saved"
    _assert_baseline(world, old, added)
    return f"{case.operation}_{'legacy' if old['version'] == 0 else 'current'}"


def _removed(world: World, agent: Row, added: tuple[Row, ...], body: Row) -> str:
    (tombstone,) = (row for row in added if row["kind"] == "delete")
    version: Final = agent["version"]
    assert isinstance(version, int)
    assert (tombstone["version"], tombstone["config"]) == (version + 1, None)
    assert body == {"message": f"Agent {world.agent} deleted successfully"}
    _assert_baseline(world, agent, added)
    return f"admin_delete_{'legacy' if version == 0 else 'current'}"


def _reading(world: World, case: Case, seen: Seen) -> str:
    if case.operation in ("spend", "invoke"):
        return f"{case.operation}_{case.text('base')}"
    body: Final = JSON_OBJECT.validate_json(seen.response.content)
    if case.operation == "get":
        return f"read_{body['status']}"
    actor: Final = case.text("actor") or ("reviewer" if case.operation == "history" else "owner")
    shown: Final = tuple(_walk(world, actor, case.operation == "history", body))
    if case.operation == "history":
        everything: Final = world.db.execute(
            'SELECT id FROM "LiteLLM_AgentRevision" WHERE resource_id=%s AND status=%s ORDER BY version DESC',
            (world.agent, "deployed"),
        ).fetchall()
        assert shown == tuple(row[0] for row in everything)
    else:
        proposals: Final = world.db.execute(
            "SELECT id, created_by FROM \"LiteLLM_AgentRevision\" WHERE kind LIKE 'proposal%%' "
            "ORDER BY created_at DESC, id DESC"
        ).fetchall()
        own: Final = tuple(row[0] for row in proposals if row[1] == world.people[actor].user_id)
        assert shown in (own, tuple(row[0] for row in proposals))
        if case.text("size") is None:
            return "read_own" if shown == own else "read_all"
    if case.text("size") is None:
        return "read_history"
    assert body["next_cursor"] is not None
    return f"page_{len(list_value(body['items']))}"


def _walk(world: World, actor: str, history: bool, first: Mapping[str, JsonValue]) -> Iterator[str]:
    page: Mapping[str, JsonValue] = first  # rebind-ok: each cursor advances to the next page
    filters: Final[dict[str, str]] = {"status": "deployed", "resource_id": world.agent} if history else {}
    while True:
        items = _ITEMS.validate_python(page["items"])
        assert all(not {"config", "note", "diff"} & item.keys() for item in items)
        yield from (string_value(item["id"]) for item in items)
        if page["next_cursor"] is None:
            return
        limit = str(max(len(items), 1))
        response = world.send(
            actor, "GET", ROOT, params={**filters, "limit": limit, "cursor": string_value(page["next_cursor"])}
        )
        page = JSON_OBJECT.validate_json(response.content)


def _is_change_route(reply: httpx.Response) -> bool:
    path: Final = reply.request.url.path
    return path.startswith(ROOT) or path.endswith("/rollback")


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
