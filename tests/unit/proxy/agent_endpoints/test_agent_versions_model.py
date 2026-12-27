"""Every interleaving of an admin's saves, a member's proposal, its approval and withdrawal, a crash and an older
server, on a small model of the save protocol, and a check that ``save_version`` takes the model's steps in the
model's order.

One agent and at most one proposal to it. ``row`` is its (version, config) or None, ``history`` maps a version to
its (config, kind). A transaction buffers what it writes until it commits, a read sees what is committed plus that
buffer at the moment of its statement, and an older server writes the row and commits at once without taking the turn
or moving the version.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, replace
from itertools import product
from types import SimpleNamespace
from typing import Final, cast

import pytest

from litellm.proxy.agent_endpoints import agent_registry
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, seal, unseal
from litellm.proxy.agent_endpoints.agent_versions import save_version
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentResponse
from tests.unit.proxy.agent_endpoints.change_request_switch import switch_change_requests

pytestmark = pytest.mark.usefixtures("row_stores")

Config = frozenset  # of (field, value) pairs, so that two saves of different fields can both be seen
Version = tuple[int, Config]
History = frozenset  # of (version, config or None for a deletion, kind)


def _with(config: Config, field: str, value: str) -> Config:
    return frozenset({*(pair for pair in config if pair[0] != field), (field, value)})


@dataclass(frozen=True)
class Actor:
    name: str  # "patch", "put", "delete", "old", "propose", "approve" or "withdraw"
    field: str
    step: int = 0
    done: bool = False
    crashed: bool = False
    # the transaction's private writes and what it read
    row_write: tuple[Version | None] | None = None
    records: History = frozenset()
    before: Version | None = None
    version: int = 0
    main_read: Version | None = None
    holds_turn: bool = False
    holds_row: bool = False
    holds_proposal: bool = False
    marked: str | None = None  # the status a buffered write gives the proposal
    made_from: int = 0  # the version a proposal, or the one being made, was written against


@dataclass(frozen=True)
class World:
    row: Version | None
    history: History
    actors: tuple[Actor, ...]
    crashes_left: int = 1
    older_writes: frozenset[tuple[str, str]] = frozenset()
    unpromised: frozenset[tuple[str, str]] = frozenset()  # older writes that may never reach history
    proposal: str | None = "proposed"  # its status, or None while nothing has been proposed
    made_from: int = 0


SAVE_STEPS: Final = (
    "turn",
    "read",
    "history",
    "catch_up",
    "main_read",
    "main_write",
    "set_version",
    "read_back",
    "record",
    "commit",
)
OLD_STEPS: Final = ("old_read", "old_write")
# Reading the agent for a proposal or a decision commits whatever it is then answered.
_HOLD: Final = ("turn", "read", "history", "catch_up")
PROPOSE_STEPS: Final = (*_HOLD, "commit_read", *_HOLD, "insert", "commit")
APPROVE_STEPS: Final = (
    "find",
    *_HOLD,
    "commit_read",
    "lock_proposal",
    *_HOLD,
    "write",
    "set_version",
    "read_back",
    "mark",
    "commit",
)
WITHDRAW_STEPS: Final = ("lock_proposal", "mark", "commit")
STEPS: Final = {
    "patch": SAVE_STEPS,
    "put": SAVE_STEPS,
    "delete": SAVE_STEPS,
    "old": OLD_STEPS,
    "propose": PROPOSE_STEPS,
    "approve": APPROVE_STEPS,
    "withdraw": WITHDRAW_STEPS,
}
APPROVED: Final = frozenset({("name", "reviewed")})
BASE: Final = frozenset({("name", "a")})
_BETWEEN_READ_AND_WRITE: Final = SAVE_STEPS[SAVE_STEPS.index("history") : SAVE_STEPS.index("main_write") + 1]


def _visible_row(world: World, actor: Actor) -> Version | None:
    return world.row if actor.row_write is None else actor.row_write[0]


def _recorded(history: History, version: int) -> Config | None:
    return next((config for at, config, _ in history if at == version), None)


def _blocked(world: World, index: int, step: str) -> bool:
    others = [a for i, a in enumerate(world.actors) if i != index]
    if step == "turn":
        return any(a.holds_turn for a in others)
    if step in ("main_write", "old_write") or (step == "read" and _locks_row(world.actors[index])):
        return any(a.holds_row for a in others)
    if step == "lock_proposal":
        return any(a.holds_proposal for a in others)
    return False


def _locks_row(actor: Actor) -> bool:
    return actor.name in ("propose", "approve")


def _release(actor: Actor) -> Actor:
    return replace(
        actor,
        done=True,
        holds_turn=False,
        holds_row=False,
        holds_proposal=False,
        row_write=None,
        records=frozenset(),
        marked=None,
    )


def _next_transaction(actor: Actor) -> Actor:
    return replace(_release(actor), done=False, before=None, main_read=None, version=0)


def _advance(world: World, index: int) -> tuple[World, str | None]:
    """The world after one actor's next step, and the statement that step sends, if it sends one."""
    actor = world.actors[index]
    step = STEPS[actor.name][actor.step]
    row = _visible_row(world, actor)
    said: str | None = step
    after = replace(actor, step=actor.step + 1)
    changes: dict[str, object] = {}
    if step == "old_read":
        after = replace(after, main_read=world.row)
    elif step == "old_write":
        if world.row is not None:
            version, config = world.row
            mine = (actor.field, f"old{index}")
            changes["row"] = (version, _with(config, *mine))
            changes["older_writes"] = world.older_writes | {mine}
            replaced = world.older_writes & config
            if any(
                a.name != "old" and not a.done and SAVE_STEPS[a.step] in _BETWEEN_READ_AND_WRITE for a in world.actors
            ):
                replaced = replaced | {mine}
            changes["unpromised"] = world.unpromised | {pair for pair in replaced if pair[0] == actor.field}
        after = _release(after)
    elif step == "turn":
        after = replace(after, holds_turn=True)
    elif step == "read":
        after = replace(after, before=row, version=row[0] if row else 0, holds_row=_locks_row(actor) and bool(row))
    elif step == "history":
        said = "history" if actor.before else None
    elif step == "catch_up":
        said = None
        if actor.before is not None:
            version, config = actor.before
            stored = _recorded(world.history | actor.records, version)
            if stored != config:
                missing = all(at != version for at, _, _ in world.history)
                target, kind = (version, "baseline") if missing and version <= 1 else (version + 1, "admin_edit")
                after = replace(after, records=actor.records | {(target, config, kind)}, version=target)
                if _locks_row(actor):
                    after = replace(after, row_write=((target, config),))
                said = "catch_up"
    elif step == "find":
        if world.proposal != "proposed":
            after = _release(after)
    elif step == "lock_proposal":
        after = replace(after, holds_proposal=True) if world.proposal == "proposed" else _release(after)
    elif step == "commit_read":
        # Commits the catch-up whatever is answered next, then refuses an agent that has moved on.
        changes["history"] = world.history | actor.records
        if actor.row_write is not None:
            changes["row"] = actor.row_write[0]
        made_from = actor.made_from if actor.name == "approve" else world.made_from
        now = actor.row_write[0] if actor.row_write is not None else world.row
        stale = now is None or now[0] != made_from
        after = _release(after) if stale else _next_transaction(after)
    elif step == "write":
        if row is None or actor.version != actor.made_from:
            after = _release(after)
        else:
            after = replace(after, row_write=((row[0], APPROVED),))
    elif step == "insert":
        if row is None or actor.version != world.made_from:
            after = _release(after)
    elif step == "mark":
        if actor.name == "withdraw":
            after = replace(after, marked="withdrawn")
        else:
            entry = (actor.version + 1, row[1], "proposal")
            after = replace(after, marked="deployed", records=actor.records | {entry})
    elif step == "main_read":
        if row is None:
            return replace(world, actors=_set(world.actors, index, _release(after))), "main_read"
        after = replace(after, main_read=row)
    elif step == "main_write":
        if row is None:  # deleted by another save before this one took the turn
            return replace(world, actors=_set(world.actors, index, _release(after))), "main_write"
        if actor.name == "delete":
            after = replace(after, row_write=(None,), holds_row=True)
        else:
            version, config = row  # a PATCH writes only its own field over the row as it is now
            kept = config if actor.name == "patch" else BASE  # a PUT replaces the configuration, a PATCH one field
            after = replace(
                after, row_write=((version, _with(kept, actor.field, actor.name + str(index))),), holds_row=True
            )
    elif step == "set_version":
        if row is not None:
            after = replace(after, row_write=((actor.version + 1, row[1]),))
    elif step == "record":
        kind = "delete" if row is None else "admin_create" if actor.before is None else "admin_edit"
        after = replace(after, records=actor.records | {(actor.version + 1, row[1] if row else None, kind)})
    elif step == "commit":
        if actor.row_write is not None:
            changes["row"] = actor.row_write[0]
        if actor.name == "propose":
            changes["proposal"] = "proposed"
        if actor.marked is not None:
            changes["proposal"] = actor.marked
        changes["history"] = world.history | actor.records
        after = _release(after)
    return replace(world, actors=_set(world.actors, index, after), **changes), said


def _set(actors: tuple[Actor, ...], index: int, actor: Actor) -> tuple[Actor, ...]:
    return (*actors[:index], actor, *actors[index + 1 :])


def _check_commit(before: World, after: World, actor: Actor) -> None:
    committed = after.history - before.history
    if actor.marked is not None:
        assert before.proposal == "proposed", "I3: a proposal left proposed twice"
    if actor.name == "approve":
        assert before.row is not None and after.row is not None
        assert after.row[1] == APPROVED, "I4: what is live is not what was reviewed"
        assert _recorded(before.history | actor.records, actor.made_from) == before.row[1], "I4: replaced unreviewed"
    if not committed:
        assert after.row == before.row, "I1: the agent changed without a version"
        return
    versions = [at for at, _, _ in after.history]
    assert len(versions) == len(set(versions)), "I2: a version was recorded twice"
    newest = max(versions)
    mine = max(committed, key=lambda entry: entry[0])
    assert mine[0] == newest, "I2: the save is not the newest version"
    if len(versions) > 1:
        added = sorted(at for at, _, _ in committed)
        assert added[0] == max((at for at, _, _ in before.history), default=added[0] - 1) + 1, "I2: a gap"
    if after.row is None:
        assert mine[1] is None and mine[2] == "delete", "I1: a deletion is recorded as one"
    else:
        assert after.row == (mine[0], mine[1]), "I1: history does not hold what the save left live"
    if actor.before is not None:
        assert any(config == actor.before[1] for _, config, _ in after.history), "I6: what the save read is lost"


def _explore(world: World, seen: set[World], lost: set[tuple[str, str]]) -> None:
    if world in seen:
        return
    seen.add(world)
    pending = [i for i, a in enumerate(world.actors) if not a.done]
    if not pending:
        lost |= _lost(world)
        return
    moved = False
    for index in pending:
        actor = world.actors[index]
        if world.crashes_left:
            crashed = replace(_release(actor), crashed=True)
            _explore(replace(world, actors=_set(world.actors, index, crashed), crashes_left=0), seen, lost)
        step = STEPS[actor.name][actor.step]
        if _blocked(world, index, step):
            continue
        moved = True
        after, _ = _advance(world, index)
        if step in ("commit", "commit_read"):
            if step == "commit":
                _check_commit(world, after, actor)
        elif actor.name != "old":
            assert (after.row, after.history) == (world.row, world.history), "I5: visible before its commit"
        _explore(after, seen, lost)
    assert moved, "deadlock"


def _lost(world: World) -> set[tuple[str, str]]:
    """The older server's writes that are neither live nor in history once everyone has finished."""
    kept = [config for _, config, _ in world.history if config is not None]
    kept += [world.row[1]] if world.row else []
    lost = {write for write in world.older_writes if all(write not in config for config in kept)}
    deleted = world.row is None
    assert deleted or lost <= world.unpromised, "I6: an older write that a save could read is lost"
    saves = [a for a in world.actors if a.name in ("patch", "put")]
    if len(saves) == len(world.actors) == 2 and not any(a.crashed for a in saves):
        assert world.row is not None
        assert {value for _, value in world.row[1]} >= {"patch0", "patch1"}, "one of two saves was lost"
    return lost


STARTS: Final = {
    "no_history": ((0, BASE), frozenset()),
    "recorded": ((3, BASE), frozenset({(3, BASE, "admin_edit")})),
    "drifted": ((3, BASE), frozenset({(3, frozenset({("name", "stale")}), "admin_edit")})),
}
SCENARIOS: Final = {
    "patch_patch": (Actor("patch", "x"), Actor("patch", "y")),
    "patch_delete": (Actor("patch", "x"), Actor("delete", "")),
    "patch_old": (Actor("patch", "x"), Actor("old", "o")),
    "patch_old_old": (Actor("patch", "x"), Actor("old", "o"), Actor("old", "o")),
    "put_old": (Actor("put", "x"), Actor("old", "o")),
    "delete_old": (Actor("delete", ""), Actor("old", "o")),
    "approve_patch": (Actor("approve", ""), Actor("patch", "y")),
    "approve_old": (Actor("approve", ""), Actor("old", "o")),
    "approve_withdraw": (Actor("approve", ""), Actor("withdraw", "")),
    "approve_approve": (Actor("approve", ""), Actor("approve", "")),
    "propose_patch": (Actor("propose", ""), Actor("patch", "y")),
}
# Not promised, as on main: of two older writes the first, and an older write that a save's own write replaces.
CAN_LOSE: Final = frozenset(("patch_old_old", "put_old", "delete_old"))


@pytest.mark.parametrize(("start", "scenario"), tuple(product(STARTS, SCENARIOS)))
def test_every_interleaving_keeps_the_invariants(start: str, scenario: str) -> None:
    row, history = STARTS[start]
    seen: set[World] = set()
    lost: set[tuple[str, str]] = set()
    actors: Final = tuple(replace(actor, made_from=row[0]) for actor in SCENARIOS[scenario])
    proposed: Final = None if any(actor.name == "propose" for actor in actors) else "proposed"
    _explore(World(row, history, actors, proposal=proposed, made_from=row[0]), seen, lost)
    assert len(seen) > 20
    assert bool(lost) == (scenario in CAN_LOSE)


_STATEMENTS: Final = (
    ("SET LOCAL", None),
    ("pg_advisory_xact_lock", "turn"),
    ('AS updated_at FROM "LiteLLM_AgentsTable"', "read"),
    ('SELECT config FROM "LiteLLM_AgentRevision"', "history"),
    ('INSERT INTO "LiteLLM_AgentRevision"', "record"),
    ("SET version", "set_version"),
)


class _RecordingTransaction:
    """A transaction that answers from one agent's row and history, and names each statement it is sent."""

    def __init__(self, row: Version | None, history: History, name: str) -> None:
        self.row, self.history, self.name, self.said = row, history, name, []

    def _say(self, query: str) -> str | None:
        step = next(step for text, step in _STATEMENTS if text in query)
        if step is not None:
            self.said.append(step)
        return step

    async def execute_raw(self, query: str, *args: object) -> int:
        step = self._say(query)
        if step == "set_version" and self.row is not None:
            self.row = (cast(int, args[1]), self.row[1])
        if step == "record":
            _, _, kind, _, version, _, _, _, config, _ = args
            self.history |= {(version, config, kind)}
        return 1

    async def query_raw(self, query: str, *args: object) -> list[Mapping[str, object]]:
        step = self._say(query)
        if step == "history":
            found = [config for at, config, _ in self.history if at == args[1]]
            return [{"config": seal(_snapshot(self.name, config))} for config in found]
        if step != "read" or self.row is None:
            return []
        return [
            {
                **_snapshot(self.name, self.row[1]).columns(),
                "agent_card_params": None,
                "agent_id": "id",
                "version": self.row[0],
                "created_by": "admin",
                "updated_by": "admin",
                "updated_at": "2026-01-01 00:00:00+00",
                "identity_managed": False,
            }
        ]


def _snapshot(name: str, config: Config) -> AgentSnapshot:
    return AgentSnapshot(agent_name=name, litellm_params=dict(config))


@pytest.mark.asyncio
@pytest.mark.parametrize("save", ["patch", "delete"])
@pytest.mark.parametrize("start", tuple(STARTS))
async def test_save_version_takes_the_models_steps(start: str, save: str, monkeypatch: pytest.MonkeyPatch) -> None:
    switch_change_requests(monkeypatch, True)
    monkeypatch.setenv("LITELLM_SALT_KEY", "test-only")
    row, history = STARTS[start]
    tx: Final = _RecordingTransaction(row, history, "a")

    @contextlib.asynccontextmanager
    async def opened(**_: object) -> AsyncIterator[_RecordingTransaction]:
        yield tx
        tx.said.append("commit")

    async def publish(object_type: str) -> None:
        tx.said.append(f"tell {object_type}")

    monkeypatch.setattr(agent_registry, "publish_config_change_for_object_type", publish)

    async def write(client: PrismaClient) -> AgentResponse | Mapping[str, object]:
        tx.said.append("main_read")
        assert tx.row is not None
        tx.said.append("main_write")
        if save == "delete":
            tx.row = None
            return {"agent_id": "id"}
        tx.row = (tx.row[0], _with(tx.row[1], "x", "patch0"))
        return AgentResponse(agent_id="id", agent_name="a", agent_card_params={})

    client: Final = cast(PrismaClient, SimpleNamespace(writer_db=SimpleNamespace(tx=opened)))
    await save_version(client, "id", "admin", write)

    steps: Final = list(_alone(World(row, history, (Actor(save, "x"),), crashes_left=0)))
    assert tx.said == [*steps, "tell litellm_agentstable"]  # other servers hear of it only after the commit
    assert tx.row is None if save == "delete" else tx.row is not None
    newest = max(tx.history, key=lambda entry: entry[0])
    assert (newest[0], newest[2]) == ((tx.row[0], "admin_edit") if tx.row else (newest[0], "delete"))
    if tx.row is not None:
        assert unseal(cast(str, newest[1])) == _snapshot("a", tx.row[1])


def _alone(world: World) -> Iterator[str]:
    """What the model's save says when nothing runs beside it."""
    while not world.actors[0].done:
        world, said = _advance(world, 0)
        if said is not None:
            yield {"catch_up": "record", "read_back": "read"}.get(said, said)
