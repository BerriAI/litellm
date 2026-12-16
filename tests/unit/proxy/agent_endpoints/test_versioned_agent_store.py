"""Unit tests for versioned_agent_store (W vectors, G02 rollback, G04 encryption)."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Final

import pytest
from fastapi import HTTPException
from pydantic import BaseModel

import litellm.proxy.agent_endpoints.agent_revision as rev
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, AgentWriteEffects
from litellm.proxy.agent_endpoints.versioned_agent_store import (
    STORE_LOCK_TIMEOUT_MS,
    STORE_STATEMENT_TIMEOUT_MS,
    AdminCreate,
    AdminDelete,
    AdminPatch,
    AdminPut,
    Committed,
    PostCommitEffects,
    commit,
    project_agent_snapshot,
    run_post_commit,
)
from litellm.proxy.utils import PrismaClient
from litellm.types.agents import AgentCard, AgentConfig, AgentResponse, PatchAgentRequest

TEST_SIGNING_KEY: Final = "unit-test-only-signing-key-not-a-secret"


def _agent_card(name: str = "alpha") -> AgentCard:
    return AgentCard(
        protocolVersion="1.0",
        name=name,
        description=f"desc-{name}",
        url="http://localhost:9000",
        version="1.0.0",
        capabilities={"streaming": False},
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        skills=[],
    )


def _agent_config(name: str = "alpha", **extra: Any) -> AgentConfig:
    cfg: AgentConfig = {
        "agent_name": name,
        "agent_card_params": _agent_card(name),
        "litellm_params": {"model": "openai/gpt-4o-mini"},
        "static_headers": {"x-custom": "fake-header-val"},
        "extra_headers": ["x-trace"],
    }
    if "tpm_limit" in extra:
        cfg["tpm_limit"] = extra["tpm_limit"]
    if "rpm_limit" in extra:
        cfg["rpm_limit"] = extra["rpm_limit"]
    return cfg


class _FakeRow(BaseModel):
    agent_id: str
    agent_name: str
    version: int = 0
    agent_card_params: dict[str, Any]
    litellm_params: dict[str, Any] | None = None
    static_headers: dict[str, str] | None = None
    extra_headers: list[str] | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None
    enabled: bool | None = True
    execution_mode: str | None = "autonomous"
    kill_switch: dict[str, Any] | None = None
    object_permission_id: str | None = None
    object_permission: dict[str, Any] | None = None
    identity: dict[str, Any] | None = None
    created_by: str | None = "seed"
    updated_by: str | None = "seed"


@dataclass
class _FakeState:
    agents: dict[str, dict[str, Any]] = field(default_factory=dict)
    revisions: list[dict[str, Any]] = field(default_factory=list)
    retired: set[str] = field(default_factory=set)
    tokens: dict[str, list[str]] = field(default_factory=dict)


class _FakeAgentTable:
    def __init__(self, state: _FakeState) -> None:
        self._state = state

    async def find_unique(self, where: Mapping[str, Any], include: Mapping[str, Any] | None = None) -> _FakeRow | None:
        row = self._state.agents.get(str(where["agent_id"]))
        return _FakeRow.model_validate(copy.deepcopy(row)) if row is not None else None


class _FakeTx:
    def __init__(
        self,
        state: _FakeState,
        committed: _FakeState,
        sql_log: list[str],
        *,
        fail_on_sql: tuple[str, Exception] | None = None,
    ) -> None:
        self.state = state
        self.committed = committed
        self.sql_log = sql_log
        self.fail_on_sql = fail_on_sql
        self.litellm_agentstable = _FakeAgentTable(state)

    def _maybe_fail(self, sql: str) -> None:
        if self.fail_on_sql is not None and self.fail_on_sql[0] in sql:
            raise self.fail_on_sql[1]

    async def execute_raw(self, sql: str, *args: Any) -> int:
        self.sql_log.append(sql)
        self._maybe_fail(sql)
        return 0

    async def query_raw(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        if "LiteLLM_VerificationToken" in sql:
            self.sql_log.append(sql)
            self._maybe_fail(sql)
            aid = str(args[0])
            return [{"token": t} for t in sorted(self.state.tokens.get(aid, []))]
        row = await self.query_first(sql, *args)
        return [row] if row is not None else []

    async def query_first(self, sql: str, *args: Any) -> dict[str, Any] | None:
        self.sql_log.append(sql)
        self._maybe_fail(sql)
        if "LiteLLM_RetiredAgent" in sql:
            aid = str(args[0])
            used = aid in self.state.retired or any(
                r["resource_id"] == aid and r["version"] is not None for r in self.state.revisions
            )
            return {"?column?": 1} if used else None
        if sql.startswith('UPDATE "LiteLLM_AgentsTable"'):
            aid, expected = str(args[0]), int(args[1])
            row = self.state.agents.get(aid)
            if row is None or row["version"] != expected:
                return None
            row["version"] = expected + 1
            return {"version": row["version"]}
        if sql.startswith('SELECT version FROM "LiteLLM_AgentsTable"'):
            aid = str(args[0])
            if "FOR UPDATE" in sql and aid in self.committed.agents:
                self.state.agents[aid] = copy.deepcopy(self.committed.agents[aid])
            row = self.state.agents.get(aid)
            return {"version": row["version"]} if row is not None else None
        if 'FROM "LiteLLM_AgentRevision"' in sql and "version=0" in sql:
            aid = str(args[0])
            for r in self.state.revisions:
                if r["resource_id"] == aid and r["version"] == 0:
                    return {"config": r["config"]}
            return None
        if sql.startswith('INSERT INTO "LiteLLM_AgentRevision"'):
            rid, aid, kind, made_from, version, actor, cfg = args
            for r in self.state.revisions:
                if r["resource_id"] == aid and r["version"] == version:
                    raise RuntimeError("duplicate key value violates unique constraint")
            self.state.revisions.append(
                {
                    "id": rid,
                    "resource_type": "agent",
                    "resource_id": aid,
                    "kind": kind,
                    "made_from": made_from,
                    "version": version,
                    "status": "deployed",
                    "created_by": actor,
                    "decided_by": actor,
                    "config": cfg,
                }
            )
            return {"id": rid}
        raise AssertionError(f"Unexpected SQL: {sql}")


class _FakeDB:
    def __init__(self, state: _FakeState) -> None:
        self.state = state
        self.sql_log: list[str] = []
        self.fail_on_sql: tuple[str, Exception] | None = None
        self.commits = 0
        self.rollbacks = 0

    @asynccontextmanager
    async def tx(self, timeout: Any = None):
        working = copy.deepcopy(self.state)
        tx = _FakeTx(working, self.state, self.sql_log, fail_on_sql=self.fail_on_sql)
        try:
            yield tx
        except BaseException:
            self.rollbacks += 1
            raise
        else:
            self.state.agents = working.agents
            self.state.revisions = working.revisions
            self.state.retired = working.retired
            self.state.tokens = working.tokens
            self.commits += 1


class _FakePrisma(PrismaClient):
    def __init__(self, state: _FakeState | None = None) -> None:
        self.state = state or _FakeState()
        self.db: Any = _FakeDB(self.state)


class _FakeEffects(AgentWriteEffects):
    _log: list[str]
    _fail: Exception | None

    @classmethod
    def make(cls, log: list[str], *, fail: Exception | None = None) -> _FakeEffects:
        inst = super().__new__(cls, (), False)
        inst._log = log
        inst._fail = fail
        return inst

    async def run_after_commit(self, *, team_cache_keys: Any = ()) -> None:
        self._log.append("write_effects")
        if self._fail is not None:
            raise self._fail


class _FakeRegistry(AgentRegistry):
    def __init__(
        self,
        *,
        effect_log: list[str],
        effect_fail: Exception | None = None,
        writer_fail: Exception | None = None,
    ) -> None:
        super().__init__()
        self.effect_log = effect_log
        self.effect_fail = effect_fail
        self.writer_fail = writer_fail

    def _effects(self) -> AgentWriteEffects:
        return _FakeEffects.make(self.effect_log, fail=self.effect_fail)

    async def add_agent_in_transaction(
        self,
        agent: AgentConfig,
        tx: Any,
        created_by: str,
        agent_id: str | None = None,
    ) -> tuple[AgentResponse, AgentWriteEffects]:
        if self.writer_fail is not None:
            raise self.writer_fail
        aid = agent_id or "auto-agent-id"
        if any(r["agent_name"] == agent["agent_name"] for r in tx.state.agents.values()):
            raise HTTPException(status_code=409, detail="Agent name already exists")
        card = agent["agent_card_params"]
        card_dict = card.model_dump() if isinstance(card, BaseModel) else dict(card)
        row = {
            "agent_id": aid,
            "agent_name": agent["agent_name"],
            "version": 0,
            "agent_card_params": card_dict,
            "litellm_params": dict(agent.get("litellm_params") or {}),
            "static_headers": dict(agent["static_headers"]) if agent.get("static_headers") is not None else None,
            "extra_headers": list(agent["extra_headers"]) if agent.get("extra_headers") is not None else None,
            "tpm_limit": agent.get("tpm_limit"),
            "rpm_limit": agent.get("rpm_limit"),
            "session_tpm_limit": agent.get("session_tpm_limit"),
            "session_rpm_limit": agent.get("session_rpm_limit"),
            "enabled": True,
            "execution_mode": "autonomous",
            "kill_switch": None,
            "created_by": created_by,
            "updated_by": created_by,
        }
        tx.state.agents[aid] = row
        return AgentResponse.model_validate(row), self._effects()

    async def update_agent_in_transaction(
        self,
        agent_id: str,
        agent: AgentConfig,
        tx: Any,
        updated_by: str,
    ) -> tuple[AgentResponse, AgentWriteEffects]:
        if self.writer_fail is not None:
            raise self.writer_fail
        row = tx.state.agents[agent_id]
        card = agent["agent_card_params"]
        row["agent_name"] = agent["agent_name"]
        row["agent_card_params"] = card.model_dump() if isinstance(card, BaseModel) else dict(card)
        row["litellm_params"] = dict(agent.get("litellm_params") or {})
        row["static_headers"] = dict(agent["static_headers"]) if agent.get("static_headers") is not None else None
        row["extra_headers"] = list(agent["extra_headers"]) if agent.get("extra_headers") is not None else None
        row["tpm_limit"] = agent.get("tpm_limit")
        row["rpm_limit"] = agent.get("rpm_limit")
        row["updated_by"] = updated_by
        return AgentResponse.model_validate(row), self._effects()

    async def patch_agent_in_transaction(
        self,
        agent_id: str,
        agent: PatchAgentRequest,
        tx: Any,
        updated_by: str,
    ) -> tuple[AgentResponse, AgentWriteEffects]:
        if self.writer_fail is not None:
            raise self.writer_fail
        row = tx.state.agents[agent_id]
        if agent.get("agent_name") is not None:
            row["agent_name"] = agent["agent_name"]
        if agent.get("tpm_limit") is not None:
            row["tpm_limit"] = agent["tpm_limit"]
        if agent.get("static_headers") is not None:
            row["static_headers"] = dict(agent["static_headers"])
        row["updated_by"] = updated_by
        return AgentResponse.model_validate(row), self._effects()

    async def delete_agent_in_transaction(
        self,
        agent_id: str,
        tx: Any,
    ) -> tuple[dict[str, Any], AgentWriteEffects]:
        if self.writer_fail is not None:
            raise self.writer_fail
        deleted = tx.state.agents.pop(agent_id)
        tx.state.tokens.pop(agent_id, None)
        return deleted, self._effects()


def _seed_agent(state: _FakeState, agent_id: str = "a1", *, version: int = 0, name: str = "alpha") -> None:
    cfg = _agent_config(name)
    card = cfg["agent_card_params"]
    state.agents[agent_id] = {
        "agent_id": agent_id,
        "agent_name": cfg["agent_name"],
        "version": version,
        "agent_card_params": card.model_dump() if isinstance(card, BaseModel) else dict(card),
        "litellm_params": dict(cfg.get("litellm_params") or {}),
        "static_headers": dict(cfg.get("static_headers") or {}),
        "extra_headers": list(cfg.get("extra_headers") or []),
        "tpm_limit": 100,
        "rpm_limit": 10,
        "session_tpm_limit": None,
        "session_rpm_limit": None,
        "enabled": True,
        "execution_mode": "autonomous",
        "kill_switch": None,
        "created_by": "seed",
        "updated_by": "seed",
    }


@pytest.mark.asyncio
async def test_admin_create_sets_timeouts_bumps_v1_encrypts_revision_and_runs_effects() -> None:
    prisma = _FakePrisma()
    effects: list[str] = []
    registry = _FakeRegistry(effect_log=effects)

    res = await commit(
        AdminCreate(agent=_agent_config("alpha"), created_by="admin-1", agent_id="agent-1"),
        prisma_client=prisma,
        registry=registry,
        signing_key=TEST_SIGNING_KEY,
        on_commit=(lambda: effects.append("extra_cb"),),
    )

    assert isinstance(res, Committed)
    assert res.agent_id == "agent-1"
    assert res.version == 1
    assert res.agent is not None
    assert prisma.state.agents["agent-1"]["version"] == 1
    assert len(prisma.state.revisions) == 1
    rev_row = prisma.state.revisions[0]
    assert rev_row["kind"] == "admin_create"
    assert rev_row["made_from"] is None
    assert rev_row["version"] == 1
    assert rev_row["config"].startswith(rev.REVISION_ENVELOPE_PREFIX)
    assert "alpha" not in rev_row["config"]
    assert "fake-header-val" not in rev_row["config"]
    decrypted = rev.decrypt_snapshot(rev_row["config"], signing_key=TEST_SIGNING_KEY)
    assert decrypted.agent_name == "alpha"
    assert f"SET LOCAL lock_timeout = '{STORE_LOCK_TIMEOUT_MS}ms'" in prisma.db.sql_log
    assert f"SET LOCAL statement_timeout = '{STORE_STATEMENT_TIMEOUT_MS}ms'" in prisma.db.sql_log
    assert effects == ["write_effects", "extra_cb"]


@pytest.mark.asyncio
async def test_admin_create_rejects_retired_or_previously_used_agent_id() -> None:
    prisma = _FakePrisma()
    prisma.state.retired.add("retired-1")
    effects: list[str] = []
    res = await commit(
        AdminCreate(agent=_agent_config("alpha"), created_by="admin-1", agent_id="retired-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
    )
    assert isinstance(res, rev.Refused)
    assert res.http_status == 409
    assert res.code == "name_conflict"
    assert prisma.db.rollbacks == 1
    assert effects == []


@pytest.mark.asyncio
async def test_admin_put_on_legacy_v0_seeds_baseline_and_writes_v1() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=0, name="legacy-a")
    effects: list[str] = []

    res = await commit(
        AdminPut(agent_id="a1", agent=_agent_config("updated-a"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, Committed)
    assert res.version == 1
    assert [r["version"] for r in prisma.state.revisions] == [0, 1]
    assert [r["kind"] for r in prisma.state.revisions] == ["baseline", "admin_edit"]
    assert prisma.state.revisions[1]["made_from"] == 0
    v0_snap = rev.decrypt_snapshot(prisma.state.revisions[0]["config"], signing_key=TEST_SIGNING_KEY)
    v1_snap = rev.decrypt_snapshot(prisma.state.revisions[1]["config"], signing_key=TEST_SIGNING_KEY)
    assert v0_snap.agent_name == "legacy-a"
    assert v1_snap.agent_name == "updated-a"


@pytest.mark.asyncio
async def test_admin_put_on_legacy_v0_with_matching_existing_baseline_does_not_duplicate_v0() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=0, name="legacy-a")
    pre_snap = project_agent_snapshot(prisma.state.agents["a1"])
    prisma.state.revisions.append(
        {
            "id": "v0-id",
            "resource_type": "agent",
            "resource_id": "a1",
            "kind": "baseline",
            "made_from": None,
            "version": 0,
            "status": "deployed",
            "created_by": "seed",
            "decided_by": "seed",
            "config": rev.encrypt_snapshot(pre_snap, signing_key=TEST_SIGNING_KEY),
        }
    )

    res = await commit(
        AdminPut(agent_id="a1", agent=_agent_config("updated-a"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, Committed)
    assert [r["version"] for r in prisma.state.revisions] == [0, 1]


@pytest.mark.asyncio
async def test_admin_put_on_legacy_v0_with_drifted_baseline_refuses_and_rolls_back() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=0, name="live-name")
    other_snap = project_agent_snapshot({**prisma.state.agents["a1"], "agent_name": "different-name"})
    prisma.state.revisions.append(
        {
            "id": "v0-id",
            "resource_type": "agent",
            "resource_id": "a1",
            "kind": "baseline",
            "made_from": None,
            "version": 0,
            "status": "deployed",
            "created_by": "seed",
            "decided_by": "seed",
            "config": rev.encrypt_snapshot(other_snap, signing_key=TEST_SIGNING_KEY),
        }
    )

    res = await commit(
        AdminPut(agent_id="a1", agent=_agent_config("updated-a"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, rev.Refused)
    assert res.http_status == 409
    assert res.code == "review_required"
    assert prisma.state.agents["a1"]["version"] == 0
    assert prisma.state.agents["a1"]["agent_name"] == "live-name"
    assert len(prisma.state.revisions) == 1


@pytest.mark.asyncio
async def test_admin_patch_retries_once_on_single_stale_conflict_and_succeeds() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=1, name="alpha")
    effects: list[str] = []
    seen_versions: list[int] = []

    async def hook(stage: str, attempt: int) -> None:
        if stage == "before_lock" and attempt == 0:
            prisma.state.agents["a1"]["version"] = 2

    def prepare(pre: AgentResponse, raw: PatchAgentRequest) -> PatchAgentRequest:
        seen_versions.append(prisma.state.agents["a1"]["version"])
        return raw

    res = await commit(
        AdminPatch(
            agent_id="a1",
            raw_request=PatchAgentRequest(tpm_limit=555),
            updated_by="admin-1",
            prepare_patch=prepare,
        ),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
        tx_hook=hook,
    )

    assert isinstance(res, Committed)
    assert res.version == 3
    assert prisma.state.agents["a1"]["tpm_limit"] == 555
    assert prisma.state.revisions[-1]["made_from"] == 2
    assert prisma.db.rollbacks == 1
    assert prisma.db.commits == 1
    assert effects == ["write_effects"]
    assert len(seen_versions) == 1


@pytest.mark.asyncio
async def test_admin_patch_returns_409_after_two_consecutive_conflicts() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=1, name="alpha")
    effects: list[str] = []

    async def hook(stage: str, attempt: int) -> None:
        if stage == "before_lock":
            prisma.state.agents["a1"]["version"] += 1

    res = await commit(
        AdminPatch(agent_id="a1", raw_request=PatchAgentRequest(tpm_limit=777), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
        tx_hook=hook,
    )

    assert isinstance(res, rev.Refused)
    assert res.http_status == 409
    assert res.code == "stale_version"
    assert res.current_version == 3
    assert prisma.state.agents["a1"]["tpm_limit"] == 100
    assert prisma.db.rollbacks == 2
    assert prisma.db.commits == 0
    assert effects == []


@pytest.mark.asyncio
async def test_admin_patch_with_explicit_expected_version_does_not_retry() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=3, name="alpha")

    res = await commit(
        AdminPatch(
            agent_id="a1",
            raw_request=PatchAgentRequest(tpm_limit=999),
            updated_by="admin-1",
            expected_version=2,
        ),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, rev.Refused)
    assert res.http_status == 409
    assert res.code == "stale_version"
    assert res.current_version == 3
    assert prisma.db.rollbacks == 1


@pytest.mark.asyncio
async def test_admin_delete_locks_tokens_before_agent_seeds_v0_and_writes_null_tombstone() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=0, name="legacy-del")
    prisma.state.tokens["a1"] = ["tok-b", "tok-a"]
    effects: list[str] = []

    res = await commit(
        AdminDelete(agent_id="a1", deleted_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, Committed)
    assert res.version == 1
    assert res.agent is None
    assert res.deleted is not None
    assert "a1" not in prisma.state.agents
    assert [r["kind"] for r in prisma.state.revisions] == ["baseline", "delete"]
    assert prisma.state.revisions[1]["config"] is None
    assert prisma.state.revisions[1]["made_from"] == 0
    tok_idx = next(i for i, s in enumerate(prisma.db.sql_log) if "LiteLLM_VerificationToken" in s)
    agt_idx = next(i for i, s in enumerate(prisma.db.sql_log) if "FOR UPDATE" in s and "LiteLLM_AgentsTable" in s)
    assert tok_idx < agt_idx
    assert effects == ["write_effects"]


@pytest.mark.asyncio
async def test_fault_injection_at_snapshot_mismatch_and_revision_insert_rolls_back_100_percent() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=0, name="orig")
    effects: list[str] = []
    wrong_expected = project_agent_snapshot({**prisma.state.agents["a1"], "agent_name": "wrong-snap"})

    res_snap = await commit(
        AdminPut(
            agent_id="a1",
            agent=_agent_config("new-name"),
            updated_by="admin-1",
            expected_snapshot=wrong_expected,
        ),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res_snap, rev.Refused)
    assert res_snap.http_status == 409
    assert res_snap.code == "review_required"
    assert prisma.state.agents["a1"]["agent_name"] == "orig"
    assert prisma.state.agents["a1"]["version"] == 0
    assert prisma.state.revisions == []
    assert effects == []

    async def fail_before_rev(stage: str, attempt: int) -> None:
        if stage == "before_revision_insert":
            raise RuntimeError("injected db outage")

    res_rev = await commit(
        AdminPut(agent_id="a1", agent=_agent_config("new-name"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects),
        signing_key=TEST_SIGNING_KEY,
        tx_hook=fail_before_rev,
    )

    assert isinstance(res_rev, rev.Refused)
    assert res_rev.http_status == 503
    assert res_rev.code == "store_unavailable"
    assert prisma.state.agents["a1"]["agent_name"] == "orig"
    assert prisma.state.agents["a1"]["version"] == 0
    assert prisma.state.revisions == []
    assert effects == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sqlstate", "msg"),
    [("40P01", "deadlock detected"), ("55P03", "canceling statement due to lock timeout")],
)
async def test_deadlock_and_lock_timeout_map_to_409_retry_transaction_without_retry(sqlstate: str, msg: str) -> None:
    class _PgErr(Exception):
        def __init__(self, code: str, text: str) -> None:
            super().__init__(text)
            self.sqlstate = code

    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=1, name="alpha")
    prisma.db.fail_on_sql = ("FOR UPDATE", _PgErr(sqlstate, msg))

    res = await commit(
        AdminPatch(agent_id="a1", raw_request=PatchAgentRequest(tpm_limit=42), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, rev.Refused)
    assert res.http_status == 409
    assert res.code == "retry_transaction"
    assert prisma.db.rollbacks == 1


@pytest.mark.asyncio
async def test_missing_history_key_maps_to_500_and_rolls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=1, name="alpha")

    res = await commit(
        AdminPut(agent_id="a1", agent=_agent_config("beta"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=None,
    )

    assert isinstance(res, rev.Refused)
    assert res.http_status == 500
    assert res.code == "history_key_unavailable"
    assert prisma.state.agents["a1"]["agent_name"] == "alpha"
    assert prisma.state.agents["a1"]["version"] == 1
    assert prisma.state.revisions == []


@pytest.mark.asyncio
async def test_wrong_key_on_existing_v0_baseline_maps_to_409_unreadable_version() -> None:
    prisma = _FakePrisma()
    _seed_agent(prisma.state, "a1", version=0, name="legacy-a")
    pre_snap = project_agent_snapshot(prisma.state.agents["a1"])
    prisma.state.revisions.append(
        {
            "id": "v0-id",
            "resource_type": "agent",
            "resource_id": "a1",
            "kind": "baseline",
            "made_from": None,
            "version": 0,
            "status": "deployed",
            "created_by": "seed",
            "decided_by": "seed",
            "config": rev.encrypt_snapshot(pre_snap, signing_key="older-rotated-unit-key"),
        }
    )

    res = await commit(
        AdminPut(agent_id="a1", agent=_agent_config("beta"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )

    assert isinstance(res, rev.Refused)
    assert res.http_status == 409
    assert res.code == "unreadable_version"
    assert prisma.state.agents["a1"]["version"] == 0


@pytest.mark.asyncio
async def test_refresh_failed_in_post_commit_still_returns_committed_and_runs_remaining_callbacks() -> None:
    prisma = _FakePrisma()
    effects: list[str] = []

    res = await commit(
        AdminCreate(agent=_agent_config("alpha"), created_by="admin-1", agent_id="agent-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=effects, effect_fail=RuntimeError("refresh_failed")),
        signing_key=TEST_SIGNING_KEY,
        on_commit=(lambda: effects.append("after_failed_refresh"),),
    )

    assert isinstance(res, Committed)
    assert res.version == 1
    assert effects == ["write_effects", "after_failed_refresh"]

    errs = await run_post_commit(
        PostCommitEffects(
            write_effects=_FakeEffects.make([], fail=ValueError("boom")),
            on_commit=(lambda: (_ for _ in ()).throw(KeyError("cb")),),
        )
    )
    assert errs == ("ValueError", "KeyError")


@pytest.mark.asyncio
async def test_writer_http_exception_and_input_validation_errors() -> None:
    prisma = _FakePrisma()
    res_bad_actor = await commit(
        AdminCreate(agent=_agent_config("alpha"), created_by="   "),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )
    assert isinstance(res_bad_actor, rev.Refused)
    assert res_bad_actor.http_status == 400
    assert res_bad_actor.code == "invalid_request"

    res_bad_ver = await commit(
        AdminDelete(agent_id="a1", deleted_by="admin-1", expected_version=-1),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )
    assert isinstance(res_bad_ver, rev.Refused)
    assert res_bad_ver.http_status == 400
    assert res_bad_ver.field == "expected_version"

    res_missing = await commit(
        AdminPut(agent_id="missing", agent=_agent_config("alpha"), updated_by="admin-1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[]),
        signing_key=TEST_SIGNING_KEY,
    )
    assert isinstance(res_missing, rev.Refused)
    assert res_missing.http_status == 404
    assert res_missing.code == "not_found"

    res_dup = await commit(
        AdminCreate(agent=_agent_config("alpha"), created_by="admin-1", agent_id="a1"),
        prisma_client=prisma,
        registry=_FakeRegistry(effect_log=[], writer_fail=HTTPException(status_code=409, detail="duplicate")),
        signing_key=TEST_SIGNING_KEY,
    )
    assert isinstance(res_dup, rev.Refused)
    assert res_dup.http_status == 409
    assert res_dup.code == "name_conflict"


def test_project_agent_snapshot_normalizes_json_strings_and_defaults() -> None:
    snap = project_agent_snapshot(
        {
            "agent_name": "norm",
            "agent_card_params": json.dumps({"name": "norm", "url": "http://localhost"}),
            "litellm_params": json.dumps({"model": "openai/gpt-4o-mini"}),
            "static_headers": None,
            "extra_headers": ["x-a"],
            "enabled": None,
            "execution_mode": None,
        }
    )
    assert snap.agent_name == "norm"
    assert snap.extra_headers == ("x-a",)
    assert snap.enabled is True
    assert snap.execution_mode == "autonomous"
