from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

import pytest
from fastapi import HTTPException
from pydantic import BaseModel

import litellm.proxy.agent_endpoints.agent_revision as rev
from litellm.proxy.agent_endpoints.agent_registry import AgentWriteEffects
from litellm.proxy.agent_endpoints.revision_shape import BASELINE_CAPTURE_ACTOR
from litellm.proxy.agent_endpoints.store_transaction import (
    STORE_LOCK_TIMEOUT_MS,
    STORE_STATEMENT_TIMEOUT_MS,
    DeployedRevisionWrite,
    PostCommitEffects,
    StoreAbort,
    bump_agent_version,
    ensure_legacy_baseline,
    insert_deployed_revision,
    map_transaction_error,
    normalize_snapshot,
    project_agent_snapshot,
    require_version,
    run_in_store_transaction,
    run_post_commit,
)
from litellm.proxy.common_utils import encrypt_decrypt_utils as enc_utils
from litellm.proxy.utils import PrismaClient

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

_TEST_SIGNING_KEY: Final = "unit-test-store-tx-signing-key"


class _FakePreimage(BaseModel):
    agent_id: str = "agent-1"
    agent_name: str = "alpha"
    litellm_params: str = "{}"
    agent_card_params: str = "{}"
    static_headers: str | None = None
    extra_headers: list[str] | None = None
    kill_switch: str | None = "null"
    enabled: bool = True
    execution_mode: str = "autonomous"
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    session_tpm_limit: int | None = None
    session_rpm_limit: int | None = None
    created_by: str | None = "original-author"


@dataclass
class _FakeTxState:
    sql_log: list[str] = field(default_factory=list)
    cas_rows: list[dict[str, object]] | None = None
    v0_rows: list[dict[str, object]] = field(default_factory=list)
    inserted_rows: list[dict[str, object]] = field(default_factory=list)
    corrupt_insert: bool = False
    empty_insert: bool = False
    committed: bool = False


class _FakeTx:
    def __init__(self, state: _FakeTxState) -> None:
        self._state = state

    async def execute_raw(self, query: str, *args: object) -> int:
        _ = args
        self._state.sql_log.append(query)
        return 0

    async def query_raw(self, query: str, *args: object) -> list[dict[str, object]]:
        self._state.sql_log.append(query)
        if 'UPDATE "LiteLLM_AccessGroupTable"' in query:
            return []
        if 'UPDATE "LiteLLM_AgentsTable" SET version = version + 1' in query:
            if self._state.cas_rows is None:
                assert isinstance(args[1], int)
                return [{"version": args[1] + 1}]
            return list(self._state.cas_rows)
        if 'SELECT * FROM "LiteLLM_AgentRevision"' in query:
            return [dict(row) for row in self._state.v0_rows]
        if 'INSERT INTO "LiteLLM_AgentRevision"' in query:
            if self._state.empty_insert:
                return []
            now = datetime(2026, 1, 1, tzinfo=timezone.utc)
            row: dict[str, object] = {
                "id": args[0],
                "resource_type": "agent",
                "resource_id": args[1],
                "kind": args[2],
                "team_id": None,
                "team_generation": None,
                "config": args[8],
                "made_from": args[3],
                "version": args[4],
                "restored_from": args[5],
                "status": "invalid" if self._state.corrupt_insert else "deployed",
                "created_by": args[6],
                "created_at": now,
                "decided_by": args[7],
                "decided_at": now,
                "note": None,
            }
            self._state.inserted_rows.append(row)
            return [dict(row)]
        raise AssertionError(f"Unexpected query: {query}")


class _FakeDb:
    def __init__(self, state: _FakeTxState) -> None:
        self._state = state

    @asynccontextmanager
    async def tx(self, timeout: object = None, max_wait: object = None):
        _ = timeout, max_wait
        yield _FakeTx(self._state)
        self._state.committed = True


class _FakePrismaClient(PrismaClient):
    def __init__(self, state: _FakeTxState) -> None:
        object.__setattr__(self, "db", _FakeDb(state))


class _FakeWriteEffects(AgentWriteEffects):
    def __new__(cls, calls: list[str], *, fail: bool = False) -> _FakeWriteEffects:
        inst = super().__new__(cls, binding_keys=())
        object.__setattr__(inst, "_calls", calls)
        object.__setattr__(inst, "_fail", fail)
        return inst

    async def run_after_commit(self, *, team_cache_keys: tuple[str, ...] = ()) -> None:
        calls: list[str] = getattr(self, "_calls")
        fail: bool = getattr(self, "_fail")
        calls.append(f"write_effects:{','.join(team_cache_keys)}")
        if fail:
            raise RuntimeError("cache refresh failed")


@pytest.mark.asyncio
async def test_run_in_store_transaction_sets_timeouts_commits_and_aborts_on_refusal() -> None:
    ok_state = _FakeTxState()

    async def _succeed(tx: object) -> str:
        _ = tx
        return "done"

    committed = await run_in_store_transaction(_FakePrismaClient(ok_state), _succeed)
    assert committed == "done"
    assert ok_state.committed is True
    assert any(f"lock_timeout = '{STORE_LOCK_TIMEOUT_MS}ms'" in q for q in ok_state.sql_log)
    assert any(f"statement_timeout = '{STORE_STATEMENT_TIMEOUT_MS}ms'" in q for q in ok_state.sql_log)

    abort_state = _FakeTxState()

    async def _abort(tx: object) -> str:
        _ = tx
        raise StoreAbort(rev.Refused(409, "stale_version", "stale", current_version=5))

    refused = await run_in_store_transaction(_FakePrismaClient(abort_state), _abort)
    assert isinstance(refused, rev.Refused)
    assert (refused.http_status, refused.code, refused.current_version) == (409, "stale_version", 5)
    assert abort_state.committed is False


@pytest.mark.asyncio
async def test_returning_a_refusal_after_a_write_rolls_back() -> None:
    state = _FakeTxState()
    refusal = rev.Refused(409, "team_changed", "Team grant changed.")

    async def refuse_after_write(tx: PrismaTransaction) -> rev.Refused:
        await bump_agent_version(tx, "agent", 1, 1)
        return refusal

    assert await run_in_store_transaction(_FakePrismaClient(state), refuse_after_write) == refusal
    assert not state.committed


def test_map_transaction_error_covers_all_error_classes() -> None:
    cases: Final = (
        (StoreAbort(rev.Refused(404, "not_found", "missing")), (404, "not_found")),
        (rev.HistoryKeyUnavailable("missing salt"), (500, "history_key_unavailable")),
        (rev.UnreadableRevision("bad envelope"), (409, "unreadable_version")),
        (HTTPException(status_code=409, detail={"error": "dup"}), (409, "name_conflict")),
        (HTTPException(status_code=422, detail="bad"), (422, "http_422")),
        (ValueError("bad value"), (400, "invalid_field")),
        (RuntimeError("ERROR: deadlock detected (40P01)"), (409, "retry_transaction")),
        (RuntimeError("canceling statement due to lock timeout (55P03)"), (409, "retry_transaction")),
        (RuntimeError("unexpected db outage"), (503, "store_unavailable")),
    )
    for exc, expected in cases:
        mapped = map_transaction_error(exc)
        assert (mapped.http_status, mapped.code) == expected


def test_project_agent_snapshot_aligns_encrypted_fields_null_kill_switch_and_empty_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(enc_utils, "get_salt_key", lambda: "test-salt-for-projection")
    enc_val = enc_utils.encrypt_value_helper("fake-plaintext-header")
    row = _FakePreimage(
        agent_name="projected",
        litellm_params=json.dumps({"url": "https://agent.test", "header_val": enc_val}),
        agent_card_params=json.dumps({"name": "projected"}),
        static_headers="{}",
        extra_headers=[],
        kill_switch="null",
    )
    projected = project_agent_snapshot(row)
    reviewed = normalize_snapshot(
        rev.ManagedAgentSnapshot.from_mapping(
            {
                "agent_name": "projected",
                "litellm_params": {"url": "https://agent.test", "header_val": "fake-plaintext-header"},
                "agent_card_params": {"name": "projected"},
                "static_headers": {},
                "extra_headers": [],
                "kill_switch": None,
            }
        )
    )
    assert rev.canonical_json_bytes(projected) == rev.canonical_json_bytes(reviewed)


@pytest.mark.asyncio
async def test_run_post_commit_isolates_failures_and_runs_all_steps() -> None:
    calls: list[str] = []

    async def _fail_cb() -> None:
        calls.append("cb1")
        raise ValueError("callback boom")

    def _sync_cb() -> None:
        calls.append("cb2")

    errors = await run_post_commit(
        PostCommitEffects(
            write_effects=_FakeWriteEffects(calls, fail=True),
            team_cache_keys=("team-1",),
            on_commit=(_fail_cb, _sync_cb),
        )
    )
    assert calls == ["write_effects:team-1", "cb1", "cb2"]
    assert errors == ("RuntimeError", "ValueError")


@pytest.mark.asyncio
async def test_version_helpers_and_insert_deployed_revision_validation() -> None:
    assert require_version({"version": 3}, "a1") == 3
    with pytest.raises(StoreAbort) as missing_exc:
        require_version(None, "a1")
    assert (missing_exc.value.refusal.http_status, missing_exc.value.refusal.code) == (404, "not_found")
    with pytest.raises(StoreAbort) as stale_exc:
        require_version(None, "a1", observed_version=4)
    assert (
        stale_exc.value.refusal.http_status,
        stale_exc.value.refusal.code,
        stale_exc.value.refusal.current_version,
    ) == (
        409,
        "stale_version",
        4,
    )
    with pytest.raises(StoreAbort) as bad_ver_exc:
        require_version({"version": -1}, "a1")
    assert bad_ver_exc.value.refusal.http_status == 503

    state = _FakeTxState(cas_rows=[{"version": 2}])
    bumped = await run_in_store_transaction(_FakePrismaClient(state), lambda tx: bump_agent_version(tx, "a1", 1, 1))
    assert bumped == 2

    row = await run_in_store_transaction(
        _FakePrismaClient(state),
        lambda tx: insert_deployed_revision(
            tx, DeployedRevisionWrite("a1", "admin_create", None, 1, None, "admin-1", "admin-1", "enc-payload")
        ),
    )
    assert not isinstance(row, rev.Refused) and row.kind == "admin_create" and row.version == 1

    corrupt_res = await run_in_store_transaction(
        _FakePrismaClient(_FakeTxState(corrupt_insert=True)),
        lambda tx: insert_deployed_revision(
            tx, DeployedRevisionWrite("a1", "admin_create", None, 1, None, "admin-1", "admin-1", "enc-payload")
        ),
    )
    assert isinstance(corrupt_res, rev.Refused) and (corrupt_res.http_status, corrupt_res.code) == (
        503,
        "store_unavailable",
    )


@pytest.mark.asyncio
async def test_ensure_legacy_baseline_seeds_matches_and_rejects_drift_or_corruption() -> None:
    # 1. Missing v0 with recorded creator -> seeds baseline with created_by=orig, decided_by=system:legacy-capture
    seed_state = _FakeTxState()
    seed_res = await run_in_store_transaction(
        _FakePrismaClient(seed_state),
        lambda tx: ensure_legacy_baseline(
            tx,
            "leg-1",
            _FakePreimage(agent_id="leg-1", agent_name="orig", created_by="alice"),
            signing_key=_TEST_SIGNING_KEY,
        ),
    )
    assert seed_res is None
    assert len(seed_state.inserted_rows) == 1
    assert seed_state.inserted_rows[0]["kind"] == "baseline"
    assert seed_state.inserted_rows[0]["created_by"] == "alice"
    assert seed_state.inserted_rows[0]["decided_by"] == BASELINE_CAPTURE_ACTOR

    # 2. Missing v0 with blank creator -> fallback created_by=system:legacy-capture
    blank_state = _FakeTxState()
    blank_res = await run_in_store_transaction(
        _FakePrismaClient(blank_state),
        lambda tx: ensure_legacy_baseline(
            tx,
            "leg-2",
            _FakePreimage(agent_id="leg-2", agent_name="orig", created_by="  "),
            signing_key=_TEST_SIGNING_KEY,
        ),
    )
    assert blank_res is None
    assert blank_state.inserted_rows[0]["created_by"] == BASELINE_CAPTURE_ACTOR

    # 3. Existing matching v0 -> succeeds without inserting a second row
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    pre = _FakePreimage(agent_id="leg-3", agent_name="matched")
    good_v0 = {
        "id": str(uuid.uuid4()),
        "resource_type": "agent",
        "resource_id": "leg-3",
        "kind": "baseline",
        "team_id": None,
        "team_generation": None,
        "config": rev.encrypt_snapshot(project_agent_snapshot(pre), signing_key=_TEST_SIGNING_KEY),
        "made_from": None,
        "version": 0,
        "restored_from": None,
        "status": "deployed",
        "created_by": "alice",
        "created_at": now,
        "decided_by": BASELINE_CAPTURE_ACTOR,
        "decided_at": now,
        "note": None,
    }
    match_state = _FakeTxState(v0_rows=[good_v0])
    match_res = await run_in_store_transaction(
        _FakePrismaClient(match_state),
        lambda tx: ensure_legacy_baseline(tx, "leg-3", pre, signing_key=_TEST_SIGNING_KEY),
    )
    assert match_res is None
    assert match_state.inserted_rows == []

    # 4. Existing drifting v0 -> 409 review_required
    drift_res = await run_in_store_transaction(
        _FakePrismaClient(_FakeTxState(v0_rows=[good_v0])),
        lambda tx: ensure_legacy_baseline(
            tx, "leg-3", _FakePreimage(agent_id="leg-3", agent_name="drifted"), signing_key=_TEST_SIGNING_KEY
        ),
    )
    assert isinstance(drift_res, rev.Refused) and (drift_res.http_status, drift_res.code) == (409, "review_required")

    # 5. Corrupt existing v0 -> 409 unreadable_version
    corrupt_v0 = {**good_v0, "status": "proposed"}
    corrupt_res = await run_in_store_transaction(
        _FakePrismaClient(_FakeTxState(v0_rows=[corrupt_v0])),
        lambda tx: ensure_legacy_baseline(tx, "leg-3", pre, signing_key=_TEST_SIGNING_KEY),
    )
    assert isinstance(corrupt_res, rev.Refused) and (corrupt_res.http_status, corrupt_res.code) == (
        409,
        "unreadable_version",
    )
