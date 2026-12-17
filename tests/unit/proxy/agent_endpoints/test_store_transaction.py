from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final

import pytest
from fastapi import HTTPException
from pydantic import BaseModel

import litellm.proxy.agent_endpoints.agent_revision as rev
from litellm.proxy.agent_endpoints.agent_registry import AgentWriteEffects
from litellm.proxy.agent_endpoints.store_transaction import (
    STORE_LOCK_TIMEOUT_MS,
    STORE_STATEMENT_TIMEOUT_MS,
    PostCommitEffects,
    StoreAbort,
    bump_agent_version,
    map_transaction_error,
    normalize_snapshot,
    project_agent_snapshot,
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
