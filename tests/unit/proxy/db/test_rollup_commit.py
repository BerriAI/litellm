"""Tests for the rollup batch ledger settlement.

Each test exercises the commit/requeue/unconfirmed decision the production code
makes when a rollup transaction's COMMIT outcome is unknown."""
from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from litellm.proxy.db.model_usage_rollup import (
    ModelUsageKey,
    ModelUsageTransaction,
    flush_model_usage_transactions,
)
from litellm.proxy.db.rollup_commit import (
    RollupBatchNotCommitted,
    RollupBatchUnconfirmed,
    settle_ambiguous_rollup,
)
from litellm.proxy.db.spend_log_tool_index import (
    ToolUsageTransaction,
    flush_tool_usage_transactions,
)


def _model_transaction(model: str = "gpt-4") -> ModelUsageTransaction:
    return ModelUsageTransaction(
        key=ModelUsageKey(
            date="2026-12-20",
            model_group=model,
            model=model,
            custom_llm_provider="openai",
            task_type="uncategorized",
        ),
        spend=0.01,
        prompt_tokens=100,
        completion_tokens=50,
        successful=True,
    )


def _tool_transaction() -> ToolUsageTransaction:
    from datetime import datetime, timezone

    return ToolUsageTransaction(
        request_id=str(uuid.uuid4()),
        date="2026-12-20",
        start_time=datetime.now(timezone.utc),
        tool_names=("web_search",),
        spend=0.005,
        total_tokens=200,
    )


class _FakeBatcher:
    def __init__(self, *, commit_error: Exception | None = None) -> None:
        self.upsert_calls: list[dict[str, Any]] = []  # mutable-ok: test accumulator
        self.execute_raw_calls: list[tuple[str, ...]] = []  # mutable-ok: test accumulator
        self._commit_error: Final = commit_error

    @property
    def litellm_dailymodelusage(self) -> MagicMock:
        mock: Final = MagicMock()
        mock.upsert = lambda **kwargs: self.upsert_calls.append(kwargs)
        return mock

    @property
    def litellm_dailytoolspend(self) -> MagicMock:
        mock: Final = MagicMock()
        mock.upsert = lambda **kwargs: self.upsert_calls.append(kwargs)
        return mock

    def execute_raw(self, query: str, *args: object) -> None:
        self.execute_raw_calls.append((query, *[str(a) for a in args]))

    async def __aenter__(self) -> _FakeBatcher:
        return self

    async def __aexit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self._commit_error is not None:
            raise self._commit_error


def _prisma_with_batcher(batcher: _FakeBatcher) -> MagicMock:
    prisma: Final = MagicMock()
    prisma.db.batch_ = lambda: batcher
    return prisma


# --- settle_ambiguous_rollup ---


@pytest.mark.asyncio
async def test_settle_committed_when_ledger_row_present() -> None:
    prisma: Final = MagicMock()
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=MagicMock())
    cause: Final = httpx.ReadTimeout("ambiguous")
    result: Final = await settle_ambiguous_rollup(prisma, "test-batch", "model usage", 5, cause)
    assert result is None


@pytest.mark.asyncio
async def test_settle_not_committed_when_ledger_row_absent() -> None:
    prisma: Final = MagicMock()
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=None)
    cause: Final = httpx.ReadTimeout("ambiguous")
    with pytest.raises(RollupBatchNotCommitted):
        await settle_ambiguous_rollup(prisma, "test-batch", "model usage", 5, cause)


@pytest.mark.asyncio
async def test_settle_ledger_read_connect_error_does_not_requeue() -> None:
    """When the ledger read fails with ConnectError during a restart, the outcome is
    unknown. The batch must NOT be requeued (would double-count if the COMMIT applied).
    It raises RollupBatchUnconfirmed."""
    prisma: Final = MagicMock()
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(
        side_effect=httpx.ConnectError("db down")
    )
    cause: Final = httpx.ReadTimeout("ambiguous")
    with pytest.raises(RollupBatchUnconfirmed):
        await settle_ambiguous_rollup(prisma, "test-batch", "model usage", 5, cause)


@pytest.mark.asyncio
async def test_settle_ledger_read_generic_error_does_not_requeue() -> None:
    prisma: Final = MagicMock()
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(
        side_effect=RuntimeError("db gone")
    )
    cause: Final = httpx.ReadTimeout("ambiguous")
    with pytest.raises(RollupBatchUnconfirmed):
        await settle_ambiguous_rollup(prisma, "test-batch", "model usage", 5, cause)


# --- model usage flush with ledger ---

def _p1017_engine_error() -> Exception:
    """Capture the real exception prisma raises for a P1017 (ConnectionClosed) reply with
    meta: null by calling handle_response_errors. At prisma 0.15.0 this is AttributeError
    because line 184 calls .get on a None meta."""
    from prisma.engine.utils import handle_response_errors

    resp: Final = MagicMock()
    resp.status = 500
    data: Final = [{"error": "Error in connector: connection closed",
                    "user_facing_error": {"error_code": "P1017", "is_panic": False,
                                          "message": "Server has closed the connection.", "meta": None}}]
    try:
        handle_response_errors(resp, data)
    except Exception as e:
        return e
    raise AssertionError("handle_response_errors did not raise for P1017 meta=null")


def _malformed_reply_error() -> Exception:
    """Capture the real exception prisma raises when user_facing_error is None in the
    engine reply by calling handle_response_errors."""
    from prisma.engine.utils import handle_response_errors

    resp: Final = MagicMock()
    resp.status = 500
    data: Final = [{"error": "some error", "user_facing_error": None}]
    try:
        handle_response_errors(resp, data)
    except Exception as e:
        return e
    raise AssertionError("handle_response_errors did not raise for malformed reply")


@pytest.mark.asyncio
async def test_model_flush_writes_ledger_via_execute_raw() -> None:
    batcher: Final = _FakeBatcher()
    prisma: Final = _prisma_with_batcher(batcher)
    await flush_model_usage_transactions(prisma, [_model_transaction()], n_retry_times=0)
    ledger_inserts: Final = [c for c in batcher.execute_raw_calls if "LiteLLM_RollupBatchLedger" in c[0]]
    assert len(ledger_inserts) == 1
    uuid.UUID(ledger_inserts[0][1])


@pytest.mark.asyncio
async def test_model_flush_returns_on_committed_ambiguous_error() -> None:
    batcher: Final = _FakeBatcher(commit_error=httpx.ReadTimeout("connection lost"))
    prisma: Final = _prisma_with_batcher(batcher)
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=MagicMock())
    result: Final = await flush_model_usage_transactions(prisma, [_model_transaction()], n_retry_times=0)
    assert result is None


@pytest.mark.asyncio
async def test_model_flush_raises_not_committed_on_absent_ledger() -> None:
    batcher: Final = _FakeBatcher(commit_error=httpx.ReadTimeout("connection lost"))
    prisma: Final = _prisma_with_batcher(batcher)
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=None)
    with pytest.raises(RollupBatchNotCommitted):
        await flush_model_usage_transactions(prisma, [_model_transaction()], n_retry_times=0)


@pytest.mark.asyncio
async def test_model_flush_unconfirmed_on_ledger_read_error() -> None:
    batcher: Final = _FakeBatcher(commit_error=httpx.ReadTimeout("connection lost"))
    prisma: Final = _prisma_with_batcher(batcher)
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(
        side_effect=httpx.ConnectError("db down")
    )
    with pytest.raises(RollupBatchUnconfirmed):
        await flush_model_usage_transactions(prisma, [_model_transaction()], n_retry_times=0)


@pytest.mark.asyncio
async def test_model_flush_p1017_settles_via_ledger() -> None:
    """A real P1017 (ConnectionClosed) with meta=null through handle_response_errors
    raises AttributeError, which goes through settlement (not caught by the DataError
    guard). When the ledger row is present, the batch committed."""
    batcher: Final = _FakeBatcher(commit_error=_p1017_engine_error())
    prisma_mock: Final = _prisma_with_batcher(batcher)
    prisma_mock.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=MagicMock())
    result: Final = await flush_model_usage_transactions(prisma_mock, [_model_transaction()], n_retry_times=0)
    assert result is None


@pytest.mark.asyncio
async def test_model_flush_p1017_absent_ledger_requeues() -> None:
    """A real P1017 with absent ledger row is requeued."""
    batcher: Final = _FakeBatcher(commit_error=_p1017_engine_error())
    prisma_mock: Final = _prisma_with_batcher(batcher)
    prisma_mock.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=None)
    with pytest.raises(RollupBatchNotCommitted):
        await flush_model_usage_transactions(prisma_mock, [_model_transaction()], n_retry_times=0)


@pytest.mark.asyncio
async def test_model_flush_malformed_reply_settles_via_ledger() -> None:
    """The malformed-reply AttributeError goes through settlement."""
    batcher: Final = _FakeBatcher(commit_error=_malformed_reply_error())
    prisma_mock: Final = _prisma_with_batcher(batcher)
    prisma_mock.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=MagicMock())
    result: Final = await flush_model_usage_transactions(prisma_mock, [_model_transaction()], n_retry_times=0)
    assert result is None


@pytest.mark.asyncio
async def test_model_flush_malformed_reply_absent_ledger_requeues() -> None:
    """When the malformed-reply error hits and the ledger row is absent, the batch is
    requeued."""
    batcher: Final = _FakeBatcher(commit_error=_malformed_reply_error())
    prisma_mock: Final = _prisma_with_batcher(batcher)
    prisma_mock.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=None)
    with pytest.raises(RollupBatchNotCommitted):
        await flush_model_usage_transactions(prisma_mock, [_model_transaction()], n_retry_times=0)

@pytest.mark.asyncio
async def test_model_flush_connect_error_still_retries() -> None:
    call_count: Final[list[int]] = [0]  # mutable-ok: test counter

    @asynccontextmanager
    async def _counting_batcher():
        call_count[0] += 1
        batcher: Final = _FakeBatcher()
        if call_count[0] == 1:
            raise httpx.ConnectError("refused")
        async with batcher as b:
            yield b

    prisma: Final = MagicMock()
    prisma.db.batch_ = _counting_batcher
    with patch("litellm.proxy.db.model_usage_rollup.asyncio.sleep", new_callable=AsyncMock):
        await flush_model_usage_transactions(prisma, [_model_transaction()], n_retry_times=1)
    assert call_count[0] == 2


# --- tool usage flush with ledger ---


@pytest.mark.asyncio
async def test_tool_flush_writes_ledger_via_execute_raw() -> None:
    batcher: Final = _FakeBatcher()
    prisma: Final = _prisma_with_batcher(batcher)
    repo_mock: Final = MagicMock()
    repo_mock.table.create_many = AsyncMock()
    with patch("litellm.proxy.db.spend_log_tool_index.SpendLogToolIndexRepository", return_value=repo_mock):
        await flush_tool_usage_transactions(prisma, [_tool_transaction()], n_retry_times=0)
    ledger_inserts: Final = [c for c in batcher.execute_raw_calls if "LiteLLM_RollupBatchLedger" in c[0]]
    assert len(ledger_inserts) == 1


@pytest.mark.asyncio
async def test_tool_flush_returns_on_committed_ambiguous_error() -> None:
    batcher: Final = _FakeBatcher(commit_error=httpx.ReadTimeout("engine reply timeout"))
    prisma: Final = _prisma_with_batcher(batcher)
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=MagicMock())
    repo_mock: Final = MagicMock()
    repo_mock.table.create_many = AsyncMock()
    with patch("litellm.proxy.db.spend_log_tool_index.SpendLogToolIndexRepository", return_value=repo_mock):
        result: Final = await flush_tool_usage_transactions(prisma, [_tool_transaction()], n_retry_times=0)
    assert result is None


@pytest.mark.asyncio
async def test_tool_flush_raises_not_committed_on_absent_ledger() -> None:
    batcher: Final = _FakeBatcher(commit_error=httpx.ReadTimeout("engine reply timeout"))
    prisma: Final = _prisma_with_batcher(batcher)
    prisma.db.litellm_rollupbatchledger.find_unique = AsyncMock(return_value=None)
    repo_mock: Final = MagicMock()
    repo_mock.table.create_many = AsyncMock()
    with patch("litellm.proxy.db.spend_log_tool_index.SpendLogToolIndexRepository", return_value=repo_mock):
        with pytest.raises(RollupBatchNotCommitted):
            await flush_tool_usage_transactions(prisma, [_tool_transaction()], n_retry_times=0)


# --- _rollup_batch_never_applied ---


def test_rollup_batch_never_applied_recognizes_not_committed() -> None:
    from litellm.proxy.utils import _rollup_batch_never_applied

    err: Final = RollupBatchNotCommitted("test")
    assert _rollup_batch_never_applied(err) is True


def test_rollup_batch_never_applied_does_not_recognize_unconfirmed() -> None:
    from litellm.proxy.utils import _rollup_batch_never_applied

    err: Final = RollupBatchUnconfirmed("test")
    assert _rollup_batch_never_applied(err) is False


def test_rollup_batch_never_applied_rejects_generic_error() -> None:
    from litellm.proxy.utils import _rollup_batch_never_applied

    err: Final = RuntimeError("something else")
    assert _rollup_batch_never_applied(err) is False
