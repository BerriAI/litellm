from __future__ import annotations

import asyncio
import uuid
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from types import TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    MODEL_INSIGHTS_DEFAULT_TASK,
    MODEL_INSIGHTS_TASK_TAG_PREFIX,
)
from litellm.proxy._types import DB_RETRY_SAFE_ERROR_TYPES, SpendLogsPayload
from litellm.proxy.db.model_insights_tasks import load_model_insight_tasks
from litellm.proxy.db.rollup_lock_timeout import ROLLUP_LOCK_TIMEOUT_SQL, rollup_lock_timeout_setting
from litellm.types.utils import BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_METADATA: Final = TypeAdapter(dict[str, object])
_TAGS: Final = TypeAdapter(list[object])


class _UpsertTable(Protocol):
    def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class ModelUsageBatch(Protocol):
    @property
    def litellm_dailymodelusage(self) -> _UpsertTable: ...

    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


class ModelUsageBatchManager(Protocol):
    async def __aenter__(self) -> ModelUsageBatch: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


@dataclass(frozen=True, slots=True)
class ModelUsageKey:
    date: str
    model_group: str
    model: str
    custom_llm_provider: str
    task_type: str


@dataclass(frozen=True, slots=True)
class ModelUsageTransaction:
    key: ModelUsageKey
    spend: float
    prompt_tokens: int
    completion_tokens: int
    successful: bool
    counts_as_request: bool = True
    duration_ms: int | None = None


def model_usage_task_type(request_tags: str) -> str:
    try:
        tags: Final = _TAGS.validate_json(request_tags)
    except ValidationError:
        return MODEL_INSIGHTS_DEFAULT_TASK
    return next(
        (
            task
            for tag in tags
            if isinstance(tag, str)
            and tag.startswith(MODEL_INSIGHTS_TASK_TAG_PREFIX)
            and (task := tag.removeprefix(MODEL_INSIGHTS_TASK_TAG_PREFIX)) in load_model_insight_tasks()
        ),
        MODEL_INSIGHTS_DEFAULT_TASK,
    )


def _internal_call_origin(metadata: str) -> object:
    try:
        decoded: Final = _METADATA.validate_json(metadata)
    except ValidationError:
        return None
    return decoded.get(INTERNAL_CALL_ORIGIN_METADATA_KEY)


def utc_date_from_start_time(start_time: datetime | str) -> str | None:
    try:
        parsed: Final = (
            datetime.fromisoformat(start_time.replace("Z", "+00:00")) if isinstance(start_time, str) else start_time
        )
    except ValueError:
        return None
    aware: Final = parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    return aware.astimezone(timezone.utc).date().isoformat()


def date_from_start_time(start_time: datetime | str) -> str | None:
    if isinstance(start_time, datetime):
        return start_time.date().isoformat()
    return start_time[:10] if len(start_time) >= 10 else None


def build_model_usage_transaction(payload: SpendLogsPayload) -> ModelUsageTransaction | None:
    date: Final = date_from_start_time(payload["startTime"])
    origin: Final = _internal_call_origin(payload["metadata"])
    if date is None or (origin and origin != BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN):
        return None
    model: Final = payload["model"] or "unknown"
    successful: Final = payload["status"] == "success"
    duration: Final = payload["request_duration_ms"]
    return ModelUsageTransaction(
        key=ModelUsageKey(
            date=date,
            model_group=payload["model_group"] or model,
            model=model,
            custom_llm_provider=payload["custom_llm_provider"] or "unknown",
            task_type=model_usage_task_type(payload["request_tags"]),
        ),
        spend=payload["spend"],
        prompt_tokens=payload["prompt_tokens"],
        completion_tokens=payload["completion_tokens"],
        successful=successful,
        counts_as_request=not origin,
        duration_ms=duration if not origin and successful and isinstance(duration, int) and duration >= 0 else None,
    )


def _model_usage_batch(prisma_client: PrismaClient) -> ModelUsageBatchManager:
    batch: Final[ModelUsageBatchManager] = prisma_client.db.batch_()
    return batch


def _sort_key(transaction: ModelUsageTransaction) -> tuple[str, str, str, str, str]:
    key: Final = transaction.key
    return (key.date, key.model_group, key.model, key.custom_llm_provider, key.task_type)


async def flush_model_usage_transactions(
    prisma_client: PrismaClient,
    transactions: Sequence[ModelUsageTransaction],
    n_retry_times: int = 3,
) -> None:
    """One upsert per rollup row for the whole drained batch, in a single transaction and in key order so
    concurrent pods take row locks in the same order. A ledger row written in the same transaction settles
    an unknown COMMIT outcome: if the row is present the batch committed and is not requeued."""
    if not transactions:
        return
    ordered: Final = sorted(transactions, key=_sort_key)
    for attempt in range(n_retry_times + 1):
        batch_id = str(uuid.uuid4())
        try:
            async with _model_usage_batch(prisma_client) as batcher:
                batcher.execute_raw(ROLLUP_LOCK_TIMEOUT_SQL, rollup_lock_timeout_setting())
                from litellm.proxy.db.rollup_commit import LEDGER_INSERT_SQL

                batcher.execute_raw(LEDGER_INSERT_SQL, batch_id)
                for key, grouped in groupby(ordered, key=lambda transaction: transaction.key):
                    entries = tuple(grouped)
                    spend = sum(entry.spend for entry in entries)
                    prompt_tokens = sum(entry.prompt_tokens for entry in entries)
                    completion_tokens = sum(entry.completion_tokens for entry in entries)
                    requests = tuple(entry for entry in entries if entry.counts_as_request)
                    successful = sum(1 for entry in requests if entry.successful)
                    failed = len(requests) - successful
                    durations = tuple(entry.duration_ms for entry in requests if entry.duration_ms is not None)
                    key_fields = {
                        "date": key.date,
                        "model_group": key.model_group,
                        "model": key.model,
                        "custom_llm_provider": key.custom_llm_provider,
                        "task_type": key.task_type,
                    }
                    queue_model_usage_upsert(
                        batcher,
                        key_fields,
                        {
                            "spend": spend,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "request_count": len(requests),
                            "successful_requests": successful,
                            "failed_requests": failed,
                            "total_response_time_ms": sum(durations),
                            "timed_requests": len(durations),
                        },
                    )
            return
        except DB_RETRY_SAFE_ERROR_TYPES:
            if attempt >= n_retry_times:
                raise
            await asyncio.sleep(2.0**attempt + random.uniform(0, 1))
        except Exception as flush_err:  # noqa: BLE001  # settles any ambiguous COMMIT via the ledger
            import prisma.errors

            from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler, db_write_never_sent
            from litellm.proxy.db.rollup_commit import settle_ambiguous_rollup

            if (
                db_write_never_sent(flush_err)
                or PrismaDBExceptionHandler.is_database_capacity_error(flush_err)
                or PrismaDBExceptionHandler.is_lock_timeout_error(flush_err)
                or isinstance(flush_err, prisma.errors.DataError)
            ):
                raise
            await settle_ambiguous_rollup(
                prisma_client, batch_id, "model usage", len(transactions), flush_err
            )
            return


def queue_model_usage_upsert(
    batcher: ModelUsageBatch, key_fields: Mapping[str, str], increments: Mapping[str, int | float]
) -> None:
    batcher.litellm_dailymodelusage.upsert(
        where={"date_model_group_model_custom_llm_provider_task_type": key_fields},
        data={
            "create": {**key_fields, **increments},
            "update": {name: {"increment": value} for name, value in increments.items()},
        },
    )
