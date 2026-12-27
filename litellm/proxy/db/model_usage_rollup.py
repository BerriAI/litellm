from __future__ import annotations

import asyncio
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    MODEL_INSIGHTS_DEFAULT_TASK,
    MODEL_INSIGHTS_TASK_TAG_PREFIX,
)
from litellm.proxy._types import DB_RETRY_SAFE_ERROR_TYPES, SpendLogsPayload
from litellm.proxy.db.exception_handler import db_write_never_sent
from litellm.proxy.db.model_insights_tasks import load_model_insight_tasks
from litellm.proxy.db.rollup_lock_timeout import apply_rollup_lock_timeout
from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions
from litellm.types.utils import BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

_WRITE_ERRORS: Final = (*DB_RETRY_SAFE_ERROR_TYPES, database_transactions.QueryFailure)
_METADATA: Final = TypeAdapter(dict[str, object])
_TAGS: Final = TypeAdapter(list[object])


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


def _sort_key(transaction: ModelUsageTransaction) -> tuple[str, str, str, str, str]:
    key: Final = transaction.key
    return (key.date, key.model_group, key.model, key.custom_llm_provider, key.task_type)


async def flush_model_usage_transactions(
    prisma_client: PrismaClient,
    transactions: Sequence[ModelUsageTransaction],
    n_retry_times: int = 3,
) -> None:
    if not transactions:
        return
    ordered: Final = sorted(transactions, key=_sort_key)
    for attempt in range(n_retry_times + 1):
        try:
            async with database_transactions.transaction(prisma_client, timeout_ms=60000) as tx:
                await apply_rollup_lock_timeout(tx)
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
                    await write_model_usage(
                        tx,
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
        except _WRITE_ERRORS as error:
            if attempt >= n_retry_times or not db_write_never_sent(error):
                raise
            await asyncio.sleep(2.0**attempt + random.uniform(0, 1))


async def write_model_usage(
    tx: database_transactions.QueryTransaction, key_fields: Mapping[str, str], increments: Mapping[str, int | float]
) -> None:
    await database_rows.DailyModelUsageRowsRepository(tx).increment_usage(
        key_fields["date"],
        key_fields["model_group"],
        key_fields["model"],
        key_fields["custom_llm_provider"],
        key_fields["task_type"],
        increments["spend"],
        int(increments["prompt_tokens"]),
        int(increments["completion_tokens"]),
        int(increments["request_count"]),
        int(increments["successful_requests"]),
        int(increments["failed_requests"]),
        int(increments["total_response_time_ms"]),
        int(increments["timed_requests"]),
    )
