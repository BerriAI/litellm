"""
Tool usage tracking for the dashboard.

At request time the spend writer builds one ToolUsageTransaction per request that
invoked tools (MCP namespaced tool name plus response tool_calls; declared-but-not-
invoked tools are excluded) and queues it on the prisma client. The spend-log flush
job drains the queue into LiteLLM_SpendLogToolIndex (per-request drill-down) and
LiteLLM_DailyToolSpend (the per-day rollup the Cost Optimization card reads). The
index rows are keyed on (request_id, tool_name) and written with skip_duplicates,
so they go out as bounded standalone statements; every rollup upsert stays in one
transaction, so a failed flush never leaves a partial rollup increment.
"""

from __future__ import annotations

import asyncio
import random
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain, groupby
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm._logging import verbose_proxy_logger
from litellm.constants import SPEND_LOG_WRITE_BATCH_MAX_BYTES, SPEND_LOG_WRITE_BATCH_MAX_ROWS, TOOL_NAME_MAX_UTF8_BYTES
from litellm.litellm_core_utils.tool_fields import full_names_by_sent_name, recorded_bridged_tools
from litellm.proxy._types import DB_RETRY_SAFE_ERROR_TYPES
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.rollup_lock_timeout import ROLLUP_LOCK_TIMEOUT_SQL, rollup_lock_timeout_setting
from litellm.proxy.db.spend_log_batching import spend_log_write_batches
from litellm.repositories.table_repositories import SpendLogToolIndexRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


@dataclass(frozen=True, slots=True)
class ToolUsageTransaction:
    request_id: str
    date: str
    start_time: datetime
    tool_names: tuple[str, ...]
    spend: float
    total_tokens: int


_NO_FULL_TOOL_NAMES: Final[Mapping[str, str]] = MappingProxyType({})


def logged_full_tool_names(call_kwargs: object) -> Mapping[str, str]:
    full_names: Final = full_names_by_sent_name(recorded_bridged_tools(call_kwargs))
    return full_names if full_names else _NO_FULL_TOOL_NAMES


def response_tool_call_names(
    completion_response: object, full_names: Mapping[str, str] = _NO_FULL_TOOL_NAMES
) -> tuple[str, ...]:
    """Tool names invoked in a completion response, in call order, for any response
    surface get_tool_calls_from_response understands (chat completions, Responses
    API output items, Anthropic Messages tool_use blocks), plus the MCP tools an
    auto-executed Responses API call ran. Reads every choice of an ``n>1`` chat
    response: each choice cost money and its tool calls ran."""
    if completion_response is None or isinstance(completion_response, Exception):
        return ()
    from litellm.litellm_core_utils.prompt_templates.factory import (
        get_tool_calls_from_response,
    )

    called_names: Final = (
        tool_call.get("name")
        for tool_call in get_tool_calls_from_response(completion_response, include_all_choices=True)
    )
    return tuple(
        full_names.get(stripped, stripped)
        for name in chain(
            _server_tool_call_names(completion_response),
            called_names,
            _auto_executed_mcp_tool_names(completion_response),
        )
        if isinstance(name, str) and (stripped := name.strip())
    )


def _server_tool_call_names(completion_response: object) -> tuple[str | None, ...]:
    from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
    from litellm.llms.anthropic.common_utils import anthropic_server_tool_call_params

    server_tool_calls: Final = chain.from_iterable(
        anthropic_server_tool_call_params(message_field(choice, "message"))
        for choice in parts_of(message_field(completion_response, "choices"))
    )
    return tuple(server_tool_call["function"].get("name") for server_tool_call in server_tool_calls)


class _ExecutedTool(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str | None = None


class _OutputText(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    text: str


class _ToolExecutionResults(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    type: Literal["tool_execution_results"]
    content: tuple[_OutputText, ...]


class _ResponsesApiOutput(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    output: tuple[object, ...]


_EXECUTED_TOOLS: Final = TypeAdapter(tuple[_ExecutedTool, ...])


def _auto_executed_mcp_tool_names(completion_response: object) -> tuple[str | None, ...]:
    try:
        response: Final = _ResponsesApiOutput.model_validate(completion_response)
    except ValidationError:
        return ()
    return tuple(chain.from_iterable(_executed_tool_names(item) for item in response.output))


def _executed_tool_names(output_item: object) -> tuple[str | None, ...]:
    try:
        results: Final = _ToolExecutionResults.model_validate(output_item)
        executed: Final = tuple(
            chain.from_iterable(_EXECUTED_TOOLS.validate_json(content.text) for content in results.content)
        )
    except ValidationError:
        return ()
    return tuple(tool.name for tool in executed)


def tool_name_fits_index(tool_name: object, key_alias: str | None) -> bool:
    if not isinstance(tool_name, str) or not tool_name:
        return False
    try:
        if len(tool_name.encode("utf-8")) <= TOOL_NAME_MAX_UTF8_BYTES:
            return True
    except UnicodeEncodeError:
        pass
    verbose_proxy_logger.warning(
        "Skipping tool name that is not valid UTF-8 within %d bytes for key alias %r",
        TOOL_NAME_MAX_UTF8_BYTES,
        key_alias,
    )
    return False


def build_tool_usage_transaction(
    request_id: str,
    start_time_iso: str,
    mcp_namespaced_tool_name: str | None,
    spend: float,
    total_tokens: int,
    completion_response: object,
    realtime_tool_calls: object = None,
    full_names: Mapping[str, str] = _NO_FULL_TOOL_NAMES,
    *,
    key_alias: str | None = None,
) -> ToolUsageTransaction | None:
    """None when the request invoked no tools. Realtime sessions carry invoked
    tools in kwargs["realtime_tool_calls"] (OpenAI tool_calls shape) rather than
    on a response object, so they are normalized through the same owner by
    wrapping them in the chat-completion shape. Date derivation must match the
    daily spend writer's ``startTime.split("T")[0]`` so rollup rows land in the
    same UTC day bucket as LiteLLM_DailyUserSpend."""
    mcp_names: Final = (
        (mcp_namespaced_tool_name.strip(),) if mcp_namespaced_tool_name and mcp_namespaced_tool_name.strip() else ()
    )
    realtime_names: Final = (
        response_tool_call_names({"choices": [{"message": {"tool_calls": realtime_tool_calls}}]})
        if realtime_tool_calls
        else ()
    )
    tool_names: Final = tuple(
        name
        for name in dict.fromkeys(
            mcp_names + response_tool_call_names(completion_response, full_names) + realtime_names
        )
        if tool_name_fits_index(name, key_alias)
    )
    if not tool_names:
        return None
    try:
        start_time: Final = datetime.fromisoformat(start_time_iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ToolUsageTransaction(
        request_id=request_id,
        date=start_time_iso.split("T")[0],
        start_time=start_time if start_time.tzinfo else start_time.replace(tzinfo=timezone.utc),
        tool_names=tool_names,
        spend=spend,
        total_tokens=total_tokens,
    )


class _ToolRollupTable(Protocol):
    def upsert(self, *, where: Mapping[str, object], data: Mapping[str, object]) -> None: ...


class _ToolRollupBatch(Protocol):
    @property
    def litellm_dailytoolspend(self) -> _ToolRollupTable: ...

    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


class _ToolRollupBatchManager(Protocol):
    async def __aenter__(self) -> _ToolRollupBatch: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool | None: ...


def _tool_rollup_batch(prisma_client: PrismaClient) -> _ToolRollupBatchManager:
    batch: Final[_ToolRollupBatchManager] = prisma_client.db.batch_()
    return batch


async def flush_tool_usage_transactions(
    prisma_client: PrismaClient,
    transactions: Sequence[ToolUsageTransaction],
    n_retry_times: int = 3,
) -> None:
    """Write the index rows as bounded standalone statements, then every rollup
    upsert for the drained queue batch in one transaction. A ledger row written
    in the same transaction settles an unknown COMMIT outcome: if the row is
    present the batch committed and is not requeued."""
    if not transactions:
        return

    index_rows: Final = [
        {"request_id": txn.request_id, "tool_name": tool_name, "start_time": txn.start_time}
        for txn in transactions
        for tool_name in txn.tool_names
    ]
    per_tool_day: Final = sorted(
        ((txn.date, tool_name, txn.spend, txn.total_tokens) for txn in transactions for tool_name in txn.tool_names),
        key=lambda entry: (entry[0], entry[1]),
    )

    index_table: Final = SpendLogToolIndexRepository(prisma_client).table
    for attempt in range(n_retry_times + 1):
        batch_id = str(uuid.uuid4())
        try:
            for statement_rows in spend_log_write_batches(
                index_rows, SPEND_LOG_WRITE_BATCH_MAX_BYTES, SPEND_LOG_WRITE_BATCH_MAX_ROWS
            ):
                async with db_span("index_spend_log_tools", "LiteLLM_SpendLogToolIndex"):
                    await index_table.create_many(data=statement_rows, skip_duplicates=True)
            try:
                async with (
                    db_span("commit_daily_tool_spend", "LiteLLM_DailyToolSpend"),
                    _tool_rollup_batch(prisma_client) as batcher,
                ):
                    batcher.execute_raw(ROLLUP_LOCK_TIMEOUT_SQL, rollup_lock_timeout_setting())
                    from litellm.proxy.db.rollup_commit import LEDGER_INSERT_SQL

                    batcher.execute_raw(LEDGER_INSERT_SQL, batch_id)
                    for (date_key, tool_name), grouped in groupby(
                        per_tool_day, key=lambda entry: (entry[0], entry[1])
                    ):
                        entries = tuple(grouped)
                        spend = sum(entry[2] for entry in entries)
                        total_tokens = sum(entry[3] for entry in entries)
                        batcher.litellm_dailytoolspend.upsert(
                            where={"date_tool_name": {"date": date_key, "tool_name": tool_name}},
                            data={
                                "create": {
                                    "date": date_key,
                                    "tool_name": tool_name,
                                    "spend": spend,
                                    "total_tokens": total_tokens,
                                    "request_count": len(entries),
                                },
                                "update": {
                                    "spend": {"increment": spend},
                                    "total_tokens": {"increment": total_tokens},
                                    "request_count": {"increment": len(entries)},
                                },
                            },
                        )
            except DB_RETRY_SAFE_ERROR_TYPES:
                raise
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
                    prisma_client, batch_id, "tool usage", len(transactions), flush_err
                )
                return
            return
        except DB_RETRY_SAFE_ERROR_TYPES:
            if attempt >= n_retry_times:
                raise
            await asyncio.sleep(2.0**attempt + random.uniform(0, 1))
