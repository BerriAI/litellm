"""
Functions to create audit logs for LiteLLM Proxy
"""

import asyncio
import contextlib
import functools
import json
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import Context, copy_context
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from itertools import accumulate, chain, takewhile
from typing import TYPE_CHECKING, Final, TypeVar
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

import litellm
from litellm._internal_context import request_parent_otel_span_in, service_call_for
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import (
    AUDIT_ACTIONS,
    LiteLLM_AuditLogs,
    LitellmTableNames,
    UserAPIKeyAuth,
)
from litellm.repositories.table_repositories import AuditLogRepository, NewAuditLog
from litellm.rust_bridge._rust import RustDatabaseFailure
from litellm.types.utils import StandardAuditLogPayload

if TYPE_CHECKING:
    from litellm.integrations.s3_v2 import S3Logger

_audit_log_callback_cache: Final[dict[str, "CustomLogger | S3Logger"]] = {}
ALLOW_LITELLM_CHANGED_BY_HEADER_METADATA_KEY: Final = "allow_litellm_changed_by_header"
_AUDIT_JSON: Final = TypeAdapter(JsonValue)
_AUDIT_WRITE_RETRY_DELAYS_SECONDS: Final = (0.5, 1.0, 2.0, 4.0, 8.0, 8.0, 5.0)
_AUDIT_WRITE_RETRY_BUDGET_SECONDS: Final = 30.0
_AUDIT_WRITE_CALLER_WAIT_SECONDS: Final = 10.0
_MAX_PENDING_AUDIT_WRITES: Final = 10_000
_MAX_ROWS_PER_AUDIT_INSERT: Final = 1_000
_AUDIT_DATABASE_CALLBACK_NAME: Final = "audit_log_database"
_AUDIT_LOG_PRIMARY_KEY: Final = "LiteLLM_AuditLog_pkey"


class AuditBacklogFull(Exception):
    """Too many audit writes are already waiting on the database to hold another one in memory."""


class _AuditValues(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    updated_values: str | None = None


def with_audit_actor(record: LiteLLM_AuditLogs, auth: UserAPIKeyAuth) -> LiteLLM_AuditLogs:
    if auth.impersonated_by is None:
        return record
    updated_values: Final = _AuditValues.model_validate(record).updated_values
    values: Final = _AUDIT_JSON.validate_json(updated_values) if updated_values is not None else {}
    return record.model_copy(
        update={
            "changed_by": auth.user_id,
            "changed_by_api_key": auth.token,
            "updated_values": json.dumps(
                {
                    **(values if isinstance(values, dict) else {"value": values}),
                    "_litellm_impersonation": {"impersonated_by": auth.impersonated_by, "subject": auth.user_id},
                }
            ),
        }
    )


def is_audit_logging_enabled(store_audit_logs: bool | None = None) -> bool:
    from litellm.secret_managers.main import get_secret_bool

    configured_value: Final[bool | None] = litellm.store_audit_logs if store_audit_logs is None else store_audit_logs
    if configured_value is not None:
        return configured_value

    environment_value: Final[bool | None] = get_secret_bool("LITELLM_STORE_AUDIT_LOGS")
    if environment_value is not None:
        return environment_value

    from litellm.proxy.proxy_server import premium_user

    return premium_user is True


def _allows_litellm_changed_by_header(user_api_key_dict: UserAPIKeyAuth) -> bool:
    for admin_metadata in (user_api_key_dict.metadata, user_api_key_dict.team_metadata):
        if (
            isinstance(admin_metadata, dict)
            and admin_metadata.get(ALLOW_LITELLM_CHANGED_BY_HEADER_METADATA_KEY) is True
        ):
            return True
    return False


def role_author(caller: UserAPIKeyAuth) -> str | None:
    """Who a write made through a role is recorded as. None for a caller who is not acting through one."""
    if not caller.role_permissions:
        return None
    return caller.user_id or caller.team_id or f"key:{caller.key_alias or caller.key_id or 'unnamed'}"


def get_audit_log_changed_by(
    *,
    litellm_changed_by: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str | None,
) -> str | None:
    if litellm_changed_by and _allows_litellm_changed_by_header(user_api_key_dict):
        return litellm_changed_by
    return user_api_key_dict.user_id or litellm_proxy_admin_name


def _resolve_audit_log_callback(name: str) -> "CustomLogger | S3Logger | None":
    """Resolve a string callback name to a CustomLogger instance, with caching.

    For "s3_v2" with `litellm.s3_audit_callback_params` set, constructs a
    dedicated `S3Logger` so audit logs can target a different bucket than the
    normal-log singleton served by `_init_custom_logger_compatible_class`.
    """
    if name in _audit_log_callback_cache:
        return _audit_log_callback_cache[name]

    instance: CustomLogger | S3Logger | None
    audit_params: Final[Mapping[str, object] | None] = getattr(litellm, "s3_audit_callback_params", None)
    if name == "s3_v2" and audit_params is not None:
        from litellm.integrations import s3_v2

        instance = s3_v2.S3Logger(s3_callback_params_override=audit_params)
    else:
        from litellm.litellm_core_utils.litellm_logging import (
            _init_custom_logger_compatible_class,
        )

        instance = _init_custom_logger_compatible_class(
            logging_integration=name,
            internal_usage_cache=None,
            llm_router=None,
        )

    if instance is not None:
        _audit_log_callback_cache[name] = instance
    return instance


def known_audit_log_callback_names() -> tuple[str, ...]:
    return tuple(
        litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownArgumentType]  # untyped List of the callback Literal's args, no public alias
    )


def active_audit_log_callbacks() -> tuple[object, ...]:
    return (*litellm.audit_log_callbacks, *_audit_log_callback_cache.values())


def reset_audit_log_callback_cache() -> None:
    """Clear cached audit-log callback instances. Call on config reload."""
    _audit_log_callback_cache.clear()


def _build_audit_log_payload(
    request_data: LiteLLM_AuditLogs,
) -> StandardAuditLogPayload:
    """Convert LiteLLM_AuditLogs to StandardAuditLogPayload for callback dispatch."""
    updated_at = ""
    if request_data.updated_at is not None:
        updated_at = request_data.updated_at.isoformat()

    table_name_str: Final[str] = (
        request_data.table_name.value
        if isinstance(request_data.table_name, LitellmTableNames)
        else str(request_data.table_name)
    )

    return StandardAuditLogPayload(
        id=request_data.id,
        updated_at=updated_at,
        changed_by=request_data.changed_by or "",
        changed_by_api_key=request_data.changed_by_api_key or "",
        action=request_data.action,
        table_name=table_name_str,
        object_id=request_data.object_id,
        before_value=request_data.before_value,
        updated_values=request_data.updated_values,
    )


def _audit_log_task_done_callback(task: asyncio.Task[object]) -> None:
    """Log exceptions from audit log callback tasks so they don't slip through silently."""
    try:
        exc: Final = task.exception()
    except asyncio.CancelledError:
        return
    if exc is not None:
        verbose_proxy_logger.error("Audit log callback task failed: %s", exc, exc_info=exc)


_T = TypeVar("_T")


class AuditTaskRegistry:
    __slots__ = (
        "_database_unavailable_at",
        "_drain_signals",
        "_pending_tasks",
        "_queued_writes",
        "_retry_locks",
        "_write_locks",
        "_write_slots",
    )

    def __init__(self) -> None:
        self._pending_tasks: Final[set[asyncio.Task[object]]] = set()  # mutable-ok: background task tracking
        self._retry_locks: Final[WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]] = WeakKeyDictionary()
        self._write_locks: Final[WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]] = WeakKeyDictionary()
        self._write_slots: Final[WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]] = WeakKeyDictionary()
        self._queued_writes: Final[WeakKeyDictionary[asyncio.AbstractEventLoop, _AuditWriteQueue]] = WeakKeyDictionary()
        self._drain_signals: Final[WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Event]] = WeakKeyDictionary()
        self._database_unavailable_at: Final[WeakKeyDictionary[asyncio.AbstractEventLoop, float]] = WeakKeyDictionary()

    def retry_lock(self) -> asyncio.Lock:
        return self._retry_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())

    def write_lock(self) -> asyncio.Lock:
        """Held by every audit insert, so a stuck audit table keeps one Rust pool connection and not those auth needs."""
        return self._write_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())

    def write_slots(self) -> asyncio.Semaphore:
        """One slot per audit write whose first attempt has not finished, so a stuck table holds a bounded backlog."""
        return self._write_slots.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(_MAX_PENDING_AUDIT_WRITES))

    def queued_writes(self) -> "_AuditWriteQueue":
        return self._queued_writes.setdefault(asyncio.get_running_loop(), _AuditWriteQueue())

    def database_unavailable_since(self, moment: float) -> bool:
        unavailable_at: Final = self._database_unavailable_at.get(asyncio.get_running_loop())
        return unavailable_at is not None and unavailable_at >= moment

    def end_retry_attempt(self, attempt: asyncio.Task[Exception | None]) -> None:
        self.retry_lock().release()
        failure: Final = None if attempt.cancelled() else attempt.result()
        if not (isinstance(failure, RustDatabaseFailure) and failure.unavailable):
            return
        loop: Final = asyncio.get_running_loop()
        self._database_unavailable_at[loop] = loop.time()

    def _drain_signal(self) -> asyncio.Event:
        return self._drain_signals.setdefault(asyncio.get_running_loop(), asyncio.Event())

    def draining(self) -> bool:
        return self._drain_signal().is_set()

    async def wait_unless_draining(self, seconds: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._drain_signal().wait(), timeout=max(seconds, 0.0))

    def track(self, task: asyncio.Task[_T]) -> asyncio.Task[_T]:
        if task.done() or task in self._pending_tasks:
            return task
        self._pending_tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    def _on_task_done(self, task: asyncio.Task[object]) -> None:
        self._pending_tasks.discard(task)
        _audit_log_task_done_callback(task)

    async def drain(self, timeout: float = 5.0) -> None:
        signal: Final = self._drain_signal()
        signal.set()
        try:
            await self._wait_for_pending_tasks(timeout)
        finally:
            signal.clear()

    async def _wait_for_pending_tasks(self, timeout: float) -> None:
        loop: Final = asyncio.get_running_loop()
        deadline: Final = loop.time() + timeout
        while self._pending_tasks:
            _, pending = await asyncio.wait(tuple(self._pending_tasks), timeout=max(deadline - loop.time(), 0))
            if pending:
                self._pending_tasks.difference_update(pending)
                verbose_proxy_logger.warning(
                    "Timed out draining %d audit tasks on shutdown, dropping: %s",
                    len(pending),
                    ", ".join(sorted(task.get_name() for task in pending)),
                )
                return


_audit_task_registry: Final = AuditTaskRegistry()


def track_audit_task(task: asyncio.Task[_T]) -> asyncio.Task[_T]:
    return _audit_task_registry.track(task)


async def drain_audit_tasks(timeout: float = 5.0) -> None:
    await _audit_task_registry.drain(timeout=timeout)


def _audit_row_label(request_data: LiteLLM_AuditLogs) -> str:
    return f"{request_data.action} {request_data.table_name.value} {request_data.object_id}"


def _audit_task_name(request_data: LiteLLM_AuditLogs, destination: str) -> str:
    return f"{_audit_row_label(request_data)} to {destination}"


async def _dispatch_audit_log_to_callbacks(
    request_data: LiteLLM_AuditLogs,
) -> None:
    """Dispatch audit log to all registered audit_log_callbacks."""
    if not litellm.audit_log_callbacks:
        return

    payload: Final = _build_audit_log_payload(request_data)

    for callback in litellm.audit_log_callbacks:
        try:
            resolved: CustomLogger | S3Logger | None = callback if isinstance(callback, CustomLogger) else None
            if isinstance(callback, str):
                resolved = _resolve_audit_log_callback(callback)
                if resolved is None:
                    verbose_proxy_logger.warning("Could not resolve audit log callback: %s", callback)
                    continue

            if resolved is not None:
                track_audit_task(
                    asyncio.create_task(
                        resolved.async_log_audit_log_event(payload),
                        name=_audit_task_name(request_data, type(resolved).__name__),
                    )
                )
        except Exception as e:
            verbose_proxy_logger.error("Failed dispatching audit log to callback: %s", e)


async def create_object_audit_log(
    object_id: str,
    action: AUDIT_ACTIONS,
    litellm_changed_by: str | None,
    user_api_key_dict: UserAPIKeyAuth,
    litellm_proxy_admin_name: str | None,
    table_name: LitellmTableNames,
    before_value: str | None = None,
    after_value: str | None = None,
):
    """
    Create an audit log for an internal user.

    Parameters:
    - user_id: str - The id of the user to create the audit log for.
    - action: AUDIT_ACTIONS - The action to create the audit log for.
    - user_row: LiteLLM_UserTable - The user row to create the audit log for.
    - litellm_changed_by: Optional[str] - The user id of the user who is changing the user.
    - user_api_key_dict: UserAPIKeyAuth - The user api key dictionary.
    - litellm_proxy_admin_name: Optional[str] - The name of the proxy admin.
    """
    if not is_audit_logging_enabled():
        return

    _changed_by: Final = get_audit_log_changed_by(
        litellm_changed_by=litellm_changed_by,
        user_api_key_dict=user_api_key_dict,
        litellm_proxy_admin_name=litellm_proxy_admin_name,
    )

    await create_audit_log_for_update(
        request_data=with_audit_actor(
            LiteLLM_AuditLogs(
                id=str(uuid.uuid4()),
                updated_at=datetime.now(timezone.utc),
                changed_by=_changed_by,
                changed_by_api_key=user_api_key_dict.api_key,
                table_name=table_name,
                object_id=object_id,
                action=action,
                updated_values=after_value,
                before_value=before_value,
            ),
            user_api_key_dict,
        )
    )


@dataclass(frozen=True, slots=True)
class _AuditWrite:
    insert: Callable[[], Awaitable[object]]
    rows: tuple[LiteLLM_AuditLogs, ...]
    prisma_client: object


def _audit_write_label(write: _AuditWrite) -> str:
    return _audit_row_label(write.rows[0]) if len(write.rows) == 1 else f"{len(write.rows)} audit logs"


@dataclass(frozen=True, slots=True)
class _QueuedAuditWrite:
    write: _AuditWrite
    outcome: asyncio.Future[Exception | None]
    request: Context
    may_be_stored: bool = False


def _requests_with_own_trace(queued: tuple[_QueuedAuditWrite, ...]) -> tuple[Context, ...]:
    return tuple({id(request_parent_otel_span_in(entry.request)): entry.request for entry in queued}.values())


async def _insert_failure(
    insert: Callable[[], Awaitable[object]], queued: tuple[_QueuedAuditWrite, ...]
) -> Exception | None:
    """Runs the insert that stores these writes, showing it in the trace of every request that made one of them."""
    try:
        with service_call_for(_requests_with_own_trace(queued)):
            await insert()
    except Exception as e:
        return e
    return None


class _AuditWriteQueue:
    """Audit writes waiting for their turn at the database, oldest first."""

    __slots__ = ("_entries", "_last_insert_can_be_retried")

    def __init__(self) -> None:
        self._entries: Final[deque[_QueuedAuditWrite]] = deque()  # mutable-ok: writes join and leave as they are stored
        self._last_insert_can_be_retried = False

    def add(self, entry: _QueuedAuditWrite) -> None:
        self._entries.append(entry)

    def put_back(self, entries: Sequence[_QueuedAuditWrite]) -> None:
        self._entries.extendleft(reversed(entries))

    def record_insert(self, failure: Exception | None) -> Exception | None:
        self._last_insert_can_be_retried = failure is not None and _is_retryable_audit_failure(failure)
        return failure

    def take_next(self) -> tuple[_QueuedAuditWrite, ...]:
        """The oldest write plus those right behind it that fit in one insert.

        While the database is failing only the oldest is taken, so a failed insert uses up one write's attempt."""
        if self._last_insert_can_be_retried:
            return (self._entries.popleft(),)
        row_totals: Final = accumulate(len(entry.write.rows) for entry in self._entries)
        fitting: Final = sum(1 for _ in takewhile(lambda total: total <= _MAX_ROWS_PER_AUDIT_INSERT, row_totals))
        return tuple(self._entries.popleft() for _ in range(max(fitting, 1)))


def _failure_of_queued_insert(entry: _QueuedAuditWrite, failure: Exception | None) -> Exception | None:
    """A write whose grouped insert failed after the database saved it is stored, not rejected as a duplicate."""
    if failure is not None and entry.may_be_stored and _is_stored_by_an_earlier_attempt(failure):
        return None
    return failure


async def _insert_queued_audit_writes(queue: _AuditWriteQueue, queued: tuple[_QueuedAuditWrite, ...]) -> None:
    """Stores the writes that queued up behind the last insert in one statement, not one round trip per row."""
    try:
        if len(queued) > 1:
            rows: Final = tuple(chain.from_iterable(entry.write.rows for entry in queued))
            failure: Final = queue.record_insert(
                await _insert_failure(lambda: _insert_audit_log_batch(queued[0].write.prisma_client, rows), queued)
            )
            if failure is None:
                for entry in queued:
                    entry.outcome.set_result(None)
                return
            if _is_retryable_audit_failure(failure):
                queued[0].outcome.set_result(failure)
                return
        for entry in queued:
            entry.outcome.set_result(
                _failure_of_queued_insert(
                    entry, queue.record_insert(await _insert_failure(entry.write.insert, (entry,)))
                )
            )
    finally:
        queue.put_back(tuple(replace(entry, may_be_stored=True) for entry in queued if not entry.outcome.done()))


async def _attempt_audit_write(write: _AuditWrite) -> Exception | None:
    queue: Final = _audit_task_registry.queued_writes()
    queued: Final = _QueuedAuditWrite(write, asyncio.get_running_loop().create_future(), copy_context())
    queue.add(queued)
    async with _audit_task_registry.write_lock():
        while not queued.outcome.done():
            await _insert_queued_audit_writes(queue, queue.take_next())
    return queued.outcome.result()


def _is_retryable_audit_failure(failure: Exception) -> bool:
    return isinstance(failure, RustDatabaseFailure) and (failure.unavailable or failure.requeue_safe)


def _is_stored_by_an_earlier_attempt(failure: Exception) -> bool:
    return (
        isinstance(failure, RustDatabaseFailure)
        and failure.kind == "data_rejected"
        and _AUDIT_LOG_PRIMARY_KEY in str(failure)
    )


def _report_failed_audit_write(write: _AuditWrite, failure: Exception) -> None:
    reporter: Final = CustomLogger()
    for row in write.rows:
        verbose_proxy_logger.error("Failed Creating audit log for %s: %s", _audit_row_label(row), failure)
        reporter.handle_callback_failure(callback_name=_AUDIT_DATABASE_CALLBACK_NAME)


def _seconds_left(deadline: float) -> float:
    return deadline - asyncio.get_running_loop().time()


def _report_audit_write_stored_late(write: _AuditWrite, attempt: asyncio.Task[Exception | None]) -> None:
    if attempt.cancelled() or attempt.result() is not None:
        return
    for row in write.rows:
        verbose_proxy_logger.warning(
            "Audit log for %s was stored after its retry limit, so it was counted as lost but is saved",
            _audit_row_label(row),
        )


async def _attempt_audit_retry(write: _AuditWrite, failure: Exception, deadline: float) -> Exception | None:
    queued_at: Final = asyncio.get_running_loop().time()
    lock: Final = _audit_task_registry.retry_lock()
    try:
        await asyncio.wait_for(lock.acquire(), timeout=max(_seconds_left(deadline), 0.0))
    except asyncio.TimeoutError:
        return failure
    if _seconds_left(deadline) <= 0 or _audit_task_registry.database_unavailable_since(queued_at):
        lock.release()
        return failure
    attempt: Final = track_audit_task(
        asyncio.create_task(_attempt_audit_write(write), name=f"attempt of {_audit_write_label(write)} to the database")
    )
    attempt.add_done_callback(_audit_task_registry.end_retry_attempt)
    try:
        return await asyncio.wait_for(asyncio.shield(attempt), timeout=_seconds_left(deadline))
    except asyncio.TimeoutError:
        attempt.add_done_callback(functools.partial(_report_audit_write_stored_late, write))
        return failure


async def _retry_audit_write(
    write: _AuditWrite, failure: Exception, delays: tuple[float, ...], deadline: float
) -> None:
    if not delays or not _is_retryable_audit_failure(failure):
        _report_failed_audit_write(write, failure)
        return
    await _audit_task_registry.wait_unless_draining(min(delays[0], deadline - asyncio.get_running_loop().time()))
    next_failure: Final = await _attempt_audit_retry(write, failure, deadline)
    if next_failure is None or _is_stored_by_an_earlier_attempt(next_failure):
        return
    await _retry_audit_write(write, next_failure, () if _audit_task_registry.draining() else delays[1:], deadline)


async def _first_audit_attempt(write: _AuditWrite) -> Exception | None:
    try:
        return await _attempt_audit_write(write)
    finally:
        _audit_task_registry.write_slots().release()


async def _insert_audit_logs(write: _AuditWrite) -> None:
    failure: Final = await _first_audit_attempt(write)
    if failure is None:
        return
    if not _is_retryable_audit_failure(failure):
        _report_failed_audit_write(write, failure)
        return
    verbose_proxy_logger.warning(
        "Audit log write for %s failed, retrying in the background: %s", _audit_write_label(write), failure
    )
    deadline: Final = asyncio.get_running_loop().time() + _AUDIT_WRITE_RETRY_BUDGET_SECONDS
    track_audit_task(
        asyncio.create_task(
            _retry_audit_write(write, failure, _AUDIT_WRITE_RETRY_DELAYS_SECONDS, deadline),
            name=f"retry of {_audit_write_label(write)} to the database",
        )
    )


def _json_encoded(request_data: LiteLLM_AuditLogs) -> LiteLLM_AuditLogs:
    values: Final = (("updated_values", request_data.updated_values), ("before_value", request_data.before_value))
    return request_data.model_copy(
        update={field: json.dumps(value) for field, value in values if isinstance(value, dict)}
    )


class _AuditLogColumns(BaseModel):
    """An audit log's columns read off `LiteLLM_AuditLogs`, whose actor and two values are loosely typed."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: str
    updated_at: datetime
    changed_by: str | None = None
    changed_by_api_key: str | None = None
    action: str
    table_name: LitellmTableNames
    object_id: str
    before_value: object = None
    updated_values: object = None


def _json_text(column: str, value: object) -> str | None:
    """The column's value as the JSON text the database parses. Only text is accepted, as it was by Prisma."""
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"audit log {column} must be JSON text, got {type(value).__name__}")


def _audit_log_row(encoded: LiteLLM_AuditLogs) -> NewAuditLog:
    columns: Final = _AuditLogColumns.model_validate(encoded)
    return NewAuditLog(
        id=columns.id,
        updated_at=columns.updated_at,
        changed_by=columns.changed_by,
        changed_by_api_key=columns.changed_by_api_key,
        action=columns.action,
        table_name=columns.table_name.value,
        object_id=columns.object_id,
        before_value=_json_text("before_value", columns.before_value),
        updated_values=_json_text("updated_values", columns.updated_values),
    )


async def _insert_audit_log(prisma_client: object, encoded: LiteLLM_AuditLogs) -> None:
    await AuditLogRepository(prisma_client).insert(_audit_log_row(encoded))


async def _insert_audit_log_batch(prisma_client: object, encoded: Sequence[LiteLLM_AuditLogs]) -> None:
    await AuditLogRepository(prisma_client).insert_many(tuple(_audit_log_row(row) for row in encoded))


async def _audit_write_slot(write: _AuditWrite) -> bool:
    """Takes a backlog slot without yielding when one is free, so the write is tracked before a shutdown drain can run."""
    slots: Final = _audit_task_registry.write_slots()
    if not slots.locked():
        return await slots.acquire()
    try:
        return await asyncio.wait_for(slots.acquire(), timeout=_AUDIT_WRITE_CALLER_WAIT_SECONDS)
    except asyncio.TimeoutError:
        _report_failed_audit_write(write, AuditBacklogFull(f"{_MAX_PENDING_AUDIT_WRITES} audit writes are waiting"))
        return False


async def _start_audit_write(write: _AuditWrite, name: str) -> None:
    """Starts the write and waits for it briefly. A write that finds the backlog full waits that long for room first."""
    loop: Final = asyncio.get_running_loop()
    deadline: Final = loop.time() + _AUDIT_WRITE_CALLER_WAIT_SECONDS
    if not await _audit_write_slot(write):
        return
    task: Final = track_audit_task(asyncio.create_task(_insert_audit_logs(write), name=name))
    await asyncio.wait((task,), timeout=max(deadline - loop.time(), 0.0))


async def create_audit_log_for_update(request_data: LiteLLM_AuditLogs):
    """
    Create an audit log for an object.
    """
    if not is_audit_logging_enabled():
        return

    from litellm.proxy.proxy_server import premium_user, prisma_client

    if premium_user is not True:
        return

    verbose_proxy_logger.debug("creating audit log for %s", request_data)
    encoded: Final = _json_encoded(request_data)

    # Dispatch to external audit log callbacks regardless of DB availability
    await _dispatch_audit_log_to_callbacks(encoded)

    if prisma_client is None:
        verbose_proxy_logger.error("prisma_client is None, cannot write audit log to DB")
        return

    await _start_audit_write(
        _AuditWrite(
            insert=lambda: _insert_audit_log(prisma_client, encoded), rows=(encoded,), prisma_client=prisma_client
        ),
        _audit_task_name(encoded, "the database"),
    )


async def create_audit_logs_for_updates(rows: Sequence[LiteLLM_AuditLogs]) -> None:
    """Create audit logs for many objects with one insert."""
    if not rows or not is_audit_logging_enabled():
        return

    from litellm.proxy.proxy_server import premium_user, prisma_client

    if premium_user is not True:
        return

    encoded: Final = tuple(_json_encoded(row) for row in rows)
    for row in encoded:
        await _dispatch_audit_log_to_callbacks(row)

    if prisma_client is None:
        verbose_proxy_logger.error("prisma_client is None, cannot write audit log to DB")
        return

    await _start_audit_write(
        _AuditWrite(
            insert=lambda: _insert_audit_log_batch(prisma_client, encoded), rows=encoded, prisma_client=prisma_client
        ),
        f"{len(encoded)} audit logs to the database",
    )
