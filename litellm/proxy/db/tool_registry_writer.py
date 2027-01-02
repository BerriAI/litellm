"""
DB helpers for LiteLLM_ToolTable — the global tool registry.

Tools are auto-discovered from LLM responses and upserted here.
Admins use the management endpoints to read and update input_policy / output_policy.
"""

import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter

from litellm._logging import verbose_db_logger
from litellm.constants import TOOL_DISCOVERY_COMMIT_JOB_NAME
from litellm.proxy._types import ToolDiscoveryQueueItem
from litellm.proxy.db.db_span import db_span
from litellm.proxy.db.db_transaction_queue.pod_lock_manager import PodLockManager
from litellm.proxy.db.db_transaction_queue.redis_update_buffer import RedisUpdateBuffer
from litellm.proxy.db.db_transaction_queue.tool_discovery_queue import (
    ToolDiscoveryQueue,
    aggregate_tool_discoveries,
)
from litellm.proxy.db.exception_handler import (
    PrismaDBExceptionHandler,
    call_with_db_reconnect_retry,
    db_write_never_sent,
)
from litellm.proxy.db.settled_transaction import SPEND_TRANSACTION_TIMEOUT, SettledTransaction
from litellm.proxy.db.spend_log_tool_index import tool_name_fits_index
from litellm.proxy.db.tool_table_bulk_upsert import build_tool_bulk_upsert, tool_upsert_chunks
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import ToolRepository
from litellm.repositories.user_repository import UserRepository
from litellm.repositories.verification_token_repository import VerificationTokenRepository
from litellm.types.tool_management import (
    LiteLLM_ToolTableRow,
    ToolDiscoveryUser,
    ToolPolicyOverrideRow,
)

if TYPE_CHECKING:
    from prisma import models as prisma_db_models

    from litellm.proxy.utils import PrismaClient


class _ModelDumpMethod(Protocol):
    def __call__(self) -> Mapping: ...


_ROW_DICT: Final = TypeAdapter(dict)


def _tool_table_actions(prisma_client: "PrismaClient") -> "TableActions[prisma_db_models.LiteLLM_ToolTable]":
    table: Final[TableActions[prisma_db_models.LiteLLM_ToolTable]] = ToolRepository(prisma_client).table
    return table


def _object_permission_table_actions(
    prisma_client: "PrismaClient",
) -> "TableActions[prisma_db_models.LiteLLM_ObjectPermissionTable]":
    table: Final[TableActions[prisma_db_models.LiteLLM_ObjectPermissionTable]] = ObjectPermissionRepository(
        prisma_client
    ).table
    return table


def _row_to_model(row: object) -> LiteLLM_ToolTableRow:
    """Convert a Prisma model instance or dict to LiteLLM_ToolTableRow."""
    model_dump: Final[_ModelDumpMethod | None] = getattr(row, "model_dump", None)
    if callable(model_dump):
        row = model_dump()
    elif not isinstance(row, dict):
        row = _ROW_DICT.validate_python(
            {
                k: getattr(row, k, None)
                for k in (
                    "tool_id",
                    "tool_name",
                    "origin",
                    "input_policy",
                    "output_policy",
                    "call_count",
                    "assignments",
                    "key_hash",
                    "team_id",
                    "key_alias",
                    "user_agent",
                    "last_used_at",
                    "created_at",
                    "updated_at",
                    "created_by",
                    "updated_by",
                )
            }
        )
    return LiteLLM_ToolTableRow(
        tool_id=row.get("tool_id", ""),
        tool_name=row.get("tool_name", ""),
        origin=row.get("origin"),
        input_policy=row.get("input_policy") or "untrusted",
        output_policy=row.get("output_policy") or "untrusted",
        call_count=int(row.get("call_count") or 0),
        assignments=row.get("assignments"),
        key_hash=row.get("key_hash"),
        team_id=row.get("team_id"),
        key_alias=row.get("key_alias"),
        user_agent=row.get("user_agent"),
        last_used_at=row.get("last_used_at"),
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
        created_by=row.get("created_by"),
        updated_by=row.get("updated_by"),
    )


async def batch_upsert_tools(
    prisma_client: "PrismaClient",
    items: Sequence[ToolDiscoveryQueueItem],
    *,
    can_requeue: Callable[[Exception], bool] = db_write_never_sent,
) -> tuple[ToolDiscoveryQueueItem, ...]:
    """Write bounded statements and return only chunks that can be retried."""
    rows: Final = aggregate_tool_discoveries(
        item for item in items if tool_name_fits_index(item.get("tool_name"), item.get("key_alias"))
    )
    return tuple(
        chain.from_iterable(
            [chunk for chunk in tool_upsert_chunks(rows) if await _write_tool_chunk(prisma_client, chunk, can_requeue)]
        )
    )


async def _write_tool_chunk(
    prisma_client: "PrismaClient",
    rows: Sequence[ToolDiscoveryQueueItem],
    can_requeue: Callable[[Exception], bool],
) -> bool:
    sql, params = build_tool_bulk_upsert(rows)
    try:
        async with (
            db_span("commit_tool_discoveries", "LiteLLM_ToolTable"),
            SettledTransaction(prisma_client, prisma_client.db.tx(timeout=SPEND_TRANSACTION_TIMEOUT)) as transaction,
        ):
            _ = await transaction.execute_raw(sql, *params)
    except Exception as e:  # noqa: BLE001  # a failed statement must not stop the remaining chunks
        if can_requeue(e):
            verbose_db_logger.warning("Tool discovery - retrying %d tool rows next tick. Error: %s", len(rows), e)
            return True
        verbose_db_logger.error(
            "Tool discovery - dropped %d tool rows: the failed statement may have applied or the database "
            "refused the data, so re-sending it is not safe. Error: %s",
            len(rows),
            e,
        )
        return False
    verbose_db_logger.debug("tool_registry_writer: upserted %d tool(s)", len(rows))
    return False


async def flush_tool_discovery_queue(prisma_client: "PrismaClient", tool_discovery_queue: ToolDiscoveryQueue) -> None:
    """One worker's own rows straight to LiteLLM_ToolTable, the path without the Redis buffer."""
    items: Final = tool_discovery_queue.flush()
    retryable: Final = await batch_upsert_tools(prisma_client=prisma_client, items=items)
    if retryable:
        tool_discovery_queue.requeue(retryable)


async def commit_tool_discoveries(
    prisma_client: "PrismaClient",
    tool_discovery_queue: ToolDiscoveryQueue,
    redis_update_buffer: RedisUpdateBuffer,
    pod_lock_manager: PodLockManager,
    use_redis_buffer: bool,
) -> None:
    """Scheduled alongside update_spend on its own lock, so tool table writes never ride the spend commit.

    With the Redis buffer every worker hands its rows to Redis and the holder of the tool lock writes them.
    Without it each worker writes its own rows."""
    if not use_redis_buffer:
        await flush_tool_discovery_queue(prisma_client=prisma_client, tool_discovery_queue=tool_discovery_queue)
        return
    await redis_update_buffer.store_tool_discoveries_in_redis(tool_discovery_queue=tool_discovery_queue)
    if not await pod_lock_manager.acquire_lock(cronjob_id=TOOL_DISCOVERY_COMMIT_JOB_NAME):
        return
    try:
        await _commit_tool_discoveries_from_redis(prisma_client=prisma_client, redis_update_buffer=redis_update_buffer)
    finally:
        await pod_lock_manager.release_lock(cronjob_id=TOOL_DISCOVERY_COMMIT_JOB_NAME)


def _tool_redis_write_can_requeue(e: Exception) -> bool:
    return (
        db_write_never_sent(e)
        or PrismaDBExceptionHandler.postgres_sqlstate(e) in {"25006", "40001", "40P01"}
        or PrismaDBExceptionHandler.is_lock_timeout_error(e)
        or PrismaDBExceptionHandler.is_statement_timeout_error(e)
    )


async def _commit_tool_discoveries_from_redis(
    prisma_client: "PrismaClient", redis_update_buffer: RedisUpdateBuffer
) -> None:
    """Tool lock holder only: drain every worker's tool rows from Redis and write them."""
    items: Final = await redis_update_buffer.get_all_tool_discoveries_from_redis_buffer()
    retryable: Final = await batch_upsert_tools(
        prisma_client=prisma_client, items=items, can_requeue=_tool_redis_write_can_requeue
    )
    if retryable:
        await redis_update_buffer.restore_tool_discoveries_to_redis(retryable)


_NO_OWNERS: Final[Mapping[str, ToolDiscoveryUser]] = MappingProxyType({})


async def _key_owners(prisma_client: "PrismaClient", key_hashes: frozenset[str]) -> Mapping[str, ToolDiscoveryUser]:
    """Map each key hash to the user that owns the key, skipping keys without an owner or an unknown owner."""
    if not key_hashes:
        return _NO_OWNERS
    keys: Final = await VerificationTokenRepository(prisma_client).find_many_in("token", sorted(key_hashes))
    owner_ids: Final = frozenset(key.user_id for key in keys if key.user_id)
    if not owner_ids:
        return _NO_OWNERS
    users: Final = await UserRepository(prisma_client).find_many_in("user_id", sorted(owner_ids))
    users_by_id: Final = MappingProxyType(
        {
            user.user_id: ToolDiscoveryUser(
                user_id=user.user_id, user_email=user.user_email, user_alias=user.user_alias
            )
            for user in users
        }
    )
    return MappingProxyType(
        {key.token: users_by_id[key.user_id] for key in keys if key.token and key.user_id in users_by_id}
    )


async def _key_owners_or_none(
    prisma_client: "PrismaClient", key_hashes: frozenset[str]
) -> Mapping[str, ToolDiscoveryUser]:
    from prisma.errors import PrismaError

    try:
        return await _key_owners(prisma_client, key_hashes)
    except PrismaError as e:
        verbose_db_logger.error("tool_registry_writer owner lookup error: %s", e)
        return _NO_OWNERS


async def _with_owners(
    prisma_client: "PrismaClient", tools: Sequence[LiteLLM_ToolTableRow]
) -> tuple[LiteLLM_ToolTableRow, ...]:
    """Attach to each tool the user owning the key that discovered it; tools stay listed when that lookup fails."""
    owners: Final = await _key_owners_or_none(
        prisma_client, frozenset(tool.key_hash for tool in tools if tool.key_hash)
    )
    return tuple(tool.model_copy(update=MappingProxyType({"user": owners.get(tool.key_hash or "")})) for tool in tools)


async def list_tools(
    prisma_client: "PrismaClient",
    input_policy: str | None = None,
) -> list[LiteLLM_ToolTableRow]:
    """Return all tools, optionally filtered by input_policy, each with the user owning the key that discovered it."""
    try:
        where: Final[Mapping[str, str]] = {"input_policy": input_policy} if input_policy is not None else {}
        rows: Final = await _tool_table_actions(prisma_client).find_many(
            where=where,
            order={"created_at": "desc"},
        )
        return list(await _with_owners(prisma_client, tuple(_row_to_model(row) for row in rows)))
    except Exception as e:
        verbose_db_logger.error("tool_registry_writer list_tools error: %s", e)
        return []


async def get_tool(
    prisma_client: "PrismaClient",
    tool_name: str,
) -> LiteLLM_ToolTableRow | None:
    """Return a single tool row by tool_name, with the user owning the key that discovered it."""
    try:
        row: Final = await _tool_table_actions(prisma_client).find_unique(
            where={"tool_name": tool_name},
        )
        if row is None:
            return None
        return (await _with_owners(prisma_client, (_row_to_model(row),)))[0]
    except Exception as e:
        verbose_db_logger.error("tool_registry_writer get_tool error: %s", e)
        return None


async def update_tool_policy(
    prisma_client: "PrismaClient",
    tool_name: str,
    updated_by: str | None,
    input_policy: str | None = None,
    output_policy: str | None = None,
) -> LiteLLM_ToolTableRow | None:
    """Update input_policy and/or output_policy for a tool. Upserts the row if it does not exist yet."""
    try:
        _updated_by: Final = updated_by or "system"
        now: Final = datetime.now(timezone.utc)

        create_data: Final[Mapping[str, str | datetime]] = {
            "tool_id": str(uuid.uuid4()),
            "tool_name": tool_name,
            "input_policy": input_policy or "untrusted",
            "output_policy": output_policy or "untrusted",
            "created_by": _updated_by,
            "updated_by": _updated_by,
            "created_at": now,
            "updated_at": now,
        }
        update_data: Final[Mapping[str, str | datetime]] = {
            key: value
            for key, value in (
                ("updated_by", _updated_by),
                ("updated_at", now),
                ("input_policy", input_policy),
                ("output_policy", output_policy),
            )
            if value is not None
        }

        await _tool_table_actions(prisma_client).upsert(
            where={"tool_name": tool_name},
            data={
                "create": create_data,
                "update": update_data,
            },
        )
        return await get_tool(prisma_client, tool_name)
    except Exception as e:
        verbose_db_logger.error("tool_registry_writer update_tool_policy error: %s", e)
        return None


async def get_tools_by_names(
    prisma_client: "PrismaClient",
    tool_names: list[str],
) -> dict[str, tuple[str, str]]:
    """
    Return a {tool_name: (input_policy, output_policy)} map for the given tool names.
    """
    if not tool_names:
        return {}
    try:
        rows: Final = await _tool_table_actions(prisma_client).find_many(
            where={"tool_name": {"in": tool_names}},
        )
        return {
            row.tool_name: (
                getattr(row, "input_policy", "untrusted") or "untrusted",
                getattr(row, "output_policy", "untrusted") or "untrusted",
            )
            for row in rows
        }
    except Exception as e:
        verbose_db_logger.error("tool_registry_writer get_tools_by_names error: %s", e)
        return {}


async def list_overrides_for_tool(
    prisma_client: "PrismaClient",
    tool_name: str,
) -> list[ToolPolicyOverrideRow]:
    """
    Return override-like rows for a tool by finding object permissions that have
    this tool in blocked_tools, then resolving each permission to key/team scope for display.
    """
    out: Final[list[ToolPolicyOverrideRow]] = []
    try:
        perms: Final = await _object_permission_table_actions(prisma_client).find_many(
            where={"blocked_tools": {"has": tool_name}},
            include={
                "verification_tokens": True,
                "teams": True,
            },
        )
        for perm in perms:
            op_id = getattr(perm, "object_permission_id", None) or ""
            tokens: Sequence[object] = getattr(perm, "verification_tokens", []) or []
            teams: Sequence[object] = getattr(perm, "teams", []) or []
            for t in tokens:
                out.append(
                    ToolPolicyOverrideRow(
                        override_id=op_id,
                        tool_name=tool_name,
                        team_id=None,
                        key_hash=getattr(t, "token", None),
                        input_policy="blocked",
                        key_alias=getattr(t, "key_alias", None),
                        created_at=None,
                        updated_at=None,
                    )
                )
            for team in teams:
                out.append(
                    ToolPolicyOverrideRow(
                        override_id=op_id,
                        tool_name=tool_name,
                        team_id=getattr(team, "team_id", None),
                        key_hash=None,
                        input_policy="blocked",
                        key_alias=getattr(team, "team_alias", None),
                        created_at=None,
                        updated_at=None,
                    )
                )
        return out
    except Exception as e:
        verbose_db_logger.error("tool_registry_writer list_overrides_for_tool error: %s", e)
        return []


class ToolPolicyRegistry:
    """
    In-memory registry of tool policies synced from DB.
    Hot path uses get_effective_policies only — no DB, no cache.
    """

    def __init__(self) -> None:
        self._tool_input_policies: dict[str, str] = {}
        self._tool_output_policies: dict[str, str] = {}
        self._blocked_tools_by_op_id: dict[str, list[str]] = {}
        self._initialized: bool = False

    def is_initialized(self) -> bool:
        return self._initialized

    async def sync_tool_policy_from_db(self, prisma_client: "PrismaClient") -> None:
        """Load all tool policies and object-permission blocked_tools from DB."""
        try:
            tools: Final = await call_with_db_reconnect_retry(
                prisma_client,
                lambda: _tool_table_actions(prisma_client).find_many(),
                reason="sync_tool_policy_from_db_tools_lookup_failure",
            )
            self._tool_input_policies = {
                row.tool_name: getattr(row, "input_policy", "untrusted") or "untrusted" for row in tools
            }
            self._tool_output_policies = {
                row.tool_name: getattr(row, "output_policy", "untrusted") or "untrusted" for row in tools
            }

            perms: Final = await call_with_db_reconnect_retry(
                prisma_client,
                lambda: _object_permission_table_actions(prisma_client).find_many(),
                reason="sync_tool_policy_from_db_perms_lookup_failure",
            )
            self._blocked_tools_by_op_id = {}
            for row in perms:
                op_id = getattr(row, "object_permission_id", None)
                blocked: Sequence[str] = getattr(row, "blocked_tools", None) or []
                if op_id:
                    self._blocked_tools_by_op_id[op_id] = list(blocked)

            self._initialized = True
            verbose_db_logger.info(
                "ToolPolicyRegistry: synced %d tool policies and %d object permissions from DB",
                len(self._tool_input_policies),
                len(self._blocked_tools_by_op_id),
            )
        except Exception as e:
            verbose_db_logger.exception("ToolPolicyRegistry sync_tool_policy_from_db error: %s", e)
            raise

    def get_output_policy(self, tool_name: str) -> str:
        return self._tool_output_policies.get(tool_name, "untrusted")

    def get_effective_policies(
        self,
        tool_names: list[str],
        object_permission_id: str | None = None,
        team_object_permission_id: str | None = None,
    ) -> dict[str, str]:
        """
        Return effective input_policy per tool from in-memory state.
        If tool is in key or team blocked_tools -> "blocked", else global input_policy or "untrusted".
        """
        if not tool_names:
            return {}
        blocked: Final[frozenset[str]] = frozenset(
            tool
            for op_id in (object_permission_id, team_object_permission_id)
            if op_id and op_id.strip()
            for tool in self._blocked_tools_by_op_id.get(op_id.strip(), [])
        )
        result: Final[dict[str, str]] = {}
        for name in tool_names:
            if name in blocked:
                result[name] = "blocked"
            else:
                result[name] = self._tool_input_policies.get(name, "untrusted")
        return result


_tool_policy_registry: ToolPolicyRegistry | None = None


def get_tool_policy_registry() -> ToolPolicyRegistry:
    """Return the global ToolPolicyRegistry singleton."""
    global _tool_policy_registry
    if _tool_policy_registry is None:
        _tool_policy_registry = ToolPolicyRegistry()
    return _tool_policy_registry


async def add_tool_to_object_permission_blocked(
    prisma_client: "PrismaClient",
    object_permission_id: str,
    tool_name: str,
) -> bool:
    """Add tool_name to the permission's blocked_tools if not already present."""
    if not object_permission_id or not tool_name:
        return False
    try:
        row: Final = await _object_permission_table_actions(prisma_client).find_unique(
            where={"object_permission_id": object_permission_id},
        )
        if row is None:
            return False
        current: Final[Sequence[str]] = getattr(row, "blocked_tools", []) or []
        if tool_name in current:
            return True
        await _object_permission_table_actions(prisma_client).update(
            where={"object_permission_id": object_permission_id},
            data={"blocked_tools": [*current, tool_name]},
        )
        return True
    except Exception as e:
        verbose_db_logger.error("tool_registry_writer add_tool_to_object_permission_blocked error: %s", e)
        return False


async def remove_tool_from_object_permission_blocked(
    prisma_client: "PrismaClient",
    object_permission_id: str,
    tool_name: str,
) -> bool:
    """Remove tool_name from the permission's blocked_tools. Returns False if tool was not in list."""
    if not object_permission_id or not tool_name:
        return False
    try:
        row: Final = await _object_permission_table_actions(prisma_client).find_unique(
            where={"object_permission_id": object_permission_id},
        )
        if row is None:
            return False
        current: Final[Sequence[str]] = getattr(row, "blocked_tools", []) or []
        if tool_name not in current:
            return False
        await _object_permission_table_actions(prisma_client).update(
            where={"object_permission_id": object_permission_id},
            data={"blocked_tools": [t for t in current if t != tool_name]},
        )
        return True
    except Exception as e:
        verbose_db_logger.error(
            "tool_registry_writer remove_tool_from_object_permission_blocked error: %s",
            e,
        )
        return False
