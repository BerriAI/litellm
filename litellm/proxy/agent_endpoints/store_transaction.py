from __future__ import annotations

import asyncio
import dataclasses
import uuid
from collections.abc import Awaitable, Callable, Mapping
from datetime import timedelta
from typing import TYPE_CHECKING, Final, NamedTuple, TypeAlias, TypeVar

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter

import litellm.proxy.agent_endpoints.agent_revision as rev
from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints.agent_registry import AgentWriteEffects
from litellm.proxy.agent_endpoints.revision_shape import BASELINE_CAPTURE_ACTOR, RevisionRow, load_revision_row
from litellm.proxy.common_utils import encrypt_decrypt_utils as enc_utils
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.utils import PrismaClient
from litellm.repositories.base_repository import is_unique_violation

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction

T = TypeVar("T")
PostCommitCallback: TypeAlias = Callable[[], Awaitable[None] | None]

STORE_LOCK_TIMEOUT_MS: Final[int] = 3000
STORE_STATEMENT_TIMEOUT_MS: Final[int] = 10000
_STORE_TX_TIMEOUT: Final = timedelta(seconds=15)
_OBJECT_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(dict[str, object])
_OPTIONAL_OBJECT_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(dict[str, object] | None)
_STR_SEQ_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_OBJ_SEQ_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
_LOCK_ERROR_HINTS: Final = ("40p01", "55p03", "deadlock", "lock timeout")

_SQL_CAS_VERSION: Final = (
    'UPDATE "LiteLLM_AgentsTable" SET version = version + 1 WHERE agent_id = $1 AND version = $2 RETURNING version'
)
_SQL_SELECT_V0: Final = (
    "SELECT * FROM \"LiteLLM_AgentRevision\" WHERE resource_type = 'agent' AND resource_id = $1 AND version = 0"
)
_SQL_INSERT_REVISION: Final = (
    'INSERT INTO "LiteLLM_AgentRevision" '
    "(id, resource_type, resource_id, kind, made_from, version, restored_from, status, "
    "created_by, created_at, decided_by, decided_at, config) "
    "VALUES ($1, 'agent', $2, $3, $4, $5, $6, 'deployed', $7, NOW(), $8, GREATEST(NOW(), clock_timestamp()), $9) "
    "RETURNING *"
)


class StoreAbort(Exception):
    def __init__(self, refusal: rev.Refused) -> None:
        super().__init__(refusal.code)
        self.refusal: Final = refusal


class PostCommitEffects(NamedTuple):
    write_effects: AgentWriteEffects
    team_cache_keys: tuple[str, ...] = ()
    on_commit: tuple[PostCommitCallback, ...] = ()


class DeployedRevisionWrite(NamedTuple):
    agent_id: str
    kind: str
    made_from: int | None
    version: int
    restored_from: int | None
    created_by: str
    decided_by: str
    config: str | None


def _decrypt_string(value: str, field_name: str) -> str:
    decrypted: Final = enc_utils.decrypt_value_helper(
        value=value, key=field_name, exception_type="debug", return_original_value=True
    )
    return decrypted if isinstance(decrypted, str) else value


def _decrypt_tree(value: object, field_name: str) -> object:
    if isinstance(value, str):
        return _decrypt_string(value, field_name)
    if isinstance(value, Mapping):
        return {k: _decrypt_tree(v, f"{field_name}.{k}") for k, v in _OBJECT_ADAPTER.validate_python(value).items()}
    if isinstance(value, list):
        return [_decrypt_tree(item, field_name) for item in _OBJ_SEQ_ADAPTER.validate_python(value)]
    return value


def _decode_json_field(raw: object, field_name: str) -> Mapping[str, object] | None:
    if raw is None:
        return None
    if isinstance(raw, BaseModel):
        return _OBJECT_ADAPTER.validate_python(_decrypt_tree(raw.model_dump(), field_name))
    if isinstance(raw, str):
        try:
            parsed: Final = _OPTIONAL_OBJECT_ADAPTER.validate_json(raw)
        except Exception:  # noqa: BLE001  # fall back to decrypting encrypted JSON string
            decrypted: Final = _OPTIONAL_OBJECT_ADAPTER.validate_json(_decrypt_string(raw, field_name))
            return None if decrypted is None else _OBJECT_ADAPTER.validate_python(_decrypt_tree(decrypted, field_name))
        return None if parsed is None else _OBJECT_ADAPTER.validate_python(_decrypt_tree(parsed, field_name))
    return _OBJECT_ADAPTER.validate_python(_decrypt_tree(raw, field_name))


def normalize_snapshot(snapshot: rev.ManagedAgentSnapshot) -> rev.ManagedAgentSnapshot:
    return dataclasses.replace(
        snapshot, static_headers=snapshot.static_headers or None, extra_headers=snapshot.extra_headers or None
    )


def project_agent_snapshot(row: object) -> rev.ManagedAgentSnapshot:
    data: Final = _OBJECT_ADAPTER.validate_python(row.model_dump() if isinstance(row, BaseModel) else row)
    raw_extra: Final = data.get("extra_headers")
    extra_headers: Final = None if raw_extra is None else _STR_SEQ_ADAPTER.validate_python(raw_extra) or None
    return rev.ManagedAgentSnapshot.from_mapping(
        {
            "agent_name": data.get("agent_name"),
            "agent_card_params": _decode_json_field(data.get("agent_card_params"), "agent_card_params"),
            "litellm_params": _decode_json_field(data.get("litellm_params"), "litellm_params"),
            "static_headers": _decode_json_field(data.get("static_headers"), "static_headers") or None,
            "extra_headers": extra_headers,
            "kill_switch": _decode_json_field(data.get("kill_switch"), "kill_switch"),
            "enabled": True if data.get("enabled") is None else data.get("enabled"),
            "execution_mode": data.get("execution_mode") or "autonomous",
            "tpm_limit": data.get("tpm_limit"),
            "rpm_limit": data.get("rpm_limit"),
            "session_tpm_limit": data.get("session_tpm_limit"),
            "session_rpm_limit": data.get("session_rpm_limit"),
        }
    )


async def run_post_commit(effects: PostCommitEffects) -> tuple[str, ...]:
    async def _run_step(step: PostCommitCallback) -> str | None:
        try:
            outcome: Final = step()
            if isinstance(outcome, Awaitable):
                await outcome
        except Exception as exc:  # noqa: BLE001  # isolate post-commit effect failures
            verbose_proxy_logger.warning("versioned_agent_store post-commit failed: %s", type(exc).__name__)
            return type(exc).__name__
        return None

    steps: Final = (
        lambda: effects.write_effects.run_after_commit(team_cache_keys=effects.team_cache_keys),
        *effects.on_commit,
    )
    return tuple([err for step in steps if (err := await _run_step(step)) is not None])


def map_transaction_error(exc: Exception) -> rev.Refused:
    if isinstance(exc, StoreAbort):
        return exc.refusal
    if isinstance(exc, rev.HistoryKeyUnavailable):
        return rev.Refused(500, "history_key_unavailable", "History encryption key is unavailable.")
    if isinstance(exc, rev.UnreadableRevision):
        return rev.Refused(409, "unreadable_version", "Stored revision cannot be read.")
    if isinstance(exc, HTTPException):
        code: Final = "name_conflict" if exc.status_code == 409 else f"http_{exc.status_code}"
        return rev.Refused(
            exc.status_code, code, "Agent registration conflict." if exc.status_code == 409 else "Agent update refused."
        )
    if isinstance(exc, (ValueError, TypeError)):
        return rev.Refused(400, "invalid_field", "The managed agent configuration is invalid.")
    hint: Final = f"{type(exc).__name__} {exc}".lower()
    if (
        PrismaDBExceptionHandler.is_deadlock_error(exc)
        or PrismaDBExceptionHandler.is_lock_timeout_error(exc)
        or any(marker in hint for marker in _LOCK_ERROR_HINTS)
    ):
        return rev.Refused(409, "retry_transaction", "Database lock contention.")
    if is_unique_violation(exc):
        return rev.Refused(409, "name_conflict", "Agent unique constraint conflict.")
    verbose_proxy_logger.warning("versioned_agent_store tx failed: %s", type(exc).__name__)
    return rev.Refused(503, "store_unavailable", "Versioned agent store unavailable.")


async def _transaction(
    prisma_client: PrismaClient,
    operation: Callable[[PrismaTransaction], Awaitable[T]],
) -> T:
    async with prisma_client.writer_db.tx(timeout=_STORE_TX_TIMEOUT) as tx:
        await tx.execute_raw(f"SET LOCAL lock_timeout = '{STORE_LOCK_TIMEOUT_MS}ms'")
        await tx.execute_raw(f"SET LOCAL statement_timeout = '{STORE_STATEMENT_TIMEOUT_MS}ms'")
        result: Final = await operation(tx)
        if isinstance(result, rev.Refused):
            raise StoreAbort(result)
        return result


async def run_in_store_transaction(
    prisma_client: PrismaClient,
    operation: Callable[[PrismaTransaction], Awaitable[T]],
    *,
    map_error: Callable[[Exception], rev.Refused] = map_transaction_error,
) -> T | rev.Refused:
    try:
        return await asyncio.wait_for(_transaction(prisma_client, operation), timeout=20)
    except Exception as exc:  # noqa: BLE001  # convert every tx error to typed Refused after rollback
        return map_error(exc)


def require_version(row: Mapping[str, object] | None, agent_id: str, observed_version: int | None = None) -> int:
    if row is None:
        if observed_version is not None:
            raise StoreAbort(
                rev.Refused(409, "stale_version", "Agent changed; reload and retry.", current_version=observed_version)
            )
        raise StoreAbort(rev.Refused(404, "not_found", f"Agent {agent_id} not found."))
    version: Final = row.get("version")
    if type(version) is not int or version < 0:
        raise StoreAbort(rev.Refused(503, "store_unavailable", "Invalid agent version."))
    return version


async def bump_agent_version(
    tx: PrismaTransaction, agent_id: str, expected_version: int, observed_version: int | None = None
) -> int:
    rows: Final = await tx.query_raw(_SQL_CAS_VERSION, agent_id, expected_version)
    if not rows and observed_version is not None:
        current: Final = await tx.query_first('SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id=$1', agent_id)
        raise StoreAbort(
            rev.Refused(
                409,
                "stale_version",
                "Agent changed; reload and retry.",
                current_version=require_version(current, agent_id) if current else None,
            )
        )
    return require_version(next(iter(rows), None), agent_id, observed_version)


async def insert_deployed_revision(tx: PrismaTransaction, write: DeployedRevisionWrite) -> RevisionRow:
    rows: Final = await tx.query_raw(_SQL_INSERT_REVISION, str(uuid.uuid4()), *write)
    raw_row: Final = next(iter(rows), None)
    if raw_row is None:
        raise StoreAbort(rev.Refused(503, "store_unavailable", "Revision write failed."))
    loaded: Final = load_revision_row(raw_row)
    if isinstance(loaded, rev.Refused):
        verbose_proxy_logger.warning(
            "versioned_agent_store invalid inserted revision: kind=%s code=%s", write.kind, loaded.code
        )
        raise StoreAbort(rev.Refused(503, "store_unavailable", "Persisted revision row failed validation."))
    return loaded


async def ensure_legacy_baseline(
    tx: PrismaTransaction, agent_id: str, preimage: BaseModel, *, signing_key: str | None = None
) -> None:
    snapshot: Final = project_agent_snapshot(preimage)
    existing_raw: Final = next(iter(await tx.query_raw(_SQL_SELECT_V0, agent_id)), None)
    if existing_raw is None:
        raw_creator: Final = getattr(preimage, "created_by", None)
        creator: Final = raw_creator if isinstance(raw_creator, str) and raw_creator.strip() else BASELINE_CAPTURE_ACTOR
        config: Final = rev.encrypt_snapshot(snapshot, signing_key=signing_key)
        await insert_deployed_revision(
            tx, DeployedRevisionWrite(agent_id, "baseline", None, 0, None, creator, BASELINE_CAPTURE_ACTOR, config)
        )
        return
    loaded: Final = load_revision_row(existing_raw)
    if isinstance(loaded, rev.Refused) or loaded.kind != "baseline" or loaded.config is None:
        verbose_proxy_logger.warning("versioned_agent_store invalid v0 baseline row for agent_id=%s", agent_id)
        raise StoreAbort(rev.Refused(409, "unreadable_version", "Existing v0 baseline row is unreadable."))
    stored_snapshot: Final = normalize_snapshot(rev.decrypt_snapshot(loaded.config, signing_key=signing_key))
    if rev.canonical_json_bytes(stored_snapshot) != rev.canonical_json_bytes(snapshot):
        raise StoreAbort(rev.Refused(409, "review_required", "Existing v0 baseline differs from live agent."))
