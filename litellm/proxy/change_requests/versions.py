import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final, NamedTuple, Protocol, TypeVar, runtime_checkable

from pydantic import JsonValue
from typing_extensions import LiteralString

from litellm.proxy.change_requests.types import Refusal

# A snapshot can wrap an agent JSON column that already reaches Prisma's decoder limit.
VERSION_FIELDS: Final = """
    id, resource_type, resource_id, config::text AS config, made_from, from_proposal, schema_version, restored_from,
    version, status, team_id, created_by, decided_by, note, created_at, decided_at
"""


class Version(NamedTuple):
    number: int
    config: Mapping[str, JsonValue]
    by: str
    at: datetime


class DeployFailed(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


_Result = TypeVar("_Result")


def require_deploy(result: _Result | Refusal) -> _Result:
    """Raise inside the writer transaction so a refusal rolls back every change."""
    if isinstance(result, Refusal):
        raise DeployFailed(result.status_code, result.detail)
    return result


def _stale(proposal_id: str) -> Refusal:
    return Refusal(status_code=409, detail=f"Change request {proposal_id} is out of date or already decided")


class VersionConflict(Exception):
    """A deployed version already occupies this position in history."""


@runtime_checkable
class VersionTransaction(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


def version_transaction(tx: object) -> VersionTransaction:
    if not isinstance(tx, VersionTransaction):
        raise TypeError("Recording a version requires a database transaction")
    return tx


class _Snapshot(NamedTuple):
    resource_id: str
    version: int
    made_from: int | None
    config: Mapping[str, JsonValue] | None
    actor: str
    decided_at: datetime
    restored_from: int | None = None
    note: str | None = None


def _baseline(resource_id: str, before: Version) -> _Snapshot:
    return _Snapshot(resource_id, 0, 0, before.config, before.by, before.at)


def _successor(
    resource_id: str,
    before: Version | None,
    after: Version | None,
    by: str,
    at: datetime,
    *,
    proposal_id: str | None = None,
    restored_from: int | None = None,
    note: str | None = None,
) -> _Snapshot | Refusal:
    number: Final = before.number + 1 if before is not None else 1
    matches_write: Final = after.number == number if after is not None else before is not None
    if number < 1 or not matches_write:
        if proposal_id is not None:
            return _stale(proposal_id)
        raise ValueError(f"Expected version {number} for {resource_id}")
    return _Snapshot(
        resource_id,
        number,
        before.number if before is not None else None,
        after.config if after is not None else None,
        by,
        at,
        restored_from,
        note,
    )


# interface-ok: the one writer of deployed versions, shared by every writer of a governed resource
async def record_version(
    tx: VersionTransaction,
    resource_type: str,
    resource_id: str,
    *,
    before: Version | None,
    after: Version | None,
    by: str,
    proposal_id: str | None = None,
    note: str | None = None,
    decided_at: datetime | None = None,
    restored_from: int | None = None,
) -> Refusal | None:
    """Record one write in the caller's transaction. Pass the locked predecessor, or None for a create."""
    snapshot: Final = _successor(
        resource_id,
        before,
        after,
        by,
        decided_at or datetime.now(timezone.utc),
        proposal_id=proposal_id,
        restored_from=restored_from,
        note=note,
    )
    if isinstance(snapshot, Refusal):
        return snapshot
    if before is not None and before.number == 0:
        await _insert(tx, resource_type, (_baseline(resource_id, before),), baseline=True)
    if proposal_id is None:
        await _insert(tx, resource_type, (snapshot,))
        return
    matched: Final = await tx.execute_raw(
        """UPDATE "LiteLLM_ResourceVersion"
           SET status = 'deployed', version = $1, decided_by = $2,
               decided_at = $3::timestamptz AT TIME ZONE 'UTC', note = COALESCE($4::text, note)
           WHERE id = $5 AND from_proposal AND status = 'proposed' AND schema_version = 1
             AND resource_type = $6 AND resource_id = $7
             AND made_from IS NOT DISTINCT FROM $8::integer
             AND config IS NOT DISTINCT FROM $9::text::jsonb""",
        snapshot.version,
        by,
        snapshot.decided_at,
        note,
        proposal_id,
        resource_type,
        resource_id,
        snapshot.made_from,
        json.dumps(snapshot.config) if snapshot.config is not None else None,
    )
    return None if matched == 1 else _stale(proposal_id)


async def record_version_updates(
    tx: VersionTransaction,
    resource_type: str,
    before: Mapping[str, Version],
    after: Mapping[str, Version],
    by: str,
) -> None:
    """Check every locked predecessor before inserting any of the batch."""
    if before.keys() != after.keys():
        raise ValueError("Missing updated resources")
    now: Final = datetime.now(timezone.utc)
    updates: Final = [require_deploy(_successor(key, old, after[key], by, now)) for key, old in before.items()]
    baselines: Final = [_baseline(key, old) for key, old in before.items() if old.number == 0]
    await _insert(tx, resource_type, baselines, baseline=True)
    await _insert(tx, resource_type, updates)


async def _insert(
    tx: VersionTransaction, resource_type: str, rows: Sequence[_Snapshot], *, baseline: bool = False
) -> None:
    if not rows:
        return
    # One text parameter keeps deep settings and large batches out of Prisma's JSON parser.
    payload: Final = [
        {**row._asdict(), "id": str(uuid.uuid4()), "decided_at": row.decided_at.isoformat()} for row in rows
    ]
    inserted: Final = await tx.execute_raw(
        """INSERT INTO "LiteLLM_ResourceVersion"
               (id, resource_type, resource_id, made_from, version, status, created_by, decided_by,
                decided_at, created_at, config, restored_from, note)
           SELECT id, $2, resource_id, made_from, version, 'deployed', actor, actor,
                  decided_at AT TIME ZONE 'UTC', now() AT TIME ZONE 'UTC', config, restored_from, note
           FROM jsonb_to_recordset($1::text::jsonb) AS r(
               id text, resource_id text, made_from int, version int, actor text, decided_at timestamptz,
               config jsonb, restored_from int, note text)
           ON CONFLICT (resource_type, resource_id, version) DO NOTHING""",
        json.dumps(payload),
        resource_type,
    )
    if not baseline and inserted != len(rows):
        raise VersionConflict(f"Failed to record every {resource_type} version")
