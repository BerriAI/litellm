from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final, NamedTuple, Protocol, runtime_checkable

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.change_requests.types import SnapshotConfig


class Version(NamedTuple):
    number: int
    config: SnapshotConfig
    by: str
    at: datetime


class _VersionTable(Protocol):
    async def create(self, data: Mapping[str, object]) -> object: ...

    async def create_many(self, data: Sequence[Mapping[str, object]], *, skip_duplicates: bool) -> int: ...


@runtime_checkable
class VersionTransaction(Protocol):
    @property
    def litellm_resourceversion(self) -> _VersionTable: ...


def version_transaction(tx: object) -> VersionTransaction:
    if not isinstance(tx, VersionTransaction):
        raise TypeError("Recording a version requires a resource version table")
    return tx


# interface-ok: the one writer of deployed versions, shared by every writer of a governed resource
async def record_version(
    tx: VersionTransaction,
    resource_type: str,
    resource_id: str,
    *,
    before: Version | None,
    after: Version | None,
    by: str,
) -> None:
    """Record a write as its next deployed version in the writer's transaction; `after` is None on a delete.

    A resource still at version 0 first gets version 0, credited to whoever last wrote it before versions began.
    """
    versions: Final = tx.litellm_resourceversion
    if before is not None and before.number == 0:
        baseline: Final = _deployed(resource_type, resource_id, before.number, before.config, before.by, before.at)
        await versions.create_many(data=(baseline,), skip_duplicates=True)
    now: Final = datetime.now(timezone.utc)
    if after is not None:
        await versions.create(data=_deployed(resource_type, resource_id, after.number, after.config, by, now))
    elif before is not None:
        await versions.create(data=_deployed(resource_type, resource_id, before.number + 1, None, by, now))


def _deployed(
    resource_type: str, resource_id: str, number: int, config: SnapshotConfig | None, by: str, at: datetime
) -> Mapping[str, object]:
    return {
        "resource_type": resource_type,
        "resource_id": resource_id,
        "made_from": max(number - 1, 0),
        "version": number,
        "status": "deployed",
        "created_by": by,
        "decided_by": by,
        "decided_at": at,
        **({"config": safe_dumps(config)} if config is not None else {}),
    }
