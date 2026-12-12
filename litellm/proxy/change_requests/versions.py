from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final, NamedTuple, Protocol, runtime_checkable

from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy.change_requests.types import Refusal, SnapshotConfig


class Version(NamedTuple):
    number: int
    config: SnapshotConfig
    by: str
    at: datetime


class DeployFailed(Exception):
    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.detail)
        self.refusal = refusal


class _VersionTable(Protocol):
    async def create(self, data: Mapping[str, object]) -> object: ...

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...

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
    proposal_id: str | None = None,
) -> None:
    """Record a write as its next deployed version in the writer's transaction; `after` is None on a delete.

    A resource still at version 0 first gets version 0, credited to whoever last wrote it before versions began.
    With a proposal_id the proposal becomes that version instead of a new row, and raises DeployFailed unless it is
    still proposed and was made from the version just before this write.
    """
    versions: Final = tx.litellm_resourceversion
    if before is not None and before.number == 0:
        baseline: Final = _deployed(resource_type, resource_id, before.number, before.config, before.by, before.at)
        await versions.create_many(data=(baseline,), skip_duplicates=True)
    now: Final = datetime.now(timezone.utc)
    if after is not None:
        await _land(versions, _deployed(resource_type, resource_id, after.number, after.config, by, now), proposal_id)
    elif before is not None:
        await _land(versions, _deployed(resource_type, resource_id, before.number + 1, None, by, now), proposal_id)


async def _land(versions: _VersionTable, deployed: Mapping[str, object], proposal_id: str | None) -> None:
    if proposal_id is None:
        await versions.create(data=deployed)
        return
    landed: Final = await versions.update_many(
        where={"id": proposal_id, "status": "proposed", "made_from": deployed["made_from"]},
        data={
            key: deployed[key] for key in ("status", "version", "decided_by", "decided_at", "config") if key in deployed
        },
    )
    if landed == 0:
        raise DeployFailed(
            Refusal(status_code=409, detail=f"Change request {proposal_id} is out of date or already decided")
        )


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
