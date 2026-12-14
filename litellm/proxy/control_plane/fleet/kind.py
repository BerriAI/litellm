from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from sqlalchemy.ext.asyncio import AsyncConnection

from litellm.proxy.control_plane.common.fanout import Failure
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, RetryPolicy
from litellm.proxy.control_plane.dataplanes.registry import Dataplane, DataplaneRegistry
from litellm.proxy.control_plane.store.fleet import FleetTable, Mapped, Target
from litellm.types.proxy.control_plane.fleet import FleetDriftKind
from litellm.types.proxy.management_endpoints.management_v1 import ProblemDetail

TargetT = TypeVar("TargetT", bound=Target)
MappedT = TypeVar("MappedT", bound=Mapped)
ObservedT = TypeVar("ObservedT")
ChangeT = TypeVar("ChangeT")


@dataclass(frozen=True, slots=True)
class Conflict:
    dataplane_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class Inventoried:
    regional_id: str
    name: str | None


@dataclass(frozen=True, slots=True)
class AuditEntry:
    method: str
    path: str
    detail: str


class FleetKind(Protocol[TargetT, MappedT, ObservedT, ChangeT]):
    """How one resource kind is selected, read, compared, and written on a dataplane.

    The shared service owns authorization, desired-state revisions, claims, attempts, and audit. A kind
    only maps those steps onto its regional API, so a new kind, a delete, or a drift report reuses them.
    """

    @property
    def label(self) -> FleetDriftKind: ...
    @property
    def op(self) -> Literal["fleet_team", "fleet_model", "fleet_key"]: ...
    @property
    def table(self) -> FleetTable[MappedT]: ...
    @property
    def already_managed(self) -> str: ...
    @property
    def status_retry(self) -> RetryPolicy | None: ...

    def new_id(self) -> str: ...
    def problem(self, conflicts: tuple[Conflict, ...]) -> ProblemDetail: ...
    async def select(self, client: DataplaneClient, dataplane: Dataplane, name: str) -> TargetT | Failure: ...
    async def inventory(self, client: DataplaneClient, dataplane: Dataplane) -> tuple[Inventoried, ...] | Failure: ...
    async def insert(
        self,
        connection: AsyncConnection,
        fleet_id: str,
        name: str,
        revision: str,
        actor: str,
        targets: tuple[TargetT, ...],
    ) -> None: ...
    def pin(self, registry: DataplaneRegistry, target: MappedT) -> Dataplane | Failure | None: ...
    async def destination(
        self, client: DataplaneClient, registry: DataplaneRegistry, target: MappedT
    ) -> Dataplane | Failure: ...
    async def read(self, client: DataplaneClient, dataplane: Dataplane, target: MappedT) -> ObservedT | Failure: ...
    def compare(self, target: MappedT, observed: ObservedT) -> ChangeT | Failure | None: ...
    def fields(self, change: ChangeT) -> tuple[str, ...]: ...
    async def apply(
        self, client: DataplaneClient, dataplane: Dataplane, target: MappedT, change: ChangeT
    ) -> Failure | None: ...
    def audit(self, target: MappedT, change: ChangeT | None, outcome: Failure | None) -> AuditEntry | None: ...
    async def delete(self, client: DataplaneClient, dataplane: Dataplane, target: MappedT) -> Failure | None: ...
    def deletion(self, target: MappedT, outcome: Failure | None) -> AuditEntry: ...
