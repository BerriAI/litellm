from typing import Final

from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from litellm.proxy.control_plane.auth.jwt import master_key_principal
from litellm.proxy.control_plane.auth.rbac import Principal, Scope
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, forbidden, service_unavailable
from litellm.proxy.control_plane.common.fanout import Failure
from litellm.proxy.control_plane.dataplanes.client import CallResult, DataplaneReply, DataplaneUnreachable
from litellm.proxy.control_plane.dataplanes.credentials import Caller
from litellm.proxy.control_plane.dataplanes.registry import Dataplane, DataplaneRegistry
from litellm.proxy.control_plane.fleet.team_dataplanes import BudgetUnreachable, service_dataplane
from litellm.proxy.control_plane.store.fleet import Target
from litellm.proxy.control_plane.store.postgres import PostgresStore, PostgresTransaction
from litellm.proxy.control_plane.store.runtime import NOT_CONFIGURED, RuntimeConfig
from litellm.proxy.control_plane.store.state import InvalidSnapshot, Snapshot
from litellm.proxy.control_plane.store.stream import ConfigStream

STORE_ERRORS: Final = (SQLAlchemyError, RedisError, OSError)
SERVICE_CALLER: Final = Caller(master_key_principal(), "")


class RegionalUnreachable(Failure):
    pass


def regional_failure(result: CallResult) -> Failure:
    if isinstance(result, DataplaneUnreachable):
        return RegionalUnreachable("Dataplane could not be reached.")
    if isinstance(result, DataplaneReply):
        return Failure(f"Dataplane returned HTTP {result.status}.")
    return Failure("Dataplane credential or response was unavailable.")


def runtime_storage(runtime: RuntimeConfig) -> tuple[PostgresStore, ConfigStream]:
    store, stream = runtime.store, runtime.stream
    if not runtime.ready or not isinstance(store, PostgresStore) or stream is None:
        raise ControlPlaneException(service_unavailable(NOT_CONFIGURED))
    return store, stream


async def committed_snapshot(runtime: RuntimeConfig, transaction: PostgresTransaction) -> Snapshot:
    snapshot: Final = runtime.state.build_committed(await transaction.load(), {})
    if isinstance(snapshot, InvalidSnapshot):
        raise ControlPlaneException(service_unavailable("Runtime config snapshot is invalid."))
    return snapshot


def has_scope(snapshot: Snapshot, principal: Principal, scope: Scope) -> bool:
    granted: Final = principal.token_kind == "master_key" or scope in snapshot.policy.grant(principal.roles)
    return principal.has_scope(scope) and granted


def require_scope(snapshot: Snapshot, principal: Principal, scope: Scope) -> None:
    if not has_scope(snapshot, principal, scope):
        raise ControlPlaneException(forbidden(f"Missing scope in the committed policy: {scope.value}."))


def can_access_targets(principal: Principal, targets: tuple[str, ...]) -> bool:
    return all(principal.dataplanes.allows(dataplane_id) for dataplane_id in targets)


def authorize_targets(snapshot: Snapshot, principal: Principal, targets: tuple[str, ...]) -> None:
    require_scope(snapshot, principal, Scope.FLEET_WRITE)
    if not can_access_targets(principal, targets):
        raise ControlPlaneException(forbidden("Access to every target dataplane is required."))


def resolve_target(
    registry: DataplaneRegistry, dataplane_id: str, pinned_url: str | None = None
) -> Dataplane | BudgetUnreachable:
    dataplane: Final = registry.get(dataplane_id)
    if dataplane is None or (pinned_url is not None and dataplane.url != pinned_url):
        return BudgetUnreachable("Dataplane is missing or its registered URL changed.")
    return service_dataplane(dataplane) or BudgetUnreachable("Dataplane requires a configured service token.")


def is_unreachable(failure: object) -> bool:
    return isinstance(failure, (BudgetUnreachable, RegionalUnreachable))


def pinned_destination(registry: DataplaneRegistry, target: Target) -> Dataplane | BudgetUnreachable:
    return resolve_target(registry, target.dataplane_id, target.dataplane_url)
