from typing import Final

from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from litellm.proxy.control_plane.auth.rbac import Principal, Scope
from litellm.proxy.control_plane.common.exceptions import ControlPlaneException, forbidden
from litellm.proxy.control_plane.dataplanes.registry import Dataplane, DataplaneRegistry
from litellm.proxy.control_plane.fleet.team_dataplanes import BudgetUnreachable, service_dataplane
from litellm.proxy.control_plane.store.state import Snapshot

STORE_ERRORS: Final = (SQLAlchemyError, RedisError, OSError)


def require_scope(snapshot: Snapshot, principal: Principal, scope: Scope) -> None:
    granted: Final = principal.token_kind == "master_key" or scope in snapshot.policy.grant(principal.roles)
    if not principal.has_scope(scope) or not granted:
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
