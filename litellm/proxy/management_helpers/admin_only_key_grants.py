from collections.abc import Collection, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.proxy._types import SpecialMCPServerName
from litellm.proxy.auth.auth_utils import BUDGET_THROTTLE_METADATA_KEY, VECTOR_STORE_INDEX_GRANTS_METADATA_KEY
from litellm.proxy.common_utils.customer_usage import CUSTOMER_IDENTITY_FIELDS

_ADMIN_ONLY_METADATA_KEYS: Final = (
    "allowed_passthrough_routes",
    VECTOR_STORE_INDEX_GRANTS_METADATA_KEY,
    "disable_global_guardrails",
    "opted_out_global_guardrails",
    BUDGET_THROTTLE_METADATA_KEY,
    *CUSTOMER_IDENTITY_FIELDS,
)


class _StoredGrants(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    permissions: Mapping[str, object] | None
    agent_id: str | None
    config: Mapping[str, object] | None
    allowed_routes: tuple[object, ...] | None
    metadata: Mapping[str, object] | None
    access_group_ids: tuple[str, ...] | None


def key_has_admin_only_grants(
    key: LiteLLM_VerificationToken,
    object_permission: LiteLLM_ObjectPermissionTable | None,
    member_allowed_routes: Collection[str],
    team_access_group_ids: Collection[str],
) -> bool:
    stored: Final = _StoredGrants.model_validate(key)
    return (
        bool(stored.permissions)
        or stored.agent_id is not None
        or bool((stored.config or {}).get("model_list"))
        or any(route not in member_allowed_routes for route in stored.allowed_routes or ())
        or any(group not in team_access_group_ids for group in stored.access_group_ids or ())
        or any((stored.metadata or {}).get(name) for name in _ADMIN_ONLY_METADATA_KEYS)
        or (object_permission is not None and _object_permission_has_admin_only_grants(object_permission))
    )


def _object_permission_has_admin_only_grants(permission: LiteLLM_ObjectPermissionTable) -> bool:
    return (
        bool(permission.mcp_auth_profiles)
        or bool(permission.apps)
        or SpecialMCPServerName.all_proxy_servers.value in (permission.mcp_servers or ())
    )
