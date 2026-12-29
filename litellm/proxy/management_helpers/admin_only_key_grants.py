from collections.abc import Collection, Mapping
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

from litellm.constants import ADMIN_ONLY_BATCH_LIMIT_METADATA_KEYS, MODEL_LIMIT_MAX_BORROW_MULTIPLE_METADATA_KEY
from litellm.models.budget import LiteLLM_BudgetTable
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.verification_token import LiteLLM_VerificationToken
from litellm.proxy._types import SpecialMCPServerName
from litellm.proxy.auth.auth_checks import KEY_END_USER_BUDGET_ID_METADATA_FIELD
from litellm.proxy.auth.auth_utils import (
    BUDGET_THROTTLE_METADATA_KEY,
    ESTIMATED_OUTPUT_TOKENS_FIELD,
    ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD,
    VECTOR_STORE_INDEX_GRANTS_METADATA_KEY,
)
from litellm.proxy.common_utils.customer_usage import CUSTOMER_IDENTITY_FIELDS

_ADMIN_ONLY_METADATA_KEYS: Final = (
    "allowed_passthrough_routes",
    VECTOR_STORE_INDEX_GRANTS_METADATA_KEY,
    "disable_global_guardrails",
    "opted_out_global_guardrails",
    BUDGET_THROTTLE_METADATA_KEY,
    KEY_END_USER_BUDGET_ID_METADATA_FIELD,
    ESTIMATED_OUTPUT_TOKENS_FIELD,
    ESTIMATED_OUTPUT_TOKENS_PER_MODEL_FIELD,
    MODEL_LIMIT_MAX_BORROW_MULTIPLE_METADATA_KEY,
    *ADMIN_ONLY_BATCH_LIMIT_METADATA_KEYS,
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


class _ModelBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    budget_limit: object = None
    max_budget: object = None


class _ModelBudgets(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    model_max_budget: Mapping[str, Annotated[_ModelBudget | object, Field(union_mode="left_to_right")]] | None


class _StoredBudgets(_ModelBudgets):
    budget_limits: tuple[object, ...] | None


def key_has_budgets_that_restart_when_regenerated(
    key: LiteLLM_VerificationToken, linked_budget: LiteLLM_BudgetTable | None
) -> bool:
    stored: Final = _StoredBudgets.model_validate(key)
    linked: Final = _ModelBudgets.model_validate(linked_budget).model_max_budget if linked_budget is not None else None
    return bool(stored.budget_limits) or any(
        not isinstance(entry, _ModelBudget) or entry.budget_limit is not None or entry.max_budget is not None
        for entry in (stored.model_max_budget or linked or {}).values()
    )
