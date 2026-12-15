from collections.abc import Mapping
from typing import Final, Literal, TypeAlias

from fastapi import HTTPException, status

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.agents import AgentObjectPermission
from litellm.types.proxy.management_endpoints.request_base import (
    MCP_AUTH_PROFILES_FIELD,
    LiteLLM_ObjectPermissionBase,
    carries_auth_profile_grants,
)

GrantRefuser: TypeAlias = Literal["user", "organization", "customer", "project"]
_NAMED: Final = {"user": "a user", "organization": "an organization", "customer": "a customer", "project": "a project"}
UNWRITTEN_GRANTS: Final = "mcp_auth_profiles cannot be set on this route yet."


def auth_profile_grant_refusal(
    carrier: GrantRefuser, object_permission: LiteLLM_ObjectPermissionBase | None
) -> str | None:
    if object_permission is None or not object_permission.sends_auth_profile_grants:
        return None
    return f"mcp_auth_profiles cannot be set on {_NAMED[carrier]}."


def _refuse(message: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": message})


def refuse_auth_profile_grants(carrier: GrantRefuser, object_permission: LiteLLM_ObjectPermissionBase | None) -> None:
    if (refusal := auth_profile_grant_refusal(carrier, object_permission)) is not None:
        raise _refuse(refusal)


def refuse_unwritten_grants(object_permission: LiteLLM_ObjectPermissionBase | AgentObjectPermission | None) -> None:
    sent: Final = (
        object_permission.sends_auth_profile_grants
        if isinstance(object_permission, LiteLLM_ObjectPermissionBase)
        else object_permission is not None and carries_auth_profile_grants(object_permission)
    )
    if sent:
        raise _refuse(UNWRITTEN_GRANTS)


def refuse_default_grants(
    setting: Literal["default_internal_user_params", "default_key_generate_params"], object_permission: object
) -> None:
    permission: Final = as_str_mapping(object_permission)
    if permission is not None and carries_auth_profile_grants(permission):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": f"Remove litellm_settings.{setting}.object_permission.mcp_auth_profiles. "
                "Default grants are not supported."
            },
        )


def strip_default_team_grants(defaults: Mapping[str, object]) -> Mapping[str, object]:
    if (permission := as_str_mapping(defaults.get("object_permission"))) is None:
        return defaults
    return {**defaults, "object_permission": {k: v for k, v in permission.items() if k != MCP_AUTH_PROFILES_FIELD}}
