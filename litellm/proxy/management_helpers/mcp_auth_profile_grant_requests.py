from collections.abc import Mapping
from typing import Final, Literal, TypeAlias

from fastapi import HTTPException, status

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.management_helpers.mcp_auth_profile_grants import describe_grant_error, parse_grants
from litellm.types.proxy.management_endpoints.request_base import LiteLLM_ObjectPermissionBase

GRANTS_FIELD: Final = "mcp_auth_profiles"
GrantRefuser: TypeAlias = Literal["user", "organization", "customer", "project"]
_NAMED: Final = {"user": "a user", "organization": "an organization", "customer": "a customer", "project": "a project"}
UNWRITTEN_GRANTS: Final = "mcp_auth_profiles cannot be set on this route yet."


def sent_grants(object_permission: object) -> object | None:
    if isinstance(object_permission, LiteLLM_ObjectPermissionBase):
        return object_permission.mcp_auth_profiles
    fields: Final = as_str_mapping(object_permission)
    return None if fields is None else fields.get(GRANTS_FIELD)


def refuse_auth_profile_grants(carrier: GrantRefuser, object_permission: object) -> None:
    if sent_grants(object_permission) is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"mcp_auth_profiles can be set on keys, teams and agents, not on {_NAMED[carrier]}."},
        )


def refuse_unwritten_grants(object_permission: object) -> None:
    """A grant carrier whose route does not write grants yet refuses them instead of dropping them."""
    if sent_grants(object_permission) is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": UNWRITTEN_GRANTS})


def without_auth_profile_grants(permission: Mapping[str, object]) -> Mapping[str, object]:
    return {field: value for field, value in permission.items() if field != GRANTS_FIELD}


ADMIN_ONLY_GRANTS: Final = "Only a proxy admin can set mcp_auth_profiles."


def requested_grants(object_permission: object, *, is_proxy_admin: bool) -> Mapping[str, str] | None:
    """The grant map a request sends, ``None`` when it sends none. A non-admin is refused before any lookup."""
    sent: Final = sent_grants(object_permission)
    if sent is None:
        return None
    if not is_proxy_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"error": ADMIN_ONLY_GRANTS})
    parsed: Final = parse_grants(sent)
    if isinstance(parsed, Mapping):
        return parsed
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail={"error": describe_grant_error(parsed)})
