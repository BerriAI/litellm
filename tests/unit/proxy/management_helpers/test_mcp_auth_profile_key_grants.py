from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, ValidationError

from litellm.proxy._types import (
    GenerateKeyRequest,
    LitellmUserRoles,
    RegenerateKeyRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_helpers.mcp_auth_assignment_types import ReplaceAssignment, requested_assignment
from litellm.proxy.management_helpers.mcp_auth_profile_key_grants import requested_grants
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequestItem


@pytest.mark.parametrize("permission", [{}, {"mcp_auth_profiles": None}, {"mcp_auth_profiles": {}}])
def test_ordinary_key_permissions_do_not_serialize_a_grant(permission: Mapping[str, object]) -> None:
    request: Final = GenerateKeyRequest.model_validate(
        {"object_permission": {"mcp_servers": ["tickets"], **permission}}
    )
    assert request.model_dump(exclude_unset=True) == {"object_permission": {"mcp_servers": ["tickets"]}}


@pytest.mark.parametrize("request_type", [UpdateKeyRequest, RegenerateKeyRequest])
def test_key_edits_keep_the_sent_account_map(
    request_type: type[UpdateKeyRequest] | type[RegenerateKeyRequest],
) -> None:
    request: Final = request_type.model_validate(
        {"key": "key-hash", "object_permission": {"mcp_auth_profiles": {"tickets": "Reader"}}}
    )
    assert requested_assignment(request.object_permission) == ReplaceAssignment({"tickets": "Reader"})


@pytest.mark.parametrize("request_type", [UpdateKeyRequest, BulkUpdateKeyRequestItem, RegenerateKeyRequest])
def test_key_edits_publish_the_account_map(request_type: type[BaseModel]) -> None:
    published: Final = request_type.model_json_schema()["properties"]["object_permission"]
    assert {"$ref": "#/$defs/PermissionWithAccounts"} in published["anyOf"], published


@pytest.mark.parametrize("size", [1, 256, 257])
def test_mcp_auth_profile_grant_limit(size: int) -> None:
    grants: Final = {str(index): "Reader" for index in range(size)}
    payload: Final = {"object_permission": {"mcp_servers": list(grants), "mcp_auth_profiles": grants}}
    if size > 256:
        with pytest.raises(ValidationError, match="256"):
            GenerateKeyRequest.model_validate(payload)
        return
    request: Final = GenerateKeyRequest.model_validate(payload)
    assert request.model_dump(exclude_unset=True) == {"object_permission": {"mcp_servers": list(grants)}}


@pytest.mark.parametrize("profile", ["Reader", "default"])
def test_only_proxy_admins_can_pin_an_upstream_identity(profile: str) -> None:
    permission: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": profile}}
    request: Final = GenerateKeyRequest.model_validate({"object_permission": permission})
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER)
    with pytest.raises(HTTPException) as error:
        requested_grants(request, caller)
    assert error.value.status_code == 403
    assert "mcp_auth_profiles" in error.value.detail
