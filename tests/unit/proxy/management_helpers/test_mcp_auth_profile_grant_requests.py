from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import HTTPException
from hypothesis import given
from hypothesis import strategies as st
from pydantic import TypeAdapter, ValidationError

from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import (
    UNWRITTEN_GRANTS,
    GrantCarrier,
    GrantRefuser,
    refuse_auth_profile_grants,
    refuse_unwritten_grants,
    requested_grants,
    strip_default_team_grants,
)
from litellm.types.agents import AgentConfig
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.proxy.management_endpoints.internal_user_endpoints import BulkNewUserRequest, BulkUpdateUserRequest
from litellm.types.proxy.management_endpoints.key_management_endpoints import BulkUpdateKeyRequest
from litellm.types.proxy.management_endpoints.key_requests import GenerateKeyRequest, UpdateKeyRequest
from litellm.types.proxy.management_endpoints.request_base import LiteLLM_ObjectPermissionBase

_SENT_VALUES: Final = ({"tickets": "Reader"}, {}, "x", [], 7)
_AGENT_CONFIG: Final = TypeAdapter(AgentConfig)


@pytest.mark.parametrize("sent", _SENT_VALUES)
def test_any_sent_grant_value_is_noted_and_never_reaches_a_dump(sent: object) -> None:
    permission: Final = LiteLLM_ObjectPermissionBase.model_validate(
        {"mcp_servers": ["tickets"], "mcp_auth_profiles": sent}
    )

    assert permission.sends_auth_profile_grants is True
    assert permission.model_dump() == LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"]).model_dump()
    assert permission.model_fields_set == {"mcp_servers"}


@pytest.mark.parametrize("fields", [{}, {"mcp_servers": ["tickets"]}, {"mcp_auth_profiles": None}])
def test_an_omitted_or_null_grant_is_not_sent(fields: Mapping[str, object]) -> None:
    assert LiteLLM_ObjectPermissionBase.model_validate(fields).sends_auth_profile_grants is False


def test_the_openapi_schema_does_not_offer_the_grant_field() -> None:
    assert "mcp_auth_profiles" not in str(LiteLLM_ObjectPermissionBase.model_json_schema())
    assert "mcp_auth_profiles" not in str(_AGENT_CONFIG.json_schema())


@pytest.mark.parametrize(
    ("carrier", "named"),
    [("user", "a user"), ("organization", "an organization"), ("customer", "a customer"), ("project", "a project")],
)
def test_each_refusal_names_its_carrier_with_the_right_article(carrier: GrantRefuser, named: str) -> None:
    with pytest.raises(HTTPException) as refused:
        refuse_auth_profile_grants(carrier, LiteLLM_ObjectPermissionBase.model_validate({"mcp_auth_profiles": {}}))

    assert (refused.value.status_code, refused.value.detail) == (
        400,
        {"error": f"mcp_auth_profiles cannot be set on {named}."},
    )


@pytest.mark.parametrize("permission", [None, LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"])])
def test_a_non_carrier_accepts_a_permission_without_grants(permission: LiteLLM_ObjectPermissionBase | None) -> None:
    assert refuse_auth_profile_grants("user", permission) is None


@given(
    sent=st.recursive(
        st.booleans() | st.integers() | st.text(max_size=16),
        lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=16), children, max_size=3),
        max_leaves=8,
    )
)
def test_model_and_agent_permissions_refuse_every_non_null_grant_equally(sent: object) -> None:
    fields: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": sent}
    agent: Final = _AGENT_CONFIG.validate_python({"agent_name": "a", "object_permission": fields})
    permission: Final = LiteLLM_ObjectPermissionBase.model_validate(fields)
    for carrier in (permission, agent.get("object_permission")):
        with pytest.raises(HTTPException) as refused:
            refuse_unwritten_grants(carrier)
        assert (refused.value.status_code, refused.value.detail) == (400, {"error": UNWRITTEN_GRANTS})


def test_an_agent_permission_with_a_null_grant_is_accepted() -> None:
    assert refuse_unwritten_grants({"mcp_servers": [], "mcp_auth_profiles": None}) is None


def test_a_key_batch_refuses_a_malformed_grant_on_its_own_item_and_still_validates_other_fields() -> None:
    batch: Final = BulkUpdateKeyRequest.model_validate(
        {
            "keys": [
                {"key": "first", "object_permission": {"mcp_auth_profiles": "invalid"}},
                {"key": "second", "object_permission": {"mcp_servers": ["tickets"]}},
            ]
        }
    )
    with pytest.raises(HTTPException, match="cannot be set"):
        refuse_unwritten_grants(batch.keys[0].object_permission)
    assert refuse_unwritten_grants(batch.keys[1].object_permission) is None
    with pytest.raises(ValidationError, match="mcp_servers"):
        BulkUpdateKeyRequest.model_validate(
            {"keys": [{"key": "first", "object_permission": {"mcp_servers": "invalid"}}]}
        )


def test_user_batches_keep_malformed_grants_on_the_submitted_row() -> None:
    payload: Final = {"users": [{"user_id": "first", "object_permission": {"mcp_auth_profiles": "invalid"}}]}
    create: Final = BulkNewUserRequest.model_validate(payload)
    update: Final = BulkUpdateUserRequest.model_validate(payload)
    assert update.users is not None
    for row in (create.users[0], update.users[0]):
        with pytest.raises(HTTPException, match="cannot be set on a user"):
            refuse_auth_profile_grants("user", row.object_permission)


def test_team_defaults_ignore_inherited_grants_and_keep_ordinary_fields() -> None:
    defaults: Final[Mapping[str, object]] = {
        "rpm_limit": 25,
        "object_permission": {"mcp_auth_profiles": {}, "mcp_servers": ["tickets"]},
    }
    assert strip_default_team_grants(defaults) == {"rpm_limit": 25, "object_permission": {"mcp_servers": ["tickets"]}}
    assert defaults["object_permission"] == {"mcp_auth_profiles": {}, "mcp_servers": ["tickets"]}


_GRANTS: Final = {"tickets": "Reader", "wiki": "default"}
_ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
_NON_ADMINS: Final = (
    UserAPIKeyAuth(user_role=LitellmUserRoles.INTERNAL_USER),
    UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY),
    UserAPIKeyAuth(user_role=LitellmUserRoles.ORG_ADMIN),
)


def _key_permission(grants: object) -> LiteLLM_ObjectPermissionBase | None:
    return UpdateKeyRequest.model_validate(
        {"key": "k", "object_permission": {"mcp_auth_profiles": grants}}
    ).object_permission


@pytest.mark.parametrize(
    ("permission", "expected"),
    [
        (None, None),
        (LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"]), None),
        (LiteLLM_ObjectPermissionBase.model_validate({"mcp_auth_profiles": None}), None),
        (LiteLLM_ObjectPermissionBase.model_validate({"mcp_auth_profiles": {}}), {}),
        (LiteLLM_ObjectPermissionBase.model_validate({"mcp_auth_profiles": _GRANTS}), _GRANTS),
        (_key_permission(None), None),
        (_key_permission({}), {}),
        (_key_permission(_GRANTS), _GRANTS),
        ({"mcp_servers": ["tickets"]}, None),
        ({"mcp_auth_profiles": None}, None),
        ({"mcp_auth_profiles": {}}, {}),
        ({"mcp_auth_profiles": _GRANTS}, _GRANTS),
    ],
)
def test_an_admin_request_reads_omitted_and_null_as_keep_empty_as_clear_and_a_map_as_set(
    permission: GrantCarrier, expected: object
) -> None:
    assert requested_grants(permission, _ADMIN) == expected


@pytest.mark.parametrize("caller", _NON_ADMINS)
@pytest.mark.parametrize("permission", [None, {}, {"mcp_auth_profiles": None}, _key_permission(None)])
def test_a_non_admin_may_leave_grants_unspecified(permission: GrantCarrier, caller: UserAPIKeyAuth) -> None:
    assert requested_grants(permission, caller) is None


@pytest.mark.parametrize("caller", _NON_ADMINS)
@pytest.mark.parametrize("grants", [{}, _GRANTS, ["tickets"], {"tickets": 7}])
def test_a_non_admin_is_refused_any_grant_value_before_it_is_parsed(grants: object, caller: UserAPIKeyAuth) -> None:
    carriers: Final[tuple[GrantCarrier, ...]] = (_key_permission(grants), {"mcp_auth_profiles": grants})
    for permission in carriers:
        with pytest.raises(HTTPException) as refused:
            requested_grants(permission, caller)

        assert (refused.value.status_code, refused.value.detail) == (
            403,
            {"error": "Only a proxy admin can set mcp_auth_profiles."},
        )


@pytest.mark.parametrize("grants", ["tickets", ["tickets"], {"tickets": 7}, {"tickets": ["Reader"]}, {"tickets": None}])
def test_a_grant_value_that_is_not_a_map_of_strings_is_a_400_that_does_not_echo_it(grants: object) -> None:
    carriers: Final[tuple[GrantCarrier, ...]] = (_key_permission(grants), {"mcp_auth_profiles": grants})
    for permission in carriers:
        with pytest.raises(HTTPException) as refused:
            requested_grants(permission, _ADMIN)

        assert (refused.value.status_code, refused.value.detail) == (
            400,
            {"error": "mcp_auth_profiles must map each MCP server id to an auth profile id."},
        )


def test_a_grant_map_may_name_at_most_256_servers() -> None:
    largest: Final = {f"server-{i}": "Reader" for i in range(256)}

    assert requested_grants(_key_permission(largest), _ADMIN) == largest
    with pytest.raises(HTTPException) as refused:
        requested_grants(_key_permission({**largest, "server-256": "Reader"}), _ADMIN)
    assert (refused.value.status_code, refused.value.detail) == (
        400,
        {"error": "mcp_auth_profiles can name at most 256 MCP servers."},
    )


@given(st.dictionaries(st.text(max_size=24), st.text(max_size=24), max_size=8))
def test_key_creation_keeps_grant_ids_verbatim_and_out_of_ordinary_permissions(grants: dict[str, str]) -> None:
    request: Final = GenerateKeyRequest.model_validate(
        {"object_permission": {"mcp_servers": list(grants), "mcp_auth_profiles": grants}}
    )

    assert requested_grants(request.object_permission, _ADMIN) == grants
    assert request.model_dump(exclude_unset=True)["object_permission"] == {"mcp_servers": list(grants)}
