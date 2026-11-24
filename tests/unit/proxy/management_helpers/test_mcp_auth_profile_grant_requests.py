from typing import Final

import pytest
from fastapi import HTTPException

from litellm.proxy.management_helpers.mcp_auth_profile_grant_requests import (
    UNWRITTEN_GRANTS,
    GrantRefuser,
    refuse_auth_profile_grants,
    refuse_unwritten_grants,
    requested_grants,
    sent_grants,
    without_auth_profile_grants,
)
from litellm.types.proxy.management_endpoints.request_base import LiteLLM_ObjectPermissionBase

_GRANTS: Final = {"tickets": "Reader"}


def test_a_request_dump_never_carries_the_grants_so_nothing_downstream_writes_them() -> None:
    sent: Final = LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"], mcp_auth_profiles=_GRANTS)
    plain: Final = LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"])

    assert sent.model_dump() == plain.model_dump()
    assert sent.model_dump(exclude_unset=True) == plain.model_dump(exclude_unset=True)
    assert sent.model_dump_json() == plain.model_dump_json()
    assert sent.mcp_auth_profiles == _GRANTS


@pytest.mark.parametrize(
    ("permission", "expected"),
    [
        (None, None),
        (LiteLLM_ObjectPermissionBase(), None),
        (LiteLLM_ObjectPermissionBase(mcp_auth_profiles=_GRANTS), _GRANTS),
        (LiteLLM_ObjectPermissionBase(mcp_auth_profiles={}), {}),
        ({"mcp_servers": ["tickets"]}, None),
        ({"mcp_auth_profiles": _GRANTS}, _GRANTS),
        ("not a permission", None),
    ],
)
def test_sent_grants_tells_omitted_from_cleared_from_set(permission: object, expected: object) -> None:
    assert sent_grants(permission) == expected


@pytest.mark.parametrize("sent", [_GRANTS, {}])
def test_a_non_carrier_refuses_any_sent_grant_map_including_the_empty_one(sent: dict[str, str]) -> None:
    with pytest.raises(HTTPException) as refused:
        refuse_auth_profile_grants("customer", LiteLLM_ObjectPermissionBase(mcp_auth_profiles=sent))

    assert (refused.value.status_code, refused.value.detail) == (
        400,
        {"error": "mcp_auth_profiles can be set on keys, teams and agents, not on a customer."},
    )


@pytest.mark.parametrize(
    ("carrier", "named"),
    [("user", "a user"), ("organization", "an organization"), ("customer", "a customer"), ("project", "a project")],
)
def test_each_refusal_names_its_carrier_with_the_right_article(carrier: GrantRefuser, named: str) -> None:
    with pytest.raises(HTTPException) as refused:
        refuse_auth_profile_grants(carrier, {"mcp_auth_profiles": {}})

    assert refused.value.detail == {"error": f"mcp_auth_profiles can be set on keys, teams and agents, not on {named}."}


def test_a_carrier_that_does_not_write_grants_yet_refuses_any_sent_map() -> None:
    with pytest.raises(HTTPException) as refused:
        refuse_unwritten_grants({"mcp_auth_profiles": {}})

    assert (refused.value.status_code, refused.value.detail) == (400, {"error": UNWRITTEN_GRANTS})
    assert refuse_unwritten_grants({"models": []}) is None


@pytest.mark.parametrize("permission", [None, LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"]), {"models": []}])
def test_a_non_carrier_accepts_a_permission_without_grants(permission: object) -> None:
    assert refuse_auth_profile_grants("user", permission) is None


def test_stripping_grants_keeps_every_other_permission_field() -> None:
    permission: Final = {"mcp_servers": ["tickets"], "mcp_auth_profiles": _GRANTS, "models": ["m"]}

    assert without_auth_profile_grants(permission) == {"mcp_servers": ["tickets"], "models": ["m"]}
    assert "mcp_auth_profiles" in permission


@pytest.mark.parametrize(
    ("permission", "expected"),
    [
        (None, None),
        (LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"]), None),
        (LiteLLM_ObjectPermissionBase(mcp_auth_profiles={}), {}),
        (LiteLLM_ObjectPermissionBase(mcp_auth_profiles=_GRANTS), _GRANTS),
    ],
)
def test_an_admin_request_reads_omitted_cleared_and_set_grants(permission: object, expected: object) -> None:
    assert requested_grants(permission, is_proxy_admin=True) == expected


def test_a_non_admin_that_sends_grants_is_refused_and_one_that_does_not_is_not() -> None:
    assert requested_grants(LiteLLM_ObjectPermissionBase(mcp_servers=["tickets"]), is_proxy_admin=False) is None
    with pytest.raises(HTTPException) as refused:
        requested_grants(LiteLLM_ObjectPermissionBase(mcp_auth_profiles={}), is_proxy_admin=False)

    assert refused.value.status_code == 403


@pytest.mark.parametrize(
    "sent",
    [
        {"mcp_auth_profiles": ["tickets"]},
        {"mcp_auth_profiles": {"tickets": 7}},
        {"mcp_auth_profiles": {"n": "p"} | {str(i): "p" for i in range(300)}},
    ],
)
def test_malformed_or_oversized_grants_from_an_untyped_payload_are_a_400(sent: dict[str, object]) -> None:
    with pytest.raises(HTTPException) as refused:
        requested_grants(sent, is_proxy_admin=True)

    assert refused.value.status_code == 400
