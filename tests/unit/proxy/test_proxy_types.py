import asyncio
import hashlib
import importlib
import json
import socket
import subprocess
from typing import Final
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, mock_open, patch

import click
import httpx
import jwt
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm.litellm_core_utils.routing_common_utils import format_fallback_outcome_message



def test_audit_log_masking():
    from datetime import datetime

    from litellm.proxy._types import LiteLLM_AuditLogs

    audit_log = LiteLLM_AuditLogs(
        id="123",
        updated_at=datetime.now(),
        changed_by="test",
        changed_by_api_key="test",
        table_name="LiteLLM_VerificationToken",
        object_id="test",
        action="updated",
        updated_values=json.dumps({"key": "sk-1987657890", "token": "1q2132r222"}),
        before_value=json.dumps({"key": "sk-1987657890", "token": "1q2132r222"}),
    )

    print(audit_log.updated_values)
    json_updated_values = json.loads(audit_log.updated_values)
    assert json_updated_values["token"] == "1q2132r222"
    assert json_updated_values["key"] == "sk-1*****7890"
    assert audit_log.before_value
    json_before_value = json.loads(audit_log.before_value)
    assert json_before_value["token"] == "1q2132r222"
    assert json_before_value["key"] == "sk-1*****7890"


def test_team_membership_null_budget_table():
    """
    Regression test for: LiteLLM_TeamMembership.litellm_budget_table missing = None.
    In Pydantic v2, Optional[T] without a default is required; rows with budget_id=null
    raised a validation error and returned 401.
    Related: https://github.com/BerriAI/litellm/issues/28689
    """
    from litellm.proxy._types import LiteLLM_TeamMembership

    membership = LiteLLM_TeamMembership(user_id="u1", team_id="t1")
    assert membership.litellm_budget_table is None

    membership_explicit = LiteLLM_TeamMembership(
        user_id="u1", team_id="t1", litellm_budget_table=None
    )
    assert membership_explicit.litellm_budget_table is None


def test_internal_jobs_user_has_proxy_admin_role():
    """
    Test that the internal jobs system user has PROXY_ADMIN role.

    This is critical for key rotation to work properly. The system user needs
    PROXY_ADMIN role to bypass team permission checks in
    TeamMemberPermissionChecks.can_team_member_execute_key_management_endpoint()

    Regression test for: https://github.com/BerriAI/litellm/pull/21896
    """
    from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth

    # Get the system user used for internal jobs like key rotation
    system_user = UserAPIKeyAuth.get_litellm_internal_jobs_user_api_key_auth()

    # Verify the system user has PROXY_ADMIN role
    assert system_user.user_role == LitellmUserRoles.PROXY_ADMIN

    # Verify other expected properties
    assert system_user.user_id == "system"
    assert system_user.team_id == "system"
    assert system_user.team_alias == "system"


def test_user_api_key_auth_hashes_authorization_header_form_of_key():
    from litellm.proxy._types import UserAPIKeyAuth

    raw_key = "sk-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    baseline = UserAPIKeyAuth(api_key=raw_key)

    for header_form in (
        f"Bearer {raw_key}",
        f"bearer {raw_key}",
        f"BEARER {raw_key}",
        f"BeArEr {raw_key}",
    ):
        from_header = UserAPIKeyAuth(api_key=header_form)
        assert from_header.api_key == baseline.api_key
        assert from_header.token == baseline.token
        assert not from_header.api_key.lower().startswith("bearer")


@pytest.mark.parametrize("user_id", ["alice", "jane.doe@example.com"])
def test_user_api_key_auth_keeps_its_own_users_jwt_session_key_as_api_key_and_token(user_id: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    session_key: Final = f"jwt-session-{user_id}"
    rebuilt: Final = UserAPIKeyAuth(user_id=user_id, api_key=session_key)

    assert (rebuilt.api_key, rebuilt.token) == (session_key, session_key)


_SIGNED_JWT: Final = jwt.encode({"sub": "alice"}, "a-signing-secret-only-this-test-knows", algorithm="HS256")


@pytest.mark.parametrize(
    ("user_id", "api_key"),
    [
        pytest.param("alice", _SIGNED_JWT, id="a_jwt"),
        pytest.param("alice", f"Bearer {_SIGNED_JWT}", id="a_jwt_in_its_header_form"),
        pytest.param("bob", "jwt-session-jane.doe@example.com", id="another_users_jwt_session_key"),
        pytest.param(None, "jwt-session-jane.doe@example.com", id="a_jwt_session_key_and_no_user"),
        pytest.param(
            "jane.doe@example.com",
            "Bearer jwt-session-jane.doe@example.com",
            id="its_own_jwt_session_key_in_its_header_form",
        ),
    ],
)
def test_user_api_key_auth_hashes_a_three_part_value_that_is_not_its_own_users_jwt_session_key(
    user_id: str | None, api_key: str
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    hashed: Final = "hashed-jwt-" + hashlib.sha256(api_key.removeprefix("Bearer ").encode()).hexdigest()
    rebuilt: Final = UserAPIKeyAuth(user_id=user_id, api_key=api_key)

    assert (rebuilt.api_key, rebuilt.token) == (hashed, hashed)


@pytest.mark.parametrize(
    "claimed",
    [
        pytest.param({"via_trusted_header": True}, id="a_field_custom_auth_or_a_key_row_returns"),
        pytest.param({"jwt_claims": {"via_trusted_header": True}}, id="a_jwt_claim"),
        pytest.param({"metadata": {"via_trusted_header": True}}, id="key_metadata"),
    ],
)
def test_input_cannot_mark_a_caller_as_signed_in_by_a_trusted_header(claimed: dict[str, object]) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    caller: Final = UserAPIKeyAuth.model_validate({"user_id": "alice", **claimed})

    assert caller.via_trusted_header is False
    assert "via_trusted_header" not in caller.model_copy(update={"via_trusted_header": True}).model_dump()


def test_proxy_exception_str_returns_message():
    """ProxyException must stringify to its message: OTEL's
    ``span.record_exception`` and ``str(exc)``-based logging read the string
    form, which was empty pre-fix. The OpenAI-mapped fields must stay intact."""
    from litellm.proxy._types import ProxyException

    msg = "Authentication Error, Invalid proxy server token passed."
    exc = ProxyException(message=msg, type="auth_error", param="key", code=401)

    assert str(exc) == msg
    assert exc.message == msg
    assert exc.to_dict() == {
        "message": msg,
        "type": "auth_error",
        "param": "key",
        "code": "401",
    }


_EMBEDDED_TRACEBACK = (
    "\nTraceback (most recent call last):\n"
    '  File "/srv/app/litellm/main.py", line 42, in completion\n'
    "    deployment.get('api_base')\n"
)
_NO_FALLBACK_NOTE = format_fallback_outcome_message("gemini-bad-extra-body", None, "")
_FALLBACK_TRACEBACK_NOTE = format_fallback_outcome_message(
    "gemini-bad-extra-body",
    ["gpt-mini"],
    "litellm.APIConnectionError: fallback failed"
    + _EMBEDDED_TRACEBACK
    + "AttributeError: 'str' object has no attribute 'get'",
)


@pytest.mark.parametrize(
    ("raised_message", "code", "client_message", "client_code"),
    [
        pytest.param(
            "litellm.APIConnectionError: 'list' object has no attribute 'get'"
            + _EMBEDDED_TRACEBACK
            + "AttributeError: 'list' object has no attribute 'get'",
            500,
            "litellm.APIConnectionError: 'list' object has no attribute 'get'",
            "500",
            id="server-fault",
        ),
        pytest.param(
            "litellm.APIConnectionError: router call failed"
            + _EMBEDDED_TRACEBACK
            + "litellm.RateLimitError: No healthy deployment available for model=gpt-4o",
            500,
            "litellm.APIConnectionError: router call failed",
            "429",
            id="status-read-from-the-whole-text",
        ),
        pytest.param(
            "litellm.APIConnectionError: 'list' object has no attribute 'get'"
            + _EMBEDDED_TRACEBACK
            + "AttributeError: 'list' object has no attribute 'get'"
            + _NO_FALLBACK_NOTE,
            500,
            "litellm.APIConnectionError: 'list' object has no attribute 'get'" + _NO_FALLBACK_NOTE,
            "500",
            id="router-outcome-note-kept",
        ),
        pytest.param(
            "litellm.APIConnectionError: 'list' object has no attribute 'get'"
            + _EMBEDDED_TRACEBACK
            + "AttributeError: 'list' object has no attribute 'get'"
            + _FALLBACK_TRACEBACK_NOTE,
            500,
            "litellm.APIConnectionError: 'list' object has no attribute 'get'"
            + format_fallback_outcome_message(
                "gemini-bad-extra-body",
                ["gpt-mini"],
                "litellm.APIConnectionError: fallback failed",
            ),
            "500",
            id="fallback-failure-traceback-dropped-whole",
        ),
    ],
)
def test_proxy_exception_never_carries_an_embedded_traceback_to_the_client(
    raised_message: str, code: int, client_message: str, client_code: str
) -> None:
    from litellm.proxy._types import ProxyException

    exc = ProxyException(message=raised_message, type="None", param=None, code=code)

    assert exc.message == client_message
    assert str(exc) == client_message
    assert exc.to_dict() == {"message": client_message, "type": "None", "param": None, "code": client_code}


def test_key_request_router_settings_keeps_enable_tag_filtering():
    """``router_settings`` on key requests validates through
    ``UpdateRouterConfig``; a field missing from that model is silently
    dropped at parse time, so a key's "Enable Tag Filtering" toggle would
    never reach the DB even though the team path (plain dict) kept it."""
    from litellm.proxy._types import GenerateKeyRequest

    req = GenerateKeyRequest(router_settings={"enable_tag_filtering": True, "num_retries": 2})

    assert req.router_settings is not None
    dumped = req.router_settings.model_dump(exclude_none=True)
    assert dumped["enable_tag_filtering"] is True
    assert dumped["num_retries"] == 2


def test_update_key_request_requires_a_selector():
    """A request without a key, alias, or fleet key ID fails validation before hitting the endpoint."""
    import pydantic

    from litellm.proxy._types import UpdateKeyRequest

    with pytest.raises(pydantic.ValidationError, match="one of key, key_alias, or fleet_key_id must be provided"):
        UpdateKeyRequest(max_budget=10.0)

    by_key = UpdateKeyRequest(key="sk-9876")
    assert by_key.key == "sk-9876"
    assert by_key.key_alias is None

    by_alias = UpdateKeyRequest(key_alias="my-alias")
    assert by_alias.key is None
    assert by_alias.key_alias == "my-alias"


@pytest.mark.parametrize("request_type", ["new", "update"])
def test_project_io_token_limits_are_stored_in_metadata(request_type):
    from litellm.proxy._types import NewProjectRequest, UpdateProjectRequest

    limits = {
        "model_itpm_limit": {"bedrock_mantle/openai.gpt-oss-120b": 20_000_000},
        "model_otpm_limit": {"bedrock_mantle/openai.gpt-oss-120b": 4_000_000},
    }
    request = (
        NewProjectRequest(team_id="team-1", **limits)
        if request_type == "new"
        else UpdateProjectRequest(project_id="project-1", **limits)
    )

    assert request.metadata == limits
    assert request.model_dump(exclude_none=True)["metadata"] == limits


def test_a_jwt_issuer_must_pick_audience_validation_or_opt_out():
    from pydantic import ValidationError

    from litellm.proxy._types import JWTIssuerConfig

    with pytest.raises(ValidationError, match="must configure audience or set disable_audience_validation"):
        JWTIssuerConfig(issuer="https://issuer.example.com")

    with pytest.raises(ValidationError, match="cannot set audience and disable_audience_validation"):
        JWTIssuerConfig(
            issuer="https://issuer.example.com",
            audience="litellm-proxy",
            disable_audience_validation=True,
        )

    assert JWTIssuerConfig(issuer="https://issuer.example.com", audience="litellm-proxy").audience == "litellm-proxy"
    assert (
        JWTIssuerConfig(issuer="https://issuer.example.com", disable_audience_validation=True).audience
        is None
    )


def test_a_jwt_issuer_rejects_a_field_it_does_not_define():
    from pydantic import ValidationError

    from litellm.proxy._types import JWTIssuerConfig

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        JWTIssuerConfig(issuer="https://issuer.example.com", audience="a", jwks_uri="https://issuer/jwks")


def test_a_temp_budget_needs_both_halves_or_neither():
    from pydantic import ValidationError

    from litellm.proxy._types import UpdateKeyRequest

    with pytest.raises(ValidationError, match="temp_budget_increase and temp_budget_expiry must be set together"):
        UpdateKeyRequest(key="sk-9876", temp_budget_increase=10)

    with pytest.raises(ValidationError, match="temp_budget_increase and temp_budget_expiry must be set together"):
        UpdateKeyRequest(key="sk-9876", temp_budget_expiry="2026-01-01")

    both = UpdateKeyRequest(key="sk-9876", temp_budget_increase=10, temp_budget_expiry="2026-01-01")
    assert both.temp_budget_increase == 10


def test_an_empty_max_budget_is_read_as_no_limit():
    from litellm.proxy._types import GenerateKeyRequest

    assert GenerateKeyRequest(max_budget="").max_budget is None
    assert GenerateKeyRequest(max_budget=25).max_budget == 25


def test_an_organization_member_can_only_take_a_role_the_organization_has():
    from pydantic import ValidationError

    from litellm.proxy._types import LitellmUserRoles, OrganizationMemberUpdateRequest

    with pytest.raises(ValidationError, match="Invalid role"):
        OrganizationMemberUpdateRequest(
            organization_id="org-1", user_id="user-1", role=LitellmUserRoles.PROXY_ADMIN
        )

    allowed = OrganizationMemberUpdateRequest(
        organization_id="org-1", user_id="user-1", role=LitellmUserRoles.ORG_ADMIN
    )
    assert allowed.role == LitellmUserRoles.ORG_ADMIN


def test_an_llm_backed_injection_check_needs_the_call_it_would_make():
    from pydantic import ValidationError

    from litellm.proxy._types import LiteLLMPromptInjectionParams

    for missing in ("llm_api_name", "llm_api_system_prompt", "llm_api_fail_call_string"):
        complete = {
            "llm_api_name": "gpt-4o",
            "llm_api_system_prompt": "is this an injection",
            "llm_api_fail_call_string": "yes",
        }
        del complete[missing]
        with pytest.raises(ValidationError, match=f"{missing} must be provided"):
            LiteLLMPromptInjectionParams(llm_api_check=True, **complete)

    assert LiteLLMPromptInjectionParams(llm_api_check=False).llm_api_name is None


@pytest.mark.parametrize(
    "field, forged, default",
    [
        ("mcp_admitted_user_subject", "someone-else", False),
        ("mcp_source_team_rpm_limits", {"team-1": 10_000}, None),
        ("mcp_session_resource_server_ids", ("server-1",), None),
        ("via_virtual_key", "sk-someone-elses-key", False),
    ],
)
def test_a_server_only_marker_is_not_taken_from_the_caller(field, forged, default):
    from litellm.proxy._types import UserAPIKeyAuth

    auth = UserAPIKeyAuth(api_key="sk-9876", **{field: forged})

    assert getattr(auth, field) == default


@pytest.mark.parametrize("weight", [True, "1", -1, 0, float("inf")])
def test_key_and_team_weights_reject_invalid_numeric_values(weight: bool | str | int | float) -> None:
    from pydantic import ValidationError
    from litellm.proxy._types import GenerateKeyRequest, NewTeamRequest

    for request_type in (GenerateKeyRequest, NewTeamRequest):
        with pytest.raises(ValidationError):
            request_type(router_settings={"weights": {"group": {"id": weight}}})
