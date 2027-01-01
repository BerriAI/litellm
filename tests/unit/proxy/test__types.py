import hashlib
import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final

import pytest
from botocore.exceptions import ClientError
from pydantic import BaseModel, ValidationError

from litellm.proxy._types import (
    ROLES_WITHIN_ORG,
    BudgetNewRequest,
    ChangePasswordRequest,
    ConfigGeneralSettings,
    GenerateKeyRequest,
    GenerateKeyResponse,
    KeyRequest,
    LiteLLM_AuditLogs,
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    LiteLLM_OrganizationTableUpdate,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    NewCustomerRequest,
    NewMCPServerRequest,
    NewOrganizationRequest,
    NewTeamRequest,
    NewUserRequest,
    NewUserResponse,
    OrganizationMemberUpdateRequest,
    OrganizationUpdateRequestV2,
    ProxyException,
    RegenerateKeyRequest,
    ResetSpendRequest,
    UpdateCustomerRequest,
    UpdateKeyRequest,
    UpdateMCPServerRequest,
    UpdateTeamRequest,
    UpdateUserRequest,
    UpdateUserRequestNoUserIDorEmail,
    UserAPIKeyAuth,
)

SERVER_ONLY_MARKERS = (
    "requires_fresh_policy",
    "mcp_explicit_grants_only",
    "managed_agent_context",
    "managed_agent_policy",
    "invoked_agent_id",
    "invoked_agent_policy",
    "agent_invocation_cost",
    "billing_agent_policy",
    "mcp_admitted_user_subject",
    "mcp_source_team_rpm_limits",
    "mcp_session_resource_server_ids",
    "via_virtual_key",
)
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter


@pytest.mark.parametrize(
    "request_type", [NewOrganizationRequest, LiteLLM_OrganizationTableUpdate, OrganizationUpdateRequestV2]
)
@pytest.mark.parametrize("invalid", [{"0": ["ops@example.com"]}, {"101": ["ops@example.com"]}, {"50": []}])
def test_organization_writes_reject_invalid_budget_alert_thresholds(
    request_type: type[BaseModel], invalid: object
) -> None:
    with pytest.raises(ValidationError, match="max_budget_alert_emails"):
        request_type.model_validate({"organization_alias": "lab", "metadata": {"max_budget_alert_emails": invalid}})


def _server_only_marker_value(marker: str, value: str) -> str | tuple[str, ...]:
    return (value,) if marker == "mcp_session_resource_server_ids" else value


@pytest.mark.parametrize("marker", SERVER_ONLY_MARKERS)
def test_a_caller_cannot_forge_a_server_only_marker_through_the_constructor(marker):
    marker_value: Final = _server_only_marker_value(marker, "forged-by-caller")
    auth = UserAPIKeyAuth(**{marker: marker_value})

    assert getattr(auth, marker) != marker_value


@pytest.mark.parametrize("marker", SERVER_ONLY_MARKERS)
def test_a_caller_cannot_forge_a_server_only_marker_through_model_validate(marker):
    marker_value: Final = _server_only_marker_value(marker, "forged-by-caller")
    auth = UserAPIKeyAuth.model_validate({marker: marker_value})

    assert getattr(auth, marker) != marker_value


@pytest.mark.parametrize("marker", SERVER_ONLY_MARKERS)
def test_the_server_sets_a_marker_by_assignment_after_construction(marker):
    auth = UserAPIKeyAuth()
    marker_value: Final = _server_only_marker_value(marker, "set-by-the-server")

    setattr(auth, marker, marker_value)

    assert getattr(auth, marker) == marker_value


def test_a_virtual_key_is_hashed_out_of_the_auth_object():
    raw_key = "sk-9876567890abcdefghij"

    auth = UserAPIKeyAuth(api_key=raw_key)

    assert auth.api_key != raw_key
    assert auth.token == auth.api_key


def test_a_bearer_prefixed_key_hashes_the_same_as_the_bare_key():
    raw_key = "sk-9876567890abcdefghij"

    assert UserAPIKeyAuth(api_key=f"Bearer {raw_key}").token == UserAPIKeyAuth(api_key=raw_key).token


def test_an_absent_api_key_leaves_the_token_unset():
    auth = UserAPIKeyAuth()

    assert auth.api_key is None
    assert auth.token is None


AUDIENCE_CASES = (
    ("https://litellm.example.com", False, True),
    (None, True, True),
    (None, False, False),
    ("https://litellm.example.com", True, False),
)


@pytest.mark.parametrize(("audience", "disable_audience_validation", "is_accepted"), AUDIENCE_CASES)
def test_a_jwt_issuer_must_name_an_audience_or_opt_out_of_one_but_never_both(
    audience, disable_audience_validation, is_accepted
):
    from litellm.proxy._types import JWTIssuerConfig

    fields = {
        "issuer": "https://idp.example.com",
        "audience": audience,
        "disable_audience_validation": disable_audience_validation,
    }

    if is_accepted:
        config = JWTIssuerConfig(**fields)
        assert config.audience == audience
        assert config.disable_audience_validation is disable_audience_validation
        return

    with pytest.raises(ValidationError):
        JWTIssuerConfig(**fields)


@pytest.mark.parametrize("trust_domain", ("example.org", "a-b_c.0-9"))
def test_a_spiffe_issuer_loads_with_a_bare_lowercase_trust_domain(trust_domain: str) -> None:
    from litellm.proxy._types import JWTIssuerConfig

    config: Final = JWTIssuerConfig(
        issuer="https://spire.example", audience="litellm", spiffe_trust_domain=trust_domain
    )

    assert config.spiffe_trust_domain == trust_domain


@pytest.mark.parametrize(
    ("fields", "message"),
    (
        pytest.param({"spiffe_trust_domain": "spiffe://example.org"}, "lowercase SPIFFE trust domain", id="spiffe_id"),
        pytest.param({"spiffe_trust_domain": "Example.org"}, "lowercase SPIFFE trust domain", id="uppercase"),
        pytest.param({"spiffe_trust_domain": ""}, "lowercase SPIFFE trust domain", id="empty"),
        pytest.param({"spiffe_trust_domain": "example.org:8443"}, "lowercase SPIFFE trust domain", id="port"),
        pytest.param({"spiffe_trust_domain": "example.org\n"}, "lowercase SPIFFE trust domain", id="newline"),
        pytest.param({"spiffe_trust_domain": "a" * 256}, "lowercase SPIFFE trust domain", id="too_long"),
        pytest.param(
            {"spiffe_trust_domain": "example.org", "audience": None, "disable_audience_validation": True},
            "needs audience validation",
            id="audience_validation_off",
        ),
    ),
)
def test_a_spiffe_issuer_that_cannot_be_trusted_fails_to_load(
    fields: Mapping[str, str | bool | None], message: str
) -> None:
    from litellm.proxy._types import JWTIssuerConfig

    with pytest.raises(ValidationError, match=message):
        JWTIssuerConfig(**{"issuer": "https://spire.example", "audience": "litellm", **fields})


@pytest.mark.parametrize("sent", (True, False))
def test_a_boolean_spend_reset_is_refused_rather_than_read_as_a_number(sent):
    with pytest.raises(ValidationError):
        ResetSpendRequest(reset_to=sent)


@pytest.mark.parametrize(("sent", "expected"), ((0, 0.0), (12, 12.0), (4.25, 4.25), ("7.5", 7.5)))
def test_a_numeric_spend_reset_is_kept_as_that_number(sent, expected):
    assert ResetSpendRequest(reset_to=sent).reset_to == expected


TEMP_BUDGET_CASES = (
    (None, None, True),
    (10.0, "2026-01-01T00:00:00", True),
    (10.0, None, False),
    (None, "2026-01-01T00:00:00", False),
)


@pytest.mark.parametrize(("increase", "expiry", "is_accepted"), TEMP_BUDGET_CASES)
def test_a_temporary_budget_needs_both_an_amount_and_an_expiry(increase, expiry, is_accepted):
    fields = {"key": "sk-abc", "temp_budget_increase": increase, "temp_budget_expiry": expiry}

    if is_accepted:
        assert UpdateKeyRequest(**fields).temp_budget_increase == increase
        return

    with pytest.raises(ValidationError):
        UpdateKeyRequest(**fields)


KEY_IDENTIFIER_CASES = (
    ({"key": "sk-abc"}, True),
    ({"key_alias": "my-alias"}, True),
    ({"key": "sk-abc", "key_alias": "my-alias"}, True),
    ({}, False),
)


@pytest.mark.parametrize(("fields", "is_accepted"), KEY_IDENTIFIER_CASES)
def test_a_key_update_must_say_which_key_it_updates(fields, is_accepted):
    if is_accepted:
        assert UpdateKeyRequest(**fields) is not None
        return

    with pytest.raises(ValidationError):
        UpdateKeyRequest(**fields)


KEY_LOOKUP_CASES = (
    ({"keys": ["sk-abc"]}, True),
    ({"key_aliases": ["my-alias"]}, True),
    ({}, False),
    ({"keys": []}, False),
    ({"keys": [], "key_aliases": []}, False),
)


@pytest.mark.parametrize(("fields", "is_accepted"), KEY_LOOKUP_CASES)
def test_a_key_lookup_naming_nothing_is_refused_rather_than_matching_everything(fields, is_accepted):
    if is_accepted:
        assert KeyRequest(**fields) is not None
        return

    with pytest.raises(ValidationError):
        KeyRequest(**fields)


@pytest.mark.parametrize("role", ROLES_WITHIN_ORG)
def test_an_organization_member_may_hold_a_role_that_exists_within_an_organization(role):
    request = OrganizationMemberUpdateRequest(organization_id="org-1", user_id="user-1", role=role)

    assert request.role == role


ROLES_OUTSIDE_ORG = tuple(role for role in LitellmUserRoles if role not in ROLES_WITHIN_ORG)


@pytest.mark.parametrize("role", ROLES_OUTSIDE_ORG)
def test_an_organization_member_cannot_be_given_a_role_that_lives_outside_the_organization(role):
    with pytest.raises(ValidationError):
        OrganizationMemberUpdateRequest(organization_id="org-1", user_id="user-1", role=role)


def test_an_empty_max_budget_from_a_form_post_reads_as_no_budget_not_as_zero():
    assert GenerateKeyRequest(max_budget="").max_budget is None


@pytest.mark.parametrize("sent", (0, 0.0, 25.5))
def test_a_max_budget_that_was_actually_sent_is_kept(sent):
    assert GenerateKeyRequest(max_budget=sent).max_budget == sent


RATE_LIMIT_REQUESTS: Final = (
    (GenerateKeyRequest, {}),
    (RegenerateKeyRequest, {}),
    (UpdateKeyRequest, {"key": "sk-test"}),
    (NewUserRequest, {}),
    (UpdateUserRequestNoUserIDorEmail, {}),
    (UpdateUserRequest, {"user_id": "user-test"}),
    (NewTeamRequest, {}),
    (UpdateTeamRequest, {"team_id": "team-test"}),
    (BudgetNewRequest, {}),
    (NewCustomerRequest, {"user_id": "customer-test"}),
)


@pytest.mark.parametrize(("request_model", "identifiers"), RATE_LIMIT_REQUESTS)
@pytest.mark.parametrize("field", ("rpm_limit", "tpm_limit"))
@pytest.mark.parametrize("value", (-1, -100))
def test_management_requests_reject_negative_rate_limits(
    request_model: type[BaseModel], identifiers: dict[str, str], field: str, value: int
) -> None:
    with pytest.raises(ValidationError) as error:
        request_model.model_validate({**identifiers, field: value})
    assert error.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(("request_model", "identifiers"), RATE_LIMIT_REQUESTS)
@pytest.mark.parametrize("value", (None, 0, 100))
def test_management_requests_preserve_explicit_rate_limits(
    request_model: type[BaseModel], identifiers: dict[str, str], value: int | None
) -> None:
    limits: Final = {"rpm_limit": value, "tpm_limit": value}
    request: Final = request_model.model_validate({**identifiers, **limits})
    assert request.model_dump(include={"rpm_limit", "tpm_limit"}, exclude_unset=True) == limits


@pytest.mark.parametrize(("request_model", "identifiers"), RATE_LIMIT_REQUESTS)
def test_management_requests_leave_omitted_rate_limits_unset(
    request_model: type[BaseModel], identifiers: dict[str, str]
) -> None:
    request: Final = request_model.model_validate({**identifiers})
    assert request.model_dump(include={"rpm_limit", "tpm_limit"}) == {"rpm_limit": None, "tpm_limit": None}
    assert request.model_dump(include={"rpm_limit", "tpm_limit"}, exclude_unset=True) == {}


@pytest.mark.parametrize(("response_model", "identifiers"), (
    (GenerateKeyResponse, {"key": "sk-test"}),
    (NewUserResponse, {"key": "sk-test"}),
    (LiteLLM_TeamTable, {"team_id": "team-test"}),
    (LiteLLM_UserTable, {"user_id": "user-test"}),
    (LiteLLM_BudgetTable, {"budget_id": "budget-test"}),
))
def test_existing_negative_rate_limits_remain_readable(
    response_model: type[BaseModel], identifiers: dict[str, str]
) -> None:
    limits: Final = {"rpm_limit": -1, "tpm_limit": -100}
    response: Final = response_model.model_validate({**identifiers, **limits})
    assert response.model_dump(include={"rpm_limit", "tpm_limit"}) == limits


def test_existing_customer_negative_rate_limits_remain_readable() -> None:
    customer: Final = LiteLLM_EndUserTable.model_validate({
        "user_id": "customer-test", "blocked": False,
        "litellm_budget_table": {"rpm_limit": -1, "tpm_limit": -100},
    })
    assert customer.litellm_budget_table is not None
    assert customer.litellm_budget_table.rpm_limit == -1
    assert customer.litellm_budget_table.tpm_limit == -100


USER_IDENTIFIER_CASES = (
    ({"user_id": "user-1"}, True),
    ({"user_email": "user@example.com"}, True),
    ({"user_id": "user-1", "user_email": "user@example.com"}, True),
    ({}, False),
)


@pytest.mark.parametrize(("fields", "is_accepted"), USER_IDENTIFIER_CASES)
def test_a_user_update_must_say_which_user_it_updates(fields, is_accepted):
    if is_accepted:
        assert UpdateUserRequest(**fields) is not None
        return

    with pytest.raises(ValidationError):
        UpdateUserRequest(**fields)


def _audit_log(**overrides) -> LiteLLM_AuditLogs:
    fields = {
        "id": "audit-1",
        "updated_at": "2026-01-01T00:00:00",
        "changed_by": "user-1",
        "action": "updated",
        "table_name": "LiteLLM_VerificationToken",
        "object_id": "key-1",
        **overrides,
    }
    return LiteLLM_AuditLogs(**fields)


SECRET = "sk-verysecretvalue1234567890"
SECRET_MASKED = "sk-v********************7890"


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_does_not_store_the_key_it_recorded_a_change_to(field):
    log = _audit_log(**{field: json.dumps({"key": SECRET})})

    assert json.loads(getattr(log, field)) == {"key": SECRET_MASKED}


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_keeps_the_non_secret_fields_it_recorded(field):
    sent = {"key": SECRET, "token": "88dc28d0f030c55ed4ab", "max_budget": 50, "models": ["gpt-4o"]}

    log = _audit_log(**{field: json.dumps(sent)})

    assert json.loads(getattr(log, field)) == {
        "key": SECRET_MASKED,
        "token": "88dc28d0f030c55ed4ab",
        "max_budget": 50,
        "models": ["gpt-4o"],
    }


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_stores_null_values_as_null(field):
    sent = {
        "key": SECRET,
        "key_alias": None,
        "metadata": {"ignored_until": None},
        "tags": ["prod", None, {"owner": None}],
    }

    log = _audit_log(**{field: json.dumps(sent)})

    assert json.loads(getattr(log, field)) == {**sent, "key": SECRET_MASKED}


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_stores_a_list_of_changes_as_json_text_with_keys_masked(field):
    sent = [{"id": "no_redis", "key": SECRET}, {"id": "detailed_debug"}]

    log = _audit_log(**{field: json.dumps(sent)})

    assert json.loads(getattr(log, field)) == [{"id": "no_redis", "key": SECRET_MASKED}, {"id": "detailed_debug"}]


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_stores_a_double_encoded_value_as_an_object_with_keys_masked(field: str) -> None:
    sent: Final = {"team_id": "team-1", "key": SECRET, "key_alias": None}

    log: Final = _audit_log(**{field: json.dumps(json.dumps(sent))})

    assert json.loads(getattr(log, field)) == {**sent, "key": SECRET_MASKED}


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_keeps_a_plain_string_value(field: str) -> None:
    log: Final = _audit_log(**{field: json.dumps("rotated by admin")})

    assert json.loads(getattr(log, field)) == "rotated by admin"


@pytest.mark.parametrize("field", ("before_value", "updated_values"))
def test_an_audit_log_leaves_a_change_it_has_no_record_of_alone(field):
    assert getattr(_audit_log(**{field: None}), field) is None


@pytest.mark.parametrize(("sent", "expected"), ((123, "123"), (None, None), ("user-1", "user-1")))
def test_an_audit_log_records_who_made_the_change_as_text(sent, expected):
    assert _audit_log(changed_by=sent).changed_by == expected


def test_team_membership_budget_table_optional_no_crash():
    data = {
        "user_id": "test-user",
        "team_id": "test-team",
        "budget_id": None,
    }
    result = LiteLLM_TeamMembership.model_validate(data)
    assert result.litellm_budget_table is None


def test_team_membership_budget_table_present_still_works():
    data = {
        "user_id": "test-user",
        "team_id": "test-team",
        "budget_id": "some-budget-id",
        "litellm_budget_table": None,
    }
    result = LiteLLM_TeamMembership.model_validate(data)
    assert result.litellm_budget_table is None


def test_a_jwt_issuer_can_override_the_virtual_key_claim_field_while_other_issuers_keep_the_global_one():
    from litellm.proxy._types import LiteLLM_JWTAuth, UnregisteredJWTClientBehavior

    jwt_auth = LiteLLM_JWTAuth(
        virtual_key_claim_field="client_id",
        issuers=[
            {
                "issuer": "https://team-idp.example.com",
                "jwks_url": "https://team-idp.example.com/keys",
                "audience": "litellm",
                "team_id_jwt_field": "sub",
            },
            {
                "issuer": "https://service-idp.example.com",
                "jwks_url": "https://service-idp.example.com/keys",
                "audience": "litellm",
                "virtual_key_claim_field": "sub",
                "unregistered_jwt_client_behavior": "reject",
            },
        ],
    )

    assert jwt_auth.get_virtual_key_claim_field("https://service-idp.example.com") == "sub"
    assert jwt_auth.get_unregistered_jwt_client_behavior("https://service-idp.example.com") is (
        UnregisteredJWTClientBehavior.REJECT
    )
    assert jwt_auth.get_virtual_key_claim_field("https://team-idp.example.com") == "client_id"
    assert jwt_auth.get_unregistered_jwt_client_behavior("https://team-idp.example.com") is (
        UnregisteredJWTClientBehavior.FALLBACK_TEAM_MAPPING
    )
    assert jwt_auth.get_virtual_key_claim_field(None) == "client_id"
    assert jwt_auth.get_virtual_key_claim_field("https://unknown-idp.example.com") == "client_id"


@pytest.mark.parametrize(
    ("global_field", "issuer_field", "is_configured"),
    ((None, None, False), ("sub", None, True), (None, "sub", True)),
)
def test_virtual_key_mapping_counts_as_configured_when_any_issuer_sets_the_claim_field(
    global_field, issuer_field, is_configured
):
    from litellm.proxy._types import LiteLLM_JWTAuth

    jwt_auth = LiteLLM_JWTAuth(
        virtual_key_claim_field=global_field,
        issuers=[
            {
                "issuer": "https://idp.example.com",
                "jwks_url": "https://idp.example.com/keys",
                "audience": "litellm",
                "virtual_key_claim_field": issuer_field,
            }
        ],
    )

    assert jwt_auth.is_virtual_key_mapping_configured() is is_configured


_SPIFFE_ISSUER: Final[Mapping[str, str]] = MappingProxyType(
    {"issuer": "https://spire.example", "audience": "litellm", "spiffe_trust_domain": "example.org"}
)
_PLAIN_ISSUER: Final[Mapping[str, str]] = MappingProxyType({"issuer": "https://spire.example", "audience": "litellm"})
_PERMISSIVE_GLOBALS: Final[Mapping[str, str]] = MappingProxyType(
    {"virtual_key_claim_field": "client_id", "unregistered_jwt_client_behavior": "auto_register"}
)


@pytest.mark.parametrize(
    ("global_fields", "issuer", "claim_field", "behavior"),
    (
        pytest.param({}, _SPIFFE_ISSUER, "sub", "reject", id="spiffe_nothing_set"),
        pytest.param(_PERMISSIVE_GLOBALS, _SPIFFE_ISSUER, "sub", "reject", id="spiffe_ignores_global_values"),
        pytest.param(
            {},
            {
                **_SPIFFE_ISSUER,
                "virtual_key_claim_field": "team",
                "unregistered_jwt_client_behavior": "fallback_team_mapping",
            },
            "team",
            "fallback_team_mapping",
            id="spiffe_explicit_values_win",
        ),
        pytest.param({}, _PLAIN_ISSUER, None, "fallback_team_mapping", id="plain_nothing_set"),
        pytest.param(_PERMISSIVE_GLOBALS, _PLAIN_ISSUER, "client_id", "auto_register", id="plain_inherits_global"),
    ),
)
def test_a_spiffe_issuer_maps_sub_and_rejects_unmapped_workloads_unless_it_says_otherwise(
    global_fields: Mapping[str, str], issuer: Mapping[str, str], claim_field: str | None, behavior: str
) -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth, UnregisteredJWTClientBehavior

    jwt_auth: Final = LiteLLM_JWTAuth(**global_fields, issuers=[dict(issuer)])

    assert jwt_auth.get_virtual_key_claim_field(issuer["issuer"]) == claim_field
    assert jwt_auth.get_unregistered_jwt_client_behavior(issuer["issuer"]) is UnregisteredJWTClientBehavior(behavior)
    assert jwt_auth.is_virtual_key_mapping_configured() is (claim_field is not None)


def test_a_null_spiffe_trust_domain_fails_to_load_instead_of_turning_the_checks_off() -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth

    with pytest.raises(ValidationError, match="must not be null"):
        _ = LiteLLM_JWTAuth(issuers=[{**_SPIFFE_ISSUER, "spiffe_trust_domain": None}])


@pytest.mark.parametrize(
    "issuers", ((_SPIFFE_ISSUER, _PLAIN_ISSUER), (_PLAIN_ISSUER, _SPIFFE_ISSUER)), ids=("spiffe_first", "spiffe_last")
)
def test_a_spiffe_issuer_listed_twice_fails_to_load(issuers: Sequence[Mapping[str, str]]) -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth

    with pytest.raises(ValidationError, match="listed more than once"):
        _ = LiteLLM_JWTAuth(issuers=[dict(issuer) for issuer in issuers])


def test_ordinary_issuers_listed_twice_still_load_beside_a_spiffe_issuer() -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth

    plain: Final = {**_PLAIN_ISSUER, "issuer": "https://idp.example"}

    jwt_auth: Final = LiteLLM_JWTAuth(issuers=[plain, plain, dict(_SPIFFE_ISSUER)])

    assert [config.issuer for config in jwt_auth.issuers or ()] == [plain["issuer"]] * 2 + [_SPIFFE_ISSUER["issuer"]]


@pytest.mark.parametrize("value", ["", None], ids=["empty", "null"])
@pytest.mark.parametrize("field", ["audience", "public_key_url"])
def test_litellm_jwtauth_refuses_an_empty_or_null_global_audience_or_jwks_url(field: str, value: str | None) -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth

    with pytest.raises(ValidationError, match=field):
        _ = LiteLLM_JWTAuth(**{field: value})


@pytest.mark.parametrize("public_key_url", [" ", ",", " , ", ",,", "\t,\n"])
def test_litellm_jwtauth_refuses_a_jwks_url_list_that_names_no_url(public_key_url: str) -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth

    with pytest.raises(ValidationError, match="public_key_url"):
        _ = LiteLLM_JWTAuth(public_key_url=public_key_url)


@pytest.mark.parametrize(
    "public_key_url",
    ["https://a.example/keys", "https://a.example/keys, https://b.example/keys", "https://a.example/keys, ,"],
)
def test_litellm_jwtauth_keeps_a_jwks_url_list_that_names_a_url(public_key_url: str) -> None:
    from litellm.proxy._types import LiteLLM_JWTAuth

    assert LiteLLM_JWTAuth(public_key_url=public_key_url).public_key_url == public_key_url


def test_new_user_request_loudly_rejects_a_password():
    """
    /user/new has never persisted a password (the field used to be silently
    dropped). Sending one must now fail visibly so the dead path cannot be
    revived without going through the password policy.
    """
    with pytest.raises(ValidationError, match="invitation link"):
        NewUserRequest(user_email="alice@example.com", password="hunter2hunter2")


def test_new_user_request_without_password_still_works():
    request = NewUserRequest(user_email="alice@example.com")
    assert request.password is None


def test_update_user_request_accepts_a_password():
    """Admins set user passwords through /user/update; the value must survive
    model validation so the endpoint can policy-check and hash it."""
    request = UpdateUserRequest(user_id="user-123", password="hunter2hunter2")
    assert request.password == "hunter2hunter2"


def test_update_user_request_password_hidden_from_repr():
    """management_endpoint_wrapper string-formats endpoint kwargs into Slack
    alerts, so the model's repr/str must never contain the plaintext password."""
    request = UpdateUserRequest(user_id="user-123", password="hunter2hunter2")
    assert "hunter2hunter2" not in repr(request)
    assert "hunter2hunter2" not in str(request)


def test_change_password_request_passwords_hidden_from_repr():
    """Any accidental str()/repr() of the request model (debug logs, exception
    handlers, a future management_endpoint_wrapper) must never contain either
    plaintext password."""
    request = ChangePasswordRequest(current_password="hunter2hunter2", new_password="NewP@ssw0rd-2026")
    for rendered in (repr(request), str(request)):
        assert "hunter2hunter2" not in rendered
        assert "NewP@ssw0rd-2026" not in rendered
@pytest.mark.parametrize("versions", [[], ["2099-01-01"]])
def test_mcp_advertised_versions_reject_unavailable_revisions(versions):
    from pydantic import ValidationError

    from litellm.proxy._types import ConfigGeneralSettings

    with pytest.raises(ValidationError):
        ConfigGeneralSettings(mcp_advertised_versions=versions)


@pytest.mark.parametrize("revision", ["unknown", None])
def test_mcp_metadata_rejects_unavailable_upstream_protocol(revision):
    from litellm.proxy._types import NewMCPServerRequest, UpdateMCPServerRequest

    payload = {"server_id": "test", "transport": "http", "url": "https://example.com/mcp", "mcp_info": {"protocol_version": revision}}
    for model in (NewMCPServerRequest, UpdateMCPServerRequest):
        with pytest.raises(ValidationError):
            model.model_validate(payload)


@pytest.mark.parametrize("request_model", (NewMCPServerRequest, UpdateMCPServerRequest))
@pytest.mark.parametrize("value", ["true", "false", 1, 0, None])
def test_mcp_metadata_rejects_a_non_boolean_skip_tool_output_validation(
    request_model: type[NewMCPServerRequest] | type[UpdateMCPServerRequest], value: object
) -> None:
    payload: Final = {
        "server_id": "test",
        "transport": "http",
        "url": "https://example.com/mcp",
        "mcp_info": {"skip_tool_output_validation": value},
    }

    with pytest.raises(ValidationError):
        request_model.model_validate(payload)


@pytest.mark.parametrize("request_model", (NewMCPServerRequest, UpdateMCPServerRequest))
@pytest.mark.parametrize("value", [True, False])
def test_mcp_metadata_accepts_a_boolean_skip_tool_output_validation(
    request_model: type[NewMCPServerRequest] | type[UpdateMCPServerRequest], value: bool
) -> None:
    parsed: Final = request_model.model_validate(
        {
            "server_id": "test",
            "transport": "http",
            "url": "https://example.com/mcp",
            "mcp_info": {"skip_tool_output_validation": value},
        }
    )

    assert parsed.mcp_info == {"skip_tool_output_validation": value}


@pytest.mark.parametrize("request_model", (NewMCPServerRequest, UpdateMCPServerRequest))
@pytest.mark.parametrize("value", [-1, 1.5, "60", True, None, 31536001, 10**400])
def test_mcp_metadata_rejects_a_tools_list_cache_ttl_that_is_not_whole_seconds_within_a_year(
    request_model: type[NewMCPServerRequest] | type[UpdateMCPServerRequest], value: object
) -> None:
    payload: Final = {
        "server_id": "test",
        "transport": "http",
        "url": "https://example.com/mcp",
        "mcp_info": {"tools_list_cache_ttl_seconds": value},
    }

    with pytest.raises(ValidationError):
        request_model.model_validate(payload)


@pytest.mark.parametrize("request_model", (NewMCPServerRequest, UpdateMCPServerRequest))
@pytest.mark.parametrize("value", [0, 60, 31536000])
def test_mcp_metadata_accepts_a_tools_list_cache_ttl_in_whole_seconds(
    request_model: type[NewMCPServerRequest] | type[UpdateMCPServerRequest], value: int
) -> None:
    parsed: Final = request_model.model_validate(
        {
            "server_id": "test",
            "transport": "http",
            "url": "https://example.com/mcp",
            "mcp_info": {"tools_list_cache_ttl_seconds": value},
        }
    )

    assert parsed.mcp_info == {"tools_list_cache_ttl_seconds": value}


MCP_SERVER_REQUESTS = (NewMCPServerRequest, UpdateMCPServerRequest)
STDIO_SERVER_FIELDS = {"server_id": "stdio-1", "transport": "stdio", "command": "python", "args": ["server.py"]}


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
def test_a_stdio_mcp_server_is_refused_while_stdio_is_not_enabled(monkeypatch, request_model):
    monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)

    with pytest.raises(ValidationError, match="LITELLM_ENABLE_MCP_STDIO=true"):
        request_model(**STDIO_SERVER_FIELDS)


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
@pytest.mark.parametrize("flag", ["true", "TRUE", " True "])
def test_a_stdio_mcp_server_is_accepted_once_stdio_is_enabled(monkeypatch, request_model, flag):
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", flag)

    assert request_model(**STDIO_SERVER_FIELDS).command == "python"


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
@pytest.mark.parametrize("flag", ["false", "1", "yes", ""])
def test_only_an_explicit_true_enables_stdio_mcp_servers(monkeypatch, request_model, flag):
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", flag)

    with pytest.raises(ValidationError, match="LITELLM_ENABLE_MCP_STDIO=true"):
        request_model(**STDIO_SERVER_FIELDS)


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
def test_a_stdio_command_outside_the_allowlist_is_refused_even_when_stdio_is_enabled(monkeypatch, request_model):
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")

    with pytest.raises(ValidationError, match="not in the allowed commands list"):
        request_model(**{**STDIO_SERVER_FIELDS, "command": "/bin/sh"})


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
@pytest.mark.parametrize("missing", ["command", "args"])
def test_an_enabled_stdio_mcp_server_still_needs_a_command_and_args(monkeypatch, request_model, missing):
    monkeypatch.setenv("LITELLM_ENABLE_MCP_STDIO", "true")

    with pytest.raises(ValidationError, match=f"{missing} is required for stdio transport"):
        request_model(**{k: v for k, v in STDIO_SERVER_FIELDS.items() if k != missing})


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
def test_an_http_mcp_server_is_unaffected_by_the_stdio_flag(monkeypatch, request_model):
    monkeypatch.delenv("LITELLM_ENABLE_MCP_STDIO", raising=False)

    assert request_model(server_id="http-1", transport="http", url="https://mcp.example.com").url == "https://mcp.example.com"
    with pytest.raises(ValidationError, match="url or spec_path is required"):
        request_model(server_id="http-1", transport="http")


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
def test_a_non_mapping_mcp_server_payload_gets_a_validation_error(request_model):
    with pytest.raises(ValidationError, match="valid dictionary"):
        request_model.model_validate("not-a-server")


@pytest.mark.parametrize("request_model", MCP_SERVER_REQUESTS)
def test_modern_http_upstream_protocol_is_available(request_model):
    parsed = request_model.model_validate({
        "server_id": "modern", "transport": "http", "url": "https://example.com/mcp",
        "mcp_info": {"protocol_version": "2026-07-28"},
    })
    assert parsed.mcp_info["protocol_version"] == "2026-07-28"
    assert parsed.transport == "http"


@pytest.mark.parametrize(
    "setting", ["max_batch_file_records", "max_batch_file_uploads_per_day", "max_file_downloads_per_minute"]
)
def test_batch_file_caps_accept_only_positive_limits(setting):
    from litellm.proxy._types import ConfigGeneralSettings

    for invalid in (0, -5):
        with pytest.raises(ValidationError):
            ConfigGeneralSettings.model_validate({setting: invalid})
    assert getattr(ConfigGeneralSettings.model_validate({setting: 3}), setting) == 3


@pytest.mark.parametrize(
    ("request_type", "body", "message"),
    [
        pytest.param(
            UpdateCustomerRequest,
            {"user_id": "acme", "tpm_limit": 5, "quota": {"opus": 1}},
            "Unknown fields: quota, tpm_limit. tpm_limit: these live on the customer's budget object, "
            "update it with /budget/update.",
            id="update_with_a_budget_field_and_a_made_up_one",
        ),
        pytest.param(
            UpdateCustomerRequest,
            {"user_id": "acme", "alias": "Acme", "quota": 1},
            "Unknown fields: quota.",
            id="update_with_a_made_up_field_has_no_budget_hint",
        ),
        pytest.param(
            NewCustomerRequest,
            {"user_id": "acme", "tpm_limti": 5},
            "Unknown fields: tpm_limti.",
            id="create_with_a_misspelled_budget_field",
        ),
    ],
)
def test_a_customer_request_with_unknown_fields_is_refused_naming_them(
    request_type: type[BaseModel], body: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError) as exc:
        request_type.model_validate(body)
    assert [error["msg"] for error in exc.value.errors()] == [f"Value error, {message}"]


@pytest.mark.parametrize(
    ("request_type", "body"),
    [
        pytest.param(UpdateCustomerRequest, {"user_id": "acme", "alias": "Acme", "blocked": True}, id="update"),
        pytest.param(
            NewCustomerRequest,
            {"user_id": "acme", "tpm_limit": 5, "model_tpm_limit": {"opus": 60}},
            id="create_with_inline_budget_fields",
        ),
    ],
)
def test_a_customer_request_with_only_known_fields_is_accepted(
    request_type: type[BaseModel], body: dict[str, object]
) -> None:
    assert request_type.model_validate(body).model_dump(exclude_unset=True) == body


def test_require_key_mcp_access_defined_is_a_validated_bool_setting() -> None:
    assert ConfigGeneralSettings().require_key_mcp_access_defined is None
    parsed: Final = ConfigGeneralSettings.model_validate({"require_key_mcp_access_defined": True})
    assert parsed.require_key_mcp_access_defined is True
    with pytest.raises(ValidationError):
        ConfigGeneralSettings.model_validate({"require_key_mcp_access_defined": "not-a-bool"})


def test_mcp_user_permissions_mode_is_a_validated_setting() -> None:
    assert ConfigGeneralSettings().model_dump().get("mcp_user_permissions_mode", "missing") is None
    modes: Final = ("additive", "restrictive", None)
    parsed: Final = tuple(ConfigGeneralSettings.model_validate({"mcp_user_permissions_mode": m}) for m in modes)
    assert tuple(settings.model_dump()["mcp_user_permissions_mode"] for settings in parsed) == modes
    for invalid in ("addtive", True, ""):
        with pytest.raises(ValidationError):
            ConfigGeneralSettings.model_validate({"mcp_user_permissions_mode": invalid})


_IMPORT_SDK_CALLERS_OF_PROXY_TYPES_WITHOUT_FASTAPI: Final = """
import sys

sys.modules["fastapi"] = None

from pydantic import ValidationError

import litellm.llms.anthropic.messages.native.response_cache
import litellm.proxy.guardrails.guardrail_hooks.presidio
from litellm.types.proxy.management_endpoints.key_requests import KeyRequestBase

print(KeyRequestBase(allowed_ips=["192.0.2.0/24", "2001:db8::1"]).allowed_ips)
try:
    KeyRequestBase(allowed_ips=["not-an-ip"])
except ValidationError as exc:
    print(exc.errors()[0]["msg"])
"""


def test_sdk_callers_of_proxy_types_import_and_validate_allowed_ips_without_fastapi() -> None:
    result: Final = run_child_interpreter(_IMPORT_SDK_CALLERS_OF_PROXY_TYPES_WITHOUT_FASTAPI, timeout=120)

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "['192.0.2.0/24', '2001:db8::1']",
        "Value error, allowed_ips must be a list of valid IP addresses or CIDR ranges",
    ]


def test_config_update_keeps_the_request_parser_setting() -> None:
    from litellm.proxy._types import ConfigGeneralSettings

    settings: Final = ConfigGeneralSettings.model_validate({"parse_request_body_like_route": False})
    assert settings.model_dump(exclude_unset=True)["parse_request_body_like_route"] is False


@pytest.mark.parametrize(
    "stored_row",
    [
        {"team_id": "team-1", "metadata": "SETTINGS"},
        {"organization_id": "org-1", "teams": [{"team_id": "team-1", "metadata": "SETTINGS"}]},
    ],
    ids=["team-row", "organization-row-with-teams"],
)
def test_stored_audit_rows_are_shown_without_secret_manager_credentials(stored_row: dict[str, object]) -> None:
    from litellm._uuid import uuid
    from litellm.proxy._types import masked_audit_log_value
    from litellm.proxy.common_utils.callback_config_validation import CALLBACK_VARS_REDACTED

    def with_metadata(metadata: Mapping[str, object]) -> object:
        return json.loads(json.dumps(stored_row).replace('"SETTINGS"', json.dumps(metadata)))

    stored_metadata: Final = {
        "secret_manager_settings": {
            "aws_secret_access_key": f"abcd{'*' * 32}wxyz",
            "aws_session_token": f"session-{uuid.uuid4().hex}",
            "vault_token": f"vault-{uuid.uuid4().hex}",
            "aws_web_identity_token": "os.environ/QA_WEB_IDENTITY_TOKEN",
            "aws_access_key_id": "os.environ/QA_ACCESS_KEY_ID",
            "aws_region_name": "us-west-2",
        },
        "team_tier": "gold",
    }

    shown: Final = masked_audit_log_value(json.dumps(with_metadata(stored_metadata)))

    assert shown == with_metadata(
        {
            "secret_manager_settings": {
                "aws_secret_access_key": CALLBACK_VARS_REDACTED,
                "aws_session_token": CALLBACK_VARS_REDACTED,
                "vault_token": CALLBACK_VARS_REDACTED,
                "aws_web_identity_token": "os.environ/QA_WEB_IDENTITY_TOKEN",
                "aws_access_key_id": "os.environ/QA_ACCESS_KEY_ID",
                "aws_region_name": "us-west-2",
            },
            "team_tier": "gold",
        }
    )


def _nested(levels: int) -> object:
    return {"leaf": "kept"} if levels == 0 else {"level": _nested(levels - 1)}


@pytest.mark.parametrize(
    "notes_json",
    [
        pytest.param(json.dumps(_nested(250)), id="nested-past-the-parser-depth-limit"),
        pytest.param("9" * 5000, id="number-past-the-parser-digit-limit"),
    ],
)
def test_stored_audit_text_too_large_to_parse_is_shown_without_secret_manager_credentials(notes_json: str) -> None:
    from litellm._uuid import uuid
    from litellm.proxy._types import masked_audit_log_value
    from litellm.proxy.common_utils.callback_config_validation import CALLBACK_VARS_REDACTED

    settings_json: Final = json.dumps({"vault_token": f"vault-{uuid.uuid4().hex}"})
    metadata_text: Final = f'{{"secret_manager_settings": {settings_json}, "notes": {notes_json}}}'

    shown: Final = masked_audit_log_value(json.dumps({"team_id": "team-1", "metadata": metadata_text}))

    assert shown == {"team_id": "team-1", "metadata": CALLBACK_VARS_REDACTED}


@pytest.mark.parametrize(
    "description",
    [
        pytest.param('Set "secret_manager_settings": {"aws_region_name": ...} on each team', id="plain-text"),
        pytest.param(f'{"9" * 5000} teams set "secret_manager_settings": {{...}}', id="text-opening-with-a-long-number"),
    ],
)
def test_stored_audit_text_that_only_quotes_the_secret_manager_settings_key_is_shown_whole(description: str) -> None:
    from litellm.proxy._types import masked_audit_log_value

    stored_row: Final = {"model_name": "qa-model", "model_info": {"description": description}}

    assert masked_audit_log_value(json.dumps(stored_row)) == stored_row


def test_a_proxy_exception_keeps_the_aws_signing_details_out_of_what_it_reports() -> None:
    session_token: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
    canonical_request: Final = (
        "GET\n/model-invocation-job/job-1\n\nhost:bedrock.us-west-2.amazonaws.com\n"
        f"x-amz-security-token:{session_token}\n\nhost;x-amz-security-token\n{hashlib.sha256(b'').hexdigest()}"
    )
    aws_error: Final = ClientError(
        {
            "Error": {
                "Code": "InvalidSignatureException",
                "Message": "The request signature we calculated does not match the signature you provided."
                f"\n\nThe Canonical String for this request should have been\n'{canonical_request}'\n",
            }
        },
        "GetModelInvocationJob",
    )

    error: Final = ProxyException(message=str(aws_error), type="None", param="None", code=403)

    reported: Final = (error.message, str(error), error.to_dict()["message"])
    assert all(message.startswith("An error occurred (InvalidSignatureException)") for message in reported)
    assert all("should have been\nREDACTED" in message for message in reported)
    assert not [message for message in reported if session_token in message or canonical_request in message]


def test_a_proxy_exception_keeps_the_fallback_status_when_a_cut_short_aws_echo_comes_first() -> None:
    session_token: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
    cut_short_echo: Final = (
        'litellm.PermissionDeniedError: BedrockException - {"message":"The request signature we calculated does not '
        "match the signature you provided.\\n\\nThe Canonical String for this request should have been\\n'POST\\n"
        "/model/m/converse\\n\\nhost:bedrock-runtime.us-west-2.amazonaws.com\\nx-amz-date:20261224T000000Z\\n"
        f"x-amz-security-token:{session_token}"
    )
    fallback_summary: Final = (
        "\n\nLiteLLM: model group 'qa-chat' failed with the error above. Fallback to qa-chat-backup also failed: "
        "litellm.RateLimitError: No healthy deployment available, passed model=qa-chat-backup"
    )

    error: Final = ProxyException(message=cut_short_echo + fallback_summary, type="None", param="None", code=403)

    assert error.code == "429"
    assert session_token not in error.message


@pytest.mark.parametrize(
    "message",
    (
        "Invalid model name passed in model=asiapacificsalesassistant",
        "End user AsiaPacificCustomer12345 is over budget",
        "No deployment for team_alias=eastasiaproductiondeployment",
        "Key alias 'akiainternalanalyticsbot' already exists",
    ),
)
def test_a_proxy_exception_reports_a_name_holding_asia_or_akia_as_written(message: str) -> None:
    error: Final = ProxyException(message=message, type="None", param="None", code=400)

    assert (error.message, str(error), error.to_dict()["message"]) == (message, message, message)


_KEY_ID_SHAPED_MODEL: Final = "".join(("AKIA", "IOSFODNN7EXAMPLE"))
_KEY_ID_SHAPED_NAME: Final = "".join(("ASIA", "PACIFICSALES1234"))


def test_a_proxy_exception_shows_key_id_shaped_names_the_same_in_its_message_and_fields() -> None:
    message: Final = (
        f"Model {_KEY_ID_SHAPED_MODEL} is not allowed for team {_KEY_ID_SHAPED_NAME}, "
        f"key alias '{_KEY_ID_SHAPED_NAME}' or end user {_KEY_ID_SHAPED_MODEL}"
    )
    fields: Final = {
        "error": message,
        "model": _KEY_ID_SHAPED_MODEL,
        "team_id": _KEY_ID_SHAPED_NAME,
        "key_alias": _KEY_ID_SHAPED_NAME,
        "end_user": _KEY_ID_SHAPED_MODEL,
    }

    error: Final = ProxyException(message=message, type="None", param="None", code=400, provider_specific_fields=fields)

    assert (error.message, str(error), error.to_dict()["message"]) == (message, message, message)
    assert error.to_dict()["provider_specific_fields"] == fields
