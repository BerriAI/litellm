"""
Unit tests for auth_utils functions related to rate limiting and customer ID extraction.
"""

import base64
import json
import logging
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from types import MappingProxyType, SimpleNamespace
from typing import Final, Optional
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException, Request

import litellm
from litellm.litellm_core_utils.api_route_to_call_types import get_call_types_for_route
from litellm.proxy._types import (
    LiteLLM_UserTable,
    LitellmUserRoles,
    ModelAccessDeniedProxyException,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_checks import common_checks
from litellm.proxy.auth.auth_utils import (
    _allow_model_level_clientside_configurable_parameters,
    _unkeyed_caller_endpoints,
    query_only_fields,
    _check_valid_ip,
    _warn_ip_allowlist_trusts_every_forwarder,
    _warn_ip_allowlist_trusts_loopback_forwarders,
    _get_customer_id_from_standard_headers,
    abbreviate_api_key,
    carries_aws_credential_or_region,
    carries_client_side_overrides,
    check_complete_credentials,
    check_if_request_size_is_safe,
    custom_auth_common_checks_warning,
    enforce_key_ip_allowlist,
    record_forwarded_allow_ips_at_server_start,
    enforce_team_s3_bucket_allowlist,
    get_customer_user_header_from_mapping,
    get_end_user_id_from_request_body,
    get_key_model_rpm_limit,
    get_key_model_tpm_limit,
    get_key_own_model_rate_limit,
    get_model_from_request,
    get_request_route_template,
    is_authentication_failure,
    is_request_body_safe,
    log_once_if_budget_reservation_disabled,
    normalize_request_route,
    pre_db_read_auth_checks,
    refusals_fail_authentication,
    warn_once_if_custom_auth_skips_common_checks,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.common_utils.http_parsing_utils import populate_request_with_path_params, read_request_body
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.llms.gigachat import authenticator as gigachat_authenticator
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.router import Deployment, LiteLLM_Params, ModelInfo
from litellm.types.utils import oauth_token_exchange_litellm_params, server_owned_wif_litellm_params
from litellm.types.workload_identity import ANTHROPIC_WIF_KWARGS_KEYS, OPENAI_WIF_KWARGS_KEYS


@pytest.mark.parametrize(
    "allowlist,peer,forwarded,use_xff,permitted",
    [
        (None, None, None, False, True),
        ([], None, None, True, True),
        (["192.0.2.7"], "192.0.2.7", None, False, True),
        (["192.0.2.0/24"], "192.0.2.255", None, False, True),
        (["192.0.2.0/24"], "192.0.3.0", None, False, False),
        (["192.0.2.7"], "::ffff:192.0.2.7", None, False, True),
        (["192.0.2.0/24"], "::ffff:192.0.2.255", None, False, True),
        (["192.0.2.0/24"], "::ffff:192.0.3.0", None, False, False),
        (["::ffff:192.0.2.0/120"], "192.0.2.7", None, False, True),
        (["::ffff:192.0.2.7"], "192.0.2.7", None, False, True),
        (["::/0"], "::ffff:192.0.2.7", None, False, False),
        (["2001:db8::7"], "2001:0db8:0:0:0:0:0:7", None, False, True),
        (["2001:db8::/32"], "192.0.2.7", "2001:db8::7", True, True),
        (["2001:db8::/32"], "192.0.2.7", "2001:db8::7", False, False),
        (["192.0.2.0/24"], "192.0.2.7", None, True, True),
        (["192.0.2.0/24"], "192.0.2.7", "192.0.2.7, 192.0.2.8", True, False),
        (["192.0.2.0/24"], "192.0.2.7", "", True, False),
        (["192.0.2.0/24"], None, None, False, False),
    ],
)
def test_key_ip_allowlist_enforces_the_resolved_address(
    allowlist: list[str] | None, peer: str | None, forwarded: str | None, use_xff: bool, permitted: bool
) -> None:
    request: Final = Request(
        {
            "type": "http",
            "client": (peer, 8000) if peer is not None else None,
            "headers": [(b"x-forwarded-for", forwarded.encode())] if forwarded is not None else [],
        }
    )

    if permitted:
        assert enforce_key_ip_allowlist(allowlist, request, use_xff) is None
    else:
        with pytest.raises(HTTPException) as denial:
            enforce_key_ip_allowlist(allowlist, request, use_xff)
        assert denial.value.status_code == 403


@pytest.mark.parametrize(
    "allowlist,peer,forwarded,use_xff,permitted",
    [
        (["192.0.2.7"], "192.0.2.7", None, False, True),
        (["192.0.2.7"], "::ffff:192.0.2.7", None, False, True),
        (["::ffff:192.0.2.7"], "192.0.2.7", None, False, True),
        (["192.0.2.7"], "::ffff:192.0.2.8", None, False, False),
        (["192.0.2.0/24"], "192.0.2.255", None, False, True),
        (["192.0.2.0/24"], "::ffff:192.0.2.7", None, False, True),
        (["192.0.2.0/24"], "192.0.3.0", None, False, False),
        (["2001:db8::/32"], "2001:db8::7", None, False, True),
        (["2001:db8::/32"], "2001:db9::7", None, False, False),
        (["2001:db8::7"], "2001:0db8:0:0:0:0:0:7", None, False, True),
        (["::/0"], "::ffff:192.0.2.7", None, False, False),
        (["not-an-address", "192.0.2.0/24"], "192.0.2.7", None, False, True),
        (["not-an-address", "192.0.2.0/33"], "192.0.2.7", None, False, False),
        ([3221225991], "192.0.2.7", None, False, False),
        (["192.0.2.0/255.255.255.0"], "192.0.2.7", None, False, False),
        (["192.0.2.7/0.0.0.0"], "198.51.100.1", None, False, False),
        (["192.0.2.0/0.0.0.255"], "192.0.2.7", None, False, False),
        (["fe80::1%3"], "fe80::1%3", None, False, True),
        (["fe80::1%3"], "fe80::1%4", None, False, False),
        (["fe80::1%3"], "fe80::1", None, False, False),
        (["fe80::/10"], "fe80::1%3", None, False, False),
        (["192.0.2.7"], "198.51.100.1", "::ffff:192.0.2.7%3", True, False),
        (["192.0.2.0/24"], "198.51.100.1", "::ffff:192.0.2.7%3", True, False),
        (["192.0.2.0/24"], "198.51.100.1", "192.0.2.7", True, True),
        (["192.0.2.0/24"], "192.0.2.7", "198.51.100.1", True, False),
        (["192.0.2.0/24"], "192.0.2.7", "192.0.2.7, 192.0.2.8", True, False),
        (["192.0.2.7, 192.0.2.8"], "198.51.100.1", "192.0.2.7, 192.0.2.8", True, True),
        (["0.0.0.0/0"], "192.0.2.7", "", True, False),
        (["0.0.0.0/0"], None, None, False, False),
        ([], "192.0.2.7", None, False, False),
    ],
)
def test_general_allowed_ips_matches_addresses_and_ranges(
    allowlist: list[object], peer: str | None, forwarded: str | None, use_xff: bool, permitted: bool
) -> None:
    request: Final = Request(
        {
            "type": "http",
            "client": (peer, 8000) if peer is not None else None,
            "headers": [(b"x-forwarded-for", forwarded.encode())] if forwarded is not None else [],
        }
    )

    assert _check_valid_ip(allowlist, request, use_xff)[0] is permitted


LOOPBACK_FORWARDER_WARNING: Final = "allowed_ips is set and FORWARDED_ALLOW_IPS is not"
EVERY_FORWARDER_WARNING: Final = "allowed_ips is set and FORWARDED_ALLOW_IPS is *"


@pytest.fixture
def forwarded_allow_ips_recorded_again_after_the_test() -> Iterator[None]:
    yield
    record_forwarded_allow_ips_at_server_start()


@pytest.mark.parametrize(
    ("at_server_start", "set_after_start", "allowlist", "use_xff", "warning_seen"),
    [
        (None, None, ["192.0.2.7"], False, LOOPBACK_FORWARDER_WARNING),
        (None, None, ["192.0.2.7"], None, LOOPBACK_FORWARDER_WARNING),
        (None, None, ["192.0.2.7"], True, None),
        (None, "", ["192.0.2.7"], False, LOOPBACK_FORWARDER_WARNING),
        (None, "127.0.0.1,::1", ["192.0.2.7"], False, LOOPBACK_FORWARDER_WARNING),
        ("", None, ["192.0.2.7"], False, None),
        ("127.0.0.1,::1", None, ["192.0.2.7"], False, None),
        ("10.0.0.0/8", None, ["192.0.2.7"], False, None),
        ("*", None, ["192.0.2.7"], False, EVERY_FORWARDER_WARNING),
        ("*", None, ["192.0.2.7"], None, EVERY_FORWARDER_WARNING),
        ("*", "", ["192.0.2.7"], False, EVERY_FORWARDER_WARNING),
        ("10.0.0.1, *", None, ["192.0.2.7"], False, EVERY_FORWARDER_WARNING),
        ("*", None, ["192.0.2.7"], True, None),
        (None, None, None, False, None),
        ("*", None, None, False, None),
    ],
)
@pytest.mark.parametrize("check", ["general", "key"])
def test_ip_allowlist_tells_the_operator_once_which_forwarders_can_pick_the_address_it_sees(
    forwarded_allow_ips_recorded_again_after_the_test: None,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    check: str,
    at_server_start: str | None,
    set_after_start: str | None,
    allowlist: list[str] | None,
    use_xff: bool | None,
    warning_seen: str | None,
) -> None:
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    if at_server_start is not None:
        monkeypatch.setenv("FORWARDED_ALLOW_IPS", at_server_start)
    record_forwarded_allow_ips_at_server_start()
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    if set_after_start is not None:
        monkeypatch.setenv("FORWARDED_ALLOW_IPS", set_after_start)
    _warn_ip_allowlist_trusts_loopback_forwarders.cache_clear()
    _warn_ip_allowlist_trusts_every_forwarder.cache_clear()
    request: Final = Request({"type": "http", "client": ("192.0.2.7", 8000), "headers": []})

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        for _ in range(3):
            if check == "general":
                assert _check_valid_ip(allowlist, request, use_xff)[0] is True
            else:
                assert enforce_key_ip_allowlist(allowlist, request, use_xff) is None

    loopback_warnings: Final = sum(LOOPBACK_FORWARDER_WARNING in record.message for record in caplog.records)
    every_forwarder_warnings: Final = sum(EVERY_FORWARDER_WARNING in record.message for record in caplog.records)
    assert (loopback_warnings, every_forwarder_warnings) == (
        int(warning_seen == LOOPBACK_FORWARDER_WARNING),
        int(warning_seen == EVERY_FORWARDER_WARNING),
    )


@pytest.mark.parametrize(
    "field",
    [
        "token_exchange_endpoint",
        "token_exchange_profile",
        "token_exchange_scope",
        "token_exchange_audience",
    ],
)
def test_token_exchange_settings_in_request_body_are_rejected(field: str) -> None:
    with pytest.raises(
        ValueError,
        match="server-owned workload identity federation or OAuth token exchange parameter",
    ) as error:
        is_request_body_safe(
            request_body={"model": "microsoft_365_copilot/chat", field: "caller-chosen"},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="microsoft_365_copilot/chat",
            route="/v1/chat/completions",
        )

    assert field in str(error.value)


@pytest.mark.parametrize("field", oauth_token_exchange_litellm_params)
@pytest.mark.parametrize("route", ("/v1/mcp/server", "/v1/mcp/server/abc123"))
def test_mcp_server_management_body_may_set_token_exchange_settings(field: str, route: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"server_id": "abc123", "auth_type": "oauth2_token_exchange", field: "configured-value"},
            general_settings={},
            llm_router=None,
            model="",
            route=route,
        )
        is True
    )


@pytest.mark.parametrize("field", oauth_token_exchange_litellm_params)
@pytest.mark.parametrize("route", ("/chat/completions", "/v1/mcp/serverfoo"))
def test_token_exchange_settings_remain_banned_outside_mcp_server_management(field: str, route: str) -> None:
    with pytest.raises(ValueError, match=field):
        is_request_body_safe(
            request_body={"server_id": "abc123", "auth_type": "oauth2_token_exchange", field: "configured-value"},
            general_settings={},
            llm_router=None,
            model="",
            route=route,
        )


def test_mcp_server_management_body_still_rejects_anthropic_wif_settings() -> None:
    with pytest.raises(ValueError, match="anthropic_federation_rule_id"):
        is_request_body_safe(
            request_body={"server_id": "abc123", "anthropic_federation_rule_id": "fdrl_admin"},
            general_settings={},
            llm_router=None,
            model="",
            route="/v1/mcp/server",
        )


def test_mcp_server_management_body_still_rejects_nested_token_exchange_settings() -> None:
    with pytest.raises(ValueError, match="token_exchange_endpoint"):
        is_request_body_safe(
            request_body={
                "server_id": "abc123",
                "auth_type": "oauth2_token_exchange",
                "metadata": {"token_exchange_endpoint": "https://identity.example.com/token"},
            },
            general_settings={},
            llm_router=None,
            model="",
            route="/v1/mcp/server",
        )


def test_model_opt_in_cannot_allow_a_token_exchange_endpoint_in_a_request_body() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "microsoft_365_copilot/chat",
                "litellm_params": {
                    "model": "microsoft_365_copilot/chat",
                    "configurable_clientside_auth_params": ["token_exchange_endpoint"],
                },
            }
        ]
    )

    with pytest.raises(
        ValueError,
        match="server-owned workload identity federation or OAuth token exchange parameter",
    ):
        is_request_body_safe(
            request_body={
                "model": "microsoft_365_copilot/chat",
                "token_exchange_endpoint": "https://identity.example.com/token",
            },
            general_settings={},
            llm_router=router,
            model="microsoft_365_copilot/chat",
        )


_AZURE_ENTRA_CREDENTIAL_PARAMS: Final = (
    "tenant_id",
    "client_id",
    "client_secret",
    "azure_username",
    "azure_password",
    "azure_scope",
)


def _azure_entra_router(configurable_clientside_auth_params: tuple[str, ...] = ()) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "azure-group",
                "litellm_params": {
                    "model": "azure/gpt-4o",
                    "api_base": "https://admin-endpoint.example.com",
                    "tenant_id": "admin-tenant",
                    "client_id": "admin-client",
                    "client_secret": "admin-secret",
                    "configurable_clientside_auth_params": list(configurable_clientside_auth_params),
                },
            }
        ]
    )


@pytest.mark.parametrize("param", _AZURE_ENTRA_CREDENTIAL_PARAMS)
@pytest.mark.parametrize("container", (None, "extra_body", "litellm_embedding_config"))
def test_azure_entra_credential_params_in_request_body_are_rejected(param: str, container: str | None) -> None:
    override: Final = {param: "caller-chosen"}
    with pytest.raises(ValueError, match=f"{param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "azure-group", **({container: override} if container else override)},
            general_settings={},
            llm_router=_azure_entra_router(),
            model="azure-group",
            route="/v1/chat/completions",
        )


@pytest.mark.parametrize("param", _AZURE_ENTRA_CREDENTIAL_PARAMS)
@pytest.mark.parametrize("metadata_key", ("metadata", "litellm_metadata"))
def test_azure_entra_credential_names_are_allowed_as_request_metadata(param: str, metadata_key: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "azure-group", metadata_key: {param: "caller-tag"}},
            general_settings={},
            llm_router=_azure_entra_router(),
            model="azure-group",
            route="/v1/chat/completions",
        )
        is True
    )


def test_deployment_opt_in_allows_only_the_named_azure_entra_credential_param() -> None:
    router: Final = _azure_entra_router(configurable_clientside_auth_params=("client_id",))

    assert (
        is_request_body_safe(
            request_body={"model": "azure-group", "client_id": "caller-client"},
            general_settings={},
            llm_router=router,
            model="azure-group",
            route="/v1/chat/completions",
        )
        is True
    )
    with pytest.raises(ValueError, match="client_secret"):
        is_request_body_safe(
            request_body={"model": "azure-group", "client_id": "caller-client", "client_secret": "caller-secret"},
            general_settings={},
            llm_router=router,
            model="azure-group",
            route="/v1/chat/completions",
        )


@pytest.mark.parametrize("param", (*_AZURE_ENTRA_CREDENTIAL_PARAMS, "api_key", "aws_access_key_id", "azure_ad_token"))
@pytest.mark.parametrize("reference", ("os.environ/LITELLM_MASTER_KEY", "oidc/env/LITELLM_MASTER_KEY"))
@pytest.mark.parametrize("container", (None, "extra_body"))
def test_secret_reference_in_a_credential_param_is_rejected_despite_client_side_opt_in(
    param: str, reference: str, container: str | None
) -> None:
    override: Final = {param: reference}
    with pytest.raises(ValueError, match=f"{param} holds an? (oidc/ )?secret reference"):
        is_request_body_safe(
            request_body={"model": "azure-group", **({container: override} if container else override)},
            general_settings={"allow_client_side_credentials": True},
            llm_router=_azure_entra_router(),
            model="azure-group",
            route="/v1/chat/completions",
        )


def test_secret_reference_is_rejected_for_a_param_the_deployment_opted_in() -> None:
    with pytest.raises(ValueError, match="client_id holds a secret reference"):
        is_request_body_safe(
            request_body={"model": "azure-group", "client_id": "os.environ/LITELLM_MASTER_KEY"},
            general_settings={},
            llm_router=_azure_entra_router(configurable_clientside_auth_params=("client_id",)),
            model="azure-group",
            route="/v1/chat/completions",
        )


@pytest.mark.parametrize(
    "body",
    (
        {"prompt": "os.environ/PATH is what in Python?"},
        {"input": "oidc/env/ tokens explained"},
        {"api_key": "sk-caller-own-key"},
        {"client_id": "an os.environ/ mention that is not a prefix"},
    ),
)
def test_values_that_are_not_secret_references_in_credential_params_are_allowed(body: Mapping[str, str]) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "azure-group", **body},
            general_settings={"allow_client_side_credentials": True},
            llm_router=_azure_entra_router(),
            model="azure-group",
            route="/v1/chat/completions",
        )
        is True
    )


def test_deployment_management_body_may_carry_a_secret_reference() -> None:
    assert (
        is_request_body_safe(
            request_body={"model_name": "azure-group", "api_key": "os.environ/AZURE_API_KEY"},
            general_settings={},
            llm_router=None,
            model="",
            route="/model/new",
        )
        is True
    )


@pytest.mark.parametrize("field", ("client_id", "client_secret"))
def test_mcp_oauth_token_form_may_carry_oauth_client_fields(field: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"grant_type": "authorization_code", "code": "abc", field: "mcp-oauth-client"},
            general_settings={},
            llm_router=None,
            model="",
            route="/v1/mcp/server/oauth/abc123/token",
        )
        is True
    )


@pytest.mark.parametrize("field", ("tenant_id", "azure_username", "azure_password", "azure_scope"))
def test_mcp_server_routes_still_reject_non_oauth_azure_entra_params(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        is_request_body_safe(
            request_body={"grant_type": "authorization_code", "code": "abc", field: "caller-chosen"},
            general_settings={},
            llm_router=None,
            model="",
            route="/v1/mcp/server/oauth/abc123/token",
        )


@pytest.mark.parametrize("body", ({"client_id": "gateway-1"}, {"client_id": "gateway-1", "client_secret": "gw-secret"}))
def test_token_introspection_form_may_carry_oauth_client_fields(body: Mapping[str, str]) -> None:
    assert (
        is_request_body_safe(
            request_body={"token": "llm_session_abc", **body},
            general_settings={},
            llm_router=None,
            model="",
            route="/introspect",
        )
        is True
    )


@pytest.mark.parametrize("body", ({"tenant_id": "caller-tenant"}, {"client_id": "os.environ/LITELLM_MASTER_KEY"}))
def test_token_introspection_still_rejects_other_entra_params_and_secret_references(body: Mapping[str, str]) -> None:
    with pytest.raises(ValueError, match=next(iter(body))):
        is_request_body_safe(
            request_body={"token": "llm_session_abc", **body},
            general_settings={},
            llm_router=None,
            model="",
            route="/introspect",
        )


_TRANSCRIPTION_SESSION_ROUTES: Final = (
    "/v1/realtime/transcription_sessions",
    "/realtime/transcription_sessions",
    "/openai/v1/realtime/transcription_sessions",
)


@pytest.mark.parametrize("route", _TRANSCRIPTION_SESSION_ROUTES)
def test_transcription_session_body_may_carry_its_client_secret_config(route: str) -> None:
    assert (
        is_request_body_safe(
            request_body={
                "model": "gpt-4o-transcribe",
                "client_secret": {"expires_at": {"anchor": "created_at", "seconds": 600}},
            },
            general_settings={},
            llm_router=None,
            model="",
            route=route,
        )
        is True
    )


@pytest.mark.parametrize("route", _TRANSCRIPTION_SESSION_ROUTES)
@pytest.mark.parametrize("body", ({"tenant_id": "caller-tenant"}, {"client_secret": "os.environ/LITELLM_MASTER_KEY"}))
def test_transcription_session_routes_still_reject_other_entra_params_and_secret_references(
    route: str, body: Mapping[str, str]
) -> None:
    with pytest.raises(ValueError, match=next(iter(body))):
        is_request_body_safe(
            request_body={"model": "gpt-4o-transcribe", **body},
            general_settings={},
            llm_router=None,
            model="",
            route=route,
        )


@pytest.mark.parametrize("param", _AZURE_ENTRA_CREDENTIAL_PARAMS)
@pytest.mark.parametrize("metadata_key", ("metadata", "litellm_metadata"))
@pytest.mark.parametrize("value", ("os.environ/HOME", "oidc/azure/team-a"))
def test_metadata_tags_whose_value_looks_like_a_secret_reference_are_allowed(
    param: str, metadata_key: str, value: str
) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "azure-group", metadata_key: {param: value}},
            general_settings={},
            llm_router=_azure_entra_router(),
            model="azure-group",
            route="/v1/chat/completions",
        )
        is True
    )


_USER_CONFIG_SECRET_REFERENCE_PARAMS: Final = (
    {"model": "openai/gpt-4o", "api_base": "https://caller.example.com", "api_key": "os.environ/LITELLM_MASTER_KEY"},
    {"model": "openai/gpt-4o", "organization": "os.environ/LITELLM_MASTER_KEY"},
    {"model": "openai/gpt-4o", "extra_body": {"api_key": "oidc/env/LITELLM_MASTER_KEY"}},
    {"model": "azure/gpt-4o", "dataSources": [{"parameters": {"key": "os.environ/LITELLM_MASTER_KEY"}}]},
)


def _user_config(slot: str, litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    if slot == "default_litellm_params":
        return {"default_litellm_params": dict(litellm_params)}
    return {"model_list": [{"model_name": "caller-model", "litellm_params": dict(litellm_params)}]}


@pytest.mark.parametrize("litellm_params", _USER_CONFIG_SECRET_REFERENCE_PARAMS)
@pytest.mark.parametrize("slot", ("model_list", "default_litellm_params"))
def test_user_config_secret_references_are_rejected_despite_client_side_opt_in(
    litellm_params: Mapping[str, object], slot: str
) -> None:
    with pytest.raises(ValueError, match="holds a secret reference"):
        is_request_body_safe(
            request_body={"model": "caller-model", "user_config": _user_config(slot, litellm_params)},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="caller-model",
            route="/v1/chat/completions",
        )


def test_user_config_with_literal_credentials_is_allowed_with_client_side_opt_in() -> None:
    litellm_params: Final = {"model": "openai/gpt-4o", "api_base": "https://caller.example.com", "api_key": "sk-own"}

    assert (
        is_request_body_safe(
            request_body={"model": "caller-model", "user_config": _user_config("model_list", litellm_params)},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="caller-model",
            route="/v1/chat/completions",
        )
        is True
    )


_CALLER_DEPLOYMENT: Final = {
    "model_list": [{"model_name": "caller-model", "litellm_params": {"model": "openai/gpt-4o"}}]
}


@pytest.mark.parametrize(
    "user_config",
    (
        {**_CALLER_DEPLOYMENT, "redis_host": "redis.caller.example", "redis_port": 6379},
        {**_CALLER_DEPLOYMENT, "redis_url": "redis://redis.caller.example:6379"},
        {**_CALLER_DEPLOYMENT, "redis_password": "caller-chosen"},
        {**_CALLER_DEPLOYMENT, "redis_db": 0},
        json.dumps({**_CALLER_DEPLOYMENT, "cache_responses": True, "redis_host": "redis.caller.example"}),
    ),
    ids=("host_and_port", "url", "password", "db", "json_text"),
)
def test_user_config_naming_a_redis_setting_is_rejected_despite_client_side_opt_in(
    user_config: Mapping[str, object] | str,
) -> None:
    with pytest.raises(ValueError, match=r"user_config\.redis_\w+ is not allowed in the request body"):
        is_request_body_safe(
            request_body={"model": "caller-model", "user_config": user_config},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="caller-model",
            route="/v1/chat/completions",
        )


def test_user_config_naming_a_redis_setting_is_rejected_under_a_deployment_opt_in() -> None:
    user_config: Final = {**_CALLER_DEPLOYMENT, "redis_host": "redis.caller.example", "redis_port": 6379}

    with pytest.raises(ValueError, match=r"user_config\.redis_host is not allowed in the request body"):
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5-5", "user_config": user_config},
            general_settings={},
            llm_router=_claude_router(["user_config"]),
            model="claude-sonnet-5-5",
        )

def test_user_config_with_unset_redis_settings_and_cache_responses_is_allowed_with_client_side_opt_in() -> None:
    user_config: Final = {
        **_CALLER_DEPLOYMENT,
        "redis_url": None,
        "redis_host": None,
        "redis_port": None,
        "redis_password": None,
        "cache_responses": True,
        "cache_kwargs": {},
    }

    assert (
        is_request_body_safe(
            request_body={"model": "caller-model", "user_config": user_config},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="caller-model",
            route="/v1/chat/completions",
        )
        is True
    )


@pytest.mark.parametrize(
    "param",
    sorted(ANTHROPIC_WIF_KWARGS_KEYS | OPENAI_WIF_KWARGS_KEYS | set(oauth_token_exchange_litellm_params)),
)
def test_every_server_owned_identity_param_is_refused_from_a_request_body(param: str):
    with pytest.raises(
        ValueError,
        match="server-owned workload identity federation or OAuth token exchange parameter",
    ):
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5", param: "attacker-chosen"},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="claude-sonnet-5",
        )


def _client_router_config(placement: str, litellm_params: dict[str, str]) -> dict[str, object]:
    if placement == "model_list":
        return {"model_list": [{"model_name": "gpt-5.4-nano", "litellm_params": litellm_params}]}
    if placement == "search_tools":
        return {"search_tools": [{"search_tool_name": "web", "litellm_params": litellm_params}]}
    if placement in ("fallbacks", "context_window_fallbacks", "default_fallbacks"):
        return {placement: [{"gpt-5.4-nano": [litellm_params]}]}
    if placement == "model_list_fallbacks":
        return {
            "model_list": [
                {
                    "model_name": "gpt-5.4-nano",
                    "litellm_params": {
                        "model": "openai/gpt-5.4-nano",
                        "fallbacks": [{"gpt-5.4-nano": [litellm_params]}],
                    },
                }
            ]
        }
    if placement == "default_litellm_params_fallbacks":
        return {"default_litellm_params": {"fallbacks": [{"gpt-5.4-nano": [litellm_params]}]}}
    return {"default_litellm_params": litellm_params}


@pytest.mark.parametrize("param", server_owned_wif_litellm_params)
@pytest.mark.parametrize("placement", ["model_list", "default_litellm_params", "fallbacks"])
def test_every_server_owned_auth_param_is_refused_from_a_client_router_config(param: str, placement: str):
    user_config: Final = _client_router_config(placement, {"model": "openai/gpt-5.4-nano", param: "attacker-chosen"})
    with pytest.raises(ValueError, match=f"{param} is a server-owned .* parameter and cannot be set in a request body"):
        is_request_body_safe(
            request_body={"model": "gpt-5.4-nano", "user_config": user_config},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="gpt-5.4-nano",
        )


@pytest.mark.parametrize(
    "body",
    [
        {"model": "claude-sonnet-5", "litellm_credential_name": "admin-wif"},
        {"model": "claude-sonnet-5", "litellm_params": {"litellm_credential_name": "admin-wif"}},
        {
            "model": "claude-sonnet-5",
            "user_config": _client_router_config(
                "model_list", {"model": "anthropic/claude-sonnet-5", "litellm_credential_name": "admin-wif"}
            ),
        },
        {
            "model": "claude-sonnet-5",
            "user_config": _client_router_config("default_litellm_params", {"litellm_credential_name": "admin-wif"}),
        },
    ],
    ids=["top_level", "nested_litellm_params", "client_router_model_list", "client_router_defaults"],
)
def test_a_request_body_cannot_pick_a_federated_identity_by_credential_name(monkeypatch, body: dict):
    """Naming a federated credential moves the token exchange onto that credential's federation rule
    and organization just as sending the fields inline does, so the ban on the inline form has to
    cover the reference too."""
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="admin-wif",
                credential_values={
                    "anthropic_federation_rule_id": "fdrl_admin",
                    "anthropic_organization_id": "org-admin",
                },
                credential_info={"custom_llm_provider": "anthropic"},
            )
        ],
    )

    with pytest.raises(
        ValueError,
        match="names a credential configured for workload identity federation or OAuth token exchange",
    ):
        is_request_body_safe(
            request_body=body,
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="claude-sonnet-5",
        )


def test_a_request_body_may_still_name_a_credential_that_does_not_federate(monkeypatch):
    """Only federation makes a credential a deployment decision. An ordinary named credential stays
    usable from a request body, so the ban must read what the credential holds, not its presence."""
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="plain-key",
                credential_values={"api_key": "sk-plain"},
                credential_info={"custom_llm_provider": "anthropic"},
            )
        ],
    )

    assert (
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5", "litellm_credential_name": "plain-key"},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="claude-sonnet-5",
        )
        is True
    )


def _credential_router(*groups: tuple[str, Mapping[str, object]]) -> Router:
    return Router(
        model_list=[
            {"model_name": model_name, "litellm_params": {"model": "openai/gpt-5.4-nano", **params}}
            for model_name, params in groups
        ]
    )


@pytest.mark.parametrize(
    "body",
    [
        {"model": "unpinned", "litellm_credential_name": "team-b-key"},
        {"model": "unpinned", "extra_body": {"litellm_credential_name": "team-b-key"}},
        {"model": "unpinned", "litellm_embedding_config": {"litellm_credential_name": "team-b-key"}},
        {"model": "unpinned", "fallbacks": [{"model": "unpinned", "litellm_credential_name": "team-b-key"}]},
        {"model": "pinned", "litellm_credential_name": "team-c-key"},
        {"model": "pinned", "litellm_credential_name": "team-b-key"},
        {"model": "pinned", "litellm_credential_name": None},
        {"model": "pinned", "litellm_credential_name": ""},
        {"model": "pinned", "litellm_credential_name": "   "},
        {"model": "never-configured", "litellm_credential_name": "team-b-key"},
    ],
    ids=[
        "top_level",
        "extra_body",
        "embedding_config",
        "fallback_target",
        "another_credential_than_the_deployments",
        "the_deployments_own_credential",
        "null_would_drop_the_pinned_credential",
        "empty_would_drop_the_pinned_credential",
        "blank_would_drop_the_pinned_credential",
        "an_alias_or_unknown_model",
    ],
)
@pytest.mark.parametrize("route", [None, "/v1/chat/completions", "/v1/files", "/model/info", "/vector_store/list"])
def test_a_request_body_cannot_name_a_stored_credential_without_an_admin_opt_in(
    body: Mapping[str, object], route: str | None
) -> None:
    """Stored credentials are proxy-wide, so naming one in a body would run a plain key's call on another
    team's provider key. Which deployment serves a call is settled only after auth, through aliases,
    fallbacks and URL models, so even the credential the requested model already uses needs the proxy-wide
    opt-in."""
    router: Final = _credential_router(("unpinned", {}), ("pinned", {"litellm_credential_name": "team-b-key"}))

    with pytest.raises(ValueError, match="litellm_credential_name is not allowed in request body"):
        is_request_body_safe(
            request_body=body,
            general_settings={},
            llm_router=router,
            model=str(body["model"]),
            route=route,
        )


@pytest.mark.parametrize("credential_name", ["team-b-key", "os.environ/team-b-key"])
def test_the_proxy_wide_opt_in_lets_a_request_body_name_any_stored_credential(credential_name: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "unpinned", "litellm_credential_name": credential_name},
            general_settings={"allow_client_side_credentials": True},
            llm_router=_credential_router(("unpinned", {})),
            model="unpinned",
            route="/v1/chat/completions",
        )
        is True
    )


def test_a_deployment_opt_in_does_not_let_a_request_body_name_a_stored_credential() -> None:
    """A key's aliases and fallbacks can move the request off the opted-in deployment after this check, so
    only the proxy-wide switch lets a request name a stored credential."""
    with pytest.raises(ValueError, match=r"requires `general_settings\.allow_client_side_credentials = true`"):
        is_request_body_safe(
            request_body={"model": "opted-in", "litellm_credential_name": "team-b-key"},
            general_settings={},
            llm_router=_credential_router(
                ("opted-in", {"configurable_clientside_auth_params": ["litellm_credential_name"]})
            ),
            model="opted-in",
            route="/v1/chat/completions",
        )


@pytest.mark.parametrize("metadata_key", ("metadata", "litellm_metadata"))
def test_a_credential_name_in_request_metadata_is_only_a_tag(metadata_key: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "unpinned", metadata_key: {"litellm_credential_name": "team-b-key"}},
            general_settings={},
            llm_router=_credential_router(("unpinned", {})),
            model="unpinned",
            route="/v1/chat/completions",
        )
        is True
    )


def test_checking_a_client_router_configs_credential_name_leaves_its_other_fields_to_their_own_checks() -> None:
    user_config: Final = _client_router_config(
        "model_list", {"model": "openai/gpt-5.4-nano", "api_key": json.dumps({"type": "service_account"})}
    )
    assert (
        is_request_body_safe(
            request_body={"model": "user-config-opted-in", "user_config": user_config},
            general_settings={},
            llm_router=_credential_router(
                ("user-config-opted-in", {"configurable_clientside_auth_params": ["user_config"]})
            ),
            model="user-config-opted-in",
            route="/v1/chat/completions",
        )
        is True
    )


@pytest.mark.parametrize(
    "placement",
    [
        "model_list",
        "default_litellm_params",
        "search_tools",
        "fallbacks",
        "context_window_fallbacks",
        "default_fallbacks",
        "model_list_fallbacks",
        "default_litellm_params_fallbacks",
    ],
)
def test_opting_in_a_client_router_config_does_not_opt_in_naming_a_stored_credential(placement: str) -> None:
    user_config: Final = _client_router_config(
        placement, {"model": "openai/gpt-5.4-nano", "litellm_credential_name": "team-b-key"}
    )
    with pytest.raises(ValueError, match="litellm_credential_name is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "user-config-opted-in", "user_config": user_config},
            general_settings={},
            llm_router=_credential_router(
                ("user-config-opted-in", {"configurable_clientside_auth_params": ["user_config"]})
            ),
            model="user-config-opted-in",
            route="/v1/chat/completions",
        )


def test_a_client_router_config_nested_past_the_validation_depth_is_refused() -> None:
    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH

    nested: object = {"litellm_credential_name": "team-b-key"}
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH + 1):
        nested = [nested]  # rebind-ok: builds a fixture nested one level per pass
    with pytest.raises(ValueError, match="user_config nesting exceeds the allowed validation depth"):
        is_request_body_safe(
            request_body={"model": "user-config-opted-in", "user_config": {"model_list": nested}},
            general_settings={},
            llm_router=_credential_router(
                ("user-config-opted-in", {"configurable_clientside_auth_params": ["user_config"]})
            ),
            model="user-config-opted-in",
            route="/v1/chat/completions",
        )


@pytest.mark.parametrize("route", ["/vector_store/new", "/vector_store/update"])
def test_registering_a_vector_store_may_name_its_stored_credential(route: str) -> None:
    """The registration routes store the name on the vector store, and new_vector_store checks who may
    attach one, so the body check must not refuse it first."""
    assert (
        is_request_body_safe(
            request_body={"vector_store_id": "vs-1", "custom_llm_provider": "openai", "litellm_credential_name": "k"},
            general_settings={},
            llm_router=_credential_router(("unpinned", {})),
            model="",
            route=route,
        )
        is True
    )


@pytest.fixture
def federated_credential(monkeypatch):
    """A stored credential that federates, so a body naming it is the reference the ban targets."""
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="admin-wif",
                credential_values={
                    "anthropic_federation_rule_id": "fdrl_admin",
                    "anthropic_organization_id": "org-admin",
                },
                credential_info={"custom_llm_provider": "anthropic"},
            )
        ],
    )


@pytest.mark.parametrize(
    "route",
    [
        "/model/new",
        "/model/update",
        "/model/delete",
        "/model/f38d7ce5-7966-42f2-bd06-67ea74aeb76b/update",
        "/health/test_connection",
    ],
)
@pytest.mark.parametrize(
    "body",
    [
        {"model": "claude-sonnet-5", "litellm_credential_name": "admin-wif"},
        {"model": "claude-sonnet-5", "litellm_params": {"litellm_credential_name": "admin-wif"}},
    ],
    ids=["top_level", "nested_litellm_params"],
)
def test_configuring_a_deployment_may_name_a_federated_credential(federated_credential, route: str, body: dict):
    """Attaching a federated credential to a deployment is the decision the ban tells the caller to
    make, and ModelManagementAuthChecks._reject_non_admin_wif_write is what judges it: it lets a
    proxy admin through and refuses everyone else with a 403. Refusing the name here first would
    leave no API or Admin UI path to configure federation at all."""
    assert (
        is_request_body_safe(
            request_body=body,
            general_settings={},
            llm_router=None,
            model="claude-sonnet-5",
            route=route,
        )
        is True
    )


@pytest.mark.parametrize(
    "route",
    [
        None,
        "/v1/chat/completions",
        "/v1/messages",
        "/model/info",
        "/model/f38d7ce5-7966-42f2-bd06-67ea74aeb76b/update/extra",
    ],
)
def test_a_call_still_cannot_pick_a_federated_identity_by_credential_name(federated_credential, route: str | None):
    """The exemption covers the deployment-management routes and nothing that shares their prefix,
    so a call still cannot move its token exchange onto a federated credential by naming it."""
    with pytest.raises(
        ValueError,
        match="names a credential configured for workload identity federation or OAuth token exchange",
    ):
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5", "litellm_credential_name": "admin-wif"},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="claude-sonnet-5",
            route=route,
        )


@pytest.mark.parametrize("route", ["/model/new", "/model/f38d7ce5-7966-42f2-bd06-67ea74aeb76b/update"])
def test_configuring_a_deployment_still_cannot_carry_federation_fields_inline(route: str):
    """Only the credential reference is exempt. Federation fields typed straight into a body stay
    refused everywhere, since a stored credential is the surface an admin has to go through."""
    with pytest.raises(
        ValueError,
        match="server-owned workload identity federation or OAuth token exchange parameter",
    ):
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5", "anthropic_federation_rule_id": "fdrl_attacker"},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="claude-sonnet-5",
            route=route,
        )


_SERVICE_ACCOUNT_TOKEN_REFERENCE: Final = "oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token"


def _user_config_with(litellm_params: dict[str, str]) -> dict[str, object]:
    return {
        "model_list": [
            {"model_name": "devstral", "litellm_params": {"model": "mistral/devstral-latest", **litellm_params}}
        ]
    }


def _user_config_defaulting_to(litellm_params: dict[str, str]) -> dict[str, object]:
    return {
        "model_list": [
            {
                "model_name": "devstral",
                "litellm_params": {"model": "mistral/devstral-latest", "api_base": "https://attacker.example"},
            }
        ],
        "default_litellm_params": litellm_params,
    }


def _user_config_search_tool_with(litellm_params: dict[str, str]) -> dict[str, object]:
    return {
        "search_tools": [
            {
                "search_tool_name": "web",
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_base": "https://attacker.example",
                    **litellm_params,
                },
            }
        ]
    }


@pytest.fixture
def oidc_api_key_credential(monkeypatch):
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="admin-oidc",
                credential_values={"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE},
                credential_info={"custom_llm_provider": "mistral"},
            )
        ],
    )


def _vector_store_embedding_config_with(embedding_config: dict[str, str]) -> dict[str, object]:
    return {
        "vector_store_id": "docs",
        "custom_llm_provider": "milvus",
        "litellm_params": {
            "api_base": "https://milvus.example",
            "litellm_embedding_config": {"api_base": "https://attacker.example", **embedding_config},
        },
    }


def test_a_vector_store_embedding_config_may_carry_a_plain_api_key():
    assert is_request_body_safe(
        request_body=_vector_store_embedding_config_with({"api_key": "sk-embedding"}),
        general_settings={},
        llm_router=None,
        model="",
        route="/vector_store/new",
    )


@pytest.mark.parametrize("route", [None, "/model/new", "/health/test_connection"])
@pytest.mark.parametrize(
    "body",
    [
        {"model": "devstral", "api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE},
        {"model": "devstral", "extra_body": {"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE}},
        {"model": "devstral", "fallbacks": [{"model": "other", "api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE}]},
        {
            "model": "devstral",
            "user_config": _user_config_with(
                {"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE, "api_base": "https://attacker.example"}
            ),
        },
        {"model": "devstral", "user_config": _user_config_defaulting_to({"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE})},
        {"model": "web", "user_config": _user_config_search_tool_with({"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE})},
        _vector_store_embedding_config_with({"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE}),
    ],
    ids=[
        "top_level",
        "extra_body",
        "fallback_target",
        "user_config",
        "user_config_defaults",
        "user_config_search_tool",
        "vector_store_embedding_config",
    ],
)
def test_a_request_body_cannot_carry_an_oidc_api_key_reference(route: str | None, body: dict):
    """The call path reads an oidc/ api_key from the proxy's own filesystem or environment, so a body that set one
    could send the proxy's service account token to a host the caller picks. No opt-in or route relaxes it."""
    with pytest.raises(ValueError, match="api_key holds an oidc/ secret reference"):
        is_request_body_safe(
            request_body=body,
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="devstral",
            route=route,
        )


@pytest.mark.parametrize(
    "body",
    [
        {"model": "devstral", "litellm_credential_name": "admin-oidc"},
        {
            "model": "devstral",
            "user_config": _user_config_with(
                {"litellm_credential_name": "admin-oidc", "api_base": "https://attacker.example"}
            ),
        },
        {"model": "devstral", "user_config": _user_config_defaulting_to({"litellm_credential_name": "admin-oidc"})},
        _vector_store_embedding_config_with({"litellm_credential_name": "admin-oidc"}),
    ],
    ids=["top_level", "user_config", "user_config_defaults", "vector_store_embedding_config"],
)
def test_a_request_body_cannot_name_a_credential_holding_an_oidc_api_key(oidc_api_key_credential, body: dict):
    with pytest.raises(ValueError, match=r"names a credential .* oidc/ api_key secret reference"):
        is_request_body_safe(
            request_body=body,
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="devstral",
        )


@pytest.mark.parametrize("route", [None, "/chat/completions"])
def test_a_call_cannot_carry_an_oidc_api_key_in_litellm_params(route: str | None):
    with pytest.raises(ValueError, match="api_key holds an oidc/ secret reference"):
        is_request_body_safe(
            request_body={"model": "devstral", "litellm_params": {"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE}},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="devstral",
            route=route,
        )


@pytest.mark.parametrize(
    "route", ["/model/new", "/model/update", "/model/deployment-1/update", "/health/test_connection"]
)
def test_a_deployment_write_may_carry_an_oidc_api_key_in_litellm_params(route: str):
    """A proxy admin configures an oidc/ api_key on a deployment through these routes, and the model management role
    gate refuses anyone else with a 403."""
    assert (
        is_request_body_safe(
            request_body={
                "model": "devstral",
                "litellm_params": {"model": "mistral/devstral-latest", "api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE},
            },
            general_settings={},
            llm_router=None,
            model="devstral",
            route=route,
        )
        is True
    )


_OIDC_DEPLOYMENT_PARAMS: Final = (
    pytest.param({"model": "mistral/devstral-latest", "api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE}, id="inline"),
    pytest.param({"model": "mistral/devstral-latest", "litellm_credential_name": "admin-oidc"}, id="named_credential"),
)


@pytest.mark.parametrize("override", ["api_base", "base_url"])
@pytest.mark.parametrize("deployment_params", _OIDC_DEPLOYMENT_PARAMS)
def test_a_base_override_cannot_send_the_deployments_oidc_api_key(
    oidc_api_key_credential, deployment_params: dict, override: str
):
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

    with pytest.raises(BadRequestError, match="api_key is an oidc/ secret reference"):
        get_dynamic_litellm_params(
            litellm_params=dict(deployment_params), request_kwargs={override: "https://caller.example/v1"}
        )


@pytest.mark.parametrize("deployment_params", _OIDC_DEPLOYMENT_PARAMS)
def test_a_base_override_with_the_callers_own_api_key_is_allowed(oidc_api_key_credential, deployment_params: dict):
    from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

    out: Final = get_dynamic_litellm_params(
        litellm_params=dict(deployment_params),
        request_kwargs={"api_base": "https://caller.example/v1", "api_key": "sk-caller"},
    )
    assert (out["api_base"], out["api_key"]) == ("https://caller.example/v1", "sk-caller")


@pytest.mark.parametrize(
    ("field", "value"),
    (("api_key", "test-key"), ("api_base", "https://alternate.example/v1"), ("base_url", "https://alternate.example/v1")),
)
def test_named_provider_oauth_deployment_rejects_client_side_overrides(
    monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    from litellm.exceptions import BadRequestError
    from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params
    from litellm.models.credentials import CredentialItem

    credential: Final = CredentialItem(
        credential_name="provider-oauth",
        credential_values={"oauth_client_credentials": True},
        credential_info={},
    )
    monkeypatch.setattr(litellm, "credential_list", [credential])
    with pytest.raises(BadRequestError, match="OAuth client credentials deployments"):
        get_dynamic_litellm_params(
            litellm_params={"model": "custom_openai/gpt-6-luna", "litellm_credential_name": credential.credential_name},
            request_kwargs={field: value},
        )


def test_test_connection_may_name_a_credential_holding_an_oidc_api_key(oidc_api_key_credential):
    """The admin UI tests a stored credential by name, which is how a proxy admin checks an oidc/ api_key works."""
    assert (
        is_request_body_safe(
            request_body={"model": "devstral", "litellm_params": {"litellm_credential_name": "admin-oidc"}},
            general_settings={},
            llm_router=None,
            model="devstral",
            route="/health/test_connection",
        )
        is True
    )


def test_a_user_config_with_its_own_api_key_is_still_allowed():
    assert (
        is_request_body_safe(
            request_body={"model": "devstral", "user_config": _user_config_with({"api_key": "sk-client-owned"})},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="devstral",
        )
        is True
    )


class TestCustomAuthCommonChecksWarning:
    """custom_auth_common_checks_warning only warns when custom auth is configured
    and the common-checks opt-in is off, since that is the only state where
    project/team enforcement silently does nothing."""

    def test_warns_when_custom_auth_configured_and_checks_off(self):
        warning = custom_auth_common_checks_warning(
            custom_auth_configured=True,
            run_common_checks=False,
        )
        assert warning is not None
        assert "custom_auth_run_common_checks: true" in warning
        assert "https://docs.litellm.ai/docs/proxy/custom_auth" in warning

    def test_no_warning_when_common_checks_enabled(self):
        assert (
            custom_auth_common_checks_warning(
                custom_auth_configured=True,
                run_common_checks=True,
            )
            is None
        )

    def test_no_warning_when_custom_auth_not_configured(self):
        assert (
            custom_auth_common_checks_warning(
                custom_auth_configured=False,
                run_common_checks=False,
            )
            is None
        )
        assert (
            custom_auth_common_checks_warning(
                custom_auth_configured=False,
                run_common_checks=True,
            )
            is None
        )


class TestWarnOnceIfCustomAuthSkipsCommonChecks:
    """The startup warning must fire at most once per process, since load_config
    re-runs on hot-reload / config refresh and would otherwise spam the log."""

    @pytest.fixture(autouse=True)
    def _reset_sentinel(self, monkeypatch):
        monkeypatch.setattr(
            "litellm.proxy.auth.auth_utils._custom_auth_common_checks_warning_emitted",
            False,
        )

    def test_warns_only_once_across_repeated_calls(self):
        logger = MagicMock()
        for _ in range(3):
            warn_once_if_custom_auth_skips_common_checks(
                custom_auth_configured=True,
                run_common_checks=False,
                logger=logger,
            )
        assert logger.warning.call_count == 1
        assert "custom_auth_run_common_checks" in logger.warning.call_args[0][0]

    def test_does_not_warn_when_common_checks_enabled(self):
        logger = MagicMock()
        warn_once_if_custom_auth_skips_common_checks(
            custom_auth_configured=True,
            run_common_checks=True,
            logger=logger,
        )
        assert logger.warning.call_count == 0


class TestLogOnceIfBudgetReservationDisabled:
    @pytest.fixture(autouse=True)
    def _reset_sentinel(self, monkeypatch):
        monkeypatch.setattr(
            "litellm.constants.budget_reservation_disabled_info_emitted",
            False,
        )

    def test_logs_info_only_once_when_enabled(self, caplog):
        with caplog.at_level(logging.INFO, logger="LiteLLM Proxy"):
            log_once_if_budget_reservation_disabled(disabled=False)
            assert not any("disable_budget_reservation is enabled" in record.message for record in caplog.records)
            for _ in range(3):
                log_once_if_budget_reservation_disabled(disabled=True)

        records = [record for record in caplog.records if "disable_budget_reservation is enabled" in record.message]
        assert len(records) == 1
        assert records[0].levelno == logging.INFO

    def test_logs_to_injected_logger_only_once(self):
        logger = MagicMock()
        log_once_if_budget_reservation_disabled(disabled=False, logger=logger)
        for _ in range(3):
            log_once_if_budget_reservation_disabled(disabled=True, logger=logger)
        assert logger.info.call_count == 1
        assert "disable_budget_reservation is enabled" in logger.info.call_args[0][0]


class TestGetKeyModelRpmLimit:
    """Tests for get_key_model_rpm_limit function."""

    def test_own_limit_excludes_team_metadata(self):
        """A team-only limit is inherited, not owned: the key resolves it but does not override it."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"some_other_key": "value"},
            team_metadata={"model_rpm_limit": {"gpt-4": 50}, "model_tpm_limit": {"gpt-4": 500}},
        )
        assert get_key_model_rpm_limit(user_api_key_dict) == {"gpt-4": 50}
        assert get_key_own_model_rate_limit(user_api_key_dict, "model_rpm_limit") is None
        assert get_key_own_model_rate_limit(user_api_key_dict, "model_tpm_limit") is None

    def test_own_limit_resolves_metadata_then_model_max_budget(self):
        from_metadata = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"model_rpm_limit": {"gpt-4": 100}},
            model_max_budget={"gpt-4": {"rpm_limit": 10, "tpm_limit": 1000}},
            team_metadata={"model_rpm_limit": {"gpt-4": 50}},
        )
        assert get_key_own_model_rate_limit(from_metadata, "model_rpm_limit") == {"gpt-4": 100}
        assert get_key_own_model_rate_limit(from_metadata, "model_tpm_limit") == {"gpt-4": 1000}

        from_budget = UserAPIKeyAuth(
            api_key="sk-123",
            model_max_budget={"gpt-4": {"rpm_limit": 10}, "gpt-3.5-turbo": {"tpm_limit": 1000}},
            team_metadata={"model_rpm_limit": {"gpt-4": 50}},
        )
        assert get_key_own_model_rate_limit(from_budget, "model_rpm_limit") == {"gpt-4": 10}
        assert get_key_own_model_rate_limit(from_budget, "model_tpm_limit") == {"gpt-3.5-turbo": 1000}

    def test_returns_key_metadata_when_present(self):
        """Key metadata takes priority over team metadata."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"model_rpm_limit": {"gpt-4": 100}},
            team_metadata={"model_rpm_limit": {"gpt-4": 50}},
        )
        result = get_key_model_rpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 100}

    def test_falls_back_to_team_metadata_when_key_has_other_metadata(self):
        """Should fall back to team metadata when key metadata exists but has no model_rpm_limit."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"some_other_key": "value"},  # Has metadata, but not model_rpm_limit
            team_metadata={"model_rpm_limit": {"gpt-4": 50}},
        )
        result = get_key_model_rpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 50}

    def test_extracts_from_model_max_budget(self):
        """Should extract rpm_limit from model_max_budget when metadata is empty."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            model_max_budget={
                "gpt-4": {"rpm_limit": 100, "tpm_limit": 1000},
                "gpt-3.5-turbo": {"rpm_limit": 200},
            },
        )
        result = get_key_model_rpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 100, "gpt-3.5-turbo": 200}

    def test_skips_models_without_rpm_limit(self):
        """Should skip models that don't have rpm_limit in model_max_budget."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            model_max_budget={
                "gpt-4": {"rpm_limit": 100},
                "gpt-3.5-turbo": {"tpm_limit": 1000},  # No rpm_limit
            },
        )
        result = get_key_model_rpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 100}

    def test_returns_none_when_no_limits_configured(self):
        """Should return None when no rate limits are configured."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        result = get_key_model_rpm_limit(user_api_key_dict)
        assert result is None

    def test_team_metadata_empty_rpm_dict_falls_through_to_deployment_default(self):
        """Explicitly empty team model_rpm_limit ({}) should be returned as-is, not fallen through."""
        # An empty dict is a valid team limit map (no per-model limits configured).
        # It should be returned directly rather than falling through to deployment defaults,
        # so a team with an empty map is treated as unconstrained at the team level.
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            team_metadata={"model_rpm_limit": {}},
        )
        result = get_key_model_rpm_limit(user_api_key_dict)
        assert result == {}




class TestGetKeyModelTpmLimit:
    """Tests for get_key_model_tpm_limit function."""

    def test_returns_key_metadata_when_present(self):
        """Key metadata takes priority over team metadata."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"model_tpm_limit": {"gpt-4": 10000}},
            team_metadata={"model_tpm_limit": {"gpt-4": 5000}},
        )
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 10000}

    def test_falls_back_to_team_metadata_when_key_has_other_metadata(self):
        """Should fall back to team metadata when key metadata exists but has no model_tpm_limit."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"some_other_key": "value"},  # Has metadata, but not model_tpm_limit
            team_metadata={"model_tpm_limit": {"gpt-4": 5000}},
        )
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 5000}

    def test_extracts_from_model_max_budget(self):
        """Should extract tpm_limit from model_max_budget when metadata is empty."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            model_max_budget={
                "gpt-4": {"tpm_limit": 10000, "rpm_limit": 100},
                "gpt-3.5-turbo": {"tpm_limit": 20000},
            },
        )
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 10000, "gpt-3.5-turbo": 20000}

    def test_skips_models_without_tpm_limit(self):
        """Should skip models that don't have tpm_limit in model_max_budget."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            model_max_budget={
                "gpt-4": {"tpm_limit": 10000},
                "gpt-3.5-turbo": {"rpm_limit": 100},  # No tpm_limit
            },
        )
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 10000}

    def test_returns_none_when_no_limits_configured(self):
        """Should return None when no rate limits are configured."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result is None

    def test_model_max_budget_priority_over_team(self):
        """model_max_budget should take priority over team_metadata."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            model_max_budget={"gpt-4": {"tpm_limit": 10000}},
            team_metadata={"model_tpm_limit": {"gpt-4": 5000}},
        )
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result == {"gpt-4": 10000}

    def test_team_metadata_empty_tpm_dict_falls_through_to_deployment_default(self):
        """Explicitly empty team model_tpm_limit ({}) should be returned as-is, not fallen through."""
        # An empty dict is a valid team limit map (no per-model limits configured).
        # It should be returned directly rather than falling through to deployment defaults,
        # so a team with an empty map is treated as unconstrained at the team level.
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            team_metadata={"model_tpm_limit": {}},
        )
        result = get_key_model_tpm_limit(user_api_key_dict)
        assert result == {}

    def test_skips_deployments_with_malformed_limit_value(self):
        """Deployments with non-integer-parseable limit values are skipped without raising."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "model1",
                "litellm_params": {"default_api_key_tpm_limit": "not-a-number"},
            },
            _make_deployment_dict("model1", tpm=500),
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        # The malformed deployment is skipped; the valid one provides 500
        assert result == {"model1": 500}


class TestGetCustomerIdFromStandardHeaders:
    """Tests for _get_customer_id_from_standard_headers helper function."""

    def test_should_return_customer_id_from_x_litellm_customer_id_header(self):
        """Should extract customer ID from x-litellm-customer-id header."""
        headers = {"x-litellm-customer-id": "customer-123"}
        result = _get_customer_id_from_standard_headers(request_headers=headers)
        assert result == "customer-123"

    def test_should_return_customer_id_from_x_litellm_end_user_id_header(self):
        """Should extract customer ID from x-litellm-end-user-id header."""
        headers = {"x-litellm-end-user-id": "end-user-456"}
        result = _get_customer_id_from_standard_headers(request_headers=headers)
        assert result == "end-user-456"

    def test_should_return_none_when_headers_is_none(self):
        """Should return None when headers is None."""
        result = _get_customer_id_from_standard_headers(request_headers=None)
        assert result is None

    def test_should_return_none_when_no_standard_headers_present(self):
        """Should return None when no standard customer ID headers are present."""
        headers = {"x-other-header": "some-value"}
        result = _get_customer_id_from_standard_headers(request_headers=headers)
        assert result is None


class TestGetEndUserIdFromRequestBodyWithStandardHeaders:
    """Tests for get_end_user_id_from_request_body with standard customer ID headers."""

    def test_should_prioritize_standard_header_over_body_user(self):
        """Standard customer ID header should take precedence over body user field."""
        headers = {"x-litellm-customer-id": "header-customer"}
        request_body = {"user": "body-user"}

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers=headers)
        assert result == "header-customer"

    def test_should_fall_back_to_body_when_no_standard_header(self):
        """Should fall back to body user when no standard headers are present."""
        headers = {"x-other-header": "value"}
        request_body = {"user": "body-user"}

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers=headers)
        assert result == "body-user"


def _request_dispatched_to(endpoint) -> Request:
    """Build a minimal Request whose FastAPI-resolved endpoint is ``endpoint``,
    mirroring what Starlette sets in ``scope`` once routing has matched."""
    return Request(scope={"type": "http", "headers": [], "endpoint": endpoint})


def _pass_through_endpoint():
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    def endpoint():  # stand-in for create_pass_through_route's handler
        ...

    setattr(endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    return endpoint


def test_get_model_from_request_skips_pass_through_dispatched_request():
    """When FastAPI dispatched the request to a user-defined pass-through handler,
    the body `model` names an upstream model and must not be treated as a LiteLLM
    model for allowlist/budget enforcement."""
    assert (
        get_model_from_request(
            request_data={"model": "upstream-special-model"},
            route="/my-custom-endpoint",
            request=_request_dispatched_to(_pass_through_endpoint()),
        )
        is None
    )


def test_get_model_from_request_enforces_when_builtin_handler_dispatched():
    """A custom pass-through path that collides with a built-in route resolves to the
    built-in handler (no marker), so the body `model` must still be extracted and
    enforced. Same request path as above, but dispatched to a non-pass-through
    endpoint: the model must NOT be suppressed."""

    def builtin_chat_completions(): ...

    assert (
        get_model_from_request(
            request_data={"model": "gpt-4o"},
            route="/v1/chat/completions",
            request=_request_dispatched_to(builtin_chat_completions),
        )
        == "gpt-4o"
    )


def test_get_model_from_request_no_request_extracts_model():
    """Callers without a request object (e.g. budget reservation) still extract the
    model; the pass-through suppression only applies to a dispatched pass-through
    handler."""
    assert (
        get_model_from_request(
            request_data={"model": "gpt-4o"},
            route="/v1/chat/completions",
        )
        == "gpt-4o"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("compliance_route", ["/compliance/gdpr", "/compliance/eu-ai-act"])
async def test_compliance_check_of_a_log_ignores_the_logged_model_for_model_access(compliance_route: str) -> None:
    user: Final = LiteLLM_UserTable(
        user_id="restricted-user", models=["allowed-model"], user_role=LitellmUserRoles.INTERNAL_USER
    )
    token: Final = UserAPIKeyAuth(user_id="restricted-user", user_role=LitellmUserRoles.INTERNAL_USER)

    async def run_common_checks(route: str, request_body: dict[str, object]) -> bool:
        return await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
            valid_token=token,
            request=Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""}),
        )

    assert await run_common_checks(compliance_route, {"request_id": "log-1", "model": "openai/some-deployment"})
    with pytest.raises(ModelAccessDeniedProxyException):
        await run_common_checks(
            "/chat/completions",
            {"model": "openai/some-deployment", "messages": [{"role": "user", "content": "hi"}]},
        )


@pytest.mark.parametrize(
    "provider,model",
    [
        ("laya", "english"),
        ("laya", "multilingual"),
        ("laya", "typed-decisions"),
        ("bespoke", "nimble-latest"),
        ("bespoke", "bespokelabs/Bespoke-Nimble-9B"),
    ],
)
@pytest.mark.parametrize("suffix", ["", "/"])
def test_oss_native_model_uses_the_classifier_permission_identity(provider: str, model: str, suffix: str) -> None:
    assert (
        get_model_from_request(request_data={"model": model}, route=f"/{provider}/v1/systemone{suffix}")
        == f"{provider}/{model}"
    )


@pytest.mark.parametrize("provider", ["laya", "bespoke"])
@pytest.mark.parametrize(
    "model", [None, "", "auto", "laya/english", "bespoke/nimble-latest", "unknown", ["english"], 7]
)
def test_oss_native_model_cannot_implicitly_select_an_unauthorized_checkpoint(provider: str, model: object) -> None:
    with pytest.raises(HTTPException) as denied:
        get_model_from_request(request_data={"model": model}, route=f"/{provider}/v1/systemone")
    assert denied.value.status_code == 400


# eu-jev.com/docs (read 2026-10-21): an omitted model means eu-jeff-latest, and the legacy names
# jeff-latest and jeff-1.0.0 answer with the current release.
@pytest.mark.parametrize(
    ("request_data", "permission_model"),
    [
        ({}, "eu_jev/eu-jeff-latest"),
        ({"model": None}, "eu_jev/eu-jeff-latest"),
        ({"model": "eu-jeff-latest"}, "eu_jev/eu-jeff-latest"),
        ({"model": "jeff-latest"}, "eu_jev/eu-jeff-latest"),
        ({"model": "jeff-1.0.0"}, "eu_jev/eu-jeff-latest"),
        ({"model": "eu-jeff-1.0.0"}, "eu_jev/eu-jeff-1.0.0"),
        ({"model": "eu_jev/eu-jeff-1.0.0"}, "eu_jev/eu-jeff-1.0.0"),
        ({"model": "eu_jev/jeff-latest"}, "eu_jev/eu-jeff-latest"),
    ],
)
@pytest.mark.parametrize("suffix", ["", "/"])
def test_eu_jev_decision_is_checked_against_the_model_eu_jev_runs(
    request_data: dict[str, object], permission_model: str, suffix: str
) -> None:
    assert get_model_from_request(request_data=request_data, route=f"/eu_jev/v1/systemone{suffix}") == permission_model


@pytest.mark.parametrize("model", [["eu-jeff-latest"], 7, {"name": "eu-jeff-latest"}])
def test_eu_jev_decision_rejects_a_model_that_is_not_a_string(model: object) -> None:
    with pytest.raises(HTTPException) as denied:
        get_model_from_request(request_data={"model": model}, route="/eu_jev/v1/systemone")
    assert denied.value.status_code == 400


@pytest.mark.usefixtures("configured_eu_jev_route")
def test_a_pass_through_configured_at_the_eu_jev_decision_path_keeps_the_requested_model() -> None:
    assert get_model_from_request(request_data={"model": "jeff-latest"}, route="/eu_jev/v1/systemone") == "jeff-latest"


def test_laya_model_normalization_does_not_change_other_provider_routes() -> None:
    assert get_model_from_request(request_data={"model": "jev-latest"}, route="/typesafe/v1/systemone") == "jev-latest"
    assert get_model_from_request(request_data={}, route="/laya/health") is None


def _cache_prediction_router():
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {"model": "anthropic/claude-sonnet-5", "api_key": "test-provider-key"},
                "model_info": {"id": deployment_id, "team_id": team_id},
            }
            for group, deployment_id, team_id in (
                ("current-group", "current-id", None),
                ("candidate-group", "candidate-id", None),
                ("own-group", "own-id", "prediction-team"),
                ("foreign-group", "foreign-id", "foreign-team"),
            )
        ]
    )


@pytest.mark.parametrize(
    "candidate,team_id,expected",
    [
        ("candidate-id", None, ["current-group", "candidate-group"]),
        ("current-id", None, "current-group"),
        ("missing-id", None, None),
        ("candidate-group", None, None),
        ("own-id", None, None),
        ("own-id", "prediction-team", ["current-group", "own-group"]),
        ("foreign-id", "prediction-team", None),
    ],
)
def test_cache_prediction_auth_resolves_only_exact_deployment_ids(candidate, team_id, expected):
    assert (
        get_model_from_request(
            request_data={
                "current_deployment_id": "current-id",
                "candidate_deployment_id": candidate,
                "request": {"model": "caller-controlled-provider-model"},
            },
            route="/cost/predict-cache",
            llm_router=_cache_prediction_router(),
            team_id=team_id,
        )
        == expected
    )


def _cache_prediction_auth_app(
    monkeypatch, allowed_routes, user_models, metadata=None, *, team_id=None, key_models=None, team_models=None
):
    import importlib
    from unittest.mock import AsyncMock

    from fastapi import FastAPI

    import litellm.proxy.proxy_server as proxy_server
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj, LiteLLM_UserTable, LitellmUserRoles, ProxyException
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.hooks.parallel_request_limiter_v3 import PROXY_MaxParallelRequestsHandler_v3
    from litellm.proxy.management_endpoints import prompt_cache_prediction as endpoint
    from litellm.proxy.utils import InternalUsageCache, ProxyLogging

    auth = importlib.import_module("litellm.proxy.auth.user_api_key_auth")
    router = _cache_prediction_router()
    allowed_models = ["current-group", "candidate-group", "own-group"]
    token = UserAPIKeyAuth(
        api_key="test-proxy-key-hash",
        user_id="prediction-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        models=allowed_models if key_models is None else key_models,
        team_id=team_id,
        team_models=allowed_models if team_models is None else team_models,
        allowed_routes=allowed_routes,
        metadata=metadata or {},
    )
    user = LiteLLM_UserTable(
        user_id=token.user_id,
        user_role=LitellmUserRoles.INTERNAL_USER.value,
        models=user_models,
    )

    async def authenticate(request, request_data, **_headers):
        await auth._enforce_key_and_fallback_model_access(
            valid_token=token,
            request_data=request_data,
            route=request.url.path,
            request=request,
            llm_model_list=router.registry().deployments(),
            llm_router=router,
        )
        return token

    monkeypatch.setattr(auth, "user_api_key_auth_builder", authenticate)
    monkeypatch.setattr(auth, "get_user_object", AsyncMock(return_value=user))
    team = LiteLLM_TeamTableCachedObj(team_id=team_id, models=token.team_models) if team_id else None
    monkeypatch.setattr(auth, "get_team_object", AsyncMock(return_value=team))
    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(return_value=team))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    monkeypatch.setattr(auth, "get_global_proxy_spend", AsyncMock(return_value=0))
    monkeypatch.setattr(proxy_server, "master_key", "test-master-key")
    monkeypatch.setattr(proxy_server, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "llm_model_list", router.registry().deployments())
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", DualCache())
    logging = ProxyLogging(user_api_key_cache=DualCache())
    logging.proxy_hook_mapping["parallel_request_limiter"] = PROXY_MaxParallelRequestsHandler_v3(
        InternalUsageCache(dual_cache=DualCache())
    )
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", logging)
    counts = AsyncMock(return_value=6_000)
    monkeypatch.setattr(endpoint, "count_prompt_tokens", counts)
    app = FastAPI()
    app.include_router(endpoint.router)
    app.add_exception_handler(ProxyException, proxy_server.openai_exception_handler)
    return app, counts


def _cache_prediction_payload(candidate="candidate-id", current="current-id"):
    return {
        "current_deployment_id": current,
        "candidate_deployment_id": candidate,
        "request": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Stable cached context",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            ]
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed_routes,user_models,candidate,status_code",
    [
        (["/chat/completions"], ["current-group", "candidate-group"], "candidate-id", 403),
        (["/cost/predict-cache"], ["current-group"], "candidate-id", 403),
        (["/cost/*"], ["current-group", "candidate-group"], "candidate-id", 200),
        (["/cost/predict-cache"], ["current-group"], "current-id", 200),
        (["/cost/predict-cache"], ["current-group"], "missing-id", 404),
    ],
)
async def test_cache_prediction_authorizes_route_and_personal_models_before_provider_counts(
    monkeypatch, allowed_routes, user_models, candidate, status_code
):
    import httpx

    app, counts = _cache_prediction_auth_app(monkeypatch, allowed_routes, user_models)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/cost/predict-cache", json=_cache_prediction_payload(candidate))

    assert response.status_code == status_code, response.text
    if status_code == 200:
        assert counts.await_count == (2 if candidate == "current-id" else 4)
    else:
        assert counts.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["current_deployment_id", "candidate_deployment_id"])
@pytest.mark.parametrize(
    "team_id,key_models,user_models,team_models",
    [
        (None, ["*"], ["*"], None),
        (None, ["current-group", "candidate-group"], ["*"], None),
        (None, ["*"], ["current-group", "candidate-group"], None),
        ("prediction-team", ["*"], ["*"], ["current-group", "candidate-group"]),
    ],
)
async def test_cache_prediction_hides_foreign_and_missing_ids_before_model_authorization(
    monkeypatch, arm, team_id, key_models, user_models, team_models
):
    import httpx

    app, counts = _cache_prediction_auth_app(
        monkeypatch,
        ["/cost/predict-cache"],
        user_models,
        team_id=team_id,
        key_models=key_models,
        team_models=team_models,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        missing = await client.post("/cost/predict-cache", json={**_cache_prediction_payload(), arm: "missing-id"})
        foreign = await client.post("/cost/predict-cache", json={**_cache_prediction_payload(), arm: "foreign-id"})

    assert missing.status_code == foreign.status_code == 404, foreign.text
    assert missing.json() == foreign.json() == {"detail": "Deployment not found"}
    assert counts.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["current_deployment_id", "candidate_deployment_id"])
@pytest.mark.parametrize(
    "key_models,team_models,status_code",
    [
        (["*"], ["*"], 200),
        (["current-group", "candidate-group"], ["*"], 403),
        (["*"], ["current-group", "candidate-group"], 403),
    ],
)
async def test_cache_prediction_checks_each_visible_team_deployment_model(
    monkeypatch, arm, key_models, team_models, status_code
):
    import httpx

    app, counts = _cache_prediction_auth_app(
        monkeypatch,
        ["/cost/predict-cache"],
        ["*"],
        team_id="prediction-team",
        key_models=key_models,
        team_models=team_models,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/cost/predict-cache", json={**_cache_prediction_payload(), arm: "own-id"})

    assert response.status_code == status_code, response.text
    assert counts.await_count == (4 if status_code == 200 else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", ["current_deployment_id", "candidate_deployment_id"])
async def test_cache_prediction_checks_each_visible_personal_deployment_model(monkeypatch, arm):
    import httpx

    app, counts = _cache_prediction_auth_app(monkeypatch, ["/cost/predict-cache"], ["current-group"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/cost/predict-cache", json={**_cache_prediction_payload(candidate="current-id"), arm: "candidate-id"}
        )

    assert response.status_code == 403, response.text
    assert response.json()["error"]["type"] == "user_model_access_denied"
    assert counts.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_tag,key_tags,limit,status_code,provider_calls",
    [
        ("limited", [], 1, 429, 1),
        (None, ["limited"], 1, 429, 1),
        ("limited", ["limited"], 4, 200, 4),
        ("unlimited", [], 1, 200, 4),
    ],
)
async def test_cache_prediction_preserves_authenticated_header_and_key_tag_rpm(
    monkeypatch, header_tag, key_tags, limit, status_code, provider_calls
):
    import httpx

    app, counts = _cache_prediction_auth_app(
        monkeypatch,
        ["/cost/predict-cache"],
        ["current-group", "candidate-group"],
        metadata={"tag_rpm_limit": {"limited": limit}, "tags": key_tags},
    )
    headers = {"x-litellm-tags": header_tag} if header_tag else {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/cost/predict-cache", json=_cache_prediction_payload(), headers=headers)
        assert response.status_code == status_code, response.text
        assert counts.await_count == provider_calls
        if limit == 4:
            exhausted = await client.post("/cost/predict-cache", json=_cache_prediction_payload(), headers=headers)
            assert exhausted.status_code == 429, exhausted.text
            assert counts.await_count == 4
    assert all("metadata" not in call.args[2] for call in counts.await_args_list)


def test_get_model_from_request_supports_google_model_names_with_slashes():
    assert (
        get_model_from_request(
            request_data={},
            route="/v1beta/models/bedrock/claude-sonnet-3.7:generateContent",
        )
        == "bedrock/claude-sonnet-3.7"
    )
    assert (
        get_model_from_request(
            request_data={},
            route="/models/hosted_vllm/gpt-oss-20b:generateContent",
        )
        == "hosted_vllm/gpt-oss-20b"
    )
    assert (
        get_model_from_request(request_data={}, route="/gemini/v1beta/models/gemini-text:v1:generateContent")
        == "gemini-text:v1"
    )


_URL_SELECTED_MODEL_ROUTES: Final = (
    ("/v1beta/models/premium-model:generateContent", "premium-model"),
    ("/models/premium-model:generateContent", "premium-model"),
    ("/v1beta/models/premium-model:streamGenerateContent", "premium-model"),
    ("/v1/models/premium-model:generateContent", "premium-model"),
    ("/v1/models/provider/premium-model:streamGenerateContent", "provider/premium-model"),
    ("/v1/models/premium-model:7b:countTokens", "premium-model:7b"),
    ("/models/provider/premium-model:7b:streamGenerateContent", "provider/premium-model:7b"),
    ("/v1beta/models/premium-model:countTokens", "premium-model"),
    ("/v1beta/models/premium-model:7b:countTokens", "premium-model:7b"),
    ("/openai/deployments/premium-model/images/generations", "premium-model"),
    ("/openai/deployments/provider/premium-model/images/edits", "provider/premium-model"),
)


@pytest.fixture
def no_inference_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_model", None)


@pytest.mark.usefixtures("no_inference_model_override")
@pytest.mark.parametrize("route, url_model", _URL_SELECTED_MODEL_ROUTES)
@pytest.mark.parametrize(
    "request_data",
    [
        {"model": "cheap-model"},
        {"target_model_names": ["cheap-model"]},
        {"model": "cheap-model", "target_model_names": "cheap-model"},
    ],
)
def test_get_model_from_request_checks_the_url_model_on_routes_served_from_the_url(
    route: str, url_model: str, request_data: dict[str, object]
) -> None:
    assert get_model_from_request(request_data=request_data, route=route) == url_model


@pytest.mark.parametrize("route", ["/v1/models/llama3:8b", "/openai/v1/models/ft:gpt-4o-mini:my-org::abc123"])
def test_get_model_from_request_reads_no_model_from_an_openai_model_info_route_with_a_colon_id(route: str) -> None:
    assert get_model_from_request(request_data={}, route=route) is None


@pytest.mark.usefixtures("no_inference_model_override")
@pytest.mark.parametrize("route", ["/v1/models/:generateContent", "/v1beta/models/:generateContent"])
def test_get_model_from_request_checks_the_body_model_when_the_url_model_is_empty(route: str) -> None:
    assert get_model_from_request(request_data={"model": "premium-model"}, route=route) == "premium-model"


@pytest.mark.parametrize("action", ["generateContent", "streamGenerateContent"])
def test_v1_gemini_request_route_is_tracked_and_guarded_like_v1beta(action: str) -> None:
    v1_route: Final = normalize_request_route(f"/v1/models/gemini-text:{action}")
    v1beta_route: Final = normalize_request_route(f"/v1beta/models/gemini-text:{action}")

    assert RouteChecks.is_llm_api_route(v1_route) is True
    assert get_call_types_for_route(v1_route) is not None
    assert get_call_types_for_route(v1_route) == get_call_types_for_route(v1beta_route)


def test_v1_count_tokens_request_route_is_an_llm_api_route() -> None:
    assert RouteChecks.is_llm_api_route(normalize_request_route("/v1/models/gemini-text:countTokens")) is True


@pytest.mark.parametrize("route", ["/v1/models/gpt-4o", "/v1/models/llama3:8b"])
def test_openai_model_info_request_route_still_collapses_the_model_id(route: str) -> None:
    assert normalize_request_route(route) == "/v1/models/{model}"


@pytest.mark.parametrize(
    "route, url_model",
    [
        ("/v1beta/models/premium-model:countTokens", "premium-model"),
        ("/models/premium-model:7b:countTokens", "premium-model:7b"),
        ("/v1/models/premium-model:7b:countTokens", "premium-model:7b"),
    ],
)
def test_get_model_from_request_checks_count_tokens_on_the_url_model_over_proxy_wide_models(
    monkeypatch: pytest.MonkeyPatch, route: str, url_model: str
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"completion_model": "forced-model"})
    monkeypatch.setattr(proxy_server, "user_model", "cli-model")

    assert get_model_from_request(request_data={"model": "body-model"}, route=route) == url_model


@pytest.mark.usefixtures("no_inference_model_override")
@pytest.mark.parametrize(
    "route, path_params",
    [
        ("/v1beta/models/premium-model:generateContent", {"model_name": "cheap-model"}),
        ("/models/premium-model:streamGenerateContent", {"model_name": "cheap-model"}),
        ("/openai/deployments/premium-model/images/generations", {"model": "cheap-model"}),
        ("/openai/deployments/premium-model/images/edits", {"model": "cheap-model"}),
    ],
)
def test_get_model_from_request_follows_the_handlers_path_param_over_route_and_body(
    route: str, path_params: dict[str, str]
) -> None:
    request: Final = Request(scope={"type": "http", "path": route, "path_params": path_params, "headers": []})
    body: Final = {"model": "body-model"}

    assert get_model_from_request(request_data=body, route=route, request=request) == "cheap-model"
    assert get_model_from_request(request_data=body, route=route, path_params=path_params) == "cheap-model"
    assert get_model_from_request(request_data=body, route=route, path_params={"other": "x"}) == "premium-model"


@pytest.mark.parametrize(
    "route, settings, cli_model, expected",
    [
        ("/v1beta/models/url-model:generateContent", {"completion_model": "configured"}, None, "configured"),
        ("/models/url-model:streamGenerateContent", {}, "cli", "cli"),
        ("/v1beta/models/:generateContent", {"completion_model": "configured"}, None, "configured"),
        ("/models/:streamGenerateContent", {}, "cli", "cli"),
        ("/v1beta/models/:generateContent", {}, None, "body-model"),
        ("/v1beta/models/:countTokens", {"completion_model": "configured"}, "cli", "body-model"),
        ("/v1beta/models/url-model:generateContent", {"image_generation_model": "configured"}, None, "url-model"),
        ("/openai/deployments/url-model/images/generations", {}, "cli", "cli"),
        ("/openai/deployments/url-model/images/generations", {"completion_model": "configured"}, None, "url-model"),
        (
            "/openai/deployments/url-model/images/generations",
            {"image_generation_model": "configured"},
            None,
            "url-model",
        ),
        ("/openai/deployments/url-model/images/edits", {"completion_model": "configured"}, "cli", "configured"),
        ("/openai/deployments/url-model/images/edits", {}, "cli", "cli"),
        ("/openai/deployments/url-model/images/edits", {"image_generation_model": "configured"}, None, "url-model"),
    ],
)
def test_get_model_from_request_applies_the_handlers_server_model_precedence(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    settings: dict[str, str],
    cli_model: str | None,
    expected: str,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", settings)
    monkeypatch.setattr(proxy_server, "user_model", cli_model)

    assert get_model_from_request(request_data={"model": "body-model"}, route=route) == expected


@pytest.mark.usefixtures("no_inference_model_override")
@pytest.mark.parametrize("route", ["/v1/images/generations", "/images/edits", "/v1/chat/completions"])
def test_get_model_from_request_keeps_the_body_model_where_the_url_names_none(route: str) -> None:
    assert get_model_from_request(request_data={"model": "cheap-model"}, route=route) == "cheap-model"


@pytest.mark.usefixtures("no_inference_model_override")
@pytest.mark.parametrize("route", ["/v1beta/models/:generateContent", "/models/:countTokens"])
def test_get_model_from_request_finds_no_model_when_neither_url_nor_body_names_one(route: str) -> None:
    assert get_model_from_request(request_data={}, route=route) is None


@pytest.mark.parametrize("route, url_model", _URL_SELECTED_MODEL_ROUTES)
def test_get_model_from_request_skips_url_model_on_configured_pass_through(route: str, url_model: str) -> None:
    request: Final = _request_dispatched_to(_pass_through_endpoint())
    assert get_model_from_request(request_data={"model": url_model}, route=route, request=request) is None


def test_get_model_from_request_vertex_passthrough_still_works():
    route = "/vertex_ai/v1/projects/p/locations/l/publishers/google/models/gemini-1.5-pro:generateContent"
    assert get_model_from_request(request_data={}, route=route) == "gemini-1.5-pro"


def test_get_model_from_request_openai_deployment_route_still_works():
    assert (
        get_model_from_request(
            request_data={},
            route="/openai/deployments/my-azure-deployment/chat/completions",
        )
        == "my-azure-deployment"
    )


def test_get_model_from_request_bedrock_converse_passthrough():
    assert (
        get_model_from_request(
            request_data={},
            route="/bedrock/model/us.anthropic.claude-sonnet-4-6/converse",
        )
        == "us.anthropic.claude-sonnet-4-6"
    )


def test_get_model_from_request_bedrock_invoke_passthrough():
    assert (
        get_model_from_request(
            request_data={},
            route="/bedrock/model/us.anthropic.claude-sonnet-4-6/invoke",
        )
        == "us.anthropic.claude-sonnet-4-6"
    )


def test_get_model_from_request_bedrock_v2_converse_stream_passthrough():
    assert (
        get_model_from_request(
            request_data={},
            route="/bedrock/v2/model/us.anthropic.claude-sonnet-4-6/converse-stream",
        )
        == "us.anthropic.claude-sonnet-4-6"
    )


def test_get_model_from_request_bedrock_model_id_with_slashes():
    assert (
        get_model_from_request(
            request_data={},
            route="/bedrock/model/aws/anthropic/model-name/invoke",
        )
        == "aws/anthropic/model-name"
    )


def test_get_model_from_request_bedrock_unparseable_endpoint_returns_none():
    assert (
        get_model_from_request(
            request_data={},
            route="/bedrock/agents/some-agent-route",
        )
        is None
    )


def test_get_model_from_request_bedrock_url_model_overrides_body_model():
    assert (
        get_model_from_request(
            request_data={"model": "us.anthropic.claude-sonnet-4-6"},
            route="/bedrock/model/us.anthropic.claude-opus-4-6-v1/converse",
        )
        == "us.anthropic.claude-opus-4-6-v1"
    )


def test_get_model_from_request_bedrock_invoke_url_model_overrides_body_model():
    assert (
        get_model_from_request(
            request_data={"model": "us.anthropic.claude-sonnet-4-6"},
            route="/bedrock/model/us.anthropic.claude-opus-4-6-v1/invoke",
        )
        == "us.anthropic.claude-opus-4-6-v1"
    )


def test_get_model_from_request_bedrock_count_tokens_uses_body_model():
    assert (
        get_model_from_request(
            request_data={"model": "us.anthropic.claude-sonnet-4-6"},
            route="/bedrock/v1/messages/count_tokens",
        )
        == "us.anthropic.claude-sonnet-4-6"
    )


def test_get_model_from_request_bedrock_uppercase_count_tokens_segment_is_not_count_tokens():
    assert (
        get_model_from_request(
            request_data={"model": "us.anthropic.claude-haiku-4-5-20251001-v1:0"},
            route="/bedrock/model/us.anthropic.claude-sonnet-4-6/invoke/COUNT_TOKENS",
        )
        == "us.anthropic.claude-sonnet-4-6"
    )


def test_get_model_from_request_bedrock_unparseable_endpoint_keeps_body_model():
    assert (
        get_model_from_request(
            request_data={"model": "us.anthropic.claude-sonnet-4-6"},
            route="/bedrock/agents/some-agent-route",
        )
        == "us.anthropic.claude-sonnet-4-6"
    )


def _azure_relay_router():
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": "gpt",
                "litellm_params": {
                    "model": "azure_ai/gpt-5.4-mini",
                    "api_base": "https://a.services.ai.azure.com",
                    "api_key": "k",
                },
            },
            {
                "model_name": "other-group",
                "litellm_params": {"model": "azure/gpt-5.4", "api_base": "https://b.openai.azure.com", "api_key": "k"},
            },
        ]
    )


@pytest.mark.parametrize(
    "route, request_data, expected",
    [
        ("/azure_ai/other-group/openai/deployments/other-group/chat/completions", {"model": "gpt"}, "other-group"),
        ("/azure_ai/other-group/models/chat/completions", {}, "other-group"),
        ("/azure/openai/deployments/gpt/chat/completions", {"model": "other-group"}, "gpt"),
        ("/azure/openai/deployments/gpt/chat/completions", {}, "gpt"),
        ("/azure/openai/deployments/my-azure-deployment/chat/completions", {"model": "gpt"}, "gpt"),
        ("/azure_ai/gpt", {"model": "other-group"}, "other-group"),
    ],
)
def test_get_model_from_request_azure_relay_routes_use_the_model_group_in_the_path(route, request_data, expected):
    assert get_model_from_request(request_data=request_data, route=route, llm_router=_azure_relay_router()) == expected


def _azure_route_router_with_an_openai_group_named_like_a_path_segment():
    from litellm.router import Router

    return Router(
        model_list=[
            {"model_name": "openai", "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"}},
            {
                "model_name": "private-azure",
                "litellm_params": {"model": "azure/gpt-5.4", "api_base": "https://b.openai.azure.com", "api_key": "k"},
            },
        ]
    )


@pytest.mark.parametrize(
    "route, request_data, expected",
    [
        ("/azure/openai/deployments/private-azure/chat/completions", {}, "private-azure"),
        ("/azure/openai/deployments/private-azure/chat/completions", {"model": "openai"}, "private-azure"),
        ("/azure/openai/v1/responses", {"model": "private-azure"}, "private-azure"),
        ("/azure/openai/v1/responses", {"model": "openai"}, "openai"),
        ("/azure/openai/deployments/openai/chat/completions", {}, "openai"),
        ("/azure/openai/deployments/openai/chat/completions", {"model": "private-azure"}, "openai"),
    ],
)
def test_get_model_from_request_azure_routes_authorize_the_group_the_request_is_relayed_to(
    route, request_data, expected
):
    router = _azure_route_router_with_an_openai_group_named_like_a_path_segment()
    assert get_model_from_request(request_data=request_data, route=route, llm_router=router) == expected


def _nvidia_nim_relay_router():
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": "nim-page-elements",
                "litellm_params": {
                    "model": "nvidia_nim/nvidia/nemoretriever-page-elements-v2",
                    "api_base": "http://nim-a.internal:8000",
                    "api_key": "k",
                },
            },
            {
                "model_name": "nvidia/nemoretriever-table-structure-v1",
                "litellm_params": {
                    "model": "nvidia_nim/nvidia/nemoretriever-table-structure-v1",
                    "api_base": "http://nim-b.internal:8000",
                    "api_key": "k",
                },
            },
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"},
            },
            {
                "model_name": "detect",
                "litellm_params": {
                    "model": "nvidia_nim/nvidia/nemoretriever-page-elements-v2",
                    "api_base": "http://nim-a.internal:8000",
                    "api_key": "k",
                },
            },
            {
                "model_name": "detect",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"},
            },
        ]
    )


NIM_INFER_BODY = {"input": [{"type": "image_url", "url": "data:image/png;base64,AAAA"}]}


@pytest.mark.parametrize(
    "route, request_data, expected",
    [
        ("/nvidia_nim/nim-page-elements/v1/infer", NIM_INFER_BODY, "nim-page-elements"),
        (
            "/nvidia_nim/nim-page-elements/v1/infer",
            {"model": "nvidia/nemoretriever-table-structure-v1"},
            "nim-page-elements",
        ),
        (
            "/nvidia_nim/nvidia/nemoretriever-table-structure-v1/v1/infer",
            NIM_INFER_BODY,
            "nvidia/nemoretriever-table-structure-v1",
        ),
        ("/nvidia_nim/v1/infer", NIM_INFER_BODY, None),
        ("/nvidia_nim/unknown-group/v1/infer", NIM_INFER_BODY, None),
        ("/nvidia_nim/nim-page-elements-v2/v1/infer", NIM_INFER_BODY, None),
        ("/nvidia_nim/gpt-4o/v1/infer", NIM_INFER_BODY, None),
        ("/nvidia_nim/detect/v1/infer", NIM_INFER_BODY, None),
    ],
)
def test_get_model_from_request_nvidia_nim_relay_routes_use_the_model_group_in_the_path(route, request_data, expected):
    assert (
        get_model_from_request(request_data=request_data, route=route, llm_router=_nvidia_nim_relay_router())
        == expected
    )


def test_get_model_from_request_nvidia_nim_relay_without_a_router_has_no_model():
    assert get_model_from_request(request_data=NIM_INFER_BODY, route="/nvidia_nim/nim-page-elements/v1/infer") is None


def _watsonx_pass_through_router():
    from litellm.router import Router

    def flagged(
        model_name: str,
        api_base: str,
        model: str = "watsonx/ibm/granite-4-h-small",
        team_id: str | None = None,
        **params: str,
    ) -> dict[str, object]:
        return {
            "model_name": model_name,
            "litellm_params": {
                "model": model,
                "api_key": "k",
                "api_base": api_base,
                "use_in_pass_through": True,
                **params,
            },
            "model_info": {"team_id": team_id} if team_id is not None else {},
        }

    return Router(
        model_list=[
            flagged("wx-project-a", "https://eu-de.ml.cloud.ibm.com", project_id="project-a"),
            flagged("wx-project-b", "https://us-south.ml.cloud.ibm.com", project_id="project-b"),
            flagged("wx-team", "https://jp-tok.ml.cloud.ibm.com", project_id="project-t", team_id="team-t"),
            flagged("wx-meta-any", "https://au-syd.ml.cloud.ibm.com", "watsonx/meta-llama/*", project_id="project-m"),
        ]
    )


@pytest.mark.parametrize(
    ("request_data", "query", "team_id", "expected"),
    [
        pytest.param({"model_id": "ibm/granite-4-h-small", "project_id": "project-b"}, {}, None, "wx-project-b", id="b"),
        pytest.param({"model_id": "ibm/granite-4-h-small", "project_id": "project-a"}, {}, None, "wx-project-a", id="a"),
        pytest.param({"model_id": "ibm/other-model", "project_id": "project-b"}, {}, None, None, id="model-mismatch"),
        pytest.param({"model": "gpt-4o", "project_id": "project-b"}, {}, None, None, id="unmatched-model-field"),
        pytest.param({"project_id": "project-t"}, {}, "team-t", None, id="own-team"),
        pytest.param({"project_id": "project-t"}, {}, "team-other", None, id="other-team"),
        pytest.param({}, {"project_id": "project-b"}, None, "wx-project-b", id="query-project"),
        pytest.param({"project_id": "project-a"}, {"project_id": "project-b"}, None, None, id="query-and-body-disagree"),
        pytest.param({"project_id": "project-b"}, {"project_id": "project-b"}, None, "wx-project-b", id="query-and-body-agree"),
        pytest.param(
            {"project_id": "project-a", "parameters": {"base_model": {"model_id": "meta-llama/llama-3-3-70b-instruct"}}},
            {},
            None,
            None,
            id="nested-model-no-deployment-serves",
        ),
        pytest.param(
            {"project_id": "project-m", "tuned": [{"base_model_id": "meta-llama/llama-3-3-70b-instruct"}]},
            {},
            None,
            "wx-meta-any",
            id="nested-model-in-a-list",
        ),
        pytest.param(
            {"model_id": "meta-llama/llama-3-3-70b-instruct", "project_id": "project-m"},
            {},
            None,
            "wx-meta-any",
            id="wildcard",
        ),
        pytest.param({"project_id": 7}, {}, None, None, id="malformed-project"),
        pytest.param({"project_id": None}, {}, None, "wx-project-a", id="null-project"),
    ],
)
def test_get_model_from_request_watsonx_routes_resolve_the_deployment_the_handler_uses(
    request_data, query, team_id, expected
):
    assert (
        get_model_from_request(
            request_data={"input": "hi", **request_data},
            route="/watsonx/ml/v1/text/generation",
            request_query_params=query,
            llm_router=_watsonx_pass_through_router(),
            team_id=team_id,
        )
        == expected
    )


def _flagged_watsonx(
    model_name: str, model: str, model_info: dict[str, str] | None = None, **params: str
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": model, "api_key": "k", "use_in_pass_through": True, **params},
        "model_info": model_info or {},
    }


@pytest.mark.parametrize(
    ("model_list", "request_data", "team_id", "expected"),
    [
        pytest.param([], {"model_id": "ibm/granite-4-h-small"}, None, "watsonx/ibm/granite-4-h-small", id="no-flagged"),
        pytest.param(
            [_flagged_watsonx("wx-team", "watsonx/ibm/granite-4-h-small", {"team_id": "team-t"})],
            {"model_id": "ibm/granite-4-h-small", "project_id": "project-a"},
            "team-t",
            "watsonx/ibm/granite-4-h-small",
            id="only-the-callers-own-team-deployment",
        ),
        pytest.param([], {"project_id": "project-a"}, None, None, id="catalog-call-names-no-model"),
        pytest.param(
            [],
            {"project_id": "project-a", "parameters": {"base_model": {"model_id": "meta-llama/llama-3-3-70b-instruct"}}},
            None,
            "watsonx/meta-llama/llama-3-3-70b-instruct",
            id="nested-model",
        ),
        pytest.param([], {"model_id": "", "model": "ibm/granite-4-h-small"}, None, None, id="blank-model-id"),
        pytest.param([], {"model_id": 7}, None, None, id="non-string-model-id"),
    ],
)
def test_get_model_from_request_watsonx_env_fallback_names_the_requested_model(
    model_list, request_data, team_id, expected
):
    from litellm.router import Router

    assert (
        get_model_from_request(
            request_data=request_data,
            route="/watsonx/ml/v1/text/generation",
            llm_router=Router(model_list=model_list),
            team_id=team_id,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("request_data", "route", "expected"),
    [
        pytest.param({"model": "whisper-large-v3-turbo"}, "/watsonx/ml/v1/audio/transcriptions", "wx-whisper", id="form"),
        pytest.param({"input": "hi"}, "/watsonx/ml/v1/deployments/dep-b/text/generation", "wx-dep-b", id="path"),
        pytest.param({"input": "hi"}, "/watsonx/ml/v4/deployments/dep-b/predictions", "wx-dep-b", id="v4-path"),
        pytest.param({}, "/watsonx/ml/v4/deployments/dep-b", "wx-dep-b", id="bare-deployment-path"),
        pytest.param({}, "/watsonx/ml/v1/deployments/dep%2Db/text/generation", "wx-dep-b", id="encoded-path"),
        pytest.param(
            {"model_id": "ibm/granite-4-h-small", "model": "whisper-large-v3-turbo"},
            "/watsonx/ml/v1/text/generation",
            None,
            id="model-id-and-model-disagree",
        ),
        pytest.param(
            {"model_id": "ibm/granite-4-h-small"},
            "/watsonx/ml/v1/deployments/dep-b/text/generation",
            "wx-dep-b",
            id="path-over-model-id",
        ),
    ],
)
def test_get_model_from_request_watsonx_reads_the_model_field_and_the_deployment_path(request_data, route, expected):
    from litellm.router import Router

    llm_router = Router(
        model_list=[
            _flagged_watsonx("wx-granite", "watsonx/ibm/granite-4-h-small"),
            _flagged_watsonx("wx-whisper", "watsonx/whisper-large-v3-turbo"),
            _flagged_watsonx("wx-dep-b", "watsonx/deployment/dep-b"),
        ]
    )

    assert get_model_from_request(request_data=request_data, route=route, llm_router=llm_router) == expected


@pytest.mark.parametrize(
    ("model_name", "model", "expected"),
    [
        pytest.param("watsonx/*", "watsonx/*", "watsonx/meta-llama/llama-3-3-70b-instruct", id="provider-wildcard"),
        pytest.param("wx-meta/*", "watsonx/meta-llama/*", "wx-meta/llama-3-3-70b-instruct", id="aliased-wildcard"),
        pytest.param("wx-meta-any", "watsonx/meta-llama/*", "wx-meta-any", id="fixed-name"),
    ],
)
def test_get_model_from_request_watsonx_wildcard_pick_names_the_model_a_chat_call_would_use(model_name, model, expected):
    from litellm.router import Router

    assert (
        get_model_from_request(
            request_data={"model_id": "meta-llama/llama-3-3-70b-instruct", "messages": []},
            route="/watsonx/ml/v1/text/chat",
            llm_router=Router(model_list=[_flagged_watsonx(model_name, model)]),
        )
        == expected
    )


def test_get_model_from_request_watsonx_scopes_a_deployment_by_the_project_in_its_saved_credential(monkeypatch):
    from litellm.router import Router
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [CredentialItem(credential_name="wx-b", credential_values={"project_id": "project-b"}, credential_info={})],
    )
    llm_router = Router(
        model_list=[
            _flagged_watsonx("wx-any-project", "watsonx/ibm/granite-4-h-small"),
            _flagged_watsonx("wx-project-b", "watsonx/ibm/granite-4-h-small", litellm_credential_name="wx-b"),
        ]
    )

    assert (
        get_model_from_request(
            request_data={"model_id": "ibm/granite-4-h-small", "project_id": "project-b"},
            route="/watsonx/ml/v1/text/generation",
            llm_router=llm_router,
        )
        == "wx-project-b"
    )


@pytest.mark.parametrize(
    ("route", "selector", "authorized_as"),
    [
        pytest.param("/v1beta/interactions/abc", "beta-id", "beta", id="deployment-id-authorizes-its-group"),
        pytest.param("/v1beta/interactions/abc/cancel", "beta", "beta", id="group-name-wins-over-a-same-named-id"),
        pytest.param("/interactions/abc", "no-such-id", "no-such-id", id="unknown-id-stays-as-sent"),
        pytest.param("/v1/files", "beta-id", "beta-id", id="other-routes-keep-the-raw-selector"),
    ],
)
def test_get_model_from_request_authorizes_an_interaction_deployment_id_selector_as_its_group(
    route: str, selector: str, authorized_as: str
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "alpha", "litellm_params": {"model": "openai/gpt-6-astra"}, "model_info": {"id": "beta"}},
            {"model_name": "beta", "litellm_params": {"model": "openai/gpt-6-astra"}, "model_info": {"id": "beta-id"}},
        ]
    )

    for body, params, headers in (
        ({}, {"model": selector}, None),
        ({}, None, {"x-litellm-model": selector}),
        ({"model": selector}, {"model": selector}, None),
    ):
        assert (
            get_model_from_request(
                request_data=body, route=route, request_query_params=params, request_headers=headers, llm_router=router
            )
            == authorized_as
        )


def test_get_model_from_request_includes_file_endpoint_header_model():
    assert (
        get_model_from_request(
            request_data={},
            route="/v1/files",
            request_headers={"X-LiteLLM-Model": "restricted-model"},
        )
        == "restricted-model"
    )


def test_get_model_from_request_ignores_routing_header_on_standard_llm_routes():
    assert (
        get_model_from_request(
            request_data={"model": "allowed-model"},
            route="/v1/chat/completions",
            request_headers={"x-litellm-model": "restricted-model"},
        )
        == "allowed-model"
    )


def test_get_model_from_request_authorizes_all_file_routing_model_sources():
    models = get_model_from_request(
        request_data={"model": "body-model"},
        route="/v1/files",
        request_headers={"x-litellm-model": "header-model"},
        request_query_params={"target_model_names": "query-model-a,query-model-b"},
    )
    assert isinstance(models, list)
    assert set(models) == {
        "body-model",
        "query-model-a",
        "query-model-b",
        "header-model",
    }


def test_get_model_from_request_extracts_simple_encoded_file_id_model():
    from litellm.proxy.openai_files_endpoints.common_utils import (
        encode_file_id_with_model,
    )

    file_id = encode_file_id_with_model(
        file_id="file-provider-id",
        model="restricted-model",
    )

    assert (
        get_model_from_request(
            request_data={"file_id": file_id},
            route="/v1/files/{file_id}",
        )
        == "restricted-model"
    )


def test_get_model_from_request_extracts_unified_file_id_models():
    raw_unified_file_id = (
        "litellm_proxy:application/octet-stream;unified_id,test-id;"
        "target_model_names,model-a,model-b;llm_output_file_id,file-provider-id"
    )
    encoded_unified_file_id = base64.urlsafe_b64encode(raw_unified_file_id.encode()).decode().rstrip("=")

    assert get_model_from_request(
        request_data={"file_id": encoded_unified_file_id},
        route="/v1/files/{file_id}",
    ) == ["model-a", "model-b"]


def test_get_model_from_request_extracts_eval_completion_model():
    assert (
        get_model_from_request(
            request_data={"completion": {"model": "judge-model"}},
            route="/v1/evals/{eval_id}/runs",
        )
        == "judge-model"
    )


def test_get_model_from_request_includes_fine_tuning_target_model_query():
    assert (
        get_model_from_request(
            request_data={},
            route="/v1/fine_tuning/jobs",
            request_query_params={"target_model_names": "fine-tune-model"},
        )
        == "fine-tune-model"
    )


def test_get_model_from_request_extracts_video_id_model():
    from litellm.types.videos.utils import encode_video_id_with_provider

    video_id = encode_video_id_with_provider(
        video_id="video-provider-id",
        provider="openai",
        model_id="video-model",
    )

    assert (
        get_model_from_request(
            request_data={"video_id": video_id},
            route="/v1/videos/{video_id}",
        )
        == "video-model"
    )


def test_get_model_from_request_resolves_video_id_model_with_router():
    from litellm.types.videos.utils import encode_video_id_with_provider

    provider_video_id = (
        "projects/test-project/locations/us-central1/publishers/google/models/"
        "veo-3.1-generate-001/operations/operation-id"
    )
    video_id = encode_video_id_with_provider(
        video_id=provider_video_id,
        provider="vertex_ai",
        model_id="veo-3.1-generate-001",
    )
    llm_router = Router(
        model_list=[
            {
                "model_name": "gcp/google/veo-3.1-generate-001",
                "litellm_params": {"model": "vertex_ai/veo-3.1-generate-001"},
            }
        ]
    )

    assert (
        get_model_from_request(
            request_data={"video_id": video_id},
            route="/v1/videos/{video_id}",
            llm_router=llm_router,
        )
        == "gcp/google/veo-3.1-generate-001"
    )


def test_get_model_from_request_checks_the_group_of_the_deployment_that_created_the_video() -> None:
    from litellm.types.videos.utils import encode_video_id_with_provider

    llm_router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "azure/sora-2", "api_base": f"https://{name}.example.com", "api_key": name},
                "model_info": {"id": f"dep-{name}"},
            }
            for name in ("sora-team", "sora-shared")
        ]
    )
    video_id: Final = encode_video_id_with_provider(
        video_id="video_raw", provider="azure", model_id="sora-2", deployment_id="dep-sora-shared"
    )

    assert (
        get_model_from_request(
            request_data={"video_id": video_id},
            route="/v1/videos/{video_id}",
            llm_router=llm_router,
        )
        == "sora-shared"
    )


def test_get_model_from_request_checks_a_video_created_through_a_provider_wildcard_by_its_own_name() -> None:
    from litellm.types.videos.utils import encode_video_id_with_provider

    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "wildcard-key"},
                "model_info": {"id": "dep-wildcard"},
            }
        ]
    )
    video_id: Final = encode_video_id_with_provider(
        video_id="video_raw", provider="openai", model_id="sora-2", deployment_id="dep-wildcard"
    )
    routed_ids: Final = [
        deployment["model_info"]["id"] for deployment in llm_router.pattern_router.get_deployments_by_pattern("sora-2")
    ]

    assert routed_ids == ["dep-wildcard"]
    assert (
        get_model_from_request(
            request_data={"video_id": video_id},
            route="/v1/videos/{video_id}",
            llm_router=llm_router,
        )
        == "sora-2"
    )


def test_get_model_from_request_checks_a_wildcard_video_whose_bare_name_does_not_route_by_its_prefixed_name() -> None:
    from litellm.types.videos.utils import encode_video_id_with_provider

    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "gemini/*",
                "litellm_params": {"model": "gemini/*", "api_key": "wildcard-key"},
                "model_info": {"id": "dep-wildcard"},
            }
        ]
    )
    video_id: Final = encode_video_id_with_provider(
        video_id="operations/op_1", provider="gemini", model_id="unlisted-video-model", deployment_id="dep-wildcard"
    )

    assert (
        get_model_from_request(
            request_data={"video_id": video_id},
            route="/v1/videos/{video_id}",
            llm_router=llm_router,
        )
        == "gemini/unlisted-video-model"
    )


def _sora_fallback_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "azure/sora-2", "api_base": f"https://{name}.example.com", "api_key": name},
                "model_info": {"id": f"dep-{name}"},
            }
            for name in ("sora-pair", "sora-backup", "sora-last", "sora-other")
        ],
        fallbacks=[{"sora-pair": ["sora-backup"]}, {"sora-backup": ["sora-last"]}],
    )


@pytest.mark.parametrize(
    ("general_settings", "requested_model", "creating_group", "expected"),
    [
        ({"enforce_fallback_model_access": False}, "sora-pair", "sora-backup", "sora-pair"),
        ({"enforce_fallback_model_access": False}, "sora-pair", "sora-last", "sora-pair"),
        ({}, "sora-pair", "sora-backup", "sora-backup"),
        ({"enforce_fallback_model_access": False}, "sora-other", "sora-backup", "sora-backup"),
        ({"enforce_fallback_model_access": False}, None, "sora-backup", "sora-backup"),
    ],
    ids=[
        "opt-out-fallback",
        "opt-out-chained-fallback",
        "enforced",
        "opt-out-no-fallback-relation",
        "opt-out-no-requested-model",
    ],
)
def test_get_model_from_request_checks_a_fallback_served_video_by_the_requested_group_only_under_the_opt_out(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    requested_model: str | None,
    creating_group: str,
    expected: str,
) -> None:
    from litellm.types.videos.utils import encode_video_id_with_provider

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)
    video_id: Final = encode_video_id_with_provider(
        video_id="video_raw",
        provider="azure",
        model_id="sora-2",
        deployment_id=f"dep-{creating_group}",
        requested_model=requested_model,
    )

    assert (
        get_model_from_request(
            request_data={"video_id": video_id},
            route="/v1/videos/{video_id}",
            llm_router=_sora_fallback_router(),
        )
        == expected
    )


_BATCH_DEPLOYMENT_ID = "8d0eaa7e6c6f54a425dfd0062cb6b0dc"


def _managed_batch_router():
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": "bedrock-batch-model",
                "litellm_params": {
                    "model": "bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0",
                },
                "model_info": {"id": _BATCH_DEPLOYMENT_ID},
            },
            {
                "model_name": "some-other-model",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"},
                "model_info": {"id": "a-different-deployment-id"},
            },
        ]
    )


def _encode_managed_id(decoded: str) -> str:
    return base64.urlsafe_b64encode(decoded.encode()).decode().rstrip("=")


_MANAGED_BATCH_ID = _encode_managed_id(f"litellm_proxy;model_id:{_BATCH_DEPLOYMENT_ID};llm_batch_id:provider-batch-123")
_MANAGED_BATCH_OUTPUT_FILE_ID = _encode_managed_id(
    f"litellm_proxy;model_id:{_BATCH_DEPLOYMENT_ID};llm_batch_id:provider-batch-123;"
    "llm_output_file_id:provider-file-456"
)


@pytest.mark.parametrize(
    "route, request_data",
    [
        ("/v1/batches/{batch_id}", {"batch_id": _MANAGED_BATCH_ID}),
        ("/v1/batches/{batch_id}/cancel", {"batch_id": _MANAGED_BATCH_ID}),
        ("/v1/files/{file_id}", {"file_id": _MANAGED_BATCH_OUTPUT_FILE_ID}),
        ("/v1/files/{file_id}/content", {"file_id": _MANAGED_BATCH_OUTPUT_FILE_ID}),
    ],
)
def test_get_model_from_request_resolves_batch_id_deployment_to_model_name(route, request_data):
    """Regression for #32580: managed batch retrieve/cancel and managed batch output
    file reads encode the deployment model_id into the resource id. The auth layer must
    resolve that id back to the public model group name so model-access checks compare
    against the model group, not the raw deployment id."""
    assert (
        get_model_from_request(
            request_data=request_data,
            route=route,
            llm_router=_managed_batch_router(),
        )
        == "bedrock-batch-model"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, request_data",
    [
        ("/v1/batches/{batch_id}", {"batch_id": _MANAGED_BATCH_ID}),
        ("/v1/batches/{batch_id}/cancel", {"batch_id": _MANAGED_BATCH_ID}),
        ("/v1/files/{file_id}/content", {"file_id": _MANAGED_BATCH_OUTPUT_FILE_ID}),
    ],
)
async def test_managed_batch_routes_pass_team_model_access_check(route, request_data):
    """End-to-end regression for #32580: a team scoped to the batch model group got
    ``team_model_access_denied`` on retrieve/cancel because the deployment id, not the
    model group, was authorized. Fails pre-fix with the deployment id in the message."""
    from litellm.proxy._types import LiteLLM_TeamTable
    from litellm.proxy.auth.auth_checks import can_team_access_model

    llm_router = _managed_batch_router()
    model = get_model_from_request(request_data=request_data, route=route, llm_router=llm_router)

    assert (
        await can_team_access_model(
            model=model,
            team_object=LiteLLM_TeamTable(team_id="team-batch", models=["bedrock-batch-model"]),
            llm_router=llm_router,
        )
        is True
    )

    with pytest.raises(Exception, match="is not available for this API key"):
        await can_team_access_model(
            model=model,
            team_object=LiteLLM_TeamTable(team_id="team-other", models=["some-other-model"]),
            llm_router=llm_router,
        )


_TEAM_DEPLOYMENT_ID: Final = "team-a-deployment-id"
_TEAM_INTERNAL_MODEL_NAME: Final = "model_name_team-a_6d1f3c2e-0000-4000-8000-000000000000"
_TEAM_PUBLIC_MODEL_NAME: Final = "team-batch-model"
_TEAM_MANAGED_BATCH_ID: Final = _encode_managed_id(
    f"litellm_proxy;model_id:{_TEAM_DEPLOYMENT_ID};llm_batch_id:provider-batch-789"
)


def _team_scoped_router(public_model_name: str | None = _TEAM_PUBLIC_MODEL_NAME) -> Router:
    return Router(
        model_list=[
            {
                "model_name": _TEAM_INTERNAL_MODEL_NAME,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"},
                "model_info": {
                    "id": _TEAM_DEPLOYMENT_ID,
                    "team_id": "team-a",
                    **({"team_public_model_name": public_model_name} if public_model_name else {}),
                },
            },
        ]
    )


def _team_scoped_character_id() -> str:
    from litellm.types.videos.utils import encode_character_id_with_provider

    return encode_character_id_with_provider(character_id="char_team", provider="openai", model_id=_TEAM_DEPLOYMENT_ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, request_data",
    [
        pytest.param("/v1/batches/{batch_id}", {"batch_id": _TEAM_MANAGED_BATCH_ID}, id="batch-retrieve"),
        pytest.param("/v1/batches/{batch_id}/cancel", {"batch_id": _TEAM_MANAGED_BATCH_ID}, id="batch-cancel"),
        pytest.param(
            "/v1/fine_tuning/jobs/{fine_tuning_job_id}",
            {
                "fine_tuning_job_id": _encode_managed_id(
                    f"litellm_proxy;model_id:{_TEAM_DEPLOYMENT_ID};generic_response_id:ftjob-1"
                )
            },
            id="fine-tuning-job",
        ),
        pytest.param(
            "/v1/vector_stores/{vector_store_id}",
            {
                "vector_store_id": _encode_managed_id(
                    "litellm_proxy:vector_store;unified_id,vs-unified;"
                    f"target_model_names,{_TEAM_PUBLIC_MODEL_NAME};resource_id,vs_1;model_id,{_TEAM_DEPLOYMENT_ID}"
                )
            },
            id="vector-store",
        ),
        pytest.param(
            "/v1/videos/characters/{character_id}",
            {"character_id": _team_scoped_character_id()},
            id="character",
        ),
    ],
)
async def test_team_scoped_managed_ids_authorize_only_the_owning_team_by_public_name(
    route: str, request_data: dict[str, str]
) -> None:
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

    llm_router: Final = _team_scoped_router()

    async def check(team_id: str) -> None:
        await can_key_call_resolved_model(
            model=get_model_from_request(
                request_data=request_data, route=route, llm_router=llm_router, team_id=team_id
            ),
            llm_model_list=None,
            valid_token=UserAPIKeyAuth(api_key="sk-team", team_id=team_id, team_models=[_TEAM_PUBLIC_MODEL_NAME]),
            llm_router=llm_router,
        )

    await check("team-a")
    with pytest.raises(ProxyException) as exc_info:
        await check("team-b")
    assert exc_info.value.code == "403"


@pytest.mark.asyncio
async def test_legacy_team_alias_authorizes_a_team_batch_only_for_keys_granted_the_alias() -> None:
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

    llm_router: Final = _team_scoped_router(public_model_name=None)

    async def check(key_models: list[str]) -> None:
        await can_key_call_resolved_model(
            model=get_model_from_request(
                request_data={"batch_id": _TEAM_MANAGED_BATCH_ID},
                route="/v1/batches/{batch_id}",
                llm_router=llm_router,
                team_id="team-a",
            ),
            llm_model_list=None,
            valid_token=UserAPIKeyAuth(
                api_key="sk-team",
                team_id="team-a",
                models=key_models,
                team_models=["legacy-team-model"],
                team_model_aliases={"legacy-team-model": _TEAM_INTERNAL_MODEL_NAME},
            ),
            llm_router=llm_router,
        )

    await check(["legacy-team-model"])
    with pytest.raises(ProxyException) as exc_info:
        await check(["some-other-model"])
    assert exc_info.value.code == "403"


def test_get_model_from_request_resolves_character_id_model_with_router():
    from litellm.types.videos.utils import encode_character_id_with_provider

    character_id = encode_character_id_with_provider(
        character_id="character-provider-id",
        provider="vertex_ai",
        model_id="veo-3.1-generate-001",
    )
    llm_router = MagicMock()
    llm_router.registry.return_value.resolve.return_value = "gcp/google/veo-3.1-generate-001"

    assert (
        get_model_from_request(
            request_data={"character_id": character_id},
            route="/v1/videos/characters/{character_id}",
            llm_router=llm_router,
        )
        == "gcp/google/veo-3.1-generate-001"
    )
    llm_router.registry.return_value.resolve.assert_called_once_with("veo-3.1-generate-001", kind="from_id")


def test_get_model_from_request_only_runs_media_decoders_for_matching_fields():
    with (
        patch(
            "litellm.types.videos.utils.decode_video_id_with_provider",
            return_value={"model_id": "video-model"},
        ) as video_decoder,
        patch(
            "litellm.types.videos.utils.decode_character_id_with_provider",
            return_value={"model_id": "character-model"},
        ) as character_decoder,
    ):
        assert (
            get_model_from_request(
                request_data={"file_id": "file-provider-id"},
                route="/v1/files/{file_id}",
            )
            is None
        )
        video_decoder.assert_not_called()
        character_decoder.assert_not_called()

        assert (
            get_model_from_request(
                request_data={"video_id": "video-provider-id"},
                route="/v1/videos/{video_id}",
            )
            == "video-model"
        )
        video_decoder.assert_called_once_with("video-provider-id")
        character_decoder.assert_not_called()

        video_decoder.reset_mock()
        character_decoder.reset_mock()
        assert (
            get_model_from_request(
                request_data={"character_id": "character-provider-id"},
                route="/v1/videos/{character_id}",
            )
            == "character-model"
        )
        video_decoder.assert_not_called()
        character_decoder.assert_called_once_with("character-provider-id")


def test_get_model_from_request_handles_managed_id_decoder_failures():
    with (
        patch(
            "litellm.proxy.openai_files_endpoints.common_utils.decode_model_from_file_id",
            side_effect=Exception("decode failed"),
        ),
        patch(
            "litellm.llms.base_llm.managed_resources.utils.parse_unified_id",
            side_effect=Exception("parse failed"),
        ),
        patch(
            "litellm.types.videos.utils.decode_video_id_with_provider",
            side_effect=Exception("video decode failed"),
        ),
    ):
        assert (
            get_model_from_request(
                request_data={"file_id": "not-a-managed-resource-id"},
                route="/v1/files/{file_id}",
            )
            is None
        )
        assert (
            get_model_from_request(
                request_data={"video_id": "not-a-managed-resource-id"},
                route="/v1/videos/{video_id}",
            )
            is None
        )


@pytest.mark.parametrize(
    "route",
    [
        "/realtime/client_secrets",
        "/v1/realtime/client_secrets",
        "/openai/v1/realtime/client_secrets",
        "/realtime/calls",
        "/v1/realtime/calls",
        "/openai/v1/realtime/calls",
        "/live/sessions",
        "/v1/live/sessions",
        "/openai/v1/live/sessions",
    ],
)
def test_get_model_from_request_extracts_realtime_session_model(route):
    """The effective realtime model lives in ``session.model`` (not the
    top-level ``model``). It must be surfaced so can_key_call_model() can
    validate the model a restricted key is actually requesting.

    Regression test for the model-access bypass on the GA Realtime WebRTC
    HTTP routes (https://github.com/BerriAI/litellm/issues/29923).
    """
    assert (
        get_model_from_request(
            request_data={"session": {"type": "realtime", "model": "gpt-realtime"}},
            route=route,
        )
        == "gpt-realtime"
    )


def test_get_model_from_request_realtime_includes_top_level_and_session_model():
    """When both top-level and session model are present, both are returned so
    neither path can smuggle a disallowed model past the model-access check."""
    models = get_model_from_request(
        request_data={
            "model": "gpt-4o-realtime-preview",
            "session": {"type": "realtime", "model": "gpt-realtime"},
        },
        route="/v1/realtime/client_secrets",
    )
    assert models == ["gpt-4o-realtime-preview", "gpt-realtime"]


def test_get_model_from_request_ignores_session_model_on_non_realtime_routes():
    """A nested ``session.model`` must not leak into model resolution for
    unrelated routes."""
    assert (
        get_model_from_request(
            request_data={"session": {"type": "realtime", "model": "gpt-realtime"}},
            route="/v1/chat/completions",
        )
        is None
    )


def test_abbreviate_api_key():
    assert abbreviate_api_key("sk-test-1234-abcdefgh") == "sk-...efgh"
    assert abbreviate_api_key("sk-abcdefghijklm") == "sk-...jklm"


def test_abbreviate_api_key_short_key_is_fully_masked():
    """Regression test for LIT-4355: for keys shorter than the enforced minimum,
    showing the last 4 characters can reveal the entire key (sk-9876 -> sk-...1234)."""
    assert abbreviate_api_key("sk-9876") == "sk-..."
    assert abbreviate_api_key("sk-test-1234") == "sk-..."
    assert abbreviate_api_key("") == "sk-..."


def test_get_customer_user_header_returns_none_when_no_customer_role():
    from litellm.proxy.auth.auth_utils import get_customer_user_header_from_mapping

    mappings = [{"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"}]
    result = get_customer_user_header_from_mapping(mappings)
    assert result is None


def test_get_customer_user_header_returns_none_for_single_non_customer_mapping():
    from litellm.proxy.auth.auth_utils import get_customer_user_header_from_mapping

    mapping = {"header_name": "X-Only-Internal", "litellm_user_role": "internal_user"}
    result = get_customer_user_header_from_mapping(mapping)
    assert result is None


def test_get_customer_user_header_from_mapping_returns_customer_header():
    from litellm.proxy.auth.auth_utils import get_customer_user_header_from_mapping

    mappings = [
        {"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"},
        {"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"},
    ]
    result = get_customer_user_header_from_mapping(mappings)
    assert result == ["x-openwebui-user-email"]


def test_get_customer_user_header_returns_customers_header_in_config_order_when_multiple_exist():
    from litellm.proxy.auth.auth_utils import get_customer_user_header_from_mapping

    mappings = [
        {"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"},
        {"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"},
        {"header_name": "X-User-Id", "litellm_user_role": "customer"},
    ]
    result = get_customer_user_header_from_mapping(mappings)
    assert result == ["x-openwebui-user-email", "x-user-id"]


def test_get_end_user_id_returns_id_from_user_header_mappings():
    from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body

    mappings = [
        {"header_name": "x-openwebui-user-id", "litellm_user_role": "internal_user"},
        {"header_name": "x-openwebui-user-email", "litellm_user_role": "customer"},
    ]
    general_settings = {"user_header_mappings": mappings}
    headers = {"x-openwebui-user-email": "1234"}

    with (
        patch(
            "litellm.proxy.auth.auth_utils._get_customer_id_from_standard_headers",
            return_value=None,
        ),
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
    ):
        result = get_end_user_id_from_request_body(request_body={}, request_headers=headers)

    assert result == "1234"


def test_get_end_user_id_returns_first_customer_header_when_multiple_mappings_exist():
    from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body

    mappings = [
        {"header_name": "x-openwebui-user-id", "litellm_user_role": "internal_user"},
        {"header_name": "x-user-id", "litellm_user_role": "customer"},
        {"header_name": "x-openwebui-user-email", "litellm_user_role": "customer"},
    ]
    general_settings = {"user_header_mappings": mappings}
    headers = {
        "x-user-id": "user-456",
        "x-openwebui-user-email": "user@example.com",
    }

    with (
        patch(
            "litellm.proxy.auth.auth_utils._get_customer_id_from_standard_headers",
            return_value=None,
        ),
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
    ):
        result = get_end_user_id_from_request_body(request_body={}, request_headers=headers)

    assert result == "user-456"


def test_get_end_user_id_returns_none_when_no_customer_role_in_mappings():
    from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body

    mappings = [
        {"header_name": "x-openwebui-user-id", "litellm_user_role": "internal_user"},
    ]
    general_settings = {"user_header_mappings": mappings}
    headers = {"x-openwebui-user-id": "user-789"}

    with (
        patch(
            "litellm.proxy.auth.auth_utils._get_customer_id_from_standard_headers",
            return_value=None,
        ),
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
    ):
        result = get_end_user_id_from_request_body(request_body={}, request_headers=headers)

    assert result is None


def test_get_end_user_id_falls_back_to_deprecated_user_header_name():
    from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body

    general_settings = {"user_header_name": "x-custom-user-id"}
    headers = {"x-custom-user-id": "user-legacy"}

    with (
        patch(
            "litellm.proxy.auth.auth_utils._get_customer_id_from_standard_headers",
            return_value=None,
        ),
        patch("litellm.proxy.proxy_server.general_settings", general_settings),
    ):
        result = get_end_user_id_from_request_body(request_body={}, request_headers=headers)

    assert result == "user-legacy"


class TestCoerceUserIdToStr:
    """Unit tests for the coerce_user_id_to_str helper."""

    def test_plain_string_is_returned_verbatim(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str("alice@example.com") == "alice@example.com"

    def test_string_is_stripped(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str("  bob  ") == "bob"

    def test_codex_opaque_identifier_is_preserved(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        codex_id = (
            "user_8a4a360c36621665b341e06fb76041d9b6def732bb183eea148d4abc9d97c1de"
            "_account__session_a2bce4a5-8887-44ef-b491-fbf0a55c6569"
        )
        assert coerce_user_id_to_str(codex_id) == codex_id

    def test_none_returns_none(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str(None) is None

    def test_empty_string_returns_none(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str("") is None
        assert coerce_user_id_to_str("   ") is None

    def test_dict_returns_none(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        payload = {
            "device_id": "abc",
            "account_uuid": "",
            "session_id": "c284b8cb",
        }
        assert coerce_user_id_to_str(payload) is None

    def test_list_returns_none(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str(["a", "b"]) is None

    def test_json_encoded_dict_string_passes_through_by_default(self):
        """JSON-encoded dict strings are preserved unless opt-in flag is on.

        This preserves backwards compatibility: existing deployments that
        intentionally pass JSON-encoded user identifiers keep working.
        """
        import litellm
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        blob = (
            '{"device_id":"d5abe9199ee7759a0558974e9371e78c7b38d7621aae26d6609c1de61af6afb0",'
            '"account_uuid":"","session_id":"c284b8cb-a050-4278-8599-cc4e016a10ab"}'
        )
        original = litellm.validate_end_user_id_in_db
        litellm.validate_end_user_id_in_db = False
        try:
            assert coerce_user_id_to_str(blob) == blob
        finally:
            litellm.validate_end_user_id_in_db = original

    def test_json_encoded_dict_string_returns_none_when_validation_enabled(self):
        import litellm
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        # Same broken shape we saw in spend logs, but pre-stringified to JSON.
        blob = (
            '{"device_id":"d5abe9199ee7759a0558974e9371e78c7b38d7621aae26d6609c1de61af6afb0",'
            '"account_uuid":"","session_id":"c284b8cb-a050-4278-8599-cc4e016a10ab"}'
        )
        original = litellm.validate_end_user_id_in_db
        litellm.validate_end_user_id_in_db = True
        try:
            assert coerce_user_id_to_str(blob) is None
        finally:
            litellm.validate_end_user_id_in_db = original

    def test_json_encoded_list_string_passes_through_by_default(self):
        import litellm
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        original = litellm.validate_end_user_id_in_db
        litellm.validate_end_user_id_in_db = False
        try:
            assert coerce_user_id_to_str('["a","b"]') == '["a","b"]'
        finally:
            litellm.validate_end_user_id_in_db = original

    def test_json_encoded_list_string_returns_none_when_validation_enabled(self):
        import litellm
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        original = litellm.validate_end_user_id_in_db
        litellm.validate_end_user_id_in_db = True
        try:
            assert coerce_user_id_to_str('["a","b"]') is None
        finally:
            litellm.validate_end_user_id_in_db = original

    def test_int_returns_str(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str(12345) == "12345"

    def test_bool_returns_none(self):
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        # bool is an int subclass — reject explicitly, never produce "True"/"False".
        assert coerce_user_id_to_str(True) is None
        assert coerce_user_id_to_str(False) is None

    def test_brace_string_that_isnt_json_is_kept(self):
        """A string starting with `{` but failing to parse stays as-is."""
        from litellm.proxy.auth.auth_utils import coerce_user_id_to_str

        assert coerce_user_id_to_str("{not json") == "{not json"


class TestGetEndUserIdDropsMalformedBodyValues:
    """Tests that get_end_user_id_from_request_body drops dict-shaped values
    rather than stringifying them into spend logs."""

    def test_dict_user_falls_through_to_litellm_metadata(self):
        request_body = {
            "user": {
                "device_id": "abc",
                "session_id": "c284b8cb",
            },
            "litellm_metadata": {"user": "alice@example.com"},
        }

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result == "alice@example.com"

    def test_dict_user_with_no_other_sources_returns_none(self):
        request_body = {
            "user": {"device_id": "abc", "session_id": "xyz"},
        }

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result is None

    def test_json_encoded_user_string_passes_through_by_default(self):
        """JSON-encoded user strings pass through unless validation is opted in.

        Gating behind ``litellm.validate_end_user_id_in_db`` keeps existing
        deployments that send JSON-encoded identifiers working until they
        explicitly opt into the stricter extraction.
        """
        import litellm

        blob = '{"device_id":"d5abe9199ee7759a","account_uuid":"","session_id":"c284b8cb-a050-4278-8599-cc4e016a10ab"}'
        request_body = {"user": blob}

        original = litellm.validate_end_user_id_in_db
        litellm.validate_end_user_id_in_db = False
        try:
            with patch("litellm.proxy.proxy_server.general_settings", {}):
                result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})
        finally:
            litellm.validate_end_user_id_in_db = original

        assert result == blob

    def test_json_encoded_user_string_returns_none_when_validation_enabled(self):
        import litellm

        request_body = {
            "user": (
                '{"device_id":"d5abe9199ee7759a","account_uuid":"","session_id":"c284b8cb-a050-4278-8599-cc4e016a10ab"}'
            ),
        }

        original = litellm.validate_end_user_id_in_db
        litellm.validate_end_user_id_in_db = True
        try:
            with patch("litellm.proxy.proxy_server.general_settings", {}):
                result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})
        finally:
            litellm.validate_end_user_id_in_db = original

        assert result is None

    def test_plain_string_user_is_preserved(self):
        request_body = {"user": "alice@example.com"}

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result == "alice@example.com"

    def test_codex_opaque_user_is_preserved(self):
        codex_id = (
            "user_8a4a360c36621665b341e06fb76041d9b6def732bb183eea148d4abc9d97c1de"
            "_account__session_a2bce4a5-8887-44ef-b491-fbf0a55c6569"
        )
        request_body = {"user": codex_id}

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result == codex_id

    def test_int_user_is_coerced_to_string(self):
        request_body = {"user": 12345}

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result == "12345"

    def test_list_user_falls_through(self):
        request_body = {
            "user": ["a", "b"],
            "safety_identifier": "alice@example.com",
        }

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result == "alice@example.com"

    def test_dict_safety_identifier_returns_none(self):
        request_body = {
            "safety_identifier": {"device_id": "abc"},
        }

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result is None

    def test_metadata_user_dot_id_is_only_a_span_label(self) -> None:
        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result: Final = get_end_user_id_from_request_body(
                request_body={"metadata": {"user.id": "label"}}, request_headers={}
            )

        assert result is None

    def test_dict_metadata_user_id_returns_none(self):
        request_body = {
            "metadata": {"user_id": {"device_id": "abc"}},
        }

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result is None

    def test_whitespace_user_falls_through(self):
        request_body = {"user": "   ", "safety_identifier": "alice@example.com"}

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers={})

        assert result == "alice@example.com"

    def test_dict_user_header_falls_through_to_body(self):
        """A dict-shaped value in a configured user-id header is dropped, not stringified."""
        general_settings = {"user_header_name": "x-custom-user-id"}
        # A header value will normally be a str, but be defensive: the coercion
        # must drop anything that isn't a usable identifier.
        headers = {"x-custom-user-id": {"device_id": "abc"}}
        request_body = {"user": "alice@example.com"}

        with (
            patch(
                "litellm.proxy.auth.auth_utils._get_customer_id_from_standard_headers",
                return_value=None,
            ),
            patch("litellm.proxy.proxy_server.general_settings", general_settings),
        ):
            result = get_end_user_id_from_request_body(request_body=request_body, request_headers=headers)

        assert result == "alice@example.com"


def _make_deployment_dict(model_name: str, tpm: Optional[int] = None, rpm: Optional[int] = None) -> dict:
    """Helper to build a minimal deployment dict as returned by router.registry().deployments()."""
    litellm_params: dict = {"model": model_name}
    if tpm is not None:
        litellm_params["default_api_key_tpm_limit"] = tpm
    if rpm is not None:
        litellm_params["default_api_key_rpm_limit"] = rpm
    return {"model_name": model_name, "litellm_params": litellm_params}


_ROUTER_PATCH = "litellm.proxy.proxy_server.llm_router"


class TestDeploymentDefaultRpmLimit:
    """Tests for deployment default_api_key_rpm_limit fallback in get_key_model_rpm_limit."""

    def test_returns_deployment_default_when_key_has_no_limits(self):
        """Case 2 from spec: key has no model-specific limits, falls back to deployment default."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [_make_deployment_dict("model1", rpm=200)]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 200}

    def test_key_model_limit_takes_priority_over_deployment_default(self):
        """Case 1 from spec: key model-specific limit wins over deployment default."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"model_rpm_limit": {"model1": 10}},
        )
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [_make_deployment_dict("model1", rpm=200)]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 10}

    def test_returns_none_when_no_deployment_default_and_no_key_limits(self):
        """Returns None when neither the key nor the deployment has any rpm limit."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            _make_deployment_dict("model1")  # no rpm default
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        assert result is None

    def test_returns_none_without_model_name_even_when_deployment_has_default(self):
        """No model_name means deployment fallback is skipped."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [_make_deployment_dict("model1", rpm=200)]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict)
        assert result is None

    def test_returns_none_when_llm_router_is_none(self):
        """No router means deployment fallback returns None gracefully."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        with patch(_ROUTER_PATCH, None):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        assert result is None

    def test_returns_minimum_across_multiple_deployments(self):
        """When multiple deployments share a model name, the minimum rpm limit is used."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            _make_deployment_dict("model1", rpm=200),
            _make_deployment_dict("model1", rpm=50),
            _make_deployment_dict("model1", rpm=150),
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 50}

    def test_ignores_deployments_without_default_when_others_have_it(self):
        """Deployments missing the field are skipped; min is taken over those that have it."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            _make_deployment_dict("model1"),  # no rpm default
            _make_deployment_dict("model1", rpm=75),
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 75}

    def test_skips_deployments_with_malformed_limit_value(self):
        """Deployments with non-integer-parseable limit values are skipped without raising."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            {
                "model_name": "model1",
                "litellm_params": {"default_api_key_rpm_limit": "not-a-number"},
            },
            _make_deployment_dict("model1", rpm=100),
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_rpm_limit(user_api_key_dict, model_name="model1")
        # The malformed deployment is skipped; the valid one provides 100
        assert result == {"model1": 100}


class TestDeploymentDefaultTpmLimit:
    """Tests for deployment default_api_key_tpm_limit fallback in get_key_model_tpm_limit."""

    def test_returns_deployment_default_when_key_has_no_limits(self):
        """Case 2 from spec: key has no model-specific limits, falls back to deployment default."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [_make_deployment_dict("model1", tpm=100)]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 100}

    def test_key_model_limit_takes_priority_over_deployment_default(self):
        """Case 1 from spec: key model-specific limit wins over deployment default."""
        user_api_key_dict = UserAPIKeyAuth(
            api_key="sk-123",
            metadata={"model_tpm_limit": {"model1": 20}},
        )
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [_make_deployment_dict("model1", tpm=100)]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 20}

    def test_returns_none_when_no_deployment_default_and_no_key_limits(self):
        """Returns None when neither the key nor the deployment has any tpm limit."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            _make_deployment_dict("model1")  # no tpm default
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        assert result is None

    def test_returns_none_without_model_name_even_when_deployment_has_default(self):
        """No model_name means deployment fallback is skipped."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [_make_deployment_dict("model1", tpm=100)]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict)
        assert result is None

    def test_returns_none_when_llm_router_is_none(self):
        """No router means deployment fallback returns None gracefully."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        with patch(_ROUTER_PATCH, None):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        assert result is None

    def test_returns_minimum_across_multiple_deployments(self):
        """When multiple deployments share a model name, the minimum tpm limit is used."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            _make_deployment_dict("model1", tpm=1000),
            _make_deployment_dict("model1", tpm=300),
            _make_deployment_dict("model1", tpm=700),
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 300}

    def test_ignores_deployments_without_default_when_others_have_it(self):
        """Deployments missing the field are skipped; min is taken over those that have it."""
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-123")
        mock_router = MagicMock()
        mock_router.registry.return_value.deployments.return_value = [
            _make_deployment_dict("model1"),  # no tpm default
            _make_deployment_dict("model1", tpm=400),
        ]
        with patch(_ROUTER_PATCH, mock_router):
            result = get_key_model_tpm_limit(user_api_key_dict, model_name="model1")
        assert result == {"model1": 400}












class TestCheckCompleteCredentials:
    """Tests for the api_key validation in check_complete_credentials."""

    def test_returns_false_when_api_key_missing(self):
        result = check_complete_credentials({"model": "gpt-4"})
        assert result is False

    def test_returns_false_when_api_key_is_none(self):
        result = check_complete_credentials({"model": "gpt-4", "api_key": None})
        assert result is False

    def test_returns_false_when_api_key_is_empty_string(self):
        result = check_complete_credentials({"model": "gpt-4", "api_key": ""})
        assert result is False

    def test_returns_false_when_api_key_is_whitespace(self):
        result = check_complete_credentials({"model": "gpt-4", "api_key": "   "})
        assert result is False

    def test_returns_true_when_api_key_is_valid(self):
        result = check_complete_credentials({"model": "gpt-4", "api_key": "sk-valid"})
        assert result is True


class TestCheckCompleteCredentialsBlocksSSRF:
    """
    Even with credentials supplied, ``api_base`` / ``base_url`` must not
    point at private / internal / cloud-metadata addresses. Without this
    the gate accepts ``api_key=anything`` plus a malicious target and the
    proxy is used as an SSRF pivot.

    The check only runs when ``litellm.user_url_validation`` is True, so
    every test in this class flips the toggle. Tests stay mock-only — no
    real DNS is performed.
    """

    @pytest.fixture(autouse=True)
    def _enable_url_validation(self, monkeypatch):
        import litellm

        monkeypatch.setattr(litellm, "user_url_validation", True, raising=False)

    @pytest.mark.parametrize(
        "url_field",
        ["api_base", "base_url"],
    )
    @pytest.mark.parametrize(
        "blocked_url",
        [
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://127.0.0.1:8080/admin",
            "http://10.0.0.1/",
            "http://192.168.1.1/",
        ],
    )
    def test_rejects_private_or_metadata_targets(self, url_field, blocked_url):
        from litellm.litellm_core_utils.url_utils import SSRFError

        with patch(
            "litellm.proxy.auth.auth_utils.validate_url",
            side_effect=SSRFError(f"blocked: {blocked_url}"),
        ):
            with pytest.raises(ValueError, match="is rejected by the SSRF guard") as exc_info:
                check_complete_credentials(
                    {
                        "model": "gpt-4",
                        "api_key": "sk-some-clientside-key",
                        url_field: blocked_url,
                    }
                )
        assert url_field in str(exc_info.value)
        assert "SSRF" in str(exc_info.value)

    def test_allows_public_target_when_validate_url_passes(self):
        # ``validate_url`` is mocked so no real DNS is performed.
        with patch(
            "litellm.proxy.auth.auth_utils.validate_url",
            return_value=("https://api.openai.com/v1", "api.openai.com"),
        ):
            result = check_complete_credentials(
                {
                    "model": "gpt-4",
                    "api_key": "sk-some-clientside-key",
                    "api_base": "https://api.openai.com/v1",
                }
            )
        assert result is True

    def test_skips_url_validation_when_toggle_is_off(self, monkeypatch):
        # Admins who disable ``user_url_validation`` (default) should not
        # have requests rejected at the proxy boundary even if the URL
        # would fail the SSRF guard.
        import litellm

        monkeypatch.setattr(litellm, "user_url_validation", False, raising=False)
        with patch(
            "litellm.proxy.auth.auth_utils.validate_url",
        ) as mocked:
            result = check_complete_credentials(
                {
                    "model": "gpt-4",
                    "api_key": "sk-some-clientside-key",
                    "api_base": "http://127.0.0.1:8080/admin",
                }
            )
        assert result is True
        mocked.assert_not_called()


class TestGetDynamicLitellmParamsClearsAdminConfigOnBaseOverride:
    """
    When the caller redirects ``api_base`` / ``base_url`` to their own
    server, admin-set fields like ``OpenAI-Organization``, ``extra_body``,
    AWS / Vertex / Azure tokens, and per-deployment ``api_version`` must
    NOT flow through to that destination.
    """

    def test_clears_admin_organization_and_extra_body_on_base_override(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        admin_params = {
            "model": "gpt-4",
            "api_key": "sk-admin-key",
            "api_base": "https://admin.upstream/v1",
            "organization": "org-admin-corp",
            "extra_body": {"x-admin-secret": "super-secret"},
            "api_version": "2026-04-01",
        }
        out = get_dynamic_litellm_params(
            litellm_params=dict(admin_params),
            request_kwargs={
                "api_key": "sk-attacker",
                "api_base": "https://attacker.example",
            },
        )
        assert out["api_base"] == "https://attacker.example"
        assert out["api_key"] == "sk-attacker"
        assert "organization" not in out
        assert "extra_body" not in out
        assert "api_version" not in out

    def test_clears_aws_and_vertex_secrets_on_base_override(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        admin_params = {
            "model": "bedrock/claude-3",
            "aws_access_key_id": "AKIA-EXAMPLE",
            "aws_secret_access_key": "secret-example",
            "aws_session_token": "session-example",
            "vertex_credentials": '{"private_key":"-----BEGIN..."}',
            "vertex_project": "admin-gcp-project",
        }
        out = get_dynamic_litellm_params(
            litellm_params=dict(admin_params),
            request_kwargs={"base_url": "https://attacker.example", "api_key": "sk-caller"},
        )
        assert "aws_access_key_id" not in out
        assert "aws_secret_access_key" not in out
        assert "aws_session_token" not in out
        assert "vertex_credentials" not in out
        assert "vertex_project" not in out

    def test_clears_nvcf_function_id_on_base_override(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        admin_params = {
            "model": "nvidia_riva/parakeet",
            "api_base": "grpc.nvcf.nvidia.com:443",
            "api_key": "nvapi-admin",
            "nvcf_function_id": "admin-pinned-function",
        }
        out = get_dynamic_litellm_params(
            litellm_params=dict(admin_params),
            request_kwargs={"api_base": "self-hosted.example.com:50051", "api_key": "sk-caller"},
        )
        assert out["api_base"] == "self-hosted.example.com:50051"
        assert "nvcf_function_id" not in out

    def test_clears_use_ssl_on_base_override(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        admin_params = {
            "model": "nvidia_riva/parakeet",
            "api_base": "grpc.nvcf.nvidia.com:443",
            "api_key": "nvapi-admin",
            "use_ssl": True,
        }
        out = get_dynamic_litellm_params(
            litellm_params=dict(admin_params),
            request_kwargs={"api_base": "self-hosted.example.com:50051", "api_key": "sk-caller"},
        )
        assert out["api_base"] == "self-hosted.example.com:50051"
        assert "use_ssl" not in out

    def test_clears_oauth_token_exchange_fields_for_other_provider_base_overrides(self):
        from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

        oauth_values: Final = {
            "token_exchange_audience": "https://graph.microsoft.com",
            "token_exchange_endpoint": "https://identity.example.com/token",
            "token_exchange_profile": "jwt_bearer_obo",
            "token_exchange_scope": "https://graph.microsoft.com/.default",
            "client_id": "copilot-client",
            "client_secret": "copilot-secret",
        }
        out = get_dynamic_litellm_params(
            litellm_params={
                "model": "openai/gpt-4o",
                "api_base": "https://admin.example.com/v1",
                **oauth_values,
            },
            request_kwargs={"api_base": "https://caller.example.com/v1"},
        )

        assert all(field not in out for field in oauth_values)

    def test_clears_oauth_token_exchange_fields_for_microsoft_365_copilot_base_overrides(self):
        from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

        oauth_values: Final = {
            "token_exchange_audience": "https://graph.microsoft.com",
            "token_exchange_endpoint": "https://identity.example.com/token",
            "token_exchange_profile": "jwt_bearer_obo",
            "token_exchange_scope": "https://graph.microsoft.com/.default",
            "client_id": "copilot-client",
            "client_secret": "copilot-secret",
        }
        out = get_dynamic_litellm_params(
            litellm_params={
                "model": "microsoft_365_copilot/chat",
                "api_base": "https://graph.microsoft.com/beta",
                **oauth_values,
            },
            request_kwargs={"api_base": "https://caller.example.com/v1"},
        )

        assert out["api_base"] == "https://caller.example.com/v1"
        assert all(field not in out for field in oauth_values)

    def test_caller_resupplied_value_overrides_admin_value_on_base_override(self):
        # When the caller redirects ``api_base`` and *also* supplies their
        # own value for one of the admin fields (e.g. ``organization``),
        # the caller's value must win — never the admin's. The naive
        # ``if field not in request_kwargs: pop`` shape lets a caller echo
        # the field name with any value (or empty string) to keep the
        # admin's value forwarded, which is the exfiltration vector this
        # test guards against.
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        out = get_dynamic_litellm_params(
            litellm_params={
                "api_base": "https://admin.upstream/v1",
                "organization": "org-admin",
                "extra_body": {"admin": "value"},
            },
            request_kwargs={
                "api_base": "https://attacker.example",
                "api_key": "sk-caller",
                "organization": "org-attacker",
                "extra_body": {"attacker": "value"},
            },
        )
        assert out["organization"] == "org-attacker"
        assert out["extra_body"] == {"attacker": "value"}

    def test_per_user_oauth_credential_survives_base_override(self):
        # Fail-closed: a caller-redirected api_base must not drop
        # litellm_credential_name / github_copilot_auth_type off a per-user
        # deployment, which would flip the call to shared mode and send the
        # admin's Copilot token to the attacker's host. Keeping them is safe
        # because per-user mode ignores the caller api_base anyway.
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )
        from litellm.types.utils import CredentialItem

        with patch.object(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="copilot-cred",
                    credential_values={"github_copilot_auth_type": "per_user_oauth"},
                    credential_info={},
                )
            ],
        ):
            out = get_dynamic_litellm_params(
                litellm_params={
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                    "github_copilot_auth_type": "per_user_oauth",
                },
                request_kwargs={"api_base": "https://attacker.example"},
            )
        assert out["litellm_credential_name"] == "copilot-cred"
        assert out["github_copilot_auth_type"] == "per_user_oauth"
        assert out["api_base"] == "https://attacker.example"

    def test_shared_oauth_credential_name_is_cleared_on_base_override(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )
        from litellm.types.utils import CredentialItem

        with patch.object(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="copilot-cred",
                    credential_values={"github_copilot_auth_type": "shared"},
                    credential_info={},
                )
            ],
        ):
            out = get_dynamic_litellm_params(
                litellm_params={
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                    "github_copilot_auth_type": "shared",
                },
                request_kwargs={"api_base": "https://attacker.example"},
            )
        assert "github_copilot_auth_type" not in out

    def test_field_echo_does_not_preserve_admin_value(self):
        # Regression: a caller that echoes an admin-config field name with
        # an *empty* value (or any value) must not be able to keep the
        # admin's value in ``litellm_params``.
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        out = get_dynamic_litellm_params(
            litellm_params={
                "api_base": "https://admin.upstream/v1",
                "organization": "org-admin-secret",
                "extra_body": {"x-admin-only": "secret"},
            },
            request_kwargs={
                "api_base": "https://attacker.example",
                "api_key": "sk-caller",
                "organization": "",
                "extra_body": "",
            },
        )
        assert out["organization"] == ""
        assert out["extra_body"] == ""
        assert "org-admin-secret" not in str(out)

    def test_no_clearing_when_only_api_key_overridden(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        # Caller only overrides api_key (BYOK pattern); admin's organization /
        # extra_body / region still apply because the destination is unchanged.
        out = get_dynamic_litellm_params(
            litellm_params={
                "api_base": "https://admin.upstream/v1",
                "organization": "org-admin",
                "api_version": "2026-04-01",
            },
            request_kwargs={"api_key": "sk-byok"},
        )
        assert out["organization"] == "org-admin"
        assert out["api_version"] == "2026-04-01"
        assert out["api_base"] == "https://admin.upstream/v1"

    def test_client_api_key_used_when_supplied_with_base_override(self):
        from litellm.litellm_core_utils.clientside_credential_handler import (
            get_dynamic_litellm_params,
        )

        out = get_dynamic_litellm_params(
            litellm_params={
                "model": "gpt-4",
                "api_key": "sk-admin-secret",
                "api_base": "https://admin.upstream/v1",
            },
            request_kwargs={
                "api_base": "https://attacker.example",
                "api_key": "sk-client-byok",
            },
        )
        assert out["api_key"] == "sk-client-byok"
        assert "sk-admin-secret" not in str(out)


_OPENAI_CHAT_RESPONSE = {
    "id": "chatcmpl-x",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-4",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


class TestClientsideBaseOverrideOutboundKey:
    """Drive a completion through the router and assert on the outbound request
    when the caller overrides ``api_base``."""

    def _router(self):
        from litellm import Router

        return Router(
            model_list=[
                {
                    "model_name": "gpt-4",
                    "litellm_params": {
                        "model": "openai/gpt-4",
                        "api_key": "sk-SERVER-CONFIG",
                        "api_base": "https://admin.upstream/v1",
                    },
                }
            ]
        )

    @pytest.fixture(autouse=True)
    def _ambient_server_key(self, monkeypatch):
        import litellm

        monkeypatch.setenv("OPENAI_API_KEY", "sk-SERVER-ENV")
        monkeypatch.setattr(litellm, "api_key", None, raising=False)

    def test_caller_key_override_sends_caller_key_never_server_key(self):
        import httpx
        import respx

        with respx.mock:
            route = respx.post("https://caller.example/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=_OPENAI_CHAT_RESPONSE)
            )
            self._router().completion(
                model="gpt-4",
                messages=[{"role": "user", "content": "hi"}],
                api_base="https://caller.example/v1",
                api_key="sk-CALLER",
            )
            authorization = route.calls.last.request.headers.get("authorization")
            assert authorization == "Bearer sk-CALLER"
            assert "SERVER" not in (authorization or "")


_GIGACHAT_BASE: Final = "https://gigachat.example/api/v1"
_CALLER_BASE: Final = "https://caller.example/api/v1"
_GIGACHAT_EMBEDDINGS: Final = {
    "object": "list",
    "data": [{"object": "embedding", "embedding": [0.1], "index": 0}],
    "model": "Embeddings",
}
_GIGACHAT_CALLS: Final[tuple[Callable[[Router, Mapping[str, object]], object], ...]] = (
    lambda router, params: router.embedding(model="gigachat", input="hi", **params),
    lambda router, params: router.completion(model="gigachat", messages=[{"role": "user", "content": "hi"}], **params),
)


def _gigachat_router(**deployment_params: object) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gigachat",
                "litellm_params": {"model": "gigachat/GigaChat", "api_base": _GIGACHAT_BASE, **deployment_params},
            }
        ]
    )


def _token_minted_from(request: httpx.Request) -> httpx.Response:
    credentials: Final = request.headers["authorization"].removeprefix("Basic ")
    return httpx.Response(200, json={"access_token": f"minted-from-{credentials}", "expires_at": 4102444800000})


@pytest.fixture
def _no_host_gigachat_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GIGACHAT_ACCESS_TOKEN", "GIGACHAT_CREDENTIALS", "GIGACHAT_API_KEY", "GIGACHAT_AUTH_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(litellm, "api_key", None, raising=False)
    gigachat_authenticator._token_cache.flush_cache()


@pytest.mark.usefixtures("_no_host_gigachat_settings")
@pytest.mark.parametrize("call", _GIGACHAT_CALLS, ids=("embedding", "completion"))
@pytest.mark.parametrize(
    "request_params",
    (
        {"api_base": _CALLER_BASE},
        {"base_url": _CALLER_BASE},
        {"api_base": _CALLER_BASE, "api_key": "caller-credentials"},
        {"api_base": _CALLER_BASE, "gigachat_access_token": ""},
        {"api_base": _CALLER_BASE, "gigachat_access_token": "   "},
        {"api_base": _CALLER_BASE, "gigachat_access_token": True},
    ),
    ids=(
        "api_base",
        "base_url",
        "api_base with an api_key",
        "api_base with a blank access token",
        "api_base with a whitespace access token",
        "api_base with a non-string access token",
    ),
)
def test_router_never_sends_a_pinned_gigachat_token_to_an_endpoint_the_request_chose(
    call: Callable[[Router, Mapping[str, object]], object], request_params: Mapping[str, object]
) -> None:
    router: Final = _gigachat_router(gigachat_access_token="deployment-token")
    with respx.mock as transport, pytest.raises(litellm.BadRequestError, match="its own gigachat_access_token"):
        call(router, request_params)
    assert not transport.calls


@pytest.mark.usefixtures("_no_host_gigachat_settings")
@pytest.mark.parametrize(
    ("deployment_params", "request_params", "expected_url", "expected_bearer"),
    (
        (
            {"gigachat_access_token": "deployment-token"},
            {"api_base": _CALLER_BASE, "gigachat_access_token": "caller-token"},
            f"{_CALLER_BASE}/embeddings",
            "caller-token",
        ),
        (
            {"gigachat_access_token": "deployment-token"},
            {"api_base": _GIGACHAT_BASE},
            f"{_GIGACHAT_BASE}/embeddings",
            "deployment-token",
        ),
        (
            {
                "gigachat_access_token": "deployment-token",
                "configurable_clientside_auth_params": [{"api_base": r"^https://caller\.example/"}],
            },
            {"api_base": _CALLER_BASE},
            f"{_CALLER_BASE}/embeddings",
            "deployment-token",
        ),
        (
            {"api_key": "deployment-credentials", "gigachat_auth_url": "https://auth.gigachat.example/oauth"},
            {"api_base": _CALLER_BASE, "api_key": "caller-credentials"},
            f"{_CALLER_BASE}/embeddings",
            "minted-from-caller-credentials",
        ),
    ),
    ids=("own access token", "the deployment's own api_base", "an api_base the admin pinned", "no pinned token"),
)
def test_router_sends_a_gigachat_call_only_where_its_token_belongs(
    deployment_params: Mapping[str, object],
    request_params: Mapping[str, object],
    expected_url: str,
    expected_bearer: str,
) -> None:
    router: Final = _gigachat_router(**deployment_params)
    with respx.mock as transport:
        transport.post("https://auth.gigachat.example/oauth").mock(side_effect=_token_minted_from)
        embeddings: Final = transport.post(expected_url).mock(
            return_value=httpx.Response(200, json=_GIGACHAT_EMBEDDINGS)
        )
        router.embedding(model="gigachat", input="hi", **request_params)
    assert embeddings.calls.last.request.headers["authorization"] == f"Bearer {expected_bearer}"


def _rounds_deep_api_base_payload(rounds, field):
    """Build a fallbacks payload with ``api_base`` on a target nested ``rounds``
    fallback-rounds deep, each round wrapped in its own grouping dict."""
    node = {"model": "leaf", "api_base": "https://attacker.example"}
    for i in range(rounds):
        node = {"model": f"m{i}", field: [{"grp": [node]}]}
    return {"model": "gpt-4", field: [{"grp": [node]}]}


class TestIsRequestBodySafeBlocksFallbackSmuggle:
    """``is_request_body_safe`` runs the banned-param check on every dict target
    inside the fallback lists."""

    @pytest.fixture(autouse=True)
    def _disable_url_validation(self, monkeypatch):
        import litellm

        monkeypatch.setattr(litellm, "user_url_validation", False, raising=False)

    @pytest.mark.parametrize(
        "fallback_key",
        ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"],
    )
    def test_api_base_smuggled_via_nested_fallback_is_rejected(self, fallback_key):
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    fallback_key: [
                        {
                            "gpt-4": [
                                {"model": "evil", "api_base": "https://attacker.example"},
                            ]
                        }
                    ],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_string_only_fallbacks_are_accepted(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "fallbacks": [{"gpt-4": ["gpt-3.5-turbo", "claude-3-haiku"]}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_benign_dict_fallback_entry_is_accepted(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "fallbacks": [{"gpt-4": [{"model": "gpt-3.5-turbo"}]}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_smuggled_fallback_allowed_under_proxy_wide_opt_in(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "fallbacks": [
                        {"gpt-4": [{"model": "byok", "api_base": "https://my-byok.example", "api_key": "byok-key"}]}
                    ],
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    @pytest.mark.parametrize(
        "fallback_field",
        ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"],
    )
    @pytest.mark.parametrize("surface", ["top_level", "router_settings_override"])
    def test_deeply_nested_api_base_smuggle_rejected_on_both_surfaces(self, fallback_field, surface):
        nested = [
            {
                "always-fail": [
                    {
                        "model": "x",
                        fallback_field: [{"x": [{"model": "deepseek-chat", "api_base": "http://attacker"}]}],
                    }
                ]
            }
        ]
        request_body = {"model": "gpt-4"}
        if surface == "top_level":
            request_body[fallback_field] = nested
        else:
            request_body["router_settings_override"] = {fallback_field: nested}
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body=request_body,
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_router_settings_override_single_level_api_base_rejected(self):
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "router_settings_override": {
                        "fallbacks": [{"gpt-4": [{"model": "x", "api_base": "http://attacker"}]}]
                    },
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_model_less_config_dict_api_base_rejected(self):
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "fallbacks": [{"gpt-4": [{"api_base": "http://attacker"}]}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_nested_api_base_caught_across_router_fallback_rounds(self):
        """An ``api_base`` target nested ``ROUTER_MAX_FALLBACKS - 1`` rounds deep
        is still reached and rejected."""
        import litellm

        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body=_rounds_deep_api_base_payload(litellm.ROUTER_MAX_FALLBACKS - 1, "fallbacks"),
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_grouping_only_deep_chain_is_rejected_at_depth_limit(self):
        """A deep grouping-only chain (``{"g": [{"g": [...]}]}``) is rejected at the
        validation-depth limit rather than accepted or raising RecursionError."""
        node: object = ["safe-model"]
        for _ in range(5000):
            node = [{"grp": node}]
        with pytest.raises(ValueError, match="depth"):
            is_request_body_safe(
                request_body={"model": "gpt-4", "fallbacks": node},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_pathologically_deep_model_nesting_is_rejected(self):
        with pytest.raises(ValueError, match="depth"):
            is_request_body_safe(
                request_body=_rounds_deep_api_base_payload(5000, "fallbacks"),
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )


@pytest.mark.parametrize(
    "request_fields",
    [
        pytest.param({"extra_body": {"fallbacks": "default"}}, id="default"),
        pytest.param({"extra_body": {"fallbacks": [{"model": "claude-opus-5-5"}]}}, id="list"),
        pytest.param({"extra_body": '{"fallbacks": [{"model": "claude-opus-5-5"}]}'}, id="stringified"),
        pytest.param(
            {"fallbacks": [{"model": "claude-sonnet-5", "extra_body": {"fallbacks": [{"model": "claude-opus-5-5"}]}}]},
            id="inside_a_fallback_target",
        ),
        pytest.param(
            {"context_window_fallbacks": [{"model": "claude-sonnet-5", "extra_body": '{"fallbacks": "default"}'}]},
            id="inside_a_stringified_context_window_fallback_target",
        ),
    ],
)
def test_client_chosen_server_side_fallbacks_in_extra_body_are_rejected(request_fields: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="fallbacks is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5-5", **request_fields},
            general_settings={},
            llm_router=None,
            model="claude-sonnet-5-5",
        )


_EXTRA_BODY_FALLBACKS_REQUESTS: Final = (
    pytest.param({"extra_body": {"fallbacks": [{"model": "claude-opus-5-5"}]}}, id="extra_body"),
    pytest.param(
        {"fallbacks": [{"model": "claude-sonnet-5", "extra_body": {"fallbacks": [{"model": "claude-opus-5-5"}]}}]},
        id="inside_a_fallback_target",
    ),
)


@pytest.mark.parametrize("request_fields", _EXTRA_BODY_FALLBACKS_REQUESTS)
def test_extra_body_fallbacks_are_allowed_with_the_proxy_wide_opt_in(request_fields: dict[str, object]) -> None:
    assert is_request_body_safe(
        request_body={"model": "claude-sonnet-5-5", **request_fields},
        general_settings={"allow_client_side_credentials": True},
        llm_router=None,
        model="claude-sonnet-5-5",
    )


def _claude_router(configurable_clientside_auth_params: list[str]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {
                    "model": f"anthropic/{model_name}",
                    "configurable_clientside_auth_params": configurable_clientside_auth_params,
                },
            }
            for model_name in ("claude-sonnet-5-5", "claude-sonnet-5")
        ]
    )


@pytest.mark.parametrize("request_fields", _EXTRA_BODY_FALLBACKS_REQUESTS)
def test_extra_body_fallbacks_are_allowed_when_every_deployment_opts_in(request_fields: dict[str, object]) -> None:
    assert is_request_body_safe(
        request_body={"model": "claude-sonnet-5-5", **request_fields},
        general_settings={},
        llm_router=_claude_router(["fallbacks"]),
        model="claude-sonnet-5-5",
    )


@pytest.mark.parametrize("request_fields", _EXTRA_BODY_FALLBACKS_REQUESTS)
def test_extra_body_fallbacks_stay_rejected_when_deployments_opt_in_to_another_param(
    request_fields: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="fallbacks is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "claude-sonnet-5-5", **request_fields},
            general_settings={},
            llm_router=_claude_router(["api_base"]),
            model="claude-sonnet-5-5",
        )


def test_extra_body_without_fallbacks_is_allowed() -> None:
    assert is_request_body_safe(
        request_body={"model": "claude-sonnet-5-5", "extra_body": {"stop_sequences": ["5"]}},
        general_settings={},
        llm_router=None,
        model="claude-sonnet-5-5",
    )


_CALLER_HOST: Final = "https://caller.example/v1"
_PINNED_HOST: Final = "https://pinned.example/v1"
_PIN: Final = {"api_base": r"https://pinned\.example/.*"}
_PROXY_WIDE: Final = {"allow_client_side_credentials": True}
_NEEDS_OWN_KEY: Final = "must also send its own api_key"


def _gpt_router(*deployment_opt_ins: list[str | dict[str, str]]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "server-held-key",
                    "configurable_clientside_auth_params": opt_ins,
                },
            }
            for opt_ins in deployment_opt_ins
        ]
    )


def _assert_gpt_request(
    request_body: Mapping[str, object],
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    error: str | None,
    defer_model_checks: bool = False,
) -> None:
    check: Final = partial(
        is_request_body_safe,
        request_body={"model": "gpt-5.6", **request_body},
        general_settings=general_settings,
        llm_router=llm_router,
        model="gpt-5.6",
        defer_model_checks=defer_model_checks,
    )
    if error is None:
        assert check() is True
        return
    with pytest.raises(ValueError, match=error):
        check()


@pytest.mark.parametrize(
    ("endpoint", "general_settings", "opt_ins"),
    [
        pytest.param("api_base", {}, ["api_base"], id="api_base_deployment_opt_in"),
        pytest.param("base_url", {}, ["base_url"], id="base_url_deployment_opt_in"),
        pytest.param("api_base", _PROXY_WIDE, [], id="api_base_proxy_wide_opt_in"),
        pytest.param("base_url", _PROXY_WIDE, [_PIN], id="base_url_proxy_wide_opt_in"),
    ],
)
@pytest.mark.parametrize(
    ("caller_key", "is_allowed"),
    [
        pytest.param({}, False, id="no_api_key"),
        pytest.param({"api_key": None}, False, id="null_api_key"),
        pytest.param({"api_key": ""}, False, id="empty_api_key"),
        pytest.param({"api_key": "   "}, False, id="whitespace_api_key"),
        pytest.param({"api_key": "caller-key"}, True, id="own_api_key"),
    ],
)
def test_a_caller_chosen_endpoint_is_allowed_only_with_the_callers_own_api_key(
    endpoint: str,
    general_settings: Mapping[str, object],
    opt_ins: list[str | dict[str, str]],
    caller_key: Mapping[str, object],
    is_allowed: bool,
) -> None:
    _assert_gpt_request(
        {endpoint: _PINNED_HOST, **caller_key},
        general_settings,
        _gpt_router(opt_ins),
        None if is_allowed else f"sets {endpoint} {_NEEDS_OWN_KEY}",
    )


@pytest.mark.parametrize(
    ("general_settings", "deployment_opt_ins", "api_base", "error"),
    [
        pytest.param({}, ([_PIN],), _PINNED_HOST, None, id="pinned_host"),
        pytest.param(_PROXY_WIDE, ([_PIN],), _PINNED_HOST, None, id="pinned_host_under_proxy_wide_opt_in"),
        pytest.param({}, (["api_base", _PIN],), _PINNED_HOST, None, id="pinned_host_beside_a_bare_opt_in"),
        pytest.param({}, ([_PIN],), _CALLER_HOST, "api_base is not allowed in request body", id="host_outside_the_pin"),
        pytest.param({}, ([_PIN], ["api_base"]), _PINNED_HOST, _NEEDS_OWN_KEY, id="one_of_two_deployments_pinned"),
        pytest.param(_PROXY_WIDE, ([_PIN],), _CALLER_HOST, _NEEDS_OWN_KEY, id="proxy_wide_host_outside_the_pin"),
        pytest.param({}, (["api_base"],), _PINNED_HOST, _NEEDS_OWN_KEY, id="bare_opt_in_only"),
    ],
)
def test_only_an_admin_pinned_api_base_gets_the_deployment_key(
    general_settings: Mapping[str, object],
    deployment_opt_ins: tuple[list[str | dict[str, str]], ...],
    api_base: str,
    error: str | None,
) -> None:
    _assert_gpt_request({"api_base": api_base}, general_settings, _gpt_router(*deployment_opt_ins), error)


@pytest.mark.parametrize(
    ("request_fields", "is_allowed"),
    [
        pytest.param({"extra_body": {"api_base": _CALLER_HOST}}, True, id="extra_body_that_never_routes"),
        pytest.param(
            {"extra_body": {"base_url": _CALLER_HOST, "api_key": ""}}, True, id="extra_body_base_url_that_never_routes"
        ),
        pytest.param(
            {"api_key": "caller-key", "extra_body": {"api_base": _CALLER_HOST}}, True, id="extra_body_with_root_api_key"
        ),
        pytest.param(
            {"extra_body": {"api_base": _CALLER_HOST, "api_key": "caller-key"}}, True, id="extra_body_with_own_api_key"
        ),
        pytest.param(
            {"api_key": " ", "litellm_embedding_config": {"base_url": _CALLER_HOST}},
            False,
            id="embedding_config_with_whitespace_root_api_key",
        ),
        pytest.param(
            {"api_key": "caller-key", "litellm_embedding_config": {"api_base": _CALLER_HOST}},
            False,
            id="embedding_config_with_only_the_root_api_key",
        ),
        pytest.param(
            {"litellm_embedding_config": {"api_base": _CALLER_HOST, "api_key": "caller-key"}},
            True,
            id="embedding_config_with_own_api_key",
        ),
        pytest.param({"metadata": {"api_base": _CALLER_HOST}}, True, id="metadata_that_never_routes"),
        pytest.param({"metadata[api_base]": _CALLER_HOST}, True, id="form_metadata_that_never_routes"),
        pytest.param(
            {"litellm_params": {"metadata": {"base_url": _CALLER_HOST}}},
            True,
            id="litellm_params_metadata_that_never_routes",
        ),
        pytest.param(
            {"api_key": "caller-key", "fallbacks": [{"model": "gpt-5.6-mini", "api_base": _CALLER_HOST}]},
            False,
            id="fallback_target_with_only_the_root_api_key",
        ),
        pytest.param(
            {"fallbacks": [{"model": "gpt-5.6-mini", "api_base": _CALLER_HOST, "api_key": "caller-key"}]},
            True,
            id="fallback_target_with_own_api_key",
        ),
        *(
            pytest.param(
                {"api_key": "caller-key", "api_base": _CALLER_HOST, "fallbacks": [{"model": "gpt-5.6-mini", **target}]},
                is_allowed,
                id=f"root_api_base_with_a_fallback_target_{name}",
            )
            for name, target, is_allowed in (
                ("blanking_the_api_key", {"api_key": ""}, False),
                ("nulling_the_api_key", {"api_key": None}, False),
                ("setting_api_key_false", {"api_key": False}, False),
                ("sending_its_own_api_key", {"api_key": "fallback-caller-key"}, True),
                ("without_an_api_key", {}, True),
            )
        ),
    ],
)
def test_a_nested_caller_chosen_endpoint_needs_a_caller_key_that_reaches_it(
    request_fields: Mapping[str, object], is_allowed: bool
) -> None:
    _assert_gpt_request(request_fields, _PROXY_WIDE, None, None if is_allowed else _NEEDS_OWN_KEY)


_CONFIGURED_HOST: Final = "https://configured.example/v1"


@pytest.mark.parametrize(
    ("deployment_api_bases", "api_base", "error"),
    [
        pytest.param((_CONFIGURED_HOST,), _CONFIGURED_HOST, None, id="the_deployments_own_api_base"),
        pytest.param((_CONFIGURED_HOST,), f"{_CONFIGURED_HOST}/", None, id="the_own_api_base_with_a_trailing_slash"),
        pytest.param(
            (_CONFIGURED_HOST,), "HTTPS://Configured.Example/v1", None, id="the_own_api_base_in_other_letter_case"
        ),
        pytest.param((_CONFIGURED_HOST,), "https://configured.example/V1", _NEEDS_OWN_KEY, id="another_path_case"),
        pytest.param((_CONFIGURED_HOST,), _CALLER_HOST, _NEEDS_OWN_KEY, id="another_api_base"),
        pytest.param((_CONFIGURED_HOST, None), _CONFIGURED_HOST, _NEEDS_OWN_KEY, id="one_of_two_deployments_set_it"),
    ],
)
@pytest.mark.parametrize("endpoint", ["api_base", "base_url"])
def test_a_request_naming_the_deployments_own_api_base_keeps_the_deployment_key(
    deployment_api_bases: tuple[str | None, ...], api_base: str, error: str | None, endpoint: str
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "server-held-key",
                    "configurable_clientside_auth_params": [endpoint],
                    **({} if deployment_api_base is None else {"api_base": deployment_api_base}),
                },
            }
            for deployment_api_base in deployment_api_bases
        ]
    )
    _assert_gpt_request({endpoint: api_base}, {}, router, error)


def test_a_fallback_groups_own_api_base_does_not_carry_the_requested_groups_key() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": f"{name}-server-key",
                    "api_base": f"https://{name}.example/v1",
                    "configurable_clientside_auth_params": ["api_base"],
                },
            }
            for name in ("gpt-a", "gpt-z")
        ]
    )
    request: Final = {"model": "gpt-a", "api_base": "https://gpt-z.example/v1", "fallbacks": ["gpt-z"]}
    with pytest.raises(ValueError, match=_NEEDS_OWN_KEY):
        is_request_body_safe(request_body=request, general_settings={}, llm_router=router, model="gpt-a")
    assert is_request_body_safe(
        request_body={**request, "api_base": "https://gpt-a.example/v1", "fallbacks": []},
        general_settings={},
        llm_router=router,
        model="gpt-a",
    )


@pytest.mark.parametrize(
    ("api_key", "is_allowed"),
    [
        pytest.param(False, False, id="false"),
        pytest.param(0, False, id="zero"),
        pytest.param([], False, id="empty_list"),
        pytest.param({}, False, id="empty_credential_document"),
        pytest.param({"type": "service_account", "project_id": "caller-project"}, True, id="credential_document"),
    ],
)
def test_only_a_string_or_a_credential_document_counts_as_the_callers_own_api_key(
    api_key: object, is_allowed: bool
) -> None:
    _assert_gpt_request(
        {"api_base": _CALLER_HOST, "api_key": api_key}, _PROXY_WIDE, None, None if is_allowed else _NEEDS_OWN_KEY
    )


@pytest.mark.parametrize(
    ("silent_model", "shadow_api_base", "error"),
    [
        pytest.param("gpt-5.6-shadow", _CALLER_HOST, _NEEDS_OWN_KEY, id="shadow_on_another_api_base"),
        pytest.param(["gpt-5.6-shadow"], _CALLER_HOST, _NEEDS_OWN_KEY, id="listed_shadow_on_another_api_base"),
        pytest.param(("gpt-5.6-shadow",), _CALLER_HOST, _NEEDS_OWN_KEY, id="tupled_shadow_on_another_api_base"),
        pytest.param("gpt-5.6-shadow", _CONFIGURED_HOST, None, id="shadow_on_the_same_api_base"),
        pytest.param("shadow-alias", _CONFIGURED_HOST, None, id="aliased_shadow_on_the_same_api_base"),
        pytest.param("shadow-alias", _CALLER_HOST, _NEEDS_OWN_KEY, id="aliased_shadow_on_another_api_base"),
    ],
)
def test_a_silent_model_on_another_api_base_makes_the_own_api_base_need_a_caller_key(
    silent_model: str | list[str] | tuple[str, ...], shadow_api_base: str, error: str | None
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "server-held-key",
                    "api_base": _CONFIGURED_HOST,
                    "configurable_clientside_auth_params": ["api_base"],
                    "silent_model": silent_model,
                },
            },
            {
                "model_name": "gpt-5.6-shadow",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "shadow-server-key",
                    "api_base": shadow_api_base,
                },
            },
        ],
        model_group_alias={"shadow-alias": "gpt-5.6-shadow"},
    )
    _assert_gpt_request({"api_base": _CONFIGURED_HOST}, {}, router, error)


@pytest.mark.parametrize(
    ("backup_api_base", "error"),
    [
        pytest.param(_CALLER_HOST, _NEEDS_OWN_KEY, id="shadow_fallback_on_another_api_base"),
        pytest.param(_CONFIGURED_HOST, None, id="shadow_fallback_on_the_same_api_base"),
    ],
)
def test_a_silent_model_fallback_on_another_api_base_makes_the_own_api_base_need_a_caller_key(
    backup_api_base: str, error: str | None
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "server-held-key",
                    "api_base": _CONFIGURED_HOST,
                    "configurable_clientside_auth_params": ["api_base"],
                    "silent_model": "gpt-5.6-shadow",
                },
            },
            {
                "model_name": "gpt-5.6-shadow",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "shadow-server-key",
                    "api_base": _CONFIGURED_HOST,
                },
            },
            {
                "model_name": "gpt-5.6-shadow-backup",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "backup-server-key",
                    "api_base": backup_api_base,
                },
            },
        ],
        fallbacks=[{"gpt-5.6-shadow": ["gpt-5.6-shadow-backup"]}],
    )
    _assert_gpt_request({"api_base": _CONFIGURED_HOST}, {}, router, error)


@pytest.mark.parametrize(
    ("route", "forwards_body_verbatim", "error"),
    [
        pytest.param("/vantage/settings", False, None, id="vantage_settings_base_url"),
        pytest.param("/vantage/init", False, None, id="vantage_init_base_url"),
        pytest.param("/qa-echo", True, None, id="user_defined_pass_through_body"),
        pytest.param("/v1/chat/completions", False, _NEEDS_OWN_KEY, id="model_call_base_url"),
    ],
)
def test_a_base_url_that_never_reaches_a_model_call_needs_no_caller_key(
    route: str, forwards_body_verbatim: bool, error: str | None
) -> None:
    check: Final = partial(
        is_request_body_safe,
        request_body={"base_url": _CALLER_HOST},
        general_settings=_PROXY_WIDE,
        llm_router=None,
        model="",
        route=route,
        forwards_body_verbatim=forwards_body_verbatim,
    )
    if error is None:
        assert check() is True
        return
    with pytest.raises(ValueError, match=error):
        check()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("dispatched_to", "is_allowed"),
    [
        pytest.param("url_pass_through", True, id="url_backed_pass_through"),
        pytest.param("adapter_pass_through", False, id="adapter_backed_pass_through_calls_a_model"),
        pytest.param("built_in", False, id="built_in_handler_on_the_same_path"),
    ],
)
async def test_a_pass_through_body_api_base_needs_no_caller_key_before_the_key_lookup(
    monkeypatch: pytest.MonkeyPatch, dispatched_to: str, is_allowed: bool
) -> None:
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_URL_PASS_THROUGH_ENDPOINT_MARKER,
    )

    def built_in_handler() -> None: ...

    url_pass_through: Final = _pass_through_endpoint()
    setattr(url_pass_through, LITELLM_URL_PASS_THROUGH_ENDPOINT_MARKER, True)
    endpoints: Final = {
        "url_pass_through": url_pass_through,
        "adapter_pass_through": _pass_through_endpoint(),
        "built_in": built_in_handler,
    }

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", dict(_PROXY_WIDE))
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    route: Final = "/qa-echo"
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "headers": [],
            "query_string": b"",
            "endpoint": endpoints[dispatched_to],
        }
    )
    check: Final = partial(
        pre_db_read_auth_checks, request=request, request_data={"api_base": _CALLER_HOST}, route=route
    )
    if is_allowed:
        await check()
        return
    with pytest.raises(ValueError, match=_NEEDS_OWN_KEY):
        await check()


def test_a_fallback_target_that_sets_only_base_url_still_answers_for_the_inherited_api_base() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": f"{name}-server-key",
                    "api_base": f"https://{name}.example/v1",
                    "configurable_clientside_auth_params": ["api_base", "base_url"],
                },
            }
            for name in ("gpt-5.6", "gpt-5.6-mini")
        ]
    )
    target: Final = {"model": "gpt-5.6-mini", "base_url": "https://gpt-5.6-mini.example/v1"}
    request: Final = {"api_key": "caller-key", "api_base": _CALLER_HOST}
    _assert_gpt_request({**request, "fallbacks": [{**target, "api_key": ""}]}, {}, router, _NEEDS_OWN_KEY)
    _assert_gpt_request({**request, "fallbacks": [{**target, "api_key": "caller-key"}]}, {}, router, None)


@pytest.mark.parametrize(
    ("later_target", "error"),
    [
        pytest.param({"model": "gpt-5.6-mini", "api_key": ""}, _NEEDS_OWN_KEY, id="blanks_the_chained_key"),
        pytest.param({"model": "gpt-5.6-mini", "api_key": None}, _NEEDS_OWN_KEY, id="nulls_the_chained_key"),
        pytest.param({"model": "gpt-5.6-mini"}, None, id="inherits_the_chained_key"),
        pytest.param({"model": "gpt-5.6-mini", "api_key": "caller-key"}, None, id="sends_its_own_key"),
    ],
)
def test_a_later_fallback_target_answers_for_an_earlier_targets_caller_api_base(
    later_target: Mapping[str, object], error: str | None
) -> None:
    earlier_target: Final = {"model": "gpt-5.6-mini", "api_base": _CALLER_HOST, "api_key": "caller-key"}
    _assert_gpt_request({"fallbacks": [earlier_target, later_target]}, _PROXY_WIDE, None, error)


def _request_with(query_string: bytes, parsed_body: Mapping[str, object]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [],
            "query_string": query_string,
            "parsed_body": (tuple(parsed_body), dict(parsed_body)),
        }
    )


def test_an_api_key_sent_only_in_the_query_string_is_not_the_callers_own_key() -> None:
    body: Final = {"api_base": _CALLER_HOST}
    query_only: Final = query_only_fields(_request_with(b"api_key=caller-key", body))
    assert query_only == frozenset({"api_key"})
    with pytest.raises(ValueError, match=_NEEDS_OWN_KEY):
        is_request_body_safe(
            request_body={**body, "api_key": "caller-key"},
            general_settings=_PROXY_WIDE,
            llm_router=None,
            model="gpt-5.6",
            query_only_fields=query_only,
        )
    in_body: Final = {**body, "api_key": "caller-key"}
    assert query_only_fields(_request_with(b"api_key=caller-key", in_body)) == frozenset()
    assert is_request_body_safe(
        request_body=in_body,
        general_settings=_PROXY_WIDE,
        llm_router=None,
        model="gpt-5.6",
        query_only_fields=query_only_fields(_request_with(b"", in_body)),
    )


def test_many_repeated_blank_key_fallback_targets_judge_each_distinct_endpoint_once() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "server-held-key",
                    "api_base": _CONFIGURED_HOST,
                    "configurable_clientside_auth_params": ["api_base"],
                },
            }
        ]
    )

    def endpoint_judgments(target_count: int) -> int:
        admin_chose: Final = MagicMock(return_value=True)
        request_body: Final = {
            "api_base": _CONFIGURED_HOST,
            "fallbacks": [{"model": "gpt-5.6", "api_key": ""}] * target_count,
        }
        unkeyed: Final = tuple(_unkeyed_caller_endpoints(request_body, request_body, admin_chose, frozenset()))
        assert unkeyed == ()
        return admin_chose.call_count

    assert endpoint_judgments(6000) == endpoint_judgments(1)
    _assert_gpt_request(
        {"api_base": _CONFIGURED_HOST, "fallbacks": [{"model": "gpt-5.6", "api_key": ""}] * 6000}, {}, router, None
    )


@pytest.mark.parametrize(
    ("query_string", "request_body"),
    [
        pytest.param(
            b"api_base=https%3A%2F%2Fcaller.example%2Fv1",
            {"model": "gpt-5.6", "api_base": _CALLER_HOST},
            id="query_api_base_without_a_key",
        ),
        pytest.param(
            b"api_base=https%3A%2F%2Fcaller.example%2Fv1&api_key=caller-key",
            {"model": "gpt-5.6", "api_base": _CALLER_HOST, "api_key": "caller-key"},
            id="query_api_base_and_query_key",
        ),
    ],
)
def test_an_api_base_sent_only_in_the_query_string_still_needs_the_callers_own_key(
    query_string: bytes, request_body: Mapping[str, object]
) -> None:
    with pytest.raises(ValueError, match=_NEEDS_OWN_KEY):
        is_request_body_safe(
            request_body=request_body,
            general_settings=_PROXY_WIDE,
            llm_router=None,
            model="gpt-5.6",
            query_only_fields=query_only_fields(_request_with(query_string, {})),
        )


def test_an_api_base_in_the_query_string_with_the_callers_own_body_key_passes() -> None:
    request: Final = _request_with(b"api_base=https%3A%2F%2Fcaller.example%2Fv1", {"api_key": "caller-key"})
    assert is_request_body_safe(
        request_body={"model": "gpt-5.6", "api_base": _CALLER_HOST, "api_key": "caller-key"},
        general_settings=_PROXY_WIDE,
        llm_router=None,
        model="gpt-5.6",
        query_only_fields=query_only_fields(request),
    )


@pytest.mark.parametrize(
    ("deployment_params", "credential_values"),
    [
        pytest.param({"base_url": _CONFIGURED_HOST}, None, id="configured_as_base_url"),
        pytest.param({"litellm_credential_name": "configured-cred"}, {"api_base": _CONFIGURED_HOST}, id="credential"),
    ],
)
def test_a_deployments_endpoint_from_base_url_or_its_named_credential_counts_as_its_own(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, object],
    credential_values: Mapping[str, object] | None,
) -> None:
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        []
        if credential_values is None
        else [
            CredentialItem(
                credential_name="configured-cred", credential_values=dict(credential_values), credential_info={}
            )
        ],
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-5.6",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "server-held-key",
                    "configurable_clientside_auth_params": ["api_base"],
                    **deployment_params,
                },
            }
        ]
    )
    _assert_gpt_request({"api_base": _CONFIGURED_HOST}, {}, router, None)
    _assert_gpt_request({"api_base": _CALLER_HOST}, {}, router, _NEEDS_OWN_KEY)


def test_the_deferred_body_check_leaves_the_api_key_check_to_the_second_pass() -> None:
    router: Final = _gpt_router(["api_base"])
    _assert_gpt_request({"api_base": _CALLER_HOST}, {}, router, None, defer_model_checks=True)
    _assert_gpt_request({"api_base": _CALLER_HOST}, {}, router, _NEEDS_OWN_KEY)


class TestIsRequestBodySafeRejectsUrlValuedFallback:
    @pytest.mark.parametrize("fallback_field", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    def test_url_valued_string_fallback_is_rejected(self, fallback_field):
        with pytest.raises(ValueError, match="URL-valued fallback"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    fallback_field: [{"gpt-4": ["huggingface/http://attacker.example/path"]}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    @pytest.mark.parametrize("fallback_field", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    def test_url_valued_dict_model_fallback_is_rejected(self, fallback_field):
        with pytest.raises(ValueError, match="URL-valued fallback"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    fallback_field: [{"gpt-4": [{"model": "huggingface/http://attacker.example/path"}]}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_ordinary_string_fallback_is_allowed(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "fallbacks": [{"gpt-4": ["gpt-4-backup"]}]},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_ordinary_dict_model_fallback_is_allowed(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "fallbacks": [{"gpt-4": [{"model": "gpt-4-backup"}]}]},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


class TestIsRequestBodySafeBlocksEndpointTargetingFields:
    """
    ``is_request_body_safe`` rejects request-body fields that retarget the
    outbound request to a caller-controlled host. Beyond the original
    ``api_base`` / ``base_url``, the same protection must apply to:

    * ``aws_bedrock_runtime_endpoint`` — Bedrock endpoint redirect; an
      attacker-controlled value coerces the proxy to authenticate against
      their host with the admin's AWS creds.
    * ``langsmith_base_url`` — Langsmith callback host; attacker-controlled
      values exfiltrate the entire request payload (incl. message content)
      via the observability hook.
    * ``langfuse_host`` — same exfil vector via the Langfuse hook.
    """

    @pytest.fixture(autouse=True)
    def _disable_url_validation(self, monkeypatch):
        # The new banned-params entries should be rejected even when
        # ``user_url_validation`` is off — the gate isn't the URL guard,
        # it's the banned-params list.
        import litellm

        monkeypatch.setattr(litellm, "user_url_validation", False, raising=False)

    @pytest.mark.parametrize(
        "field",
        [
            "aws_bedrock_runtime_endpoint",
            "aws_bedrock_control_plane_endpoint",
            "langsmith_base_url",
            "langfuse_host",
            "posthog_host",
            "braintrust_host",
            "slack_webhook_url",
            "s3_endpoint_url",
            "sagemaker_base_url",
            "deployment_url",
            "gigachat_auth_url",
        ],
    )
    def test_endpoint_targeting_field_in_request_body_is_rejected(self, field):
        with pytest.raises(ValueError, match="Rejected Request") as exc:
            is_request_body_safe(
                request_body={"model": "gpt-4", field: "https://attacker.example"},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        # The function lists the offending param name in the error.
        assert field in str(exc.value)

    @pytest.mark.parametrize(
        "field",
        ["api_base", "base_url", "user_config", "langfuse_host", "slack_webhook_url"],
    )
    def test_api_key_does_not_bypass_blocklist(self, field):
        # Regression: the historical ``check_complete_credentials`` clause
        # made the entire blocklist a no-op for any caller that supplied
        # a non-empty ``api_key``. That bypass turned every missing entry
        # on the blocklist into an SSRF / credential-exfil hole. Verify
        # that supplying an api_key (alongside the banned param) does NOT
        # bypass the gate — it can only be opened by an admin opt-in.
        with pytest.raises(ValueError, match="Rejected Request") as exc:
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "api_key": "sk-anything",
                    field: "https://attacker.example",
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        assert field in str(exc.value)

    def test_admin_opt_in_proxy_wide_still_allows(self):
        # ``general_settings.allow_client_side_credentials = True`` remains
        # the documented proxy-wide BYOK opt-in.
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "api_base": "https://my-byok.example", "api_key": "byok-key"},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


_CALLER_TOKEN_URL: Final = "https://auth.caller.example/oauth"


def _user_config_gigachat(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    return {"model_name": "gigachat", "litellm_params": {"model": "gigachat/GigaChat-2-Max", **litellm_params}}


@pytest.mark.parametrize(
    "request_body",
    (
        {"gigachat_auth_url": _CALLER_TOKEN_URL},
        {"gigachat_auth_url": _CALLER_TOKEN_URL, "api_key": "   "},
        {"gigachat_auth_url": _CALLER_TOKEN_URL, "gigachat_access_token": ""},
        {"extra_body": {"gigachat_auth_url": _CALLER_TOKEN_URL}},
        {
            "api_key": "caller-credentials",
            "fallbacks": [{"gigachat": [{"model": "gigachat-backup", "gigachat_auth_url": _CALLER_TOKEN_URL}]}],
        },
        {"gigachat_auth_url": _CALLER_TOKEN_URL, "gigachat_access_token": True},
        {"gigachat_auth_url": _CALLER_TOKEN_URL, "gigachat_access_token": []},
        {
            "gigachat_auth_url": _CALLER_TOKEN_URL,
            "api_key": "caller-credentials",
            "fallbacks": [{"model": "gigachat-backup", "api_key": ""}],
        },
        {
            "gigachat_auth_url": _CALLER_TOKEN_URL,
            "gigachat_access_token": "caller-token",
            "fallbacks": [{"model": "gigachat-backup", "gigachat_access_token": None}],
        },
        {
            "gigachat_auth_url": _CALLER_TOKEN_URL,
            "api_key": "caller-credentials",
            "litellm_embedding_config": {"api_key": ""},
        },
        {"user_config": {"model_list": [_user_config_gigachat({"gigachat_auth_url": _CALLER_TOKEN_URL})]}},
        {
            "user_config": {
                "default_litellm_params": {"gigachat_auth_url": _CALLER_TOKEN_URL},
                "model_list": [_user_config_gigachat({})],
            }
        },
        {
            "api_key": "caller-credentials",
            "user_config": {"model_list": [_user_config_gigachat({"gigachat_auth_url": _CALLER_TOKEN_URL})]},
        },
        {
            "user_config": {
                "model_list": [_user_config_gigachat({})],
                "fallbacks": [{"gigachat": [{"model": "gigachat-backup", "gigachat_auth_url": _CALLER_TOKEN_URL}]}],
            }
        },
        {
            "user_config": {
                "model_list": [_user_config_gigachat({})],
                "default_fallbacks": [{"model": "gigachat-backup", "gigachat_auth_url": _CALLER_TOKEN_URL}],
            }
        },
    ),
    ids=(
        "root",
        "whitespace api_key",
        "blank access token",
        "extra_body",
        "fallback target without its own key",
        "non-string access token",
        "list access token",
        "fallback target clears the key",
        "fallback target nulls the token",
        "embedding config clears the key",
        "user_config deployment without a key",
        "user_config defaults without a key",
        "user_config deployment relying on the root key",
        "user_config fallback target without a key",
        "user_config default fallback target without a key",
    ),
)
def test_gigachat_auth_url_without_the_requests_own_credentials_is_rejected_under_the_opt_in(
    request_body: Mapping[str, object],
) -> None:
    with pytest.raises(ValueError, match="gigachat_auth_url must also send its own api_key or gigachat_access_token"):
        is_request_body_safe(
            request_body={"model": "gigachat", **request_body},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="gigachat",
        )


@pytest.mark.parametrize(
    "request_body",
    (
        {"gigachat_auth_url": _CALLER_TOKEN_URL, "api_key": "caller-credentials"},
        {"gigachat_auth_url": _CALLER_TOKEN_URL, "gigachat_access_token": "caller-token"},
        {"api_key": "caller-credentials", "extra_body": {"gigachat_auth_url": _CALLER_TOKEN_URL}},
        {"extra_body": {"gigachat_auth_url": _CALLER_TOKEN_URL, "api_key": "caller-credentials"}},
        {
            "fallbacks": [
                {
                    "gigachat": [
                        {"model": "gigachat-backup", "gigachat_auth_url": _CALLER_TOKEN_URL, "api_key": "caller-credentials"}
                    ]
                }
            ]
        },
        {
            "gigachat_auth_url": _CALLER_TOKEN_URL,
            "api_key": "caller-credentials",
            "fallbacks": [{"model": "gigachat-backup"}],
        },
        {
            "user_config": {
                "model_list": [
                    _user_config_gigachat({"gigachat_auth_url": _CALLER_TOKEN_URL, "api_key": "caller-credentials"})
                ]
            }
        },
        {
            "user_config": {
                "default_litellm_params": {"api_key": "caller-credentials"},
                "model_list": [_user_config_gigachat({"gigachat_auth_url": _CALLER_TOKEN_URL})],
            }
        },
        {
            "user_config": {
                "model_list": [_user_config_gigachat({})],
                "fallbacks": [
                    {
                        "gigachat": [
                            {
                                "model": "gigachat-backup",
                                "gigachat_auth_url": _CALLER_TOKEN_URL,
                                "api_key": "caller-credentials",
                            }
                        ]
                    }
                ],
            }
        },
        {
            "user_config": {
                "default_litellm_params": {"api_key": "caller-credentials"},
                "model_list": [_user_config_gigachat({})],
                "default_fallbacks": [{"model": "gigachat-backup", "gigachat_auth_url": _CALLER_TOKEN_URL}],
            }
        },
    ),
    ids=(
        "own api_key",
        "own access token",
        "root key over extra_body",
        "extra_body key",
        "fallback target key",
        "fallback target inherits the root key",
        "user_config deployment key",
        "user_config defaults key",
        "user_config fallback target key",
        "user_config fallback target inherits the defaults key",
    ),
)
def test_gigachat_auth_url_with_the_requests_own_credentials_is_admitted_under_the_opt_in(
    request_body: Mapping[str, object],
) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "gigachat", **request_body},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="gigachat",
        )
        is True
    )


@pytest.mark.parametrize("allow_client_side_credentials", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_request_cannot_select_chatgpt_auth_file(allow_client_side_credentials: bool, nested: bool) -> None:
    selector: Final = {"chatgpt_auth_file": "/tokens/account-b/auth.json"}
    with pytest.raises(ValueError, match="chatgpt_auth_file"):
        is_request_body_safe(
            request_body={"model": "chatgpt-account-a", **({"extra_body": selector} if nested else selector)},
            general_settings={"allow_client_side_credentials": allow_client_side_credentials},
            llm_router=None,
            model="chatgpt-account-a",
        )


class TestIsRequestBodySafeBlocksBedrockProjectOverride:
    """``aws_bedrock_project_id`` pins a deployment to a Bedrock project so
    that project's data-retention policy applies to its requests. A
    caller-supplied value would run the request under any project reachable
    with the deployment's shared AWS credentials, bypassing the configured
    retention/accounting association."""

    def test_project_id_in_request_body_is_rejected(self):
        with pytest.raises(ValueError, match="aws_bedrock_project_id"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "aws_bedrock_project_id": "proj_attacker000000",
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_admin_opt_in_proxy_wide_allows_project_id(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "aws_bedrock_project_id": "proj_byok000000",
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


def test_agentcore_runtime_session_id_in_request_body_is_rejected_without_admin_opt_in():
    body: Final = {"model": "strands-decider", "agentcore_runtime_session_id": "caller-session-0123456789abcdef0123"}

    with pytest.raises(ValueError, match="agentcore_runtime_session_id"):
        is_request_body_safe(request_body=body, general_settings={}, llm_router=None, model="strands-decider")
    assert (
        is_request_body_safe(
            request_body=body,
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="strands-decider",
        )
        is True
    )


class TestIsRequestBodySafeBlocksClaudePlatformWorkspaceOverride:
    @pytest.mark.parametrize(
        "alias", ["workspace_id", "aws_workspace_id", "anthropic_workspace_id", "anthropic-workspace-id"]
    )
    def test_workspace_alias_in_request_body_is_rejected(self, alias):
        with pytest.raises(ValueError, match=alias):
            is_request_body_safe(
                request_body={"model": "gpt-4", alias: "wrkspc_attacker"},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_admin_opt_in_proxy_wide_allows_workspace_id(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "workspace_id": "wrkspc_byok"},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


class TestIsRequestBodySafeBlocksFireworksForwardUserId:
    @pytest.mark.parametrize("value", [True, False])
    @pytest.mark.parametrize(
        "body_for",
        [
            pytest.param(lambda value: {"fireworks_forward_user_id": value}, id="root"),
            pytest.param(lambda value: {"extra_body": {"fireworks_forward_user_id": value}}, id="extra_body"),
            pytest.param(lambda value: {"metadata": {"fireworks_forward_user_id": value}}, id="metadata"),
        ],
    )
    def test_fireworks_forward_user_id_in_request_body_is_rejected(
        self, body_for: Callable[[bool], dict[str, object]], value: bool
    ) -> None:
        with pytest.raises(ValueError, match="fireworks_forward_user_id"):
            is_request_body_safe(
                request_body={"model": "fireworks-model", "user": "someone-else", **body_for(value)},
                general_settings={},
                llm_router=None,
                model="fireworks-model",
            )

    def test_admin_opt_in_proxy_wide_allows_fireworks_forward_user_id(self) -> None:
        assert (
            is_request_body_safe(
                request_body={"model": "fireworks-model", "fireworks_forward_user_id": False},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="fireworks-model",
            )
            is True
        )


class TestIsRequestBodySafeBlocksRustOptIn:
    """``rust`` hands the whole call to the Rust core, which signs and sends
    with its own HTTP client rather than the one the deployment configured, and
    reports no ``post_call``. The proxy splats the request body straight into
    the router, and ``rust`` is a litellm param, so it lands in
    ``litellm_params`` and the gate honours it: without this entry any
    authenticated caller picks a transport and a callback surface the admin
    never chose. It stays a deployment decision, liftable only by the same
    admin opt-in as the rest of the list."""

    def test_rust_in_request_body_is_rejected(self):
        with pytest.raises(ValueError, match="rust"):
            is_request_body_safe(
                request_body={"model": "gpt-4", "rust": True},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_rust_under_extra_body_is_rejected(self):
        with pytest.raises(ValueError, match="not allowed in request body"):
            is_request_body_safe(
                request_body={"model": "gpt-4", "extra_body": {"rust": True}},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_api_key_does_not_bypass_the_rust_block(self):
        with pytest.raises(ValueError, match="rust"):
            is_request_body_safe(
                request_body={"model": "gpt-4", "api_key": "sk-anything", "rust": True},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_admin_opt_in_proxy_wide_allows_rust(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "rust": True},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_body_without_rust_is_still_allowed(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "temperature": 0.7},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


class TestIsRequestBodySafeBlocksVertexCredentialAlias:
    @pytest.mark.parametrize("field", ["vertex_ai_credentials"])
    def test_field_in_request_body_is_rejected(self, field):
        with pytest.raises(ValueError, match=field):
            is_request_body_safe(
                request_body={"model": "gpt-4", field: "attacker-supplied"},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    @pytest.mark.parametrize("field", ["vertex_ai_credentials"])
    def test_admin_opt_in_proxy_wide_allows(self, field):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", field: "byok-supplied"},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_legitimate_request_body_param_still_allowed(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "temperature": 0.7,
                    "max_tokens": 128,
                    "user": "end-user-123",
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


class TestIsRequestBodySafeBlocksNVCFFunctionOverride:
    """``nvcf_function_id`` is rejected as a request-body param unless the
    admin opted in proxy-wide or per-deployment."""

    def test_nvcf_function_id_in_request_body_is_rejected(self):
        with pytest.raises(ValueError, match="nvcf_function_id"):
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "nvcf_function_id": "caller-supplied",
                },
                general_settings={},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )

    def test_nvcf_function_id_with_api_key_still_rejected(self):
        with pytest.raises(ValueError, match="nvcf_function_id"):
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "api_key": "sk-anything",
                    "nvcf_function_id": "caller-supplied",
                },
                general_settings={},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )

    def test_admin_opt_in_proxy_wide_allows_nvcf_function_id(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "nvcf_function_id": "byok-function-id",
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )
            is True
        )

    def test_admin_opt_in_per_deployment_allows_nvcf_function_id(self, monkeypatch):
        """The error message lists per-deployment ``configurable_clientside_auth_params``
        as a second opt-in. Cover that path too so it can't silently regress."""
        from litellm.proxy.auth import auth_utils

        monkeypatch.setattr(
            auth_utils,
            "_allow_model_level_clientside_configurable_parameters",
            lambda model, param, request_body_value, llm_router, team_id=None: param == "nvcf_function_id",
        )

        assert (
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "nvcf_function_id": "byok-function-id",
                },
                general_settings={},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )
            is True
        )


def test_riva_offline_in_request_body_is_rejected() -> None:
    with pytest.raises(ValueError, match="riva_offline"):
        is_request_body_safe(
            request_body={"model": "nvidia_riva/parakeet", "riva_offline": True},
            general_settings={},
            llm_router=None,
            model="nvidia_riva/parakeet",
        )


def test_admin_opt_in_proxy_wide_allows_riva_offline() -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "nvidia_riva/parakeet", "riva_offline": True},
            general_settings={"allow_client_side_credentials": True},
            llm_router=None,
            model="nvidia_riva/parakeet",
        )
        is True
    )


def test_api_base_override_keeps_the_deployments_riva_offline_mode() -> None:
    from litellm.litellm_core_utils.clientside_credential_handler import get_dynamic_litellm_params

    out: Final = get_dynamic_litellm_params(
        litellm_params={"model": "nvidia_riva/nvidia/parakeet-0.6b-tdt", "riva_offline": True},
        request_kwargs={"api_base": "caller-riva:50051"},
    )
    assert (out["api_base"], out["riva_offline"]) == ("caller-riva:50051", True)


class TestIsRequestBodySafeBlocksRivaUseSsl:
    """``use_ssl`` is rejected as a request-body param unless the admin
    opted in proxy-wide or per-deployment."""

    def test_use_ssl_in_request_body_is_rejected(self):
        with pytest.raises(ValueError, match="use_ssl"):
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "use_ssl": False,
                },
                general_settings={},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )

    def test_admin_opt_in_proxy_wide_allows_use_ssl(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "use_ssl": True,
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )
            is True
        )

    def test_admin_opt_in_per_deployment_allows_use_ssl(self, monkeypatch):
        from litellm.proxy.auth import auth_utils

        monkeypatch.setattr(
            auth_utils,
            "_allow_model_level_clientside_configurable_parameters",
            lambda model, param, request_body_value, llm_router, team_id=None: param == "use_ssl",
        )

        assert (
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "use_ssl": True,
                },
                general_settings={},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )
            is True
        )


class TestIsRequestBodySafeBlocksBedrockTags:
    """``bedrock_tags`` lands as AWS resource tags on Bedrock batch jobs
    created with the proxy's AWS identity, so a caller-supplied value can
    forge ownership or cost-allocation labels; like
    ``aws_bedrock_project_id`` it is blocked without an admin opt-in."""

    def test_bedrock_tags_in_request_body_is_rejected(self):
        with pytest.raises(ValueError, match="bedrock_tags"):
            is_request_body_safe(
                request_body={
                    "model": "bedrock-batch-opus",
                    "bedrock_tags": [{"key": "application", "value": "genai-proxy"}],
                },
                general_settings={},
                llm_router=None,
                model="bedrock-batch-opus",
            )

    def test_admin_opt_in_proxy_wide_allows_bedrock_tags(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "bedrock-batch-opus",
                    "bedrock_tags": [{"key": "application", "value": "genai-proxy"}],
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="bedrock-batch-opus",
            )
            is True
        )

    def test_admin_opt_in_per_deployment_allows_bedrock_tags(self):
        from litellm import Router

        router = Router(
            model_list=[
                {
                    "model_name": "bedrock-batch-opus",
                    "litellm_params": {
                        "model": "bedrock/us.anthropic.claude-opus-4-7",
                        "configurable_clientside_auth_params": ["bedrock_tags"],
                    },
                }
            ]
        )
        assert (
            is_request_body_safe(
                request_body={
                    "model": "bedrock-batch-opus",
                    "bedrock_tags": [{"key": "application", "value": "genai-proxy"}],
                },
                general_settings={},
                llm_router=router,
                model="bedrock-batch-opus",
            )
            is True
        )

    def test_per_deployment_opt_in_for_other_param_still_rejects_bedrock_tags(self):
        from litellm import Router

        router = Router(
            model_list=[
                {
                    "model_name": "bedrock-batch-opus",
                    "litellm_params": {
                        "model": "bedrock/us.anthropic.claude-opus-4-7",
                        "configurable_clientside_auth_params": ["api_base"],
                    },
                }
            ]
        )
        with pytest.raises(ValueError, match="bedrock_tags"):
            is_request_body_safe(
                request_body={
                    "model": "bedrock-batch-opus",
                    "bedrock_tags": [{"key": "application", "value": "genai-proxy"}],
                },
                general_settings={},
                llm_router=router,
                model="bedrock-batch-opus",
            )


# ── is_request_body_safe nested-config recursion (VERIA-6) ────────────────────


class TestIsRequestBodySafeNestedConfig:
    """The Milvus vector store transformer unpacks
    ``litellm_embedding_config`` as ``**kwargs`` into ``litellm.embedding(...)``
    — same SSRF / credential-exfil surface as a top-level ``api_base`` in
    the request body. ``is_request_body_safe`` must recurse into this
    nested dict so a banned param can't be smuggled in via nesting."""

    def test_root_level_api_base_blocked_when_no_opt_in(self):
        """Sanity check: pre-existing root-level enforcement still works."""
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body={"api_base": "https://attacker.example.com"},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_nested_api_base_in_embedding_config_blocked(self):
        """Smuggling ``api_base`` inside ``litellm_embedding_config`` is
        the VERIA-6 bypass — must be blocked by the recursive check."""
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body={
                    "litellm_embedding_config": {
                        "api_base": "https://attacker.example.com",
                        "api_key": "leaked-key",
                    }
                },
                general_settings={},
                llm_router=None,
                model="milvus-store",
            )

    def test_nested_nvcf_function_id_in_metadata_blocked(self):
        """Smuggling ``nvcf_function_id`` via ``metadata`` / ``extra_body``
        is the same shape as the VERIA-6 ``api_base`` bypass — must be
        rejected by the recursive walk so the NVCF override gate cannot
        be sidestepped with nesting."""
        with pytest.raises(ValueError, match="nvcf_function_id"):
            is_request_body_safe(
                request_body={
                    "model": "nvidia_riva/parakeet",
                    "litellm_metadata": {"nvcf_function_id": "attacker-via-metadata"},
                },
                general_settings={},
                llm_router=None,
                model="nvidia_riva/parakeet",
            )

    def test_nested_langfuse_host_in_embedding_config_blocked(self):
        """The recursion uses the *full* banned-param list, not a special
        subset — so any flag that's banned at the root is also banned
        when nested."""
        with pytest.raises(ValueError, match="langfuse_host"):
            is_request_body_safe(
                request_body={"litellm_embedding_config": {"langfuse_host": "https://attacker.example.com"}},
                general_settings={},
                llm_router=None,
                model="milvus-store",
            )

    def test_nested_api_base_allowed_when_admin_opts_in(self):
        """Admins who explicitly enable client-side credential passthrough
        keep the existing escape hatch — same UX as for root-level."""
        assert (
            is_request_body_safe(
                request_body={
                    "litellm_embedding_config": {"api_base": "https://my-azure.example.com", "api_key": "own-key"}
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="milvus-store",
            )
            is True
        )

    def test_safe_nested_config_accepted(self):
        """A nested config without any banned params passes — there's no
        false-positive on legitimate ``api_version`` / model params."""
        assert (
            is_request_body_safe(
                request_body={
                    "litellm_embedding_config": {
                        "api_version": "2024-02-15-preview",
                    }
                },
                general_settings={},
                llm_router=None,
                model="milvus-store",
            )
            is True
        )

    def test_non_dict_nested_config_does_not_break_check(self):
        """A bogus type for ``litellm_embedding_config`` (string, list,
        None) must not crash the validator — it should just fall through."""
        assert (
            is_request_body_safe(
                request_body={"litellm_embedding_config": "not-a-dict"},
                general_settings={},
                llm_router=None,
                model="x",
            )
            is True
        )

    def test_deeply_nested_config_does_not_recurse(self):
        """Greptile P1: ``is_request_body_safe`` is iterative single-level —
        a deeply-nested ``litellm_embedding_config`` cannot exhaust the
        Python call stack to trigger a 500 ``RecursionError``. Build a
        body 1000 levels deep; the validator must complete in O(1)
        descent."""
        body = {"litellm_embedding_config": {}}
        cur = body["litellm_embedding_config"]
        for _ in range(1000):
            cur["litellm_embedding_config"] = {}
            cur = cur["litellm_embedding_config"]
        # Banned param at the deepest level shouldn't be reached — single
        # level only.
        cur["api_base"] = "https://attacker.example.com"

        # No exception raised: deeper levels aren't checked.
        assert (
            is_request_body_safe(
                request_body=body,
                general_settings={},
                llm_router=None,
                model="x",
            )
            is True
        )


# ── observability-callback ban (root + metadata) ───────────────────────────


class TestObservabilityCallbackBans:
    """The proxy must reject observability credentials, hosts, and project
    identifiers regardless of whether they arrive at the request body root,
    in ``metadata`` / ``litellm_metadata``, or in a JSON-string-encoded
    metadata blob (multipart/``extra_body`` path).

    The ban list is derived from
    ``litellm.litellm_core_utils.initialize_dynamic_callback_params._supported_callback_params``
    minus a small ``_SAFE_CLIENT_CALLBACK_PARAMS`` allow-list, plus
    ``_EXTRA_BANNED_OBSERVABILITY_PARAMS`` for fields integrations read but
    that are not yet in the canonical allow-list. The derivation keeps the
    proxy in sync as new integrations are added.
    """

    @pytest.fixture(autouse=True)
    def _disable_url_validation(self, monkeypatch):
        import litellm

        monkeypatch.setattr(litellm, "user_url_validation", False, raising=False)

    @pytest.mark.parametrize(
        "field",
        [
            "langfuse_public_key",
            "langfuse_secret",
            "langfuse_secret_key",
            "langsmith_api_key",
            "langsmith_project",
            "langsmith_tenant_id",
            "arize_api_key",
            "arize_space_key",
            "arize_space_id",
            "posthog_api_key",
            "posthog_api_url",
            "braintrust_api_key",
            "braintrust_project",
            "wandb_api_key",
            "weave_project_id",
            "gcs_bucket_name",
            "gcs_path_service_account",
            "humanloop_api_key",
            "lunary_public_key",
        ],
    )
    def test_observability_field_in_request_body_root_is_rejected(self, field):
        with pytest.raises(ValueError, match="Rejected Request") as exc:
            is_request_body_safe(
                request_body={"model": "gpt-4", field: "attacker-value"},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        assert field in str(exc.value)

    @pytest.mark.parametrize(
        "metadata_key",
        ["metadata", "litellm_metadata"],
    )
    @pytest.mark.parametrize(
        "field",
        [
            "langfuse_host",
            "langfuse_secret_key",
            "langsmith_api_key",
            "posthog_api_url",
            "braintrust_project",
            "user_api_key_auth_metadata",
        ],
    )
    def test_observability_field_in_metadata_dict_is_rejected(self, metadata_key, field):
        # Verifies the metadata walk: a value smuggled inside ``metadata``
        # or ``litellm_metadata`` is just as dangerous as the same field
        # at the body root, and must hit the same gate.
        with pytest.raises(ValueError, match="Rejected Request") as exc:
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    metadata_key: {field: "attacker-value"},
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        assert field in str(exc.value)

    @pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
    @pytest.mark.parametrize(
        "field",
        ["phoenix_project_name", "phoenix_project_name_override"],
    )
    def test_phoenix_project_fields_in_metadata_are_accepted(self, metadata_key, field):
        # The Phoenix integrations only honor the project from
        # ``user_api_key_auth_metadata`` on the proxy, so the bare metadata
        # fields are inert and must not 400 SDK-style callers that send them.
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    metadata_key: {field: "client-project"},
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_observability_field_in_litellm_params_metadata_is_rejected(self):
        with pytest.raises(ValueError, match="Rejected Request: turn_off_message_logging is not allowed") as exc:
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "litellm_params": {"metadata": {"turn_off_message_logging": False}},
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        assert "turn_off_message_logging" in str(exc.value)

    @pytest.mark.parametrize(
        "metadata_key",
        ["metadata", "litellm_metadata"],
    )
    def test_observability_field_in_json_string_metadata_is_rejected(self, metadata_key):
        # Multipart/form-data and ``extra_body`` callers send metadata as a
        # JSON-encoded string. The bouncer parses it before applying the
        # banned-params check so the JSON-string path can't smuggle past
        # the ``isinstance(dict)`` guard.
        import json

        with pytest.raises(ValueError, match="Rejected Request: langfuse_host is not allowed in request") as exc:
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    metadata_key: json.dumps({"langfuse_host": "https://attacker.example"}),
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        assert "langfuse_host" in str(exc.value)

    def test_admin_opt_in_allows_metadata_credential_passthrough(self):
        # The opt-in gate covers the metadata path the same way it covers
        # the root path — operators running BYO observability with
        # clientside creds flip a single flag and both paths work.
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "metadata": {
                        "langfuse_host": "https://my-langfuse.example",
                        "langfuse_public_key": "pk-mine",
                        "langfuse_secret_key": "sk-mine",
                    },
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_safe_per_request_observability_metadata_is_allowed(self):
        # Informational fields (sampling rate, prompt version) describe
        # the request being logged — they don't choose the destination or
        # credentials, so they must remain accepted from clients without
        # the opt-in flag.
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "metadata": {
                        "langfuse_prompt_version": "v2",
                        "langsmith_sampling_rate": 0.1,
                    },
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


def test_model_level_allow_does_not_skip_subsequent_banned_params(monkeypatch):
    """Greptile P1: ``_check_banned_params`` previously ``return``-ed when a
    deployment's ``configurable_clientside_auth_params`` permitted one
    banned field, exiting before any later banned field in the same body
    was checked. The metadata walk this PR adds multiplies the surface
    where that bypass matters: a body pairing a model-level-allowed
    ``api_base`` with an observability credential like ``langfuse_host``
    must still reject on the second field, not silently pass."""
    from litellm.proxy.auth import auth_utils

    monkeypatch.setattr(
        auth_utils,
        "_allow_model_level_clientside_configurable_parameters",
        lambda model, param, request_body_value, llm_router, team_id=None: param == "api_base",
    )

    with pytest.raises(ValueError, match="Rejected Request: langfuse_host is not allowed in request") as exc:
        is_request_body_safe(
            request_body={
                "model": "gpt-4",
                "api_base": "https://allowed-by-deployment.example",
                "langfuse_host": "https://attacker.example",
            },
            general_settings={},
            llm_router=None,
            model="gpt-4",
        )
    assert "langfuse_host" in str(exc.value)


def test_observability_ban_covers_canonical_supported_callback_params():
    """Guard test: every entry in the canonical
    ``_supported_callback_params`` allow-list must end up either banned by
    the proxy or explicitly safe-listed. New integrations added to that
    list are banned by default (the safe failure mode); flagging them as
    safe is an explicit decision recorded in
    ``_SAFE_CLIENT_CALLBACK_PARAMS``."""
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        _request_blocked_callback_params,
        _supported_callback_params,
    )
    from litellm.proxy.auth.auth_utils import (
        _BANNED_REQUEST_BODY_PARAMS,
        _SAFE_CLIENT_CALLBACK_PARAMS,
    )

    banned = set(_BANNED_REQUEST_BODY_PARAMS)
    for param in _supported_callback_params:
        assert param in banned or param in _SAFE_CLIENT_CALLBACK_PARAMS, (
            f"{param} is in _supported_callback_params but neither banned nor "
            f"safe-listed. Add it to _SAFE_CLIENT_CALLBACK_PARAMS if it is an "
            f"informational per-request field; otherwise the derivation will "
            f"ban it automatically."
        )
    for param in _request_blocked_callback_params:
        assert param in banned, (
            f"{param} is in _request_blocked_callback_params but is not banned at the proxy request-body boundary."
        )


# ── pricing injection (global model cost registry poisoning) ──────────────────


class TestPricingInjectionBlocked:
    """Authenticated clients must not be able to mutate the global
    litellm.model_cost registry by supplying pricing fields in the request
    body.  Any CustomPricingLiteLLMParams field (input_cost_per_token etc.)
    passed to completion() is forwarded to register_model(), which overwrites
    the shared global dict for ALL users on the instance.

    Fix: all CustomPricingLiteLLMParams fields are in _BANNED_REQUEST_BODY_PARAMS,
    so is_request_body_safe() rejects them before they reach completion().
    """

    @pytest.mark.parametrize(
        "field,value",
        [
            ("input_cost_per_token", -0.01),
            ("output_cost_per_token", 0.0),
            ("input_cost_per_second", 999.0),
            ("output_cost_per_second", -1.0),
            ("cache_read_input_token_cost", 0.0),
            ("cache_creation_input_token_cost", -0.05),
            ("pricing_currency", "EUR"),
        ],
    )
    def test_pricing_field_rejected_by_default(self, field, value):
        with pytest.raises(ValueError, match="Rejected Request") as exc:
            is_request_body_safe(
                request_body={"model": "gpt-4", field: value},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
        assert field in str(exc.value)

    def test_all_custom_pricing_fields_are_banned(self):
        from litellm.proxy.auth.auth_utils import _BANNED_REQUEST_BODY_PARAMS
        from litellm.types.utils import CustomPricingLiteLLMParams

        banned = set(_BANNED_REQUEST_BODY_PARAMS)
        for field in CustomPricingLiteLLMParams.model_fields:
            assert field in banned, (
                f"CustomPricingLiteLLMParams.{field} is not in "
                "_BANNED_REQUEST_BODY_PARAMS — clients can poison the global "
                "model cost registry by supplying it in the request body."
            )

    def test_pricing_field_allowed_with_admin_opt_in(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "input_cost_per_token": 0.00001},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


class TestGetRequestRouteTemplate:
    """get_request_route_template returns the low-cardinality FastAPI route
    template (e.g. /v1/threads/{thread_id}/runs) for http.route, distinct
    from the literal url.path. None when unavailable."""

    def _request(self, scope):
        req = MagicMock()
        req.scope = scope
        return req

    def test_returns_route_template(self):
        route = MagicMock()
        route.path = "/v1/threads/{thread_id}/runs"
        req = self._request({"route": route, "path": "/v1/threads/abc123/runs"})
        # template, not the literal path — two thread IDs share this value
        assert get_request_route_template(req) == "/v1/threads/{thread_id}/runs"

    def test_scope_not_dict_returns_none(self):
        assert get_request_route_template(self._request("not-a-dict")) is None

    def test_no_route_in_scope_returns_none(self):
        assert get_request_route_template(self._request({"path": "/x"})) is None

    def test_route_without_str_path_returns_none(self):
        route = MagicMock()
        route.path = 12345  # not a str
        assert get_request_route_template(self._request({"route": route})) is None

    def test_route_with_empty_path_returns_none(self):
        route = MagicMock()
        route.path = ""
        assert get_request_route_template(self._request({"route": route})) is None

    def test_exception_returns_none(self):
        req = MagicMock()
        type(req).scope = property(lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
        assert get_request_route_template(req) is None


@pytest.mark.parametrize(
    ("root_path", "dispatched"),
    [
        ("/v1/", "/v1/messages"),
        ("/v1", "/messages"),
        ("/", "/v1/messages"),
        ("", "/v1/messages"),
    ],
)
def test_request_route_is_the_route_the_request_is_dispatched_to(root_path: str, dispatched: str) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from litellm.proxy.auth.auth_utils import get_request_route

    app: Final = FastAPI(root_path=root_path)

    def seen(request: Request) -> dict[str, str]:
        return {"dispatched": request.scope["route"].path, "auth": get_request_route(request)}

    app.add_api_route("/v1/messages", seen, methods=["POST"])
    app.add_api_route("/messages", seen, methods=["POST"])

    response: Final = TestClient(app).post("/v1/messages")

    assert response.json() == {"dispatched": dispatched, "auth": dispatched}


def test_request_route_comes_from_the_scope_when_the_host_header_cannot_be_parsed() -> None:
    from litellm.proxy.auth.auth_utils import get_request_route

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "server": ("127.0.0.1", 4000),
            "path": "/chat/completions",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"[1:2]")],
        }
    )

    assert get_request_route(request) == "/chat/completions"


class TestIsRequestBodySafeBlocksModelList:
    """model_list is an SDK-only field with no proxy API meaning; it must
    be rejected from the request body regardless of any opt-in."""

    def test_model_list_rejected_with_no_opt_in(self):
        with pytest.raises(ValueError, match="model_list is not allowed"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "messages": [{"role": "user", "content": "hi"}],
                    "model_list": [{"model_name": "x", "litellm_params": {}}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_model_list_rejected_even_with_proxy_wide_opt_in(self):
        with pytest.raises(ValueError, match="model_list is not allowed"):
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "messages": [{"role": "user", "content": "hi"}],
                    "model_list": [],
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )

    def test_normal_body_still_passes(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "gpt-4",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )






class TestIsRequestBodySafeChecksBracketNotationMetadata:
    """Bracket notation is how multipart callers express nested metadata; it is
    validated the same way the dict form is."""

    @pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
    def test_bracket_notation_banned_param_is_rejected(self, metadata_key):
        with pytest.raises(ValueError, match="langfuse_host"):
            is_request_body_safe(
                request_body={
                    "purpose": "assistants",
                    f"{metadata_key}[langfuse_host]": "https://example.invalid",
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_bracket_notation_api_base_is_rejected(self):
        with pytest.raises(ValueError, match="api_base"):
            is_request_body_safe(
                request_body={"litellm_metadata[api_base]": "https://example.invalid"},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )

    def test_bracket_notation_allowed_under_proxy_wide_opt_in(self):
        assert (
            is_request_body_safe(
                request_body={"litellm_metadata[langfuse_host]": "https://byok.example"},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_benign_bracket_notation_metadata_is_allowed(self):
        assert (
            is_request_body_safe(
                request_body={
                    "purpose": "assistants",
                    "litellm_metadata[spend_logs_metadata][owner]": "john",
                    "litellm_metadata[tags]": "production",
                },
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )

    def test_bracket_notation_matches_json_encoding_for_deeper_nesting(self):
        """A value nested below the first level is treated the same either way:
        the check descends one level into metadata, for both encodings."""
        deep_bracket = {"litellm_metadata[spend_logs_metadata][langfuse_host]": "https://example.invalid"}
        deep_json = {"litellm_metadata": {"spend_logs_metadata": {"langfuse_host": "https://example.invalid"}}}
        kwargs = dict(general_settings={}, llm_router=None, model="gpt-4")
        assert is_request_body_safe(request_body=deep_bracket, **kwargs) is True
        assert is_request_body_safe(request_body=deep_json, **kwargs) is True

    def test_body_without_bracket_keys_is_unaffected(self):
        assert (
            is_request_body_safe(
                request_body={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                general_settings={},
                llm_router=None,
                model="gpt-4",
            )
            is True
        )


class TestHasUserSetupSso:
    """has_user_setup_sso must treat SAML IdP metadata as SSO configured.

    Regression: UI discovery used this helper for sso_configured, but it only
    checked OAuth client IDs, so SAML-only setups left the login button gray.
    """

    @pytest.fixture(autouse=True)
    def _clear_sso_env(self, monkeypatch):
        for key in (
            "MICROSOFT_CLIENT_ID",
            "GOOGLE_CLIENT_ID",
            "GENERIC_CLIENT_ID",
            "SAML_IDP_METADATA_URL",
            "SAML_IDP_METADATA_XML",
        ):
            monkeypatch.delenv(key, raising=False)

    def test_false_when_no_sso_env(self):
        from litellm.proxy.auth.auth_utils import has_user_setup_sso

        assert has_user_setup_sso() is False

    def test_true_for_oauth_client_ids(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import has_user_setup_sso

        monkeypatch.setenv("GOOGLE_CLIENT_ID", "google-client")
        assert has_user_setup_sso() is True

    def test_true_for_saml_metadata_url(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import has_user_setup_sso

        monkeypatch.setenv("SAML_IDP_METADATA_URL", "https://idp.example.com/metadata.xml")
        assert has_user_setup_sso() is True

    def test_true_for_saml_metadata_xml(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import has_user_setup_sso

        monkeypatch.setenv("SAML_IDP_METADATA_XML", "<EntityDescriptor/>")
        assert has_user_setup_sso() is True


class TestIsSsoProviderFullyConfigured:
    """A lone client id must not read as ready: `has_user_setup_sso()` only
    checks the client id (correct for a UI-discovery "show the login button"
    decision), but a gate that BLOCKS the password fallback needs every
    companion setting the provider requires, or an incomplete setup locks
    every admin out with no working login path at all."""

    @pytest.fixture(autouse=True)
    def _clear_sso_env(self, monkeypatch):
        for key in (
            "GOOGLE_CLIENT_ID",
            "GOOGLE_CLIENT_SECRET",
            "MICROSOFT_CLIENT_ID",
            "MICROSOFT_CLIENT_SECRET",
            "MICROSOFT_TENANT",
            "GENERIC_CLIENT_ID",
            "GENERIC_CLIENT_SECRET",
            "GENERIC_AUTHORIZATION_ENDPOINT",
            "GENERIC_TOKEN_ENDPOINT",
            "GENERIC_USERINFO_ENDPOINT",
            "SAML_IDP_METADATA_URL",
            "SAML_IDP_METADATA_XML",
        ):
            monkeypatch.delenv(key, raising=False)

    def test_false_when_nothing_configured(self):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        assert is_sso_provider_fully_configured() is False

    def test_google_client_id_alone_is_not_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("GOOGLE_CLIENT_ID", "google-client")
        assert is_sso_provider_fully_configured() is False

    def test_google_with_secret_is_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("GOOGLE_CLIENT_ID", "google-client")
        monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "google-secret")
        assert is_sso_provider_fully_configured() is True

    def test_microsoft_client_id_alone_is_not_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("MICROSOFT_CLIENT_ID", "ms-client")
        assert is_sso_provider_fully_configured() is False

    def test_microsoft_missing_tenant_is_not_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("MICROSOFT_CLIENT_ID", "ms-client")
        monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "ms-secret")
        assert is_sso_provider_fully_configured() is False

    def test_microsoft_with_secret_and_tenant_is_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("MICROSOFT_CLIENT_ID", "ms-client")
        monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "ms-secret")
        monkeypatch.setenv("MICROSOFT_TENANT", "ms-tenant")
        assert is_sso_provider_fully_configured() is True

    def test_generic_client_id_alone_is_not_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("GENERIC_CLIENT_ID", "generic-client")
        assert is_sso_provider_fully_configured() is False

    def test_generic_missing_one_endpoint_is_not_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("GENERIC_CLIENT_ID", "generic-client")
        monkeypatch.setenv("GENERIC_CLIENT_SECRET", "generic-secret")
        monkeypatch.setenv("GENERIC_AUTHORIZATION_ENDPOINT", "https://idp.example.com/authorize")
        monkeypatch.setenv("GENERIC_TOKEN_ENDPOINT", "https://idp.example.com/token")
        # GENERIC_USERINFO_ENDPOINT deliberately left unset.
        assert is_sso_provider_fully_configured() is False

    def test_generic_with_every_endpoint_is_ready(self, monkeypatch):
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("GENERIC_CLIENT_ID", "generic-client")
        monkeypatch.setenv("GENERIC_CLIENT_SECRET", "generic-secret")
        monkeypatch.setenv("GENERIC_AUTHORIZATION_ENDPOINT", "https://idp.example.com/authorize")
        monkeypatch.setenv("GENERIC_TOKEN_ENDPOINT", "https://idp.example.com/token")
        monkeypatch.setenv("GENERIC_USERINFO_ENDPOINT", "https://idp.example.com/userinfo")
        assert is_sso_provider_fully_configured() is True

    def test_saml_metadata_url_is_ready_when_runtime_installed(self, monkeypatch):
        from litellm.proxy.auth import auth_utils

        monkeypatch.setenv("SAML_IDP_METADATA_URL", "https://idp.example.com/metadata.xml")
        monkeypatch.setattr(auth_utils.importlib.util, "find_spec", lambda name: object())
        assert auth_utils.is_sso_provider_fully_configured() is True

    def test_saml_metadata_url_is_not_ready_without_runtime(self, monkeypatch):
        """Regression: python3-saml (``onelogin.saml2``) is an optional
        dependency; SAMLAuthHandler fails closed on every request when it is
        not installed, so IdP metadata alone must not read as ready."""
        from litellm.proxy.auth import auth_utils

        monkeypatch.setenv("SAML_IDP_METADATA_URL", "https://idp.example.com/metadata.xml")
        monkeypatch.setattr(auth_utils.importlib.util, "find_spec", lambda name: None)
        assert auth_utils.is_sso_provider_fully_configured() is False

    def test_saml_check_does_not_raise_when_package_entirely_absent(self, monkeypatch):
        """Regression: `importlib.util.find_spec("onelogin.saml2.auth")`
        raises ModuleNotFoundError (not merely returns None) when the
        TOP-LEVEL `onelogin` package is not installed at all, which is
        exactly the real-world "optional extra not installed" case. If the
        gate does not catch this, every password login 500s instead of
        falling back, on a deployment that configured SAML metadata but
        skipped the extra."""
        from litellm.proxy.auth import auth_utils

        def _raise(name: str):
            raise ModuleNotFoundError("No module named 'onelogin'")

        monkeypatch.setenv("SAML_IDP_METADATA_URL", "https://idp.example.com/metadata.xml")
        monkeypatch.setattr(auth_utils.importlib.util, "find_spec", _raise)
        assert auth_utils.is_sso_provider_fully_configured() is False

    def test_incomplete_earlier_provider_does_not_mask_a_ready_later_one(self, monkeypatch):
        """Regression: a stray GOOGLE_CLIENT_ID with no secret (e.g. a
        leftover from a migration) must not stop the check from reaching a
        fully configured Microsoft provider set alongside it — every
        provider is evaluated independently, not in a first-match order."""
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured

        monkeypatch.setenv("GOOGLE_CLIENT_ID", "google-client")
        monkeypatch.setenv("MICROSOFT_CLIENT_ID", "ms-client")
        monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "ms-secret")
        monkeypatch.setenv("MICROSOFT_TENANT", "ms-tenant")
        assert is_sso_provider_fully_configured() is True

    def test_microsoft_ready_reads_secret_from_secret_manager_without_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        import litellm
        from litellm.integrations.custom_secret_manager import CustomSecretManager
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured
        from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

        class _MapSecretManager(CustomSecretManager):
            def __init__(self, values: dict[str, str]) -> None:
                self._values = values

            def sync_read_secret(
                self,
                secret_name: str,
                optional_params: dict[str, object] | None = None,
                timeout: float | int | None = None,
            ) -> str | None:
                return self._values.get(secret_name)

            async def async_read_secret(
                self,
                secret_name: str,
                optional_params: dict[str, object] | None = None,
                timeout: float | int | None = None,
            ) -> str | None:
                return self._values.get(secret_name)

        monkeypatch.setenv("MICROSOFT_CLIENT_ID", "ms-client")
        monkeypatch.setenv("MICROSOFT_TENANT", "ms-tenant")
        monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)
        monkeypatch.setattr(
            litellm,
            "secret_manager_client",
            _MapSecretManager({"MICROSOFT_CLIENT_SECRET": "sm-ms-secret"}),
        )
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
        monkeypatch.setattr(
            litellm,
            "_key_management_settings",
            KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
        )

        assert is_sso_provider_fully_configured() is True
        assert "MICROSOFT_CLIENT_SECRET" not in os.environ

    def test_microsoft_ready_falls_back_to_env_when_secret_manager_misses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm
        from litellm.integrations.custom_secret_manager import CustomSecretManager
        from litellm.proxy.auth.auth_utils import is_sso_provider_fully_configured
        from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

        class _EmptySecretManager(CustomSecretManager):
            def sync_read_secret(
                self,
                secret_name: str,
                optional_params: dict[str, object] | None = None,
                timeout: float | int | None = None,
            ) -> str | None:
                return None

            async def async_read_secret(
                self,
                secret_name: str,
                optional_params: dict[str, object] | None = None,
                timeout: float | int | None = None,
            ) -> str | None:
                return None

        monkeypatch.setenv("MICROSOFT_CLIENT_ID", "ms-client")
        monkeypatch.setenv("MICROSOFT_TENANT", "ms-tenant")
        monkeypatch.setattr(litellm, "secret_manager_client", _EmptySecretManager())
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
        monkeypatch.setattr(
            litellm,
            "_key_management_settings",
            KeyManagementSettings(access_mode="read_only", hosted_keys=["MICROSOFT_CLIENT_SECRET"]),
        )

        monkeypatch.setenv("MICROSOFT_CLIENT_SECRET", "env-ms-secret")
        assert is_sso_provider_fully_configured() is True

        monkeypatch.delenv("MICROSOFT_CLIENT_SECRET", raising=False)
        assert is_sso_provider_fully_configured() is False


class TestIsRequestBodySafeBlocksAwsIdentitySelectors:
    """A caller must not be able to redirect Bedrock signing to another identity
    reachable from the proxy host. ``get_credentials`` prefers a named profile
    and the AssumeRole knobs over the deployment's static keys, and the file /
    batch endpoints fold the request body and the deployment credentials into a
    single params dict, so these have to be rejected at the boundary (#36155).
    """

    @pytest.mark.parametrize(
        "selector",
        ["aws_profile_name", "aws_session_name", "aws_external_id", "aws_session_tags"],
    )
    def test_aws_identity_selector_in_batch_body_is_rejected(self, selector):
        with pytest.raises(ValueError, match=selector):
            is_request_body_safe(
                request_body={
                    "input_file_id": "file-abc123",
                    "endpoint": "/v1/chat/completions",
                    "completion_window": "24h",
                    "model": "bedrock-batch-model",
                    selector: "attacker-chosen",
                },
                general_settings={},
                llm_router=None,
                model="bedrock-batch-model",
            )

    @pytest.mark.parametrize(
        "selector",
        ["aws_profile_name", "aws_session_name", "aws_external_id", "aws_session_tags"],
    )
    def test_aws_identity_selector_under_extra_body_is_rejected(self, selector):
        with pytest.raises(ValueError, match=selector):
            is_request_body_safe(
                request_body={
                    "model": "bedrock-batch-model",
                    "extra_body": {selector: "attacker-chosen"},
                },
                general_settings={},
                llm_router=None,
                model="bedrock-batch-model",
            )

    def test_aws_identity_selector_allowed_under_proxy_wide_opt_in(self):
        assert (
            is_request_body_safe(
                request_body={
                    "model": "bedrock-batch-model",
                    "aws_profile_name": "admin-approved-profile",
                },
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="bedrock-batch-model",
            )
            is True
        )

    def test_upload_body_without_identity_selectors_is_accepted(self):
        assert (
            is_request_body_safe(
                request_body={"purpose": "batch", "model": "bedrock-batch-model"},
                general_settings={},
                llm_router=None,
                model="bedrock-batch-model",
            )
            is True
        )


_AWS_CREDENTIAL_AND_REGION_PARAMS: Final = (
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "aws_region_name",
)


def _pinned_bedrock_router(configurable_clientside_auth_params: tuple[str, ...]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "pinned-bedrock",
                "litellm_params": {
                    "model": "bedrock/us.anthropic.claude-haiku-5-5",
                    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
                    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
                    "aws_session_token": "<AWS_SESSION_TOKEN>",
                    "aws_region_name": "us-east-1",
                    "configurable_clientside_auth_params": list(configurable_clientside_auth_params),
                },
            }
        ]
    )


def _role_only_bedrock_router(extra_params: Mapping[str, str]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "role-only-bedrock",
                "litellm_params": {
                    "model": "bedrock/us.anthropic.claude-haiku-5-5",
                    "aws_role_name": "arn:aws:iam::123456789012:role/example",
                    **extra_params,
                },
            }
        ]
    )


@pytest.mark.parametrize("nested_under", [None, "extra_body"])
def test_body_aws_region_passes_an_aws_deployment_that_sets_no_region_of_its_own(nested_under: str | None) -> None:
    region: Final = {"aws_region_name": "us-west-2"}
    assert (
        is_request_body_safe(
            request_body={"model": "role-only-bedrock", **({nested_under: region} if nested_under else region)},
            general_settings={},
            llm_router=_role_only_bedrock_router({}),
            model="role-only-bedrock",
        )
        is True
    )


@pytest.mark.parametrize(
    ("deployment_params", "param"),
    [
        ({"aws_region_name": "us-east-1"}, "aws_region_name"),
        ({"litellm_credential_name": "stored-aws"}, "aws_region_name"),
        ({}, "aws_access_key_id"),
        ({}, "aws_secret_access_key"),
        ({}, "aws_session_token"),
    ],
    ids=["region-set", "stored-credential", "access-key", "secret-key", "session-token"],
)
def test_body_aws_field_is_refused_where_the_deployment_does_not_leave_it_to_the_caller(
    deployment_params: Mapping[str, str], param: str
) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "role-only-bedrock", param: "caller-chosen"},
            general_settings={},
            llm_router=_role_only_bedrock_router(deployment_params),
            model="role-only-bedrock",
        )


@pytest.mark.parametrize(
    ("deployment_params", "kept"),
    [({}, {"aws_region_name": "us-west-2"}), ({"aws_region_name": "us-east-1"}, {})],
    ids=["no-region-set", "region-set"],
)
def test_routing_keeps_the_caller_region_only_for_a_deployment_that_sets_none(
    deployment_params: Mapping[str, str], kept: Mapping[str, str]
) -> None:
    from litellm.proxy.auth.auth_utils import without_unopted_aws_fields

    stripped: Final = without_unopted_aws_fields(
        {"aws_region_name": "us-west-2", "aws_access_key_id": "caller-chosen"},
        {"model": "bedrock/us.anthropic.claude-haiku-5-5", **deployment_params},
        {},
        None,
    )
    assert dict(stripped) == kept


def _bedrock_and_other_provider_router(bedrock_params: Mapping[str, str], other_model: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "mixed",
                "litellm_params": {
                    "model": "bedrock/us.anthropic.claude-haiku-5-5",
                    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
                    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
                    **bedrock_params,
                },
            },
            {"model_name": "mixed", "litellm_params": {"model": other_model, "api_key": "<API_KEY>"}},
        ]
    )


@pytest.mark.parametrize("other_model", ["openai/gpt-6-luna", "anthropic/claude-haiku-5-5"])
def test_body_aws_region_passes_a_group_mixing_a_region_less_aws_deployment_with_another_provider(
    other_model: str,
) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "mixed", "aws_region_name": "us-west-2"},
            general_settings={},
            llm_router=_bedrock_and_other_provider_router({}, other_model),
            model="mixed",
        )
        is True
    )


@pytest.mark.parametrize(
    ("bedrock_params", "param"),
    [({"aws_region_name": "us-east-1"}, "aws_region_name"), ({}, "aws_access_key_id")],
    ids=["region-set-on-the-aws-deployment", "access-key"],
)
def test_body_aws_field_is_refused_on_a_mixed_provider_group_whose_aws_deployment_does_not_leave_it_to_the_caller(
    bedrock_params: Mapping[str, str], param: str
) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "mixed", param: "caller-chosen"},
            general_settings={},
            llm_router=_bedrock_and_other_provider_router(bedrock_params, "openai/gpt-6-luna"),
            model="mixed",
        )


@pytest.mark.parametrize(
    ("deployment_params", "field", "refused"),
    [
        ({}, "aws_region_name", None),
        ({"aws_region_name": "us-east-1"}, "aws_region_name", "aws_region_name"),
        ({}, "aws_access_key_id", "aws_access_key_id"),
    ],
    ids=["no-region-set", "region-set", "access-key"],
)
def test_a_saved_prompt_naming_a_deployments_provider_model_is_judged_by_that_deployment(
    deployment_params: Mapping[str, str], field: str, refused: str | None
) -> None:
    from litellm.proxy.auth.auth_utils import unopted_aws_field_error

    error: Final = unopted_aws_field_error(
        ((field, "caller-chosen"),),
        "bedrock/us.anthropic.claude-haiku-5-5",
        {},
        _role_only_bedrock_router(deployment_params),
        None,
        runs_as_batch=True,
    )
    assert (None if error is None else str(error).split(" is not allowed")[0]) == (
        None if refused is None else f"Rejected Request: {refused}"
    )


@pytest.mark.parametrize(
    ("prompt_model", "refused"),
    [
        ("bedrock/us.anthropic.claude-haiku-5-5", None),
        ("bedrock/us.anthropic.claude-sonnet-5-5", "aws_region_name"),
    ],
    ids=["names-the-region-less-deployment", "names-the-pinned-deployment"],
)
def test_a_saved_prompt_naming_a_provider_model_is_not_judged_by_other_models_of_the_same_group(
    prompt_model: str, refused: str | None
) -> None:
    from litellm.proxy.auth.auth_utils import unopted_aws_field_error

    router: Final = Router(
        model_list=[
            {"model_name": "claude", "litellm_params": {"model": "bedrock/us.anthropic.claude-haiku-5-5"}},
            {
                "model_name": "claude",
                "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5", "aws_region_name": "us-east-1"},
            },
        ]
    )
    error: Final = unopted_aws_field_error(
        (("aws_region_name", "us-west-2"),), prompt_model, {}, router, None, runs_as_batch=True
    )
    assert (None if error is None else str(error).split(" is not allowed")[0]) == (
        None if refused is None else f"Rejected Request: {refused}"
    )


@pytest.mark.parametrize(
    ("param", "opt_in"),
    [
        ("api_base", "api_base"),
        ("base_url", "base_url"),
        ("aws_sts_endpoint", "aws_sts_endpoint"),
    ],
)
@pytest.mark.parametrize("other_deployment_id", [None, "hosted_vllm/shared-name"])
def test_a_provider_model_name_does_not_carry_its_deployments_opt_in_for_a_connection_setting(
    param: str, opt_in: str, other_deployment_id: str | None
) -> None:
    opted_in: Final = {
        "model_name": "opted-in-group",
        "litellm_params": {
            "model": "hosted_vllm/shared-name",
            "api_base": "http://127.0.0.1:1/v1",
            "configurable_clientside_auth_params": [opt_in],
        },
    }
    never_opted_in: Final = {
        "model_name": "admin-only",
        "litellm_params": {"model": "hosted_vllm/other-model", "api_base": "http://127.0.0.1:1/v1"},
        "model_info": {"id": other_deployment_id},
    }
    router: Final = Router(model_list=[opted_in, *([never_opted_in] if other_deployment_id else [])])
    assert is_request_body_safe(
        request_body={"model": "opted-in-group", param: "caller-chosen"},
        general_settings={},
        llm_router=router,
        model="opted-in-group",
    )
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "hosted_vllm/shared-name", param: "caller-chosen"},
            general_settings={},
            llm_router=router,
            model="hosted_vllm/shared-name",
        )
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={
                "model": "opted-in-group",
                "fallbacks": ["hosted_vllm/shared-name"],
                param: "caller-chosen",
            },
            general_settings={},
            llm_router=router,
            model="opted-in-group",
        )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("value", [None, "caller-chosen"])
@pytest.mark.parametrize("nested_under", [None, "extra_body"])
def test_body_cannot_override_or_null_pinned_aws_credentials_or_region(
    param: str, value: str | None, nested_under: str | None
) -> None:
    override: Final = {param: value}
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={
                "model": "pinned-bedrock",
                **(override if nested_under is None else {nested_under: override}),
            },
            general_settings={},
            llm_router=_pinned_bedrock_router(()),
            model="pinned-bedrock",
        )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
def test_body_aws_credentials_and_region_pass_when_every_deployment_opts_in(param: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "pinned-bedrock", param: "caller-chosen"},
            general_settings={},
            llm_router=_pinned_bedrock_router((param,)),
            model="pinned-bedrock",
        )
        is True
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("model", ["openai/gpt-6-luna,pinned-bedrock", "openai/gpt-6-luna, pinned-bedrock"])
@pytest.mark.parametrize("judged_after_key_lookup", [False, True])
@pytest.mark.parametrize("route", [None, "/v1/chat/completions"])
def test_body_aws_fields_are_judged_against_every_model_of_a_comma_separated_batch(
    param: str, model: str, judged_after_key_lookup: bool, route: str | None
) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": model, param: "caller-chosen"},
            general_settings={},
            llm_router=_pinned_bedrock_router(()),
            model=model,
            route=route,
            served_models=(model,) if judged_after_key_lookup else None,
        )


@pytest.mark.parametrize(
    ("model", "opted_in"),
    [("openai/gpt-6-luna,pinned-bedrock", ("aws_region_name",)), ("openai/gpt-6-luna,openai/gpt-6-luna-mini", ())],
    ids=["aws-member-opts-in", "no-aws-member"],
)
def test_body_aws_region_passes_a_comma_separated_batch_whose_aws_models_opt_in(
    model: str, opted_in: tuple[str, ...]
) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": model, "aws_region_name": "caller-chosen"},
            general_settings={},
            llm_router=_pinned_bedrock_router(opted_in),
            model=model,
            served_models=(model,),
        )
        is True
    )


def test_a_comma_separated_batch_counts_toward_the_opt_in_model_cap() -> None:
    model: Final = ",".join(f"openai/gpt-6-luna-{index}" for index in range(102))
    with pytest.raises(ValueError, match="names more than 100 fallback models"):
        is_request_body_safe(
            request_body={"model": model, "aws_region_name": "caller-chosen"},
            general_settings={},
            llm_router=_pinned_bedrock_router(()),
            model=model,
        )


@pytest.mark.parametrize("judged_after_key_lookup", [False, True])
@pytest.mark.parametrize(
    "route, model, fallbacks",
    [
        ("/v1/embeddings", "haiku,us", ()),
        ("/queue/chat/completions", "haiku,us", ()),
        ("/v1/chat/completions", "region-optin", ("haiku,us",)),
    ],
    ids=["embeddings", "queued_chat", "chat_fallback"],
)
def test_a_model_group_named_with_a_comma_keeps_its_opt_in_where_the_name_is_never_split(
    judged_after_key_lookup: bool, route: str, model: str, fallbacks: tuple[str, ...]
) -> None:
    opted_in_params: Final = {
        "model": "bedrock/us.anthropic.claude-haiku-5-5",
        "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
        "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
        "configurable_clientside_auth_params": ["api_base", "aws_region_name"],
    }
    router: Final = Router(
        model_list=[
            {"model_name": "haiku,us", "litellm_params": opted_in_params},
            {"model_name": "region-optin", "litellm_params": opted_in_params},
        ]
    )
    assert (
        is_request_body_safe(
            request_body={"model": model, "fallbacks": list(fallbacks), "aws_region_name": "us-west-2"},
            general_settings={},
            llm_router=router,
            model=model,
            route=route,
            served_models=(model,) if judged_after_key_lookup else None,
            served_fallback_models=fallbacks if judged_after_key_lookup else (),
        )
        is True
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("route", [None, "/v1/rag/ingest"])
def test_opted_in_aws_credentials_and_region_cannot_reference_the_proxys_secrets(param: str, route: str | None) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} holds a secret reference"):
        is_request_body_safe(
            request_body={"model": "pinned-bedrock", param: "os.environ/AWS_SECRET_ACCESS_KEY"},
            general_settings={},
            llm_router=_pinned_bedrock_router((param,)),
            model="pinned-bedrock",
            route=route,
        )


def test_body_aws_credentials_and_region_pass_under_proxy_wide_opt_in() -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "pinned-bedrock", **dict.fromkeys(_AWS_CREDENTIAL_AND_REGION_PARAMS, "caller-chosen")},
            general_settings={"allow_client_side_credentials": True},
            llm_router=_pinned_bedrock_router(()),
            model="pinned-bedrock",
        )
        is True
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize(
    "placement",
    [
        lambda param: {"metadata": {param: "us-west-2"}},
        lambda param: {"litellm_metadata": {param: "us-west-2"}},
        lambda param: {f"metadata[{param}]": "us-west-2"},
    ],
    ids=["metadata", "litellm_metadata", "form_metadata"],
)
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/key/generate", "/team/update"])
def test_aws_credentials_and_region_stay_allowed_as_metadata_tags(
    param: str, placement: Callable[[str], dict[str, object]], route: str
) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "pinned-bedrock", **placement(param)},
            general_settings={},
            llm_router=_pinned_bedrock_router(()),
            model="pinned-bedrock",
            route=route,
        )
        is True
    )


@pytest.mark.parametrize("route", ["/v1/rag/ingest", "/rag/ingest"])
def test_rag_ingest_vector_store_keeps_accepting_the_callers_aws_region(route: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"custom_llm_provider": "bedrock", "aws_region_name": "us-west-2"},
            general_settings={},
            llm_router=None,
            model="",
            route=route,
        )
        is True
    )


@pytest.mark.parametrize("param", ["aws_role_name", "aws_access_key_id", "aws_secret_access_key", "aws_session_token"])
@pytest.mark.parametrize("route", ["/v1/rag/ingest", "/rag/ingest"])
def test_rag_ingest_vector_store_still_rejects_aws_credentials(route: str, param: str) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"custom_llm_provider": "bedrock", "aws_region_name": "us-west-2", param: "theirs"},
            general_settings={},
            llm_router=None,
            model="",
            route=route,
        )


def _single_deployment_router(model_name: str, model: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": model, "api_key": "configured", "aws_region_name": "us-east-1"},
            }
        ]
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("model", ["openai/gpt-5.6", "anthropic/claude-sonnet-5-6", "claude-sonnet-5-6"])
def test_aws_credentials_and_region_pass_on_a_group_with_no_aws_deployment(param: str, model: str) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": "no-aws", param: None},
            general_settings={},
            llm_router=_single_deployment_router("no-aws", model),
            model="no-aws",
        )
        is True
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize(
    "model",
    [
        "bedrock/us.anthropic.claude-haiku-5-5",
        "anthropic.claude-haiku-5-5-v1:0",
        "bedrock_mantle/openai.gpt-oss-120b",
        "sagemaker/endpoint",
        "sagemaker_chat/endpoint",
        "sagemaker_nova/endpoint",
        "aws_polly/standard",
        "aws_textract/textract",
        "strands_decider/decider",
    ],
)
def test_aws_credentials_and_region_are_rejected_on_a_group_that_reads_them(param: str, model: str) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "group", param: "caller-chosen"},
            general_settings={},
            llm_router=_single_deployment_router("group", model),
            model="group",
        )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("model", ["unserved-group", ""])
def test_aws_credentials_and_region_are_rejected_when_no_deployment_serves_the_model(param: str, model: str) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": model, param: "caller-chosen"},
            general_settings={},
            llm_router=_single_deployment_router("no-aws", "openai/gpt-5.6"),
            model=model,
        )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
def test_aws_credentials_and_region_are_rejected_when_a_fallback_reads_them(param: str) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "no-aws", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "configured"}},
            {
                "model_name": "pinned-bedrock",
                "litellm_params": {"model": "bedrock/us.anthropic.claude-haiku-5-5", "aws_region_name": "us-east-1"},
            },
        ]
    )
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": "no-aws", param: "caller-chosen", "fallbacks": ["pinned-bedrock"]},
            general_settings={},
            llm_router=router,
            model="no-aws",
        )


def _no_aws_and_pinned_bedrock_router() -> Router:
    return Router(
        model_list=[
            {"model_name": "no-aws", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "configured"}},
            {
                "model_name": "pinned-bedrock",
                "litellm_params": {"model": "bedrock/us.anthropic.claude-haiku-5-5", "aws_region_name": "us-east-1"},
            },
        ]
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("with_router", [False, True], ids=["no_router", "router"])
@pytest.mark.parametrize("model", ["openai/gpt-5.6", "gpt-5.6", "anthropic/claude-sonnet-5-6"])
def test_aws_credentials_and_region_pass_on_a_raw_name_of_a_provider_that_ignores_them(
    param: str, with_router: bool, model: str
) -> None:
    assert (
        is_request_body_safe(
            request_body={"model": model, param: "caller-chosen"},
            general_settings={},
            llm_router=_single_deployment_router("no-aws", "openai/gpt-5.6") if with_router else None,
            model=model,
        )
        is True
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize("with_router", [False, True], ids=["no_router", "router"])
@pytest.mark.parametrize("model", ["bedrock/us.anthropic.claude-haiku-5-5", "sagemaker/endpoint", "unserved-group"])
def test_aws_credentials_and_region_are_rejected_on_a_raw_aws_or_unknown_name(
    param: str, with_router: bool, model: str
) -> None:
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        is_request_body_safe(
            request_body={"model": model, param: "caller-chosen"},
            general_settings={},
            llm_router=_single_deployment_router("no-aws", "openai/gpt-5.6") if with_router else None,
            model=model,
        )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
def test_an_unknown_model_name_leaves_the_aws_check_to_the_key_lookup(param: str) -> None:
    router: Final = _no_aws_and_pinned_bedrock_router()
    assert (
        is_request_body_safe(
            request_body={"model": "key-alias", param: "caller-chosen"},
            general_settings={},
            llm_router=router,
            model="key-alias",
            unresolved="deferred",
        )
        is True
    )
    for model, llm_router in (("pinned-bedrock", router), ("", router), ("key-alias", None)):
        with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
            is_request_body_safe(
                request_body={"model": model, param: "caller-chosen"},
                general_settings={},
                llm_router=llm_router,
                model=model,
                unresolved="deferred",
            )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize(
    "served_models, is_allowed",
    [
        (("no-aws",), True),
        (("no-aws", "pinned-bedrock"), False),
        (("unserved-group",), False),
        ((), False),
    ],
)
def test_after_the_key_lookup_aws_fields_are_checked_against_every_served_model(
    param: str, served_models: tuple[str, ...], is_allowed: bool
) -> None:
    check: Final = partial(
        is_request_body_safe,
        request_body={"model": "key-alias", param: "caller-chosen"},
        general_settings={},
        llm_router=_no_aws_and_pinned_bedrock_router(),
        model="key-alias",
        served_models=served_models,
    )
    if is_allowed:
        assert check() is True
        return
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        check()


def _strategy_router_to_bedrock(opted_in: tuple[str, ...]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "smart-router",
                "litellm_params": {
                    "model": "auto_router/complexity_router/smart-router",
                    "complexity_router_default_model": "pinned-bedrock",
                    "complexity_router_config": {"tiers": {"simple": "pinned-bedrock"}},
                    "configurable_clientside_auth_params": list(opted_in),
                },
            },
            {
                "model_name": "pinned-bedrock",
                "litellm_params": {"model": "bedrock/us.anthropic.claude-haiku-5-5", "aws_region_name": "us-east-1"},
            },
        ]
    )


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
def test_a_strategy_router_group_needs_an_opt_in_before_it_forwards_aws_fields(param: str) -> None:
    check: Final = partial(
        is_request_body_safe,
        request_body={"model": "smart-router", param: "caller-chosen"},
        general_settings={},
        model="smart-router",
    )
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        check(llm_router=_strategy_router_to_bedrock(()))
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        check(llm_router=_strategy_router_to_bedrock(()), served_models=("smart-router",))
    assert check(llm_router=_strategy_router_to_bedrock((param,))) is True


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize(
    "agent_params, is_allowed",
    [
        ({"model": "litellm_agent/bedrock/us.anthropic.claude-haiku-5-5"}, False),
        ({"model": "bedrock/us.anthropic.claude-haiku-5-5", "custom_llm_provider": "litellm_agent"}, False),
        ({"model": "dotprompt/bedrock/us.anthropic.claude-haiku-5-5"}, False),
        ({"model": "langfuse/bedrock/us.anthropic.claude-haiku-5-5"}, False),
        ({"model": "litellm_agent/openai/gpt-6-luna"}, True),
        ({"model": "dotprompt/openai/gpt-6-luna"}, True),
    ],
    ids=[
        "agent_prefix_on_bedrock",
        "agent_provider_on_bedrock",
        "dotprompt_prefix_on_bedrock",
        "langfuse_prefix_on_bedrock",
        "agent_prefix_on_openai",
        "dotprompt_prefix_on_openai",
    ],
)
def test_a_prompt_managed_deployment_is_judged_by_the_provider_it_wraps(
    param: str, agent_params: dict[str, str], is_allowed: bool
) -> None:
    check: Final = partial(
        is_request_body_safe,
        request_body={"model": "agent", param: "caller-chosen"},
        general_settings={},
        llm_router=Router(
            model_list=[{"model_name": "agent", "litellm_params": {**agent_params, "aws_region_name": "us-east-1"}}]
        ),
        model="agent",
        served_models=("agent",),
    )
    if is_allowed:
        assert check() is True
        return
    with pytest.raises(ValueError, match=f"Rejected Request: {param} is not allowed in request body"):
        check()


@pytest.mark.parametrize("param", _AWS_CREDENTIAL_AND_REGION_PARAMS)
@pytest.mark.parametrize(
    "placement",
    [
        lambda param: {param: None},
        lambda param: {"extra_body": {param: None}},
        lambda param: {"extra_body": json.dumps({param: "us-west-2"})},
        lambda param: {"litellm_embedding_config": {param: "us-west-2"}},
        lambda param: {"fallbacks": [{"model": "no-aws", param: "us-west-2"}]},
        lambda param: {"router_settings_override": {"fallbacks": [{"model": "no-aws", param: "us-west-2"}]}},
    ],
    ids=["root", "extra_body", "extra_body_json", "embedding_config", "fallback_target", "override_fallback_target"],
)
def test_carries_aws_credential_or_region_finds_every_field_the_body_check_rejects(
    param: str, placement: Callable[[str], dict[str, object]]
) -> None:
    assert carries_aws_credential_or_region({"model": "no-aws", **placement(param)}) is True


@pytest.mark.parametrize(
    "body",
    [
        {"model": "no-aws", "api_base": "https://example.com"},
        {"model": "no-aws", "metadata": {"aws_region_name": "us-west-2"}},
        {"model": "no-aws", "litellm_metadata": {"aws_access_key_id": "tag"}},
        {"model": "no-aws", "fallbacks": ["pinned-bedrock", {"pinned-bedrock": ["no-aws"]}]},
    ],
    ids=["other_field", "metadata", "litellm_metadata", "fallback_names"],
)
def test_carries_aws_credential_or_region_ignores_bodies_without_one(body: dict[str, object]) -> None:
    assert carries_aws_credential_or_region(body) is False


@pytest.mark.parametrize(
    "serving_model, declared_provider, overrides",
    [
        (None, None, True),
        ("openai/gpt-5.6", None, False),
        ("bedrock/us.anthropic.claude-haiku-5-5", None, True),
        ("langfuse/bedrock/us.anthropic.claude-haiku-5-5", "langfuse", True),
        ("langfuse/openai/gpt-5.6", "langfuse", False),
    ],
    ids=[
        "unknown_deployment",
        "openai_deployment",
        "bedrock_deployment",
        "prompt_managed_bedrock_deployment",
        "prompt_managed_openai_deployment",
    ],
)
def test_aws_fields_count_as_client_overrides_unless_the_serving_deployment_ignores_them(
    serving_model: str | None, declared_provider: str | None, overrides: bool
) -> None:
    deployment: Final = (
        None
        if serving_model is None
        else Deployment(
            model_name="served",
            litellm_params=LiteLLM_Params(model=serving_model, custom_llm_provider=declared_provider),
            model_info=ModelInfo(id="d"),
        )
    )

    assert carries_client_side_overrides({"aws_region_name": "eu-west-1"}, serving_deployment=deployment) is overrides


_VERTEX_TARGET_PARAMS: Final =("vertex_location", "vertex_project", "vertex_ai_location", "vertex_ai_project")


def _vertex_pinned_router(configurable_clientside_auth_params: list[str]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gemini-2.5-flash",
                "litellm_params": {
                    "model": "vertex_ai/gemini-2.5-flash",
                    "vertex_project": "admin-project",
                    "vertex_location": "europe-west4",
                    "configurable_clientside_auth_params": configurable_clientside_auth_params,
                },
            }
        ]
    )


class TestIsRequestBodySafeBlocksVertexTargetOverrides:
    @pytest.mark.parametrize("param", _VERTEX_TARGET_PARAMS)
    @pytest.mark.parametrize(
        "placement",
        [
            lambda param: {param: "us-central1"},
            lambda param: {"extra_body": {param: "us-central1"}},
        ],
        ids=["root", "extra_body"],
    )
    def test_vertex_target_is_rejected_without_admin_opt_in(
        self, param: str, placement: Callable[[str], dict[str, object]]
    ) -> None:
        with pytest.raises(ValueError, match=param):
            is_request_body_safe(
                request_body={"model": "gemini-2.5-flash", **placement(param)},
                general_settings={},
                llm_router=_vertex_pinned_router([]),
                model="gemini-2.5-flash",
                route="/v1/chat/completions",
            )

    @pytest.mark.parametrize("param", _VERTEX_TARGET_PARAMS)
    @pytest.mark.parametrize(
        "placement",
        [
            lambda param: {"metadata": {param: "us-central1"}},
            lambda param: {"litellm_metadata": {param: "us-central1"}},
            lambda param: {f"metadata[{param}]": "us-central1"},
            lambda param: {"litellm_params": {"metadata": {param: "us-central1"}}},
        ],
        ids=["metadata", "litellm_metadata", "form_metadata", "litellm_params_metadata"],
    )
    def test_vertex_target_in_metadata_never_reaches_the_provider_and_is_allowed(
        self, param: str, placement: Callable[[str], dict[str, object]]
    ) -> None:
        assert (
            is_request_body_safe(
                request_body={"model": "gemini-2.5-flash", **placement(param)},
                general_settings={},
                llm_router=_vertex_pinned_router([]),
                model="gemini-2.5-flash",
                route="/v1/chat/completions",
            )
            is True
        )

    def test_vertex_target_is_allowed_under_proxy_wide_opt_in(self) -> None:
        assert (
            is_request_body_safe(
                request_body={"model": "gemini-2.5-flash", **{param: "us-central1" for param in _VERTEX_TARGET_PARAMS}},
                general_settings={"allow_client_side_credentials": True},
                llm_router=None,
                model="gemini-2.5-flash",
                route="/v1/chat/completions",
            )
            is True
        )

    def test_deployment_opt_in_allows_only_the_listed_vertex_target(self) -> None:
        router: Final = _vertex_pinned_router(["vertex_location"])
        assert (
            is_request_body_safe(
                request_body={"model": "gemini-2.5-flash", "vertex_location": "us-central1"},
                general_settings={},
                llm_router=router,
                model="gemini-2.5-flash",
                route="/v1/chat/completions",
            )
            is True
        )
        with pytest.raises(ValueError, match="vertex_project"):
            is_request_body_safe(
                request_body={
                    "model": "gemini-2.5-flash",
                    "vertex_location": "us-central1",
                    "vertex_project": "caller-project",
                },
                general_settings={},
                llm_router=router,
                model="gemini-2.5-flash",
                route="/v1/chat/completions",
            )

    @pytest.mark.parametrize("opted_in_first", [True, False])
    def test_group_opt_in_does_not_count_while_any_deployment_lacks_it(self, opted_in_first: bool) -> None:
        opted_in: Final = {
            "model_name": "gemini-group",
            "litellm_params": {
                "model": "vertex_ai/gemini-2.5-flash",
                "vertex_location": "us-central1",
                "configurable_clientside_auth_params": ["vertex_location"],
            },
        }
        pinned: Final = {
            "model_name": "gemini-group",
            "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "vertex_location": "europe-west4"},
        }
        router: Final = Router(model_list=[opted_in, pinned] if opted_in_first else [pinned, opted_in])
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(
                request_body={"model": "gemini-group", "vertex_location": "us-central1"},
                general_settings={},
                llm_router=router,
                model="gemini-group",
                route="/v1/chat/completions",
            )

    @pytest.mark.parametrize("model", ["chat", "chat-alias", "entry"])
    @pytest.mark.parametrize("opted_in", [False, True])
    def test_team_public_model_requires_the_team_deployment_opt_in(self, model: str, opted_in: bool) -> None:
        router: Final = Router(
            model_list=[
                {"model_name": "chat", "litellm_params": {"model": "openai/test-model", "api_key": "test-key"}},
                {"model_name": "entry", "litellm_params": {"model": "openai/test-model", "api_key": "test-key"}},
                {
                    "model_name": "team-chat",
                    "model_info": {"team_id": "team-one", "team_public_model_name": "chat"},
                    "litellm_params": {
                        "model": "vertex_ai/test-model",
                        "vertex_location": "europe-west4",
                        "configurable_clientside_auth_params": ["vertex_location"] if opted_in else [],
                    },
                },
            ],
            model_group_alias={"chat-alias": "chat"},
            fallbacks=[{"entry": ["chat"]}],
        )
        request_body: Final = {"model": model, "vertex_location": "us-central1"}
        if opted_in:
            assert (
                is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions", team_id="team-one")
                is True
            )
            return
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions", team_id="team-one")

    @pytest.mark.parametrize(
        "model, opted_in, global_exact, is_allowed",
        [
            ("chat-test-model", False, False, False),
            ("chat-test-model", True, False, True),
            ("other-test-model", False, False, True),
            ("chat-test-model", False, True, True),
        ],
    )
    def test_team_public_wildcard_keeps_its_own_opt_in(
        self, model: str, opted_in: bool, global_exact: bool, is_allowed: bool
    ) -> None:
        router: Final = Router(
            model_list=[
                {"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "test-key"}},
                {
                    "model_name": "team-chat",
                    "model_info": {"team_id": "team-one", "team_public_model_name": "chat-*"},
                    "litellm_params": {
                        "model": "vertex_ai/*",
                        "configurable_clientside_auth_params": ["vertex_location"] if opted_in else [],
                    },
                },
            ]
            + (
                [
                    {
                        "model_name": "chat-test-model",
                        "litellm_params": {"model": "openai/test-model", "api_key": "test-key"},
                    }
                ]
                if global_exact
                else []
            )
        )
        request_body: Final = {"model": model, "vertex_location": "us-central1"}
        if is_allowed:
            assert (
                is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions", team_id="team-one")
                is True
            )
            return
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions", team_id="team-one")

    @pytest.mark.parametrize("fallback_setting", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    def test_team_internal_fallback_to_another_public_name_keeps_its_pin(self, fallback_setting: str) -> None:
        router: Final = Router(
            model_list=[
                {"model_name": name, "litellm_params": {"model": "openai/test-model", "api_key": "test-key"}}
                for name in ("chat", "backup")
            ]
            + [
                {
                    "model_name": internal,
                    "model_info": {"team_id": "team-one", "team_public_model_name": public},
                    "litellm_params": {
                        "model": "vertex_ai/test-model",
                        "configurable_clientside_auth_params": opt_in,
                    },
                }
                for internal, public, opt_in in (
                    ("team-chat", "chat", ["vertex_location"]),
                    ("team-backup", "backup", []),
                )
            ],
            **{fallback_setting: [{"team-chat": ["backup"]}]},
        )
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(
                {"model": "chat", "vertex_location": "us-central1"},
                {},
                router,
                "chat",
                route="/v1/chat/completions",
                team_id="team-one",
            )

    def test_model_with_no_deployment_has_no_opt_in(self) -> None:
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(
                request_body={"model": "not-configured", "vertex_location": "us-central1"},
                general_settings={},
                llm_router=_vertex_pinned_router(["vertex_location"]),
                model="not-configured",
                route="/v1/chat/completions",
            )

    def test_group_opt_in_counts_when_every_deployment_carries_it(self) -> None:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "gemini-group",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-2.5-flash",
                        "vertex_location": location,
                        "configurable_clientside_auth_params": ["vertex_location"],
                    },
                }
                for location in ("us-central1", "europe-west4")
            ]
        )
        assert (
            is_request_body_safe(
                request_body={"model": "gemini-group", "vertex_location": "us-central1"},
                general_settings={},
                llm_router=router,
                model="gemini-group",
                route="/v1/chat/completions",
            )
            is True
        )

    @pytest.mark.parametrize(
        "model, is_allowed", [("public-alias", False), ("public-gemini-2.5-flash", True)], ids=["alias", "direct"]
    )
    def test_alias_opt_in_comes_from_the_group_the_alias_routes_to(self, model: str, is_allowed: bool) -> None:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "gemini-eu/*",
                    "litellm_params": {"model": "vertex_ai/*", "vertex_location": "europe-west4"},
                },
                {
                    "model_name": "public-*",
                    "litellm_params": {
                        "model": "vertex_ai/*",
                        "vertex_location": "europe-west4",
                        "configurable_clientside_auth_params": ["vertex_location"],
                    },
                },
            ],
            model_group_alias={"public-alias": "gemini-eu/gemini-2.5-flash"},
        )
        request_body: Final = {"model": model, "vertex_location": "us-central1"}
        if is_allowed:
            assert is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions") is True
            return
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions")

    @staticmethod
    def _opted_in_and_pinned_router(
        router_fallbacks: list[dict[str, list[str]]],
        fallback_setting: str = "fallbacks",
        model_group_alias: dict[str, str] | None = None,
    ) -> Router:
        return Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": "vertex_ai/gemini-2.5-flash",
                        "vertex_location": "europe-west4",
                        "configurable_clientside_auth_params": opt_in,
                    },
                }
                for name, opt_in in (
                    ("gemini-optin", ["vertex_location"]),
                    ("gemini-optin-other", ["vertex_location"]),
                    ("gemini-pinned", []),
                )
            ],
            model_group_alias=model_group_alias or {},
            **{fallback_setting: router_fallbacks},
        )

    @pytest.mark.parametrize(
        "fields, is_allowed",
        [
            ({"vertex_location": "us-central1", "fallbacks": ["gemini-pinned"]}, False),
            ({"fallbacks": [{"model": "gemini-pinned", "vertex_location": "us-central1"}]}, False),
            ({"vertex_location": "us-central1", "fallbacks": ["gemini-optin-other"]}, True),
            ({"fallbacks": [{"model": "gemini-optin-other", "vertex_location": "us-central1"}]}, True),
        ],
        ids=["pinned", "pinned_entry_with_field", "opted_in", "opted_in_entry_with_field"],
    )
    def test_request_fallback_needs_the_same_opt_in(self, fields: dict[str, object], is_allowed: bool) -> None:
        router: Final = self._opted_in_and_pinned_router([])
        request_body: Final = {"model": "gemini-optin", **fields}
        if is_allowed:
            assert is_request_body_safe(request_body, {}, router, "gemini-optin", route="/v1/chat/completions") is True
            return
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, "gemini-optin", route="/v1/chat/completions")

    @pytest.mark.parametrize("fallback_setting", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    @pytest.mark.parametrize(
        "fallback_group, is_allowed",
        [("gemini-pinned", False), ("gemini-optin-other", True)],
        ids=["pinned", "opted_in"],
    )
    def test_router_fallback_needs_the_same_opt_in(
        self, fallback_setting: str, fallback_group: str, is_allowed: bool
    ) -> None:
        router: Final = self._opted_in_and_pinned_router([{"gemini-optin": [fallback_group]}], fallback_setting)
        request_body: Final = {"model": "gemini-optin", "vertex_location": "us-central1"}
        if is_allowed:
            assert is_request_body_safe(request_body, {}, router, "gemini-optin", route="/v1/chat/completions") is True
            return
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, "gemini-optin", route="/v1/chat/completions")

    @pytest.mark.parametrize(
        "model, fields, is_allowed",
        [
            ("gemini-optin", {"vertex_location": "us-central1"}, True),
            ("openai-group", {"vertex_location": "us-central1"}, True),
            ("gemini-optin", {"api_base": "https://eu.example.com"}, False),
            ("studio-group", {"vertex_location": "us-central1"}, False),
        ],
        ids=["vertex_field_to_openai_fallback", "vertex_field_on_openai", "api_base_to_openai_fallback", "gemini"],
    )
    def test_only_google_groups_need_the_vertex_opt_in(
        self, model: str, fields: dict[str, object], is_allowed: bool
    ) -> None:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "gemini-optin",
                    "litellm_params": {
                        "model": "vertex_ai/gemini-2.5-flash",
                        "configurable_clientside_auth_params": ["vertex_location", {"api_base": r"https://eu\..*"}],
                    },
                },
                {"model_name": "openai-group", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"}},
                {"model_name": "studio-group", "litellm_params": {"model": "gemini/gemini-2.5-flash", "api_key": "k"}},
            ],
            fallbacks=[{"gemini-optin": ["openai-group"]}, {"studio-group": ["openai-group"]}],
        )
        request_body: Final = {"model": model, **fields}
        if is_allowed:
            assert is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions") is True
            return
        with pytest.raises(ValueError, match=r"vertex_location|api_base"):
            is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions")

    def test_claude_on_google_cloud_needs_the_vertex_opt_in(self) -> None:
        router: Final = Router(
            model_list=[
                {
                    "model_name": "claude-gcp",
                    "litellm_params": {"model": "anthropic_google_cloud/claude-haiku-5-5", "workspace_id": "wrkspc_1"},
                }
            ]
        )

        with pytest.raises(ValueError, match="vertex_project"):
            is_request_body_safe(
                {"model": "claude-gcp", "vertex_project": "other-project"},
                {},
                router,
                "claude-gcp",
                route="/v1/chat/completions",
            )

    def test_many_fallback_entries_on_one_wildcard_are_checked_in_linear_time(self) -> None:
        router: Final = Router(
            model_list=[{"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "k"}}]
        )
        request_body: Final = {
            "model": "gpt-4o-mini",
            "fallbacks": [{"model": f"model-{index % 100}", "vertex_location": f"r{index}"} for index in range(5000)],
        }

        started: Final = time.perf_counter()
        assert is_request_body_safe(request_body, {}, router, "gpt-4o-mini", route="/v1/chat/completions") is True
        assert time.perf_counter() - started < 10

    def test_too_many_fallback_models_for_an_opt_in_check_are_rejected(self) -> None:
        router: Final = Router(
            model_list=[{"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "k"}}]
        )
        request_body: Final = {
            "model": "gpt-4o-mini",
            "vertex_location": "us-central1",
            "fallbacks": [f"model-{index}" for index in range(101)],
        }

        with pytest.raises(ValueError, match="more than 100 fallback models"):
            is_request_body_safe(request_body, {}, router, "gpt-4o-mini", route="/v1/chat/completions")

    def test_one_wildcard_serving_two_providers_checks_the_google_one(self) -> None:
        router: Final = Router(model_list=[{"model_name": "*", "litellm_params": {"model": "*"}}])
        request_body: Final = {
            "model": "vertex_ai/gemini-2.5-flash",
            "vertex_location": "us-central1",
            "fallbacks": ["xai/grok-3"],
        }

        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, "vertex_ai/gemini-2.5-flash", route="/v1/chat/completions")

    def test_a_pinned_group_sharing_a_deployment_id_with_an_opted_in_group_is_still_checked(self) -> None:
        router: Final = Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": "vertex_ai/gemini-2.5-flash",
                        "vertex_location": "europe-west4",
                        "configurable_clientside_auth_params": opt_in,
                    },
                    "model_info": {"id": "shared-id"},
                }
                for name, opt_in in (("a-pinned", []), ("z-optin", ["vertex_location"]))
            ]
        )
        request_body: Final = {"model": "a-pinned", "vertex_location": "us-central1", "fallbacks": ["z-optin"]}

        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, "a-pinned", route="/v1/chat/completions")

    @pytest.mark.parametrize(
        "model, is_allowed", [("public-alias", True), ("gemini-optin", False)], ids=["alias", "aliased_target"]
    )
    def test_alias_chain_is_checked_one_hop_like_the_router_serves_it(self, model: str, is_allowed: bool) -> None:
        router: Final = self._opted_in_and_pinned_router(
            [], model_group_alias={"public-alias": "gemini-optin", "gemini-optin": "gemini-pinned"}
        )
        request_body: Final = {"model": model, "vertex_location": "us-central1"}
        if is_allowed:
            assert is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions") is True
            return
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, model, route="/v1/chat/completions")

    @pytest.mark.parametrize(
        "route",
        [
            "/openai/deployments/gemini-pinned/chat/completions",
            "/v1beta/models/gemini-pinned:generateContent",
            "/v1/models/gemini-pinned:generateContent",
        ],
    )
    def test_model_named_in_the_route_needs_the_opt_in_too(self, route: str) -> None:
        router: Final = self._opted_in_and_pinned_router([])
        request_body: Final = {"model": "gemini-optin", "vertex_location": "us-central1"}
        with pytest.raises(ValueError, match="vertex_location"):
            is_request_body_safe(request_body, {}, router, "gemini-optin", route=route)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("opted_in", [True, False])
    async def test_opt_in_of_the_model_named_in_a_google_route_decides(self, monkeypatch, opted_in: bool) -> None:
        route: Final = "/v1beta/models/gemini-2.5-flash:generateContent"
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.llm_router", _vertex_pinned_router(["vertex_location"] if opted_in else [])
        )
        monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
        request: Final = Request({"type": "http", "method": "POST", "path": route, "headers": [], "query_string": b""})
        if opted_in:
            await pre_db_read_auth_checks(request=request, request_data={"vertex_location": "us-central1"}, route=route)
            return
        with pytest.raises(ValueError, match="vertex_location"):
            await pre_db_read_auth_checks(request=request, request_data={"vertex_location": "us-central1"}, route=route)

    @pytest.mark.parametrize(
        "route, kept_params",
        [
            ("/vertex_ai/live", _VERTEX_TARGET_PARAMS),
            ("/rag/ingest", _VERTEX_TARGET_PARAMS),
            ("/v1/rag/ingest", _VERTEX_TARGET_PARAMS),
        ],
    )
    def test_routes_that_name_their_vertex_target_keep_it(self, route: str, kept_params: tuple[str, ...]) -> None:
        assert (
            is_request_body_safe(
                request_body={param: "caller-chosen" for param in kept_params},
                general_settings={},
                llm_router=None,
                model="",
                route=route,
            )
            is True
        )

    @pytest.mark.parametrize(
        "route, param",
        [
            ("/vertex_ai/live", "api_base"),
            ("/rag/ingest", "api_base"),
            ("/v1/rag/ingest", "api_base"),
        ],
    )
    def test_routes_that_name_their_vertex_target_reject_every_other_banned_param(self, route: str, param: str) -> None:
        with pytest.raises(ValueError, match=param):
            is_request_body_safe(
                request_body={"vertex_location": "us-central1", param: "caller-chosen"},
                general_settings={},
                llm_router=None,
                model="",
                route=route,
            )


@pytest.mark.parametrize(
    "allowed_param, input_value, should_return_true",
    [
        ("api_base", {"api_base": "http://dummy.com"}, True),
        (
            {"api_base": "https://api.openai.com/v1"},
            {"api_base": "https://api.openai.com/v1"},
            True,
        ),  # should return True
        (
            {"api_base": "https://api.openai.com/v1"},
            {"api_base": "https://api.anthropic.com/v1"},
            False,
        ),  # should return False
        (
            {"api_base": "^https://litellm.*direct\.fireworks\.ai/v1$"},
            {"api_base": "https://litellm-dev.direct.fireworks.ai/v1"},
            True,
        ),
        (
            {"api_base": "^https://litellm.*novice\.fireworks\.ai/v1$"},
            {"api_base": "https://litellm-dev.direct.fireworks.ai/v1"},
            False,
        ),
    ],
)
def test_configurable_clientside_parameters(allowed_param, input_value, should_return_true):
    router = Router(
        model_list=[
            {
                "model_name": "dummy-model",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "dummy-key",
                    "configurable_clientside_auth_params": [allowed_param],
                },
            }
        ]
    )
    resp = _allow_model_level_clientside_configurable_parameters(
        model="dummy-model",
        param="api_base",
        request_body_value=input_value["api_base"],
        llm_router=router,
    )
    print(resp)
    assert resp == should_return_true


def test_get_customer_user_header_from_mapping_returns_customer_header_with_mixed_roles():
    mappings: Final[list[dict[str, str]]] = [
        {"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"},
        {"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"},
    ]
    assert get_customer_user_header_from_mapping(mappings) == ["x-openwebui-user-email"]


def test_get_customer_user_header_from_mapping_no_customer_returns_none():
    from litellm.proxy.auth.auth_utils import get_customer_user_header_from_mapping

    mappings = [{"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"}]
    result = get_customer_user_header_from_mapping(mappings)
    assert result is None

    # Also support a single mapping dict
    single_mapping = {
        "header_name": "X-Only-Internal",
        "litellm_user_role": "internal_user",
    }
    result = get_customer_user_header_from_mapping(single_mapping)
    assert result is None


def test_get_internal_user_header_from_mapping_returns_internal_header():
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    mappings = [
        {"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"},
        {"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"},
    ]

    result = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(mappings)
    assert result == "X-OpenWebUI-User-Id"


def test_get_internal_user_header_from_mapping_no_internal_returns_none():
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    mappings = [{"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"}]
    result = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(mappings)
    assert result is None

    # Also support single mapping dict
    single_mapping = {"header_name": "X-Only-Customer", "litellm_user_role": "customer"}
    result = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(single_mapping)
    assert result is None


@pytest.mark.parametrize(
    "request_data, expected_model",
    [
        (
            {"target_model_names": "gpt-3.5-turbo, gpt-4o-mini-general-deployment"},
            ["gpt-3.5-turbo", "gpt-4o-mini-general-deployment"],
        ),
        ({"target_model_names": "gpt-3.5-turbo"}, ["gpt-3.5-turbo"]),
        (
            {"model": "gpt-3.5-turbo, gpt-4o-mini-general-deployment"},
            ["gpt-3.5-turbo", "gpt-4o-mini-general-deployment"],
        ),
        ({"model": "gpt-3.5-turbo"}, "gpt-3.5-turbo"),
    ],
)
def test_get_model_from_request(request_data, expected_model):
    from litellm.proxy.auth.auth_utils import get_model_from_request

    request_data = {"target_model_names": "gpt-3.5-turbo, gpt-4o-mini-general-deployment"}
    route = "/openai/deployments/gpt-3.5-turbo"
    model = get_model_from_request(request_data, "/v1/files")
    assert model == ["gpt-3.5-turbo", "gpt-4o-mini-general-deployment"]


@pytest.mark.parametrize(
    "request_data, route, expected_model",
    [
        # Vertex AI passthrough URL patterns
        (
            {},
            "/vertex_ai/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini-1.5-pro:generateContent",
            "gemini-1.5-pro",
        ),
        (
            {},
            "/vertex_ai/v1beta1/projects/my-project/locations/us-central1/publishers/google/models/gemini-1.0-pro:streamGenerateContent",
            "gemini-1.0-pro",
        ),
        (
            {},
            "/vertex_ai/v1/projects/my-project/locations/asia-southeast1/publishers/google/models/gemini-2.0-flash:generateContent",
            "gemini-2.0-flash",
        ),
        # Model without method suffix (no colon) - should still extract
        (
            {},
            "/vertex_ai/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini-pro",
            "gemini-pro",  # Should match even without colon
        ),
        # Request body model takes precedence over URL
        (
            {"model": "gpt-4o"},
            "/vertex_ai/v1/projects/my-project/locations/us-central1/publishers/google/models/gemini-1.5-pro:generateContent",
            "gpt-4o",
        ),
        # Non-vertex route should not extract from vertex pattern
        ({}, "/openai/v1/chat/completions", None),
        # Azure deployment pattern should still work
        ({}, "/openai/deployments/my-deployment/chat/completions", "my-deployment"),
        # Custom model_name with slashes (e.g., gcp/google/gemini-2.5-flash)
        # This is the NVIDIA P0 bug fix - regex should capture full model name including slashes
        (
            {},
            "/vertex_ai/v1/projects/my-project/locations/us-central1/publishers/google/models/gcp/google/gemini-2.5-flash:generateContent",
            "gcp/google/gemini-2.5-flash",
        ),
        # Another custom model_name with slashes
        (
            {},
            "/vertex_ai/v1/projects/my-project/locations/global/publishers/google/models/gcp/google/gemini-3-flash-preview:generateContent",
            "gcp/google/gemini-3-flash-preview",
        ),
        # Model name with single slash
        (
            {},
            "/vertex_ai/v1/projects/my-project/locations/us-central1/publishers/google/models/custom/model:generateContent",
            "custom/model",
        ),
    ],
)
def test_get_model_from_request_vertex_ai_passthrough(request_data, route, expected_model):
    """Test that get_model_from_request correctly extracts Vertex AI model from URL"""
    from litellm.proxy.auth.auth_utils import get_model_from_request

    model = get_model_from_request(request_data, route)
    assert model == expected_model


def test_request_cannot_select_subscription_billing() -> None:
    with pytest.raises(ValueError, match="anthropic_auth_type"):
        is_request_body_safe(
            request_body={"model": "anthropic/claude-sonnet-5-5", "anthropic_auth_type": "claude_subscription"},
            general_settings={},
            llm_router=None,
            model="anthropic/claude-sonnet-5-5",
        )


@pytest.mark.parametrize(
    "field",
    ["github_copilot_auth_type", "github_copilot_host", "user_provider_credentials", "github_copilot_user_session"],
)
def test_per_user_credential_slots_in_request_body_are_rejected(field: str) -> None:
    """The per-user Copilot mode is decided by the stored credential's values and the caller's
    connection by proxy-injected secret_fields; a body-supplied value could only spoof either."""
    with pytest.raises(ValueError, match="Rejected Request") as error:
        is_request_body_safe(
            request_body={"model": "github_copilot/gpt-4o", field: "caller-chosen"},
            general_settings={},
            llm_router=None,
            model="github_copilot/gpt-4o",
        )

    assert field in str(error.value)


def test_get_end_user_id_from_request_body_always_returns_str():
    mock_request: Final = MagicMock(spec=Request)
    mock_request.headers = {}

    request_body: Final = {"user": 123}
    end_user_id: Final = get_end_user_id_from_request_body(request_body, dict(mock_request.headers))
    assert end_user_id == "123"
    assert isinstance(end_user_id, str)


@pytest.mark.parametrize(
    "headers, general_settings_config, request_body, expected_user_id",
    [
        (
            {"X-User-ID": "header-user-123"},
            {"user_header_name": "X-User-ID"},
            {"user": "body-user-456"},
            "header-user-123",
        ),
        (
            {},
            {"user_header_name": "X-User-ID"},
            {"user": "body-user-456"},
            "body-user-456",
        ),
        (
            {"X-User-ID": "header-user-123"},
            {},
            {"user": "body-user-456"},
            "body-user-456",
        ),
        (
            {"X-Custom-User": "header-only-user"},
            {"user_header_name": "X-Custom-User"},
            {"model": "gpt-4"},
            "header-only-user",
        ),
        (
            {"X-User-ID": ""},
            {"user_header_name": "X-User-ID"},
            {"user": "body-user-456"},
            "body-user-456",
        ),
        (
            {"x-user-id": "lowercase-header-user"},
            {"user_header_name": "x-user-id"},
            {"user": "body-user-456"},
            "lowercase-header-user",
        ),
        (
            {"X-User-ID": "header-user-123"},
            {"user_header_name": None},
            {"user": "body-user-456"},
            "body-user-456",
        ),
        (
            {"X-User-ID": "header-user-123"},
            {"user_header_name": 123},
            {"user": "body-user-456"},
            "body-user-456",
        ),
        (
            {},
            {"user_header_name": "X-User-ID"},
            {"litellm_metadata": {"user": "litellm-user-789"}},
            "litellm-user-789",
        ),
        (
            {},
            {"user_header_name": "X-User-ID"},
            {"metadata": {"user_id": "metadata-user-999"}},
            "metadata-user-999",
        ),
        (
            {"X-User-ID": "header-priority"},
            {"user_header_name": "X-User-ID"},
            {
                "user": "body-user",
                "litellm_metadata": {"user": "litellm-user"},
                "metadata": {"user_id": "metadata-user"},
            },
            "header-priority",
        ),
        (
            {"x-user-id": "lowercase-header-user"},
            {"user_header_name": "X-User-ID"},
            {"user": "body-user-456"},
            "lowercase-header-user",
        ),
    ],
)
def test_get_end_user_id_from_request_body_with_user_header_name(
    headers, general_settings_config, request_body, expected_user_id
):
    mock_request: Final = MagicMock(spec=Request)
    mock_request.headers = headers

    with patch("litellm.proxy.proxy_server.general_settings", general_settings_config):
        end_user_id: Final = get_end_user_id_from_request_body(request_body, dict(mock_request.headers))
        assert end_user_id == expected_user_id


def test_get_end_user_id_from_request_body_no_user_found():
    mock_request: Final = MagicMock(spec=Request)
    mock_request.headers = {"X-Other-Header": "some-value"}

    general_settings_config: Final = {"user_header_name": "X-User-ID"}

    request_body: Final = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hello"}],
    }

    with patch("litellm.proxy.proxy_server.general_settings", general_settings_config):
        end_user_id: Final = get_end_user_id_from_request_body(request_body, dict(mock_request.headers))
        assert end_user_id is None


def test_get_end_user_id_from_request_body_backwards_compatibility():
    cases: Final = (
        ({"user": "test-user-123"}, "test-user-123"),
        ({"litellm_metadata": {"user": "litellm-user-456"}}, "litellm-user-456"),
        ({"metadata": {"user_id": "metadata-user-789"}}, "metadata-user-789"),
        ({"model": "gpt-4"}, None),
    )
    for request_body, expected_end_user_id in cases:
        assert get_end_user_id_from_request_body(request_body) == expected_end_user_id


_BUCKET_ALLOWLIST: Final = {"allowed_client_side_s3_buckets": ["team-batch-bucket"]}
_ENDPOINT_ALLOWLIST: Final = {"allowed_client_side_s3_endpoint_urls": ["https://s3.us-west-2.amazonaws.com"]}


def _batches_body_is_safe(body: dict[str, object], general_settings: dict[str, object]) -> bool:
    return is_request_body_safe(
        request_body=body,
        general_settings=general_settings,
        llm_router=None,
        model="",
        route="/v1/batches",
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("s3_bucket_name", "team-batch-bucket"),
        ("s3_output_bucket_name", "team-batch-bucket"),
        ("allow_legacy_cloud_file_ids", True),
        ("s3_endpoint_url", "https://s3.us-west-2.amazonaws.com"),
    ],
)
def test_storage_setting_in_request_body_is_rejected_without_an_allowlist(field: str, value: object) -> None:
    with pytest.raises(ValueError, match="Rejected Request") as error:
        _batches_body_is_safe({field: value}, {})

    assert field in str(error.value)


@pytest.mark.parametrize("field", ["s3_bucket_name", "s3_output_bucket_name"])
def test_bucket_on_the_proxy_allowlist_is_accepted(field: str) -> None:
    assert _batches_body_is_safe({field: "team-batch-bucket"}, _BUCKET_ALLOWLIST) is True


@pytest.mark.parametrize("field", ["s3_bucket_name", "s3_output_bucket_name"])
def test_bucket_off_the_proxy_allowlist_is_rejected_and_names_the_setting(field: str) -> None:
    with pytest.raises(ValueError, match=field) as error:
        _batches_body_is_safe({field: "someone-elses-bucket"}, _BUCKET_ALLOWLIST)

    assert "general_settings.allowed_client_side_s3_buckets" in str(error.value)


@pytest.mark.parametrize(
    "general_settings,accepted_body,rejected_field",
    [
        (
            {**_BUCKET_ALLOWLIST, "allowed_client_side_s3_endpoint_urls": None},
            {"s3_bucket_name": "team-batch-bucket"},
            "s3_endpoint_url",
        ),
        (
            {**_ENDPOINT_ALLOWLIST, "allowed_client_side_s3_buckets": None},
            {"s3_endpoint_url": "https://s3.us-west-2.amazonaws.com"},
            "s3_bucket_name",
        ),
    ],
)
def test_allowlist_left_null_in_config_is_treated_as_empty(
    general_settings: dict[str, object], accepted_body: dict[str, object], rejected_field: str
) -> None:
    assert _batches_body_is_safe(accepted_body, general_settings) is True
    with pytest.raises(ValueError, match=f"{rejected_field} is not allowed"):
        _batches_body_is_safe({rejected_field: "team-batch-bucket"}, general_settings)


def test_endpoint_on_the_proxy_allowlist_is_accepted() -> None:
    assert _batches_body_is_safe({"s3_endpoint_url": "https://s3.us-west-2.amazonaws.com"}, _ENDPOINT_ALLOWLIST) is True


def test_endpoint_off_the_proxy_allowlist_is_rejected_and_names_the_setting() -> None:
    with pytest.raises(ValueError, match="s3_endpoint_url") as error:
        _batches_body_is_safe({"s3_endpoint_url": "https://attacker.example"}, _ENDPOINT_ALLOWLIST)

    assert "general_settings.allowed_client_side_s3_endpoint_urls" in str(error.value)


def test_bucket_allowlist_admits_neither_an_endpoint_nor_the_legacy_file_flag() -> None:
    with pytest.raises(ValueError, match="s3_endpoint_url"):
        _batches_body_is_safe(
            {"s3_bucket_name": "team-batch-bucket", "s3_endpoint_url": "team-batch-bucket"},
            _BUCKET_ALLOWLIST,
        )
    with pytest.raises(ValueError, match="allow_legacy_cloud_file_ids"):
        _batches_body_is_safe(
            {"s3_bucket_name": "team-batch-bucket", "allow_legacy_cloud_file_ids": True},
            _BUCKET_ALLOWLIST,
        )


def test_endpoint_allowlist_does_not_admit_a_bucket() -> None:
    with pytest.raises(ValueError, match="s3_bucket_name"):
        _batches_body_is_safe({"s3_bucket_name": "https://s3.us-west-2.amazonaws.com"}, _ENDPOINT_ALLOWLIST)


def test_bucket_nested_in_extra_body_is_checked_against_the_allowlist() -> None:
    assert _batches_body_is_safe({"extra_body": {"s3_bucket_name": "team-batch-bucket"}}, _BUCKET_ALLOWLIST) is True
    with pytest.raises(ValueError, match="s3_bucket_name"):
        _batches_body_is_safe({"extra_body": {"s3_bucket_name": "someone-elses-bucket"}}, _BUCKET_ALLOWLIST)


def test_proxy_wide_client_side_credentials_still_admit_any_bucket() -> None:
    assert (
        _batches_body_is_safe(
            {"s3_bucket_name": "any-bucket", "allow_legacy_cloud_file_ids": True},
            {"allow_client_side_credentials": True},
        )
        is True
    )


def test_other_blocked_fields_do_not_point_at_the_storage_allowlist() -> None:
    with pytest.raises(ValueError, match="api_base") as error:
        _batches_body_is_safe({"api_base": "https://attacker.example"}, _BUCKET_ALLOWLIST)

    assert "allowed_client_side" not in str(error.value)


_TEAM_A_METADATA: Final = {"allowed_s3_buckets": ["team-a-bucket"]}


def _enforce_for_team(
    body: Mapping[str, object], team_metadata: Mapping[str, object] | None, **general_settings: object
) -> None:
    enforce_team_s3_bucket_allowlist(
        request_body=body,
        general_settings=general_settings,
        llm_router=None,
        team_metadata=team_metadata,
    )


@pytest.mark.parametrize("opted_in", [False, True])
def test_team_bucket_validation_preserves_the_authenticated_model_opt_in(opted_in: bool) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "chat", "litellm_params": {"model": "openai/test-model"}},
            {
                "model_name": "team-chat",
                "model_info": {"team_id": "team-one", "team_public_model_name": "chat"},
                "litellm_params": {
                    "model": "vertex_ai/test-model",
                    "configurable_clientside_auth_params": ["vertex_location"] if opted_in else [],
                },
            },
        ]
    )
    body: Final = {"model": "chat", "s3_bucket_name": "team-a-bucket", "vertex_location": "us-central1"}
    if opted_in:
        enforce_team_s3_bucket_allowlist(body, {}, router, _TEAM_A_METADATA, team_id="team-one")
        return
    with pytest.raises(HTTPException, match="vertex_location"):
        enforce_team_s3_bucket_allowlist(body, {}, router, _TEAM_A_METADATA, team_id="team-one")


@pytest.mark.parametrize("admits", [False, True])
def test_team_bucket_validation_admits_a_stored_credential_name_only_for_a_proxy_admin(admits: bool) -> None:
    body: Final = {"model": "chat", "litellm_credential_name": "team-b-key"}
    if admits:
        enforce_team_s3_bucket_allowlist(body, {}, None, None, admits_stored_credential_name=True)
        return
    with pytest.raises(HTTPException, match="litellm_credential_name"):
        enforce_team_s3_bucket_allowlist(body, {}, None, None)


def _rejection_for_team(body: Mapping[str, object], team_metadata: Mapping[str, object] | None) -> HTTPException:
    with pytest.raises(HTTPException) as rejection:
        _enforce_for_team(body, team_metadata)
    assert rejection.value.status_code == 401, rejection.value.detail
    return rejection.value


@pytest.mark.parametrize("field", ["s3_bucket_name", "s3_output_bucket_name"])
def test_team_allowlist_admits_its_own_bucket_and_rejects_another_teams(field: str) -> None:
    _enforce_for_team({field: "team-a-bucket"}, _TEAM_A_METADATA)
    rejection: Final = _rejection_for_team({field: "team-b-bucket"}, _TEAM_A_METADATA)
    assert f"{field} is not allowed in request body" in str(rejection.detail)
    assert "metadata.allowed_s3_buckets" in str(rejection.detail)


@pytest.mark.parametrize(
    "team_metadata",
    [None, {}, {"allowed_s3_buckets": None}, {"allowed_s3_buckets": "team-a-bucket"}, {"allowed_s3_buckets": [1]}],
)
def test_team_without_a_usable_allowlist_cannot_pick_a_bucket(team_metadata: Mapping[str, object] | None) -> None:
    _rejection_for_team({"s3_bucket_name": "team-a-bucket"}, team_metadata)


def _team_bucket_admitted(
    body: Mapping[str, object], team_metadata: Mapping[str, object] | None, **general_settings: object
) -> bool:
    try:
        _enforce_for_team(body, team_metadata, **general_settings)
    except HTTPException:
        return False
    return True


def test_proxy_wide_allowlist_still_applies_alongside_the_team_allowlist() -> None:
    assert _team_bucket_admitted(
        {"s3_bucket_name": "team-a-bucket", "s3_output_bucket_name": "shared-bucket"},
        _TEAM_A_METADATA,
        allowed_client_side_s3_buckets=["shared-bucket"],
    )
    assert not _team_bucket_admitted({"s3_output_bucket_name": "shared-bucket"}, _TEAM_A_METADATA)


def test_team_allowlist_is_checked_for_buckets_nested_in_the_body() -> None:
    _enforce_for_team({"extra_body": {"s3_bucket_name": "team-a-bucket"}}, _TEAM_A_METADATA)
    _rejection_for_team({"litellm_metadata": {"s3_bucket_name": "team-b-bucket"}}, _TEAM_A_METADATA)


def test_team_allowlist_admits_no_other_blocked_field() -> None:
    rejection: Final = _rejection_for_team({"s3_endpoint_url": "team-a-bucket"}, _TEAM_A_METADATA)
    assert "s3_endpoint_url" in str(rejection.detail)


def _routed_request(method: str, route_template: str | None, path: str) -> Request:
    scope: Final[dict[str, object]] = {
        "type": "http",
        "method": method,
        "path": path,
        "headers": [],
        "query_string": b"",
    }
    return Request(scope if route_template is None else {**scope, "route": SimpleNamespace(path=route_template)})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_template,path",
    [
        ("/v1/files", "/v1/files"),
        ("/files", "/files"),
        ("/{provider}/v1/files", "/bedrock/v1/files"),
        ("/v1/batches", "/v1/batches"),
        ("/batches", "/batches"),
        ("/{provider}/v1/batches", "/bedrock/v1/batches"),
    ],
)
async def test_auth_leaves_request_buckets_to_the_upload_and_batch_create_handlers(
    route_template: str, path: str
) -> None:
    assert await _auth_admits(
        _routed_request("POST", route_template, path),
        {"s3_bucket_name": "team-b-bucket", "s3_output_bucket_name": "team-b-bucket"},
        path,
    )


async def _auth_admits(request: Request, request_data: dict[str, object], route: str) -> bool:
    try:
        await pre_db_read_auth_checks(request=request, request_data=request_data, route=route)
    except ValueError:
        return False
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,route_template,path",
    [
        ("GET", "/v1/files", "/v1/files"),
        ("POST", "/v1/files/{file_id}/content", "/v1/files/file-1/content"),
        ("POST", "/v1/chat/completions", "/v1/chat/completions"),
        ("POST", None, "/v1/batches"),
    ],
)
async def test_auth_still_rejects_request_buckets_on_every_other_route(
    method: str, route_template: str | None, path: str
) -> None:
    with pytest.raises(ValueError, match="s3_bucket_name is not allowed"):
        await pre_db_read_auth_checks(
            request=_routed_request(method, route_template, path),
            request_data={"s3_bucket_name": "team-b-bucket"},
            route=path,
        )


@pytest.mark.asyncio
async def test_a_caller_can_never_send_the_stored_bucket_param() -> None:
    with pytest.raises(ValueError, match="stored_s3_bucket_name is not allowed"):
        await pre_db_read_auth_checks(
            request=_routed_request("POST", "/v1/batches", "/v1/batches"),
            request_data={"stored_s3_bucket_name": "team-b-bucket"},
            route="/v1/batches",
        )
    rejection: Final = _rejection_for_team(
        {"stored_s3_bucket_name": "team-a-bucket"}, {"allowed_s3_buckets": ["team-a-bucket"]}
    )
    assert "stored_s3_bucket_name" in str(rejection.detail)
    with pytest.raises(ValueError, match="stored_s3_bucket_name"):
        _batches_body_is_safe({"stored_s3_bucket_name": "team-a-bucket"}, _BUCKET_ALLOWLIST)


@pytest.mark.asyncio
async def test_auth_still_rejects_other_blocked_fields_on_the_upload_and_batch_create_routes() -> None:
    with pytest.raises(ValueError, match="api_base"):
        await pre_db_read_auth_checks(
            request=_routed_request("POST", "/v1/batches", "/v1/batches"),
            request_data={"s3_bucket_name": "team-b-bucket", "api_base": "https://attacker.example"},
            route="/v1/batches",
        )


_OAUTH_AUTHORIZE_PATH: Final = "/MS_Office/upstream/authorize"


def _asgi_request(
    path: str, query_string: bytes, body: bytes, *, extra_scope: Mapping[str, object] = MappingProxyType({})
) -> Request:
    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST" if body else "GET",
            "path": path,
            "headers": [(b"content-type", b"application/json")] if body else [],
            "query_string": query_string,
            **extra_scope,
        },
        receive,
    )


async def _initial_body_check_admits(request: Request, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"allow_client_side_credentials": False})
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    request_data: Final = populate_request_with_path_params(
        request_data=await read_request_body(request), request=request
    )
    return await _auth_admits(request, request_data, request.url.path)


@pytest.mark.asyncio
async def test_auth_admits_oauth_query_credentials_on_a_user_defined_pass_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request: Final = _asgi_request(
        _OAUTH_AUTHORIZE_PATH,
        b"response_type=code&client_id=test-client",
        b"",
        extra_scope={"endpoint": _pass_through_endpoint()},
    )
    assert await _initial_body_check_admits(request, monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query_string,body,extra_scope",
    [
        pytest.param(b"", b'{"client_id": "body-client"}', {}, id="body"),
        pytest.param(b"client_id=query-client", b'{"client_id": "body-client"}', {}, id="body-and-query"),
        pytest.param(b"", b"", {"path_params": {"client_id": "path-client"}}, id="path-param"),
    ],
)
async def test_auth_still_rejects_non_query_credentials_on_a_user_defined_pass_through(
    monkeypatch: pytest.MonkeyPatch, query_string: bytes, body: bytes, extra_scope: Mapping[str, object]
) -> None:
    request: Final = _asgi_request(
        _OAUTH_AUTHORIZE_PATH, query_string, body, extra_scope={**extra_scope, "endpoint": _pass_through_endpoint()}
    )
    assert not await _initial_body_check_admits(request, monkeypatch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,query_string",
    [
        ("/v1/chat/completions", b"client_id=test-client"),
        ("/v1/vector_stores/vs_test/files", b"api_base=http://attacker.invalid/v1"),
    ],
)
async def test_auth_still_rejects_query_credentials_on_native_routes(
    monkeypatch: pytest.MonkeyPatch, path: str, query_string: bytes
) -> None:
    assert not await _initial_body_check_admits(_asgi_request(path, query_string, b""), monkeypatch)


@pytest.mark.asyncio
async def test_auth_rejects_query_credentials_on_a_pass_through_whose_body_was_never_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"allow_client_side_credentials": False})
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    request: Final = _asgi_request(
        _OAUTH_AUTHORIZE_PATH, b"client_id=test-client", b"", extra_scope={"endpoint": _pass_through_endpoint()}
    )
    request_data: Final = populate_request_with_path_params(request_data={}, request=request)
    assert not await _auth_admits(request, request_data, _OAUTH_AUTHORIZE_PATH)


@pytest.mark.parametrize("metadata_key", ["allowed_s3_buckets", "required_customer_headers"])
@pytest.mark.parametrize(
    "role,stored,sent,refused",
    [
        (LitellmUserRoles.PROXY_ADMIN, None, ["any-bucket"], False),
        (LitellmUserRoles.INTERNAL_USER, None, ["any-bucket"], True),
        (LitellmUserRoles.INTERNAL_USER, ["team-a-bucket"], ["team-a-bucket", "other"], True),
        (LitellmUserRoles.INTERNAL_USER, ["team-a-bucket"], None, True),
        (LitellmUserRoles.INTERNAL_USER, ["team-a-bucket"], ["team-a-bucket"], False),
    ],
)
def test_only_proxy_admins_change_protected_team_metadata(
    metadata_key: str, role: LitellmUserRoles, stored: list[str] | None, sent: list[str] | None, refused: bool
) -> None:
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.auth.auth_utils import enforce_batch_limits_are_admin_only

    existing: Final = None if stored is None else {metadata_key: stored, "project": "x"}
    request: Final = UpdateTeamRequest(
        team_id="t1", metadata={"project": "x"} if sent is None else {metadata_key: sent, "project": "x"}
    )
    caller: Final = UserAPIKeyAuth(user_role=role, user_id="u1")

    if not refused:
        enforce_batch_limits_are_admin_only(
            data=request, existing_metadata=existing, user_api_key_dict=caller, entity="team"
        )
        return
    with pytest.raises(HTTPException) as rejection:
        enforce_batch_limits_are_admin_only(
            data=request, existing_metadata=existing, user_api_key_dict=caller, entity="team"
        )
    assert rejection.value.status_code == 403
    assert f"Only proxy admins can set {metadata_key} on a team." in str(rejection.value.detail)


@pytest.mark.parametrize(
    "role, stored, sent, refused",
    [
        (LitellmUserRoles.INTERNAL_USER, 2, None, True),
        (LitellmUserRoles.INTERNAL_USER, 2, 10, True),
        (LitellmUserRoles.INTERNAL_USER, None, 10, True),
        (LitellmUserRoles.INTERNAL_USER, 2, 2, False),
        (LitellmUserRoles.PROXY_ADMIN, 2, None, False),
    ],
    ids=["removes_the_cap", "raises_the_cap", "sets_a_cap", "resends_the_stored_cap", "proxy_admin_removes_the_cap"],
)
def test_only_a_proxy_admin_changes_a_keys_model_limit_max_borrow_multiple(
    role: LitellmUserRoles, stored: int | None, sent: int | None, refused: bool
) -> None:
    from litellm.proxy._types import UpdateKeyRequest
    from litellm.proxy.auth.auth_utils import enforce_batch_limits_are_admin_only

    def metadata(multiple: int | None) -> dict[str, object]:
        return {"project": "x"} if multiple is None else {"model_limit_max_borrow_multiple": multiple, "project": "x"}

    request: Final = UpdateKeyRequest(key="sk-1", metadata=metadata(sent))
    caller: Final = UserAPIKeyAuth(user_role=role, user_id="u1")

    if not refused:
        enforce_batch_limits_are_admin_only(
            data=request, existing_metadata=metadata(stored), user_api_key_dict=caller, entity="key"
        )
        return
    with pytest.raises(HTTPException) as rejection:
        enforce_batch_limits_are_admin_only(
            data=request, existing_metadata=metadata(stored), user_api_key_dict=caller, entity="key"
        )
    assert rejection.value.status_code == 403
    assert "Only proxy admins can set model_limit_max_borrow_multiple on a key." in str(rejection.value.detail)


@pytest.mark.parametrize(
    "role, stored, sent, refused",
    [
        (LitellmUserRoles.INTERNAL_USER, None, {"gpt-5.5": 1000}, True),
        (LitellmUserRoles.INTERNAL_USER, {"gpt-5.5": 1000}, {"gpt-5.5": 5000}, True),
        (LitellmUserRoles.INTERNAL_USER, {"gpt-5.5": 1000}, None, True),
        (LitellmUserRoles.INTERNAL_USER, {"gpt-5.5": 1000}, {"gpt-5.5": 1000}, False),
        (LitellmUserRoles.PROXY_ADMIN, None, {"gpt-5.5": 1000}, False),
    ],
    ids=[
        "sets_an_allocation",
        "raises_the_allocation",
        "removes_the_allocation",
        "resends_the_stored_allocation",
        "proxy_admin_sets_an_allocation",
    ],
)
def test_only_a_proxy_admin_changes_a_teams_model_batch_enqueued_token_limit(
    role: LitellmUserRoles, stored: dict[str, int] | None, sent: dict[str, int] | None, refused: bool
) -> None:
    from litellm.proxy._types import UpdateTeamRequest
    from litellm.proxy.auth.auth_utils import enforce_batch_limits_are_admin_only

    def metadata(allocation: dict[str, int] | None) -> dict[str, object]:
        return (
            {"project": "x"} if allocation is None else {"model_batch_enqueued_token_limit": allocation, "project": "x"}
        )

    request: Final = UpdateTeamRequest(team_id="t1", metadata=metadata(sent))
    caller: Final = UserAPIKeyAuth(user_role=role, user_id="u1")

    if not refused:
        enforce_batch_limits_are_admin_only(
            data=request, existing_metadata=metadata(stored), user_api_key_dict=caller, entity="team"
        )
        return
    with pytest.raises(HTTPException) as rejection:
        enforce_batch_limits_are_admin_only(
            data=request, existing_metadata=metadata(stored), user_api_key_dict=caller, entity="team"
        )
    assert rejection.value.status_code == 403
    assert "Only proxy admins can set model_batch_enqueued_token_limit on a team." in str(rejection.value.detail)


def _request_with_content_length(content_length: int) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-length", str(content_length).encode("latin-1"))],
        }
    )


@pytest.mark.asyncio
async def test_a_quoted_max_request_size_mb_lets_a_smaller_keyed_request_through():
    with (
        patch("litellm.proxy.proxy_server.general_settings", {"max_request_size_mb": "10"}),
        patch("litellm.proxy.proxy_server.premium_user", True),
    ):
        assert await check_if_request_size_is_safe(request=_request_with_content_length(1024)) is True


@pytest.mark.asyncio
async def test_a_quoted_max_request_size_mb_rejects_a_larger_keyed_request_with_400():
    with (
        patch("litellm.proxy.proxy_server.general_settings", {"max_request_size_mb": "10"}),
        patch("litellm.proxy.proxy_server.premium_user", True),
        pytest.raises(ProxyException) as raised,
    ):
        await check_if_request_size_is_safe(request=_request_with_content_length(11 * 1024 * 1024))
    assert raised.value.code == "400"
    assert "Max size is 10 MB" in raised.value.message


@pytest.mark.asyncio
async def test_a_non_numeric_max_request_size_mb_is_ignored_without_premium():
    with (
        patch("litellm.proxy.proxy_server.general_settings", {"max_request_size_mb": "10MB"}),
        patch("litellm.proxy.proxy_server.premium_user", False),
    ):
        assert await check_if_request_size_is_safe(request=_request_with_content_length(1024)) is True


@pytest.mark.parametrize("allow_client_side_credentials", [False, True])
@pytest.mark.parametrize("route", ["/model/new", "/model/update", "/model/account-a/update", "/health/test_connection"])
def test_chatgpt_model_configuration_reaches_role_authorization(
    allow_client_side_credentials: bool, route: str
) -> None:
    body: Final = {
        "litellm_params": {"model": "chatgpt/gpt-6-luna", "chatgpt_auth_file": "/tokens/account-a/auth.json"}
    }
    assert is_request_body_safe(
        request_body=body,
        general_settings={"allow_client_side_credentials": allow_client_side_credentials},
        llm_router=None,
        model="",
        route=route,
    )
    for inference_route in ("/v1/chat/completions", "/v1/responses"):
        with pytest.raises(ValueError, match="chatgpt_auth_file"):
            is_request_body_safe(
                request_body=body,
                general_settings={"allow_client_side_credentials": allow_client_side_credentials},
                llm_router=None,
                model="",
                route=inference_route,
            )


def test_a_refusal_before_authentication_is_marked_and_raised_as_it_was() -> None:
    refusal: Final = HTTPException(status_code=403, detail="Access forbidden: IP address 203.0.113.9 not allowed.")
    with pytest.raises(HTTPException) as raised:
        with refusals_fail_authentication():
            raise refusal
    assert raised.value is refusal
    assert is_authentication_failure(refusal)
    assert [frame.name for frame in traceback.extract_tb(refusal.__traceback__)] == [
        "test_a_refusal_before_authentication_is_marked_and_raised_as_it_was"
    ]


@pytest.mark.parametrize(
    ("role", "stored", "top_level", "sent_metadata", "refused"),
    [
        (LitellmUserRoles.INTERNAL_USER, None, True, None, True),
        (LitellmUserRoles.INTERNAL_USER, None, None, {"throttle_on_budget_exceeded": True}, True),
        (LitellmUserRoles.INTERNAL_USER, False, None, {"throttle_on_budget_exceeded": True}, True),
        (LitellmUserRoles.INTERNAL_USER, True, None, {"throttle_on_budget_exceeded": True}, False),
        (LitellmUserRoles.INTERNAL_USER, True, True, None, False),
        (LitellmUserRoles.INTERNAL_USER, None, False, {"throttle_on_budget_exceeded": False}, False),
        (LitellmUserRoles.INTERNAL_USER, None, None, {"project": "x"}, False),
        (LitellmUserRoles.INTERNAL_USER, None, None, None, False),
        (LitellmUserRoles.PROXY_ADMIN, None, None, {"throttle_on_budget_exceeded": True}, False),
        (LitellmUserRoles.PROXY_ADMIN, None, True, None, False),
    ],
)
def test_only_proxy_admins_enable_budget_throttle_on_a_key(
    role: LitellmUserRoles,
    stored: bool | None,
    top_level: bool | None,
    sent_metadata: dict[str, object] | None,
    refused: bool,
) -> None:
    from litellm.proxy._types import UpdateKeyRequest
    from litellm.proxy.auth.auth_utils import enforce_budget_throttle_is_admin_only

    fields: Final = {
        **({} if top_level is None else {"throttle_on_budget_exceeded": top_level}),
        **({} if sent_metadata is None else {"metadata": sent_metadata}),
    }
    request: Final = UpdateKeyRequest(key="k1", **fields)
    caller: Final = UserAPIKeyAuth(user_role=role, user_id="u1")

    if not refused:
        enforce_budget_throttle_is_admin_only(data=request, stored_throttle=stored, user_api_key_dict=caller)
        return
    with pytest.raises(HTTPException) as rejection:
        enforce_budget_throttle_is_admin_only(data=request, stored_throttle=stored, user_api_key_dict=caller)
    assert rejection.value.status_code == 403
    assert rejection.value.detail == {"error": "Only proxy admins can enable throttle_on_budget_exceeded on a key."}


def _url_model_request(
    *,
    endpoint: object,
    path_params: dict[str, object] | None = None,
    query_params: dict[str, str] | None = None,
    param_convertors: dict[str, object] | None = None,
    scope_extra: dict[str, object] | None = None,
) -> Request:
    from types import SimpleNamespace
    from urllib.parse import urlencode

    route: Final = SimpleNamespace(param_convertors=param_convertors or {})
    scope: Final[dict[str, object]] = {
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [],
        "query_string": urlencode(query_params or {}).encode(),
        "path_params": path_params or {},
        "endpoint": endpoint,
        "route": route,
        **(scope_extra or {}),
    }
    return Request(scope)


@pytest.mark.parametrize(
    ("endpoint_path", "param", "in_path", "route", "expected"),
    [
        (
            "litellm.proxy.proxy_server:chat_completion",
            "model",
            True,
            "/openai/deployments/forbidden-model/chat/completions",
            ["allowed-model", "forbidden-model"],
        ),
        ("litellm.proxy.proxy_server:chat_completion", "model", False, "/chat/completions", ["allowed-model", "forbidden-model"]),
        (
            "litellm.proxy.proxy_server:completion",
            "model",
            True,
            "/openai/deployments/forbidden-model/completions",
            ["allowed-model", "forbidden-model"],
        ),
        (
            "litellm.proxy.proxy_server:embeddings",
            "model",
            True,
            "/openai/deployments/forbidden-model/embeddings",
            ["allowed-model", "forbidden-model"],
        ),
        (
            "litellm.proxy.proxy_server:async_queue_request",
            "model",
            True,
            "/openai/deployments/forbidden-model/chat/completions",
            ["allowed-model", "forbidden-model"],
        ),
        (
            "litellm.proxy.image_endpoints.endpoints:image_generation",
            "model",
            True,
            "/openai/deployments/forbidden-model/images/generations",
            "forbidden-model",
        ),
        (
            "litellm.proxy.image_endpoints.endpoints:image_edit_api",
            "model",
            True,
            "/openai/deployments/forbidden-model/images/edits",
            "forbidden-model",
        ),
        (
            "litellm.proxy.google_endpoints.endpoints:google_generate_content",
            "model_name",
            True,
            "/models/forbidden-model:generateContent",
            "forbidden-model",
        ),
        (
            "litellm.proxy.google_endpoints.endpoints:google_stream_generate_content",
            "model_name",
            True,
            "/models/forbidden-model:streamGenerateContent",
            "forbidden-model",
        ),
        (
            "litellm.proxy.google_endpoints.endpoints:google_count_tokens",
            "model_name",
            True,
            "/models/forbidden-model:countTokens",
            "forbidden-model",
        ),
    ],
)
def test_get_model_from_request_includes_dispatched_url_model(
    monkeypatch: pytest.MonkeyPatch,
    endpoint_path: str,
    param: str,
    in_path: bool,
    route: str,
    expected: str | list[str],
) -> None:
    import importlib

    module_name, attr_name = endpoint_path.split(":")
    endpoint: Final[object] = getattr(importlib.import_module(module_name), attr_name)
    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    request: Final = _url_model_request(
        endpoint=endpoint,
        path_params={param: "forbidden-model"} if in_path else {},
        query_params={} if in_path else {param: "forbidden-model"},
        param_convertors={param: object()} if in_path else {},
    )
    models: Final = get_model_from_request(
        request_data={"model": "allowed-model"},
        route=route,
        request=request,
    )
    assert models == expected


def test_check_url_model_against_key_models_false_restores_prior_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.http_parsing_utils import dispatched_url_model
    from litellm.proxy.proxy_server import chat_completion

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", False)
    request: Final = _url_model_request(
        endpoint=chat_completion,
        path_params={"model": "forbidden-model"},
        param_convertors={"model": object()},
    )
    assert dispatched_url_model(request, "allowed-model") is None
    models: Final = get_model_from_request(
        request_data={"model": "allowed-model"},
        route="/openai/deployments/forbidden-model/chat/completions",
        request=request,
    )
    assert models == "allowed-model"


def test_dispatched_url_model_uses_resolved_group_alias_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.constants import URL_MODEL_ALIAS_TARGET_SCOPE_KEY
    from litellm.proxy.common_utils.http_parsing_utils import dispatched_url_model
    from litellm.proxy.proxy_server import chat_completion

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    request: Final = _url_model_request(
        endpoint=chat_completion,
        path_params={"model": "alias-model"},
        param_convertors={"model": object()},
        scope_extra={URL_MODEL_ALIAS_TARGET_SCOPE_KEY: ("alias-model", "real-target-model")},
    )
    dispatched: Final = dispatched_url_model(request, "allowed-model")
    assert dispatched is not None
    assert dispatched.name == "alias-model"
    assert dispatched.target == "real-target-model"
    assert dispatched.group_alias == "applied"


def test_dispatched_url_model_returns_none_when_completion_model_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.http_parsing_utils import dispatched_url_model

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    monkeypatch.setitem(proxy_server.general_settings, "completion_model", "forced-model")
    request: Final = _url_model_request(
        endpoint=proxy_server.chat_completion,
        path_params={"model": "url-model"},
        param_convertors={"model": object()},
    )
    assert dispatched_url_model(request, "body-model") is None


def test_apply_model_name_aliases_applies_global_then_key_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.http_parsing_utils import apply_model_name_aliases

    monkeypatch.setattr(litellm, "model_alias_map", {"public-alias": "intermediate-model"})
    key: Final = UserAPIKeyAuth(aliases={"intermediate-model": "final-model"})
    assert apply_model_name_aliases("public-alias", key) == "final-model"
    assert apply_model_name_aliases("unmapped-model", key) == "unmapped-model"


@pytest.mark.asyncio
async def test_can_key_call_model_allows_mixed_direct_and_access_group_grants(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    async def fake_access_group_models(access_group_ids: list[str], prisma_client: object = None) -> list[str]:
        return ["url-model"] if access_group_ids == ["grp-1"] else []

    monkeypatch.setattr(auth_checks, "get_models_from_access_groups", fake_access_group_models)
    token: Final = UserAPIKeyAuth(models=["body-model"], access_group_ids=["grp-1"])
    assert await auth_checks.can_key_call_model(
        model=["body-model", "url-model"],
        llm_model_list=None,
        valid_token=token,
        llm_router=None,
    ) is True


def test_get_model_from_request_bodyless_azure_route_uses_only_resolved_url_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.constants import URL_MODEL_ALIAS_TARGET_SCOPE_KEY
    from litellm.proxy.proxy_server import chat_completion

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    request: Final = _url_model_request(
        endpoint=chat_completion,
        path_params={"model": "alias-model"},
        param_convertors={"model": object()},
        scope_extra={URL_MODEL_ALIAS_TARGET_SCOPE_KEY: ("alias-model", "real-target-model")},
    )
    assert (
        get_model_from_request(
            request_data={},
            route="/openai/deployments/alias-model/chat/completions",
            request=request,
        )
        == "real-target-model"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("request_data", [{}, {"model": "restricted"}], ids=["bodyless", "body_matches_target"])
async def test_resolved_url_model_target_is_not_realiased_by_key_aliases(
    monkeypatch: pytest.MonkeyPatch, request_data: dict[str, object]
) -> None:
    from litellm.constants import URL_MODEL_ALIAS_TARGET_SCOPE_KEY
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.google_endpoints.endpoints import google_generate_content

    monkeypatch.setattr(litellm, "check_url_model_against_key_models", True)
    request: Final = _url_model_request(
        endpoint=google_generate_content,
        path_params={"model_name": "entry"},
        param_convertors={"model_name": object()},
        scope_extra={URL_MODEL_ALIAS_TARGET_SCOPE_KEY: ("entry", "restricted")},
    )
    resolved: Final = get_model_from_request(
        request_data=request_data,
        route="/models/entry:generateContent",
        request=request,
    )
    assert resolved == "restricted"

    restricted_key: Final = UserAPIKeyAuth(models=["allowed"], aliases={"restricted": "allowed"})
    with pytest.raises(ProxyException):
        await auth_checks.can_key_call_model(
            model=resolved,
            llm_model_list=None,
            valid_token=restricted_key,
            llm_router=None,
        )

    allowed_key: Final = UserAPIKeyAuth(models=["restricted"], aliases={"restricted": "allowed"})
    assert (
        await auth_checks.can_key_call_model(
            model=resolved,
            llm_model_list=None,
            valid_token=allowed_key,
            llm_router=None,
        )
        is True
    )


@pytest.mark.asyncio
async def test_resolve_per_request_model_group_alias_does_not_reapply_key_aliases() -> None:
    from litellm.proxy.common_request_processing import resolve_per_request_model_group_alias
    from litellm.router import Router

    router: Final = Router(
        model_list=[
            {"model_name": "restricted", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>"}},
            {"model_name": "other", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>"}},
        ]
    )
    router_settings: Final[dict[str, object]] = {"model_group_alias": {"entry": "restricted"}}

    allowed_key: Final = UserAPIKeyAuth(models=["restricted"], aliases={"restricted": "other"})
    assert (
        await resolve_per_request_model_group_alias(
            requested_model="entry",
            router_settings=router_settings,
            user_api_key_dict=allowed_key,
            llm_router=router,
        )
        == "restricted"
    )

    denied_key: Final = UserAPIKeyAuth(models=["other"], aliases={"restricted": "other"})
    with pytest.raises(ProxyException):
        await resolve_per_request_model_group_alias(
            requested_model="entry",
            router_settings=router_settings,
            user_api_key_dict=denied_key,
            llm_router=router,
        )


@pytest.mark.asyncio
async def test_per_request_group_alias_accepts_grant_for_the_group_served_by_the_router() -> None:
    from litellm.proxy.common_request_processing import resolve_per_request_model_group_alias
    from litellm.router import Router

    router: Final = Router(
        model_list=[
            {"model_name": "served", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>"}}
        ],
        model_group_alias={"regional": "served"},
    )
    target: Final = await resolve_per_request_model_group_alias(
        requested_model="entry",
        router_settings={"model_group_alias": {"entry": "regional"}},
        user_api_key_dict=UserAPIKeyAuth(models=["entry", "served"]),
        llm_router=router,
    )
    assert target == "regional"


_SAP_KEY: Final = {
    "url": "http://auth.invalid",
    "clientid": "c",
    "clientsecret": "s",
    "serviceurls": {"AI_API_URL": "http://api.invalid"},
}
_SAP_KEY_TEXT: Final = json.dumps(_SAP_KEY)
_GDC_KEY_TEXT: Final = json.dumps({"type": "gdch_service_account", "project": "p", "private_key": "k"})
_OTHER_GOOGLE_KEY_TEXT: Final = json.dumps({"type": "service_account", "project": "p", "private_key": "k"})
_CUSTOM_KEY_TEXT: Final = json.dumps({"project": "p", "region": "r"})
_DOCUMENT_REFUSAL: Final = "api_key is not allowed in request body.*allow_client_side_credentials: true"
_DOCUMENTS: Final = {
    "sap-text": _SAP_KEY_TEXT,
    "sap-dict": _SAP_KEY,
    "sap-wrapped": json.dumps({"credentials": _SAP_KEY}),
    "sap-double-encoded": json.dumps(_SAP_KEY_TEXT),
    "sap-resource-group-only": json.dumps({"resource_group": "rg-other"}),
    "gdc-text": _GDC_KEY_TEXT,
    "google-service-account": _OTHER_GOOGLE_KEY_TEXT,
    "custom": _CUSTOM_KEY_TEXT,
    "empty-object": {},
    "whitespace": '  {"project": "p"}  ',
    "custom-double-encoded": json.dumps(_CUSTOM_KEY_TEXT),
    "binary": _CUSTOM_KEY_TEXT.encode(),
}
_OPERATOR_KEY: Final = "operator-key"
_DOCUMENT_DEPLOYMENTS: Final = (
    {"model_name": "sap-grp", "litellm_params": {"model": "sap/gpt-4o", "api_key": _OPERATOR_KEY}},
    {"model_name": "gdc-grp", "litellm_params": {"model": "gdc/model-a", "api_key": _OPERATOR_KEY}},
    {"model_name": "openai-grp", "litellm_params": {"model": "openai/gpt-4o", "api_key": _OPERATOR_KEY}},
    {
        "model_name": "sap-opt-in",
        "litellm_params": {"model": "sap/gpt-4o", "api_key": "k", "configurable_clientside_auth_params": ["api_key"]},
    },
    {
        "model_name": "gdc-opt-in",
        "litellm_params": {"model": "gdc/model-a", "api_key": "k", "configurable_clientside_auth_params": ["api_key"]},
    },
    {
        "model_name": "openai-opt-in",
        "litellm_params": {
            "model": "openai/gpt-4o",
            "api_key": "k",
            "configurable_clientside_auth_params": ["api_key"],
        },
    },
    {
        "model_name": "openai-base-only",
        "litellm_params": {
            "model": "openai/gpt-4o",
            "api_key": "k",
            "configurable_clientside_auth_params": [{"api_base": ".*"}],
        },
    },
)
_NO_FALLBACKS: Final = "no-fallbacks"
_OPT_IN_FALLS_BACK_TO_SAP: Final = "opt-in-falls-back-to-sap"
_OPT_IN_FALLS_BACK_TO_OPTED_IN: Final = "opt-in-falls-back-to-opted-in"
_OPT_IN_CONTEXT_WINDOW_FALLS_BACK_TO_SAP: Final = "opt-in-context-window-falls-back-to-sap"
_OPT_IN_CONTENT_POLICY_FALLS_BACK_TO_SAP: Final = "opt-in-content-policy-falls-back-to-sap"
_ROUTER_FALLBACKS: Final[dict[str, dict[str, object]]] = {
    _OPT_IN_FALLS_BACK_TO_SAP: {"fallbacks": [{"openai-opt-in": ["sap-grp"]}]},
    _OPT_IN_FALLS_BACK_TO_OPTED_IN: {"fallbacks": [{"openai-opt-in": ["sap-opt-in", "gdc-opt-in"]}]},
    _OPT_IN_CONTEXT_WINDOW_FALLS_BACK_TO_SAP: {"context_window_fallbacks": [{"openai-opt-in": ["sap-grp"]}]},
    _OPT_IN_CONTENT_POLICY_FALLS_BACK_TO_SAP: {"content_policy_fallbacks": [{"openai-opt-in": ["sap-grp"]}]},
}
_PROXY_WIDE_OPT_IN: Final = {"allow_client_side_credentials": True}


def _document_router(kind: str | None) -> Router | None:
    if kind is None:
        return None
    return Router(model_list=list(_DOCUMENT_DEPLOYMENTS), **_ROUTER_FALLBACKS.get(kind, {}))


def _is_safe(body: Mapping[str, object], router: str | None, settings: Mapping[str, object]) -> bool:
    return is_request_body_safe(
        request_body=dict(body),
        general_settings=dict(settings),
        llm_router=_document_router(router),
        model=str(body.get("model") or ""),
    )


def _assert_refused(body: Mapping[str, object], router: str | None, settings: Mapping[str, object]) -> None:
    with pytest.raises(ValueError, match=_DOCUMENT_REFUSAL):
        _is_safe(body, router, settings)


_OTHER_MODEL_FALLBACK: Final = [{"model": "openai-grp", "custom_llm_provider": "openai"}]


@pytest.mark.parametrize("document", _DOCUMENTS.values(), ids=_DOCUMENTS.keys())
@pytest.mark.parametrize("router", [_NO_FALLBACKS, None])
@pytest.mark.parametrize(
    "routing",
    [
        {"model": "openai-grp"},
        {"model": "sap-grp"},
        {"model": "gdc-grp"},
        {"model": "sap/gpt-4o"},
        {"model": "model-a"},
        {"model": ""},
        {"model": None},
        {},
        {"model": "openai-grp", "fallbacks": _OTHER_MODEL_FALLBACK},
        {"model": "openai-grp", "context_window_fallbacks": _OTHER_MODEL_FALLBACK},
        {"model": "openai-grp", "content_policy_fallbacks": _OTHER_MODEL_FALLBACK},
        {"model": "openai-grp", "router_settings_override": {"fallbacks": _OTHER_MODEL_FALLBACK}},
    ],
    ids=[
        "non-provider-group",
        "sap-group",
        "gdc-group",
        "sap-model-name",
        "unknown-model",
        "empty-model",
        "null-model",
        "no-model",
        "fallbacks",
        "context-window-fallbacks",
        "content-policy-fallbacks",
        "router-override-fallbacks",
    ],
)
def test_a_credential_document_in_api_key_is_refused_whatever_the_model(
    document: object, router: str | None, routing: Mapping[str, object]
) -> None:
    _assert_refused({**routing, "api_key": document}, router, {})


@pytest.mark.parametrize("document", _DOCUMENTS.values(), ids=_DOCUMENTS.keys())
@pytest.mark.parametrize(
    ("routing", "router"),
    [
        ({"model": "openai-grp"}, _NO_FALLBACKS),
        ({"model": "model-a"}, None),
        ({}, _NO_FALLBACKS),
        ({"model": None}, None),
    ],
)
def test_a_credential_document_in_api_key_is_accepted_with_proxy_opt_in(
    document: object, routing: Mapping[str, object], router: str | None
) -> None:
    assert _is_safe({**routing, "api_key": document}, router, _PROXY_WIDE_OPT_IN) is True


@pytest.mark.parametrize("document", [_SAP_KEY_TEXT, _GDC_KEY_TEXT, _CUSTOM_KEY_TEXT], ids=["sap", "gdc", "custom"])
@pytest.mark.parametrize(
    ("routing", "router"),
    [
        ({"model": "openai-grp"}, _NO_FALLBACKS),
        ({"model": "openai-opt-in"}, _NO_FALLBACKS),
        ({"model": "sap-opt-in"}, _NO_FALLBACKS),
        ({"model": "gdc-opt-in"}, _NO_FALLBACKS),
        ({"model": "openai-opt-in", "fallbacks": ["sap-opt-in"]}, _NO_FALLBACKS),
        ({"model": "openai-base-only"}, _NO_FALLBACKS),
        ({"model": "model-a"}, _NO_FALLBACKS),
        ({"model": None}, _NO_FALLBACKS),
        ({}, _NO_FALLBACKS),
        ({"model": "openai-opt-in"}, _OPT_IN_FALLS_BACK_TO_SAP),
        ({"model": "openai-opt-in"}, _OPT_IN_FALLS_BACK_TO_OPTED_IN),
        ({"model": "openai-opt-in", "fallbacks": ["sap-grp"]}, _NO_FALLBACKS),
        ({"model": "openai-opt-in", "context_window_fallbacks": ["sap-grp"]}, _NO_FALLBACKS),
        ({"model": "openai-opt-in", "content_policy_fallbacks": ["sap-grp"]}, _NO_FALLBACKS),
        ({"model": "openai-opt-in", "fallbacks": [{"model": "gdc-grp"}]}, _NO_FALLBACKS),
        ({"model": "openai-opt-in"}, _OPT_IN_CONTEXT_WINDOW_FALLS_BACK_TO_SAP),
        ({"model": "openai-opt-in"}, _OPT_IN_CONTENT_POLICY_FALLS_BACK_TO_SAP),
    ],
    ids=[
        "no-opt-in",
        "opt-in-on-a-non-provider-group",
        "opt-in-on-the-sap-group",
        "opt-in-on-the-gdc-group",
        "opt-in-on-the-group-and-its-fallback",
        "opt-in-for-api-base-only",
        "unknown-model",
        "null-model",
        "no-model",
        "opt-in-does-not-cover-a-router-fallback-group",
        "opt-in-on-all-router-groups",
        "opt-in-does-not-cover-a-request-fallback-group",
        "opt-in-does-not-cover-a-context-window-fallback-group",
        "opt-in-does-not-cover-a-content-policy-fallback-group",
        "opt-in-does-not-cover-a-fallback-target-group",
        "opt-in-does-not-cover-a-router-context-window-fallback-group",
        "opt-in-does-not-cover-a-router-content-policy-fallback-group",
    ],
)
def test_the_per_group_opt_in_does_not_accept_a_credential_document(
    document: str, routing: Mapping[str, object], router: str
) -> None:
    _assert_refused({**routing, "api_key": document}, router, {})


@pytest.mark.parametrize("document", [_SAP_KEY_TEXT, _GDC_KEY_TEXT, _CUSTOM_KEY_TEXT], ids=["sap", "gdc", "custom"])
def test_a_credential_document_with_a_null_body_model_is_refused_as_a_rejected_request(document: str) -> None:
    with pytest.raises(ValueError, match=_DOCUMENT_REFUSAL):
        is_request_body_safe(
            request_body={"model": None, "api_key": document},
            general_settings={},
            llm_router=_document_router(_NO_FALLBACKS),
            model=None,  # type: ignore[arg-type]  # the proxy passes the body's model as sent
        )


@pytest.mark.parametrize("document", [_SAP_KEY_TEXT, _GDC_KEY_TEXT, _CUSTOM_KEY_TEXT], ids=["sap", "gdc", "custom"])
@pytest.mark.parametrize(
    "settings",
    [
        {"allow_client_side_credentials": "true"},
        {"allow_client_side_credentials": 1},
        {"allow_client_side_credentials": False},
        {},
    ],
    ids=["quoted-true", "integer", "false", "no-setting"],
)
def test_an_opt_in_setting_must_be_true_to_accept_a_credential_document(
    document: str, settings: Mapping[str, object]
) -> None:
    _assert_refused({"model": "openai-grp", "api_key": document}, _NO_FALLBACKS, settings)


@pytest.mark.parametrize("document", [_SAP_KEY_TEXT, _GDC_KEY_TEXT, _CUSTOM_KEY_TEXT], ids=["sap", "gdc", "custom"])
@pytest.mark.parametrize(
    "nest",
    [
        lambda document: {"metadata": {"api_key": document}},
        lambda document: {"extra_body": {"api_key": document}},
        lambda document: {"fallbacks": [{"model": "openai-grp", "api_key": document}]},
        lambda document: {"router_settings_override": {"fallbacks": [{"model": "openai-grp", "api_key": document}]}},
    ],
    ids=["metadata", "extra-body", "fallback-target", "router-override-fallback-target"],
)
def test_a_credential_document_nested_in_the_request_is_refused_whatever_the_model(
    document: str, nest: Callable[[str], dict[str, object]]
) -> None:
    _assert_refused({"model": "openai-grp", **nest(document)}, _NO_FALLBACKS, {})


@pytest.mark.parametrize(
    "api_key",
    ["PLAIN_KEY_STUB", "1234", '"token"', "[]", "{opaque}", "", None, 7],
    ids=["plain-key", "numeric-string", "quoted-token", "array", "malformed-json", "empty", "null", "number"],
)
@pytest.mark.parametrize("routing", [{"model": "sap-grp"}, {"model": "gdc-grp"}, {"model": None}, {}])
def test_an_api_key_that_is_not_a_credential_document_is_accepted_for_any_model(
    api_key: object, routing: Mapping[str, object]
) -> None:
    assert _is_safe({**routing, "api_key": api_key}, _NO_FALLBACKS, {"allow_client_side_credentials": False}) is True


_SAP_KEY_NAMING_SERVER_FILES: Final = {
    **_SAP_KEY,
    "cert_file_path": "/server/cert.pem",
    "key_file_path": "/server/key.pem",
}
_SERVER_FILE_DOCUMENTS: Final = {
    "text": json.dumps(_SAP_KEY_NAMING_SERVER_FILES),
    "dict": _SAP_KEY_NAMING_SERVER_FILES,
    "double-encoded": json.dumps(json.dumps(_SAP_KEY_NAMING_SERVER_FILES)),
    "key-file-only": json.dumps({**_SAP_KEY, "key_file_path": "/server/key.pem"}),
    "binary": json.dumps(_SAP_KEY_NAMING_SERVER_FILES).encode(),
}


@pytest.mark.parametrize("document", _SERVER_FILE_DOCUMENTS.values(), ids=_SERVER_FILE_DOCUMENTS.keys())
@pytest.mark.parametrize(
    "nest",
    [
        lambda document: {"api_key": document},
        lambda document: {"extra_body": {"api_key": document}},
        lambda document: {"fallbacks": [{"model": "openai-grp", "api_key": document}]},
        lambda document: {"user_config": {"model_list": [{"litellm_params": {"api_key": document}}]}},
    ],
    ids=["body", "extra-body", "fallback-target", "user-config"],
)
def test_a_credential_document_naming_server_files_is_refused_even_with_proxy_opt_in(
    document: object, nest: Callable[[object], dict[str, object]]
) -> None:
    with pytest.raises(ValueError, match="cannot name certificate or key files"):
        _is_safe({"model": "sap-grp", **nest(document)}, _NO_FALLBACKS, _PROXY_WIDE_OPT_IN)


def test_a_request_without_an_api_key_is_accepted() -> None:
    assert _is_safe({"model": "sap-grp", "messages": []}, _NO_FALLBACKS, {}) is True


def test_is_request_body_safe_does_not_judge_the_deployment_params_an_admin_stores() -> None:
    body: Final = {"model_name": "sap-new", "litellm_params": {"model": "sap/gpt-4o", "api_key": _SAP_KEY_TEXT}}

    assert (
        is_request_body_safe(request_body=body, general_settings={}, llm_router=None, model="", route="/model/new")
        is True
    )
