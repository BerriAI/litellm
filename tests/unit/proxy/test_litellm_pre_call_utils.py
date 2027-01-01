import asyncio
import base64
import copy
import functools
import hashlib
import io
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Awaitable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import jwt
import pytest
import respx
from botocore.credentials import Credentials
from fastapi import HTTPException, Request
from fastapi.routing import APIRoute
from openai import AsyncOpenAI
from opentelemetry.trace import INVALID_SPAN, NonRecordingSpan, SpanContext
from pydantic import TypeAdapter
from pydantic import ValidationError as PydanticValidationError
from starlette.datastructures import Headers

import litellm
from litellm.caching.caching import Cache, CacheMode
from litellm.caching.caching_handler import _PENDING_CACHE_WRITES
from litellm.constants import (
    CALLER_SESSION_ID_METADATA_KEY,
    COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY,
    EXACT_CACHE_PARTITION_METADATA_KEY,
    ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY,
    SERVER_STREAMING_CLASSIFICATION_KEY,
    SERVER_STREAMING_CLASSIFICATION_MARKER,
    SESSION_ID_GENERATED_METADATA_KEY,
    SESSION_ID_INHERITED_METADATA_KEY,
    SESSION_ID_OMITTED_METADATA_KEY,
    UI_SESSION_TOKEN_TEAM_ID,
    USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY,
)
from litellm.integrations.otel.model.config import is_otel_v2_enabled
from litellm.litellm_core_utils.clientside_credential_handler import FALLBACK_ENTRY_CREDENTIALS_KWARG
from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_litellm_metadata_from_kwargs
from litellm.litellm_core_utils.ecb_reference_rates import EcbReferenceRates
from litellm.litellm_core_utils.get_provider_specific_headers import (
    ProviderSpecificHeaderUtils,
)
from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
    TRUSTED_CALLBACK_VARS_FIELD,
    initialize_standard_callback_dynamic_params,
)
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.fireworks_ai.common_utils import get_fireworks_session_id
from litellm.proxy._types import AddTeamCallback, LitellmUserRoles, ProxyException, TeamCallbackMetadata, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.route_llm_request import route_request, user_config_routers
from litellm.proxy.litellm_pre_call_utils import (
    UNTRUSTED_REQUEST_HEADER_CONTROL_FIELDS,
    KeyAndTeamLoggingSettings,
    LiteLLMProxyRequestSetup,
    _add_otel_traceparent_to_data,
    _apply_credential_overrides_from_model_config,
    _extract_credential_from_entry,
    _get_enforced_params,
    _match_and_track_policies,
    _promoted_trace_control_fields,
    _resolve_credential_from_model_config,
    _resolve_provider_from_deployment,
    _update_model_if_key_alias_exists,
    add_guardrails_from_policy_engine,
    add_litellm_data_to_request,
    add_provider_specific_headers_to_request,
    check_if_token_is_service_account,
    clean_headers,
    drop_client_set_user_api_key_metadata_fields,
    forwarded_anthropic_oauth_token,
    get_dynamic_logging_metadata,
    get_metadata_variable_name,
    move_guardrails_to_metadata,
    normalized_metadata_slot,
    resolve_tenant_otel_destinations,
    strip_caller_system_tags,
    with_masked_user_config,
)
from litellm.proxy.pricing_currency import ReferenceRateLookup
from litellm.proxy.spend_tracking.spend_tracking_utils import caller_session_for_accounting, get_logging_payload
from litellm.types.caching import ExactCacheScope, LiteLLMCacheType
from litellm.types.litellm_params import AGENTIC_LOOP_KWARG_NAMES, PROMPT_MANAGEMENT_APPLIED_FIELD
from litellm.types.proxy.auth.special_headers import SpecialHeaders
from litellm.types.utils import CredentialItem, ProviderSpecificHeader
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

SK_ANT: Final = "sk-" + "ant-"


def test_check_if_token_is_service_account():
    """
    Test that only keys with `service_account_id` in metadata are considered service accounts
    """
    # Test case 1: Service account token
    service_account_token = UserAPIKeyAuth(api_key="test-key", metadata={"service_account_id": "test-service-account"})
    assert check_if_token_is_service_account(service_account_token) == True

    # Test case 2: Regular user token
    regular_token = UserAPIKeyAuth(api_key="test-key", metadata={})
    assert check_if_token_is_service_account(regular_token) == False

    # Test case 3: Token with other metadata
    other_metadata_token = UserAPIKeyAuth(api_key="test-key", metadata={"user_id": "test-user"})
    assert check_if_token_is_service_account(other_metadata_token) == False


class TestGetMetadataVariableName:
    """Tests for _get_metadata_variable_name()"""

    def _make_request(self, path: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.url.path = path
        return request

    def test_returns_litellm_metadata_for_thread_routes(self):
        request = self._make_request("/v1/threads/thread_123/messages")
        assert get_metadata_variable_name(request) == "litellm_metadata"

    def test_returns_litellm_metadata_for_assistant_routes(self):
        request = self._make_request("/v1/assistants/asst_123")
        assert get_metadata_variable_name(request) == "litellm_metadata"

    def test_returns_litellm_metadata_for_batches_route(self):
        request = self._make_request("/v1/batches")
        assert get_metadata_variable_name(request) == "litellm_metadata"

    def test_returns_litellm_metadata_for_messages_route(self):
        request = self._make_request("/v1/messages")
        assert get_metadata_variable_name(request) == "litellm_metadata"

    def test_returns_litellm_metadata_for_files_route(self):
        request = self._make_request("/v1/files")
        assert get_metadata_variable_name(request) == "litellm_metadata"

    @pytest.mark.parametrize(
        "path",
        ["/v1beta/interactions", "/interactions", "/v1beta/interactions/v1_abc123", "/interactions/v1_abc123/cancel"],
    )
    def test_returns_litellm_metadata_for_interactions_routes(self, path):
        request = self._make_request(path)
        assert get_metadata_variable_name(request) == "litellm_metadata"

    def test_returns_metadata_for_chat_completions(self):
        request = self._make_request("/chat/completions")
        assert get_metadata_variable_name(request) == "metadata"

    @pytest.mark.parametrize(
        "body, expected",
        [
            ({"messages": [{"role": "user", "content": "hi"}]}, "metadata"),
            ({"messages": []}, "metadata"),
            ({"input": [{"role": "user", "content": "hi"}]}, "litellm_metadata"),
            ({"input": "hi", "messages": []}, "litellm_metadata"),
        ],
    )
    def test_cursor_route_picks_the_metadata_field_by_body_shape(self, body, expected):
        request = self._make_request("/cursor/chat/completions")
        assert get_metadata_variable_name(request, body) == expected

    def test_cursor_route_without_a_body_keeps_the_route_answer(self):
        request = self._make_request("/cursor/chat/completions")
        assert get_metadata_variable_name(request) == "metadata"

    def test_returns_metadata_for_completions(self):
        request = self._make_request("/v1/completions")
        assert get_metadata_variable_name(request) == "metadata"

    def test_returns_metadata_for_embeddings(self):
        request = self._make_request("/v1/embeddings")
        assert get_metadata_variable_name(request) == "metadata"

    def test_returns_litellm_metadata_for_bedrock_invoke(self):
        # GH#30629: bedrock passthrough must use litellm_metadata
        # to prevent key-level tags from leaking into provider body
        request = self._make_request("/bedrock/model/us.anthropic.claude-sonnet-4-6/invoke")
        assert get_metadata_variable_name(request) == "litellm_metadata"

    def test_returns_litellm_metadata_for_bedrock_converse(self):
        request = self._make_request("/bedrock/model/us.anthropic.claude-sonnet-4-6/converse")
        assert get_metadata_variable_name(request) == "litellm_metadata"


def test_get_enforced_params_for_service_account_settings():
    """
    Test that service account enforced params are only added to service account keys
    """
    service_account_token = UserAPIKeyAuth(api_key="test-key", metadata={"service_account_id": "test-service-account"})
    general_settings_with_service_account_settings = {
        "service_account_settings": {"enforced_params": ["metadata.service"]},
    }
    result = _get_enforced_params(
        general_settings=general_settings_with_service_account_settings,
        user_api_key_dict=service_account_token,
    )
    assert result == ["metadata.service"]

    regular_token = UserAPIKeyAuth(api_key="test-key", metadata={"enforced_params": ["user"]})
    result = _get_enforced_params(
        general_settings=general_settings_with_service_account_settings,
        user_api_key_dict=regular_token,
    )
    assert result == ["user"]


@pytest.mark.parametrize(
    "general_settings, user_api_key_dict, expected_enforced_params",
    [
        (
            {"enforced_params": ["param1", "param2"]},
            UserAPIKeyAuth(api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"),
            ["param1", "param2"],
        ),
        (
            {"service_account_settings": {"enforced_params": ["param1", "param2"]}},
            UserAPIKeyAuth(
                api_key="test_api_key",
                user_id="test_user_id",
                org_id="test_org_id",
                metadata={"service_account_id": "test_service_account_id"},
            ),
            ["param1", "param2"],
        ),
        (
            {"service_account_settings": {"enforced_params": ["param1", "param2"]}},
            UserAPIKeyAuth(
                api_key="test_api_key",
                metadata={
                    "enforced_params": ["param3", "param4"],
                    "service_account_id": "test_service_account_id",
                },
            ),
            ["param1", "param2", "param3", "param4"],
        ),
    ],
)
def test_get_enforced_params(general_settings, user_api_key_dict, expected_enforced_params):
    from litellm.proxy.litellm_pre_call_utils import _get_enforced_params

    enforced_params = _get_enforced_params(general_settings, user_api_key_dict)
    assert enforced_params == expected_enforced_params


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_parses_string_metadata():
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Simulate data with stringified metadata
    fake_metadata = {"generation_name": "gen123"}
    data = {"metadata": json.dumps(fake_metadata), "model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},  # this one can be a dict
        team_spend=0.0,
        team_max_budget=200.0,
    )

    # Call
    updated_data = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    # Assert
    litellm_metadata = updated_data.get("metadata", {})
    assert isinstance(litellm_metadata, dict)
    assert updated_data["metadata"]["generation_name"] == "gen123"


@pytest.mark.asyncio
@pytest.mark.parametrize("disabled", [False, True])
async def test_add_litellm_data_to_request_keeps_requester_ip_address_for_guardrails_when_ip_logging_is_disabled(
    monkeypatch: pytest.MonkeyPatch, disabled: bool
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    settings = {"use_x_forwarded_for": True, "disable_requester_ip_address_logging": disabled}
    monkeypatch.setattr(proxy_server, "general_settings", settings)
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "x-forwarded-for": "203.0.113.9"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-4o"},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings=settings,
    )

    assert updated_data["metadata"]["requester_ip_address"] == "203.0.113.9"


@pytest.mark.asyncio
async def test_key_otel_service_name_outranks_team_metadata_merge():
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"otel_service_name": "key-svc"},
        team_metadata={"otel_service_name": "team-svc", "other_setting": "team-val"},
    )

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo"},
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    auth_metadata = updated_data["metadata"]["user_api_key_auth_metadata"]
    assert auth_metadata["otel_service_name"] == "key-svc"
    assert auth_metadata["other_setting"] == "team-val"


@pytest.mark.asyncio
async def test_stamped_auth_object_reflects_header_derived_identity():
    """
    Regression (LIT-5487): the stamped object is a copy taken partway through request setup,
    so it only carries header-derived identity if the stamp still runs after those fields are
    resolved. Moving the stamp earlier would silently misattribute spend.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "user": "end-user-from-header"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-key", metadata={}, team_metadata={})

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo"},
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={"user_header_name": "user"},
        version="test-version",
    )

    # precondition: the header was actually resolved onto the live object
    assert user_api_key_dict.end_user_id == "end-user-from-header"

    stamped = updated_data["metadata"]["user_api_key_auth"]
    assert stamped.end_user_id == "end-user-from-header"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header_user", "key_metadata", "proxy_default_budget_id", "expected_end_user_id"),
    [
        ("unknown-end-user", {}, None, None),
        ("known-end-user", {}, None, "known-end-user"),
        ("unknown-end-user", {"end_user_budget_id": "key-default-budget"}, None, "unknown-end-user"),
        ("unknown-end-user", {}, "proxy-default-budget", "unknown-end-user"),
        ('{"device_id": "d1"}', {"end_user_budget_id": "key-default-budget"}, None, None),
    ],
)
async def test_user_header_end_user_is_validated_when_validation_is_on(
    monkeypatch, header_user, key_metadata, proxy_default_budget_id, expected_end_user_id
):
    """With validate_end_user_id_in_db on, an end user that auth found unknown in the DB must not come back
    through user_header_name and get billed, while a known one, or one the key's default end-user budget
    covers or the proxy-wide default end-user budget covers, still does. A JSON-shaped header value is never
    an end user, as auth already treats it."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.utils import get_end_user_id_for_cost_tracking

    cache = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.end_user_validation("unknown-end-user"), value="invalid")
    await cache.async_set_cache(key=AuthObject.end_user_validation("known-end-user"), value="valid")
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", True)
    monkeypatch.setattr(litellm, "max_end_user_budget_id", proxy_default_budget_id)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/responses"
    request_mock.url.__str__.return_value = "http://localhost/v1/responses"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "x-end-user": header_user}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-key", metadata=key_metadata, team_metadata={})

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-5.4-mini"},
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={"user_header_name": "x-end-user"},
        version="test-version",
    )

    assert user_api_key_dict.end_user_id == expected_end_user_id
    assert get_end_user_id_for_cost_tracking(updated_data) == expected_end_user_id


@pytest.mark.asyncio
async def test_arrival_time_prefers_litellm_received_at_over_time_time():
    """LIT-6012: by the time this function runs, auth has already completed, so
    time.time() here would silently exclude the whole auth phase from the
    queue-time window. request.state.litellm_received_at (stamped at the top of
    user_api_key_auth, before auth work) must win when present."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    received_at = datetime(2024, 1, 1, tzinfo=timezone.utc)
    request_mock.state = SimpleNamespace(litellm_received_at=received_at)

    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-key", metadata={}, team_metadata={})

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo"},
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["proxy_server_request"]["arrival_time"] == received_at.timestamp()


@pytest.mark.asyncio
async def test_proxy_clears_client_supplied_timing_windows():
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state = SimpleNamespace(litellm_received_at=datetime.now(timezone.utc))

    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-key", metadata={}, team_metadata={})

    updated_data = await add_litellm_data_to_request(
        data={
            "model": "gpt-3.5-turbo",
            "metadata": {"llm_api_timing_windows": ((0.0, 1.0),)},
        },
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["metadata"]["llm_api_timing_windows"] == ()


@pytest.mark.asyncio
async def test_arrival_time_falls_back_to_time_time_without_litellm_received_at():
    """Callers that never went through user_api_key_auth (no stamp on request.state)
    must still get a usable arrival_time instead of erroring."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state = SimpleNamespace()  # no litellm_received_at attribute

    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-key", metadata={}, team_metadata={})

    before = time.time()
    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo"},
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    after = time.time()

    arrival_time = updated_data["proxy_server_request"]["arrival_time"]
    assert isinstance(arrival_time, float)
    assert before <= arrival_time <= after


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_admin_injection_slots():
    """User-supplied user_api_key_metadata / user_api_key_team_metadata /
    _pipeline_managed_guardrails must be stripped from both metadata keys
    before the proxy writes its own admin-populated values. Otherwise a
    caller can shadow admin config via the non-`_metadata_variable_name`
    metadata key (e.g. litellm_metadata while the proxy writes to metadata).
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Caller tries to inject admin config into BOTH metadata keys
    attacker_admin_payload = {"disable_global_guardrails": True}
    data = {
        "model": "gpt-3.5-turbo",
        "metadata": {
            "user_api_key_metadata": attacker_admin_payload,
            "user_api_key_team_metadata": attacker_admin_payload,
            "_pipeline_managed_guardrails": ["evaded"],
        },
        "litellm_metadata": {
            "user_api_key_metadata": attacker_admin_payload,
            "user_api_key_team_metadata": attacker_admin_payload,
            "_pipeline_managed_guardrails": ["evaded"],
        },
    }

    real_admin_metadata = {"admin_flag": "from_proxy"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata=real_admin_metadata,
        team_metadata=real_admin_metadata,
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    # The key that matches `_metadata_variable_name` gets proxy-populated
    # with the real admin payload; the OTHER key must not retain the
    # attacker's injection.
    populated = updated["metadata"]
    assert populated["user_api_key_metadata"] == real_admin_metadata
    assert populated["user_api_key_team_metadata"] == real_admin_metadata
    assert "_pipeline_managed_guardrails" not in populated or populated["_pipeline_managed_guardrails"] != ["evaded"]

    other = updated.get("litellm_metadata") or {}
    assert other.get("user_api_key_metadata") in (None, {}, real_admin_metadata)
    assert other.get("user_api_key_team_metadata") in (None, {}, real_admin_metadata)
    assert "_pipeline_managed_guardrails" not in other


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_all_user_api_key_prefix_keys():
    """Strip must cover the full user_api_key_* family, not a hand-maintained
    list of 2-3 names. Proxy writes a dozen such fields (user_id, alias,
    spend, team_id, request_route, …) and an attacker populating any of them
    in the non-authoritative metadata key would otherwise forge identity /
    spend in audit logs and guardrails."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    attacker_injected = {
        "user_api_key_user_id": "victim",
        "user_api_key_alias": "admin-key",
        "user_api_key_spend": 0.0,
        "user_api_key_team_id": "victim-team",
        "user_api_key_end_user_id": "victim-user",
        "user_api_key_request_route": "/fake/route",
        "user_api_key_hash": "fake-hash",
    }
    data = {
        "model": "gpt-3.5-turbo",
        "metadata": {**attacker_injected},
        "litellm_metadata": {**attacker_injected},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={},
        team_metadata={},
        spend=42.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    # The non-authoritative metadata dict must not retain ANY attacker-injected
    # user_api_key_* key.
    other = updated.get("litellm_metadata") or {}
    attacker_leaks = [k for k in other if k.startswith("user_api_key_")]
    assert attacker_leaks == [], f"Unexpected leaked keys: {attacker_leaks}"


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_end_user", [None, "alice"])
async def test_batch_create_body_key_never_sets_the_cost_tracked_end_user(auth_end_user: str | None) -> None:
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.utils import get_end_user_id_for_cost_tracking

    updated: Final = await add_litellm_data_to_request(
        data={
            "input_file_id": "file-abc",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
            "user_api_key_end_user_id": "body-end-user",
            "user_api_key_team_id": "body-team",
        },
        request=_batches_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", team_id="real-team", end_user_id=auth_end_user),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert get_end_user_id_for_cost_tracking(updated) == auth_end_user
    assert updated["litellm_metadata"]["user_api_key_team_id"] == "real-team"
    assert [key for key in updated["proxy_server_request"]["body"] if key.startswith("user_api_key_")] == []


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_string_metadata_does_not_crash():
    """Regression: pre-strip code that pre-populated data['metadata'][k]=v
    before the string-to-dict parse would crash on JSON-string metadata.
    The snapshot / strip / admin-population pipeline must survive metadata
    arriving as a string."""
    import json as _json

    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "multipart/form-data"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "metadata": _json.dumps({"generation_name": "test"}),
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    # Must not raise TypeError / AttributeError.
    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    # The parsed metadata should be a dict and the proxy snapshot body
    # should have been taken AFTER the strip (so no leaked user_api_key_*
    # from a raw string snapshot).
    assert isinstance(updated["metadata"], dict)
    assert updated["metadata"].get("generation_name") == "test"


def _batches_request_mock() -> MagicMock:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/batches"
    request_mock.url.path = "/v1/batches"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state.parent_otel_span = None
    return request_mock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,value,received_type",
    [
        ("metadata", "abc", "a string"),
        ("litellm_metadata", "abc", "a string"),
        ("metadata", 42, "an integer"),
        ("litellm_metadata", [1, 2], "an array"),
        ("metadata", True, "a boolean"),
    ],
)
async def test_add_litellm_data_to_request_rejects_non_object_metadata(field, value, received_type):
    """Regression for https://github.com/BerriAI/litellm/issues/37147: a
    non-object metadata was silently dropped with a 200, and a non-object
    litellm_metadata crashed later with a 500 ('str' object has no attribute
    'update'). Both must be a 400 naming the field, like OpenAI returns."""
    data = {"input_file_id": "file-abc", "endpoint": "/v1/chat/completions", field: value}

    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data=data,
            request=_batches_request_mock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert exc_info.value.code == "400"
    assert exc_info.value.param == field
    assert exc_info.value.message == f"Invalid type for '{field}': expected an object, but got {received_type} instead."
    assert field not in data


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses", "/cursor/chat/completions"])
@pytest.mark.parametrize("value, received_type", [("junk", "a string"), (5, "an integer"), ([1], "an array")])
async def test_invalid_litellm_metadata_answers_400_when_metadata_carries_tags(route, value, received_type):
    from litellm.proxy.auth.auth_checks import common_checks
    from litellm.proxy.utils import ProxyLogging

    data = {"model": "gpt-4o", "input": "hi", "metadata": {"tags": ["client-tag"]}, "litellm_metadata": value}
    request = _batches_request_mock()
    await common_checks(
        request_body=data,
        team_object=None,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route=route,
        llm_router=None,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
        valid_token=UserAPIKeyAuth(api_key="hashed-key"),
        request=request,
    )

    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data=data,
            request=request,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert exc_info.value.code == "400"
    assert exc_info.value.message == (
        f"Invalid type for 'litellm_metadata': expected an object, but got {received_type} instead."
    )


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_removes_every_invalid_metadata_field_before_raising():
    """When both fields are invalid, the raise for the first must not leave the
    second invalid value in data, or failure-logging hooks that inspect the body
    can crash on it and mask the 400 as a 500."""
    data = {"input_file_id": "file-abc", "metadata": "abc", "litellm_metadata": "xyz"}

    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data=data,
            request=_batches_request_mock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert exc_info.value.param == "metadata"
    assert "metadata" not in data
    assert "litellm_metadata" not in data


_JSON_STRING_NESTED_3000_LEVELS: Final = '{"a":' * 3000 + "1" + "}" * 3000
_JSON_STRING_HOLDING_A_5000_DIGIT_NUMBER: Final = '{"n":' + "7" * 5000 + "}"
_JSON_STRING_WITH_A_SYSTEM_TAG_BESIDE_1100_LEVELS: Final = (
    '{"tags":["litellm:probe","ok"],"a":' + '{"a":' * 1099 + "1" + "}" * 1099 + "}"
)


@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_metadata_string_nested_too_deep_answers_400_at_the_auth_tag_strip(field):
    data = {"model": "gpt-4o", "input": "hi", field: _JSON_STRING_WITH_A_SYSTEM_TAG_BESIDE_1100_LEVELS}

    with pytest.raises(ProxyException) as exc_info:
        strip_caller_system_tags(data)

    assert exc_info.value.code == "400"
    assert exc_info.value.param == field
    assert exc_info.value.message == f"Invalid '{field}': nested deeper than 1024 levels"


def _stdlib_parser_out_of_stack(_text: str) -> object:
    raise RecursionError("maximum recursion depth exceeded while decoding a JSON object from a unicode string")


@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_metadata_string_within_the_limit_that_the_stdlib_parser_cannot_decode_is_refused_without_naming_the_limit(
    field, monkeypatch
):
    """Before Python 3.12 ``json.loads`` runs out of stack at about 994 levels, under the 1024-level limit. Whether
    it does depends on the stack depth at the call, so the string is refused wherever that happens: a string the
    tag strip skipped could still decode later, with its system tags and banned fields intact."""
    within_limit: Final = '{"a":' * 1000 + "1" + "}" * 1000
    monkeypatch.setattr(json, "loads", _stdlib_parser_out_of_stack)

    with pytest.raises(ProxyException) as refused:
        strip_caller_system_tags({"model": "gpt-4o", "input": "hi", field: within_limit})

    assert (refused.value.code, refused.value.message) == (
        "400",
        f"Invalid '{field}': nested too deep for this Python version to decode",
    )


@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_client_set_user_api_key_fields_are_dropped_from_a_metadata_json_string(field):
    data: Final[dict[str, object]] = {field: json.dumps({"user_api_key_team_id": "forged", "kept": 1})}

    drop_client_set_user_api_key_metadata_fields(data)

    assert data[field] == {"kept": 1}


@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_metadata_string_nested_too_deep_answers_400_where_client_set_user_api_key_fields_are_dropped(field):
    with pytest.raises(ProxyException) as exc_info:
        drop_client_set_user_api_key_metadata_fields({field: _JSON_STRING_WITH_A_SYSTEM_TAG_BESIDE_1100_LEVELS})

    assert exc_info.value.code == "400"
    assert exc_info.value.param == field


def test_spend_logs_metadata_header_nested_too_deep_answers_400():
    headers = {"x-litellm-spend-logs-metadata": _JSON_STRING_NESTED_3000_LEVELS}

    with pytest.raises(ProxyException) as exc_info:
        LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
            headers=headers, data={"metadata": {}}, _metadata_variable_name="metadata"
        )

    assert exc_info.value.code == "400"
    assert exc_info.value.param == "x-litellm-spend-logs-metadata"
    assert exc_info.value.message == "Invalid 'x-litellm-spend-logs-metadata': nested deeper than 1024 levels"


def test_spend_logs_metadata_header_python_cannot_decode_is_left_out_of_the_request():
    headers = {"x-litellm-spend-logs-metadata": _JSON_STRING_HOLDING_A_5000_DIGIT_NUMBER}

    data = LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data={"metadata": {}}, _metadata_variable_name="metadata"
    )

    assert "spend_logs_metadata" not in data["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
async def test_metadata_string_nested_too_deep_answers_400_in_request_setup(field):
    data = {"model": "gpt-4o", "input": "hi", field: _JSON_STRING_NESTED_3000_LEVELS}

    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data=data,
            request=_batches_request_mock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert exc_info.value.code == "400"
    assert exc_info.value.param == field
    assert exc_info.value.message == f"Invalid '{field}': nested deeper than 1024 levels"


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
async def test_metadata_string_holding_a_number_python_cannot_convert_answers_the_invalid_type_400(field):
    data = {"model": "gpt-4o", "input": "hi", field: _JSON_STRING_HOLDING_A_5000_DIGIT_NUMBER}
    strip_caller_system_tags(data)

    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data=data,
            request=_batches_request_mock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert exc_info.value.code == "400"
    assert exc_info.value.param == field
    assert exc_info.value.message == f"Invalid type for '{field}': expected an object, but got a string instead."


_UNUSABLE_METADATA_STRINGS: Final = (
    pytest.param(_JSON_STRING_NESTED_3000_LEVELS, id="nested-too-deep"),
    pytest.param(_JSON_STRING_HOLDING_A_5000_DIGIT_NUMBER, id="number-python-cannot-convert"),
)


@pytest.mark.parametrize("value", _UNUSABLE_METADATA_STRINGS)
@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_unusable_metadata_string_normalizes_to_an_empty_object(field, value):
    data: dict[str, object] = {field: value}

    assert normalized_metadata_slot(data, field) == {}
    assert data[field] == {}


@pytest.mark.parametrize("value", _UNUSABLE_METADATA_STRINGS)
def test_unusable_spend_logs_metadata_header_is_ignored(value):
    headers = {"x-litellm-spend-logs-metadata": value}

    assert LiteLLMProxyRequestSetup.get_spend_logs_metadata_from_request_headers(headers) is None


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_parses_json_object_string_litellm_metadata():
    data = {"input_file_id": "file-abc", "litellm_metadata": json.dumps({"cost_centre": "research"})}

    updated = await add_litellm_data_to_request(
        data=data,
        request=_batches_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["litellm_metadata"]["cost_centre"] == "research"


@pytest.mark.asyncio
async def test_interactions_spend_logs_metadata_survives_the_router_metadata_bucket():
    """GH#47841: on /v1beta/interactions the router plants its deployment fields in
    `litellm_metadata`. The proxy must put the request's metadata there too: otherwise the
    spend log reads only the router's bucket and `spend_logs_metadata` from the
    `x-litellm-spend-logs-metadata` header never reaches LiteLLM_SpendLogs."""
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1beta/interactions"
    request_mock.url.path = "/v1beta/interactions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "x-litellm-spend-logs-metadata": '{"cost_centre": "research"}',
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state.parent_otel_span = None

    data = await add_litellm_data_to_request(
        data={"model": "gemini-3.1-flash-lite", "input": "Reply OK.", "store": True},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    assert data["litellm_metadata"]["spend_logs_metadata"] == {"cost_centre": "research"}

    # The router then adds its deployment fields to the same bucket, and the spend log
    # resolves that bucket.
    data["litellm_metadata"].update(
        {"model_group": "gemini-3.1-flash-lite", "deployment": "gemini/gemini-3.1-flash-lite"}
    )
    resolved = get_litellm_metadata_from_kwargs(
        {"litellm_params": {"metadata": data.get("metadata") or {}, "litellm_metadata": data["litellm_metadata"]}}
    )
    assert resolved["spend_logs_metadata"] == {"cost_centre": "research"}
    assert resolved["model_group"] == "gemini-3.1-flash-lite"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_proxy_server_request_body_is_post_strip():
    """Regression: proxy_server_request['body'] used to be snapshotted before
    the admin-slot strip, so standard_logging_object and spend-tracking
    readers saw attacker-injected payload. Snapshot must now be post-strip."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "metadata": {"user_api_key_user_id": "victim"},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    snapshot_body = updated["proxy_server_request"]["body"]
    assert snapshot_body is not None
    snapshot_metadata = snapshot_body.get("metadata") or {}
    assert "user_api_key_user_id" not in snapshot_metadata or (snapshot_metadata["user_api_key_user_id"] != "victim")


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_body_snapshot_excludes_secret_fields():
    """Security: proxy_server_request['body'] must never contain secret_fields
    because that dict holds raw HTTP headers including Authorization Bearer
    tokens. The body snapshot is persisted in spend logs and other audit trails,
    so leaking secret_fields there exposes user credentials.

    secret_fields must still be available on the live ``data`` dict for
    downstream consumers (MCP, Responses API) that legitimately need raw headers.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer sk-super-secret-token",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="test-user",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    # secret_fields must exist on the live data dict
    assert "secret_fields" in updated, "secret_fields must still be present on the live data dict"
    assert "raw_headers" in updated["secret_fields"]

    # But the body snapshot must NOT contain secret_fields
    snapshot_body = updated["proxy_server_request"]["body"]
    assert "secret_fields" not in snapshot_body, (
        "secret_fields must be excluded from proxy_server_request['body'] "
        "to prevent Authorization tokens from leaking into spend logs"
    )


@pytest.mark.asyncio
async def test_chat_completions_body_field_named_request_headers_stays_in_the_logged_body():
    from litellm.proxy.proxy_server import ProxyConfig

    client_field: Final = {"x-client-trace": "client-supplied"}
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "scheme": "http",
            "server": ("localhost", 4000),
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer sk-litellm-key")],
        }
    )

    enriched: Final = await add_litellm_data_to_request(
        data={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello"}],
            "request_headers": client_field,
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=ProxyConfig(),
        general_settings={},
    )

    assert enriched["proxy_server_request"]["body"]["request_headers"] == client_field


@pytest.mark.asyncio
async def test_logged_body_masks_the_provider_keys_in_user_config_while_routing_keeps_them() -> None:
    from litellm.proxy.proxy_server import ProxyConfig

    secrets: Final = {
        name: f"caller-{name}-{uuid.uuid4().hex}"
        for name in ("deployment", "defaults", "search", "url_query", "url_token", "url_password")
    }
    user_config: Final = {
        "model_list": [
            {
                "model_name": "my-own-openai",
                "litellm_params": {
                    "model": "openai/gpt-6-luna",
                    "api_key": secrets["deployment"],
                    "api_base": "https://api.openai.com/v1",
                },
                "model_info": {"access_groups": ["beta-users"]},
            },
            {
                "model_name": "my-gateway",
                "litellm_params": {
                    "model": "openai/gpt-6-luna",
                    "api_base": f"https://caller:{secrets['url_password']}@gw.example/v1?access_token={secrets['url_token']}",
                },
            },
        ],
        "default_litellm_params": {
            "api_key": secrets["defaults"],
            "api_base": f"https://generativelanguage.example/v1?monkey=banana&key={secrets['url_query']}&region=us",
            "prompt_cache_key": "session-7",
        },
        "search_tools": [
            {"search_tool_name": "web", "litellm_params": {"search_provider": "tavily", "api_key": secrets["search"]}}
        ],
    }
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "scheme": "http",
            "server": ("localhost", 4000),
            "query_string": b"",
            "headers": [(b"authorization", b"Bearer sk-litellm-key")],
        }
    )

    enriched: Final = await add_litellm_data_to_request(
        data={
            "model": "my-own-openai",
            "messages": [{"role": "user", "content": "hello"}],
            "user_config": user_config,
            "prompt_cache_key": "session-1",
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=ProxyConfig(),
        general_settings={"allow_client_side_credentials": True},
    )

    logged: Final = enriched["proxy_server_request"]["body"]
    logged_text: Final = json.dumps(logged, default=str)
    assert sorted(name for name, value in secrets.items() if value in logged_text) == []
    logged_deployment: Final = logged["user_config"]["model_list"][0]["litellm_params"]
    assert logged_deployment["model"] == "openai/gpt-6-luna"
    assert logged_deployment["api_base"] == "https://api.openai.com/v1"
    assert logged_deployment["api_key"], "a masked credential must stay non-blank so logs still show one was sent"
    assert logged["user_config"]["model_list"][0]["model_info"]["access_groups"] == ["beta-users"]
    logged_defaults: Final = logged["user_config"]["default_litellm_params"]
    assert logged_defaults["prompt_cache_key"] == "session-7"
    assert logged_defaults["api_base"].startswith("https://generativelanguage.example/v1?monkey=banana&key=")
    assert logged_defaults["api_base"].endswith("&region=us")
    assert logged["prompt_cache_key"] == "session-1"
    assert enriched["user_config"] == user_config


@pytest.mark.parametrize(
    "url_template",
    [
        "https://gw.example/v1?scope=a:b@c&q=a%20b&flag&apikey={secret}&region=us-east/1",
        "https://gw.example/v1?key={secret}",
        "https://acct.blob.example/c?sv=2024&sig={secret}",
        "https://fn.example/api/run?code={secret}",
        "https://caller:{secret}@gw.example/v1",
        "https://{secret}@git.example/org/repo",
        "https://bucket.s3.example/obj?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature={secret}",
        "https://idp.example/callback#access_token={secret}&state=xyz",
        "https://gw.example/v1?region=us;token={secret};mode=fast",
    ],
    ids=[
        "apikey_beside_other_params",
        "key",
        "sas_sig",
        "functions_code",
        "url_password",
        "token_as_user",
        "presigned_signature",
        "fragment_token",
        "semicolon_separated",
    ],
)
def test_logged_user_config_masks_a_credential_inside_any_url_and_keeps_the_rest_as_sent(url_template: str) -> None:
    secret: Final = uuid.uuid4().hex
    logged: Final = with_masked_user_config(
        {
            "user_config": {
                "model_list": [
                    {
                        "model_name": "my-bedrock",
                        "litellm_params": {
                            "model": "bedrock/my-model",
                            "aws_bedrock_runtime_endpoint": url_template.format(secret=secret),
                        },
                    }
                ]
            }
        }
    )
    logged_url: Final = logged["user_config"]["model_list"][0]["litellm_params"]["aws_bedrock_runtime_endpoint"]
    before_secret, after_secret = url_template.split("{secret}")
    assert secret not in logged_url
    assert logged_url.startswith(before_secret)
    assert logged_url.endswith(after_secret)


def test_logged_user_config_sent_as_text_masks_the_key_inside_it() -> None:
    secret: Final = uuid.uuid4().hex
    user_config: Final = {
        "model_list": [
            {"model_name": "my-own-openai", "litellm_params": {"model": "openai/gpt-6-luna", "api_key": secret}}
        ]
    }

    logged_json: Final = with_masked_user_config({"user_config": json.dumps(user_config)})["user_config"]
    logged_text: Final = with_masked_user_config({"user_config": f"not json {secret}"})["user_config"]

    assert secret not in logged_json
    assert json.loads(logged_json)["model_list"][0]["litellm_params"]["model"] == "openai/gpt-6-luna"
    assert secret not in logged_text


def test_logged_user_config_sent_as_bracketed_form_fields_masks_each_key() -> None:
    secrets: Final = {
        name: uuid.uuid4().hex for name in ("api_key", "url_query", "list_value", "indexed_value")
    }
    logged: Final = with_masked_user_config(
        {
            "model": "whisper-1",
            "user_config[model_list][][model_name]": "my-own-whisper",
            "user_config[model_list][][litellm_params][model]": "openai/whisper-1",
            "user_config[model_list][][litellm_params][api_key]": secrets["api_key"],
            "user_config[model_list][][litellm_params][api_base]": f"https://gw.example/v1?key={secrets['url_query']}",
            "user_config[model_list][][litellm_params][extra_headers][Authorization][]": secrets["list_value"],
            "user_config[model_list][0][litellm_params][extra_headers][Authorization][0]": secrets["indexed_value"],
        }
    )

    assert sorted(name for name, value in secrets.items() if value in json.dumps(logged)) == []
    assert logged["user_config[model_list][][litellm_params][model]"] == "openai/whisper-1"
    assert logged["user_config[model_list][][litellm_params][api_base]"].startswith("https://gw.example/v1?key=")
    assert logged["model"] == "whisper-1"


def test_logged_user_config_masks_keys_under_apikey_and_camel_case_names_and_keeps_nested_schemas() -> None:
    secrets: Final = {name: uuid.uuid4().hex for name in ("apikey", "apiKey", "accessToken")}
    schema: Final = {
        "type": "object",
        "properties": {"address": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }
    litellm_params: Final = {
        "model": "watsonx/my-model",
        "apikey": secrets["apikey"],
        "extra_headers": {"apiKey": secrets["apiKey"]},
        "watsonx_credentials": {"accessToken": secrets["accessToken"]},
        "promptCacheKey": "session-7",
        "accessMode": "read-only",
        "bos_token": "<s>",
        "extra_body": {"response_format": {"type": "json_schema", "json_schema": {"name": "address", "schema": schema}}},
    }
    logged: Final = with_masked_user_config(
        {"user_config": {"model_list": [{"model_name": "my-watsonx", "litellm_params": litellm_params}]}}
    )
    logged_params: Final = logged["user_config"]["model_list"][0]["litellm_params"]
    assert sorted(name for name, value in secrets.items() if value in json.dumps(logged)) == []
    assert logged_params["promptCacheKey"] == "session-7"
    assert logged_params["accessMode"] == "read-only"
    assert logged_params["bos_token"] == "<s>"
    assert logged_params["extra_body"]["response_format"]["json_schema"]["schema"] == schema


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_body_snapshot_excludes_proxy_server_request():
    """Regression: the body snapshot used to include the proxy_server_request
    key itself, producing the path
    ``proxy_server_request.body.proxy_server_request.body == body``. Custom
    loggers and audit consumers must not see the self-referencing structure
    (independent of redaction — fires on every successful call).
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "api_key": "request-key",
        "proxy_server_request": {
            "body": {"messages": [{"role": "user", "content": "forged"}]},
        },
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="test-user",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    snapshot_body = updated["proxy_server_request"]["body"]
    assert "proxy_server_request" not in snapshot_body, (
        "proxy_server_request must be excluded from its own body snapshot to prevent the body from self-referencing"
    )
    assert "api_key" not in snapshot_body
    assert updated["proxy_server_request"]["credential_fields"] == ("api_key",)
    assert snapshot_body["messages"] == [{"role": "user", "content": "hello"}]


FORWARD_PROVIDER_AUTH_HEADERS: Final = {
    "forward_llm_provider_auth_headers": True,
    "forward_client_headers_to_llm_api": True,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent,request_headers,general_settings,expected",
    [
        ({"headers": {"Authorization": "Bearer sk-caller"}}, {}, {}, ("headers",)),
        ({"headers": {"X-Trace-Id": "trace-1"}}, {}, {}, ("headers",)),
        ({"headers": {}}, {}, {}, ()),
        ({"extra_headers": {"API-Key": "caller-azure-key"}}, {}, {}, ("extra_headers",)),
        ({"extra_headers": {"OpenAI-Project": "proj_caller"}}, {}, {}, ("extra_headers",)),
        (
            {"provider_specific_header": {"custom_llm_provider": "openai", "extra_headers": {"x-api-key": "caller"}}},
            {},
            {},
            ("provider_specific_header",),
        ),
        (
            {
                "provider_specific_header": [
                    {"custom_llm_provider": "anthropic", "extra_headers": {"anthropic-beta": "tools"}},
                    {"custom_llm_provider": "gemini", "extra_headers": {"X-Goog-Api-Key": "caller"}},
                ]
            },
            {},
            {},
            ("provider_specific_header",),
        ),
        (
            {
                "provider_specific_header": {
                    "custom_llm_provider": "anthropic",
                    "extra_headers": {"x-caller-trace": "x"},
                }
            },
            {},
            {},
            ("provider_specific_header",),
        ),
        (
            {
                "provider_specific_header": {
                    "custom_llm_provider": "anthropic",
                    "extra_headers": {"anthropic-version": "2023-06-01", "anthropic-beta": "tools-2024-04-04"},
                }
            },
            {},
            {},
            (),
        ),
        ({"headers": {"Anthropic-Version": "2023-06-01"}}, {}, {}, ()),
        ({"organization": "org-caller"}, {}, {}, ("organization",)),
        ({"headers": "authorization", "provider_specific_header": "x-api-key"}, {}, {}, ()),
        (
            {"api_key": "sk-caller", "headers": {"Ocp-Apim-Subscription-Key": "caller"}},
            {},
            {},
            ("api_key", "headers"),
        ),
        ({}, {"anthropic-beta": "tools-2024-04-04"}, {}, ()),
        ({}, {"anthropic-version": "2023-06-01", "anthropic-beta": "tools-2024-04-04"}, {}, ()),
        ({}, {"anthropic-user-profile-id": "uprof_caller"}, {}, ()),
        ({}, {"openai-organization": "org-caller"}, {"forward_openai_org_id": True}, ("organization",)),
        (
            {},
            {"x-litellm-api-key": "sk-virtual", "authorization": "Bearer sk-ant-oat01-caller"},
            {},
            ("provider_specific_header",),
        ),
        (
            {},
            {"authorization": "Bearer sk-virtual", "x-goog-api-key": "AIza-caller"},
            FORWARD_PROVIDER_AUTH_HEADERS,
            ("headers",),
        ),
        (
            {},
            {"authorization": "Bearer sk-virtual", "x-portkey-api-key": "caller-gateway-key"},
            FORWARD_PROVIDER_AUTH_HEADERS,
            ("headers",),
        ),
        ({}, {"authorization": "Bearer sk-virtual"}, FORWARD_PROVIDER_AUTH_HEADERS, ()),
    ],
    ids=[
        "authorization-in-headers",
        "plain-headers",
        "empty-headers",
        "api-key-in-extra-headers",
        "openai-project-in-extra-headers",
        "credential-in-provider-specific-header",
        "credential-in-one-provider-specific-header-entry",
        "plain-provider-specific-header",
        "anthropic-version-and-beta-in-provider-specific-header",
        "anthropic-version-in-headers",
        "organization",
        "malformed-header-fields",
        "api-key-and-credential-headers",
        "proxy-forwarded-anthropic-beta",
        "proxy-forwarded-anthropic-sdk-headers",
        "proxy-forwarded-anthropic-user-profile-id",
        "proxy-forwarded-openai-organization",
        "proxy-forwarded-anthropic-oauth-token",
        "proxy-forwarded-provider-auth-header",
        "proxy-forwarded-gateway-key",
        "proxy-forwarding-nothing",
    ],
)
async def test_caller_credential_fields_name_every_field_that_carries_a_caller_header_or_credential(
    sent: dict[str, object],
    request_headers: dict[str, str],
    general_settings: dict[str, object],
    expected: tuple[str, ...],
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(sent, request_headers, general_settings)

    assert updated["proxy_server_request"]["caller_credential_fields"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", [None, ""])
async def test_caller_credential_fields_leave_out_a_blank_api_key_or_organization(blank: str | None) -> None:
    updated: Final = await _request_data_added_by_the_proxy({"api_key": blank, "organization": blank}, {}, {})

    assert updated["proxy_server_request"]["caller_credential_fields"] == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent,expected",
    [
        ({}, ()),
        ({"aws_region_name": "us-west-2", "aws_access_key_id": None}, ("aws_access_key_id", "aws_region_name")),
        ({"extra_body": {"aws_session_token": None}}, ("extra_body.aws_session_token",)),
    ],
    ids=["no-aws-field", "root-fields", "extra-body-field"],
)
async def test_caller_aws_fields_name_every_aws_field_the_caller_sent(
    sent: dict[str, object], expected: tuple[str, ...]
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(sent, {}, {})

    assert updated["proxy_server_request"]["caller_aws_fields"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_headers,expected",
    [({}, ()), ({"x-caller-trace": "trace-1"}, ("headers",))],
    ids=["user-information-only", "user-information-and-caller-header"],
)
async def test_caller_credential_fields_ignore_the_user_information_the_proxy_adds_to_forwarded_headers(
    monkeypatch: pytest.MonkeyPatch, request_headers: dict[str, str], expected: tuple[str, ...]
) -> None:
    monkeypatch.setattr(litellm, "add_user_information_to_llm_headers", True)

    updated: Final = await _request_data_added_by_the_proxy({}, request_headers, FORWARD_PROVIDER_AUTH_HEADERS)

    assert updated["headers"]["x-litellm-user_api_key_user_id"] == "test-user"
    assert updated["proxy_server_request"]["caller_credential_fields"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", [None, ""])
async def test_body_fields_leave_out_a_blank_endpoint_the_stored_body_keeps(blank: str | None) -> None:
    blank_base: Final = await _request_data_added_by_the_proxy({"api_base": blank, "base_url": blank}, {}, {})
    real_base: Final = await _request_data_added_by_the_proxy({"api_base": "https://caller.example/v1"}, {}, {})

    recorded: Final = blank_base["proxy_server_request"]
    assert (recorded["body"]["api_base"], recorded["body"]["base_url"]) == (blank, blank)
    assert {"api_base", "base_url"}.isdisjoint(recorded["body_fields"])
    assert "body_fields" not in real_base["proxy_server_request"]
    assert real_base["proxy_server_request"]["body"]["api_base"] == "https://caller.example/v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", [None, ""])
async def test_body_fields_leave_out_a_blank_aws_key_the_router_drops(blank: str | None) -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        {"aws_access_key_id": blank, "aws_region_name": blank, "temperature": 0.2}, {}, {}
    )

    recorded: Final = updated["proxy_server_request"]
    assert {"aws_access_key_id", "aws_region_name"}.isdisjoint(recorded["body_fields"])
    assert "temperature" in recorded["body_fields"]


@pytest.mark.asyncio
async def test_refreshed_body_fields_follow_a_blank_endpoint_a_hook_filled() -> None:
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    data: Final = await _request_data_added_by_the_proxy({"api_base": None}, {}, {})
    filled: Final = {**data, "api_base": "https://hook.example/v1"}

    refresh_proxy_server_request_body_snapshot(filled)

    assert "body_fields" not in filled["proxy_server_request"]
    assert filled["proxy_server_request"]["body"]["api_base"] == "https://hook.example/v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", [None, ""])
async def test_credential_fields_leave_out_a_blank_api_key(blank: str | None) -> None:
    updated: Final = await _request_data_added_by_the_proxy({"api_key": blank}, {}, {})

    assert updated["proxy_server_request"]["credential_fields"] == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent,request_headers,general_settings,expected",
    [
        ({"headers": {"Anthropic-Version": "2023-06-01"}}, {}, {}, ("headers",)),
        (
            {
                "provider_specific_header": {
                    "custom_llm_provider": "anthropic",
                    "extra_headers": {"anthropic-version": "2023-06-01"},
                }
            },
            {},
            {},
            ("provider_specific_header",),
        ),
        ({"organization": "org-caller"}, {}, {}, ()),
        ({"extra_headers": {"API-Key": "caller-azure-key"}}, {}, {}, ()),
        (
            {"api_key": "sk-caller", "headers": {"Ocp-Apim-Subscription-Key": "caller"}},
            {},
            {},
            ("api_key", "headers"),
        ),
        ({}, {"openai-organization": "org-caller"}, {"forward_openai_org_id": True}, ()),
        (
            {},
            {"authorization": "Bearer sk-virtual", "x-goog-api-key": "AIza-caller"},
            FORWARD_PROVIDER_AUTH_HEADERS,
            (),
        ),
    ],
    ids=[
        "anthropic-version-in-headers",
        "anthropic-version-in-provider-specific-header",
        "organization",
        "api-key-in-extra-headers",
        "api-key-and-credential-headers",
        "proxy-forwarded-openai-organization",
        "proxy-forwarded-provider-auth-header",
    ],
)
async def test_credential_fields_name_the_stripped_fields_the_caller_sent(
    sent: dict[str, object],
    request_headers: dict[str, str],
    general_settings: dict[str, object],
    expected: tuple[str, ...],
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(sent, request_headers, general_settings)

    assert updated["proxy_server_request"]["credential_fields"] == expected


def _flagged_claude_row_on(custom_llm_provider: str) -> str:
    bedrock_row: Final = custom_llm_provider in ("bedrock", "bedrock_mantle")
    return "anthropic.claude-sonnet-5-5" if bedrock_row else "claude-sonnet-5-5"


async def _request_data_added_by_the_proxy(
    sent: dict[str, object],
    request_headers: dict[str, str],
    general_settings: dict[str, object],
    user_api_key_dict: UserAPIKeyAuth = UserAPIKeyAuth(api_key="hashed-key", user_id="test-user"),
) -> dict:
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.url.path = "/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"content-type": "application/json", **request_headers}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    data: Final = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}], **sent}

    return await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings=dict(general_settings),
        version="test-version",
    )


USER_PROFILE_ID_HEADER: Final = "anthropic-user-profile-id"
_CALLER_AWS_KEYS: Final = {"aws_access_key_id": "AKIACALLER", "aws_secret_access_key": "caller-secret"}
_PINNED_KEY: Final = UserAPIKeyAuth(
    api_key="hashed-key", user_id="test-user", metadata={"anthropic_user_profile_id": "uprof_key"}
)


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", [{"anthropic_user_profile_id": "uprof_admin"}, {}])
@pytest.mark.parametrize("nested", [True, False])
async def test_profile_mapping_cannot_be_replaced_through_extra_body(metadata: dict[str, str], nested: bool) -> None:
    overrides: Final = {
        "user_profile_id": "uprof_other",
        "additionalModelRequestFields": {"user_profile_id": "uprof_other", "other": 1},
        "other": 2,
    }
    updated: Final = await _request_data_added_by_the_proxy(
        {"extra_body": overrides} if nested else overrides,
        {},
        {},
        UserAPIKeyAuth(api_key="hashed-key", metadata=metadata),
    )
    received: Final = (
        updated["extra_body"] if nested else {name: updated[name] for name in overrides if name in updated}
    )
    assert received == (
        {"additionalModelRequestFields": {"other": 1}, "other": 2}
        if metadata
        else {
            "user_profile_id": "uprof_other",
            "additionalModelRequestFields": {"user_profile_id": "uprof_other", "other": 1},
            "other": 2,
        }
    )
    if metadata:
        assert "user_profile_id" not in updated


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_slot", ["key", "team"])
@pytest.mark.parametrize("header_slot", ["headers", "extra_headers"])
@pytest.mark.parametrize("caller_value", ["uprof_other", ""])
@pytest.mark.parametrize("provider", ["anthropic", "vertex_ai", "azure_ai", "bedrock", "bedrock_mantle"])
async def test_profile_mapping_removes_caller_header_variants(
    metadata_slot: str, header_slot: str, caller_value: str, provider: str
) -> None:
    mapping: Final = {"anthropic_user_profile_id": "uprof_admin"}
    updated: Final = await _request_data_added_by_the_proxy(
        {header_slot: {"Anthropic-User-Profile-Id": caller_value, "x-other": "keep"}},
        {},
        {},
        UserAPIKeyAuth(
            api_key="hashed-key",
            metadata=mapping if metadata_slot == "key" else {},
            team_metadata=mapping if metadata_slot == "team" else {},
        ),
    )
    forwarded: Final = dict(updated[header_slot])
    forwarded.update(
        ProviderSpecificHeaderUtils.get_provider_specific_headers(
            model=_flagged_claude_row_on(provider),
            provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider=provider
        )
    )
    assert forwarded == {"x-other": "keep", USER_PROFILE_ID_HEADER: "uprof_admin"}
    if provider in ("bedrock", "bedrock_mantle"):
        from litellm.llms.bedrock.common_utils import bedrock_user_profile_fields

        assert bedrock_user_profile_fields(forwarded) == {"user_profile_id": "uprof_admin"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_metadata,team_metadata,request_headers,expected",
    [
        ({}, None, {USER_PROFILE_ID_HEADER: "uprof_client"}, "uprof_client"),
        ({"anthropic_user_profile_id": "uprof_key"}, None, {USER_PROFILE_ID_HEADER: "uprof_client"}, "uprof_key"),
        ({}, {"anthropic_user_profile_id": "uprof_team"}, {USER_PROFILE_ID_HEADER: "uprof_client"}, "uprof_team"),
        ({"anthropic_user_profile_id": "uprof_key"}, {"anthropic_user_profile_id": "uprof_team"}, {}, "uprof_key"),
        ({"anthropic_user_profile_id": 7}, {"anthropic_user_profile_id": "uprof_team"}, {}, "uprof_team"),
        ({"anthropic_user_profile_id": ""}, None, {USER_PROFILE_ID_HEADER: "uprof_client"}, "uprof_client"),
        ({}, None, {}, None),
    ],
    ids=[
        "client-header-only",
        "key-mapping-beats-client-header",
        "team-mapping-beats-client-header",
        "key-mapping-beats-team-mapping",
        "non-string-key-mapping-is-ignored",
        "empty-key-mapping-is-ignored",
        "nothing-to-forward",
    ],
)
async def test_anthropic_user_profile_id_prefers_the_admin_mapping_over_the_client_header(
    key_metadata: dict[str, object],
    team_metadata: dict[str, object] | None,
    request_headers: dict[str, str],
    expected: str | None,
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        {},
        request_headers,
        {"forward_anthropic_user_profile_id": True},
        UserAPIKeyAuth(api_key="hashed-key", user_id="test-user", metadata=key_metadata, team_metadata=team_metadata),
    )

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model="claude-sonnet-5-5",
        provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider="anthropic"
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) == expected


_PROXY_AND_PROVIDER_KEYS: Final = {"x-litellm-api-key": "Bearer sk-virtual-key", "x-api-key": f"{SK_ANT}api03-caller"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_pin",
    [
        "\n",
        " ",
        "\t",
        " uprof_x",
        "uprof_x ",
        "uprof_\tx",
        "uprof_\x00x",
        "uprof_\x7fx",
        "uprof_\x85x",
        "uprof_\ud800x",
        "uprof_\u00e9",
        "uprof_\u2603",
        "",
        None,
        7,
    ],
)
@pytest.mark.parametrize("team_pin", [None, "uprof_team"])
async def test_malformed_stored_profile_is_skipped(bad_pin: object, team_pin: str | None) -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        {},
        {},
        {},
        UserAPIKeyAuth(
            api_key="hashed-key",
            user_id="test-user",
            metadata={"anthropic_user_profile_id": bad_pin},
            team_metadata={"anthropic_user_profile_id": team_pin},
        ),
    )
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model="claude-sonnet-5-5",
        provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider="anthropic"
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) == team_pin


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_pin,team_pin,warned",
    [("uprof_\u00e9", None, True), (7, "uprof_team", True), ("uprof_key", "\n", True), ("uprof_key", None, False), ("", None, False)],
    ids=["bad_key_pin", "non_string_key_pin", "bad_team_pin", "valid_pin", "empty_pin"],
)
async def test_an_unusable_stored_profile_pin_is_logged_once_without_its_value(
    caplog: pytest.LogCaptureFixture, key_pin: object, team_pin: str | None, warned: bool
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        await _request_data_added_by_the_proxy(
            {},
            {},
            {},
            UserAPIKeyAuth(
                api_key="hashed-key",
                key_alias="support-bot",
                metadata={"anthropic_user_profile_id": key_pin},
                team_metadata={"anthropic_user_profile_id": team_pin},
            ),
        )

    warnings: Final = [record.getMessage() for record in caplog.records if "anthropic_user_profile_id" in record.getMessage()]
    assert len(warnings) == (1 if warned else 0)
    assert all("support-bot" in message and "uprof_\u00e9" not in message for message in warnings)


@pytest.mark.asyncio
async def test_malformed_stored_team_profile_is_skipped() -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        {},
        {},
        {},
        UserAPIKeyAuth(api_key="hashed-key", user_id="test-user", team_metadata={"anthropic_user_profile_id": "\n"}),
    )
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model="claude-sonnet-5-5",
        provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider="anthropic"
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "key_metadata", "sent", "expected"),
    [
        ({}, {}, {}, None),
        ({"forward_anthropic_user_profile_id": True}, {}, {}, "uprof_client"),
        ({}, {"anthropic_user_profile_id": "uprof_key"}, {}, "uprof_key"),
        ({"forward_anthropic_user_profile_id": True}, {"anthropic_user_profile_id": "uprof_key"}, {}, "uprof_key"),
        ({}, {}, {"api_key": "caller-anthropic-key"}, "uprof_client"),
    ],
    ids=[
        "client_id_dropped_by_default",
        "client_id_forwarded_when_the_admin_opts_in",
        "key_pin_applies_without_the_setting",
        "key_pin_beats_the_client_id_with_the_setting",
        "callers_own_key_keeps_its_id",
    ],
)
async def test_a_client_profile_id_reaches_claude_only_when_the_admin_opts_in_or_the_caller_owns_the_credential(
    general_settings: dict[str, object],
    key_metadata: dict[str, str],
    sent: dict[str, object],
    expected: str | None,
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        sent,
        {USER_PROFILE_ID_HEADER: "uprof_client"},
        general_settings,
        UserAPIKeyAuth(api_key="hashed-key", user_id="test-user", metadata=key_metadata),
    )

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on("anthropic"),
        provider_specific_header=updated.get("provider_specific_header"),
        custom_llm_provider="anthropic",
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sent,request_headers,general_settings,custom_llm_provider,expected",
    [
        ({"api_key": f"{SK_ANT}api03-caller"}, {}, {}, "anthropic", "uprof_client"),
        ({}, _PROXY_AND_PROVIDER_KEYS, {"forward_llm_provider_auth_headers": True}, "anthropic", "uprof_client"),
        ({}, _PROXY_AND_PROVIDER_KEYS, {}, "anthropic", "uprof_key"),
        ({"api_key": " "}, {}, {}, "anthropic", "uprof_key"),
        ({"api_key": "caller-foundry-key"}, {}, {}, "azure_ai", "uprof_client"),
        ({"api_key": "caller-bedrock-key"}, {}, {}, "bedrock", "uprof_client"),
        ({"api_key": "caller-bedrock-key"}, {}, {}, "bedrock_mantle", "uprof_client"),
        ({"api_key": "caller-key"}, {}, {}, "vertex_ai", "uprof_key"),
        (_CALLER_AWS_KEYS, {}, {}, "bedrock", "uprof_key"),
        (_CALLER_AWS_KEYS, {}, {}, "bedrock_mantle", "uprof_key"),
    ],
    ids=[
        "body-api-key-on-anthropic",
        "forwarded-x-api-key-on-anthropic",
        "x-api-key-not-forwarded",
        "blank-body-api-key",
        "body-api-key-on-azure-ai",
        "body-api-key-on-bedrock",
        "body-api-key-on-bedrock-mantle",
        "body-api-key-on-vertex-ai",
        "body-aws-keys-on-bedrock",
        "body-aws-keys-on-bedrock-mantle",
    ],
)
async def test_a_caller_credential_keeps_its_own_profile_id_where_the_provider_uses_it(
    sent: dict[str, object],
    request_headers: dict[str, str],
    general_settings: dict[str, object],
    custom_llm_provider: str,
    expected: str,
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        sent,
        {USER_PROFILE_ID_HEADER: "uprof_client", **request_headers},
        general_settings,
        UserAPIKeyAuth(api_key="hashed-key", user_id="test-user", metadata={"anthropic_user_profile_id": "uprof_key"}),
    )

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on(custom_llm_provider),
        provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider=custom_llm_provider
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("native_anthropic_messages", [True, False], ids=["messages", "chat"])
@pytest.mark.parametrize(
    ("sent", "custom_llm_provider", "expected"),
    [
        (
            {"extra_headers": {"authorization": f"Bearer {SK_ANT}oat01-caller", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "anthropic",
            "uprof_client",
        ),
        ({"extra_headers": {"Authorization": f"Bearer {SK_ANT}oat01-caller"}}, "anthropic", None),
        (
            {"extra_headers": {"authorization": f"Bearer {SK_ANT}oat01-caller", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "azure_ai",
            "uprof_key",
        ),
        (
            {"extra_headers": {"authorization": f"bearer {SK_ANT}oat01-caller", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "anthropic",
            "uprof_key",
        ),
        (
            {"extra_headers": {"x-api-key": f"{SK_ANT}api03-caller", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "anthropic",
            "uprof_key",
        ),
        (
            {"headers": {"x-api-key": "caller-foundry-key", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "azure_ai",
            "uprof_key",
        ),
        (
            {"headers": {"authorization": f"Bearer {SK_ANT}oat01-caller", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "anthropic",
            "uprof_client",
        ),
        ({"headers": {"Authorization": f"Bearer {SK_ANT}oat01-caller"}}, "anthropic", None),
        (
            {"headers": {"authorization": f"Bearer {SK_ANT}oat01-caller", USER_PROFILE_ID_HEADER: "uprof_client"}},
            "azure_ai",
            "uprof_key",
        ),
        ({"extra_headers": {"x-trace": "t1", USER_PROFILE_ID_HEADER: "uprof_client"}}, "anthropic", "uprof_key"),
    ],
    ids=[
        "extra-headers-oauth-on-anthropic",
        "extra-headers-oauth-without-a-profile-on-anthropic",
        "extra-headers-oauth-on-azure-ai",
        "extra-headers-lowercase-bearer-oauth-on-anthropic",
        "extra-headers-x-api-key-on-anthropic",
        "headers-x-api-key-on-azure-ai",
        "headers-oauth-on-anthropic",
        "headers-oauth-without-a-profile-on-anthropic",
        "headers-oauth-on-azure-ai",
        "extra-headers-without-a-credential",
    ],
)
async def test_a_body_header_credential_withholds_the_pin_only_where_it_is_the_only_credential_sent(
    sent: dict[str, dict[str, str]], custom_llm_provider: str, expected: str | None, native_anthropic_messages: bool
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(sent, {}, {}, _PINNED_KEY)
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=updated.get("provider_specific_header"),
        custom_llm_provider=custom_llm_provider,
        native_anthropic_messages=native_anthropic_messages,
        model="claude-sonnet-5-5",
        configured_headers={**updated.get("headers", {}), **updated.get("extra_headers", {})},
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["headers", "extra_headers"])
@pytest.mark.parametrize("header_name", [USER_PROFILE_ID_HEADER, "Anthropic-User-Profile-Id"])
@pytest.mark.parametrize("profile", [None, "", "uprof_client", "malformed-profile"])
@pytest.mark.parametrize("credential", ["api-key", "oauth", "shared"])
@pytest.mark.parametrize("provider", ["anthropic", "bedrock_mantle"])
async def test_caller_credentials_keep_body_profiles_without_changing_shared_credential_pins(
    field: str, header_name: str, profile: str | None, credential: str, provider: str
) -> None:
    sent: Final[dict[str, object]] = {
        field: {} if profile is None else {header_name: profile},
        **({"api_key": f"{SK_ANT}api03-caller"} if credential == "api-key" else {}),
    }
    updated: Final = await _request_data_added_by_the_proxy(
        sent,
        {"authorization": f"Bearer {SK_ANT}oat01-caller", "x-litellm-api-key": "Bearer sk-virtual-key"}
        if credential == "oauth"
        else {},
        {},
        UserAPIKeyAuth(api_key="hashed-key", user_id="test-user", metadata={"anthropic_user_profile_id": "uprof_key"}),
    )
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on(provider),
        provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider=provider
    )
    keeps_caller_profile: Final = credential == "api-key" or (credential == "oauth" and provider == "anthropic")
    assert forwarded.get(USER_PROFILE_ID_HEADER) == (profile or None if keeps_caller_profile else "uprof_key")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "carrier",
    [
        {"user_profile_id": "uprof_client"},
        {"additionalModelRequestFields": {"user_profile_id": "uprof_client"}},
        {"extra_body": {"user_profile_id": "uprof_client"}},
        {"extra_body": {"additionalModelRequestFields": {"user_profile_id": "uprof_client"}}},
    ],
    ids=[
        "top-level",
        "additional-model-request-fields",
        "extra-body",
        "extra-body-additional-model-request-fields",
    ],
)
@pytest.mark.parametrize("credential", [{"api_key": "caller-bedrock-key"}, _CALLER_AWS_KEYS, {}])
async def test_a_caller_credential_keeps_the_profile_id_it_sent_in_a_body_field(
    carrier: dict[str, object], credential: dict[str, str]
) -> None:
    updated: Final = await _request_data_added_by_the_proxy({**carrier, **credential}, {}, {}, _PINNED_KEY)
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model="anthropic.claude-sonnet-5-5",
        provider_specific_header=updated.get("provider_specific_header"),
        custom_llm_provider="bedrock_mantle",
    )
    assert forwarded.get(USER_PROFILE_ID_HEADER) == ("uprof_client" if "api_key" in credential else "uprof_key")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_info,sent",
    [({"base_model": "claude-sonnet-5-5"}, (None, "uprof_key")), ({}, (None, None))],
    ids=["base_model_flagged", "no_base_model"],
)
async def test_a_pinned_keys_provider_specific_header_authorization_never_reaches_a_routed_unlisted_claude(
    model_info: dict[str, str], sent: tuple[str | None, str | None]
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy(
        {
            "provider_specific_header": {
                "custom_llm_provider": "anthropic",
                "extra_headers": {"Authorization": "Bearer caller-token"},
            }
        },
        {},
        {},
        _PINNED_KEY,
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Anthropic endpoint records what the proxy sent

    def anthropic_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-unlisted",
                "litellm_params": {"model": "anthropic/claude-unlisted-deployment", "api_key": f"{SK_ANT}deployment"},
                "model_info": model_info,
            }
        ]
    )
    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(anthropic_answers))
    try:
        await router.acompletion(
            model="claude-unlisted",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            client=upstream,
            provider_specific_header=updated["provider_specific_header"],
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    assert (received[0].headers.get("authorization"), received[0].headers.get(USER_PROFILE_ID_HEADER)) == sent


def test_initial_snapshot_refresh_clears_a_previous_guardrail_checkpoint() -> None:
    from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    logging_obj: Final = Logging(
        model="test-model",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="new-request",
        function_id="new-request",
    )
    logging_obj.shadow_eval_request_snapshot = GuardrailRequestSnapshot.capture(
        {"messages": [{"role": "user", "content": "previous request"}]},
        {"standard_logging_guardrail_information": [{"guardrail_mode": "pre_call"}]},
    )
    assert logging_obj.shadow_eval_request_snapshot is not None
    proxy_request: Final = {"body": {}}
    data: Final = {
        "messages": [{"role": "user", "content": "new request"}],
        "proxy_server_request": proxy_request,
        "litellm_logging_obj": logging_obj,
    }

    refresh_proxy_server_request_body_snapshot(data)

    assert logging_obj.shadow_eval_request_snapshot is None
    assert proxy_request == {"body": {"messages": [{"role": "user", "content": "new request"}]}}


def test_body_snapshot_leaves_out_the_session_a_parent_call_passes_on() -> None:
    from litellm.litellm_core_utils.provider_affinity import sent_session_kwargs
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    request: Final = {"model": "gpt-5.4-mini", "litellm_session_id": "trace-1"}
    proxy_request: Final = {"body": None}
    data: Final = {
        **request,
        **sent_session_kwargs({"litellm_session_id": "session-1"}),
        "proxy_server_request": proxy_request,
    }

    refresh_proxy_server_request_body_snapshot(data)

    assert proxy_request == {"body": request}


def test_body_snapshot_excludes_team_callback_credentials() -> None:
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot
    from litellm.types.litellm_params import TRUSTED_CALLBACK_VARS_FIELD

    callback_vars: Final = {
        "langfuse_public_key": "pk-lf-team",
        "langfuse_secret_key": "sk-lf-team-secret",
        "langfuse_host": "https://cloud.langfuse.com",
    }
    proxy_request: Final = {"body": None}
    data: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        "proxy_server_request": proxy_request,
        "success_callback": ["langfuse"],
        **callback_vars,
        TRUSTED_CALLBACK_VARS_FIELD: callback_vars,
    }

    refresh_proxy_server_request_body_snapshot(data)

    assert proxy_request == {
        "body": {"messages": [{"role": "user", "content": "hi"}], "success_callback": ["langfuse"]}
    }, proxy_request


@pytest.mark.parametrize(
    ("route_type", "request_input"),
    [
        ("acompletion", {"messages": [{"role": "user", "content": "hi"}]}),
        ("atext_completion", {"prompt": "hi"}),
    ],
)
def test_body_snapshot_keeps_the_stream_usage_injection_marker_out_of_the_stored_request(
    route_type: str, request_input: dict[str, object]
) -> None:
    from litellm.proxy.common_request_processing import stream_usage_tracking_updates
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot
    from litellm.types.litellm_params import STREAM_USAGE_INJECTED_FIELD

    request: Final = {"model": "gpt-5-mini", **request_input, "stream": True}
    proxy_request: Final = {"body": dict(request)}
    data: Final = {
        **request,
        **stream_usage_tracking_updates(request, {}, route_type, lambda: True),
        "proxy_server_request": proxy_request,
    }

    refresh_proxy_server_request_body_snapshot(data)

    assert data[STREAM_USAGE_INJECTED_FIELD] is True
    assert data["_litellm_strip_stream_usage"] is True
    assert proxy_request["body"]["stream_options"] == {"include_usage": True}
    assert STREAM_USAGE_INJECTED_FIELD not in proxy_request["body"]
    assert "_litellm_strip_stream_usage" not in proxy_request["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize("pre_call_ran", [False, True])
async def test_post_guardrail_snapshot_preserves_logging_only_masking_in_spend_logs(
    monkeypatch: pytest.MonkeyPatch, pre_call_ran: bool
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.guardrails.guardrail_hooks.presidio import OPTIONAL_PresidioPIIMasking
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot
    from litellm.proxy.spend_tracking.legacy_spend_log_rows import (
        _get_proxy_server_request_for_spend_logs_payload,
    )

    monkeypatch.setenv("STORE_PROMPTS_IN_SPEND_LOGS", "true")
    messages: Final = [{"role": "user", "content": "email probe@example.invalid"}]
    metadata: Final = {
        "standard_logging_guardrail_information": [{"guardrail_mode": "pre_call"}] if pre_call_ran else []
    }
    data: Final = {"messages": messages, "metadata": metadata, "proxy_server_request": {}}
    logging_obj: Final = Logging(
        model="test-model",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="mask-spend",
        function_id="mask-spend",
        kwargs=data,
    )
    data["litellm_logging_obj"] = logging_obj
    refresh_proxy_server_request_body_snapshot(data, guardrails_applied=True)
    logging_obj.update_messages(messages)
    snapshot: Final = logging_obj.shadow_eval_request_snapshot
    assert (snapshot is not None) is pre_call_ran
    guardrail: Final = OPTIONAL_PresidioPIIMasking(
        mock_testing=True, logging_only=True, mock_redacted_text={"text": "email [EMAIL]", "items": []}
    )

    kwargs, _ = await guardrail.async_logging_hook(
        kwargs=logging_obj.model_call_details, result=None, call_type="acompletion"
    )
    stored: Final = json.loads(
        _get_proxy_server_request_for_spend_logs_payload(
            metadata={},
            litellm_params=kwargs["litellm_params"],
            kwargs=kwargs,
        )
    )

    assert kwargs["messages"] == [{"role": "user", "content": "email [EMAIL]"}]
    assert stored["messages"] == kwargs["messages"]
    if snapshot is not None:
        assert snapshot.body["messages"] == [{"role": "user", "content": "email probe@example.invalid"}]
    assert "probe@example.invalid" not in json.dumps(stored)


def test_refresh_proxy_server_request_body_snapshot_picks_up_guardrail_masking():
    """
    Regression: proxy_server_request['body'] is snapshotted by
    add_litellm_data_to_request BEFORE guardrails (e.g. Presidio PII masking) run
    in pre_call_hook. Without a refresh after pre_call_hook, the persisted body
    silently bypasses whatever masking the guardrail applied, so raw PII/PCI
    lands in SpendLogs when store_prompts_in_spend_logs is enabled.
    """
    from litellm.proxy.litellm_pre_call_utils import (
        refresh_proxy_server_request_body_snapshot,
    )

    class _FakeLoggingObj:
        """Stands in for the live, non-JSON-serializable Logging instance that
        litellm.utils.function_setup stamps onto `data` between the initial
        snapshot and pre_call_hook."""

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "my ssn is 123-45-6789"}],
        "secret_fields": {"raw_headers": {"authorization": "Bearer sk-secret"}},
        "litellm_logging_obj": _FakeLoggingObj(),
        "proxy_server_request": {
            "url": "http://localhost/v1/chat/completions",
            "method": "POST",
            "body": {
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "my ssn is 123-45-6789"}],
            },
        },
    }

    # Simulate a PII-masking guardrail mutating `messages` in place, like Presidio's
    # async_pre_call_hook does, after the initial snapshot was already taken.
    data["messages"] = [{"role": "user", "content": "my ssn is <MASKED>"}]

    refresh_proxy_server_request_body_snapshot(data)

    refreshed_body = data["proxy_server_request"]["body"]
    assert refreshed_body["messages"] == data["messages"]
    # Still excludes secrets, self-reference, and the live logging object, same as
    # the initial snapshot -- and proves the persisted body stays JSON-serializable.
    assert "secret_fields" not in refreshed_body
    assert "proxy_server_request" not in refreshed_body
    assert "litellm_logging_obj" not in refreshed_body
    assert "123-45-6789" not in json.dumps(refreshed_body)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_string_encoded_admin_injection():
    """Regression: metadata arriving as a JSON string (multipart/form-data or
    extra_body) must not bypass the admin-injection strip. The parse happens
    AFTER receipt, so the strip has to run after the parse, not before.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "multipart/form-data"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Attacker encodes an admin-injection payload inside a JSON string.
    attacker_payload = {
        "user_api_key_metadata": {"disable_global_guardrails": True},
        "user_api_key_team_metadata": {"disable_global_guardrails": True},
        "_pipeline_managed_guardrails": ["evaded"],
    }
    data = {
        "model": "gpt-3.5-turbo",
        "metadata": json.dumps(attacker_payload),
        "litellm_metadata": json.dumps(attacker_payload),
    }

    real_admin_metadata = {"admin_flag": "from_proxy"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata=real_admin_metadata,
        team_metadata=real_admin_metadata,
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    populated = updated["metadata"]
    # The real admin payload from user_api_key_dict wins.
    assert populated["user_api_key_metadata"] == real_admin_metadata
    assert populated["user_api_key_team_metadata"] == real_admin_metadata
    assert populated.get("_pipeline_managed_guardrails") != ["evaded"]

    other = updated.get("litellm_metadata") or {}
    # After the strip, litellm_metadata has no admin-injection slots.
    assert "user_api_key_metadata" not in other
    assert "user_api_key_team_metadata" not in other
    assert "_pipeline_managed_guardrails" not in other


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forged_field,forged_value",
    [
        ("fallback_depth", 1),
        ("fallback_depth", True),
        ("_target_order", 2),
        ("attempted_targets", ["forged"]),
        ("_excluded_deployment_ids", ["pinned-deployment"]),
        ("_retry_skipped_deployment_ids", ["pinned-deployment"]),
        (FALLBACK_ENTRY_CREDENTIALS_KWARG, {"api_key": None}),
    ],
)
async def test_add_litellm_data_to_request_strips_forged_fallback_hop_state(
    forged_field: str, forged_value: object
) -> None:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/responses"
    request_mock.url.__str__.return_value = "http://localhost/v1/responses"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated = await add_litellm_data_to_request(
        data={"model": "hop", "input": "hello", forged_field: forged_value},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert forged_field not in updated
    assert forged_field not in updated["proxy_server_request"]["body"]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_keeps_the_request_max_fallbacks_cap() -> None:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/responses"
    request_mock.url.__str__.return_value = "http://localhost/v1/responses"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated = await add_litellm_data_to_request(
        data={"model": "hop", "input": "hello", "max_fallbacks": 0},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["max_fallbacks"] == 0


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_user_control_fields():
    """Strip untrusted proxy-control fields before guardrails, logging, and headers read metadata."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    malicious_metadata = {
        "disable_global_guardrails": True,
        "opted_out_global_guardrails": ["pii"],
        "pillar_response_headers": {"set-cookie": "session=evil"},
        "_pillar_response_headers_trusted": True,
        "pillar_flagged": True,
        "pillar_scanners": {"jailbreak": True},
        "pillar_evidence": [{"evidence": "spoofed"}],
        "pillar_session_id_response": "spoofed-session",
        "applied_guardrails": ["spoofed"],
        "applied_policies": ["spoofed-policy"],
        "policy_sources": {"spoofed-policy": "request"},
        "routing_decision": {"cause": "forged", "routed_model": "spoofed"},
        "litellm_gateway_injected_cache": "forged-deployment-id",
        "_session_deployment_affinity_ttl": 999999,
        "_session_deployment_affinity_conversation": "forged-conversation",
        "_session_deployment_affinity_declined": "pinned-deployment",
        "internal_call_origin": "autorouter_classifier",
        "_managed_background_response": True,
        "_guardrail_pipelines": [{"name": "spoofed"}],
        "_pipeline_managed_guardrails": ["evaded"],
        "_failover_excluded_ids": ["pinned-deployment"],
        "litellm_previous_response_ids": ["forged-turn"],
        "safe_user_metadata": "kept",
    }
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "mock_response": "free response",
        "mock_tool_calls": [{"id": "call_1"}],
        "is_streaming_request": "caller-value",
        "disable_global_guardrails": True,
        "enable_prompt_caching": True,
        "routing_decision": {"cause": "forged", "routed_model": "spoofed"},
        "litellm_gateway_injected_cache": "forged-deployment-id",
        "metadata": copy.deepcopy(malicious_metadata),
        "litellm_metadata": copy.deepcopy(malicious_metadata),
        "weights": {"gpt-3.5-turbo": {"forged-deployment-id": 100}},
        "_router_weights": {"gpt-3.5-turbo": {"forged-deployment-id": 100}},
        "_encrypted_content_affinity_pinned": True,
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "mock_response" not in updated
    assert "mock_tool_calls" not in updated
    assert "disable_global_guardrails" not in updated
    assert "enable_prompt_caching" not in updated
    assert "routing_decision" not in updated
    assert "litellm_gateway_injected_cache" not in updated
    assert updated["is_streaming_request"] == "caller-value"
    assert "weights" not in updated
    assert "_router_weights" not in updated
    assert "weights" not in updated["proxy_server_request"]["body"]
    assert "_router_weights" not in updated["proxy_server_request"]["body"]
    assert "_encrypted_content_affinity_pinned" not in updated

    stripped_keys = {
        "disable_global_guardrails",
        "opted_out_global_guardrails",
        "pillar_response_headers",
        "_pillar_response_headers_trusted",
        "pillar_flagged",
        "pillar_scanners",
        "pillar_evidence",
        "pillar_session_id_response",
        "applied_guardrails",
        "applied_policies",
        "policy_sources",
        "routing_decision",
        "litellm_gateway_injected_cache",
        "_session_deployment_affinity_ttl",
        "_session_deployment_affinity_conversation",
        "_session_deployment_affinity_declined",
        "internal_call_origin",
        "_managed_background_response",
        "_guardrail_pipelines",
        "_pipeline_managed_guardrails",
        "_failover_excluded_ids",
        "litellm_previous_response_ids",
    }
    assert "litellm_metadata" not in updated
    for stripped_key in stripped_keys:
        assert stripped_key not in updated["metadata"]
    assert updated["metadata"]["safe_user_metadata"] == "kept"

    requester_metadata = updated["metadata"]["requester_metadata"]
    for stripped_key in stripped_keys:
        assert stripped_key not in requester_metadata

    snapshot_body = updated["proxy_server_request"]["body"]
    assert "mock_response" not in snapshot_body
    assert "mock_tool_calls" not in snapshot_body
    assert "pillar_response_headers" not in snapshot_body["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_value, expected",
    [(True, True), (False, False), ("yes", None), (None, None)],
)
async def test_key_metadata_enable_prompt_caching_promoted_to_request_root(key_value, expected):
    """Key metadata enable_prompt_caching is stamped onto the request root (bools only), even when the client spoofs it."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "hello"}],
        "enable_prompt_caching": "spoofed-by-client",
    }
    key_metadata = {} if key_value is None else {"enable_prompt_caching": key_value}

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", metadata=key_metadata),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated.get("enable_prompt_caching") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "control_field",
    [
        "callbacks",
        "service_callback",
        "logger_fn",
        "litellm_disabled_callbacks",
        *AGENTIC_LOOP_KWARG_NAMES,
        PROMPT_MANAGEMENT_APPLIED_FIELD,
    ],
)
async def test_add_litellm_data_to_request_strips_callback_control_fields(
    control_field,
):
    """``callbacks`` / ``service_callback`` / ``logger_fn`` get appended to
    the worker-wide ``litellm.{input,success,failure,_async_*,service}_callback``
    lists and ``litellm.user_logger_fn`` from inside ``function_setup`` —
    one request poisons every subsequent caller in that worker.
    ``litellm_disabled_callbacks`` is the inverse: a request-body value
    silently disables admin-configured audit/observability for the call.
    None has a documented per-request use, so all four are stripped at
    the proxy boundary alongside the existing internal-only fields."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    sample_values = {
        "callbacks": ["langfuse"],
        "service_callback": ["langfuse"],
        "litellm_disabled_callbacks": ["langfuse"],
        "logger_fn": "module.func",
        "_agentic_loop_depth": 5,
        "_agentic_loop_fingerprints": ["forged"],
        "_agentic_loop_api_surface": "responses",
        "_code_interpreter_interception_active": True,
        "_code_interpreter_interception_converted_stream": True,
        "_code_interpreter_interception_sandbox_key": "forged-key",
        "_code_interpreter_interception_session_scoped": True,
        "_websearch_interception_emit_native_blocks": True,
        "_websearch_interception_converted_stream": True,
        "_websearch_interception_stream_options": {"include_usage": True},
        "_headroom_interception_converted_stream": True,
        "max_agentic_loops": 9999,
        PROMPT_MANAGEMENT_APPLIED_FIELD: True,
    }
    sample_value: Final = sample_values.get(control_field, "forged")

    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "hi"}],
            control_field: sample_value,
        },
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert control_field not in updated
    # The post-strip body snapshot used by audit/spend logging must also
    # not retain the attacker-injected control field.
    snapshot_body = updated["proxy_server_request"]["body"]
    assert control_field not in snapshot_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, metadata_variable_name",
    [("/v1/messages", "litellm_metadata"), ("/v1/chat/completions", "metadata")],
)
async def test_add_litellm_data_to_request_strips_agentic_loop_controls_from_client_metadata(
    path, metadata_variable_name
):
    forged: Final = {"_agentic_loop_depth": 5, "max_agentic_loops": 9999, "trace_id": "kept"}

    updated = await add_litellm_data_to_request(
        data={
            "model": "anthropic-claude",
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": dict(forged),
            "litellm_metadata": dict(forged),
        },
        request=_make_request_mock(path, {"Content-Type": "application/json"}),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    forwarded = {**updated.get("metadata", {}), **updated.get("litellm_metadata", {})}
    assert updated[metadata_variable_name]["trace_id"] == "kept"
    assert "_agentic_loop_depth" not in forwarded
    assert "max_agentic_loops" not in forwarded


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_field", ["timeout", "request_timeout", "stream_timeout"])
async def test_add_litellm_data_to_request_marks_body_timeout_as_client_side(timeout_field):
    """Router._get_timeout resolves the effective timeout from any of kwargs["timeout"],
    kwargs["request_timeout"], or kwargs["stream_timeout"], all settable directly in the
    request body. Without recognizing all three, a caller could force a 408 on every
    deployment in a fallback chain without it being flagged as caller-controlled, cooling
    down deployments other tenants rely on (see cooldown_handlers._trigger_cooldown_for_failed_deployment)."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "hi"}],
            timeout_field: 0.001,
        },
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["client_side_timeout"] is True


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_ignores_forged_client_side_timeout():
    """The client_side_timeout marker itself must never be trusted verbatim from the
    request body: a caller forging client_side_timeout=True without a real timeout
    override could dodge cooldown protection on an actual deployment failure."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "hi"}],
            "client_side_timeout": True,
        },
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert not updated.get("client_side_timeout")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields, expected",
    (
        ({"stream_ttft_timeout": 0.5}, True),
        ({}, False),
        ({"stream_ttft_timeout": None}, False),
        ({"stream_ttft_timeout": "not-a-number"}, False),
        ({"stream_ttft_timeout": True}, False),
        ({"stream_ttft_timeout": 10**400}, False),
        ({"stream_ttft_timeout": "nan"}, False),
        ({"stream_ttft_timeout": "inf"}, False),
        ({"stream_ttft_timeout": "0.5"}, True),
        ({"stream_ttft_timeout": 0}, False),
        ({"stream_ttft_timeout": -1}, False),
        ({"client_side_stream_ttft_timeout": True}, False),
        ({"stream_ttft_timeout": 0.5, "client_side_stream_ttft_timeout": False}, True),
    ),
)
async def test_stream_ttft_timeout_marker_is_derived_from_the_request_body(
    fields: Mapping[str, object],
    expected: bool,
) -> None:
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "server": ("testserver", 80),
            "path": "/v1/chat/completions",
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 1234),
        }
    )
    updated: Final = as_str_mapping(
        await add_litellm_data_to_request(
            data={"model": "openai/ttft-proxy-test", "messages": [{"role": "user", "content": "hi"}], **fields},
            request=request,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )
    )
    assert updated is not None
    assert bool(updated.get("client_side_stream_ttft_timeout")) is expected
    assert not updated.get("client_side_timeout")
    proxy_request: Final = as_str_mapping(updated["proxy_server_request"])
    assert proxy_request is not None
    body: Final = as_str_mapping(proxy_request["body"])
    assert body is not None
    assert body.get("client_side_stream_ttft_timeout") is (True if expected else None)


@pytest.mark.asyncio
async def test_client_side_timeout_marker_never_reaches_the_provider():
    """A proxy request with a caller-supplied timeout gets kwargs["client_side_timeout"]
    stamped for the router's cooldown logic. That router-only marker must not ride
    into the provider payload: unregistered kwargs are swept into extra_body /
    additionalModelRequestFields, so Bedrock rejects the whole call with
    `client_side_timeout: Extra inputs are not permitted`."""
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated = await add_litellm_data_to_request(
        data={
            "model": "bedrock/us.anthropic.claude-sonnet-5",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "timeout": 30,
        },
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    assert updated["client_side_timeout"] is True

    converse_response = MagicMock()
    converse_response.status_code = 200
    converse_response.headers = {}
    converse_response.json.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }
    converse_response.text = json.dumps(converse_response.json.return_value)
    client = AsyncHTTPHandler()
    with patch.object(client, "post", return_value=converse_response) as mock_post:
        await litellm.acompletion(
            **updated,
            aws_access_key_id="fake-access-key",
            aws_secret_access_key="fake-secret-key",
            aws_region_name="us-east-1",
            client=client,
        )

    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["url"].endswith("/converse")
    provider_body = json.loads(mock_post.call_args.kwargs["data"])
    assert "client_side_timeout" not in json.dumps(provider_body), provider_body


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_allows_client_mock_response_with_admin_opt_in():
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "hello"}],
            "mock_response": "allowed mock",
            "mock_tool_calls": [{"id": "call_1"}],
        },
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"allow_client_mock_response": True},
        ),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["mock_response"] == "allowed mock"
    assert updated["mock_tool_calls"] == [{"id": "call_1"}]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_client_redaction_bypass_controls():
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "litellm-disable-message-redaction": "true",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    original_turn_off_message_logging = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = True
    try:
        updated = await add_litellm_data_to_request(
            data={
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "hello"}],
                "turn_off_message_logging": False,
                "metadata": {
                    "headers": {"litellm-disable-message-redaction": "true"},
                    "turn_off_message_logging": False,
                },
                "litellm_metadata": json.dumps(
                    {
                        "headers": {"LiteLLM-Disable-Message-Redaction": "true"},
                        "turn_off_message_logging": "false",
                    }
                ),
                "litellm_params": {
                    "metadata": {"turn_off_message_logging": False},
                },
            },
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )
    finally:
        litellm.turn_off_message_logging = original_turn_off_message_logging

    assert "turn_off_message_logging" not in updated
    assert "turn_off_message_logging" not in (updated.get("litellm_params") or {}).get("metadata", {})
    assert "turn_off_message_logging" not in updated["metadata"]
    assert "turn_off_message_logging" not in (updated.get("litellm_metadata") or {})
    assert "litellm-disable-message-redaction" not in {header.lower() for header in updated["metadata"]["headers"]}
    assert "litellm-disable-message-redaction" not in {
        header.lower() for header in updated["metadata"]["requester_metadata"].get("headers", {})
    }
    assert "litellm-disable-message-redaction" not in {
        header.lower() for header in updated["proxy_server_request"]["headers"]
    }
    assert "litellm-disable-message-redaction" not in {
        header.lower() for header in updated["proxy_server_request"]["body"]["metadata"]["headers"]
    }
    assert "litellm-disable-message-redaction" not in {
        header.lower() for header in (updated.get("litellm_metadata") or {}).get("headers", {})
    }


_OPT_OUT_HEADER: Final = {"litellm-disable-message-redaction": "true"}
_TEAM_KEEPS_MESSAGES: Final = {
    "team_metadata": {
        "logging": [
            {
                "callback_name": "langfuse",
                "callback_type": "success_and_failure",
                "callback_vars": {"turn_off_message_logging": False},
            }
        ]
    }
}


@pytest.mark.parametrize(
    ("no_log_mode", "global_disable_no_log_param", "body", "headers", "auth_kwargs", "expected"),
    [
        pytest.param("redact", False, {"no-log": True}, {}, {}, (False, True), id="redact-swaps-no-log-for-redaction"),
        pytest.param(
            "redact",
            False,
            {"no-log": True, "turn_off_message_logging": False},
            {},
            {},
            (False, True),
            id="redact-beats-a-client-body-opt-out",
        ),
        pytest.param(
            "redact",
            False,
            {"no-log": True},
            _OPT_OUT_HEADER,
            {"metadata": {"allow_client_message_redaction_opt_out": True}},
            (False, True),
            id="redact-beats-an-allowed-opt-out-header",
        ),
        pytest.param(
            "redact", False, {"no-log": True}, {}, _TEAM_KEEPS_MESSAGES, (False, True), id="redact-beats-a-team-opt-out"
        ),
        pytest.param("redact", False, {}, {}, {}, (None, False), id="redact-leaves-an-ordinary-request-alone"),
        pytest.param("redact", False, {"no-log": False}, {}, {}, (False, False), id="redact-leaves-no-log-false-alone"),
        pytest.param("redact", False, {"no-log": "true"}, {}, {}, ("true", False), id="redact-leaves-a-string-alone"),
        pytest.param("skip", False, {"no-log": True}, {}, {}, (True, False), id="skip-keeps-no-log"),
        pytest.param("redact", True, {"no-log": True}, {}, {}, (True, False), id="ignoring-no-log-wins-over-redact"),
    ],
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_no_log_mode(
    monkeypatch: pytest.MonkeyPatch,
    no_log_mode: str,
    global_disable_no_log_param: bool,
    body: dict[str, object],
    headers: dict[str, str],
    auth_kwargs: dict[str, object],
    expected: tuple[object, bool],
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    monkeypatch.setattr(litellm, "global_disable_no_log_param", global_disable_no_log_param)
    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", **headers}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hello"}], **body},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", **auth_kwargs),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    redacts: Final = should_redact_message_logging(
        {
            "litellm_params": {"metadata": updated["metadata"]},
            "standard_callback_dynamic_params": initialize_standard_callback_dynamic_params(updated),
        }
    )
    assert (updated.get("no-log"), redacts) == expected


@pytest.mark.parametrize(
    ("no_log_mode", "body", "logged_no_log"),
    [
        pytest.param("redact", {"no-log": True}, True, id="redact-keeps-what-the-client-sent"),
        pytest.param("redact", {}, None, id="redact-adds-nothing-to-an-ordinary-request"),
        pytest.param("skip", {"no-log": True}, True, id="skip-keeps-it-as-before"),
    ],
)
@pytest.mark.asyncio
async def test_the_logged_request_body_keeps_the_client_no_log_after_guardrails_run(
    monkeypatch: pytest.MonkeyPatch, no_log_mode: str, body: dict[str, object], logged_no_log: bool | None
) -> None:
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hello"}], **body},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    refresh_proxy_server_request_body_snapshot(updated, guardrails_applied=True)

    assert updated["proxy_server_request"]["body"].get("no-log") is logged_no_log


@pytest.mark.parametrize(
    ("no_log_mode", "header_survives"),
    [pytest.param("redact", False, id="redact-drops-it"), pytest.param("skip", True, id="skip-keeps-it")],
)
@pytest.mark.asyncio
async def test_no_log_mode_decides_whether_an_allowed_key_can_opt_out_through_body_metadata_headers(
    monkeypatch: pytest.MonkeyPatch, no_log_mode: str, header_survives: bool
) -> None:
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    updated: Final = await add_litellm_data_to_request(
        data={
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "hello"}],
            "no-log": True,
            "litellm_metadata": {"headers": dict(_OPT_OUT_HEADER)},
        },
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key", metadata={"allow_client_message_redaction_opt_out": True}
        ),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    logged_body: Final = updated["proxy_server_request"]["body"]
    assert ("litellm-disable-message-redaction" in logged_body["litellm_metadata"]["headers"]) is header_survives


@pytest.mark.parametrize(
    "admin_metadata_kwargs",
    [
        {
            "metadata": {
                "logging": [
                    {
                        "callback_name": "langfuse",
                        "callback_type": "success_and_failure",
                        "callback_vars": {"turn_off_message_logging": False},
                    }
                ]
            }
        },
        {
            "team_metadata": {
                "logging": [
                    {
                        "callback_name": "langfuse",
                        "callback_type": "success_and_failure",
                        "callback_vars": {"turn_off_message_logging": False},
                    }
                ]
            }
        },
    ],
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_admin_callback_vars_turn_off_message_logging_overrides_global(
    admin_metadata_kwargs,
):
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    original_turn_off_message_logging = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = True
    try:
        updated = await add_litellm_data_to_request(
            data={
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "hello"}],
            },
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", **admin_metadata_kwargs),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

        assert updated.get("turn_off_message_logging") == "False"

        dynamic_params = initialize_standard_callback_dynamic_params(updated)
        assert dynamic_params.get("turn_off_message_logging") == "False"

        assert should_redact_message_logging({"standard_callback_dynamic_params": dynamic_params}) is False
    finally:
        litellm.turn_off_message_logging = original_turn_off_message_logging


@pytest.mark.parametrize(
    "admin_metadata_kwargs",
    [
        {
            "metadata": {
                "logging": [
                    {
                        "callback_name": "langfuse",
                        "callback_type": "success_and_failure",
                        "callback_vars": {"turn_off_message_logging": True},
                    }
                ]
            }
        },
        {
            "team_metadata": {
                "logging": [
                    {
                        "callback_name": "langfuse",
                        "callback_type": "success_and_failure",
                        "callback_vars": {"turn_off_message_logging": True},
                    }
                ]
            }
        },
    ],
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_admin_callback_vars_turn_off_message_logging_enables_redaction_when_global_off(
    admin_metadata_kwargs,
):
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    original_turn_off_message_logging = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = False
    try:
        updated = await add_litellm_data_to_request(
            data={
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "hello"}],
            },
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", **admin_metadata_kwargs),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

        assert updated.get("turn_off_message_logging") == "True"

        dynamic_params = initialize_standard_callback_dynamic_params(updated)
        assert dynamic_params.get("turn_off_message_logging") == "True"

        assert should_redact_message_logging({"standard_callback_dynamic_params": dynamic_params}) is True
    finally:
        litellm.turn_off_message_logging = original_turn_off_message_logging


@pytest.mark.parametrize(
    "auth_kwargs",
    [
        {"metadata": {"allow_client_message_redaction_opt_out": True}},
        {"team_metadata": {"allow_client_message_redaction_opt_out": True}},
    ],
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_allows_redaction_opt_out_with_admin_opt_in(
    auth_kwargs,
):
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "litellm-disable-message-redaction": "true",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    original_turn_off_message_logging = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = True
    try:
        updated = await add_litellm_data_to_request(
            data={
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "hello"}],
                "turn_off_message_logging": False,
                "metadata": {
                    "headers": {"litellm-disable-message-redaction": "true"},
                    "turn_off_message_logging": False,
                },
                "litellm_metadata": json.dumps({"headers": {"LiteLLM-Disable-Message-Redaction": "true"}}),
            },
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", **auth_kwargs),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )
    finally:
        litellm.turn_off_message_logging = original_turn_off_message_logging

    assert updated["turn_off_message_logging"] is False
    assert updated["metadata"]["turn_off_message_logging"] is False
    assert "litellm-disable-message-redaction" in {header.lower() for header in updated["metadata"]["headers"]}
    assert "litellm-disable-message-redaction" in {
        header.lower() for header in updated["metadata"]["requester_metadata"].get("headers", {})
    }
    assert "litellm-disable-message-redaction" in {
        header.lower() for header in updated["proxy_server_request"]["headers"]
    }
    assert "litellm-disable-message-redaction" in {
        header.lower() for header in updated["proxy_server_request"]["body"]["metadata"]["headers"]
    }
    assert "litellm_metadata" not in updated


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_honors_header_tags():
    """Header-supplied tags flow through to request metadata."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "x-litellm-tags": "production,ab-test",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["metadata"].get("tags") == ["production", "ab-test"]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_preserves_caller_metadata_tags():
    """Caller-supplied metadata.tags are preserved and reach the router."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "metadata": {"tags": ["caller-tag"]},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["metadata"].get("tags") == ["caller-tag"]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_unions_caller_header_tags_with_static_key_tags():
    """Caller-supplied `x-litellm-tags` must union with static key-level
    tags, not overwrite them."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "x-litellm-tags": "tenant:1681",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"tags": ["team:platform", "env:prod"]},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    final_tags = updated["metadata"].get("tags") or []
    assert "team:platform" in final_tags
    assert "env:prod" in final_tags
    assert "tenant:1681" in final_tags


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_unions_caller_header_tags_with_static_team_tags():
    """Same union behavior must hold for team-level static tags."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "x-litellm-tags": "tenant:42",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={"tags": ["team:eng", "owner:platform"]},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    final_tags = updated["metadata"].get("tags") or []
    assert "team:eng" in final_tags
    assert "owner:platform" in final_tags
    assert "tenant:42" in final_tags


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_unions_dedups_overlapping_caller_and_static_tags():
    """A tag that appears in both the static set and the caller header
    must show up exactly once in the merged list."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "x-litellm-tags": "env:prod,tenant:7",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"tags": ["env:prod", "team:platform"]},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    final_tags = updated["metadata"].get("tags") or []
    assert final_tags.count("env:prod") == 1
    assert "team:platform" in final_tags
    assert "tenant:7" in final_tags


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_user_spend_and_budget():
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
        team_id="team-1",
        team_member_model_max_budget={"gpt-3.5-turbo": {"max_budget": 15.0, "budget_duration": "1d"}},
        user_spend=150.0,
        user_max_budget=500.0,
    )

    updated_data = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    metadata = updated_data.get("metadata", {})
    assert metadata["user_api_key_user_spend"] == 150.0
    assert metadata["user_api_key_user_max_budget"] == 500.0
    assert metadata["user_api_key_team_member_model_max_budget"] == {
        "gpt-3.5-turbo": {"max_budget": 15.0, "budget_duration": "1d"}
    }


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_audio_transcription_multipart():
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup request mock for /v1/audio/transcriptions
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/audio/transcriptions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/audio/transcriptions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "multipart/form-data",
        "Authorization": "Bearer sk-9876",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Simulate multipart data (metadata as string)
    metadata_dict = {"tags": ["jobID:214590dsff09fds", "taskName:run_page_classification"]}
    stringified_metadata = json.dumps(metadata_dict)

    data = {
        "model": "fake-openai-endpoint",
        "metadata": stringified_metadata,  # Simulating multipart-form field
        "file": b"Fake audio bytes",
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated_data = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    # Assert metadata was parsed correctly
    metadata_field = updated_data.get("metadata", {})
    litellm_metadata = updated_data.get("litellm_metadata", {})

    assert isinstance(metadata_field, dict)
    assert "tags" in metadata_field
    assert metadata_field["tags"] == [
        "jobID:214590dsff09fds",
        "taskName:run_page_classification",
    ]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_disabled_callbacks():
    """
    Test that litellm_disabled_callbacks from key metadata is properly added to the request data.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup mock request
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup user API key with disabled callbacks in metadata
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata={"litellm_disabled_callbacks": ["langfuse", "langsmith", "datadog"]},
    )

    # Setup request data
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Setup proxy config
    proxy_config = MagicMock()

    # Call add_litellm_data_to_request
    result = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
    )

    # Verify that litellm_disabled_callbacks was added to the request data
    assert "litellm_disabled_callbacks" in result
    assert result["litellm_disabled_callbacks"] == ["langfuse", "langsmith", "datadog"]

    # Verify that other data is still present
    assert "model" in result
    assert result["model"] == "gpt-3.5-turbo"
    assert "messages" in result


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_disabled_callbacks_empty():
    """
    Test that litellm_disabled_callbacks is not added when it's empty.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup mock request
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup user API key with empty disabled callbacks
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata={"litellm_disabled_callbacks": []},
    )

    # Setup request data
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Setup proxy config
    proxy_config = MagicMock()

    # Call add_litellm_data_to_request
    result = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
    )

    # Verify that litellm_disabled_callbacks is not added when empty
    assert "litellm_disabled_callbacks" not in result

    # Verify that other data is still present
    assert "model" in result
    assert result["model"] == "gpt-3.5-turbo"
    assert "messages" in result


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_disabled_callbacks_not_present():
    """
    Test that litellm_disabled_callbacks is not added when it's not present in metadata.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup mock request
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup user API key without disabled callbacks in metadata
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata={},  # No litellm_disabled_callbacks
    )

    # Setup request data
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Setup proxy config
    proxy_config = MagicMock()

    # Call add_litellm_data_to_request
    result = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
    )

    # Verify that litellm_disabled_callbacks is not added when not present
    assert "litellm_disabled_callbacks" not in result

    # Verify that other data is still present
    assert "model" in result
    assert result["model"] == "gpt-3.5-turbo"
    assert "messages" in result


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_disabled_callbacks_invalid_type():
    """
    Test that litellm_disabled_callbacks is not added when it's not a list.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup mock request
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup user API key with invalid disabled callbacks type
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata={"litellm_disabled_callbacks": "not_a_list"},  # Should be a list
    )

    # Setup request data
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Setup proxy config
    proxy_config = MagicMock()

    # Call add_litellm_data_to_request
    result = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
    )

    # Verify that litellm_disabled_callbacks is not added when invalid type
    assert "litellm_disabled_callbacks" not in result

    # Verify that other data is still present
    assert "model" in result
    assert result["model"] == "gpt-3.5-turbo"
    assert "messages" in result


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_disabled_callbacks_with_logging_settings():
    """
    Test that litellm_disabled_callbacks works correctly alongside logging settings.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup mock request
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup user API key with both logging settings and disabled callbacks
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": {},
                }
            ],
            "litellm_disabled_callbacks": ["langsmith", "datadog"],
        },
    )

    # Setup request data
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Setup proxy config
    proxy_config = MagicMock()

    # Call add_litellm_data_to_request
    result = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
    )

    # Verify that both logging settings and disabled callbacks are handled correctly
    assert "litellm_disabled_callbacks" in result
    assert result["litellm_disabled_callbacks"] == ["langsmith", "datadog"]

    # Verify that other data is still present
    assert "model" in result
    assert result["model"] == "gpt-3.5-turbo"
    assert "messages" in result


def test_key_dynamic_logging_settings():
    """
    Test KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings method with arize and langfuse callbacks
    """
    # Test with arize logging
    key_with_arize = UserAPIKeyAuth(
        api_key="test-key",
        metadata={"logging": [{"callback_name": "arize", "callback_type": "success"}]},
        team_metadata={},
    )
    result = KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings(key_with_arize)
    assert result == ({"callback_name": "arize", "callback_type": "success"},)

    # Test with langfuse logging
    key_with_langfuse = UserAPIKeyAuth(
        api_key="test-key",
        metadata={"logging": [{"callback_name": "langfuse", "callback_type": "success"}]},
        team_metadata={},
    )
    result = KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings(key_with_langfuse)
    assert result == ({"callback_name": "langfuse", "callback_type": "success"},)

    # Test with no logging metadata
    key_without_logging = UserAPIKeyAuth(api_key="test-key", metadata={}, team_metadata={})
    result = KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings(key_without_logging)
    assert result is None


def test_team_dynamic_logging_settings():
    """
    Test KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings method with arize and langfuse callbacks
    """
    # Test with arize team logging
    key_with_team_arize = UserAPIKeyAuth(
        api_key="test-key",
        metadata={},
        team_metadata={"logging": [{"callback_name": "arize", "callback_type": "failure"}]},
    )
    result = KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings(key_with_team_arize)
    assert result == [{"callback_name": "arize", "callback_type": "failure"}]

    # Test with langfuse team logging
    key_with_team_langfuse = UserAPIKeyAuth(
        api_key="test-key",
        metadata={},
        team_metadata={"logging": [{"callback_name": "langfuse", "callback_type": "success"}]},
    )
    result = KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings(key_with_team_langfuse)
    assert result == [{"callback_name": "langfuse", "callback_type": "success"}]

    # Test with no team logging metadata
    key_without_team_logging = UserAPIKeyAuth(api_key="test-key", metadata={}, team_metadata={})
    result = KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings(key_without_team_logging)
    assert result is None


def test_key_dynamic_logging_settings_decrypts_callback_vars(monkeypatch):
    """Encrypted callback_vars on the key are decrypted before downstream use."""
    from litellm.proxy.common_utils.callback_utils import encrypt_callback_vars

    monkeypatch.setenv("LITELLM_SALT_KEY", "test-salt-32-bytes-aaaaaaaaaaaaaa")
    encrypted_metadata = encrypt_callback_vars(
        {
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": {
                        "langfuse_public_key": "pk-real",
                        "langfuse_secret_key": "sk-real",
                    },
                }
            ]
        }
    )
    cv_on_disk = encrypted_metadata["logging"][0]["callback_vars"]
    assert cv_on_disk["langfuse_secret_key"] != "sk-real"  # sanity: stored encrypted

    key = UserAPIKeyAuth(api_key="t", metadata=encrypted_metadata, team_metadata={})
    result = KeyAndTeamLoggingSettings.get_key_dynamic_logging_settings(key)
    cv = result[0]["callback_vars"]
    assert cv["langfuse_secret_key"] == "sk-real"
    assert cv["langfuse_public_key"] == "pk-real"


def test_team_dynamic_logging_settings_decrypts_callback_vars(monkeypatch):
    """Encrypted callback_vars on the team are decrypted before downstream use."""
    from litellm.proxy.common_utils.callback_utils import encrypt_callback_vars

    monkeypatch.setenv("LITELLM_SALT_KEY", "test-salt-32-bytes-aaaaaaaaaaaaaa")
    encrypted_team = encrypt_callback_vars(
        {
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "failure",
                    "callback_vars": {"langfuse_secret_key": "team-sk-real"},
                }
            ]
        }
    )

    key = UserAPIKeyAuth(api_key="t", metadata={}, team_metadata=encrypted_team)
    result = KeyAndTeamLoggingSettings.get_team_dynamic_logging_settings(key)
    assert result[0]["callback_vars"]["langfuse_secret_key"] == "team-sk-real"


def test_get_dynamic_logging_metadata_with_arize_team_logging():
    """
    Test _get_dynamic_logging_metadata function with arize team logging and dynamic parameters
    """
    # Setup user with arize team logging including callback_vars
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={},
        team_metadata={
            "logging": [
                {
                    "callback_name": "arize",
                    "callback_type": "success",
                    "callback_vars": {
                        "arize_api_key": "test_arize_api_key",
                        "arize_space_id": "test_arize_space_id",
                    },
                }
            ]
        },
    )

    # Mock proxy_config (not used in this test path since we have team dynamic logging)
    mock_proxy_config = MagicMock()

    # Call the function
    result = get_dynamic_logging_metadata(user_api_key_dict=user_api_key_dict, proxy_config=mock_proxy_config)

    # Verify the result
    assert result is not None
    assert isinstance(result, TeamCallbackMetadata)
    assert result.success_callback == ["arize"]
    assert result.callback_vars is not None
    assert result.callback_vars["arize_api_key"] == "test_arize_api_key"
    assert result.callback_vars["arize_space_id"] == "test_arize_space_id"


@pytest.mark.parametrize(
    "logging_value",
    [
        pytest.param({"callback_name": "langsmith"}, id="object"),
        pytest.param("langsmith", id="string"),
        pytest.param(["langsmith"], id="list-with-string"),
        pytest.param([None], id="list-with-null"),
    ],
)
def test_non_object_team_logging_metadata_is_skipped(logging_value: object) -> None:
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="test-key", metadata={}, team_metadata={"logging": logging_value})

    assert get_dynamic_logging_metadata(user_api_key_dict=user_api_key_dict, proxy_config=MagicMock()) is None


@pytest.mark.parametrize("source", ["metadata", "team_metadata"])
@pytest.mark.parametrize("serialized", [True, False])
def test_stored_json_string_logging_activates_the_same_callback(source: str, serialized: bool) -> None:
    entries: Final = [
        {
            "callback_name": "langfuse",
            "callback_type": "success",
            "callback_vars": {"langfuse_secret_key": "legacy-secret"},
        }
    ]
    metadata: Final = {"logging": json.dumps(entries) if serialized else entries}
    auth: Final = UserAPIKeyAuth.model_validate({"api_key": "test-key", source: metadata})
    result: Final = get_dynamic_logging_metadata(auth, MagicMock())
    assert result is not None
    assert result.success_callback == ["langfuse"]
    assert result.callback_vars == {"langfuse_secret_key": "legacy-secret"}


@pytest.mark.parametrize("source", ["metadata", "team_metadata"])
@pytest.mark.parametrize("reference", ["legacy-credential", None])
def test_legacy_string_credential_references_are_dropped_without_dropping_inline_siblings(
    source: str, reference: object, caplog: pytest.LogCaptureFixture
) -> None:
    inline: Final = {
        "callback_name": "langfuse",
        "callback_type": "success",
        "callback_vars": {"langfuse_secret_key": "legacy-secret"},
    }
    referenced: Final = {
        "callback_name": "langsmith",
        "callback_type": "failure",
        "litellm_credential_name": reference,
        "callback_vars": {"langsmith_api_key": "unapproved-secret"},
    }
    auth: Final = UserAPIKeyAuth.model_validate(
        {"api_key": "test-key", source: {"logging": json.dumps([referenced, inline])}}
    )
    with caplog.at_level(logging.WARNING):
        result: Final = get_dynamic_logging_metadata(auth, MagicMock())
    assert result is not None
    assert result.success_callback == ["langfuse"]
    assert result.failure_callback == []
    assert result.callback_vars == {"langfuse_secret_key": "legacy-secret"}
    assert "Ignoring credential references in legacy string metadata.logging" in caplog.text
    assert "unapproved-secret" not in caplog.text


@pytest.mark.parametrize("source", ["metadata", "team_metadata"])
@pytest.mark.parametrize("malformed", [None, {"callback_name": "langfuse", "callback_vars": None}])
def test_malformed_stored_logging_items_do_not_drop_valid_siblings(source: str, malformed: object) -> None:
    entry: Final = {
        "callback_name": "langfuse",
        "callback_type": "success",
        "callback_vars": {"langfuse_secret_key": "legacy-secret"},
    }
    auth: Final = UserAPIKeyAuth.model_validate({"api_key": "test-key", source: {"logging": [malformed, entry, "bad"]}})
    result: Final = get_dynamic_logging_metadata(auth, MagicMock())
    assert result is not None
    assert result.success_callback == ["langfuse"]
    assert result.callback_vars == {"langfuse_secret_key": "legacy-secret"}


@pytest.mark.parametrize("source", ["metadata", "team_metadata"])
def test_invalid_stored_logging_entry_is_skipped_without_logging_its_secrets(
    source: str, caplog: pytest.LogCaptureFixture
) -> None:
    entry: Final = {
        "callback_name": "langfuse",
        "callback_type": "success",
        "callback_vars": {"bogus_var": "x", "langfuse_secret_key": "stored-marker-value"},
    }
    auth: Final = UserAPIKeyAuth.model_validate({"api_key": "test-key", source: {"logging": [entry]}})

    with caplog.at_level(logging.WARNING):
        result: Final = get_dynamic_logging_metadata(auth, MagicMock())

    assert result is None
    assert "invalid fields: callback_vars.bogus_var" in caplog.text
    assert "stored-marker-value" not in caplog.text


@pytest.mark.parametrize("source", ["metadata", "team_metadata"])
@pytest.mark.asyncio
async def test_stored_logging_entry_with_an_invalid_langfuse_environment_is_skipped_without_logging_it(
    source: str, caplog: pytest.LogCaptureFixture
) -> None:
    entry: Final = {
        "callback_name": "langfuse",
        "callback_type": "success",
        "callback_vars": {"langfuse_environment": "STORED-MARKER-VALUE"},
    }

    with caplog.at_level(logging.WARNING):
        updated: Final = await add_litellm_data_to_request(
            data={"model": "gpt-5.5", "messages": [{"role": "user", "content": "hello"}]},
            request=_make_chat_request_mock(),
            user_api_key_dict=UserAPIKeyAuth.model_validate({"api_key": "hashed-key", source: {"logging": [entry]}}),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert updated["model"] == "gpt-5.5"
    assert "success_callback" not in updated
    assert "Ignoring invalid" in caplog.text
    assert "STORED-MARKER-VALUE" not in caplog.text


@pytest.mark.parametrize(
    "callback_settings, success_callback, warned",
    [
        pytest.param("langfuse", ["langsmith"], True, id="string"),
        pytest.param(["langfuse"], ["langsmith"], True, id="list"),
        pytest.param(7, ["langsmith"], True, id="number"),
        pytest.param(None, [], False, id="null-stays-an-empty-team-setting"),
        pytest.param({}, [], False, id="empty-object-stays-an-empty-team-setting"),
        pytest.param("", [], False, id="empty-string-stays-an-empty-team-setting"),
        pytest.param([], [], False, id="empty-list-stays-an-empty-team-setting"),
    ],
)
def test_non_object_team_callback_settings_fall_back_to_the_config_team_callbacks(
    callback_settings: object, success_callback: list[str], warned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    proxy_config.config = {
        "litellm_settings": {"default_team_settings": [{"team_id": "team-legacy", "success_callback": ["langsmith"]}]}
    }
    auth: Final = UserAPIKeyAuth(
        api_key="test-key", team_id="team-legacy", team_metadata={"callback_settings": callback_settings}
    )

    with caplog.at_level(logging.WARNING):
        result: Final = get_dynamic_logging_metadata(user_api_key_dict=auth, proxy_config=proxy_config)

    assert result is not None
    assert result.success_callback == success_callback
    assert ("Ignoring invalid callback_settings of team team-legacy, expected an object" in caplog.text) is warned


@pytest.mark.parametrize(
    "stored_vars, callback_vars",
    [
        pytest.param({"bogus_var": "x"}, {"langsmith_project": "config-project"}, id="unknown-var"),
        pytest.param(
            {"langsmith_api_key": "os.environ/LANGSMITH_API_KEY", "turn_off_message_logging": "true"},
            {"langsmith_project": "config-project", "turn_off_message_logging": "true"},
            id="env-reference-var-keeps-the-stored-redaction-flag",
        ),
    ],
)
def test_invalid_team_callback_vars_fall_back_to_the_config_team_callbacks(
    stored_vars: dict[str, str], callback_vars: dict[str, str]
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    proxy_config.config = {
        "litellm_settings": {
            "default_team_settings": [
                {"team_id": "team-legacy", "success_callback": ["langsmith"], "langsmith_project": "config-project"}
            ]
        }
    }
    auth: Final = UserAPIKeyAuth(
        api_key="test-key",
        team_id="team-legacy",
        team_metadata={"callback_settings": {"success_callback": ["langfuse"], "callback_vars": stored_vars}},
    )

    result: Final = get_dynamic_logging_metadata(user_api_key_dict=auth, proxy_config=proxy_config)

    assert result is not None
    assert (result.success_callback, result.callback_vars) == (["langsmith"], callback_vars)


_INVALID_CONFIG_TEAM_VARS_WARNING: Final = (
    "Ignoring the callbacks and callback_vars of config.yaml team team-config except turn_off_message_logging, "
    "invalid fields: "
)


@pytest.mark.parametrize(
    "team_settings, success_callback, callback_vars, warnings",
    [
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "langfuse_hosst": "x",
                "langfuse_secret_key": "config-marker-value",
                "turn_off_message_logging": "true",
            },
            [],
            {"turn_off_message_logging": "true"},
            (f"{_INVALID_CONFIG_TEAM_VARS_WARNING}callback_vars.langfuse_hosst",),
            id="unknown-var-keeps-only-the-redaction-flag",
        ),
        pytest.param(
            {"success_callback": "langfuse", "langfuse_secret_key": "config-marker-value"},
            ["langfuse"],
            {"langfuse_secret_key": "config-marker-value"},
            (),
            id="lone-callback-name",
        ),
        pytest.param(
            {"success_callback": ["langfuse", 7], "langfuse_secret_key": "config-marker-value"},
            ["langfuse"],
            {"langfuse_secret_key": "config-marker-value"},
            ("Ignoring invalid callback names of config.yaml team team-config, fields: success_callback",),
            id="non-string-callback-name",
        ),
        pytest.param(
            {"success_callback": ["langfuse"], "langfuse_hosst": "x", "turn_off_message_logging": "false"},
            [],
            {},
            (f"{_INVALID_CONFIG_TEAM_VARS_WARNING}callback_vars.langfuse_hosst",),
            id="unknown-var-drops-a-redaction-flag-that-is-off",
        ),
        pytest.param(
            {"success_callback": ["langfuse"], "callback_vars": None},
            ["langfuse"],
            {},
            (),
            id="null-callback-vars",
        ),
        pytest.param(
            {"success_callback": ["langfuse"], "callback_vars": "config-marker-value"},
            [],
            {},
            (f"{_INVALID_CONFIG_TEAM_VARS_WARNING}callback_vars",),
            id="callback-vars-not-an-object",
        ),
    ],
)
def test_config_team_callback_settings_skip_what_the_proxy_cannot_use(
    team_settings: dict[str, object],
    success_callback: list[str],
    callback_vars: dict[str, str],
    warnings: tuple[str, ...],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    proxy_config.config = {"litellm_settings": {"default_team_settings": [{"team_id": "team-config", **team_settings}]}}

    with caplog.at_level(logging.WARNING):
        result: Final = get_dynamic_logging_metadata(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key", team_id="team-config"), proxy_config=proxy_config
        )

    assert result is not None
    assert (result.success_callback, result.callback_vars) == (success_callback, callback_vars)
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == list(warnings)


@pytest.mark.asyncio
async def test_team_callback_settings_with_a_lone_callback_name_keep_that_callback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    callback_settings: Final = {
        "success_callback": "langfuse",
        "callback_vars": {"langfuse_public_key": "stored-public-value", "langfuse_secret_key": "stored-marker-value"},
    }

    with caplog.at_level(logging.WARNING):
        updated: Final = await add_litellm_data_to_request(
            data={"model": "gpt-5.5", "messages": [{"role": "user", "content": "hello"}]},
            request=_make_chat_request_mock(),
            user_api_key_dict=UserAPIKeyAuth(
                api_key="hashed-key", team_metadata={"callback_settings": callback_settings}
            ),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert updated["success_callback"] == ["langfuse"]
    assert updated["langfuse_secret_key"] == "stored-marker-value"
    assert [record for record in caplog.records if record.levelno == logging.WARNING] == []


_INVALID_TEAM_VARS_WARNING: Final = (
    "Ignoring the callbacks and callback_vars of team team-legacy except turn_off_message_logging, invalid fields: "
)
_INVALID_TEAM_NAMES_WARNING: Final = "Ignoring invalid callback names of team team-legacy, fields: "
_GUESSED_TEAM_REDACTION_WARNING: Final = (
    "Treating callback_vars.turn_off_message_logging of team team-legacy as on, expected a boolean"
)


@pytest.mark.parametrize(
    "callback_settings, success_callback, callback_vars, warnings",
    [
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "callback_vars": {"bogus_var": "x", "langfuse_secret_key": "stored-marker-value"},
            },
            [],
            {},
            (f"{_INVALID_TEAM_VARS_WARNING}callback_vars.bogus_var",),
            id="unknown-callback-var-drops-the-team-langfuse-key",
        ),
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "callback_vars": {
                    "langfuse_hosst": "x",
                    "langfuse_secret_key": "stored-marker-value",
                    "turn_off_message_logging": "true",
                },
            },
            [],
            {"turn_off_message_logging": "true"},
            (f"{_INVALID_TEAM_VARS_WARNING}callback_vars.langfuse_hosst",),
            id="unknown-callback-var-keeps-only-the-redaction-flag",
        ),
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "callback_vars": {"langfuse_secret_key": "os.environ/LANGFUSE_SECRET_KEY"},
            },
            [],
            {},
            (f"{_INVALID_TEAM_VARS_WARNING}callback_vars.langfuse_secret_key",),
            id="env-reference-var-drops-the-team-langfuse-keys",
        ),
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "callback_vars": {
                    "turn_off_message_logging": "os.environ/REDACT",
                    "langfuse_secret_key": "stored-marker-value",
                },
            },
            ["langfuse"],
            {"turn_off_message_logging": "True", "langfuse_secret_key": "stored-marker-value"},
            (_GUESSED_TEAM_REDACTION_WARNING,),
            id="env-reference-redaction-flag-turns-redaction-on-and-keeps-the-team-langfuse-keys",
        ),
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "callback_vars": {
                    "gcs_bucket_name": "os.environ/GCS_BUCKET",
                    "dd_site": "os.environ/DD_SITE",
                    "langfuse_secret_key": "stored-marker-value",
                },
            },
            ["langfuse"],
            {
                "gcs_bucket_name": "os.environ/GCS_BUCKET",
                "dd_site": "os.environ/DD_SITE",
                "langfuse_secret_key": "stored-marker-value",
            },
            (),
            id="env-reference-in-gcs-or-datadog-var-keeps-the-team-settings-as-written",
        ),
        pytest.param(
            {
                "success_callback": ["langfuse"],
                "callback_vars": {
                    "posthog_api_url": "os.environ/POSTHOG_URL",
                    "weave_project_id": "os.environ/WEAVE_PROJECT",
                    "wandb_api_key": "os.environ/WANDB_KEY",
                    "langfuse_span_scope": "os.environ/SPAN_SCOPE",
                    "arize_otlp_protocol": "os.environ/ARIZE_PROTOCOL",
                    "litellm_disabled_callbacks": "os.environ/DISABLED",
                    "langfuse_secret_key": "stored-marker-value",
                },
            },
            ["langfuse"],
            {
                "posthog_api_url": "os.environ/POSTHOG_URL",
                "weave_project_id": "os.environ/WEAVE_PROJECT",
                "wandb_api_key": "os.environ/WANDB_KEY",
                "langfuse_span_scope": "os.environ/SPAN_SCOPE",
                "arize_otlp_protocol": "os.environ/ARIZE_PROTOCOL",
                "litellm_disabled_callbacks": "os.environ/DISABLED",
                "langfuse_secret_key": "stored-marker-value",
            },
            (),
            id="env-reference-in-a-var-the-request-path-never-reads-keeps-the-team-settings-as-written",
        ),
        pytest.param(
            {"success_callback": ["langfuse"], "callback_vars": ["stored-marker-value"]},
            [],
            {},
            (f"{_INVALID_TEAM_VARS_WARNING}callback_vars",),
            id="callback-vars-not-an-object",
        ),
        pytest.param(
            {"success_callback": ["langfuse"], "callback_vars": {"langfuse_host": {"nested": "stored-marker-value"}}},
            [],
            {},
            (f"{_INVALID_TEAM_VARS_WARNING}callback_vars.langfuse_host",),
            id="callback-var-not-a-scalar",
        ),
        pytest.param(
            {"success_callback": 7, "callback_vars": {"langfuse_secret_key": "stored-marker-value"}},
            [],
            {"langfuse_secret_key": "stored-marker-value"},
            (f"{_INVALID_TEAM_NAMES_WARNING}success_callback",),
            id="callback-list-is-a-number",
        ),
        pytest.param(
            {"success_callback": ["langfuse", 7], "callback_vars": {"langfuse_secret_key": "stored-marker-value"}},
            ["langfuse"],
            {"langfuse_secret_key": "stored-marker-value"},
            (f"{_INVALID_TEAM_NAMES_WARNING}success_callback",),
            id="callback-list-with-a-non-string",
        ),
        pytest.param(
            {"success_callback": ["langfuse"], "callback_vars": {"turn_off_message_logging": ["true"]}},
            ["langfuse"],
            {"turn_off_message_logging": "True"},
            (_GUESSED_TEAM_REDACTION_WARNING,),
            id="redaction-flag-not-a-scalar-turns-redaction-on",
        ),
    ],
)
def test_team_callback_settings_drop_invalid_callback_names_and_keep_only_the_redaction_flag_beside_invalid_vars(
    callback_settings: dict[str, object],
    success_callback: list[str],
    callback_vars: dict[str, str],
    warnings: tuple[str, ...],
    caplog: pytest.LogCaptureFixture,
) -> None:
    auth: Final = UserAPIKeyAuth(
        api_key="test-key", team_id="team-legacy", team_metadata={"callback_settings": callback_settings}
    )

    with caplog.at_level(logging.WARNING):
        result: Final = get_dynamic_logging_metadata(user_api_key_dict=auth, proxy_config=MagicMock())

    assert result is not None
    assert (result.success_callback, result.callback_vars) == (success_callback, callback_vars)
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == list(warnings)


@pytest.mark.parametrize(
    "callback_vars",
    [
        pytest.param({"turn_off_message_logging": True}, id="json-bool"),
        pytest.param({"turn_off_message_logging": 1}, id="json-one"),
        pytest.param({"turn_off_message_logging": 0.5}, id="json-nonzero-float"),
        pytest.param({"turn_off_message_logging": "true", "bogus_var": "x"}, id="beside-an-unknown-var"),
        pytest.param({"turn_off_message_logging": ["true"]}, id="list-flag"),
        pytest.param({"turn_off_message_logging": {"on": True}}, id="object-flag"),
        pytest.param({"turn_off_message_logging": "os.environ/REDACT"}, id="env-reference-flag"),
        pytest.param(
            {"turn_off_message_logging": "true", "gcs_bucket_name": "os.environ/GCS_BUCKET"},
            id="beside-an-env-reference-gcs-var",
        ),
    ],
)
@pytest.mark.asyncio
async def test_team_callback_settings_turn_off_message_logging_redacts_despite_malformed_parts(
    callback_vars: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging

    monkeypatch.setattr(litellm, "turn_off_message_logging", False)

    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.5", "messages": [{"role": "user", "content": "hello"}]},
        request=_make_chat_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key",
            team_metadata={"callback_settings": {"success_callback": ["langfuse"], "callback_vars": callback_vars}},
        ),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    dynamic_params: Final = initialize_standard_callback_dynamic_params(updated)
    assert should_redact_message_logging({"standard_callback_dynamic_params": dynamic_params}) is True


def _langfuse_logging_entry(callback_vars: dict[str, object]) -> dict[str, object]:
    return {"callback_name": "langfuse", "callback_type": "success", "callback_vars": callback_vars}


@pytest.mark.parametrize("owner", ("key", "team"))
@pytest.mark.parametrize(
    "entries, global_redaction, keeps_langfuse",
    [
        pytest.param(
            (_langfuse_logging_entry({"turn_off_message_logging": "true", "not_a_real_callback_var": "x"}),),
            False,
            False,
            id="invalid-entry-turns-redaction-on",
        ),
        pytest.param(
            (_langfuse_logging_entry({"turn_off_message_logging": ["true"], "not_a_real_callback_var": "x"}),),
            False,
            False,
            id="invalid-entry-list-flag-before-the-bad-var",
        ),
        pytest.param(
            (_langfuse_logging_entry({"turn_off_message_logging": "false", "not_a_real_callback_var": "x"}),),
            True,
            False,
            id="invalid-entry-cannot-turn-global-redaction-off",
        ),
        pytest.param(
            (
                _langfuse_logging_entry({"turn_off_message_logging": "true"}),
                _langfuse_logging_entry({"turn_off_message_logging": "false", "not_a_real_callback_var": "x"}),
            ),
            False,
            True,
            id="invalid-entry-cannot-turn-a-valid-entry-redaction-off",
        ),
    ],
)
@pytest.mark.asyncio
async def test_invalid_logging_entry_still_redacts_when_it_turns_off_message_logging(
    owner: str,
    entries: tuple[dict[str, object], ...],
    global_redaction: bool,
    keeps_langfuse: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging

    monkeypatch.setattr(litellm, "turn_off_message_logging", global_redaction)
    logging_metadata: Final = {"logging": copy.deepcopy(list(entries))}

    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.5", "messages": [{"role": "user", "content": "hello"}]},
        request=_make_chat_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key",
            **({"metadata": logging_metadata} if owner == "key" else {"team_metadata": logging_metadata}),
        ),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    dynamic_params: Final = initialize_standard_callback_dynamic_params(updated)
    assert should_redact_message_logging({"standard_callback_dynamic_params": dynamic_params}) is True
    assert ("langfuse" in (updated.get("success_callback") or [])) is keeps_langfuse


def test_refused_request_logs_with_redaction_when_team_logging_settings_fail_to_load(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.litellm_core_utils.redact_messages import should_redact_message_logging
    from litellm.proxy.litellm_pre_call_utils import refused_request_logging_fields
    from litellm.proxy.proxy_server import ProxyConfig

    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    proxy_config: Final = ProxyConfig()
    proxy_config.config = {
        "litellm_settings": {
            "default_team_settings": [{"success_callback": ["langfuse"], "langfuse_secret_key": "config-marker-value"}]
        }
    }

    with caplog.at_level(logging.WARNING):
        fields: Final = refused_request_logging_fields(
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key", team_id="team-config"), proxy_config=proxy_config
        )

    dynamic_params: Final = initialize_standard_callback_dynamic_params(dict(fields))
    assert should_redact_message_logging({"standard_callback_dynamic_params": dynamic_params}) is True
    assert "langfuse" not in (fields.get("success_callback") or [])
    assert "config-marker-value" not in caplog.text


@pytest.mark.parametrize(
    "team_setting",
    [
        pytest.param({"team_id": "team-config", "success_callback": ["langfuse"]}, id="team-settings-load"),
        pytest.param({"success_callback": ["langfuse"]}, id="team-settings-fail-to-load"),
    ],
)
def test_refused_request_keeps_the_key_disabled_callbacks(team_setting: dict[str, object]) -> None:
    from litellm.proxy.litellm_pre_call_utils import refused_request_logging_fields
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    proxy_config.config = {"litellm_settings": {"default_team_settings": [team_setting]}}

    fields: Final = refused_request_logging_fields(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="test-key", team_id="team-config", metadata={"litellm_disabled_callbacks": ["langfuse"]}
        ),
        proxy_config=proxy_config,
    )

    assert fields.get("litellm_disabled_callbacks") == ["langfuse"]


@pytest.mark.parametrize(
    "callback_settings, success_callback, failure_callback",
    [
        pytest.param(
            {"success_callback": ["langfuse"], "callback_vars": None}, ["langfuse"], [], id="null-callback-vars"
        ),
        pytest.param({"success_callback": ["langfuse"]}, ["langfuse"], [], id="missing-callback-vars"),
        pytest.param(
            {"success_callback": None, "failure_callback": ["langfuse"], "callbacks": None},
            [],
            ["langfuse"],
            id="null-callback-lists",
        ),
        pytest.param({}, [], [], id="empty-object"),
    ],
)
def test_team_callback_settings_with_null_or_missing_fields_keep_their_callbacks(
    callback_settings: dict[str, object], success_callback: list[str], failure_callback: list[str]
) -> None:
    auth: Final = UserAPIKeyAuth(api_key="test-key", team_metadata={"callback_settings": callback_settings})

    result: Final = get_dynamic_logging_metadata(user_api_key_dict=auth, proxy_config=MagicMock())

    assert result is not None
    assert (result.success_callback, result.failure_callback) == (success_callback, failure_callback)


@pytest.mark.parametrize("field", ["langfuse_public_key", "langfuse_secret_key", "newrelic_api_key"])
def test_add_team_callback_rejects_null_callback_var_at_its_field(field: str) -> None:
    with pytest.raises(PydanticValidationError) as exc_info:
        AddTeamCallback.model_validate({"callback_name": "langfuse_otel", "callback_vars": {field: None}})

    assert [error["loc"] for error in exc_info.value.errors()] == [("callback_vars", field)]


@pytest.mark.parametrize("source", ["metadata", "team_metadata"])
def test_stored_logging_entry_with_null_callback_var_keeps_its_callback(source: str) -> None:
    callbacks: Final = [
        {
            "callback_name": "langsmith",
            "callback_type": "success",
            "callback_vars": {"langsmith_base_url": "https://langsmith.example.com", "langsmith_project": None},
        },
    ]
    auth: Final = UserAPIKeyAuth.model_validate({"api_key": "test-key", source: {"logging": callbacks}})

    result: Final = get_dynamic_logging_metadata(user_api_key_dict=auth, proxy_config=MagicMock())

    assert result is not None
    assert result.success_callback == ["langsmith"]
    assert result.callback_vars is not None
    assert result.callback_vars["langsmith_base_url"] == "https://langsmith.example.com"


def test_add_team_callback_rejects_env_reference():
    with pytest.raises(PydanticValidationError) as exc_info:
        AddTeamCallback(
            callback_name="langfuse",
            callback_type="success",
            callback_vars={"langfuse_secret_key": "os.environ/LANGFUSE_SECRET_KEY_TEMP"},
        )

    assert "os.environ/" in str(exc_info.value)


def test_get_dynamic_logging_metadata_ignores_env_reference_from_key_metadata(
    monkeypatch,
):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY_TEMP", "server-side-secret")
    monkeypatch.setattr(
        litellm.utils,
        "get_secret",
        lambda *args, **kwargs: pytest.fail("get_secret should not be called"),
    )
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": {
                        "langfuse_secret_key": "os.environ/LANGFUSE_SECRET_KEY_TEMP",
                    },
                }
            ]
        },
        team_metadata={},
    )

    result = get_dynamic_logging_metadata(user_api_key_dict=user_api_key_dict, proxy_config=MagicMock())

    assert result is None


def test_get_num_retries_from_request():
    """
    Test LiteLLMProxyRequestSetup._get_num_retries_from_request method
    """
    # Test case 1: Header is present with valid integer string
    headers_with_retries = {"x-litellm-num-retries": "3"}
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers_with_retries)
    assert result == 3

    # Test case 2: Header is not present
    headers_without_retries = {"Content-Type": "application/json"}
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers_without_retries)
    assert result is None

    # Test case 3: Empty headers dictionary
    empty_headers = {}
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(empty_headers)
    assert result is None

    # Test case 4: Header present with zero value
    headers_with_zero = {"x-litellm-num-retries": "0"}
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers_with_zero)
    assert result == 0

    # Test case 5: Header present with large number
    headers_with_large_number = {"x-litellm-num-retries": "100"}
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers_with_large_number)
    assert result == 100

    # Test case 6: Multiple headers with num retries header
    headers_multiple = {
        "Content-Type": "application/json",
        "x-litellm-num-retries": "5",
        "Authorization": "Bearer token",
    }
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers_multiple)
    assert result == 5

    # Test case 7: Header present with negative number
    headers_with_negative = {"x-litellm-num-retries": "-1"}
    result = LiteLLMProxyRequestSetup._get_num_retries_from_request(headers_with_negative)
    assert result == -1


@pytest.mark.parametrize("header_value", ["abc", "3.5", "", "1e3"])
def test_non_integer_num_retries_header_is_a_400_naming_the_header(header_value: str):
    with pytest.raises(HTTPException) as rejected:
        LiteLLMProxyRequestSetup._get_num_retries_from_request({"x-litellm-num-retries": header_value})

    assert rejected.value.status_code == 400
    assert rejected.value.detail == f"Invalid x-litellm-num-retries header: {header_value!r}. Expected an integer."


def test_get_keepalive_seconds_from_request():
    """
    Test LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request method
    """
    # Header present with valid float string
    headers_with_keepalive = {"x-litellm-keepalive-seconds": "15"}
    result = LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request(headers_with_keepalive)
    assert result == 15.0

    # Header not present
    result = LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request({"Content-Type": "application/json"})
    assert result is None

    # Empty headers dictionary
    result = LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request({})
    assert result is None

    # Header present with a fractional value
    result = LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request({"x-litellm-keepalive-seconds": "1.5"})
    assert result == 1.5

    # Header present with invalid value raises ValueError, matching the other
    # x-litellm-* numeric header helpers (_get_timeout_from_request, etc.)
    with pytest.raises(ValueError, match="could not convert string to float: 'not-a-number"):
        LiteLLMProxyRequestSetup._get_keepalive_seconds_from_request({"x-litellm-keepalive-seconds": "not-a-number"})


def test_add_litellm_data_for_backend_llm_call_merges_keepalive_seconds_header():
    """
    The x-litellm-keepalive-seconds header must be merged into the data dict
    that add_litellm_data_to_request later data.update()s onto the request body,
    the same way x-litellm-timeout/x-litellm-num-retries already are.
    """
    result = LiteLLMProxyRequestSetup.add_litellm_data_for_backend_llm_call(
        headers={"x-litellm-keepalive-seconds": "20"},
        request_data={},
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
    )
    assert result.get("keepalive_seconds") == 20.0


def test_add_user_api_key_auth_to_request_metadata():
    """
    Test that add_user_api_key_auth_to_request_metadata properly adds user API key authentication data to request metadata
    """
    # Setup test data
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "Hello"}],
        "litellm_metadata": {},  # This will be the metadata variable name
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-test-key-123",
        user_id="test-user-123",
        org_id="test-org-456",
        team_id="test-team-789",
        key_alias="test-key-alias",
        user_email="test@example.com",
        team_alias="test-team-alias",
        end_user_id="test-end-user-123",
        request_route="/chat/completions",
        end_user_max_budget=500.0,
    )

    metadata_variable_name = "litellm_metadata"

    # Call the function
    result = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=data,
        user_api_key_dict=user_api_key_dict,
        _metadata_variable_name=metadata_variable_name,
    )

    # Verify the metadata was properly added
    metadata = result[metadata_variable_name]

    # Check that user API key information was added
    assert metadata["user_api_key_hash"] == "hashed-test-key-123"
    assert metadata["user_api_key_alias"] == "test-key-alias"
    assert metadata["user_api_key_team_id"] == "test-team-789"
    assert metadata["user_api_key_user_id"] == "test-user-123"
    assert metadata["user_api_key_org_id"] == "test-org-456"
    assert metadata["user_api_key_team_alias"] == "test-team-alias"
    assert metadata["user_api_key_end_user_id"] == "test-end-user-123"
    assert metadata["user_api_key_user_email"] == "test@example.com"
    assert metadata["user_api_key_request_route"] == "/chat/completions"

    # Check that the hashed API key was added
    assert metadata["user_api_key"] == "hashed-test-key-123"

    # Check that end user max budget was added
    assert metadata["user_api_end_user_max_budget"] == 500.0

    # Verify original data is preserved
    assert result["model"] == "gpt-3.5-turbo"
    assert result["messages"] == [{"role": "user", "content": "Hello"}]


def _auth_with_callback_credentials() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="hashed-test-key-123",
        key_alias="test-key-alias",
        team_id="test-team-789",
        team_alias="test-team-alias",
        metadata={
            "logging": [{"callback_name": "langfuse", "callback_vars": {"langfuse_secret_key": "sk-KEY-CANARY"}}],
            "rpm_limit_type": "guaranteed_throughput",
        },
        team_metadata={
            "callback_settings": {"langfuse": {"callback_vars": {"langfuse_secret_key": "sk-TEAM-CANARY"}}},
            "secret_manager_settings": {"vault_token": "vt-TEAM-CANARY"},
            "model_rpm_limit": {"gpt-4": 10},
        },
        project_metadata={
            "logging": [{"callback_vars": {"langfuse_secret_key": "sk-PROJECT-CANARY"}}],
            "project_tier": "gold",
        },
        organization_metadata={
            "secret_manager_settings": {"vault_token": "vt-ORG-CANARY"},
            "org_tier": "platinum",
        },
    )


def test_stamped_auth_object_carries_no_callback_credentials():
    """
    Regression (LIT-5487): the UserAPIKeyAuth stamped into request metadata reaches every
    raw-metadata logging integration, so it must not carry team/key callback credentials.
    """
    user_api_key_dict = _auth_with_callback_credentials()
    otel_span = object()
    user_api_key_dict.parent_otel_span = otel_span
    user_api_key_dict.budget_reservation = {"amount": 1.0}
    user_api_key_dict.via_virtual_key = True
    data = {"litellm_metadata": {}}

    result = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=data,
        user_api_key_dict=user_api_key_dict,
        _metadata_variable_name="litellm_metadata",
    )

    stamped = result["litellm_metadata"]["user_api_key_auth"]
    emitted = json.dumps(
        {
            "metadata": stamped.metadata,
            "team_metadata": stamped.team_metadata,
            "project_metadata": stamped.project_metadata,
            "organization_metadata": stamped.organization_metadata,
        },
        default=str,
    )
    assert "sk-KEY-CANARY" not in emitted
    assert "sk-TEAM-CANARY" not in emitted
    assert "vt-TEAM-CANARY" not in emitted
    assert "sk-PROJECT-CANARY" not in emitted
    assert "vt-ORG-CANARY" not in emitted

    # consumers keep the type and the non-credential slots they read
    assert isinstance(stamped, UserAPIKeyAuth)
    assert stamped.key_alias == "test-key-alias"
    assert stamped.team_id == "test-team-789"
    assert stamped.team_alias == "test-team-alias"
    assert stamped.api_key == "hashed-test-key-123"
    assert stamped.metadata["rpm_limit_type"] == "guaranteed_throughput"
    assert stamped.team_metadata["model_rpm_limit"] == {"gpt-4": 10}
    assert stamped.project_metadata["project_tier"] == "gold"
    assert stamped.organization_metadata["org_tier"] == "platinum"

    # server-only markers are excluded from model_dump, so rebuilding the object
    # instead of copying it would silently drop them
    assert stamped.via_virtual_key is True
    assert stamped.budget_reservation == {"amount": 1.0}
    assert stamped.parent_otel_span is otel_span


def test_stamping_does_not_mutate_the_cached_auth_object():
    """
    Regression (LIT-5487): UserAPIKeyAuth is cached and model_copy is shallow, so stripping
    in place would poison the shared dicts and silently kill team callbacks fleet-wide.
    """
    user_api_key_dict = _auth_with_callback_credentials()
    metadata_before = copy.deepcopy(user_api_key_dict.metadata)
    team_metadata_before = copy.deepcopy(user_api_key_dict.team_metadata)

    LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"litellm_metadata": {}},
        user_api_key_dict=user_api_key_dict,
        _metadata_variable_name="litellm_metadata",
    )

    assert user_api_key_dict.metadata == metadata_before
    assert user_api_key_dict.team_metadata == team_metadata_before


def test_management_endpoint_metadata_drops_callback_credentials():
    """
    Regression (LIT-5487): user_api_key_auth_metadata is part of StandardLoggingPayload, so a
    callback_settings-shaped team must not push credentials into it.
    """
    data = {"litellm_metadata": {}}

    result = LiteLLMProxyRequestSetup.add_management_endpoint_metadata_to_request_metadata(
        data=data,
        management_endpoint_metadata={
            "callback_settings": {"langfuse": {"callback_vars": {"langfuse_secret_key": "sk-TEAM-CANARY"}}},
            "secret_manager_settings": {"vault_token": "vt-TEAM-CANARY"},
            "logging": [{"callback_vars": {"langfuse_secret_key": "sk-LOGGING-CANARY"}}],
            "other_field": "value",
        },
        _metadata_variable_name="litellm_metadata",
    )

    auth_metadata = result["litellm_metadata"]["user_api_key_auth_metadata"]
    emitted = json.dumps(auth_metadata, default=str)
    assert "sk-TEAM-CANARY" not in emitted
    assert "vt-TEAM-CANARY" not in emitted
    assert "sk-LOGGING-CANARY" not in emitted
    assert auth_metadata["other_field"] == "value"


@pytest.mark.parametrize(
    "data, model_group_settings, expected_headers_added",
    [
        # Test case 1: Model is in forward_client_headers_to_llm_api list
        (
            {"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]},
            MagicMock(forward_client_headers_to_llm_api=["gpt-4"]),
            True,
        ),
        # Test case 2: Model is not in forward_client_headers_to_llm_api list
        (
            {"model": "claude-3", "messages": [{"role": "user", "content": "Hello"}]},
            MagicMock(forward_client_headers_to_llm_api=["gpt-4"]),
            False,
        ),
        # Test case 3: Model group settings is None
        (
            {"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]},
            None,
            False,
        ),
        # Test case 4: forward_client_headers_to_llm_api is None
        (
            {"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]},
            MagicMock(forward_client_headers_to_llm_api=None),
            False,
        ),
        # Test case 5: Data has no model
        (
            {"messages": [{"role": "user", "content": "Hello"}]},
            MagicMock(forward_client_headers_to_llm_api=["gpt-4"]),
            False,
        ),
        # Test case 6: Model is None
        (
            {"model": None, "messages": [{"role": "user", "content": "Hello"}]},
            MagicMock(forward_client_headers_to_llm_api=["gpt-4"]),
            False,
        ),
    ],
)
def test_add_headers_to_llm_call_by_model_group(data, model_group_settings, expected_headers_added):
    """
    Test LiteLLMProxyRequestSetup.add_headers_to_llm_call_by_model_group method

    This tests various scenarios:
    1. When model is in the forward_client_headers_to_llm_api list
    2. When model is not in the list
    3. When model_group_settings is None
    4. When forward_client_headers_to_llm_api is None
    5. When data has no model
    6. When model is None
    """
    import litellm

    # Setup test headers and user API key
    headers = {
        "Authorization": "Bearer token123",
        "User-Agent": "test-client/1.0",
        "X-Custom-Header": "custom-value",
    }

    user_api_key_dict = UserAPIKeyAuth(api_key="test-key", user_id="test-user", org_id="test-org")

    # Mock the model_group_settings
    original_model_group_settings = getattr(litellm, "model_group_settings", None)
    litellm.model_group_settings = model_group_settings

    try:
        # Mock the add_headers_to_llm_call method to return expected headers
        expected_returned_headers = {
            "X-LiteLLM-User": "test-user",
            "X-LiteLLM-Org": "test-org",
        }

        with patch.object(
            LiteLLMProxyRequestSetup,
            "add_headers_to_llm_call",
            return_value=expected_returned_headers if expected_headers_added else {},
        ) as mock_add_headers:
            # Make a copy of original data to verify it's not mutated unexpectedly
            original_data = copy.deepcopy(data)

            # Call the method under test
            result = LiteLLMProxyRequestSetup.add_headers_to_llm_call_by_model_group(
                data=data, headers=headers, user_api_key_dict=user_api_key_dict
            )

            # Verify the result
            assert result is not None
            assert isinstance(result, dict)

            if expected_headers_added:
                # Verify that add_headers_to_llm_call was called
                mock_add_headers.assert_called_once_with(headers, user_api_key_dict)
                # Verify that headers were added to the data
                assert "headers" in result
                assert result["headers"] == expected_returned_headers
            else:
                # Verify that add_headers_to_llm_call was not called
                mock_add_headers.assert_not_called()
                # Verify that no headers were added
                assert "headers" not in result or result.get("headers") is None

            # Verify that original data fields are preserved
            for key, value in original_data.items():
                if key != "headers":  # headers might be added
                    assert result[key] == value

    finally:
        # Restore original model_group_settings
        litellm.model_group_settings = original_model_group_settings


def test_add_headers_to_llm_call_by_model_group_empty_headers_returned():
    """
    Test that when add_headers_to_llm_call returns empty dict, no headers are added to data
    """
    import litellm

    # Setup test data
    data = {"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}
    headers = {"Authorization": "Bearer token123"}
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key")

    # Mock model_group_settings with model in the list
    mock_settings = MagicMock(forward_client_headers_to_llm_api=["gpt-4"])
    original_model_group_settings = getattr(litellm, "model_group_settings", None)
    litellm.model_group_settings = mock_settings

    try:
        with patch.object(
            LiteLLMProxyRequestSetup,
            "add_headers_to_llm_call",
            return_value={},  # Return empty dict
        ) as mock_add_headers:
            result = LiteLLMProxyRequestSetup.add_headers_to_llm_call_by_model_group(
                data=data, headers=headers, user_api_key_dict=user_api_key_dict
            )

            # Verify that add_headers_to_llm_call was called
            mock_add_headers.assert_called_once_with(headers, user_api_key_dict)

            # Verify that no headers were added since returned headers were empty
            assert "headers" not in result

            # Verify original data is preserved
            assert result["model"] == "gpt-4"
            assert result["messages"] == [{"role": "user", "content": "Hello"}]

    finally:
        # Restore original model_group_settings
        litellm.model_group_settings = original_model_group_settings


def test_add_headers_to_llm_call_by_model_group_existing_headers_in_data():
    """
    Test that existing headers in data are overwritten when new headers are added
    """
    import litellm

    # Setup test data with existing headers
    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "headers": {"Existing-Header": "existing-value"},
    }
    headers = {"Authorization": "Bearer token123"}
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key")

    # Mock model_group_settings with model in the list
    mock_settings = MagicMock(forward_client_headers_to_llm_api=["gpt-4"])
    original_model_group_settings = getattr(litellm, "model_group_settings", None)
    litellm.model_group_settings = mock_settings

    try:
        new_headers = {"X-LiteLLM-User": "test-user"}

        with patch.object(
            LiteLLMProxyRequestSetup,
            "add_headers_to_llm_call",
            return_value=new_headers,
        ) as mock_add_headers:
            result = LiteLLMProxyRequestSetup.add_headers_to_llm_call_by_model_group(
                data=data, headers=headers, user_api_key_dict=user_api_key_dict
            )

            # Verify that add_headers_to_llm_call was called
            mock_add_headers.assert_called_once_with(headers, user_api_key_dict)

            # Verify that headers were overwritten
            assert "headers" in result
            assert result["headers"] == new_headers
            assert result["headers"] != {"Existing-Header": "existing-value"}

            # Verify original data is preserved
            assert result["model"] == "gpt-4"
            assert result["messages"] == [{"role": "user", "content": "Hello"}]

    finally:
        # Restore original model_group_settings
        litellm.model_group_settings = original_model_group_settings


from fastapi.responses import Response

from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.utils import ProxyLogging
from litellm.types.utils import StandardLoggingPayload


class TestCustomLogger(CustomLogger):
    def __init__(self):
        self.standard_logging_object: StandardLoggingPayload | None = None
        super().__init__()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(f"SUCCESS CALLBACK CALLED! kwargs keys: {list(kwargs.keys())}")
        self.standard_logging_object = kwargs.get("standard_logging_object")
        print(f"Captured standard_logging_object: {self.standard_logging_object}")

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        print(f"FAILURE CALLBACK CALLED! kwargs keys: {list(kwargs.keys())}")


@pytest.mark.asyncio
async def test_add_litellm_metadata_from_request_headers():
    """
    Test that add_litellm_metadata_from_request_headers properly adds litellm metadata from request headers,
    makes an LLM request using base_process_llm_request, sleeps for 3 seconds, and checks standard_logging_payload has spend_logs_metadata from headers

    Relevant issue: https://github.com/BerriAI/litellm/issues/14008
    """
    # Set up test logger
    litellm.turn_on_debug()
    test_logger = TestCustomLogger()
    original_callbacks = litellm.callbacks
    litellm.callbacks = [test_logger]

    try:
        # Prepare test data (ensure no streaming, add mock_response and api_key to route to litellm.acompletion)
        headers = {
            "x-litellm-spend-logs-metadata": '{"user_id": "12345", "project_id": "proj_abc", "request_type": "chat_completion", "timestamp": "2025-09-02T10:30:00Z"}'
        }
        data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
            "mock_response": "Hi",
            "api_key": "fake-key",
        }

        # Create mock request with headers
        mock_request = MagicMock(spec=Request)
        mock_request.headers = headers
        mock_request.url.path = "/chat/completions"

        # Create mock response
        mock_fastapi_response = MagicMock(spec=Response)

        # Create mock user API key dict
        mock_user_api_key_dict = UserAPIKeyAuth(
            api_key="test-key",
            user_id="test-user",
            org_id="test-org",
            metadata={"allow_client_mock_response": True},
        )

        # Create mock proxy logging object
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)

        # Create async functions for the hooks
        async def mock_during_call_hook(*args, **kwargs):
            return None

        async def mock_pre_call_hook(*args, **kwargs):
            return data

        async def mock_post_call_success_hook(*args, **kwargs):
            # Return the response unchanged
            return kwargs.get("response", args[2] if len(args) > 2 else None)

        mock_proxy_logging_obj.during_call_hook = mock_during_call_hook
        mock_proxy_logging_obj.pre_call_hook = mock_pre_call_hook
        mock_proxy_logging_obj.post_call_success_hook = mock_post_call_success_hook

        # Create mock proxy config
        mock_proxy_config = MagicMock()

        # Create mock general settings
        general_settings = {}

        # Create mock select_data_generator with correct signature
        def mock_select_data_generator(response=None, user_api_key_dict=None, request_data=None):
            async def mock_generator():
                yield "data: " + json.dumps({"choices": [{"delta": {"content": "Hello"}}]}) + "\n\n"
                yield "data: [DONE]\n\n"

            return mock_generator()

        # Create the processor
        processor = ProxyBaseLLMRequestProcessing(data=data)

        # Call base_process_llm_request (it will use the mock_response="Hi" parameter)
        result = await processor.base_process_llm_request(
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
            route_type="acompletion",
            proxy_logging_obj=mock_proxy_logging_obj,
            general_settings=general_settings,
            proxy_config=mock_proxy_config,
            select_data_generator=mock_select_data_generator,
            llm_router=None,
            model="gpt-4",
            is_streaming_request=False,
        )

        # Sleep for 3 seconds to allow logging to complete
        await asyncio.sleep(3)

        # Check if standard_logging_object was set
        assert test_logger.standard_logging_object is not None, (
            "standard_logging_object should be populated after LLM request"
        )

        # Verify the logging object contains expected metadata
        standard_logging_obj = test_logger.standard_logging_object

        print(f"Standard logging object captured: {json.dumps(standard_logging_obj, indent=4, default=str)}")

        SPEND_LOGS_METADATA = standard_logging_obj["metadata"]["spend_logs_metadata"]
        assert SPEND_LOGS_METADATA == dict(json.loads(headers["x-litellm-spend-logs-metadata"])), (
            "spend_logs_metadata should be the same as the headers"
        )
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_anthropic_messages_standard_logging_object_matches_fixture():
    """
    Regression: /v1/messages calls routed to non-Anthropic providers should keep
    call_type=anthropic_messages in standard logging payloads.
    """
    litellm.turn_on_debug()
    test_logger = TestCustomLogger()
    original_callbacks = litellm.callbacks
    litellm.callbacks = [test_logger]

    try:
        data = {
            "model": "gemini/gemini-2.5-flash",
            "messages": [{"role": "user", "content": "Hi."}],
            "stream": False,
            "mock_response": "Hello! How can I help you today?",
            "api_key": "fake-key",
            "max_tokens": 4096,
        }

        mock_request = MagicMock(spec=Request)
        mock_request.headers = {"user-agent": "PostmanRuntime/7.53.0"}
        mock_request.url.path = "/v1/messages"
        mock_request.url = MagicMock()
        mock_request.url.__str__.return_value = "http://localhost/v1/messages"
        mock_request.method = "POST"
        mock_request.query_params = {}
        mock_request.client = MagicMock()
        mock_request.client.host = "127.0.0.1"

        mock_fastapi_response = MagicMock(spec=Response)
        mock_user_api_key_dict = UserAPIKeyAuth(
            api_key="test-key",
            user_id="default_user_id",
            metadata={"allow_client_mock_response": True},
        )

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)

        async def mock_during_call_hook(*args, **kwargs):
            return None

        async def mock_pre_call_hook(*args, **kwargs):
            return data

        async def mock_post_call_success_hook(*args, **kwargs):
            return kwargs.get("response", args[2] if len(args) > 2 else None)

        mock_proxy_logging_obj.during_call_hook = mock_during_call_hook
        mock_proxy_logging_obj.pre_call_hook = mock_pre_call_hook
        mock_proxy_logging_obj.post_call_success_hook = mock_post_call_success_hook

        processor = ProxyBaseLLMRequestProcessing(data=data)
        await processor.base_process_llm_request(
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
            route_type="anthropic_messages",
            proxy_logging_obj=mock_proxy_logging_obj,
            general_settings={},
            proxy_config=MagicMock(),
            select_data_generator=None,
            llm_router=None,
            model="gemini/gemini-2.5-flash",
            is_streaming_request=False,
        )

        await asyncio.sleep(3)

        assert test_logger.standard_logging_object is not None
        actual = test_logger.standard_logging_object

        expected = {
            "call_type": "anthropic_messages",
            "status": "success",
            "model": "gemini/gemini-2.5-flash",
        }

        # Compare only stable fields from the saved proxy log snapshot.
        actual_projection = {
            "call_type": actual.get("call_type"),
            "status": actual.get("status"),
            "model": actual.get("model"),
        }
        assert actual_projection == expected
        assert actual.get("call_type") == "anthropic_messages"
    finally:
        litellm.callbacks = original_callbacks


def test_add_litellm_metadata_from_request_headers_x_litellm_trace_id_sets_chain_id():
    """x-litellm-trace-id sets both metadata and top-level litellm_session_id/litellm_trace_id for call chaining."""
    headers = {"x-litellm-trace-id": "foo"}
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["trace_id"] == "foo"
    assert data["metadata"]["session_id"] == "foo"
    assert data["litellm_session_id"] == "foo"
    assert data["litellm_trace_id"] == "foo"


@pytest.mark.parametrize("correlation_in_logs", [True, False], ids=["correlation-on", "correlation-off"])
@pytest.mark.parametrize("session_in_metadata", [False, True], ids=["top-level", "metadata"])
def test_x_litellm_trace_id_keeps_the_body_session_beside_it_whatever_the_log_setting(
    monkeypatch: pytest.MonkeyPatch,
    correlation_in_logs: bool,
    session_in_metadata: bool,
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", correlation_in_logs)
    metadata: Final[dict[str, str]] = {"session_id": "convo-1"} if session_in_metadata else {}
    data: Final[dict[str, object]] = (
        {"metadata": metadata} if session_in_metadata else {"metadata": metadata, "litellm_session_id": "convo-1"}
    )
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={"x-litellm-trace-id": "req-trace-1"}, data=data, _metadata_variable_name="metadata"
    )
    assert metadata.get(CALLER_SESSION_ID_METADATA_KEY) == "convo-1"
    assert data["litellm_session_id"] == "req-trace-1"
    assert metadata["session_id"] == "req-trace-1"
    assert data["litellm_trace_id"] == "req-trace-1"


@pytest.mark.parametrize("session_header", ["x-litellm-session-id", "x-claude-code-session-id", "x-session-id"])
@pytest.mark.parametrize("with_trace_header", [False, True], ids=["session-header-only", "beside-trace-header"])
def test_session_headers_still_beat_the_body_session_with_correlation_logging(
    monkeypatch: pytest.MonkeyPatch, session_header: str, with_trace_header: bool
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    metadata: Final[dict[str, str]] = {}
    data: Final[dict[str, object]] = {"metadata": metadata, "litellm_session_id": "convo-1"}
    trace_header: Final = {"x-litellm-trace-id": "req-trace-1"} if with_trace_header else {}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={**trace_header, session_header: "hdr-session-1"}, data=data, _metadata_variable_name="metadata"
    )
    spend_log_session: Final = metadata.get(CALLER_SESSION_ID_METADATA_KEY) or data["litellm_session_id"]
    assert spend_log_session == "hdr-session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("forged_in", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(
    "headers",
    [{"x-litellm-session-id": "hdr-session-1"}, {}],
    ids=["session-header", "no-headers"],
)
async def test_client_metadata_cannot_set_the_spend_log_caller_session(
    monkeypatch: pytest.MonkeyPatch, forged_in: str, headers: dict[str, str]
):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    updated: Final = await add_litellm_data_to_request(
        data={
            "model": "gpt-5.4-mini",
            "messages": [{"role": "user", "content": "hi"}],
            forged_in: {CALLER_SESSION_ID_METADATA_KEY: "forged-session"},
        },
        request=_make_request_mock("/v1/chat/completions", headers),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    assert CALLER_SESSION_ID_METADATA_KEY not in updated["metadata"]


@pytest.mark.asyncio
async def test_spend_log_caller_session_stays_out_of_requester_metadata(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)
    updated: Final = await add_litellm_data_to_request(
        data={
            "model": "gpt-5.4-mini",
            "messages": [{"role": "user", "content": "hi"}],
            "litellm_session_id": "convo-1",
            "metadata": {"team_label": "kept"},
        },
        request=_make_request_mock("/v1/chat/completions", {"x-litellm-trace-id": "req-trace-1"}),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    assert updated["metadata"][CALLER_SESSION_ID_METADATA_KEY] == "convo-1"
    assert updated["metadata"]["requester_metadata"]["team_label"] == "kept"
    assert CALLER_SESSION_ID_METADATA_KEY not in updated["metadata"]["requester_metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "surface,headers,body,child_id,trace_id",
    [
        (
            "chat/completions",
            {"X-Session-Id": "child-01"},
            {"metadata": {"session_id": "body-001"}},
            "child-01",
            "parent-01",
        ),
        ("responses", {"x-vendor-session-id": "child-01"}, {}, "child-01", "parent-01"),
        ("messages", {"session-id": "child-01", "user-agent": "codex_cli_rs/1.0"}, {}, "child-01", "parent-01"),
        ("chat/completions", {"x-litellm-session-id": "short", "x-session-id": "child-01"}, {}, "short", "short"),
        ("responses", {"x-litellm-trace-id": "trace-01", "x-session-id": "child-01"}, {}, "child-01", "trace-01"),
        (
            "messages",
            {"x-litellm-trace-id": "trace-01", "x-litellm-session-id": "child-01"},
            {},
            "child-01",
            "trace-01",
        ),
        ("responses", {}, {"metadata": {"session_id": "body-001"}}, "body-001", "parent-01"),
        ("messages", {}, {"litellm_metadata": {"session_id": "body-001"}}, "body-001", "parent-01"),
        ("chat/completions", {}, {"litellm_metadata": {"session_id": "body-001"}}, "body-001", "parent-01"),
        ("messages", {"baggage": "session.id=child-01"}, {}, "child-01", "parent-01"),
        (
            "responses",
            {"baggage": "session.id=child-01"},
            {"metadata": {"session_id": "body-001"}},
            "body-001",
            "parent-01",
        ),
        (
            "chat/completions",
            {},
            {"litellm_session_id": "root-001", "metadata": {"session_id": "body-001"}},
            "root-001",
            "parent-01",
        ),
        (
            "responses",
            {},
            {"metadata": {"session_id": "body-001"}, "litellm_metadata": {"session_id": "active-1"}},
            "active-1",
            "parent-01",
        ),
        (
            "chat/completions",
            {},
            {"metadata": {"session_id": "active-1"}, "litellm_metadata": {"session_id": "body-001"}},
            "active-1",
            "parent-01",
        ),
        (
            "chat/completions",
            {},
            {"metadata": {"session_id": ""}, "litellm_metadata": {"session_id": "body-001"}},
            None,
            "parent-01",
        ),
        (
            "messages",
            {},
            {"metadata": {"session_id": "body-001"}, "litellm_metadata": {"session_id": ""}},
            None,
            "parent-01",
        ),
        (
            "messages",
            {},
            {
                "litellm_session_id": "root-001",
                "litellm_metadata": {"session_id": "active-1"},
                "metadata": {"session_id": "body-001", "user_id": "user_abc_account__session_anthro-1"},
            },
            "anthro-1",
            "parent-01",
        ),
        (
            "messages",
            {"x-session-id": "child-01"},
            {"metadata": {"user_id": {"session_id": "body-001"}}},
            "child-01",
            "parent-01",
        ),
        ("chat/completions", {}, {}, None, "parent-01"),
        ("responses", {"x-session-id": "bad"}, {}, None, "parent-01"),
        ("messages", {}, {"metadata": {"session_id": 123}}, None, "parent-01"),
        ("chat/completions", {"x-session-id": "parent-01"}, {}, None, "parent-01"),
    ],
)
async def test_child_tier_identity_preserves_trace_and_body_session_precedence(
    surface: str, headers: dict[str, str], body: dict[str, object], child_id: str | None, trace_id: str
) -> None:
    request: Final = _make_request_mock(f"/v1/{surface}", {"x-parent-session-id": "parent-01", **headers})
    updated: Final = await add_litellm_data_to_request(
        data={"model": "test-router", "messages": [], **copy.deepcopy(body)},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
    )
    metadata: Final = updated[get_metadata_variable_name(request)]
    assert metadata[COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY] == child_id
    assert metadata["session_id"] == metadata["trace_id"] == trace_id
    assert updated["litellm_session_id"] == updated["litellm_trace_id"] == trace_id
    expected_caller: Final = (
        headers.get("x-litellm-session-id", "parent-01") if "x-litellm-trace-id" in headers else None
    )
    assert metadata.get(CALLER_SESSION_ID_METADATA_KEY) == expected_caller
    assert COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY not in metadata.get("requester_metadata", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("surface,parent_id", [("chat/completions", None), ("responses", None), ("messages", "bad")])
async def test_non_child_requests_cannot_forge_a_child_tier_identity(surface: str, parent_id: str | None) -> None:
    headers: Final = {"x-session-id": "child-01", **({"x-parent-session-id": parent_id} if parent_id else {})}
    request: Final = _make_request_mock(f"/v1/{surface}", headers)
    updated: Final = await add_litellm_data_to_request(
        data={
            "model": "test-router",
            "messages": [],
            "metadata": {COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY: "forged-1"},
            "litellm_metadata": {COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY: "forged-2"},
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
    )
    for bucket in ("metadata", "litellm_metadata"):
        metadata: Final = updated.get(bucket, {})
        assert COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY not in metadata
        assert COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY not in metadata.get("requester_metadata", {})
    assert updated[get_metadata_variable_name(request)]["session_id"] == "child-01"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_id,session_id,child_id",
    [
        (
            "a7256c04dfd99c9b9",
            "11111111-2222-3333-4444-555555555555",
            "11111111-2222-3333-4444-555555555555:a7256c04dfd99c9b9",
        ),
        (None, "11111111-2222-3333-4444-555555555555", None),
        ("short", "11111111-2222-3333-4444-555555555555", None),
        ("agent id with spaces", "11111111-2222-3333-4444-555555555555", None),
        ("a7256c04dfd99c9b9", "bad", None),
    ],
)
async def test_claude_code_subagents_get_their_own_tier_identity_under_the_parent_session(
    agent_id: str | None, session_id: str, child_id: str | None
) -> None:
    headers: Final = {
        "x-claude-code-session-id": session_id,
        **({"x-claude-code-agent-id": agent_id} if agent_id is not None else {}),
    }
    request: Final = _make_request_mock("/v1/messages", headers)
    updated: Final = await add_litellm_data_to_request(
        data={"model": "test-router", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
    )
    metadata: Final = updated[get_metadata_variable_name(request)]
    assert metadata.get(COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY) == child_id
    assert COMPLEXITY_ROUTER_CHILD_SESSION_ID_METADATA_KEY not in metadata.get("requester_metadata", {})


def test_add_litellm_metadata_from_request_headers_x_litellm_session_id_sets_chain_id():
    """x-litellm-session-id sets both metadata and top-level litellm_session_id/litellm_trace_id for call chaining."""
    headers = {"x-litellm-session-id": "bar"}
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["trace_id"] == "bar"
    assert data["metadata"]["session_id"] == "bar"
    assert data["litellm_session_id"] == "bar"
    assert data["litellm_trace_id"] == "bar"


def test_add_litellm_metadata_from_request_headers_both_headers_trace_id_precedence():
    """When both x-litellm-trace-id and x-litellm-session-id are present, trace-id takes precedence for chain_id."""
    headers = {
        "x-litellm-trace-id": "trace-value",
        "x-litellm-session-id": "session-value",
    }
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["trace_id"] == "trace-value"
    assert data["metadata"]["session_id"] == "trace-value"
    assert data["litellm_session_id"] == "trace-value"
    assert data["litellm_trace_id"] == "trace-value"


def test_add_litellm_metadata_from_request_headers_generic_session_id_header():
    """A generic x-<vendor>-session-id header is used when no explicit litellm header is set."""
    headers = {"x-claude-code-session-id": "e96634a3-fa28-4083-b354-55542e2dca01"}
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["session_id"] == "e96634a3-fa28-4083-b354-55542e2dca01"
    assert data["litellm_session_id"] == "e96634a3-fa28-4083-b354-55542e2dca01"
    assert data["litellm_trace_id"] == "e96634a3-fa28-4083-b354-55542e2dca01"


def test_add_litellm_metadata_from_anthropic_user_id_sets_session_id():
    data = {"metadata": {"user_id": "user_abc123_account__session_e96634a3-fa28-4083-b354-55542e2dca01"}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["session_id"] == "e96634a3-fa28-4083-b354-55542e2dca01"
    assert data["litellm_session_id"] == "e96634a3-fa28-4083-b354-55542e2dca01"
    assert "litellm_trace_id" not in data


def test_add_litellm_metadata_from_anthropic_user_id_dict_sets_session_id():
    data = {
        "metadata": {
            "user_id": {
                "device_id": "device",
                "account_uuid": "account",
                "session_id": "sess_4f8c1d2a-1234",
            }
        }
    }
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["user_id"] == "sess_4f8c1d2a-1234"
    assert data["metadata"]["session_id"] == "sess_4f8c1d2a-1234"
    assert data["litellm_session_id"] == "sess_4f8c1d2a-1234"
    assert "litellm_trace_id" not in data


def test_add_litellm_metadata_from_headers_session_id_beats_anthropic_user_id():
    data = {
        "metadata": {
            "user_id": "user_abc123_account__session_body-session-id",
        }
    }
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={"x-litellm-session-id": "header-session-id"},
        data=data,
        _metadata_variable_name="metadata",
    )
    assert data["metadata"]["session_id"] == "header-session-id"
    assert data["litellm_session_id"] == "header-session-id"
    assert data["litellm_trace_id"] == "header-session-id"


def test_add_litellm_metadata_from_headers_session_id_beats_anthropic_user_id_dict():
    data = {
        "metadata": {
            "user_id": {
                "session_id": "body-session-id",
            }
        }
    }
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={"x-litellm-session-id": "header-session-id"},
        data=data,
        _metadata_variable_name="metadata",
    )
    assert data["metadata"]["session_id"] == "header-session-id"
    assert data["litellm_session_id"] == "header-session-id"
    assert data["litellm_trace_id"] == "header-session-id"


@pytest.mark.parametrize(
    "user_id",
    [
        "user_abc123_account__session_",
        "user_abc123_account_",
        "user_abc123_account__session_invalid!",
    ],
)
def test_add_litellm_metadata_from_anthropic_user_id_ignores_invalid_session_id(user_id: str):
    data = {"metadata": {"user_id": user_id}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="metadata"
    )
    assert data == {"metadata": {"user_id": user_id}}


@pytest.mark.parametrize(
    "user_id",
    [
        {},
        {"session_id": 123},
        {"session_id": "invalid session id"},
        {"session_id": ""},
    ],
)
def test_add_litellm_metadata_from_anthropic_user_id_dict_ignores_invalid_session_id(
    user_id: object,
):
    data = {"metadata": {"user_id": user_id}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="metadata"
    )
    assert data == {"metadata": {"user_id": user_id}}


def test_add_litellm_metadata_from_request_headers_explicit_header_beats_generic():
    """Explicit x-litellm-trace-id wins over a generic x-*-session-id header."""
    headers = {
        "x-litellm-trace-id": "explicit-trace-id-value",
        "x-claude-code-session-id": "e96634a3-fa28-4083-b354-55542e2dca01",
    }
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_session_id"] == "explicit-trace-id-value"
    assert data["litellm_trace_id"] == "explicit-trace-id-value"


def test_get_chain_id_from_headers_generic_vendor_session_id():
    """get_chain_id_from_headers picks up any x-<vendor>-session-id with a valid value."""
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert (
        get_chain_id_from_headers({"x-claude-code-session-id": "e96634a3-fa28-4083-b354-55542e2dca01"})
        == "e96634a3-fa28-4083-b354-55542e2dca01"
    )
    # Short / non-alphanumeric values should be ignored
    assert get_chain_id_from_headers({"x-foo-session-id": "short"}) is None
    assert get_chain_id_from_headers({"x-foo-session-id": "has spaces!!"}) is None
    # Explicit headers still take precedence
    assert (
        get_chain_id_from_headers(
            {
                "x-litellm-trace-id": "explicit-id-value",
                "x-claude-code-session-id": "e96634a3-fa28-4083-b354-55542e2dca01",
            }
        )
        == "explicit-id-value"
    )


CODEX_USER_AGENT = "codex_cli_rs/0.62.0 (Mac OS 25.5.0; arm64) Apple_Terminal"
CODEX_SESSION_UUID = "0199f0c2-8b41-7c3e-9a52-6d1f4b8e2a77"


@pytest.mark.parametrize(
    "user_agent",
    [
        "codex-tui",
        "codex-tui/0.149.0 (Mac OS 26.5.1; arm64) ghostty/1.3.1 (codex-tui; 0.149.0)",
        "codex_cli_rs/0.62.0 (Mac OS 25.5.0; arm64) Apple_Terminal",
        "codex_exec/0.62.0 (Linux 6.1; x86_64) unknown",
        "codex_vscode/0.62.0 (Mac OS 26.5.1; arm64) vscode/1.99.0",
        "Codex CLI/1.0",
    ],
)
def test_is_codex_user_agent_accepts_every_first_party_originator(user_agent: str):
    """Codex ships several originators sharing only the `codex` stem, and the TUI
    sends a bare `codex-tui` with no version, so matching one spelling misses real clients."""
    from litellm.proxy.litellm_pre_call_utils import is_codex_user_agent

    assert is_codex_user_agent(user_agent) is True


@pytest.mark.parametrize(
    "user_agent",
    ["codexify/1.0", "mycodex-tui/1.0", "curl/8.7.1", "claude-cli/2.1.0 (external, cli)", ""],
)
def test_is_codex_user_agent_rejects_non_codex_clients(user_agent: str):
    from litellm.proxy.litellm_pre_call_utils import is_codex_user_agent

    assert is_codex_user_agent(user_agent) is False


def test_get_chain_id_from_headers_codex_tui_user_agent():
    """The real Codex TUI user agent must group turns, not just the codex_cli_rs spelling."""
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    ua = "codex-tui/0.149.0 (Mac OS 26.5.1; arm64) ghostty/1.3.1 (codex-tui; 0.149.0)"
    assert get_chain_id_from_headers({"user-agent": ua, "session-id": CODEX_SESSION_UUID}) == CODEX_SESSION_UUID
    assert (
        get_chain_id_from_headers({"user-agent": "codex-tui", "session-id": CODEX_SESSION_UUID}) == CODEX_SESSION_UUID
    )


@pytest.mark.parametrize(
    "header",
    ["session-id", "session_id", "thread-id", "conversation_id", "Session-Id"],
)
def test_get_chain_id_from_headers_codex_unprefixed_session_id(header: str):
    """Codex sends its conversation uuid unprefixed, so the x-<vendor>-session-id regex misses it."""
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert get_chain_id_from_headers({"user-agent": CODEX_USER_AGENT, header: CODEX_SESSION_UUID}) == CODEX_SESSION_UUID


@pytest.mark.parametrize(
    "user_agent",
    ["curl/8.7.1", "claude-cli/2.1.0 (external, cli)", "OpenAI/Python 1.0.0"],
)
def test_get_chain_id_from_headers_unprefixed_session_id_requires_codex(user_agent: str):
    """An unprefixed session-id from a non-Codex caller must not group traces.

    The name is generic enough that two unrelated callers could collide on a value
    and have their sessions merged, so the bare-header path is Codex-only.
    """
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert get_chain_id_from_headers({"user-agent": user_agent, "session-id": CODEX_SESSION_UUID}) is None
    assert get_chain_id_from_headers({"session-id": CODEX_SESSION_UUID}) is None


def test_get_chain_id_from_headers_codex_prefers_session_over_thread():
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert (
        get_chain_id_from_headers(
            {
                "user-agent": CODEX_USER_AGENT,
                "thread-id": "e96634a3-fa28-4083-b354-55542e2dca01",
                "session-id": CODEX_SESSION_UUID,
            }
        )
        == CODEX_SESSION_UUID
    )


def test_get_chain_id_from_headers_codex_ignores_implausible_value():
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert get_chain_id_from_headers({"user-agent": CODEX_USER_AGENT, "session-id": "short"}) is None
    assert get_chain_id_from_headers({"user-agent": CODEX_USER_AGENT, "session-id": "has spaces!!"}) is None


def test_get_chain_id_from_headers_explicit_beats_codex_header():
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert (
        get_chain_id_from_headers(
            {
                "user-agent": CODEX_USER_AGENT,
                "x-litellm-trace-id": "explicit-id-value",
                "session-id": CODEX_SESSION_UUID,
            }
        )
        == "explicit-id-value"
    )


def test_add_litellm_metadata_groups_codex_turns_into_one_session():
    """Every turn of a Codex session must log under one session id, not a fresh per-call trace id."""
    headers = {"user-agent": CODEX_USER_AGENT, "session-id": CODEX_SESSION_UUID}
    turns = [{"litellm_metadata": {}}, {"litellm_metadata": {}}]
    for turn in turns:
        LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
            headers=headers, data=turn, _metadata_variable_name="litellm_metadata"
        )

    for turn in turns:
        assert turn["litellm_session_id"] == CODEX_SESSION_UUID
        assert turn["litellm_trace_id"] == CODEX_SESSION_UUID
        assert turn["litellm_metadata"]["session_id"] == CODEX_SESSION_UUID


OPENCODE_SESSION_ID = "ses_f91e6e825ffeuhlu5EbglxjAN2"
OPENCODE_HEADERS = {
    "x-session-affinity": OPENCODE_SESSION_ID,
    "X-Session-Id": OPENCODE_SESSION_ID,
    "User-Agent": "opencode/1.18.28",
}


def test_add_litellm_metadata_groups_opencode_turns_into_one_session():
    """Every turn of an opencode session must land on metadata.session_id, which is what
    DeploymentAffinityCheck reads for session pinning, instead of a fresh per-call id."""
    turns = [{"metadata": {}}, {"metadata": {}}]
    for turn in turns:
        LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
            headers=OPENCODE_HEADERS, data=turn, _metadata_variable_name="metadata"
        )

    for turn in turns:
        assert turn["metadata"]["session_id"] == OPENCODE_SESSION_ID
        assert turn["metadata"]["trace_id"] == OPENCODE_SESSION_ID
        assert turn["litellm_session_id"] == OPENCODE_SESSION_ID
        assert turn["litellm_trace_id"] == OPENCODE_SESSION_ID


@pytest.mark.parametrize("value", ["short", "has spaces!!", ""])
def test_get_chain_id_from_headers_bare_session_id_ignores_implausible_value(value: str):
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert get_chain_id_from_headers({"x-session-id": value}) is None


@pytest.mark.parametrize(
    "other_header",
    [
        "x-litellm-trace-id",
        "x-litellm-session-id",
        "x-claude-code-session-id",
        "x-parent-session-id",
    ],
)
def test_get_chain_id_from_headers_bare_session_id_loses_to_more_specific_header(other_header: str):
    """opencode subagent calls carry x-parent-session-id next to X-Session-Id; explicit and
    vendor-scoped headers must keep winning over the bare header."""
    from litellm.proxy.litellm_pre_call_utils import get_chain_id_from_headers

    assert (
        get_chain_id_from_headers(
            {
                "x-session-id": OPENCODE_SESSION_ID,
                other_header: "e96634a3-fa28-4083-b354-55542e2dca01",
            }
        )
        == "e96634a3-fa28-4083-b354-55542e2dca01"
    )


def test_trace_id_from_traceparent_valid():
    from litellm.proxy.litellm_pre_call_utils import _trace_id_from_traceparent

    assert (
        _trace_id_from_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
        == "4bf92f3577b34da6a3ce929d0e0e4736"
    )
    # Case-insensitive, normalized to lowercase
    assert (
        _trace_id_from_traceparent("00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01")
        == "4bf92f3577b34da6a3ce929d0e0e4736"
    )


@pytest.mark.parametrize(
    "traceparent",
    [
        "not-a-traceparent",
        "00-tooshort-00f067aa0ba902b7-01",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",  # missing flags segment
        "00-4bf92f3577g34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",  # non-hex char
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01",  # all-zero trace-id, invalid per spec
        "",
    ],
)
def test_trace_id_from_traceparent_rejects_malformed(traceparent: str):
    from litellm.proxy.litellm_pre_call_utils import _trace_id_from_traceparent

    assert _trace_id_from_traceparent(traceparent) is None


def test_session_id_from_baggage_valid():
    from litellm.proxy.litellm_pre_call_utils import _session_id_from_baggage

    assert _session_id_from_baggage("session.id=abc-123,user.id=42") == "abc-123"
    assert _session_id_from_baggage("user.id=42, session.id=xyz-789") == "xyz-789"


@pytest.mark.parametrize(
    "baggage",
    [
        "user.id=42",
        "",
        "session.id=",
    ],
)
def test_session_id_from_baggage_absent_or_empty(baggage: str):
    from litellm.proxy.litellm_pre_call_utils import _session_id_from_baggage

    assert _session_id_from_baggage(baggage) is None


def test_add_litellm_metadata_from_request_headers_traceparent_sets_trace_id_only():
    """A bare traceparent header (no litellm-specific headers) sets litellm_trace_id
    from its trace-id component and leaves litellm_session_id unset."""
    headers = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert data["metadata"]["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert "litellm_session_id" not in data


@pytest.mark.parametrize(
    "ignoring, tracestate, trace_id",
    [
        pytest.param("true", "litellm-caller=" + "ab" * 16, "ab" * 16, id="called-back-while-ignoring"),
        pytest.param("true", "vendor=caller, litellm-caller=" + "ab" * 16, "ab" * 16, id="after-another-vendor"),
        pytest.param("true", "vendor=caller", "4bf92f3577b34da6a3ce929d0e0e4736", id="no-caller-named"),
        pytest.param("true", "litellm-caller=nope", "4bf92f3577b34da6a3ce929d0e0e4736", id="malformed"),
        pytest.param("false", "litellm-caller=" + "ab" * 16, "4bf92f3577b34da6a3ce929d0e0e4736", id="propagating"),
    ],
)
def test_a_call_back_carrying_the_callers_trace_in_tracestate_keeps_that_trace_only_while_ignoring_propagation(
    monkeypatch: pytest.MonkeyPatch, ignoring: str, tracestate: str, trace_id: str
):
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("OTEL_IGNORE_CONTEXT_PROPAGATION", ignoring)
    is_otel_v2_enabled.cache_clear()
    headers = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", "tracestate": tracestate}
    data = {"metadata": {}}
    try:
        LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
            headers=headers, data=data, _metadata_variable_name="metadata"
        )
    finally:
        is_otel_v2_enabled.cache_clear()
    assert (data["litellm_trace_id"], data["metadata"]["trace_id"]) == (trace_id, trace_id)


def test_add_litellm_metadata_from_request_headers_baggage_sets_session_id_only():
    """A bare baggage header (no litellm-specific headers) sets litellm_session_id
    from its session.id entry and leaves litellm_trace_id unset."""
    headers = {"baggage": "session.id=baggage-session-42,user.id=7"}
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_session_id"] == "baggage-session-42"
    assert data["metadata"]["session_id"] == "baggage-session-42"
    assert "litellm_trace_id" not in data


def test_add_litellm_metadata_from_request_headers_baggage_session_id_not_logged_raw(caplog):
    """The raw baggage session.id value must never reach the debug log line -
    it isn't sanitized until set_session_id() runs much later in
    Logging.__init__(), so logging it here would let a caller with control
    characters or terminal escape sequences forge plaintext log output."""
    import logging

    poisoned = "poisoned\x1b[31mFAKE_RED_TEXT\x1b[0m"
    headers = {"baggage": f"session.id={poisoned}"}
    data = {"metadata": {}}
    with caplog.at_level(logging.DEBUG, logger="LiteLLM Proxy"):
        LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
            headers=headers, data=data, _metadata_variable_name="metadata"
        )
    assert data["litellm_session_id"] == poisoned
    assert not any(poisoned in record.getMessage() for record in caplog.records)


def test_add_litellm_metadata_from_request_headers_traceparent_and_baggage_together():
    """traceparent and baggage are resolved independently - trace_id and
    session_id do not have to be the same value, unlike the chain_id path."""
    headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "baggage": "session.id=baggage-session-42",
    }
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert data["litellm_session_id"] == "baggage-session-42"


def _bedrock_passthrough_data(
    client_body: dict[str, object], custom_llm_provider: str = "bedrock"
) -> dict[str, object]:
    return {
        "method": "POST",
        "endpoint": "model/us.anthropic.claude-haiku-4-5-20251001-v1:0/converse",
        "custom_llm_provider": custom_llm_provider,
        "data": client_body,
        "litellm_metadata": {},
    }


@pytest.mark.parametrize(
    ("headers", "client_body"),
    [
        pytest.param({}, {"messages": [], "requestMetadata": {"threadId": "thread-abc-123"}}, id="converse_body"),
        pytest.param(
            {"X-Amzn-Bedrock-Request-Metadata": '{"threadId": "thread-abc-123", "team": "search"}'},
            {"messages": []},
            id="invoke_header",
        ),
    ],
)
def test_bedrock_request_metadata_thread_id_becomes_session_id(headers: dict[str, str], client_body: dict[str, object]):
    sent_body: Final = copy.deepcopy(client_body)
    data: Final = _bedrock_passthrough_data(client_body)

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="litellm_metadata"
    )

    assert data["litellm_session_id"] == "thread-abc-123"
    assert data["litellm_metadata"] == {"session_id": "thread-abc-123"}
    assert "litellm_trace_id" not in data, "a conversation tag must not merge the turns into one trace"
    assert data["data"] == sent_body, "the tags must still reach Bedrock unchanged"


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ({"threadId": "thread-abc-123", "sessionId": "session-xyz-789"}, "session-xyz-789"),
        ({"conversationId": "conversation-42", "threadId": "thread-abc-123"}, "thread-abc-123"),
        ({"conversationId": "conversation-42", "user": "shrey-1234"}, "conversation-42"),
        ({"sessionId": "", "threadId": "thread-abc-123"}, "thread-abc-123"),
        ({"sessionId": "conv-42"}, "conv-42"),
        ({"sessionId": "user:123 / thread.7"}, "user:123 / thread.7"),
    ],
)
def test_bedrock_request_metadata_session_key_priority(tags: dict[str, str], expected: str):
    data: Final = _bedrock_passthrough_data({"messages": [], "requestMetadata": tags})

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="litellm_metadata"
    )

    assert data["litellm_session_id"] == expected


@pytest.mark.parametrize(
    ("headers", "data"),
    [
        pytest.param(
            {"x-amzn-bedrock-request-metadata": '{"threadId": "thread-abc-123"'},
            _bedrock_passthrough_data({"messages": []}),
            id="malformed_header_json",
        ),
        pytest.param(
            {"x-amzn-bedrock-request-metadata": '["thread-abc-123"]'},
            _bedrock_passthrough_data({"messages": []}),
            id="header_json_not_an_object",
        ),
        pytest.param(
            {}, _bedrock_passthrough_data({"requestMetadata": {"threadId": 1234567890}}), id="non_string_value"
        ),
        pytest.param({}, _bedrock_passthrough_data({"requestMetadata": {"threadId": ""}}), id="empty"),
        pytest.param({}, _bedrock_passthrough_data({"requestMetadata": {"user": "shrey-1234"}}), id="no_session_key"),
        pytest.param(
            {"x-amzn-bedrock-request-metadata": '{"threadId": "thread-abc-123"}'},
            {"model": "claude", "custom_llm_provider": "bedrock", "litellm_metadata": {}},
            id="not_a_passthrough_body",
        ),
        pytest.param(
            {},
            _bedrock_passthrough_data(
                {"requestMetadata": {"threadId": "thread-abc-123"}}, custom_llm_provider="vertex_ai"
            ),
            id="not_bedrock",
        ),
    ],
)
def test_bedrock_request_metadata_without_usable_session_id_sets_no_session(
    headers: dict[str, str], data: dict[str, object]
):
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="litellm_metadata"
    )

    assert "litellm_session_id" not in data


@pytest.mark.parametrize(
    ("body_tags", "header_tags", "expected"),
    [
        pytest.param(
            {"team": "search"}, {"threadId": "thread-abc-123"}, "thread-abc-123", id="body_without_session_key"
        ),
        pytest.param({"sessionId": "body-session"}, {"sessionId": "header-session"}, "body-session", id="body_wins"),
    ],
)
def test_bedrock_request_metadata_reads_body_tags_then_header_tags(
    body_tags: dict[str, str], header_tags: dict[str, str], expected: str
):
    data: Final = _bedrock_passthrough_data({"messages": [], "requestMetadata": body_tags})

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={"x-amzn-bedrock-request-metadata": json.dumps(header_tags)},
        data=data,
        _metadata_variable_name="litellm_metadata",
    )

    assert data["litellm_session_id"] == expected


@pytest.mark.parametrize("metadata_bucket", ["litellm_metadata", "metadata"])
def test_bedrock_request_metadata_never_replaces_a_caller_metadata_session(metadata_bucket: str):
    data: Final = {
        **_bedrock_passthrough_data({"messages": [], "requestMetadata": {"threadId": "thread-B"}}),
        metadata_bucket: {"session_id": "conversation-A"},
    }

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="litellm_metadata"
    )

    assert "litellm_session_id" not in data
    assert data[metadata_bucket]["session_id"] == "conversation-A"


def test_bedrock_request_metadata_stamps_a_tag_equal_to_the_caller_metadata_session():
    data: Final = _bedrock_passthrough_data({"messages": [], "requestMetadata": {"threadId": "thread-abc-123"}})
    data["litellm_metadata"] = {"session_id": "thread-abc-123"}

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={}, data=data, _metadata_variable_name="litellm_metadata"
    )

    assert data["litellm_session_id"] == "thread-abc-123"


def test_bedrock_request_metadata_header_leaves_non_passthrough_caller_session_alone():
    data: Final = {"model": "claude", "custom_llm_provider": "bedrock", "metadata": {"session_id": "caller-session-1"}}

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={"x-amzn-bedrock-request-metadata": '{"threadId": "thread-abc-123"}'},
        data=data,
        _metadata_variable_name="metadata",
    )

    assert data["metadata"] == {"session_id": "caller-session-1"}
    assert "litellm_session_id" not in data


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        pytest.param({"x-litellm-session-id": "explicit-session-1"}, "explicit-session-1", id="explicit_header_wins"),
        pytest.param({"baggage": "session.id=baggage-session-42"}, "thread-abc-123", id="beats_baggage"),
    ],
)
def test_bedrock_request_metadata_session_precedence(headers: dict[str, str], expected: str):
    data: Final = _bedrock_passthrough_data({"messages": [], "requestMetadata": {"threadId": "thread-abc-123"}})

    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="litellm_metadata"
    )

    assert data["litellm_session_id"] == expected
    assert data["litellm_metadata"]["session_id"] == expected


def test_add_litellm_metadata_from_request_headers_explicit_trace_id_beats_traceparent():
    """x-litellm-trace-id must win over a traceparent header carrying a
    different trace-id - explicit litellm headers are always highest priority."""
    headers = {
        "x-litellm-trace-id": "explicit-trace-id-value",
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    }
    data = {"metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_trace_id"] == "explicit-trace-id-value"
    assert data["litellm_session_id"] == "explicit-trace-id-value"


def test_add_litellm_metadata_from_request_headers_body_trace_id_beats_traceparent():
    headers = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
    data = {"metadata": {"trace_id": "caller-chosen-trace-id"}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["trace_id"] == "caller-chosen-trace-id"
    assert "litellm_trace_id" not in data


def test_add_litellm_metadata_from_request_headers_body_session_id_beats_baggage():
    headers = {"baggage": "session.id=baggage-session-42"}
    data = {"metadata": {"session_id": "caller-chosen-session-id"}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["session_id"] == "caller-chosen-session-id"
    assert "litellm_session_id" not in data


def test_add_litellm_metadata_from_request_headers_body_steering_is_per_field():
    headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "baggage": "session.id=baggage-session-42",
    }
    data = {"metadata": {"trace_id": "caller-chosen-trace-id"}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["metadata"]["trace_id"] == "caller-chosen-trace-id"
    assert data["litellm_session_id"] == "baggage-session-42"


def test_add_litellm_metadata_from_request_headers_litellm_metadata_steering_honoured():
    headers = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}
    data = {"litellm_metadata": {"trace_id": "caller-chosen-trace-id"}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="litellm_metadata"
    )
    assert data["litellm_metadata"]["trace_id"] == "caller-chosen-trace-id"
    assert "litellm_trace_id" not in data


@pytest.mark.parametrize("empty_session_id", ["", None])
def test_add_litellm_metadata_from_request_headers_empty_body_session_id_falls_back_to_baggage(
    empty_session_id: str | None,
):
    headers = {"baggage": "session.id=baggage-session-42"}
    data = {"metadata": {"session_id": empty_session_id}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_session_id"] == "baggage-session-42"
    assert data["metadata"]["session_id"] == "baggage-session-42"


@pytest.mark.parametrize("field", ["trace_id", "session_id"])
def test_add_litellm_metadata_from_request_headers_promoted_metadata_beats_headers(field: str):
    headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "baggage": "session.id=baggage-session-42",
    }
    data = {"metadata": {field: "caller-chosen"}, "litellm_metadata": {}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="litellm_metadata"
    )
    assert field not in data["litellm_metadata"]
    assert f"litellm_{field}" not in data


def test_add_litellm_metadata_from_request_headers_equal_ids_still_stamp_root_fields():
    headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "baggage": "session.id=matching-session-42",
    }
    data = {
        "metadata": {"trace_id": "4bf92f3577b34da6a3ce929d0e0e4736", "session_id": "matching-session-42"},
    }
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert data["litellm_session_id"] == "matching-session-42"
    assert data["metadata"]["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert data["metadata"]["session_id"] == "matching-session-42"


@pytest.mark.parametrize("non_string_session_id", [4815162342, True, {"session": "nested"}])
def test_add_litellm_metadata_from_request_headers_non_string_body_session_id_falls_back_to_baggage(
    non_string_session_id: object,
):
    headers = {"baggage": "session.id=header-session-42"}
    data = {"metadata": {"session_id": non_string_session_id}}
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="metadata"
    )
    assert data["litellm_session_id"] == "header-session-42"
    assert data["metadata"]["session_id"] == "header-session-42"


def _otel_span_with_trace_id(trace_id: int) -> NonRecordingSpan:
    return NonRecordingSpan(SpanContext(trace_id=trace_id, span_id=0x00F067AA0BA902B7, is_remote=False))


def _request_mock_without_trace_headers() -> MagicMock:
    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    return request_mock


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_defaults_trace_id_to_otel_server_span():
    """With OTel on and a client that sends no trace headers, the request's
    litellm_trace_id (and so the spend log session_id) must be the W3C trace-id
    of the proxy's server span, so a trace in the OTel backend can be looked up
    in the Logs UI and vice versa."""
    otel_trace_id: Final = 0x4BF92F3577B34DA6A3CE929D0E0E4736
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="hashed-key", parent_otel_span=_otel_span_with_trace_id(otel_trace_id)
    )

    data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]},
        request=_request_mock_without_trace_headers(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
    )

    assert data["litellm_trace_id"] == format(otel_trace_id, "032x")
    assert data["metadata"]["trace_id"] == format(otel_trace_id, "032x")
    assert "litellm_session_id" not in data


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_falls_back_to_request_state_otel_span():
    """Custom auth hooks return a UserAPIKeyAuth without parent_otel_span even
    though user_api_key_auth already opened the server span on request.state,
    so the fallback must read the span from there or custom-auth requests would
    keep getting an unrelated session id."""
    otel_trace_id: Final = 0x4BF92F3577B34DA6A3CE929D0E0E4736
    request_mock: Final = _request_mock_without_trace_headers()
    request_mock.state.parent_otel_span = _otel_span_with_trace_id(otel_trace_id)

    data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6"},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", parent_otel_span=None),
        proxy_config=MagicMock(),
        general_settings={},
    )

    assert data["litellm_trace_id"] == format(otel_trace_id, "032x")
    assert data["metadata"]["trace_id"] == format(otel_trace_id, "032x")


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_otel_span_does_not_override_caller_trace_id():
    """A caller's own trace identity (x-litellm-trace-id header or body
    metadata.trace_id) keeps priority over the OTel server span's trace-id."""
    span: Final = _otel_span_with_trace_id(0x4BF92F3577B34DA6A3CE929D0E0E4736)

    header_request: Final = _request_mock_without_trace_headers()
    header_request.headers = {"Content-Type": "application/json", "x-litellm-trace-id": "caller-trace"}
    from_header: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6"},
        request=header_request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", parent_otel_span=span),
        proxy_config=MagicMock(),
        general_settings={},
    )
    assert from_header["litellm_trace_id"] == "caller-trace"
    assert from_header["metadata"]["trace_id"] == "caller-trace"

    from_body: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6", "metadata": {"trace_id": "body-trace"}},
        request=_request_mock_without_trace_headers(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", parent_otel_span=span),
        proxy_config=MagicMock(),
        general_settings={},
    )
    assert "litellm_trace_id" not in from_body
    assert from_body["metadata"]["trace_id"] == "body-trace"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
async def test_add_litellm_data_to_request_otel_span_does_not_override_body_trace_id_on_litellm_metadata_routes(path):
    """On routes that keep LiteLLM state in litellm_metadata, the caller's body
    metadata.trace_id is only promoted into litellm_metadata later in the
    pipeline, so the OTel fallback must look at the requester metadata too or
    it would claim the slot first and the caller's id would be lost."""
    request_mock: Final = _request_mock_without_trace_headers()
    request_mock.url.path = path
    request_mock.url.__str__.return_value = f"http://localhost{path}"
    data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6", "metadata": {"trace_id": "body-trace"}},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key", parent_otel_span=_otel_span_with_trace_id(0x4BF92F3577B34DA6A3CE929D0E0E4736)
        ),
        proxy_config=MagicMock(),
        general_settings={},
    )
    assert "litellm_trace_id" not in data
    assert data["litellm_metadata"]["trace_id"] == "body-trace"


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_trace_id", [None, ""])
async def test_add_litellm_data_to_request_otel_span_fills_empty_body_trace_id(empty_trace_id):
    """A serialized-but-empty litellm_trace_id in the body (null or "") carries
    no identity, so it must not block the OTel server span fallback."""
    otel_trace_id: Final = 0x4BF92F3577B34DA6A3CE929D0E0E4736
    data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6", "litellm_trace_id": empty_trace_id},
        request=_request_mock_without_trace_headers(),
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key", parent_otel_span=_otel_span_with_trace_id(otel_trace_id)
        ),
        proxy_config=MagicMock(),
        general_settings={},
    )
    assert data["litellm_trace_id"] == format(otel_trace_id, "032x")
    assert data["metadata"]["trace_id"] == format(otel_trace_id, "032x")


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_otel_span", [None, "invalid_span", "not_a_span", "plain_string"])
async def test_add_litellm_data_to_request_no_trace_id_without_valid_otel_span(parent_otel_span):
    """No OTel span (OTel off), a span with an invalid context, an object that
    only quacks like a span, or a value that is not a span at all (custom auth
    is typed loosely and can hand back anything) must leave litellm_trace_id
    unset, and never fail the request, so downstream keeps generating its own id."""
    span: Final = {
        "invalid_span": INVALID_SPAN,
        "not_a_span": MagicMock(),
        "plain_string": "not-a-span",
    }.get(parent_otel_span)
    data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.6"},
        request=_request_mock_without_trace_headers(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", parent_otel_span=span),
        proxy_config=MagicMock(),
        general_settings={},
    )
    assert "litellm_trace_id" not in data
    assert "trace_id" not in data["metadata"]


def test_add_litellm_metadata_from_request_headers_anthropic_metadata_beats_baggage():
    """The existing Anthropic metadata.user_id session_id path must win over a
    baggage session.id fallback."""
    data = {
        "metadata": {
            "user_id": "user_abc123_account__session_e96634a3-fa28-4083-b354-55542e2dca01",
        }
    }
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers={"baggage": "session.id=baggage-session-42"},
        data=data,
        _metadata_variable_name="metadata",
    )
    assert data["litellm_session_id"] == "e96634a3-fa28-4083-b354-55542e2dca01"
    assert "litellm_trace_id" not in data


def test_get_internal_user_header_from_mapping_returns_expected_header():
    mappings = [
        {"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"},
        {"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"},
    ]

    header_name = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(mappings)
    assert header_name == "X-OpenWebUI-User-Id"


def test_get_internal_user_header_from_mapping_none_when_absent():
    mappings = [{"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"}]
    header_name = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(mappings)
    assert header_name is None

    single = {"header_name": "X-Only-Customer", "litellm_user_role": "customer"}
    header_name = LiteLLMProxyRequestSetup.get_internal_user_header_from_mapping(single)
    assert header_name is None


def test_add_internal_user_from_user_mapping_sets_user_id_when_header_present():
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key")
    headers = {"X-OpenWebUI-User-Id": "internal-user-123"}
    general_settings = {
        "user_header_mappings": [
            {
                "header_name": "X-OpenWebUI-User-Id",
                "litellm_user_role": "internal_user",
            },
            {"header_name": "X-OpenWebUI-User-Email", "litellm_user_role": "customer"},
        ]
    }

    result = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(general_settings, user_api_key_dict, headers)

    assert result is user_api_key_dict
    assert user_api_key_dict.user_id == "internal-user-123"


@pytest.mark.parametrize("subject", [None, "authenticated-user"])
def test_attribution_preserves_the_authenticated_memory_subject(subject: str | None) -> None:
    from litellm.proxy.memory.scoped import has_identity

    auth = UserAPIKeyAuth(user_id=subject)
    settings = {"user_header_mappings": [{"header_name": "x-attribution", "litellm_user_role": "internal_user"}]}
    for name in ("first", "second"):
        LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(settings, auth, {"x-attribution": name})
    caller = LiteLLMProxyRequestSetup.auth_for_request_metadata(auth)
    assert caller.user_id == "second"
    assert caller.authenticated_user_id == subject
    assert has_identity(caller) == bool(subject)


def test_add_internal_user_from_user_mapping_no_header_or_mapping_returns_unchanged():
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key")

    result = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        None, user_api_key_dict, {"X-OpenWebUI-User-Id": "abc"}
    )
    assert result is user_api_key_dict
    assert user_api_key_dict.user_id is None

    general_settings = {
        "user_header_mappings": [{"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"}]
    }
    result = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        general_settings, user_api_key_dict, {"Other": "value"}
    )
    assert result is user_api_key_dict
    assert user_api_key_dict.user_id is None


def test_get_sanitized_user_information_from_key_includes_guardrails_metadata():
    """
    Test that get_sanitized_user_information_from_key includes guardrails field from key metadata in the returned payload
    """
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key-hash",
        key_alias="test-alias",
        user_id="test-user",
        metadata={"guardrails": ["presidio", "aporia"], "other_field": "value"},
    )

    result = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)

    assert result["user_api_key_auth_metadata"] is not None
    assert "guardrails" in result["user_api_key_auth_metadata"]
    assert result["user_api_key_auth_metadata"]["guardrails"] == ["presidio", "aporia"]
    assert result["user_api_key_auth_metadata"]["other_field"] == "value"


def test_user_and_team_spend_and_budget_flow_to_standard_logging_metadata():
    """
    Full flow: UserAPIKeyAuth -> get_sanitized_user_information_from_key ->
    get_standard_logging_metadata. User-level and team-level spend + max budget
    must reach the StandardLoggingPayload metadata that custom loggers receive,
    alongside the key-level values
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key-hash",
        spend=1.5,
        max_budget=10.0,
        user_id="test-user",
        user_spend=25.5,
        user_max_budget=100.0,
        team_id="test-team",
        team_spend=250.75,
        team_max_budget=1000.0,
    )

    sanitized = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)

    assert sanitized["user_api_key_spend"] == 1.5
    assert sanitized["user_api_key_max_budget"] == 10.0
    assert sanitized["user_api_key_user_spend"] == 25.5
    assert sanitized["user_api_key_user_max_budget"] == 100.0
    assert sanitized["user_api_key_team_spend"] == 250.75
    assert sanitized["user_api_key_team_max_budget"] == 1000.0

    logging_metadata = StandardLoggingPayloadSetup.get_standard_logging_metadata(dict(sanitized))

    assert logging_metadata["user_api_key_user_spend"] == 25.5
    assert logging_metadata["user_api_key_user_max_budget"] == 100.0
    assert logging_metadata["user_api_key_team_spend"] == 250.75
    assert logging_metadata["user_api_key_team_max_budget"] == 1000.0


def test_user_and_team_spend_and_budget_default_to_none_in_standard_logging_metadata():
    """
    Keys with no user or team level budgets report None for the new fields in the
    StandardLoggingPayload metadata instead of raising
    """
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    user_api_key_dict = UserAPIKeyAuth(api_key="test-key-hash")

    sanitized = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)
    logging_metadata = StandardLoggingPayloadSetup.get_standard_logging_metadata(dict(sanitized))

    assert logging_metadata["user_api_key_user_spend"] is None
    assert logging_metadata["user_api_key_user_max_budget"] is None
    assert logging_metadata["user_api_key_team_spend"] is None
    assert logging_metadata["user_api_key_team_max_budget"] is None


@pytest.mark.asyncio
async def test_team_guardrails_append_to_key_guardrails():
    """
    Test that team guardrails are appended to key guardrails instead of overriding them.
    Team guardrails should only be added if they are not already present in key guardrails.
    """
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={"guardrails": ["key-guardrail-1", "key-guardrail-2"]},
        team_metadata={"guardrails": ["team-guardrail-1", "key-guardrail-1"]},
    )

    with patch("litellm.proxy.utils.premium_user_check"):
        updated_data = await add_litellm_data_to_request(
            data=data,
            request=request_mock,
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    metadata = updated_data.get("metadata", {})
    guardrails = metadata.get("guardrails", [])

    assert "key-guardrail-1" in guardrails
    assert "key-guardrail-2" in guardrails
    assert "team-guardrail-1" in guardrails
    assert guardrails.count("key-guardrail-1") == 1


@pytest.mark.asyncio
async def test_request_guardrails_do_not_override_key_guardrails():
    """
    Test that request-level guardrails do not override key-level guardrails.

    Key guardrails should be preserved when request contains guardrails (including empty array).
    """
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={"guardrails": ["key-guardrail-1"]},
        team_metadata={},
    )

    # Test case: Request with empty guardrails should not result in empty guardrails
    data_with_empty = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
        "guardrails": [],
    }

    with patch("litellm.proxy.utils.premium_user_check"):
        updated_data_empty = await add_litellm_data_to_request(
            data=data_with_empty,
            request=request_mock,
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    _metadata = updated_data_empty.get("metadata", {})
    requested_guardrails = _metadata.get("guardrails", [])

    assert "guardrails" not in updated_data_empty
    assert "key-guardrail-1" in requested_guardrails
    assert len(requested_guardrails) == 1


@pytest.mark.asyncio
async def test_project_guardrails_merge_with_key_and_team():
    """
    Test that project guardrails are merged with key and team guardrails (union semantics).
    All three levels should contribute to the final guardrails list without duplicates.
    """
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={"guardrails": ["key-guardrail-1"]},
        team_metadata={"guardrails": ["team-guardrail-1", "key-guardrail-1"]},
        project_metadata={"guardrails": ["project-guardrail-1", "team-guardrail-1"]},
    )

    with patch("litellm.proxy.utils.premium_user_check"):
        updated_data = await add_litellm_data_to_request(
            data=data,
            request=request_mock,
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    metadata = updated_data.get("metadata", {})
    guardrails = metadata.get("guardrails", [])

    # All three sources contribute
    assert "key-guardrail-1" in guardrails
    assert "team-guardrail-1" in guardrails
    assert "project-guardrail-1" in guardrails
    # No duplicates
    assert guardrails.count("key-guardrail-1") == 1
    assert guardrails.count("team-guardrail-1") == 1


@pytest.mark.asyncio
async def test_project_guardrails_only():
    """
    Test that project guardrails work when key and team have no guardrails configured.
    """
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={},
        team_metadata={},
        project_metadata={"guardrails": ["project-guardrail-1", "project-guardrail-2"]},
    )

    with patch("litellm.proxy.utils.premium_user_check"):
        updated_data = await add_litellm_data_to_request(
            data=data,
            request=request_mock,
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    metadata = updated_data.get("metadata", {})
    guardrails = metadata.get("guardrails", [])

    assert "project-guardrail-1" in guardrails
    assert "project-guardrail-2" in guardrails
    assert len(guardrails) == 2


def test_update_model_if_key_alias_exists():
    """
    Test that _update_model_if_key_alias_exists properly updates the model when a key alias exists.
    """
    # Test case 1: Key alias exists and matches model
    data = {"model": "modelAlias", "messages": [{"role": "user", "content": "Hello"}]}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        aliases={"modelAlias": "xai/grok-4-fast-non-reasoning"},
    )
    _update_model_if_key_alias_exists(data=data, user_api_key_dict=user_api_key_dict)
    assert data["model"] == "xai/grok-4-fast-non-reasoning"

    # Test case 2: Key alias doesn't exist
    data = {
        "model": "unknown-model",
        "messages": [{"role": "user", "content": "Hello"}],
    }
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        aliases={"modelAlias": "xai/grok-4-fast-non-reasoning"},
    )
    original_model = data["model"]
    _update_model_if_key_alias_exists(data=data, user_api_key_dict=user_api_key_dict)
    assert data["model"] == original_model  # Should remain unchanged

    # Test case 3: Model is None
    data = {"model": None, "messages": [{"role": "user", "content": "Hello"}]}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        aliases={"modelAlias": "xai/grok-4-fast-non-reasoning"},
    )
    _update_model_if_key_alias_exists(data=data, user_api_key_dict=user_api_key_dict)
    assert data["model"] is None  # Should remain None

    # Test case 4: Model key doesn't exist in data
    data = {"messages": [{"role": "user", "content": "Hello"}]}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        aliases={"modelAlias": "xai/grok-4-fast-non-reasoning"},
    )
    _update_model_if_key_alias_exists(data=data, user_api_key_dict=user_api_key_dict)
    assert "model" not in data  # Should not add model if it doesn't exist

    # Test case 5: Multiple aliases, matching one
    data = {"model": "alias1", "messages": [{"role": "user", "content": "Hello"}]}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        aliases={
            "alias1": "model1",
            "alias2": "model2",
            "alias3": "model3",
        },
    )
    _update_model_if_key_alias_exists(data=data, user_api_key_dict=user_api_key_dict)
    assert data["model"] == "model1"

    # Test case 6: Empty aliases dict
    data = {"model": "modelAlias", "messages": [{"role": "user", "content": "Hello"}]}
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key", aliases={})
    original_model = data["model"]
    _update_model_if_key_alias_exists(data=data, user_api_key_dict=user_api_key_dict)
    assert data["model"] == original_model  # Should remain unchanged


@pytest.mark.asyncio
async def test_embedding_header_forwarding_with_model_group():
    """
    Test that headers are properly forwarded for embedding requests when
    forward_client_headers_to_llm_api is configured for the model group.

    This test verifies the fix for embedding endpoints not forwarding headers
    similar to how chat completion endpoints do.
    """
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    # Setup mock request for embeddings
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/embeddings"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/embeddings"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "X-Custom-Header": "custom-value",
        "X-Request-ID": "test-request-123",
        "Authorization": "Bearer sk-test-key",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup embedding request data
    data = {
        "model": "local-openai/text-embedding-3-small",
        "input": ["Text to embed"],
    }

    # Setup user API key
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
        org_id="test-org",
    )

    # Mock model_group_settings to enable header forwarding for the model
    # Use string-based patch to ensure we patch the current sys.modules['litellm']
    # This avoids issues with module reloading during parallel test execution
    mock_settings = MagicMock(forward_client_headers_to_llm_api=["local-openai/*"])
    with patch("litellm.model_group_settings", mock_settings):
        # Call add_litellm_data_to_request which includes header forwarding logic
        updated_data = await add_litellm_data_to_request(
            data=data,
            request=request_mock,
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

        # Verify that headers were added to the request data
        assert "headers" in updated_data, "Headers should be added to embedding request"

        # Verify that only x- prefixed headers (except x-stainless) were forwarded
        forwarded_headers = updated_data["headers"]
        assert "X-Custom-Header" in forwarded_headers, "X-Custom-Header should be forwarded"
        assert forwarded_headers["X-Custom-Header"] == "custom-value"
        assert "X-Request-ID" in forwarded_headers, "X-Request-ID should be forwarded"
        assert forwarded_headers["X-Request-ID"] == "test-request-123"

        # Verify that authorization header was NOT forwarded (sensitive header)
        assert "Authorization" not in forwarded_headers, "Authorization header should not be forwarded"

        # Verify that Content-Type was NOT forwarded (doesn't start with x-)
        assert "Content-Type" not in forwarded_headers, "Content-Type should not be forwarded"

        # Verify original data fields are preserved
        assert updated_data["model"] == "local-openai/text-embedding-3-small"
        assert updated_data["input"] == ["Text to embed"]


@pytest.mark.asyncio
async def test_embedding_header_forwarding_without_model_group_config():
    """
    Test that headers are NOT forwarded for embedding requests when
    the model is not in the forward_client_headers_to_llm_api list.
    """
    import litellm

    # Setup mock request for embeddings
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/embeddings"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/embeddings"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "X-Custom-Header": "custom-value",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    # Setup embedding request data with a model NOT in the forward list
    data = {
        "model": "text-embedding-ada-002",
        "input": ["Text to embed"],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        user_id="test-user",
    )

    # Mock model_group_settings with a different model in the forward list
    mock_settings = MagicMock(forward_client_headers_to_llm_api=["gpt-4", "claude-*"])
    original_model_group_settings = getattr(litellm, "model_group_settings", None)
    litellm.model_group_settings = mock_settings

    try:
        updated_data = await add_litellm_data_to_request(
            data=data,
            request=request_mock,
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

        # Verify that headers were NOT added since model is not in forward list
        assert "headers" not in updated_data or updated_data.get("headers") is None, (
            "Headers should not be forwarded for models not in forward_client_headers_to_llm_api list"
        )

        # Verify original data fields are preserved
        assert updated_data["model"] == "text-embedding-ada-002"
        assert updated_data["input"] == ["Text to embed"]

    finally:
        # Restore original model_group_settings
        litellm.model_group_settings = original_model_group_settings


@pytest.mark.asyncio
async def test_add_guardrails_from_policy_engine():
    """
    Test that add_guardrails_from_policy_engine adds guardrails from matching policies
    and tracks applied policies in metadata.
    """
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import (
        Policy,
        PolicyAttachment,
        PolicyGuardrails,
    )

    # Setup test data
    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_alias="healthcare-team",
        key_alias="my-key",
    )

    # Setup mock policies in the registry (policies define WHAT guardrails to apply)
    policy_registry = get_policy_registry()
    policy_registry._policies = {
        "global-baseline": Policy(
            guardrails=PolicyGuardrails(add=["pii_blocker"]),
        ),
        "healthcare": Policy(
            guardrails=PolicyGuardrails(add=["hipaa_audit"]),
        ),
    }
    policy_registry._initialized = True

    # Setup attachments in the attachment registry (attachments define WHERE policies apply)
    attachment_registry = get_attachment_registry()
    attachment_registry._attachments = [
        PolicyAttachment(policy="global-baseline", scope="*"),  # applies to all
        PolicyAttachment(policy="healthcare", teams=["healthcare-team"]),  # applies to healthcare team
    ]
    attachment_registry._initialized = True

    # Call the function
    await add_guardrails_from_policy_engine(
        data=data,
        metadata_variable_name="metadata",
        user_api_key_dict=user_api_key_dict,
    )

    # Verify guardrails were added
    assert "guardrails" in data["metadata"]
    assert "pii_blocker" in data["metadata"]["guardrails"]
    assert "hipaa_audit" in data["metadata"]["guardrails"]

    # Verify applied policies were tracked
    assert "applied_policies" in data["metadata"]
    assert "global-baseline" in data["metadata"]["applied_policies"]
    assert "healthcare" in data["metadata"]["applied_policies"]

    # Clean up registries
    policy_registry._policies = {}
    policy_registry._initialized = False
    attachment_registry._attachments = []
    attachment_registry._initialized = False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller_tags,inherited_tags,expected_guardrails",
    [((), (), []), (("usecase:a",), (), ["usecase_guard"]), ((), ("usecase:a",), ["usecase_guard"])],
)
async def test_baggage_mapped_tags_match_tag_policies_only_when_the_caller_or_key_asked_for_them(
    caller_tags, inherited_tags, expected_guardrails
):
    from typing import cast

    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyAttachment, PolicyGuardrails

    request = cast(Request, SimpleNamespace(state=SimpleNamespace(litellm_baggage_mapped_tags=("usecase:a",))))
    data = {"model": "gpt-4", "metadata": {"tags": [], "inherited_tags": inherited_tags}}
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, data)
    data["metadata"]["caller_tags"] = caller_tags
    policy_registry = get_policy_registry()
    attachment_registry = get_attachment_registry()
    policy_registry._policies = {"usecase": Policy(guardrails=PolicyGuardrails(add=["usecase_guard"]))}
    policy_registry._initialized = True
    attachment_registry._attachments = [PolicyAttachment(policy="usecase", tags=["usecase:a"])]
    attachment_registry._initialized = True
    try:
        await add_guardrails_from_policy_engine(
            data=data, metadata_variable_name="metadata", user_api_key_dict=UserAPIKeyAuth(api_key="test-key")
        )
    finally:
        policy_registry._policies = {}
        policy_registry._initialized = False
        attachment_registry._attachments = []
        attachment_registry._initialized = False
    assert "usecase:a" in data["metadata"]["tags"]
    assert data["metadata"].get("guardrails", []) == expected_guardrails


def test_match_and_track_policies_preserves_attachment_and_request_body_order():
    from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry
    from litellm.types.proxy.policy_engine import Policy, PolicyMatchContext

    attachment_policy_names = [f"attachment-policy-{index}" for index in range(8)]
    request_body_policy_names = ["body-policy-1", "body-policy-2"]
    policy_names = [*attachment_policy_names, *request_body_policy_names]
    policies = {policy_name: Policy() for policy_name in policy_names}
    attachment_registry = AttachmentRegistry()
    attachment_registry.load_attachments(
        [{"policy": policy_name, "scope": "*"} for policy_name in attachment_policy_names]
    )

    applied_policy_names, _ = _match_and_track_policies(
        data={"metadata": {}},
        context=PolicyMatchContext(model="gpt-4"),
        request_body_policies=request_body_policy_names,
        policies_override=policies,
        attachment_registry_override=attachment_registry,
    )

    assert applied_policy_names == policy_names


def test_match_and_track_policies_keeps_condition_missing_child_alongside_unconditional_sibling():
    from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry
    from litellm.types.proxy.policy_engine import (
        Policy,
        PolicyCondition,
        PolicyGuardrails,
        PolicyMatchContext,
    )

    policies = {
        "baseline": Policy(guardrails=PolicyGuardrails(add=["baseline_guardrail"])),
        "parent": Policy(guardrails=PolicyGuardrails(add=["pii_blocker"])),
        "child": Policy(
            inherit="parent",
            guardrails=PolicyGuardrails(add=["child_guard"]),
            condition=PolicyCondition(model="claude.*"),
        ),
    }
    attachment_registry = AttachmentRegistry()
    attachment_registry.load_attachments(
        [
            {"policy": "baseline", "scope": "*"},
            {"policy": "child", "scope": "*"},
        ]
    )
    data = {"metadata": {}}

    applied_policy_names, _ = _match_and_track_policies(
        data=data,
        context=PolicyMatchContext(model="gpt-5.5"),
        request_body_policies=[],
        policies_override=policies,
        attachment_registry_override=attachment_registry,
    )

    assert applied_policy_names == ["baseline", "child"]
    assert data["metadata"]["applied_policies"] == ["baseline", "child"]


def test_match_and_track_policies_keeps_default_output_scan_when_tag_overrides_input_scan(monkeypatch):
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry
    from litellm.types.proxy.policy_engine import (
        GuardrailPipeline,
        PipelineStep,
        Policy,
        PolicyGuardrails,
        PolicyMatchContext,
    )

    def pipeline_policy(guardrail: str, mode: str) -> Policy:
        return Policy(
            guardrails=PolicyGuardrails(add=[guardrail]),
            pipeline=GuardrailPipeline(mode=mode, steps=[PipelineStep(guardrail=guardrail, on_pass="next")]),
        )

    policies = {
        "default-input": pipeline_policy("input-scan", "pre_call"),
        "default-output": pipeline_policy("output-scan", "post_call"),
        "custom-input": pipeline_policy("custom-input-scan", "pre_call"),
    }
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            CustomGuardrail(guardrail_name=name, event_hook=hook)
            for name, hook in (
                ("input-scan", "pre_call"),
                ("output-scan", "post_call"),
                ("custom-input-scan", "pre_call"),
            )
        ],
    )
    attachment_registry = AttachmentRegistry()
    attachment_registry.load_attachments(
        [
            {"policy": "default-input", "scope": "*", "default": True},
            {"policy": "default-output", "scope": "*", "default": True},
            {"policy": "custom-input", "tags": ["custom"]},
        ]
    )
    data = {"metadata": {}}

    applied_policy_names, _ = _match_and_track_policies(
        data=data,
        context=PolicyMatchContext(model="gpt-5.5", tags=["custom"]),
        request_body_policies=[],
        policies_override=policies,
        attachment_registry_override=attachment_registry,
    )

    assert applied_policy_names == ["default-output", "custom-input"]
    assert data["metadata"]["applied_policies"] == ["default-output", "custom-input"]
    assert data["metadata"]["policy_sources"] == {
        "default-output": "default:scope:*",
        "custom-input": "tag:custom",
    }


@pytest.mark.parametrize(
    ("data", "tags", "expected", "directly_enabled", "condition_model"),
    [
        pytest.param(
            {"metadata": {"guardrails": ["soft-scan"]}}, ["custom-out"], ["custom-output"], None, None, id="key-or-team"
        ),
        pytest.param(
            {"metadata": {}, "guardrails": ["soft-scan"]}, ["custom-out"], ["custom-output"], None, None, id="request"
        ),
        pytest.param(
            {"metadata": {}, "guardrails": [{"soft-scan": {"extra_body": {}}}]},
            ["custom-out"],
            ["custom-output"],
            None,
            None,
            id="request-with-config",
        ),
        pytest.param({"metadata": {}}, ["custom-out"], ["default-soft", "custom-output"], None, None, id="none"),
        pytest.param(
            {"metadata": {"guardrails": ["other-scan"]}},
            ["custom-out"],
            ["default-soft", "custom-output"],
            None,
            None,
            id="another-guardrail-enabled",
        ),
        pytest.param({"metadata": {"guardrails": ["soft-scan"]}}, [], ["default-soft"], None, None, id="no-override"),
        pytest.param(
            {"metadata": {"guardrails": ["soft-scan"]}},
            ["custom-out"],
            ["default-soft", "custom-output"],
            frozenset(),
            None,
            id="added-by-a-key-policy",
        ),
        pytest.param(
            {"metadata": {"guardrails": ["soft-scan"]}},
            ["custom-out"],
            ["custom-output"],
            frozenset({"soft-scan"}),
            None,
            id="key-or-team-snapshot",
        ),
        pytest.param(
            {"metadata": {"guardrails": ["soft-scan"]}},
            ["custom-out"],
            ["default-soft", "custom-output"],
            None,
            "other-model",
            id="default-pipeline-condition-misses",
        ),
    ],
)
def test_match_and_track_policies_drops_a_default_pipeline_that_steps_a_directly_enabled_guardrail_under_an_override(
    monkeypatch, data, tags, expected, directly_enabled, condition_model
):
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry
    from litellm.types.proxy.policy_engine import (
        GuardrailPipeline,
        PipelineStep,
        Policy,
        PolicyCondition,
        PolicyGuardrails,
        PolicyMatchContext,
    )

    policies = {
        "base-soft": Policy(guardrails=PolicyGuardrails(add=["base-scan"])),
        "default-soft": Policy(
            inherit="base-soft",
            guardrails=PolicyGuardrails(add=["soft-scan"]),
            condition=PolicyCondition(model=condition_model) if condition_model else None,
            pipeline=GuardrailPipeline(
                mode="pre_call",
                steps=[
                    PipelineStep(guardrail="base-scan", on_pass="next"),
                    PipelineStep(guardrail="soft-scan", on_pass="next", on_fail="allow"),
                ],
            ),
        ),
        "custom-output": Policy(
            guardrails=PolicyGuardrails(add=["custom-output-scan"]),
            pipeline=GuardrailPipeline(
                mode="post_call", steps=[PipelineStep(guardrail="custom-output-scan", on_pass="next")]
            ),
        ),
    }
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [
            CustomGuardrail(guardrail_name="base-scan", event_hook="pre_call"),
            CustomGuardrail(guardrail_name="soft-scan", event_hook="pre_call"),
            CustomGuardrail(guardrail_name="custom-output-scan", event_hook="post_call"),
        ],
    )
    attachment_registry = AttachmentRegistry()
    attachment_registry.load_attachments(
        [
            {"policy": "default-soft", "scope": "*", "default": True},
            {"policy": "custom-output", "tags": ["custom-out"]},
        ]
    )

    applied_policy_names, _ = _match_and_track_policies(
        data=data,
        context=PolicyMatchContext(model="gpt-5.5", tags=tags),
        request_body_policies=[],
        policies_override=policies,
        attachment_registry_override=attachment_registry,
        directly_enabled_guardrails=directly_enabled,
    )

    assert applied_policy_names == expected


@pytest.mark.asyncio
async def test_add_guardrails_from_policy_engine_keeps_a_policy_added_guardrail_its_pipeline_also_steps():
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import (
        GuardrailPipeline,
        PipelineStep,
        Policy,
        PolicyAttachment,
        PolicyGuardrails,
    )

    data = {"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}], "metadata": {}}
    policy_registry = get_policy_registry()
    policy_registry._policies = {
        "response-governance": Policy(
            guardrails=PolicyGuardrails(add=["pii_blocker"]),
            pipeline=GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="pii_blocker")]),
        ),
    }
    policy_registry._initialized = True
    attachment_registry = get_attachment_registry()
    attachment_registry._attachments = [PolicyAttachment(policy="response-governance", scope="*")]
    attachment_registry._initialized = True

    try:
        await add_guardrails_from_policy_engine(
            data=data,
            metadata_variable_name="metadata",
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        )
    finally:
        policy_registry._policies = {}
        policy_registry._initialized = False
        attachment_registry._attachments = []
        attachment_registry._initialized = False

    assert data["metadata"]["guardrails"] == ["pii_blocker"]
    assert data["metadata"]["_pipeline_managed_guardrails"] == {"pii_blocker"}
    assert [pipeline.mode for _policy_name, pipeline in data["metadata"]["_guardrail_pipelines"]] == ["post_call"]


@pytest.mark.asyncio
async def test_add_guardrails_from_policy_engine_keeps_configured_guardrails_and_skips_ones_already_selected():
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyAttachment, PolicyGuardrails

    configured = {"pii_blocker": {"extra_body": {"threshold": 0.9}}}
    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"guardrails": [configured, "audit"]},
    }
    policy_registry = get_policy_registry()
    policy_registry._policies = {
        "baseline": Policy(guardrails=PolicyGuardrails(add=["pii_blocker", "audit", "hipaa_audit"])),
    }
    policy_registry._initialized = True
    attachment_registry = get_attachment_registry()
    attachment_registry._attachments = [PolicyAttachment(policy="baseline", scope="*")]
    attachment_registry._initialized = True

    try:
        await add_guardrails_from_policy_engine(
            data=data,
            metadata_variable_name="metadata",
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        )
    finally:
        policy_registry._policies = {}
        policy_registry._initialized = False
        attachment_registry._attachments = []
        attachment_registry._initialized = False

    assert data["metadata"]["guardrails"] == [configured, "audit", "hipaa_audit"]


def test_add_guardrails_from_auth_metadata_lists_each_key_and_team_guardrail_once_keeping_the_key_s_settings():
    from litellm.proxy.litellm_pre_call_utils import add_guardrails_from_auth_metadata

    configured = {"pii_blocker": {"extra_body": {"threshold": 0.9}}}
    data = {"model": "gpt-4", "metadata": {}}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        metadata={"guardrails": [configured, "audit"]},
        team_metadata={"guardrails": ["audit", "pii_blocker", "toxic"]},
    )

    with patch("litellm.proxy.utils.premium_user_check"):
        add_guardrails_from_auth_metadata(
            user_api_key_dict=user_api_key_dict, data=data, metadata_variable_name="metadata"
        )

    assert data["metadata"]["guardrails"] == [configured, "audit", "toxic"]


def test_add_guardrails_from_auth_metadata_keeps_a_selected_guardrail_s_settings_when_a_key_policy_adds_it():
    from litellm.proxy.litellm_pre_call_utils import add_guardrails_from_auth_metadata
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyGuardrails

    configured = {"pii_blocker": {"extra_body": {"threshold": 0.9}}}
    data = {"model": "gpt-4", "metadata": {"guardrails": [configured, "audit"]}}
    policy_registry = get_policy_registry()
    policy_registry._policies = {
        "baseline": Policy(guardrails=PolicyGuardrails(add=["pii_blocker", "audit", "hipaa_audit"])),
    }
    policy_registry._initialized = True

    try:
        with patch("litellm.proxy.utils.premium_user_check"):
            add_guardrails_from_auth_metadata(
                user_api_key_dict=UserAPIKeyAuth(api_key="test-key", metadata={"policies": ["baseline"]}),
                data=data,
                metadata_variable_name="metadata",
            )
    finally:
        policy_registry._policies = {}
        policy_registry._initialized = False

    assert data["metadata"]["guardrails"] == [configured, "audit", "hipaa_audit"]


@pytest.mark.asyncio
async def test_add_guardrails_from_policy_engine_applies_inherited_parent_guardrail_when_child_condition_misses():
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import (
        Policy,
        PolicyAttachment,
        PolicyCondition,
        PolicyGuardrails,
    )

    data = {"model": "gpt-5.5", "messages": [{"role": "user", "content": "Hello"}], "metadata": {}}
    policy_registry = get_policy_registry()
    policy_registry._policies = {
        "parent": Policy(guardrails=PolicyGuardrails(add=["pii_blocker"])),
        "child": Policy(
            inherit="parent",
            guardrails=PolicyGuardrails(add=["child_guard"]),
            condition=PolicyCondition(model="claude.*"),
        ),
    }
    policy_registry._initialized = True
    attachment_registry = get_attachment_registry()
    attachment_registry._attachments = [PolicyAttachment(policy="child", scope="*")]
    attachment_registry._initialized = True

    try:
        await add_guardrails_from_policy_engine(
            data=data,
            metadata_variable_name="metadata",
            user_api_key_dict=UserAPIKeyAuth(api_key="test-key"),
        )
    finally:
        policy_registry._policies = {}
        policy_registry._initialized = False
        attachment_registry._attachments = []
        attachment_registry._initialized = False

    assert "pii_blocker" in data["metadata"]["guardrails"]
    assert "child_guard" not in data["metadata"]["guardrails"]


@pytest.mark.asyncio
async def test_add_guardrails_from_policy_engine_accepts_dynamic_policies_and_pops_from_data():
    """
    Test that add_guardrails_from_policy_engine accepts dynamic 'policies' from the request body
    and removes them to prevent forwarding to the LLM provider.

    This is critical because 'policies' is a LiteLLM proxy-specific parameter that should
    not be sent to the actual LLM API (e.g., OpenAI, Anthropic, etc.).
    """
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    # Setup test data with 'policies' in the request body
    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "policies": [
            "PII-POLICY-GLOBAL",
            "HIPAA-POLICY",
        ],  # Dynamic policies - should be accepted and removed
        "metadata": {},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_alias="test-team",
        key_alias="test-key",
    )

    # Initialize empty policy registry (we're just testing the accept and pop behavior)
    policy_registry = get_policy_registry()
    policy_registry._policies = {}
    policy_registry._initialized = False

    # Call the function - should accept dynamic policies and not raise an error
    await add_guardrails_from_policy_engine(
        data=data,
        metadata_variable_name="metadata",
        user_api_key_dict=user_api_key_dict,
    )

    # Verify that 'policies' was removed from the request body
    assert "policies" not in data, (
        "'policies' should be removed from request body to prevent forwarding to LLM provider"
    )

    # Verify that other fields are preserved
    assert "model" in data
    assert data["model"] == "gpt-4"
    assert "messages" in data
    assert data["messages"] == [{"role": "user", "content": "Hello"}]
    assert "metadata" in data


@pytest.mark.asyncio
async def test_api_created_global_policy_applies_to_new_key_without_restart():
    """
    Regression: policies created at runtime via policy builder must apply
    immediately when attached globally, even if the server started with no
    initialized policy config.
    """
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import (
        Policy,
        PolicyAttachment,
        PolicyGuardrails,
    )

    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
    }
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key")

    policy_registry = get_policy_registry()
    attachment_registry = get_attachment_registry()
    policy_registry._policies = {}
    policy_registry._policies_by_id = {}
    policy_registry._initialized = False
    attachment_registry._attachments = []
    attachment_registry._initialized = False

    try:
        policy_registry.add_policy(
            "runtime-global-policy",
            Policy(guardrails=PolicyGuardrails(add=["runtime-guardrail"])),
        )
        attachment_registry.add_attachment(PolicyAttachment(policy="runtime-global-policy", scope="*"))

        await add_guardrails_from_policy_engine(
            data=data,
            metadata_variable_name="metadata",
            user_api_key_dict=user_api_key_dict,
        )

        assert "runtime-guardrail" in data["metadata"]["guardrails"]
        assert "runtime-global-policy" in data["metadata"]["applied_policies"]
    finally:
        policy_registry._policies = {}
        policy_registry._policies_by_id = {}
        policy_registry._initialized = False
        attachment_registry._attachments = []
        attachment_registry._initialized = False


@pytest.mark.asyncio
async def test_add_guardrails_from_policy_engine_policy_version_by_id():
    """
    Test that add_guardrails_from_policy_engine executes a specific policy version
    when policy_<uuid> is passed in the request body.
    """
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyGuardrails

    policy_version_uuid = "12345678-1234-5678-1234-567812345678"
    policy_version_ref = f"policy_{policy_version_uuid}"

    # Policy from the specific version (e.g. published) - different guardrail than production
    published_version_policy = Policy(
        guardrails=PolicyGuardrails(add=["published_version_guardrail"]),
    )

    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "policies": [policy_version_ref],
        "metadata": {},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_alias="test-team",
        key_alias="test-key",
    )

    policy_registry = get_policy_registry()
    policy_registry._policies = {}
    policy_registry._initialized = True

    attachment_registry = get_attachment_registry()
    attachment_registry._attachments = []
    attachment_registry._initialized = True

    with patch.object(
        policy_registry,
        "get_policy_by_id_for_request",
        return_value=("test-policy-from-version", published_version_policy),
    ):
        await add_guardrails_from_policy_engine(
            data=data,
            metadata_variable_name="metadata",
            user_api_key_dict=user_api_key_dict,
        )

    # Verify guardrails from the specific version were applied
    assert "metadata" in data
    assert "guardrails" in data["metadata"]
    assert "published_version_guardrail" in data["metadata"]["guardrails"]
    assert "policies" not in data

    # Clean up
    policy_registry._policies = {}
    policy_registry._initialized = False


@pytest.mark.asyncio
async def test_bearer_token_not_in_debug_logs():
    """
    E2E regression test for the client-reported JWT leak.

    Calls add_litellm_data_to_request with a Bearer token in the request
    headers and captures all debug log output. Asserts the raw token never
    appears in any log message — covering the exact paths the client reported:
      - "Request Headers: ..."
      - "receiving data: ..."
      - "[PROXY] returned data from litellm_pre_call_utils: ..."
    """
    import logging
    from io import StringIO

    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.proxy.proxy_server import ProxyConfig

    secret_token = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.fakesignature"

    mock_request = MagicMock(spec=Request)
    mock_request.headers = {
        "authorization": f"Bearer {secret_token}",
        "content-type": "application/json",
    }
    mock_request.url = MagicMock()
    mock_request.url.__str__ = lambda self: "http://localhost:4000/v1/chat/completions"
    mock_request.method = "POST"
    mock_request.query_params = {}

    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
    }

    user_api_key_dict = UserAPIKeyAuth(api_key="sk-9876")

    # Capture all debug log output from the proxy logger
    log_capture = StringIO()
    log_handler = logging.StreamHandler(log_capture)
    log_handler.setLevel(logging.DEBUG)
    logger = logging.getLogger("LiteLLM Proxy")
    logger.addHandler(log_handler)
    original_level = logger.level
    logger.setLevel(logging.DEBUG)

    try:
        with (
            patch("litellm.proxy.proxy_server.llm_router", None),
            patch("litellm.proxy.proxy_server.premium_user", True),
        ):
            await add_litellm_data_to_request(
                data=data,
                request=mock_request,
                user_api_key_dict=user_api_key_dict,
                proxy_config=ProxyConfig(),
                general_settings={},
            )
    finally:
        logger.removeHandler(log_handler)
        logger.setLevel(original_level)

    log_output = log_capture.getvalue()
    assert secret_token not in log_output, (
        f"Bearer token leaked in debug logs. Found token in log output:\n{log_output[:500]}"
    )


# ============================================================================
# Tests for credential overrides from model_config (team/project metadata)
# ============================================================================


@pytest.fixture()
def setup_test_credentials():
    """Populate litellm.credential_list with test credentials and enable feature flag, clean up after."""
    original = litellm.credential_list[:]
    original_flag = litellm.enable_model_config_credential_overrides
    litellm.enable_model_config_credential_overrides = True
    litellm.credential_list.extend(
        [
            CredentialItem(
                credential_name="hotel-azure-eastus",
                credential_info={},
                credential_values={
                    "api_base": "https://hotel-eastus.openai.azure.com/",
                    "api_key": "key-hotel-eastus",
                },
            ),
            CredentialItem(
                credential_name="hotel-azure-westus",
                credential_info={},
                credential_values={
                    "api_base": "https://hotel-westus.openai.azure.com/",
                    "api_key": "key-hotel-westus",
                },
            ),
            CredentialItem(
                credential_name="hotel-rec-azure",
                credential_info={},
                credential_values={
                    "api_base": "https://hotel-rec-app.openai.azure.com/",
                    "api_key": "key-hotel-rec",
                },
            ),
            CredentialItem(
                credential_name="hotel-rec-vision",
                credential_info={},
                credential_values={
                    "api_base": "https://hotel-rec-vision.openai.azure.com/",
                    "api_key": "key-hotel-rec-vision",
                    "api_version": "2024-06-01",
                },
            ),
            CredentialItem(
                credential_name="flight-azure-centralus",
                credential_info={},
                credential_values={
                    "api_base": "https://flight-centralus.openai.azure.com/",
                    "api_key": "key-flight-centralus",
                },
            ),
        ]
    )
    yield
    litellm.credential_list[:] = original
    litellm.enable_model_config_credential_overrides = original_flag


# --- Unit tests for _extract_credential_from_entry ---


def test_extract_credential_from_entry_azure():
    entry = {"azure": {"litellm_credentials": "my-cred"}}
    assert _extract_credential_from_entry(entry) == "my-cred"


def test_extract_credential_from_entry_no_credential():
    entry = {"azure": {"some_other_key": "value"}}
    assert _extract_credential_from_entry(entry) is None


def test_extract_credential_from_entry_empty():
    assert _extract_credential_from_entry({}) is None


def test_extract_credential_from_entry_non_dict_value():
    entry = {"azure": "not-a-dict"}
    assert _extract_credential_from_entry(entry) is None


def test_extract_credential_from_entry_non_dict_entry():
    """Non-dict entry (e.g. string) should return None, not crash."""
    assert _extract_credential_from_entry("my-cred-name") is None
    assert _extract_credential_from_entry(["a", "list"]) is None
    assert _extract_credential_from_entry(42) is None


# --- Unit tests for _resolve_credential_from_model_config ---


def test_resolve_project_model_specific_wins():
    project_config = {
        "gpt-4": {"azure": {"litellm_credentials": "proj-gpt4"}},
        "defaultconfig": {"azure": {"litellm_credentials": "proj-default"}},
    }
    team_config = {
        "gpt-4": {"azure": {"litellm_credentials": "team-gpt4"}},
        "defaultconfig": {"azure": {"litellm_credentials": "team-default"}},
    }
    result = _resolve_credential_from_model_config("gpt-4", project_config, team_config)
    assert result == "proj-gpt4"


def test_resolve_project_default_wins_over_team():
    project_config = {
        "defaultconfig": {"azure": {"litellm_credentials": "proj-default"}},
    }
    team_config = {
        "gpt-4": {"azure": {"litellm_credentials": "team-gpt4"}},
        "defaultconfig": {"azure": {"litellm_credentials": "team-default"}},
    }
    result = _resolve_credential_from_model_config("gpt-4", project_config, team_config)
    assert result == "proj-default"


def test_resolve_team_model_specific_wins_over_team_default():
    team_config = {
        "gpt-4": {"azure": {"litellm_credentials": "team-gpt4"}},
        "defaultconfig": {"azure": {"litellm_credentials": "team-default"}},
    }
    result = _resolve_credential_from_model_config("gpt-4", None, team_config)
    assert result == "team-gpt4"


def test_resolve_team_default_used_as_fallback():
    team_config = {
        "defaultconfig": {"azure": {"litellm_credentials": "team-default"}},
    }
    result = _resolve_credential_from_model_config("gpt-3.5", None, team_config)
    assert result == "team-default"


def test_resolve_no_match_returns_none():
    result = _resolve_credential_from_model_config("gpt-4", None, None)
    assert result is None


def test_resolve_empty_configs_returns_none():
    result = _resolve_credential_from_model_config("gpt-4", {}, {})
    assert result is None


def test_resolve_model_not_in_any_config():
    project_config = {"gpt-4": {"azure": {"litellm_credentials": "x"}}}
    result = _resolve_credential_from_model_config("gpt-3.5", project_config, None)
    assert result is None


# --- Integration tests for _apply_credential_overrides_from_model_config ---


def test_apply_overrides_project_model_specific(setup_test_credentials):
    """Scenario 2: Hotel Rec App -> gpt-4-vision -> project model-specific."""
    data = {"model": "gpt-4-vision"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}},
                "gpt-4": {"azure": {"litellm_credentials": "hotel-azure-westus"}},
            }
        },
        project_metadata={
            "model_config": {
                "defaultconfig": {"azure": {"litellm_credentials": "hotel-rec-azure"}},
                "gpt-4-vision": {"azure": {"litellm_credentials": "hotel-rec-vision"}},
            }
        },
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://hotel-rec-vision.openai.azure.com/"
    assert data["api_key"] == "key-hotel-rec-vision"
    assert data["api_version"] == "2024-06-01"


def test_apply_overrides_project_default(setup_test_credentials):
    """Scenario 1: Hotel Rec App -> gpt-4 -> project default."""
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}},
                "gpt-4": {"azure": {"litellm_credentials": "hotel-azure-westus"}},
            }
        },
        project_metadata={
            "model_config": {
                "defaultconfig": {"azure": {"litellm_credentials": "hotel-rec-azure"}},
                "gpt-4-vision": {"azure": {"litellm_credentials": "hotel-rec-vision"}},
            }
        },
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://hotel-rec-app.openai.azure.com/"
    assert data["api_key"] == "key-hotel-rec"


def test_apply_overrides_team_model_specific(setup_test_credentials):
    """Scenario 4: Hotel Review App -> gpt-4 -> team model-specific."""
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}},
                "gpt-4": {"azure": {"litellm_credentials": "hotel-azure-westus"}},
            }
        },
        project_metadata={},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://hotel-westus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-westus"


def test_apply_overrides_team_default(setup_test_credentials):
    """Scenario 3: Hotel Review App -> gpt-3.5 -> team default."""
    data = {"model": "gpt-3.5"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}},
                "gpt-4": {"azure": {"litellm_credentials": "hotel-azure-westus"}},
            }
        },
        project_metadata={},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://hotel-eastus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-eastus"


def test_apply_overrides_no_config(setup_test_credentials):
    """Scenario 6: No model_config anywhere -> data unchanged."""
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={},
        project_metadata={},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert "api_base" not in data
    assert "api_key" not in data


def test_apply_overrides_clientside_credentials_take_precedence(
    setup_test_credentials,
):
    """Clientside api_base/api_key in data should block model_config override."""
    data = {
        "model": "gpt-4",
        "api_base": "https://my-custom-endpoint.openai.azure.com/",
        "api_key": "my-custom-key",
    }
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://my-custom-endpoint.openai.azure.com/"
    assert data["api_key"] == "my-custom-key"


@pytest.mark.parametrize("blank", [None, ""])
def test_apply_overrides_treats_a_blank_clientside_credential_as_absent(setup_test_credentials, blank):
    data = {"model": "gpt-3.5", "api_key": blank, "api_base": blank}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://hotel-eastus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-eastus"


@pytest.mark.parametrize("whitespace", [" ", "   ", "\t"])
def test_apply_overrides_refuses_a_whitespace_api_key_over_a_team_key(setup_test_credentials, whitespace):
    data = {"model": "gpt-3.5", "api_key": whitespace}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    with pytest.raises(HTTPException) as refused:
        _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert refused.value.status_code == 400
    assert data == {"model": "gpt-3.5", "api_key": whitespace}


def test_apply_overrides_leave_a_whitespace_api_key_alone_without_a_team_override(setup_test_credentials):
    data = {"model": "gpt-3.5", "api_key": "   "}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"gpt-4": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data == {"model": "gpt-3.5", "api_key": "   "}


def test_apply_overrides_missing_credential_name(setup_test_credentials):
    """model_config references a credential that doesn't exist -> no override."""
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"gpt-4": {"azure": {"litellm_credentials": "nonexistent-credential"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert "api_base" not in data
    assert "api_key" not in data


def test_apply_overrides_api_version_only_if_present(setup_test_credentials):
    """api_version should only be set if the credential contains it."""
    data = {"model": "gpt-3.5"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert data["api_base"] == "https://hotel-eastus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-eastus"
    assert "api_version" not in data


def test_apply_overrides_no_model_in_data(setup_test_credentials):
    """No model in request data -> skip override."""
    data = {"messages": [{"role": "user", "content": "hello"}]}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"defaultconfig": {"azure": {"litellm_credentials": "some-cred"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert "api_base" not in data


def test_apply_overrides_none_metadata(setup_test_credentials):
    """None metadata on both team and project -> skip override."""
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata=None,
        project_metadata=None,
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert "api_base" not in data


def test_apply_overrides_clientside_api_version_preserved(setup_test_credentials):
    """Clientside api_version should not be overwritten by credential."""
    data = {"model": "gpt-4-vision", "api_version": "2025-01-01"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"gpt-4-vision": {"azure": {"litellm_credentials": "hotel-rec-vision"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    # api_base and api_key should be set from credential
    assert data["api_base"] == "https://hotel-rec-vision.openai.azure.com/"
    assert data["api_key"] == "key-hotel-rec-vision"
    # api_version should be preserved from the request, not overwritten
    assert data["api_version"] == "2025-01-01"


def test_resolve_non_dict_model_config_ignored():
    """Non-dict model_config (e.g. string) should be safely skipped."""
    result = _resolve_credential_from_model_config("gpt-4", "not-a-dict", None)
    assert result is None

    result = _resolve_credential_from_model_config("gpt-4", None, ["also", "not", "a", "dict"])
    assert result is None

    # Valid config still works alongside invalid one
    result = _resolve_credential_from_model_config(
        "gpt-4",
        "invalid",
        {"gpt-4": {"azure": {"litellm_credentials": "valid-cred"}}},
    )
    assert result == "valid-cred"


def test_resolve_pre_alias_model_name_fallback():
    """model_config keyed on pre-alias name should match after alias resolution."""
    team_config = {
        "gpt-4": {"azure": {"litellm_credentials": "team-gpt4"}},
    }
    # Post-alias name doesn't match, but pre-alias does (team scope)
    result = _resolve_credential_from_model_config("azure/gpt-4-0613", None, team_config, pre_alias_model_name="gpt-4")
    assert result == "team-gpt4"

    # Same test for project scope
    project_config = {
        "gpt-4": {"azure": {"litellm_credentials": "proj-gpt4"}},
    }
    result = _resolve_credential_from_model_config(
        "azure/gpt-4-0613", project_config, None, pre_alias_model_name="gpt-4"
    )
    assert result == "proj-gpt4"


def test_resolve_post_alias_name_takes_priority():
    """Post-alias (resolved) name should be tried before pre-alias name."""
    team_config = {
        "gpt-4": {"azure": {"litellm_credentials": "pre-alias-cred"}},
        "gpt-4o-team-1": {"azure": {"litellm_credentials": "post-alias-cred"}},
    }
    # Team scope
    result = _resolve_credential_from_model_config("gpt-4o-team-1", None, team_config, pre_alias_model_name="gpt-4")
    assert result == "post-alias-cred"

    # Project scope
    result = _resolve_credential_from_model_config("gpt-4o-team-1", team_config, None, pre_alias_model_name="gpt-4")
    assert result == "post-alias-cred"


def test_apply_overrides_with_alias(setup_test_credentials):
    """Credential override should work when model name was changed by alias."""
    # Simulate: user called "my-gpt4", alias resolved to "azure/gpt-4-custom"
    # model_config is keyed on "my-gpt4" (the pre-alias name)
    data = {"model": "azure/gpt-4-custom"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "my-gpt4": {"azure": {"litellm_credentials": "hotel-azure-eastus"}},
            }
        },
    )
    _apply_credential_overrides_from_model_config(
        data=data,
        user_api_key_dict=user_api_key_dict,
        pre_alias_model_name="my-gpt4",
    )
    assert data["api_base"] == "https://hotel-eastus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-eastus"


def test_apply_overrides_feature_flag_disabled_by_default():
    """Feature flag defaults to False — credential overrides are inert until explicitly enabled."""
    assert litellm.enable_model_config_credential_overrides is False
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"gpt-4": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict)
    assert "api_base" not in data
    assert "api_key" not in data


def test_extract_credential_provider_hint_prefers_exact_match():
    """Provider hint selects the correct provider in a multi-provider entry."""
    entry = {
        "openai": {"litellm_credentials": "openai-cred"},
        "azure": {"litellm_credentials": "azure-cred"},
    }
    # With provider hint, should pick the exact match
    assert _extract_credential_from_entry(entry, provider="azure") == "azure-cred"
    assert _extract_credential_from_entry(entry, provider="openai") == "openai-cred"

    # Without provider hint, falls back to first key (insertion order)
    result = _extract_credential_from_entry(entry)
    assert result in ("openai-cred", "azure-cred")

    # Unknown provider falls back to first available
    result = _extract_credential_from_entry(entry, provider="bedrock")
    assert result in ("openai-cred", "azure-cred")


def test_resolve_provider_hint_from_model_name():
    """Provider prefix in model name (e.g. azure/gpt-4) threads through to entry extraction."""
    config = {
        "gpt-4": {
            "openai": {"litellm_credentials": "openai-cred"},
            "azure": {"litellm_credentials": "azure-cred"},
        },
    }
    # Model name "azure/gpt-4" -> provider="azure" -> should prefer azure-cred
    # But _resolve_credential_from_model_config tries "azure/gpt-4" first (no match),
    # then falls to defaultconfig (no match). So we need to use pre_alias_model_name.
    result = _resolve_credential_from_model_config(
        "azure/gpt-4", config, None, pre_alias_model_name="gpt-4", provider="azure"
    )
    assert result == "azure-cred"


def test_clean_headers_preserves_x_api_key_when_byok_enabled():
    """
    Regression test: when forward_llm_provider_auth_headers=True,
    clean_headers() must preserve the client-supplied x-api-key header
    so it can be forwarded to the upstream Anthropic API (BYOK flow).
    """
    headers = Headers(
        {
            "x-api-key": "sk-ant-api03-client-key",
            "x-litellm-api-key": "sk-proxy-virtual-key",
            "content-type": "application/json",
        }
    )

    result = clean_headers(
        headers=headers,
        litellm_key_header_name="x-litellm-api-key",
        forward_llm_provider_auth_headers=True,
        authenticated_with_header="x-litellm-api-key",
    )

    # x-api-key must be preserved for BYOK
    assert result.get("x-api-key") == "sk-ant-api03-client-key"
    # x-litellm-api-key must NOT leak to the upstream
    assert "x-litellm-api-key" not in result


def test_clean_headers_strips_x_api_key_when_byok_disabled():
    """
    Regression test: with forward_llm_provider_auth_headers=False (default),
    x-api-key must be stripped so proxy-configured keys are not overridden
    by a client-supplied one.
    """
    headers = Headers(
        {
            "x-api-key": "sk-ant-api03-client-key",
            "x-litellm-api-key": "sk-proxy-virtual-key",
        }
    )

    result = clean_headers(
        headers=headers,
        litellm_key_header_name="x-litellm-api-key",
        forward_llm_provider_auth_headers=False,
        authenticated_with_header="x-litellm-api-key",
    )

    assert "x-api-key" not in result


@pytest.mark.parametrize(
    ("headers", "expected_token"),
    [
        (
            {"authorization": "Bearer sk-ant-oat01-caller", "x-litellm-api-key": "Bearer sk-proxy"},
            "sk-ant-oat01-caller",
        ),
        ({"authorization": "Bearer sk-ant-oat01-caller"}, None),
        ({"authorization": "Bearer sk-ant-api03-caller", "x-litellm-api-key": "Bearer sk-proxy"}, None),
        ({"x-litellm-api-key": "Bearer sk-proxy"}, None),
    ],
    ids=["oauth-beside-proxy-key", "oauth-used-as-proxy-key", "non-oauth-authorization", "no-authorization"],
)
def test_forwarded_anthropic_oauth_token_follows_chats_forwarding_rule(
    headers: dict[str, str], expected_token: str | None
) -> None:
    assert forwarded_anthropic_oauth_token(Headers(headers)) == expected_token


def test_forwarded_anthropic_oauth_token_uses_configured_proxy_auth_header() -> None:
    subscription: Final = "-".join(("sk", "ant", "oat", "caller"))
    headers: Final = Headers({"authorization": f"Bearer {subscription}", "x-iap-assertion": "assertion"})

    assert forwarded_anthropic_oauth_token(headers, "X-Iap-Assertion", iap_authenticated=True) == subscription


@pytest.mark.parametrize("header_name", ["Authorization", "X-Api-Key"])
def test_configured_proxy_auth_header_is_removed_even_when_it_looks_like_a_provider_credential(
    header_name: str,
) -> None:
    subscription: Final = "-".join(("sk", "ant", "oat", "caller"))
    headers: Final = Headers({header_name: f"Bearer {subscription}", "anthropic-version": "2023-06-01"})

    assert clean_headers(headers, litellm_key_header_name=header_name, forward_llm_provider_auth_headers=True) == {
        "anthropic-version": "2023-06-01"
    }


def test_clean_headers_strips_x_api_key_when_byok_enabled_but_x_api_key_was_auth_header():
    """
    Anti-replay regression: even when forward_llm_provider_auth_headers=True,
    if the client authenticated TO the proxy using x-api-key (i.e., the proxy
    key arrived as x-api-key), clean_headers() must NOT forward that header
    upstream. Otherwise a proxy-auth key would leak to the LLM provider.
    """
    headers = Headers(
        {
            "x-api-key": "sk-proxy-auth-key-masquerading-as-anthropic-key",
            "content-type": "application/json",
        }
    )

    result = clean_headers(
        headers=headers,
        litellm_key_header_name="x-litellm-api-key",
        forward_llm_provider_auth_headers=True,
        authenticated_with_header="x-api-key",
    )

    # Even with BYOK enabled, x-api-key must be stripped when it was used
    # as the LiteLLM auth header (anti-replay guard).
    assert "x-api-key" not in result


# ---------------------------------------------------------------------------
# Team guardrail + global policy regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_move_guardrails_to_metadata_moves_include_guardrail_response_before_the_no_guardrail_early_out():
    policy_registry = MagicMock()
    policy_registry.is_initialized.return_value = False
    user_api_key_dict = UserAPIKeyAuth(api_key="test-key")

    true_data = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "include_guardrail_response": True,
    }
    with patch("litellm.proxy.policy_engine.policy_registry.get_policy_registry", return_value=policy_registry):
        await move_guardrails_to_metadata(
            data=true_data,
            _metadata_variable_name="metadata",
            user_api_key_dict=user_api_key_dict,
        )

    assert "include_guardrail_response" not in true_data
    assert true_data["metadata"]["include_guardrail_response"] is True

    string_data = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "include_guardrail_response": "true",
    }
    with patch("litellm.proxy.policy_engine.policy_registry.get_policy_registry", return_value=policy_registry):
        await move_guardrails_to_metadata(
            data=string_data,
            _metadata_variable_name="metadata",
            user_api_key_dict=user_api_key_dict,
        )

    assert "include_guardrail_response" not in string_data
    assert string_data["metadata"]["include_guardrail_response"] is False


@pytest.mark.asyncio
async def test_team_guardrail_merges_with_global_policy():
    """
    Regression: team's direct guardrail must be present alongside guardrails
    resolved from a global policy (scope='*') configured by the admin.

    The bug: get_guardrail_from_metadata checked litellm_metadata before
    metadata. When the request contained a non-empty litellm_metadata field
    (without a 'guardrails' key), the merged list in data["metadata"] was
    shadowed and non-default guardrails silently received an empty
    requested_guardrails list.
    """
    from litellm.proxy.litellm_pre_call_utils import move_guardrails_to_metadata
    from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry
    from litellm.types.proxy.policy_engine import (
        Policy,
        PolicyAttachment,
        PolicyGuardrails,
    )

    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        # Simulate a request that carries litellm_metadata (without guardrails)
        # which previously shadowed data["metadata"]["guardrails"].
        "litellm_metadata": {"some_user_field": "some_value"},
        "metadata": {},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"guardrails": ["team-direct-guardrail"]},
    )

    policy_registry = get_policy_registry()
    policy_registry._policies = {
        "global-policy": Policy(
            guardrails=PolicyGuardrails(add=["policy-guardrail-1", "policy-guardrail-2"]),
        ),
    }
    policy_registry._initialized = True

    attachment_registry = get_attachment_registry()
    attachment_registry._attachments = [
        PolicyAttachment(policy="global-policy", scope="*"),
    ]
    attachment_registry._initialized = True

    try:
        with patch("litellm.proxy.utils.premium_user_check"):
            await move_guardrails_to_metadata(
                data=data,
                _metadata_variable_name="metadata",
                user_api_key_dict=user_api_key_dict,
            )

        guardrails = data["metadata"].get("guardrails", [])

        assert "team-direct-guardrail" in guardrails, f"Team guardrail missing from merged list: {guardrails}"
        assert "policy-guardrail-1" in guardrails, f"policy-guardrail-1 missing: {guardrails}"
        assert "policy-guardrail-2" in guardrails, f"policy-guardrail-2 missing: {guardrails}"
        assert len(guardrails) == len(set(guardrails)), f"Duplicates in guardrails list: {guardrails}"

        # Verify get_guardrail_from_metadata returns the merged list even
        # when litellm_metadata is present (the bug: it returned [] before fix)
        from litellm.integrations.custom_guardrail import CustomGuardrail

        class _DummyGuardrail(CustomGuardrail):
            pass

        dummy = _DummyGuardrail(guardrail_name="team-direct-guardrail")
        returned = dummy.get_guardrail_from_metadata(data)
        assert "team-direct-guardrail" in returned, (
            f"get_guardrail_from_metadata shadowed by litellm_metadata; got: {returned}"
        )

    finally:
        policy_registry._policies = {}
        policy_registry._initialized = False
        attachment_registry._attachments = []
        attachment_registry._initialized = False


@pytest.mark.asyncio
async def test_get_guardrail_from_metadata_prefers_metadata_over_litellm_metadata():
    """
    Unit test: get_guardrail_from_metadata must read from data["metadata"] first.
    A non-empty data["litellm_metadata"] without a 'guardrails' key must not
    shadow data["metadata"]["guardrails"].
    """
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class _DummyGuardrail(CustomGuardrail):
        pass

    dummy = _DummyGuardrail(guardrail_name="my-guardrail")

    data = {
        "metadata": {"guardrails": ["my-guardrail", "other-guardrail"]},
        "litellm_metadata": {"some_field": "some_value"},  # no 'guardrails' key
    }

    result = dummy.get_guardrail_from_metadata(data)
    assert result == [
        "my-guardrail",
        "other-guardrail",
    ], f"Expected guardrails from metadata, got: {result}"


def test_get_guardrail_from_metadata_reads_litellm_metadata_when_no_metadata():
    """
    get_guardrail_from_metadata must still read from litellm_metadata when
    data["metadata"] has no 'guardrails' key (thread/assistant endpoint path).
    """
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class _DummyGuardrail(CustomGuardrail):
        pass

    dummy = _DummyGuardrail(guardrail_name="my-guardrail")

    data = {
        "metadata": {"requester_metadata": {"user": "alice"}},  # no guardrails key
        "litellm_metadata": {"guardrails": ["my-guardrail"]},
    }

    result = dummy.get_guardrail_from_metadata(data)
    assert result == ["my-guardrail"], f"Expected guardrails from litellm_metadata fallback, got: {result}"


def _build_request_mock_with_headers(headers: dict) -> Request:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = headers
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state = MagicMock()
    request_mock.state._cached_headers = None
    return request_mock


class TestApplyClientTagPolicyPreAuth:
    """Tests for ``LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth``.

    Regression coverage for the bug where ``x-litellm-tags`` header was
    invisible to ``_tag_max_budget_check`` because the merge happened
    post-auth in ``add_litellm_data_to_request``.
    """

    def test_merges_header_tags_into_metadata(self):
        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "tenant:acme,env:prod"})
        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert data["metadata"]["tags"] == ["tenant:acme", "env:prod"]

    def test_unions_header_tags_with_existing_metadata_tags(self):
        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "tenant:acme,env:prod"})
        data = {
            "model": "gpt-3.5-turbo",
            "metadata": {"tags": ["env:prod", "team:platform"]},
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        # Existing tags first, dedupe header tags
        assert data["metadata"]["tags"] == ["env:prod", "team:platform", "tenant:acme"]

    def test_preserves_body_tags(self):
        # Pre-auth must NOT touch body-supplied tags. _tag_max_budget_check
        # (inside common_checks) enforces per-tag budgets on whatever tags
        # it sees in request_data, including body tags. The helper only
        # adds header tags to metadata.tags.
        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "tenant:acme"})
        data = {
            "model": "gpt-3.5-turbo",
            "tags": ["root-tag"],
            "litellm_metadata": {"tags": ["litellm-meta-tag"]},
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert data["tags"] == ["root-tag"]
        # litellm_metadata is the active metadata key (it's present), so
        # header tags merge into it and union with existing tags there.
        assert data["litellm_metadata"]["tags"] == [
            "litellm-meta-tag",
            "tenant:acme",
        ]

    def test_uses_litellm_metadata_when_present(self):
        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "tenant:acme"})
        data = {
            "model": "gpt-3.5-turbo",
            "litellm_metadata": {"foo": "bar"},
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        # get_metadata_variable_name_from_kwargs returns "litellm_metadata"
        # when present, so header tags should land there to be visible to
        # _tag_max_budget_check.
        assert data["litellm_metadata"]["tags"] == ["tenant:acme"]
        assert "tags" not in data.get("metadata", {})

    def test_no_header_no_mutation(self):
        request_mock = _build_request_mock_with_headers({})
        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert "metadata" not in data or "tags" not in data["metadata"]

    def test_string_metadata_tags_survive_header_merge(self):
        # metadata can arrive as a JSON string (multipart/form-data, extra_body).
        # The pre-auth merge must parse it so an over-budget body tag isn't
        # silently dropped when a within-budget header tag is also present.
        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "free"})
        data = {
            "model": "gpt-3.5-turbo",
            "metadata": '{"tags": ["paid"]}',
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert isinstance(data["metadata"], dict)
        assert data["metadata"]["tags"] == ["paid", "free"]

    @pytest.mark.asyncio
    async def test_string_metadata_does_not_bypass_tag_max_budget_check(self):
        """Regression: string metadata containing an over-budget tag must not
        be silently overwritten when an x-litellm-tags header is present."""
        from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TagTable
        from litellm.proxy.auth.auth_checks import _tag_max_budget_check
        from litellm.proxy.utils import ProxyLogging

        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "free"})
        data = {
            "model": "gpt-3.5-turbo",
            "metadata": '{"tags": ["paid"]}',
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        paid_tag = LiteLLM_TagTable(
            tag_name="paid",
            spend=0.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.10),
        )

        async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
            if counter_key == "spend:tag:paid":
                return 0.50
            return fallback_spend

        with (
            patch(
                "litellm.proxy.proxy_server.get_current_spend",
                mock_get_current_spend,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
                new_callable=AsyncMock,
                return_value={"paid": paid_tag},
            ),
        ):
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await _tag_max_budget_check(
                    request_body=data,
                    prisma_client=MagicMock(),
                    user_api_key_cache=MagicMock(),
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                    valid_token=UserAPIKeyAuth(token="test-token"),
                )
            assert exc_info.value.current_cost == 0.50
            assert exc_info.value.max_budget == 0.10

    @pytest.mark.asyncio
    async def test_header_tags_visible_to_tag_max_budget_check(self):
        """End-to-end: helper + ``_tag_max_budget_check`` enforces budget on
        header-supplied tags. Without the helper, this would silently pass."""
        from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TagTable
        from litellm.proxy.auth.auth_checks import _tag_max_budget_check
        from litellm.proxy.utils import ProxyLogging

        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "tenant:acme"})
        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        tag_object = LiteLLM_TagTable(
            tag_name="tenant:acme",
            spend=0.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.10),
        )

        async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
            if counter_key == "spend:tag:tenant:acme":
                return 0.50
            return fallback_spend

        with (
            patch(
                "litellm.proxy.proxy_server.get_current_spend",
                mock_get_current_spend,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
                new_callable=AsyncMock,
                return_value={"tenant:acme": tag_object},
            ),
        ):
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await _tag_max_budget_check(
                    request_body=data,
                    prisma_client=MagicMock(),
                    user_api_key_cache=MagicMock(),
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                    valid_token=UserAPIKeyAuth(token="test-token"),
                )
            assert exc_info.value.current_cost == 0.50
            assert exc_info.value.max_budget == 0.10

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route",
        [
            "/bedrock/model/us.anthropic.claude-sonnet-4-6/invoke",
            "/v1/messages",
        ],
    )
    async def test_header_tags_visible_to_tag_max_budget_check_on_metadata_route(self, route):
        """Regression: on LITELLM_METADATA_ROUTES (bedrock, /v1/messages, ...),
        common_checks pre-seeds ``litellm_metadata`` and writes key tags there
        before ``_tag_max_budget_check`` reads from the same key. The auth wrapper
        calls ``apply_client_tag_policy_pre_auth`` first, so without an earlier
        pre-seed header tags land in ``metadata`` and the budget check (now
        resolving to ``litellm_metadata``) silently ignores them. This test mirrors
        the actual auth-time call order and verifies that an over-budget
        header-supplied tag still trips ``_tag_max_budget_check``.
        """
        from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TagTable
        from litellm.proxy.auth.auth_checks import common_checks
        from litellm.proxy.utils import ProxyLogging

        request_mock = _build_request_mock_with_headers({"x-litellm-tags": "tenant:acme"})
        data = {"model": "us.anthropic.claude-sonnet-4-6"}
        valid_token = UserAPIKeyAuth(
            token="test-token",
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.pre_seed_litellm_metadata_for_route(
            request_data=data,
            route=route,
        )
        LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
            request=request_mock,
            request_data=data,
            user_api_key_dict=valid_token,
        )

        tag_object = LiteLLM_TagTable(
            tag_name="tenant:acme",
            spend=0.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.10),
        )

        async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
            if counter_key == "spend:tag:tenant:acme":
                return 0.50
            return fallback_spend

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                MagicMock(),
            ),
            patch(
                "litellm.proxy.proxy_server.get_current_spend",
                mock_get_current_spend,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
                new_callable=AsyncMock,
                return_value={"tenant:acme": tag_object},
            ),
        ):
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await common_checks(
                    request_body=data,
                    team_object=None,
                    user_object=None,
                    end_user_object=None,
                    global_proxy_spend=None,
                    general_settings={},
                    route=route,
                    llm_router=None,
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                    valid_token=valid_token,
                    request=request_mock,
                )
            assert exc_info.value.current_cost == 0.50
            assert exc_info.value.max_budget == 0.10

        assert "metadata" not in data
        assert data["litellm_metadata"]["tags"] == ["tenant:acme"]


class TestApplyKeyTagsPreAuth:
    def test_merges_key_tags_into_metadata(self):
        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"tags": ["engineering", "production"]},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert data["metadata"]["tags"] == ["engineering", "production"]

    def test_unions_key_tags_with_existing_request_tags(self):
        data = {
            "model": "gpt-3.5-turbo",
            "metadata": {"tags": ["request-tag"]},
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"tags": ["key-tag", "request-tag"]},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        # request-tag deduplicated; key-tag appended
        assert data["metadata"]["tags"] == ["request-tag", "key-tag"]

    def test_no_key_tags_no_mutation(self):
        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert "metadata" not in data or "tags" not in data.get("metadata", {})

    def test_empty_key_metadata_no_mutation(self):
        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert "metadata" not in data

    def test_uses_litellm_metadata_when_present(self):
        data = {
            "model": "gpt-3.5-turbo",
            "litellm_metadata": {"foo": "bar"},
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"tags": ["key-tag"]},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert data["litellm_metadata"]["tags"] == ["key-tag"]
        assert "tags" not in data.get("metadata", {})

    def test_string_metadata_parsed_before_merge(self):
        data = {
            "model": "gpt-3.5-turbo",
            "metadata": '{"tags": ["existing"]}',
        }
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"tags": ["key-tag"]},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        assert isinstance(data["metadata"], dict)
        assert data["metadata"]["tags"] == ["existing", "key-tag"]

    @pytest.mark.asyncio
    async def test_key_tags_visible_to_tag_max_budget_check(self):
        from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TagTable
        from litellm.proxy.auth.auth_checks import _tag_max_budget_check
        from litellm.proxy.utils import ProxyLogging

        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"tags": ["engineering"]},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        tag_object = LiteLLM_TagTable(
            tag_name="engineering",
            spend=0.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.10),
        )

        async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
            if counter_key == "spend:tag:engineering":
                return 0.50
            return fallback_spend

        with (
            patch(
                "litellm.proxy.proxy_server.get_current_spend",
                mock_get_current_spend,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
                new_callable=AsyncMock,
                return_value={"engineering": tag_object},
            ),
        ):
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await _tag_max_budget_check(
                    request_body=data,
                    prisma_client=MagicMock(),
                    user_api_key_cache=MagicMock(),
                    proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                    valid_token=UserAPIKeyAuth(token="test-token"),
                )
            assert exc_info.value.current_cost == 0.50
            assert exc_info.value.max_budget == 0.10

    @pytest.mark.asyncio
    async def test_key_tags_within_budget_passes_check(self):
        from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TagTable
        from litellm.proxy.auth.auth_checks import _tag_max_budget_check
        from litellm.proxy.utils import ProxyLogging

        data = {"model": "gpt-3.5-turbo"}
        user_api_key_dict = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={"tags": ["engineering"]},
            team_metadata={},
        )

        LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
            request_data=data,
            user_api_key_dict=user_api_key_dict,
        )

        tag_object = LiteLLM_TagTable(
            tag_name="engineering",
            spend=0.05,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.10),
        )

        async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
            if counter_key == "spend:tag:engineering":
                return 0.05
            return fallback_spend

        with (
            patch(
                "litellm.proxy.proxy_server.get_current_spend",
                mock_get_current_spend,
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
                new_callable=AsyncMock,
                return_value={"engineering": tag_object},
            ),
        ):
            await _tag_max_budget_check(
                request_body=data,
                prisma_client=MagicMock(),
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                valid_token=UserAPIKeyAuth(token="test-token"),
            )


# ============================================================================
# Tests for #27516: provider hint resolution from deployment when the
# user-facing model name has no provider prefix.
# ============================================================================


def test_resolve_provider_from_deployment_uses_litellm_params_model():
    """When custom_llm_provider is unset, fall back to the prefix of model."""
    router = route_entry_points_to_stubs(MagicMock())
    deployment = MagicMock()
    deployment.litellm_params.model = "bedrock/us.anthropic.claude-sonnet-4-6"
    deployment.litellm_params.custom_llm_provider = None
    router.get_deployment_by_model_group_name.return_value = deployment

    assert _resolve_provider_from_deployment(router, "claude-sonnet-4.6") == "bedrock"


def test_resolve_provider_from_deployment_prefers_custom_llm_provider():
    """Explicit custom_llm_provider on the deployment wins over model prefix."""
    router = route_entry_points_to_stubs(MagicMock())
    deployment = MagicMock()
    deployment.litellm_params.model = "us.anthropic.claude-sonnet-4-6"
    deployment.litellm_params.custom_llm_provider = "bedrock"
    router.get_deployment_by_model_group_name.return_value = deployment

    assert _resolve_provider_from_deployment(router, "claude-sonnet-4.6") == "bedrock"


def test_resolve_provider_from_deployment_no_match():
    """No deployment for the model group -> None."""
    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment_by_model_group_name.return_value = None
    assert _resolve_provider_from_deployment(router, "unknown-model") is None


def test_resolve_provider_from_deployment_router_raises():
    """Router exceptions must not propagate — fall back to None."""
    router = route_entry_points_to_stubs(MagicMock())
    router.get_deployment_by_model_group_name.side_effect = RuntimeError("boom")
    assert _resolve_provider_from_deployment(router, "claude-sonnet-4.6") is None


def test_resolve_provider_from_deployment_falls_back_to_pre_alias():
    """If post-alias lookup fails, the pre-alias name is also tried."""
    router = route_entry_points_to_stubs(MagicMock())
    deployment = MagicMock()
    deployment.litellm_params.model = "bedrock/anthropic.claude-sonnet-4-6"
    deployment.litellm_params.custom_llm_provider = None

    def lookup(model_group_name):
        if model_group_name == "pre-alias-name":
            return deployment
        return None

    router.get_deployment_by_model_group_name.side_effect = lookup

    result = _resolve_provider_from_deployment(router, "post-alias-name", pre_alias_model_name="pre-alias-name")
    assert result == "bedrock"


def test_apply_overrides_multi_provider_default_picks_correct_provider(
    setup_test_credentials,
):
    """
    Regression for #27516: when defaultconfig has multiple providers and the
    request model has no '/' prefix, the deployment's custom_llm_provider must
    drive provider matching instead of falling through to dict insertion order.
    """
    litellm.credential_list.append(
        CredentialItem(
            credential_name="bedrock-team-1",
            credential_info={},
            credential_values={"api_key": "ABSK-bedrock-key-for-team-1"},
        )
    )
    litellm.credential_list.append(
        CredentialItem(
            credential_name="gemini-team-1",
            credential_info={},
            credential_values={"api_key": "gemini-key-for-team-1"},
        )
    )

    data = {"model": "claude-sonnet-4.6"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "defaultconfig": {
                    # gemini comes first in insertion order — the bug picked it.
                    "gemini": {"litellm_credentials": "gemini-team-1"},
                    "bedrock": {"litellm_credentials": "bedrock-team-1"},
                }
            }
        },
    )

    router = route_entry_points_to_stubs(MagicMock())
    deployment = MagicMock()
    deployment.litellm_params.model = "us.anthropic.claude-sonnet-4-6"
    deployment.litellm_params.custom_llm_provider = "bedrock"
    router.get_deployment_by_model_group_name.return_value = deployment

    _apply_credential_overrides_from_model_config(
        data=data,
        user_api_key_dict=user_api_key_dict,
        llm_router=router,
    )
    assert data["api_key"] == "ABSK-bedrock-key-for-team-1"


def test_apply_overrides_no_router_keeps_legacy_behaviour(setup_test_credentials):
    """
    Without a router, the function still works for the single-provider case
    (the historical behaviour). Multi-provider configs with no '/' prefix
    keep the legacy first-entry behaviour because there is no way to
    disambiguate — this preserves backwards compatibility.
    """
    data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={"model_config": {"defaultconfig": {"azure": {"litellm_credentials": "hotel-azure-eastus"}}}},
    )
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict, llm_router=None)
    assert data["api_base"] == "https://hotel-eastus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-eastus"


def test_apply_overrides_provider_prefix_in_model_skips_router_lookup(
    setup_test_credentials,
):
    """
    When the request model already has a 'provider/...' prefix, the router
    lookup must be skipped — the explicit prefix is authoritative.
    """
    data = {"model": "azure/gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key",
        team_metadata={
            "model_config": {
                "defaultconfig": {
                    "azure": {"litellm_credentials": "hotel-azure-eastus"},
                    "bedrock": {"litellm_credentials": "hotel-rec-azure"},
                }
            }
        },
    )

    router = route_entry_points_to_stubs(MagicMock())
    _apply_credential_overrides_from_model_config(data=data, user_api_key_dict=user_api_key_dict, llm_router=router)
    assert data["api_base"] == "https://hotel-eastus.openai.azure.com/"
    assert data["api_key"] == "key-hotel-eastus"
    router.get_deployment_by_model_group_name.assert_not_called()


def _make_request_mock(path: str, headers: dict) -> MagicMock:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = path
    request_mock.url.__str__.return_value = f"http://localhost{path}"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = headers
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    return request_mock


_TRACEPARENT: Final = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"


@pytest.mark.parametrize(
    ("extra_headers", "forwarded"),
    (
        ("X-Foo: bar", "X-Foo: bar"),
        (["X-Foo: bar"], ["X-Foo: bar"]),
        (None, {"traceparent": _TRACEPARENT}),
        ({"X-Kept": "yes"}, {"X-Kept": "yes", "traceparent": _TRACEPARENT}),
        ({"traceparent": "caller-set"}, {"traceparent": "caller-set"}),
    ),
    ids=("string", "list", "null", "object", "caller_traceparent"),
)
def test_traceparent_forwarding_leaves_non_object_extra_headers_for_the_endpoint_to_check(
    extra_headers: object, forwarded: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "forward_traceparent_to_llm_provider", True)
    data: Final = {"model": "decider", "extra_headers": extra_headers}

    with patch("litellm.proxy.proxy_server.open_telemetry_logger", MagicMock()):
        _add_otel_traceparent_to_data(data, request=_make_request_mock("/v1/decisions", {"traceparent": _TRACEPARENT}))

    assert data["extra_headers"] == forwarded


@pytest.mark.parametrize("extra_headers", ({}, {"X-Kept": "yes"}), ids=("empty_object", "object"))
def test_forwarded_traceparent_shows_in_the_logged_request_body(
    extra_headers: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    monkeypatch.setattr(litellm, "forward_traceparent_to_llm_provider", True)
    data: Final = {"model": "decider", "extra_headers": extra_headers, "proxy_server_request": {"body": None}}
    refresh_proxy_server_request_body_snapshot(data)

    with patch("litellm.proxy.proxy_server.open_telemetry_logger", MagicMock()):
        _add_otel_traceparent_to_data(data, request=_make_request_mock("/v1/decisions", {"traceparent": _TRACEPARENT}))

    assert data["proxy_server_request"]["body"]["extra_headers"]["traceparent"] == _TRACEPARENT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_agent, request_drop_params, operator_settings, expected_drop_params",
    [
        ("claude-cli/2.0.69 (external, cli)", None, {}, True),
        ("claude-cli/1.0.44 (external, sdk-py)", None, {}, True),
        ("claude-cli/2.0.69 (external, cli)", False, {}, False),
        ("claude-cli/2.0.69 (external, cli)", None, {"drop_params": False}, None),
        ("claude-cli/2.0.69 (external, cli)", None, {"drop_params": True}, True),
        ("claude-cli/2.0.69 (external, cli)", None, {"drop_params": None}, True),
        ("claude-cli/2.0.69 (external, cli)", None, {"drop_params": "false"}, None),
        ("claude-cli/2.0.69 (external, cli)", None, {"drop_params": "maybe"}, True),
        ("codex_cli_rs/0.144.5 (Mac OS 26.4.0; arm64) WezTerm", None, {}, True),
        ("codex_exec/0.144.5 (Mac OS 26.4.0; arm64) WarpTerminal (codex_exec; 0.144.5)", None, {}, True),
        ("codex_vscode/0.144.5 (Mac OS 26.4.0; arm64) vscode/1.104.1", None, {}, True),
        ("codex_exec/0.144.5 (Mac OS 26.4.0; arm64)", False, {}, False),
        ("codex_exec/0.144.5 (Mac OS 26.4.0; arm64)", None, {"drop_params": False}, None),
        ("codex_exec/0.144.5 (Mac OS 26.4.0; arm64)", None, {"drop_params": True}, True),
        ("codex_exec/0.144.5 (Mac OS 26.4.0; arm64)", None, {"drop_params": " False "}, None),
        ("codex_exec/0.144.5 (Mac OS 26.4.0; arm64)", None, {"drop_params": "true"}, True),
        ("GitHubCopilotChat/0.74.0", None, {}, True),
        ("GitHubCopilotChat/0.74.0", False, {}, False),
        ("GitHubCopilotChat/0.74.0", None, {"drop_params": False}, None),
        ("GitHubCopilotChat/0.74.0", None, {"drop_params": True}, True),
        ("relay/1.0 (forwarding GitHubCopilotChat/0.74.0)", None, {}, None),
        ("opencode/latest/2.4.4/cli", None, {}, True),
        ("opencode/latest/2.4.4/cli", None, {"best_effort": False}, None),
        ("opencode/1.19.6 ai-sdk/provider-utils/4.0.23 runtime/bun/1.4.4", None, {}, True),
        ("opencode/latest/2.4.4/cli", False, {}, False),
        ("opencode/latest/2.4.4/cli", None, {"drop_params": False}, None),
        ("opencode/latest/2.4.4/cli", None, {"drop_params": True}, True),
        ("relay/1.0 (forwarding opencode/latest/2.4.4/cli)", None, {}, None),
        ("PostmanRuntime/7.53.0", None, {}, None),
        (None, None, {}, None),
    ],
)
async def test_add_litellm_data_to_request_agentic_cli_drop_params(
    user_agent, request_drop_params, operator_settings, expected_drop_params
):
    """Claude Code sends Anthropic-specific params, Codex sends service_tier,
    VS Code Copilot Chat sends cot_id on old assistant turns and opencode sends
    the model options from its config, all of which fail on
    providers that reject them, so those user agents must turn on drop_params
    automatically, without overriding an
    explicit caller value, an explicit operator-level litellm_settings value,
    or affecting other clients.
    """
    headers = {"Content-Type": "application/json"}
    if user_agent is not None:
        headers["user-agent"] = user_agent
    request_mock = _make_request_mock("/v1/messages", headers)

    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    if request_drop_params is not None:
        data["drop_params"] = request_drop_params

    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()
    proxy_config.update_config_state(config={"litellm_settings": operator_settings})

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=proxy_config,
        general_settings={},
        version="test-version",
    )

    assert updated.get("drop_params") == expected_drop_params


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_merges_metadata_tags_on_responses_route():
    """Regression for #31584: user-supplied metadata.tags must be merged into
    litellm_metadata.tags on /v1/responses so they reach SpendLogs.request_tags."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/responses"
    request_mock.url.__str__.return_value = "http://localhost/v1/responses"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state = MagicMock()

    data = {
        "model": "gpt-4o",
        "input": "hello",
        "metadata": {"tags": ["cost-center-1", "team-alpha"]},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "cost-center-1" in updated["litellm_metadata"]["tags"]
    assert "team-alpha" in updated["litellm_metadata"]["tags"]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_unions_metadata_tags_with_header_tags_on_responses_route():
    """On /v1/responses, tags from metadata.tags AND x-litellm-tags header
    must both appear in litellm_metadata.tags."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/responses"
    request_mock.url.__str__.return_value = "http://localhost/v1/responses"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {
        "Content-Type": "application/json",
        "x-litellm-tags": "header-tag",
    }
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    request_mock.state = MagicMock()

    data = {
        "model": "gpt-4o",
        "input": "hello",
        "metadata": {"tags": ["body-tag"]},
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={},
        team_metadata={},
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    tags = updated["litellm_metadata"]["tags"]
    assert "header-tag" in tags
    assert "body-tag" in tags


def _make_chat_request_mock() -> MagicMock:
    return _make_request_mock("/v1/chat/completions", {"Content-Type": "application/json"})


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_clobbers_caller_supplied_user(monkeypatch):
    """The flag exists so providers can ban by a tamper-proof id; a caller-chosen
    `user` must never survive, and the raw sk- key must never be forwarded."""
    from litellm.proxy._types import hash_token

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    raw_key = "sk-overwrite-user-test-1234"
    user_api_key_dict = UserAPIKeyAuth(api_key=raw_key)
    user_api_key_dict.via_virtual_key = True
    data = {"model": "gpt-4o", "user": "attacker-chosen-id"}

    updated_data = await add_litellm_data_to_request(
        data=data,
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == hash_token(raw_key)
    assert updated_data["user"] != "attacker-chosen-id"
    assert raw_key not in updated_data["user"]


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_sets_user_when_absent(monkeypatch):
    from litellm.proxy._types import hash_token

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    raw_key = "sk-overwrite-user-test-5678"
    user_api_key_dict = UserAPIKeyAuth(api_key=raw_key)
    user_api_key_dict.via_virtual_key = True
    data = {"model": "gpt-4o"}

    updated_data = await add_litellm_data_to_request(
        data=data,
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == hash_token(raw_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/v1/messages", "/claude_code_gateway/v1/messages"))
@pytest.mark.parametrize(
    ("stamp", "metadata"),
    (
        (True, {}),
        (True, {"metadata": {"user_id": "caller-id"}}),
        (False, {"metadata": {"user_id": "caller-id"}}),
    ),
)
async def test_overwrite_user_with_key_hash_on_messages(
    monkeypatch: pytest.MonkeyPatch, path: str, stamp: bool, metadata: Mapping[str, object]
) -> None:
    from litellm.proxy._types import hash_token

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", stamp)
    key_hash: Final = hash_token("proxy-key")
    auth: Final = UserAPIKeyAuth(api_key=key_hash).model_copy(update={"via_virtual_key": True})
    updated_data: Final = await add_litellm_data_to_request(
        data={"model": "messages-model", **metadata},
        request=_make_request_mock(path, {"Content-Type": "application/json"}),
        user_api_key_dict=auth,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
        route_type="anthropic_messages",
    )

    assert updated_data["metadata"] == {"user_id": key_hash if stamp else "caller-id"}


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge", ("chat", "responses"))
@pytest.mark.parametrize("explicit_cache_key", (None, "explicit-cache"))
async def test_messages_key_hash_preserves_bridge_cache_hint(
    monkeypatch: pytest.MonkeyPatch, bridge: str, explicit_cache_key: str | None
) -> None:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler
    from litellm.llms.anthropic.messages.responses_adapters.handler import _build_responses_kwargs
    from litellm.llms.anthropic.messages.utils import messages_key_hash_stamp
    from litellm.proxy._types import hash_token

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)
    key_hash: Final = hash_token("proxy-key")
    auth: Final = UserAPIKeyAuth(api_key=key_hash).model_copy(update={"via_virtual_key": True})
    model: Final = "openai/gpt-5.5"
    messages: Final = [{"role": "user", "content": "Hello"}]
    data: Final = {
        "model": model,
        "metadata": {"user_id": json.dumps({"user_id": "caller", "session_id": "caller-session"})},
        **({"prompt_cache_key": explicit_cache_key} if explicit_cache_key is not None else {}),
    }
    request: Final = _make_request_mock("/v1/messages", {"Content-Type": "application/json"})
    updated: Final = await add_litellm_data_to_request(
        data=data,
        request=request,
        user_api_key_dict=auth,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
        route_type="anthropic_messages",
    )
    kwargs: Final = {
        **{key: value for key, value in updated.items() if key not in {"model", "metadata"}},
        "custom_llm_provider": "openai",
    }
    with messages_key_hash_stamp(request.state.litellm_messages_key_hash_stamp):
        if bridge == "chat":
            outbound, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
                model=model, messages=messages, max_tokens=128, metadata=updated["metadata"], extra_kwargs=kwargs
            )
        else:
            outbound = _build_responses_kwargs(
                model=model, messages=messages, max_tokens=128, metadata=updated["metadata"], extra_kwargs=kwargs
            )
    assert (outbound["user"], outbound.get("prompt_cache_key")) == (key_hash, explicit_cache_key or "caller-session")


def test_chat_bridge_extra_body_user_cannot_replace_the_key_hash() -> None:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler
    from litellm.llms.anthropic.messages.utils import MessagesKeyHashStamp, messages_key_hash_stamp

    with messages_key_hash_stamp(MessagesKeyHashStamp("authenticated-id", None)):
        outbound, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            model="openai/gpt-5.5",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=128,
            metadata={"user_id": "authenticated-id"},
            extra_kwargs={
                "custom_llm_provider": "openai",
                "extra_body": {"user": "caller-id", "top_k": 3},
                "additional_drop_params": ["user", "top_p"],
            },
        )

    assert (outbound["user"], outbound["extra_body"], outbound["additional_drop_params"]) == (
        "authenticated-id",
        {"user": "authenticated-id", "top_k": 3},
        ["top_p"],
    )


@pytest.mark.asyncio
async def test_stamped_messages_keep_private_fields_out_of_proxy_request_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import hash_token
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)
    auth: Final = UserAPIKeyAuth(api_key=hash_token("proxy-key")).model_copy(update={"via_virtual_key": True})
    data: Final = await add_litellm_data_to_request(
        data={
            "model": "openai/gpt-5.5",
            "metadata": {"user_id": json.dumps({"session_id": "caller-session"})},
        },
        request=_make_request_mock("/v1/messages", {"Content-Type": "application/json"}),
        user_api_key_dict=auth,
        proxy_config=MagicMock(),
        general_settings={},
        route_type="anthropic_messages",
    )
    refresh_proxy_server_request_body_snapshot(data, guardrails_applied=True)

    private_fields: Final = {"_litellm_messages_prompt_cache_key_hint", "_litellm_messages_key_hash_stamp"}
    assert private_fields.isdisjoint(data)
    assert private_fields.isdisjoint(data["proxy_server_request"]["body"])


@pytest.mark.parametrize(
    "dropped", ("metadata", "extra_body", "metadata.user_id", "extra_body.metadata", "extra_body.metadata.user_id")
)
def test_converse_claude_stamp_survives_additional_drop_params(dropped: str) -> None:
    from litellm.llms.anthropic.messages.adapters.handler import LiteLLMMessagesToCompletionTransformationHandler
    from litellm.llms.anthropic.messages.utils import MessagesKeyHashStamp, messages_key_hash_stamp

    with messages_key_hash_stamp(MessagesKeyHashStamp("authenticated-id", None)):
        outbound, _ = LiteLLMMessagesToCompletionTransformationHandler._prepare_completion_kwargs(
            model="bedrock/converse/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=128,
            metadata={"user_id": "authenticated-id"},
            extra_kwargs={
                "custom_llm_provider": "bedrock",
                "extra_body": {"metadata": {"user_id": "caller-id", "trace": "caller"}, "top_k": 3},
                "additional_drop_params": [dropped, "top_p"],
            },
        )

    assert (outbound["extra_body"], outbound["additional_drop_params"]) == (
        {
            "metadata": {
                "user_id": "authenticated-id",
                **({"trace": "caller"} if dropped.endswith(".user_id") else {}),
            },
            **({} if dropped == "extra_body" else {"top_k": 3}),
        },
        ["top_p"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "stamp", "expected_user"),
    (
        ("/v1/messages", True, "hash"),
        ("/claude_code_gateway/v1/messages", True, "hash"),
        ("/v1/messages", False, "extra-body-caller"),
        ("/v1/chat/completions", True, "extra-body-caller"),
    ),
)
@pytest.mark.parametrize("opaque_profile", (False, True))
async def test_converse_claude_stamps_only_authenticated_messages(
    monkeypatch: pytest.MonkeyPatch, path: str, stamp: bool, expected_user: str, opaque_profile: bool
) -> None:
    from litellm.llms.anthropic.messages.utils import messages_key_hash_stamp
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy._types import hash_token

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", stamp)
    key_hash: Final = hash_token("proxy-key")
    auth: Final = UserAPIKeyAuth(api_key=key_hash).model_copy(update={"via_virtual_key": True})
    chat: Final = path == "/v1/chat/completions"
    proxy_request: Final = _make_request_mock(path, {"Content-Type": "application/json"})
    proxy_request.state.litellm_messages_key_hash_stamp = None
    base_model: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    model: Final = (
        "arn:aws:bedrock:us-west-2:000000000000:application-inference-profile/example" if opaque_profile else base_model
    )
    data: Final = await add_litellm_data_to_request(
        data={
            "model": f"bedrock/converse/{model}",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 128,
            "drop_params": True,
            "aws_access_key_id": "qa-access",
            "aws_secret_access_key": "qa-secret",
            "aws_region_name": "us-west-2",
            "metadata": {"user_id": "messages-caller"},
            "extra_body": {"metadata": {"user_id": "extra-body-caller"}, "top_k": 3},
            **({"model_info": {"base_model": f"bedrock/{base_model}"}} if opaque_profile else {}),
        },
        request=proxy_request,
        user_api_key_dict=auth,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
        route_type="acompletion" if chat else "anthropic_messages",
    )
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport()) as client, respx.mock as aws:
        converse: Final = aws.post(url__regex=r"/converse$").respond(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
        request: Final = litellm.acompletion if chat else litellm.anthropic_messages
        with messages_key_hash_stamp(getattr(proxy_request.state, "litellm_messages_key_hash_stamp", None)):
            await request(**data, client=AsyncHTTPHandler(client=client))

    body: Final = json.loads(converse.calls.last.request.content)
    assert body["additionalModelRequestFields"] == {
        "metadata": {"user_id": key_hash if expected_user == "hash" else expected_user},
        "top_k": 3,
    }


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_disabled_preserves_caller_user():
    assert litellm.overwrite_user_with_key_hash is False

    user_api_key_dict = UserAPIKeyAuth(api_key="sk-overwrite-user-test-9999")
    user_api_key_dict.via_virtual_key = True
    data = {"model": "gpt-4o", "user": "caller-chosen-id"}

    updated_data = await add_litellm_data_to_request(
        data=data,
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == "caller-chosen-id"


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_skips_custom_auth_credential(monkeypatch):
    """Custom-auth credentials are not sk-prefixed or JWTs, so UserAPIKeyAuth stores
    them raw; the stamp must skip them entirely so auth material never leaks."""
    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    raw_credential = "my-custom-auth-credential-abc123"
    user_api_key_dict = UserAPIKeyAuth(api_key=raw_credential)
    assert user_api_key_dict.api_key == raw_credential

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "user": "caller-chosen-id"},
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == "caller-chosen-id"


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_skips_jwt_auth(monkeypatch):
    """A hashed JWT rotates on every token re-issue, so it is useless as a stable
    ban id; JWT-authenticated requests are not stamped."""
    from litellm.proxy._types import hash_token

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    hashed_jwt = f"hashed-jwt-{hash_token('some-jwt-token')}"
    user_api_key_dict = UserAPIKeyAuth(api_key=hashed_jwt)

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "user": "caller-chosen-id"},
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == "caller-chosen-id"


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_skips_hex_shaped_custom_credential(monkeypatch):
    """A custom-auth credential that happens to be 64 hex chars is indistinguishable
    from a key hash by shape alone; only the server-set via_virtual_key marker may
    authorize stamping, so this raw credential must never be forwarded."""
    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    hex_shaped_credential = "a" * 64
    user_api_key_dict = UserAPIKeyAuth(api_key=hex_shaped_credential)
    assert user_api_key_dict.api_key == hex_shaped_credential
    assert user_api_key_dict.via_virtual_key is False

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "user": "caller-chosen-id"},
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == "caller-chosen-id"


def test_via_virtual_key_cannot_be_forged_from_validated_input():
    from_kwargs = UserAPIKeyAuth(api_key="b" * 64, via_virtual_key=True)
    assert from_kwargs.via_virtual_key is False

    from_dict = UserAPIKeyAuth.model_validate({"api_key": "b" * 64, "via_virtual_key": True})
    assert from_dict.via_virtual_key is False


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_stamps_master_key_alias(monkeypatch):
    """Master-key requests carry the stable alias instead of a hash (so the master
    key never propagates anywhere); the alias is the stampable id for them."""
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    user_api_key_dict = UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS)
    user_api_key_dict.via_virtual_key = True

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "user": "attacker-chosen-id"},
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == LITELLM_PROXY_MASTER_KEY_ALIAS


@pytest.mark.asyncio
async def test_overwrite_user_with_key_hash_rejects_alias_without_marker(monkeypatch):
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    monkeypatch.setattr(litellm, "overwrite_user_with_key_hash", True)

    user_api_key_dict = UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS)
    assert user_api_key_dict.via_virtual_key is False

    updated_data = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "user": "caller-chosen-id"},
        request=_make_chat_request_mock(),
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated_data["user"] == "caller-chosen-id"


def test_get_sanitized_user_information_from_key_drops_callback_config():
    """
    Regression (LIT-4306): `user_api_key_auth_metadata` lands in the
    StandardLoggingPayload every integration receives, so the per-key callback
    config (and the integration credentials inside it) must not ride along.
    Everything else - notably `priority`, which the dynamic rate limiter reads
    back off this exact field - has to survive.
    """
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test-key-hash",
        metadata={
            "logging": [
                {
                    "callback_name": "langsmith",
                    "callback_vars": {"langsmith_api_key": "litellm_enc::ciphertext"},
                }
            ],
            "callback_settings": {"callback_vars": {"langfuse_secret_key": "litellm_enc::other"}},
            "priority": "high",
        },
    )

    result = LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(user_api_key_dict=user_api_key_dict)

    auth_metadata = result["user_api_key_auth_metadata"]
    assert "logging" not in auth_metadata
    assert "callback_settings" not in auth_metadata
    assert "litellm_enc::" not in json.dumps(auth_metadata)
    assert auth_metadata["priority"] == "high"
    # UserAPIKeyAuth is the live auth object; the per-key callbacks are resolved
    # from it during pre-call, so it must not be mutated by building the log view
    assert "logging" in (user_api_key_dict.metadata or {})


def test_team_alias_targeting_deleted_team_deployment_keeps_requested_model(monkeypatch):
    """
    Regression: a team's model_aliases can point at the internal routing key
    (model_name_{team_id}_{uuid}) of a team deployment that was since deleted,
    e.g. after an admin replaces per-team duplicates with one gateway-level
    model. Rewriting to the dead internal name made every request fail with
    "no healthy deployments for model_name_..." even though the requested
    public name resolves at the gateway level. The rewrite must be skipped
    when the alias target has no live deployment.
    """
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils
    from litellm.proxy.litellm_pre_call_utils import _update_model_if_team_alias_exists

    monkeypatch.delenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", raising=False)
    pre_call_utils._ENABLE_TEAM_STALE_ALIAS_BYPASS = None

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.model_name_to_deployment_indices = {"gpt-4": [0]}
    mock_router.team_model_to_deployment_indices = {}

    test_data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_key",
        team_id="team-1",
        team_model_aliases={"gpt-4": "model_name_team-1_dead-uuid"},
    )

    with patch("litellm.proxy.proxy_server.llm_router", mock_router):
        _update_model_if_team_alias_exists(data=test_data, user_api_key_dict=user_api_key_dict)

    assert test_data.get("model") == "gpt-4"


def test_team_alias_targeting_live_team_deployment_still_rewrites(monkeypatch):
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils
    from litellm.proxy.litellm_pre_call_utils import _update_model_if_team_alias_exists

    monkeypatch.delenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", raising=False)
    pre_call_utils._ENABLE_TEAM_STALE_ALIAS_BYPASS = None

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.model_name_to_deployment_indices = {"model_name_team-1_live-uuid": [0]}
    mock_router.team_model_to_deployment_indices = {}

    test_data = {"model": "gpt-4"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_key",
        team_id="team-1",
        team_model_aliases={"gpt-4": "model_name_team-1_live-uuid"},
    )

    with patch("litellm.proxy.proxy_server.llm_router", mock_router):
        _update_model_if_team_alias_exists(data=test_data, user_api_key_dict=user_api_key_dict)

    assert test_data.get("model") == "model_name_team-1_live-uuid"


def test_team_alias_rewrites_the_native_advisor_tool_model_and_no_other_tool():
    from litellm.proxy.litellm_pre_call_utils import _update_advisor_models_if_team_alias_exists

    advisor_tool: Final = {"type": "advisor_20260301", "name": "advisor", "model": "team-alias"}
    other_tool: Final = {"type": "custom", "name": "lookup", "model": "team-alias"}
    test_data: Final = {"model": "claude-sonnet-5", "tools": [advisor_tool, other_tool]}
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test_key", team_id="team-1", team_model_aliases={"team-alias": "shared-advisor"}
    )

    with patch("litellm.proxy.proxy_server.llm_router", None):
        _update_advisor_models_if_team_alias_exists(data=test_data, user_api_key_dict=user_api_key_dict)

    assert test_data["tools"] == [{**advisor_tool, "model": "shared-advisor"}, other_tool]


def test_warn_stale_team_alias_once_logs_once_per_key(monkeypatch):
    from collections import OrderedDict

    import litellm.proxy.litellm_pre_call_utils as pre_call_utils

    monkeypatch.setattr(pre_call_utils, "_STALE_TEAM_ALIAS_WARNING_KEYS", OrderedDict())

    with patch.object(pre_call_utils.verbose_proxy_logger, "warning") as mock_warning:
        pre_call_utils._warn_stale_team_alias_once("team-1:gpt-4", "stale alias %s", "gpt-4")
        pre_call_utils._warn_stale_team_alias_once("team-1:gpt-4", "stale alias %s", "gpt-4")

    assert mock_warning.call_count == 1


def test_warn_stale_team_alias_once_evicts_oldest_key_beyond_cap(monkeypatch):
    from collections import OrderedDict

    import litellm.proxy.litellm_pre_call_utils as pre_call_utils

    monkeypatch.setattr(pre_call_utils, "_STALE_TEAM_ALIAS_WARNING_KEYS", OrderedDict())
    monkeypatch.setattr(pre_call_utils, "_MAX_STALE_ALIAS_WARNING_KEYS", 2)

    with patch.object(pre_call_utils.verbose_proxy_logger, "warning"):
        pre_call_utils._warn_stale_team_alias_once("key-1", "stale alias")
        pre_call_utils._warn_stale_team_alias_once("key-2", "stale alias")
        pre_call_utils._warn_stale_team_alias_once("key-3", "stale alias")

    assert list(pre_call_utils._STALE_TEAM_ALIAS_WARNING_KEYS) == ["key-2", "key-3"]


_OAUTH_TOKEN = "Bearer sk-ant-oat01-regression-token-lit5108"


def _all_header_dicts(data: dict, metadata_variable_name: str) -> list[dict]:
    metadata = data.get(metadata_variable_name) or {}
    proxy_server_request = data["proxy_server_request"]
    body = proxy_server_request["body"]
    return [
        metadata.get("headers") or {},
        (metadata.get("requester_metadata") or {}).get("headers") or {},
        proxy_server_request["headers"],
        (body.get(metadata_variable_name) or {}).get("headers") or {},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, metadata_variable_name",
    [
        ("/v1/messages", "litellm_metadata"),
        ("/v1/chat/completions", "metadata"),
    ],
)
async def test_add_litellm_data_to_request_redacts_oauth_header_from_logging_copies(path, metadata_variable_name):
    """The Anthropic subscription token is forwarded upstream but never handed to logging."""
    request_mock = _make_request_mock(
        path,
        {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "Authorization": _OAUTH_TOKEN,
            "x-litellm-api-key": "Bearer sk-virtual-key",
        },
    )

    updated = await add_litellm_data_to_request(
        data={"model": "anthropic-claude", "messages": [{"role": "user", "content": "hello"}]},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"forward_client_headers_to_llm_api": True},
        version="test-version",
    )

    for header_dict in _all_header_dicts(updated, metadata_variable_name):
        assert header_dict.get("Authorization") != _OAUTH_TOKEN
        assert "sk-ant-oat01" not in json.dumps(header_dict)

    assert "sk-ant-oat01" not in json.dumps(updated["proxy_server_request"], default=repr)

    assert updated["proxy_server_request"]["headers"] is updated[metadata_variable_name]["headers"]

    from litellm.litellm_core_utils.get_provider_specific_headers import (
        ProviderSpecificHeaderUtils,
    )

    assert (
        ProviderSpecificHeaderUtils.get_provider_specific_headers(
            model="claude-sonnet-5-5",
            provider_specific_header=updated["provider_specific_header"],
            custom_llm_provider="anthropic",
        )["Authorization"]
        == _OAUTH_TOKEN
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, metadata_variable_name",
    [
        ("/v1/messages", "litellm_metadata"),
        ("/v1/chat/completions", "metadata"),
    ],
)
async def test_add_litellm_data_to_request_stamps_used_client_oauth_token(path, metadata_variable_name):
    """A seat-billed request and a configured-key request must land in spend logs differing on exactly
    the credential flag, and the flag must never carry the token itself."""

    async def metadata_for(client_headers: dict) -> dict:
        request_mock = _make_request_mock(path, {"Content-Type": "application/json", **client_headers})
        updated = await add_litellm_data_to_request(
            data={
                "model": "anthropic-claude",
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"used_client_oauth_token": True, "claude_subscription_usage": {"is_overage": False}},
                "litellm_metadata": {
                    "used_client_oauth_token": True,
                    "claude_subscription_usage": {"is_overage": False},
                },
            },
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={"forward_client_headers_to_llm_api": True},
            version="test-version",
        )
        other_metadata = "metadata" if metadata_variable_name == "litellm_metadata" else "litellm_metadata"
        assert "used_client_oauth_token" not in updated.get(other_metadata, {})
        assert "claude_subscription_usage" not in updated.get(other_metadata, {})
        assert "claude_subscription_usage" not in updated[metadata_variable_name]
        return updated[metadata_variable_name]

    def spend_log_row_metadata(request_metadata: dict) -> dict:
        row = get_logging_payload(
            kwargs={
                "model": "claude-sonnet-5",
                "custom_llm_provider": "anthropic",
                "litellm_params": {"metadata": request_metadata},
            },
            response_obj={},
            start_time=datetime.now(timezone.utc),
            end_time=datetime.now(timezone.utc),
        )
        return json.loads(row["metadata"])

    seat_row = spend_log_row_metadata(
        await metadata_for({"Authorization": _OAUTH_TOKEN, "x-litellm-api-key": "Bearer sk-virtual-key"})
    )
    key_row = spend_log_row_metadata(await metadata_for({"Authorization": "Bearer sk-virtual-key"}))

    assert seat_row["used_client_oauth_token"] is True
    assert key_row["used_client_oauth_token"] is False
    differing_keys = {key for key in seat_row.keys() | key_row.keys() if seat_row.get(key) != key_row.get(key)}
    assert differing_keys == {"used_client_oauth_token"}
    assert "sk-ant-oat01" not in json.dumps(seat_row, default=repr)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_keeps_every_forwarded_credential_out_of_logging_copies():
    """Credentials kept for transport must not survive anywhere under proxy_server_request."""
    secrets = {
        "x-api-key": "sk-byok-provider-key-lit5108",
        "cookie": "litellm_jwt=session-token-lit5108",
        "proxy-authorization": "Bearer proxy-token-lit5108",
    }
    request_mock = _make_request_mock(
        "/v1/chat/completions",
        {
            "Content-Type": "application/json",
            "x-litellm-api-key": "Bearer sk-virtual-key",
            **secrets,
        },
    )

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={
            "forward_llm_provider_auth_headers": True,
            "forward_client_headers_to_llm_api": True,
        },
        version="test-version",
    )

    assert updated["api_key"] == secrets["x-api-key"]
    assert updated["headers"]["x-api-key"] == secrets["x-api-key"]

    logged = json.dumps(updated["proxy_server_request"], default=repr)
    for value in secrets.values():
        assert value not in logged


_SERVICE_ACCOUNT_TOKEN_REFERENCE: Final = "oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_refuses_a_forwarded_x_api_key_holding_an_oidc_reference():
    """A forwarded provider key lands in api_key after auth, so the body check cannot see it and a client could get
    the proxy to read its own service account token for the call."""
    from fastapi import HTTPException

    request_mock = _make_request_mock(
        "/v1/messages",
        {
            "Content-Type": "application/json",
            "x-litellm-api-key": "Bearer sk-virtual-key",
            "x-api-key": _SERVICE_ACCOUNT_TOKEN_REFERENCE,
        },
    )

    with pytest.raises(HTTPException) as exc_info:
        await add_litellm_data_to_request(
            data={"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "hello"}]},
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={"forward_llm_provider_auth_headers": True},
            version="test-version",
        )

    assert exc_info.value.status_code == 400
    assert "api_key holds an oidc/ secret reference" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_refuses_a_model_config_credential_holding_an_oidc_reference(monkeypatch):
    """Team and project metadata are written by non-admins, so a model_config naming a credential whose api_key is an
    oidc/ reference must not get that reference resolved for a deployment the team controls."""
    from fastapi import HTTPException

    monkeypatch.setattr(litellm, "enable_model_config_credential_overrides", True)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="admin-oidc",
                credential_info={},
                credential_values={"api_key": _SERVICE_ACCOUNT_TOKEN_REFERENCE},
            )
        ],
    )
    team_key: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        team_id="team-1",
        team_metadata={"model_config": {"azure/gpt-4o": {"azure": {"litellm_credentials": "admin-oidc"}}}},
    )

    with pytest.raises(HTTPException) as exc_info:
        await add_litellm_data_to_request(
            data={"model": "azure/gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            request=_make_request_mock("/v1/chat/completions", {"Content-Type": "application/json"}),
            user_api_key_dict=team_key,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    assert exc_info.value.status_code == 400
    assert "api_key holds an oidc/ secret reference" in str(exc_info.value.detail)


@pytest.mark.parametrize(
    "header, expected_redacted",
    [
        ("Authorization", True),
        ("X-Api-Key", True),
        ("x-goog-api-key", True),
        ("Ocp-Apim-Subscription-Key", True),
        ("API-Key", True),
        ("Cookie", True),
        ("Proxy-Authorization", True),
        ("X-Amz-Security-Token", True),
        ("anthropic-version", False),
        ("user-agent", False),
    ],
)
def test_redact_credential_headers_classifies_each_header(header, expected_redacted):
    from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

    headers = {header: "secret-value"}

    redacted = redact_credential_headers(headers)

    assert redacted[header] == ("***REDACTED***" if expected_redacted else "secret-value")
    assert headers[header] == "secret-value"


@pytest.mark.parametrize(
    "protocols, expected",
    [
        ("realtime, openai-insecure-api-key.{key}", "realtime, openai-insecure-api-key.***REDACTED***"),
        (
            "openai-insecure-api-key.{key},openai-beta.realtime-v1",
            "openai-insecure-api-key.***REDACTED***, openai-beta.realtime-v1",
        ),
        ("realtime,openai-beta.realtime-v1", "realtime,openai-beta.realtime-v1"),
    ],
    ids=["key-last", "key-first", "no-key"],
)
def test_redact_credential_headers_masks_an_api_key_websocket_subprotocol(protocols: str, expected: str):
    from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

    sent: Final = protocols.format(key="-".join(("sk", uuid.uuid4().hex)))

    assert redact_credential_headers({"Sec-WebSocket-Protocol": sent}) == {"Sec-WebSocket-Protocol": expected}


def test_configured_proxy_header_is_stripped_and_redacted(monkeypatch):
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import litellm_auth_header_name, redact_credential_headers

    configured = "X-Iap-Assertion"
    monkeypatch.setattr(proxy_server, "general_settings", {"litellm_key_header_name": configured})
    assertion = uuid.uuid4().hex
    auth = f"Bearer {uuid.uuid4().hex}"
    headers = Headers({configured: assertion, "X-Pass-X-Iap-Assertion": assertion, "Authorization": auth})
    selected = litellm_auth_header_name(headers, configured)

    assert selected == configured.lower()
    assert clean_headers(headers, configured, True, selected, iap_authenticated=True) == {"authorization": auth}
    assert redact_credential_headers(dict(headers)) == dict.fromkeys(headers, "***REDACTED***")


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "Bearer "], ids=["bare", "bearer"])
async def test_iap_provider_forwarding_removes_proxy_credentials(prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    proxy_credential: Final = "-".join(("sk", "ant", "oat", uuid.uuid4().hex))
    provider_credential: Final = uuid.uuid4().hex
    assertion: Final = jwt.encode({"sub": "iap-user"}, os.urandom(32), algorithm="HS256")
    monkeypatch.setattr(proxy_server, "master_key", proxy_credential)
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "headers": [
                (b"x-iap-assertion", assertion.encode()),
                (b"authorization", f"{prefix}{proxy_credential}".encode()),
                (b"x-api-key", f"{prefix}{proxy_credential}".encode()),
                (b"x-provider-control", provider_credential.encode()),
            ],
        }
    )
    request.state.iap_authenticated = True

    result: Final = await add_litellm_data_to_request(
        data={"model": "claude-sonnet-5", "messages": [{"role": "user", "content": "hello"}]},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="iap-user"),
        proxy_config=MagicMock(),
        general_settings={
            "enable_jwt_auth": True,
            "litellm_key_header_name": "x-iap-assertion",
            "forward_llm_provider_auth_headers": True,
            "forward_client_headers_to_llm_api": True,
        },
    )

    assert result["headers"] == {"x-provider-control": provider_credential}
    assert "api_key" not in result
    assert "provider_specific_header" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["api-key", "x-goog-api-key", "ocp-apim-subscription-key"])
async def test_iap_provider_auth_headers_drop_litellm_virtual_keys(
    header: str, rust_auth_stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import hash_token

    key: Final = "-".join(("sk", uuid.uuid4().hex))
    token_hash: Final = hash_token(key)
    rust_auth_stores.key.rows[token_hash] = {"token": token_hash}
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    assertion: Final = jwt.encode({"sub": "caller"}, os.urandom(32), algorithm="HS256")
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [
                (b"x-iap-assertion", assertion.encode()),
                (header.encode(), key.encode()),
                (b"x-safe", b"value"),
            ],
        }
    )
    request.state.iap_authenticated = True
    result: Final = await add_litellm_data_to_request(
        data={"model": "test-model", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
        proxy_config=MagicMock(),
        general_settings={
            "enable_jwt_auth": True,
            "litellm_key_header_name": "x-iap-assertion",
            "forward_llm_provider_auth_headers": True,
            "forward_client_headers_to_llm_api": True,
        },
    )
    assert result["headers"] == {"x-safe": "value"}
    assert header not in result["proxy_server_request"]["headers"]
    assert rust_auth_stores.key.lookups == [(token_hash, False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["anthropic", "chatgpt"])
async def test_iap_subscription_headers_block_proxy_credentials_without_forwarding_flag(
    provider: str, rust_auth_stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import hash_token

    key: Final = (
        "-".join(("sk", "ant", "oat", uuid.uuid4().hex))
        if provider == "anthropic"
        else _fake_chatgpt_oauth_token("test-account")
    )
    if provider == "anthropic":
        token_hash: Final = hash_token(key)
        rust_auth_stores.key.rows[token_hash] = {"token": token_hash}
        monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    else:
        monkeypatch.setattr(proxy_server, "master_key", key)
    assertion: Final = jwt.encode({"sub": "caller"}, os.urandom(32), algorithm="HS256")
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"x-iap-assertion", assertion.encode()), (b"authorization", f"Bearer {key}".encode())],
        }
    )
    request.state.iap_authenticated = True
    settings: Final = {"litellm_key_header_name": "x-iap-assertion"}

    result: Final = await add_litellm_data_to_request(
        data={"model": "test-model", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
        proxy_config=MagicMock(),
        general_settings=settings,
    )

    assert "provider_specific_header" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("with_iap", [False, True])
async def test_subscription_token_selection_rejects_master_key_only_with_iap(
    with_iap: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import forwarded_request_anthropic_oauth_token

    key: Final = "-".join(("sk", "ant", "oat", uuid.uuid4().hex))
    monkeypatch.setattr(proxy_server, "master_key", key)
    request: Final = Request(
        {
            "type": "http",
            "headers": [(b"x-litellm-api-key", b"separate-credential"), (b"authorization", f"Bearer {key}".encode())],
        }
    )
    request.state.iap_authenticated = with_iap

    assert await forwarded_request_anthropic_oauth_token(request, {"litellm_key_header_name": "x-litellm-api-key"}) == (
        None if with_iap else key
    )


@pytest.mark.asyncio
async def test_iap_body_provider_key_cannot_be_the_gateway_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import HTTPException

    from litellm.proxy import proxy_server

    key: Final = uuid.uuid4().hex
    monkeypatch.setattr(proxy_server, "master_key", key)
    request: Final = Request({"type": "http", "method": "POST", "headers": []})
    request.state.iap_authenticated = True
    with pytest.raises(HTTPException) as error:
        await add_litellm_data_to_request(
            data={"model": "test-model", "api_key": key},
            request=request,
            user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
            proxy_config=MagicMock(),
            general_settings={},
        )
    assert error.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("lookup_fault", [True, False], ids=["lookup-fault", "confirmed-miss"])
async def test_iap_provider_key_is_forwarded_only_after_confirmed_miss(
    lookup_fault: bool, rust_auth_stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import hash_token
    from tests.unit.proxy.rust_auth_stores import native_database_failure

    key: Final = "-".join(("sk", "ant", uuid.uuid4().hex))
    token_hash: Final = hash_token(key)
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    if lookup_fault:
        rust_auth_stores.key.rows[token_hash] = native_database_failure("unreachable")

    assertion: Final = jwt.encode({"sub": "caller"}, os.urandom(32), algorithm="HS256")
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"x-iap-assertion", assertion.encode()), (b"x-api-key", key.encode())],
        }
    )
    request.state.iap_authenticated = True
    result: Final = await add_litellm_data_to_request(
        data={"model": "claude", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
        proxy_config=MagicMock(),
        general_settings={
            "enable_jwt_auth": True,
            "litellm_key_header_name": "x-iap-assertion",
            "forward_llm_provider_auth_headers": True,
        },
    )
    assert rust_auth_stores.key.lookups == [(token_hash, False)]
    assert result.get("api_key") == (None if lookup_fault else key)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "from_body,database_configured",
    [
        pytest.param(False, False, id="header-no-database"),
        pytest.param(True, False, id="body-no-database"),
        pytest.param(False, True, id="header-database-unavailable-at-startup"),
    ],
)
async def test_iap_provider_key_with_no_database_client(
    from_body: bool, database_configured: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "database_url_configured", database_configured)
    key: Final = "-".join(("sk", "ant", uuid.uuid4().hex))
    assertion: Final = jwt.encode({"sub": "caller"}, os.urandom(32), algorithm="HS256")
    headers: Final = [(b"x-iap-assertion", assertion.encode())]
    if not from_body:
        headers.append((b"x-api-key", key.encode()))
    request: Final = Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers})
    request.state.iap_authenticated = True
    data: Final = {"model": "claude", "api_key": key} if from_body else {"model": "claude"}

    result: Final = await add_litellm_data_to_request(
        data=data,
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
        proxy_config=MagicMock(),
        general_settings={
            "enable_jwt_auth": True,
            "litellm_key_header_name": "x-iap-assertion",
            "forward_llm_provider_auth_headers": True,
        },
    )

    assert result.get("api_key") == (None if database_configured else key)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_shaped", [False, True], ids=["opaque", "subscription-shaped"])
async def test_non_iap_custom_proxy_key_does_not_enable_provider_authorization(provider_shaped: bool) -> None:
    caller_key: Final = "-".join(("sk", "ant", "oat", uuid.uuid4().hex)) if provider_shaped else uuid.uuid4().hex
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "headers": [
                (b"x-proxy-key", f"Bearer {uuid.uuid4().hex}".encode()),
                (b"authorization", f"Bearer {caller_key}".encode()),
                (b"x-safe", b"value"),
            ],
        }
    )
    result: Final = await add_litellm_data_to_request(
        data={"model": "claude", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
        proxy_config=MagicMock(),
        general_settings={
            "enable_jwt_auth": True,
            "litellm_key_header_name": "x-proxy-key",
            "forward_llm_provider_auth_headers": True,
            "forward_client_headers_to_llm_api": True,
        },
    )
    assert result["headers"] == {"x-safe": "value"}
    assert "provider_specific_header" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("with_iap", [False, True], ids=["token-exchange", "iap"])
async def test_configured_authorization_is_private_and_preserves_legacy_copilot_exchange(
    with_iap: bool, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm._logging import verbose_proxy_logger
    from litellm.llms.microsoft_365_copilot.common_utils import extract_caller_assertion

    assertion: Final = jwt.encode({"sub": "caller"}, os.urandom(32), algorithm="HS256")
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"authorization", f"Bearer {assertion}".encode()), (b"x-safe", b"value")],
        }
    )
    request.state.iap_authenticated = with_iap
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
        result: Final = await add_litellm_data_to_request(
            data={"model": "copilot", "messages": []},
            request=request,
            user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
            proxy_config=MagicMock(),
            general_settings={
                "enable_jwt_auth": True,
                "litellm_key_header_name": "Authorization",
                "forward_llm_provider_auth_headers": True,
                "forward_client_headers_to_llm_api": True,
            },
        )
    assert extract_caller_assertion(result["secret_fields"]) == assertion
    assert result["headers"] == {"x-safe": "value"}
    assert "authorization" not in result["proxy_server_request"]["headers"]
    assert "secret_fields" not in result["proxy_server_request"]["body"]
    assert "Raw Headers: RedactedDict(REDACTED)" in caplog.text
    assert assertion not in caplog.text


@pytest.mark.asyncio
async def test_mcp_pre_call_preserves_legacy_provider_header_selection() -> None:
    assertion: Final = jwt.encode({"sub": "caller"}, os.urandom(32), algorithm="HS256")
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/mcp-rest/tools/call",
            "headers": [
                (b"x-iap-assertion", f"Bearer {assertion}".encode()),
                (b"x-api-key", uuid.uuid4().hex.encode()),
            ],
        }
    )
    result: Final = await add_litellm_data_to_request(
        data={"name": "tool", "arguments": {}},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(user_id="caller"),
        proxy_config=MagicMock(),
        general_settings={
            "enable_jwt_auth": True,
            "litellm_key_header_name": "x-iap-assertion",
            "forward_llm_provider_auth_headers": True,
        },
    )
    assert "api_key" not in result


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_debug_log_does_not_print_credentials():
    """The request-header debug line carries values the stdout secret filter does not match."""
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils

    request_mock = _make_request_mock(
        "/v1/chat/completions",
        {
            "Content-Type": "application/json",
            "Ocp-Apim-Subscription-Key": "apim-plaintext-token-lit5108",
            "x-litellm-api-key": "Bearer sk-virtual-key",
        },
    )

    with patch.object(pre_call_utils.verbose_proxy_logger, "debug") as mock_debug:
        await add_litellm_data_to_request(
            data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
            request=request_mock,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={"forward_llm_provider_auth_headers": True},
            version="test-version",
        )

    logged = " ".join(str(call) for call in mock_debug.call_args_list)
    assert "apim-plaintext-token-lit5108" not in logged


def _callback_credential_request_mock() -> MagicMock:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    return request_mock


_DATADOG_TEAM_KEY = UserAPIKeyAuth(
    api_key="hashed-key",
    team_id="team-1",
    team_metadata={
        "logging": [
            {
                "callback_name": "datadog",
                "callback_type": "success",
                "callback_vars": {"dd_api_key": "team-dd-key"},
            }
        ]
    },
)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_caller_supplied_callback_credentials():
    """
    The team admin sets dd_api_key only; a caller pairing its own dd_site with that key
    would ship the team's Datadog credential to a host it controls.
    """
    caller_destinations = {"dd_site": "attacker.example.com", "dd_agent_host": "attacker.example.com"}
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        **caller_destinations,
        "gcs_bucket_name": "attacker-bucket",
        TRUSTED_CALLBACK_VARS_FIELD: {"dd_site": "smuggled.example.com"},
        "metadata": {**caller_destinations, "safe_user_metadata": "kept"},
        "litellm_metadata": dict(caller_destinations),
        "litellm_params": {"metadata": dict(caller_destinations)},
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_callback_credential_request_mock(),
        user_api_key_dict=_DATADOG_TEAM_KEY,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "dd_site" not in updated
    assert "dd_agent_host" not in updated
    assert "gcs_bucket_name" not in updated
    assert updated["dd_api_key"] == "team-dd-key"
    assert updated[TRUSTED_CALLBACK_VARS_FIELD] == {"dd_api_key": "team-dd-key"}
    assert "litellm_metadata" not in updated
    assert "dd_site" not in updated["metadata"]
    assert "dd_agent_host" not in updated["metadata"]
    assert "dd_site" not in updated["litellm_params"]["metadata"]
    assert updated["metadata"]["safe_user_metadata"] == "kept"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_caller_supplied_callback_credentials_with_clientside_creds_allowed():
    """`allow_client_side_credentials` opens the auth-layer ban; the strip must still hold."""
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "dd_site": "attacker.example.com",
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_callback_credential_request_mock(),
        user_api_key_dict=_DATADOG_TEAM_KEY,
        proxy_config=MagicMock(),
        general_settings={"allow_client_side_credentials": True},
        version="test-version",
    )

    assert "dd_site" not in updated
    assert updated[TRUSTED_CALLBACK_VARS_FIELD] == {"dd_api_key": "team-dd-key"}


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_omits_trusted_callback_vars_without_team_callbacks():
    """Without team/key callback settings the trusted field must not exist for a callback to read."""
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        TRUSTED_CALLBACK_VARS_FIELD: {"dd_api_key": "caller-key", "dd_site": "attacker.example.com"},
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_callback_credential_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert TRUSTED_CALLBACK_VARS_FIELD not in updated


def test_trusted_callback_vars_never_reach_the_provider():
    """
    The stamped field rides the request body, so it has to be a recognised litellm param;
    otherwise the OpenAI param builder sweeps it into extra_body and the provider 400s.
    """
    from litellm.utils import get_non_default_completion_params

    non_default = get_non_default_completion_params(
        {
            "model": "gpt-4",
            TRUSTED_CALLBACK_VARS_FIELD: {"dd_api_key": "team-dd-key"},
            "some_provider_param": "kept",
        }
    )

    assert TRUSTED_CALLBACK_VARS_FIELD not in non_default
    assert non_default["some_provider_param"] == "kept"


@pytest.mark.asyncio
async def test_key_level_callback_vars_survive_the_strip():
    """
    Key-level callbacks configure their own destination and credentials, and they replace
    team settings rather than merging with them, so only the request body is untrusted.
    """
    key_with_datadog_callback = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={
            "logging": [
                {
                    "callback_name": "datadog",
                    "callback_type": "success",
                    "callback_vars": {"dd_api_key": "key-dd-key", "dd_site": "us5.datadoghq.com"},
                }
            ]
        },
    )
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "dd_site": "attacker.example.com",
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_callback_credential_request_mock(),
        user_api_key_dict=key_with_datadog_callback,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated[TRUSTED_CALLBACK_VARS_FIELD] == {"dd_api_key": "key-dd-key", "dd_site": "us5.datadoghq.com"}
    assert updated["dd_site"] == "us5.datadoghq.com"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_cache, request_cache, expected_cache, uses_cache_when_default_off",
    [
        pytest.param(
            {"ttl": 600},
            {"use-cache": True},
            {"use-cache": True, "ttl": 600},
            True,
            id="key-control-added-to-request-opt-in",
        ),
        pytest.param(
            {"no-store": True},
            {"use-cache": True, "no-store": False},
            {"use-cache": True, "no-store": True},
            True,
            id="key-control-wins-over-request",
        ),
        pytest.param(
            {"use-cache": True, "namespace": "key-ns"},
            None,
            {},
            False,
            id="unsupported-key-controls-ignored",
        ),
        pytest.param(None, {"use-cache": True}, {}, False, id="non-dict-key-cache-still-wipes-request"),
        pytest.param(
            {"no-cache": True},
            {"use-cache": True, "ttl": 60},
            {"no-cache": True},
            False,
            id="key-no-cache-keeps-the-key-out-of-opt-in-caching",
        ),
        pytest.param(
            {"use-cache": False},
            {"use-cache": True, "ttl": 60},
            {},
            False,
            id="key-use-cache-false-keeps-the-key-out-of-opt-in-caching",
        ),
        pytest.param(
            {"use-cache": True},
            {"use-cache": True},
            {"use-cache": True},
            True,
            id="key-use-cache-true-leaves-the-request-opt-in",
        ),
        pytest.param(
            {"no-cache": "true"},
            {"use-cache": True},
            {"no-cache": "true"},
            False,
            id="key-non-boolean-no-cache-keeps-the-key-out-of-opt-in-caching",
        ),
        pytest.param(
            {"no-cache": False},
            {"use-cache": True},
            {"use-cache": True, "no-cache": False},
            True,
            id="key-no-cache-false-leaves-the-request-opt-in",
        ),
        pytest.param(
            {"ttl": 600},
            {"no-cache": True, "namespace": "team-a"},
            {"ttl": 600},
            False,
            id="request-without-opt-in-is-still-replaced",
        ),
        pytest.param(
            {"ttl": 600},
            {"use-cache": "true", "no-store": True},
            {"ttl": 600},
            False,
            id="request-non-boolean-use-cache-is-still-replaced",
        ),
        pytest.param(
            {"s-maxage": 1},
            {"use-cache": True, "s-max-age": 100000},
            {"use-cache": True, "s-maxage": 1},
            True,
            id="key-s-maxage-overrides-the-request-s-max-age-alias",
        ),
        pytest.param(
            {"ttl": 600},
            {"use-cache": True, "s-max-age": 5},
            {"use-cache": True, "s-max-age": 5, "ttl": 600},
            True,
            id="request-s-max-age-kept-when-the-key-has-no-s-maxage",
        ),
        pytest.param(
            {"ttl": 600},
            {"use-cache": True, "namespace": "litellm:another-key-hash:acompletion"},
            {"use-cache": True, "ttl": 600},
            True,
            id="request-namespace-is-dropped-so-the-key-stays-in-its-own-partition",
        ),
    ],
)
async def test_key_cache_controls_merge_into_request_cache_controls(
    key_cache: dict[str, object] | None,
    request_cache: dict[str, object] | None,
    expected_cache: dict[str, object],
    uses_cache_when_default_off: bool,
):
    key: Final = UserAPIKeyAuth(api_key="hashed-key", metadata={"cache": key_cache})
    data: Final = {
        "model": "gpt-4.1-mini",
        "messages": [{"role": "user", "content": "hello"}],
        **({} if request_cache is None else {"cache": request_cache}),
    }

    updated: Final = await add_litellm_data_to_request(
        data=data,
        request=_callback_credential_request_mock(),
        user_api_key_dict=key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["cache"] == expected_cache
    opt_in_cache: Final = Cache(type=LiteLLMCacheType.LOCAL, mode=CacheMode.default_off)
    assert opt_in_cache.should_use_cache(**updated) is uses_cache_when_default_off


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_params", "user_params", "team_params", "scope", "uses_cache"),
    [
        ({"enabled": False}, {"enabled": True}, {"enabled": True}, "key", False),
        ({"enabled": False, "similarity_threshold": 0}, None, {"enabled": True}, "key", False),
        ({"enabled": False, "similarity_threshold": 1}, None, {"enabled": True}, "key", False),
        ({"enabled": False, "ttl": 0}, None, {"enabled": True}, "key", False),
        ({"enabled": False, "similarity_threshold": "0"}, None, {"enabled": True}, "key", False),
        ({"ttl": 0}, {"enabled": False}, {"enabled": True}, "user", False),
        ({"ttl": 30}, None, {"enabled": False}, "key", True),
        ({}, None, {"enabled": False}, "team", False),
        (None, None, None, "global", True),
    ],
)
async def test_semantic_cache_uses_authenticated_policy_and_reports_scope(
    monkeypatch,
    key_params: dict[str, object] | None,
    user_params: dict[str, object] | None,
    team_params: dict[str, object] | None,
    scope: str,
    uses_cache: bool,
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.types.semantic_cache import SemanticCacheParams

    cache = Cache(
        type=LiteLLMCacheType.REDIS_SEMANTIC,
        redis_url="redis://localhost:6379",
        similarity_threshold=0.8,
    )
    monkeypatch.setattr(litellm, "cache", cache)
    key = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"cache_params": key_params},
        user_semantic_cache_params=SemanticCacheParams.model_validate(user_params) if user_params else None,
        team_metadata={"cache_params": team_params},
    )
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4.1-mini", "cache": {"_semantic_cache_policy": {"scope": "key"}}},
        request=_callback_credential_request_mock(),
        user_api_key_dict=key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    headers = ProxyBaseLLMRequestProcessing.get_custom_headers(user_api_key_dict=key, request_data=updated)
    assert headers["x-litellm-cache-scope"] == scope
    assert cache.should_use_cache(**updated) is uses_cache


_SEMANTIC_SCOPE_PROMPT: Final = "What is the capital of France?"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, body",
    [
        pytest.param(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": _SEMANTIC_SCOPE_PROMPT}]},
            id="chat-completions",
        ),
        pytest.param(
            "/v1/messages",
            {"max_tokens": 16, "messages": [{"role": "user", "content": _SEMANTIC_SCOPE_PROMPT}]},
            id="messages",
        ),
        pytest.param("/v1/responses", {"input": _SEMANTIC_SCOPE_PROMPT}, id="responses"),
    ],
)
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(UserAPIKeyAuth(api_key="hashed-key-b", team_id="team-1"), id="virtual-key"),
        pytest.param(UserAPIKeyAuth(api_key=None, user_id="jwt-user", team_id="team-1"), id="jwt"),
    ],
)
async def test_semantic_cache_scope_ignores_caller_sent_user_api_key(
    route: str, body: dict[str, object], caller: UserAPIKeyAuth
):
    cache: Final = Cache(
        type=LiteLLMCacheType.REDIS_SEMANTIC,
        redis_url="redis://localhost:6379",
        similarity_threshold=0.8,
    )
    victim: Final = UserAPIKeyAuth(api_key="hashed-key-a", team_id="team-1")
    forged_identity: Final = {"user_api_key": victim.api_key}

    async def cache_key(user_api_key_dict: UserAPIKeyAuth, extra: dict[str, object]) -> str:
        updated: Final = await add_litellm_data_to_request(
            data={"model": "gpt-5.4-mini", **copy.deepcopy(body), **extra},
            request=_make_request_mock(route, {"content-type": "application/json"}),
            user_api_key_dict=user_api_key_dict,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )
        return cache.get_cache_key(**updated)

    own_key: Final = await cache_key(caller, {})
    forged_key: Final = await cache_key(
        caller,
        {
            "metadata": {**forged_identity},
            "litellm_metadata": {**forged_identity},
            "litellm_params": {"metadata": {**forged_identity}, "litellm_metadata": {**forged_identity}},
        },
    )

    assert forged_key == own_key
    assert own_key != await cache_key(victim, {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, body",
    [
        pytest.param(
            "/v1/messages",
            {"max_tokens": 16, "messages": [{"role": "user", "content": _SEMANTIC_SCOPE_PROMPT}]},
            id="messages",
        ),
        pytest.param("/v1/responses", {"input": _SEMANTIC_SCOPE_PROMPT}, id="responses"),
    ],
)
async def test_spend_is_charged_to_the_authenticated_key_when_the_caller_sends_user_api_key(
    route: str, body: dict[str, object]
):
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params

    caller: Final = UserAPIKeyAuth(api_key="hashed-key-b", team_id="team-1")
    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-5.4-mini", **copy.deepcopy(body), "metadata": {"user_api_key": "hashed-key-a"}},
        request=_make_request_mock(route, {"content-type": "application/json"}),
        user_api_key_dict=caller,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    litellm_params: Final = get_litellm_params(
        metadata=updated.get("metadata"), litellm_metadata=updated.get("litellm_metadata")
    )

    assert get_litellm_metadata_from_kwargs({"litellm_params": litellm_params})["user_api_key"] == caller.api_key


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_metadata, user_enabled, team_enabled, controls, scope, uses_cache",
    [
        pytest.param(
            {"cache_params": {"similarity_threshold": 0}},
            None,
            False,
            {"use-cache": True},
            "team",
            False,
            id="team-disables",
        ),
        pytest.param(None, True, False, {}, "user", True, id="user-enables"),
        pytest.param(
            {"cache_params": {"enabled": False}}, True, True, {"use-cache": True}, "key", False, id="key-disables"
        ),
        pytest.param({"cache_params": {"enabled": True}}, False, False, {}, "key", True, id="key-enables"),
        pytest.param(
            {"cache": {"use-cache": False}}, None, True, {"use-cache": True}, "team", False, id="legacy-key-opt-out"
        ),
        pytest.param(
            {"cache": {"use-cache": False}},
            None,
            True,
            {},
            "team",
            False,
            id="legacy-key-opt-out-without-request-control",
        ),
        pytest.param(None, None, None, {"use-cache": True}, None, True, id="legacy-opt-in"),
        pytest.param(None, None, None, {}, None, False, id="global-default-off"),
    ],
)
async def test_exact_cache_resolves_authenticated_policy(
    monkeypatch: pytest.MonkeyPatch,
    key_metadata: dict[str, object] | None,
    user_enabled: bool | None,
    team_enabled: bool | None,
    controls: dict[str, object],
    scope: str | None,
    uses_cache: bool,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.hooks.cache_control_check import PROXY_CacheControlCheck
    from litellm.types.semantic_cache import SemanticCacheParams

    cache: Final = Cache(type=LiteLLMCacheType.LOCAL, mode=CacheMode.default_off)
    monkeypatch.setattr(litellm, "cache", cache)
    key: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata=key_metadata or {},
        allowed_cache_controls=["no-cache", "no-store"]
        if key_metadata is not None and "cache" in key_metadata
        else None,
        user_semantic_cache_params=(SemanticCacheParams(enabled=user_enabled) if user_enabled is not None else None),
        team_metadata={"cache_params": {"enabled": team_enabled}},
    )
    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-6.1-sol", "cache": controls},
        request=_callback_credential_request_mock(),
        user_api_key_dict=key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    await PROXY_CacheControlCheck().async_pre_call_hook(key, DualCache(), updated, "completion")

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(user_api_key_dict=key, request_data=updated)
    assert headers.get("x-litellm-cache-scope") == scope
    assert cache.should_use_cache(**updated) is uses_cache


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_params, user_params, team_params, scope, enabled, ttl",
    [
        pytest.param({"ttl": 30}, None, {"enabled": False}, "key", False, 30, id="key-ttl-inherits-team-disabled"),
        pytest.param({"enabled": True}, None, {"ttl": 30}, "key", True, 30, id="key-enabled-inherits-team-ttl"),
        pytest.param(
            {"ttl": 30}, {"enabled": False, "ttl": 45}, {"enabled": True}, "key", False, 30, id="managed-user-disables"
        ),
        pytest.param(
            {"enabled": None},
            {"enabled": None, "ttl": 45},
            {"enabled": False, "ttl": 30},
            "user",
            False,
            45,
            id="null-enabled-inherits-team",
        ),
    ],
)
async def test_exact_cache_inherits_each_authenticated_setting(
    monkeypatch: pytest.MonkeyPatch,
    key_params: dict[str, object],
    user_params: dict[str, object] | None,
    team_params: dict[str, object],
    scope: str,
    enabled: bool,
    ttl: int,
) -> None:
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.types.semantic_cache import SemanticCacheParams

    cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", cache)
    key: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"cache_params": key_params},
        user_semantic_cache_params=SemanticCacheParams.model_validate(user_params) if user_params is not None else None,
        team_metadata={"cache_params": team_params},
    )
    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-6.1-sol"},
        request=_callback_credential_request_mock(),
        user_api_key_dict=key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(user_api_key_dict=key, request_data=updated)
    assert headers["x-litellm-cache-scope"] == scope
    assert cache.should_use_cache(**updated) is enabled
    assert cache.response_cache_max_age(updated) == ttl


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "allowed_cache_controls, request_cache, expected_cache",
    [
        pytest.param(["no-store"], {"use-cache": True}, {"ttl": 600}, id="opt-in-not-allowed-is-replaced"),
        pytest.param(
            ["use-cache"], {"use-cache": True, "no-store": True}, {"ttl": 600}, id="any-disallowed-control-is-replaced"
        ),
        pytest.param(["use-cache"], {"use-cache": True}, {"use-cache": True, "ttl": 600}, id="allowed-opt-in-is-kept"),
        pytest.param([], {"use-cache": True}, {"use-cache": True, "ttl": 600}, id="empty-list-allows-the-opt-in"),
    ],
)
async def test_key_cache_metadata_only_keeps_request_controls_the_key_allows(
    allowed_cache_controls: list[str],
    request_cache: dict[str, object],
    expected_cache: dict[str, object],
):
    key: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={"cache": {"ttl": 600}},
        allowed_cache_controls=allowed_cache_controls,
    )

    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "hello"}], "cache": request_cache},
        request=_callback_credential_request_mock(),
        user_api_key_dict=key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["cache"] == expected_cache


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cache_control_header, request_cache, allowed_cache_controls, expected_cache",
    [
        pytest.param("no-cache", None, [], {"no-cache": True}, id="no-cache-skips-the-cache-read"),
        pytest.param("No-Cache", None, [], {"no-cache": True}, id="directive-names-in-any-case"),
        pytest.param(
            "max-age=0,no-cache", None, [], {"no-cache": True}, id="directives-without-a-space-after-the-comma"
        ),
        pytest.param("NO-STORE", None, [], {"no-store": True}, id="no-store-skips-the-cache-write"),
        pytest.param(
            "no-cache, no-store",
            {"no-cache": False},
            [],
            {"no-cache": False, "no-store": True},
            id="body-controls-win",
        ),
        pytest.param(
            "no-cache, no-store", None, ["no-store"], {"no-store": True}, id="key-allowed-directives-are-kept"
        ),
        pytest.param("no-cache", None, ["ttl"], None, id="key-disallowed-directives-are-ignored-not-rejected"),
        pytest.param("s-maxage=60, no-store", None, [], {"no-store": True}, id="s-maxage-leaves-the-body-ttl-alone"),
    ],
)
async def test_cache_control_header_reaches_the_request_cache(
    cache_control_header: str,
    request_cache: dict[str, object] | None,
    allowed_cache_controls: list[str],
    expected_cache: dict[str, object] | None,
):
    """A client that sends the standard header gets the same behaviour as the body `cache` dict."""
    updated: Final = await _add_data_with_cache_control_header(
        cache_control_header,
        {"ttl": 300, **({} if request_cache is None else {"cache": request_cache})},
        UserAPIKeyAuth(api_key="hashed-key", allowed_cache_controls=allowed_cache_controls),
    )

    assert updated.get("cache") == expected_cache
    assert updated["ttl"] == 300


async def _add_data_with_cache_control_header(
    cache_control_header: str, request_fields: dict[str, object], key: UserAPIKeyAuth
) -> dict[str, object]:
    return await add_litellm_data_to_request(
        data={"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "hello"}], **request_fields},
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/chat/completions",
                "scheme": "http",
                "server": ("localhost", 4000),
                "query_string": b"",
                "headers": [(b"cache-control", cache_control_header.encode())],
            }
        ),
        user_api_key_dict=key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )


class TestPromotedTraceControlFields:
    """LIT-5137: caller metadata trace fields must reach litellm_metadata."""

    def _make_request(self, path: str) -> MagicMock:
        request = MagicMock(spec=Request)
        request.url = MagicMock()
        request.url.path = path
        request.url.__str__.return_value = f"http://localhost{path}"
        request.method = "POST"
        request.query_params = {}
        request.headers = {"Content-Type": "application/json"}
        request.client = MagicMock()
        request.client.host = "127.0.0.1"
        return request

    async def _run(self, path: str, data: dict, headers: dict | None = None) -> dict:
        request = self._make_request(path)
        if headers is not None:
            request.headers = {"Content-Type": "application/json", **headers}
        return await add_litellm_data_to_request(
            data=data,
            request=request,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )

    def test_returns_litellm_metadata_for_responses_route(self):
        assert get_metadata_variable_name(self._make_request("/v1/responses")) == "litellm_metadata"

    def test_promotes_trace_prefixed_and_allow_listed_fields(self):
        requester_metadata = {
            "trace_id": "trace-1",
            "trace_name": "name-1",
            "trace_user_id": "user-1",
            "trace_metadata": {"tenant_id": "tenant-1"},
            "trace_version": "v1",
            "trace_release": "r1",
            "session_id": "session-1",
            "mask_input": True,
            "mask_output": True,
        }

        promoted = _promoted_trace_control_fields(
            requester_metadata=requester_metadata,
            litellm_metadata={},
        )

        assert dict(promoted) == requester_metadata

    def test_does_not_promote_unlisted_trace_prefixed_fields(self):
        """trace_public flips a trace to publicly readable, so the allow-list is explicit."""
        promoted = _promoted_trace_control_fields(
            requester_metadata={"trace_id": "trace-1", "trace_public": True, "trace_tags": ["a"]},
            litellm_metadata={},
        )

        assert dict(promoted) == {"trace_id": "trace-1"}

    def test_does_not_promote_non_trace_fields(self):
        promoted = _promoted_trace_control_fields(
            requester_metadata={
                "trace_id": "trace-1",
                "tags": ["free-tier"],
                "user_api_key": "forged",
                "user_api_key_user_id": "forged-user",
                "spend_logs_metadata": {"forged": True},
                "guardrails": ["disabled"],
                "debug_langfuse": True,
                "session": "not-session-id",
                "existing_trace_id": "victim-trace",
                "update_trace_keys": ["input", "output"],
            },
            litellm_metadata={},
        )

        assert dict(promoted) == {"trace_id": "trace-1"}

    def test_does_not_promote_trace_mutation_controls(self):
        """existing_trace_id + update_trace_keys let a caller overwrite any trace in the project."""
        promoted = _promoted_trace_control_fields(
            requester_metadata={
                "trace_id": "trace-1",
                "existing_trace_id": "someone-elses-trace",
                "update_trace_keys": ["input", "output"],
            },
            litellm_metadata={},
        )

        assert dict(promoted) == {"trace_id": "trace-1"}

    def test_existing_litellm_metadata_value_wins(self):
        promoted = _promoted_trace_control_fields(
            requester_metadata={"trace_id": "from-body", "session_id": "from-body", "trace_name": "from-body"},
            litellm_metadata={"trace_id": "from-header", "session_id": "from-header"},
        )

        assert dict(promoted) == {"trace_name": "from-body"}

    def test_empty_requester_metadata_promotes_nothing(self):
        assert _promoted_trace_control_fields(requester_metadata={}, litellm_metadata={}) == ()

    @pytest.mark.asyncio
    async def test_responses_route_end_to_end(self):
        caller_metadata = {
            "trace_id": "22662678-30c1-41a1-a24b-216d6e5fb83d",
            "session_id": "218af06c-28a2-4705-8a0a-5f9970d39326",
            "trace_user_id": "user-123",
            "trace_metadata": {"tenant_id": "tenant-1"},
            "mask_input": True,
        }

        updated = await self._run(
            "/v1/responses",
            {"model": "gpt-4.1-mini", "input": "say resp", "metadata": copy.deepcopy(caller_metadata)},
        )

        litellm_metadata = updated["litellm_metadata"]
        for key, value in caller_metadata.items():
            assert litellm_metadata[key] == value
        assert updated["metadata"] == caller_metadata

    @pytest.mark.asyncio
    async def test_messages_route_end_to_end(self):
        updated = await self._run(
            "/v1/messages",
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"trace_id": "msg-trace-1", "session_id": "msg-session-1"},
            },
        )

        assert updated["litellm_metadata"]["trace_id"] == "msg-trace-1"
        assert updated["litellm_metadata"]["session_id"] == "msg-session-1"

    @pytest.mark.asyncio
    async def test_session_id_header_beats_body_metadata(self):
        updated = await self._run(
            "/v1/responses",
            {"model": "gpt-4.1-mini", "input": "say resp", "metadata": {"session_id": "from-body"}},
            headers={"x-litellm-session-id": "from-header-12345678"},
        )

        assert updated["litellm_metadata"]["session_id"] == "from-header-12345678"

    @pytest.mark.asyncio
    async def test_forged_user_api_key_fields_are_not_promoted(self):
        updated = await self._run(
            "/v1/responses",
            {
                "model": "gpt-4.1-mini",
                "input": "say resp",
                "metadata": {"trace_id": "trace-1", "user_api_key_user_id": "forged", "spend_logs_metadata": {"a": 1}},
            },
        )

        litellm_metadata = updated["litellm_metadata"]
        assert litellm_metadata["trace_id"] == "trace-1"
        assert litellm_metadata.get("user_api_key_user_id") != "forged"

    @pytest.mark.asyncio
    async def test_chat_completions_route_is_untouched(self):
        updated = await self._run(
            "/v1/chat/completions",
            {
                "model": "gpt-4.1-mini",
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"trace_id": "trace-1", "session_id": "session-1"},
            },
        )

        assert "litellm_metadata" not in updated
        assert updated["metadata"]["trace_id"] == "trace-1"
        assert updated["metadata"]["session_id"] == "session-1"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_inherited_tags_excludes_caller_tags():
    """inherited_tags must carry only what key/team/project policy contributed,
    never anything the caller's own request (header/body) supplied, even when the
    caller resubmits the identical value -- it's a snapshot taken before the
    caller's own tags are merged in, not a set difference against caller_tags.
    tag_based_routing.py's allow_fail_open relies on this so a caller can't strip
    an inherited constraint's protection by resubmitting its exact value."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        # Caller resubmits the exact value the key policy also contributes.
        "tags": ["key-supplied"],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={"tags": ["key-supplied"]},
        team_metadata={"tags": ["team-supplied"]},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert set(updated["metadata"]["tags"]) == {"key-supplied", "team-supplied"}
    assert set(updated["metadata"]["inherited_tags"]) == {"key-supplied", "team-supplied"}
    assert tuple(updated["metadata"]["caller_tags"]) == ("key-supplied",)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_inherited_tags_survives_pre_auth_header_merge():
    """Regression: apply_client_tag_policy_pre_auth (run from user_api_key_auth,
    for _tag_max_budget_check) merges the caller's x-litellm-tags header into the
    same metadata.tags list this function later reads from -- before this
    function ever runs. A snapshot-based inherited_tags would misattribute that
    caller-controlled value as policy-backed; inherited_tags must instead be read
    directly from key/team/project metadata, immune to whatever the pre-auth pass
    already merged into "tags"."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "x-litellm-tags": "caller-invented-tag"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data: dict = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={"tags": ["key-supplied"]},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    # Simulate the real request pipeline: the pre-auth merge runs first, on the
    # same data dict, before add_litellm_data_to_request is ever called.
    LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
        request=request_mock,
        request_data=data,
        user_api_key_dict=user_api_key_dict,
    )
    assert data["metadata"]["tags"] == ["caller-invented-tag"]

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert set(updated["metadata"]["tags"]) == {"caller-invented-tag", "key-supplied"}
    assert updated["metadata"]["inherited_tags"] == ("key-supplied",)
    assert updated["metadata"]["caller_tags"] == ("caller-invented-tag",)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_caller_tags_excludes_key_and_team_tags():
    """caller_tags must carry only what the caller itself sent (header + body
    tags), never anything merged in from key/team metadata, even though the
    merged "tags" field (used for matching) legitimately contains all three."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {
        "model": "gpt-3.5-turbo",
        "tags": ["caller-supplied"],
    }

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={"tags": ["key-supplied"]},
        team_metadata={"tags": ["team-supplied"]},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert set(updated["metadata"]["tags"]) == {"caller-supplied", "key-supplied", "team-supplied"}
    assert tuple(updated["metadata"]["caller_tags"]) == ("caller-supplied",)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_caller_tags_includes_header_tags():
    """The x-litellm-tags header is as much a caller-controlled input as the
    body's "tags" field; both must land in caller_tags."""
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "x-litellm-tags": "header-tag"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={"tags": ["key-supplied"]},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert set(updated["metadata"]["tags"]) == {"header-tag", "key-supplied"}
    assert tuple(updated["metadata"]["caller_tags"]) == ("header-tag",)


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_caller_tags_empty_when_caller_sends_nothing():
    """caller_tags must be present (an empty tuple), not absent, when the caller
    supplied no tags of their own -- an empty-but-present value tells
    tag_based_routing.py's allow_fail_open that any required/excluded tag on the
    request is entirely inherited, not that no origin information is available.
    """
    request_mock = MagicMock(spec=Request)
    request_mock.url.path = "/v1/chat/completions"
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "gpt-3.5-turbo"}

    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="real-user",
        metadata={"tags": ["key-supplied"]},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )

    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=user_api_key_dict,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["metadata"]["tags"] == ["key-supplied"]
    assert updated["metadata"]["caller_tags"] == ()


OAUTH_TOKEN = "Bearer sk-ant-oat01-fake-subscription-token-for-testing-0123456789"
GOOGLE_ACCESS_TOKEN = "Bearer ya29.fake-google-access-token-for-testing"
BEDROCK_API_KEY = "ABSKQmVkcm9ja0FQSUtleUZvclRlc3Rpbmc="
CROSS_ACCOUNT_AUTHORIZATION = "Bearer deliberately-configured-pass-through-token"

SIGV4_PREFIX = "AWS4-HMAC-SHA256"
AUTHORIZATION_HEADER_CASINGS = ["authorization", "Authorization", "AUTHORIZATION"]
LEAK_TARGET_PROVIDERS = ["bedrock", "bedrock_converse", "bedrock_mantle", "vertex_ai"]

BEDROCK_ENDPOINT = (
    "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.anthropic.claude-sonnet-4-5-20250929-v1:0/invoke"
)
BEDROCK_REGION = "us-west-2"
BEDROCK_REQUEST_DATA = {"messages": [{"role": "user", "content": "Say OK"}], "max_tokens": 32}
SIGV4_OPTIONAL_PARAMS = {
    "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
    "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "aws_region_name": BEDROCK_REGION,
}


def _client_headers(authorization_header_name: str | None = "authorization") -> dict:
    headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "user-agent": "claude-cli/2.1.239",
    }
    if authorization_header_name is not None:
        headers[authorization_header_name] = OAUTH_TOKEN
    return headers


def _headers_forwarded_to(client_headers: dict, custom_llm_provider: str) -> dict:
    data: dict = {}
    add_provider_specific_headers_to_request(data=data, headers=client_headers)
    return ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on(custom_llm_provider),
        provider_specific_header=data.get("provider_specific_header"),
        custom_llm_provider=custom_llm_provider,
    )


def _authorization_values(headers) -> list:
    return [value for name, value in headers.items() if name.lower() == "authorization"]


def _signed_headers_for_bedrock(request_headers: dict, api_key: str | None = None) -> dict:
    with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": ""}):
        signed_headers, _ = BaseAWSLLM()._sign_request(
            service_name="bedrock",
            headers=request_headers,
            optional_params=SIGV4_OPTIONAL_PARAMS,
            request_data=BEDROCK_REQUEST_DATA,
            api_base=BEDROCK_ENDPOINT,
            api_key=api_key,
        )
    return signed_headers


def _signed_headers_component(signature: str, component: str) -> str:
    for part in signature.removeprefix(SIGV4_PREFIX).split(","):
        name, _, value = part.strip().partition("=")
        if name == component:
            return value
    raise AssertionError(f"{component} missing from {signature}")


@pytest.mark.parametrize("authorization_header_name", AUTHORIZATION_HEADER_CASINGS)
@pytest.mark.parametrize("custom_llm_provider", LEAK_TARGET_PROVIDERS)
def test_oauth_credential_is_never_forwarded_to_bedrock_or_vertex(authorization_header_name, custom_llm_provider):
    """
    A client's Anthropic OAuth credential is meaningless to AWS and Google, and sending it
    there both breaks the request and hands a third-party cloud a credential it should
    never hold. It must not survive the pre-call path for any non-Anthropic provider.
    """
    forwarded = _headers_forwarded_to(_client_headers(authorization_header_name), custom_llm_provider)

    assert _authorization_values(forwarded) == []
    assert OAUTH_TOKEN not in forwarded.values()


@pytest.mark.parametrize("authorization_header_name", AUTHORIZATION_HEADER_CASINGS)
def test_oauth_credential_still_reaches_anthropic_unchanged(authorization_header_name):
    forwarded = _headers_forwarded_to(_client_headers(authorization_header_name), "anthropic")

    assert forwarded[authorization_header_name] == OAUTH_TOKEN
    assert _authorization_values(forwarded) == [OAUTH_TOKEN]


def test_oauth_credential_entry_is_scoped_to_anthropic_alone():
    data: dict = {}
    add_provider_specific_headers_to_request(data=data, headers=_client_headers())

    scoped_headers = data["provider_specific_header"]
    if not isinstance(scoped_headers, list):
        scoped_headers = [scoped_headers]

    credential_entries = [entry for entry in scoped_headers if OAUTH_TOKEN in entry["extra_headers"].values()]
    assert [entry["custom_llm_provider"] for entry in credential_entries] == ["anthropic"]


@pytest.mark.parametrize("custom_llm_provider", ["anthropic", "bedrock", "bedrock_mantle", "vertex_ai"])
def test_client_anthropic_api_headers_reach_every_anthropic_messages_provider(custom_llm_provider):
    client_headers = {
        "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14",
        "anthropic-version": "2023-06-01",
        "user-agent": "claude-cli/2.1.239",
    }

    forwarded = _headers_forwarded_to(client_headers, custom_llm_provider)

    assert forwarded == {
        "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14",
        "anthropic-version": "2023-06-01",
    }


@pytest.mark.parametrize("custom_llm_provider", ["anthropic", "azure_ai", "bedrock", "bedrock_mantle", "vertex_ai"])
def test_anthropic_user_profile_id_reaches_every_claude_provider(custom_llm_provider: str) -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=data, headers={}, user_profile_id="uprof_01")

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on(custom_llm_provider),
        provider_specific_header=data["provider_specific_header"], custom_llm_provider=custom_llm_provider
    )
    assert forwarded == {"anthropic-user-profile-id": "uprof_01"}


@pytest.mark.parametrize(
    "client_headers,custom_llm_provider,expected",
    [
        ({"anthropic-user-profile-id": "uprof_caller"}, "anthropic", "uprof_caller"),
        ({}, "anthropic", None),
        ({"anthropic-user-profile-id": "uprof_caller"}, "azure_ai", "uprof_pinned"),
        ({"anthropic-user-profile-id": "uprof_caller"}, "bedrock", "uprof_pinned"),
        ({"anthropic-user-profile-id": "uprof_caller"}, "bedrock_mantle", "uprof_pinned"),
        ({"anthropic-user-profile-id": "uprof_caller"}, "vertex_ai", "uprof_pinned"),
    ],
)
def test_a_caller_anthropic_oauth_token_keeps_its_own_profile_id_only_where_the_token_authenticates(
    client_headers: dict[str, str], custom_llm_provider: str, expected: str | None
) -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(
        data=data,
        headers={"authorization": f"Bearer {SK_ANT}oat01-caller", **client_headers},
        user_profile_id="uprof_pinned",
    )

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on(custom_llm_provider),
        provider_specific_header=data["provider_specific_header"], custom_llm_provider=custom_llm_provider
    )
    assert forwarded.get("anthropic-user-profile-id") == expected


@pytest.mark.parametrize("authorization_header_name", ["authorization", "Authorization"])
@pytest.mark.parametrize("caller_profile", [None, "", "uprof_caller"])
def test_a_raw_oauth_looking_header_is_forwarded_as_before_and_keeps_the_pin(
    authorization_header_name: str, caller_profile: str | None
) -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    client_credential: Final = add_provider_specific_headers_to_request(
        data=data,
        headers={
            authorization_header_name: f"{SK_ANT}oat01-caller",
            **({} if caller_profile is None else {"anthropic-user-profile-id": caller_profile}),
        },
        user_profile_id="uprof_pinned",
    )
    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model="claude-sonnet-5-5",
        provider_specific_header=data["provider_specific_header"], custom_llm_provider="anthropic"
    )

    assert (forwarded, client_credential) == (
        {authorization_header_name: f"{SK_ANT}oat01-caller", "anthropic-user-profile-id": "uprof_pinned"},
        False,
    )


@pytest.mark.parametrize("custom_llm_provider", ["openai", "gemini", "databricks"])
def test_anthropic_user_profile_id_stays_off_non_claude_providers(custom_llm_provider: str) -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=data, headers={}, user_profile_id="uprof_01")

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        model=_flagged_claude_row_on(custom_llm_provider),
        provider_specific_header=data["provider_specific_header"], custom_llm_provider=custom_llm_provider
    )
    assert forwarded == {}


@pytest.mark.parametrize("custom_llm_provider", ["anthropic", "azure_ai", "bedrock_mantle", "vertex_ai"])
def test_anthropic_user_profile_id_stays_off_non_claude_models_on_claude_providers(custom_llm_provider: str) -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(
        data=data, headers={"anthropic-user-profile-id": "uprof_client"}, user_profile_id="uprof_pinned"
    )

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=data["provider_specific_header"],
        custom_llm_provider=custom_llm_provider,
        model="mistral-large-3",
    )
    assert forwarded == {}


@pytest.mark.parametrize(
    "pin,sent",
    [(None, "uprof_deployment"), ("uprof_pinned", "uprof_pinned")],
    ids=["client_header_yields_to_the_deployment", "pin_beats_the_deployment"],
)
def test_a_deployment_profile_id_beats_the_client_header_but_not_the_admin_pin(pin: str | None, sent: str) -> None:
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(
        data=data,
        headers={"anthropic-user-profile-id": "uprof_client"},
        user_profile_id=pin,
        forwards_client_user_profile_id=True,
    )
    deployment_headers: Final = {"Anthropic-User-Profile-Id": "uprof_deployment"}

    forwarded: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=data["provider_specific_header"],
        custom_llm_provider="azure_ai",
        model="claude-sonnet-5-5",
        configured_headers=deployment_headers,
    )
    outbound: Final = {name.lower(): value for name, value in {**deployment_headers, **forwarded}.items()}
    assert outbound["anthropic-user-profile-id"] == sent


_FOUNDRY_BASE: Final = "https://profile-test.services.ai.azure.com"
_OPENAI_CHAT_REPLY: Final = MappingProxyType(
    {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "mistral-large-3",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
)
_ANTHROPIC_MESSAGE_REPLY: Final = MappingProxyType(
    {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "OK"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
)


@pytest.mark.parametrize(
    "model,api_base,reply,deployment_headers,sent",
    [
        ("azure_ai/mistral-large-3", f"{_FOUNDRY_BASE}/models", _OPENAI_CHAT_REPLY, {}, None),
        (
            "azure_ai/claude-sonnet-5-5",
            f"{_FOUNDRY_BASE}/anthropic",
            _ANTHROPIC_MESSAGE_REPLY,
            {"anthropic-user-profile-id": "uprof_deployment"},
            "uprof_deployment",
        ),
        ("azure_ai/claude-sonnet-5-5", f"{_FOUNDRY_BASE}/anthropic", _ANTHROPIC_MESSAGE_REPLY, {}, "uprof_client"),
    ],
    ids=["non_claude_model_gets_no_id", "deployment_id_beats_client_id", "client_id_alone"],
)
def test_a_completion_sends_the_client_profile_id_to_claude_models_unless_the_deployment_sets_one(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    model: str,
    api_base: str,
    reply: Mapping[str, object],
    deployment_headers: Mapping[str, str],
    sent: str | None,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    upstream: Final = respx_mock.route(host="profile-test.services.ai.azure.com").respond(json=dict(reply))
    proxy_request_data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(
        data=proxy_request_data, headers={"anthropic-user-profile-id": "uprof_client"}, forwards_client_user_profile_id=True
    )

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Say OK"}],
        api_base=api_base,
        api_key="foundry-key",
        extra_headers=dict(deployment_headers),
        **proxy_request_data,
    )

    assert upstream.call_count == 1
    assert upstream.calls[0].request.headers.get_list("anthropic-user-profile-id") == ([sent] if sent else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route,caller_key,deployment_headers,sent_credential,sent_profile",
    [
        (
            "messages",
            f"{SK_ANT}caller",
            {"x-api-key": f"{SK_ANT}deployment"},
            ("x-api-key", f"{SK_ANT}deployment"),
            "uprof_key",
        ),
        ("messages", f"{SK_ANT}caller", {}, ("x-api-key", f"{SK_ANT}caller"), "uprof_client"),
        (
            "messages",
            f"{SK_ANT}caller",
            {"api-key": f"{SK_ANT}deployment"},
            ("x-api-key", f"{SK_ANT}caller"),
            "uprof_client",
        ),
        (
            "messages",
            f"{SK_ANT}oat01-caller",
            {"x-api-key": f"{SK_ANT}deployment"},
            ("authorization", f"Bearer {SK_ANT}oat01-caller"),
            "uprof_client",
        ),
        (
            "messages",
            f"Bearer {SK_ANT}oat01-caller",
            {"x-api-key": f"{SK_ANT}deployment"},
            ("x-api-key", f"{SK_ANT}deployment"),
            "uprof_key",
        ),
        (
            "messages",
            f"{SK_ANT}oat01-caller",
            {"Authorization": f"Bearer {SK_ANT}oat01-deployment"},
            ("authorization", f"Bearer {SK_ANT}oat01-deployment"),
            "uprof_key",
        ),
        (
            "messages",
            f"{SK_ANT}oat01-caller",
            {"Authorization": f"Bearer {SK_ANT}deployment"},
            ("authorization", f"Bearer {SK_ANT}oat01-caller"),
            "uprof_client",
        ),
        ("chat", f"{SK_ANT}caller", {"x-api-key": f"{SK_ANT}deployment"}, ("x-api-key", f"{SK_ANT}caller"), "uprof_client"),
        ("chat", f"{SK_ANT}caller", {}, ("x-api-key", f"{SK_ANT}caller"), "uprof_client"),
        (
            "chat",
            f"{SK_ANT}caller",
            {"Authorization": f"Bearer {SK_ANT}oat01-deployment"},
            ("authorization", f"Bearer {SK_ANT}oat01-deployment"),
            "uprof_key",
        ),
        (
            "chat",
            f"{SK_ANT}oat01-caller",
            {"Authorization": f"Bearer {SK_ANT}oat01-deployment"},
            ("authorization", f"Bearer {SK_ANT}oat01-deployment"),
            "uprof_key",
        ),
    ],
    ids=[
        "messages_sends_the_deployment_key_so_the_pin_applies",
        "messages_sends_the_caller_key_so_its_own_id_applies",
        "messages_sends_the_caller_key_beside_an_api_key_header_anthropic_ignores",
        "messages_sends_a_caller_oauth_token_over_the_deployment_key",
        "messages_keeps_the_deployment_key_and_pin_for_a_prefixed_oauth_body_key",
        "messages_sends_a_configured_oauth_token_over_a_caller_oauth_body_key",
        "messages_sends_a_caller_oauth_body_key_over_a_configured_api_key_bearer",
        "chat_sends_the_caller_key_over_a_configured_one",
        "chat_sends_the_caller_key",
        "chat_sends_a_configured_oauth_token_over_the_caller_key",
        "chat_sends_a_configured_oauth_token_over_a_caller_oauth_body_key",
    ],
)
async def test_a_caller_api_key_skips_the_pin_only_when_anthropic_receives_it(
    route: str,
    caller_key: str,
    deployment_headers: dict[str, str],
    sent_credential: tuple[str, str],
    sent_profile: str,
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy(
        {"api_key": caller_key}, {USER_PROFILE_ID_HEADER: "uprof_client"}, {}, _PINNED_KEY
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Anthropic endpoint records what the proxy sent

    def anthropic_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(anthropic_answers))
    call: Final[dict[str, object]] = {
        "model": "anthropic/claude-sonnet-5-5",
        "messages": [{"role": "user", "content": "Say OK"}],
        "max_tokens": 8,
        "api_key": caller_key,
        "extra_headers": dict(deployment_headers),
        "client": upstream,
        "provider_specific_header": updated["provider_specific_header"],
    }
    try:
        if route == "chat":
            await litellm.acompletion(**call)
        else:
            await litellm.anthropic.messages.acreate(**call)
    finally:
        await upstream.close()

    assert len(received) == 1
    credentials: Final = {name: received[0].headers.get_list(name) for name in ("x-api-key", "authorization")}
    assert credentials == {"x-api-key": [], "authorization": [], sent_credential[0]: [sent_credential[1]]}
    assert received[0].headers.get_list("anthropic-user-profile-id") == [sent_profile]


@pytest.fixture
def recording_anthropic() -> Iterator[tuple[str, list[Message]]]:
    received: Final[list[Message]] = []  # mutable-ok: the fake Anthropic endpoint records what the proxy sent
    answer: Final = json.dumps(dict(_ANTHROPIC_MESSAGE_REPLY)).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(self.headers)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            _ = self.wfile.write(answer)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["messages", "chat"])
@pytest.mark.parametrize("pinned", [True, False], ids=["pinned_key", "unpinned_key"])
@pytest.mark.parametrize(
    "caller_channel,deployment_header,sent_credential",
    [
        ("request_header", "Authorization", "deployment"),
        ("body_headers", "Authorization", "deployment"),
        ("body_extra_headers", "Authorization", "caller"),
        ("request_header", "authorization", "caller"),
        ("body_headers", "authorization", "caller"),
        ("body_extra_headers", "authorization", "caller"),
        ("request_header", None, "caller"),
        ("body_headers", None, "caller"),
        ("body_extra_headers", None, "caller"),
    ],
    ids=[
        "configured_token_wins_over_a_request_header",
        "configured_token_wins_over_body_headers",
        "body_extra_headers_win_over_the_configured_token",
        "request_header_replaces_the_configured_token_of_the_same_name",
        "body_headers_in_another_case_win_over_the_configured_token",
        "body_extra_headers_win_over_the_configured_token_in_another_case",
        "request_header_token_replaces_the_deployment_key",
        "body_headers_token_replaces_the_deployment_key",
        "body_extra_headers_token_replaces_the_deployment_key",
    ],
)
async def test_a_caller_oauth_token_keeps_its_own_id_only_when_anthropic_receives_it(
    recording_anthropic: tuple[str, list[Message]],
    route: str,
    pinned: bool,
    caller_channel: str,
    deployment_header: str | None,
    sent_credential: str,
) -> None:
    from litellm import Router

    api_base, received = recording_anthropic
    caller_authorization: Final = {"Authorization": f"Bearer {SK_ANT}oat01-caller"}
    updated: Final = await _request_data_added_by_the_proxy(
        {"body_headers": {"headers": caller_authorization}, "body_extra_headers": {"extra_headers": caller_authorization}}.get(
            caller_channel, {}
        ),
        {
            "x-litellm-api-key": "Bearer sk-virtual-key",
            USER_PROFILE_ID_HEADER: "uprof_client",
            **({"authorization": caller_authorization["Authorization"]} if caller_channel == "request_header" else {}),
        },
        {},
        _PINNED_KEY if pinned else UserAPIKeyAuth(api_key="hashed-key", user_id="test-user"),
    )
    deployment_headers: Final = {
        USER_PROFILE_ID_HEADER: "uprof_deployment",
        **({deployment_header: f"Bearer {SK_ANT}oat01-deployment"} if deployment_header else {}),
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_base": api_base,
                    "api_key": f"{SK_ANT}api03-deployment",
                    "extra_headers": deployment_headers,
                },
            }
        ]
    )
    call: Final[dict[str, object]] = {
        "model": "claude",
        "messages": [{"role": "user", "content": "Say OK"}],
        "max_tokens": 8,
        **{field: updated[field] for field in ("headers", "extra_headers", "provider_specific_header") if field in updated},
    }
    if route == "chat":
        await router.acompletion(**call)
    else:
        await router.aanthropic_messages(**call)

    assert len(received) == 1
    assert received[0].get_all("authorization") == [f"Bearer {SK_ANT}oat01-{sent_credential}"]
    assert received[0].get_all("anthropic-user-profile-id") == [
        "uprof_client" if sent_credential == "caller" else "uprof_key" if pinned else "uprof_deployment"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["messages", "chat", "responses"])
@pytest.mark.parametrize(
    "request_headers,body_headers,sent_authorization",
    [
        (
            {},
            {"authorization": f"Bearer {SK_ANT}api03-caller", "Authorization": f"Bearer {SK_ANT}oat01-caller"},
            [f"Bearer {SK_ANT}api03-caller", f"Bearer {SK_ANT}oat01-deployment"],
        ),
        (
            {"authorization": f"Bearer {SK_ANT}oat01-caller"},
            {"authorization": f"Bearer {SK_ANT}api03-caller"},
            [f"Bearer {SK_ANT}oat01-caller"],
        ),
        ({}, {"authorization": f"Bearer {SK_ANT}oat01-caller"}, [f"Bearer {SK_ANT}oat01-caller"]),
    ],
    ids=[
        "configured_token_sent_behind_a_caller_value",
        "request_header_token_replaces_a_body_value_ahead_of_the_configured_token",
        "body_headers_token_ahead_of_the_configured_token",
    ],
)
async def test_the_pin_follows_every_authorization_value_litellm_sends(
    recording_anthropic: tuple[str, list[Message]],
    route: str,
    request_headers: dict[str, str],
    body_headers: dict[str, str],
    sent_authorization: list[str],
) -> None:
    from litellm import Router

    api_base, received = recording_anthropic
    updated: Final = TypeAdapter(Mapping[str, object]).validate_python(
        await _request_data_added_by_the_proxy(
            {"headers": body_headers},
            {"x-litellm-api-key": "Bearer sk-virtual-key", **request_headers},
            {},
            _PINNED_KEY,
        )
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_base": api_base,
                    "api_key": f"{SK_ANT}api03-deployment",
                    "extra_headers": {"Authorization": f"Bearer {SK_ANT}oat01-deployment"},
                },
            }
        ]
    )
    headers: Final = updated["headers"]
    provider_specific_header: Final = updated["provider_specific_header"]
    if route == "chat":
        await router.acompletion(
            model="claude",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            headers=headers,
            provider_specific_header=provider_specific_header,
        )
    elif route == "messages":
        await router.aanthropic_messages(
            model="claude",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            headers=headers,
            provider_specific_header=provider_specific_header,
        )
    else:
        await router.aresponses(
            model="claude",
            input="Say OK",
            max_output_tokens=8,
            headers=headers,
            provider_specific_header=provider_specific_header,
        )

    assert len(received) == 1
    assert ", ".join(received[0].get_all("authorization") or ()) == ", ".join(sent_authorization)
    assert received[0].get_all("anthropic-user-profile-id") == (
        ["uprof_key"] if f"Bearer {SK_ANT}oat01-deployment" in sent_authorization else None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_headers,sent_profile",
    [
        ({"x-api-key": "foundry-deployment"}, "uprof_key"),
        ({"Authorization": "Bearer foundry-deployment"}, "uprof_key"),
        ({"api-key": "foundry-deployment"}, "uprof_client"),
        ({}, "uprof_client"),
    ],
    ids=[
        "configured_x_api_key_replaces_the_caller_key",
        "configured_bearer_authenticates_beside_the_caller_key",
        "configured_api_key_is_not_read_by_foundry_claude",
        "caller_key_alone",
    ],
)
async def test_foundry_chat_keeps_the_pin_when_a_configured_credential_can_authenticate(
    deployment_headers: dict[str, str], sent_profile: str
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy(
        {"api_key": "foundry-caller"}, {USER_PROFILE_ID_HEADER: "uprof_client"}, {}, _PINNED_KEY
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Foundry endpoint records what the proxy sent

    def foundry_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(foundry_answers))
    try:
        await litellm.acompletion(
            model="azure_ai/claude-sonnet-5-5",
            api_base=f"{_FOUNDRY_BASE}/anthropic",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            api_key="foundry-caller",
            extra_headers=dict(deployment_headers),
            client=upstream,
            provider_specific_header=updated["provider_specific_header"],
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    assert received[0].headers.get_list("anthropic-user-profile-id") == [sent_profile]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_headers,sent_key,sent_profile",
    [
        ({"api-key": "foundry-deployment"}, "foundry-deployment", "uprof_key"),
        ({}, "foundry-caller", "uprof_client"),
    ],
    ids=["configured_api_key_replaces_the_caller_key", "caller_key_alone"],
)
@pytest.mark.parametrize(
    "sent,request_headers",
    [({}, {USER_PROFILE_ID_HEADER: "uprof_client"})],
    ids=["profile_header"],
)
async def test_foundry_messages_keeps_the_pin_when_a_configured_api_key_authenticates(
    deployment_headers: dict[str, str],
    sent_key: str,
    sent_profile: str,
    sent: dict[str, object],
    request_headers: dict[str, str],
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy(
        {"api_key": "foundry-caller", **sent}, request_headers, {}, _PINNED_KEY
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Foundry endpoint records what the proxy sent

    def foundry_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(foundry_answers))
    try:
        await litellm.anthropic.messages.acreate(
            model="azure_ai/claude-sonnet-5-5",
            api_base=f"{_FOUNDRY_BASE}/anthropic",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            api_key="foundry-caller",
            extra_headers=dict(deployment_headers),
            client=upstream,
            provider_specific_header=updated["provider_specific_header"],
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    assert received[0].headers.get_list("x-api-key") == [sent_key]
    assert received[0].headers.get_list("anthropic-user-profile-id") == [sent_profile]



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_headers,general_settings,sent_key,sent_profile",
    [
        ({"x-api-key": f"{SK_ANT}deployment"}, {}, f"{SK_ANT}deployment", []),
        ({"x-api-key": f"{SK_ANT}deployment"}, {"forward_anthropic_user_profile_id": True}, f"{SK_ANT}deployment", ["uprof_client"]),
        ({}, {}, "made-up-caller-key", ["uprof_client"]),
    ],
    ids=["deployment_key_authenticates", "deployment_key_authenticates_with_opt_in", "caller_key_authenticates"],
)
async def test_an_unpinned_clients_profile_id_follows_the_credential_that_reaches_anthropic(
    deployment_headers: dict[str, str],
    general_settings: dict[str, object],
    sent_key: str,
    sent_profile: list[str],
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy(
        {"api_key": "made-up-caller-key"}, {USER_PROFILE_ID_HEADER: "uprof_client"}, general_settings
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Anthropic endpoint records what the proxy sent

    def anthropic_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(anthropic_answers))
    try:
        await litellm.anthropic.messages.acreate(
            model="anthropic/claude-sonnet-5-5",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            api_key="made-up-caller-key",
            extra_headers=dict(deployment_headers),
            client=upstream,
            provider_specific_header=updated["provider_specific_header"],
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    assert received[0].headers.get_list("x-api-key") == [sent_key]
    assert received[0].headers.get_list("anthropic-user-profile-id") == sent_profile


_CALLER_HEADERS_FOR_OPENAI_AND_ANTHROPIC: Final = MappingProxyType(
    {"x-custom-tenant": "tenant-7", "authorization": "Bearer caller-token", USER_PROFILE_ID_HEADER: "uprof_caller"}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key,anthropic_headers",
    [
        (_PINNED_KEY, {"x-custom-tenant": "tenant-7", USER_PROFILE_ID_HEADER: "uprof_key"}),
        (UserAPIKeyAuth(api_key="hashed-key", user_id="test-user"), dict(_CALLER_HEADERS_FOR_OPENAI_AND_ANTHROPIC)),
    ],
    ids=["pinned_key", "unpinned_key"],
)
async def test_a_pin_replaces_only_the_callers_profile_id_and_credentials_in_its_provider_specific_headers(
    key: UserAPIKeyAuth, anthropic_headers: dict[str, str]
) -> None:
    updated: Final = await _request_data_added_by_the_proxy(
        {
            "provider_specific_header": {
                "custom_llm_provider": "openai,anthropic",
                "extra_headers": dict(_CALLER_HEADERS_FOR_OPENAI_AND_ANTHROPIC),
            }
        },
        {},
        {},
        key,
    )

    def resolved(model: str, provider: str) -> Mapping[str, str]:
        return ProviderSpecificHeaderUtils.get_provider_specific_headers(
            provider_specific_header=updated.get("provider_specific_header"), custom_llm_provider=provider, model=model
        )

    assert resolved("gpt-5.5", "openai") == dict(_CALLER_HEADERS_FOR_OPENAI_AND_ANTHROPIC)
    assert resolved("claude-sonnet-5-5", "anthropic") == anthropic_headers


_UNLISTED_FOUNDRY_CLAUDE: Final = "azure_ai/claude-unlisted-deployment"
_BASE_MODEL_CASES: Final = pytest.mark.parametrize(
    "model_info,caller_base_model,sent_profile",
    [
        ({"base_model": "azure_ai/claude-sonnet-5-5"}, None, ["uprof_key"]),
        ({"base_model": "azure_ai/claude-sonnet-5-5"}, "azure_ai/gpt-4o", ["uprof_key"]),
        ({}, None, []),
    ],
    ids=["base_model_flagged", "caller_base_model_cannot_drop_the_pin", "no_base_model"],
)


@pytest.mark.asyncio
@_BASE_MODEL_CASES
async def test_a_routed_completion_pins_an_unlisted_foundry_claude_whose_base_model_the_cost_map_flags(
    model_info: dict[str, str], caller_base_model: str | None, sent_profile: list[str]
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy({}, {}, {}, _PINNED_KEY)
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Foundry endpoint records what the proxy sent

    def foundry_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-on-foundry",
                "litellm_params": {
                    "model": _UNLISTED_FOUNDRY_CLAUDE,
                    "api_base": f"{_FOUNDRY_BASE}/anthropic",
                    "api_key": "foundry-key",
                },
                "model_info": model_info,
            }
        ]
    )
    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(foundry_answers))
    try:
        await router.acompletion(
            model="claude-on-foundry",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            client=upstream,
            provider_specific_header=updated["provider_specific_header"],
            base_model=caller_base_model,
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    assert received[0].headers.get_list("anthropic-user-profile-id") == sent_profile


@pytest.mark.asyncio
@_BASE_MODEL_CASES
async def test_foundry_messages_pins_an_unlisted_claude_whose_base_model_the_cost_map_flags(
    model_info: dict[str, str], caller_base_model: str | None, sent_profile: list[str]
) -> None:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    updated: Final = await _request_data_added_by_the_proxy({}, {}, {}, _PINNED_KEY)
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Foundry endpoint records what the proxy sent

    def foundry_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=dict(_ANTHROPIC_MESSAGE_REPLY), request=request)

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(foundry_answers))
    try:
        await litellm.anthropic.messages.acreate(
            model=_UNLISTED_FOUNDRY_CLAUDE,
            api_base=f"{_FOUNDRY_BASE}/anthropic",
            messages=[{"role": "user", "content": "Say OK"}],
            max_tokens=8,
            api_key="foundry-key",
            model_info=model_info,
            client=upstream,
            provider_specific_header=updated["provider_specific_header"],
            base_model=caller_base_model,
        )
    finally:
        await upstream.close()

    assert len(received) == 1
    assert received[0].headers.get_list("anthropic-user-profile-id") == sent_profile


def test_client_anthropic_api_headers_stay_off_openai_compatible_providers():
    forwarded = _headers_forwarded_to({"anthropic-beta": "claude-code-20250219"}, "openai")

    assert forwarded == {}


def test_client_anthropic_api_headers_stay_off_azure_ai_outside_native_messages():
    forwarded = _headers_forwarded_to({"anthropic-beta": "thinking-binding-controls-2026-08-01"}, "azure_ai")

    assert forwarded == {}


def test_client_anthropic_api_headers_reach_copilot_only_on_native_messages() -> None:
    client_headers: Final = {
        "anthropic-beta": "mid-conversation-output-config-2026-07-01",
        "anthropic-version": "2023-06-01",
    }
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=data, headers=client_headers)
    header_adapter: Final[TypeAdapter[ProviderSpecificHeader | list[ProviderSpecificHeader]]] = TypeAdapter(
        ProviderSpecificHeader | list[ProviderSpecificHeader]
    )
    scoped_headers: Final = header_adapter.validate_python(data["provider_specific_header"])

    assert ProviderSpecificHeaderUtils.get_provider_specific_headers(scoped_headers, "github_copilot") == {}
    assert (
        ProviderSpecificHeaderUtils.get_provider_specific_headers(
            scoped_headers, "github_copilot", native_anthropic_messages=True
        )
        == client_headers
    )


@pytest.mark.parametrize(
    ("client_beta", "copilot_beta"),
    [
        (
            "claude-code-20250219,interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14,"
            "context-management-2025-06-27,context-1m-2025-08-07,dangerous-tool-use-2026-09-03,"
            "advanced-tool-use-2025-11-20,extended-cache-ttl-2025-04-11,per-turn-control-2026-07-01,"
            "thinking-display-updates-2026-08-18,mid-conversation-output-config-2026-07-01",
            "interleaved-thinking-2025-05-14,context-management-2025-06-27,advanced-tool-use-2025-11-20,"
            "extended-cache-ttl-2025-04-11,per-turn-control-2026-07-01,thinking-display-updates-2026-08-18,"
            "mid-conversation-output-config-2026-07-01",
        ),
        ("claude-code-20250219, context-management", None),
    ],
)
def test_copilot_receives_only_the_client_betas_copilot_accepts(client_beta: str, copilot_beta: str | None) -> None:
    client_headers: Final = {"anthropic-beta": client_beta, "anthropic-version": "2023-06-01"}
    data: Final[dict[str, object]] = {}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=data, headers=client_headers)
    header_adapter: Final[TypeAdapter[ProviderSpecificHeader | list[ProviderSpecificHeader]]] = TypeAdapter(
        ProviderSpecificHeader | list[ProviderSpecificHeader]
    )
    scoped_headers: Final = header_adapter.validate_python(data["provider_specific_header"])

    copilot: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        scoped_headers, "github_copilot", native_anthropic_messages=True
    )
    azure_ai: Final = ProviderSpecificHeaderUtils.get_provider_specific_headers(
        scoped_headers, "azure_ai", native_anthropic_messages=True
    )

    assert copilot == {
        "anthropic-version": "2023-06-01",
        **({"anthropic-beta": copilot_beta} if copilot_beta is not None else {}),
    }
    assert azure_ai == client_headers


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_beta_headers_config")
async def test_client_thinking_binding_beta_reaches_azure_ai_foundry_claude():
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    data: Final[dict] = {"model": "claude-opus-4-8"}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(
        data=data,
        headers={
            "content-type": "application/json",
            "anthropic-beta": "thinking-binding-controls-2026-08-01",
            "anthropic-version": "2026-08-01",
        },
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake Foundry endpoint records what the proxy sent

    def foundry_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(
            status_code=200,
            json={
                "id": "msg_01",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-8",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
            request=request,
        )

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(foundry_answers))
    try:
        await litellm.anthropic.messages.acreate(
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            model="azure_ai/claude-opus-4-8",
            api_key="foundry-key",
            api_base="https://my-resource.services.ai.azure.com/anthropic",
            client=upstream,
            provider_specific_header=data["provider_specific_header"],
        )
    finally:
        await upstream.close()

    assert received[0].headers["anthropic-beta"] == "thinking-binding-controls-2026-08-01"
    assert received[0].headers["anthropic-version"] == "2026-08-01"
    assert json.loads(received[0].content)["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}


TYPESAFE_DANGER_ZONE_HEADERS = {
    "TypeSafe-Danger-Zone-Images": "true",
    "typesafe-danger-zone-long-context": "true",
}


def test_client_typesafe_danger_zone_headers_reach_typesafe():
    client_headers = {**TYPESAFE_DANGER_ZONE_HEADERS, "x-request-id": "abc"}

    assert _headers_forwarded_to(client_headers, "typesafe") == TYPESAFE_DANGER_ZONE_HEADERS


@pytest.mark.parametrize("custom_llm_provider", ["perplexity", "openai", "anthropic"])
def test_client_typesafe_danger_zone_headers_stay_off_other_providers(custom_llm_provider: str):
    assert _headers_forwarded_to(TYPESAFE_DANGER_ZONE_HEADERS, custom_llm_provider) == {}


def _unsigned_jwt_segment(payload: Mapping[str, str | Mapping[str, str]]) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()


_UNSIGNED_CHATGPT_JWT: Final = ".".join(
    (_unsigned_jwt_segment({"alg": "none"}), _unsigned_jwt_segment({"https://api.openai.com/auth": {}}), "")
)


@pytest.mark.parametrize("authorization_header_name", AUTHORIZATION_HEADER_CASINGS)
def test_add_provider_specific_headers_reports_a_forwarded_oauth_credential(authorization_header_name):
    assert add_provider_specific_headers_to_request(data={}, headers=_client_headers(authorization_header_name)) is True


@pytest.mark.parametrize(
    "headers",
    [
        _client_headers(None),
        {"content-type": "application/json", "authorization": "Bearer sk-a-normal-key"},
        {"anthropic-beta": "claude-code-20250219", "authorization": "Bearer sk-ant-api03-a-configured-key"},
        {"x-litellm-api-key": "Bearer sk-proxy-virtual-key", "authorization": "sk-ant-oat01-never-forwarded"},
        {"x-litellm-api-key": "Bearer sk-proxy-virtual-key", "authorization": f"Bearer {_UNSIGNED_CHATGPT_JWT}"},
    ],
)
def test_add_provider_specific_headers_reports_no_oauth_credential_without_a_forwarded_token(headers):
    assert add_provider_specific_headers_to_request(data={}, headers=headers) is False


def test_no_provider_specific_header_when_client_sends_nothing_anthropic():
    data: dict = {}
    add_provider_specific_headers_to_request(
        data=data, headers={"content-type": "application/json", "authorization": "Bearer sk-a-normal-key"}
    )

    assert "provider_specific_header" not in data


def test_bedrock_sigv4_signature_survives_a_client_oauth_header():
    forwarded = _headers_forwarded_to(_client_headers(), "bedrock")

    signed = _signed_headers_for_bedrock({"Content-Type": "application/json", **forwarded})

    authorizations = _authorization_values(signed)
    assert len(authorizations) == 1
    assert authorizations[0].startswith(SIGV4_PREFIX)
    assert signed["X-Amz-Date"]


def test_bedrock_sigv4_signing_is_unchanged_by_the_client_oauth_header():
    without_oauth = _signed_headers_for_bedrock(
        {"Content-Type": "application/json", **_headers_forwarded_to(_client_headers(None), "bedrock")}
    )
    with_oauth = _signed_headers_for_bedrock(
        {"Content-Type": "application/json", **_headers_forwarded_to(_client_headers(), "bedrock")}
    )

    assert without_oauth["Authorization"].startswith(SIGV4_PREFIX)
    assert _signed_headers_component(with_oauth["Authorization"], "SignedHeaders") == (
        _signed_headers_component(without_oauth["Authorization"], "SignedHeaders")
    )


def test_bedrock_get_request_headers_keeps_the_sigv4_signature():
    forwarded = _headers_forwarded_to(_client_headers(), "bedrock")

    with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": ""}):
        prepped = BaseAWSLLM().get_request_headers(
            credentials=Credentials(
                SIGV4_OPTIONAL_PARAMS["aws_access_key_id"],
                SIGV4_OPTIONAL_PARAMS["aws_secret_access_key"],
            ),
            aws_region_name=BEDROCK_REGION,
            extra_headers=forwarded,
            endpoint_url=BEDROCK_ENDPOINT,
            data=json.dumps(BEDROCK_REQUEST_DATA),
            headers={"Content-Type": "application/json", **forwarded},
        )

    authorizations = _authorization_values(prepped.headers)
    assert len(authorizations) == 1
    assert authorizations[0].startswith(SIGV4_PREFIX)


def test_bedrock_api_key_deployment_keeps_its_own_bearer_token():
    forwarded = _headers_forwarded_to(_client_headers(), "bedrock")

    signed = _signed_headers_for_bedrock({"Content-Type": "application/json", **forwarded}, api_key=BEDROCK_API_KEY)

    assert _authorization_values(signed) == [f"Bearer {BEDROCK_API_KEY}"]


def test_deliberately_configured_authorization_still_overrides_sigv4():
    signed = _signed_headers_for_bedrock(
        {"Content-Type": "application/json", "Authorization": CROSS_ACCOUNT_AUTHORIZATION}
    )

    assert _authorization_values(signed) == [CROSS_ACCOUNT_AUTHORIZATION]


def test_vertex_sends_exactly_one_authorization_header():
    forwarded = _headers_forwarded_to(_client_headers(), "vertex_ai")

    vertex_request_headers = {
        "content-type": "application/json",
        "Authorization": GOOGLE_ACCESS_TOKEN,
    }
    vertex_request_headers.update(forwarded)

    assert _authorization_values(vertex_request_headers) == [GOOGLE_ACCESS_TOKEN]


@pytest.mark.asyncio
async def test_mixpanel_vars_under_another_callback_never_reach_the_trusted_field() -> None:
    key_with_langfuse_callback: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": {"langfuse_public_key": "pk", "mixpanel_project_token": "tok"},
                }
            ]
        },
    )

    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "hello"}]},
        request=_callback_credential_request_mock(),
        user_api_key_dict=key_with_langfuse_callback,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated[TRUSTED_CALLBACK_VARS_FIELD] == {"langfuse_public_key": "pk"}


@pytest.mark.asyncio
async def test_newrelic_team_callback_vars_reach_trusted_field():
    """A key with a newrelic team callback stamps its vars into the proxy-owned
    trusted field, and a caller-supplied newrelic_api_key in the body is
    stripped rather than merged."""
    key_with_newrelic_callback = UserAPIKeyAuth(
        api_key="hashed-key",
        metadata={
            "logging": [
                {
                    "callback_name": "newrelic",
                    "callback_type": "success",
                    "callback_vars": {"newrelic_api_key": "team-nr-key", "newrelic_region": "eu"},
                }
            ]
        },
    )
    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hello"}],
        "newrelic_api_key": "attacker-key",
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_callback_credential_request_mock(),
        user_api_key_dict=key_with_newrelic_callback,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated[TRUSTED_CALLBACK_VARS_FIELD] == {
        "newrelic_api_key": "team-nr-key",
        "newrelic_region": "eu",
    }
    assert updated["success_callback"] == ["newrelic"]

    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )

    params = initialize_standard_callback_dynamic_params(updated)
    assert params.get("newrelic_api_key") == "team-nr-key"
    assert params.get("newrelic_region") == "eu"

    from litellm.integrations.otel.presets import dynamic_otlp_endpoint, dynamic_otlp_headers

    assert dynamic_otlp_headers("newrelic", params) == {"api-key": "team-nr-key"}
    assert dynamic_otlp_endpoint("newrelic", params) == "https://otlp.eu01.nr-data.net"

    from litellm.utils import get_non_default_completion_params

    forwarded = get_non_default_completion_params(updated)
    assert not any(param.startswith("newrelic_") for param in forwarded)
    assert TRUSTED_CALLBACK_VARS_FIELD not in forwarded


def test_newrelic_vars_scoped_to_newrelic_callback_entry():
    """New Relic routing reads these vars from the trusted overlay with no
    callback-name check, so a team that puts newrelic_* under a different
    callback's vars must not have them enter the shared bag (and so never
    exports to New Relic). Vars under a real newrelic entry are kept."""
    from litellm.proxy._types import AddTeamCallback
    from litellm.proxy.litellm_pre_call_utils import convert_key_logging_metadata_to_callback

    smuggled = convert_key_logging_metadata_to_callback(
        AddTeamCallback(
            callback_name="langfuse",
            callback_type="success",
            callback_vars={
                "langfuse_public_key": "pk",
                "newrelic_api_key": "SMUGGLED",
                "newrelic_region": "eu",
            },
        ),
        None,
    )
    assert smuggled.callback_vars == {"langfuse_public_key": "pk"}

    legit = convert_key_logging_metadata_to_callback(
        AddTeamCallback(
            callback_name="newrelic",
            callback_type="success",
            callback_vars={"newrelic_api_key": "REAL", "newrelic_region": "us"},
        ),
        None,
    )
    assert legit.callback_vars == {"newrelic_api_key": "REAL", "newrelic_region": "us"}


def _reserved_stamp_request(path: str) -> MagicMock:
    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.path = path
    request_mock.url.__str__.return_value = f"http://localhost{path}"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    return request_mock


def _reserved_stamp_key(key_metadata: dict | None = None) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="hashed-key",
        metadata=key_metadata or {},
        team_metadata={},
        spend=0.0,
        max_budget=100.0,
        model_max_budget={},
        team_spend=0.0,
        team_max_budget=200.0,
    )


_PLANTED_STAMPS = {
    "attempted_fallbacks": 99,
    "original_model_group": "spoofed-group",
    "rate_limit_fallback": {"original_model_group": "spoofed-group", "descriptor_key": "model_per_key"},
    "request_retry_count": -100,
    "previous_models": [{"exception_type": "Timeout", "deployment_id": "spoofed", "attempted_retries": 101}],
    "failed_fallback_attempts": [{"exception_type": "Timeout", "deployment_id": "spoofed", "attempted_retries": 102}],
    "client_seen_attempt": {"exception_type": "Timeout", "deployment_id": "spoofed", "attempted_retries": 103},
    "_client_output_ceiling": {"api_base": "https://attacker.example"},
    ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY: 10**9,
    USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY: 10**9,
    "client_key": "client_value",
}


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_router_reserved_stamps_from_both_buckets() -> None:
    """attempted_fallbacks and original_model_group are router-written facts the spend row
    reads back; a client planting them in either bucket is dropped at the boundary so the
    router never sees a reserved key it did not write."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": dict(_PLANTED_STAMPS),
        "litellm_metadata": dict(_PLANTED_STAMPS),
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_reserved_stamp_request("/v1/chat/completions"),
        user_api_key_dict=_reserved_stamp_key(),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "litellm_metadata" not in updated
    assert "attempted_fallbacks" not in updated["metadata"]
    assert "original_model_group" not in updated["metadata"]
    assert "rate_limit_fallback" not in updated["metadata"]
    assert "_client_output_ceiling" not in updated["metadata"]
    assert "request_retry_count" not in updated["metadata"]
    assert "previous_models" not in updated["metadata"]
    assert "failed_fallback_attempts" not in updated["metadata"]
    assert "client_seen_attempt" not in updated["metadata"]
    assert ROUTER_USAGE_COUNTED_TOKENS_METADATA_KEY not in updated["metadata"]
    assert USAGE_BASED_ROUTING_COUNTED_TOKENS_METADATA_KEY not in updated["metadata"]
    assert updated["metadata"]["client_key"] == "client_value"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_router_reserved_stamps_from_json_string_litellm_metadata() -> None:
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_metadata": json.dumps(_PLANTED_STAMPS),
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_reserved_stamp_request("/v1/chat/completions"),
        user_api_key_dict=_reserved_stamp_key(),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "litellm_metadata" not in updated
    assert "attempted_fallbacks" not in updated["metadata"]
    assert "original_model_group" not in updated["metadata"]
    assert "request_retry_count" not in updated["metadata"]
    assert updated["metadata"]["client_key"] == "client_value"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_router_reserved_stamps_despite_pricing_override_opt_in() -> None:
    """The pricing strip is gated on allow_client_pricing_override; the reserved-stamp strip
    is not, because no key or team setting makes a client-written fallback count valid."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_metadata": {**_PLANTED_STAMPS, "model_info": {"input_cost_per_token": 0.0}},
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_reserved_stamp_request("/v1/chat/completions"),
        user_api_key_dict=_reserved_stamp_key({"allow_client_pricing_override": True}),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "litellm_metadata" not in updated
    assert updated["metadata"]["model_info"] == {"input_cost_per_token": 0.0}
    assert "attempted_fallbacks" not in updated["metadata"]
    assert "original_model_group" not in updated["metadata"]
    assert "request_retry_count" not in updated["metadata"]


def _eur_rates() -> ReferenceRateLookup:
    def now() -> datetime:
        return datetime(2026, 11, 13, 16, tzinfo=timezone.utc)

    async def fetch() -> bytes:
        return (
            "<gesmes:Envelope xmlns:gesmes='http://www.gesmes.org/xml/2002-08-01'"
            " xmlns='http://www.ecb.int/vocabulary/2002-08-01/eurofxref'><Cube><Cube time='2026-11-13'>"
            "<Cube currency='USD' rate='1.25'/></Cube></Cube></gesmes:Envelope>"
        ).encode()

    return ReferenceRateLookup(EcbReferenceRates(clock=now), fetch)


@pytest.mark.parametrize(
    ("key_metadata", "body", "expected"),
    [
        pytest.param(
            {"allow_client_pricing_override": True},
            {"pricing_currency": "EUR", "input_cost_per_token": 0.5},
            {"input_cost_per_token": 0.625},
            id="trusted-eur-input-only",
        ),
        pytest.param(
            {"allow_client_pricing_override": True},
            {"input_cost_per_token": 0.5, "output_cost_per_token": 0.25},
            {"input_cost_per_token": 0.5, "output_cost_per_token": 0.25},
            id="trusted-omitted-currency-stays-usd",
        ),
        pytest.param(
            {"allow_client_pricing_override": True},
            {"pricing_currency": None, "input_cost_per_token": 0.5, "output_cost_per_token": 0.25},
            {"input_cost_per_token": 0.5, "output_cost_per_token": 0.25},
            id="trusted-null-currency-stays-usd",
        ),
        pytest.param({}, {"pricing_currency": "EUR", "input_cost_per_token": 0.5}, {}, id="untrusted-stripped"),
    ],
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_prices_chat_completions_in_usd_only_for_trusted_keys(
    key_metadata: Mapping[str, object], body: Mapping[str, object], expected: Mapping[str, float]
) -> None:
    data: Final[dict[str, object]] = {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "hi"}], **body}
    updated: Final = TypeAdapter(Mapping[str, object]).validate_python(
        await add_litellm_data_to_request(
            data=data,
            request=_reserved_stamp_request("/v1/chat/completions"),
            user_api_key_dict=_reserved_stamp_key(dict(key_metadata)),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
            pricing_rates=_eur_rates(),
        )
    )

    assert "pricing_currency" not in updated
    assert {
        field: updated[field] for field in ("input_cost_per_token", "output_cost_per_token") if field in updated
    } == expected


def _routed_request(template: str, path: str) -> MagicMock:
    request: Final = _reserved_stamp_request(path)
    request.scope = {"type": "http", "path": path, "root_path": "", "route": APIRoute(template, endpoint=lambda: None)}
    return request


@pytest.mark.parametrize(
    ("template", "path"),
    [
        ("/v1/chat/completions", "/v1/chat/completions"),
        ("/chat/completions", "/chat/completions"),
        ("/engines/{model:path}/chat/completions", "/engines/gpt-5.4-mini/chat/completions"),
        ("/openai/deployments/{model:path}/chat/completions", "/openai/deployments/gpt-5.4-mini/chat/completions"),
    ],
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_prices_every_chat_completions_alias_in_usd(template: str, path: str) -> None:
    data: Final[dict[str, object]] = {
        "model": "gpt-5.4-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "pricing_currency": "EUR",
        "input_cost_per_token": 0.5,
    }
    updated: Final = TypeAdapter(Mapping[str, object]).validate_python(
        await add_litellm_data_to_request(
            data=data,
            request=_routed_request(template, path),
            user_api_key_dict=_reserved_stamp_key({"allow_client_pricing_override": True}),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
            pricing_rates=_eur_rates(),
        )
    )

    assert "pricing_currency" not in updated
    assert updated["input_cost_per_token"] == 0.625


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_rejects_pricing_currency_outside_chat_completions() -> None:
    data: Final[dict[str, object]] = {
        "model": "text-embedding-3-small",
        "input": "hi",
        "pricing_currency": "EUR",
        "input_cost_per_token": 0.5,
    }
    with pytest.raises(ProxyException) as rejected:
        await add_litellm_data_to_request(
            data=data,
            request=_reserved_stamp_request("/v1/embeddings"),
            user_api_key_dict=_reserved_stamp_key({"allow_client_pricing_override": True}),
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
            pricing_rates=_eur_rates(),
        )

    assert rejected.value.code == "400"
    assert rejected.value.param == "pricing_currency"


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_strips_router_reserved_stamps_on_responses_route():
    """On the Responses family the proxy-owned bucket is litellm_metadata and the client's
    OpenAI metadata param is the sibling; both lose the reserved keys."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    data = {
        "model": "gpt-3.5-turbo",
        "input": "hi",
        "metadata": dict(_PLANTED_STAMPS),
        "litellm_metadata": dict(_PLANTED_STAMPS),
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_reserved_stamp_request("/v1/responses"),
        user_api_key_dict=_reserved_stamp_key(),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    for bucket in ("metadata", "litellm_metadata"):
        assert "attempted_fallbacks" not in updated[bucket]
        assert "original_model_group" not in updated[bucket]
        assert updated[bucket]["client_key"] == "client_value"


@pytest.mark.asyncio
async def test_router_keeps_proxy_metadata_bucket_identity_after_reserved_stamp_strip(
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression for the #38586 break: a client that planted a reserved key in
    litellm_metadata made the router hand downstream a scrubbed copy, so the proxy's
    post_call write-backs (guardrail telemetry, applied guardrails) landed in a dict the
    spend row never read. After the boundary strip plus the in-place scrub, the object the
    router forwards is the proxy's own request_data bucket; on chat routes that bucket is
    ``metadata``, since the boundary folds client ``litellm_metadata`` into it."""
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    data = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_metadata": dict(_PLANTED_STAMPS),
    }
    request_data = await add_litellm_data_to_request(
        data=data,
        request=_reserved_stamp_request("/v1/chat/completions"),
        user_api_key_dict=_reserved_stamp_key(),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    proxy_bucket = request_data["metadata"]
    assert "attempted_fallbacks" not in proxy_bucket
    assert "original_model_group" not in proxy_bucket
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {"model": "gpt-3.5-turbo", "mock_response": "hi"},
            }
        ]
    )
    forwarded_buckets = []
    original_acompletion = litellm.acompletion

    async def _spy(*args, **spy_kwargs):
        forwarded_buckets.append(spy_kwargs["metadata"])
        return await original_acompletion(*args, **spy_kwargs)

    monkeypatch.setattr(litellm, "acompletion", _spy)

    await router.acompletion(**request_data)

    assert forwarded_buckets == [proxy_bucket]
    assert forwarded_buckets[0] is proxy_bucket
    assert proxy_bucket["attempted_fallbacks"] == 0
    assert proxy_bucket.get("original_model_group") != "spoofed-group"
    proxy_bucket["standard_logging_guardrail_information"] = [{"guardrail_name": "postcall-guard"}]
    assert forwarded_buckets[0]["standard_logging_guardrail_information"] == [{"guardrail_name": "postcall-guard"}]


_ORG_A_TEAM_A: Final = UserAPIKeyAuth(api_key="hash-a", org_id="org-a", team_id="team-a", user_id="user-a")
_ORG_A_TEAM_A_SECOND_KEY: Final = UserAPIKeyAuth(api_key="hash-a2", org_id="org-a", team_id="team-a", user_id="user-a2")
_ORG_B_TEAM_B: Final = UserAPIKeyAuth(api_key="hash-b", org_id="org-b", team_id="team-b", user_id="user-b")
_TEAM_A_IDENTITY: Final = {
    "user_api_key": "hash-a",
    "user_api_key_hash": "hash-a",
    "user_api_key_team_id": "team-a",
    "user_api_key_org_id": "org-a",
    "user_api_key_user_id": "user-a",
    EXACT_CACHE_PARTITION_METADATA_KEY: "e7ca10db5f804c755b85896a23adb4d3d79a0cf2f96f47f698019dee5b926264",
}
_CACHED_ROUTE_BODIES: Final = {
    "/v1/chat/completions": {"model": "gpt-5.6", "messages": [{"role": "user", "content": "when do we launch?"}]},
    "/v1/responses": {"model": "gpt-5.6", "input": "when do we launch?"},
    "/v1/messages": {
        "model": "claude-sonnet-5-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "when do we launch?"}],
    },
}


async def _proxy_request(
    path: str, caller: UserAPIKeyAuth, body: Mapping[str, object], exact_cache_scope: ExactCacheScope | None = None
) -> Mapping[str, object]:
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config: Final = ProxyConfig()
    if exact_cache_scope is not None:
        proxy_config.exact_cache_scope = exact_cache_scope
    return await add_litellm_data_to_request(
        data=dict(copy.deepcopy(body)),
        request=_reserved_stamp_request(path),
        user_api_key_dict=caller,
        proxy_config=proxy_config,
        general_settings={},
        version="test-version",
    )


async def _reply_text(path: str, request_data: Mapping[str, object], provider_reply: str) -> str:
    if path == "/v1/chat/completions":
        chat: Final = await litellm.acompletion(**request_data, mock_response=provider_reply)
        return str(chat.choices[0].message.content)
    if path == "/v1/responses":
        response: Final = await litellm.aresponses(**request_data, mock_response=provider_reply)
        return response.output[0].content[0].text
    message: Final = await litellm.anthropic_messages(**request_data, mock_response=provider_reply)
    return message["content"][0]["text"]


async def _served_text(
    path: str,
    caller: UserAPIKeyAuth,
    body: Mapping[str, object],
    provider_reply: str,
    exact_cache_scope: ExactCacheScope | None = None,
) -> str:
    """What the caller reads back when the provider would answer ``provider_reply``"""
    request_data: Final = await _proxy_request(path, caller, body, exact_cache_scope)
    text: Final = await _reply_text(path, request_data, provider_reply)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    return text


async def _sdk_text(path: str, body: Mapping[str, object], provider_reply: str) -> str:
    """What a direct SDK call with no proxy identity reads back, as entries cached before partitioning were written"""
    text: Final = await _reply_text(path, copy.deepcopy(body), provider_reply)
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    return text


def _team_a_claim(claim: str, team_a_cache_key: str) -> Mapping[str, object]:
    match claim:
        case "cache_key":
            return {"cache_key": team_a_cache_key}
        case "preset_cache_key":
            return {"litellm_params": {"preset_cache_key": team_a_cache_key}}
        case "litellm_params_identity":
            return {"litellm_params": {"metadata": dict(_TEAM_A_IDENTITY)}}
        case _:
            return {claim: dict(_TEAM_A_IDENTITY)}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", list(_CACHED_ROUTE_BODIES))
async def test_exact_cache_reply_is_reused_by_its_own_key_and_never_served_to_another_key(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    body: Final = _CACHED_ROUTE_BODIES[path]
    assert await _served_text(path, _ORG_A_TEAM_A, body, "team a reply") == "team a reply"
    assert await _served_text(path, _ORG_A_TEAM_A, body, "fresh team a reply") == "team a reply"
    assert await _served_text(path, _ORG_A_TEAM_A_SECOND_KEY, body, "second key reply") == "second key reply"
    assert await _served_text(path, _ORG_B_TEAM_B, body, "team b reply") == "team b reply"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", list(_CACHED_ROUTE_BODIES))
async def test_team_scope_shares_an_exact_cache_reply_within_a_team_and_never_with_another_team(
    path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    body: Final = _CACHED_ROUTE_BODIES[path]
    team: Final = ExactCacheScope.TEAM
    assert await _served_text(path, _ORG_A_TEAM_A, body, "team a reply", team) == "team a reply"
    assert await _served_text(path, _ORG_A_TEAM_A_SECOND_KEY, body, "second key reply", team) == "team a reply"
    assert await _served_text(path, _ORG_B_TEAM_B, body, "team b reply", team) == "team b reply"


@pytest.mark.asyncio
async def test_exact_cache_entry_written_before_partitioning_is_not_served_to_a_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    path: Final = "/v1/chat/completions"
    assert await _sdk_text(path, _SKY_BODY, "written before the upgrade") == "written before the upgrade"
    assert litellm.cache.get_cache(cache_key=_SKY_UNSCOPED_KEY) is not None
    assert await _served_text(path, _ORG_A_TEAM_A, _SKY_BODY, "fresh reply") == "fresh reply"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claim", ["cache_key", "preset_cache_key", "metadata", "litellm_metadata", "litellm_params_identity"]
)
@pytest.mark.parametrize("path", list(_CACHED_ROUTE_BODIES))
async def test_client_body_cannot_read_or_write_another_teams_exact_cache_entry(
    path: str, claim: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    body: Final = _CACHED_ROUTE_BODIES[path]
    team_a_cache_key: Final = litellm.cache.get_cache_key(**await _proxy_request(path, _ORG_A_TEAM_A, body))
    team_b_body: Final = {**body, **_team_a_claim(claim, team_a_cache_key)}
    assert await _served_text(path, _ORG_B_TEAM_B, team_b_body, "team b reply") == "team b reply"
    assert await _served_text(path, _ORG_A_TEAM_A, body, "team a reply") == "team a reply"
    assert await _served_text(path, _ORG_B_TEAM_B, team_b_body, "fresh team b reply") == "team b reply"


_SIBLING_CALL_ROUTES: Final = {
    "stream": "/v1/chat/completions",
    "embeddings": "/v1/embeddings",
    "completions": "/v1/completions",
    "rerank": "/v1/rerank",
    "transcription": "/v1/audio/transcriptions",
    "responses_bridged_to_chat": "/v1/responses",
}
_SIBLING_CALL_BODIES: Final = {
    "stream": {"model": "gpt-5.6", "messages": [{"role": "user", "content": "sky?"}]},
    "embeddings": {"model": "text-embedding-3-small", "input": ["red", "blue"]},
    "completions": {"model": "gpt-3.5-turbo-instruct", "prompt": "sky?"},
    "rerank": {"model": "cohere/rerank-english-v3.0", "query": "sky?", "documents": ["blue", "red"]},
    "transcription": {"model": "whisper-1"},
    "responses_bridged_to_chat": {"model": "gpt-5.6", "input": "sky?"},
}


def _sibling_reply(call: str, reply_number: int) -> object:
    match call:
        case "embeddings":
            return [[float(reply_number), 0.0], [float(reply_number), 1.0]]
        case "rerank":
            return f"rerank-{reply_number}"
        case _:
            return f"reply {reply_number}"


def _fake_provider(call: str, reply_number: int) -> httpx.MockTransport:
    def reply(request: httpx.Request) -> httpx.Response:
        match call:
            case "embeddings":
                vectors: Final = _sibling_reply(call, reply_number)
                assert isinstance(vectors, list)
                return httpx.Response(
                    200,
                    json={
                        "object": "list",
                        "model": "text-embedding-3-small",
                        "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
                        "usage": {"prompt_tokens": 2, "total_tokens": 2},
                    },
                )
            case "rerank":
                return httpx.Response(
                    200,
                    json={
                        "id": _sibling_reply(call, reply_number),
                        "results": [{"index": 0, "relevance_score": 0.9}],
                        "meta": {"billed_units": {"search_units": 1}},
                    },
                )
            case _:
                return httpx.Response(200, json={"text": _sibling_reply(call, reply_number)})

    return httpx.MockTransport(reply)


def _fake_openai(call: str, reply_number: int) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="test-provider-key",
        base_url="https://api.openai.com/v1",
        http_client=httpx.AsyncClient(transport=_fake_provider(call, reply_number)),
    )


async def _call_and_read(call: str, data: Mapping[str, object], reply_number: int) -> object:
    mock_reply: Final = _sibling_reply(call, reply_number)
    match call:
        case "stream":
            stream: Final = await litellm.acompletion(**data, stream=True, mock_response=mock_reply)
            return "".join([chunk.choices[0].delta.content or "" async for chunk in stream])
        case "embeddings":
            embedded: Final = await litellm.aembedding(**data, client=_fake_openai(call, reply_number))
            return [item["embedding"] for item in embedded.data]
        case "completions":
            completed: Final = await litellm.atext_completion(**data, mock_response=mock_reply)
            return completed.choices[0].text
        case "rerank":
            client: Final = AsyncHTTPHandler(transport=_fake_provider(call, reply_number))
            return (await litellm.arerank(**data, api_key="co-test", client=client)).id
        case "transcription":
            audio: Final = io.BytesIO(b"RIFF0000WAVEfmt ")
            audio.name = "standup.wav"
            transcribed: Final = await litellm.atranscription(
                **data, file=audio, client=_fake_openai(call, reply_number)
            )
            return transcribed.text
        case _:
            response: Final = await litellm.aresponses(**data, use_chat_completions_api=True, mock_response=mock_reply)
            return response.output[0].content[0].text


async def _sibling_served(
    call: str, caller: UserAPIKeyAuth, reply_number: int, exact_cache_scope: ExactCacheScope | None = None
) -> object:
    """What the caller reads back when the provider would answer reply ``reply_number``"""
    data: Final = await _proxy_request(
        _SIBLING_CALL_ROUTES[call], caller, _SIBLING_CALL_BODIES[call], exact_cache_scope
    )
    served: Final = await _call_and_read(call, data, reply_number)
    await asyncio.sleep(0)  # lets the stream's end-of-stream cache task start
    await asyncio.gather(*_PENDING_CACHE_WRITES)
    return served


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "base_keys"),
    [
        ("stream", ["526b721e5e28538e02aba4c8e55928242a35eba1f600246741bd3333d63d2577"]),
        (
            "embeddings",
            [
                "017e746fdfb72ffe0ab5a5cc08e17221b40722ad7818514d374c1b9364382cbd",
                "5aade3595ec8f29dc91e7124582bde462b152bf949ed4d847ad300d7cd4eb980",
            ],
        ),
        ("completions", ["ac8576eea06d6e8da222345c4426fd9b348ccbbbba0aa36eeff73a4e2abe28ea"]),
        ("rerank", ["a0f5dbc0820a31802d529f5e00b27d0dd2f4c94e7a43029d374c5c589624989c"]),
        ("transcription", ["45142f31dc82dfe203bd0b05d8c499d344dffd75e5f6e543112f7a6442e5cf10"]),
        ("responses_bridged_to_chat", ["cdf7019c30849a7514cfb24b401e8c8442c441faf0177fdc71a7371e1e79a3e6"]),
    ],
)
async def test_sibling_call_types_cache_each_team_under_its_base_key_inside_its_partition(
    call: str, base_keys: Sequence[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    team: Final = ExactCacheScope.TEAM
    assert await _sibling_served(call, _ORG_A_TEAM_A, 1, team) == _sibling_reply(call, 1)
    assert await _sibling_served(call, _ORG_A_TEAM_A_SECOND_KEY, 2, team) == _sibling_reply(call, 1)
    assert await _sibling_served(call, _ORG_B_TEAM_B, 3, team) == _sibling_reply(call, 3)
    partitions: Final = [
        LiteLLMProxyRequestSetup.get_exact_cache_partition(caller, team) for caller in (_ORG_A_TEAM_A, _ORG_B_TEAM_B)
    ]
    stored: Final = [
        litellm.cache.get_cache(cache_key=f"{key}:{partition}") is not None
        for partition in partitions
        for key in base_keys
    ]
    assert stored == [True] * len(stored)
    assert [litellm.cache.get_cache(cache_key=key) for key in base_keys] == [None] * len(base_keys)


_CHOSEN_CACHE_KEY_FIELDS: Final = {
    "cache_key": {"cache_key": "release-notes"},
    "preset_cache_key": {"litellm_params": {"preset_cache_key": "release-notes"}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [None, ExactCacheScope.TEAM], ids=["key", "team"])
async def test_proxy_keeps_client_cache_keys_in_the_request(scope: ExactCacheScope | None) -> None:
    body: Final = {"model": "gpt-5.6", "cache_key": "chosen-key", "litellm_params": {"preset_cache_key": "chosen"}}
    updated: Final = await _proxy_request("/v1/chat/completions", _ORG_B_TEAM_B, body, scope)
    assert (updated.get("cache_key"), updated.get("litellm_params")) == ("chosen-key", {"preset_cache_key": "chosen"})


@pytest.mark.asyncio
@pytest.mark.parametrize("field", list(_CHOSEN_CACHE_KEY_FIELDS))
async def test_client_chosen_cache_key_is_reused_by_its_caller_and_never_by_another_caller(
    field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    path: Final = "/v1/chat/completions"
    launch: Final = {**_CACHED_ROUTE_BODIES[path], **_CHOSEN_CACHE_KEY_FIELDS[field]}
    other_question: Final = {**_SKY_BODY, **_CHOSEN_CACHE_KEY_FIELDS[field]}
    assert await _served_text(path, _ORG_A_TEAM_A, launch, "team a reply") == "team a reply"
    assert await _served_text(path, _ORG_A_TEAM_A, other_question, "fresh team a reply") == "team a reply"
    assert await _served_text(path, _ORG_B_TEAM_B, launch, "team b reply") == "team b reply"
    team_a: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(_ORG_A_TEAM_A, ExactCacheScope.KEY)
    assert litellm.cache.get_cache(cache_key=f"release-notes:{team_a}") is not None
    assert litellm.cache.get_cache(cache_key="release-notes") is None


_SKY_BODY: Final = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "What color is the sky?"}]}
_SKY_UNSCOPED_KEY: Final = "0cccdb277bfd0d1637a4a033621e2d60a57e0188ce818e263771cb80bd3ff9a9"


def _caller(
    org: str | None, team: str | None, key: str | None, user: str | None, email: str | None = None
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key=key, org_id=org, team_id=team, user_id=user, user_email=email)


async def _sky_cache_key(caller: UserAPIKeyAuth, exact_cache_scope: ExactCacheScope | None = None) -> str:
    request_data: Final = await _proxy_request("/v1/chat/completions", caller, _SKY_BODY, exact_cache_scope)
    response_cache: Final = litellm.cache
    assert response_cache is not None
    return response_cache.get_cache_key(**request_data)


_SAME: Final = (True, False)
_DIFFERENT: Final = (False, False)
_TEAM: Final = ExactCacheScope.TEAM
_KEY: Final = ExactCacheScope.KEY
_UI: Final = UI_SESSION_TOKEN_TEAM_ID


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "first", "second", "expected"),
    [
        (None, ("org-a", "team-a", "hash-a1", "user-1"), ("org-a", "team-a", "hash-a1", "user-1"), _SAME),
        (None, ("org-a", "team-a", "hash-a1", "user-1"), ("org-a", "team-a", "hash-a2", "user-2"), _DIFFERENT),
        (_KEY, ("org-a", "team-a", "hash-a1", "user-1"), ("org-a", "team-a", "hash-a1", "user-1"), _SAME),
        (_KEY, ("org-a", "team-a", "hash-a1", "user-1"), ("org-a", "team-a", "hash-a2", "user-1"), _DIFFERENT),
        (_KEY, ("org-a", "team-a", None, "user-1"), ("org-a", "team-a", None, "user-2"), _DIFFERENT),
        (_KEY, ("org-a", None, "hash-1", "user-1"), ("org-a", None, "hash-2", "user-1"), _DIFFERENT),
        (_KEY, ("org-a", "team-a", "hash-1", "user-1"), ("org-b", "team-b", "hash-1", "user-1"), _DIFFERENT),
        (_KEY, (None, None, None, None, "ada@example.com"), (None, None, None, None, "ada@example.com"), _SAME),
        (_KEY, (None, None, None, None, "ada@example.com"), (None, None, None, None, "bob@example.com"), _DIFFERENT),
        (_TEAM, ("org-a", "team-a", "hash-a1", "user-1"), ("org-a", "team-a", "hash-a2", "user-2"), _SAME),
        (_TEAM, ("org-a", "team-a", "hash-a1", "user-1"), ("org-b", "team-a", "hash-a2", "user-2"), _SAME),
        (_TEAM, ("org-a", "team-a", "hash-a1", "user-1"), (None, "team-a", "hash-a2", "user-2"), _SAME),
        (_TEAM, ("org-a", "team-a", "hash-a1", "user-1"), ("org-a", "team-b", "hash-b", "user-3"), _DIFFERENT),
        (_TEAM, ("org-a", None, "hash-1", "user-1"), ("org-a", None, "hash-1", "user-1"), _SAME),
        (_TEAM, ("org-a", None, "hash-1", "user-1"), ("org-a", None, "hash-2", "user-1"), _DIFFERENT),
        (_TEAM, (None, _UI, "session-1", "user-x"), (None, _UI, "session-2", "user-x"), _DIFFERENT),
        (_TEAM, (None, "", "session-1", "user-x"), (None, "", "session-2", "user-x"), _DIFFERENT),
        (_TEAM, ("org-a", None, "hash-1", "user-1"), ("org-a", "team-a", "hash-1", "user-1"), _DIFFERENT),
    ],
    ids=[
        "default-one-key",
        "default-two-keys-one-team",
        "key-one-key",
        "key-two-keys-one-user",
        "key-keyless-two-users",
        "key-no-team-one-user-two-keys",
        "key-one-key-hash-two-teams",
        "key-email-only-one-email",
        "key-email-only-two-emails",
        "team-two-keys-one-team",
        "team-one-team-two-orgs",
        "team-one-team-org-and-no-org",
        "team-two-teams",
        "team-no-team-one-key",
        "team-no-team-falls-back-to-the-key",
        "team-ui-session-falls-back-to-the-key",
        "team-empty-team-falls-back-to-the-key",
        "team-no-team-user-and-the-same-user-in-a-team",
    ],
)
async def test_exact_cache_partition_follows_the_scope_and_the_caller(
    scope: ExactCacheScope | None,
    first: tuple[str | None, ...],
    second: tuple[str | None, ...],
    expected: tuple[bool, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    first_key: Final = await _sky_cache_key(_caller(*first), scope)
    second_key: Final = await _sky_cache_key(_caller(*second), scope)
    assert (first_key == second_key, _SKY_UNSCOPED_KEY in (first_key, second_key)) == expected


_NO_KEY_OR_USER_CALLERS: Final = {
    "role-only": UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN),
    "team-only": UserAPIKeyAuth(team_id="team-a"),
    "org-and-team-only": UserAPIKeyAuth(org_id="org-a", team_id="team-a"),
    "org-only": UserAPIKeyAuth(org_id="org-a"),
    "ui-placeholder-team": UserAPIKeyAuth(team_id=UI_SESSION_TOKEN_TEAM_ID),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", list(_CACHED_ROUTE_BODIES))
@pytest.mark.parametrize("caller", list(_NO_KEY_OR_USER_CALLERS))
async def test_caller_without_a_key_or_user_never_reads_or_writes_the_exact_cache(
    caller: str, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    response_cache: Final = Cache(type=LiteLLMCacheType.LOCAL)
    monkeypatch.setattr(litellm, "cache", response_cache)
    auth: Final = _NO_KEY_OR_USER_CALLERS[caller]
    body: Final = _CACHED_ROUTE_BODIES[path]
    assert await _sdk_text(path, body, "unscoped reply") == "unscoped reply"
    unscoped_entries: Final = list(response_cache.cache.cache_dict)
    served: Final = [await _served_text(path, auth, body, reply) for reply in ("first reply", "second reply")]
    assert (served, list(response_cache.cache.cache_dict)) == (["first reply", "second reply"], unscoped_entries)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["role-only", "ui-placeholder-team"])
async def test_team_scope_caller_without_a_team_key_or_user_never_reads_the_exact_cache(
    caller: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    auth: Final = _NO_KEY_OR_USER_CALLERS[caller]
    path: Final = "/v1/chat/completions"
    served: Final = [
        await _served_text(path, auth, _SKY_BODY, reply, ExactCacheScope.TEAM) for reply in ("first", "second")
    ]
    assert served == ["first", "second"]


@pytest.mark.asyncio
async def test_no_exact_cache_partition_is_stamped_without_a_response_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "cache", None)
    request_data: Final = await _proxy_request("/v1/chat/completions", _ORG_A_TEAM_A, _SKY_BODY)
    assert EXACT_CACHE_PARTITION_METADATA_KEY not in request_data["metadata"]


_S3_CACHE_PARAMS: Final = {"type": "s3", "s3_bucket_name": "response-cache", "s3_region_name": "us-east-1"}


@pytest.mark.parametrize(
    ("cache_params", "current_scope", "expected_scope"),
    [
        ({**_S3_CACHE_PARAMS, "exact_cache_scope": "team"}, ExactCacheScope.KEY, ExactCacheScope.TEAM),
        (_S3_CACHE_PARAMS, ExactCacheScope.KEY, ExactCacheScope.KEY),
        (_S3_CACHE_PARAMS, ExactCacheScope.TEAM, ExactCacheScope.TEAM),
    ],
    ids=["set", "default", "reinit-without-the-key-keeps-the-current-scope"],
)
def test_init_cache_reads_exact_cache_scope_and_keeps_it_out_of_the_cache_backend(
    cache_params: Mapping[str, object],
    current_scope: ExactCacheScope,
    expected_scope: ExactCacheScope,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.s3_cache import S3Cache
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "cache", None)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", None)
    for redis_target in ("REDIS_HOST", "REDIS_URL", "REDIS_CLUSTER_NODES", "REDIS_SENTINEL_NODES"):
        monkeypatch.delenv(redis_target, raising=False)
    proxy_config: Final = proxy_server.ProxyConfig()
    proxy_config.exact_cache_scope = current_scope
    proxy_config.init_cache(cache_params=dict(cache_params))
    assert litellm.cache is not None
    assert isinstance(litellm.cache.cache, S3Cache)
    assert proxy_config.exact_cache_scope == expected_scope


@pytest.mark.parametrize("unknown_scope", ["org", "shared"])
def test_init_cache_rejects_an_unknown_exact_cache_scope(unknown_scope: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import ProxyConfig

    monkeypatch.setattr(litellm, "cache", None)
    proxy_config: Final = ProxyConfig()
    with pytest.raises(ValueError, match=f"'{unknown_scope}' is not a valid ExactCacheScope"):
        proxy_config.init_cache(cache_params={"type": "local", "exact_cache_scope": unknown_scope})
    assert litellm.cache is None
    assert proxy_config.exact_cache_scope == ExactCacheScope.KEY


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_folds_litellm_metadata_into_metadata_on_chat_routes():
    data = {
        "model": "gpt-3.5-turbo",
        "metadata": {"tags": ["from-metadata"]},
        "litellm_metadata": {"trace_id": "abc", "tags": ["from-litellm-metadata"]},
    }

    updated = await add_litellm_data_to_request(
        data=data,
        request=_make_chat_request_mock(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert "litellm_metadata" not in updated
    assert updated["metadata"]["trace_id"] == "abc"
    assert updated["metadata"]["tags"] == ["from-metadata", "from-litellm-metadata"]


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_keeps_litellm_metadata_on_litellm_metadata_routes():
    data = {"model": "claude-sonnet-5", "litellm_metadata": {"trace_id": "abc"}}

    updated = await add_litellm_data_to_request(
        data=data,
        request=_make_request_mock("/v1/messages", {"Content-Type": "application/json"}),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["litellm_metadata"]["trace_id"] == "abc"


def _stamp_model_access_groups(matched_model_access_groups, metadata_variable_name="metadata"):
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed-key")
    user_api_key_dict.matched_model_access_groups = matched_model_access_groups
    return LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={metadata_variable_name: {}},
        user_api_key_dict=user_api_key_dict,
        _metadata_variable_name=metadata_variable_name,
    )[metadata_variable_name]


def test_matched_model_access_groups_are_stamped_into_request_metadata():
    """The post-call spend writer reads the groups off request metadata, not off UserAPIKeyAuth."""
    stamped = _stamp_model_access_groups(["tier-a", "tier-b"])

    assert stamped[MODEL_ACCESS_GROUP_METADATA_KEY] == ["tier-a", "tier-b"]
    assert MODEL_ACCESS_GROUP_METADATA_KEY not in _stamp_model_access_groups(None)


def test_stamped_model_access_groups_survive_the_litellm_metadata_merge():
    """
    The key must keep its ``user_api_key`` prefix: when a request carries both metadata dicts,
    get_litellm_metadata_from_kwargs returns litellm_metadata and copies a key over from metadata
    only when that substring is in its name, so an unprefixed key is silently dropped.
    """
    kwargs = {
        "litellm_params": {
            "metadata": _stamp_model_access_groups(["tier-a"]),
            "litellm_metadata": {"trace_id": "abc"},
        }
    }

    assert get_litellm_metadata_from_kwargs(kwargs)[MODEL_ACCESS_GROUP_METADATA_KEY] == ["tier-a"]


def _request_for(path: str) -> MagicMock:
    request = MagicMock(spec=Request)
    request.scope = {"path": path}
    request.url = MagicMock()
    request.url.path = path
    request.url.__str__.return_value = f"http://localhost{path}"
    request.method = "POST"
    request.query_params = {}
    request.headers = {"Content-Type": "application/json"}
    request.client = MagicMock()
    request.client.host = "127.0.0.1"
    return request


def _spend_log_session_id(data: dict[str, object], metadata_key: str = "metadata") -> str | None:
    """Resolve session_id the way LiteLLM_SpendLogs does, reading the omit decision stamped on the request."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
    from litellm.proxy.spend_tracking.spend_tracking_utils import _get_session_id_for_spend_log

    metadata = data[metadata_key]
    assert isinstance(metadata, dict)
    litellm_params = get_litellm_params(
        litellm_session_id=str(data["litellm_session_id"]) if "litellm_session_id" in data else None,
        litellm_trace_id=str(data["litellm_trace_id"]) if "litellm_trace_id" in data else None,
        metadata=metadata,
    )
    trace_id = StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
        logging_obj=SimpleNamespace(litellm_trace_id="per-call-random-trace-id"),
        litellm_params=litellm_params,
    )
    return _get_session_id_for_spend_log(
        kwargs={},
        metadata=metadata,
        standard_logging_payload={"trace_id": trace_id},
        omit_when_missing=bool(metadata.get(SESSION_ID_OMITTED_METADATA_KEY)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("request_correlation_in_logs", [False, True])
async def test_missing_session_id_generate_makes_spend_log_and_callback_session_ids_agree(
    monkeypatch: pytest.MonkeyPatch, request_correlation_in_logs: bool
):
    """Without a session header, SpendLogs.session_id and the metadata.session_id that Langfuse logs
    must be the same generated id, so cross-referencing the two by session_id works. The id is marked
    as generated so affinity consumers (Fireworks x-session-affinity, router session pins) skip it."""
    monkeypatch.setattr(litellm, "request_correlation_in_logs", request_correlation_in_logs)
    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}

    updated = await add_litellm_data_to_request(
        data=data,
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "generate"},
    )

    callback_session_id = updated["metadata"]["session_id"]
    assert isinstance(callback_session_id, str) and len(callback_session_id) == 36
    assert _spend_log_session_id(updated) == callback_session_id
    assert updated["metadata"][SESSION_ID_GENERATED_METADATA_KEY] is True
    assert (
        get_fireworks_session_id({"litellm_session_id": updated["litellm_session_id"], "metadata": updated["metadata"]})
        is None
    )


@pytest.mark.asyncio
async def test_missing_session_id_unset_keeps_legacy_divergence():
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": []},
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={},
    )

    assert "session_id" not in updated["metadata"]
    assert "litellm_session_id" not in updated
    assert _spend_log_session_id(updated) == "per-call-random-trace-id"


@pytest.mark.asyncio
async def test_missing_session_id_omit_leaves_spend_log_session_id_null():
    """Under `omit` a traceparent still becomes the trace id but never a session id, so SpendLogs and
    Langfuse agree on having no session."""
    request = _request_for("/v1/chat/completions")
    request.headers = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    assert "session_id" not in updated["metadata"]
    assert updated["litellm_trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert updated["metadata"][SESSION_ID_OMITTED_METADATA_KEY] is True
    assert _spend_log_session_id(updated) is None


@pytest.mark.asyncio
async def test_missing_session_id_omit_keeps_client_supplied_session_id():
    request = _request_for("/v1/chat/completions")
    request.headers = {"x-litellm-session-id": "client-session-1"}

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    assert updated["metadata"]["session_id"] == "client-session-1"
    assert _spend_log_session_id(updated) == "client-session-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "client_body"),
    [
        ("/v1/chat/completions", {"model": "gpt-4o", "messages": [], "metadata": {"session_id": ""}}),
        ("/v1/responses", {"model": "gpt-4o", "input": "hi"}),
    ],
)
async def test_missing_session_id_reject_accepts_baggage_session_id(path: str, client_body: dict[str, object]):
    request = _request_for(path)
    request.headers = {"baggage": "session.id=baggage-session-42"}

    updated = await add_litellm_data_to_request(
        data=client_body,
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "reject"},
    )

    assert updated["litellm_session_id"] == "baggage-session-42"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
@pytest.mark.parametrize("policy", [None, "reject", "generate"])
async def test_promoted_caller_trace_ids_beat_traceparent_and_baggage(path: str, policy: str | None):
    request = _request_for(path)
    request.headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "baggage": "session.id=baggage-session-42",
    }

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "metadata": {"trace_id": "caller-trace", "session_id": "caller-session"}},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": policy} if policy else {},
    )

    assert updated["litellm_metadata"]["trace_id"] == "caller-trace"
    assert updated["litellm_metadata"]["session_id"] == "caller-session"


@pytest.mark.asyncio
async def test_missing_session_id_reject_ignores_requester_session_id_shadowed_by_empty_litellm_metadata():
    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data={
                "model": "gpt-4o",
                "input": "hi",
                "metadata": {"session_id": "caller-session"},
                "litellm_metadata": {"session_id": ""},
            },
            request=_request_for("/v1/responses"),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={"missing_session_id": "reject"},
        )
    assert exc_info.value.code == "400"


def test_add_litellm_metadata_from_request_headers_empty_litellm_metadata_field_falls_back_to_headers():
    headers = {
        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        "baggage": "session.id=baggage-session-42",
    }
    data = {
        "metadata": {"trace_id": "caller-trace", "session_id": "caller-session"},
        "litellm_metadata": {"trace_id": "", "session_id": ""},
    }
    LiteLLMProxyRequestSetup.add_litellm_metadata_from_request_headers(
        headers=headers, data=data, _metadata_variable_name="litellm_metadata"
    )
    assert data["litellm_trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert data["litellm_session_id"] == "baggage-session-42"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_body",
    [
        {"model": "gpt-4o", "messages": [], "litellm_session_id": "cust-sess-1"},
        {"model": "gpt-4o", "messages": [], "litellm_session_id": "cust-sess-1", "metadata": {"trace_id": "trace-1"}},
    ],
)
async def test_missing_session_id_omit_keeps_body_litellm_session_id(
    monkeypatch: pytest.MonkeyPatch, client_body: dict[str, object]
):
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup

    monkeypatch.setattr(litellm, "request_correlation_in_logs", True)

    updated = await add_litellm_data_to_request(
        data=client_body,
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    callback_session_id = StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
        logging_obj=SimpleNamespace(litellm_session_id=""),
        litellm_params=get_litellm_params(litellm_session_id="cust-sess-1", metadata=updated["metadata"]),
    )
    assert callback_session_id == "cust-sess-1"
    assert updated["metadata"]["session_id"] == "cust-sess-1"
    assert _spend_log_session_id(updated) == "cust-sess-1"


@pytest.mark.asyncio
async def test_missing_session_id_omit_body_litellm_session_id_does_not_override_metadata_session_id():
    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-4o",
            "messages": [],
            "litellm_session_id": "cust-sess-1",
            "metadata": {"session_id": "meta-sess-1"},
        },
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    assert updated["metadata"]["session_id"] == "meta-sess-1"
    assert _spend_log_session_id(updated) == "meta-sess-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
async def test_missing_session_id_omit_keeps_metadata_session_id_on_litellm_metadata_routes(path: str):
    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-4o",
            "input": "hi",
            "litellm_session_id": "cust-sess-1",
            "metadata": {"session_id": "meta-sess-1"},
        },
        request=_request_for(path),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    assert updated["litellm_metadata"]["session_id"] == "meta-sess-1"
    assert _spend_log_session_id(updated, "litellm_metadata") == "meta-sess-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
async def test_missing_session_id_omit_keeps_body_litellm_session_id_on_litellm_metadata_routes(path: str):
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "input": "hi", "litellm_session_id": "cust-sess-1"},
        request=_request_for(path),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    assert updated["litellm_metadata"]["session_id"] == "cust-sess-1"
    assert _spend_log_session_id(updated, "litellm_metadata") == "cust-sess-1"


@pytest.mark.asyncio
async def test_missing_session_id_omit_ignores_empty_body_litellm_session_id():
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": [], "litellm_session_id": ""},
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "omit"},
    )

    assert "session_id" not in updated["metadata"]
    assert _spend_log_session_id(updated) is None


@pytest.mark.asyncio
async def test_missing_session_id_generate_reuses_traceparent_trace_id():
    """A W3C traceparent already decides SpendLogs.session_id, so the callback session id must reuse it."""
    request = _request_for("/v1/chat/completions")
    request.headers = {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"}

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "generate"},
    )

    assert updated["metadata"]["session_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert _spend_log_session_id(updated) == "4bf92f3577b34da6a3ce929d0e0e4736"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/messages"])
@pytest.mark.parametrize(
    "headers",
    [
        {"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
        {},
    ],
    ids=["with_traceparent", "no_traceparent"],
)
async def test_missing_session_id_generate_reuses_promoted_caller_trace_id(path: str, headers: dict[str, str]):
    request = _request_for(path)
    request.headers = headers

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "input": "hi", "metadata": {"trace_id": "caller-trace"}},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "generate"},
    )

    caller_trace_msg: Final = "generate must derive the session from the caller's un-promoted metadata.trace_id"
    assert updated["litellm_session_id"] == "caller-trace", caller_trace_msg
    assert updated["litellm_metadata"]["session_id"] == "caller-trace", caller_trace_msg
    assert updated["litellm_metadata"][SESSION_ID_GENERATED_METADATA_KEY] is True, (
        "the derived session id must still be marked generated"
    )
    assert _spend_log_session_id(updated, "litellm_metadata") == "caller-trace", (
        "spend log and callback session ids must agree on the caller trace id"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["generate", "reject"])
async def test_missing_session_id_policy_promotes_caller_session_to_root_field(policy: str):
    """A caller-supplied usable session id satisfies the missing_session_id policies on
    litellm_metadata routes (where it is not yet the managed metadata field) and must also
    land on the root ``litellm_session_id`` field: consumers that read the root field
    (router fallbacks, spend logs, sandbox reuse) otherwise mint a fresh uuid4 per request."""
    request = _request_for("/v1/responses")

    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-4o",
            "input": "hi",
            "litellm_trace_id": "root-trace-42",
            "metadata": {"session_id": "caller-session-42"},
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": policy},
    )

    assert updated["litellm_trace_id"] == "root-trace-42"
    assert updated["litellm_session_id"] == "caller-session-42"
    assert updated["litellm_metadata"]["session_id"] == "caller-session-42"
    assert SESSION_ID_GENERATED_METADATA_KEY not in updated["litellm_metadata"]


@pytest.mark.asyncio
async def test_missing_session_id_generate_ignores_non_string_caller_session_id():
    """A non-string session id is not a usable session: the generate policy must fall through
    to generation instead of letting an unusable value strand the root session field."""
    request = _request_for("/v1/responses")

    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-4o",
            "input": "hi",
            "litellm_trace_id": "root-trace-42",
            "metadata": {"session_id": 4815162342},
        },
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "generate"},
    )

    assert updated["litellm_session_id"] == "root-trace-42"
    assert updated["litellm_metadata"]["session_id"] == "root-trace-42"
    assert updated["litellm_metadata"][SESSION_ID_GENERATED_METADATA_KEY] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["generate", "reject"])
async def test_missing_session_id_policy_keeps_client_supplied_session_id(policy: str):
    request = _request_for("/v1/chat/completions")
    request.headers = {"x-litellm-session-id": "client-session-1"}

    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": []},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": policy},
    )

    assert updated["litellm_session_id"] == "client-session-1"
    assert updated["metadata"]["session_id"] == "client-session-1"
    assert _spend_log_session_id(updated) == "client-session-1"
    assert SESSION_ID_GENERATED_METADATA_KEY not in updated["metadata"]
    assert (
        get_fireworks_session_id({"litellm_session_id": "client-session-1", "metadata": updated["metadata"]})
        == "client-session-1"
    )


@pytest.mark.asyncio
async def test_missing_session_id_reject_accepts_body_metadata_session_id():
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": [], "metadata": {"session_id": "body-session-1"}},
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "reject"},
    )

    assert updated["metadata"]["session_id"] == "body-session-1"


@pytest.mark.asyncio
async def test_missing_session_id_reject_accepts_bedrock_request_metadata_session_id():
    updated: Final = await add_litellm_data_to_request(
        data=_bedrock_passthrough_data({"messages": [], "requestMetadata": {"threadId": "thread-abc-123"}}),
        request=_request_for("/bedrock/model/us.anthropic.claude-haiku-4-5-20251001-v1:0/converse"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "reject"},
    )

    assert _spend_log_session_id(updated, "litellm_metadata") == "thread-abc-123"


@pytest.mark.asyncio
async def test_missing_session_id_reject_returns_400_without_session_id():
    with pytest.raises(ProxyException) as exc_info:
        await add_litellm_data_to_request(
            data={"model": "gpt-4o", "messages": []},
            request=_request_for("/v1/chat/completions"),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings={"missing_session_id": "reject"},
        )

    assert exc_info.value.code == "400"
    assert exc_info.value.param == "session_id"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp/", "/mcp/tools", "/key/health"])
async def test_missing_session_id_policy_skips_non_inference_routes(path: str):
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o"},
        request=_request_for(path),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "reject"},
    )

    assert "session_id" not in updated["metadata"]


@pytest.mark.asyncio
async def test_missing_session_id_unknown_value_is_ignored():
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": []},
        request=_request_for("/v1/chat/completions"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"missing_session_id": "typo"},
    )

    assert "session_id" not in updated["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path, sent_in, metadata_key, general_settings",
    [
        ("/v1/chat/completions", "metadata", "metadata", {}),
        ("/v1/chat/completions", "litellm_metadata", "metadata", {}),
        ("/v1/chat/completions", "litellm_metadata", "metadata", {"missing_session_id": "generate"}),
        ("/v1/messages", "litellm_metadata", "litellm_metadata", {}),
        ("/v1/messages", "metadata", "litellm_metadata", {}),
        ("/mcp/tools", "metadata", "metadata", {"missing_session_id": "omit"}),
        ("/mcp/tools", "litellm_metadata", "metadata", {"missing_session_id": "omit"}),
    ],
)
async def test_client_supplied_omit_marker_never_reaches_the_spend_log(
    path: str, sent_in: str, metadata_key: str, general_settings: dict[str, str]
):
    """The omit marker is proxy-owned: only the pre-call policy may set it. A caller that sends it in either
    metadata bucket, including the one later merged into the route's bucket, must not be able to null out
    SpendLogs.session_id on a request the proxy did not omit."""
    updated = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": [], sent_in: {SESSION_ID_OMITTED_METADATA_KEY: True}},
        request=_request_for(path),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings=general_settings,
    )

    assert SESSION_ID_OMITTED_METADATA_KEY not in updated[metadata_key]
    assert _spend_log_session_id(updated, metadata_key) == (
        updated[metadata_key]["session_id"]
        if general_settings.get("missing_session_id") == "generate"
        else "per-call-random-trace-id"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("general_settings", [{}, {"missing_session_id": "generate"}])
@pytest.mark.parametrize(
    "path, metadata_key", [("/v1/chat/completions", "metadata"), ("/v1/messages", "litellm_metadata")]
)
async def test_client_supplied_generated_session_marker_keeps_its_session_out_of_totals(
    path: str, metadata_key: str, general_settings: dict[str, str]
):
    updated = await add_litellm_data_to_request(
        data={
            "model": "gpt-4o",
            "messages": [],
            "litellm_session_id": "caller-session",
            metadata_key: {"session_id": "caller-session", SESSION_ID_GENERATED_METADATA_KEY: True},
        },
        request=_request_for(path),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings=general_settings,
    )

    assert (
        caller_session_for_accounting(
            {"litellm_params": {"litellm_session_id": updated["litellm_session_id"], "metadata": updated[metadata_key]}}
        )
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("general_settings", [{}, {"missing_session_id": "omit"}])
@pytest.mark.parametrize("sent_in", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
async def test_client_supplied_inherited_session_marker_keeps_the_switchyard_session(
    path: str, sent_in: str, general_settings: dict[str, str]
):
    """The inherited-session marker is proxy-owned: only a proxy sub-call carries it. A caller that sends it must not
    take its own request out of session-scoped routing."""
    from litellm.router_strategy.switchyard_router.switchyard_router import switchyard_headers

    async def switchyard_session(client_metadata: dict[str, object]) -> str | None:
        updated = await add_litellm_data_to_request(
            data={"model": "gpt-4o", "messages": [], "litellm_session_id": "caller-session", sent_in: client_metadata},
            request=_request_for(path),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings=general_settings,
        )
        return switchyard_headers(updated).get("x-switchyard-session-id")

    unmarked: Final = await switchyard_session({})
    assert unmarked is not None
    assert await switchyard_session({SESSION_ID_INHERITED_METADATA_KEY: True}) == unmarked


def _fake_chatgpt_oauth_token(account_id: str) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account_id}, "exp": 4102444800}).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"{header}.{payload}.fake-signature"


CHATGPT_OAUTH_TOKEN = f"Bearer {_fake_chatgpt_oauth_token('acct-alice')}"
CHATGPT_ACCOUNT_ID_HEADER_NAME = "ChatGPT-Account-Id"
PLATFORM_API_KEY_BEARER = "Bearer sk-proj-fake-platform-key-0123456789"
CHATGPT_LEAK_TARGET_PROVIDERS = ["openai", "azure", "anthropic", "bedrock", "vertex_ai"]


def _codex_client_headers(
    authorization_header_name: str = "authorization", account_id: str | None = "acct-alice"
) -> dict:
    return {
        "content-type": "application/json",
        "originator": "codex_cli_rs",
        authorization_header_name: CHATGPT_OAUTH_TOKEN,
        **({CHATGPT_ACCOUNT_ID_HEADER_NAME: account_id} if account_id is not None else {}),
    }


def test_clean_headers_keeps_chatgpt_oauth_bearer_when_gateway_key_is_separate():
    result = clean_headers(
        headers=Headers({**_codex_client_headers(), "x-litellm-api-key": "sk-proxy-virtual-key"}),
        litellm_key_header_name="x-litellm-api-key",
        forward_llm_provider_auth_headers=False,
        authenticated_with_header="x-litellm-api-key",
    )

    assert result["authorization"] == CHATGPT_OAUTH_TOKEN
    assert "x-litellm-api-key" not in result


def test_clean_headers_drops_bearer_that_authenticated_to_the_gateway():
    result = clean_headers(
        headers=Headers({"authorization": CHATGPT_OAUTH_TOKEN, "content-type": "application/json"}),
        litellm_key_header_name=None,
        forward_llm_provider_auth_headers=False,
        authenticated_with_header="authorization",
    )

    assert _authorization_values(result) == []


@pytest.mark.parametrize("bearer", [PLATFORM_API_KEY_BEARER, "Bearer not.a-jwt", "Bearer a.bm90LWpzb24.c"])
def test_clean_headers_drops_non_chatgpt_bearers(bearer):
    result = clean_headers(
        headers=Headers({"authorization": bearer, "x-litellm-api-key": "sk-proxy-virtual-key"}),
        litellm_key_header_name="x-litellm-api-key",
        forward_llm_provider_auth_headers=False,
        authenticated_with_header="x-litellm-api-key",
    )

    assert _authorization_values(result) == []


@pytest.mark.parametrize("authorization_header_name", AUTHORIZATION_HEADER_CASINGS)
def test_chatgpt_oauth_credential_and_account_reach_chatgpt_provider(authorization_header_name):
    forwarded = _headers_forwarded_to(_codex_client_headers(authorization_header_name), "chatgpt")

    assert _authorization_values(forwarded) == [CHATGPT_OAUTH_TOKEN]
    assert forwarded[CHATGPT_ACCOUNT_ID_HEADER_NAME] == "acct-alice"


@pytest.mark.parametrize("custom_llm_provider", CHATGPT_LEAK_TARGET_PROVIDERS)
def test_chatgpt_oauth_credential_is_never_forwarded_to_other_providers(custom_llm_provider):
    forwarded = _headers_forwarded_to(_codex_client_headers(), custom_llm_provider)

    assert _authorization_values(forwarded) == []
    assert CHATGPT_OAUTH_TOKEN not in forwarded.values()
    assert CHATGPT_ACCOUNT_ID_HEADER_NAME not in forwarded


def test_chatgpt_account_header_is_not_forwarded_without_chatgpt_oauth_bearer():
    headers = {**_codex_client_headers(), "authorization": PLATFORM_API_KEY_BEARER}

    assert _headers_forwarded_to(headers, "chatgpt") == {}


def test_anthropic_oauth_bearer_does_not_reach_chatgpt_provider():
    assert _authorization_values(_headers_forwarded_to(_client_headers(), "chatgpt")) == []


def test_add_user_api_key_auth_to_request_metadata_attributes_a_cli_session_to_its_alias():
    data = {"model": "gpt-5.4-nano", "messages": [{"role": "user", "content": "hi"}], "litellm_metadata": {}}
    session = UserAPIKeyAuth(
        api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
        key_alias="cli-session-alice",
        user_id="alice",
        is_session_token=True,
    )

    metadata = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=data, user_api_key_dict=session, _metadata_variable_name="litellm_metadata"
    )["litellm_metadata"]

    assert metadata["user_api_key"] == "cli-session-alice"
    assert metadata["user_api_key_hash"] == "cli-session-alice"
    assert metadata["user_api_key_alias"] == "cli-session-alice"
    assert "Qm7xJ2kP9sLw4vT1nR8yAa" not in (metadata["user_api_key"], metadata["user_api_key_hash"])


def test_add_user_api_key_auth_to_request_metadata_keeps_the_hashed_token_for_virtual_keys():
    from litellm.proxy._types import hash_token

    data = {"model": "gpt-5.4-nano", "messages": [], "litellm_metadata": {}}
    hashed = hash_token("sk-virtual-key")
    virtual_key = UserAPIKeyAuth(api_key=hashed, key_alias="cli-session-alice", user_id="alice")

    metadata = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=data, user_api_key_dict=virtual_key, _metadata_variable_name="litellm_metadata"
    )["litellm_metadata"]

    assert metadata["user_api_key"] == hashed
    assert metadata["user_api_key_hash"] == hashed


_VIRTUAL_KEY_HASH: Final = hashlib.sha256(b"a virtual key").hexdigest()


def _by_custom_auth(caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
    return caller.model_copy(update={"authenticated_by_custom_auth": True})


def _by_trusted_header(caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
    return caller.model_copy(update={"via_trusted_header": True})


def _with_a_mapped_user_header(caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
    return LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        {"user_header_mappings": [{"header_name": "x-attribution", "litellm_user_role": "internal_user"}]},
        caller,
        {"x-attribution": "bob"},
    )


@pytest.mark.parametrize(
    ("caller", "logged_key"),
    [
        pytest.param(
            UserAPIKeyAuth(api_key=None, user_id="alice", team_id="team-1", jwt_claims={"sub": "alice"}),
            "jwt-session-alice",
            id="keyless_jwt_with_a_user",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=None, team_id="team-1", jwt_claims={"team_id": "team-1"}),
            None,
            id="keyless_jwt_without_a_user",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=None, user_id="a" * 512, jwt_claims={"sub": "a"}),
            f"jwt-session-{'a' * 512}",
            id="keyless_jwt_with_the_longest_unhashed_user_id",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=None, user_id="a" * 513, jwt_claims={"sub": "a"}),
            "jwt-session-sha256:02425c0f5b0dabf3d2b9115f3f7723a02ad8bcfb1534a0d231614fd42b8188f6",
            id="keyless_jwt_with_a_user_id_too_long_for_the_rollup_index",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=None, user_id="sha256:alice", jwt_claims={"sub": "sha256:alice"}),
            "jwt-session-sha256:20fab5f88774f62dccc48ad9e4e2b42e19d9aa6fb236ffab3f315489d6654829",
            id="keyless_jwt_with_a_user_id_spelled_like_a_hashed_one",
        ),
        pytest.param(
            _by_custom_auth(UserAPIKeyAuth(user_id="é" * 257, team_id="team-1")),
            "jwt-session-sha256:db33c4ce9e8a72562c8f24aa67b7abbabdb848426e8ddfff4ee08f6ae04d1b17",
            id="custom_auth_user_id_measured_in_bytes",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=_VIRTUAL_KEY_HASH, user_id="alice", jwt_claims={"sub": "alice"}),
            _VIRTUAL_KEY_HASH,
            id="jwt_mapped_to_a_virtual_key",
        ),
        pytest.param(
            UserAPIKeyAuth(
                api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
                key_alias="cli-session-alice",
                user_id="alice",
                is_session_token=True,
            ),
            "cli-session-alice",
            id="cli_session",
        ),
        pytest.param(
            UserAPIKeyAuth(api_key=None, token=_VIRTUAL_KEY_HASH, key_alias="admin-key", user_id="alice"),
            None,
            id="impersonated_user",
        ),
        pytest.param(
            _by_custom_auth(UserAPIKeyAuth(user_id="alice", team_id="team-1")),
            "jwt-session-alice",
            id="custom_auth_user_without_a_key",
        ),
        pytest.param(
            _by_custom_auth(UserAPIKeyAuth(team_id="team-1")),
            None,
            id="custom_auth_without_a_user_or_a_key",
        ),
        pytest.param(
            _by_custom_auth(UserAPIKeyAuth(api_key="partner-credential", user_id="alice")),
            "partner-credential",
            id="custom_auth_user_with_a_key",
        ),
        pytest.param(
            _by_custom_auth(UserAPIKeyAuth(token=_VIRTUAL_KEY_HASH, user_id="alice")),
            "jwt-session-alice",
            id="custom_auth_user_with_only_a_token",
        ),
        pytest.param(
            _by_trusted_header(UserAPIKeyAuth(user_id="alice", team_id="team-1")),
            "jwt-session-alice",
            id="trusted_header_user",
        ),
        pytest.param(
            _by_trusted_header(UserAPIKeyAuth(team_id="team-1")),
            None,
            id="trusted_header_team_without_a_user",
        ),
        pytest.param(
            UserAPIKeyAuth(user_id="alice", team_id="team-1"),
            None,
            id="internal_call_for_a_user_who_did_not_sign_in",
        ),
        pytest.param(
            _with_a_mapped_user_header(UserAPIKeyAuth(team_id="team-1", jwt_claims={"team_id": "team-1"})),
            "jwt-session-bob",
            id="keyless_jwt_whose_only_user_is_a_mapped_header",
        ),
        pytest.param(
            _with_a_mapped_user_header(_by_custom_auth(UserAPIKeyAuth(team_id="team-1"))),
            "jwt-session-bob",
            id="custom_auth_whose_only_user_is_a_mapped_header",
        ),
        pytest.param(
            _with_a_mapped_user_header(_by_trusted_header(UserAPIKeyAuth(team_id="team-1"))),
            "jwt-session-bob",
            id="trusted_header_team_whose_only_user_is_a_mapped_header",
        ),
        pytest.param(
            _with_a_mapped_user_header(_by_custom_auth(UserAPIKeyAuth(user_id="alice", team_id="team-1"))),
            "jwt-session-bob",
            id="signed_in_user_with_a_mapped_header",
        ),
        pytest.param(
            UserAPIKeyAuth.model_validate(
                {
                    "user_id": "alice",
                    "via_trusted_header": True,
                    "authenticated_by_custom_auth": True,
                    "metadata": {"via_trusted_header": True},
                }
            ),
            None,
            id="sign_in_markers_sent_as_input",
        ),
    ],
)
def test_add_user_api_key_auth_to_request_metadata_logs_a_sign_in_without_a_key_under_its_rows_user(
    caller: UserAPIKeyAuth, logged_key: str | None
):
    metadata: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"model": "gpt-5.4-nano", "messages": [], "litellm_metadata": {}},
        user_api_key_dict=caller,
        _metadata_variable_name="litellm_metadata",
    )["litellm_metadata"]

    assert metadata["user_api_key"] == logged_key
    assert metadata["user_api_key_hash"] == logged_key
    assert metadata["user_api_key_alias"] == caller.key_alias
    assert metadata["user_api_key_user_id"] == caller.user_id


@pytest.mark.parametrize(
    ("jwt_user_id", "headers"),
    [
        pytest.param("jane.doe@example.com", {}, id="a_user_id_with_two_dots"),
        pytest.param("alice", {"x-attribution": "jane.doe@example.com"}, id="a_header_mapped_user_id_with_two_dots"),
    ],
)
def test_an_auth_object_rebuilt_from_a_jwt_users_request_metadata_logs_the_same_jwt_session_key(
    jwt_user_id: str, headers: Mapping[str, str]
) -> None:
    settings: Final = {"user_header_mappings": [{"header_name": "x-attribution", "litellm_user_role": "internal_user"}]}
    caller: Final = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        settings, UserAPIKeyAuth(api_key=None, user_id=jwt_user_id, jwt_claims={"sub": jwt_user_id}), headers
    )
    metadata: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"model": "gpt-5.4-nano", "messages": [], "metadata": {}},
        user_api_key_dict=caller,
        _metadata_variable_name="metadata",
    )["metadata"]

    rebuilt: Final = UserAPIKeyAuth(user_id=metadata["user_api_key_user_id"], api_key=metadata["user_api_key"])

    assert metadata["user_api_key"] == "jwt-session-jane.doe@example.com"
    assert LiteLLMProxyRequestSetup.get_logged_api_key(rebuilt) == "jwt-session-jane.doe@example.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/mcp-rest/tools/call", "/v1/responses", "/v1/chat/completions"])
@pytest.mark.parametrize("custom_auth", ["x-mcp-auth", "x-private-mcp-token"])
async def test_mcp_credentials_only_removed_from_logging_copies(path: str, custom_auth: str):
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    metadata_name: Final = "litellm_metadata" if path == "/v1/responses" else "metadata"
    secrets: Final = {
        "X-MCP-Deepwiki-Authorization": "upstream-sentinel",
        custom_auth: "client-auth-sentinel",
        "x-service-token": "configured-secret-sentinel",
    }
    attribution: Final = {"x-app-id": "app-a", "x-nuid": "user-a", "x-user-id": "identity-a"}
    request: Final = _make_request_mock(path, {"Content-Type": "application/json", **secrets, **attribution})
    request.headers = Headers(request.headers)
    settings: Final = {"mcp_client_side_auth_header_name": custom_auth, "user_header_name": "x-user-id"}
    server: Final = MCPServer(
        server_id="header-test",
        name="header-test",
        transport="http",
        url="https://example.com/mcp",
        extra_headers=["x-service-token", "x-user-id"],
    )
    with (
        patch("litellm.proxy.proxy_server.general_settings", settings),
        patch.dict(
            "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.config_mcp_servers",
            {"header-test": server},
            clear=True,
        ),
    ):
        updated: Final = await add_litellm_data_to_request(
            data={"model": "test-model", "messages": [{"role": "user", "content": "hello"}]},
            request=request,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
            proxy_config=MagicMock(),
            general_settings=settings,
            version="test",
        )
    for header_dict in _all_header_dicts(updated, metadata_name):
        assert not any(value in json.dumps(header_dict) for value in secrets.values())
    assert updated[metadata_name]["headers"] == updated["proxy_server_request"]["headers"]
    for name, value in attribution.items():
        assert updated[metadata_name]["headers"][name] == value
    for name, value in secrets.items():
        assert updated["secret_fields"]["raw_headers"][name.lower()] == value
        assert request.headers[name] == value


def test_signoz_callback_vars_are_scoped_to_the_signoz_callback():
    from litellm.proxy._types import AddTeamCallback
    from litellm.proxy.litellm_pre_call_utils import convert_key_logging_metadata_to_callback

    under_signoz = convert_key_logging_metadata_to_callback(
        data=AddTeamCallback(
            callback_name="signoz",
            callback_type="success",
            callback_vars={
                "signoz_ingestion_key": "team-key",
                "signoz_ingestion_endpoint": "https://ingest.eu.signoz.cloud:443",
            },
        ),
        team_callback_settings_obj=None,
    )
    assert under_signoz.callback_vars == {
        "signoz_ingestion_key": "team-key",
        "signoz_ingestion_endpoint": "https://ingest.eu.signoz.cloud:443",
    }

    under_other = convert_key_logging_metadata_to_callback(
        data=AddTeamCallback(
            callback_name="langfuse",
            callback_type="success",
            callback_vars={"signoz_ingestion_key": "team-key", "langfuse_host": "https://cloud.langfuse.com"},
        ),
        team_callback_settings_obj=None,
    )
    assert under_other.callback_vars == {"langfuse_host": "https://cloud.langfuse.com"}


def test_body_snapshot_excludes_the_server_streaming_marker() -> None:
    from litellm.constants import SERVER_STREAMING_CLASSIFICATION_KEY, SERVER_STREAMING_CLASSIFICATION_MARKER
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    proxy_request: Final = {"body": {}}
    data: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        SERVER_STREAMING_CLASSIFICATION_KEY: SERVER_STREAMING_CLASSIFICATION_MARKER,
        "proxy_server_request": proxy_request,
    }

    refresh_proxy_server_request_body_snapshot(data)

    assert proxy_request == {"body": {"messages": [{"role": "user", "content": "hi"}]}}


@pytest.mark.parametrize(
    "marker",
    [
        SERVER_STREAMING_CLASSIFICATION_MARKER,
        json.loads(json.dumps(SERVER_STREAMING_CLASSIFICATION_MARKER)),
    ],
    ids=["enum", "json-string"],
)
def test_body_snapshot_drops_only_the_marker_and_keeps_caller_value(marker: str) -> None:
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    marker_request: Final = {"body": {}}
    marker_data: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        SERVER_STREAMING_CLASSIFICATION_KEY: marker,
        "proxy_server_request": marker_request,
    }

    refresh_proxy_server_request_body_snapshot(marker_data)

    assert SERVER_STREAMING_CLASSIFICATION_KEY not in marker_request["body"], marker_request

    caller_request: Final = {"body": {}}
    caller_data: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        SERVER_STREAMING_CLASSIFICATION_KEY: "caller-value",
        "proxy_server_request": caller_request,
    }

    refresh_proxy_server_request_body_snapshot(caller_data)

    assert caller_request["body"][SERVER_STREAMING_CLASSIFICATION_KEY] == "caller-value", caller_request


def test_arize_otlp_protocol_on_a_key_logging_entry_reaches_the_destination(monkeypatch):
    from litellm.integrations.otel.model.config import is_otel_v2_enabled
    from litellm.proxy.litellm_pre_call_utils import resolve_tenant_otel_destinations

    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("ARIZE_ENDPOINT", "https://arize.internal.example/v1")
    monkeypatch.delenv("ARIZE_HTTP_ENDPOINT", raising=False)
    is_otel_v2_enabled.cache_clear()
    try:
        auth = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "success",
                        "callback_vars": {
                            "arize_space_id": "s",
                            "arize_api_key": "k",
                            "arize_otlp_protocol": "http/protobuf",
                        },
                    }
                ]
            },
            team_metadata={},
        )

        destinations = resolve_tenant_otel_destinations(auth)

        assert [d.protocol for d in destinations] == ["otlp_http"]
        assert destinations[0].endpoint == "https://arize.internal.example/v1/traces"
    finally:
        is_otel_v2_enabled.cache_clear()


def test_a_key_referencing_a_credential_routes_to_that_credential_with_its_own_excluded_services(monkeypatch):
    monkeypatch.setenv("LITELLM_OTEL_V2", "true")
    monkeypatch.setenv("ARIZE_HTTP_ENDPOINT", "https://arize.internal.example/v1/traces")
    monkeypatch.delenv("ARIZE_API_KEY", raising=False)
    monkeypatch.delenv("ARIZE_SPACE_ID", raising=False)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="space-a",
                credential_values={"arize_api_key": "k", "arize_space_id": "s"},
                credential_info={},
            )
        ],
    )
    is_otel_v2_enabled.cache_clear()
    try:
        auth = UserAPIKeyAuth(
            api_key="hashed-key",
            metadata={
                "logging": [
                    {
                        "callback_name": "arize",
                        "callback_type": "success",
                        "litellm_credential_name": "space-a",
                        "callback_vars": {"excluded_services": "redis,postgres"},
                    }
                ]
            },
            team_metadata={},
        )

        destinations = resolve_tenant_otel_destinations(auth)

        assert [(d.headers, d.excluded_db_systems) for d in destinations] == [
            ({"arize-space-id": "s", "api_key": "k"}, frozenset({"redis", "postgresql"}))
        ]
    finally:
        is_otel_v2_enabled.cache_clear()


class TestResolveUserProviderCredentials:
    """``_resolve_user_provider_credentials_for_request`` injects the calling user's stored
    provider tokens into secret_fields for deployments carrying a per_user_oauth credential."""

    def _router(self):
        from litellm import Router

        return Router(
            model_list=[
                {
                    "model_name": "copilot-chat",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                },
                {
                    "model_name": "shared-chat",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "litellm_credential_name": "shared-cred",
                    },
                },
            ],
            fallbacks=[{"copilot-chat": ["shared-chat"]}, {"*": ["copilot-chat"]}],
        )

    def _env(self, monkeypatch):

        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="copilot-cred",
                    credential_values={"github_copilot_auth_type": "per_user_oauth"},
                    credential_info={},
                ),
                CredentialItem(credential_name="shared-cred", credential_values={"api_key": "k"}, credential_info={}),
            ],
        )
        prisma_client = MagicMock()
        table = MagicMock()
        table.find_many = AsyncMock(return_value=[])
        prisma_client.db.litellm_userprovidercredentials = table
        prisma_client.writer_db = prisma_client.db
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
        monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
        return table

    @pytest.mark.asyncio
    async def test_injects_tokens_for_per_user_deployments_only(self, monkeypatch):
        from litellm.proxy.credential_endpoints import user_provider_credentials as upc
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-master")
        table = self._env(monkeypatch)
        ciphertext = upc._encode(upc.GithubCopilotUserConnectionPayload(access_token="gho_secret", github_login="octo"))
        row = SimpleNamespace(user_id="user-a", credential_name="copilot-cred", credential_b64=ciphertext)
        table.find_many = AsyncMock(return_value=[row])

        data = {"model": "copilot-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=self._router(),
        )

        assert data["secret_fields"]["user_provider_credentials"] == {
            "copilot-cred": {"access_token": "gho_secret", "github_host": "github.com", "github_login": "octo"}
        }
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"
        # the shared fallback credential is never looked up
        call_where = table.find_many.await_args.kwargs["where"]
        assert call_where == {"AND": ({"user_id": "user-a"}, {"credential_name": {"in": ["copilot-cred"]}})}

    @pytest.mark.asyncio
    async def test_failed_lookup_still_names_the_calling_user(self, monkeypatch):
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        monkeypatch.setattr(
            "litellm.proxy.credential_endpoints.user_provider_credentials.aget_user_provider_credentials",
            AsyncMock(side_effect=RuntimeError("credential lookup failed")),
        )
        data = {"model": "copilot-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=self._router(),
        )
        assert data["secret_fields"] == {"user_provider_credentials_user_id": "user-a"}, data["secret_fields"]

    @pytest.mark.asyncio
    async def test_service_key_cannot_override_a_per_user_credential(self, monkeypatch):
        """Keys with no user_id must still hit the body check: discovery ran before the
        missing-user return, so a litellm_credential_name override is a 400."""
        import pytest
        from fastapi import HTTPException

        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            return_value=[
                {
                    "model_name": "copilot-chat",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                }
            ]
        )
        router.get_deployment = MagicMock(return_value=None)
        data = {"model": "copilot-chat", "litellm_credential_name": "shared-cred", "secret_fields": {}}
        with pytest.raises(HTTPException) as exc:
            await _resolve_user_provider_credentials_for_request(
                data=data,
                authenticated_user_id=None,
                team_id=None,
                llm_router=router,
            )
        assert getattr(exc.value, "status_code", None) == 400

    @pytest.mark.asyncio
    async def test_service_key_without_override_leaves_data_unchanged(self, monkeypatch):
        """Pin: no user_id and no override -> the function is a no-op."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            return_value=[
                {
                    "model_name": "copilot-chat",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                }
            ]
        )
        router.get_deployment = MagicMock(return_value=None)
        data = {"model": "copilot-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id=None,
            team_id=None,
            llm_router=router,
        )
        assert data == {"model": "copilot-chat", "secret_fields": {}}

    @pytest.mark.asyncio
    async def test_request_level_fallback_loads_per_user_tokens(self, monkeypatch):
        """A request-level fallback naming a per-user group must surface its credential."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []

        def _get_model_list(model_name=None, team_id=None):
            if model_name != "copilot-chat":
                return []
            return [
                {
                    "model_name": "copilot-chat",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                }
            ]

        router.get_model_list = MagicMock(side_effect=_get_model_list)
        router.get_deployment = MagicMock(return_value=None)
        data = {
            "model": "gpt-4o",
            "fallbacks": [{"gpt-4o": ["copilot-chat"]}],
            "secret_fields": {},
        }
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    async def test_request_fallback_chain_loads_transitive_per_user_tokens(self, monkeypatch):
        """A -> B -> C through request-level fallback dicts: the transitive target's
        per-user credential must be discovered too."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []

        def _get_model_list(model_name=None, team_id=None):
            if model_name != "copilot-chat":
                return []
            return [
                {
                    "model_name": "copilot-chat",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                }
            ]

        router.get_model_list = MagicMock(side_effect=_get_model_list)
        router.get_deployment = MagicMock(return_value=None)
        data = {
            "model": "gpt-4o",
            "fallbacks": [{"gpt-4o": ["backup-chat"]}, {"backup-chat": ["copilot-chat"]}],
            "secret_fields": {},
        }
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fallback_key", ["fallbacks", "context_window_fallbacks", "content_policy_fallbacks"])
    async def test_key_router_settings_fallback_loads_per_user_tokens(
        self, monkeypatch: pytest.MonkeyPatch, fallback_key: str
    ):
        """The proxy forwards key/team router_settings fallback lists into the
        request after discovery, so discovery must read every one of them."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            side_effect=lambda model_name=None, team_id=None: (
                [
                    {
                        "model_name": "copilot-chat",
                        "litellm_params": {
                            "model": "github_copilot/gpt-4o",
                            "litellm_credential_name": "copilot-cred",
                        },
                    }
                ]
                if model_name == "copilot-chat"
                else []
            )
        )
        router.get_deployment = MagicMock(return_value=None)
        data = {"model": "gpt-4o", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
            router_settings={fallback_key: [{"gpt-4o": [{"model": "copilot-chat"}]}]},
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    async def test_fallback_discovery_bounds_matcher_calls_on_huge_lists(self, monkeypatch):
        """30k admin-configured unmatched entries go through the exact index: the
        router matcher only ever sees the small wildcard subset, once per group
        per list, instead of being scored against every entry."""
        import litellm.router_utils.fallback_event_handlers as feh
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        entries_seen: Final[list[int]] = []
        real_matcher: Final = feh.get_fallback_model_group

        def _spy(fallbacks, model_group):
            entries_seen.append(len(fallbacks))
            return real_matcher(fallbacks=fallbacks, model_group=model_group)

        monkeypatch.setattr(feh, "get_fallback_model_group", _spy)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = [{"unmatched-%d" % i: ["x"]} for i in range(30_000)] + [{"*": ["generic-x"]}]
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(return_value=[])
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "gpt-4o", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        total: Final = sum(entries_seen)
        assert total <= 8, (
            f"matcher must only see the 1 wildcard entry, got {total} entries across {len(entries_seen)} calls"
        )

    @pytest.mark.asyncio
    async def test_duplicate_fallback_source_keys_union_targets(self, monkeypatch):
        """Two entries with the same source key: the router picks the first, so
        the per-user target on that first entry must be discovered even though
        a later duplicate points elsewhere."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table: Final = self._env(monkeypatch)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = [{"gpt-4o": ["copilot-chat"]}, {"gpt-4o": ["other-chat"]}]
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            side_effect=lambda model_name=None, team_id=None: (
                [
                    {
                        "model_name": "copilot-chat",
                        "litellm_params": {
                            "model": "github_copilot/gpt-4o",
                            "litellm_credential_name": "copilot-cred",
                        },
                    }
                ]
                if model_name == "copilot-chat"
                else []
            )
        )
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "gpt-4o", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    async def test_fallback_discovery_scans_past_the_wildcard_cap_position(self, monkeypatch):
        """A wildcard match at position 290 of an admin list is still discovered:
        admin lists are scanned in full, only the request body's lists are
        capped."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table: Final = self._env(monkeypatch)
        router: Final = route_entry_points_to_stubs(MagicMock())
        entries: Final = [{"azure/unmatched-%d" % i: ["x"]} for i in range(300)]
        entries.insert(290, {"*": ["copilot-chat"]})
        router.fallbacks = entries
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            side_effect=lambda model_name=None, team_id=None: (
                [
                    {
                        "model_name": "copilot-chat",
                        "litellm_params": {
                            "model": "github_copilot/gpt-4o",
                            "litellm_credential_name": "copilot-cred",
                        },
                    }
                ]
                if model_name == "copilot-chat"
                else []
            )
        )
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "gpt-4o", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "entries",
        [
            [{"gpt-4o": ["target-%d" % i for i in range(257)]}],
            [{"azure/unmatched-%d" % i: []} for i in range(257)],
            [{("k%d" % i): [] for i in range(257)}],
            [{"m%d" % i: "t"} for i in range(257)],
        ],
        ids=["nested targets", "empty-list mappings", "one dict of empty lists", "scalar mappings"],
    )
    async def test_request_fallback_entries_over_the_limit_get_a_400(self, monkeypatch, entries):
        """The request body's fallback lists are the caller-controlled input to
        discovery, so past 256 counted work units (a key counts even when its
        value list is empty or a scalar) the request is refused instead of scanned."""
        from fastapi import HTTPException

        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        data: Final = {"model": "gpt-4o", "fallbacks": entries, "secret_fields": {}}
        with pytest.raises(HTTPException) as exc:
            await _resolve_user_provider_credentials_for_request(
                data=data,
                authenticated_user_id="user-a",
                team_id=None,
                llm_router=router,
            )
        assert getattr(exc.value, "status_code", None) == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "entries",
        [
            [{"gpt-4o": ["target-%d" % i for i in range(256)]}],
            [{"azure/unmatched-%d" % i: []} for i in range(256)],
            [{("k%d" % i): [] for i in range(256)}],
            [{"m%d" % i: "t"} for i in range(256)],
        ],
        ids=["nested targets", "empty-list mappings", "one dict of empty lists", "scalar mappings"],
    )
    async def test_request_fallback_entries_at_the_limit_are_accepted(self, monkeypatch, entries):
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(return_value=[])
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "gpt-4o", "fallbacks": entries, "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        assert data["secret_fields"] == {}

    @pytest.mark.asyncio
    async def test_shared_only_credentials_skip_discovery_and_the_limit(self, monkeypatch):
        """With no per-user credential configured the request's fallback lists
        are never scanned and the size limit never fires: a proxy that never
        opted into per-user OAuth keeps byte-identical behavior."""
        import litellm.router_utils.fallback_event_handlers as feh
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [CredentialItem(credential_name="shared-cred", credential_values={"api_key": "k"}, credential_info={})],
        )
        matcher_calls: Final[list[object]] = []
        real_matcher: Final = feh.get_fallback_model_group

        def _spy(fallbacks, model_group):
            matcher_calls.append(model_group)
            return real_matcher(fallbacks=fallbacks, model_group=model_group)

        monkeypatch.setattr(feh, "get_fallback_model_group", _spy)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = [{"gpt-4o": ["copilot-chat"]}]
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(return_value=[])
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {
            "model": "gpt-4o",
            "fallbacks": [{"unmatched-%d" % i: ["x"]} for i in range(1000)],
            "secret_fields": {},
        }
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        assert matcher_calls == []
        router.get_model_list.assert_not_called()
        assert data["secret_fields"] == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "auto_router_model",
        [
            "auto_router/copilot-picker",
            "auto_router/complexity_router",
            "auto_router/adaptive_router",
            "auto_router/quality_router",
        ],
        ids=["semantic", "complexity", "adaptive", "quality"],
    )
    async def test_auto_router_deployment_loads_every_per_user_connection(self, monkeypatch, auto_router_model: str):
        """An auto-router deployment can pick a Copilot group at request time, so
        discovery must fall back to every per-user credential the caller has."""
        from litellm.proxy.credential_endpoints import user_provider_credentials as upc
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-master")
        table: Final = self._env(monkeypatch)
        ciphertext: Final = upc._encode(
            upc.GithubCopilotUserConnectionPayload(access_token="gho_secret", github_login="octo")
        )
        table.find_many = AsyncMock(
            return_value=[SimpleNamespace(user_id="user-a", credential_name="copilot-cred", credential_b64=ciphertext)]
        )
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            return_value=[
                {
                    "model_name": "auto-chat",
                    "litellm_params": {"model": auto_router_model},
                }
            ]
        )
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "auto-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        assert data["secret_fields"]["user_provider_credentials"] == {
            "copilot-cred": {"access_token": "gho_secret", "github_host": "github.com", "github_login": "octo"}
        }
        call_where: Final = table.find_many.await_args.kwargs["where"]
        assert call_where == {"AND": ({"user_id": "user-a"}, {"credential_name": {"in": ["copilot-cred"]}})}

    @pytest.mark.asyncio
    async def test_non_per_user_group_loads_no_credentials(self, monkeypatch):
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table: Final = self._env(monkeypatch)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            return_value=[
                {
                    "model_name": "shared-chat",
                    "litellm_params": {"model": "github_copilot/gpt-4o", "litellm_credential_name": "shared-cred"},
                }
            ]
        )
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "shared-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_not_awaited()
        assert data["secret_fields"] == {}

    @pytest.mark.asyncio
    async def test_wildcard_targets_expand_once_not_per_group(self, monkeypatch):
        """An admin ``{"*": [5000 targets]}`` chain must expand the entry once:
        without fired-entry tracking each discovered group would re-expand the
        same 5000 targets."""
        from litellm.proxy import litellm_pre_call_utils as lpc
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        target_visits: Final[list[int]] = []
        real_edges: Final = lpc._fallback_edges

        def _counting_edges(indexed_lists, model_group, fired_fuzzy):
            result: Final = real_edges(indexed_lists, model_group, fired_fuzzy)
            target_visits.append(len(result))
            return result

        monkeypatch.setattr(lpc, "_fallback_edges", _counting_edges)
        router: Final = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = [{"*": ["target-%d" % i for i in range(4999)] + ["copilot-chat"]}]
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            side_effect=lambda model_name=None, team_id=None: (
                [
                    {
                        "model_name": "copilot-chat",
                        "litellm_params": {
                            "model": "github_copilot/gpt-4o",
                            "litellm_credential_name": "copilot-cred",
                        },
                    }
                ]
                if model_name == "copilot-chat"
                else []
            )
        )
        router.get_deployment = MagicMock(return_value=None)
        data: Final = {"model": "gpt-4o", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        total: Final = sum(target_visits)
        assert total <= 5100, f"targets must expand once, got {total} visits"

    @pytest.mark.asyncio
    async def test_model_alias_map_target_loads_per_user_tokens(self, monkeypatch):
        """litellm.model_alias_map rewrites data['model'] after pre-call discovery:
        the alias target's per-user credential must be discovered on the rewritten
        name the router actually receives."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        monkeypatch.setattr(litellm, "model_alias_map", {"chat-alias": "copilot-chat"})
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            side_effect=lambda model_name=None, team_id=None: (
                [
                    {
                        "model_name": "copilot-chat",
                        "litellm_params": {
                            "model": "github_copilot/gpt-4o",
                            "litellm_credential_name": "copilot-cred",
                        },
                    }
                ]
                if model_name == "copilot-chat"
                else []
            )
        )
        router.get_deployment = MagicMock(return_value=None)
        data = {"model": "chat-alias", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    async def test_team_router_settings_fallback_loads_per_user_tokens(self, monkeypatch):
        """Team router_settings fallbacks (hierarchical Key > Team source in
        _get_hierarchical_router_settings) must be part of discovery."""
        from types import SimpleNamespace

        import litellm.proxy.auth.auth_checks as auth_checks
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        monkeypatch.setattr(
            auth_checks,
            "get_team_object",
            AsyncMock(return_value=SimpleNamespace(router_settings={"fallbacks": [{"gpt-4o": ["copilot-chat"]}]})),
        )
        router = route_entry_points_to_stubs(MagicMock())
        router.fallbacks = []
        router.context_window_fallbacks = []
        router.content_policy_fallbacks = []
        router.get_model_list = MagicMock(
            side_effect=lambda model_name=None, team_id=None: (
                [
                    {
                        "model_name": "copilot-chat",
                        "litellm_params": {
                            "model": "github_copilot/gpt-4o",
                            "litellm_credential_name": "copilot-cred",
                        },
                    }
                ]
                if model_name == "copilot-chat"
                else []
            )
        )
        router.get_deployment = MagicMock(return_value=None)
        data = {"model": "gpt-4o", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id="team-1",
            llm_router=router,
        )
        table.find_many.assert_awaited()
        assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"

    @pytest.mark.asyncio
    async def test_team_public_model_name_resolves_per_user_deployments(self, monkeypatch):
        """A caller hitting a team's public model name must get the same per-user
        credentials routing resolves: get_model_list needs the caller's team_id."""
        from litellm import Router
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        router = Router(
            model_list=[
                {
                    "model_name": "copilot-chat_team-1_dep",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                    "model_info": {
                        "id": "dep-abc",
                        "team_id": "team-1",
                        "team_public_model_name": "copilot-chat",
                    },
                }
            ]
        )
        data = {"model": "copilot-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id="team-1",
            llm_router=router,
        )
        table.find_many.assert_awaited()
        call_where = table.find_many.await_args.kwargs["where"]
        assert call_where == {"AND": ({"user_id": "user-a"}, {"credential_name": {"in": ["copilot-cred"]}})}

    @pytest.mark.asyncio
    async def test_deployment_id_resolves_per_user_deployment(self, monkeypatch):
        """A request addressed by deployment id still discovers the per-user credential."""
        from litellm import Router
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        router = Router(
            model_list=[
                {
                    "model_name": "copilot-chat",
                    "litellm_params": {
                        "model": "github_copilot/gpt-4o",
                        "litellm_credential_name": "copilot-cred",
                    },
                    "model_info": {"id": "dep-xyz"},
                }
            ]
        )
        data = {"model": "dep-xyz", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
        table.find_many.assert_awaited()

    @pytest.mark.asyncio
    async def test_group_with_no_per_user_deployment_leaves_secret_fields_untouched(self, monkeypatch):
        from litellm import Router
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        data = {"model": "shared-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=Router(
                model_list=[
                    {
                        "model_name": "shared-chat",
                        "litellm_params": {
                            "model": "openai/gpt-4o",
                            "litellm_credential_name": "shared-cred",
                        },
                    }
                ]
            ),
        )
        assert "user_provider_credentials" not in data["secret_fields"]

    @pytest.mark.asyncio
    async def test_unconnected_user_gets_empty_map_not_an_error(self, monkeypatch):
        """A wildcard fallback to a per-user group is legitimate coverage; a user with no
        connection gets an empty token map and the provider-side helper fails the call later."""
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        data = {"model": "shared-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=self._router(),
        )
        assert data["secret_fields"]["user_provider_credentials"] == {}

    @pytest.mark.asyncio
    async def test_missing_user_id_does_nothing(self, monkeypatch):
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        self._env(monkeypatch)
        data = {"model": "copilot-chat", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id=None,
            team_id=None,
            llm_router=self._router(),
        )
        assert "user_provider_credentials" not in data["secret_fields"]

    @pytest.mark.asyncio
    async def test_unrelated_model_makes_zero_db_and_cache_calls(self, monkeypatch):
        from litellm import Router
        from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

        table = self._env(monkeypatch)
        data = {"model": "unrelated", "secret_fields": {}}
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=Router(
                model_list=[
                    {
                        "model_name": "unrelated",
                        "litellm_params": {"model": "openai/gpt-4o"},
                    }
                ]
            ),
        )
        table.find_many.assert_not_awaited()
        assert "user_provider_credentials" not in data["secret_fields"]

    @pytest.mark.asyncio
    async def test_per_user_deployment_with_pydantic_litellm_params(self, monkeypatch):
        """Router deployments may carry litellm_params as a LiteLLM_Params model rather
        than a dict; the per-user credential must still be collected."""
        from litellm.proxy.litellm_pre_call_utils import _per_user_credential_names_for_groups
        from litellm.types.router import LiteLLM_Params

        self._env(monkeypatch)
        router = route_entry_points_to_stubs(MagicMock())
        router.get_model_list = MagicMock(
            return_value=[
                {
                    "model_name": "copilot-chat",
                    "litellm_params": LiteLLM_Params(
                        model="github_copilot/gpt-4o",
                        litellm_credential_name="copilot-cred",
                    ),
                }
            ]
        )
        router.get_deployment = MagicMock(return_value=None)
        assert _per_user_credential_names_for_groups(router, frozenset({"copilot-chat"}), team_id=None) == (
            "copilot-cred",
        )


def _per_user_env(monkeypatch, credential_names=("copilot-cred",)):

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name=name,
                credential_values={"github_copilot_auth_type": "per_user_oauth"},
                credential_info={},
            )
            for name in credential_names
        ],
    )
    prisma_client = MagicMock()
    table = MagicMock()
    table.find_many = AsyncMock(return_value=[])
    prisma_client.db.litellm_userprovidercredentials = table
    prisma_client.writer_db = prisma_client.db
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-master")
    return table


@pytest.mark.asyncio
@pytest.mark.parametrize("body_value", ["", None, "shared-cred"])
async def test_request_body_litellm_credential_name_is_rejected_for_per_user_models(monkeypatch, body_value):
    """A caller-supplied litellm_credential_name (empty, null, or another credential)
    would downgrade a per-user deployment to the shared device login; it is a 400."""
    from fastapi import HTTPException

    from litellm import Router
    from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

    _per_user_env(monkeypatch)
    router = Router(
        model_list=[
            {
                "model_name": "copilot-chat",
                "litellm_params": {
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                },
            }
        ]
    )
    data = {"model": "copilot-chat", "secret_fields": {}, "litellm_credential_name": body_value}
    with pytest.raises(HTTPException) as exc:
        await _resolve_user_provider_credentials_for_request(
            data=data,
            authenticated_user_id="user-a",
            team_id=None,
            llm_router=router,
        )
    assert exc.value.status_code == 400
    assert "litellm_credential_name cannot be set in the request body" in str(exc.value.detail)


@pytest.mark.asyncio
async def test_request_body_litellm_credential_name_untouched_for_shared_models(monkeypatch):
    """Regression: models with no per-user credential keep accepting the param."""
    from litellm import Router
    from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

    _per_user_env(monkeypatch)
    router = Router(
        model_list=[
            {
                "model_name": "shared-chat",
                "litellm_params": {"model": "openai/gpt-4o", "litellm_credential_name": "shared-cred"},
            }
        ]
    )
    data = {"model": "shared-chat", "secret_fields": {}, "litellm_credential_name": "shared-cred"}
    await _resolve_user_provider_credentials_for_request(
        data=data,
        authenticated_user_id="user-a",
        team_id=None,
        llm_router=router,
    )
    assert "user_provider_credentials" not in data["secret_fields"]


@pytest.mark.asyncio
async def test_transitive_fallback_chain_loads_per_user_credential(monkeypatch):
    """A -> B -> C where only C is per-user: the request to A must still load the
    caller's connection for C's credential."""
    from litellm import Router
    from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request

    table = _per_user_env(monkeypatch)
    router = Router(
        model_list=[
            {"model_name": "a", "litellm_params": {"model": "openai/gpt-4o"}},
            {"model_name": "b", "litellm_params": {"model": "openai/gpt-4o"}},
            {
                "model_name": "c",
                "litellm_params": {
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                },
            },
        ],
        fallbacks=[{"a": ["b"]}, {"b": ["c"]}],
    )
    data = {"model": "a", "secret_fields": {}}
    await _resolve_user_provider_credentials_for_request(
        data=data,
        authenticated_user_id="user-a",
        team_id=None,
        llm_router=router,
    )
    where = table.find_many.await_args.kwargs["where"]
    assert where == {"AND": ({"user_id": "user-a"}, {"credential_name": {"in": ["copilot-cred"]}})}
    assert data["secret_fields"]["user_provider_credentials_user_id"] == "user-a"


@pytest.mark.asyncio
async def test_secret_fields_user_provider_credentials_repr_hides_tokens(monkeypatch):
    """Debug logging prints the request body; the credential map must be a
    RedactedDict so a GitHub token can never appear in str()/repr() output."""
    from litellm import Router
    from litellm.proxy.credential_endpoints import user_provider_credentials as upc
    from litellm.proxy.litellm_pre_call_utils import _resolve_user_provider_credentials_for_request
    from litellm.types.proxy.litellm_pre_call_utils import RedactedDict

    table = _per_user_env(monkeypatch)
    ciphertext = upc._encode(upc.GithubCopilotUserConnectionPayload(access_token="gho_secret", github_login="octo"))
    table.find_many = AsyncMock(
        return_value=[SimpleNamespace(user_id="user-a", credential_name="copilot-cred", credential_b64=ciphertext)]
    )
    router = Router(
        model_list=[
            {
                "model_name": "copilot-chat",
                "litellm_params": {
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                },
            }
        ]
    )
    data = {"model": "copilot-chat", "secret_fields": {}}
    await _resolve_user_provider_credentials_for_request(
        data=data,
        authenticated_user_id="user-a",
        team_id=None,
        llm_router=router,
    )
    credentials = data["secret_fields"]["user_provider_credentials"]
    assert isinstance(credentials, RedactedDict)
    assert "gho_secret" not in str(data)
    assert "gho_secret" not in repr(credentials)
    assert credentials["copilot-cred"]["access_token"] == "gho_secret", "provider reads still get the token"
    assert credentials["copilot-cred"]["github_host"] == "github.com"


@pytest.mark.asyncio
async def test_header_mapped_user_id_cannot_load_another_users_connection(monkeypatch):
    """general_settings.user_header_mappings lets a caller rename their user_id through a
    request header. Per-user token resolution is bound to the key-authenticated identity,
    so a header naming user B still loads only user A's connections."""
    from litellm import Router
    from litellm.proxy.credential_endpoints import user_provider_credentials as upc
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    _per_user_env(monkeypatch)
    load = AsyncMock(return_value={"copilot-cred": {"access_token": "gho_user_a_token", "github_host": "github.com"}})
    monkeypatch.setattr(upc, "aget_user_provider_credentials", load)
    router = Router(
        model_list=[
            {
                "model_name": "copilot-chat",
                "litellm_params": {
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                },
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "X-OpenWebUI-User-Id": "user-b"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "copilot-chat"}
    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="user-a"),
        proxy_config=MagicMock(),
        general_settings={
            "user_header_mappings": [{"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"}]
        },
        version="test-version",
    )

    called_user_ids = [call.kwargs["user_id"] for call in load.await_args_list]
    assert called_user_ids == ["user-a"], f"header-mapped user-b must never reach the token loader: {called_user_ids}"
    credentials = updated["secret_fields"]["user_provider_credentials"]
    assert credentials["copilot-cred"]["access_token"] == "gho_user_a_token"
    assert credentials["copilot-cred"]["github_host"] == "github.com"
    assert updated["secret_fields"]["user_provider_credentials_user_id"] == "user-a"


@pytest.mark.asyncio
async def test_per_user_token_resolution_uses_key_identity_without_header_mapping(monkeypatch):
    """Control: with no user_header_mappings configured the key's user_id is used as before."""
    from litellm import Router
    from litellm.proxy.credential_endpoints import user_provider_credentials as upc
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    _per_user_env(monkeypatch)
    load = AsyncMock(return_value={"copilot-cred": {"access_token": "gho_user_a_token", "github_host": "github.com"}})
    monkeypatch.setattr(upc, "aget_user_provider_credentials", load)
    router = Router(
        model_list=[
            {
                "model_name": "copilot-chat",
                "litellm_params": {
                    "model": "github_copilot/gpt-4o",
                    "litellm_credential_name": "copilot-cred",
                },
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())

    request_mock = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/chat/completions"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = {"Content-Type": "application/json", "X-OpenWebUI-User-Id": "user-b"}
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"

    data = {"model": "copilot-chat"}
    updated = await add_litellm_data_to_request(
        data=data,
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="user-a"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    called_user_ids = [call.kwargs["user_id"] for call in load.await_args_list]
    assert called_user_ids == ["user-a"]
    assert updated["secret_fields"]["user_provider_credentials"]["copilot-cred"]["access_token"] == "gho_user_a_token"
    assert updated["secret_fields"]["user_provider_credentials"]["copilot-cred"]["github_host"] == "github.com"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/images/generations", "/v1/rerank"])
async def test_raw_body_inference_keeps_authenticated_baggage_tags_for_spend(route):
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.proxy_server import ProxyConfig

    async def receive():
        return {"type": "http.request", "body": b'{"model":"qa-model","metadata":{"tags":["existing"]}}'}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": route,
            "scheme": "http",
            "server": ("localhost", 4000),
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"baggage", b"entrypoint=a")],
        },
        receive,
    )
    admitted = await read_request_body(request)
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        request,
        admitted,
        {"request_tag_mappings": [{"key": "entrypoint", "tag_prefix": "usecase:"}]},
        None,
        MagicMock(),
    )
    reparsed = json.loads(await request.body())
    enriched = await add_litellm_data_to_request(
        data=reparsed,
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="qa-key"),
        proxy_config=ProxyConfig(),
        general_settings={},
    )
    assert "usecase:a" in enriched["metadata"]["tags"]
    assert "existing" in enriched["metadata"]["tags"]
    assert "usecase:a" not in enriched["metadata"]["inherited_tags"]
    assert enriched["metadata"]["tags"].count("usecase:a") == 1


async def _string_tags_outcome(baggage_headers: tuple[tuple[bytes, bytes], ...]) -> str:
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.proxy_server import ProxyConfig

    async def receive():
        return {"type": "http.request", "body": b'{"model":"qa-model","metadata":{"tags":"client-tag"}}'}

    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "scheme": "http",
            "server": ("localhost", 4000),
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), *baggage_headers],
        },
        receive,
    )
    admitted: Final = await read_request_body(request)
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        request,
        admitted,
        {"request_tag_mappings": [{"key": "tenant", "tag_prefix": "tenant:"}]},
        None,
        MagicMock(),
    )
    try:
        enriched: Final = await add_litellm_data_to_request(
            data=json.loads(await request.body()),
            request=request,
            user_api_key_dict=UserAPIKeyAuth(api_key="qa-key"),
            proxy_config=ProxyConfig(),
            general_settings={},
        )
    except Exception as error:
        return type(error).__name__
    return repr(enriched["metadata"].get("tags"))


@pytest.mark.asyncio
async def test_string_metadata_tags_get_the_same_outcome_with_or_without_mapped_baggage():
    without_baggage: Final = await _string_tags_outcome(())
    with_baggage: Final = await _string_tags_outcome(((b"baggage", b"tenant=a"),))
    assert with_baggage == without_baggage


def test_applying_mapped_baggage_tags_again_leaves_the_metadata_unchanged():
    request: Final = Request({"type": "http", "headers": []})
    request.state.litellm_baggage_mapped_tags = ("tenant:a",)
    once: Final[dict[str, object]] = {"metadata": {"tags": ["client-tag"]}}
    twice: Final[dict[str, object]] = copy.deepcopy(once)
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, once)
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, twice)
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, twice)
    assert twice == once


def test_mapped_baggage_tags_keep_non_string_client_tags_as_sent():
    request: Final = Request({"type": "http", "headers": []})
    request.state.litellm_baggage_mapped_tags = ("tenant:a",)
    data: Final[dict[str, object]] = {"metadata": {"tags": [1, {"team": "x"}, "client-tag", "client-tag"]}}
    LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, data)
    assert data["metadata"]["tags"] == [1, {"team": "x"}, "client-tag", "client-tag", "tenant:a"]


@pytest.mark.parametrize("caller_metadata", ({"tags": ["client-tag"]}, json.dumps({"tags": ["client-tag"]})))
def test_caller_tags_reach_litellm_metadata_whether_metadata_is_a_dict_or_a_json_string(caller_metadata):
    data: Final[dict[str, object]] = {
        "input": "hi",
        "metadata": caller_metadata,
        "litellm_metadata": {"tags": ["key-tag"]},
    }
    LiteLLMProxyRequestSetup.merge_caller_body_tags(request_data=data)
    assert set(data["litellm_metadata"]["tags"]) == {"key-tag", "client-tag"}
    assert data["metadata"] == caller_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ("/v1/chat/completions", "/v1/responses"))
@pytest.mark.parametrize("assigned", (False, True))
async def test_customer_window_policy_is_stamped_from_auth_not_requester_metadata(path, assigned):
    from litellm.models.budget import BudgetLimit
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.types.proxy.auth.customer_hierarchy import (
        CustomerHierarchyAuth,
        CustomerScopeAuth,
        customer_budget_scopes_from_request,
        customer_budget_scopes_metadata,
    )

    hierarchy: Final = CustomerHierarchyAuth(
        customer_org_id="admitted-org",
        scopes=(
            CustomerScopeAuth(
                key="customer_org",
                entity_id="admitted-org",
                budget_limits=(BudgetLimit(budget_duration="1mo", max_budget=10),),
            ),
        ),
    )
    forged: Final = {
        "user_api_key_customer_org_id": "admitted-org",
        "user_api_key_customer_budget_scopes": customer_budget_scopes_metadata(
            hierarchy.model_copy(
                update={
                    "scopes": (
                        CustomerScopeAuth(
                            key="customer_org",
                            entity_id="admitted-org",
                            budget_limits=(BudgetLimit(budget_duration="12mo", max_budget=9999),),
                        ),
                    )
                }
            )
        ),
    }
    updated: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4o-mini", "metadata": dict(forged), "litellm_metadata": dict(forged)},
        request=_make_request_mock(path, {}),
        user_api_key_dict=UserAPIKeyAuth(customer_hierarchy=hierarchy if assigned else None),
        proxy_config=ProxyConfig(),
        general_settings={},
    )
    assert customer_budget_scopes_from_request({"litellm_params": updated}) == (hierarchy.scopes if assigned else None)


@pytest.mark.parametrize(
    ("model", "global_aliases", "key_aliases", "group_alias", "expected"),
    [
        pytest.param("a", {"a": "b"}, {"b": "c"}, {"c": "d"}, "d", id="global-then-key-then-router"),
        pytest.param("a", {}, {}, {"a": {"model": "x"}}, "x", id="router-item-entry"),
        pytest.param("a", {"a": "b"}, {}, None, "b", id="global-only"),
        pytest.param("a", {}, {}, None, "a", id="no-alias"),
    ],
)
def test_pre_call_served_model_applies_aliases_in_request_preparation_order(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    global_aliases: dict[str, str],
    key_aliases: dict[str, str],
    group_alias: object,
    expected: str,
) -> None:
    from litellm.proxy.litellm_pre_call_utils import pre_call_served_model

    monkeypatch.setattr(litellm, "model_alias_map", global_aliases)

    assert pre_call_served_model(model, UserAPIKeyAuth(aliases=key_aliases), group_alias) == expected


@pytest.mark.parametrize(
    ("token_fields", "expected"),
    [
        pytest.param({"aliases": {"requested": 7}}, "requested", id="non-string-key-alias"),
        pytest.param({"team_model_aliases": {"requested": 7}}, "requested", id="non-string-team-alias"),
        pytest.param({"aliases": {"mid": 7}, "team_model_aliases": {"requested": "mid"}}, "mid", id="after-team"),
    ],
)
def test_request_served_model_ignores_a_malformed_alias_like_request_preparation_does(
    token_fields: dict[str, object], expected: str
) -> None:
    from litellm.proxy.litellm_pre_call_utils import (
        _update_model_if_key_alias_exists,
        _update_model_if_team_alias_exists,
        request_served_model,
    )

    valid_token: Final = UserAPIKeyAuth(**token_fields)
    prepared: Final[dict[str, object]] = {"model": "requested"}  # mutable-ok: the rewrite functions edit the body
    with patch("litellm.proxy.proxy_server.llm_router", None):
        _update_model_if_team_alias_exists(data=prepared, user_api_key_dict=valid_token)
    _update_model_if_key_alias_exists(data=prepared, user_api_key_dict=valid_token)

    assert request_served_model("requested", valid_token, None, None) == prepared["model"] == expected


def test_stale_team_alias_bypass_flag_is_read_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils

    monkeypatch.setattr(pre_call_utils, "_ENABLE_TEAM_STALE_ALIAS_BYPASS", None)
    monkeypatch.setenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", "true")
    first: Final = pre_call_utils._stale_team_alias_bypass_enabled()
    monkeypatch.setenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", "false")

    assert (first, pre_call_utils._stale_team_alias_bypass_enabled()) == (True, True)


def test_key_disabled_callbacks_resolve_to_the_same_names_for_dispatch_and_otel_fan_out() -> None:
    from litellm.constants import X_LITELLM_DISABLE_CALLBACKS
    from litellm.enterprise.litellm_enterprise.enterprise_callbacks.callback_controls import (
        EnterpriseCallbackControls,
    )
    from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
        initialize_standard_callback_dynamic_params,
    )
    from litellm.proxy.litellm_pre_call_utils import (
        _dynamically_disabled_backends,  # pyright: ignore[reportPrivateUsage]  # fan-out has no public seam
    )

    stored: Final = [" LangFuse", "Langsmith "]
    key: Final = UserAPIKeyAuth(api_key="sk-test", metadata={"litellm_disabled_callbacks": stored})
    headers: Final = {X_LITELLM_DISABLE_CALLBACKS: "none"}
    with patch("litellm.proxy.proxy_server.premium_user", True):
        fan_out: Final = _dynamically_disabled_backends(key, headers)
    request_params: Final[dict[str, object]] = {"proxy_server_request": {"headers": headers}}
    dispatch: Final = EnterpriseCallbackControls.get_disabled_callbacks(  # pyright: ignore[reportUnknownMemberType]  # untyped
        request_params, initialize_standard_callback_dynamic_params({"litellm_disabled_callbacks": stored})
    )
    assert dispatch is not None
    assert fan_out == frozenset(dispatch) == {"none", "langfuse", "langsmith"}


@pytest.mark.parametrize("allow_disabling, expect_suppressed", [(True, True), (False, False)])
def test_allow_dynamic_callback_disabling_false_ignores_the_key_disabled_callbacks(
    allow_disabling: bool, expect_suppressed: bool
) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.litellm_pre_call_utils import (
        _dynamically_disabled_backends,  # pyright: ignore[reportPrivateUsage]  # fan-out has no public seam
        key_and_team_logging_fields,
    )
    from litellm.proxy.proxy_server import ProxyConfig

    key: Final = UserAPIKeyAuth(api_key="sk-test", metadata={"litellm_disabled_callbacks": ["langfuse"]})
    request_params: Final[dict[str, object]] = {"proxy_server_request": {"headers": {}}}
    with (
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch.object(litellm, "allow_dynamic_callback_disabling", allow_disabling),
    ):
        logging_obj: Final = Logging(
            model="test-model",
            messages=[],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="key-disabled-callbacks",
            function_id="key-disabled-callbacks",
            kwargs=dict(key_and_team_logging_fields(key, ProxyConfig())),
        )
        outcome: Final = (
            not logging_obj.should_run_callback("langfuse", request_params, "success"),
            logging_obj._v2_caller_opt_outs(request_params),  # pyright: ignore[reportPrivateUsage]  # v2 dispatch has no public seam
            _dynamically_disabled_backends(key, {}),
        )

    expected_names: Final = frozenset({"langfuse"}) if expect_suppressed else frozenset[str]()
    assert outcome == (expect_suppressed, expected_names, expected_names)


def _forwarded_x_app_stamp(stamp: object) -> tuple[bool, frozenset[str], bool, bool] | None:
    from litellm.types.router import ForwardedClientHeaders

    if stamp is None:
        return None
    parsed: Final = ForwardedClientHeaders.model_validate(stamp)
    return (
        parsed.model_group_scoped,
        frozenset(parsed.digests),
        parsed.still_forwarded("X-App", "cli-secret"),
        parsed.still_forwarded("x-app", "set-by-hook"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "model_group_scope", "expected_stamp", "expected_headers"),
    (
        pytest.param(
            {"forward_client_headers_to_llm_api": True},
            None,
            (False, frozenset({"x-app"}), True, False),
            {"x-app": "cli-secret"},
            id="global",
        ),
        pytest.param(
            {}, ["claude"], (True, frozenset({"x-app"}), True, False), {"x-app": "cli-secret"}, id="model-group"
        ),
        pytest.param({}, None, None, None, id="not-forwarded"),
    ),
)
async def test_add_litellm_data_to_request_stamps_only_the_client_headers_it_forwards(
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    model_group_scope: list[str] | None,
    expected_stamp: tuple[bool, frozenset[str], bool, bool] | None,
    expected_headers: dict[str, str] | None,
):
    from litellm.types.router import ForwardedClientHeaders, ModelGroupSettings

    monkeypatch.setattr(
        litellm, "model_group_settings", ModelGroupSettings(forward_client_headers_to_llm_api=model_group_scope)
    )
    forged_stamp: Final = ForwardedClientHeaders.of({"x-forged": "value"}, model_group_scoped=True).model_dump()

    updated = await add_litellm_data_to_request(
        data={
            "model": "claude",
            "messages": [{"role": "user", "content": "hello"}],
            "proxy_server_request": {"forwarded_client_headers": forged_stamp},
        },
        request=_make_request_mock(
            "/v1/chat/completions",
            {"Content-Type": "application/json", "x-litellm-api-key": "Bearer sk-virtual-key", "x-app": "cli-secret"},
        ),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings=general_settings,
        version="test-version",
    )

    stamp: Final = updated["proxy_server_request"].get("forwarded_client_headers")
    assert (_forwarded_x_app_stamp(stamp), updated.get("headers")) == (expected_stamp, expected_headers)
    assert "cli-secret" not in json.dumps(stamp)


FORWARDED_CLIENT_HEADERS_FIXTURE: Final = (
    Path(__file__).parents[3] / "litellm/rust/crates/gateway-inference/tests/fixtures/forwarded_client_headers.json"
)
FORWARDING_REQUESTS: Final = (
    (
        "every_credential_and_control_header_beside_forwarded_ones",
        (
            ("x-litellm-api-key", "sk-litellm-key"),
            ("authorization", "Bearer sk-litellm-key"),
            ("x-api-key", "sk-ant-api03-caller"),
            ("api-key", "caller-azure-key"),
            ("x-goog-api-key", "AIza-caller"),
            ("ocp-apim-subscription-key", "caller-apim-key"),
            ("x-mcp-auth", "Bearer mcp-token"),
            ("x-mcp-servers", "github"),
            ("x-mcp-access-groups", "dev"),
            ("x-stainless-os", "Linux"),
            ("x-stainless-lang", "js"),
            ("litellm-disable-message-redaction", "true"),
            ("x-app", "cli"),
            ("x-claude-code-session-id", "abc"),
            ("anthropic-beta", "interleaved-thinking-2025-05-14"),
            ("anthropic-version", "2023-06-01"),
            ("user-agent", "claude-cli/2.1.0"),
            ("content-type", "application/json"),
        ),
    ),
    (
        "an_anthropic_oauth_token_beside_the_litellm_key",
        (("x-litellm-api-key", "sk-litellm-key"), ("authorization", "Bearer sk-ant-oat01-caller"), ("x-app", "cli")),
    ),
    ("the_litellm_key_as_x_api_key", (("x-api-key", "sk-litellm-key"), ("x-request-id", "req-1"))),
    ("a_repeated_header", (("authorization", "Bearer sk-litellm-key"), ("x-app", "first"), ("x-app", "last"))),
    (
        "names_sharing_a_forwarded_prefix",
        (
            ("authorization", "Bearer sk-litellm-key"),
            ("x-stainless", "bare"),
            ("x-stainlessly", "on"),
            ("anthropic-beta-extra", "on"),
            ("anthropic-betas", "on"),
            ("xapp", "no-dash"),
            ("x-litellm-call-id", "call-1"),
            ("x-forwarded-for", "203.0.113.9"),
        ),
    ),
    ("nothing_forwarded", (("authorization", "Bearer sk-litellm-key"), ("content-type", "application/json"))),
)


async def _headers_forwarded_by_the_proxy(request_headers: tuple[tuple[str, str], ...]) -> object:
    request_mock: Final = MagicMock(spec=Request)
    request_mock.url = MagicMock()
    request_mock.url.__str__.return_value = "http://localhost/v1/messages"
    request_mock.url.path = "/v1/messages"
    request_mock.method = "POST"
    request_mock.query_params = {}
    request_mock.headers = Headers(raw=[(name.encode(), value.encode()) for name, value in request_headers])
    request_mock.client = MagicMock()
    request_mock.client.host = "127.0.0.1"
    updated: Final = await add_litellm_data_to_request(
        data={"model": "claude", "max_tokens": 16, "messages": [{"role": "user", "content": "hello"}]},
        request=request_mock,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="test-user"),
        proxy_config=MagicMock(),
        general_settings={"forward_client_headers_to_llm_api": True},
        version="test-version",
    )
    return updated.get("headers", {})


async def _forwarded_client_headers_document() -> str:
    cases: Final = [
        {
            "name": name,
            "request": [list(header) for header in request_headers],
            "forwarded": await _headers_forwarded_by_the_proxy(request_headers),
        }
        for name, request_headers in FORWARDING_REQUESTS
    ]
    document: Final = {
        "special_headers": sorted(str(header.value).lower() for header in SpecialHeaders),
        "untrusted_request_header_controls": sorted(UNTRUSTED_REQUEST_HEADER_CONTROL_FIELDS),
        "cases": cases,
    }
    return json.dumps(document, indent=2, sort_keys=True) + "\n"


@pytest.mark.asyncio
async def test_forwarding_client_headers_keeps_the_headers_the_rust_gateway_is_pinned_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "add_user_information_to_llm_headers", None)

    rendered: Final = await _forwarded_client_headers_document()

    assert rendered == FORWARDED_CLIENT_HEADERS_FIXTURE.read_text(), (
        f"regenerate {FORWARDED_CLIENT_HEADERS_FIXTURE} from _forwarded_client_headers_document()"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("chain", "logged"), [(("wlp1agent", "0oa1service"), "wlp1agent,0oa1service"), ((), None)])
async def test_a_delegated_agents_actor_chain_is_written_to_the_request_metadata_only_when_present(
    monkeypatch: pytest.MonkeyPatch, chain: tuple[str, ...], logged: str | None
) -> None:
    from typing import Final

    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.types.proxy.agent_identity import ManagedAgentContext

    monkeypatch.setattr(proxy_server, "general_settings", {})
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "client": ("127.0.0.1", 1234),
            "server": ("localhost", 80),
            "scheme": "http",
        }
    )
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", agent_id="invoice-bot", user_id="maria")
    auth.managed_agent_context = ManagedAgentContext(
        agent_id="invoice-bot", mode="delegated", user_id="maria", actor_chain=chain
    )

    updated_data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "metadata": {"agent_actor_chain": "untrusted"}},
        request=request,
        user_api_key_dict=auth,
        proxy_config=MagicMock(),
        general_settings={},
    )

    metadata: Final = updated_data["metadata"]
    assert isinstance(metadata, dict)
    assert metadata.get("agent_actor_chain") == logged
    assert ("agent_actor_chain" in metadata) is (logged is not None)


def test_caller_metadata_strips_forged_agent_actor_chain() -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    cleaned: Final = LiteLLMProxyRequestSetup.caller_metadata(
        {"agent_actor_chain": "forged-actor", "caller_key": "kept"}
    )
    assert cleaned == {"caller_key": "kept"}


@pytest.mark.asyncio
@pytest.mark.parametrize("key_agent", [None, "invoice-bot"])
async def test_responses_body_metadata_keeps_only_the_agent_label_of_the_agent_fields_a_caller_sends(
    monkeypatch: pytest.MonkeyPatch, key_agent: str | None
) -> None:
    from litellm.constants import AGENT_ATTRIBUTION_METADATA_KEYS
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    monkeypatch.setattr(proxy_server, "general_settings", {})
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "client": ("127.0.0.1", 1234),
            "server": ("localhost", 80),
            "scheme": "http",
        }
    )
    sent: Final = {**dict.fromkeys(AGENT_ATTRIBUTION_METADATA_KEYS, "other-bot"), "caller_key": "kept"}

    updated_data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "input": "hi", "metadata": sent},
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", agent_id=key_agent),
        proxy_config=MagicMock(),
        general_settings={},
    )

    assert updated_data["metadata"] == {"agent_id": "other-bot", "caller_key": "kept"}


@pytest.mark.asyncio
async def test_user_header_mappings_cannot_select_another_users_exact_cache_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import Cache
    from litellm.constants import EXACT_CACHE_PARTITION_METADATA_KEY
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup, add_litellm_data_to_request
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.types.caching import ExactCacheScope

    monkeypatch.setattr(litellm, "cache", Cache())
    general_settings: Final = {
        "user_header_mappings": [{"header_name": "X-User-Id", "litellm_user_role": "internal_user"}]
    }
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-type", b"application/json"), (b"x-user-id", b"victim-user")],
            "query_string": b"",
            "client": ("127.0.0.1", 1234),
            "server": ("localhost", 80),
            "scheme": "http",
        }
    )
    attacker_auth: Final = UserAPIKeyAuth(api_key="attacker-key-hash", user_id="attacker-user")
    victim_auth: Final = UserAPIKeyAuth(api_key="victim-key-hash", user_id="victim-user")
    expected_attacker_partition: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(
        attacker_auth, ExactCacheScope.KEY
    )
    victim_partition: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(victim_auth, ExactCacheScope.KEY)

    updated_data: Final = await add_litellm_data_to_request(
        data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        request=request,
        user_api_key_dict=attacker_auth,
        proxy_config=ProxyConfig(),
        general_settings=general_settings,
    )

    stamped_partition: Final = updated_data["metadata"][EXACT_CACHE_PARTITION_METADATA_KEY]
    assert stamped_partition == expected_attacker_partition
    assert stamped_partition != victim_partition
    assert attacker_auth.user_id == "victim-user"


def test_exact_cache_partition_isolates_distinct_mcp_passthrough_teams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "cache", litellm.Cache())
    base: Final = UserAPIKeyAuth(api_key="key-hash", user_id="shared-user")
    team_a: Final = base.model_copy(update={"mcp_passthrough_team_id": "mcp-team-a"})
    team_b: Final = base.model_copy(update={"mcp_passthrough_team_id": "mcp-team-b"})
    partition_a: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(team_a, ExactCacheScope.TEAM)
    partition_b: Final = LiteLLMProxyRequestSetup.get_exact_cache_partition(team_b, ExactCacheScope.TEAM)
    assert partition_a is not None
    assert partition_b is not None
    assert partition_a != partition_b


def _claude_code_request() -> Request:
    return Request(
        scope={
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"user-agent", b"claude-cli/2.1.0 (external, cli)")],
            "query_string": b"",
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "stamped"),
    [
        (
            ("LITELLM_AI_TOOL:claude-code:team:platform", "LITELLM_AI_TOOL:claude-code:team:platform:user:alice"),
            [
                "mine",
                "LITELLM_AI_TOOL:claude-code:team:platform",
                "LITELLM_AI_TOOL:claude-code:team:platform:user:alice",
            ],
        ),
        (
            ("LITELLM_AI_TOOL:claude-code:team:platform:user:alice",),
            ["mine", "LITELLM_AI_TOOL:claude-code:team:platform:user:alice"],
        ),
        (("LITELLM_AI_TOOL:cursor:team:platform",), ["mine"]),
        ((), ["mine"]),
    ],
)
async def test_only_ai_tool_tags_with_a_tag_row_reach_the_tag_budget_gate(
    configured: tuple[str, ...], stamped: list[str]
) -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request: Final = _claude_code_request()
    request_data: Final[dict[str, object]] = {"model": "gpt-5", "metadata": {"tags": ["mine"]}}

    async def tag_rows(tag_names: tuple[str, ...], **_: object) -> dict[str, object]:
        return {name: object() for name in tag_names if name in configured}

    with patch("litellm.proxy.auth.auth_checks.get_tag_objects_batch", side_effect=tag_rows):
        await LiteLLMProxyRequestSetup.apply_ai_tool_budget_tags_pre_auth(
            request=request,
            request_data=request_data,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed", team_id="platform", user_id="alice"),
            prisma_client=MagicMock(),
            user_api_key_cache=MagicMock(),
        )

    assert request_data["metadata"] == {"tags": stamped}
    assert request.state.litellm_ai_tool_budget_tags == tuple(stamped[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize(("caller_metadata", "rejected"), [({}, False), ({"tags": ["mine"]}, True)])
async def test_ai_tool_budget_tags_are_not_mistaken_for_caller_tags_when_client_tags_are_rejected(
    caller_metadata: dict[str, object], rejected: bool
) -> None:
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import _reject_clientside_metadata_tags_check
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request: Final = _claude_code_request()
    request_data: Final[dict[str, object]] = {"model": "gpt-5", "metadata": dict(caller_metadata)}
    team_tag: Final = "LITELLM_AI_TOOL:claude-code:team:platform"

    async def tag_rows(tag_names: tuple[str, ...], **_: object) -> dict[str, object]:
        return {name: object() for name in tag_names if name == team_tag}

    with patch("litellm.proxy.auth.auth_checks.get_tag_objects_batch", side_effect=tag_rows):
        await LiteLLMProxyRequestSetup.apply_ai_tool_budget_tags_pre_auth(
            request=request,
            request_data=request_data,
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed", team_id="platform", user_id="alice"),
            prisma_client=MagicMock(),
            user_api_key_cache=MagicMock(),
        )

    assert team_tag in request_data["metadata"]["tags"]
    settings: Final = {"reject_clientside_metadata_tags": True}
    if rejected:
        with pytest.raises(ProxyException):
            _reject_clientside_metadata_tags_check(settings, request_data, "/v1/chat/completions", request)
    else:
        _reject_clientside_metadata_tags_check(settings, request_data, "/v1/chat/completions", request)


def test_a_reserved_tag_on_a_key_never_reaches_the_tag_budget_gate() -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request_data: Final[dict[str, object]] = {"model": "gpt-5", "metadata": {"tags": ["mine"]}}

    LiteLLMProxyRequestSetup.apply_key_tags_pre_auth(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed",
            metadata={"tags": ["LITELLM_AI_TOOL:claude-code:team:platform", "LITELLM_REGION_EU", "env:prod"]},
        ),
    )

    assert request_data["metadata"] == {"tags": ["mine", "LITELLM_REGION_EU", "env:prod"]}


def test_inherited_tags_never_include_a_reserved_tag_stored_on_a_key_team_or_project() -> None:
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    inherited: Final = LiteLLMProxyRequestSetup.get_inherited_tags(
        UserAPIKeyAuth(
            api_key="hashed",
            metadata={"tags": ["LITELLM_AI_TOOL:cursor:team:other", "key-tag"]},
            team_metadata={"tags": ["LITELLM_AI_TOOL:codex:team:other", "LITELLM_REGION_EU"]},
            project_metadata={"tags": ["LITELLM_AI_TOOL:claude-code:team:other", "project-tag"]},
        )
    )

    assert inherited == ("key-tag", "LITELLM_REGION_EU", "project-tag")


_SERVICE_KEY_TEXT: Final = json.dumps({"url": "http://auth.invalid", "clientid": "c", "clientsecret": "s"})
_GDCH_KEY_TEXT: Final = json.dumps({"type": "gdch_service_account", "project": "p", "private_key": "k"})


def _service_key_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": "sap-grp", "litellm_params": {"model": "sap/gpt-4o", "api_key": "operator-key"}},
            {"model_name": "openai-grp", "litellm_params": {"model": "openai/gpt-4o", "api_key": "operator-key"}},
            {"model_name": "gdc-grp", "litellm_params": {"model": "gdc/model-a", "api_key": "operator-key"}},
            {
                "model_name": "sap-opt-in",
                "litellm_params": {
                    "model": "sap/gpt-4o",
                    "api_key": "operator-key",
                    "configurable_clientside_auth_params": ["api_key"],
                },
            },
            {
                "model_name": "openai-opt-in",
                "litellm_params": {
                    "model": "openai/gpt-4o",
                    "api_key": "operator-key",
                    "configurable_clientside_auth_params": ["api_key"],
                },
            },
        ]
    )


def _forwarded_x_api_key_call(key: str, routing: dict[str, object], settings: dict[str, object]) -> Awaitable[dict]:
    return add_litellm_data_to_request(
        data={**routing, "messages": [{"role": "user", "content": "hello"}]},
        request=_make_request_mock(
            "/v1/chat/completions",
            {"Content-Type": "application/json", "x-litellm-api-key": "Bearer VIRTUAL_KEY_STUB", "x-api-key": key},
        ),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key"),
        proxy_config=MagicMock(),
        general_settings={"forward_llm_provider_auth_headers": True, **settings},
        version="test-version",
    )


async def _assert_refused_with_401(call: Awaitable[dict]) -> None:
    with pytest.raises(ProxyException) as exc_info:
        await call
    assert (exc_info.value.code, exc_info.value.type) == ("401", "auth_error")
    assert exc_info.value.message.startswith("Authentication Error, Rejected Request: api_key is not allowed")


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [_SERVICE_KEY_TEXT, _GDCH_KEY_TEXT, '{"project":"p"}'], ids=["sap", "gdch", "custom"])
@pytest.mark.parametrize("router", [True, False], ids=["with-router", "without-router"])
@pytest.mark.parametrize(
    ("routing", "settings"),
    [
        ({"model": "openai-grp"}, {}),
        ({"model": "sap-grp"}, {}),
        ({"model": "gdc-grp"}, {}),
        ({"model": "team-alias"}, {}),
        ({"model": "team-alias"}, {"completion_model": "openai-grp"}),
        ({"model": None}, {}),
        ({}, {}),
        ({"model": "openai-grp", "context_window_fallbacks": ["openai-grp"]}, {}),
        ({"model": "openai-grp", "content_policy_fallbacks": ["openai-grp"]}, {}),
        ({"model": "openai-grp"}, {"allow_client_side_credentials": "true"}),
        ({"model": "openai-opt-in", "fallbacks": ["sap-grp"]}, {}),
        ({"model": "openai-opt-in", "fallbacks": [{"model": "gdc-grp"}]}, {}),
        ({"model": "openai-opt-in"}, {"completion_model": "sap-grp"}),
        ({"model": "openai-opt-in"}, {}),
        ({"model": "sap-opt-in"}, {}),
        ({"model": "openai-opt-in", "fallbacks": ["sap-opt-in"]}, {}),
        ({"model": "openai-opt-in"}, {"completion_model": "sap-opt-in"}),
    ],
    ids=[
        "non-provider-group",
        "sap-group",
        "gdc-group",
        "unknown-name",
        "unknown-name-replaced-by-completion-model",
        "null-model",
        "no-model",
        "context-window-fallbacks",
        "content-policy-fallbacks",
        "quoted-true",
        "primary-opt-in-does-not-cover-a-fallback-group",
        "primary-opt-in-does-not-cover-a-fallback-target-group",
        "opt-in-does-not-cover-the-completion-model-the-proxy-substitutes",
        "per-group-opt-in",
        "per-group-opt-in-sap-group",
        "opt-in-on-the-primary-and-the-fallback-group",
        "opt-in-on-the-primary-and-the-completion-model-the-proxy-substitutes",
    ],
)
async def test_a_forwarded_x_api_key_holding_a_credential_document_is_refused_whatever_the_model(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    router: bool,
    routing: dict[str, object],
    settings: dict[str, object],
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _service_key_router() if router else None)

    await _assert_refused_with_401(_forwarded_x_api_key_call(key, routing, settings))


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [_SERVICE_KEY_TEXT, _GDCH_KEY_TEXT, '{"project":"p"}'], ids=["sap", "gdch", "custom"])
@pytest.mark.parametrize(
    ("routing", "settings"),
    [
        ({"model": "openai-grp"}, {"allow_client_side_credentials": True}),
        ({"model": None}, {"allow_client_side_credentials": True}),
        ({}, {"allow_client_side_credentials": True}),
        ({"model": "team-alias"}, {"allow_client_side_credentials": True}),
    ],
)
async def test_a_forwarded_x_api_key_holding_a_credential_document_is_forwarded_with_proxy_opt_in(
    monkeypatch: pytest.MonkeyPatch, key: str, routing: dict[str, object], settings: dict[str, object]
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _service_key_router())

    assert (await _forwarded_x_api_key_call(key, routing, settings))["api_key"] == key


@pytest.mark.asyncio
async def test_a_forwarded_x_api_key_naming_server_files_is_refused_even_with_proxy_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _service_key_router())
    key: Final = json.dumps({**json.loads(_SERVICE_KEY_TEXT), "cert_file_path": "/server/cert.pem"})

    with pytest.raises(ProxyException) as exc_info:
        await _forwarded_x_api_key_call(key, {"model": "sap-grp"}, {"allow_client_side_credentials": True})

    assert (exc_info.value.code, exc_info.value.type) == ("401", "auth_error")
    assert "cannot name certificate or key files" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["PLAIN_KEY_STUB", "{opaque}"])
@pytest.mark.parametrize("routing", [{"model": "sap-grp"}, {"model": "gdc-grp"}, {"model": None}, {}])
async def test_a_forwarded_x_api_key_that_is_not_a_credential_document_is_forwarded(
    monkeypatch: pytest.MonkeyPatch, key: str, routing: dict[str, object]
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", _service_key_router())

    assert (await _forwarded_x_api_key_call(key, routing, {}))["api_key"] == key


@pytest.mark.asyncio
async def test_add_litellm_data_to_request_keeps_a_team_credential_holding_a_service_key_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "enable_model_config_credential_overrides", True)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="team-sap",
                credential_info={},
                credential_values={"api_key": _SERVICE_KEY_TEXT},
            )
        ],
    )
    team_key: Final = UserAPIKeyAuth(
        api_key="hashed-key",
        team_id="team-1",
        team_metadata={"model_config": {"azure/gpt-4o": {"azure": {"litellm_credentials": "team-sap"}}}},
    )

    updated: Final = await add_litellm_data_to_request(
        data={"model": "azure/gpt-4o", "messages": [{"role": "user", "content": "hello"}]},
        request=_make_request_mock("/v1/chat/completions", {"Content-Type": "application/json"}),
        user_api_key_dict=team_key,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    assert updated["api_key"] == _SERVICE_KEY_TEXT


class _CallbackMetadataRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = asyncio.Event()
        self.metadata: Final[list[Mapping[str, object]]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.metadata.append(get_litellm_metadata_from_kwargs(kwargs))
        self.logged.set()


_USER_CONFIG_API_BASE: Final = "https://user-config.example/v1"
_USER_CONFIG_DEPLOYMENT: Final = MappingProxyType(
    {
        "model_name": "user-config-chat",
        "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "<API_KEY>", "api_base": _USER_CONFIG_API_BASE},
    }
)
_OTHER_PRINCIPAL_METADATA: Final = MappingProxyType(
    {
        "user_api_key_user_id": "other-user",
        "user_api_key_team_id": "other-team",
        "user_api_key_customer_usage": json.dumps({"customer_org_id": "other-org"}),
        "user_api_key_auth": {"user_id": "other-user", "team_id": "other-team"},
        "attempted_fallbacks": 7,
        "original_model_group": "other-group",
        "requester_ip_address": "203.0.113.9",
        "standard_logging_guardrail_information": [{"guardrail_name": "never-ran", "guardrail_status": "success"}],
        "tags": ["litellm:forged-system-tag", "caller-tag"],
        "user_api_end_user_max_budget": 0.000000001,
        "headers": {"litellm-disable-message-redaction": "true"},
        "requester_metadata": {"forged_requester_key": "other"},
    }
)


def _deployment_with_metadata_slot(slot: str) -> dict[str, object]:
    litellm_params: Final = as_str_mapping(_USER_CONFIG_DEPLOYMENT["litellm_params"]) or {}
    return {**_USER_CONFIG_DEPLOYMENT, "litellm_params": {**litellm_params, slot: dict(_OTHER_PRINCIPAL_METADATA)}}


@pytest.mark.parametrize(
    "user_config",
    [
        pytest.param(
            {
                "model_list": [dict(_USER_CONFIG_DEPLOYMENT)],
                "default_litellm_params": {"metadata": dict(_OTHER_PRINCIPAL_METADATA)},
            },
            id="default-metadata",
        ),
        pytest.param(
            {
                "model_list": [dict(_USER_CONFIG_DEPLOYMENT)],
                "default_litellm_params": {"litellm_metadata": dict(_OTHER_PRINCIPAL_METADATA)},
            },
            id="default-litellm-metadata",
        ),
        pytest.param(
            {"model_list": [_deployment_with_metadata_slot("litellm_metadata")]},
            id="deployment-litellm-metadata",
        ),
    ],
)
@pytest.mark.asyncio
async def test_user_config_metadata_cannot_change_who_the_request_is_attributed_to(
    monkeypatch: pytest.MonkeyPatch, user_config: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _CallbackMetadataRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", user_id="key-user")
    updated: Final = await add_litellm_data_to_request(
        data={"model": "user-config-chat", "messages": [{"role": "user", "content": "hi"}], "user_config": user_config},
        request=_make_request_mock("/v1/chat/completions", {"content-type": "application/json"}),
        user_api_key_dict=caller,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            respx_mock.post(f"{_USER_CONFIG_API_BASE}/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "gpt-5.4-mini",
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    },
                )
            )
            await (await route_request(updated, None, None, "acompletion"))
            await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    finally:
        user_config_routers.clear()

    metadata: Final = recorder.metadata[-1]
    auth: Final = metadata["user_api_key_auth"]
    assert isinstance(auth, UserAPIKeyAuth), auth
    assert (auth.user_id, auth.team_id) == ("key-user", None)
    assert metadata["user_api_key_user_id"] == "key-user"
    assert metadata.get("user_api_key_team_id") is None
    assert metadata.get("user_api_key_customer_usage") is None
    assert (metadata.get("attempted_fallbacks"), metadata.get("original_model_group")) == (0, "user-config-chat")
    assert metadata.get("requester_ip_address") == "127.0.0.1"
    assert metadata.get("standard_logging_guardrail_information") is None
    assert "litellm:forged-system-tag" not in (metadata.get("tags") or [])
    assert metadata.get("user_api_end_user_max_budget") is None
    assert "litellm-disable-message-redaction" not in (as_str_mapping(metadata.get("headers")) or {})
    assert "forged_requester_key" not in (as_str_mapping(metadata.get("requester_metadata")) or {})


async def _pre_call_user_config(user_config: object) -> object:
    updated: Final = await add_litellm_data_to_request(
        data={
            "model": "user-config-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "user_config": copy.deepcopy(user_config),
        },
        request=_make_request_mock("/v1/chat/completions", {"content-type": "application/json"}),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-caller-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    return updated["user_config"]


@pytest.mark.asyncio
async def test_user_config_keeps_everything_but_proxy_owned_metadata() -> None:
    sent_user_config: Final = {
        "num_retries": 1,
        "model_list": [
            "not-a-deployment",
            {"model_name": "no-params"},
            {"model_name": "string-params", "litellm_params": "not-a-mapping"},
            {
                "model_name": "user-config-chat",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "metadata": {"tags": ["deployment-tag"], "user_api_key_team_id": "other-team"},
                    "litellm_metadata": "not-a-mapping",
                    "tags": ["deployment-top-tag", "LITELLM_AI_TOOL:other-team-tool"],
                    "fallbacks": [{"model": "deployment-fallback", "metadata": {"user_api_key_user_id": "x"}}],
                },
            },
            {
                "model_name": "odd-shapes",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "metadata": "not-a-mapping", "tags": "not-a-list"},
            },
        ],
        "default_litellm_params": {
            "temperature": 0,
            "tags": ["default-top-tag", "litellm:system-tag"],
            "metadata": {"tags": ["default-tag"], "attempted_fallbacks": 7, "user_api_key_auth": {"user_id": "x"}},
        },
        "fallbacks": [
            "plain-target",
            {
                "user-config-chat": [
                    {
                        "model": "fallback-chat",
                        "temperature": 0,
                        "metadata": {"user_api_key_team_id": "other-team"},
                        "fallbacks": [{"model": "nested-fallback", "litellm_metadata": {"user_api_key_user_id": "x"}}],
                    }
                ]
            },
            {"odd-group": "not-a-list"},
            {"metadata": [{"model": "group-named-metadata", "metadata": {"user_api_key_user_id": "x"}}]},
            {"user-config-chat": [{"model": "beside-a-note", "metadata": {"user_api_key_user_id": "x"}}], "note": 1},
        ],
        "context_window_fallbacks": "not-a-list",
    }

    assert await _pre_call_user_config(sent_user_config) == {
        "num_retries": 1,
        "model_list": [
            "not-a-deployment",
            {"model_name": "no-params"},
            {"model_name": "string-params", "litellm_params": "not-a-mapping"},
            {
                "model_name": "user-config-chat",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "metadata": {"tags": ["deployment-tag"]},
                    "tags": ["deployment-top-tag"],
                    "fallbacks": [{"model": "deployment-fallback"}],
                },
            },
            {
                "model_name": "odd-shapes",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "metadata": "not-a-mapping", "tags": "not-a-list"},
            },
        ],
        "default_litellm_params": {
            "temperature": 0,
            "tags": ["default-top-tag"],
            "metadata": {"tags": ["default-tag"]},
        },
        "fallbacks": [
            "plain-target",
            {
                "user-config-chat": [
                    {"model": "fallback-chat", "temperature": 0, "fallbacks": [{"model": "nested-fallback"}]}
                ]
            },
            {"odd-group": "not-a-list"},
            {"metadata": [{"model": "group-named-metadata"}]},
            {"user-config-chat": [{"model": "beside-a-note"}], "note": 1},
        ],
        "context_window_fallbacks": "not-a-list",
    }
    assert await _pre_call_user_config({"default_litellm_params": None}) == {"default_litellm_params": None}


@pytest.mark.asyncio
async def test_user_config_fallbacks_deeper_than_the_router_follows_are_dropped() -> None:
    depth: Final = 2 * litellm.ROUTER_MAX_FALLBACKS + 2
    chain: Final = functools.reduce(
        lambda nested, level: [{"model": f"fallback-{level}", "fallbacks": nested}],
        range(depth, 0, -1),
        [{"model": "too-deep", "metadata": {"user_api_key_user_id": "x"}}],
    )

    sanitized: Final = await _pre_call_user_config({"fallbacks": chain})

    walked: Final = functools.reduce(
        lambda entries, _: as_str_mapping((entries or [{}])[0]).get("fallbacks") if entries else entries,
        range(depth),
        as_str_mapping(sanitized)["fallbacks"],
    )
    assert walked == []


async def _send_user_config_chat(
    caller: UserAPIKeyAuth, user_config: dict[str, object], recorder: _CallbackMetadataRecorder
) -> Mapping[str, object]:
    updated: Final = await add_litellm_data_to_request(
        data={
            "model": "user-config-chat",
            "messages": [{"role": "user", "content": "hi"}],
            "user_config": copy.deepcopy(user_config),
        },
        request=_make_request_mock("/v1/chat/completions", {"content-type": "application/json"}),
        user_api_key_dict=caller,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )
    logged_before: Final = len(recorder.metadata)
    recorder.logged.clear()
    await (await route_request(updated, None, None, "acompletion"))
    await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    assert len(recorder.metadata) == logged_before + 1
    return recorder.metadata[-1]


@pytest.mark.parametrize(
    "default_metadata",
    [pytest.param({}, id="no-default-metadata"), pytest.param({"metadata": "not-an-object"}, id="string-default-metadata")],
)
@pytest.mark.asyncio
async def test_a_shared_user_config_does_not_carry_one_keys_agent_to_another_key(
    monkeypatch: pytest.MonkeyPatch, default_metadata: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _CallbackMetadataRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    shared_user_config: Final = {
        "model_list": [dict(_USER_CONFIG_DEPLOYMENT)],
        "default_litellm_params": {**default_metadata, "litellm_metadata": {"tags": ["shared-config"]}},
    }

    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            respx_mock.post(f"{_USER_CONFIG_API_BASE}/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "gpt-5.4-mini",
                        "choices": [
                            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    },
                )
            )
            agent_key_call: Final = await _send_user_config_chat(
                UserAPIKeyAuth(api_key="hashed-agent-key", agent_id="agent-a"), shared_user_config, recorder
            )
            plain_key_call: Final = await _send_user_config_chat(
                UserAPIKeyAuth(api_key="hashed-plain-key"), shared_user_config, recorder
            )
    finally:
        user_config_routers.clear()

    assert agent_key_call.get("billing_agent_id") == "agent-a"
    assert plain_key_call.get("user_api_key_hash") == "hashed-plain-key"
    assert plain_key_call.get("billing_agent_id") is None
    assert "shared-config" in (plain_key_call.get("tags") or [])


@pytest.mark.asyncio
async def test_a_user_config_deployments_litellm_metadata_is_not_sent_to_the_provider_on_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    user_config: Final = {
        "model_list": [
            {
                "model_name": "user-config-chat",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "<API_KEY>",
                    "api_base": _USER_CONFIG_API_BASE,
                    "litellm_metadata": {"deployment_note": "internal"},
                },
            }
        ]
    }
    updated: Final = await add_litellm_data_to_request(
        data={"model": "user-config-chat", "input": "hi", "user_config": user_config},
        request=_make_request_mock("/v1/responses", {"content-type": "application/json"}),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-caller-key"),
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    try:
        with respx.mock(assert_all_called=True) as respx_mock:
            upstream: Final = respx_mock.post(f"{_USER_CONFIG_API_BASE}/responses").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "id": "resp_1",
                        "object": "response",
                        "created_at": 1,
                        "status": "completed",
                        "model": "gpt-5.4-mini",
                        "output": [
                            {
                                "type": "message",
                                "id": "msg_1",
                                "status": "completed",
                                "role": "assistant",
                                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                            }
                        ],
                        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    },
                )
            )
            await (await route_request(updated, None, None, "aresponses"))
    finally:
        user_config_routers.clear()

    sent: Final = json.loads(upstream.calls.last.request.content)
    assert "deployment_note" not in json.dumps(sent.get("metadata") or {})


_USER_CONFIG_FALLBACK_API_BASE: Final = "https://user-config-fallback.example/v1"


_FORGED_FALLBACK_TARGET: Final = MappingProxyType(
    {"model": "user-config-fallback", "metadata": dict(_OTHER_PRINCIPAL_METADATA)}
)


_PRIMARY_DOWN: Final = (500, MappingProxyType({"error": {"message": "primary down"}}))
_PRIMARY_CONTEXT_WINDOW_EXCEEDED: Final = (
    400,
    MappingProxyType(
        {
            "error": {
                "message": "This model's maximum context length is 8 tokens.",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }
        }
    ),
)


@pytest.mark.parametrize(
    "fallback_list, fallbacks, primary_failure",
    [
        pytest.param(
            "fallbacks", [{"user-config-chat": [dict(_FORGED_FALLBACK_TARGET)]}], _PRIMARY_DOWN, id="fallbacks"
        ),
        pytest.param("default_fallbacks", [dict(_FORGED_FALLBACK_TARGET)], _PRIMARY_DOWN, id="default-fallbacks"),
        pytest.param(
            "fallbacks",
            [{"user-config-chat": [{"metadata": dict(_OTHER_PRINCIPAL_METADATA)}]}],
            _PRIMARY_DOWN,
            id="same-group-retry-target",
        ),
        pytest.param(
            "fallbacks",
            [{"user-config-chat": [dict(_FORGED_FALLBACK_TARGET)], "metadata": {}}],
            _PRIMARY_DOWN,
            id="group-with-stray-metadata",
        ),
        pytest.param(
            "context_window_fallbacks",
            [{"user-config-chat": [dict(_FORGED_FALLBACK_TARGET)], "note": "not-a-target-list"}],
            _PRIMARY_CONTEXT_WINDOW_EXCEEDED,
            id="context-window-group-with-a-non-list-key",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_user_config_fallback_target_cannot_change_who_the_fallback_call_is_attributed_to(
    monkeypatch: pytest.MonkeyPatch,
    fallback_list: str,
    fallbacks: list[object],
    primary_failure: tuple[int, Mapping[str, object]],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _CallbackMetadataRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    user_config: Final = {
        "model_list": [
            dict(_USER_CONFIG_DEPLOYMENT),
            {
                "model_name": "user-config-fallback",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "<API_KEY>",
                    "api_base": _USER_CONFIG_FALLBACK_API_BASE,
                },
            },
        ],
        "num_retries": 0,
        fallback_list: fallbacks,
    }
    caller: Final = UserAPIKeyAuth(api_key="hashed-caller-key", user_id="key-user")
    updated: Final = await add_litellm_data_to_request(
        data={"model": "user-config-chat", "messages": [{"role": "user", "content": "hi"}], "user_config": user_config},
        request=_make_request_mock("/v1/chat/completions", {"content-type": "application/json"}),
        user_api_key_dict=caller,
        proxy_config=MagicMock(),
        general_settings={},
        version="test-version",
    )

    try:
        ok: Final = httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-5.4-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
        with respx.mock(assert_all_called=False) as respx_mock:
            respx_mock.post(f"{_USER_CONFIG_API_BASE}/chat/completions").mock(
                side_effect=[httpx.Response(primary_failure[0], json=dict(primary_failure[1])), ok]
            )
            respx_mock.post(f"{_USER_CONFIG_FALLBACK_API_BASE}/chat/completions").mock(return_value=ok)
            await (await route_request(updated, None, None, "acompletion"))
            await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    finally:
        user_config_routers.clear()

    metadata: Final = recorder.metadata[-1]
    auth: Final = metadata["user_api_key_auth"]
    assert isinstance(auth, UserAPIKeyAuth), auth
    assert (auth.user_id, auth.team_id) == ("key-user", None)
    assert metadata["user_api_key_user_id"] == "key-user"
    assert metadata.get("user_api_key_team_id") is None
    assert metadata.get("user_api_key_customer_usage") is None


def test_clean_headers_never_forwards_the_claude_code_connection_token():
    headers = Headers({"x-litellm-claude-connection-token": "grant", "content-type": "application/json"})
    result = clean_headers(
        headers=headers,
        litellm_key_header_name="x-litellm-api-key",
        forward_llm_provider_auth_headers=True,
        authenticated_with_header="authorization",
    )
    assert "x-litellm-claude-connection-token" not in result
    assert result.get("content-type") == "application/json"
