import asyncio
import functools
import json
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any, ClassVar, Dict, Final, List, Optional, TypeAlias, Union
from unittest.mock import Mock

import pytest
import time_machine
from fastapi import HTTPException, Request
from opentelemetry.trace import Span
from starlette.datastructures import State

from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import derivations
from litellm.integrations.custom_logger_v2.field_sources import HookArgs
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import get_docs_url, get_openapi_url
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import ChatCompletionUsageBlock
from litellm.types.utils import TRUSTED_CALLBACK_VARS_FIELD, GenericStreamingChunk, Usage

from unittest.mock import AsyncMock, MagicMock, patch

from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

import litellm
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import (
    check_complete_credentials,
    is_request_body_safe,
)
from litellm.proxy.litellm_pre_call_utils import (
    get_dynamic_logging_metadata,
    add_litellm_data_to_request,
)
from litellm.router import Router
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

pytestmark = pytest.mark.xdist_group("proxy_heavy")


@pytest.fixture
def mock_request(monkeypatch):
    mock_request = Mock(spec=Request)
    mock_request.query_params = {}  # Set mock query_params to an empty dictionary
    mock_request.headers = {"traceparent": "test_traceparent"}
    mock_request.state = (
        State()
    )  # Real State so _safe_get_request_headers caching works
    monkeypatch.setattr(
        "litellm.proxy.litellm_pre_call_utils.add_litellm_data_to_request", mock_request
    )
    return mock_request


@pytest.mark.parametrize("endpoint", ["/v1/threads", "/v1/thread/123"])
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_thread_endpoint(endpoint, mock_request):
    mock_request.url.path = endpoint
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"
    )
    proxy_config = Mock()

    data = {}
    await add_litellm_data_to_request(
        data, mock_request, user_api_key_dict, proxy_config
    )

    print("DATA: ", data)

    assert "litellm_metadata" in data
    assert "metadata" not in data


@pytest.mark.parametrize(
    "endpoint", ["/chat/completions", "/v1/completions", "/completions"]
)
@pytest.mark.asyncio
async def test_add_litellm_data_to_request_non_thread_endpoint(endpoint, mock_request):
    mock_request.url.path = endpoint
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"
    )
    proxy_config = Mock()

    data = {}
    await add_litellm_data_to_request(
        data, mock_request, user_api_key_dict, proxy_config
    )

    print("DATA: ", data)

    assert "metadata" in data
    assert "litellm_metadata" not in data


# test adding traceparent


@pytest.mark.parametrize(
    "endpoint", ["/chat/completions", "/v1/completions", "/completions"]
)
@pytest.mark.asyncio
async def test_traceparent_not_added_by_default(endpoint, mock_request):
    """
    This tests that traceparent is not forwarded in the extra_headers

    We had an incident where bedrock calls were failing because traceparent was forwarded
    """
    from litellm.integrations.opentelemetry import OpenTelemetry

    otel_logger = OpenTelemetry()
    setattr(litellm.proxy.proxy_server, "open_telemetry_logger", otel_logger)

    mock_request.url.path = endpoint
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"
    )
    proxy_config = Mock()

    data = {}
    await add_litellm_data_to_request(
        data, mock_request, user_api_key_dict, proxy_config
    )

    print("DATA: ", data)

    _extra_headers = data.get("extra_headers") or {}
    assert "traceparent" not in _extra_headers

    setattr(litellm.proxy.proxy_server, "open_telemetry_logger", None)


@pytest.mark.parametrize(
    "request_tags", [None, ["request_tag1", "request_tag2", "request_tag3"]]
)
@pytest.mark.parametrize(
    "request_sl_metadata", [None, {"request_key": "request_value"}]
)
@pytest.mark.parametrize("key_tags", [None, ["key_tag1", "key_tag2", "key_tag3"]])
@pytest.mark.parametrize("key_sl_metadata", [None, {"key_key": "key_value"}])
@pytest.mark.parametrize("team_tags", [None, ["team_tag1", "team_tag2", "team_tag3"]])
@pytest.mark.parametrize("team_sl_metadata", [None, {"team_key": "team_value"}])
@pytest.mark.asyncio
async def test_add_key_or_team_level_spend_logs_metadata_to_request(
    mock_request,
    request_tags,
    request_sl_metadata,
    team_tags,
    key_sl_metadata,
    team_sl_metadata,
    key_tags,
):
    ## COMPLETE LIST OF TAGS
    all_tags = []
    if request_tags is not None:
        print("Request Tags - {}".format(request_tags))
        all_tags.extend(request_tags)
    if key_tags is not None:
        print("Key Tags - {}".format(key_tags))
        all_tags.extend(key_tags)
    if team_tags is not None:
        print("Team Tags - {}".format(team_tags))
        all_tags.extend(team_tags)

    ## COMPLETE SPEND_LOGS METADATA
    all_sl_metadata = {}
    if request_sl_metadata is not None:
        all_sl_metadata.update(request_sl_metadata)
    if key_sl_metadata is not None:
        all_sl_metadata.update(key_sl_metadata)
    if team_sl_metadata is not None:
        all_sl_metadata.update(team_sl_metadata)

    print(f"team_sl_metadata: {team_sl_metadata}")
    mock_request.url.path = "/chat/completions"
    key_metadata = {
        "tags": key_tags,
        "spend_logs_metadata": key_sl_metadata,
    }
    team_metadata = {
        "tags": team_tags,
        "spend_logs_metadata": team_sl_metadata,
    }
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata=key_metadata,
        team_metadata=team_metadata,
    )
    proxy_config = Mock()

    data = {"metadata": {}}
    if request_tags is not None:
        data["metadata"]["tags"] = request_tags
    if request_sl_metadata is not None:
        data["metadata"]["spend_logs_metadata"] = request_sl_metadata

    print(data)
    new_data = await add_litellm_data_to_request(
        data, mock_request, user_api_key_dict, proxy_config
    )

    print("New Data: {}".format(new_data))
    print("all_tags: {}".format(all_tags))
    assert "metadata" in new_data
    if len(all_tags) == 0:
        assert "tags" not in new_data["metadata"], "Expected=No tags. Got={}".format(
            new_data["metadata"]["tags"]
        )
    else:
        assert new_data["metadata"]["tags"] == all_tags, "Expected={}. Got={}".format(
            all_tags, new_data["metadata"].get("tags", None)
        )

    if len(all_sl_metadata.keys()) == 0:
        assert (
            "spend_logs_metadata" not in new_data["metadata"]
        ), "Expected=No spend logs metadata. Got={}".format(
            new_data["metadata"]["spend_logs_metadata"]
        )
    else:
        assert (
            new_data["metadata"]["spend_logs_metadata"] == all_sl_metadata
        ), "Expected={}. Got={}".format(
            all_sl_metadata, new_data["metadata"]["spend_logs_metadata"]
        )
    # assert (
    #     new_data["metadata"]["spend_logs_metadata"] == metadata["spend_logs_metadata"]
    # )


@pytest.mark.parametrize(
    "callback_vars",
    [
        {
            "langfuse_host": "https://us.cloud.langfuse.com",
            "langfuse_public_key": "pk-lf-9636b7a6-c066",
            "langfuse_secret_key": "sk-lf-7cc8b620",
        }
    ],
)
def test_dynamic_logging_metadata_key_and_team_metadata(callback_vars):
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()
    user_api_key_dict = UserAPIKeyAuth(
        token="sk-test-mock-token-789",
        key_name="sk-...63Fg",
        key_alias=None,
        spend=0.000111,
        max_budget=None,
        expires=None,
        models=[],
        aliases={},
        config={},
        user_id=None,
        team_id="ishaan-special-team_e02dd54f-f790-4755-9f93-73734f415898",
        max_parallel_requests=None,
        metadata={
            "logging": [
                {
                    "callback_name": "langfuse",
                    "callback_type": "success",
                    "callback_vars": callback_vars,
                }
            ]
        },
        tpm_limit=None,
        rpm_limit=None,
        budget_duration=None,
        budget_reset_at=None,
        allowed_cache_controls=[],
        permissions={},
        model_spend={},
        model_max_budget={},
        soft_budget_cooldown=False,
        litellm_budget_table=None,
        org_id=None,
        team_spend=0.000132,
        team_alias=None,
        team_tpm_limit=None,
        team_rpm_limit=None,
        team_max_budget=None,
        team_models=[],
        team_blocked=False,
        soft_budget=None,
        team_model_aliases=None,
        team_member_spend=None,
        team_member=None,
        team_metadata={},
        end_user_id=None,
        end_user_tpm_limit=None,
        end_user_rpm_limit=None,
        end_user_max_budget=None,
        last_refreshed_at=1726101560.967527,
        api_key="sk-test-mock-api-key-202",
        user_role=LitellmUserRoles.INTERNAL_USER,
        allowed_model_region=None,
        parent_otel_span=None,
        rpm_limit_per_model=None,
        tpm_limit_per_model=None,
    )
    callbacks = get_dynamic_logging_metadata(
        user_api_key_dict=user_api_key_dict, proxy_config=proxy_config
    )

    assert callbacks is not None

    for var in callbacks.callback_vars.values():
        assert "os.environ" not in var


def test_dynamic_logging_metadata_ignores_env_references_from_key_metadata(
    monkeypatch,
):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY_TEMP", "server-side-secret")
    monkeypatch.setattr(
        litellm.utils,
        "get_secret",
        lambda *args, **kwargs: pytest.fail("get_secret should not be called"),
    )
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()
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

    callbacks = get_dynamic_logging_metadata(
        user_api_key_dict=user_api_key_dict, proxy_config=proxy_config
    )

    assert callbacks is None


@pytest.mark.parametrize(
    "callback_vars",
    [
        {
            "turn_off_message_logging": True,
        },
        {
            "turn_off_message_logging": False,
        },
    ],
)
def test_dynamic_turn_off_message_logging(callback_vars):
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()
    user_api_key_dict = UserAPIKeyAuth(
        token="sk-test-mock-token-789",
        key_name="sk-...63Fg",
        key_alias=None,
        spend=0.000111,
        max_budget=None,
        expires=None,
        models=[],
        aliases={},
        config={},
        user_id=None,
        team_id="ishaan-special-team_e02dd54f-f790-4755-9f93-73734f415898",
        max_parallel_requests=None,
        metadata={
            "logging": [
                {
                    "callback_name": "datadog",
                    "callback_vars": callback_vars,
                }
            ]
        },
        tpm_limit=None,
        rpm_limit=None,
        budget_duration=None,
        budget_reset_at=None,
        allowed_cache_controls=[],
        permissions={},
        model_spend={},
        model_max_budget={},
        soft_budget_cooldown=False,
        litellm_budget_table=None,
        org_id=None,
        team_spend=0.000132,
        team_alias=None,
        team_tpm_limit=None,
        team_rpm_limit=None,
        team_max_budget=None,
        team_models=[],
        team_blocked=False,
        soft_budget=None,
        team_model_aliases=None,
        team_member_spend=None,
        team_member=None,
        team_metadata={},
        end_user_id=None,
        end_user_tpm_limit=None,
        end_user_rpm_limit=None,
        end_user_max_budget=None,
        last_refreshed_at=1726101560.967527,
        api_key="sk-test-mock-api-key-202",
        user_role=LitellmUserRoles.INTERNAL_USER,
        allowed_model_region=None,
        parent_otel_span=None,
        rpm_limit_per_model=None,
        tpm_limit_per_model=None,
    )
    callbacks = get_dynamic_logging_metadata(
        user_api_key_dict=user_api_key_dict, proxy_config=proxy_config
    )

    assert callbacks is not None
    # AddTeamCallback's validator stringifies callback_var values, so compare
    # against the str() of the input rather than the input bool directly.
    assert callbacks.callback_vars["turn_off_message_logging"] == str(
        callback_vars["turn_off_message_logging"]
    )


@pytest.mark.parametrize(
    "allow_client_side_credentials, expect_error", [(True, False), (False, True)]
)
def test_is_request_body_safe_global_enabled(
    allow_client_side_credentials, expect_error
):
    from litellm import Router

    error_raised = False

    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "sk-openai-unit-test",
                },
            }
        ]
    )
    try:
        is_request_body_safe(
            request_body={"api_base": "hello-world"},
            general_settings={
                "allow_client_side_credentials": allow_client_side_credentials
            },
            llm_router=llm_router,
            model="gpt-3.5-turbo",
        )
    except Exception as e:
        print(e)
        error_raised = True

    assert expect_error == error_raised


@pytest.mark.parametrize(
    "allow_client_side_credentials, expect_error", [(True, False), (False, True)]
)
def test_is_request_body_safe_model_enabled(
    allow_client_side_credentials, expect_error
):
    from litellm import Router

    error_raised = False

    llm_router = Router(
        model_list=[
            {
                "model_name": "fireworks_ai/*",
                "litellm_params": {
                    "model": "fireworks_ai/*",
                    "api_key": "sk-fireworks-unit-test",
                    "configurable_clientside_auth_params": (
                        ["api_base"] if allow_client_side_credentials else []
                    ),
                },
            }
        ]
    )
    try:
        is_request_body_safe(
            request_body={"api_base": "hello-world"},
            general_settings={},
            llm_router=llm_router,
            model="fireworks_ai/my-new-model",
        )
    except Exception as e:
        print(e)
        error_raised = True

    assert expect_error == error_raised


def _assert_check_complete_credentials(api_key_value, expect_complete):
    request_body = {"model": "gpt-3.5-turbo", "api_key": api_key_value}
    result = check_complete_credentials(request_body=request_body)
    assert result == expect_complete


def test_check_complete_credentials_with_real_key():
    _assert_check_complete_credentials(
        api_key_value="sk-" + "x" * 8, expect_complete=True
    )


def test_check_complete_credentials_with_empty_string():
    _assert_check_complete_credentials(api_key_value="", expect_complete=False)


def test_check_complete_credentials_with_none():
    _assert_check_complete_credentials(api_key_value=None, expect_complete=False)


def test_check_complete_credentials_with_whitespace():
    _assert_check_complete_credentials(api_key_value="   ", expect_complete=False)


def test_reading_openai_org_id_from_headers():
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    headers = {
        "OpenAI-Organization": "test_org_id",
    }
    org_id = LiteLLMProxyRequestSetup.get_openai_org_id_from_headers(headers)
    assert org_id == "test_org_id"


@pytest.mark.parametrize(
    "headers, general_settings, expected_data",
    [
        (
            {"X-OpenWebUI-User-Id": "ishaan3"},
            {"user_header_name": "X-OpenWebUI-User-Id"},
            "ishaan3",
        ),
        (
            {"x-openwebui-user-id": "ishaan3"},
            {"user_header_name": "X-OpenWebUI-User-Id"},
            "ishaan3",
        ),
        ({"X-OpenWebUI-User-Id": "ishaan3"}, {}, None),
        ({}, None, None),
    ],
)
def test_add_litellm_data_for_backend_llm_call(
    headers, general_settings, expected_data
):
    import json

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    UserAPIKeyAuth(api_key="test_api_key", user_id="test_user_id", org_id="test_org_id")

    data = LiteLLMProxyRequestSetup.get_user_from_headers(
        headers=headers,
        general_settings=general_settings,
    )

    assert json.dumps(data, sort_keys=True) == json.dumps(expected_data, sort_keys=True)


def test_foward_litellm_user_info_to_backend_llm_call():
    import json

    litellm.add_user_information_to_llm_headers = True

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"
    )

    data = LiteLLMProxyRequestSetup.add_headers_to_llm_call(
        headers={},
        user_api_key_dict=user_api_key_dict,
    )

    # All header values must be str/bytes so httpx won't reject them when the
    # downstream client builds the request (regression: #27458).
    for k, v in data.items():
        assert isinstance(v, (str, bytes)), (
            f"header {k!r} has non-str value {v!r} ({type(v).__name__}); "
            "httpx will raise 'Header value must be str or bytes' when the LLM "
            "request is built."
        )

    expected_data = {
        "x-litellm-user_api_key_user_id": "test_user_id",
        "x-litellm-user_api_key_org_id": "test_org_id",
        "x-litellm-user_api_key_hash": "test_api_key",
        "x-litellm-user_api_key_spend": "0.0",
        "x-litellm-user_api_key_auth_metadata": "{}",
    }

    assert json.dumps(data, sort_keys=True) == json.dumps(expected_data, sort_keys=True)


def test_update_internal_user_params():
    from litellm.proxy._types import NewUserRequest
    from litellm.proxy.management_endpoints.internal_user_endpoints import (
        _update_internal_new_user_params,
    )

    litellm.default_internal_user_params = {
        "max_budget": 100,
        "budget_duration": "30d",
        "models": ["gpt-3.5-turbo"],
    }

    data = NewUserRequest(user_role="internal_user", user_email="krrish3@berri.ai")
    data_json = data.model_dump()
    updated_data_json = _update_internal_new_user_params(data_json, data)
    assert updated_data_json["models"] == litellm.default_internal_user_params["models"]
    assert (
        updated_data_json["max_budget"]
        == litellm.default_internal_user_params["max_budget"]
    )
    assert (
        updated_data_json["budget_duration"]
        == litellm.default_internal_user_params["budget_duration"]
    )


def test_update_internal_new_user_params_with_no_initial_role_set():
    from litellm.proxy._types import NewUserRequest
    from litellm.proxy.management_endpoints.internal_user_endpoints import (
        _update_internal_new_user_params,
    )

    litellm.default_internal_user_params = {
        "max_budget": 100,
        "budget_duration": "30d",
        "models": ["gpt-3.5-turbo"],
    }

    data = NewUserRequest(user_email="krrish3@berri.ai")
    data_json = data.model_dump()
    updated_data_json = _update_internal_new_user_params(data_json, data)
    assert updated_data_json["models"] == litellm.default_internal_user_params["models"]
    assert (
        updated_data_json["max_budget"]
        == litellm.default_internal_user_params["max_budget"]
    )
    assert (
        updated_data_json["budget_duration"]
        == litellm.default_internal_user_params["budget_duration"]
    )


def test_update_internal_new_user_params_with_user_defined_values():
    from litellm.proxy._types import NewUserRequest
    from litellm.proxy.management_endpoints.internal_user_endpoints import (
        _update_internal_new_user_params,
    )

    litellm.default_internal_user_params = {
        "max_budget": 100,
        "budget_duration": "30d",
        "models": ["gpt-3.5-turbo"],
        "user_role": "proxy_admin",
    }

    data = NewUserRequest(
        user_email="krrish3@berri.ai", max_budget=1000, budget_duration="1mo"
    )
    data_json = data.model_dump()
    updated_data_json = _update_internal_new_user_params(data_json, data)
    assert updated_data_json["user_email"] == "krrish3@berri.ai"
    assert updated_data_json["user_role"] == "proxy_admin"
    assert updated_data_json["max_budget"] == 1000
    assert updated_data_json["budget_duration"] == "1mo"


@pytest.mark.asyncio
async def test_proxy_config_update_from_db():
    from pydantic import BaseModel

    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()

    pc = AsyncMock()

    test_config = {
        "litellm_settings": {
            "callbacks": ["prometheus", "otel"],
        }
    }

    class ReturnValue(BaseModel):
        param_name: str
        param_value: dict

    async def get_litellm_settings(_: object, section: str) -> ReturnValue | None:
        if section != "litellm_settings":
            return None
        return ReturnValue(
            param_name="litellm_settings",
            param_value={
                "success_callback": "langfuse",
            },
        )

    proxy_config._load_yaml_settings_stores(test_config)

    with patch("litellm.proxy.proxy_server.get_config_param", side_effect=get_litellm_settings):
        new_config = await proxy_config._update_config_from_db(
            prisma_client=pc,
            config=test_config,
            store_model_in_db=True,
        )

        assert new_config == {
            "litellm_settings": {
                "callbacks": ["prometheus", "otel"],
                "success_callback": "langfuse",
            }
        }


@pytest.mark.asyncio
async def test_prepare_key_update_data():
    from litellm.proxy._types import LiteLLM_VerificationToken, UpdateKeyRequest
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        prepare_key_update_data,
    )

    existing_key_row = MagicMock(spec=LiteLLM_VerificationToken)
    existing_key_row.metadata = {}
    data = UpdateKeyRequest(key="test_key", models=["gpt-4"], duration="120s")
    updated_data = await prepare_key_update_data(data, existing_key_row)
    assert "expires" in updated_data

    data = UpdateKeyRequest(key="test_key", metadata={})
    updated_data = await prepare_key_update_data(data, existing_key_row)
    assert updated_data["metadata"] == {}

    data = UpdateKeyRequest(key="test_key", metadata=None)
    updated_data = await prepare_key_update_data(data, existing_key_row)
    assert updated_data["metadata"] is None

    # Test duration "-1" sets expires to None (never expires)
    data = UpdateKeyRequest(key="test_key", duration="-1")
    updated_data = await prepare_key_update_data(data, existing_key_row)
    assert updated_data["expires"] is None


@pytest.mark.parametrize(
    "env_vars, expected_url",
    [
        ({}, "/"),  # default case
        ({"DOCS_URL": "/custom-docs"}, "/custom-docs"),  # custom URL
        (
            {"DOCS_URL": "https://example.com/docs"},
            "https://example.com/docs",
        ),  # full URL
        ({"NO_DOCS": "True"}, None),  # docs disabled
    ],
)
def test_get_docs_url(env_vars: dict[str, str], expected_url: str | None) -> None:
    original_url: Final = get_docs_url()
    with pytest.MonkeyPatch.context() as environment:
        for key in ("DOCS_URL", "NO_DOCS"):
            environment.delenv(key, raising=False)

        for key, value in env_vars.items():
            environment.setenv(key, value)

        result: Final = get_docs_url()
        assert result == expected_url

    assert get_docs_url() == original_url


@pytest.mark.parametrize(
    "env_vars, expected_url",
    [
        ({}, "/openapi.json"),  # default case
        ({"OPENAPI_URL": "/custom-openapi.json"}, "/custom-openapi.json"),  # custom URL
        (
            {"OPENAPI_URL": "https://example.com/openapi.json"},
            "https://example.com/openapi.json",
        ),  # full URL
        ({"NO_OPENAPI": "True"}, None),  # openapi disabled
    ],
)
def test_get_openapi_url(env_vars: dict[str, str], expected_url: str | None) -> None:
    original_url: Final = get_openapi_url()
    with pytest.MonkeyPatch.context() as environment:
        for key in ("OPENAPI_URL", "NO_OPENAPI"):
            environment.delenv(key, raising=False)

        for key, value in env_vars.items():
            environment.setenv(key, value)

        result: Final = get_openapi_url()
        assert result == expected_url

    assert get_openapi_url() == original_url


@pytest.mark.parametrize(
    "request_tags, tags_to_add, expected_tags",
    [
        (None, None, []),  # both None
        (["tag1", "tag2"], None, ["tag1", "tag2"]),  # tags_to_add is None
        (None, ["tag3", "tag4"], ["tag3", "tag4"]),  # request_tags is None
        (
            ["tag1", "tag2"],
            ["tag3", "tag4"],
            ["tag1", "tag2", "tag3", "tag4"],
        ),  # both have unique tags
        (
            ["tag1", "tag2"],
            ["tag2", "tag3"],
            ["tag1", "tag2", "tag3"],
        ),  # overlapping tags
        ([], [], []),  # both empty lists
        ("not_a_list", ["tag1"], ["tag1"]),  # request_tags invalid type
        (["tag1"], "not_a_list", ["tag1"]),  # tags_to_add invalid type
        (
            ["tag1"],
            ["tag1", "tag2"],
            ["tag1", "tag2"],
        ),  # duplicate tags in inputs
    ],
)
def test_merge_tags(request_tags, tags_to_add, expected_tags):
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    result = LiteLLMProxyRequestSetup._merge_tags(
        request_tags=request_tags, tags_to_add=tags_to_add
    )

    assert isinstance(result, list)
    assert sorted(result) == sorted(expected_tags)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_tags, request_tags, expected_tags",
    [
        # exact duplicates
        (["tag1", "tag2", "tag3"], ["tag1", "tag2", "tag3"], ["tag1", "tag2", "tag3"]),
        # partial duplicates
        (
            ["tag1", "tag2", "tag3"],
            ["tag2", "tag3", "tag4"],
            ["tag1", "tag2", "tag3", "tag4"],
        ),
        # duplicates within key tags
        (["tag1", "tag2"], ["tag3", "tag4"], ["tag1", "tag2", "tag3", "tag4"]),
        # duplicates within request tags
        (["tag1", "tag2"], ["tag2", "tag3", "tag4"], ["tag1", "tag2", "tag3", "tag4"]),
        # case sensitive duplicates
        (["Tag1", "TAG2"], ["tag1", "tag2"], ["Tag1", "TAG2", "tag1", "tag2"]),
    ],
)
async def test_add_litellm_data_to_request_duplicate_tags(
    key_tags, request_tags, expected_tags
):
    """
    Test to verify duplicate tags between request and key metadata are handled correctly


    Aggregation logic when checking spend can be impacted if duplicate tags are not handled correctly.

    User feedback:
    "If I register my key with tag1 and
    also pass the same tag1 when using the key
    then I see tag1 twice in the
    LiteLLM_SpendLogs table request_tags column. This can mess up aggregation logic"
    """
    mock_request = Mock(spec=Request)
    mock_request.url.path = "/chat/completions"
    mock_request.query_params = {}
    mock_request.headers = {}
    mock_request.state = State()

    # Setup key with tags in metadata.
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        metadata={"tags": key_tags},
    )

    # Setup request data with tags
    data = {"metadata": {"tags": request_tags}}

    # Process request
    proxy_config = Mock()
    result = await add_litellm_data_to_request(
        data=data,
        request=mock_request,
        user_api_key_dict=user_api_key_dict,
        proxy_config=proxy_config,
    )

    # Verify results
    assert "metadata" in result
    assert "tags" in result["metadata"]
    assert sorted(result["metadata"]["tags"]) == sorted(
        expected_tags
    ), f"Expected {expected_tags}, got {result['metadata']['tags']}"


@pytest.mark.parametrize(
    "general_settings, user_api_key_dict, request_body, expected_error",
    [
        (
            {"enforced_params": ["param1", "param2"]},
            UserAPIKeyAuth(
                api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"
            ),
            {},
            True,
        ),
        (
            {"service_account_settings": {"enforced_params": ["user"]}},
            UserAPIKeyAuth(
                api_key="test_api_key", user_id="test_user_id", org_id="test_org_id"
            ),
            {},
            False,
        ),
        (
            {"service_account_settings": {"enforced_params": ["user"]}},
            UserAPIKeyAuth(
                api_key="test_api_key",
                user_id="test_user_id",
                org_id="test_org_id",
                metadata={"service_account_id": "test_service_account_id"},
            ),
            {},
            True,
        ),
        (
            {},
            UserAPIKeyAuth(
                api_key="test_api_key",
                metadata={"enforced_params": ["user"]},
            ),
            {},
            True,
        ),
        (
            {},
            UserAPIKeyAuth(
                api_key="test_api_key",
                metadata={"enforced_params": ["user"]},
            ),
            {"user": "test_user"},
            False,
        ),
        (
            {"enforced_params": ["user"]},
            UserAPIKeyAuth(
                api_key="test_api_key",
            ),
            {"user": "test_user"},
            False,
        ),
        (
            {"service_account_settings": {"enforced_params": ["user"]}},
            UserAPIKeyAuth(
                api_key="test_api_key",
                metadata={"service_account_id": "test_service_account_id"},
            ),
            {"user": "test_user"},
            False,
        ),
        (
            {"enforced_params": ["metadata.generation_name"]},
            UserAPIKeyAuth(
                api_key="test_api_key",
            ),
            {"metadata": {}},
            True,
        ),
        (
            {"enforced_params": ["metadata.generation_name"]},
            UserAPIKeyAuth(
                api_key="test_api_key",
            ),
            {"metadata": {"generation_name": "test_generation_name"}},
            False,
        ),
    ],
)
def test_enforced_params_check(
    general_settings, user_api_key_dict, request_body, expected_error
):
    from litellm.proxy.litellm_pre_call_utils import _enforced_params_check

    if expected_error:
        with pytest.raises(ValueError, match='in request body\\. This is a required param'):
            _enforced_params_check(
                request_body=request_body,
                general_settings=general_settings,
                user_api_key_dict=user_api_key_dict,
                premium_user=True,
            )
    else:
        _enforced_params_check(
            request_body=request_body,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            premium_user=True,
        )


def test_get_key_models():
    from collections import defaultdict

    from litellm.proxy.auth.model_checks import get_key_models

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        models=["default"],
    )
    proxy_model_list = ["gpt-4o", "gpt-3.5-turbo"]
    model_access_groups = defaultdict(list)
    model_access_groups["default"].extend(["gpt-4o", "gpt-3.5-turbo"])
    model_access_groups["default"].extend(["gpt-4o-mini"])
    model_access_groups["team2"].extend(["gpt-3.5-turbo"])

    result = get_key_models(
        user_api_key_dict=user_api_key_dict,
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
    )
    assert result == ["gpt-4o", "gpt-3.5-turbo", "gpt-4o-mini"]


def test_get_team_models():
    from collections import defaultdict

    from litellm.proxy.auth.model_checks import get_team_models

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        org_id="test_org_id",
        models=[],
        team_models=["default"],
    )
    proxy_model_list = ["gpt-4o", "gpt-3.5-turbo"]
    model_access_groups = defaultdict(list)
    model_access_groups["default"].extend(["gpt-4o", "gpt-3.5-turbo"])
    model_access_groups["default"].extend(["gpt-4o-mini"])
    model_access_groups["team2"].extend(["gpt-3.5-turbo"])

    team_models = user_api_key_dict.team_models
    result = get_team_models(
        team_models=team_models,
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
    )
    assert result == ["gpt-4o", "gpt-3.5-turbo", "gpt-4o-mini"]


def test_settings_store_preserves_yaml_team_configuration_when_db_value_is_null():
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()

    args = {
        "current_config": {
            "litellm_settings": {
                "default_team_settings": [
                    {
                        "team_id": "c91e32bb-0f2a-4aa1-86c4-307ca2e03ea3",
                        "success_callback": ["langfuse"],
                        "failure_callback": ["langfuse"],
                        "langfuse_public_key": "my-fake-key",
                        "langfuse_secret": "my-fake-secret",
                    }
                ]
            },
        },
        "param_name": "litellm_settings",
        "db_param_value": {
            "drop_params": True,
            "num_retries": 5,
            "request_timeout": 600,
            "success_callback": ["langfuse"],
            "default_team_settings": None,
            "context_window_fallbacks": [{"gpt-3.5-turbo": ["gpt-3.5-turbo-large"]}],
        },
    }
    proxy_config.litellm_settings.load_yaml(args["current_config"]["litellm_settings"])
    proxy_config.litellm_settings.apply_db_row("litellm_settings", args["db_param_value"])
    all_team_config = proxy_config.litellm_settings["default_team_settings"]

    team_config = proxy_config._get_team_config(
        team_id="c91e32bb-0f2a-4aa1-86c4-307ca2e03ea3", all_teams_config=all_team_config
    )
    print("team_config", team_config)
    assert team_config["langfuse_public_key"] == "my-fake-key"
    assert team_config["langfuse_secret"] == "my-fake-secret"


def test_settings_store_applies_default_internal_user_params_from_db(monkeypatch):
    from litellm.proxy.proxy_server import ProxyConfig

    proxy_config = ProxyConfig()

    monkeypatch.setattr(litellm, "default_internal_user_params", None)

    args = {
        "current_config": {},
        "param_name": "litellm_settings",
        "db_param_value": {
            "default_internal_user_params": {
                "user_role": "proxy_admin",
                "max_budget": 1000,
                "budget_duration": "1mo",
            },
        },
    }
    db_values = proxy_config._prepared_db_settings_values("litellm_settings", args["db_param_value"])
    proxy_config._apply_litellm_settings_db_values(db_values)

    assert litellm.default_internal_user_params == {
        "user_role": "proxy_admin",
        "max_budget": 1000,
        "budget_duration": "1mo",
    }

    monkeypatch.setattr(
        litellm, "default_internal_user_params", None
    )  # reset to default


@pytest.mark.parametrize(
    "proxy_model_list,model_list,provider",
    [
        (
            ["openai/*"],
            [{"model_name": "openai/*", "litellm_params": {"model": "openai/*"}}],
            "openai",
        ),
        (
            ["bedrock/*"],
            [{"model_name": "bedrock/*", "litellm_params": {"model": "bedrock/*"}}],
            "bedrock",
        ),
        (
            ["anthropic/*"],
            [{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}}],
            "anthropic",
        ),
        (
            ["cohere/*"],
            [{"model_name": "cohere/*", "litellm_params": {"model": "cohere/*"}}],
            "cohere",
        ),
    ],
)
def test_get_complete_model_list(proxy_model_list, model_list, provider):
    """
    Test that get_complete_model_list correctly expands model groups like 'openai/*' into individual models with provider prefixes
    """
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    llm_router = Router(model_list=model_list)

    complete_list = get_complete_model_list(
        proxy_model_list=proxy_model_list,
        key_models=[],
        team_models=[],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=llm_router,
    )

    # Check that we got a non-empty list back
    assert len(complete_list) > 0

    print("complete_list", json.dumps(complete_list, indent=4))

    for _model in complete_list:
        assert provider in _model


def test_team_callback_metadata_all_none_values():
    from litellm.proxy._types import TeamCallbackMetadata

    resp = TeamCallbackMetadata(
        success_callback=None,
        failure_callback=None,
        callback_vars=None,
    )

    assert resp.success_callback == []
    assert resp.failure_callback == []
    assert resp.callback_vars == {}


@pytest.mark.parametrize(
    "none_key",
    [
        "success_callback",
        "failure_callback",
        "callback_vars",
    ],
)
def test_team_callback_metadata_none_values(none_key):
    from litellm.proxy._types import TeamCallbackMetadata

    if none_key == "success_callback":
        args = {
            "success_callback": None,
            "failure_callback": ["test"],
            "callback_vars": None,
        }
    elif none_key == "failure_callback":
        args = {
            "success_callback": ["test"],
            "failure_callback": None,
            "callback_vars": None,
        }
    elif none_key == "callback_vars":
        args = {
            "success_callback": ["test"],
            "failure_callback": ["test"],
            "callback_vars": None,
        }

    resp = TeamCallbackMetadata(**args)

    assert none_key not in resp


def test_proxy_config_state_post_init_callback_call(monkeypatch):
    """
    Ensures team_id is still in config, after callback is called

    Addresses issue: https://github.com/BerriAI/litellm/issues/6787

    Where team_id was being popped from config, after callback was called

    Note: Environment variables are mocked to avoid validation errors
    in parallel execution where env vars may not be set.
    """
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.proxy_server import ProxyConfig

    # Mock environment variables to avoid Pydantic validation errors
    # when env vars are resolved to None in parallel execution
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "test_public_key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "test_secret_key")

    pc = ProxyConfig()

    pc.update_config_state(
        config={
            "litellm_settings": {
                "default_team_settings": [
                    {
                        "team_id": "test",
                        "success_callback": ["langfuse"],
                        "langfuse_public_key": "os.environ/LANGFUSE_PUBLIC_KEY",
                        "langfuse_secret": "os.environ/LANGFUSE_SECRET_KEY",
                    }
                ]
            }
        }
    )

    callback_metadata = LiteLLMProxyRequestSetup.add_team_based_callbacks_from_config(
        team_id="test",
        proxy_config=pc,
    )

    assert callback_metadata is not None
    assert callback_metadata.callback_vars is not None
    assert callback_metadata.callback_vars["langfuse_public_key"] == "test_public_key"
    assert callback_metadata.callback_vars["langfuse_secret"] == "test_secret_key"

    config = pc.get_config_state()
    assert config["litellm_settings"]["default_team_settings"][0]["team_id"] == "test"


@pytest.mark.asyncio
async def test_default_team_settings_newrelic_resolves_traces_and_metrics():
    """Static `default_team_settings` is the config-file twin of POST /team/callback.

    A team pinned to New Relic through `default_team_settings` must reach the
    same two loggers the dynamic path does: the per-team metrics logger (cost
    and usage) and the trace logger (LLM/agent spans). This proves the static
    path resolves both, not just one, so the config-file customer gets the
    same per-team routing as the API customer.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.proxy_server import ProxyConfig

    pc = ProxyConfig()
    pc.config = {
        "litellm_settings": {
            "default_team_settings": [
                {
                    "team_id": "team-a",
                    "success_callback": ["newrelic"],
                    "newrelic_api_key": "team-a-ingest-key",
                    "newrelic_region": "eu",
                }
            ]
        }
    }

    callback_metadata = LiteLLMProxyRequestSetup.add_team_based_callbacks_from_config(
        team_id="team-a",
        proxy_config=pc,
    )

    assert callback_metadata is not None
    assert callback_metadata.success_callback == ["newrelic"]
    assert callback_metadata.callback_vars == {
        "newrelic_api_key": "team-a-ingest-key",
        "newrelic_region": "eu",
    }

    logging_obj = Logging(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="completion",
        start_time=None,
        litellm_call_id="static-nr-1",
        function_id="static-nr-1",
    )
    logging_obj._trusted_callback_vars = tuple(callback_metadata.callback_vars.items())

    resolved = logging_obj._resolve_dynamic_callback_string("newrelic")
    resolved_names = {type(logger).__name__ for logger in resolved}
    assert resolved_names == {"NewRelicMetricsLogger", "NewRelicLogger"}


def test_proxy_config_state_get_config_state_error():
    """
    Ensures that get_config_state does not raise an error when the config is not a valid dictionary
    """
    import threading

    from litellm.proxy.proxy_server import ProxyConfig

    test_config = {
        "callback_list": [
            {
                "lock": threading.RLock(),  # This will cause the deep copy to fail
                "name": "test_callback",
            }
        ],
        "model_list": ["gpt-4", "claude-3"],
    }

    pc = ProxyConfig()
    pc.config = test_config
    config = pc.get_config_state()
    assert config == {}


@pytest.mark.parametrize(
    "associated_budget_table, expected_user_api_key_auth_key, expected_user_api_key_auth_value",
    [
        (
            {
                "litellm_budget_table_max_budget": None,
                "litellm_budget_table_tpm_limit": None,
                "litellm_budget_table_rpm_limit": 1,
                "litellm_budget_table_model_max_budget": None,
            },
            "rpm_limit",
            1,
        ),
        (
            {},
            None,
            None,
        ),
        (
            {
                "litellm_budget_table_max_budget": None,
                "litellm_budget_table_tpm_limit": None,
                "litellm_budget_table_rpm_limit": None,
                "litellm_budget_table_model_max_budget": {"gpt-4o": 100},
            },
            "model_max_budget",
            {"gpt-4o": 100},
        ),
    ],
)
def test_litellm_verification_token_view_response_with_budget_table(
    associated_budget_table,
    expected_user_api_key_auth_key,
    expected_user_api_key_auth_value,
):
    from litellm.proxy._types import LiteLLM_VerificationTokenView

    args: Dict[str, Any] = {
        "token": "sk-test-mock-token-303",
        "key_name": "sk-...if_g",
        "key_alias": None,
        "soft_budget_cooldown": False,
        "spend": 0.011441999999999997,
        "expires": None,
        "models": [],
        "aliases": {},
        "config": {},
        "user_id": None,
        "team_id": "test",
        "permissions": {},
        "max_parallel_requests": None,
        "metadata": {},
        "blocked": None,
        "tpm_limit": None,
        "rpm_limit": None,
        "max_budget": None,
        "budget_duration": None,
        "budget_reset_at": None,
        "allowed_cache_controls": [],
        "model_spend": {},
        "model_max_budget": {},
        "budget_id": "my-test-tier",
        "created_at": "2024-12-26T02:28:52.615+00:00",
        "updated_at": "2024-12-26T03:01:51.159+00:00",
        "team_spend": 0.012134999999999998,
        "team_max_budget": None,
        "team_tpm_limit": None,
        "team_rpm_limit": None,
        "team_models": [],
        "team_metadata": {},
        "team_blocked": False,
        "team_alias": None,
        "team_members_with_roles": [{"role": "admin", "user_id": "default_user_id"}],
        "team_member_spend": None,
        "team_model_aliases": None,
        "team_member": None,
        **associated_budget_table,
    }
    resp = LiteLLM_VerificationTokenView(**args)
    if expected_user_api_key_auth_key is not None:
        assert (
            getattr(resp, expected_user_api_key_auth_key)
            == expected_user_api_key_auth_value
        )


def test_litellm_verification_token_view_budget_does_not_override_key_model_max_budget():
    """
    When key has non-empty model_max_budget, budget's model_max_budget is NOT applied.
    Regression test for per-model budget: only apply budget's model_max_budget when key's is empty.
    """
    from litellm.proxy._types import LiteLLM_VerificationTokenView

    key_model_max_budget = {"gpt-4": {"max_budget": 50.0, "budget_duration": "1d"}}
    args = {
        "token": "sk-test-mock-token-303",
        "key_name": "sk-...if_g",
        "key_alias": None,
        "soft_budget_cooldown": False,
        "spend": 0.0,
        "expires": None,
        "models": [],
        "aliases": {},
        "config": {},
        "user_id": None,
        "team_id": "test",
        "permissions": {},
        "max_parallel_requests": None,
        "metadata": {},
        "blocked": None,
        "tpm_limit": None,
        "rpm_limit": None,
        "max_budget": None,
        "budget_duration": None,
        "budget_reset_at": None,
        "allowed_cache_controls": [],
        "model_spend": {},
        "model_max_budget": key_model_max_budget,
        "budget_id": "my-test-tier",
        "created_at": "2024-12-26T02:28:52.615+00:00",
        "updated_at": "2024-12-26T03:01:51.159+00:00",
        "team_spend": None,
        "team_max_budget": None,
        "team_tpm_limit": None,
        "team_rpm_limit": None,
        "team_models": [],
        "team_metadata": {},
        "team_blocked": False,
        "team_alias": None,
        "team_members_with_roles": [],
        "team_member_spend": None,
        "team_model_aliases": None,
        "team_member": None,
        "litellm_budget_table_model_max_budget": {
            "gpt-4o": {"max_budget": 100.0, "budget_duration": "1d"}
        },
    }
    resp = LiteLLM_VerificationTokenView(**args)
    assert resp.model_max_budget == key_model_max_budget


def test_is_allowed_to_make_key_request():
    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        _is_allowed_to_make_key_request,
    )

    assert (
        _is_allowed_to_make_key_request(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="test_user_id", user_role=LitellmUserRoles.PROXY_ADMIN
            ),
            user_id="test_user_id",
            team_id="test_team_id",
        )
        is True
    )

    assert (
        _is_allowed_to_make_key_request(
            user_api_key_dict=UserAPIKeyAuth(
                user_id="test_user_id",
                user_role=LitellmUserRoles.INTERNAL_USER,
                team_id="litellm-dashboard",
            ),
            user_id="test_user_id",
            team_id="test_team_id",
        )
        is True
    )


@pytest.mark.parametrize("optimize", [0, 1, 2])
def test_is_allowed_to_make_key_request_rejects_another_users_id(optimize: int) -> None:
    import inspect

    from litellm.proxy._types import LitellmUserRoles
    from litellm.proxy.management_endpoints import key_management_endpoints

    namespace: Final = dict(vars(key_management_endpoints))
    exec(  # noqa: S102  # compiles the module's own function at this optimize level, as -O and -OO do
        compile(
            inspect.getsource(key_management_endpoints._is_allowed_to_make_key_request),
            "<optimized>",
            "exec",
            optimize=optimize,
        ),
        namespace,
    )

    with pytest.raises(AssertionError, match="User can only create keys for themselves"):
        namespace["_is_allowed_to_make_key_request"](
            user_api_key_dict=UserAPIKeyAuth(user_id="member", user_role=LitellmUserRoles.INTERNAL_USER),
            user_id="admin",
            team_id=None,
        )


def test_get_model_group_info():
    from litellm import Router
    from litellm.proxy.proxy_server import get_model_group_info

    router = Router(
        model_list=[
            {
                "model_name": "openai/tts-1",
                "litellm_params": {
                    "model": "openai/tts-1",
                    "api_key": "sk-9876",
                },
            },
            {
                "model_name": "openai/gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "sk-9876",
                },
            },
        ]
    )
    model_list = get_model_group_info(
        llm_router=router,
        all_models_str=["openai/tts-1", "openai/gpt-3.5-turbo"],
        model_group="openai/tts-1",
    )
    assert len(model_list) == 1


def _custom_metadata_router(*model_infos: dict[object, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4", "api_key": f"fake-{index}"},
                "model_info": model_info,
            }
            for index, model_info in enumerate(model_infos)
        ]
    )


_CustomFieldsCase: TypeAlias = tuple[
    tuple[dict[object, object], ...], tuple[str, ...] | None, dict[str, str | int | float | bool] | None
]
_CUSTOM_FIELDS_CASES: Final[tuple[_CustomFieldsCase, ...]] = (
    ((), None, None),
    (({},), None, None),
    (
        ({"custom_tags": ["deprecated", "ptu"], "custom_metadata": {"retirement_date": "2027-03-01"}},),
        ("deprecated", "ptu"),
        {"retirement_date": "2027-03-01"},
    ),
    (
        ({}, {"custom_tags": ["ptu"], "custom_metadata": {"provisioned_ptu": 100, "gsu": False}}),
        ("ptu",),
        {"provisioned_ptu": 100, "gsu": False},
    ),
    (
        (
            {"custom_tags": ["ptu", "eu"], "custom_metadata": {"provisioned_ptu": 100, "region": "eu"}},
            {"custom_tags": ["eu", "deprecated"], "custom_metadata": {"provisioned_ptu": 50, "max_tpm": 1.5}},
        ),
        ("ptu", "eu", "deprecated"),
        {"provisioned_ptu": 100, "region": "eu", "max_tpm": 1.5},
    ),
    (
        ({"custom_tags": ["ok", 7, None, {"x": 1}], "custom_metadata": {"owner": "ml", "nested": {"a": 1}}},),
        ("ok",),
        {"owner": "ml"},
    ),
    (({"custom_tags": "ptu", "custom_metadata": ["not", "a", "map"]},), None, None),
    (
        (
            {
                "custom_metadata": {
                    2027: "retirement",
                    "nan": float("nan"),
                    "inf": float("inf"),
                    "neg_inf": float("-inf"),
                    "max_tpm": 1.5,
                }
            },
        ),
        None,
        {"max_tpm": 1.5},
    ),
)


@pytest.mark.parametrize(("model_infos", "expected_tags", "expected_metadata"), _CUSTOM_FIELDS_CASES)
def test_get_model_group_info_merges_custom_tags_and_metadata_across_deployments(
    model_infos: tuple[dict[object, object], ...],
    expected_tags: tuple[str, ...] | None,
    expected_metadata: dict[str, str | int | float | bool] | None,
) -> None:
    from litellm.proxy.proxy_server import get_model_group_info

    router: Final = _custom_metadata_router({"description": "first"}, *model_infos)

    (group,) = get_model_group_info(llm_router=router, all_models_str=["gpt-4"], model_group="gpt-4")

    assert (group.custom_tags, group.custom_metadata) == (expected_tags, expected_metadata)


@pytest.mark.parametrize(
    "alias_target",
    [pytest.param("gpt-4", id="string"), pytest.param({"model": "gpt-4", "hidden": False}, id="item")],
)
def test_get_model_group_info_serves_the_target_groups_custom_fields_on_an_alias_row(
    alias_target: str | dict[str, object],
) -> None:
    from litellm.proxy.proxy_server import get_model_group_info

    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "gpt-4", "api_key": "fake"},
                "model_info": {"custom_tags": ["deprecated"], "custom_metadata": {"retirement_date": "2027-03-01"}},
            }
        ],
        model_group_alias={"gpt-alias": alias_target},
    )

    groups: Final = get_model_group_info(llm_router=router, all_models_str=["gpt-4", "gpt-alias"], model_group=None)

    assert {group.model_group: (group.custom_tags, group.custom_metadata) for group in groups} == {
        model_group: (("deprecated",), {"retirement_date": "2027-03-01"}) for model_group in ("gpt-4", "gpt-alias")
    }


@pytest.fixture
def mock_team_data():
    return [
        {"team_id": "team1", "team_name": "Test Team 1"},
        {"team_id": "team2", "team_name": "Test Team 2"},
    ]


@pytest.fixture
def mock_key_data():
    return [
        {"token": "test_token_1", "key_name": "key1", "team_id": None, "spend": 0},
        {"token": "test_token_2", "key_name": "key2", "team_id": "team1", "spend": 100},
        {
            "token": "test_token_3",
            "key_name": "key3",
            "team_id": "litellm-dashboard",
            "spend": 50,
        },
    ]


class MockDb:
    def __init__(self, mock_team_data, mock_key_data):
        self.mock_team_data = mock_team_data
        self.mock_key_data = mock_key_data

    async def query_raw(self, query: str, *args):
        # Simulate the SQL query response
        filtered_keys = [
            k
            for k in self.mock_key_data
            if k["team_id"] != "litellm-dashboard" or k["team_id"] is None
        ]

        return [{"teams": self.mock_team_data, "keys": filtered_keys}]


class MockPrismaClientDB:
    def __init__(
        self,
        mock_team_data,
        mock_key_data,
    ):
        self.db = MockDb(mock_team_data, mock_key_data)

    async def get_data(
        self,
        token: Optional[Union[str, list]] = None,
        user_id: Optional[str] = None,
        user_id_list: Optional[list] = None,
        team_id: Optional[str] = None,
        team_id_list: Optional[list] = None,
        key_val: Optional[dict] = None,
        table_name: Optional[str] = None,
        query_type: str = "find_unique",
        expires: Optional[datetime] = None,
        reset_at: Optional[datetime] = None,
        offset: Optional[int] = None,
        limit: Optional[int] = None,
    ):
        """Mock get_data method to return user info for admin"""
        from litellm.proxy._types import LiteLLM_UserTable

        # Return a proper LiteLLM_UserTable object when querying by user_id
        if user_id:
            return LiteLLM_UserTable(
                user_id=user_id,
                user_role="proxy_admin",
                spend=0.0,
                max_budget=None,
            )
        return None


@pytest.mark.asyncio
async def test_get_user_info_for_proxy_admin(mock_team_data, mock_key_data):
    # Patch the prisma_client import
    from litellm.proxy._types import UserAPIKeyAuth, UserInfoResponse

    # Create a mock user_api_key_dict for admin user
    mock_user_api_key_dict = UserAPIKeyAuth(
        user_id="admin_user_123",
        user_role="proxy_admin",
    )

    with patch(
        "litellm.proxy.proxy_server.prisma_client",
        MockPrismaClientDB(mock_team_data, mock_key_data),
    ):
        from litellm.proxy.management_endpoints.internal_user_endpoints import (
            _get_user_info_for_proxy_admin,
        )

        # Execute the function
        result = await _get_user_info_for_proxy_admin(
            user_api_key_dict=mock_user_api_key_dict
        )

        # Verify the result structure
        assert isinstance(result, UserInfoResponse)
        assert len(result.keys) == 2
        # Verify admin's user_id is populated
        assert result.user_id == "admin_user_123"
        # Verify admin's user_info is populated
        assert result.user_info is not None
        assert result.user_info["user_id"] == "admin_user_123"


def test_custom_openid_response():
    from litellm.proxy._types import LiteLLM_JWTAuth
    from litellm.proxy.auth.jwt import ClaimReading
    from litellm.proxy.management_endpoints.ui_sso import generic_response_convertor

    jwt_handler = ClaimReading(LiteLLM_JWTAuth(team_ids_jwt_field="department"))
    response = {
        "sub": "3f196e06-7484-451e-be5a-ea6c6bb86c5b",
        "email_verified": True,
        "name": "Krish Dholakia",
        "preferred_username": "krrishd",
        "given_name": "Krish",
        "department": ["/test-group"],
        "family_name": "Dholakia",
        "email": "krrishdholakia@gmail.com",
    }

    resp = generic_response_convertor(
        response=response,
        jwt_handler=jwt_handler,
    )
    assert resp.team_ids == ["/test-group"]


def test_update_key_request_validation():
    """
    Ensures that the UpdateKeyRequest model validates the temp_budget_increase and temp_budget_expiry fields together
    """
    from litellm.proxy._types import UpdateKeyRequest

    with pytest.raises(ValidationError):
        UpdateKeyRequest(
            key="test_key",
            temp_budget_increase=100,
        )

    with pytest.raises(ValidationError):
        UpdateKeyRequest(
            key="test_key",
            temp_budget_expiry="2024-01-20T00:00:00Z",
        )

    UpdateKeyRequest(
        key="test_key",
        temp_budget_increase=100,
        temp_budget_expiry="2024-01-20T00:00:00Z",
    )


def test_get_temp_budget_increase():
    from datetime import datetime, timedelta

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import _get_temp_budget_increase

    expiry = datetime.now() + timedelta(days=1)
    expiry_in_isoformat = expiry.isoformat()

    valid_token = UserAPIKeyAuth(
        max_budget=100,
        spend=0,
        metadata={
            "temp_budget_increase": 100,
            "temp_budget_expiry": expiry_in_isoformat,
        },
    )
    assert _get_temp_budget_increase(valid_token) == 100


def test_get_temp_budget_increase_tz_aware_expiry():
    from datetime import datetime, timedelta, timezone

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import _get_temp_budget_increase

    future_expiry = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    valid_token = UserAPIKeyAuth(
        max_budget=100,
        spend=0,
        metadata={
            "temp_budget_increase": 100,
            "temp_budget_expiry": future_expiry,
        },
    )
    assert _get_temp_budget_increase(valid_token) == 100

    past_expiry = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    expired_token = UserAPIKeyAuth(
        max_budget=100,
        spend=0,
        metadata={
            "temp_budget_increase": 100,
            "temp_budget_expiry": past_expiry,
        },
    )
    assert _get_temp_budget_increase(expired_token) is None


def test_update_key_budget_with_temp_budget_increase():
    from datetime import datetime, timedelta

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.user_api_key_auth import (
        update_key_budget_with_temp_budget_increase,
    )

    expiry = datetime.now() + timedelta(days=1)
    expiry_in_isoformat = expiry.isoformat()

    valid_token = UserAPIKeyAuth(
        max_budget=100,
        spend=0,
        metadata={
            "temp_budget_increase": 100,
            "temp_budget_expiry": expiry_in_isoformat,
        },
    )
    result = update_key_budget_with_temp_budget_increase(valid_token)
    assert result.max_budget == 200
    assert result is not valid_token
    assert valid_token.max_budget == 100


@patch(
    "litellm.proxy.proxy_server.get_openapi_schema",
    return_value={
        "paths": {
            "/new/route": {"get": {"summary": "New"}},
        }
    },
)
def test_custom_openapi(mock_get_openapi_schema: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.proxy_server import app, custom_openapi

    monkeypatch.setattr(app, "openapi_schema", None)
    openapi_schema: Final = custom_openapi()
    assert openapi_schema is not None


from litellm.proxy.utils import ProxyUpdateSpend


@pytest.mark.asyncio
async def test_end_user_transactions_reset():
    # Setup
    mock_client = MagicMock()
    end_user_list_transactions = {"1": 10.0}  # Bad log
    mock_client.db.tx = AsyncMock(side_effect=Exception("DB Error"))

    # Call function - should raise error
    with pytest.raises(TypeError):
        await ProxyUpdateSpend.update_end_user_spend(
            n_retry_times=0,
            prisma_client=mock_client,
            proxy_logging_obj=MagicMock(),
            end_user_list_transactions=end_user_list_transactions,
        )


@pytest.mark.asyncio
async def test_spend_logs_cleanup_after_error():
    # Setup test data
    import asyncio

    mock_client = MagicMock()
    mock_client.spend_log_transactions = [
        {"id": 1, "amount": 10.0},
        {"id": 2, "amount": 20.0},
        {"id": 3, "amount": 30.0},
    ]
    # Add lock for spend_log_transactions (matches real PrismaClient)
    mock_client._spend_log_transactions_lock = asyncio.Lock()
    # Make the DB operation fail
    mock_client.db.litellm_spendlogs.create_many = AsyncMock(
        side_effect=Exception("DB Error")
    )

    original_logs = mock_client.spend_log_transactions.copy()

    # Call function - should raise error
    with pytest.raises(TypeError):
        await ProxyUpdateSpend.update_spend_logs(
            n_retry_times=0,
            prisma_client=mock_client,
            db_writer_client=None,  # Test DB write path
            proxy_logging_obj=MagicMock(),
        )

    # Verify the first batch was removed from spend_log_transactions
    assert (
        mock_client.spend_log_transactions == original_logs[100:]
    ), "Should remove processed logs even after error"


def test_provider_specific_header():
    """Test that provider_specific_header is set correctly for Anthropic headers."""
    from litellm.proxy.litellm_pre_call_utils import (
        add_provider_specific_headers_to_request,
    )

    data = {
        "model": "gemini-1.5-flash",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Tell me a joke"}],
            }
        ],
        "stream": True,
        "proxy_server_request": {
            "url": "http://0.0.0.0:4000/v1/chat/completions",
            "method": "POST",
            "headers": {
                "content-type": "application/json",
                "anthropic-beta": "prompt-caching-2024-07-31",
                "user-agent": "PostmanRuntime/7.32.3",
                "accept": "*/*",
                "postman-token": "81cccd87-c91d-4b2f-b252-c0fe0ca82529",
                "host": "0.0.0.0:4000",
                "accept-encoding": "gzip, deflate, br",
                "connection": "keep-alive",
                "content-length": "240",
            },
            "body": {
                "model": "gemini-1.5-flash",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Tell me a joke"}],
                    }
                ],
                "stream": True,
            },
        },
    }

    headers = {
        "content-type": "application/json",
        "anthropic-beta": "prompt-caching-2024-07-31",
        "user-agent": "PostmanRuntime/7.32.3",
        "accept": "*/*",
        "postman-token": "81cccd87-c91d-4b2f-b252-c0fe0ca82529",
        "host": "0.0.0.0:4000",
        "accept-encoding": "gzip, deflate, br",
        "connection": "keep-alive",
        "content-length": "240",
    }

    add_provider_specific_headers_to_request(
        data=data,
        headers=headers,
    )
    from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils

    for provider in ("anthropic", "bedrock", "bedrock_mantle", "vertex_ai"):
        assert ProviderSpecificHeaderUtils.get_provider_specific_headers(
            provider_specific_header=data["provider_specific_header"], custom_llm_provider=provider
        ) == {"anthropic-beta": "prompt-caching-2024-07-31"}
    assert (
        ProviderSpecificHeaderUtils.get_provider_specific_headers(
            provider_specific_header=data["provider_specific_header"], custom_llm_provider="databricks"
        )
        == {}
    )
    assert ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=data["provider_specific_header"],
        custom_llm_provider="databricks",
        native_anthropic_messages=True,
    ) == {"anthropic-beta": "prompt-caching-2024-07-31"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("local_beta_headers_config")
async def test_client_anthropic_betas_reach_databricks_claude_filtered_to_the_ones_the_workspace_accepts():
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request

    data: Final[dict] = {"model": "databricks-claude-sonnet-4-6"}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(
        data=data,
        headers={
            "content-type": "application/json",
            "anthropic-beta": "context-1m-2025-08-07,prompt-caching-scope-2026-01-05",
            "anthropic-version": "2023-06-01",
        },
    )
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake workspace records what the proxy sent

    def workspace_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(
            status_code=200,
            json={
                "id": "msg_bdrk_01",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
            request=request,
        )

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(workspace_answers))
    try:
        await litellm.anthropic.messages.acreate(
            max_tokens=16,
            messages=[{"role": "user", "content": "hi"}],
            model="databricks/databricks-claude-sonnet-4-6",
            api_key="dapimykey",
            api_base="https://my.workspace.cloud.databricks.com/serving-endpoints",
            client=upstream,
            provider_specific_header=data["provider_specific_header"],
        )
    finally:
        await upstream.close()

    assert received[0].headers["anthropic-beta"] == "context-1m-2025-08-07"


_CLIENT_ANTHROPIC_HEADERS: Final = {
    "content-type": "application/json",
    "anthropic-beta": "context-1m-2025-08-07",
    "anthropic-version": "2023-06-01",
}
_DATABRICKS_CHAT_COMPLETION: Final = {
    "id": "chatcmpl-01",
    "object": "chat.completion",
    "created": 1760000000,
    "model": "databricks-gpt-oss-120b",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
}


async def _databricks_chat_completion(provider_specific_header: object, upstream: object) -> None:
    await litellm.acompletion(
        model="databricks/databricks-gpt-oss-120b",
        messages=[{"role": "user", "content": "hi"}],
        api_key="dapimykey",
        api_base="https://my.workspace.cloud.databricks.com/serving-endpoints",
        client=upstream,
        provider_specific_header=provider_specific_header,
    )


async def _databricks_messages_bridge(provider_specific_header: object, upstream: object) -> None:
    await litellm.anthropic.messages.acreate(
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        model="databricks/databricks-gpt-oss-120b",
        api_key="dapimykey",
        api_base="https://my.workspace.cloud.databricks.com/serving-endpoints",
        client=upstream,
        provider_specific_header=provider_specific_header,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_databricks",
    [_databricks_chat_completion, _databricks_messages_bridge],
    ids=["chat_completions", "messages_bridge"],
)
async def test_client_anthropic_headers_never_reach_databricks_chat_completions(call_databricks):
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.litellm_pre_call_utils import add_provider_specific_headers_to_request

    data: Final[dict] = {"model": "databricks-gpt-oss-120b"}  # mutable-ok: the function under test writes into it
    add_provider_specific_headers_to_request(data=data, headers=_CLIENT_ANTHROPIC_HEADERS)
    received: Final[list[httpx.Request]] = []  # mutable-ok: the fake workspace records what the proxy sent

    def workspace_answers(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status_code=200, json=_DATABRICKS_CHAT_COMPLETION, request=request)

    upstream: Final = AsyncHTTPHandler(transport=httpx.MockTransport(workspace_answers))
    try:
        await call_databricks(data["provider_specific_header"], upstream)
    finally:
        await upstream.close()

    assert [request.url.path for request in received] == ["/serving-endpoints/chat/completions"]
    assert "anthropic-beta" not in received[0].headers
    assert "anthropic-version" not in received[0].headers


def test_provider_specific_header_multi_provider():
    """Test that provider_specific_header supports multiple providers for Anthropic headers."""
    from litellm.proxy.litellm_pre_call_utils import (
        add_provider_specific_headers_to_request,
    )

    data = {
        "model": "gemini-1.5-flash",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Tell me a joke"}],
            }
        ],
        "stream": True,
        "proxy_server_request": {
            "url": "http://0.0.0.0:4000/v1/chat/completions",
            "method": "POST",
            "headers": {
                "content-type": "application/json",
                "anthropic-beta": "context-1m-2025-08-07",
                "anthropic-version": "2023-06-01",
                "user-agent": "PostmanRuntime/7.32.3",
                "accept": "*/*",
                "postman-token": "81cccd87-c91d-4b2f-b252-c0fe0ca82529",
                "host": "0.0.0.0:4000",
                "accept-encoding": "gzip, deflate, br",
                "connection": "keep-alive",
                "content-length": "240",
            },
            "body": {
                "model": "gemini-1.5-flash",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Tell me a joke"}],
                    }
                ],
                "stream": True,
            },
        },
    }

    headers = {
        "content-type": "application/json",
        "anthropic-beta": "context-1m-2025-08-07",
        "anthropic-version": "2023-06-01",
        "user-agent": "PostmanRuntime/7.32.3",
        "accept": "*/*",
        "postman-token": "81cccd87-c91d-4b2f-b252-c0fe0ca82529",
        "host": "0.0.0.0:4000",
        "accept-encoding": "gzip, deflate, br",
        "connection": "keep-alive",
        "content-length": "240",
    }

    add_provider_specific_headers_to_request(
        data=data,
        headers=headers,
    )

    # Verify that provider_specific_header contains comma-separated providers
    assert "provider_specific_header" in data
    assert (
        data["provider_specific_header"][0]["custom_llm_provider"]
        == "anthropic,anthropic_google_cloud,bedrock,bedrock_mantle,vertex_ai"
    )
    assert data["provider_specific_header"][0]["extra_headers"] == {
        "anthropic-beta": "context-1m-2025-08-07",
        "anthropic-version": "2023-06-01",
    }


# @pytest.mark.parametrize(
#     "custom_llm_provider, expected_result",
#     [
#         ("anthropic", {"anthropic-beta": "test"}),
#         ("bedrock", {"anthropic-beta": "test"}),
#         ("vertex_ai", {"anthropic-beta": "test"}),
#     ],
# )
# def test_provider_specific_header_in_request(custom_llm_provider, expected_result):
#     from litellm.types.utils import ProviderSpecificHeader
#     from litellm.llms.custom_httpx.http_handler import HTTPHandler
#     from unittest.mock import patch

#     litellm.set_verbose = True
#     client = HTTPHandler()
#     with patch.object(client, "post", return_value=MagicMock()) as mock_post:
#         try:
#             litellm.completion(
#                 model="anthropic/claude-3-5-sonnet-v2@20241022",
#                 messages=[{"role": "user", "content": "Hello world"}],
#                 provider_specific_header=ProviderSpecificHeader(
#                     custom_llm_provider="anthropic",
#                     extra_headers={"anthropic-beta": "test"},
#                 ),
#                 client=client,
#             )
#         except Exception as e:
#             print(f"Error: {e}")

#         mock_post.assert_called_once()
#         print(mock_post.call_args.kwargs["headers"])
#         assert "anthropic-beta" in mock_post.call_args.kwargs["headers"]


from litellm.proxy._types import LiteLLM_UserTable


@pytest.mark.parametrize(
    "wildcard_model, litellm_params, expected_models",
    [
        (
            "anthropic/*",
            {"model": "anthropic/*"},
            ["anthropic/claude-haiku-4-5-20251001", "anthropic/claude-opus-4-6"],
        ),
        (
            "vertex_ai/gemini-*",
            {"model": "vertex_ai/gemini-*"},
            ["vertex_ai/gemini-2.5-flash", "vertex_ai/gemini-2.5-pro"],
        ),
        (
            "foo/*",
            {"model": "openai/*"},
            ["foo/gpt-4o", "foo/gpt-4o-mini"],
        ),
    ],
)
def test_get_known_models_from_wildcard(
    wildcard_model, litellm_params, expected_models
):
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    wildcard_models = get_known_models_from_wildcard(
        wildcard_model=wildcard_model, litellm_params=LiteLLM_Params(**litellm_params)
    )
    # Check if all expected models are in the returned list
    print(f"wildcard_models: {wildcard_models}\n")
    for model in expected_models:
        if model not in wildcard_models:
            print(f"Missing expected model: {model}")

    assert all(model in wildcard_models for model in expected_models)


def test_get_known_models_from_wildcard_without_litellm_params():
    """
    Test wildcard expansion without litellm_params (BYOK case - team has openai/*
    but no deployment in router config).
    """
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    wildcard_models = get_known_models_from_wildcard(
        wildcard_model="openai/*", litellm_params=None
    )
    # Should return expanded OpenAI models (gpt-4o, gpt-4o-mini, etc.)
    assert len(wildcard_models) > 0
    assert all(m.startswith("openai/") for m in wildcard_models)
    # Check for common OpenAI models
    model_ids = [m.split("/", 1)[1] for m in wildcard_models]
    assert "gpt-4o" in model_ids or "gpt-3.5-turbo" in model_ids


@pytest.mark.parametrize(
    "data, user_api_key_dict, expected_model",
    [
        # Test case 1: Model exists in team aliases
        (
            {"model": "gpt-4o"},
            UserAPIKeyAuth(
                api_key="test_key", team_model_aliases={"gpt-4o": "gpt-4o-team-1"}
            ),
            "gpt-4o-team-1",
        ),
        # Test case 2: Model doesn't exist in team aliases
        (
            {"model": "gpt-4o"},
            UserAPIKeyAuth(
                api_key="test_key", team_model_aliases={"claude-3": "claude-3-team-1"}
            ),
            "gpt-4o",
        ),
        # Test case 3: No team aliases defined
        (
            {"model": "gpt-4o"},
            UserAPIKeyAuth(api_key="test_key", team_model_aliases=None),
            "gpt-4o",
        ),
        # Test case 4: No model in request data
        (
            {"messages": []},
            UserAPIKeyAuth(
                api_key="test_key", team_model_aliases={"gpt-4o": "gpt-4o-team-1"}
            ),
            None,
        ),
    ],
)
def test_update_model_if_team_alias_exists(data, user_api_key_dict, expected_model):
    from litellm.proxy.litellm_pre_call_utils import _update_model_if_team_alias_exists

    # Make a copy of the input data to avoid modifying the test parameters
    test_data = data.copy()

    # Call the function
    _update_model_if_team_alias_exists(
        data=test_data, user_api_key_dict=user_api_key_dict
    )

    # Check if model was updated correctly
    assert test_data.get("model") == expected_model


def test_team_alias_stale_bypass_disabled_by_default(monkeypatch):
    monkeypatch.delenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", raising=False)
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils
    from litellm.proxy.litellm_pre_call_utils import _update_model_if_team_alias_exists

    # Reset module-level cache to ensure test isolation
    pre_call_utils._ENABLE_TEAM_STALE_ALIAS_BYPASS = None

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.model_name_to_deployment_indices = {"model_name_team-1_legacy-uuid": [0]}
    mock_router.team_model_to_deployment_indices = {("team-1", "gpt-4o"): [1]}

    test_data = {"model": "gpt-4o"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_key",
        team_id="team-1",
        team_model_aliases={"gpt-4o": "model_name_team-1_legacy-uuid"},
    )

    with patch("litellm.proxy.proxy_server.llm_router", mock_router):
        _update_model_if_team_alias_exists(
            data=test_data, user_api_key_dict=user_api_key_dict
        )

    assert test_data.get("model") == "model_name_team-1_legacy-uuid"


def test_team_alias_stale_bypass_enabled_by_flag(monkeypatch):
    import litellm.proxy.litellm_pre_call_utils as pre_call_utils
    from litellm.proxy.litellm_pre_call_utils import _update_model_if_team_alias_exists

    # Reset module-level cache to ensure test isolation
    pre_call_utils._ENABLE_TEAM_STALE_ALIAS_BYPASS = None

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.model_name_to_deployment_indices = {"model_name_team-1_legacy-uuid": [0]}
    mock_router.team_model_to_deployment_indices = {("team-1", "gpt-4o"): [1]}

    test_data = {"model": "gpt-4o"}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_key",
        team_id="team-1",
        team_model_aliases={"gpt-4o": "model_name_team-1_legacy-uuid"},
    )
    monkeypatch.setenv("LITELLM_ENABLE_TEAM_STALE_ALIAS_BYPASS", "true")

    with patch("litellm.proxy.proxy_server.llm_router", mock_router):
        _update_model_if_team_alias_exists(
            data=test_data, user_api_key_dict=user_api_key_dict
        )

    assert test_data.get("model") == "gpt-4o"


@pytest.fixture
def mock_prisma_client():
    client = MagicMock()
    client.db = MagicMock()
    client.db.litellm_teamtable = AsyncMock()
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "test_id, user_info, user_role, mock_teams, expected_teams, should_query_db",
    [
        ("no_user_info", None, "proxy_admin", None, [], False),
        (
            "no_teams_found",
            LiteLLM_UserTable(
                teams=["team1", "team2"],
                user_id="user1",
                max_budget=100,
                spend=0,
                user_email="user1@example.com",
                user_role="proxy_admin",
            ),
            "proxy_admin",
            None,
            [],
            True,
        ),
        (
            "admin_user_with_teams",
            LiteLLM_UserTable(
                teams=["team1", "team2"],
                user_id="user1",
                max_budget=100,
                spend=0,
                user_email="user1@example.com",
                user_role="proxy_admin",
            ),
            "proxy_admin",
            [
                MagicMock(
                    model_dump=lambda: {
                        "team_id": "team1",
                        "members_with_roles": [{"role": "admin", "user_id": "user1"}],
                    }
                ),
                MagicMock(
                    model_dump=lambda: {
                        "team_id": "team2",
                        "members_with_roles": [
                            {"role": "admin", "user_id": "user1"},
                            {"role": "user", "user_id": "user2"},
                        ],
                    }
                ),
            ],
            ["team1", "team2"],
            True,
        ),
        (
            "non_admin_user",
            LiteLLM_UserTable(
                teams=["team1", "team2"],
                user_id="user1",
                max_budget=100,
                spend=0,
                user_email="user1@example.com",
                user_role="internal_user",
            ),
            "internal_user",
            [
                MagicMock(
                    model_dump=lambda: {"team_id": "team1", "members": ["user1"]}
                ),
                MagicMock(
                    model_dump=lambda: {
                        "team_id": "team2",
                        "members": ["user1", "user2"],
                    }
                ),
            ],
            [],
            True,
        ),
    ],
)
async def test_get_admin_team_ids(
    test_id: str,
    user_info: Optional[LiteLLM_UserTable],
    user_role: str,
    mock_teams: Optional[List[MagicMock]],
    expected_teams: List[str],
    should_query_db: bool,
    mock_prisma_client,
):
    from litellm.proxy.management_endpoints.key_management_endpoints import (
        get_admin_team_ids,
    )

    # Setup
    mock_prisma_client.db.litellm_teamtable.find_many.return_value = mock_teams
    user_api_key_dict = UserAPIKeyAuth(
        user_role=user_role, user_id=user_info.user_id if user_info else None
    )

    # Execute
    result = await get_admin_team_ids(
        complete_user_info=user_info,
        user_api_key_dict=user_api_key_dict,
        prisma_client=mock_prisma_client,
    )

    # Assert
    assert result == expected_teams, f"Expected {expected_teams}, but got {result}"

    if should_query_db:
        mock_prisma_client.db.litellm_teamtable.find_many.assert_called_once_with(
            where={"team_id": {"in": user_info.teams}}
        )
    else:
        mock_prisma_client.db.litellm_teamtable.find_many.assert_not_called()


@pytest.mark.asyncio
async def test_post_call_failure_hook_auth_error_key_info_route():
    """
    Test that post_call_failure_hook does NOT call _handle_logging_proxy_only_error
    when we get an auth error from /key/info route (since it's not an LLM API route).
    """
    from unittest.mock import AsyncMock, patch

    from fastapi import HTTPException

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy._types import ProxyErrorTypes
    from litellm.proxy.utils import ProxyLogging

    # Setup
    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)

    # Mock the _handle_logging_proxy_only_error method
    with patch.object(
        proxy_logging, "_handle_logging_proxy_only_error", new_callable=AsyncMock
    ) as mock_handle_logging:
        # Create an auth error (HTTPException)
        auth_error = HTTPException(
            status_code=401, detail="Authentication Error: invalid user key"
        )

        # Create request data for /key/info route
        request_data = {
            "route": "/key/info",
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "test"}],
            "litellm_call_id": "test_call_id_123",
        }

        # Create user API key dict
        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key", user_id="test_user", token="test_token"
        )

        # Call post_call_failure_hook with auth error from /key/info route
        await proxy_logging.post_call_failure_hook(
            request_data=request_data,
            original_exception=auth_error,
            user_api_key_dict=user_api_key_dict,
            error_type=ProxyErrorTypes.auth_error,
            route="/key/info",
        )

        # Assert that _handle_logging_proxy_only_error was NOT called
        # because /key/info is not an LLM API route
        mock_handle_logging.assert_not_called()


@pytest.mark.asyncio
async def test_post_call_failure_hook_auth_error_llm_api_route():
    """
    Test that post_call_failure_hook DOES call _handle_logging_proxy_only_error
    when we get an auth error from /v1/chat/completions route (since it is an LLM API route).
    """
    from unittest.mock import AsyncMock, patch

    from fastapi import HTTPException

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy._types import ProxyErrorTypes
    from litellm.proxy.utils import ProxyLogging

    # Setup
    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)

    # Mock the _handle_logging_proxy_only_error method
    with patch.object(
        proxy_logging, "_handle_logging_proxy_only_error", new_callable=AsyncMock
    ) as mock_handle_logging:
        # Create an auth error (HTTPException)
        auth_error = HTTPException(
            status_code=401, detail="Authentication Error: invalid user key"
        )

        # Create request data for /v1/chat/completions route
        request_data = {
            "route": "/v1/chat/completions",
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "test"}],
            "litellm_call_id": "test_call_id_123",
        }

        # Create user API key dict
        user_api_key_dict = UserAPIKeyAuth(
            api_key="test_key",
            user_id="test_user",
            token="test_token",
            request_route="/v1/chat/completions",
        )

        # Call post_call_failure_hook with auth error from /v1/chat/completions route
        await proxy_logging.post_call_failure_hook(
            request_data=request_data,
            original_exception=auth_error,
            user_api_key_dict=user_api_key_dict,
            error_type=ProxyErrorTypes.auth_error,
            route="/v1/chat/completions",
        )

        # Assert that _handle_logging_proxy_only_error WAS called
        # because /v1/chat/completions is an LLM API route
        mock_handle_logging.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "end_user_id",
        "charged_cost",
        "earlier_attempt_costs",
        "end_user_cost_tracking_disabled",
        "spend_updates_disabled",
        "expected_alerts",
    ),
    (
        pytest.param(
            "end-user-1",
            0.4,
            (),
            False,
            False,
            [("hashed-key", "end-user-1", 0.4, "spend_tracked", "key-alias")],
            id="charged",
        ),
        pytest.param(
            "end-user-1",
            0.5,
            (0.25,),
            False,
            False,
            [("hashed-key", "end-user-1", 0.75, "spend_tracked", "key-alias")],
            id="charged_across_attempts",
        ),
        pytest.param(None, 0.4, (), False, False, [], id="no_end_user"),
        pytest.param("end-user-1", 0.0, (), False, False, [], id="charged_nothing"),
        pytest.param("end-user-1", 0.4, (), True, False, [], id="end_user_cost_tracking_disabled"),
        pytest.param("end-user-1", 0.4, (), False, True, [], id="spend_updates_disabled"),
    ),
)
async def test_a_charged_failure_sends_one_spend_tracked_alert_for_its_end_user(
    monkeypatch: pytest.MonkeyPatch,
    end_user_id: str | None,
    charged_cost: float,
    earlier_attempt_costs: tuple[float, ...],
    end_user_cost_tracking_disabled: bool,
    spend_updates_disabled: bool,
    expected_alerts: list[tuple[str, str, float, str, str]],
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import BilledFailedAttempt, ProxyLogging
    from litellm.responses.streaming_iterator import drain_logging_tasks

    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setitem(proxy_server.general_settings, "disable_spend_updates", spend_updates_disabled)
    monkeypatch.setattr(litellm, "disable_end_user_cost_tracking", end_user_cost_tracking_disabled)
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.slack_alerting_instance.update_values(alerting=["webhook"])
    sent_webhooks: Final = AsyncMock(return_value=True)
    monkeypatch.setattr(proxy_logging.slack_alerting_instance, "send_webhook_alert", sent_webhooks)
    logging_obj: Final = Logging(
        model="gpt-test",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="blocked-after-answer",
        function_id="blocked-after-answer",
    )
    logging_obj.model_call_details["standard_logging_object"] = {
        "id": "blocked-after-answer",
        "model": "openai/gpt-test",
        "model_id": "dep-chat",
        "custom_llm_provider": "openai",
        "status": "failure",
        "cost_finalized": True,
        "response_cost": charged_cost,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }

    await proxy_logging.post_call_failure_hook(
        request_data={
            "litellm_logging_obj": logging_obj,
            "model": "chat-group",
            "metadata": {},
            "billed_failed_attempts": tuple(
                BilledFailedAttempt(
                    attempted_retries=0,
                    deployment_id="dep-timed-out",
                    usage=litellm.Usage(prompt_tokens=10, completion_tokens=0, total_tokens=10),
                    response_cost=cost,
                )
                for cost in earlier_attempt_costs
            )
            or None,
        },
        original_exception=GuardrailRaisedException(guardrail_name="output-check", message="blocked the answer"),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", key_alias="key-alias", end_user_id=end_user_id),
    )
    await drain_logging_tasks()

    sent_events: Final = [call.kwargs["webhook_event"] for call in sent_webhooks.await_args_list]
    assert [
        (event.token, event.customer_id, event.spend, event.event, event.key_alias) for event in sent_events
    ] == expected_alerts


class _InlineThread:
    def __init__(self, target, args=(), kwargs=None, daemon=None) -> None:
        self._run = lambda: target(*args, **(kwargs or {}))

    def start(self) -> None:
        self._run()


@pytest.mark.asyncio
async def test_proxy_only_failure_gives_a_logger_with_both_failure_hooks_only_the_async_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import litellm.proxy.utils as proxy_utils
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging

    hooks: Final[list[str]] = []

    class Recorder(CustomLogger):
        def log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
            hooks.append("sync_failure")

        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
            hooks.append("async_failure")

    for name in ("failure_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, [])
    monkeypatch.setattr(proxy_utils, "threading", types.SimpleNamespace(Thread=_InlineThread))
    recorder: Final = Recorder()
    logging_obj: Final = Logging(
        model="gpt-4o-mini-tts",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="aspeech",
        start_time=datetime.now(),
        litellm_call_id="proxy-only-failure",
        function_id="proxy-only-failure",
        dynamic_failure_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(litellm_params={"metadata": {}}, optional_params={})

    await proxy_utils.ProxyLogging._dispatch_proxy_only_failure_handlers(
        litellm_logging_obj=logging_obj,
        original_exception=HTTPException(status_code=401, detail="Authentication Error: invalid user key"),
    )

    assert hooks == ["async_failure"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_data, route, expected_call_type",
    [
        (
            {"model": "bad-model", "messages": [{"role": "user", "content": "hello"}]},
            "/v1/chat/completions",
            "acompletion",
        ),
        (
            {"model": "bad-model", "prompt": "hello"},
            "/v1/completions",
            "atext_completion",
        ),
        (
            {"model": "bad-model", "input": ["hello"]},
            "/v1/embeddings",
            "aembedding",
        ),
    ],
)
async def test_handle_logging_proxy_only_error_syncs_normalized_call_type(
    request_data, route, expected_call_type
):
    from fastapi import HTTPException

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.utils import ProxyLogging

    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)
    captured_logging_obj = {}
    original_function_setup = litellm.utils.function_setup

    def _capture_function_setup(*args, **kwargs):
        logging_obj, data = original_function_setup(*args, **kwargs)
        captured_logging_obj["logging_obj"] = logging_obj
        return logging_obj, data

    with (
        patch(
            "litellm.proxy.utils.litellm.utils.function_setup",
            side_effect=_capture_function_setup,
        ),
        patch.object(
            Logging, "async_failure_handler", new=AsyncMock(return_value=None)
        ),
        patch.object(Logging, "failure_handler", return_value=None),
        patch("litellm.proxy.utils.threading.Thread") as mock_thread,
    ):
        mock_thread.return_value.start = Mock()

        await proxy_logging._handle_logging_proxy_only_error(
            request_data=request_data,
            user_api_key_dict=UserAPIKeyAuth(
                api_key="test_key",
                user_id="test_user",
                token="test_token",
                request_route=route,
            ),
            route=route,
            original_exception=HTTPException(status_code=400, detail="bad request"),
        )

    logging_obj = captured_logging_obj["logging_obj"]
    assert logging_obj.call_type == expected_call_type
    assert logging_obj.model_call_details["call_type"] == expected_call_type


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "callback_vars, redacted",
    [
        pytest.param({"langfuse_secret_key": "os.environ/LANGFUSE_SECRET_KEY"}, False, id="env-reference-var"),
        pytest.param({"turn_off_message_logging": "os.environ/REDACT"}, True, id="env-reference-redaction-flag"),
    ],
)
async def test_handle_logging_proxy_only_error_logs_a_refused_key_whose_team_vars_reference_env(
    callback_vars: dict[str, str], redacted: bool
) -> None:
    from litellm.proxy._types import ProxyErrorTypes
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    request_data: Final[dict[str, object]] = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]}
    with (
        patch.object(Logging, "async_failure_handler", new=AsyncMock(return_value=None)),
        patch.object(Logging, "failure_handler", return_value=None),
        patch("litellm.proxy.utils.threading"),
    ):
        await ProxyLogging(user_api_key_cache=UserApiKeyCache())._handle_logging_proxy_only_error(
            request_data=request_data,
            user_api_key_dict=UserAPIKeyAuth(
                api_key="test_key",
                team_id="team-legacy",
                team_metadata={"callback_settings": {"success_callback": ["langfuse"], "callback_vars": callback_vars}},
            ),
            route="/chat/completions",
            original_exception=HTTPException(status_code=401, detail="Key is blocked"),
            error_type=ProxyErrorTypes.auth_error,
        )

    logging_obj: Final = request_data["litellm_logging_obj"]
    assert isinstance(logging_obj, Logging)
    assert "langfuse_secret_key" not in logging_obj.standard_callback_dynamic_params
    assert bool(logging_obj.standard_callback_dynamic_params.get("turn_off_message_logging")) is redacted


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_error_logs_a_refused_key_redacted_when_its_logging_settings_fail_to_load() -> (
    None
):
    from litellm.proxy._types import ProxyErrorTypes
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.proxy_server import ProxyConfig
    from litellm.proxy.utils import ProxyLogging

    proxy_config: Final = ProxyConfig()
    proxy_config.config = {"litellm_settings": {"default_team_settings": [{"success_callback": ["langfuse"]}]}}
    request_data: Final[dict[str, object]] = {"model": "gpt-5.6", "messages": [{"role": "user", "content": "hi"}]}
    with (
        patch("litellm.proxy.proxy_server.proxy_config", proxy_config),
        patch.object(Logging, "async_failure_handler", new=AsyncMock(return_value=None)),
        patch.object(Logging, "failure_handler", return_value=None),
        patch("litellm.proxy.utils.threading"),
    ):
        await ProxyLogging(user_api_key_cache=UserApiKeyCache())._handle_logging_proxy_only_error(
            request_data=request_data,
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", team_id="team-config"),
            route="/chat/completions",
            original_exception=HTTPException(status_code=401, detail="Key is blocked"),
            error_type=ProxyErrorTypes.auth_error,
        )

    logging_obj: Final = request_data["litellm_logging_obj"]
    assert isinstance(logging_obj, Logging)
    assert str(logging_obj.standard_callback_dynamic_params.get("turn_off_message_logging")).lower() == "true"


@pytest.mark.asyncio
async def test_during_call_hook_parallel_execution():
    """
    Test that multiple guardrails in during_call_hook are executed in parallel.
    Each guardrail blocks until all of them have started, so sequential execution times out.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.guardrails import GuardrailEventHooks

    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)
    execution_order = []
    guardrail_count: Final = 3
    all_started: Final = asyncio.Event()

    class TestGuardrail(CustomGuardrail):
        def __init__(self, name):
            super().__init__(
                guardrail_name=name,
                event_hook=GuardrailEventHooks.during_call,
                default_on=True,
            )
            self.name = name

        async def async_moderation_hook(self, data, user_api_key_dict, call_type):
            execution_order.append(f"{self.name}_start")
            if sum(1 for item in execution_order if item.endswith("_start")) == guardrail_count:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=5)
            execution_order.append(f"{self.name}_end")
            return data

    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        litellm.callbacks = [TestGuardrail(f"g{i}") for i in range(guardrail_count)]

        result = await proxy_logging.during_call_hook(
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "test"}]},
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            call_type="completion",
        )

        first_end_idx = next(
            i for i, item in enumerate(execution_order) if "end" in item
        )
        starts_before_end = sum(
            1 for item in execution_order[:first_end_idx] if "start" in item
        )
        assert (
            starts_before_end == guardrail_count
        ), f"Expected {guardrail_count} starts before first end, got {starts_before_end}"
        assert result["model"] == "gpt-4"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_during_call_hook_parallel_execution_with_error():
    """
    Test that exceptions from guardrails are properly raised in parallel execution.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.guardrails import GuardrailEventHooks

    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)

    class FailingGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="failing_guardrail",
                event_hook=GuardrailEventHooks.during_call,
                default_on=True,
            )

        async def async_moderation_hook(self, data, user_api_key_dict, call_type):
            raise ValueError("Guardrail violation detected!")

    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        litellm.callbacks = [FailingGuardrail()]

        with pytest.raises(ValueError, match='Guardrail violation detected!') as exc_info:
            await proxy_logging.during_call_hook(
                data={
                    "model": "gpt-4",
                    "messages": [{"role": "user", "content": "test"}],
                },
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="test_key", user_id="test_user"
                ),
                call_type="completion",
            )

        assert "Guardrail violation detected!" in str(exc_info.value)
    finally:
        litellm.callbacks = original_callbacks


class _PreCallGuardrail(CustomGuardrail):
    """Test double for pre_call guardrails; records timing and observed payload."""

    def __init__(self, name, run_in_parallel, execution_order, sleep=0.1, default_on=True):
        super().__init__(
            guardrail_name=name,
            event_hook=GuardrailEventHooks.pre_call,
            default_on=default_on,
            run_in_parallel=run_in_parallel,
        )
        self.name = name
        self.sleep = sleep
        self.execution_order = execution_order
        self.observed_content = None
        self.was_called = False

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        self.was_called = True
        self.observed_content = data["messages"][0]["content"]
        self.execution_order.append(f"{self.name}_start")
        await asyncio.sleep(self.sleep)
        self.execution_order.append(f"{self.name}_end")
        return None


@pytest.mark.asyncio
async def test_pre_call_hook_runs_opted_in_guardrails_in_parallel():
    """run_in_parallel pre_call guardrails execute concurrently (all start before any ends)."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    execution_order = []
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        litellm.callbacks = [
            _PreCallGuardrail(f"g{i}", run_in_parallel=True, execution_order=execution_order) for i in range(3)
        ]

        result = await proxy_logging.pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            call_type="completion",
        )

        first_end_idx = next(i for i, item in enumerate(execution_order) if "end" in item)
        starts_before_first_end = sum(1 for item in execution_order[:first_end_idx] if "start" in item)
        assert starts_before_first_end == 3, f"expected 3 concurrent starts, got {starts_before_first_end}"
        assert result["model"] == "gpt-4"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_pre_call_hook_runs_default_guardrails_sequentially():
    """Guardrails without run_in_parallel keep the sequential, one-at-a-time behavior."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    execution_order = []
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        litellm.callbacks = [
            _PreCallGuardrail(f"g{i}", run_in_parallel=False, execution_order=execution_order) for i in range(2)
        ]

        start = asyncio.get_event_loop().time()
        await proxy_logging.pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            call_type="completion",
        )
        elapsed = asyncio.get_event_loop().time() - start

        assert execution_order == ["g0_start", "g0_end", "g1_start", "g1_end"]
        assert elapsed >= 0.18, f"sequential run took {elapsed}s, expected >= 0.18s"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_pre_call_hook_sequential_mutations_precede_parallel_batch():
    """Sequential (mutating) guardrails run before the parallel batch, which sees their changes."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    execution_order = []
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    class MaskingGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="masker",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=False,
            )

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            data["messages"][0]["content"] = "MASKED"
            return data

    parallel_observer = _PreCallGuardrail("observer", run_in_parallel=True, execution_order=execution_order)

    try:
        litellm.callbacks = [parallel_observer, MaskingGuardrail()]

        await proxy_logging.pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "secret"}]},
            call_type="completion",
        )

        assert parallel_observer.observed_content == "MASKED"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_pre_call_hook_parallel_guardrail_blocks_request():
    """A raising parallel guardrail blocks the request before it reaches the LLM."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    class BlockingGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="blocker",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            raise HTTPException(status_code=400, detail="blocked by guardrail")

    try:
        litellm.callbacks = [BlockingGuardrail()]

        with pytest.raises(HTTPException) as exc_info:
            await proxy_logging.pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
                data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                call_type="completion",
            )

        assert exc_info.value.status_code == 400
        assert "blocked by guardrail" in str(exc_info.value.detail)
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_pre_call_hook_parallel_guardrail_skipped_when_should_not_run():
    """A parallel guardrail that should_run_guardrail rejects is never invoked."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    execution_order = []
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        guardrail = _PreCallGuardrail(
            "off_by_default", run_in_parallel=True, execution_order=execution_order, default_on=False
        )
        litellm.callbacks = [guardrail]

        result = await proxy_logging.pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            call_type="completion",
        )

        assert guardrail.was_called is False
        assert result["model"] == "gpt-4"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_pre_call_hook_parallel_block_wins_over_reroute():
    """A slower block must win over a faster reroute so crafted input cannot bypass a block."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.exceptions import SensitiveDataRouteException
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    class FastRerouteGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="rerouter",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            raise SensitiveDataRouteException(route_to_model="on-prem", session_id="s1", guardrail_name="rerouter")

    class SlowBlockingGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="blocker",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            await asyncio.sleep(0.1)
            raise HTTPException(status_code=400, detail="blocked by guardrail")

    try:
        litellm.callbacks = [FastRerouteGuardrail(), SlowBlockingGuardrail()]

        with pytest.raises(HTTPException) as exc_info:
            await proxy_logging.pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
                data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                call_type="completion",
            )

        assert exc_info.value.status_code == 400
        assert "blocked by guardrail" in str(exc_info.value.detail)
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_pre_call_hook_parallel_awaits_all_when_one_blocks():
    """A block must not orphan sibling guardrails; every parallel guardrail runs to completion."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []
    completed = []

    class FastBlockingGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="fast_blocker",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            raise HTTPException(status_code=400, detail="blocked")

    class SlowGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="slow",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            await asyncio.sleep(0.1)
            completed.append("slow")
            return None

    try:
        litellm.callbacks = [FastBlockingGuardrail(), SlowGuardrail()]

        with pytest.raises(HTTPException):
            await proxy_logging.pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
                data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                call_type="completion",
            )

        assert completed == ["slow"], "slow guardrail was orphaned instead of awaited to completion"
    finally:
        litellm.callbacks = original_callbacks


class _PostCallGuardrail(CustomGuardrail):
    """Test double for post_call guardrails; records timing and invocation."""

    def __init__(self, name, run_in_parallel, execution_order, sleep=0.1, default_on=True):
        super().__init__(
            guardrail_name=name,
            event_hook=GuardrailEventHooks.post_call,
            default_on=default_on,
            run_in_parallel=run_in_parallel,
        )
        self.name = name
        self.sleep = sleep
        self.execution_order = execution_order
        self.was_called = False

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        self.was_called = True
        self.execution_order.append(f"{self.name}_start")
        await asyncio.sleep(self.sleep)
        self.execution_order.append(f"{self.name}_end")
        return None


@pytest.mark.asyncio
async def test_post_call_hook_runs_opted_in_guardrails_in_parallel():
    """run_in_parallel post_call guardrails execute concurrently (all start before any ends)."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    execution_order = []
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        litellm.callbacks = [
            _PostCallGuardrail(f"g{i}", run_in_parallel=True, execution_order=execution_order) for i in range(3)
        ]

        await proxy_logging.post_call_success_hook(
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            response=litellm.ModelResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
        )

        first_end_idx = next(i for i, item in enumerate(execution_order) if "end" in item)
        starts_before_first_end = sum(1 for item in execution_order[:first_end_idx] if "start" in item)
        assert starts_before_first_end == 3, f"expected 3 concurrent starts, got {starts_before_first_end}"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_post_call_hook_runs_default_guardrails_sequentially():
    """post_call guardrails without run_in_parallel keep the sequential behavior."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    execution_order = []
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    try:
        litellm.callbacks = [
            _PostCallGuardrail(f"g{i}", run_in_parallel=False, execution_order=execution_order) for i in range(2)
        ]

        start = asyncio.get_event_loop().time()
        await proxy_logging.post_call_success_hook(
            data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
            response=litellm.ModelResponse(),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
        )
        elapsed = asyncio.get_event_loop().time() - start

        assert execution_order == ["g0_start", "g0_end", "g1_start", "g1_end"]
        assert elapsed >= 0.18, f"sequential run took {elapsed}s, expected >= 0.18s"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_post_call_hook_parallel_guardrail_blocks_response():
    """A raising parallel post_call guardrail blocks the response before it reaches the client."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []

    class BlockingPostCallGuardrail(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="post_blocker",
                event_hook=GuardrailEventHooks.post_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            raise HTTPException(status_code=400, detail="blocked response by guardrail")

    try:
        litellm.callbacks = [BlockingPostCallGuardrail()]

        with pytest.raises(HTTPException) as exc_info:
            await proxy_logging.post_call_success_hook(
                data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                response=litellm.ModelResponse(),
                user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            )

        assert exc_info.value.status_code == 400
        assert "blocked response by guardrail" in str(exc_info.value.detail)
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_post_call_hook_parallel_awaits_all_when_one_blocks():
    """A blocking post_call guardrail must not orphan its siblings; all run to completion."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    proxy_logging = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []
    completed = []

    class FastBlockingPostCall(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="fast_post_blocker",
                event_hook=GuardrailEventHooks.post_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            raise HTTPException(status_code=400, detail="blocked")

    class SlowPostCall(CustomGuardrail):
        def __init__(self):
            super().__init__(
                guardrail_name="slow_post",
                event_hook=GuardrailEventHooks.post_call,
                default_on=True,
                run_in_parallel=True,
            )

        async def async_post_call_success_hook(self, data, user_api_key_dict, response):
            await asyncio.sleep(0.1)
            completed.append("slow")
            return None

    try:
        litellm.callbacks = [FastBlockingPostCall(), SlowPostCall()]

        with pytest.raises(HTTPException):
            await proxy_logging.post_call_success_hook(
                data={"model": "gpt-4", "messages": [{"role": "user", "content": "hi"}]},
                response=litellm.ModelResponse(),
                user_api_key_dict=UserAPIKeyAuth(api_key="test_key", user_id="test_user"),
            )

        assert completed == ["slow"], "slow post_call guardrail was orphaned instead of awaited to completion"
    finally:
        litellm.callbacks = original_callbacks


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_error_preserves_pass_through_call_type():
    """Ensure _handle_logging_proxy_only_error does not overwrite call_type
    when the logging object is already marked as pass_through_endpoint.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.utils import CallTypes

    logging_obj = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )

    request_data = {
        "litellm_logging_obj": logging_obj,
        "messages": [{"role": "user", "content": "test"}],
        "model": "claude-3-5-sonnet",
    }

    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)

    with patch.object(logging_obj, "async_failure_handler", new_callable=AsyncMock):
        with patch.object(logging_obj, "failure_handler"):
            await proxy_logging._handle_logging_proxy_only_error(
                request_data=request_data,
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="test_key", token="test_token"
                ),
                original_exception=Exception("test error"),
            )

    assert logging_obj.call_type == CallTypes.pass_through.value


@pytest.mark.asyncio
async def test_litellm_logging_obj_excluded_from_optional_params():
    """Ensure litellm_logging_obj is excluded from _optional_params to prevent
    circular references in model_call_details.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.utils import ProxyLogging

    logging_obj = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )

    request_data = {
        "litellm_logging_obj": logging_obj,
        "messages": [{"role": "user", "content": "test"}],
        "model": "claude-3-5-sonnet",
    }

    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)

    with patch.object(logging_obj, "async_failure_handler", new_callable=AsyncMock):
        with patch.object(logging_obj, "failure_handler"):
            await proxy_logging._handle_logging_proxy_only_error(
                request_data=request_data,
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="test_key", token="test_token"
                ),
                original_exception=Exception("test error"),
            )

    assert "litellm_logging_obj" not in logging_obj.model_call_details


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_error_skips_handlers_for_pass_through():
    """Ensure _handle_logging_proxy_only_error skips async_failure_handler and
    failure_handler for pass-through endpoint errors, so only
    async_post_call_failure_hook fires (avoiding duplicate logs).

    Regression test for duplicate Datadog/Arize logs on pass-through failures.
    """
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.utils import CallTypes

    logging_obj = Logging(
        model="unknown",
        messages=[{"role": "user", "content": "test"}],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="test-call-id",
        function_id="test-function-id",
    )

    cache = UserApiKeyCache()
    proxy_logging = ProxyLogging(user_api_key_cache=cache)

    request_data = {
        "litellm_logging_obj": logging_obj,
        "messages": [{"role": "user", "content": "test"}],
        "model": "claude-3-5-sonnet",
    }

    with patch.object(
        logging_obj, "async_failure_handler", new_callable=AsyncMock
    ) as mock_async:
        with patch.object(logging_obj, "failure_handler") as mock_sync:
            await proxy_logging._handle_logging_proxy_only_error(
                request_data=request_data,
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="test_key", token="test_token"
                ),
                original_exception=Exception("test error"),
            )

    # Neither handler should fire for pass-through requests
    mock_async.assert_not_called()
    mock_sync.assert_not_called()
    assert logging_obj.call_type == CallTypes.pass_through.value


def test_handle_exception_on_proxy_preserves_status_code():
    """
    OpenAI batch creation returns 429 for rate limits. LiteLLM wraps this as a
    RateLimitError with status_code=429. handle_exception_on_proxy must pass
    that status code through instead of hardcoding 500.
    """
    from litellm.proxy.utils import handle_exception_on_proxy

    rate_limit_error = litellm.RateLimitError(
        message="Rate limit exceeded: batch creation limit of 2000/hour hit",
        llm_provider="openai",
        model="gpt-4o",
    )

    result = handle_exception_on_proxy(rate_limit_error)

    assert int(result.code) == 429, f"Expected 429, got {result.code}"


def test_handle_exception_on_proxy_answers_only_the_proxys_call_id_when_the_raised_error_carries_one():
    from litellm.proxy.utils import handle_exception_on_proxy

    raised: Final = HTTPException(
        status_code=429, detail="busy", headers={"Retry-After": "3", "X-Litellm-Call-Id": "raised-call-id"}
    )

    assert handle_exception_on_proxy(raised, "proxy-call-id").headers == {
        "Retry-After": "3",
        "x-litellm-call-id": "proxy-call-id",
    }


def test_handle_exception_on_proxy_defaults_to_500_for_unknown_exceptions():
    """
    Generic exceptions with no status_code should still return 500.
    """
    from litellm.proxy.utils import handle_exception_on_proxy

    result = handle_exception_on_proxy(Exception("something went wrong"))

    assert int(result.code) == 500, f"Expected 500, got {result.code}"


def test_handle_exception_on_proxy_preserves_auth_error_status_code():
    """
    AuthenticationError (401) should also pass through correctly.
    """
    from litellm.proxy.utils import handle_exception_on_proxy

    auth_error = litellm.AuthenticationError(
        message="Invalid API key",
        llm_provider="openai",
        model="gpt-4o",
    )

    result = handle_exception_on_proxy(auth_error)

    assert int(result.code) == 401, f"Expected 401, got {result.code}"


def _anthropic_thinking_sse(deltas: int) -> list[bytes]:
    def event(name: str, payload: dict) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload)}\n\n".encode()

    message: Final = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5"}
    return [
        event(
            "message_start",
            {
                "type": "message_start",
                "message": {**message, "content": [], "usage": {"input_tokens": 1, "output_tokens": 1}},
            },
        ),
        event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        ),
        *(
            event(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": f"t{i} "}},
            )
            for i in range(deltas)
        ),
        event("content_block_stop", {"type": "content_block_stop", "index": 0}),
        event(
            "content_block_start",
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        ),
        event(
            "content_block_delta",
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "final answer"}},
        ),
        event("content_block_stop", {"type": "content_block_stop", "index": 1}),
        event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        ),
        event("message_stop", {"type": "message_stop"}),
    ]


@pytest.mark.asyncio
async def test_record_served_stream_output_lets_the_event_loop_run_while_assembling_the_stream():
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, ServedChoiceText
    from litellm.proxy.utils import ProxyLogging

    logging_obj: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="served-output",
        function_id="served-output",
    )
    loop_turns: Final = []
    done: Final = asyncio.Event()

    async def count_loop_turns() -> None:
        while not done.is_set():
            loop_turns.append(None)
            await asyncio.sleep(0)

    counter: Final = asyncio.create_task(count_loop_turns())
    await asyncio.sleep(0)
    turns_before: Final = len(loop_turns)
    await ProxyLogging._record_served_stream_output({"litellm_logging_obj": logging_obj}, _anthropic_thinking_sse(2000))
    turns_during: Final = len(loop_turns) - turns_before
    done.set()
    await counter

    assert logging_obj.model_call_details[SERVED_OUTPUT_TEXTS_KEY] == (ServedChoiceText("final answer"),)
    assert turns_during > 0


class _RedisDown:
    async def async_delete_cache(self, key: str) -> None:
        raise ConnectionError("redis is down")


async def test_evict_config_param_clears_the_local_layer_and_survives_a_redis_outage() -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import _config_cache_key, evict_config_param

    cache: Final = DualCache(redis_cache=_RedisDown())
    await cache.in_memory_cache.async_set_cache(
        _config_cache_key("router_settings"), {"param_name": "router_settings", "param_value": {"fallbacks": []}}
    )

    await evict_config_param("router_settings", cache=cache)

    assert await cache.in_memory_cache.async_get_cache(_config_cache_key("router_settings")) is None


@pytest.mark.asyncio
async def test_query_raw_within_statement_timeout_has_postgres_cancel_the_read_at_30s() -> None:
    from datetime import timedelta

    from litellm.proxy.utils import query_raw_within_statement_timeout
    from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_reads

    prisma: Final = MagicMock()
    transaction: Final = statement_timeout_reads(prisma, AsyncMock(return_value=[{"spend": 1.5}]))

    rows: Final = await query_raw_within_statement_timeout(
        prisma, 'SELECT spend FROM "LiteLLM_SpendLogs" WHERE "user" = $1', "u1"
    )

    assert rows == [{"spend": 1.5}]
    assert transaction.statements == ("SET LOCAL statement_timeout = 30000",)
    transaction.query_raw.assert_awaited_once_with('SELECT spend FROM "LiteLLM_SpendLogs" WHERE "user" = $1', "u1")
    assert prisma.read_db.tx.call_args.kwargs["timeout"] > timedelta(seconds=30), "Prisma must outlive the Postgres cancel"


@pytest.mark.asyncio
async def test_query_raw_within_statement_timeout_reports_a_cancelled_read_as_503() -> None:
    from litellm.proxy.utils import query_raw_within_statement_timeout
    from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_error, statement_timeout_reads

    prisma: Final = MagicMock()
    statement_timeout_reads(prisma, AsyncMock(side_effect=statement_timeout_error()))

    with pytest.raises(HTTPException) as exc_info:
        await query_raw_within_statement_timeout(prisma, "SELECT 1", what="Spend per user")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == {"error": "Spend per user took longer than 30s. Pick a shorter date range"}


@pytest.mark.asyncio
async def test_query_raw_within_statement_timeout_reports_prisma_giving_up_first_as_the_same_503() -> None:
    import httpx

    from litellm.proxy.utils import query_raw_within_statement_timeout
    from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_reads

    prisma: Final = MagicMock()
    statement_timeout_reads(prisma, AsyncMock(side_effect=httpx.ReadTimeout("")))

    with pytest.raises(HTTPException) as exc_info:
        await query_raw_within_statement_timeout(prisma, "SELECT 1", what="Spend per user")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == {"error": "Spend per user took longer than 30s. Pick a shorter date range"}


@pytest.mark.asyncio
async def test_query_raw_within_statement_timeout_leaves_other_database_errors_alone() -> None:
    from prisma.errors import DataError

    from litellm.proxy.utils import query_raw_within_statement_timeout
    from tests.unit.proxy.db.fake_prisma_engine import statement_timeout_reads

    prisma: Final = MagicMock()
    failure: Final = DataError(data={"user_facing_error": {"is_panic": False, "message": "relation does not exist"}})
    statement_timeout_reads(prisma, AsyncMock(side_effect=failure))

    with pytest.raises(DataError) as exc_info:
        await query_raw_within_statement_timeout(prisma, "SELECT 1")

    assert exc_info.value is failure


@pytest.mark.asyncio
async def test_stream_ends_without_waiting_for_served_output_and_logging_still_sees_it(monkeypatch):
    from litellm.caching.caching import DualCache
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, ServedChoiceText
    from litellm.litellm_core_utils.token_counter import _count_offload_limiter_for_this_loop
    from litellm.proxy.utils import ProxyLogging

    class PassThroughIterator(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            async for chunk in response:
                yield chunk

    monkeypatch.setattr(litellm, "callbacks", [PassThroughIterator()])
    logging_obj: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="served-output-close",
        function_id="served-output-close",
    )
    served_texts_seen_by_logging: Final = asyncio.get_running_loop().create_future()

    async def deferred_logging() -> None:
        served_texts_seen_by_logging.set_result(logging_obj.model_call_details.get(SERVED_OUTPUT_TEXTS_KEY))

    logging_obj._on_deferred_stream_complete = deferred_logging
    logging_obj._deferred_stream_complete_args = ()
    events: Final = _anthropic_thinking_sse(50)

    async def upstream():
        for event in events:
            yield event

    async def drain() -> list[object]:
        return [
            chunk
            async for chunk in ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
                response=upstream(),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-1", request_route="/v1/messages"),
                request_data={"model": "claude-sonnet-4-5", "litellm_logging_obj": logging_obj},
            )
        ]

    offload_limiter: Final = _count_offload_limiter_for_this_loop()
    holders: Final = tuple(object() for _ in range(int(offload_limiter.total_tokens)))
    for holder in holders:
        await offload_limiter.acquire_on_behalf_of(holder)

    served: Final = await asyncio.wait_for(drain(), timeout=5)
    for holder in holders:
        offload_limiter.release_on_behalf_of(holder)

    assert served == events
    assert await asyncio.wait_for(served_texts_seen_by_logging, timeout=5) == (ServedChoiceText("final answer"),)


@pytest.mark.asyncio
async def test_streams_wait_for_their_served_output_once_background_rebuilds_hit_the_cap(monkeypatch):
    from litellm.caching.caching import DualCache
    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, ServedChoiceText
    from litellm.litellm_core_utils.token_counter import _count_offload_limiter_for_this_loop
    from litellm.proxy.utils import _MAX_BACKGROUND_SERVED_OUTPUT_REBUILDS, ProxyLogging

    class PassThroughIterator(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            async for chunk in response:
                yield chunk

    monkeypatch.setattr(litellm, "callbacks", [PassThroughIterator()])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    events: Final = _anthropic_thinking_sse(1)
    logging_objs: Final = tuple(
        Logging(
            model="claude-sonnet-4-5",
            messages=[],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.now(),
            litellm_call_id=f"served-output-cap-{index}",
            function_id=f"served-output-cap-{index}",
        )
        for index in range(_MAX_BACKGROUND_SERVED_OUTPUT_REBUILDS + 1)
    )

    async def upstream():
        for event in events:
            yield event

    async def drain(logging_obj: Logging) -> list[object]:
        return [
            chunk
            async for chunk in proxy_logging.async_post_call_streaming_iterator_hook(
                response=upstream(),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-1", request_route="/v1/messages"),
                request_data={"model": "claude-sonnet-4-5", "litellm_logging_obj": logging_obj},
            )
        ]

    offload_limiter: Final = _count_offload_limiter_for_this_loop()
    holders: Final = tuple(object() for _ in range(int(offload_limiter.total_tokens)))
    for holder in holders:
        await offload_limiter.acquire_on_behalf_of(holder)

    for logging_obj in logging_objs[:-1]:
        assert await asyncio.wait_for(drain(logging_obj), timeout=5) == events
    over_cap: Final = asyncio.ensure_future(drain(logging_objs[-1]))
    await asyncio.sleep(0.2)
    over_cap_waited: Final = not over_cap.done()

    for holder in holders:
        offload_limiter.release_on_behalf_of(holder)

    assert over_cap_waited
    assert await asyncio.wait_for(over_cap, timeout=5) == events

    async def every_stream_recorded() -> None:
        while any(SERVED_OUTPUT_TEXTS_KEY not in obj.model_call_details for obj in logging_objs):
            await asyncio.sleep(0.01)

    await asyncio.wait_for(every_stream_recorded(), timeout=10)


def _native_messages_sse(input_tokens: int, output_tokens: int) -> tuple[bytes, ...]:
    def event(name: str, payload: dict) -> bytes:
        return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    message: Final = {"id": "msg_refused", "type": "message", "role": "assistant", "model": "claude-sonnet-4-5"}
    return (
        event(
            "message_start",
            {
                "type": "message_start",
                "message": {**message, "content": [], "usage": {"input_tokens": input_tokens, "output_tokens": 1}},
            },
        ),
        event("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}),
        event(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Call ☎ 212-555-0187"}},
        ),
        event("content_block_stop", {"type": "content_block_stop", "index": 0}),
        event(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": output_tokens}},
        ),
        event("message_stop", {"type": "message_stop"}),
    )


def _reads_cut_inside_each_frame(frames: tuple[bytes, ...]) -> tuple[bytes, ...]:
    """Re-cuts the frames the way a relayed upstream read can arrive, every read ending inside an event and
    the one carrying the telephone sign ending inside that multi-byte character."""
    cuts: Final = tuple(frame.find("☎".encode()) + 1 or len(frame) // 2 for frame in frames)
    halves: Final = tuple((frame[:cut], frame[cut:]) for frame, cut in zip(frames, cuts))
    return (
        halves[0][0],
        *(tail + head for (_, tail), (head, _) in zip(halves, halves[1:])),
        halves[-1][1],
    )


class _SpendRows(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, int, int, float]] = []
        self.failure_errors: list[tuple[str | None, str | None]] = []

    def _row(self, status: str, kwargs: dict) -> tuple[str, int, int, float]:
        payload: Final = kwargs["standard_logging_object"]
        return status, payload["prompt_tokens"], payload["completion_tokens"], payload["response_cost"]

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.rows.append(self._row("success", kwargs))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.rows.append(self._row("failure", kwargs))
        error: Final = kwargs["standard_logging_object"].get("error_information") or {}
        self.failure_errors.append((error.get("error_code"), error.get("error_class")))


def _refused_stream_logging_obj(spend_rows: _SpendRows):
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Repeat my phone number"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime.now(),
        litellm_call_id="refused-native-stream",
        function_id="refused-native-stream",
        dynamic_async_success_callbacks=[spend_rows],
        dynamic_async_failure_callbacks=[spend_rows],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-4-5",
        user="",
        optional_params={},
        litellm_params={"api_base": "", "custom_llm_provider": "anthropic"},
        custom_llm_provider="anthropic",
    )
    return logging_obj


async def _spend_rows_of_native_messages_stream_ending_in(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    frames_read: int | None,
    served_as: str = "python_stream",
    request_route: str = "/v1/messages",
    success_logged_before_refusal: bool = False,
) -> list[tuple[str, int, int, float]]:
    """Streams a native /v1/messages answer through a post-call hook that raises ``error`` after reading
    ``frames_read`` reads, or all of them when None, then runs the stream's teardown and the route's failure log.
    ``served_as`` picks the Python handler's stream type, the bare byte stream the Rust bridge hands the proxy,
    or that byte stream with every read cut inside an event. With ``success_logged_before_refusal`` no post-call
    guardrail parks the success log, so it runs as the stream ends, before the hook raises."""
    from litellm.caching.caching import DualCache
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
        AnthropicMessagesStreamingResponse,
    )
    from litellm.proxy.pass_through_endpoints.streaming_handler import PassThroughStreamingHandler
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType

    class RaisingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            read = 0
            async for _ in response:
                read += 1
                if read == frames_read:
                    break
            raise error
            yield

    monkeypatch.setattr(litellm, "callbacks", [RaisingHook()])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)
    frames: Final = _native_messages_sse(input_tokens=30, output_tokens=20)
    started: Final = datetime.now()

    def success_logging(read: tuple[bytes, ...]):
        return PassThroughStreamingHandler.route_streaming_logging_to_handler(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=GLOBAL_PASS_THROUGH_SUCCESS_HANDLER_OBJ,
            url_route="/v1/messages",
            request_body={"model": "claude-sonnet-4-5"},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=started,
            raw_bytes=list(read),
            end_time=datetime.now(),
        )

    fired_dispatches: Final[list[asyncio.Event]] = []

    async def run_parked(parked) -> None:
        fired_dispatches.append(asyncio.Event())
        await parked
        fired_dispatches[-1].set()

    reads: Final = _reads_cut_inside_each_frame(frames) if served_as == "rust_bridge_reads_cut_mid_event" else frames

    async def upstream():
        for read in reads:
            yield read
        if success_logged_before_refusal:
            await success_logging(reads)
        else:
            logging_obj._deferred_stream_complete_args = (success_logging(reads),)

    if not success_logged_before_refusal:
        logging_obj._on_deferred_stream_complete = run_parked
    served: Final = (
        AnthropicMessagesStreamingResponse(completion_stream=upstream(), hidden_params={})
        if served_as == "python_stream"
        else upstream()
    )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="sk-1", request_route=request_route)
    guarded: Final = proxy_logging.async_post_call_streaming_iterator_hook(
        response=served,
        user_api_key_dict=user_api_key_dict,
        request_data={"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj},
    )

    with pytest.raises(type(error)) as raised:
        _ = [chunk async for chunk in guarded]
    if frames_read is not None:
        await success_logging(reads[:frames_read])
    for _ in range(10):
        await asyncio.sleep(0)
    for dispatched in fired_dispatches:
        await asyncio.wait_for(dispatched.wait(), timeout=10)
    await proxy_logging.post_call_failure_hook(
        request_data={"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj},
        original_exception=raised.value,
        user_api_key_dict=user_api_key_dict,
    )
    return spend_rows.rows


@pytest.mark.asyncio
@pytest.mark.parametrize("request_route", ["/v1/messages", "/claude_code_gateway/v1/messages"])
@pytest.mark.parametrize("served_as", ["python_stream", "rust_bridge_byte_stream", "rust_bridge_reads_cut_mid_event"])
@pytest.mark.parametrize("frames_read", [None, 4], ids=["refused_at_end", "refused_mid_stream"])
@pytest.mark.parametrize(
    "refusal_error",
    [
        GuardrailRaisedException(guardrail_name="pii-output", message="Blocked entity detected"),
        BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output"),
    ],
    ids=["guardrail_raised", "presidio_blocked_entity"],
)
async def test_refused_native_messages_stream_logs_one_failure_billed_with_the_upstream_usage(
    monkeypatch, frames_read, refusal_error, served_as, request_route: str
):
    rows: Final = await _spend_rows_of_native_messages_stream_ending_in(
        monkeypatch, refusal_error, frames_read, served_as, request_route
    )

    assert [row[:2] for row in rows] == [("failure", 30)]
    _, _, completion_tokens, response_cost = rows[0]
    assert completion_tokens == 20 if frames_read is None else completion_tokens >= 1
    assert response_cost > 0


@pytest.mark.asyncio
async def test_native_messages_stream_ending_in_a_callback_crash_still_logs_its_success(monkeypatch):
    rows: Final = await _spend_rows_of_native_messages_stream_ending_in(
        monkeypatch, RuntimeError("callback crashed"), None
    )

    assert ("success", 30, 20) in [row[:3] for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize("request_route", ["/v1/messages", "/v1beta/models/gemini-2.5-flash:streamGenerateContent"])
@pytest.mark.parametrize("served_as", ["python_stream", "rust_bridge_byte_stream"])
@pytest.mark.parametrize(
    "refusal_error",
    [
        GuardrailRaisedException(guardrail_name="output-check", message="Blocked by callback"),
        HTTPException(status_code=400, detail="Blocked by callback"),
        BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output"),
    ],
    ids=["guardrail_raised", "http_exception", "presidio_blocked_entity"],
)
async def test_stream_refused_after_its_success_was_logged_is_billed_once_and_still_logs_the_refusal(
    monkeypatch, refusal_error, served_as, request_route: str
):
    rows: Final = await _spend_rows_of_native_messages_stream_ending_in(
        monkeypatch, refusal_error, None, served_as, request_route, success_logged_before_refusal=True
    )

    assert [(status, cost > 0) for status, _, _, cost in rows] == [("success", True), ("failure", False)]
    assert rows[0][1:3] == (30, 20)


async def _bridged_stream_refused_after(
    monkeypatch: pytest.MonkeyPatch,
    frames_read: int,
    provider_holds_after: int,
    served_as: str,
    provider_close_error: Exception | None = None,
) -> tuple[list[tuple[str, int, int, float]], bool]:
    """Streams a native /v1/messages answer through a post-call hook that refuses it after reading ``frames_read``
    frames, the provider holding its stream open after ``provider_holds_after``. ``served_as`` picks the bare byte stream the Rust bridge hands the proxy, or that byte stream
    wrapped as the bridge's public stream, and ``provider_close_error`` is raised by the provider stream when it is
    closed. Returns the spend rows and whether the provider stream was closed."""
    from litellm.caching.caching import DualCache
    from litellm.llms.anthropic.messages.native.streaming_iterator import AnthropicMessagesStreamingResponse
    from litellm.proxy.utils import ProxyLogging

    class RefusingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
            read = 0
            async for _ in response:
                read += 1
                if read == frames_read:
                    break
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
            yield

    monkeypatch.setattr(litellm, "callbacks", [RefusingHook()])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)

    async def run_parked(parked) -> None:
        await parked

    logging_obj._on_deferred_stream_complete = run_parked
    provider_closed: Final = asyncio.Event()

    async def provider():
        try:
            for sent, frame in enumerate(_native_messages_sse(input_tokens=30, output_tokens=20)):
                if sent == provider_holds_after:
                    await asyncio.Event().wait()
                yield frame
        finally:
            provider_closed.set()
            if provider_close_error is not None:
                raise provider_close_error

    provider_stream: Final = provider()
    served: Final = {
        "rust_bridge_byte_stream": lambda: provider_stream,
        "rust_bridge_public_stream": lambda: AnthropicMessagesStreamingResponse(
            completion_stream=provider_stream, hidden_params={}
        ),
    }[served_as]()
    guarded: Final = ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
        response=served,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-1", request_route="/v1/messages"),
        request_data={"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj},
    )
    started: Final = datetime.now()
    with pytest.raises(BlockedPiiEntityError) as raised:
        _ = [chunk async for chunk in guarded]
    await logging_obj.async_failure_handler(raised.value, "", started, datetime.now())
    return spend_rows.rows, provider_closed.is_set()


@pytest.mark.asyncio
async def test_refused_messages_stream_still_bills_its_failure_when_the_client_disconnects_while_it_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    class RefusingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for _ in response:
                pass
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
            yield

    masking_started: Final = asyncio.Event()
    masking_released: Final = asyncio.Event()

    class SlowLogMasking(CustomGuardrail):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            masking_started.set()
            await masking_released.wait()
            return kwargs, result

    masking: Final = SlowLogMasking(
        guardrail_name="log-masking", event_hook=GuardrailEventHooks.logging_only, default_on=True
    )
    monkeypatch.setattr(litellm, "callbacks", [RefusingHook()])
    monkeypatch.setattr(litellm, "_async_failure_callback", [masking])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)

    async def run_parked(parked: Awaitable[None]) -> None:
        await parked

    logging_obj._on_deferred_stream_complete = run_parked

    async def provider() -> AsyncIterator[bytes]:
        for frame in _native_messages_sse(input_tokens=30, output_tokens=20):
            yield frame

    relayed: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=provider(),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-1", request_route="/v1/messages"),
        request_data={"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj},
        proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
    )

    async def read_all() -> list[object]:
        return [chunk async for chunk in relayed]

    client: Final = asyncio.ensure_future(read_all())
    await asyncio.wait_for(masking_started.wait(), timeout=10)
    client.cancel()
    with pytest.raises(asyncio.CancelledError):
        await client
    masking_released.set()
    for _ in range(100):
        if spend_rows.rows:
            break
        await asyncio.sleep(0.05)

    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]
    assert spend_rows.rows[0][3] > 0


def _deferred_chat_stream_logging_obj(spend_rows: _SpendRows) -> Logging:
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Repeat my phone number"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="refused-chat-stream",
        function_id="refused-chat-stream",
        dynamic_async_success_callbacks=[spend_rows],
        dynamic_async_failure_callbacks=[spend_rows],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"api_base": "", "custom_llm_provider": "openai"},
        custom_llm_provider="openai",
    )

    async def run_parked(*parked: object) -> None:
        return None

    logging_obj._on_deferred_stream_complete = run_parked
    return logging_obj


class _DeferredChatProviderStream:
    """Two chunks, then the assembled answer parked on the logging object for the post-call guardrails to release."""

    def __init__(self, logging_obj: Logging) -> None:
        self.logging_obj = logging_obj
        self.chunks: list[object] = []

    def __aiter__(self) -> AsyncIterator[object]:
        return self._stream()

    async def _stream(self) -> AsyncIterator[object]:
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage

        for content in ("Call ", "212-555-0187"):
            chunk = ModelResponseStream(
                id="chatcmpl-refused",
                model="gpt-4o-mini",
                choices=[StreamingChoices(index=0, delta=Delta(content=content))],
            )
            self.chunks.append(chunk)
            yield chunk
        self.logging_obj._deferred_stream_complete_args = (
            litellm.ModelResponse(
                model="gpt-4o-mini",
                choices=[{"index": 0, "message": {"role": "assistant", "content": "Call 212-555-0187"}}],
                usage=Usage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
            ),
            False,
        )


class _UnassemblableChatProviderStream(_DeferredChatProviderStream):
    """Also keeps a chunk the chunk builder cannot assemble, so billing what the stream sent fails."""

    async def _stream(self) -> AsyncIterator[object]:
        async for chunk in super()._stream():
            self.chunks.append("chatcmpl-unassemblable")
            yield chunk


def _relayed_chat_stream(
    logging_obj: Logging,
    user_api_key_dict: UserAPIKeyAuth,
    provider_stream_type: type[_DeferredChatProviderStream] = _DeferredChatProviderStream,
) -> AsyncIterator[object]:
    from litellm.proxy import proxy_server

    async def client_gone() -> dict[str, str]:
        return {"type": "http.disconnect"}

    return proxy_server.async_data_generator(
        provider_stream_type(logging_obj),
        user_api_key_dict,
        {"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj},
        Request({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}, client_gone),
    )


async def _read_all(stream: AsyncIterator[object]) -> list[object]:
    return [chunk async for chunk in stream]


async def _eventually(condition: Callable[[], bool]) -> None:
    for _ in range(100):
        if condition():
            return
        await asyncio.sleep(0.05)


@contextmanager
def _wall_clock_frozen_at(instant: datetime) -> Iterator[time_machine.Coordinates]:
    with (
        patch.object(asyncio.get_running_loop(), "time", time_machine.escape_hatch.time.monotonic),
        time_machine.travel(instant, tick=False) as clock,
    ):
        yield clock


@pytest.mark.asyncio
async def test_refused_chat_stream_bills_only_its_failure_when_the_client_disconnects_while_it_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RefusingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")

    masking_started: Final = asyncio.Event()
    masking_released: Final = asyncio.Event()

    class SlowLogMasking(CustomGuardrail):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            masking_started.set()
            await masking_released.wait()
            return kwargs, result

    masking: Final = SlowLogMasking(
        guardrail_name="log-masking", event_hook=GuardrailEventHooks.logging_only, default_on=True
    )
    monkeypatch.setattr(litellm, "callbacks", [RefusingHook()])
    monkeypatch.setattr(litellm, "_async_failure_callback", [masking])
    spend_rows: Final = _SpendRows()
    relayed: Final = _relayed_chat_stream(
        _deferred_chat_stream_logging_obj(spend_rows),
        UserAPIKeyAuth(api_key="sk-1", request_route="/chat/completions"),
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    await asyncio.wait_for(masking_started.wait(), timeout=10)
    client.cancel()
    with pytest.raises(asyncio.CancelledError):
        await client
    masking_released.set()
    await _eventually(lambda: any(row[0] == "failure" for row in spend_rows.rows))

    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]


@pytest.mark.asyncio
async def test_chat_stream_blocked_partway_still_answers_its_block_when_billing_what_it_sent_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
                raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

    monkeypatch.setattr(litellm, "callbacks", [BlockingHook()])
    spend_rows: Final = _SpendRows()
    events: Final = await _read_all(
        _relayed_chat_stream(
            _deferred_chat_stream_logging_obj(spend_rows),
            UserAPIKeyAuth(api_key="sk-1", request_route="/chat/completions"),
            _UnassemblableChatProviderStream,
        )
    )
    await _eventually(lambda: bool(spend_rows.failure_errors))

    assert "Violated content safety policy" in str(events[-2])
    assert spend_rows.failure_errors == [("400", "HTTPException")]


@pytest.mark.asyncio
async def test_chat_stream_blocked_partway_logs_only_its_failure_when_the_client_disconnects_while_it_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
                raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

    failure_started: Final = asyncio.Event()
    failure_released: Final = asyncio.Event()

    class SlowSpendRows(_SpendRows):
        async def async_log_failure_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            failure_started.set()
            await failure_released.wait()
            await super().async_log_failure_event(kwargs, response_obj, start_time, end_time)

    monkeypatch.setattr(litellm, "callbacks", [BlockingHook()])
    spend_rows: Final = SlowSpendRows()
    relayed: Final = _relayed_chat_stream(
        _deferred_chat_stream_logging_obj(spend_rows),
        UserAPIKeyAuth(api_key="sk-1", request_route="/chat/completions"),
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    await asyncio.wait_for(failure_started.wait(), timeout=10)
    client.cancel()
    with pytest.raises(asyncio.CancelledError):
        await client
    failure_released.set()
    await _eventually(lambda: any(row[0] == "failure" for row in spend_rows.rows))

    assert [row[0] for row in spend_rows.rows] == ["failure"]
    assert spend_rows.failure_errors == [("400", "HTTPException")]
    _, _, streamed_tokens, streamed_cost = spend_rows.rows[0]
    assert streamed_tokens > 0
    assert streamed_cost > 0


class _PricedChatProvider(litellm.CustomLLM):
    def __init__(self) -> None:
        super().__init__()
        self.closed: Final = asyncio.Event()

    async def astreaming(self, *args: object, **kwargs: object) -> AsyncIterator[GenericStreamingChunk]:
        try:
            for text in ("Call ", "212-", "555-", "0187"):
                yield {
                    "text": text,
                    "is_finished": False,
                    "finish_reason": None,
                    "usage": None,
                    "index": 0,
                    "tool_use": None,
                }
            yield {
                "text": "",
                "is_finished": True,
                "finish_reason": "stop",
                "usage": {"prompt_tokens": 40, "completion_tokens": 300, "total_tokens": 340},
                "index": 0,
                "tool_use": None,
            }
        finally:
            self.closed.set()


async def _priced_chat_stream(
    monkeypatch: pytest.MonkeyPatch,
    provider: _PricedChatProvider,
    callbacks: list[CustomLogger],
    drained_on_disconnect: bool,
    request_metadata: Mapping[str, object] = MappingProxyType({}),
    parent_otel_span: Span | None = None,
    logs_its_request: bool = False,
) -> AsyncIterator[object]:
    from litellm.proxy import common_request_processing, proxy_server

    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": "priced", "custom_handler": provider}])
    monkeypatch.setattr(litellm, "callbacks", callbacks)
    if drained_on_disconnect:
        monkeypatch.setattr(
            common_request_processing, "CHAT_COMPLETIONS_DISCONNECT_DRAIN_PROVIDERS", frozenset({"priced"})
        )
    metadata: Final[dict[str, object]] = {"requester_ip_address": "127.0.0.1", **request_metadata}
    messages: Final[list[dict[str, object]]] = [{"role": "user", "content": "Repeat my phone number"}]
    logged_request: Final[dict[str, object]] = (
        {
            "proxy_server_request": {
                "url": "http://localhost/chat/completions",
                "method": "POST",
                "headers": {},
                "body": {"model": "priced/m", "messages": messages, "stream": True},
            }
        }
        if logs_its_request
        else {}
    )
    response: Final = await litellm.acompletion(
        model="priced/m",
        messages=messages,
        stream=True,
        input_cost_per_token=1e-6,
        output_cost_per_token=4e-6,
        metadata=metadata,
        **logged_request,
    )

    async def client_gone() -> dict[str, str]:
        return {"type": "http.disconnect"}

    return proxy_server.async_data_generator(
        response,
        UserAPIKeyAuth(api_key="<API_KEY>", request_route="/chat/completions", parent_otel_span=parent_otel_span),
        {"model": "priced/m", "metadata": metadata, "litellm_logging_obj": response.logging_obj, **logged_request},
        Request({"type": "http", "method": "POST", "path": "/chat/completions", "headers": []}, client_gone),
    )


@pytest.mark.asyncio
async def test_chat_stream_a_callback_blocks_after_its_last_chunk_is_billed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockingAtTheEnd(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

    spend_rows: Final = _SpendRows()
    relayed: Final = await _priced_chat_stream(
        monkeypatch, _PricedChatProvider(), [BlockingAtTheEnd(), spend_rows], drained_on_disconnect=False
    )
    await _read_all(relayed)
    await _eventually(lambda: len(spend_rows.rows) == 2)

    assert sorted(row[0] for row in spend_rows.rows) == ["failure", "success"]
    billed: Final = {status: cost for status, _, _, cost in spend_rows.rows}
    assert billed["success"] > 0
    assert billed["failure"] == 0


@pytest.mark.asyncio
async def test_chat_stream_a_guardrail_blocks_after_its_last_chunk_keeps_its_success_row_billed_while_it_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_log_masking: Final = asyncio.Event()
    success_log_released: Final = asyncio.Event()

    class PiiBlockAtTheEnd(CustomGuardrail):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER")

        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            if not success_log_masking.is_set():
                success_log_masking.set()
                await success_log_released.wait()
            return kwargs, result

    spend_rows: Final = _SpendRows()
    relayed: Final = await _priced_chat_stream(
        monkeypatch, _PricedChatProvider(), [PiiBlockAtTheEnd(), spend_rows], drained_on_disconnect=False
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    await asyncio.wait_for(success_log_masking.wait(), timeout=10)
    await asyncio.wait((client,), timeout=1)
    success_log_released.set()
    await client
    await _eventually(lambda: len(spend_rows.rows) == 2)

    assert sorted(row[0] for row in spend_rows.rows) == ["failure", "success"]
    billed: Final = {status: cost for status, _, _, cost in spend_rows.rows}
    assert billed["success"] > 0
    assert billed["failure"] == 0


@pytest.mark.asyncio
async def test_chat_stream_a_callback_crashes_after_its_last_chunk_answers_the_error_without_waiting_for_its_success_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_log_started: Final = asyncio.Event()
    success_log_released: Final = asyncio.Event()
    failure_hook_ran: Final = asyncio.Event()

    class CrashingAfterTheLastChunk(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise ValueError("callback crashed after the last chunk")

        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            failure_hook_ran.set()

    class SlowSuccessLog(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            success_log_started.set()
            await success_log_released.wait()

    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [CrashingAfterTheLastChunk(), SlowSuccessLog()],
        drained_on_disconnect=False,
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    try:
        await asyncio.wait_for(success_log_started.wait(), timeout=10)
        frames: Final = await asyncio.wait_for(client, timeout=5)
    finally:
        success_log_released.set()

    data_frames: Final = [frame for frame in frames if frame != "data: [DONE]\n\n"]
    assert "error" in json.loads(data_frames[-1].removeprefix("data: "))
    assert failure_hook_ran.is_set()


@pytest.mark.asyncio
async def test_chat_stream_a_callback_crashes_after_its_last_chunk_writes_no_failure_row_before_its_billed_success_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    success_log_started: Final = asyncio.Event()
    success_log_released: Final = asyncio.Event()
    SpendRow: TypeAlias = tuple[str, str, float]
    logged_call_ids: Final[list[str]] = []

    class CrashingAfterTheLastChunk(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise ValueError("callback crashed after the last chunk")

    class SpendLogWriter:
        def __init__(self) -> None:
            self.rows: Final[list[SpendRow]] = []

        def record(
            self, response_cost: float, kwargs: dict, response_obj: object, start: datetime, end: datetime
        ) -> None:
            payload: Final = get_logging_payload(
                kwargs=kwargs, response_obj=response_obj, start_time=start, end_time=end
            )
            self.rows.append((payload["status"], payload["request_id"], response_cost))

        async def update_database(
            self,
            response_cost: float,
            kwargs: dict,
            completion_response: object,
            start_time: datetime,
            end_time: datetime,
            **_: object,
        ) -> bool:
            self.record(response_cost, kwargs, completion_response, start_time, end_time)
            return True

    writer: Final = SpendLogWriter()

    class HeldSuccessRow(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict, response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            success_log_started.set()
            await success_log_released.wait()
            logged_call_ids.append(kwargs["litellm_call_id"])
            writer.record(kwargs["response_cost"], kwargs, response_obj, start_time, end_time)

    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [CrashingAfterTheLastChunk(), HeldSuccessRow(), ProxyDBLogger(spend_writer=lambda: writer)],
        drained_on_disconnect=False,
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    try:
        await asyncio.wait_for(success_log_started.wait(), timeout=10)
        frames: Final = await asyncio.wait_for(client, timeout=5)
        rows_while_the_success_log_is_held: Final = list(writer.rows)
    finally:
        success_log_released.set()
    await _eventually(lambda: len(writer.rows) == 2)

    first_frame: Final = frames[0]
    assert isinstance(first_frame, bytes)
    streamed_id: Final = json.loads(first_frame.removeprefix(b"data: "))["id"]
    data_frames: Final = [frame for frame in frames if frame != "data: [DONE]\n\n"]
    assert "error" in json.loads(data_frames[-1].removeprefix("data: "))
    assert rows_while_the_success_log_is_held == []
    assert writer.rows == [("success", streamed_id, pytest.approx(0.00124)), ("failure", *logged_call_ids, 0.0)]


class _SpendRowFailureHook(CustomLogger):
    failure_hook_waits_for_stream_success_log: ClassVar[bool] = True

    def __init__(self, success_log_done: asyncio.Event) -> None:
        super().__init__()
        self.success_log_done: Final = success_log_done
        self.ran_after_the_success_log: Final[list[bool]] = []

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.ran_after_the_success_log.append(self.success_log_done.is_set())


def _logging_obj_with_a_success_log_held_until(
    success_log_done: asyncio.Event, call_type: str = "anthropic_messages"
) -> Logging:
    logging_obj: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Repeat my phone number"}],
        stream=True,
        call_type=call_type,
        start_time=datetime(2026, 1, 1),
        litellm_call_id="held-success-log",
        function_id="held-success-log",
    )
    logging_obj.track_stream_success_log(asyncio.ensure_future(success_log_done.wait()))
    return logging_obj


@pytest.mark.asyncio
async def test_shutdown_still_logs_a_failure_whose_streams_success_log_the_logging_worker_drops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.litellm_core_utils.litellm_logging import enqueue_tracked_stream_success_log
    from litellm.litellm_core_utils.logging_worker import LoggingWorker
    from litellm.proxy import proxy_server
    from litellm.proxy.shutdown.graceful_shutdown_manager import GracefulShutdownManager
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setenv("GRACEFUL_SHUTDOWN_TIMEOUT", "10.5")
    worker: Final = LoggingWorker(concurrency=1)
    success_log_done: Final = asyncio.Event()
    spend_row_hook: Final = _SpendRowFailureHook(success_log_done)
    monkeypatch.setattr(litellm, "callbacks", [spend_row_hook])
    logging_obj: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Repeat my phone number"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="dropped-success-log",
        function_id="dropped-success-log",
    )
    worker.ensure_initialized_and_enqueue(async_coroutine=asyncio.Event().wait())
    enqueue_tracked_stream_success_log(worker, logging_obj, success_log_done.wait())
    await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
        request_data={"model": "claude-sonnet-4-5", "litellm_logging_obj": logging_obj},
        original_exception=ValueError("callback crashed after the last event"),
        user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
    )

    async def nothing_to_flush() -> None:
        return None

    GracefulShutdownManager.start_shutdown(clock=lambda: 100.0)
    try:
        await proxy_server._flush_spend_around_logging_drain_on_shutdown(  # pyright: ignore[reportPrivateUsage]  # the shutdown sequence under test
            nothing_to_flush, flush_rust=nothing_to_flush, worker=worker, clock=lambda: 100.0
        )
    finally:
        GracefulShutdownManager.reset()

    assert spend_row_hook.ran_after_the_success_log == [False]
    assert worker.pending_count == 0


@pytest.mark.asyncio
async def test_a_charged_failure_behind_a_streams_success_log_sends_one_spend_tracked_alert_once_that_log_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging
    from litellm.responses.streaming_iterator import drain_logging_tasks

    success_log_done: Final = asyncio.Event()
    spend_row_hook: Final = _SpendRowFailureHook(success_log_done)
    monkeypatch.setattr(litellm, "callbacks", [CustomLogger(), spend_row_hook])
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging.slack_alerting_instance.update_values(alerting=["webhook"])
    alerted_after_the_success_log: Final[list[bool]] = []
    sent_webhooks: Final = AsyncMock(
        side_effect=lambda **_: alerted_after_the_success_log.append(success_log_done.is_set()) or True
    )
    monkeypatch.setattr(proxy_logging.slack_alerting_instance, "send_webhook_alert", sent_webhooks)
    logging_obj: Final = _logging_obj_with_a_success_log_held_until(success_log_done, call_type="acompletion")
    logging_obj.model_call_details["standard_logging_object"] = {
        "id": "held-success-log",
        "model": "openai/gpt-test",
        "model_id": "dep-chat",
        "custom_llm_provider": "openai",
        "status": "failure",
        "cost_finalized": True,
        "response_cost": 0.4,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }

    try:
        await proxy_logging.post_call_failure_hook(
            request_data={"litellm_logging_obj": logging_obj, "model": "chat-group", "metadata": {}},
            original_exception=GuardrailRaisedException(guardrail_name="output-check", message="blocked the answer"),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", key_alias="key-alias", end_user_id="end-user-1"),
        )
        await drain_logging_tasks()
        alerts_while_the_success_log_is_held: Final = list(alerted_after_the_success_log)
    finally:
        success_log_done.set()
    await _eventually(lambda: bool(spend_row_hook.ran_after_the_success_log))
    await drain_logging_tasks()

    sent_events: Final = [call.kwargs["webhook_event"] for call in sent_webhooks.await_args_list]
    assert alerts_while_the_success_log_is_held == []
    assert [(event.customer_id, event.spend, event.event) for event in sent_events] == [
        ("end-user-1", 0.4, "spend_tracked")
    ]
    assert alerted_after_the_success_log == [True]


class _SpendRowMetadataRecorder(_SpendRowFailureHook):
    def __init__(self, success_log_done: asyncio.Event) -> None:
        super().__init__(success_log_done)
        self.spend_logs_metadata: tuple[object, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        metadata: Final = request_data.get("metadata")
        self.spend_logs_metadata = (
            *self.spend_logs_metadata,
            metadata.get("spend_logs_metadata") if isinstance(metadata, dict) else None,
        )
        await super().async_post_call_failure_hook(request_data, original_exception, user_api_key_dict, traceback_str)


@pytest.mark.asyncio
async def test_a_spend_row_hook_deferred_behind_a_streams_success_log_sees_what_the_other_failure_hooks_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging

    rejection: Final = HTTPException(status_code=418, detail="rejected by the tagging hook")

    class TaggingFailureHook(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> HTTPException:
            metadata: Final = request_data["metadata"]
            assert isinstance(metadata, dict)
            metadata["spend_logs_metadata"] = {"tagged_by": "failure hook"}
            return rejection

    success_log_done: Final = asyncio.Event()
    spend_row_hook: Final = _SpendRowMetadataRecorder(success_log_done)
    monkeypatch.setattr(litellm, "callbacks", [TaggingFailureHook(), spend_row_hook])

    try:
        returned: Final = await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
            request_data={
                "model": "claude-sonnet-4-5",
                "metadata": {},
                "litellm_logging_obj": _logging_obj_with_a_success_log_held_until(success_log_done),
            },
            original_exception=ValueError("callback crashed after the last event"),
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        )
    finally:
        success_log_done.set()
    await _eventually(lambda: bool(spend_row_hook.ran_after_the_success_log))

    assert returned is rejection
    assert spend_row_hook.spend_logs_metadata == ({"tagged_by": "failure hook"},)
    assert spend_row_hook.ran_after_the_success_log == [True]


@pytest.mark.asyncio
async def test_a_spend_row_hook_deferred_behind_a_streams_success_log_still_runs_when_the_failure_hooks_are_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging

    hanging_hook_started: Final = asyncio.Event()

    class HangingFailureHook(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            hanging_hook_started.set()
            _ = await asyncio.Event().wait()

    success_log_done: Final = asyncio.Event()
    spend_row_hook: Final = _SpendRowFailureHook(success_log_done)
    monkeypatch.setattr(litellm, "callbacks", [HangingFailureHook(), spend_row_hook])

    failing: Final = asyncio.ensure_future(
        ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
            request_data={
                "model": "claude-sonnet-4-5",
                "litellm_logging_obj": _logging_obj_with_a_success_log_held_until(success_log_done),
            },
            original_exception=ValueError("callback crashed after the last event"),
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        )
    )
    try:
        await asyncio.wait_for(hanging_hook_started.wait(), timeout=5)
        _ = failing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await failing
    finally:
        success_log_done.set()
    await _eventually(lambda: bool(spend_row_hook.ran_after_the_success_log))

    assert spend_row_hook.ran_after_the_success_log == [True]


class _SpendRowBilledRecorder(_SpendRowFailureHook):
    def __init__(self, success_log_done: asyncio.Event) -> None:
        super().__init__(success_log_done)
        self.billed_rows: tuple[tuple[object, float], ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost

        self.billed_rows = (
            *self.billed_rows,
            (request_data.get("standard_logging_object"), failure_row_response_cost(request_data)),
        )
        await super().async_post_call_failure_hook(request_data, original_exception, user_api_key_dict, traceback_str)


async def _fail_while_a_success_log_is_held(
    monkeypatch: pytest.MonkeyPatch,
    failure_hooks: list[object],
    success_logged: Mapping[str, object],
    client_body: Mapping[str, object] = MappingProxyType({}),
    while_the_success_log_runs: Callable[[], None] = lambda: None,
) -> _SpendRowBilledRecorder:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging

    success_log_done: Final = asyncio.Event()
    spend_row_hook: Final = _SpendRowBilledRecorder(success_log_done)
    monkeypatch.setattr(litellm, "callbacks", [*failure_hooks, spend_row_hook])
    logging_obj: Final = _logging_obj_with_a_success_log_held_until(success_log_done)
    try:
        await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
            request_data={**client_body, "model": "claude-sonnet-4-5", "litellm_logging_obj": logging_obj},
            original_exception=ValueError("callback crashed after the last event"),
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        )
    finally:
        while_the_success_log_runs()
        logging_obj.model_call_details.update(success_logged)
        success_log_done.set()
    await _eventually(lambda: bool(spend_row_hook.ran_after_the_success_log))
    return spend_row_hook


@pytest.mark.asyncio
async def test_a_spend_row_hook_deferred_behind_a_streams_success_log_keeps_the_payload_another_failure_hook_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload_set_by_the_hook: Final = {"id": "set-by-the-failure-hook", "status": "failure"}

    class PayloadSettingFailureHook(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            request_data["standard_logging_object"] = payload_set_by_the_hook

    spend_row_hook: Final = await _fail_while_a_success_log_is_held(
        monkeypatch,
        [PayloadSettingFailureHook()],
        {"standard_logging_object": {"id": "msg_success", "status": "success"}},
    )

    assert spend_row_hook.billed_rows == ((payload_set_by_the_hook, 0.0),)


@pytest.mark.asyncio
async def test_a_spend_row_hook_deferred_behind_a_streams_success_log_bills_nothing_the_success_log_billed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_payload: Final = {"id": "msg_success", "status": "success"}

    spend_row_hook: Final = await _fail_while_a_success_log_is_held(
        monkeypatch,
        [],
        {
            "standard_logging_object": success_payload,
            "combined_usage_object": litellm.Usage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
            "response_cost": 0.00039,
        },
    )

    assert spend_row_hook.billed_rows == (({**success_payload, "id": "held-success-log"}, 0.0),)


@pytest.mark.asyncio
async def test_a_v2_spend_row_hook_deferred_behind_a_streams_success_log_sees_its_deployment_and_when_it_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Hook, on
    from litellm.integrations.custom_logger_v2.host import reset_host_for_tests

    class V2SpendRow(CustomLoggerV2):
        failure_hook_waits_for_stream_success_log: ClassVar[bool] = True

        def __init__(self) -> None:
            super().__init__()
            self.calls: tuple[tuple[str | None, float | None], ...] = ()

        @on(Hook.post_call_failure)
        async def post_call_failure(self, view: object, ctx: CallContext[object]) -> None:
            assert ctx.call is not None
            self.calls = (*self.calls, (ctx.call.target.deployment_id, ctx.call.timing.end))

    reset_host_for_tests()
    v2_spend_row: Final = V2SpendRow()
    failed_at: Final = datetime(2026, 7, 15, 10, 17, tzinfo=timezone.utc)
    try:
        with _wall_clock_frozen_at(failed_at) as clock:
            _ = await _fail_while_a_success_log_is_held(
                monkeypatch,
                [v2_spend_row],
                {"standard_logging_object": {"id": "msg_success", "status": "success", "model_id": "claude-deployment"}},
                while_the_success_log_runs=lambda: clock.shift(timedelta(seconds=30)),
            )
            await _eventually(lambda: bool(v2_spend_row.calls))
    finally:
        reset_host_for_tests()

    assert v2_spend_row.calls == (("claude-deployment", failed_at.timestamp()),)


@pytest.mark.asyncio
async def test_a_v2_failure_hook_sees_when_the_call_ended_whatever_the_client_body_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Hook, on
    from litellm.integrations.custom_logger_v2.host import reset_host_for_tests
    from litellm.proxy.utils import FAILURE_ROW_END_TIME_KEY, ProxyLogging

    class V2FailureHook(CustomLoggerV2):
        def __init__(self) -> None:
            super().__init__()
            self.ends: tuple[float | None, ...] = ()

        @on(Hook.post_call_failure)
        async def post_call_failure(self, view: object, ctx: CallContext[object]) -> None:
            assert ctx.call is not None
            self.ends = (*self.ends, ctx.call.timing.end)

    call_ended: Final = datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc)
    logging_obj: Final = Logging(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "Reply with ok"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id="failed-call",
        function_id="failed-call",
    )
    logging_obj.model_call_details["end_time"] = call_ended
    v2_failure_hook: Final = V2FailureHook()
    monkeypatch.setattr(litellm, "callbacks", [v2_failure_hook])
    reset_host_for_tests()
    try:
        await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
            request_data={
                FAILURE_ROW_END_TIME_KEY: 1700000000,
                "model": "gpt-5-mini",
                "litellm_logging_obj": logging_obj,
            },
            original_exception=ValueError("no deployment for gpt-5-mini"),
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/chat/completions"),
        )
        await _eventually(lambda: bool(v2_failure_hook.ends))
    finally:
        reset_host_for_tests()

    assert v2_failure_hook.ends == (call_ended.timestamp(),)


@pytest.mark.asyncio
async def test_a_failure_hook_deferred_behind_a_streams_success_log_sees_the_clients_own_end_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client_times: Final = MappingProxyType({"end_time": "2020-01-01T00:00:01+00:00"})

    class BodyReadingFailureHook(CustomLogger):
        failure_hook_waits_for_stream_success_log: ClassVar[bool] = True

        def __init__(self) -> None:
            super().__init__()
            self.seen: tuple[Mapping[str, object], ...] = ()

        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            self.seen = (*self.seen, {key: request_data.get(key) for key in client_times})

    body_reader: Final = BodyReadingFailureHook()
    _ = await _fail_while_a_success_log_is_held(
        monkeypatch,
        [body_reader],
        {"standard_logging_object": {"id": "msg_success", "status": "success", "startTime": 1767225600.0}},
        client_body=client_times,
    )
    await _eventually(lambda: bool(body_reader.seen))

    assert body_reader.seen == (client_times,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "failure"),
    [
        pytest.param("anthropic_messages", ValueError("callback crashed after the last event"), id="callback-error"),
        pytest.param("pass_through_endpoint", HTTPException(status_code=429, detail="rate limited"), id="proxy-only"),
    ],
)
async def test_a_failure_while_a_streams_success_log_runs_retires_its_baseline_cache_estimate_only_after_that_log(
    monkeypatch: pytest.MonkeyPatch, call_type: str, failure: Exception
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.hooks.autorouter_baseline_cache import (
        AutoRouterBaselineCache,
        BaselineCacheContext,
        CapturedBaselineObservation,
    )
    from litellm.proxy.spend_tracking.baseline_accounting import BaselineObservation
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.router import LiteLLM_Params

    success_log_done: Final = asyncio.Event()
    spend_row_hook: Final = _SpendRowFailureHook(success_log_done)
    monkeypatch.setattr(litellm, "callbacks", [spend_row_hook])
    logging_obj: Final = _logging_obj_with_a_success_log_held_until(success_log_done, call_type)
    logging_obj.baseline_cache_context = BaselineCacheContext(
        AutoRouterBaselineCache(prisma_client=None, router=lambda: None, clock=lambda: 200.0),
        CapturedBaselineObservation(
            scope="autorouter",
            api_key="hashed-key",
            session_id="session",
            router_name="auto",
            baseline_model="claude-opus-4-5",
            model="claude-sonnet-4-5",
            prices=None,
            observation=BaselineObservation(
                request_id="held-success-log",
                started_at=100.0,
                available_at=100.0,
                outcome="uncertain",
                baseline_equivalent=False,
                reason="incomplete_response",
            ),
        ),
        LiteLLM_Params(model="anthropic/claude-opus-4-5"),
        "baseline",
    )

    try:
        await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
            request_data={"model": "claude-sonnet-4-5", "litellm_logging_obj": logging_obj},
            original_exception=failure,
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        )
        await asyncio.sleep(0.1)
        retired_while_the_success_log_runs: Final = logging_obj.baseline_cache_context.invalidated
    finally:
        success_log_done.set()
    await _eventually(lambda: bool(spend_row_hook.ran_after_the_success_log))

    assert retired_while_the_success_log_runs is None
    assert logging_obj.baseline_cache_context.invalidated == "failed_request"
    assert logging_obj.baseline_observation is not None
    assert logging_obj.baseline_observation.observation.reason == "failed_request"
    assert spend_row_hook.ran_after_the_success_log == [True]


@pytest.mark.asyncio
async def test_chat_stream_a_callback_rejects_after_its_last_chunk_answers_before_its_success_log_and_logs_after_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_log_started: Final = asyncio.Event()
    success_log_released: Final = asyncio.Event()
    failure_hook_ran: Final = asyncio.Event()

    class RejectingAfterTheLastChunk(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            failure_hook_ran.set()

    class SlowSuccessLog(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            success_log_started.set()
            await success_log_released.wait()

    class SpendRowsByRequest(_SpendRows):
        def __init__(self) -> None:
            super().__init__()
            self.request_ids: Final[list[str]] = []

        def _row(self, status: str, kwargs: dict) -> tuple[str, int, int, float]:
            self.request_ids.append(kwargs["litellm_call_id"])
            return super()._row(status, kwargs)

    spend_rows: Final = SpendRowsByRequest()
    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [RejectingAfterTheLastChunk(), SlowSuccessLog(), spend_rows],
        drained_on_disconnect=False,
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    try:
        await asyncio.wait_for(success_log_started.wait(), timeout=10)
        frames: Final = await asyncio.wait_for(client, timeout=5)
        failure_hook_ran_while_the_success_log_is_held: Final = failure_hook_ran.is_set()
        await asyncio.sleep(0.2)
        rows_while_the_success_log_is_held: Final = list(spend_rows.rows)
    finally:
        success_log_released.set()
    await _eventually(lambda: len(spend_rows.rows) == 2)

    data_frames: Final = [frame for frame in frames if frame != "data: [DONE]\n\n"]
    assert json.loads(data_frames[-1].removeprefix("data: "))["error"]["code"] == "400"
    assert failure_hook_ran_while_the_success_log_is_held
    assert all(row[0] != "failure" for row in rows_while_the_success_log_is_held)
    assert [row[0] for row in spend_rows.rows] == ["success", "failure"]
    assert len(set(spend_rows.request_ids)) == 1
    billed: Final = {status: cost for status, _, _, cost in spend_rows.rows}
    assert billed["success"] > 0
    assert billed["failure"] == 0


def _violation() -> Exception:
    return HTTPException(status_code=400, detail={"error": "Violated content safety policy"})


def _crash() -> Exception:
    return RuntimeError("callback crashed after the last chunk")


class _FailingAfterTheLastChunk(CustomLogger):
    def __init__(self, failure: Callable[[], Exception], after: asyncio.Event | None) -> None:
        super().__init__()
        self.failure: Final = failure
        self.after: Final = after

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
    ) -> AsyncIterator[object]:
        async for chunk in response:
            yield chunk
        if self.after is not None:
            await self.after.wait()
        raise self.failure()


class _SuccessLogged(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = asyncio.Event()
        self.call_ids: Final[list[object]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.call_ids.append(kwargs.get("litellm_call_id"))
        self.logged.set()


async def _spend_logs_of_a_chat_stream_a_callback_failed_after(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], Exception], success_log_held: bool
) -> list[object]:
    from litellm.proxy import proxy_server
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import PrismaClient
    from litellm.responses.streaming_iterator import drain_logging_tasks
    from tests.unit.proxy.db.test_db_spend_update_writer import (
        _by_role,
        _SuccessLogGate,
        _tool_usage_prisma,
        _with_only_these_callbacks,
    )

    _with_only_these_callbacks(monkeypatch, [])
    writer: Final = DBSpendUpdateWriter()
    prisma: Final = _tool_usage_prisma()
    prisma.get_request_status.side_effect = functools.partial(PrismaClient.get_request_status, prisma)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(proxy_server, "general_settings", {"use_spend_logs_ledger": False})
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "db_spend_update_writer", writer)
    gate: Final = _SuccessLogGate(success_log_held)
    success_logged: Final = _SuccessLogged()
    failing: Final = _FailingAfterTheLastChunk(failure, after=None if success_log_held else success_logged.logged)
    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [failing, gate, ProxyDBLogger(spend_writer=lambda: writer), success_logged],
        drained_on_disconnect=False,
        request_metadata={"user_api_key": "<API_KEY>"},
    )
    try:
        frames: Final = await asyncio.wait_for(_read_all(relayed), timeout=10)
    finally:
        gate.released.set()
    await _eventually(lambda: len(prisma.spend_log_transactions) == 2)
    await drain_logging_tasks()
    first_frame: Final = frames[0]
    assert isinstance(first_frame, bytes)
    streamed_id: Final = json.loads(first_frame.removeprefix(b"data: "))["id"]
    roles: Final = {
        **{row["session_id"]: "<session id>" for row in prisma.spend_log_transactions},
        streamed_id: "<response id>",
        **{call_id: "<call id>" for call_id in success_logged.call_ids if isinstance(call_id, str)},
    }
    return [_by_role(row, roles) for row in prisma.spend_log_transactions]


_LOGGED_ROWS: Final = TypeAdapter(list[Mapping[str, object]])


@pytest.mark.parametrize("failure", [_violation, _crash], ids=["refused", "crashed"])
@pytest.mark.asyncio
async def test_chat_stream_a_callback_rejects_after_its_last_chunk_writes_its_failure_row_beside_its_billed_success_row(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], Exception]
) -> None:
    rows_while_the_success_log_runs: Final = await _spend_logs_of_a_chat_stream_a_callback_failed_after(
        monkeypatch, failure, success_log_held=True
    )
    rows_after_the_success_log: Final = await _spend_logs_of_a_chat_stream_a_callback_failed_after(
        monkeypatch, failure, success_log_held=False
    )

    assert rows_while_the_success_log_runs == rows_after_the_success_log
    logged: Final = _LOGGED_ROWS.validate_python(rows_after_the_success_log)
    assert sorted((row["request_id"], row["status"], row["spend"]) for row in logged) == [
        ("<call id>", "failure", 0.0),
        ("<response id>", "success", pytest.approx(0.00124)),
    ]


async def _spans_of_a_chat_stream_a_callback_failed_after(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], Exception], success_log_held: bool
) -> list[str]:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from litellm.integrations.opentelemetry import OpenTelemetry
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
    from litellm.responses.streaming_iterator import drain_logging_tasks
    from tests.unit.proxy.db.test_db_spend_update_writer import _SuccessLogGate, _with_only_these_callbacks

    _with_only_these_callbacks(monkeypatch, [])
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    gate: Final = _SuccessLogGate(success_log_held)
    success_logged: Final = _SuccessLogged()
    failing: Final = _FailingAfterTheLastChunk(failure, after=None if success_log_held else success_logged.logged)
    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [failing, gate, OpenTelemetry(tracer_provider=provider), success_logged],
        drained_on_disconnect=False,
        request_metadata={
            "standard_logging_guardrail_information": [
                {
                    "guardrail_name": "pii",
                    "guardrail_mode": "post_call",
                    "guardrail_response": "blocked",
                    "start_time": 1.0,
                    "end_time": 2.0,
                }
            ]
        },
        parent_otel_span=provider.get_tracer(__name__).start_span("Received Proxy Server Request"),
    )
    try:
        _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
    finally:
        gate.released.set()
    await asyncio.wait_for(success_logged.logged.wait(), timeout=10)
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()
    return sorted(span.name for span in exporter.get_finished_spans())


@pytest.mark.parametrize("failure", [_violation, _crash], ids=["refused", "crashed"])
@pytest.mark.asyncio
async def test_chat_stream_a_callback_rejects_after_its_last_chunk_emits_each_span_once_while_its_success_log_runs(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], Exception]
) -> None:
    spans_while_the_success_log_runs: Final = await _spans_of_a_chat_stream_a_callback_failed_after(
        monkeypatch, failure, success_log_held=True
    )
    spans_after_the_success_log: Final = await _spans_of_a_chat_stream_a_callback_failed_after(
        monkeypatch, failure, success_log_held=False
    )

    assert spans_while_the_success_log_runs == spans_after_the_success_log
    assert spans_after_the_success_log.count("guardrail") == 1


@pytest.mark.asyncio
async def test_chat_stream_a_callback_rejects_after_its_last_chunk_masks_each_log_once_while_its_success_log_is_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    success_log_masking: Final = asyncio.Event()
    success_log_released: Final = asyncio.Event()
    failure_logged: Final = asyncio.Event()

    class RejectingAfterTheLastChunk(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
            raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

        async def async_log_failure_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            failure_logged.set()

    class LogMasking(CustomGuardrail):
        def __init__(self) -> None:
            super().__init__(guardrail_name="log-masking", event_hook=GuardrailEventHooks.logging_only, default_on=True)
            self.masked_logs: Final[list[str]] = []

        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            self.masked_logs.append("failure" if result is None else "success")
            if result is not None:
                success_log_masking.set()
                await success_log_released.wait()
            return kwargs, result

    masking: Final = LogMasking()
    relayed: Final = await _priced_chat_stream(
        monkeypatch, _PricedChatProvider(), [RejectingAfterTheLastChunk(), masking], drained_on_disconnect=False
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    try:
        await asyncio.wait_for(success_log_masking.wait(), timeout=10)
        await asyncio.wait_for(client, timeout=5)
    finally:
        success_log_released.set()
    await asyncio.wait_for(failure_logged.wait(), timeout=10)

    assert sorted(masking.masked_logs) == ["failure", "success"]


class _MaskingLoggedPromptsInPlace(CustomGuardrail):
    def __init__(self, success_log_held: bool) -> None:
        super().__init__(guardrail_name="mask-logs", event_hook=GuardrailEventHooks.logging_only, default_on=True)
        self.success_log_held: Final = success_log_held
        self.released: Final = asyncio.Event()

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        if result is not None and self.success_log_held:
            await self.released.wait()
        messages: Final = kwargs.get("messages")
        for message in messages if isinstance(messages, list) else ():
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                message["content"] = f"[redacted {len(message['content'])} chars]"
        return kwargs, result


async def _logged_requests_of_a_masked_chat_stream_a_callback_crashed_after(
    monkeypatch: pytest.MonkeyPatch, success_log_held: bool
) -> Mapping[object, object]:
    from litellm.proxy import proxy_server
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import PrismaClient
    from litellm.responses.streaming_iterator import drain_logging_tasks
    from tests.unit.proxy.db.test_db_spend_update_writer import _tool_usage_prisma, _with_only_these_callbacks

    _with_only_these_callbacks(monkeypatch, [])
    writer: Final = DBSpendUpdateWriter()
    prisma: Final = _tool_usage_prisma()
    prisma.get_request_status.side_effect = functools.partial(PrismaClient.get_request_status, prisma)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    monkeypatch.setattr(proxy_server, "disable_spend_logs", False)
    monkeypatch.setattr(
        proxy_server, "general_settings", {"use_spend_logs_ledger": False, "store_prompts_in_spend_logs": True}
    )
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "db_spend_update_writer", writer)
    masking: Final = _MaskingLoggedPromptsInPlace(success_log_held)
    success_logged: Final = _SuccessLogged()
    failing: Final = _FailingAfterTheLastChunk(_crash, after=None if success_log_held else success_logged.logged)
    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [failing, masking, ProxyDBLogger(spend_writer=lambda: writer), success_logged],
        drained_on_disconnect=False,
        request_metadata={"user_api_key": "<API_KEY>"},
        logs_its_request=True,
    )
    try:
        _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
        success_logged_before_the_failure_row: Final = success_logged.logged.is_set()
    finally:
        masking.released.set()
    await _eventually(lambda: len(prisma.spend_log_transactions) == 2)
    await drain_logging_tasks()

    assert success_logged_before_the_failure_row is not success_log_held
    rows: Final = _LOGGED_ROWS.validate_python(prisma.spend_log_transactions)
    return {row["status"]: json.loads(str(row["proxy_server_request"])) for row in rows}


@pytest.mark.parametrize(
    "success_log_held", [pytest.param(True, id="success-log-held"), pytest.param(False, id="success-logged")]
)
@pytest.mark.asyncio
async def test_a_masked_chat_stream_a_callback_crashes_after_stores_its_success_rows_masked_request_on_its_failure_row(
    monkeypatch: pytest.MonkeyPatch, success_log_held: bool
) -> None:
    logged: Final = await _logged_requests_of_a_masked_chat_stream_a_callback_crashed_after(
        monkeypatch, success_log_held
    )

    assert "Repeat my phone number" not in json.dumps(logged["success"])
    assert logged["failure"] == logged["success"]


@pytest.mark.asyncio
async def test_drained_chat_stream_blocked_partway_logs_only_its_failure_when_the_client_disconnects_while_it_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
                raise HTTPException(status_code=400, detail={"error": "Violated content safety policy"})

    failure_started: Final = asyncio.Event()
    failure_released: Final = asyncio.Event()

    class SlowSpendRows(_SpendRows):
        async def async_log_failure_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            failure_started.set()
            await failure_released.wait()
            await super().async_log_failure_event(kwargs, response_obj, start_time, end_time)

    provider: Final = _PricedChatProvider()
    spend_rows: Final = SlowSpendRows()
    relayed: Final = await _priced_chat_stream(
        monkeypatch, provider, [BlockingHook(), spend_rows], drained_on_disconnect=True
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    await asyncio.wait_for(failure_started.wait(), timeout=10)
    client.cancel()
    with pytest.raises(asyncio.CancelledError):
        await client
    failure_released.set()
    await _eventually(lambda: any(row[0] == "failure" for row in spend_rows.rows))
    await _eventually(provider.closed.is_set)
    await asyncio.sleep(0.2)

    assert [row[0] for row in spend_rows.rows] == ["failure"]
    assert spend_rows.failure_errors == [("400", "HTTPException")]


@pytest.mark.asyncio
async def test_refused_chat_stream_bills_its_failure_once_when_the_client_disconnects_before_the_refusal_is_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from litellm.constants import TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    from litellm.litellm_core_utils.token_counter import offload_token_count

    refusal_raised: Final = asyncio.Event()

    class WithholdingRefusal(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for _ in response:
                pass
            refusal_raised.set()
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
            yield

    reservation_settled_before_the_failure_report: Final[list[bool]] = []

    class FailureHookRecorder(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            reservation_settled_before_the_failure_report.append(
                user_api_key_dict.budget_reservation.get("finalized") is True
            )

    monkeypatch.setattr(litellm, "callbacks", [WithholdingRefusal(), FailureHookRecorder()])
    spend_rows: Final = _SpendRows()
    relayed: Final = _relayed_chat_stream(
        _deferred_chat_stream_logging_obj(spend_rows),
        UserAPIKeyAuth(
            api_key="<API_KEY>",
            request_route="/chat/completions",
            budget_reservation={"reserved_cost": 0.01, "input_cost": 0.0001, "entries": []},
        ),
    )
    counting_released: Final = threading.Event()
    counts_in_flight: Final = [
        asyncio.ensure_future(offload_token_count(counting_released.wait)())
        for _ in range(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
    ]
    try:
        client: Final = asyncio.ensure_future(_read_all(relayed))
        await asyncio.wait_for(refusal_raised.wait(), timeout=10)
        await asyncio.sleep(0.1)
        client.cancel()
        with pytest.raises(asyncio.CancelledError):
            await client
    finally:
        counting_released.set()
        await asyncio.gather(*counts_in_flight)
    await _eventually(lambda: bool(spend_rows.rows and reservation_settled_before_the_failure_report))

    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]
    assert spend_rows.failure_errors == [("400", "BlockedPiiEntityError")]
    assert reservation_settled_before_the_failure_report == [False]


@pytest.mark.asyncio
async def test_refused_messages_stream_still_logs_its_masked_failure_when_one_log_masking_guardrail_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    class RefusingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for _ in response:
                pass
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
            yield

    masked_by: Final[list[str | None]] = []

    class UnreachableLogMasking(CustomGuardrail):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            raise ConnectionError("masking service unreachable")

    class LogMasking(CustomGuardrail):
        async def async_logging_hook(
            self, kwargs: dict[str, object], result: object, call_type: str
        ) -> tuple[dict[str, object], object]:
            masked_by.append(self.guardrail_name)
            return kwargs, result

    monkeypatch.setattr(litellm, "callbacks", [RefusingHook()])
    monkeypatch.setattr(
        litellm,
        "_async_failure_callback",
        [
            UnreachableLogMasking(
                guardrail_name="unreachable-masking", event_hook=GuardrailEventHooks.logging_only, default_on=True
            ),
            LogMasking(guardrail_name="log-masking", event_hook=GuardrailEventHooks.logging_only, default_on=True),
        ],
    )
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)

    async def run_parked(parked: Awaitable[None]) -> None:
        await parked

    logging_obj._on_deferred_stream_complete = run_parked

    async def provider() -> AsyncIterator[bytes]:
        for frame in _native_messages_sse(input_tokens=30, output_tokens=20):
            yield frame

    relayed: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=provider(),
        user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        request_data={"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj},
        proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
    )
    _ = [chunk async for chunk in relayed]
    for _ in range(100):
        if spend_rows.rows:
            break
        await asyncio.sleep(0.05)

    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]
    assert spend_rows.rows[0][3] > 0
    assert masked_by == ["log-masking"]


@pytest.mark.asyncio
@pytest.mark.parametrize("served_as", ["rust_bridge_byte_stream", "rust_bridge_public_stream"])
async def test_refused_messages_stream_closes_the_provider_stream_still_sending(monkeypatch, served_as):
    rows, provider_closed = await asyncio.wait_for(
        _bridged_stream_refused_after(monkeypatch, frames_read=4, provider_holds_after=4, served_as=served_as),
        timeout=10,
    )

    assert provider_closed
    assert [row[:2] for row in rows] == [("failure", 30)]
    assert rows[0][3] > 0


@pytest.mark.asyncio
async def test_refused_rust_bridged_messages_stream_still_bills_its_failure_when_closing_the_provider_stream_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, provider_closed = await asyncio.wait_for(
        _bridged_stream_refused_after(
            monkeypatch,
            frames_read=4,
            provider_holds_after=4,
            served_as="rust_bridge_byte_stream",
            provider_close_error=ConnectionResetError("provider reset the connection"),
        ),
        timeout=10,
    )

    assert provider_closed
    assert [row[:2] for row in rows] == [("failure", 30)]
    assert rows[0][3] > 0


_BRIDGED_PROMPT: Final = "Repeat my phone number back to me digit by digit so I can check that you heard it right"


def _responses_sse(event: Mapping[str, object]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


async def _openai_responses_stream_that_holds_after_its_text() -> AsyncIterator[bytes]:
    yield _responses_sse(
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_bridged",
                "object": "response",
                "created_at": 1700000000.0,
                "model": "gpt-4o-mini",
                "status": "in_progress",
                "output": [],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        }
    )
    yield _responses_sse(
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {"id": "msg_bridged", "type": "message", "role": "assistant", "status": "in_progress", "content": []},
        }
    )
    yield _responses_sse(
        {
            "type": "response.content_part.added",
            "sequence_number": 2,
            "item_id": "msg_bridged",
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        }
    )
    for sequence_number, text in enumerate(("Call ", "212-", "555-", "0187"), start=3):
        yield _responses_sse(
            {
                "type": "response.output_text.delta",
                "sequence_number": sequence_number,
                "item_id": "msg_bridged",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            }
        )
    await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_hangs_up", [pytest.param(False, id="read-to-end"), pytest.param(True, id="hang-up")])
@pytest.mark.parametrize(
    "response_cache_on", [pytest.param(False, id="no-response-cache"), pytest.param(True, id="response-cache")]
)
async def test_refused_messages_stream_bridged_to_the_responses_api_bills_its_prompt_on_the_failure_row(
    monkeypatch: pytest.MonkeyPatch,
    response_cache_on: bool,
    client_hangs_up: bool,
) -> None:
    import threading

    import httpx

    from litellm.caching.caching import DualCache
    from litellm.caching.caching_handler import LLMCachingHandler
    from litellm.constants import TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    from litellm.litellm_core_utils.token_counter import offload_token_count
    from litellm.llms.anthropic.messages.native import handler
    from litellm.llms.anthropic.messages.native.response_cache import AnthropicMessagesStreamCacheWriter
    from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import AnthropicResponsesStreamWrapper
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    refusal_raised: Final = asyncio.Event()

    class RefusingAfterTheText(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for frame in response:
                yield frame
                if isinstance(frame, bytes) and b"0187" in frame:
                    refusal_raised.set()
                    raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")

    monkeypatch.setattr(litellm, "callbacks", [RefusingAfterTheText()])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = Logging(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": _BRIDGED_PROMPT}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="refused-bridged-stream",
        function_id="refused-bridged-stream",
        dynamic_async_success_callbacks=[spend_rows],
        dynamic_async_failure_callbacks=[spend_rows],
    )
    logging_obj.update_environment_variables(
        model="gpt-4o-mini",
        user="",
        optional_params={},
        litellm_params={"api_base": "", "custom_llm_provider": "openai"},
        custom_llm_provider="openai",
    )
    responses_stream: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=_openai_responses_stream_that_holds_after_its_text()),
        model="gpt-4o-mini",
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": "gpt-4o-mini", "input": _BRIDGED_PROMPT},
        custom_llm_provider="openai",
    )
    provider_sse: Final = AnthropicResponsesStreamWrapper(
        responses_stream=responses_stream, model="gpt-4o-mini", litellm_logging_obj=logging_obj
    ).async_anthropic_sse_wrapper()
    served: Final = (
        AnthropicMessagesStreamCacheWriter(
            stream=provider_sse,
            caching_handler=LLMCachingHandler(
                original_function=handler.anthropic_messages,
                request_kwargs={"model": "gpt-4o-mini"},
                start_time=datetime(2026, 1, 1),
            ),
        )
        if response_cache_on
        else provider_sse
    )
    relayed: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=served,
        user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        request_data={"model": "gpt-4o-mini", "litellm_logging_obj": logging_obj},
        proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    if client_hangs_up:
        counting_released: Final = threading.Event()
        counts_in_flight: Final = [
            asyncio.ensure_future(offload_token_count(counting_released.wait)())
            for _ in range(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
        ]
        try:
            await asyncio.wait_for(refusal_raised.wait(), timeout=10)
            await asyncio.sleep(0.1)
            client.cancel()
            with pytest.raises(asyncio.CancelledError):
                await client
        finally:
            counting_released.set()
            await asyncio.gather(*counts_in_flight)
    else:
        await asyncio.wait_for(client, timeout=10)
    await _eventually(lambda: bool(spend_rows.rows))

    assert [row[0] for row in spend_rows.rows] == ["failure"]
    _, prompt_tokens, completion_tokens, response_cost = spend_rows.rows[0]
    assert prompt_tokens == litellm.token_counter(
        model="gpt-4o-mini", messages=[{"role": "user", "content": _BRIDGED_PROMPT}]
    )
    assert completion_tokens >= 1
    assert response_cost == pytest.approx(
        sum(litellm.cost_per_token(model="gpt-4o-mini", prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))
    )


async def _openai_responses_stream_that_completes() -> AsyncIterator[bytes]:
    response: Final = {
        "id": "resp_bridged_done",
        "object": "response",
        "created_at": 1700000000.0,
        "model": "gpt-5.4-mini",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    message: Final = {"id": "msg_bridged_done", "type": "message", "role": "assistant"}
    text: Final = "Call 212-555-0187"
    answered: Final = {**message, "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]}
    yield _responses_sse(
        {"type": "response.created", "sequence_number": 0, "response": {**response, "status": "in_progress", "output": []}}
    )
    yield _responses_sse(
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {**message, "status": "in_progress", "content": []},
        }
    )
    yield _responses_sse(
        {
            "type": "response.content_part.added",
            "sequence_number": 2,
            "item_id": message["id"],
            "output_index": 0,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        }
    )
    yield _responses_sse(
        {
            "type": "response.output_text.delta",
            "sequence_number": 3,
            "item_id": message["id"],
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        }
    )
    yield _responses_sse({"type": "response.output_item.done", "sequence_number": 4, "output_index": 0, "item": answered})
    yield _responses_sse(
        {
            "type": "response.completed",
            "sequence_number": 5,
            "response": {
                **response,
                "status": "completed",
                "output": [answered],
                "usage": {
                    "input_tokens": 40,
                    "output_tokens": 300,
                    "total_tokens": 340,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail_parks_the_success_log", [pytest.param(False, id="unarmed"), pytest.param(True, id="armed")]
)
async def test_messages_stream_bridged_to_the_responses_api_writes_no_failure_row_before_its_billed_success_row(
    monkeypatch: pytest.MonkeyPatch,
    guardrail_parks_the_success_log: bool,
) -> None:
    import httpx

    from litellm.caching.caching import DualCache
    from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import AnthropicResponsesStreamWrapper
    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import ProxyLogging
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    success_log_started: Final = asyncio.Event()
    success_log_released: Final = asyncio.Event()
    rows: Final[list[tuple[str, float]]] = []

    class CrashingAfterTheLastEvent(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for frame in response:
                yield frame
            raise ValueError("callback crashed after the last event")

    class HeldSuccessRow(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict, response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            success_log_started.set()
            await success_log_released.wait()
            rows.append(("success", kwargs["response_cost"]))

    class SpendLogWriter:
        async def update_database(
            self,
            response_cost: float,
            kwargs: dict,
            completion_response: object,
            start_time: datetime,
            end_time: datetime,
            **_: object,
        ) -> bool:
            rows.append(("failure", response_cost))
            return True

    class FailureHooksDone(CustomLogger):
        failure_hook_waits_for_stream_success_log: ClassVar[bool] = True

        def __init__(self) -> None:
            super().__init__()
            self.ran: Final = asyncio.Event()

        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            self.ran.set()

    writer: Final = SpendLogWriter()
    failure_hooks: Final = FailureHooksDone()
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [CrashingAfterTheLastEvent(), ProxyDBLogger(spend_writer=lambda: writer), failure_hooks],
    )
    logging_obj: Final = Logging(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": _BRIDGED_PROMPT}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="crashed-bridged-stream",
        function_id="crashed-bridged-stream",
        dynamic_async_success_callbacks=[HeldSuccessRow()],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-mini",
        user="",
        optional_params={},
        litellm_params={"api_base": "", "custom_llm_provider": "openai"},
        custom_llm_provider="openai",
    )
    served: Final = AnthropicResponsesStreamWrapper(
        responses_stream=ResponsesAPIStreamingIterator(
            response=httpx.Response(200, content=_openai_responses_stream_that_completes()),
            model="gpt-5.4-mini",
            responses_api_provider_config=OpenAIResponsesAPIConfig(),
            logging_obj=logging_obj,
            request_data={"model": "gpt-5.4-mini", "input": _BRIDGED_PROMPT},
            custom_llm_provider="openai",
        ),
        model="gpt-5.4-mini",
        litellm_logging_obj=logging_obj,
    ).async_anthropic_sse_wrapper()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages")
    if guardrail_parks_the_success_log:
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=served, route_type="anthropic_messages", user_api_key_dict=user_api_key_dict, logging_obj=logging_obj
        )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    request_data: Final = {"model": "gpt-5.4-mini", "litellm_logging_obj": logging_obj}
    relayed: Final = proxy_logging.async_post_call_streaming_iterator_hook(
        response=served, user_api_key_dict=user_api_key_dict, request_data=request_data
    )

    try:
        with pytest.raises(ValueError, match="callback crashed after the last event") as raised:
            _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
        await asyncio.wait_for(
            proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=raised.value, user_api_key_dict=user_api_key_dict
            ),
            timeout=5,
        )
        await asyncio.wait_for(success_log_started.wait(), timeout=10)
        rows_while_the_success_log_is_held: Final = list(rows)
    finally:
        success_log_released.set()
    await asyncio.wait_for(failure_hooks.ran.wait(), timeout=10)

    assert rows_while_the_success_log_is_held == []
    assert [status for status, _ in rows] == (
        ["success"] if guardrail_parks_the_success_log else ["success", "failure"]
    )
    assert rows[0][1] > 0


@pytest.mark.asyncio
async def test_native_messages_stream_a_callback_crashes_after_its_last_event_files_its_failure_row_like_its_success_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.llms.anthropic.messages.native.streaming_iterator import BaseAnthropicMessagesStreamingIterator
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.proxy.utils import ProxyLogging

    attribution: Final = ("request_id", "model", "model_group", "model_id", "api_base", "request_tags")
    rows: Final[list[tuple[str, Mapping[str, object], float]]] = []

    def record(response_cost: float, kwargs: dict, response_obj: object, start: datetime, end: datetime) -> None:
        payload: Final = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=start, end_time=end)
        rows.append((payload["status"], {key: payload[key] for key in attribution}, response_cost))

    class CrashingAfterTheLastEvent(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for frame in response:
                yield frame
            raise ValueError("callback crashed after the last event")

    success_log_released: Final = asyncio.Event()

    class SuccessRow(CustomLogger):
        async def async_log_success_event(
            self, kwargs: dict, response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            await success_log_released.wait()
            record(kwargs["response_cost"], kwargs, response_obj, start_time, end_time)

    class SpendLogWriter:
        async def update_database(
            self,
            response_cost: float,
            kwargs: dict,
            completion_response: object,
            start_time: datetime,
            end_time: datetime,
            **_: object,
        ) -> bool:
            record(response_cost, kwargs, completion_response, start_time, end_time)
            return True

    writer: Final = SpendLogWriter()
    monkeypatch.setattr(litellm, "callbacks", [CrashingAfterTheLastEvent(), ProxyDBLogger(spend_writer=lambda: writer)])
    logging_obj: Final = Logging(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "Repeat my phone number"}],
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="crashed-native-stream",
        function_id="crashed-native-stream",
        dynamic_async_success_callbacks=[SuccessRow()],
    )
    logging_obj.update_environment_variables(
        model="claude-sonnet-4-5",
        user="",
        optional_params={},
        litellm_params={
            "api_base": "https://api.anthropic.com",
            "custom_llm_provider": "anthropic",
            "metadata": {"model_group": "claude", "model_info": {"id": "claude-deployment"}, "tags": ["team-a"]},
        },
        custom_llm_provider="anthropic",
    )

    async def upstream() -> AsyncIterator[bytes]:
        for frame in _native_messages_sse(input_tokens=30, output_tokens=20):
            yield frame

    served: Final = BaseAnthropicMessagesStreamingIterator(
        litellm_logging_obj=logging_obj, request_body={"model": "claude-sonnet-4-5", "stream": True}
    ).async_sse_wrapper(upstream())
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages")
    request_data: Final = {"model": "claude", "litellm_logging_obj": logging_obj}
    relayed: Final = proxy_logging.async_post_call_streaming_iterator_hook(
        response=served, user_api_key_dict=user_api_key_dict, request_data=request_data
    )

    try:
        with pytest.raises(ValueError, match="callback crashed after the last event") as raised:
            _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
        await asyncio.wait_for(
            proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=raised.value, user_api_key_dict=user_api_key_dict
            ),
            timeout=5,
        )
        rows_before_the_success_log_ran: Final = list(rows)
    finally:
        success_log_released.set()
    await _eventually(lambda: len(rows) == 2)

    assert rows_before_the_success_log_ran == []
    (success_status, success_row, success_cost), (failure_status, failure_row, failure_cost) = rows
    assert (success_status, failure_status) == ("success", "failure")
    assert success_row["request_id"] == "msg_refused"
    assert success_row["model_id"] == "claude-deployment"
    assert failure_row == {**success_row, "request_id": logging_obj.litellm_call_id}
    assert success_cost > 0
    assert failure_cost == 0


_LOGGED_FIELDS: Final = TypeAdapter(Mapping[str, object])
_BILLED_AMOUNT: Final = TypeAdapter(float)
_BILLED: Final = ("prompt_tokens", "completion_tokens", "response_cost")
_AGENT_PRICING: Final = MappingProxyType(
    {"a2a_agent": MappingProxyType({"input_cost_per_token": 1e-6, "output_cost_per_token": 4e-6})}
)


def _as_logged_whenever_parsed(response: object) -> object:
    logged: Final = _LOGGED_FIELDS.validate_python(response)
    return {key: value for key, value in logged.items() if key != "created"}


class _LoggedPayloads(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.at_failure: tuple[object, ...] = ()
        self.at_success: tuple[object, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.at_failure = (*self.at_failure, request_data.get("standard_logging_object"))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.at_success = (*self.at_success, kwargs.get("standard_logging_object"))


def _served_native_messages(logging_obj: Logging) -> AsyncIterator[bytes]:
    from litellm.llms.anthropic.messages.native.streaming_iterator import BaseAnthropicMessagesStreamingIterator

    async def upstream() -> AsyncIterator[bytes]:
        for frame in _native_messages_sse(input_tokens=30, output_tokens=20):
            yield frame

    return BaseAnthropicMessagesStreamingIterator(
        litellm_logging_obj=logging_obj, request_body={"model": logging_obj.model, "stream": True}
    ).async_sse_wrapper(upstream())


def _served_responses(logging_obj: Logging) -> AsyncIterator[object]:
    import httpx

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    return ResponsesAPIStreamingIterator(
        response=httpx.Response(200, content=_openai_responses_stream_that_completes()),
        model=logging_obj.model,
        responses_api_provider_config=OpenAIResponsesAPIConfig(),
        logging_obj=logging_obj,
        request_data={"model": logging_obj.model, "input": _BRIDGED_PROMPT},
        custom_llm_provider="openai",
    )


def _served_responses_as_messages(logging_obj: Logging) -> AsyncIterator[object]:
    from litellm.llms.anthropic.messages.responses_adapters.streaming_iterator import AnthropicResponsesStreamWrapper
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

    responses_stream: Final = _served_responses(logging_obj)
    assert isinstance(responses_stream, ResponsesAPIStreamingIterator)
    return AnthropicResponsesStreamWrapper(
        responses_stream=responses_stream, model=logging_obj.model, litellm_logging_obj=logging_obj
    ).async_anthropic_sse_wrapper()


def _served_chat(logging_obj: Logging) -> AsyncIterator[object]:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
    from litellm.utils import ModelResponseListIterator

    return CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(id="chatcmpl-held", created=1767225600, model=logging_obj.model, choices=choices)
                for choices in (
                    [StreamingChoices(index=0, delta=Delta(role="assistant", content="Call 212-555-0187"))],
                    [StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                )
            ]
        ),
        model=logging_obj.model,
        custom_llm_provider="openai",
        logging_obj=logging_obj,
        stream_options=None,
    )


def _served_chat_as_messages(logging_obj: Logging) -> AsyncIterator[object]:
    from litellm.llms.anthropic.messages.adapters.streaming_iterator import AnthropicStreamWrapper

    return AnthropicStreamWrapper(
        completion_stream=_served_chat(logging_obj), model=logging_obj.model, litellm_logging_obj=logging_obj
    ).async_anthropic_sse_wrapper()


def _gemini_sse(text: str, finish_reason: str | None) -> str:
    candidate: Final = {"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}
    payload: Final = {
        "candidates": [candidate if finish_reason is None else {**candidate, "finishReason": finish_reason}],
        "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 20, "totalTokenCount": 50},
    }
    return f"data: {json.dumps(payload)}\n\n"


def _served_gemini(logging_obj: Logging) -> AsyncIterator[object]:
    import httpx

    from litellm.google_genai.streaming_iterator import AsyncGoogleGenAIGenerateContentStreamingIterator
    from litellm.llms.gemini.google_genai.transformation import GoogleGenAIConfig

    return AsyncGoogleGenAIGenerateContentStreamingIterator(
        response=httpx.Response(
            200, content=(_gemini_sse("Call 212-", None) + _gemini_sse("555-0187", "STOP")).encode()
        ),
        model=logging_obj.model,
        logging_obj=logging_obj,
        generate_content_provider_config=GoogleGenAIConfig(),
        litellm_metadata={},
        custom_llm_provider="gemini",
    )



def _served_interactions(logging_obj: Logging) -> AsyncIterator[object]:
    import httpx

    from litellm.interactions.streaming_iterator import InteractionsAPIStreamingIterator
    from litellm.llms.gemini.interactions.transformation import GoogleAIStudioInteractionsConfig

    interaction: Final = {
        "id": "interaction-held",
        "status": "completed",
        "model": logging_obj.model,
        "outputs": [{"type": "text", "text": "Call 212-555-0187"}],
        "usage": {"total_input_tokens": 30, "total_output_tokens": 20, "total_tokens": 50},
    }
    events: Final = (
        {"event_type": "step.delta", "id": "interaction-held", "delta": {"type": "text", "text": "Call 212-555-0187"}},
        {"event_type": "interaction.completed", "id": "interaction-held", "interaction": interaction},
    )
    return InteractionsAPIStreamingIterator(
        response=httpx.Response(200, content="".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()),
        model=logging_obj.model,
        interactions_api_config=GoogleAIStudioInteractionsConfig(),
        logging_obj=logging_obj,
    )


def _served_a2a(logging_obj: Logging) -> AsyncIterator[object]:
    import types

    from litellm.a2a_protocol.streaming_iterator import A2AStreamingIterator

    async def agent_stream() -> AsyncIterator[Mapping[str, object]]:
        for state, text in (("working", "Call 212-"), ("completed", "Call 212-555-0187")):
            message: Final = {"role": "agent", "messageId": f"reply-{state}", "parts": [{"kind": "text", "text": text}]}
            status: Final = {"state": state, "message": message}
            yield {"jsonrpc": "2.0", "id": "a2a-held", "result": {"kind": "status-update", "status": status}}

    return A2AStreamingIterator(
        stream=agent_stream(),
        request=types.SimpleNamespace(
            params=types.SimpleNamespace(message={"role": "user", "parts": [{"kind": "text", "text": _BRIDGED_PROMPT}]})
        ),
        logging_obj=logging_obj,
        agent_name="team-agent",
    )

@contextmanager
def _deferred_dispatch_held(
    request_data: dict[str, object],
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    logging_obj: Logging,
    released: asyncio.Event,
) -> Iterator[None]:
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.responses.mcp.parked_stream_dispatch import DISPATCH_RELEASE, DeferredStreamRelease

    ProxyBaseLLMRequestProcessing(data=request_data)._arm_deferred_stream_dispatch(
        response=response,
        route_type=str(logging_obj.call_type),
        user_api_key_dict=user_api_key_dict,
        logging_obj=logging_obj,
    )
    release_the_success_log: Final[DeferredStreamRelease] = getattr(logging_obj, DISPATCH_RELEASE)

    async def release_the_success_log_once_allowed(*parked: object) -> None:
        await released.wait()
        await release_the_success_log(*parked)

    logging_obj._on_deferred_stream_complete = release_the_success_log_once_allowed
    yield


@contextmanager
def _tasks_the_stream_starts_held(
    request_data: dict[str, object],
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    logging_obj: Logging,
    released: asyncio.Event,
) -> Iterator[None]:
    loop: Final = asyncio.get_running_loop()
    previous: Final = loop.get_task_factory()

    async def once_released(coroutine: Coroutine[object, object, object]) -> object:
        await released.wait()
        return await coroutine

    def held_task(
        task_loop: asyncio.AbstractEventLoop, coroutine: Coroutine[object, object, object], **kwargs: Any
    ) -> asyncio.Task[object]:
        return asyncio.Task(once_released(coroutine), loop=task_loop, **kwargs)

    loop.set_task_factory(held_task)
    try:
        yield
    finally:
        loop.set_task_factory(previous)


_SuccessLogHold: TypeAlias = Callable[
    [dict[str, object], object, UserAPIKeyAuth, Logging, asyncio.Event], AbstractContextManager[None]
]


async def _payloads_of_a_stream_a_callback_crashed_after(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    success_logged_first: bool,
    hooks: tuple[CustomLogger, ...] = (),
    loggers: tuple[CustomLogger, ...] = (),
    request_kwargs: Mapping[str, object] = MappingProxyType({}),
    failure: Callable[[], Exception] = _crash,
    success_start: datetime | None = None,
) -> tuple[Mapping[str, object], Mapping[str, object]]:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging

    payloads: Final = _LoggedPayloads()
    monkeypatch.setattr(litellm, "callbacks", [_FailingAfterTheLastChunk(failure, after=None), payloads, *hooks])
    logging_obj: Final = Logging(
        model=model,
        messages=[{"role": "user", "content": _BRIDGED_PROMPT}],
        stream=provider not in _AGENT_PRICING,
        call_type=call_type,
        start_time=datetime(2026, 1, 1),
        litellm_call_id=f"crashed-{call_type}-stream",
        function_id=f"crashed-{call_type}-stream",
        dynamic_async_success_callbacks=[*loggers, payloads],
        dynamic_async_failure_callbacks=list(loggers),
        kwargs=dict(request_kwargs),
    )
    logging_obj.update_environment_variables(
        model=model,
        user="",
        optional_params={},
        litellm_params={
            "api_base": f"https://{provider}.example.com",
            "custom_llm_provider": provider,
            "metadata": {"model_group": "team-model", "model_info": {"id": f"{provider}-deployment"}},
            **_AGENT_PRICING.get(provider, {}),
        },
        custom_llm_provider=provider,
    )
    if success_start is not None:
        logging_obj.start_time = success_start
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="<API_KEY>", request_route=request_route)
    request_data: Final[dict[str, object]] = {"model": "team-model", "litellm_logging_obj": logging_obj}
    response: Final = served(logging_obj)
    success_log_released: Final = asyncio.Event()
    if success_logged_first:
        success_log_released.set()

    try:
        with held(request_data, response, user_api_key_dict, logging_obj, success_log_released):
            relayed: Final = proxy_logging.async_post_call_streaming_iterator_hook(
                response=response, user_api_key_dict=user_api_key_dict, request_data=request_data
            )
            with pytest.raises(type(failure())) as raised:
                _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
        if success_logged_first:
            await _eventually(lambda: bool(payloads.at_success))
        await asyncio.wait_for(
            proxy_logging.post_call_failure_hook(
                request_data=request_data, original_exception=raised.value, user_api_key_dict=user_api_key_dict
            ),
            timeout=5,
        )
        success_logged_before_the_failure_hooks_ran: Final = bool(payloads.at_success)
    finally:
        success_log_released.set()
    await _eventually(lambda: bool(payloads.at_success))

    assert success_logged_before_the_failure_hooks_ran is success_logged_first
    (given_at_failure,) = payloads.at_failure
    return _LOGGED_FIELDS.validate_python(given_at_failure), _LOGGED_FIELDS.validate_python(payloads.at_success[0])


_STREAMS_A_CALLBACK_CRASHES_AFTER: Final = (
    pytest.param(
        "/v1/messages",
        "anthropic_messages",
        "claude-sonnet-4-5",
        "anthropic",
        _served_native_messages,
        _deferred_dispatch_held,
        id="native-messages",
    ),
    pytest.param(
        "/v1/messages",
        "anthropic_messages",
        "gpt-5.4-mini",
        "openai",
        _served_responses_as_messages,
        _deferred_dispatch_held,
        id="responses-backed-messages",
    ),
    pytest.param(
        "/v1/messages",
        "anthropic_messages",
        "gpt-5.4-mini",
        "openai",
        _served_chat_as_messages,
        _deferred_dispatch_held,
        id="chat-bridged-messages",
    ),
    pytest.param(
        "/chat/completions",
        "acompletion",
        "gpt-5.4-mini",
        "openai",
        _served_chat,
        _deferred_dispatch_held,
        id="chat",
    ),
    pytest.param(
        "/v1/responses",
        "aresponses",
        "gpt-5.4-mini",
        "openai",
        _served_responses,
        _deferred_dispatch_held,
        id="responses",
    ),
    pytest.param(
        "/chat/completions",
        "acompletion",
        "gpt-5.4-mini",
        "openai",
        _served_chat,
        _tasks_the_stream_starts_held,
        id="chat-without-a-post-call-guardrail",
    ),
    pytest.param(
        "/v1beta/models/gemini-3.8-flash:streamGenerateContent",
        "agenerate_content_stream",
        "gemini-3.8-flash",
        "gemini",
        _served_gemini,
        _tasks_the_stream_starts_held,
        id="gemini-generate-content",
    ),
    pytest.param(
        "/v1beta/interactions",
        "ainteraction",
        "gemini-3.8-flash",
        "gemini",
        _served_interactions,
        _tasks_the_stream_starts_held,
        id="interactions",
    ),
    pytest.param(
        "/a2a/team-agent/message/stream",
        "asend_message_streaming",
        "a2a_agent/team-agent",
        "a2a_agent",
        _served_a2a,
        _tasks_the_stream_starts_held,
        id="a2a",
    ),
)
_STREAM_ROUTE_FIELDS: Final = ("request_route", "call_type", "model", "provider", "served", "held")
_SUCCESS_LOG_TIMINGS: Final = (pytest.param(False, id="success-log-held"), pytest.param(True, id="success-logged"))


@pytest.mark.asyncio
@pytest.mark.parametrize(_STREAM_ROUTE_FIELDS, _STREAMS_A_CALLBACK_CRASHES_AFTER)
@pytest.mark.parametrize("success_logged_first", _SUCCESS_LOG_TIMINGS)
async def test_a_stream_a_callback_crashes_after_gives_failure_hooks_the_deployment_its_success_log_names(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    success_logged_first: bool,
) -> None:
    failure_payload, success_payload = await _payloads_of_a_stream_a_callback_crashed_after(
        monkeypatch, request_route, call_type, model, provider, served, held, success_logged_first
    )

    attribution: Final = ("custom_llm_provider", "model_id", "model_group", "status", "error_str", "error_information")
    assert success_payload["model_id"] == f"{provider}-deployment"
    assert all(_BILLED_AMOUNT.validate_python(success_payload[key]) > 0 for key in _BILLED)
    assert success_payload["response"]
    assert {key: failure_payload.get(key) for key in (*attribution, *_BILLED)} == {
        key: success_payload.get(key) for key in (*attribution, *_BILLED)
    }
    assert _as_logged_whenever_parsed(failure_payload["response"]) == _as_logged_whenever_parsed(
        success_payload["response"]
    )


class _SpendRowIds(CustomLogger):
    failure_hook_waits_for_stream_success_log: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.python_writer: tuple[tuple[object, object, object], ...] = ()
        self.rust_writer: tuple[tuple[str, str | None], ...] = ()
        self.failure_hooks_ran = 0

    def _python_row(self, kwargs: dict, response_obj: object, start_time: datetime, end_time: datetime) -> None:
        row: Final = get_logging_payload(kwargs=kwargs, response_obj=response_obj, start_time=start_time, end_time=end_time)
        self.python_writer = (*self.python_writer, (row["status"], row["request_id"], row["startTime"]))

    async def update_database(
        self,
        response_cost: float,
        kwargs: dict,
        completion_response: object,
        start_time: datetime,
        end_time: datetime,
        **_: object,
    ) -> bool:
        self._python_row(kwargs, completion_response, start_time, end_time)
        return True

    async def async_log_success_event(
        self, kwargs: dict, response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._python_row(kwargs, response_obj, start_time, end_time)
        row_id: Final = derivations.spend_log_id(HookArgs(request=kwargs, result=response_obj))
        self.rust_writer = (*self.rust_writer, ("success", None if row_id is None else row_id.id))

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        from litellm.proxy.spend_tracking.rust_spend_log_inputs import spend_log_failure_input

        self.failure_hooks_ran += 1
        built: Final = spend_log_failure_input(
            HookArgs(auth=user_api_key_dict, request=request_data, result=original_exception)
        )
        if built is None or not built.document["rows"]:
            return
        row_id: Final = derivations.failure_spend_log_id(HookArgs(auth=user_api_key_dict, request=request_data))
        self.rust_writer = (*self.rust_writer, ("failure", None if row_id is None else row_id.id))


_REFUSED_STREAMS_WHOSE_SUCCESS_LOG_STILL_RUNS: Final = (
    "chat-without-a-post-call-guardrail",
    "gemini-generate-content",
    "interactions",
)
_STREAMS_A_CALLBACK_FAILS_AFTER: Final = (
    *(pytest.param(*stream.values, _crash, id=f"crashed-{stream.id}") for stream in _STREAMS_A_CALLBACK_CRASHES_AFTER),
    *(
        pytest.param(*stream.values, _violation, id=f"refused-{stream.id}")
        for stream in _STREAMS_A_CALLBACK_CRASHES_AFTER
        if stream.id in _REFUSED_STREAMS_WHOSE_SUCCESS_LOG_STILL_RUNS
    ),
)
_STARTED_STREAMS_A_CALLBACK_FAILS_AFTER: Final = tuple(
    stream for stream in _STREAMS_A_CALLBACK_FAILS_AFTER if stream.values[5] is not _deferred_dispatch_held
)
_PARKED_STREAMS_A_CALLBACK_FAILS_AFTER: Final = tuple(
    stream for stream in _STREAMS_A_CALLBACK_FAILS_AFTER if stream.values[5] is _deferred_dispatch_held
)


@pytest.mark.asyncio
@pytest.mark.parametrize((*_STREAM_ROUTE_FIELDS, "failure"), _STARTED_STREAMS_A_CALLBACK_FAILS_AFTER)
@pytest.mark.parametrize("success_logged_first", _SUCCESS_LOG_TIMINGS)
async def test_a_stream_a_callback_fails_after_keeps_its_failure_row_beside_its_success_row_in_both_writers(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    success_logged_first: bool,
    failure: Callable[[], Exception],
    an_instant_the_local_clock_repeats: datetime,
) -> None:
    rows: Final = _SpendRowIds()
    _ = await _payloads_of_a_stream_a_callback_crashed_after(
        monkeypatch,
        request_route,
        call_type,
        model,
        provider,
        served,
        held,
        success_logged_first,
        hooks=(ProxyDBLogger(spend_writer=lambda: rows), rows),
        loggers=(rows,),
        failure=failure,
        success_start=datetime.fromtimestamp(an_instant_the_local_clock_repeats.timestamp() + 0.015),
    )
    await _eventually(lambda: len(rows.python_writer) == 2 and len(rows.rust_writer) == 2)

    call_id: Final = f"crashed-{call_type}-stream"
    python_rows: Final = {status: request_id for status, request_id, _ in rows.python_writer}
    started: Final = {status: start for status, _, start in rows.python_writer}
    assert sorted(python_rows) == ["failure", "success"]
    assert dict(rows.rust_writer) == python_rows
    assert python_rows["failure"] != python_rows["success"]
    assert call_id in (python_rows["failure"], python_rows["success"])
    assert started["failure"] == started["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize((*_STREAM_ROUTE_FIELDS, "failure"), _PARKED_STREAMS_A_CALLBACK_FAILS_AFTER)
@pytest.mark.parametrize("success_logged_first", _SUCCESS_LOG_TIMINGS)
async def test_a_stream_a_callback_fails_after_with_its_success_log_parked_bills_only_its_success_row_in_both_writers(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    success_logged_first: bool,
    failure: Callable[[], Exception],
) -> None:
    rows: Final = _SpendRowIds()
    _ = await _payloads_of_a_stream_a_callback_crashed_after(
        monkeypatch,
        request_route,
        call_type,
        model,
        provider,
        served,
        held,
        success_logged_first,
        hooks=(ProxyDBLogger(spend_writer=lambda: rows), rows),
        loggers=(rows,),
        failure=failure,
    )
    await _eventually(lambda: rows.failure_hooks_ran == 1)

    assert rows.failure_hooks_ran == 1
    assert [status for status, _, _ in rows.python_writer] == ["success"]
    assert [status for status, _ in rows.rust_writer] == ["success"]


class _RustRowStamp(BaseModel):
    model_config = ConfigDict(frozen=True)
    utc: datetime


class _RustRowTimes(BaseModel):
    model_config = ConfigDict(frozen=True)
    end_time: _RustRowStamp


class _RustFailureRow(BaseModel):
    model_config = ConfigDict(frozen=True)
    row: _RustRowTimes


_RUST_FAILURE_ROWS: Final = TypeAdapter(tuple[_RustFailureRow, ...])


class _FailureRowEnds(CustomLogger):
    failure_hook_waits_for_stream_success_log: ClassVar[bool] = True

    def __init__(self, clock: time_machine.Coordinates) -> None:
        super().__init__()
        self.clock: Final = clock
        self.python_writer: tuple[datetime, ...] = ()
        self.rust_writer: tuple[datetime, ...] = ()
        self.success_logged_at: tuple[datetime, ...] = ()

    async def update_database(self, end_time: datetime, **_: object) -> bool:
        self.python_writer = (*self.python_writer, end_time.astimezone(timezone.utc))
        return True

    async def async_log_success_event(
        self, kwargs: dict, response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.clock.shift(timedelta(seconds=30))
        self.success_logged_at = (*self.success_logged_at, datetime.now(timezone.utc))

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        from litellm.proxy.spend_tracking.rust_spend_log_inputs import spend_log_failure_input

        built: Final = spend_log_failure_input(
            HookArgs(auth=user_api_key_dict, request=request_data, result=original_exception)
        )
        rows: Final = _RUST_FAILURE_ROWS.validate_python(() if built is None else built.document["rows"])
        self.rust_writer = (*self.rust_writer, *(row.row.end_time.utc for row in rows))


@pytest.mark.asyncio
@pytest.mark.parametrize((*_STREAM_ROUTE_FIELDS, "failure"), _STARTED_STREAMS_A_CALLBACK_FAILS_AFTER)
async def test_a_stream_a_callback_fails_after_ends_its_failure_row_when_it_failed_not_when_its_success_log_finished(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    failure: Callable[[], Exception],
) -> None:
    failed_at: Final = datetime(2026, 7, 15, 10, 17, tzinfo=timezone.utc)
    with _wall_clock_frozen_at(failed_at) as clock:
        rows: Final = _FailureRowEnds(clock)
        _ = await _payloads_of_a_stream_a_callback_crashed_after(
            monkeypatch,
            request_route,
            call_type,
            model,
            provider,
            served,
            held,
            success_logged_first=False,
            hooks=(ProxyDBLogger(spend_writer=lambda: rows), rows),
            loggers=(rows,),
            failure=failure,
        )
        await _eventually(lambda: bool(rows.python_writer) and bool(rows.rust_writer))

    assert rows.success_logged_at == (failed_at + timedelta(seconds=30),)
    assert rows.python_writer == (failed_at,)
    assert rows.rust_writer == (failed_at,)


async def _served_image(call_kwargs: Mapping[str, object], logging_obj: Logging) -> None:
    _ = await litellm.aimage_generation(
        **call_kwargs, litellm_logging_obj=logging_obj, mock_response="data:image/png;base64,AAAA"
    )


async def _served_chat_reply(call_kwargs: Mapping[str, object], logging_obj: Logging) -> None:
    _ = await litellm.acompletion(**call_kwargs, litellm_logging_obj=logging_obj, mock_response="live")


async def _served_chat_from_the_cache(call_kwargs: Mapping[str, object], logging_obj: Logging) -> None:
    from litellm.litellm_core_utils.hidden_params import served_from_cache

    assert litellm.cache is not None
    await litellm.cache.async_add_cache(litellm.mock_completion(**call_kwargs, mock_response="cached"), **call_kwargs)
    response: Final = await litellm.acompletion(**call_kwargs, litellm_logging_obj=logging_obj, mock_response="live")
    assert served_from_cache(response)


_NON_STREAMS_REFUSED_AFTER_THE_RESPONSE: Final = (
    pytest.param(
        "aimage_generation",
        "/v1/images/generations",
        MappingProxyType({"model": "gpt-image-2", "prompt": "a plain red cube"}),
        _served_image,
        id="image",
    ),
    pytest.param(
        "acompletion",
        "/chat/completions",
        MappingProxyType({"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "a plain red cube"}]}),
        _served_chat_reply,
        id="chat",
    ),
    pytest.param(
        "acompletion",
        "/chat/completions",
        MappingProxyType(
            {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "a plain red cube"}], "caching": True}
        ),
        _served_chat_from_the_cache,
        id="chat-from-the-cache",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_route", "call_kwargs", "served"), _NON_STREAMS_REFUSED_AFTER_THE_RESPONSE
)
@pytest.mark.parametrize("success_logged_first", _SUCCESS_LOG_TIMINGS)
async def test_a_response_a_post_call_hook_refuses_keeps_its_failure_row_beside_its_success_row(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    request_route: str,
    call_kwargs: Mapping[str, object],
    served: Callable[[Mapping[str, object], Logging], Awaitable[None]],
    success_logged_first: bool,
) -> None:
    from litellm.caching.caching import Cache, DualCache
    from litellm.proxy.utils import STREAM_FAILURE_REQUEST_ID_SUFFIX, ProxyLogging
    from litellm.utils import Rules, function_setup

    rows: Final = _SpendRowIds()
    monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: rows)])
    monkeypatch.setattr(litellm, "cache", Cache())
    logging_obj, request_kwargs = function_setup(
        original_function=call_type,
        rules_obj=Rules(),
        start_time=datetime(2026, 1, 1),
        litellm_call_id=f"refused-{call_type}",
        **call_kwargs,
    )
    logging_obj.dynamic_async_success_callbacks = [rows]
    request_data: Final[dict[str, object]] = {**request_kwargs, "litellm_logging_obj": logging_obj}
    released: Final = asyncio.Event()
    if success_logged_first:
        released.set()

    with _tasks_the_stream_starts_held(request_data, None, UserAPIKeyAuth(), logging_obj, released):
        await served(call_kwargs, logging_obj)
        if success_logged_first:
            await _eventually(lambda: bool(rows.python_writer))
        await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
            request_data=request_data,
            original_exception=_violation(),
            user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route=request_route),
        )
        released.set()
    await _eventually(lambda: len(rows.python_writer) == 2)

    request_ids: Final = {status: str(request_id) for status, request_id, _ in rows.python_writer}
    started: Final = {status: start for status, _, start in rows.python_writer}
    renamed_apart: Final = request_ids["failure"].endswith(STREAM_FAILURE_REQUEST_ID_SUFFIX)
    failure_id_before_the_rename: Final = request_ids["failure"].removesuffix(STREAM_FAILURE_REQUEST_ID_SUFFIX)
    assert sorted(started) == ["failure", "success"]
    assert request_ids["failure"] != request_ids["success"]
    assert renamed_apart is (failure_id_before_the_rename == request_ids["success"])
    assert started["failure"] == started["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_route", "call_kwargs", "served"), _NON_STREAMS_REFUSED_AFTER_THE_RESPONSE
)
async def test_a_refused_response_whose_parked_success_log_is_dropped_keeps_its_own_failure_row(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    request_route: str,
    call_kwargs: Mapping[str, object],
    served: Callable[[Mapping[str, object], Logging], Awaitable[None]],
) -> None:
    from litellm.caching.caching import Cache, DualCache
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import STREAM_FAILURE_REQUEST_ID_SUFFIX, ProxyLogging
    from litellm.utils import Rules, function_setup

    rows: Final = _SpendRowIds()
    monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: rows)])
    monkeypatch.setattr(litellm, "cache", Cache())
    requested_at: Final = datetime(2026, 1, 1)
    logging_obj, request_kwargs = function_setup(
        original_function=call_type,
        rules_obj=Rules(),
        start_time=requested_at,
        litellm_call_id=f"refused-{call_type}",
        **call_kwargs,
    )
    logging_obj.dynamic_async_success_callbacks = [rows]
    logging_obj.defer_async_logging = True

    await served(call_kwargs, logging_obj)
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(logging_obj, exception_raised=True)
    await ProxyLogging(user_api_key_cache=DualCache()).post_call_failure_hook(
        request_data={**request_kwargs, "litellm_logging_obj": logging_obj},
        original_exception=_violation(),
        user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route=request_route),
    )
    await _eventually(lambda: bool(rows.python_writer))

    [(status, request_id, started)] = rows.python_writer
    assert status == "failure"
    assert not str(request_id).endswith(STREAM_FAILURE_REQUEST_ID_SUFFIX)
    assert started == requested_at.astimezone(timezone.utc)


def _served_chat_echoing_its_prompt(logging_obj: Logging) -> AsyncIterator[object]:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
    from litellm.utils import ModelResponseListIterator

    return CustomStreamWrapper(
        completion_stream=ModelResponseListIterator(
            model_responses=[
                ModelResponseStream(
                    id="chatcmpl-held",
                    created=1767225600,
                    model=logging_obj.model,
                    choices=[StreamingChoices(index=0, delta=Delta(role="assistant", content="Call 212-555-0187"))],
                    prompt_token_ids=[151644, 872],
                    prompt_text=f"<|im_start|>user\n{_BRIDGED_PROMPT}",
                ),
                ModelResponseStream(
                    id="chatcmpl-held",
                    created=1767225600,
                    model=logging_obj.model,
                    choices=[StreamingChoices(index=0, delta=Delta(content=""), finish_reason="stop")],
                ),
            ]
        ),
        model=logging_obj.model,
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
        stream_options=None,
    )


_STREAMS_ECHOING_THEIR_PROMPT: Final = (
    *_STREAMS_A_CALLBACK_CRASHES_AFTER,
    pytest.param(
        "/chat/completions",
        "acompletion",
        "gpt-5.4-mini",
        "openai",
        _served_chat_echoing_its_prompt,
        _deferred_dispatch_held,
        id="chat-echoing-its-prompt",
    ),
)

_EVERY_LOGGED_FIELD_HIDES_THE_EXCHANGE: Final = (("messages", "response"), (_BRIDGED_PROMPT, "555-0187"))

_MESSAGE_LOGGING_OFF: Final = (
    pytest.param(MappingProxyType({}), True, *_EVERY_LOGGED_FIELD_HIDES_THE_EXCHANGE, id="globally"),
    pytest.param(
        MappingProxyType(
            {"turn_off_message_logging": "true", TRUSTED_CALLBACK_VARS_FIELD: {"turn_off_message_logging": "true"}}
        ),
        False,
        *_EVERY_LOGGED_FIELD_HIDES_THE_EXCHANGE,
        id="per-key",
    ),
    pytest.param(
        MappingProxyType({"turn_off_message_logging": True}),
        False,
        *_EVERY_LOGGED_FIELD_HIDES_THE_EXCHANGE,
        id="per-request",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(_STREAM_ROUTE_FIELDS, _STREAMS_ECHOING_THEIR_PROMPT)
@pytest.mark.parametrize("success_logged_first", _SUCCESS_LOG_TIMINGS)
@pytest.mark.parametrize(("request_kwargs", "globally_off", "redacted", "hidden"), _MESSAGE_LOGGING_OFF)
async def test_a_stream_a_callback_crashes_after_redacts_its_failure_payload_like_its_success_payload(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    success_logged_first: bool,
    request_kwargs: Mapping[str, object],
    globally_off: bool,
    redacted: tuple[str, ...],
    hidden: tuple[str, ...],
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", globally_off)
    failure_payload, success_payload = await _payloads_of_a_stream_a_callback_crashed_after(
        monkeypatch,
        request_route,
        call_type,
        model,
        provider,
        served,
        held,
        success_logged_first,
        request_kwargs=request_kwargs,
    )

    logged: Final = json.dumps({key: success_payload[key] for key in redacted}, default=str)
    assert [text for text in hidden if text in logged] == []
    assert failure_payload["messages"] == success_payload["messages"]
    assert _as_logged_whenever_parsed(failure_payload["response"]) == _as_logged_whenever_parsed(
        success_payload["response"]
    )


_MASKED_IN_LOGS: Final = MappingProxyType({_BRIDGED_PROMPT: "<PROMPT>", "555-0187": "<PHONE_NUMBER>"})
_LOGGED_ITEMS: Final = TypeAdapter(list[object])


def _masked_copy(logged: object) -> object:
    match logged:
        case str():
            return functools.reduce(lambda text, masked: text.replace(*masked), _MASKED_IN_LOGS.items(), logged)
        case BaseModel():
            fields: Final = _LOGGED_FIELDS.validate_python({**vars(logged), **(logged.model_extra or {})})
            return logged.model_copy(update={field: _masked_copy(value) for field, value in fields.items()})
        case Mapping():
            return {key: _masked_copy(value) for key, value in _LOGGED_FIELDS.validate_python(logged).items()}
        case list() | tuple():
            return [_masked_copy(item) for item in _LOGGED_ITEMS.validate_python(logged)]
        case _:
            return logged


class _MaskingTheLoggedExchangeIntoCopies(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="mask-logs", event_hook=GuardrailEventHooks.logging_only, default_on=True)

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        logged_exchange: Final = ("messages", "standard_logging_object", "async_complete_streaming_response")
        masked: Final = {key: _masked_copy(kwargs[key]) for key in logged_exchange if key in kwargs}
        return {**kwargs, **masked}, _masked_copy(result)


_BILLED_AND_ROUTED: Final = (*_BILLED, "model", "custom_llm_provider")


@pytest.mark.asyncio
@pytest.mark.parametrize(_STREAM_ROUTE_FIELDS, _STREAMS_ECHOING_THEIR_PROMPT)
@pytest.mark.parametrize("success_logged_first", _SUCCESS_LOG_TIMINGS)
@pytest.mark.parametrize(
    ("guardrail", "masked", "hidden"),
    (
        pytest.param(
            functools.partial(_MaskingLoggedPromptsInPlace, success_log_held=False),
            ("response",),
            (_BRIDGED_PROMPT,),
            id="masking-the-prompt-in-place",
        ),
        pytest.param(
            _MaskingTheLoggedExchangeIntoCopies,
            ("messages", "response"),
            tuple(_MASKED_IN_LOGS),
            id="masking-the-prompt-and-reply-into-copies",
        ),
    ),
)
async def test_a_stream_a_callback_crashes_after_hides_what_a_logging_only_guardrail_masks_from_its_failure_payload(
    monkeypatch: pytest.MonkeyPatch,
    request_route: str,
    call_type: str,
    model: str,
    provider: str,
    served: Callable[[Logging], AsyncIterator[object]],
    held: _SuccessLogHold,
    success_logged_first: bool,
    guardrail: Callable[[], CustomGuardrail],
    masked: tuple[str, ...],
    hidden: tuple[str, ...],
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    masking: Final = guardrail()
    failure_payload, success_payload = await _payloads_of_a_stream_a_callback_crashed_after(
        monkeypatch,
        request_route,
        call_type,
        model,
        provider,
        served,
        held,
        success_logged_first,
        hooks=(masking,),
        loggers=(masking,),
    )

    shown: Final = {
        logged_as: json.dumps({key: payload[key] for key in masked}, default=str)
        for logged_as, payload in (("success", success_payload), ("failure", failure_payload))
    }
    assert {logged_as: [text for text in hidden if text in logged] for logged_as, logged in shown.items()} == {
        "success": [],
        "failure": [],
    }
    assert {key: failure_payload[key] for key in _BILLED_AND_ROUTED} == {
        key: success_payload[key] for key in _BILLED_AND_ROUTED
    }


class _MaskingIntoCopiesOnceReleased(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="mask-logs", event_hook=GuardrailEventHooks.logging_only, default_on=True)
        self.masks: Final = _MaskingTheLoggedExchangeIntoCopies()
        self.masking: Final = asyncio.Event()
        self.released: Final = asyncio.Event()

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        if result is not None:
            self.masking.set()
            await self.released.wait()
        return await self.masks.async_logging_hook(kwargs, result, call_type)


@pytest.mark.asyncio
async def test_a_chat_stream_a_callback_crashes_after_while_its_success_log_is_masked_hides_its_reply_from_failure_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    masking: Final = _MaskingIntoCopiesOnceReleased()
    payloads: Final = _LoggedPayloads()
    relayed: Final = await _priced_chat_stream(
        monkeypatch,
        _PricedChatProvider(),
        [_FailingAfterTheLastChunk(_crash, after=masking.masking), masking, payloads],
        drained_on_disconnect=False,
    )
    try:
        _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
        await _eventually(lambda: bool(payloads.at_failure))
        given_while_masking: Final = payloads.at_failure
    finally:
        masking.released.set()
    await _eventually(lambda: bool(payloads.at_success))

    (failure_payload,) = _LOGGED_ROWS.validate_python(given_while_masking)
    (success_payload,) = _LOGGED_ROWS.validate_python(payloads.at_success)
    assert [
        logged_as
        for logged_as, payload in (("success", success_payload), ("failure", failure_payload))
        if "555-0187" in json.dumps(payload["response"], default=str)
    ] == []
    assert {key: failure_payload[key] for key in _BILLED} == {key: success_payload[key] for key in _BILLED}


def _served_cached_chat(logging_obj: Logging) -> AsyncIterator[object]:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    served: Final = _served_chat(logging_obj)
    assert isinstance(served, CustomStreamWrapper)
    return CustomStreamWrapper(
        completion_stream=served.completion_stream,
        model=logging_obj.model,
        custom_llm_provider="cached_response",
        logging_obj=logging_obj,
        stream_options=None,
    )


_FAILED_ATTEMPT_COST: Final = 0.5


def _served_chat_after_a_failed_attempt(logging_obj: Logging) -> AsyncIterator[object]:
    logging_obj.record_served_rounds_for_failure(
        ((Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500), _FAILED_ATTEMPT_COST),)
    )
    logging_obj.carry_failed_attempt_usage()
    return _served_chat(logging_obj)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("served", "billed"),
    [
        pytest.param(_served_cached_chat, lambda cost: cost == 0, id="served-from-the-cache"),
        pytest.param(
            _served_chat_after_a_failed_attempt, lambda cost: cost > _FAILED_ATTEMPT_COST, id="after-a-failed-attempt"
        ),
    ],
)
async def test_a_chat_stream_a_callback_crashes_after_gives_failure_hooks_what_its_held_success_log_bills(
    monkeypatch: pytest.MonkeyPatch, served: Callable[[Logging], AsyncIterator[object]], billed: Callable[[float], bool]
) -> None:
    failure_payload, success_payload = await _payloads_of_a_stream_a_callback_crashed_after(
        monkeypatch,
        "/chat/completions",
        "acompletion",
        "gpt-5.4-mini",
        "openai",
        served,
        _tasks_the_stream_starts_held,
        success_logged_first=False,
    )

    assert _BILLED_AMOUNT.validate_python(success_payload["prompt_tokens"]) > 0
    assert billed(_BILLED_AMOUNT.validate_python(success_payload["response_cost"]))
    assert {key: failure_payload.get(key) for key in _BILLED} == {key: success_payload.get(key) for key in _BILLED}


class _ChatProviderThatHoldsAfterItsText(litellm.CustomLLM):
    def __init__(self, usage: ChatCompletionUsageBlock | None) -> None:
        super().__init__()
        self.usage: Final = usage

    async def astreaming(self, *args: object, **kwargs: object) -> AsyncIterator[GenericStreamingChunk]:
        for text in ("Call ", "212-", "555-", "0187"):
            yield {
                "text": text,
                "is_finished": False,
                "finish_reason": "",
                "usage": self.usage,
                "index": 0,
                "tool_use": None,
            }
        await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_hangs_up", [pytest.param(False, id="read-to-end"), pytest.param(True, id="hang-up")])
@pytest.mark.parametrize(
    "provider_usage",
    [
        pytest.param(None, id="no-provider-usage"),
        pytest.param({"prompt_tokens": 2000, "completion_tokens": 4, "total_tokens": 2004}, id="provider-usage"),
    ],
)
async def test_refused_messages_stream_bridged_to_chat_completions_bills_its_prompt_on_the_failure_row(
    monkeypatch: pytest.MonkeyPatch,
    client_hangs_up: bool,
    provider_usage: ChatCompletionUsageBlock | None,
) -> None:
    import threading

    from litellm.caching.caching import DualCache
    from litellm.constants import TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    from litellm.litellm_core_utils.token_counter import offload_token_count
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    refusal_raised: Final = asyncio.Event()

    class RefusingAfterTheText(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for frame in response:
                yield frame
                if isinstance(frame, bytes) and b"0187" in frame:
                    refusal_raised.set()
                    raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")

    monkeypatch.setattr(
        litellm,
        "custom_provider_map",
        [{"provider": "held", "custom_handler": _ChatProviderThatHoldsAfterItsText(provider_usage)}],
    )
    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list, "held"])
    monkeypatch.setattr(litellm, "_custom_providers", [*litellm._custom_providers, "held"])
    monkeypatch.setattr(litellm, "callbacks", [RefusingAfterTheText()])
    spend_rows: Final = _SpendRows()
    prompt: Final = [{"role": "user", "content": _BRIDGED_PROMPT}]
    logging_obj: Final = Logging(
        model="held/m",
        messages=prompt,
        stream=True,
        call_type="anthropic_messages",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="refused-chat-bridged-stream",
        function_id="refused-chat-bridged-stream",
        dynamic_async_success_callbacks=[spend_rows],
        dynamic_async_failure_callbacks=[spend_rows],
    )
    served: Final = await litellm.anthropic_messages(
        model="held/m",
        messages=prompt,
        max_tokens=64,
        stream=True,
        litellm_logging_obj=logging_obj,
        input_cost_per_token=1e-6,
        output_cost_per_token=4e-6,
    )
    relayed: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=served,
        user_api_key_dict=UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages"),
        request_data={"model": "held/m", "litellm_logging_obj": logging_obj},
        proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
    )
    client: Final = asyncio.ensure_future(_read_all(relayed))
    if client_hangs_up:
        counting_released: Final = threading.Event()
        counts_in_flight: Final = [
            asyncio.ensure_future(offload_token_count(counting_released.wait)())
            for _ in range(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS)
        ]
        try:
            await asyncio.wait_for(refusal_raised.wait(), timeout=10)
            await asyncio.sleep(0.1)
            client.cancel()
            with pytest.raises(asyncio.CancelledError):
                await client
        finally:
            counting_released.set()
            await asyncio.gather(*counts_in_flight)
    else:
        await asyncio.wait_for(client, timeout=10)
    await _eventually(lambda: bool(spend_rows.rows))

    assert [row[0] for row in spend_rows.rows] == ["failure"]
    _, prompt_tokens, completion_tokens, response_cost = spend_rows.rows[0]
    assert prompt_tokens == (
        litellm.token_counter(model="m", messages=prompt) if provider_usage is None else provider_usage["prompt_tokens"]
    )
    assert completion_tokens >= 1
    assert response_cost == pytest.approx(prompt_tokens * 1e-6 + completion_tokens * 4e-6)


@pytest.mark.asyncio
async def test_refused_messages_stream_replayed_from_a_native_answer_bills_the_usage_it_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
    from litellm.proxy.utils import ProxyLogging

    class RefusingAfterTheFirstText(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            async for frame in response:
                yield frame
                if isinstance(frame, bytes) and b"text_delta" in frame:
                    raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")

    monkeypatch.setattr(litellm, "callbacks", [RefusingAfterTheFirstText()])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)
    served: Final = FakeAnthropicMessagesStreamIterator(
        response={
            "id": "msg_replayed",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "Call 212-555-0187"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 30, "output_tokens": 20},
        }
    )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="<API_KEY>", request_route="/v1/messages")
    request_data: Final = {"model": "claude-sonnet-4-5", "litellm_logging_obj": logging_obj}
    relayed: Final = proxy_logging.async_post_call_streaming_iterator_hook(
        response=served, user_api_key_dict=user_api_key_dict, request_data=request_data
    )

    with pytest.raises(BlockedPiiEntityError) as raised:
        _ = await asyncio.wait_for(_read_all(relayed), timeout=10)
    await proxy_logging.post_call_failure_hook(
        request_data=request_data, original_exception=raised.value, user_api_key_dict=user_api_key_dict
    )

    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]
    assert spend_rows.rows[0][3] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("served_as", ["rust_bridge_byte_stream", "rust_bridge_public_stream"])
@pytest.mark.parametrize(
    "provider_close_seconds", [pytest.param(0.0, id="quick-close"), pytest.param(0.5, id="close-outlasts-worker-timeout")]
)
async def test_refused_messages_stream_still_bills_its_failure_when_the_client_disconnects_during_the_close(
    monkeypatch: pytest.MonkeyPatch,
    served_as: str,
    provider_close_seconds: float,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.litellm_core_utils import logging_worker
    from litellm.llms.anthropic.messages.native.streaming_iterator import AnthropicMessagesStreamingResponse
    from litellm.proxy.utils import ProxyLogging

    short_timeout_worker: Final = logging_worker.LoggingWorker(timeout=0.2)
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", short_timeout_worker)

    class RefusingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            read = 0
            async for _ in response:
                read += 1
                if read == 4:
                    break
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
            yield

    failure_hooks: Final[list[str]] = []

    class FailureHookRecorder(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            failure_hooks.append(type(original_exception).__name__)

    monkeypatch.setattr(litellm, "callbacks", [RefusingHook(), FailureHookRecorder()])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)

    async def run_parked(parked: Awaitable[None]) -> None:
        await parked

    logging_obj._on_deferred_stream_complete = run_parked
    client: Final[list[asyncio.Task[object]]] = []

    async def provider() -> AsyncIterator[bytes]:
        try:
            for sent, frame in enumerate(_native_messages_sse(input_tokens=30, output_tokens=20)):
                if sent == 4:
                    await asyncio.Event().wait()
                yield frame
        finally:
            client[0].cancel()
            await asyncio.sleep(provider_close_seconds)

    provider_stream: Final = provider()
    served: Final = {
        "rust_bridge_byte_stream": lambda: provider_stream,
        "rust_bridge_public_stream": lambda: AnthropicMessagesStreamingResponse(
            completion_stream=provider_stream, hidden_params={}
        ),
    }[served_as]()
    guarded: Final = ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
        response=served,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-1", request_route="/v1/messages"),
        request_data={"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj},
    )

    async def read_all() -> list[object]:
        return [chunk async for chunk in guarded]

    client.append(asyncio.ensure_future(read_all()))
    with pytest.raises(asyncio.CancelledError):
        await client[0]
    for _ in range(100):
        if spend_rows.rows and failure_hooks:
            break
        await asyncio.sleep(0.05)
    await short_timeout_worker.stop()

    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]
    assert spend_rows.rows[0][3] > 0
    assert failure_hooks == ["BlockedPiiEntityError"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_failures_after_the_hangup",
    [pytest.param((), id="provider-quiet"), pytest.param((ConnectionResetError("reset"),), id="provider-fails")],
)
async def test_refused_messages_stream_logs_only_the_refusal_when_the_client_hangs_up(
    monkeypatch: pytest.MonkeyPatch,
    provider_failures_after_the_hangup: tuple[Exception, ...],
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.litellm_core_utils import logging_worker
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    worker: Final = logging_worker.LoggingWorker()
    monkeypatch.setattr(logging_worker, "GLOBAL_LOGGING_WORKER", worker)

    class RefusingHook(CustomLogger):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterable[object], request_data: Mapping[str, object]
        ) -> AsyncIterator[object]:
            read = 0
            async for _ in response:
                read += 1
                if read == 4:
                    break
            raise BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="pii-output")
            yield

    failure_hooks: Final[list[str]] = []
    reservation_settled_before_the_failure_report: Final[list[bool]] = []

    class FailureHookRecorder(CustomLogger):
        async def async_post_call_failure_hook(
            self,
            request_data: dict[str, object],
            original_exception: Exception,
            user_api_key_dict: UserAPIKeyAuth,
            traceback_str: str | None = None,
        ) -> None:
            failure_hooks.append(type(original_exception).__name__)
            reservation_settled_before_the_failure_report.append(
                user_api_key_dict.budget_reservation.get("finalized") is True
            )

    monkeypatch.setattr(litellm, "callbacks", [RefusingHook(), FailureHookRecorder()])
    spend_rows: Final = _SpendRows()
    logging_obj: Final = _refused_stream_logging_obj(spend_rows)

    async def run_parked(parked: Awaitable[None]) -> None:
        await parked

    logging_obj._on_deferred_stream_complete = run_parked
    request_data: Final = {"model": "litellm-qa-msgstream", "litellm_logging_obj": logging_obj}
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="sk-1",
        request_route="/v1/messages",
        budget_reservation={"reserved_cost": 0.01, "input_cost": 0.0001, "entries": []},
    )
    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    ProxyBaseLLMRequestProcessing(data=request_data)._arm_detached_stream_failure_hook(
        logging_obj, user_api_key_dict, proxy_logging
    )
    client: Final[list[asyncio.Task[object]]] = []

    async def provider() -> AsyncIterator[bytes]:
        try:
            for sent, frame in enumerate(_native_messages_sse(input_tokens=30, output_tokens=20)):
                if sent == 4:
                    await asyncio.Event().wait()
                yield frame
        finally:
            client[0].cancel()
            await asyncio.sleep(0.2)

    relayed: Final = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
        response=provider(),
        user_api_key_dict=user_api_key_dict,
        request_data=request_data,
        proxy_logging_obj=proxy_logging,
    )

    async def read_all() -> list[object]:
        return [chunk async for chunk in relayed]

    client.append(asyncio.ensure_future(read_all()))
    with pytest.raises(asyncio.CancelledError):
        await client[0]
    for failure in provider_failures_after_the_hangup:
        await logging_obj.report_detached_stream_failure(failure)
    for _ in range(100):
        if "BlockedPiiEntityError" in failure_hooks and spend_rows.rows:
            break
        await asyncio.sleep(0.05)
    await worker.stop()

    assert failure_hooks == ["BlockedPiiEntityError"]
    assert [row[:2] for row in spend_rows.rows] == [("failure", 30)]
    assert spend_rows.rows[0][3] > 0
    assert spend_rows.failure_errors == [("400", "BlockedPiiEntityError")]
    assert reservation_settled_before_the_failure_report == [False], (
        "the failure report settles the reservation at the row's cost, so a hangup must not settle it at input cost first"
    )
