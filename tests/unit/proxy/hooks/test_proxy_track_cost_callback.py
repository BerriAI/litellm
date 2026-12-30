import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final, ParamSpec, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import httpx
import pytest
from fastapi import FastAPI, HTTPException

from litellm.redis.stores.auth_cache import AuthObject
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.batch_utils import POLLED_BATCH_COST_IS_FINAL_KWARG, POLLED_BATCH_ID_KWARG
from litellm.litellm_core_utils.health_check_helpers import HealthCheckHelpers
from litellm.litellm_core_utils.internal_call_metadata import MODEL_ACCESS_GROUP_METADATA_KEY
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.redact_messages import perform_redaction
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.cost.shared.guardrail_cost import proxy_recorded
from litellm.llms.gemini.empty_image_response import UnservedImageError
from litellm.models.tag import LiteLLM_TagTable
from litellm.proxy._types import (
    ConfigGeneralSettings,
    ProxyErrorTypes,
    ProxyException,
    SpendLogsPayload,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.auth_utils import mark_authentication_failure
from litellm.proxy.collector import SpendEventConsumer
from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.db.model_usage_rollup import build_model_usage_transaction
from litellm.proxy.db.spend_log_tool_index import response_tool_call_names
from litellm._internal_context import nested_tool_call_failure
from litellm.proxy.guardrails.usage_tracking import _sum_usage_unit_increments
from litellm.proxy.hooks.proxy_track_cost_callback import (
    HealthProbeFailureBiller,
    ProxyDBLogger,
    _charge_request_cost,
    _get_budget_reservation_from_metadata,
    _IncrementSpendCounters,
    _should_track_cost_callback,
    caller_signed_in_without_key,
    _update_database_and_spend_counters,
    is_pre_routing_rejection,
    run_spend_event,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import InitPassThroughEndpointHelpers
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup, prepare_custom_guardrail_billing
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import _carry_guardrail_logging_info
from litellm.proxy.route_llm_request import ProxyModelNotFoundError
from litellm.proxy.spend_tracking.spend_event import SpendEventDecodeError, build_spend_event, decode_spend_event
from litellm.proxy.spend_tracking.spend_event_producer import SpendEventProducer, UnixAddress
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import (
    FAILURE_ROW_ALREADY_WRITTEN,
    FAILURE_ROW_ALREADY_WRITTEN_KEY,
    GUARDRAIL_ENDPOINT_FAILURE,
    GUARDRAIL_ENDPOINT_FAILURE_KEY,
    REJECTED_BEFORE_REQUEST_SETUP,
    REJECTED_BEFORE_REQUEST_SETUP_KEY,
    BilledFailedAttempt,
    ProxyUpdateSpend,
)
from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    SETTLES_BACKGROUND_RESPONSE_KWARG,
    BackgroundResponseSettlement,
)
from litellm.types.proxy.carried_budget_state import CommittedBudgetSpend, EntitySpendCounterKeys
from litellm.types.router import Deployment, LiteLLM_Params
from litellm.types.utils import (
    CallTypes,
    LiteLLMBatch,
    ModelResponse,
    PromptTokensDetailsWrapper,
    StandardLoggingGuardrailInformation,
    Usage,
)
from litellm.types.videos.main import VideoObject


@pytest.mark.asyncio
async def test_async_post_call_failure_hook():
    # Setup
    logger = ProxyDBLogger()

    # Mock user_api_key_dict
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        key_alias="test_alias",
        user_email="test@example.com",
        user_id="test_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        team_alias="test_team_alias",
        end_user_id="test_end_user_id",
    )

    # Mock request data
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"original_key": "original_value"},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    # Mock exception
    original_exception = Exception("Test exception")

    # Mock update_database function
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        # Call the method
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )

        # Assertions
        mock_update_database.assert_called_once()

        # Check the arguments passed to update_database
        call_args = mock_update_database.call_args[1]
        assert call_args["token"] == "test_api_key"
        assert call_args["response_cost"] == 0.0
        assert call_args["user_id"] == "test_user_id"
        assert call_args["end_user_id"] == "test_end_user_id"
        assert call_args["team_id"] == "test_team_id"
        assert call_args["org_id"] == "test_org_id"
        assert call_args["completion_response"] == original_exception

        # Check that metadata was properly updated
        assert "litellm_params" in call_args["kwargs"]
        assert call_args["kwargs"]["litellm_params"]["proxy_server_request"] == {"request_id": "test_request_id"}
        metadata = call_args["kwargs"]["litellm_params"]["metadata"]
        assert metadata["user_api_key"] == "test_api_key"
        assert metadata["status"] == "failure"
        assert "error_information" in metadata
        assert metadata["original_key"] == "original_value"


@pytest.mark.asyncio
async def test_each_earlier_billed_attempt_gets_its_own_spend_row():
    """A timed-out request that the router retried writes one row per billed attempt: the final
    attempt under the request id, every earlier Timeout attempt under ``<id>-attempt-<n>`` with its
    own cost, attempt number and deployment."""
    from litellm.proxy.utils import BilledFailedAttempt

    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="test_api_key", user_id="u1", team_id="t1")
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    request_data = {
        "model": "gpt-4.1",
        "litellm_call_id": "call-1",
        "standard_logging_object": {"id": "call-1", "model_id": "dep-final"},
        "metadata": {
            "attempted_retries": 2,
            "model_info": {"id": "dep-final", "input_cost_per_token": 0.5},
            "previous_models": ({"exception_type": "Timeout"}, {"exception_type": "Timeout"}),
        },
        "combined_usage_object": usage,
        "response_cost": 0.5,
        "billed_failed_attempts": (
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-a", usage=usage, response_cost=0.25),
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-final", usage=usage, response_cost=0.5),
        ),
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=litellm.Timeout("Request timed out.", model="gpt-4.1", llm_provider="openai"),
            user_api_key_dict=user_api_key_dict,
        )

    rows = [call.kwargs for call in mock_update_database.call_args_list]
    assert [row["response_cost"] for row in rows] == [0.5, 0.25, 0.5]
    final_row, attempt_0, attempt_1 = (row["kwargs"] for row in rows)
    assert final_row["litellm_call_id"] == "call-1"
    assert final_row["litellm_params"]["metadata"]["attempted_retries"] == 2
    assert attempt_0["litellm_call_id"] == "call-1-attempt-0"
    assert attempt_0["standard_logging_object"]["id"] == "call-1-attempt-0"
    assert attempt_0["litellm_params"]["metadata"]["attempted_retries"] == 0
    assert attempt_0["litellm_params"]["metadata"]["model_info"]["id"] == "dep-a"
    assert "previous_models" not in attempt_0["litellm_params"]["metadata"]
    assert "billed_failed_attempts" not in attempt_0
    assert attempt_0["combined_usage_object"] is usage
    assert attempt_1["litellm_call_id"] == "call-1-attempt-1"
    assert attempt_1["litellm_params"]["metadata"]["attempted_retries"] == 0
    assert attempt_1["litellm_params"]["metadata"]["model_info"]["id"] == "dep-final"
    assert final_row["litellm_params"]["metadata"]["model_info"]["id"] == "dep-final"
    for row in rows:
        assert row["token"] == "test_api_key"
        assert row["user_id"] == "u1"
        assert row["team_id"] == "t1"


def _deployment(model_name: str, model_id: str, model: str, api_base: str | None) -> Deployment:
    return Deployment(
        model_name=model_name,
        litellm_params=LiteLLM_Params(model=model, api_base=api_base),
        model_info={"id": model_id},
    )


_TIMED_OUT_AT: Final = datetime(2026, 10, 20, 21, 24, 48, tzinfo=timezone.utc)


async def _spend_log_payloads_of_a_retried_timeout_across_a_fallback() -> list[SpendLogsPayload]:
    """The spend-log payloads a timed-out request writes when attempt 0 and 1 ran on the anthropic
    deployment of group ``essay`` and the request then fell back to the openai deployment of group
    ``essay-fallback``: the final row first, then one row per earlier billed attempt."""
    from litellm.proxy.utils import BilledFailedAttempt

    deployments = {
        "dep-anthropic": _deployment("essay", "dep-anthropic", "anthropic/claude-sonnet-4-6", None),
        "dep-openai": _deployment("essay-fallback", "dep-openai", "openai/gpt-4.1", "https://api.openai.com/v1"),
    }
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    request_data = {
        "model": "anthropic/claude-sonnet-4-6",
        "custom_llm_provider": "anthropic",
        "litellm_call_id": "call-1",
        "litellm_params": {"api_base": "https://api.anthropic.com/v1/messages"},
        "standard_logging_object": {
            "id": "call-1",
            "model": "anthropic/claude-sonnet-4-6",
            "custom_llm_provider": "anthropic",
            "api_base": "https://api.anthropic.com/v1/messages",
            "model_id": "dep-anthropic",
            "model_group": "essay",
            "metadata": {},
            "hidden_params": {},
            "model_map_information": {},
        },
        "metadata": {"attempted_retries": 1, "model_group": "essay", "model_info": {"id": "dep-anthropic"}},
        "combined_usage_object": usage,
        "response_cost": 7.2e-05,
        "billed_failed_attempts": (
            BilledFailedAttempt(attempted_retries=1, deployment_id="dep-anthropic", usage=usage, response_cost=7.2e-05),
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-openai", usage=usage, response_cost=4.8e-05),
        ),
    }
    exception = litellm.Timeout("Request timed out.", model="gpt-4.1", llm_provider="openai")
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await ProxyDBLogger(deployment_lookup=deployments.get).async_post_call_failure_hook(
            request_data=request_data,
            original_exception=exception,
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", user_id="u1"),
        )
    return [
        get_logging_payload(
            kwargs=call.kwargs["kwargs"],
            response_obj=exception,
            start_time=_TIMED_OUT_AT,
            end_time=_TIMED_OUT_AT + timedelta(seconds=11),
        )
        for call in mock_update_database.call_args_list
    ]


@pytest.mark.asyncio
async def test_attempt_rows_are_attributed_to_the_deployment_that_billed_them():
    """Regression since #47416: an earlier attempt that ran on another deployment was written with the
    final row's model, provider and api_base. Each attempt row names the deployment it ran on."""
    final_row, attempt_0, attempt_1 = await _spend_log_payloads_of_a_retried_timeout_across_a_fallback()

    assert (final_row["model"], final_row["custom_llm_provider"], final_row["model_id"]) == (
        "anthropic/claude-sonnet-4-6",
        "anthropic",
        "dep-anthropic",
    )
    assert final_row["api_base"] == "https://api.anthropic.com/v1/messages"
    assert (attempt_0["model"], attempt_0["custom_llm_provider"], attempt_0["model_id"], attempt_0["model_group"]) == (
        "anthropic/claude-sonnet-4-6",
        "anthropic",
        "dep-anthropic",
        "essay",
    )
    assert (attempt_1["model"], attempt_1["custom_llm_provider"], attempt_1["model_id"], attempt_1["model_group"]) == (
        "openai/gpt-4.1",
        "openai",
        "dep-openai",
        "essay-fallback",
    )
    assert attempt_1["api_base"] == "https://api.openai.com/v1"
    assert attempt_1["request_id"] == "call-1-attempt-1"
    assert attempt_1["spend"] == 4.8e-05


@pytest.mark.asyncio
async def test_attempt_rows_add_spend_but_not_requests_to_daily_spend():
    """Regression since #47416: one caller request with N billed earlier attempts counted N+1 requests in
    the daily spend tables. The attempt rows keep their spend, tokens and model usage and count zero requests."""
    payloads = await _spend_log_payloads_of_a_retried_timeout_across_a_fallback()
    prisma = MagicMock()
    prisma.get_request_status = MagicMock(return_value="failure")

    daily = [
        await DBSpendUpdateWriter()._common_add_spend_log_transaction_to_daily_transaction(
            payload=payload, prisma_client=prisma, type="user"
        )
        for payload in payloads
    ]

    assert all(row is not None for row in daily)
    assert [row["api_requests"] for row in daily if row is not None] == [1, 0, 0]
    assert [row["failed_requests"] for row in daily if row is not None] == [1, 0, 0]
    assert [row["spend"] for row in daily if row is not None] == [7.2e-05, 7.2e-05, 4.8e-05]
    assert [row["prompt_tokens"] for row in daily if row is not None] == [24, 24, 24]
    model_usage = [build_model_usage_transaction(payload) for payload in payloads]
    assert all(usage is not None for usage in model_usage), "attempt spend must still reach daily model usage"
    assert [usage.spend for usage in model_usage if usage is not None] == [7.2e-05, 7.2e-05, 4.8e-05]


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_carries_guardrail_info_from_litellm_metadata() -> None:
    """
    LIT-5650 regression: on a pre_call guardrail block the unified guardrail
    layer seeds request_data["litellm_metadata"], so the guardrail hook writes
    standard_logging_guardrail_information there, while the failure spend log
    is serialized from request_data["metadata"]. Blocked invocations still
    consume provider usage units, so the info must be carried over or the
    failure row logs guardrail_information: null.
    """
    logger = ProxyDBLogger()
    guardrail_info = [
        StandardLoggingGuardrailInformation(
            guardrail_name="bedrock-guard",
            guardrail_status="guardrail_intervened",
            guardrail_usage={"topicPolicyUnits": 1, "contentPolicyUnits": 1},
        )
    ]
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"original_key": "original_value"},
        "litellm_metadata": {"standard_logging_guardrail_information": list(map(proxy_recorded, guardrail_info))},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Violated guardrail policy"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
        assert metadata["standard_logging_guardrail_information"] == guardrail_info
        assert metadata["original_key"] == "original_value"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata_buckets", "expected_model_group"),
    [
        ({"metadata": {}, "litellm_metadata": {"model_group": "ws-budget-sock"}}, "ws-budget-sock"),
        ({"metadata": {"model_group": "caller-group"}, "litellm_metadata": {"model_group": "routed"}}, "caller-group"),
        ({"metadata": {}, "litellm_metadata": {}}, ""),
    ],
)
async def test_async_post_call_failure_hook_logs_the_routed_model_group_on_the_failure_row(
    metadata_buckets: dict[str, dict[str, str]], expected_model_group: str
):
    request_data: Final = {
        "model": "ws-budget-sock",
        "input": "Reply with exactly the word two",
        "proxy_server_request": {"request_id": "test_request_id"},
        **metadata_buckets,
    }

    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    await ProxyDBLogger(spend_writer=lambda: spend_writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=litellm.RateLimitError(message="crossed budget", llm_provider="", model="ws-budget-sock"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    row: Final = get_logging_payload(
        kwargs=spend_writer.update_database.call_args.kwargs["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert row["model_group"] == expected_model_group


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata_buckets", "expected_tags"),
    [
        ({"metadata": {}, "litellm_metadata": {"tags": ["ws-tag"]}}, ["ws-tag"]),
        ({"metadata": {"tags": ["caller-tag"]}, "litellm_metadata": {"tags": ["routed-tag"]}}, ["caller-tag"]),
        ({"metadata": {}, "litellm_metadata": {"tags": "not-a-list"}}, []),
        ({"metadata": {}, "litellm_metadata": {"tags": ["ws-tag", 1, {"a": 1}]}}, []),
    ],
)
async def test_async_post_call_failure_hook_logs_the_routed_tags_on_the_failure_row(
    metadata_buckets: dict[str, dict[str, object]], expected_tags: list[str]
):
    request_data: Final = {
        "model": "ws-budget-sock",
        "input": "Reply with exactly the word two",
        "proxy_server_request": {"request_id": "test_request_id"},
        **metadata_buckets,
    }

    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    await ProxyDBLogger(spend_writer=lambda: spend_writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=litellm.RateLimitError(message="crossed budget", llm_provider="", model="ws-budget-sock"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    row: Final = get_logging_payload(
        kwargs=spend_writer.update_database.call_args.kwargs["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert json.loads(row["request_tags"]) == expected_tags


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_does_not_clobber_guardrail_info_in_metadata():
    logger = ProxyDBLogger()
    metadata_bucket_info: Final = [
        proxy_recorded(StandardLoggingGuardrailInformation(guardrail_name="from-metadata-bucket"))
    ]
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"standard_logging_guardrail_information": metadata_bucket_info},
        "litellm_metadata": {
            "standard_logging_guardrail_information": [
                proxy_recorded(StandardLoggingGuardrailInformation(guardrail_name="from-litellm-bucket"))
            ]
        },
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Test exception"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
        assert metadata["standard_logging_guardrail_information"] == metadata_bucket_info


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_headers, caller_metadata, redaction_is_global, code_word_is_stored",
    [
        ({"x-litellm-enable-message-redaction": "true"}, {"user_id": "claude-code-session"}, False, False),
        ({"litellm-enable-message-redaction": "true"}, {}, False, False),
        ({"user-agent": "claude-cli"}, {"user_id": "claude-code-session"}, False, True),
        ({"user-agent": "claude-cli"}, {"headers": {"x-litellm-enable-message-redaction": "true"}}, False, False),
        ({"litellm-disable-message-redaction": "true"}, {"user_id": "claude-code-session"}, True, False),
    ],
    ids=[
        "enable_header_redacts",
        "legacy_enable_header_redacts",
        "no_header_stores_prompt",
        "caller_metadata_headers_still_apply",
        "disable_header_never_loosens_global_redaction",
    ],
)
async def test_async_post_call_failure_hook_honors_the_redaction_header_on_a_litellm_metadata_route(
    monkeypatch: pytest.MonkeyPatch,
    request_headers: dict[str, str],
    caller_metadata: dict[str, object],
    redaction_is_global: bool,
    code_word_is_stored: bool,
):
    monkeypatch.setenv("STORE_PROMPTS_IN_SPEND_LOGS", "true")
    monkeypatch.setattr(litellm, "turn_off_message_logging", redaction_is_global)
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    logger: Final = ProxyDBLogger(spend_writer=lambda: writer)
    request_input: Final = "The code word is VERMILION-42. Reply OK."
    body_metadata: Final = dict(caller_metadata)
    litellm_metadata_headers: Final = dict(request_headers)

    await logger.async_post_call_failure_hook(
        request_data={
            "model": "gpt-5.6",
            "input": request_input,
            "metadata": body_metadata,
            "litellm_metadata": {"headers": litellm_metadata_headers},
            "proxy_server_request": {
                "url": "http://localhost/v1/responses",
                "body": {
                    "model": "gpt-5.6",
                    "input": request_input,
                    "temperature": 7,
                    "metadata": body_metadata,
                    "litellm_metadata": {"headers": litellm_metadata_headers},
                },
            },
        },
        original_exception=Exception("temperature must be at most 2"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    row: Final = get_logging_payload(
        kwargs=writer.update_database.call_args.kwargs["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    stored_request: Final = json.loads(row["proxy_server_request"])
    assert stored_request["temperature"] == 7
    assert ("VERMILION-42" in row["proxy_server_request"]) is code_word_is_stored
    assert stored_request["metadata"].get("headers") == caller_metadata.get("headers")
    assert stored_request["litellm_metadata"]["headers"] == request_headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_metadata", "team_metadata", "code_word_is_stored"),
    [
        ({"store_prompts_in_spend_logs": False}, {}, False),
        ({}, {"store_prompts_in_spend_logs": False}, False),
        ({"store_prompts_in_spend_logs": True}, {"store_prompts_in_spend_logs": False}, False),
        ({}, {}, True),
    ],
)
async def test_async_post_call_failure_hook_honors_key_and_team_prompt_storage(
    monkeypatch: pytest.MonkeyPatch,
    key_metadata: dict[str, object],
    team_metadata: dict[str, object],
    code_word_is_stored: bool,
):
    monkeypatch.setenv("STORE_PROMPTS_IN_SPEND_LOGS", "true")
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    request_input: Final = "The code word is VERMILION-42. Reply OK."

    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data={
            "model": "gpt-5.6",
            "input": request_input,
            "litellm_metadata": {},
            "proxy_server_request": {
                "url": "http://localhost/v1/responses",
                "body": {"model": "gpt-5.6", "input": request_input},
            },
        },
        original_exception=Exception("temperature must be at most 2"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", metadata=key_metadata, team_metadata=team_metadata),
    )

    row: Final = get_logging_payload(
        kwargs=writer.update_database.call_args.kwargs["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert ("VERMILION-42" in row["proxy_server_request"]) is code_word_is_stored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "used_client_oauth_token, custom_llm_provider, expected",
    [(True, "anthropic", True), (True, "bedrock", False), (False, "anthropic", False)],
)
async def test_async_post_call_failure_hook_carries_used_client_oauth_token_from_litellm_metadata(
    used_client_oauth_token: bool, custom_llm_provider: str, expected: bool
):
    """
    /v1/messages and /v1/responses stamp the proxy's own fields into request_data["litellm_metadata"]
    and leave request_data["metadata"] to the caller's native metadata, so a failed request on those
    routes wrote a spend row whose used_client_oauth_token was null instead of the stamped value
    """
    logger = ProxyDBLogger()
    request_data = {
        "model": "claude-sonnet-5",
        "custom_llm_provider": custom_llm_provider,
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"user_id": "anthropic-native-metadata"},
        "litellm_metadata": {"used_client_oauth_token": used_client_oauth_token},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

    call_kwargs = mock_update_database.call_args[1]["kwargs"]
    assert call_kwargs["litellm_params"]["metadata"]["user_id"] == "anthropic-native-metadata"
    payload = get_logging_payload(
        kwargs=call_kwargs, response_obj={}, start_time=datetime.now(), end_time=datetime.now()
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata_buckets, expected",
    [
        (
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"used_client_oauth_token": False}},
            False,
        ),
        ({"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_id": "caller"}}, None),
        ({"metadata": {"used_client_oauth_token": "yes"}}, None),
    ],
)
async def test_async_post_call_failure_hook_never_lets_caller_metadata_set_used_client_oauth_token(
    metadata_buckets: dict, expected: bool | None
):
    """
    On /v1/messages and /v1/responses the request's own metadata field belongs to the caller, so a
    used_client_oauth_token they put there must never outrank the proxy's stamp or stand in for a missing one
    """
    logger = ProxyDBLogger()
    request_data = {
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "messages": [{"role": "user", "content": "Hello"}],
        "proxy_server_request": {"request_id": "test_request_id"},
        **metadata_buckets,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

    payload = get_logging_payload(
        kwargs=mock_update_database.call_args[1]["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_route, metadata_buckets, expected",
    [
        (
            "/v1/chat/completions",
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_api_key_hash": "guardrail"}},
            True,
        ),
        (
            "/v1/messages",
            {"metadata": {"used_client_oauth_token": True}, "litellm_metadata": {"user_api_key_hash": "proxy"}},
            None,
        ),
    ],
)
async def test_async_post_call_failure_hook_reads_used_client_oauth_token_from_the_routes_stamped_bucket(
    request_route: str, metadata_buckets: dict, expected: bool | None
):
    logger = ProxyDBLogger()
    request_data = {
        "model": "claude-sonnet-5",
        "custom_llm_provider": "anthropic",
        "messages": [{"role": "user", "content": "Hello"}],
        "proxy_server_request": {"request_id": "test_request_id"},
        **metadata_buckets,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("rate limited"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", request_route=request_route),
        )

    payload = get_logging_payload(
        kwargs=mock_update_database.call_args[1]["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert json.loads(payload["metadata"])["used_client_oauth_token"] is expected



@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_route, body",
    [
        (
            "/cursor/chat/completions",
            {
                "input": "Hello",
                "metadata": {"requester_ip_address": "203.0.113.9", "user_agent": "spoofed"},
                "litellm_metadata": {"requester_ip_address": "127.0.0.1", "user_agent": "Cursor/1.0"},
            },
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "metadata": {"requester_ip_address": "127.0.0.1", "user_agent": "Cursor/1.0"},
                "litellm_metadata": {"requester_ip_address": "203.0.113.9", "user_agent": "spoofed"},
            },
        ),
    ],
)
async def test_async_post_call_failure_hook_logs_the_proxy_stamped_ip_and_user_agent(request_route: str, body: dict):
    request_data = {
        "model": "gpt-4o",
        "proxy_server_request": {"request_id": "test_request_id"},
        **body,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await ProxyDBLogger().async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("invalid api key"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", request_route=request_route),
        )

    payload = get_logging_payload(
        kwargs=mock_update_database.call_args[1]["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    assert payload["requester_ip_address"] == "127.0.0.1"
    assert json.loads(payload["metadata"])["user_agent"] == "Cursor/1.0"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_bills_guardrail_cost_on_blocked_request() -> None:
    """LIT-5651: a request blocked by a guardrail never reaches the LLM, but the
    guardrail invocation itself is billed by the provider. The failure row must
    charge that cost against the key instead of recording zero spend."""
    logger = ProxyDBLogger()
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {
            "standard_logging_guardrail_information": [
                proxy_recorded(
                    StandardLoggingGuardrailInformation(
                        guardrail_name="bedrock-guard",
                        guardrail_status="guardrail_intervened",
                        guardrail_usage={"topicPolicyUnits": 1, "contentPolicyUnits": 1},
                        guardrail_cost=0.0003,
                    )
                )
            ]
        },
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Violated guardrail policy"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        assert mock_update_database.call_args[1]["response_cost"] == pytest.approx(0.0003)
        row_info: Final = request_data["litellm_params"]["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_name"] for entry in row_info] == ["bedrock-guard"]


_KEY: Final = "standard_logging_guardrail_information"
_CLIENT_MADE: Final = {"guardrail_name": "client-made", "guardrail_cost": 1000.0}
_PROXY_RECORDED: Final = proxy_recorded(
    StandardLoggingGuardrailInformation(guardrail_name="real-scan", guardrail_cost=0.0003)
)
_PROXY_FREE: Final = proxy_recorded(StandardLoggingGuardrailInformation(guardrail_name="free-scan", guardrail_cost=0.0))
_PROXY_OTHER: Final = proxy_recorded(
    StandardLoggingGuardrailInformation(guardrail_name="other-scan", guardrail_cost=0.0005)
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("buckets", "expected_cost", "expected_row"),
    [
        ({"metadata": [_CLIENT_MADE]}, 0.0, ()),
        ({"litellm_metadata": [_CLIENT_MADE]}, 0.0, ()),
        ({"metadata": _CLIENT_MADE}, 0.0, ()),
        ({"metadata": [{"guardrail_cost": 1e308}, {"guardrail_cost": 1e308}]}, 0.0, ()),
        ({"metadata": [_PROXY_RECORDED, _CLIENT_MADE]}, 0.0003, (_PROXY_RECORDED,)),
        ({"litellm_metadata": [_CLIENT_MADE, _PROXY_RECORDED]}, 0.0003, (_PROXY_RECORDED,)),
        ({"metadata": [_CLIENT_MADE], "litellm_metadata": [_PROXY_RECORDED]}, 0.0003, (_PROXY_RECORDED,)),
        ({"metadata": [_PROXY_FREE, _CLIENT_MADE]}, 0.0, (_PROXY_FREE,)),
        ({"metadata": _PROXY_RECORDED}, 0.0003, (_PROXY_RECORDED,)),
        ({"metadata": [_PROXY_RECORDED], "litellm_metadata": [_PROXY_OTHER]}, 0.0003, (_PROXY_RECORDED,)),
    ],
    ids=["meta", "litellm", "bare_dict", "inf", "mixed", "mixed_lm", "split", "free", "proxy_dict", "both_marked"],
)
async def test_failed_request_bills_only_guardrail_cost_the_proxy_recorded(
    buckets: Mapping[str, object],
    expected_cost: float,
    expected_row: tuple[StandardLoggingGuardrailInformation, ...],
) -> None:
    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    request_data: Final = {
        "model": "gpt-4",
        "standard_logging_object": {},
        **{name: {_KEY: value} for name, value in buckets.items()},
    }

    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("rejected"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    billed: Final = writer.update_database.call_args.kwargs
    snapshot: Final = billed["kwargs"]["standard_logging_object"].get("guardrail_information") or ()
    assert billed["response_cost"] == expected_cost
    assert billed["kwargs"]["litellm_params"]["metadata"].get(_KEY) == (list(expected_row) or None)
    assert tuple(snapshot) == expected_row


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("buckets", "expected_cost", "expected_row"),
    [
        ({"metadata": [_CLIENT_MADE]}, 1000.0, [_CLIENT_MADE]),
        ({"litellm_metadata": [_CLIENT_MADE]}, 1000.0, [_CLIENT_MADE]),
        ({"metadata": [_PROXY_RECORDED, _CLIENT_MADE]}, 1000.0003, [_PROXY_RECORDED, _CLIENT_MADE]),
        ({"metadata": [_CLIENT_MADE], "litellm_metadata": [_PROXY_RECORDED]}, 1000.0, [_CLIENT_MADE]),
    ],
    ids=["meta", "litellm", "mixed", "split"],
)
async def test_custom_guardrail_billing_keeps_entries_added_after_request_setup(
    buckets: Mapping[str, object],
    expected_cost: float,
    expected_row: list[Mapping[str, object]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = ConfigGeneralSettings.model_validate({"bill_all_guardrail_entries_on_failure": True})
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", settings.model_dump(exclude_unset=True))
    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    request_data: Final = {
        "model": "gpt-4",
        "standard_logging_object": {},
        **{name: {_KEY: [{"guardrail_cost": 1.25}]} for name in buckets},
    }
    prepare_custom_guardrail_billing(request_data)
    for name, value in buckets.items():
        assert _KEY not in request_data[name]
        request_data[name][_KEY] = value

    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("rejected"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    billed: Final = writer.update_database.call_args.kwargs
    assert billed["response_cost"] == pytest.approx(expected_cost)
    assert billed["kwargs"]["litellm_params"]["metadata"].get(_KEY) == expected_row
    assert billed["kwargs"]["standard_logging_object"].get("guardrail_information") == expected_row


@pytest.mark.asyncio
@pytest.mark.parametrize("include_custom", [True, False])
async def test_early_failure_snapshot_excludes_unbilled_guardrail_prices(
    include_custom: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"bill_all_guardrail_entries_on_failure": include_custom}
    )
    writer = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    previous = {
        "guardrail_name": "earlier",
        "guardrail_usage": {"text": 2},
        "guardrail_cost": 1.25,
        "guardrail_cost_by_unit": {"text": 1.25},
    }
    recorded = proxy_recorded(
        StandardLoggingGuardrailInformation(
            guardrail_name="real-scan",
            guardrail_usage={"text": 1},
            guardrail_cost=0.0003,
            guardrail_cost_by_unit={"text": 0.0003},
        )
    )
    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data={
            "model": "test",
            "metadata": {_KEY: [previous, recorded]},
            "standard_logging_object": {
                "metadata": {},
                "model_map_information": {},
                "guardrail_information": [previous],
            },
        },
        original_exception=Exception("rejected"),
        user_api_key_dict=UserAPIKeyAuth(),
    )
    billed = writer.update_database.call_args.kwargs
    assert billed["response_cost"] == pytest.approx(0.0003)
    assert billed["kwargs"]["standard_logging_object"]["guardrail_information"] == [
        {**previous, "guardrail_cost_in_spend": False},
        recorded,
    ]
    now = datetime(2026, 11, 27, tzinfo=timezone.utc)
    payload = get_logging_payload(
        kwargs=billed["kwargs"],
        response_obj=Exception("rejected"),
        start_time=now,
        end_time=now,
    )
    increments = _sum_usage_unit_increments([payload])
    assert {k.guardrail_id: v.cost for k, v in increments.items()} == {
        "earlier": 0.0,
        "real-scan": pytest.approx(0.0003),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("include_custom", "prepared", "expected_ids", "expected_costs"),
    [
        (False, False, ["real-scan"], {"real-scan": pytest.approx(0.0003)}),
        (True, False, ["real-scan"], {"real-scan": pytest.approx(0.0003)}),
        (
            True,
            True,
            ["spoof-scan", "real-scan"],
            {"spoof-scan": pytest.approx(1000.0), "real-scan": pytest.approx(0.0003)},
        ),
    ],
    ids=["default_excludes_unmarked", "opt_out_without_setup_excludes_unmarked", "opt_out_after_setup_keeps_custom"],
)
async def test_failure_spend_log_and_daily_rollup_exclude_unmarked_entries_from_litellm_metadata(
    include_custom: bool,
    prepared: bool,
    expected_ids: list[str],
    expected_costs: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings", {"bill_all_guardrail_entries_on_failure": include_custom}
    )
    unmarked: Final = {
        "guardrail_name": "spoof-scan",
        "guardrail_usage": {"text": 1},
        "guardrail_cost": 1000.0,
        "guardrail_cost_by_unit": {"text": 1000.0},
    }
    recorded: Final = proxy_recorded(
        StandardLoggingGuardrailInformation(
            guardrail_name="real-scan",
            guardrail_usage={"text": 1},
            guardrail_cost=0.0003,
            guardrail_cost_by_unit={"text": 0.0003},
        )
    )
    request_data: dict[str, object] = {
        "model": "claude-sonnet-5",
        "litellm_metadata": {"user_api_key_hash": "k-hash", _KEY: [unmarked, recorded]},
        "litellm_params": {"litellm_metadata": {"user_api_key_hash": "k-hash", _KEY: [unmarked, recorded]}},
    }
    if prepared:
        prepare_custom_guardrail_billing(request_data)
        lm = request_data["litellm_metadata"]
        assert isinstance(lm, dict)
        lm[_KEY] = [unmarked, recorded]

    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("rejected"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    billed: Final = writer.update_database.call_args.kwargs
    now: Final = datetime(2026, 11, 27, tzinfo=timezone.utc)
    payload: Final = get_logging_payload(
        kwargs=billed["kwargs"],
        response_obj=Exception("rejected"),
        start_time=now,
        end_time=now,
    )
    logged_info: Final = json.loads(payload["metadata"])["guardrail_information"]
    assert [entry["guardrail_name"] for entry in logged_info] == expected_ids
    increments: Final = _sum_usage_unit_increments([payload])
    assert {key.guardrail_id: inc.cost for key, inc in increments.items()} == expected_costs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "expected_cost"),
    [
        ("passthrough_no_initial_metadata", 5.0),
        ("chat_hook_writes_litellm_metadata", 5.0),
        ("chat_hook_reassigns_plain_metadata", 5.0),
        ("passthrough_post_call_carry_info", 5.0),
        ("forged_json_unprepared", 0.0),
    ],
)
async def test_opt_out_custom_guardrail_billing_survives_hook_and_passthrough_shapes(
    scenario: str,
    expected_cost: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"bill_all_guardrail_entries_on_failure": True})
    custom_raw: Final = {"guardrail_name": "custom-raw", "guardrail_cost": 5.0}
    logging_obj: Final = LiteLLMLoggingObj(
        model="gpt-4",
        messages=[],
        stream=False,
        call_type="pass_through_endpoint",
        start_time=datetime(2026, 11, 27, tzinfo=timezone.utc),
        litellm_call_id="call-opt-out",
        function_id="fn-opt-out",
    )
    if scenario == "passthrough_no_initial_metadata":
        request_data: dict[str, object] = {"model": "gpt-4", "litellm_logging_obj": logging_obj}
        prepare_custom_guardrail_billing(request_data)
        request_data["metadata"] = {_KEY: [custom_raw]}
    elif scenario == "chat_hook_writes_litellm_metadata":
        request_data = {"model": "gpt-4", "metadata": {}, "proxy_server_request": {"url": "/v1/chat/completions"}}
        prepare_custom_guardrail_billing(request_data)
        request_data["litellm_metadata"] = {_KEY: [custom_raw]}
    elif scenario == "chat_hook_reassigns_plain_metadata":
        request_data = {"model": "gpt-4", "metadata": {}, "proxy_server_request": {"url": "/v1/chat/completions"}}
        prepare_custom_guardrail_billing(request_data)
        request_data["metadata"] = {_KEY: [custom_raw]}
    elif scenario == "passthrough_post_call_carry_info":
        prepared_body: dict[str, object] = {"model": "gpt-4", "litellm_logging_obj": logging_obj}
        prepare_custom_guardrail_billing(prepared_body)
        request_data = {"model": "gpt-4", "litellm_logging_obj": logging_obj}
        _carry_guardrail_logging_info(request_data, {"metadata": {_KEY: [custom_raw]}})
    else:
        request_data = {
            "model": "gpt-4",
            "metadata": {_KEY: [custom_raw]},
            "proxy_server_request": {"forged": True},
            "litellm_logging_obj": {"forged": True},
        }

    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("blocked"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    assert writer.update_database.call_args.kwargs["response_cost"] == pytest.approx(expected_cost)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("include_custom", "prepared", "expected_cost"),
    [
        (True, True, 5.0),
        (True, False, 0.0),
        (False, True, 0.0),
    ],
)
async def test_opt_out_custom_guardrail_billing_with_disable_error_logs_and_cost_helper(
    include_custom: bool,
    prepared: bool,
    expected_cost: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"bill_all_guardrail_entries_on_failure": include_custom, "disable_error_logs": True},
    )
    request_data: dict[str, object] = {
        "model": "gpt-4",
        "metadata": {},
        "proxy_server_request": {"url": "/v1/chat/completions"},
    }
    if prepared:
        prepare_custom_guardrail_billing(request_data)
    request_data["metadata"] = {_KEY: [{"guardrail_name": "custom-raw", "guardrail_cost": 5.0}]}

    assert failure_row_response_cost(request_data) == pytest.approx(expected_cost)

    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("blocked"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    if expected_cost > 0:
        writer.update_database.assert_awaited_once()
        assert writer.update_database.call_args.kwargs["response_cost"] == pytest.approx(expected_cost)
    else:
        writer.update_database.assert_not_called()


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_adds_guardrail_cost_to_recovered_stream_cost() -> None:
    logger = ProxyDBLogger()
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {
            "standard_logging_guardrail_information": [
                proxy_recorded(
                    StandardLoggingGuardrailInformation(
                        guardrail_name="bedrock-guard", guardrail_status="success", guardrail_cost=0.0003
                    )
                )
            ]
        },
        "proxy_server_request": {"request_id": "test_request_id"},
        "combined_usage_object": Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        "response_cost": 0.001,
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("stream broke mid-flight"),
            user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
        )

        assert mock_update_database.call_args[1]["response_cost"] == pytest.approx(0.0013)
        row_info: Final = request_data["litellm_params"]["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_name"] for entry in row_info] == ["bedrock-guard"]


def _failed_image_call(litellm_metadata: Mapping[str, object], response_cost: float) -> dict[str, object]:
    return {
        "model": "gemini-scripted-image",
        "custom_llm_provider": "gemini",
        "litellm_params": {"litellm_metadata": dict(litellm_metadata)},
        "exception": UnservedImageError(
            message="Gemini answered with text and no image",
            model="gemini-scripted-image",
            llm_provider="gemini",
            response=httpx.Response(422, request=httpx.Request("POST", "https://gemini.invalid")),
            billed_answer=litellm.ImageResponse(),
        ),
        "combined_usage_object": Usage(prompt_tokens=12, completion_tokens=25, total_tokens=37),
        "response_cost": response_cost,
    }


_PROBE_METADATA: Final = HealthCheckHelpers.update_model_params_with_health_check_tracking_information(
    {"model": "gemini/gemini-scripted-image"}
)["litellm_metadata"]


def _biller_writing_to(spend_writer: DBSpendUpdateWriter) -> HealthProbeFailureBiller:
    legacy_logger: Final = ProxyDBLogger(spend_writer=lambda: spend_writer)

    async def bill(auth: UserAPIKeyAuth, exception: Exception, request_data: dict[str, object]) -> None:
        await legacy_logger.async_post_call_failure_hook(
            request_data=request_data, original_exception=exception, user_api_key_dict=auth
        )

    return HealthProbeFailureBiller(bill=bill)


@pytest.mark.asyncio
async def test_a_failed_health_probe_that_billed_the_provider_gets_a_failure_spend_row():
    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    now: Final = datetime.now(timezone.utc)

    await _biller_writing_to(spend_writer).async_log_failure_event(
        _failed_image_call(_PROBE_METADATA, 0.000274), None, now, now
    )

    write: Final = spend_writer.update_database.call_args.kwargs
    row: Final = get_logging_payload(kwargs=write["kwargs"], response_obj={}, start_time=now, end_time=now)
    assert write["response_cost"] == pytest.approx(0.000274)
    assert (row["status"], row["api_key"]) == ("failure", _PROBE_METADATA["user_api_key"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_metadata", "response_cost"),
    [
        pytest.param(_PROBE_METADATA, 0.0, id="probe-that-billed-nothing"),
        pytest.param({"user_api_key": "hashed-caller-key"}, 0.000274, id="caller-request"),
    ],
)
async def test_a_failure_event_writes_no_row_unless_a_health_probe_billed_the_provider(  # test-quality-ok: update_database is the DB write boundary, so whether it is awaited is the observable outcome
    litellm_metadata: Mapping[str, object], response_cost: float
):
    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    now: Final = datetime.now(timezone.utc)

    await _biller_writing_to(spend_writer).async_log_failure_event(
        _failed_image_call(litellm_metadata, response_cost), None, now, now
    )

    spend_writer.update_database.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "snapshot_guardrail_information, expected_guardrail_names",
    [
        (None, ["detect-only-scanner"]),
        ([], ["detect-only-scanner"]),
        (
            [{"guardrail_name": "logged-before-the-failure", "guardrail_status": "success"}],
            ["logged-before-the-failure", "detect-only-scanner"],
        ),
    ],
)
async def test_async_post_call_failure_hook_keeps_a_guardrail_verdict_recorded_after_the_failure_was_logged(
    snapshot_guardrail_information: list[dict[str, str]] | None, expected_guardrail_names: list[str]
) -> None:
    """
    A provider that drops a live stream mid-flight gets the failure logged at once, and only then does the
    post_call scan of the chunks the client already received record its verdict, so the failure row showed no
    guardrail at all while billing the scan's cost
    """
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    logger: Final = ProxyDBLogger(spend_writer=lambda: writer)
    failure_snapshot: Final = {
        "metadata": {},
        "hidden_params": {},
        "model_map_information": {},
        "guardrail_information": snapshot_guardrail_information,
    }

    await logger.async_post_call_failure_hook(
        request_data={
            "model": "gpt-5.6-sol",
            "messages": [{"role": "user", "content": "Hello"}],
            "metadata": {
                "standard_logging_guardrail_information": [
                    proxy_recorded(
                        StandardLoggingGuardrailInformation(
                            guardrail_name="detect-only-scanner", guardrail_status="success"
                        )
                    )
                ]
            },
            "litellm_logging_obj": SimpleNamespace(
                model_call_details={"standard_logging_object": failure_snapshot}, litellm_trace_id="trace-1"
            ),
        },
        original_exception=Exception("provider dropped the stream"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    row: Final = get_logging_payload(
        kwargs=writer.update_database.call_args.kwargs["kwargs"],
        response_obj={},
        start_time=datetime.now(),
        end_time=datetime.now(),
    )
    logged_guardrails: Final = json.loads(row["metadata"])["guardrail_information"]
    assert [entry["guardrail_name"] for entry in logged_guardrails] == expected_guardrail_names
    assert failure_snapshot["guardrail_information"] == snapshot_guardrail_information


@pytest.mark.asyncio
@pytest.mark.parametrize(("tracking_disabled", "expected_end_user_id"), [(True, None), (None, "session-abc123")])
async def test_async_post_call_failure_hook_records_end_user_only_while_end_user_cost_tracking_is_on(
    monkeypatch: pytest.MonkeyPatch, tracking_disabled: bool | None, expected_end_user_id: str | None
):
    monkeypatch.setattr(litellm, "disable_end_user_cost_tracking", tracking_disabled)
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()

    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data={"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "Hello"}]},
        original_exception=Exception("provider rejected the key"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", end_user_id="session-abc123"),
    )

    assert writer.update_database.call_args.kwargs["end_user_id"] == expected_end_user_id


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_non_llm_route():
    # Setup
    logger = ProxyDBLogger()

    # Mock user_api_key_dict with a non-LLM route
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        key_alias="test_alias",
        user_email="test@example.com",
        user_id="test_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        team_alias="test_team_alias",
        end_user_id="test_end_user_id",
        request_route="/custom/route",  # Non-LLM route
    )

    # Mock request data
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"original_key": "original_value"},
        "proxy_server_request": {"request_id": "test_request_id"},
    }

    # Mock exception
    original_exception = Exception("Test exception")

    # Mock update_database function
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        # Call the method
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )

        # Assert that update_database was NOT called for non-LLM routes
        mock_update_database.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "call_type", "written"),
    [
        ("/azure-search", CallTypes.pass_through.value, True),
        ("/unregistered-search", CallTypes.acompletion.value, False),
        ("/key/generate", CallTypes.pass_through.value, False),
        ("/team/new", CallTypes.pass_through.value, False),
        ("/unregistered-search", CallTypes.pass_through.value, False),
        ("/azure-search/", CallTypes.pass_through.value, True),
        ("/configured-search/indexes/docs", CallTypes.pass_through.value, True),
        ("/queue/chat/completions", CallTypes.acompletion.value, True),
        (None, CallTypes.acompletion.value, True),
    ],
)
async def test_async_post_call_failure_hook_tracks_config_defined_pass_through_route(
    route: str | None, call_type: str, written: bool
) -> None:
    api_base: Final = "http://upstream.example/indexes/x/docs/search"
    request_data: Final = {
        "model": "azure-search",
        "call_type": call_type,
        "litellm_params": {"api_base": api_base, "metadata": {}},
    }
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test_api_key",
        request_route=route,
    )

    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)
    with patch.dict(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes", clear=True
    ):
        InitPassThroughEndpointHelpers.add_exact_path_route(
            app=FastAPI(),
            path="/azure-search",
            target=api_base,
            custom_headers={},
            forward_headers=False,
            merge_query_params=False,
            dependencies=[],
            cost_per_request=None,
            endpoint_id="configured-exact",
        )
        InitPassThroughEndpointHelpers.add_subpath_route(
            app=FastAPI(),
            path="/configured-search",
            target=api_base,
            custom_headers={},
            forward_headers=False,
            merge_query_params=False,
            dependencies=[],
            cost_per_request=None,
            endpoint_id="configured-subpath",
        )
        await ProxyDBLogger(spend_writer=lambda: spend_writer).async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Provider error"),
            user_api_key_dict=user_api_key_dict,
        )

        assert spend_writer.update_database.await_count == (1 if written else 0)
        if not written:
            return
        call_args: Final = spend_writer.update_database.call_args
        assert call_args.kwargs["kwargs"]["litellm_params"]["api_base"] == api_base
        assert call_args.kwargs["kwargs"]["litellm_params"]["metadata"]["status"] == "failure"


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/guardrails/apply_guardrail", "/apply_guardrail"])
async def test_async_post_call_failure_hook_logs_a_failure_the_guardrail_endpoint_marked(route: str) -> None:
    verdict: Final = [
        proxy_recorded(
            StandardLoggingGuardrailInformation(
                guardrail_name="bedrock-guard", guardrail_status="guardrail_intervened", guardrail_cost=0.00075
            )
        )
    ]
    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)

    await ProxyDBLogger(spend_writer=lambda: spend_writer).async_post_call_failure_hook(
        request_data={
            "metadata": {"standard_logging_guardrail_information": verdict},
            GUARDRAIL_ENDPOINT_FAILURE_KEY: GUARDRAIL_ENDPOINT_FAILURE,
        },
        original_exception=HTTPException(status_code=400, detail="Violated guardrail policy"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", request_route=route),
    )

    assert spend_writer.update_database.await_count == 1
    written: Final = spend_writer.update_database.call_args.kwargs
    assert written["response_cost"] == 0.00075
    assert written["kwargs"]["litellm_params"]["metadata"]["status"] == "failure"
    assert written["kwargs"]["litellm_params"]["metadata"]["standard_logging_guardrail_information"] == verdict


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", [None, True, "litellm_guardrail_endpoint_failure"])
async def test_async_post_call_failure_hook_skips_a_guardrail_endpoint_failure_the_endpoint_did_not_mark(  # test-quality-ok: update_database is the DB write boundary, so whether it is awaited is the observable outcome
    marker: object,
) -> None:
    spend_writer: Final = create_autospec(DBSpendUpdateWriter, instance=True)

    await ProxyDBLogger(spend_writer=lambda: spend_writer).async_post_call_failure_hook(
        request_data={"guardrail_name": "bedrock-guard", "text": "hello", GUARDRAIL_ENDPOINT_FAILURE_KEY: marker},
        original_exception=HTTPException(status_code=401, detail="Authentication Error"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", request_route="/apply_guardrail"),
    )

    assert spend_writer.update_database.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "route", "written"),
    [
        ("litellm-dashboard", "/key/list", False),
        ("litellm-dashboard", "/v2/user/info", False),
        ("litellm-dashboard", "/chat/completions", True),
        ("team-1", "/key/list", True),
        (None, "/key/list", True),
    ],
)
async def test_async_post_call_failure_hook_skips_dashboard_session_info_route_failures(  # test-quality-ok: update_database is the DB write boundary, so whether it is awaited is the observable outcome
    team_id: str | None, route: str, written: bool
) -> None:
    """An expired Admin UI session key refetching dashboard info routes must not
    write a failure SpendLog row, while its LLM calls and other keys' info calls still do."""
    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await ProxyDBLogger().async_post_call_failure_hook(
            request_data={},
            original_exception=Exception("Authentication Error - Expired Key"),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-session", team_id=team_id, request_route=route),
        )

    assert mock_update_database.await_count == (1 if written else 0)


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_releases_budget_reservation_before_route_skip():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        request_route="/custom/route",
        budget_reservation=budget_reservation,
    )

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_release_budget_reservation,
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
    ):
        await logger.async_post_call_failure_hook(
            request_data={},
            original_exception=Exception("Test exception"),
            user_api_key_dict=user_api_key_dict,
        )

        assert mock_release_budget_reservation.await_count == 1
        assert (
            mock_release_budget_reservation.await_args.kwargs["budget_reservation"]
            is user_api_key_dict.budget_reservation
        )
        mock_update_database.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_tool_call_inside_the_request_leaves_the_requests_budget_reservation_open() -> None:
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test_api_key",
        request_route="/custom/route",
        budget_reservation={"reserved_cost": 0.5, "entries": []},
    )

    async def fail(error: str) -> None:
        await ProxyDBLogger().async_post_call_failure_hook(
            request_data={}, original_exception=Exception(error), user_api_key_dict=user_api_key_dict
        )

    with nested_tool_call_failure():
        await fail("tool failed")
    assert user_api_key_dict.budget_reservation is not None
    assert user_api_key_dict.budget_reservation.get("finalized") is None

    await fail("request failed")
    assert user_api_key_dict.budget_reservation.get("finalized") is True


@pytest.mark.asyncio
async def test_should_continue_failure_tracking_when_budget_release_fails():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        team_id="test_team_id",
        request_route="/chat/completions",
        budget_reservation=budget_reservation,
    )

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
            side_effect=RuntimeError("redis unavailable"),
        ) as mock_release_budget_reservation,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback._invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
        ) as mock_invalidate_budget_reservation_counters,
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.verbose_proxy_logger.exception",
        ) as mock_log_exception,
    ):
        await logger.async_post_call_failure_hook(
            request_data={
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Hello"}],
            },
            original_exception=Exception("provider failed"),
            user_api_key_dict=user_api_key_dict,
        )

        assert mock_release_budget_reservation.await_count == 1
        assert (
            mock_release_budget_reservation.await_args.kwargs["budget_reservation"]
            is user_api_key_dict.budget_reservation
        )
        assert mock_invalidate_budget_reservation_counters.await_count == 1
        assert (
            mock_invalidate_budget_reservation_counters.await_args.kwargs["budget_reservation"]
            is user_api_key_dict.budget_reservation
        )
        assert user_api_key_dict.budget_reservation["finalized"] is True
        mock_log_exception.assert_called_once()
        mock_update_database.assert_called_once()


@pytest.mark.asyncio
async def test_track_cost_callback_releases_budget_reservation_when_spend_tracking_skips():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_auth = UserAPIKeyAuth(budget_reservation=budget_reservation)

    kwargs = {
        "model": "gpt-4",
        "litellm_params": {
            "metadata": {
                "user_api_key_auth": user_api_key_auth,
            },
        },
        "standard_logging_object": {
            "response_cost": 0.1,
            "request_tags": None,
        },
        "stream": False,
    }

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
        new_callable=AsyncMock,
    ) as mock_release_budget_reservation:
        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )


@pytest.mark.asyncio
async def test_track_cost_callback_releases_budget_reservation_when_response_cost_missing():
    logger = ProxyDBLogger()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    user_api_key_auth = UserAPIKeyAuth(budget_reservation=budget_reservation)

    kwargs = {
        "model": "gpt-4",
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key_auth": user_api_key_auth,
            },
        },
        "standard_logging_object": {
            "response_cost": None,
            "response_cost_failure_debug_info": "missing custom price",
            "request_tags": None,
        },
        "stream": False,
    }

    with (
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging,
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_release_budget_reservation,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )


def test_get_budget_reservation_from_metadata_handles_dict_auth_object():
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    assert _get_budget_reservation_from_metadata(metadata={"user_api_key_auth": dict(UserAPIKeyAuth())}) is None
    assert (
        _get_budget_reservation_from_metadata(
            metadata={"user_api_key_auth": UserAPIKeyAuth(budget_reservation=budget_reservation)}
        )
        == budget_reservation
    )
    assert (
        _get_budget_reservation_from_metadata(
            metadata={"user_api_key_auth": dict(UserAPIKeyAuth(budget_reservation=budget_reservation))}
        )
        == budget_reservation
    )
    assert (
        _get_budget_reservation_from_metadata(metadata={"user_api_key_budget_reservation": budget_reservation})
        is budget_reservation
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "expected_scope"),
    [
        (
            {
                "user_api_key_auth": UserAPIKeyAuth(
                    committed_budget_spend=CommittedBudgetSpend(
                        counter_keys=EntitySpendCounterKeys(key="spend:key:test_api_key")
                    )
                )
            },
            EntitySpendCounterKeys(key="spend:key:test_api_key"),
        ),
        ({}, EntitySpendCounterKeys()),
    ],
)
async def test_charge_moves_only_the_committed_counters_auth_named_as_budgeted(metadata, expected_scope):
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    increment_spend_counters = AsyncMock()

    await _update_database_and_spend_counters(
        proxy_logging_obj=proxy_logging_obj,
        increment_spend_counters=increment_spend_counters,
        user_api_key="test_api_key",
        user_id="test_user_id",
        end_user_id=None,
        team_id="test_team_id",
        org_id="test_org_id",
        kwargs={"litellm_params": {"metadata": metadata}},
        completion_response=None,
        start_time=datetime.now(),
        end_time=datetime.now(),
        response_cost=0.2,
        budget_reservation=None,
    )

    assert increment_spend_counters.await_args.kwargs["committed_spend_scope"] == expected_scope


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tracked", "expected_key", "expected_org"),
    [(True, pytest.approx(1.2), pytest.approx(2.2)), (False, 1.0, 2.0)],
)
async def test_charge_with_no_auth_on_its_row_moves_the_committed_counters_that_exist(
    tracked, expected_key, expected_org
):
    """A background response is billed from its creator's stored attribution, after the request's auth is gone."""
    from litellm.proxy.proxy_server import increment_spend_counters

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    spend_counter_store: Final = SpendCounterStore(connect(None).spend_counters())
    spend_counter_store.set_local("spend:committed:key:test_api_key", 1.0)
    spend_counter_store.set_local("spend:committed:org:test_org_id", 2.0)

    with (
        patch("litellm.proxy.hooks.proxy_track_cost_callback.committed_spend_tracked", return_value=tracked),
        patch("litellm.proxy.proxy_server.spend_counter_store", spend_counter_store),
        patch(
            "litellm.proxy.spend_tracking.committed_spend.SpendCounterReseed.from_db",
            AsyncMock(return_value=50.0),
        ),
    ):
        await _update_database_and_spend_counters(
            proxy_logging_obj=proxy_logging_obj,
            increment_spend_counters=increment_spend_counters,
            user_api_key="test_api_key",
            user_id="test_user_id",
            end_user_id=None,
            team_id="test_team_id",
            org_id="test_org_id",
            kwargs={"litellm_params": {"metadata": {"user_api_key_hash": "test_api_key"}}},
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.2,
            budget_reservation=None,
        )

    cached: Final = spend_counter_store.get_local
    assert cached("spend:committed:key:test_api_key") == expected_key
    assert cached("spend:committed:org:test_org_id") == expected_org
    assert cached("spend:committed:team:test_team_id") is None
    assert cached("spend:committed:user:test_user_id") is None


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_releases_reservation_when_db_update_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=Exception("db unavailable"))
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
        new_callable=AsyncMock,
    ) as mock_release_budget_reservation:
        with pytest.raises(Exception, match="db unavailable"):
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )

    increment_spend_counters.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_preserves_db_exception_when_release_fails():
    proxy_logging_obj = MagicMock()
    db_exception = RuntimeError("db unavailable")
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=db_exception)
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
            side_effect=RuntimeError("release unavailable"),
        ) as mock_release_budget_reservation,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.verbose_proxy_logger.exception",
        ) as mock_log_exception,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback._invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
            side_effect=RuntimeError("invalidate unavailable"),
        ) as mock_invalidate_budget_reservation_counters,
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        assert exc_info.value is db_exception
        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        assert mock_log_exception.call_count == 2
        mock_log_exception.assert_any_call("Failed to release budget reservation after database update failed")
        mock_log_exception.assert_any_call("Failed to invalidate budget reservation counters after release failed")

    increment_spend_counters.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_updates_counters_after_db_update():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}
    start_time = datetime.now()

    await _update_database_and_spend_counters(
        proxy_logging_obj=proxy_logging_obj,
        increment_spend_counters=increment_spend_counters,
        user_api_key="test_api_key",
        user_id="test_user_id",
        end_user_id="test_end_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        kwargs={},
        completion_response=None,
        start_time=start_time,
        end_time=datetime.now(),
        response_cost=0.2,
        budget_reservation=budget_reservation,
        request_tags=["tag-a"],
        model_access_groups=("premium",),
    )

    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()
    increment_spend_counters.assert_awaited_once_with(
        token="test_api_key",
        team_id="test_team_id",
        user_id="test_user_id",
        response_cost=0.2,
        org_id="test_org_id",
        budget_reservation=budget_reservation,
        end_user_id="test_end_user_id",
        tags=["tag-a"],
        request_started_at=start_time,
        model_access_groups=("premium",),
        project_id=None,
        committed_spend_scope=EntitySpendCounterKeys(),
    )


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_invalidates_reservation_when_counter_update_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    increment_spend_counters = AsyncMock(side_effect=Exception("counter unavailable"))
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.invalidate_budget_reservation_counters",
        new_callable=AsyncMock,
    ) as mock_invalidate_budget_reservation_counters:
        with pytest.raises(Exception, match="counter unavailable"):
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        assert budget_reservation["finalized"] is True

    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_preserves_counter_exception_when_invalidation_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock()
    counter_exception = RuntimeError("counter unavailable")
    increment_spend_counters = AsyncMock(side_effect=counter_exception)
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    with (
        patch(
            "litellm.proxy.spend_tracking.budget_reservation.invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
            side_effect=RuntimeError("invalidate unavailable"),
        ) as mock_invalidate_budget_reservation_counters,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.verbose_proxy_logger.exception",
        ) as mock_log_exception,
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        assert exc_info.value is counter_exception
        mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )
        mock_log_exception.assert_called_once_with(
            "Failed to invalidate budget reservation counters after spend counter update failed"
        )
        assert budget_reservation["finalized"] is True

    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_reconciles_reservation_before_db_update():
    call_order: list[str] = []
    proxy_logging_obj = MagicMock()

    async def _update_database(**kwargs):
        call_order.append("update_database")
        return True

    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=_update_database)
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    async def _reconcile(**kwargs):
        call_order.append("reconcile")

    with patch(  # test-quality-ok: the helper imports reconcile_budget_reservation in its body, no injection seam
        "litellm.proxy.spend_tracking.budget_reservation.reconcile_budget_reservation",
        new_callable=AsyncMock,
        side_effect=_reconcile,
    ) as mock_reconcile_budget_reservation:
        charged = await _update_database_and_spend_counters(
            proxy_logging_obj=proxy_logging_obj,
            increment_spend_counters=increment_spend_counters,
            user_api_key="test_api_key",
            user_id="test_user_id",
            end_user_id=None,
            team_id="test_team_id",
            org_id="test_org_id",
            kwargs={},
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.2,
            budget_reservation=budget_reservation,
        )

    assert charged is True
    assert call_order == ["reconcile", "update_database"]
    mock_reconcile_budget_reservation.assert_awaited_once_with(
        budget_reservation=budget_reservation,
        actual_cost=0.2,
        finalize=False,
        apply_consistent=False,
    )
    increment_spend_counters.assert_awaited_once()
    assert increment_spend_counters.await_args.kwargs["budget_reservation"] is budget_reservation


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_releases_reservation_when_db_update_fails_after_early_reconcile():
    proxy_logging_obj = MagicMock()
    db_exception = RuntimeError("db unavailable")
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(side_effect=db_exception)
    increment_spend_counters = AsyncMock()
    budget_reservation = {"reserved_cost": 0.5, "entries": []}

    with (
        patch(  # test-quality-ok: the helper imports reconcile_budget_reservation in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.reconcile_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_reconcile_budget_reservation,
        patch(  # test-quality-ok: _release_budget_reservation imports the release in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation",
            new_callable=AsyncMock,
        ) as mock_release_budget_reservation,
    ):
        with pytest.raises(RuntimeError) as exc_info:
            await _update_database_and_spend_counters(
                proxy_logging_obj=proxy_logging_obj,
                increment_spend_counters=increment_spend_counters,
                user_api_key="test_api_key",
                user_id="test_user_id",
                end_user_id=None,
                team_id="test_team_id",
                org_id="test_org_id",
                kwargs={},
                completion_response=None,
                start_time=datetime.now(),
                end_time=datetime.now(),
                response_cost=0.2,
                budget_reservation=budget_reservation,
            )

        assert exc_info.value is db_exception
        mock_reconcile_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
            actual_cost=0.2,
            finalize=False,
            apply_consistent=False,
        )
        mock_release_budget_reservation.assert_awaited_once_with(
            budget_reservation=budget_reservation,
        )

    increment_spend_counters.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_database_and_spend_counters_invalidates_reservation_when_early_reconcile_fails():
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.db_spend_update_writer.update_database = AsyncMock(return_value=True)
    increment_spend_counters = AsyncMock()
    budget_reservation = {
        "reserved_cost": 0.5,
        "entries": [{"counter_key": "spend:key:test_api_key"}],
    }

    with (
        patch(  # test-quality-ok: the helper imports reconcile_budget_reservation in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.reconcile_budget_reservation",
            new_callable=AsyncMock,
            side_effect=RuntimeError("redis unavailable"),
        ) as mock_reconcile_budget_reservation,
        patch(  # test-quality-ok: _invalidate_budget_reservation_counters imports it in its body, no injection seam
            "litellm.proxy.spend_tracking.budget_reservation.invalidate_budget_reservation_counters",
            new_callable=AsyncMock,
        ) as mock_invalidate_budget_reservation_counters,
    ):
        charged = await _update_database_and_spend_counters(
            proxy_logging_obj=proxy_logging_obj,
            increment_spend_counters=increment_spend_counters,
            user_api_key="test_api_key",
            user_id="test_user_id",
            end_user_id=None,
            team_id="test_team_id",
            org_id="test_org_id",
            kwargs={},
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
            response_cost=0.2,
            budget_reservation=budget_reservation,
        )

    assert charged is True
    mock_reconcile_budget_reservation.assert_awaited_once()
    mock_invalidate_budget_reservation_counters.assert_awaited_once_with(
        budget_reservation=budget_reservation,
    )
    assert budget_reservation["finalized"] is True
    proxy_logging_obj.db_spend_update_writer.update_database.assert_awaited_once()
    increment_spend_counters.assert_awaited_once()


@pytest.mark.asyncio
async def test_track_cost_callback_skips_when_no_standard_logging_object():
    """
    Reproduces the bug where _PROXY_track_cost_callback raises
    'Cost tracking failed for model=None' when kwargs has no
    standard_logging_object (e.g. call_type=afile_delete).

    File operations have no model and no standard_logging_object.
    The callback should skip gracefully instead of raising.
    """
    logger = ProxyDBLogger()

    kwargs = {
        "call_type": "afile_delete",
        "model": None,
        "litellm_call_id": "test-call-id",
        "litellm_params": {},
        "stream": False,
    }

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        # update_database should NOT be called — nothing to track
        mock_proxy_logging.db_spend_update_writer.update_database.assert_not_called()

        # failed_tracking_alert should NOT be called — this is not an error
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


class _FailedTrackingAlerts:
    def __init__(self) -> None:
        self.messages: tuple[str, ...] = ()

    async def failed_tracking_alert(self, error_message: str, failing_model: str) -> None:
        self.messages = (*self.messages, error_message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "alerted"),
    [
        ("_aresponses_websocket", True),
        ("acreate_interaction", True),
        ("_arealtime", False),
        ("acreate_realtime_client_secret", False),
        ("acreate_realtime_transcription_session", False),
        ("arealtime_calls", False),
        ("acreate_realtime_translation_client_secret", False),
        ("arealtime_translation_calls", False),
        ("aget_interaction", False),
        ("adelete_interaction", False),
        ("acancel_interaction", False),
    ],
)
async def test_track_cost_callback_alerts_on_a_call_with_no_logging_object_only_when_it_is_billed(
    call_type: str, alerted: bool
):
    kwargs: Final = {
        "call_type": call_type,
        "model": "gpt-5-mini",
        "litellm_call_id": "turn-call-id",
        "litellm_params": {},
        "stream": False,
    }
    alerts: Final = _FailedTrackingAlerts()

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", alerts):
        await ProxyDBLogger()._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
        await asyncio.sleep(0)

    assert any(f"call_type: {call_type}" in message for message in alerts.messages) is alerted


@pytest.mark.asyncio
async def test_track_cost_callback_defers_in_progress_background_interaction():  # test-quality-ok: writing no spend row and raising no alert is the whole observable contract of the deferral path
    """
    A background=true interaction create returns in_progress with no usage
    block, so its success event has a model but no standard_logging_object.
    The callback must skip quietly (billing happens later via the background
    poll task) instead of raising 'Cost tracking failed' and alerting.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()

    kwargs = {
        "call_type": "acreate_interaction",
        "model": "gemini/gemini-3-flash-preview",
        "litellm_call_id": "test-call-id",
        "litellm_params": {},
        "stream": False,
    }
    in_progress_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status="in_progress",
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=in_progress_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_proxy_logging.db_spend_update_writer.update_database.assert_not_called()
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


def _batch_retrieve_kwargs(call_type: str, reservation: dict | None = None) -> dict:
    metadata = {
        "user_api_key": "hashed_key",
        "user_api_key_user_id": "user-1",
        "user_api_key_team_id": "team-1",
        **({"user_api_key_budget_reservation": reservation} if reservation is not None else {}),
    }
    return {
        "call_type": call_type,
        "model": "gpt-5.6-luna",
        "litellm_call_id": "test-call-id",
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"response_cost": 0.0, "request_tags": None},
        "stream": False,
    }


def _retrieved_batch(status: str, output_file_id: str | None):
    from litellm.types.utils import LiteLLMBatch

    return LiteLLMBatch(
        id="batch_abc",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        object="batch",
        status=status,
        output_file_id=output_file_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "status", "output_file_id", "row_claimed", "spend_written", "charged", "redacted"),
    [
        ("aretrieve_batch", "in_progress", None, True, False, False, False),
        ("aretrieve_batch", "completed", None, True, False, False, False),
        ("aretrieve_batch", "completed", "file-out", False, True, False, False),
        ("aretrieve_batch", "completed", "file-out", True, True, True, False),
        ("aretrieve_batch", "failed", None, True, True, True, False),
        ("acreate_batch", "validating", None, True, True, True, False),
        ("aretrieve_batch", "in_progress", None, True, False, False, True),
        ("aretrieve_batch", "completed", "file-out", True, True, True, True),
    ],
    ids=[
        "retrieve_before_final",
        "retrieve_completed_without_output_yet",
        "retrieve_after_another_retrieve_charged",
        "retrieve_first_final",
        "retrieve_failed_batch",
        "create_before_final",
        "redacted_retrieve_before_final",
        "redacted_retrieve_first_final",
    ],
)
async def test_track_cost_callback_charges_a_batch_once_and_only_when_final(  # test-quality-ok: whether the spend writer runs, whether the counters move, and whether the poll's reservation is handed back is the whole observable contract of the gate
    call_type, status, output_file_id, row_claimed, spend_written, charged, redacted
):
    """
    A poll before the batch is final used to pin its shared spend row at $0, and every
    completed retrieve after the first charged the key again (LIT-7048). Only retrieves
    are gated, since creating a batch is its own billable request, and a retrieve that
    charges nothing hands its budget reservation back instead. Message redaction replaces
    the logged batch, so the gate reads the batch logging stamped before redacting it.
    """
    from litellm.litellm_core_utils.batch_utils import POLLED_BATCH_COST_IS_FINAL_KWARG, POLLED_BATCH_ID_KWARG

    logger = ProxyDBLogger()
    budget_reservation = None if charged else {"reserved_cost": 0.5, "entries": []}
    retrieved: Final = _retrieved_batch(status, output_file_id)
    stamped: Final = (
        {POLLED_BATCH_ID_KWARG: retrieved.id, POLLED_BATCH_COST_IS_FINAL_KWARG: status != "in_progress"}
        if redacted
        else {}
    )
    kwargs = {**_batch_retrieve_kwargs(call_type, reservation=budget_reservation), **stamped}

    with (
        patch(  # test-quality-ok: increment_spend_counters is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as mock_increment_spend_counters,
        patch(  # test-quality-ok: update_cache is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ) as mock_update_cache,
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: the release is imported inside the callback's helper, no seam
            "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation", new_callable=AsyncMock
        ) as mock_release_budget_reservation,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=row_claimed)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response={"text": "redacted-by-litellm"} if redacted else retrieved,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )
        await asyncio.sleep(0)

        mock_proxy_logging.failed_tracking_alert.assert_not_called()
        assert mock_proxy_logging.db_spend_update_writer.update_database.await_count == (1 if spend_written else 0)
        assert mock_increment_spend_counters.await_count == (1 if charged else 0)
        assert mock_update_cache.await_count == (1 if charged else 0)
        if charged:
            mock_release_budget_reservation.assert_not_awaited()
        else:
            mock_release_budget_reservation.assert_awaited_once_with(budget_reservation=budget_reservation)


def _in_progress_interaction_kwargs(reservation: dict) -> dict:
    return {
        "call_type": "acreate_interaction",
        "model": "gemini/gemini-3-flash-preview",
        "litellm_call_id": "test-call-id",
        "litellm_params": {"metadata": {"user_api_key_budget_reservation": reservation}},
        "stream": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["in_progress", "queued"])
async def test_track_cost_callback_keeps_reservation_open_for_in_progress_background_interaction(status):
    """
    The pre-call budget reservation must stay open while a background
    interaction is in flight, so concurrent creates cannot stack past the
    budget; the poll task's completion event reconciles it to the actual cost.

    ``queued`` is in flight for the same reason ``in_progress`` is: it has not
    reached a terminal status, so releasing its reservation here would drop the
    estimate off the spend counters while the interaction is still going to run
    and still going to cost money.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    in_progress_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status=status,
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=in_progress_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is False
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_track_cost_callback_releases_reservation_for_in_progress_interaction_when_polling_disabled(
    monkeypatch,
):
    """
    With the poll task kill switch off nothing will ever reconcile the
    reservation, so the callback must release it or the spend counters stay
    pinned at the estimated cost forever.
    """
    import litellm.proxy.hooks.proxy_track_cost_callback as callback_module
    from litellm.types.interactions import InteractionsAPIResponse

    monkeypatch.setattr(callback_module, "BACKGROUND_INTERACTION_COST_POLLING_ENABLED", False)

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    in_progress_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status="in_progress",
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=in_progress_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    ["failed", "cancelled", "incomplete", "budget_exceeded"],
)
async def test_track_cost_callback_releases_reservation_for_unpollable_interaction(status):
    """
    Only an in-progress create gets a poll task, so a create that comes back
    terminal with no usage has nobody left to reconcile its reservation. The
    callback must release it there and then, or the pre-call estimate stays
    added to the key, user, team and org spend counters and starts refusing
    traffic against budget that was never actually spent.

    None of these statuses produced output, so their missing usage is a normal
    outcome rather than a cost-tracking failure, and the callback must not fire
    ``failed_tracking_alert``: doing so would flood operators with false alerts
    and mask real cost-tracking failures.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    terminal_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status=status,
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=terminal_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["completed", "requires_action"])
async def test_track_cost_callback_alerts_when_an_interaction_that_produced_output_has_no_usage(status):
    """
    ``completed`` and ``requires_action`` both mean the model produced output,
    so a usage block is always expected with them. One arriving without it
    means the charge for real work was lost, which is exactly what the
    cost-tracking alert is for: silencing it here would let an operator's
    interactions bill nothing with no signal that anything went wrong.

    The reservation still has to be released, since suppressing the alert was
    never what freed it.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    usageless_response = InteractionsAPIResponse(
        id="interactions/bg-abc",
        model="gemini-3-flash-preview",
        status=status,
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=usageless_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_called_once()


@pytest.mark.asyncio
async def test_track_cost_callback_releases_reservation_for_interaction_without_an_id():
    """
    The scheduler also refuses a response with no id, since it has nothing to
    poll for, so the callback must not defer to a poll task that will never
    exist, and it must not fire ``failed_tracking_alert`` for what is a
    legitimate no-usage response rather than a cost-tracking failure.
    """
    from litellm.types.interactions import InteractionsAPIResponse

    logger = ProxyDBLogger()
    reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
    idless_response = InteractionsAPIResponse(
        id="",
        model="gemini-3-flash-preview",
        status="in_progress",
    )

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=_in_progress_interaction_kwargs(reservation),
            completion_response=idless_response,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert reservation["finalized"] is True
        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_callback_handles_every_status_the_interactions_api_can_return():
    """
    Whatever status a usage-less create comes back with, exactly one of two
    things has to happen to its budget reservation: the callback holds it open
    for a poll task that will settle it, or it releases it on the spot. A
    status that falls through both leaves the pre-call estimate pinned to the
    key, user, team and org spend counters forever, refusing traffic against
    budget nobody spent.

    Driven off the generated spec enum so a status Google adds later fails here
    instead of quietly leaking reservations in production.
    """
    from litellm.types.interactions import InteractionsAPIResponse
    from litellm.types.interactions.generated import Status1

    deferred = set()
    released = set()

    for status in sorted(member.value for member in Status1):
        logger = ProxyDBLogger()
        reservation = {"reserved_cost": 0.05, "entries": [], "finalized": False}
        response = InteractionsAPIResponse(
            id="interactions/bg-abc",
            model="gemini-3-flash-preview",
            status=status,
        )

        with patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging:
            mock_proxy_logging.failed_tracking_alert = AsyncMock()
            mock_proxy_logging.db_spend_update_writer = MagicMock()
            mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

            await logger._PROXY_track_cost_callback(
                kwargs=_in_progress_interaction_kwargs(reservation),
                completion_response=response,
                start_time=datetime.now(),
                end_time=datetime.now(),
            )

        (deferred if reservation["finalized"] is False else released).add(status)

    assert deferred == {"in_progress", "queued"}
    assert released == {
        "completed",
        "requires_action",
        "requires_continuation",
        "failed",
        "cancelled",
        "incomplete",
        "budget_exceeded",
    }


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_propagates_trace_id_from_logging_obj():
    """
    When an LLM call fails, the proxy calls post_call_failure_hook with
    request_data that doesn't contain standard_logging_object. But the
    litellm_logging_obj (set by function_setup) is in request_data and
    holds the standard_logging_object with the correct trace_id.

    The failure hook should propagate this so the DB spend log's session_id
    matches the Langfuse trace_id.
    """
    logger = ProxyDBLogger()

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        team_id="test_team_id",
    )

    # Simulate a litellm_logging_obj with model_call_details containing
    # the standard_logging_object (as set by _failure_handler_helper_fn)
    mock_logging_obj = MagicMock()
    mock_logging_obj.litellm_trace_id = "trace-id-from-logging-obj"
    mock_logging_obj.model_call_details = {
        "standard_logging_object": {
            "trace_id": "trace-id-from-logging-obj",
            "error_str": "InternalServerError",
        }
    }

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
        "litellm_logging_obj": mock_logging_obj,
        # Note: no "standard_logging_object" and no "litellm_trace_id"
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Provider error"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_kwargs = mock_update_database.call_args[1]["kwargs"]

        # standard_logging_object should have been propagated from logging obj
        assert call_kwargs.get("standard_logging_object") is not None
        assert call_kwargs["standard_logging_object"]["trace_id"] == "trace-id-from-logging-obj"
        # litellm_trace_id should also be propagated as a fallback
        assert call_kwargs.get("litellm_trace_id") == "trace-id-from-logging-obj"


_REWRITTEN_NO_LOG: Final = {"no-log": False, "turn_off_message_logging": True}
_CODE_WORD_PROMPT: Final = "The code word is VERMILION-42. Reply OK."
_PROMPT_SHAPES: Final = MappingProxyType(
    {
        "chat": {"model": "gpt-5.6", "messages": [{"role": "user", "content": _CODE_WORD_PROMPT}]},
        "ocr": {
            "model": "mistral-ocr-latest",
            "document": {"type": "document_url", "document_url": "https://example.com/VERMILION-42.pdf"},
        },
        "gemini-format": {
            "contents": [{"role": "user", "parts": [{"text": _CODE_WORD_PROMPT}]}],
            "systemInstruction": {"parts": [{"text": _CODE_WORD_PROMPT}]},
        },
    }
)


@pytest.mark.parametrize(
    ("no_log_mode", "global_disable", "client_fields", "request_fields", "code_word_is_stored"),
    [
        pytest.param("redact", False, {"no-log": True}, _REWRITTEN_NO_LOG, False, id="redacted-no-log-request"),
        pytest.param(
            "redact",
            False,
            {"no-log": True},
            {**_REWRITTEN_NO_LOG, "standard_callback_dynamic_params": {"turn_off_message_logging": False}},
            False,
            id="redacts-over-a-caller-sent-choice",
        ),
        pytest.param(
            "redact", False, {}, {"turn_off_message_logging": True}, True, id="request-without-no-log-keeps-its-row"
        ),
        pytest.param("redact", False, {"no-log": "true"}, {}, True, id="non-boolean-no-log-keeps-its-row"),
        pytest.param("redact", True, {"no-log": True}, {"no-log": True}, True, id="global-disable-keeps-the-row"),
        pytest.param("skip", False, {"no-log": True}, {"no-log": True}, True, id="skip-mode-keeps-the-row-as-before"),
    ],
)
@pytest.mark.parametrize("uses_ledger", [True, False], ids=["ledger-row", "legacy-row"])
@pytest.mark.parametrize("prompt_shape", list(_PROMPT_SHAPES))
@pytest.mark.asyncio
async def test_failure_spend_row_drops_the_prompt_of_a_no_log_request_that_redact_mode_logs(
    monkeypatch: pytest.MonkeyPatch,
    prompt_shape: str,
    uses_ledger: bool,
    no_log_mode: str,
    global_disable: bool,
    client_fields: dict[str, object],
    request_fields: dict[str, object],
    code_word_is_stored: bool,
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.general_settings, "use_spend_logs_ledger", uses_ledger)
    monkeypatch.setenv("STORE_PROMPTS_IN_SPEND_LOGS", "true")
    monkeypatch.setattr(litellm, "no_log_mode", no_log_mode)
    monkeypatch.setattr(litellm, "global_disable_no_log_param", global_disable)
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    prompt_fields: Final = _PROMPT_SHAPES[prompt_shape]

    await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
        request_data={
            **prompt_fields,
            "metadata": {},
            "proxy_server_request": {
                "url": "http://localhost/v1/chat/completions",
                "body": {**prompt_fields, "temperature": 7, **client_fields},
            },
            **request_fields,
        },
        original_exception=Exception("temperature must be at most 2"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    row: Final = get_logging_payload(
        kwargs=writer.update_database.call_args.kwargs["kwargs"],
        response_obj={},
        start_time=datetime(2026, 1, 1),
        end_time=datetime(2026, 1, 1),
    )
    assert ("VERMILION-42" in json.dumps(row, default=str)) is code_word_is_stored


@pytest.mark.asyncio
async def test_enrich_failure_metadata_with_team_alias():
    """
    When team_id is set but team_alias is missing (and key_alias is present),
    _enrich_failure_metadata_with_key_info should look up the team from cache
    and populate user_api_key_team_alias.
    """
    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "my-team-alias"

    with patch(
        "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
        new_callable=AsyncMock,
        return_value=mock_team_obj,
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": "my-key-alias",  # already set
            "user_api_key_team_id": "test_team_id",
            "user_api_key_team_alias": None,
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        assert result["user_api_key_team_alias"] == "my-team-alias"


@pytest.mark.asyncio
async def test_enrich_failure_metadata_with_full_key_lookup():
    """
    When all key fields are null (auth error 401 scenario), _enrich_failure_metadata_with_key_info
    should look up the key object from cache/DB and populate alias, user_id, team_id,
    then look up the team to get team_alias.
    """
    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "fetched-key-alias"
    mock_key_obj.user_id = "fetched-user-id"
    mock_key_obj.team_id = "fetched-team-id"
    mock_key_obj.org_id = "fetched-org-id"
    mock_key_obj.project_id = "fetched-project-id"

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "fetched-team-alias"

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ),
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": None,  # all null - simulates auth error path
            "user_api_key_user_id": None,
            "user_api_key_team_id": None,
            "user_api_key_team_alias": None,
            "user_api_key_org_id": None,
            "user_api_key_project_id": None,
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        assert result["user_api_key_alias"] == "fetched-key-alias"
        assert result["user_api_key_user_id"] == "fetched-user-id"
        assert result["user_api_key_team_id"] == "fetched-team-id"
        assert result["user_api_key_org_id"] == "fetched-org-id"
        assert result["user_api_key_project_id"] == "fetched-project-id"
        assert result["user_api_key_team_alias"] == "fetched-team-alias"


@pytest.mark.asyncio
async def test_enrich_remembers_a_key_missing_from_the_db_for_the_auth_cache_ttl():
    """
    A custom_auth identity is not a stored virtual key. Its lookup miss must not reach the database again on every
    request, and the database is asked again once the auth cache TTL has passed so a key created later is picked up.
    """
    stored_key: Final = UserAPIKeyAuth(token="custom-auth-hash-not-stored", key_alias="created-later")
    load_key: Final = AsyncMock(return_value=None)

    def unresolved_metadata() -> dict[str, object]:
        return {"user_api_key": "custom-auth-hash-not-stored", "user_api_key_team_alias": "team-alias"}

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache(default_in_memory_ttl=0.2)),
        patch("litellm.proxy.auth.auth_checks.load_key_object", load_key),
    ):
        for _ in range(5):
            result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(unresolved_metadata())
            assert result.get("user_api_key_alias") is None
        assert load_key.await_count == 1

        load_key.return_value = stored_key
        await asyncio.sleep(0.25)
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(unresolved_metadata())
        assert result["user_api_key_alias"] == "created-later"
        assert load_key.await_count == 2


@pytest.mark.asyncio
async def test_enrich_remembers_as_many_missing_keys_as_the_auth_cache_holds_and_none_with_a_zero_ttl():
    load_key: Final = AsyncMock(return_value=None)
    callers: Final = tuple(f"custom-auth-caller-{n}" for n in range(300))

    async def aliases_of_every_caller() -> set[object]:
        return {
            (await ProxyDBLogger._enrich_failure_metadata_with_key_info({"user_api_key": caller})).get(
                "user_api_key_alias"
            )
            for caller in callers
        }

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.auth.auth_checks.load_key_object", load_key),
    ):
        with patch(
            "litellm.proxy.proxy_server.user_api_key_cache",
            UserApiKeyCache(default_in_memory_ttl=60, max_size_in_memory=300),
        ):
            assert await aliases_of_every_caller() == {None}
            load_key.return_value = UserAPIKeyAuth(token="created-later-hash", key_alias="created-later")
            assert await aliases_of_every_caller() == {None}

        load_key.return_value = None
        with patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache(default_in_memory_ttl=0)):
            assert await aliases_of_every_caller() == {None}
            load_key.return_value = UserAPIKeyAuth(token="created-later-hash", key_alias="created-later")
            assert await aliases_of_every_caller() == {"created-later"}


@pytest.mark.asyncio
async def test_enrich_failure_metadata_reads_no_key_row_for_a_jwt_session_but_still_names_its_team():
    load_key: Final = AsyncMock(return_value=UserAPIKeyAuth(token="jwt-session-alice", key_alias="not-a-jwt-key"))
    team: Final = MagicMock(team_alias="jwt-team-alias")

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()),
        patch("litellm.proxy.auth.auth_checks.load_key_object", load_key),
        patch("litellm.proxy.hooks.proxy_track_cost_callback.get_team_object", AsyncMock(return_value=team)),
    ):
        result: Final = await ProxyDBLogger._enrich_failure_metadata_with_key_info(
            {"user_api_key": "jwt-session-alice", "user_api_key_user_id": "alice", "user_api_key_team_id": "team-1"}
        )

    assert result.get("user_api_key_alias") is None
    assert result["user_api_key_team_alias"] == "jwt-team-alias"
    assert load_key.await_count == 0


@pytest.mark.asyncio
async def test_enrich_failure_metadata_skips_when_team_alias_present():
    """
    When team_alias is already populated, _enrich_failure_metadata_with_key_info
    should not perform a team cache lookup.
    """
    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
        ) as mock_get_team,
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": "existing-alias",
            "user_api_key_team_id": "test_team_id",
            "user_api_key_team_alias": "already-set",
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        assert result["user_api_key_team_alias"] == "already-set"
        mock_get_key.assert_not_called()
        mock_get_team.assert_not_called()


@pytest.mark.asyncio
async def test_enrich_failure_metadata_skips_when_no_api_key():
    """
    When api_key hash is absent, _enrich_failure_metadata_with_key_info should
    not perform any lookups.
    """
    with patch(
        "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
        new_callable=AsyncMock,
    ) as mock_get_key:
        metadata = {
            "user_api_key": None,
            "user_api_key_alias": None,
            "user_api_key_team_id": None,
            "user_api_key_team_alias": None,
        }
        await ProxyDBLogger._enrich_failure_metadata_with_key_info(metadata)
        mock_get_key.assert_not_called()


@pytest.mark.asyncio
async def test_enrich_failure_metadata_keeps_captured_identity_when_not_resolving():
    """
    With resolve_missing_key_identity=False the key is not read, so a null user_id,
    team_id and org_id captured earlier stay null instead of being refilled from the
    key as it stands now. The team_alias lookup still runs off the captured team_id.
    """
    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "alias-assigned-later"
    mock_key_obj.user_id = "user-assigned-later"
    mock_key_obj.team_id = "team-assigned-later"
    mock_key_obj.org_id = "org-assigned-later"

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "captured-team-alias"

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        metadata = {
            "user_api_key": "hashed_key",
            "user_api_key_alias": None,
            "user_api_key_user_id": None,
            "user_api_key_team_id": "captured-team-id",
            "user_api_key_team_alias": None,
            "user_api_key_org_id": None,
        }
        result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(
            metadata, resolve_missing_key_identity=False
        )

        mock_get_key.assert_not_called()
        assert result["user_api_key_user_id"] is None
        assert result["user_api_key_team_id"] == "captured-team-id"
        assert result["user_api_key_org_id"] is None
        assert result["user_api_key_alias"] is None
        assert result["user_api_key_team_alias"] == "captured-team-alias"


@pytest.mark.asyncio
async def test_enrich_failure_metadata_ignores_flag_when_alias_present():
    """
    A captured alias already closes the key lookup, so resolve_missing_key_identity
    changes nothing for a key that has one; only the alias-less key depends on it.
    """
    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "captured-team-alias"

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        for resolve in (True, False):
            metadata = {
                "user_api_key": "hashed_key",
                "user_api_key_alias": "captured-alias",
                "user_api_key_user_id": None,
                "user_api_key_team_id": "captured-team-id",
                "user_api_key_team_alias": None,
                "user_api_key_org_id": None,
            }
            result = await ProxyDBLogger._enrich_failure_metadata_with_key_info(
                metadata, resolve_missing_key_identity=resolve
            )
            mock_get_key.assert_not_called()
            assert result["user_api_key_user_id"] is None
            assert result["user_api_key_alias"] == "captured-alias"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, expect_key_read",
    [
        (CallTypes.aretrieve_batch.value, False),
        (CallTypes.aretrieve_batch, False),
        (CallTypes.acompletion.value, True),
    ],
)
async def test_track_cost_callback_reads_key_only_for_in_request_logs(call_type, expect_key_read):
    """
    The batch cost row is logged long after the batch was created, so it keeps the
    identity persisted at create time. Every other call type still backfills from
    the key.
    """
    logger = ProxyDBLogger()

    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "alias-assigned-later"
    mock_key_obj.user_id = "user-assigned-later"
    mock_key_obj.team_id = "team-assigned-later"
    mock_key_obj.org_id = "org-assigned-later"

    kwargs = {
        "call_type": call_type,
        "model": None,
        "litellm_call_id": "test-call-id",
        "stream": False,
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed_key",
                "user_api_key_alias": None,
                "user_api_key_user_id": None,
                "user_api_key_team_id": None,
                "user_api_key_org_id": None,
            }
        },
    }

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ) as mock_get_key,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=MagicMock(team_alias=None),
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_proxy_logging,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    assert mock_get_key.called is expect_key_read

    written = kwargs["litellm_params"]["metadata"]
    if expect_key_read:
        assert written["user_api_key_user_id"] == "user-assigned-later"
        assert written["user_api_key_team_id"] == "team-assigned-later"
    else:
        assert written["user_api_key_user_id"] is None
        assert written["user_api_key_team_id"] is None
        assert written["user_api_key_org_id"] is None


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_enriches_auth_error_metadata():
    """
    Simulates a 401 ProxyException (e.g. can_key_call_model). In this case
    UserAPIKeyAuth is created with only api_key set. The failure hook should
    look up the key and team from cache/DB to populate all missing fields.
    """
    logger = ProxyDBLogger()

    # This is what auth_exception_handler creates for 401 errors
    user_api_key_dict = UserAPIKeyAuth(
        api_key="hashed_key",
        # key_alias, user_id, team_id, team_alias are all None
    )

    request_data = {
        "model": "claude-haiku-4-5",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "my-key-alias"
    mock_key_obj.user_id = "my-user-id"
    mock_key_obj.team_id = "my-team-id"
    mock_key_obj.org_id = None

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "my-team-alias"

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ),
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("401 - model not allowed"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_args = mock_update_database.call_args[1]
        metadata = call_args["kwargs"]["litellm_params"]["metadata"]
        assert metadata["user_api_key_alias"] == "my-key-alias"
        assert metadata["user_api_key_user_id"] == "my-user-id"
        assert metadata["user_api_key_team_id"] == "my-team-id"
        assert metadata["user_api_key_team_alias"] == "my-team-alias"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_skips_the_key_lookup_when_the_failure_is_a_db_stall():
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed_key")
    request_data = {
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
        ) as mock_get_key_object,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
        ) as mock_get_team_object,
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=DBLookupDeadlineExceeded("key", 10.0),
            user_api_key_dict=user_api_key_dict,
        )

    mock_get_key_object.assert_not_called()
    mock_get_team_object.assert_not_called()
    mock_update_database.assert_called_once()
    metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
    assert metadata["status"] == "failure"
    assert metadata["user_api_key"] == "hashed_key"
    assert metadata["user_api_key_alias"] is None


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_still_enriches_metadata_for_a_non_stall_failure():
    """Only a DBLookupDeadlineExceeded skips the key lookup; a transport error
    from the provider call must still resolve the key's alias for the failure row."""
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="hashed_key")
    request_data = {
        "model": "gpt-5.6",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    mock_key_obj = MagicMock()
    mock_key_obj.key_alias = "my-key-alias"
    mock_key_obj.user_id = "my-user-id"
    mock_key_obj.team_id = "my-team-id"
    mock_key_obj.org_id = None
    mock_key_obj.project_id = None

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=mock_key_obj,
        ) as mock_get_key_object,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
        ),
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=httpx.ConnectError("boom"),
            user_api_key_dict=user_api_key_dict,
        )

    mock_get_key_object.assert_called_once()
    metadata = mock_update_database.call_args[1]["kwargs"]["litellm_params"]["metadata"]
    assert metadata["user_api_key_alias"] == "my-key-alias"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_enriches_missing_team_alias():
    """
    When user_api_key_dict has a team_id but no team_alias, async_post_call_failure_hook
    should look up the team from cache and populate user_api_key_team_alias in the
    spend log metadata written to the DB.
    """
    logger = ProxyDBLogger()

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        key_alias="test_alias",
        user_id="test_user_id",
        team_id="test_team_id",
        team_alias=None,  # Missing - simulates regular key auth where SQL view omits team_alias
    )

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "litellm_params": {},
    }

    mock_team_obj = MagicMock()
    mock_team_obj.team_alias = "enriched-team-alias"

    with (
        patch(
            "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
            new_callable=AsyncMock,
        ) as mock_update_database,
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_team_object",
            new_callable=AsyncMock,
            return_value=mock_team_obj,
        ),
    ):
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("Provider rate limit"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_args = mock_update_database.call_args[1]
        metadata = call_args["kwargs"]["litellm_params"]["metadata"]
        assert metadata["user_api_key_team_alias"] == "enriched-team-alias"
        assert metadata["user_api_key_team_id"] == "test_team_id"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_value", [None, ""])
async def test_track_cost_callback_skips_for_falsy_model_and_no_slo(model_value):
    """
    Same bug as above but model can also be empty string (e.g. health check callbacks).
    The guard should catch all falsy model values when sl_object is missing.
    """
    logger = ProxyDBLogger()

    kwargs = {
        "call_type": "acompletion",
        "model": model_value,
        "litellm_params": {},
        "stream": False,
    }

    with patch(
        "litellm.proxy.proxy_server.proxy_logging_obj",
    ) as mock_proxy_logging:
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_proxy_logging.failed_tracking_alert.assert_not_called()


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_uses_actual_start_time():
    """
    Verify that failed requests record the actual request start time
    instead of datetime.now(), so the spend log shows the real duration.

    Previously both start_time and end_time were set to datetime.now()
    at failure-logging time, resulting in duration=0 for all failures.
    """
    from datetime import timedelta

    logger = ProxyDBLogger()

    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="test_user_id",
        team_id="test_team_id",
        org_id="test_org_id",
        end_user_id="test_end_user_id",
    )

    # Simulate a request that started 60 seconds ago
    simulated_start = datetime.now() - timedelta(seconds=60)

    mock_logging_obj = MagicMock()
    mock_logging_obj.start_time = simulated_start
    mock_logging_obj.model_call_details = {}
    mock_logging_obj.litellm_trace_id = None

    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "proxy_server_request": {},
        "litellm_logging_obj": mock_logging_obj,
    }

    original_exception = Exception("Timeout error")

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        call_args = mock_update_database.call_args[1]

        # start_time should be the simulated start, not datetime.now()
        assert call_args["start_time"] == simulated_start

        # end_time should be close to now (within a few seconds)
        time_diff = (datetime.now() - call_args["end_time"]).total_seconds()
        assert time_diff < 5, f"end_time should be close to now, was {time_diff}s ago"

        # Duration should be approximately 60 seconds, not 0
        duration = (call_args["end_time"] - call_args["start_time"]).total_seconds()
        assert duration >= 55, f"Duration should be ~60s, got {duration}s"


async def _invoke_failure_hook_with_raised_exception():
    """Run the failure hook with an exception that has a real ``__traceback__``.

    Returns the metadata dict that was forwarded to ``update_database`` so the
    caller can assert on its ``error_information`` payload.
    """
    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(
        api_key="test_api_key",
        user_id="u",
        team_id="t",
    )
    request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {},
        "proxy_server_request": {},
    }

    try:
        raise RuntimeError("boom-with-traceback")
    except RuntimeError as exc:
        original_exception = exc

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=original_exception,
            user_api_key_dict=user_api_key_dict,
        )
        call_args = mock_update_database.call_args[1]
        return call_args["kwargs"]["litellm_params"]["metadata"]


@pytest.mark.asyncio
async def test_failure_hook_keeps_error_information_traceback_by_default(monkeypatch):
    """Without the opt-in env var, the SpendLogs row carries the full traceback."""
    monkeypatch.delenv("LITELLM_SUPPRESS_SPEND_LOG_TRACEBACKS", raising=False)

    metadata = await _invoke_failure_hook_with_raised_exception()

    error_information = metadata["error_information"]
    assert error_information["error_class"] == "RuntimeError"
    assert error_information["error_message"] == "boom-with-traceback"
    assert error_information["traceback"], "expected a non-empty traceback by default"


@pytest.mark.asyncio
async def test_failure_hook_drops_error_information_traceback_when_env_set(
    monkeypatch,
):
    """With the opt-in env var, the traceback key is omitted from the
    SpendLogs row entirely so the per-row Metadata pane in the UI (which
    renders ``error_information`` as a JSON blob) doesn't show a noisy empty
    ``"traceback": ""`` line. The other fields (error_class / error_message /
    error_code) are preserved."""
    import logging

    from litellm._logging import verbose_proxy_logger

    monkeypatch.setenv("LITELLM_SUPPRESS_SPEND_LOG_TRACEBACKS", "true")
    original_level = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(logging.INFO)
    try:
        metadata = await _invoke_failure_hook_with_raised_exception()
    finally:
        verbose_proxy_logger.setLevel(original_level)

    error_information = metadata["error_information"]
    assert "traceback" not in error_information
    assert error_information["error_class"] == "RuntimeError"
    assert error_information["error_message"] == "boom-with-traceback"


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_records_recovered_partial_spend():
    """A stream that broke mid-flight still billed the provider. The failure
    hook lifts the recovered cost onto request_data as ``response_cost``; this
    hook must pass it through to update_database so the failure row records the
    real partial spend instead of the hardcoded zero.
    """
    from litellm.types.utils import Usage

    logger = ProxyDBLogger()
    user_api_key_dict = UserAPIKeyAuth(api_key="test_api_key", user_id="u", team_id="t")

    request_data = {
        "model": "anthropic/claude-haiku-4-5",
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {},
        "proxy_server_request": {"request_id": "rid"},
        "response_cost": 3.5e-05,
        "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
    }

    with patch(
        "litellm.proxy.db.db_spend_update_writer.DBSpendUpdateWriter.update_database",
        new_callable=AsyncMock,
    ) as mock_update_database:
        await logger.async_post_call_failure_hook(
            request_data=request_data,
            original_exception=Exception("MidStreamFallbackError: read timeout"),
            user_api_key_dict=user_api_key_dict,
        )

        mock_update_database.assert_called_once()
        assert mock_update_database.call_args[1]["response_cost"] == 3.5e-05


@pytest.fixture()
def live_spend_counters(monkeypatch: pytest.MonkeyPatch) -> SpendCounterStore:
    counters: Final = SpendCounterStore(connect(None).spend_counters())
    monkeypatch.setattr("litellm.proxy.proxy_server.spend_counter_store", counters)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    return counters


def _failure_with_billed_attempts() -> Mapping[str, object]:
    usage: Final = Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    return {
        "combined_usage_object": usage,
        "response_cost": 0.5,
        "billed_failed_attempts": (
            BilledFailedAttempt(attempted_retries=0, deployment_id="dep-a", usage=usage, response_cost=0.25),
            BilledFailedAttempt(attempted_retries=1, deployment_id="dep-b", usage=usage, response_cost=0.5),
        ),
    }


_LIVE_COUNTERS: Final = {
    "spend:key:hashed-key": 0.2,
    "spend:team:team-1": 0.3,
    "spend:team_member:user-1:team-1": 0.35,
    "spend:user:user-1": 0.4,
    "spend:end_user:end-user-1": 0.45,
    "spend:org:org-1": 0.5,
    "spend:project:project-1": 0.55,
    "spend:tag:batch-jobs": 0.6,
    "spend:model_access_group:premium": 0.65,
}


async def _fail_request(
    logger: ProxyDBLogger, failure: Mapping[str, object], committed: CommittedBudgetSpend | None = None
) -> None:
    await logger.async_post_call_failure_hook(
        request_data={
            "model": "gpt-4.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "metadata": {"tags": ["batch-jobs"], MODEL_ACCESS_GROUP_METADATA_KEY: ["premium"]},
            "proxy_server_request": {"request_id": "rid"},
            **failure,
        },
        original_exception=Exception("stream broke mid-flight"),
        user_api_key_dict=UserAPIKeyAuth(
            api_key="hashed-key",
            team_id="team-1",
            user_id="user-1",
            end_user_id="end-user-1",
            org_id="org-1",
            project_id="project-1",
            committed_budget_spend=committed,
        ),
    )


async def _counter_values(counters: SpendCounterStore) -> dict[str, float | None]:
    return {key: counters.get_local(key) for key in _LIVE_COUNTERS}


_P = ParamSpec("_P")


def _held_until(
    release: asyncio.Event, counting: asyncio.Future[asyncio.Task[object]], store: Callable[_P, Awaitable[None]]
) -> Callable[_P, Awaitable[None]]:
    async def held(*args: _P.args, **kwargs: _P.kwargs) -> None:
        if (task := asyncio.current_task()) is not None and not counting.done():
            counting.set_result(task)
        await release.wait()
        await store(*args, **kwargs)

    return held


async def _fail_request_and_finish_counting_in_background(
    store: _IncrementSpendCounters, failure: Mapping[str, object], committed: CommittedBudgetSpend | None = None
) -> None:
    release: Final = asyncio.Event()
    counting: Final[asyncio.Future[asyncio.Task[object]]] = asyncio.get_running_loop().create_future()
    held: Final = _held_until(release, counting, store)
    try:
        await _fail_request(
            ProxyDBLogger(spend_counters=lambda: held, failure_counter_wait_seconds=0), failure, committed
        )
        background: Final = await counting
        release.set()
        await background
    finally:
        release.set()
        if counting.done():
            await asyncio.wait((counting.result(),))


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("failure", "charged"),
    [
        (
            {
                "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
                "response_cost": 0.125,
            },
            0.125,
        ),
        (_failure_with_billed_attempts(), 1.25),
    ],
)
async def test_failure_spend_rows_raise_the_live_spend_counters_by_their_cost(
    live_spend_counters: SpendCounterStore, failure: Mapping[str, object], charged: float
):
    """#35568: budget checks read the live counters, so a failure row's cost has to land there as well as in the
    spend log, or an over-budget key keeps passing until the counter is next repaired from the database."""
    from litellm.proxy.proxy_server import increment_spend_counters

    for key, spend in _LIVE_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request_and_finish_counting_in_background(increment_spend_counters, failure)

    assert await _counter_values(live_spend_counters) == pytest.approx(
        {key: spend + charged for key, spend in _LIVE_COUNTERS.items()}
    )


@pytest.mark.asyncio
async def test_a_failure_that_cost_nothing_leaves_the_live_spend_counters_alone(live_spend_counters: SpendCounterStore):
    for key, spend in _LIVE_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request(ProxyDBLogger(), {})

    assert await _counter_values(live_spend_counters) == pytest.approx(_LIVE_COUNTERS)


_ATTEMPT_USAGE: Final = Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)


def _recovered_stream_failure() -> Mapping[str, object]:
    return {
        "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
        "response_cost": 0.125,
    }


def _guardrail_only_failure(cost_in_spend: bool = True) -> Mapping[str, object]:
    entry: Final = proxy_recorded(
        {"guardrail_name": "priced", "guardrail_cost": 0.3, "guardrail_cost_in_spend": cost_in_spend}
    )
    return {"litellm_metadata": {"standard_logging_guardrail_information": [entry]}}


def _retry_only_failure(attempt_cost: float = 0.25) -> Mapping[str, object]:
    return {
        "combined_usage_object": _ATTEMPT_USAGE,
        "response_cost": 0.0,
        "billed_failed_attempts": (
            BilledFailedAttempt(
                attempted_retries=0, deployment_id="dep-a", usage=_ATTEMPT_USAGE, response_cost=attempt_cost
            ),
        ),
    }


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("failure", "charged"),
    [
        (_recovered_stream_failure(), 0.125),
        (_guardrail_only_failure(), 0.3),
        (_retry_only_failure(), 0.25),
        (_failure_with_billed_attempts(), 1.25),
    ],
    ids=["recovered-stream", "guardrail-only", "retry-only", "final-and-retries"],
)
async def test_a_billed_failure_raises_the_live_spend_counters_while_error_logs_are_off(
    live_spend_counters: SpendCounterStore,
    monkeypatch: pytest.MonkeyPatch,
    failure: Mapping[str, object],
    charged: float,
):
    from litellm.proxy.proxy_server import increment_spend_counters

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"disable_error_logs": True})
    for key, spend in _LIVE_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request_and_finish_counting_in_background(increment_spend_counters, failure)

    assert await _counter_values(live_spend_counters) == pytest.approx(
        {key: spend + charged for key, spend in _LIVE_COUNTERS.items()}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_error_logs", [False, True])
@pytest.mark.parametrize(
    ("failure", "row_costs"),
    [
        (_recovered_stream_failure(), (0.125,)),
        (_guardrail_only_failure(), (0.3,)),
        (_retry_only_failure(), (0.0, 0.25)),
        ({}, (0.0,)),
        ({"combined_usage_object": _ATTEMPT_USAGE, "response_cost": 0.0}, (0.0,)),
        ({"combined_usage_object": _ATTEMPT_USAGE, "response_cost": -0.5}, (0.0,)),
        ({"response_cost": 0.5}, (0.0,)),
        (_guardrail_only_failure(cost_in_spend=False), (0.0,)),
        (_retry_only_failure(attempt_cost=0.0), (0.0, 0.0)),
    ],
    ids=[
        "recovered-stream",
        "guardrail-only",
        "retry-only",
        "no-cost",
        "zero-recovered-cost",
        "negative-recovered-cost",
        "cost-without-usage",
        "guardrail-cost-outside-spend",
        "zero-cost-retry",
    ],
)
async def test_disabling_error_logs_drops_only_failures_that_billed_nothing(
    live_spend_counters: SpendCounterStore,
    monkeypatch: pytest.MonkeyPatch,
    disable_error_logs: bool,
    failure: Mapping[str, object],
    row_costs: tuple[float, ...],
):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"disable_error_logs": disable_error_logs})
    writer: Final = _RecordingSpendWriter()

    await _fail_request(ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, writer)), failure)

    suppressed: Final = disable_error_logs and not any(cost > 0 for cost in row_costs)
    assert tuple(row["response_cost"] for row in writer.rows) == (() if suppressed else row_costs)


_COMMITTED_COUNTERS: Final = MappingProxyType(
    {
        "spend:committed:key:hashed-key": 0.2,
        "spend:committed:team:team-1": 0.3,
        "spend:committed:user:user-1": 0.4,
    }
)
_BUDGETED_KEY_AND_TEAM: Final = CommittedBudgetSpend(
    counter_keys=EntitySpendCounterKeys.of(
        token="hashed-key", team_id="team-1", user_id=None, org_id=None, end_user_id=None
    )
)


def _committed_counter_values(counters: SpendCounterStore) -> dict[str, float | None]:
    return {key: counters.get_local(key) for key in _COMMITTED_COUNTERS}


def _committed_counters_after_charging_key_and_team(charged: float) -> dict[str, float]:
    return {
        "spend:committed:key:hashed-key": 0.2 + charged,
        "spend:committed:team:team-1": 0.3 + charged,
        "spend:committed:user:user-1": 0.4,
    }


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("failure", "charged"),
    [
        ({"combined_usage_object": Usage(prompt_tokens=30), "response_cost": 0.125}, 0.125),
        (_failure_with_billed_attempts(), 1.25),
    ],
    ids=["recovered_stream_cost", "billed_retries"],
)
async def test_a_failed_charge_moves_only_the_committed_counters_auth_named_as_budgeted(
    live_spend_counters: SpendCounterStore, failure: Mapping[str, object], charged: float
):
    """The remaining budget gauges read the committed counters, so a charge missing from them shows as budget the
    request never left behind, until the next reseed from the database."""
    from litellm.proxy.proxy_server import increment_spend_counters

    for key, spend in _COMMITTED_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request_and_finish_counting_in_background(increment_spend_counters, failure, _BUDGETED_KEY_AND_TEAM)

    assert _committed_counter_values(live_spend_counters) == pytest.approx(
        _committed_counters_after_charging_key_and_team(charged)
    )


@pytest.mark.asyncio
async def test_a_failed_completed_charge_moves_only_the_committed_counters_auth_named_as_budgeted(
    live_spend_counters: SpendCounterStore,
):
    for key, spend in _COMMITTED_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request(
        ProxyDBLogger(),
        {"standard_logging_object": {"cost_finalized": True, "response_cost": 0.125}},
        _BUDGETED_KEY_AND_TEAM,
    )

    assert _committed_counter_values(live_spend_counters) == pytest.approx(
        _committed_counters_after_charging_key_and_team(0.125)
    )


@pytest.mark.asyncio
async def test_a_completed_cost_failure_raises_the_live_spend_counters_once(live_spend_counters: SpendCounterStore):
    """A failure whose cost was already finalized settles through the success path's write, which raises the
    counters itself."""
    for key, spend in _LIVE_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request(
        ProxyDBLogger(), {"standard_logging_object": {"cost_finalized": True, "response_cost": 0.125}}
    )

    assert await _counter_values(live_spend_counters) == pytest.approx(
        {key: spend + 0.125 for key, spend in _LIVE_COUNTERS.items()}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("disable_error_logs", [False, True])
async def test_failure_spend_rows_leave_the_live_spend_counters_alone_while_spend_updates_are_disabled(
    live_spend_counters: SpendCounterStore, monkeypatch: pytest.MonkeyPatch, disable_error_logs: bool
):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.general_settings",
        {"disable_spend_updates": True, "disable_error_logs": disable_error_logs},
    )
    for key, spend in _LIVE_COUNTERS.items():
        live_spend_counters.set_local(key, spend)

    await _fail_request(ProxyDBLogger(), _failure_with_billed_attempts())

    assert await _counter_values(live_spend_counters) == pytest.approx(_LIVE_COUNTERS)


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_a_failing_spend_counter_store_is_still_sent_every_failure_spend_row():
    counters: Final = AsyncMock(side_effect=RuntimeError("redis unavailable"))

    await _fail_request_and_finish_counting_in_background(counters, _failure_with_billed_attempts())

    assert [call.kwargs["response_cost"] for call in counters.call_args_list] == [0.5, 0.25, 0.5]


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_a_slow_spend_counter_store_lets_the_failure_out_and_raises_the_counters_once_it_answers():
    store_answers: Final = asyncio.Event()
    raised_cost: Final[asyncio.Future[object]] = asyncio.get_running_loop().create_future()

    async def slow_counter_store(**counter_args: object) -> None:
        await store_answers.wait()
        raised_cost.set_result(counter_args["response_cost"])

    logger: Final = ProxyDBLogger(spend_counters=lambda: slow_counter_store, failure_counter_wait_seconds=0)

    await _fail_request(
        logger,
        {
            "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
            "response_cost": 0.125,
        },
    )
    assert not raised_cost.done()

    store_answers.set()
    assert await raised_cost == 0.125


@pytest.mark.asyncio
async def test_a_failure_spend_row_lands_in_the_key_budget_window_as_of_the_request_start(
    live_spend_counters: SpendCounterStore, monkeypatch: pytest.MonkeyPatch
):
    """The window row's one-time seed from the spend log stops at the request start, which keeps the failure row
    it already logged from being counted twice. Only the legacy writers queue this row, so the ledger is off."""
    from litellm.proxy import proxy_server
    from litellm.proxy.proxy_server import proxy_logging_obj

    monkeypatch.setitem(proxy_server.general_settings, "use_spend_logs_ledger", False)

    window_queue: Final = proxy_logging_obj.db_spend_update_writer.window_spend_update_queue
    await window_queue.flush_and_get_aggregated_window_spend_transactions()
    key_cache: Final = UserApiKeyCache()
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", key_cache)
    request_start: Final = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)
    reset_at: Final = request_start + timedelta(days=10)
    await key_cache.async_set_cache(
        AuthObject.virtual_key("hashed-key"),
        UserAPIKeyAuth(
            token="hashed-key",
            budget_limits=[{"budget_duration": "30d", "max_budget": 100.0, "reset_at": reset_at.isoformat()}],
        ),
    )

    await _fail_request(
        ProxyDBLogger(),
        {
            "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
            "response_cost": 0.125,
            "start_time": request_start,
        },
    )

    assert [
        (row["entity_type"], row["entity_id"], row["spend"], row["started_at"])
        for row in await window_queue.flush_and_get_aggregated_window_spend_transactions()
    ] == [("key", "hashed-key", pytest.approx(0.125), "2026-10-20T12:00:00.000000")]


@pytest.mark.asyncio
@pytest.mark.timeout(30)
async def test_a_billed_attempt_on_a_deployment_the_router_dropped_debits_every_attributed_access_group(
    live_spend_counters: SpendCounterStore, monkeypatch: pytest.MonkeyPatch
):
    """Its spend row names the dropped deployment, which narrows nothing, so the counters must not narrow it to the
    final attempt's groups either."""
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-4.1",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"id": "dep-b", "access_groups": ["pool"]},
                }
            ]
        ),
    )

    from litellm.proxy.proxy_server import increment_spend_counters

    await _fail_request_and_finish_counting_in_background(
        increment_spend_counters,
        {
            **_failure_with_billed_attempts(),
            "metadata": {MODEL_ACCESS_GROUP_METADATA_KEY: ["pool", "premium"], "model_info": {"id": "dep-b"}},
        },
    )

    assert {
        group: live_spend_counters.get_local(f"spend:model_access_group:{group}")
        for group in ("premium", "pool")
    } == pytest.approx({"premium": 0.25, "pool": 1.25})


@pytest.mark.asyncio
async def test_track_cost_callback_enriches_user_id_for_mcp_style_metadata():
    """MCP tool calls may only carry user_api_key; user/team rollups still need user_id."""
    from litellm.proxy._types import UserAPIKeyAuth

    logger = ProxyDBLogger()
    key_obj = UserAPIKeyAuth(
        api_key="hashed-key",
        user_id="mcp-user@example.com",
        team_id="team-123",
        org_id="org-456",
        key_alias="mcp-key",
    )

    kwargs = {
        "call_type": "call_mcp_tool",
        "model": "MCP: echo",
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
            }
        },
        "standard_logging_object": {
            "response_cost": 10.0,
            "request_tags": [],
            "metadata": {},
        },
    }

    with (
        patch(
            "litellm.proxy.hooks.proxy_track_cost_callback.get_key_object",
            new_callable=AsyncMock,
            return_value=key_obj,
        ),
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters",
            new_callable=AsyncMock,
        ) as mock_increment,
        patch(
            "litellm.proxy.proxy_server.update_cache",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging,
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response={"id": "mcp-call-1"},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        mock_increment.assert_awaited_once()
        assert mock_increment.call_args.kwargs["user_id"] == "mcp-user@example.com"
        assert mock_increment.call_args.kwargs["team_id"] == "team-123"
        assert mock_increment.call_args.kwargs["org_id"] == "org-456"

        update_kwargs = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs
        assert update_kwargs["user_id"] == "mcp-user@example.com"
        assert update_kwargs["team_id"] == "team-123"
        assert kwargs["litellm_params"]["metadata"]["user_api_key_user_id"] == "mcp-user@example.com"


@pytest.mark.asyncio
async def test_track_cost_callback_keeps_guardrail_cost_on_cache_hit():
    """A cache hit skips the LLM, not the guardrail that screened the prompt, so the
    guardrail's provider charge must still reach spend logs and budgets. The payload
    already prices the LLM share at 0 on a cache hit, so its response_cost is the
    guardrail cost alone and the callback must pass it through untouched."""
    logger = ProxyDBLogger()
    kwargs = {
        "call_type": "acompletion",
        "model": "gpt-4o",
        "cache_hit": True,
        "response_cost": 0.0,
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_user_id": "user-1",
                "user_api_key_team_id": "team-1",
            }
        },
        "standard_logging_object": {
            "response_cost": 0.0003,
            "request_tags": [],
            "metadata": {},
            "cost_breakdown": {"guardrail_cost": 0.0003, "total_cost": 0.0003},
        },
    }

    with (
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as mock_increment,  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
        patch(
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),  # test-quality-ok: same function-body import, no injection seam
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,  # test-quality-ok: same function-body import, no injection seam
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response={"id": "cached-call-1"},
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        update_kwargs = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs
        assert update_kwargs["response_cost"] == pytest.approx(0.0003)
        assert mock_increment.call_args.kwargs["response_cost"] == pytest.approx(0.0003)


@pytest.mark.parametrize(
    "call_type, expected",
    [
        ("pass_through_endpoint", True),
        ("llm_passthrough_route", True),
        ("allm_passthrough_route", True),
        ("aretrieve_batch", True),
        ("acompletion", False),
        ("call_mcp_tool", True),
        (None, False),
    ],
)
def test_should_track_cost_callback_pass_through_without_owner(call_type, expected):
    """Regression for LIT-3782: unauthenticated pass-through requests (auth=false)
    carry no key/user/team/end-user, yet must still be tracked so they land in
    LiteLLM_SpendLogs. Explicit MCP passthrough calls require the same handling.
    Other call types with no owner stay untracked.

    aretrieve_batch is included for the same reason: CheckBatchCost's synthetic
    logging_obj for a completed managed batch only ever carries
    user_api_key_user_id/user_api_key_team_id from LiteLLM_ManagedObjectTable,
    both of which are None for a batch created with the master key or a
    team-less key (the table never stores the raw key hash). Before this fix,
    such a batch's cost silently never reached LiteLLM_SpendLogs."""
    assert (
        _should_track_cost_callback(
            user_api_key=None,
            user_id=None,
            team_id=None,
            end_user_id=None,
            call_type=call_type,
        )
        is expected
    )


def test_should_track_cost_callback_respects_disabled_spend_updates(monkeypatch):
    monkeypatch.setattr(ProxyUpdateSpend, "disable_spend_updates", staticmethod(lambda: True))

    assert (
        _should_track_cost_callback(
            user_api_key="key",
            user_id="user",
            team_id="team",
            end_user_id="end-user",
            call_type="call_mcp_tool",
        )
        is False
    )


@pytest.mark.parametrize(
    "call_type, expect_spend_log",
    [
        ("pass_through_endpoint", True),
        ("call_mcp_tool", True),
        ("aretrieve_batch", True),
        ("acompletion", False),
        (None, False),
    ],
)
@pytest.mark.asyncio
async def test_track_cost_callback_logs_unauthenticated_pass_through_request(call_type, expect_spend_log):
    """Regression for LIT-3782: a pass-through request with auth=false reaches the
    cost callback with no key/user/team/end-user. Before the fix the spend-log
    write was skipped and the request never appeared in request/usage logs. It
    must now be written for pass-through and MCP tool call types while other
    unauthenticated calls remain skipped.

    aretrieve_batch is included because CheckBatchCost's completed-batch cost
    event reaches this same callback with no attributable key/user/team when
    the batch was created with the master key or a team-less key."""
    logger = ProxyDBLogger()

    kwargs = {
        "call_type": call_type,
        "model": "unknown",
        "litellm_params": {"metadata": {}},
        "standard_logging_object": {
            "response_cost": 0.0,
            "request_tags": None,
        },
        "stream": False,
    }

    with (
        patch(
            "litellm.proxy.proxy_server.increment_spend_counters",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.update_cache",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_logging_obj",
        ) as mock_proxy_logging,
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

        assert mock_proxy_logging.db_spend_update_writer.update_database.await_count == (1 if expect_spend_log else 0)


class _FakeDeploymentLookup:
    """Deployment lookup returning the access groups each deployment declares."""

    def __init__(self, deployments):
        self._deployments = deployments

    def registry(self):
        return self

    def deployment_dict(self, id):
        if id not in self._deployments:
            return None
        return {"model_name": "premium-haiku", "model_info": {"id": id, "access_groups": list(self._deployments[id])}}


def _model_access_group_kwargs(granted, served_model_id=None):
    metadata = {"user_api_key": "hashed-key", "user_api_key_user_id": "user-1"}
    if granted is not None:
        metadata[MODEL_ACCESS_GROUP_METADATA_KEY] = list(granted)
    return {
        "call_type": "acompletion",
        "model": "premium-haiku",
        "litellm_call_id": "test-call-id",
        "litellm_params": {"metadata": metadata},
        "stream": False,
        "standard_logging_object": {"response_cost": 0.25, "request_tags": None, "model_id": served_model_id},
    }


@pytest.mark.asyncio
async def test_track_cost_callback_counts_no_spend_for_a_tag_created_after_the_request_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finished: Final = datetime.now(timezone.utc)

    async def rows(*_: object) -> Mapping[str, LiteLLM_TagTable]:
        return {
            "earlier": LiteLLM_TagTable(tag_name="earlier", created_at=finished - timedelta(seconds=1)),
            "later": LiteLLM_TagTable(tag_name="later", created_at=finished + timedelta(seconds=1)),
        }

    counted: Final = AsyncMock()
    cached: Final = AsyncMock()
    proxy_logging: Final = MagicMock()
    proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
    proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.read_tag_objects_batch", rows)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    monkeypatch.setattr("litellm.proxy.proxy_server.increment_spend_counters", counted)
    monkeypatch.setattr("litellm.proxy.proxy_server.update_cache", cached)

    await ProxyDBLogger()._PROXY_track_cost_callback(
        kwargs={
            "call_type": "acompletion",
            "model": "gpt-4o",
            "litellm_params": {"metadata": {"user_api_key": "hashed-key"}},
            "stream": False,
            "standard_logging_object": {"response_cost": 0.25, "request_tags": ["earlier", "later"]},
        },
        completion_response=None,
        start_time=finished,
        end_time=finished,
    )
    await asyncio.sleep(0)

    assert counted.await_args.kwargs["tags"] == ["earlier"]
    assert cached.await_args.kwargs["tags"] == ["earlier"]


async def _groups_charged_by_the_callback(kwargs, deployments=None):
    """The groups the callback hands the spend counters for one request.

    The callback resolves ``proxy_logging_obj`` and the router by importing them off
    ``proxy_server`` inside its own body, so there is no seam to inject either through.
    """
    logger = ProxyDBLogger()
    with (
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: the arguments to this call are the boundary under test
            "litellm.proxy.hooks.proxy_track_cost_callback._update_database_and_spend_counters",
            new=AsyncMock(),
        ) as mock_update,
        patch(  # test-quality-ok: llm_router is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.llm_router", new=_FakeDeploymentLookup(deployments or {})
        ),
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer = MagicMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()

        await logger._PROXY_track_cost_callback(
            kwargs=kwargs,
            completion_response=None,
            start_time=datetime.now(),
            end_time=datetime.now(),
        )

    return mock_update.await_args.kwargs["model_access_groups"]


@pytest.mark.asyncio
async def test_track_cost_callback_charges_the_model_access_groups_auth_stamped():
    """Auth stamps the matched groups onto request metadata; the callback has to carry them through.

    Without this hop nothing writes ``spend:model_access_group:*`` on the normal path, so with
    reservations disabled the budget check reads a counter no one maintains.
    """
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=["premium", "starter"]),
    )

    assert charged == ("premium", "starter")


@pytest.mark.asyncio
async def test_track_cost_callback_charges_no_model_access_group_when_none_were_stamped():
    """A request no budgeted group authorized must not debit anything."""
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=None),
    )

    assert charged == ()


@pytest.mark.asyncio
async def test_spend_counters_only_debit_the_group_the_served_deployment_belongs_to():
    """A caller granted two pools that both cover the model group only draws down the pool that served.

    The database writer already narrows by served deployment, so passing the unnarrowed set to the
    live counters let one request block a pool the persisted spend never debited.
    """
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=["premium", "tier0"], served_model_id="deployment-premium"),
        deployments={"deployment-premium": ["premium"], "deployment-tier0": ["tier0"]},
    )

    assert charged == ("premium",)


@pytest.mark.asyncio
async def test_spend_counters_keep_every_granted_group_when_the_deployment_is_unknown():
    """An unidentifiable deployment leaves the auth-time set standing, so nothing silently stops billing."""
    charged = await _groups_charged_by_the_callback(
        kwargs=_model_access_group_kwargs(granted=["premium", "tier0"], served_model_id="deployment-gone"),
        deployments={"deployment-premium": ["premium"]},
    )

    assert charged == ("premium", "tier0")


def _offload_kwargs() -> dict:
    big_prompt = "x" * 10_000
    reservation = {"reserved_cost": 0.5, "entries": [{"counter_key": "key:hash-1", "reserved_cost": 0.5}]}
    return {
        "litellm_call_id": "call-1",
        "call_type": "acompletion",
        "model": "gpt-4o",
        "custom_llm_provider": "openai",
        "stream": False,
        "cache_hit": None,
        "response_cost": 0.0125,
        "completion_start_time": datetime(2026, 1, 1, 0, 0, 1),
        "messages": [{"role": "user", "content": big_prompt}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "litellm_params": {
            "api_base": "https://api.openai.com",
            "preset_cache_key": None,
            "proxy_server_request": {"body": {"messages": [{"role": "user", "content": big_prompt}]}},
            "metadata": {
                "user_api_key": "hash-1",
                "user_api_key_hash": "hash-1",
                "user_api_key_alias": "alias-1",
                "user_api_key_user_id": "user-1",
                "user_api_key_team_id": "team-1",
                "user_api_key_org_id": "org-1",
                "user_api_key_end_user_id": "end-user-1",
                "user_api_key_auth": UserAPIKeyAuth(api_key="hash-1", budget_reservation=reservation),
                "model_group": "gpt-4o",
                "model_info": {"id": "deployment-1"},
                "tags": ["tag-a"],
            },
        },
        "standard_logging_object": {
            "id": "chatcmpl-1",
            "trace_id": "trace-1",
            "response_cost": 0.0125,
            "model": "gpt-4o-2024-08-06",
            "model_id": "deployment-1",
            "model_group": "gpt-4o",
            "api_base": "https://api.openai.com",
            "custom_llm_provider": "openai",
            "prompt_tokens": 5000,
            "completion_tokens": 4000,
            "total_tokens": 9000,
            "request_tags": ["tag-a"],
            "request_model_access_groups": ["premium"],
            "messages": [{"role": "user", "content": big_prompt}],
            "response": {"choices": [{"message": {"content": "y" * 10_000}}]},
            "model_parameters": {"temperature": 0.1},
            "metadata": {
                "user_api_key_hash": "hash-1",
                "user_api_key_end_user_id": "end-user-1",
                "usage_object": {"prompt_tokens": 5000, "completion_tokens": 4000, "total_tokens": 9000},
            },
            "hidden_params": {"litellm_overhead_time_ms": 3},
            "model_map_information": {},
            "cost_breakdown": {"input_cost": 0.0125, "output_cost": 0.0},
        },
    }


def _offload_response() -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-1",
        model="gpt-4o-2024-08-06",
        choices=[
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call-1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        usage=Usage(prompt_tokens=5000, completion_tokens=4000, total_tokens=9000),
    )


class _RecordingHandler:
    def __init__(self) -> None:
        self.lines: list[bytes] = []  # mutable-ok: test double records the events the sidecar received

    async def __call__(self, line: bytes) -> None:
        self.lines.append(line)


async def _no_fallback(line: bytes) -> None:
    raise AssertionError("the sidecar was reachable, nothing should fall back")


@pytest.mark.asyncio
async def test_async_log_success_event_hands_the_sidecar_a_compact_event_and_skips_the_pipeline(socket_path: Path):
    handler = _RecordingHandler()
    consumer = SpendEventConsumer(handler)
    address = UnixAddress(path=str(socket_path))
    server = await consumer.serve(address)
    producer = SpendEventProducer(
        address=address, on_unavailable="fallback", buffer_size=10, connect_timeout=1.0, fallback=_no_fallback
    )
    logger = ProxyDBLogger(producer)

    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as counters,
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        await logger.async_log_success_event(_offload_kwargs(), _offload_response(), datetime.now(), datetime.now())
        await producer.close(drain_timeout=5.0)
        server.close()
        assert await consumer.drain(timeout=5.0) == 0

    mock_proxy_logging.db_spend_update_writer.update_database.assert_not_awaited()
    counters.assert_not_awaited()
    assert producer.stats().sent == 1
    assert len(handler.lines) == 1
    assert len(handler.lines[0]) < 4_000
    event = decode_spend_event(handler.lines[0])
    assert not isinstance(event, SpendEventDecodeError)
    assert event.litellm_params["metadata"]["user_api_key_team_id"] == "team-1"
    assert event.response_cost == 0.0125


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tenant_metadata", "stored"),
    [
        ({"user_api_key_metadata": {"store_prompts_in_spend_logs": False}}, False),
        ({"user_api_key_team_metadata": {"store_prompts_in_spend_logs": False}}, False),
        ({"user_api_key_team_metadata": {"store_prompts_in_spend_logs": "false"}}, False),
        ({"user_api_key_metadata": {}, "user_api_key_team_metadata": {}}, True),
    ],
)
async def test_spend_event_leaves_out_bodies_for_tenants_that_turned_off_prompt_storage(
    socket_path: Path, monkeypatch: pytest.MonkeyPatch, tenant_metadata: dict[str, object], stored: bool
):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    handler: Final = _RecordingHandler()
    consumer: Final = SpendEventConsumer(handler)
    address: Final = UnixAddress(path=str(socket_path))
    server: Final = await consumer.serve(address)
    producer: Final = SpendEventProducer(
        address=address, on_unavailable="fallback", buffer_size=10, connect_timeout=1.0, fallback=_no_fallback
    )
    kwargs: Final[dict[str, object]] = _offload_kwargs()
    kwargs["litellm_params"]["metadata"].update(tenant_metadata)

    await ProxyDBLogger(producer).async_log_success_event(kwargs, _offload_response(), datetime.now(), datetime.now())
    await producer.close(drain_timeout=5.0)
    server.close()
    assert await consumer.drain(timeout=5.0) == 0

    event: Final = decode_spend_event(handler.lines[0])
    assert not isinstance(event, SpendEventDecodeError)
    assert (event.litellm_params["proxy_server_request"] is not None) is stored
    assert ("messages" in event.standard_logging_object) is stored


def _completed_batch() -> LiteLLMBatch:
    return LiteLLMBatch(
        id="batch_abc",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-in",
        output_file_id="file-out",
        object="batch",
        status="completed",
    )


def _redacted_completed_batch() -> object:
    return perform_redaction({}, _completed_batch())


def _completed_video() -> VideoObject:
    return VideoObject(id="video_abc", object="video", status="completed")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("job_kwargs", "polled_job"),
    [
        ({"call_type": CallTypes.aretrieve_batch.value}, _completed_batch),
        (
            {
                "call_type": CallTypes.aretrieve_batch.value,
                POLLED_BATCH_ID_KWARG: "batch_abc",
                POLLED_BATCH_COST_IS_FINAL_KWARG: True,
            },
            _redacted_completed_batch,
        ),
        ({"call_type": "avideo_status"}, _completed_video),
        (
            {
                "call_type": "pass_through_endpoint",
                SETTLES_BACKGROUND_RESPONSE_KWARG: BackgroundResponseSettlement.SETTLES,
            },
            _offload_response,
        ),
    ],
    ids=["batch_retrieve", "redacted_batch_retrieve", "video_status_poll", "background_response_settling_read"],
)
async def test_async_log_success_event_keeps_job_polls_in_process(job_kwargs, polled_job):
    """The spend event leaves out the polled video's status and id and a background response's settlement flag,
    which decide whether the poll charges the job and which spend row it writes."""
    producer = SpendEventProducer(
        address=UnixAddress(path="/nonexistent/spend.sock"),
        on_unavailable="drop",
        buffer_size=10,
        connect_timeout=1.0,
        fallback=_no_fallback,
    )
    logger = ProxyDBLogger(producer)
    kwargs = {**_offload_kwargs(), **job_kwargs}
    completed_job = polled_job()

    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        await logger.async_log_success_event(kwargs, completed_job, datetime.now(), datetime.now())

    mock_proxy_logging.db_spend_update_writer.update_database.assert_awaited_once()
    assert producer.stats().queued == 0


async def _spend_row_written_by(run) -> tuple[SpendLogsPayload, dict, tuple[str, ...]]:
    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ) as counters,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        await run()
        mock_proxy_logging.db_spend_update_writer.update_database.assert_awaited_once()
        written = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs
        counters.assert_awaited_once()
        counted = dict(counters.await_args.kwargs)

    row = get_logging_payload(
        kwargs=written["kwargs"],
        response_obj=written["completion_response"],
        start_time=written["start_time"],
        end_time=written["end_time"],
    )
    return row, counted, response_tool_call_names(written["completion_response"])


@pytest.mark.asyncio
async def test_sidecar_writes_the_same_spend_row_and_counters_as_the_in_process_path():
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    end_time = datetime(2026, 1, 1, 0, 0, 2)

    async def in_process() -> None:
        await ProxyDBLogger().async_log_success_event(_offload_kwargs(), _offload_response(), start_time, end_time)

    async def via_sidecar() -> None:
        line = build_spend_event(_offload_kwargs(), _offload_response(), start_time, end_time, store_bodies=False)
        assert isinstance(line, bytes)
        await run_spend_event(line)

    in_process_row, in_process_counters, in_process_tools = await _spend_row_written_by(in_process)
    sidecar_row, sidecar_counters, sidecar_tools = await _spend_row_written_by(via_sidecar)

    assert sidecar_row == in_process_row
    assert in_process_row["spend"] == 0.0125
    assert in_process_row["team_id"] == "team-1"
    assert in_process_row["end_user"] == "end-user-1"
    assert in_process_row["total_tokens"] == 9000
    assert in_process_row["model_id"] == "deployment-1"
    assert in_process_row["request_tags"] == '["tag-a"]'
    assert in_process_row["messages"] == "{}"
    assert in_process_row["response"] == "{}"
    assert sidecar_counters == in_process_counters
    assert in_process_counters["token"] == "hash-1"
    assert in_process_counters["response_cost"] == 0.0125
    assert in_process_counters["budget_reservation"]["reserved_cost"] == 0.5
    assert in_process_counters["model_access_groups"] == ("premium",)
    assert sidecar_tools == in_process_tools == ("get_weather",)


def _kwargs_stamped_for(caller: UserAPIKeyAuth) -> dict[str, object]:
    base: Final = _offload_kwargs()
    stamped: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"metadata": {"model_group": "gpt-4o", "model_info": {"id": "deployment-1"}}},
        user_api_key_dict=caller,
        _metadata_variable_name="metadata",
    )
    logged: Final = base["standard_logging_object"]
    return {
        **base,
        "litellm_params": {**base["litellm_params"], "metadata": stamped["metadata"]},
        "standard_logging_object": {**logged, "metadata": {"usage_object": logged["metadata"]["usage_object"]}},
    }


async def _log_success(kwargs: dict[str, object], via_sidecar: bool) -> None:
    start_time: Final = datetime(2026, 1, 1, 0, 0, 0)
    end_time: Final = datetime(2026, 1, 1, 0, 0, 2)
    if not via_sidecar:
        await ProxyDBLogger().async_log_success_event(kwargs, _offload_response(), start_time, end_time)
        return
    line: Final = build_spend_event(kwargs, _offload_response(), start_time, end_time, store_bodies=False)
    assert isinstance(line, bytes)
    await run_spend_event(line)


def _caller_signed_in_by(sign_in: str) -> UserAPIKeyAuth:
    if sign_in == "jwt":
        return UserAPIKeyAuth(api_key=None, jwt_claims={"sub": "svc-unmapped", "client_id": "svc-unmapped"})
    caller: Final = UserAPIKeyAuth(api_key=None)
    if sign_in == "custom_auth":
        caller.authenticated_by_custom_auth = True
    if sign_in == "trusted_header":
        caller.via_trusted_header = True
    return caller


@pytest.mark.asyncio
@pytest.mark.parametrize("via_sidecar", [False, True], ids=["in_process", "sidecar"])
@pytest.mark.parametrize("sign_in", ["jwt", "custom_auth", "trusted_header"])
async def test_a_signed_in_caller_with_no_key_user_or_team_gets_a_success_spend_row(
    sign_in: str, via_sidecar: bool
) -> None:
    kwargs: Final = _kwargs_stamped_for(_caller_signed_in_by(sign_in))

    row, counted, _ = await _spend_row_written_by(lambda: _log_success(kwargs, via_sidecar))

    assert row["spend"] == 0.0125
    assert row["total_tokens"] == 9000
    assert row["model_id"] == "deployment-1"
    assert counted["token"] is None
    assert counted["user_id"] is None
    assert counted["team_id"] is None


def _sub_call_metadata(sub_call: str, caller: UserAPIKeyAuth) -> Mapping[str, object]:
    from litellm.integrations.websearch_interception.handler import (
        WebSearchInterceptionLogger,
        _ParentRequestCorrelation,  # pyright: ignore[reportPrivateUsage]  # the search's parent correlation shape
    )
    from litellm.litellm_core_utils.internal_call_metadata import (
        forwarded_internal_call_metadata,
        sanitized_forwardable_call_metadata,
    )
    from litellm.llms.anthropic.messages.utils import proxy_sub_call_metadata
    from litellm.proxy.common_utils.semantic_text_index import embedding_spend_metadata
    from litellm.types.utils import AUTOROUTER_CLASSIFIER_CALL_ORIGIN, SHADOW_EVAL_JUDGE_CALL_ORIGIN

    parent: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"metadata": {}}, user_api_key_dict=caller, _metadata_variable_name="metadata"
    )["metadata"]
    if sub_call == "semantic_search_embedding":
        return embedding_spend_metadata(caller)
    if sub_call == "web_search":
        return WebSearchInterceptionLogger._build_search_request_metadata(  # pyright: ignore[reportPrivateUsage]  # the search's own spend metadata
            caller, "gpt-4o", _ParentRequestCorrelation(None, None, None, None)
        )
    if sub_call == "shadow_eval":
        return sanitized_forwardable_call_metadata(parent, SHADOW_EVAL_JUDGE_CALL_ORIGIN)
    if sub_call == "anthropic_compaction_or_safeguard":
        return proxy_sub_call_metadata(parent)
    return forwarded_internal_call_metadata(parent, AUTOROUTER_CLASSIFIER_CALL_ORIGIN)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sub_call",
    [
        "semantic_search_embedding",
        "web_search",
        "shadow_eval",
        "anthropic_compaction_or_safeguard",
        "autorouter_classifier",
    ],
)
async def test_a_sub_call_for_a_jwt_caller_with_no_key_user_or_team_gets_a_success_spend_row(sub_call: str) -> None:
    caller_metadata: Final = _sub_call_metadata(sub_call, _caller_signed_in_by("jwt"))
    base: Final = _kwargs_stamped_for(UserAPIKeyAuth(api_key=None))
    kwargs: Final = {
        **base,
        "litellm_params": {
            **base["litellm_params"],
            "metadata": {**caller_metadata, "model_group": "gpt-4o", "model_info": {"id": "deployment-1"}},
        },
    }

    row, counted, _ = await _spend_row_written_by(lambda: _log_success(kwargs, via_sidecar=False))

    assert row["spend"] == 0.0125
    assert counted["token"] is None


@pytest.mark.parametrize(
    "caller, flagged",
    [
        (UserAPIKeyAuth(api_key=None, jwt_claims={"sub": "svc-unmapped"}), True),
        (UserAPIKeyAuth(api_key=None, user_id="mapped-user", jwt_claims={"email": "mapped-user"}), False),
        (UserAPIKeyAuth(api_key="hashed-key", jwt_claims={"sub": "svc-mapped-to-a-key"}), False),
        (UserAPIKeyAuth(api_key=None, team_id="team-1", jwt_claims={"sub": "svc-team"}), False),
        (UserAPIKeyAuth(api_key=None, end_user_id="customer-1", jwt_claims={"sub": "svc-customer"}), False),
        (UserAPIKeyAuth(api_key="hashed-key"), False),
    ],
    ids=[
        "jwt_that_names_no_one",
        "jwt_mapped_to_a_user",
        "jwt_mapped_to_a_key",
        "jwt_mapped_to_a_team",
        "jwt_mapped_to_an_end_user",
        "virtual_key",
    ],
)
def test_callbacks_see_the_sign_in_flag_only_for_a_caller_that_names_no_one(
    caller: UserAPIKeyAuth, flagged: bool
) -> None:
    metadata: Final = LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data={"metadata": {}}, user_api_key_dict=caller, _metadata_variable_name="metadata"
    )["metadata"]

    assert caller_signed_in_without_key(metadata) is flagged
    assert ("user_api_key_signed_in_without_key" in metadata) is flagged


@pytest.mark.asyncio
@pytest.mark.parametrize("via_sidecar", [False, True], ids=["in_process", "sidecar"])
async def test_a_jwt_caller_naming_only_an_end_user_gets_a_spend_row_while_end_user_cost_tracking_is_off(
    via_sidecar: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_end_user_cost_tracking", True)
    caller: Final = UserAPIKeyAuth(api_key=None, end_user_id="customer-1", jwt_claims={"sub": "svc-customer"})

    row, counted, _ = await _spend_row_written_by(lambda: _log_success(_kwargs_stamped_for(caller), via_sidecar))

    assert row["spend"] == 0.0125
    assert counted["end_user_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("via_sidecar", [False, True], ids=["in_process", "sidecar"])
async def test_a_success_from_a_caller_who_never_signed_in_and_has_no_key_writes_no_spend_row(
    via_sidecar: bool,
) -> None:
    written: Final[list[Mapping[str, object]]] = []  # mutable-ok: records each spend row the writer is handed

    async def record(**row: object) -> bool:
        written.append(row)
        return True

    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: same function-body import, no injection seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = record
        await _log_success(_kwargs_stamped_for(UserAPIKeyAuth(api_key=None)), via_sidecar)

    assert written == []


@pytest.mark.asyncio
async def test_sidecar_keeps_guardrail_prompt_text_out_of_a_no_log_spend_row(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.general_settings, "use_spend_logs_ledger", False)
    monkeypatch.setitem(proxy_server.general_settings, "store_prompts_in_spend_logs", True)
    matched_prompt_text: Final = "zebrafishsecret"
    base: Final = _offload_kwargs()
    kwargs: Final = {
        **base,
        "litellm_params": {**base["litellm_params"], "no-log": True},
        "standard_logging_object": {
            **base["standard_logging_object"],
            "guardrail_information": [
                {
                    "guardrail_name": "cf-mask",
                    "guardrail_status": "success",
                    "guardrail_response": [{"type": "blocked_word", "keyword": matched_prompt_text}],
                    "match_details": [{"type": "blocked_word", "snippet": matched_prompt_text}],
                }
            ],
        },
    }
    start_time: Final = datetime(2026, 1, 1, 0, 0, 0)
    end_time: Final = datetime(2026, 1, 1, 0, 0, 2)

    async def in_process() -> None:
        await ProxyDBLogger().async_log_success_event(kwargs, _offload_response(), start_time, end_time)

    async def via_sidecar() -> None:
        line = build_spend_event(kwargs, _offload_response(), start_time, end_time, store_bodies=False)
        assert isinstance(line, bytes)
        await run_spend_event(line)

    in_process_row, _, _ = await _spend_row_written_by(in_process)
    sidecar_row, _, _ = await _spend_row_written_by(via_sidecar)

    assert matched_prompt_text not in json.dumps(sidecar_row, default=str), sidecar_row["metadata"]
    assert sidecar_row == in_process_row
    assert sidecar_row["spend"] == 0.0125
    assert json.loads(sidecar_row["metadata"])["guardrail_information"][0]["guardrail_name"] == "cf-mask"


@pytest.mark.asyncio
async def test_sidecar_ignores_an_undecodable_event():  # test-quality-ok: a discarded event has no observable output other than the DB writer never being reached
    with (
        patch(  # test-quality-ok: the callback imports this from proxy_server inside its body, so there is no injection seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging
    ):
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock()
        await run_spend_event(b"garbage\n")
    mock_proxy_logging.db_spend_update_writer.update_database.assert_not_awaited()


def _spend_row_error_information(update_database_kwargs: Mapping[str, object]) -> dict[str, object]:
    row: Final = get_logging_payload(
        kwargs=cast(dict, update_database_kwargs["kwargs"]),
        response_obj=update_database_kwargs["completion_response"],
        start_time=cast(datetime, update_database_kwargs["start_time"]),
        end_time=cast(datetime, update_database_kwargs["end_time"]),
    )
    return json.loads(row["metadata"])["error_information"]


@pytest.mark.asyncio
async def test_failure_hook_spend_row_truncates_a_long_provider_error_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MAX_STRING_LENGTH_PROMPT_IN_DB", "100")
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    logger: Final = ProxyDBLogger(spend_writer=lambda: writer)
    provider_error: Final = "upstream failure " + "x" * 1000

    await logger.async_post_call_failure_hook(
        request_data={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=litellm.InternalServerError(message=provider_error, llm_provider="openai", model="gpt-4o"),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    stored_message: Final = _spend_row_error_information(writer.update_database.call_args.kwargs)["error_message"]
    assert isinstance(stored_message, str)
    assert stored_message.count("skipped") == 1
    kept_chars: Final = len(stored_message.split("... (")[0]) + len(stored_message.rsplit(") ...", 1)[1])
    skipped_chars: Final = int(stored_message.split("skipped ", 1)[1].split(" chars", 1)[0])
    assert kept_chars + skipped_chars > len(provider_error)


@pytest.mark.asyncio
async def test_async_post_call_failure_hook_persists_no_raw_model_on_an_unknown_model_rejection():
    raw_model: Final = "opus-4.6 Please summarize my medical records\nPatient has diabetes"
    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock()
    logger: Final = ProxyDBLogger(spend_writer=lambda: writer)

    await logger.async_post_call_failure_hook(
        request_data={"model": raw_model, "messages": [{"role": "user", "content": "hi"}]},
        original_exception=ProxyModelNotFoundError(route="/chat/completions", model_name=raw_model),
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key"),
    )

    error_information: Final = _spend_row_error_information(writer.update_database.call_args.kwargs)
    assert "medical records" not in json.dumps(error_information)
    assert (
        error_information["error_message"]
        == "/chat/completions: Invalid model name passed in. Call `/v1/models` to view available models for your key."
    )
    assert error_information["error_class"] == "ProxyModelNotFoundError"


class _NeverStringifiedMetadataValue:
    def __repr__(self) -> str:
        raise AssertionError("a request metadata value was stringified by the cost tracking failure path")

    __str__ = __repr__


def _spend_write_kwargs_with_metadata_value(metadata_value: object) -> dict:
    return {
        "call_type": "acompletion",
        "model": "gpt-5.4-mini",
        "litellm_call_id": "test-call-id",
        "stream": False,
        "response_cost": 4.725e-05,
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_user_id": "user-1",
                "user_context": metadata_value,
                "headers": {"user-agent": metadata_value},
            },
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("log_level", [logging.WARNING, logging.DEBUG])
async def test_track_cost_callback_failure_alert_never_carries_request_metadata_values(log_level):
    logger: Final = ProxyDBLogger()
    records: list[logging.LogRecord] = []
    handler: Final = logging.Handler()
    handler.emit = records.append
    previous_level: Final = verbose_proxy_logger.level
    verbose_proxy_logger.setLevel(log_level)
    verbose_proxy_logger.addHandler(handler)
    try:
        with patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging:
            mock_proxy_logging.failed_tracking_alert = AsyncMock()
            mock_proxy_logging.db_spend_update_writer = MagicMock()
            mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(
                side_effect=Exception("READONLY You can't write against a read only replica.")
            )

            await logger._PROXY_track_cost_callback(
                kwargs=_spend_write_kwargs_with_metadata_value(_NeverStringifiedMetadataValue()),
                completion_response=ModelResponse(),
                start_time=datetime.now(),
                end_time=datetime.now(),
            )
            await asyncio.sleep(0)
    finally:
        verbose_proxy_logger.removeHandler(handler)
        verbose_proxy_logger.setLevel(previous_level)

    mock_proxy_logging.failed_tracking_alert.assert_awaited_once()
    alert: Final = mock_proxy_logging.failed_tracking_alert.await_args.kwargs
    assert alert["failing_model"] == "gpt-5.4-mini"
    assert "READONLY You can't write against a read only replica." in alert["error_message"]
    assert "model: gpt-5.4-mini" in alert["error_message"]
    assert "call_type: acompletion" in alert["error_message"]

    failure_debug_lines: Final = [
        record.getMessage()
        for record in records
        if record.levelno == logging.DEBUG and "Cost tracking callback failed" in record.getMessage()
    ]
    if log_level == logging.DEBUG:
        assert len(failure_debug_lines) == 1
        assert "user_context" in failure_debug_lines[0]
        assert "headers" in failure_debug_lines[0]
    else:
        assert failure_debug_lines == []


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_field", ["agent_id", "billing_agent_id"])
async def test_autonomous_llm_callback_persists_without_human_or_key(
    identity_field: str,
) -> None:  # test-quality-ok: verifies anonymous-agent charges reach the persistence boundary; no injection seam
    kwargs: Final = {
        "call_type": "acompletion",
        "model": "test-model",
        "response_cost": 0.01,
        "litellm_params": {"metadata": {identity_field: "autonomous-agent"}},
    }
    with patch(
        "litellm.proxy.hooks.proxy_track_cost_callback._update_database_and_spend_counters",
        new_callable=AsyncMock,
        return_value=False,
    ) as persist:
        await ProxyDBLogger()._PROXY_track_cost_callback(
            kwargs=kwargs, completion_response=ModelResponse(), start_time=datetime.now(), end_time=datetime.now()
        )
    persist.assert_awaited_once()
    assert persist.call_args.kwargs["response_cost"] == 0.01
    assert persist.call_args.kwargs["user_id"] is None
    assert persist.call_args.kwargs["user_api_key"] is None
    assert persist.call_args.kwargs["kwargs"]["litellm_params"]["metadata"][identity_field] == "autonomous-agent"


@pytest.mark.parametrize("agent_id,expected", [(None, False), ("autonomous-agent", True)])
def test_autonomous_agent_cost_tracking_needs_no_human_or_virtual_key(agent_id: str | None, expected: bool) -> None:
    assert (
        _should_track_cost_callback(
            user_api_key=None, user_id=None, team_id=None, end_user_id=None, call_type="acompletion", agent_id=agent_id
        )
        is expected
    )


_CALL_START: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_track_cost_callback_enqueue_emits_no_service_span():  # test-quality-ok: no event is the behaviour
    """Spend tracking only enqueues into the in-memory spend queues here, no Postgres round
    trip happens, so neither a ``batch_write_to_db`` nor a ``postgres`` service event may be
    emitted; the flush that writes the queue emits its own table-named spans."""
    from litellm.proxy.proxy_server import proxy_logging_obj

    logger = ProxyDBLogger()
    kwargs = {
        "model": "gpt-4",
        "call_type": "acompletion",
        "litellm_params": {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_user_id": "user-1",
                "litellm_parent_otel_span": MagicMock(name="server-span"),
            },
        },
        "standard_logging_object": {"response_cost": 0.1, "request_tags": None},
        "stream": False,
    }
    success_hook = AsyncMock()
    update_database = AsyncMock()
    with (
        patch.object(proxy_logging_obj.service_logging_obj, "async_service_success_hook", success_hook),
        patch.object(proxy_logging_obj.db_spend_update_writer, "update_database", update_database),
    ):
        await logger._PROXY_track_cost_callback(
            kwargs=kwargs, completion_response=None, start_time=_CALL_START, end_time=_CALL_START + timedelta(seconds=1)
        )
        await asyncio.sleep(0)

    assert update_database.await_count == 1, "the spend enqueue itself must still run"
    assert success_hook.await_count == 0, [call.kwargs for call in success_hook.await_args_list]


class _SharedCounter:
    def __init__(self) -> None:
        self.totals: dict[str, float] = {}

    async def async_increment(self, key: str, value: float, ttl: int | None = None) -> float:
        self.totals[key] = self.totals.get(key, 0) + value
        return self.totals[key]


def _grounded_gemini_kwargs(response_cost: float) -> dict:
    return {
        "model": "vertex_ai/gemini-test",
        "call_type": "acompletion",
        "response_cost": response_cost,
        "litellm_params": {"metadata": {"user_api_key": "sk-test", "user_api_key_user_id": "user-1"}},
        "standard_logging_object": {
            "response_cost": response_cost,
            "request_tags": None,
            "cache_hit": None,
            "custom_llm_provider": "vertex_ai",
            "cost_breakdown": {
                "input_cost": 0.0,
                "output_cost": 0.0,
                "tool_usage_cost": 0.5,
                "total_cost": response_cost,
            },
            "model_map_information": {
                "model_map_key": "vertex_ai/gemini-test",
                "model_map_value": {
                    "litellm_provider": "vertex_ai",
                    "mode": "chat",
                    "web_search_billing_unit": "per_query",
                    "search_context_cost_per_query": {"search_context_size_medium": 0.1},
                    "search_free_requests": {"count": 100, "period": "month", "shared_group": "test"},
                },
            },
        },
        "stream": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("opted_in", "finalized"), [(True, False), (False, False), (True, True)])
async def test_track_cost_callback_frees_grounding_under_the_allowance_only_when_opted_in(monkeypatch, opted_in, finalized):
    monkeypatch.setattr(litellm, "apply_search_free_tier", opted_in, raising=False)
    counter = _SharedCounter()
    kwargs = _grounded_gemini_kwargs(response_cost=1.0)
    kwargs["standard_logging_object"]["cost_finalized"] = finalized
    response = ModelResponse(
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=5),
        )
    )

    with (
        patch(  # test-quality-ok: increment_spend_counters is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.increment_spend_counters", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: update_cache is a proxy_server global the callback reads lazily, no seam
            "litellm.proxy.proxy_server.update_cache", new_callable=AsyncMock
        ),
        patch(  # test-quality-ok: callback imports proxy_logging_obj off proxy_server in its body, no seam
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_proxy_logging,
    ):
        mock_proxy_logging.failed_tracking_alert = AsyncMock()
        mock_proxy_logging.db_spend_update_writer.update_database = AsyncMock(return_value=True)
        mock_proxy_logging.slack_alerting_instance.customer_spend_alert = AsyncMock()
        mock_proxy_logging.internal_usage_cache.dual_cache.redis_cache = counter

        await ProxyDBLogger()._PROXY_track_cost_callback(
            kwargs=kwargs, completion_response=response, start_time=_CALL_START, end_time=_CALL_START
        )
        await asyncio.sleep(0)

        mock_proxy_logging.failed_tracking_alert.assert_not_called()
        mock_proxy_logging.db_spend_update_writer.update_database.assert_awaited_once()

    breakdown = kwargs["standard_logging_object"]["cost_breakdown"]
    if opted_in and not finalized:
        assert kwargs["response_cost"] == pytest.approx(1.0 - 5 * 0.1)
        assert breakdown["original_cost"] == 1.0 and breakdown["discount_amount"] == pytest.approx(5 * 0.1)
        assert sum(counter.totals.values()) == 5
    else:
        assert kwargs["response_cost"] == 1.0 and "discount_amount" not in breakdown
        assert counter.totals == {}

    written_cost = mock_proxy_logging.db_spend_update_writer.update_database.await_args.kwargs["response_cost"]
    assert written_cost == pytest.approx(kwargs["standard_logging_object"]["response_cost"])


@pytest.mark.asyncio
async def test_batch_accounting_failures_stay_with_their_originating_call() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import track_batch_accounting

    logger: Final = ProxyDBLogger()
    dependency: Final = SimpleNamespace(failed_tracking_alert=AsyncMock())

    async def fail_before_accounting(call_id: str) -> None:
        await logger.async_log_success_event(
            kwargs={
                "litellm_call_id": call_id,
                "call_type": "aretrieve_batch",
                "model": "batch-model",
                "stream": False,
                "response_cost": None,
            },
            response_obj=None,
            start_time=_CALL_START,
            end_time=_CALL_START,
        )

    async def independent_batch() -> bool:
        with track_batch_accounting("independent") as outcome:
            await fail_before_accounting("independent")
        return outcome.retryable_failure

    with patch("litellm.proxy.proxy_server.proxy_logging_obj", dependency):
        with track_batch_accounting("outer") as outer:
            await fail_before_accounting("unrelated")
            assert outer.retryable_failure is False
            with track_batch_accounting("inner") as inner:
                await fail_before_accounting("inner")
            assert inner.retryable_failure is True
            assert outer.retryable_failure is False
            independent, _ = await asyncio.gather(independent_batch(), fail_before_accounting("outer"))
            assert independent is True
            assert outer.retryable_failure is True
            with pytest.raises(asyncio.CancelledError):
                with track_batch_accounting("cancelled") as cancelled:
                    raise asyncio.CancelledError
            await fail_before_accounting("cancelled")
            assert cancelled.retryable_failure is False


@pytest.mark.asyncio
async def test_batch_accounting_does_not_retry_after_settling_a_budget_reservation() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import track_batch_accounting

    reservation: Final[dict[str, object]] = {"reserved_cost": 0.5, "entries": ()}
    dependency: Final = SimpleNamespace(failed_tracking_alert=AsyncMock())
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", dependency):
        with track_batch_accounting("reserved") as outcome:
            await ProxyDBLogger().async_log_success_event(
                kwargs={
                    "litellm_call_id": "reserved",
                    "call_type": "aretrieve_batch",
                    "model": "batch-model",
                    "stream": False,
                    "response_cost": None,
                    "litellm_params": {"metadata": {"user_api_key_budget_reservation": reservation}},
                },
                response_obj=None,
                start_time=_CALL_START,
                end_time=_CALL_START,
            )
    assert reservation["finalized"] is True
    assert outcome.retryable_failure is False


@pytest.mark.asyncio
async def test_batch_accounting_does_not_retry_after_a_search_allowance_update(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import track_batch_accounting

    monkeypatch.setattr(litellm, "apply_search_free_tier", True)
    counter: Final = _SharedCounter()
    dependency: Final = SimpleNamespace(
        failed_tracking_alert=AsyncMock(),
        internal_usage_cache=SimpleNamespace(dual_cache=SimpleNamespace(redis_cache=counter)),
    )
    kwargs: Final = {**_grounded_gemini_kwargs(response_cost=1.0), "litellm_call_id": "grounded-batch"}
    response: Final = ModelResponse(
        usage=Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=5),
        )
    )
    with patch("litellm.proxy.proxy_server.proxy_logging_obj", dependency):
        with track_batch_accounting("grounded-batch") as outcome:
            await ProxyDBLogger().async_log_success_event(kwargs, response, _CALL_START, _CALL_START)

    assert sum(counter.totals.values()) == 5
    assert outcome.failed is True
    assert outcome.retryable_failure is False


_ROUTED_REQUEST: Final[Mapping[str, object]] = {
    "model": "anthropic-haiku-4-5",
    "messages": [{"role": "user", "content": "hi"}],
    "proxy_server_request": {"request_id": "req-1"},
    "litellm_call_id": "call-1",
}
_PRE_ROUTING_REQUEST: Final[Mapping[str, object]] = {
    **_ROUTED_REQUEST,
    REJECTED_BEFORE_REQUEST_SETUP_KEY: REJECTED_BEFORE_REQUEST_SETUP,
}
_SPOOFED_REQUEST: Final[Mapping[str, object]] = {**_ROUTED_REQUEST, REJECTED_BEFORE_REQUEST_SETUP_KEY: True}
_INVALID_REQUEST_400: Final = ProxyException(
    message="Violated guardrail policy", type="invalid_request_error", param=None, code=400
)
_PROVIDER_AUTH_ERROR: Final = litellm.AuthenticationError(
    message="bad key", llm_provider="anthropic", model="claude-haiku-4-5"
)


@pytest.mark.parametrize(
    ("exception", "request_data", "expected"),
    [
        (_INVALID_REQUEST_400, _PRE_ROUTING_REQUEST, True),
        (litellm.BudgetExceededError(current_cost=1.0, max_budget=0.0), _PRE_ROUTING_REQUEST, True),
        (ProxyModelNotFoundError(route="/chat/completions", model_name="4.6"), _ROUTED_REQUEST, True),
        (_INVALID_REQUEST_400, _ROUTED_REQUEST, False),
        (_INVALID_REQUEST_400, _SPOOFED_REQUEST, False),
        (_PROVIDER_AUTH_ERROR, _ROUTED_REQUEST, False),
        (
            litellm.RateLimitError(message="slow down", llm_provider="anthropic", model="claude-haiku-4-5"),
            _ROUTED_REQUEST,
            False,
        ),
        (HTTPException(status_code=429, detail="Max parallel request limit reached"), _ROUTED_REQUEST, False),
    ],
    ids=[
        "bad-body",
        "budget",
        "unknown-model",
        "guardrail-block",
        "guardrail-block-with-client-spoofed-marker",
        "provider-auth",
        "provider-429",
        "proxy-429",
    ],
)
def test_is_pre_routing_rejection_is_decided_by_pipeline_stage_not_exception_type(
    exception: Exception, request_data: Mapping[str, object], expected: bool
) -> None:
    assert is_pre_routing_rejection(exception, request_data) is expected


class _RecordingSpendWriter:
    def __init__(self) -> None:
        self.rows: list[Mapping[str, object]] = []  # mutable-ok: test double records the spend rows written

    async def update_database(self, **kwargs: object) -> None:
        self.rows.append(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("flag_enabled", "exception", "request_data", "rows_written"),
    [
        (True, _INVALID_REQUEST_400, _PRE_ROUTING_REQUEST, 0),
        (True, litellm.BudgetExceededError(current_cost=1.0, max_budget=0.0), _PRE_ROUTING_REQUEST, 0),
        (True, ProxyModelNotFoundError(route="/chat/completions", model_name="4.6"), _ROUTED_REQUEST, 0),
        (True, _INVALID_REQUEST_400, _ROUTED_REQUEST, 1),
        (True, _INVALID_REQUEST_400, _SPOOFED_REQUEST, 1),
        (True, _PROVIDER_AUTH_ERROR, _ROUTED_REQUEST, 1),
        (False, _INVALID_REQUEST_400, _PRE_ROUTING_REQUEST, 1),
        (False, litellm.BudgetExceededError(current_cost=1.0, max_budget=0.0), _PRE_ROUTING_REQUEST, 1),
    ],
    ids=[
        "flag-bad-body",
        "flag-budget",
        "flag-unknown-model",
        "flag-guardrail-block-kept",
        "flag-guardrail-block-with-spoofed-marker-kept",
        "flag-provider-error-kept",
        "off-bad-body",
        "off-budget",
    ],
)
async def test_async_post_call_failure_hook_disable_pre_routing_error_logs(
    flag_enabled: bool, exception: Exception, request_data: Mapping[str, object], rows_written: int
) -> None:
    writer: Final = _RecordingSpendWriter()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test_api_key", user_id="u", team_id="t", request_route="/chat/completions"
    )
    with patch("litellm.proxy.proxy_server.general_settings", {"disable_pre_routing_error_logs": flag_enabled}):
        await ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, writer)).async_post_call_failure_hook(
            request_data={**request_data, "metadata": dict[str, object]()},
            original_exception=exception,
            user_api_key_dict=user_api_key_dict,
        )
    assert len(writer.rows) == rows_written


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_data", "rows_written"),
    [
        ({**_ROUTED_REQUEST, FAILURE_ROW_ALREADY_WRITTEN_KEY: FAILURE_ROW_ALREADY_WRITTEN}, 0),
        ({**_ROUTED_REQUEST, FAILURE_ROW_ALREADY_WRITTEN_KEY: True}, 1),
        (_ROUTED_REQUEST, 1),
    ],
    ids=["already-written", "client-spoofed-marker", "unmarked"],
)
async def test_async_post_call_failure_hook_settles_the_reservation_but_writes_no_second_row_for_a_billed_failure(
    request_data: Mapping[str, object], rows_written: int
) -> None:
    writer: Final = _RecordingSpendWriter()
    user_api_key_dict: Final = UserAPIKeyAuth(
        api_key="test_api_key",
        request_route="/v1/responses",
        budget_reservation={"reserved_cost": 0.5, "entries": []},
    )
    with patch(
        "litellm.proxy.spend_tracking.budget_reservation.release_budget_reservation", new_callable=AsyncMock
    ) as release:
        await ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, writer)).async_post_call_failure_hook(
            request_data={**request_data, "metadata": dict[str, object]()},
            original_exception=litellm.RateLimitError(message="crossed budget", llm_provider="", model="gpt-4o-mini"),
            user_api_key_dict=user_api_key_dict,
        )
    assert release.await_count == 1
    assert release.await_args.kwargs["budget_reservation"] is user_api_key_dict.budget_reservation
    assert len(writer.rows) == rows_written



@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("marked", "rows_written"), [(False, 1), (True, 0)], ids=["refused-caller", "failed-authentication"]
)
async def test_async_post_call_failure_hook_writes_no_row_for_a_failed_authentication(
    marked: bool, rows_written: int
) -> None:
    writer: Final = _RecordingSpendWriter()
    refusal: Final = ProxyException(
        message="Authentication Error, Invalid API key provided.",
        type=ProxyErrorTypes.auth_error,
        param=None,
        code=401,
    )
    if marked:
        mark_authentication_failure(refusal)
    await ProxyDBLogger(spend_writer=lambda: cast(DBSpendUpdateWriter, writer)).async_post_call_failure_hook(
        request_data={"metadata": dict[str, object]()},
        original_exception=refusal,
        user_api_key_dict=UserAPIKeyAuth(api_key="test_api_key", request_route="/chat/completions"),
    )
    assert len(writer.rows) == rows_written

class _RecordedCharges:
    def __init__(self, outcomes: tuple[bool, ...]) -> None:
        self.outcomes = outcomes
        self.calls: tuple[tuple[object, float, dict[str, object] | None], ...] = ()

    async def __call__(
        self, *, kwargs: dict, response_cost: float, budget_reservation: dict[str, object] | None
    ) -> bool:
        self.calls = (*self.calls, (kwargs.get("response_cost"), response_cost, budget_reservation))
        return self.outcomes[len(self.calls) - 1]


_GUARDED_POLL: Final = MappingProxyType(
    {
        "call_type": "avideo_status",
        "response_cost": 0.43,
        "standard_logging_object": {"guardrail_information": [{"guardrail_name": "priced", "guardrail_cost": 0.01}]},
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcomes", "poll", "charged", "second_call"),
    [
        ((True,), _GUARDED_POLL, 0.43, None),
        ((False, True), _GUARDED_POLL, 0.01, (0.01, 0.01, None)),
        ((False, False), _GUARDED_POLL, None, (0.01, 0.01, None)),
        ((False,), {"response_cost": 0.43}, None, None),
        ((False,), {**_GUARDED_POLL, "call_type": "aretrieve_batch"}, None, None),
    ],
    ids=[
        "first_poll_pays_the_job",
        "repeat_poll_pays_its_guardrail",
        "guardrail_charge_not_written",
        "repeat_poll_free",
        "repeat_batch_poll_free_whatever_its_guardrails_cost",
    ],
)
async def test_a_poll_of_an_already_charged_job_still_charges_its_own_guardrails(outcomes, poll, charged, second_call):
    charge_spend: Final = _RecordedCharges(outcomes)
    reservation: Final = {"reserved": 0.43}

    assert await _charge_request_cost(charge_spend, dict(poll), 0.43, reservation) == charged
    assert charge_spend.calls == ((0.43, 0.43, reservation), *(() if second_call is None else (second_call,)))


def _billed_failure_row(metadata: Mapping[str, object], snapshot: object) -> Mapping[str, object]:
    return {"litellm_params": {"metadata": metadata}, "standard_logging_object": snapshot}


def test_a_billed_failure_for_a_customer_carries_the_surcharge_and_records_it() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge

    snapshot: Final = {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}}
    row: Final = _billed_failure_row({"user_api_key_customer_org_id": "org-1"}, snapshot)
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, kwargs = _failure_row_with_customer_surcharge(1.0, row)
    assert cost == pytest.approx(1.02)
    recorded: Final = cast("Mapping[str, Mapping[str, object]]", kwargs["standard_logging_object"])
    assert recorded["cost_breakdown"]["customer_margin_percent"] == 0.02
    assert recorded["cost_breakdown"]["customer_margin_amount"] == pytest.approx(0.02)
    assert snapshot == {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}}


@pytest.mark.parametrize(
    ("metadata", "row_cost", "snapshot"),
    [
        ({"user_api_key_team_id": "team-1"}, 1.0, {"response_cost": 1.0}),
        ({"user_api_key_customer_org_id": "org-1"}, 0.0, {"response_cost": 0.0}),
        (
            {"user_api_key_customer_org_id": "org-1"},
            1.02,
            {"response_cost": 1.02, "cost_finalized": True, "cost_breakdown": {"customer_margin_amount": 0.02}},
        ),
    ],
    ids=["no customer", "nothing billed", "already surcharged"],
)
def test_a_failure_row_is_not_surcharged_without_a_customer_a_cost_or_twice(
    metadata: Mapping[str, object], row_cost: float, snapshot: Mapping[str, object]
) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge

    row: Final = _billed_failure_row(metadata, dict(snapshot))
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, kwargs = _failure_row_with_customer_surcharge(row_cost, row)
    assert cost == row_cost
    assert kwargs["standard_logging_object"] == snapshot


def test_a_billed_failure_with_no_snapshot_records_the_surcharge_on_its_spend_row() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge
    from litellm.proxy.spend_tracking.customer_cost_margin import customer_margin_share_of_spend
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    row: Final = _billed_failure_row({"user_api_key_customer_org_id": "org-1"}, None)
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, kwargs = _failure_row_with_customer_surcharge(2.0, row)
    assert cost == pytest.approx(2.04)
    now: Final = datetime.now(timezone.utc)
    spend_row: Final = get_logging_payload(
        kwargs={**kwargs, "response_cost": cost}, response_obj=None, start_time=now, end_time=now
    )
    assert spend_row["spend"] == pytest.approx(2.04)
    assert customer_margin_share_of_spend(json.loads(spend_row["metadata"]), spend_row["spend"]) == pytest.approx(0.04)


@pytest.mark.asyncio
@pytest.mark.parametrize(("app_margin", "billed"), [(None, 1.02), (0.05, 1.05), (0, 1.0)])
async def test_a_billed_responses_failure_on_a_customer_bound_key_writes_a_spend_row_at_its_app_surcharge(
    app_margin: float | None, billed: float
) -> None:
    from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
    from litellm.proxy.spend_tracking.customer_cost_margin import customer_margin_share_of_spend

    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock(return_value=False)
    binding: Final = CustomerUsageAttribution(customer_org_id="org-1").model_dump_json()
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
            request_data={
                "model": "gpt-5.6",
                "input": "Hello",
                "metadata": {"trace": "t-1"},
                "litellm_metadata": {
                    CUSTOMER_USAGE_METADATA_KEY: binding,
                    "user_api_key_customer_hierarchy": {
                        "customer_org_id": "org-1",
                        "app_id": "app-1",
                        "app_customer_margin": app_margin,
                    },
                },
                "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
                "response_cost": 1.0,
                "standard_logging_object": {
                    "response_cost": 1.0,
                    "cost_breakdown": {"total_cost": 1.0},
                    "metadata": {},
                    "model_map_information": None,
                },
                "proxy_server_request": {"url": "http://localhost/v1/responses", "body": {"model": "gpt-5.6"}},
            },
            original_exception=Exception("stream broke mid-flight"),
            user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", request_route="/v1/responses"),
        )

    written: Final = writer.update_database.call_args.kwargs
    assert written["response_cost"] == pytest.approx(billed)
    now: Final = datetime.now(timezone.utc)
    spend_row: Final = get_logging_payload(
        kwargs={**written["kwargs"], "response_cost": written["response_cost"]},
        response_obj=None,
        start_time=now,
        end_time=now,
    )
    assert spend_row["spend"] == pytest.approx(billed)
    assert customer_margin_share_of_spend(json.loads(spend_row["metadata"]), spend_row["spend"]) == pytest.approx(
        billed - 1.0
    )


def _customer_bound_stream_failure(app_margin: float | None) -> dict[str, object]:
    from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution

    return {
        "model": "gpt-5.6",
        "metadata": {"trace": "t-1"},
        "litellm_metadata": {
            CUSTOMER_USAGE_METADATA_KEY: CustomerUsageAttribution(customer_org_id="org-1").model_dump_json(),
            "user_api_key_customer_hierarchy": {
                "customer_org_id": "org-1",
                "app_id": "app-1",
                "app_customer_margin": app_margin,
            },
        },
        "combined_usage_object": Usage(prompt_tokens=30, completion_tokens=40, total_tokens=70),
        "response_cost": 1.0,
        "standard_logging_object": {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}, "metadata": {}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("app_margin", "billed"), [(None, 1.02), (0.05, 1.05)])
async def test_charged_failure_rows_report_the_surcharged_cost_and_tokens_the_failure_writer_charged(
    app_margin: float | None, billed: float
) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import charged_failure_rows

    writer: Final = MagicMock(spec=DBSpendUpdateWriter)
    writer.update_database = AsyncMock(return_value=False)
    user_api_key_dict: Final = UserAPIKeyAuth(api_key="hashed-key", request_route="/v1/responses")
    stream_broke: Final = Exception("stream broke mid-flight")
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        charged: Final = charged_failure_rows(
            _customer_bound_stream_failure(app_margin), stream_broke, user_api_key_dict
        )
        await ProxyDBLogger(spend_writer=lambda: writer).async_post_call_failure_hook(
            request_data=_customer_bound_stream_failure(app_margin),
            original_exception=stream_broke,
            user_api_key_dict=user_api_key_dict,
        )

    written_cost: Final = writer.update_database.call_args.kwargs["response_cost"]
    assert written_cost == pytest.approx(billed)
    assert [(row.cost, row.prompt_tokens, row.completion_tokens, row.total_tokens) for row in charged] == [
        (pytest.approx(written_cost), 30, 40, 70)
    ]


def _openai_logging_obj(call_id: str, *, stream: bool, call_type: str) -> Logging:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params

    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "hi"}],
        stream=stream,
        call_type=call_type,
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user="",
        optional_params={"service_tier": "auto"},
        litellm_params=get_litellm_params(custom_llm_provider="openai"),
        custom_llm_provider="openai",
    )
    return logging_obj


def _lifted_failure(logging_obj: Logging) -> dict[str, object]:
    from litellm.proxy.utils import _failure_fields_to_lift

    return {"model": "gpt-group", "metadata": {}, **_failure_fields_to_lift({"litellm_logging_obj": logging_obj})}


async def _responses_stream_that_ended_in_response_failed() -> tuple[dict[str, object], Exception]:
    from litellm.exceptions import MidStreamFallbackError
    from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator, drain_logging_tasks
    from litellm.utils import ProviderConfigManager

    logging_obj: Final = _openai_logging_obj("responses-failed-after-billing", stream=True, call_type="aresponses")
    failed_event: Final = {
        "type": "response.failed",
        "sequence_number": 1,
        "response": {
            "id": "resp_failed_after_billing",
            "object": "response",
            "created_at": 1790000000,
            "status": "failed",
            "model": "gpt-5.6",
            "output": [],
            "service_tier": "priority",
            "error": {"code": "server_error", "message": "boom"},
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
    }
    iterator: Final = ResponsesAPIStreamingIterator(
        response=httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=f"data: {json.dumps(failed_event)}\n\n".encode()
        ),
        model="gpt-5.6",
        responses_api_provider_config=ProviderConfigManager.get_provider_responses_api_config(
            provider="openai", model="gpt-5.6"
        ),
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    with pytest.raises(MidStreamFallbackError) as failed:
        await anext(aiter(iterator))
    await drain_logging_tasks()
    return _lifted_failure(logging_obj), failed.value


async def _chat_answer_a_guardrail_blocked() -> tuple[dict[str, object], Exception]:
    logging_obj: Final = _openai_logging_obj("chat-blocked-after-billing", stream=False, call_type="acompletion")
    logging_obj.prepare_response_cost(
        ModelResponse(
            model="gpt-5.6",
            service_tier="priority",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        ),
        datetime(2026, 1, 1),
    )
    blocked: Final = Exception("post_call guardrail blocked the response")
    await logging_obj.async_failure_handler(exception=blocked, traceback_exception="")
    return _lifted_failure(logging_obj), blocked


async def _finished_chat_stream_a_guardrail_refused() -> tuple[dict[str, object], Exception]:
    logging_obj: Final = _openai_logging_obj("chat-stream-refused-after-billing", stream=True, call_type="acompletion")
    logging_obj.record_assembled_response_for_failure(
        ModelResponse(
            model="gpt-5.6",
            service_tier="priority",
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
    )
    refused: Final = Exception("post_call guardrail blocked the streamed response")
    await logging_obj.async_failure_handler(exception=refused, traceback_exception="")
    return _lifted_failure(logging_obj), refused


async def _retry_that_failed_after_an_earlier_attempt_was_cut_mid_stream() -> tuple[dict[str, object], Exception]:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

    logging_obj: Final = _openai_logging_obj("retry-after-cut-stream", stream=True, call_type="acompletion")
    cut_stream: Final = CustomStreamWrapper(
        completion_stream=None, model="gpt-5.6", logging_obj=logging_obj, custom_llm_provider="openai"
    )
    cut_stream.chunks = [
        ModelResponseStream(
            id="chatcmpl-cut",
            created=1742056047,
            model="gpt-5.6",
            object="chat.completion.chunk",
            service_tier="priority",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="The", role="assistant"))],
            usage=Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
        )
    ]
    cut_stream._record_partial_usage_for_failure()
    logging_obj.carry_failed_attempt_usage()
    retry_failed: Final = Exception("the retry failed before the provider reported usage")
    await logging_obj.async_failure_handler(exception=retry_failed, traceback_exception="")
    return _lifted_failure(logging_obj), retry_failed


def _billed_answer(service_tier: str | None, total_tokens: int) -> ModelResponse:
    return ModelResponse(
        model="gpt-5.6",
        service_tier=service_tier,
        usage=Usage(prompt_tokens=total_tokens - 5, completion_tokens=5, total_tokens=total_tokens),
    )


async def _answer_the_provider_marked_failed_after_billing() -> tuple[dict[str, object], Exception]:
    logging_obj: Final = _openai_logging_obj("served-round-failed-after-billing", stream=False, call_type="acompletion")
    served: Final = logging_obj.served_round(_billed_answer("priority", 15))
    logging_obj.record_served_rounds_for_failure(() if served is None else (served,))
    failed: Final = Exception("the provider returned an error body for an answer it billed")
    await logging_obj.async_failure_handler(exception=failed, traceback_exception="")
    return _lifted_failure(logging_obj), failed


async def _follow_up_round_failed_after_two_billed_rounds() -> tuple[dict[str, object], Exception]:
    logging_obj: Final = _openai_logging_obj("agentic-rounds-failed", stream=False, call_type="acompletion")
    rounds: Final = tuple(
        served
        for served in (
            logging_obj.served_round(_billed_answer("flex", 15)),
            logging_obj.served_round(_billed_answer("priority", 25)),
        )
        if served is not None
    )
    logging_obj.record_served_rounds_for_failure(rounds)
    failed: Final = Exception("the third round of the agentic loop failed")
    await logging_obj.async_failure_handler(exception=failed, traceback_exception="")
    return _lifted_failure(logging_obj), failed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "charged_failure",
    (
        pytest.param(_responses_stream_that_ended_in_response_failed, id="responses_stream_ended_in_response_failed"),
        pytest.param(_chat_answer_a_guardrail_blocked, id="chat_answer_reporting_its_tier_only_at_the_top_level"),
        pytest.param(_finished_chat_stream_a_guardrail_refused, id="finished_chat_stream_a_guardrail_refused"),
        pytest.param(
            _retry_that_failed_after_an_earlier_attempt_was_cut_mid_stream,
            id="retry_failed_after_an_earlier_attempt_was_cut_mid_stream",
        ),
        pytest.param(_answer_the_provider_marked_failed_after_billing, id="answer_the_provider_marked_failed"),
        pytest.param(_follow_up_round_failed_after_two_billed_rounds, id="last_of_several_billed_rounds"),
    ),
)
async def test_a_charged_failure_row_carries_the_tier_the_provider_served_over_the_requested_one(
    charged_failure: Callable[[], Awaitable[tuple[dict[str, object], Exception]]],
) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import charged_failure_rows

    request_data, error = await charged_failure()

    rows: Final = charged_failure_rows(request_data, error, UserAPIKeyAuth(token="hashed-key"))

    assert [(row.service_tier, row.cost) for row in rows] == [("priority", request_data["response_cost"])]
    assert rows[0].cost > 0


@pytest.mark.parametrize(("cache_hit", "is_charged"), ((True, False), (False, True)))
def test_a_refused_stream_served_from_the_cache_is_logged_with_its_usage_at_no_cost(
    cache_hit: bool, is_charged: bool
) -> None:
    logging_obj: Final = _openai_logging_obj("refused-cached-stream", stream=True, call_type="atext_completion")
    logging_obj.caching_details = {"cache_hit": cache_hit}
    usage: Final = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    logging_obj.record_assembled_response_for_failure(ModelResponse(model="gpt-5.6", usage=usage))

    assert logging_obj.model_call_details["combined_usage_object"].total_tokens == 15
    assert (logging_obj.model_call_details["response_cost"] > 0) is is_charged


def test_a_billed_failure_is_surcharged_from_the_binding_the_proxy_stamped_beside_litellm_params() -> None:
    from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge

    row: Final = {
        "litellm_metadata": {
            CUSTOMER_USAGE_METADATA_KEY: CustomerUsageAttribution(customer_org_id="org-1").model_dump_json()
        },
        "litellm_params": {"metadata": {"trace": "t-1"}},
        "standard_logging_object": {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}},
    }
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, kwargs = _failure_row_with_customer_surcharge(1.0, row)
    assert cost == pytest.approx(1.02)
    recorded: Final = cast("Mapping[str, Mapping[str, object]]", kwargs["standard_logging_object"])
    assert recorded["cost_breakdown"]["customer_margin_amount"] == pytest.approx(0.02)


def test_a_billed_failure_is_charged_the_app_surcharge_the_proxy_stamped_beside_litellm_params() -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge

    row: Final = {
        "litellm_metadata": {
            "user_api_key_customer_org_id": "org-1",
            "user_api_key_customer_hierarchy": {
                "customer_org_id": "org-1",
                "app_id": "app-1",
                "app_customer_margin": 0.05,
            },
        },
        "litellm_params": {"metadata": {"trace": "t-1"}},
        "standard_logging_object": {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}},
    }
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, _ = _failure_row_with_customer_surcharge(1.0, row)
    assert cost == pytest.approx(1.05)


@pytest.mark.parametrize("stamped_bucket", ["litellm_metadata", "metadata"])
def test_a_billed_failure_is_charged_the_app_surcharge_from_either_metadata_bucket(stamped_bucket: str) -> None:
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge

    stamped: Final = {
        "user_api_key_customer_org_id": "org-1",
        "user_api_key_customer_hierarchy": {"customer_org_id": "org-1", "app_id": "app-1", "app_customer_margin": 0.05},
    }
    caller_bucket: Final = "metadata" if stamped_bucket == "litellm_metadata" else "litellm_metadata"
    row: Final = {
        "litellm_params": {stamped_bucket: stamped, caller_bucket: {"trace": "t-1"}},
        "standard_logging_object": {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}},
    }
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, kwargs = _failure_row_with_customer_surcharge(1.0, row)
    assert cost == pytest.approx(1.05)
    recorded: Final = cast("Mapping[str, Mapping[str, object]]", kwargs["standard_logging_object"])
    assert recorded["cost_breakdown"]["customer_margin_percent"] == 0.05
    assert recorded["cost_breakdown"]["customer_margin_amount"] == pytest.approx(0.05)


@pytest.mark.parametrize("trusted_bucket", ["litellm_metadata", "metadata"])
def test_a_billed_failure_on_a_customer_bound_key_is_surcharged_from_either_metadata_bucket(
    trusted_bucket: str,
) -> None:
    from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY, CustomerUsageAttribution
    from litellm.proxy.hooks.proxy_track_cost_callback import _failure_row_with_customer_surcharge

    binding: Final = CustomerUsageAttribution(customer_org_id="org-1").model_dump_json()
    caller_bucket: Final = "metadata" if trusted_bucket == "litellm_metadata" else "litellm_metadata"
    row: Final = {
        "litellm_params": {trusted_bucket: {CUSTOMER_USAGE_METADATA_KEY: binding}, caller_bucket: {"trace": "t-1"}},
        "standard_logging_object": {"response_cost": 1.0, "cost_breakdown": {"total_cost": 1.0}},
    }
    with patch.dict(litellm.cost_margin_config, {"customer": 0.02}, clear=True):
        cost, kwargs = _failure_row_with_customer_surcharge(1.0, row)
    assert cost == pytest.approx(1.02)
    recorded: Final = cast("Mapping[str, Mapping[str, object]]", kwargs["standard_logging_object"])
    assert recorded["cost_breakdown"]["customer_margin_amount"] == pytest.approx(0.02)


@pytest.mark.asyncio
async def test_failed_request_counts_no_spend_for_a_tag_created_after_it_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failed_at: Final = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    async def rows(*_: object) -> Mapping[str, LiteLLM_TagTable]:
        return {
            "earlier": LiteLLM_TagTable(tag_name="earlier", created_at=failed_at - timedelta(seconds=1)),
            "later": LiteLLM_TagTable(tag_name="later", created_at=failed_at + timedelta(seconds=1)),
        }

    counted: Final = AsyncMock()
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.read_tag_objects_batch", rows)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", MagicMock())

    await ProxyDBLogger(spend_counters=lambda: counted)._raise_row_spend_counters(
        UserAPIKeyAuth(api_key="hashed-key"),
        "hashed-key",
        None,
        0.25,
        {"standard_logging_object": {"request_tags": ["earlier", "later"]}},
        failed_at,
        finished_at=failed_at,
    )

    assert counted.await_args.kwargs["tags"] == ["earlier"]
