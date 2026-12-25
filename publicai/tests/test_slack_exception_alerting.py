from __future__ import annotations

import asyncio
import json
from typing import Final
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import HTTPException

import litellm
from litellm.caching.caching import DualCache
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    BudgetExceededError,
    PermissionDeniedError,
    RateLimitError,
    RateLimitErrorCategory,
)
from litellm.proxy._types import (
    AlertType,
    ModelAccessDeniedProxyException,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.model_access_denied import ModelAccessDeniedHTTPException
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.utils import ProxyLogging


async def _run_failure_hook_alert(
    exc: Exception,
    *,
    error_type: ProxyErrorTypes | None = None,
) -> AsyncMock:
    proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.alert_types = [AlertType.llm_exceptions]
    alerting_handler: Final = AsyncMock()
    with (
        patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
        patch.object(proxy_logging_obj, "alerting_handler", new=alerting_handler),
    ):
        await proxy_logging_obj.post_call_failure_hook(
            request_data={},
            original_exception=exc,
            user_api_key_dict=UserAPIKeyAuth(),
            error_type=error_type,
        )
    await asyncio.sleep(0)
    return alerting_handler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        HTTPException(status_code=400, detail="bad request"),
        HTTPException(status_code=403, detail="forbidden"),
        HTTPException(status_code=429, detail="rate limited"),
        ProxyException(message="content blocked", type="invalid_request_error", param=None, code=400),
        ProxyException(message="forbidden access", type="permission_denied_error", param=None, code=403),
        ProxyException(message="rate limit reached", type="rate_limit_error", param=None, code=429),
        ModelAccessDeniedProxyException(
            message="The requested model 'x' is not available for this API key, or the model name is invalid.",
            internal_message="Key not allowed to access model",
            type="key_model_access_denied",
            param="model",
            code=403,
        ),
        ModelAccessDeniedHTTPException(
            internal_message="Key not allowed to access model",
            status_code=403,
            detail="The requested model 'x' is not available for this API key, or the model name is invalid.",
        ),
        ProxyRateLimitError(detail="LiteLLM rate limit reached for key"),
        BudgetExceededError(current_cost=10.5, max_budget=10.0, message="Budget has been exceeded"),
        BadRequestError(message="Invalid prompt", model="gpt-4o", llm_provider="openai"),
        RateLimitError(
            message="Proxy rate limit",
            llm_provider="openai",
            model="gpt-4o",
            category=RateLimitErrorCategory.LITELLM_RATE_LIMIT,
        ),
        Exception("No api key passed in."),
    ],
)
async def test_client_errors_do_not_trigger_slack_alert(exc: Exception) -> None:
    alerting_handler: Final = await _run_failure_hook_alert(exc)
    assert alerting_handler.called is False


@pytest.mark.asyncio
async def test_json_decode_error_does_not_trigger_slack_alert() -> None:
    with pytest.raises(json.JSONDecodeError) as exc_info:
        json.loads("invalid json {")
    alerting_handler: Final = await _run_failure_hook_alert(exc_info.value)
    assert alerting_handler.called is False


@pytest.mark.asyncio
async def test_auth_error_type_does_not_trigger_slack_alert() -> None:
    alerting_handler: Final = await _run_failure_hook_alert(
        Exception("No api key passed in."),
        error_type=ProxyErrorTypes.auth_error,
    )
    assert alerting_handler.called is False


@pytest.mark.asyncio
async def test_budget_exceeded_with_500_status_still_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "budget_exceeded_status_code", 500)
    exc: Final = BudgetExceededError(current_cost=10.5, max_budget=10.0, message="Server error")
    alerting_handler: Final = await _run_failure_hook_alert(exc)
    assert alerting_handler.called is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        Exception("upstream 503"),
        HTTPException(status_code=502, detail="bad gateway"),
        ProxyException(message="backend down", type="internal_server_error", param=None, code=503),
        RateLimitError(
            message="Rate limit reached on OpenAI",
            llm_provider="openai",
            model="gpt-4o",
            category=RateLimitErrorCategory.VENDOR_RATE_LIMIT,
        ),
        AuthenticationError(
            message="Invalid API Key provided to upstream OpenAI",
            llm_provider="openai",
            model="gpt-4o",
        ),
        PermissionDeniedError(
            message="Upstream Anthropic project lacks access",
            llm_provider="anthropic",
            model="claude-3-opus",
            response=httpx.Response(
                status_code=403,
                request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
            ),
        ),
    ],
)
async def test_vendor_and_server_errors_trigger_slack_alert(exc: Exception) -> None:
    alerting_handler: Final = await _run_failure_hook_alert(exc)
    assert alerting_handler.called is True
