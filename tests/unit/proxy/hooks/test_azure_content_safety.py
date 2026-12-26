from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.azure_content_safety import PROXY_AzureContentSafety


def _hook(fail_closed: bool, error: Exception) -> PROXY_AzureContentSafety:
    hook = object.__new__(PROXY_AzureContentSafety)
    hook.fail_closed = fail_closed
    hook.test_violation = AsyncMock(side_effect=error)
    return hook


async def _pre_call(hook: PROXY_AzureContentSafety) -> None:
    await hook.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        cache=DualCache(),
        data={"messages": [{"role": "user", "content": "hello"}]},
        call_type="completion",
    )


@pytest.mark.asyncio
async def test_pre_call_hook_blocks_request_when_fail_closed_and_check_errors():
    hook = _hook(fail_closed=True, error=RuntimeError("azure timeout with internal detail"))

    with pytest.raises(HTTPException) as exc_info:
        await _pre_call(hook)

    assert exc_info.value.status_code == 503
    assert "internal detail" not in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_pre_call_hook_lets_request_through_by_default_when_check_errors():
    hook = _hook(fail_closed=False, error=RuntimeError("azure timeout"))

    assert await _pre_call(hook) is None


@pytest.mark.asyncio
async def test_pre_call_hook_still_propagates_policy_violation():
    violation = HTTPException(status_code=400, detail={"error": "Violated content safety policy"})
    hook = _hook(fail_closed=False, error=violation)

    with pytest.raises(HTTPException) as exc_info:
        await _pre_call(hook)

    assert exc_info.value is violation
