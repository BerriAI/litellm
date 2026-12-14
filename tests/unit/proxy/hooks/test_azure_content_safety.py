from types import SimpleNamespace
from typing import Final

import pytest
from azure.ai.contentsafety.models import TextCategory
from azure.core.exceptions import HttpResponseError, ServiceRequestError
from fastapi import HTTPException

from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.hooks.azure_content_safety import PROXY_AzureContentSafety

USER_KEY: Final = UserAPIKeyAuth(api_key="test-key")
DATA: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}


class _RaisingClient:
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def analyze_text(self, request: object) -> object:
        raise self.error


class _ScoringClient:
    def __init__(self, severity: int) -> None:
        self.severity = severity

    async def analyze_text(self, request: object) -> object:
        return SimpleNamespace(
            categories_analysis=[SimpleNamespace(category=TextCategory.HATE, severity=self.severity)]
        )


def _hook(client: object, **kwargs: bool) -> PROXY_AzureContentSafety:
    hook: Final = PROXY_AzureContentSafety(endpoint="https://example.invalid", api_key="<API_KEY>", **kwargs)
    hook.client = client
    return hook


async def _pre_call(hook: PROXY_AzureContentSafety) -> object:
    return await hook.async_pre_call_hook(
        user_api_key_dict=USER_KEY, cache=DualCache(), data=DATA, call_type="completion"
    )


AZURE_ERRORS: Final = (
    ServiceRequestError("connection refused"),
    HttpResponseError("503 Service Unavailable"),
    RuntimeError("unexpected"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", AZURE_ERRORS)
async def test_pre_call_hook_blocks_request_on_azure_error_when_fail_closed(error: Exception) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _pre_call(_hook(_RaisingClient(error), fail_closed=True))

    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == {"error": "Azure Content-Safety check failed."}
    assert exc_info.value.__cause__ is error


@pytest.mark.asyncio
@pytest.mark.parametrize("error", AZURE_ERRORS)
async def test_pre_call_hook_lets_request_through_on_azure_error_by_default(error: Exception) -> None:
    assert await _pre_call(_hook(_RaisingClient(error))) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_closed", [True, False])
async def test_pre_call_hook_still_rejects_violations_with_400(fail_closed: bool) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _pre_call(_hook(_ScoringClient(severity=6), fail_closed=fail_closed))

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["source"] == "input"


@pytest.mark.asyncio
async def test_pre_call_hook_allows_safe_content_when_fail_closed() -> None:
    assert await _pre_call(_hook(_ScoringClient(severity=0), fail_closed=True)) is None
