from typing import Final

import pytest
from starlette.requests import Request

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.utils import ProxyLogging


@pytest.mark.asyncio
@pytest.mark.parametrize(("temperature", "expected"), ((0.0, 0.0), (None, 0.7)))
async def test_cli_temperature_zero_overrides_request_temperature(
    monkeypatch: pytest.MonkeyPatch, temperature: float | None, expected: float
) -> None:
    monkeypatch.setenv("LITELLM_DONT_SHOW_FEEDBACK_BOX", "true")
    monkeypatch.setattr(proxy_server, "user_temperature", None)
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "user_debug", False)
    await proxy_server.initialize(
        temperature=temperature, request_timeout=None, drop_params=False, add_function_to_prompt=False
    )

    result: Final = await ProxyBaseLLMRequestProcessing(
        data={"model": "openai/test-model", "temperature": 0.7}
    ).common_processing_pre_call_logic(
        request=Request(
            {"type": "http", "method": "POST", "path": "/v1/chat/completions", "query_string": b"", "headers": []}
        ),
        general_settings={},
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_role=LitellmUserRoles.INTERNAL_USER),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        proxy_config=proxy_server.ProxyConfig(),
        route_type="acompletion",
        user_temperature=proxy_server.user_temperature,
    )

    assert result[0]["temperature"] == expected
