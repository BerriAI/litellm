from typing import Final

import pytest
from fastapi import HTTPException

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.policy_engine.pipeline_executor import recorded_guardrail_information
from litellm.proxy.utils import ProxyLogging
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponse


class _RewritingGuardrail(CustomGuardrail):
    shadow_mode = True

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        data["messages"][0]["content"] = "rewritten"
        return "Message violates the policy"

    async def async_moderation_hook(self, data, user_api_key_dict, call_type):
        data["messages"][0]["content"] = "rewritten"
        raise HTTPException(status_code=400, detail="Message violates the policy")

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        response.choices[0].message.content = "rewritten"
        raise HTTPException(status_code=400, detail="Response violates the policy")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage", (GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call, GuardrailEventHooks.post_call)
)
async def test_shadow_guardrail_records_rejections_without_changing_payload(stage: GuardrailEventHooks, monkeypatch):
    guardrail: Final = _RewritingGuardrail(guardrail_name="observer", event_hook=stage, default_on=True)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    proxy: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    user: Final = UserAPIKeyAuth()
    data: Final = {"model": "demo", "messages": [{"role": "user", "content": "original request"}], "metadata": {}}
    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": "original response"}}])

    if stage is GuardrailEventHooks.pre_call:
        await proxy.pre_call_hook(user_api_key_dict=user, data=data, call_type="acompletion")
    elif stage is GuardrailEventHooks.during_call:
        await proxy.during_call_hook(user_api_key_dict=user, data=data, call_type="acompletion")
    else:
        assert await proxy.post_call_success_hook(data=data, user_api_key_dict=user, response=response) is response

    assert data["messages"] == [{"role": "user", "content": "original request"}]
    assert response.choices[0].message.content == "original response"
    assert [
        (entry.get("guardrail_name"), entry.get("guardrail_status")) for entry in recorded_guardrail_information(data)
    ] == [("observer", "shadow_would_block")]
