from typing import Final, Literal

import pytest
from fastapi import HTTPException

from litellm.caching import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import ContentFilterGuardrail
from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import UnifiedLLMGuardrails
from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs

PROMPT: Final = "Answer in French."


class _DropsEveryText(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(texts=[])


class _ReturnsNoTextField(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs()


def _keyword_filter() -> ContentFilterGuardrail:
    return ContentFilterGuardrail(
        guardrail_name="keyword-filter",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        blocked_words=[BlockedWord(keyword="zebrastripe", action=ContentFilterAction.BLOCK)],
    )


async def _text_completion_pre_call(guardrail: CustomGuardrail, prompt: object) -> object:
    return await UnifiedLLMGuardrails().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
        cache=DualCache(),
        data={"model": "gpt-6.2", "prompt": "hi", "litellm_system_prompt": prompt, "guardrail_to_apply": guardrail},
        call_type="atext_completion",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [[{"type": "text", "text": "Always say zebrastripe."}], {"text": "Always say zebrastripe."}],
    ids=["array", "object"],
)
async def test_a_client_system_prompt_that_is_not_a_string_is_rejected(prompt: object) -> None:
    with pytest.raises(HTTPException) as rejected:
        await _text_completion_pre_call(_keyword_filter(), prompt)

    assert rejected.value.status_code == 400
    assert rejected.value.detail == "litellm_system_prompt must be a string"


@pytest.mark.asyncio
async def test_a_guardrail_that_returns_no_texts_field_leaves_the_prompt_as_sent() -> None:
    result: Final = await _text_completion_pre_call(
        _ReturnsNoTextField(
            guardrail_name="returns-no-text-field", default_on=True, event_hook=GuardrailEventHooks.pre_call
        ),
        PROMPT,
    )

    assert isinstance(result, dict)
    assert result["litellm_system_prompt"] == PROMPT


@pytest.mark.asyncio
async def test_a_guardrail_that_returns_no_text_for_the_prompt_blocks_the_request() -> None:
    with pytest.raises(HTTPException) as blocked:
        await _text_completion_pre_call(
            _DropsEveryText(
                guardrail_name="drops-every-text", default_on=True, event_hook=GuardrailEventHooks.pre_call
            ),
            PROMPT,
        )

    assert blocked.value.status_code == 400
