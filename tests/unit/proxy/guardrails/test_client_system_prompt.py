from typing import Final, Literal

import pytest
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.common_utils import add_system_prompt_to_messages
from litellm.proxy.guardrails.client_system_prompt import folded_client_system_prompt, scanned_client_system_prompt
from litellm.router_attempt import attempt_kwargs
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import CallTypesLiteral, GenericGuardrailAPIInputs

PROMPT: Final = "Answer in French."
USER_MESSAGE: Final[AllMessageValues] = {"role": "user", "content": "hi"}


@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([USER_MESSAGE], id="no-system-message"),
        pytest.param([{"role": "system", "content": "Be brief."}, USER_MESSAGE], id="text-system-message"),
        pytest.param(
            [{"role": "system", "content": [{"type": "text", "text": "Be brief."}]}, USER_MESSAGE],
            id="content-block-system-message",
        ),
    ],
)
def test_folding_gives_the_messages_completion_would_have_built_from_the_field(
    call_type: CallTypesLiteral, messages: list[AllMessageValues]
) -> None:
    folded: Final = folded_client_system_prompt(
        {"model": "gpt-6.2", "messages": messages, "litellm_system_prompt": PROMPT}, call_type
    )

    assert folded == {
        "messages": add_system_prompt_to_messages(messages, PROMPT, merge_with_first_system=True),
        "litellm_system_prompt": "",
    }


@pytest.mark.parametrize(
    ("call_type", "request_body"),
    [
        pytest.param("aresponses", {"input": "hi"}, id="responses"),
        pytest.param("atext_completion", {"prompt": "hi"}, id="text-completion"),
        pytest.param("anthropic_messages", {"messages": [USER_MESSAGE], "max_tokens": 64}, id="anthropic-messages"),
        pytest.param("acompletion", {}, id="chat-without-messages"),
    ],
)
def test_folding_leaves_requests_without_chat_messages_for_the_field_scan(
    call_type: CallTypesLiteral, request_body: dict[str, object]
) -> None:
    assert folded_client_system_prompt({**request_body, "litellm_system_prompt": PROMPT}, call_type) == {}


def test_a_folded_request_still_replaces_the_deployment_system_prompt() -> None:
    request: Final = {"model": "agent", "messages": [USER_MESSAGE], "litellm_system_prompt": PROMPT}

    call: Final = attempt_kwargs(
        "acompletion",
        {**request, **folded_client_system_prompt(request, "acompletion")},
        {
            "model_name": "agent",
            "litellm_params": {"model": "openai/gpt-6.2", "litellm_system_prompt": "Answer in German."},
        },
        model_group="agent",
        default_litellm_params={},
        timeout=None,
    )

    assert call["litellm_system_prompt"] == ""
    assert call["messages"] == [{"role": "system", "content": PROMPT}, USER_MESSAGE]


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


@pytest.mark.asyncio
async def test_a_guardrail_that_returns_no_texts_field_leaves_the_prompt_as_sent() -> None:
    scanned: Final = await scanned_client_system_prompt(
        _ReturnsNoTextField(guardrail_name="returns-no-text-field"), {"litellm_system_prompt": PROMPT}, None
    )

    assert scanned == {}


@pytest.mark.asyncio
async def test_a_guardrail_that_returns_no_text_for_the_prompt_blocks_the_request() -> None:
    with pytest.raises(HTTPException) as blocked:
        await scanned_client_system_prompt(
            _DropsEveryText(guardrail_name="drops-every-text"), {"litellm_system_prompt": PROMPT}, None
        )

    assert blocked.value.status_code == 400
