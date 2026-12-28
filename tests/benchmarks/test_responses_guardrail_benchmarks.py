import asyncio
from typing import Final, Literal

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.types.utils import GenericGuardrailAPIInputs

MANY_PARTS: Final = 2_000


class _MaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="masking")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(texts=[text.replace("secret", "[MASKED]") for text in inputs.get("texts", [])])


@pytest.mark.benchmark
def test_responses_request_guardrail_over_many_string_content_parts() -> None:
    data: Final = {
        "model": "claude-sonnet-5-5",
        "input": [{"role": "user", "content": [f"secret {index}" for index in range(MANY_PARTS)]}],
    }

    result: Final = asyncio.run(OpenAIResponsesHandler().process_input_messages(data, _MaskingGuardrail()))

    assert result["input"] == [{"role": "user", "content": [f"[MASKED] {index}" for index in range(MANY_PARTS)]}]
