import asyncio
from typing import Final, Literal

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.openai.transcriptions.guardrail_translation.handler import OpenAIAudioTranscriptionHandler
from litellm.types.utils import GenericGuardrailAPIInputs
from litellm.utils import TranscriptionResponse


class _OneTextReply(CustomGuardrail):
    def __init__(self, reply: str) -> None:
        super().__init__(guardrail_name="one_text_reply")
        self.reply: Final = reply

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return GenericGuardrailAPIInputs(texts=[self.reply])


@pytest.mark.benchmark
@pytest.mark.parametrize(
    "text, spoken, reply, symbol",
    [
        ("I read xyz today.", ("I", "read", "xyz", "today."), f"I read {'*' * 24}x today.", "*"),
        (
            "We met Dana Whitfield today.",
            ("We", "met", "Dana", "Whitfield", "today."),
            f"We met {'#' * 4000}x today.",
            "#",
        ),
        (
            f"王小明说{'！' * 240}好。他们都同意。",
            tuple(f"王小明说{'！' * 240}好。他们都同意。"),
            f"[PERSON]说{'！' * 240}好。他们都同意。",
            "！",
        ),
        (
            f"Dana said {'um ' * 2000}ok.",
            ("Dana", "said", *("um" for _ in range(2000)), "ok."),
            "[PERSON] said ok.",
            "[PERSON]",
        ),
    ],
    ids=("star run", "mark run", "symbol run", "dropped stretch"),
)
def test_one_text_reply_with_a_long_run_spreads_over_the_words(
    text: str, spoken: tuple[str, ...], reply: str, symbol: str
) -> None:
    response: Final = TranscriptionResponse(
        text=text,
        segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": text}],
        words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
    )

    result: Final = asyncio.run(OpenAIAudioTranscriptionHandler().process_output_response(response, _OneTextReply(reply)))

    assert "".join(word["word"] for word in result.words).count(symbol) == reply.count(symbol)
