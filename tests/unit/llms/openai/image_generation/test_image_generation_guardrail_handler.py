"""
Unit tests for OpenAI Image Generation Guardrail Translation Handler
"""

import asyncio
import json
from collections import UserString
from enum import Enum, IntEnum
from collections.abc import Mapping, Sequence
from typing import Final, List, Optional, Tuple

import httpx2 as httpx
import pytest
from fastapi import HTTPException


from litellm.exceptions import BadRequestError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.llms import get_guardrail_translation_mapping
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openai.image_generation.guardrail_translation.handler import (
    OpenAIImageGenerationHandler,
)
from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail
from litellm.types.guardrails import Role
from litellm.types.utils import CallTypes, ImageObject, ImageResponse, Message


class MockGuardrail(CustomGuardrail):
    """Mock guardrail for testing"""

    async def apply_guardrail(
        self, inputs: dict, request_data: dict, input_type: str, **kwargs
    ) -> dict:
        texts = inputs.get("texts", [])
        return {"texts": [f"{text} [GUARDRAILED]" for text in texts]}


class TestHandlerDiscovery:
    """Test that the handler is properly discovered"""

    def test_handler_discovered_for_image_generation(self):
        """Test that image_generation CallType is mapped to handler"""
        handler_class = get_guardrail_translation_mapping(CallTypes.image_generation)
        assert handler_class == OpenAIImageGenerationHandler

    def test_handler_discovered_for_aimage_generation(self):
        """Test that aimage_generation CallType is mapped to handler"""
        handler_class = get_guardrail_translation_mapping(CallTypes.aimage_generation)
        assert handler_class == OpenAIImageGenerationHandler


class TestInputProcessing:
    """Test input processing functionality"""

    @pytest.mark.parametrize(
        ("messages", "expected"),
        [
            pytest.param([{"role": "user", "content": "A red kite"}], "A red kite [GUARDRAILED]", id="string_content"),
            pytest.param(
                [{"role": "user", "content": [{"type": "text", "text": "A red kite"}]}],
                "A red kite [GUARDRAILED]",
                id="one_part",
            ),
            pytest.param(
                [{"role": "user", "content": [{"type": "text", "text": "A red "}, {"type": "text", "text": "kite"}]}],
                "A red kite [GUARDRAILED]",
                id="split_parts",
            ),
            pytest.param(
                [
                    {"role": "system", "content": [{"type": "text", "text": "A red "}]},
                    {"role": "user", "content": [{"type": "text", "text": "kite"}]},
                ],
                "A red kite [GUARDRAILED]",
                id="system_parts_then_user_parts",
            ),
            pytest.param(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "A red "},
                            {"text": "kite"},
                            {"type": "image_url", "image_url": {"url": "https://example.com/kite.png"}},
                        ],
                    }
                ],
                "A red kite [GUARDRAILED]",
                id="parts_not_typed_text",
            ),
            pytest.param([Message(role="user", content="A red kite")], "A red kite [GUARDRAILED]", id="message_object"),
            pytest.param(
                [
                    {
                        "role": "user",
                        "content": "A red ",
                        "search_results": [{"content": [{"type": "text", "text": "kite"}]}],
                    }
                ],
                "A red kite [GUARDRAILED]",
                id="search_results_text",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_image_prompt_keeps_text_parts_from_an_earlier_hook(
        self, messages: list[dict[str, object]], expected: str
    ) -> None:
        result: Final = await OpenAIImageGenerationHandler().process_input_messages(
            {"prompt": "A kite", "messages": messages},
            MockGuardrail(guardrail_name="test"),
        )

        assert result["prompt"] == expected
        assert result["messages"] == [{"role": "user", "content": expected}]

    @pytest.mark.asyncio
    async def test_image_prompt_skips_a_single_part_the_endpoint_skips(self) -> None:
        result: Final = await OpenAIImageGenerationHandler().process_input_messages(
            {"prompt": "A kite", "messages": [{"role": "user", "content": {"type": "text", "text": "A red kite"}}]},
            MockGuardrail(guardrail_name="test"),
        )

        assert result["prompt"] == " [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_process_simple_prompt(self):
        """Test processing a simple text prompt"""
        handler = OpenAIImageGenerationHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {
            "model": "dall-e-3",
            "prompt": "A cute baby sea otter",
            "size": "1024x1024",
        }

        result = await handler.process_input_messages(data, guardrail)

        assert result["prompt"] == "A cute baby sea otter [GUARDRAILED]"
        assert result["model"] == "dall-e-3"
        assert result["size"] == "1024x1024"

    @pytest.mark.asyncio
    async def test_process_no_prompt(self):
        """Test processing when no prompt is provided"""
        handler = OpenAIImageGenerationHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {"model": "dall-e-3", "size": "1024x1024"}

        result = await handler.process_input_messages(data, guardrail)

        # Should return data unchanged when no prompt
        assert result == data
        assert "prompt" not in result

    @pytest.mark.asyncio
    async def test_process_empty_prompt(self):
        """Test processing when prompt is None"""
        handler = OpenAIImageGenerationHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {"model": "dall-e-3", "prompt": None}

        result = await handler.process_input_messages(data, guardrail)

        # Should return data unchanged when prompt is None
        assert result["prompt"] is None

    @pytest.mark.asyncio
    async def test_process_complex_prompt(self):
        """Test processing a complex/long prompt"""
        handler = OpenAIImageGenerationHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        long_prompt = (
            "A highly detailed digital painting of a futuristic cityscape at sunset, "
            "with flying cars, neon signs, and towering skyscrapers reflecting in the water, "
            "in the style of Blade Runner, 8k resolution, photorealistic"
        )

        data = {"model": "dall-e-3", "prompt": long_prompt}

        result = await handler.process_input_messages(data, guardrail)

        assert result["prompt"] == f"{long_prompt} [GUARDRAILED]"
        assert long_prompt in result["prompt"]


class TestOutputProcessing:
    """Test output processing functionality"""

    @pytest.mark.asyncio
    async def test_process_output_returns_unchanged(self):
        """Test that output processing returns response unchanged"""
        handler = OpenAIImageGenerationHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        # Create a mock ImageResponse
        image_object = ImageObject(
            url="https://example.com/image.png",
            revised_prompt="A cute baby sea otter",
        )
        response = ImageResponse(created=1589478378, data=[image_object])

        result = await handler.process_output_response(response, guardrail)

        # Should return unchanged
        assert result == response
        assert result.created == 1589478378
        assert len(result.data) == 1


class TestPIIMaskingScenario:
    """Test real-world scenario: PII masking in prompts"""

    @pytest.mark.asyncio
    async def test_pii_masking_in_prompt(self):
        """Test that PII can be masked from image generation prompts"""

        class PIIMaskingGuardrail(CustomGuardrail):
            """Mock PII masking guardrail"""

            async def apply_guardrail(
                self, inputs: dict, request_data: dict, input_type: str, **kwargs
            ) -> dict:
                # Simple mock: replace email-like patterns
                import re

                texts = inputs.get("texts", [])
                masked_texts = []
                for text in texts:
                    masked = re.sub(
                        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
                        "[EMAIL_REDACTED]",
                        text,
                    )
                    # Replace names (simple mock)
                    masked = masked.replace("John Doe", "[NAME_REDACTED]")
                    masked_texts.append(masked)
                return {"texts": masked_texts}

        handler = OpenAIImageGenerationHandler()
        guardrail = PIIMaskingGuardrail(guardrail_name="mask_pii")

        data = {
            "model": "dall-e-3",
            "prompt": "Generate an image of John Doe at john@example.com",
        }

        result = await handler.process_input_messages(data, guardrail)

        # Verify PII was masked
        assert "john@example.com" not in result["prompt"]
        assert "John Doe" not in result["prompt"]
        assert "[EMAIL_REDACTED]" in result["prompt"]
        assert "[NAME_REDACTED]" in result["prompt"]


class _BlockingGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], **_: object
    ) -> dict[str, list[str]]:
        if any("forbidden" in text for text in inputs["texts"]):
            raise ValueError("blocked")
        return {"texts": list(inputs["texts"])}


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", [CallTypes.image_edit, CallTypes.aimage_edit])
async def test_image_edit_prompt_is_scanned_even_when_the_caller_sends_benign_messages(call_type: CallTypes) -> None:
    handler: Final = get_guardrail_translation_mapping(call_type)()

    with pytest.raises(ValueError, match="blocked"):
        await handler.process_input_messages(
            {"prompt": "a forbidden scene", "messages": [{"role": "user", "content": "a harmless scene"}]},
            _BlockingGuardrail(guardrail_name="block-forbidden"),
        )


class _EmailMaskingGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], **_: object
    ) -> dict[str, list[str]]:
        return {"texts": [text.replace("jane@example.com", "[EMAIL]") for text in inputs["texts"]]}


class _RecordingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.seen: list[list[str]] = []  # mutable-ok: the double records each call it receives

    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], **_: object
    ) -> dict[str, list[str]]:
        self.seen.append(list(inputs["texts"]))
        return {"texts": list(inputs["texts"])}


_TEXT_PARTS_PROMPT: Final = [{"type": "text", "text": "card for "}, {"type": "text", "text": "jane@example.com"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "data", "expected"),
    [
        pytest.param(
            CallTypes.aimage_generation,
            {"prompt": _TEXT_PARTS_PROMPT, "messages": [{"role": "user", "content": _TEXT_PARTS_PROMPT}]},
            {"prompt": "card for [EMAIL]", "messages": [{"role": "user", "content": "card for [EMAIL]"}]},
            id="generation_text_parts_prompt",
        ),
        pytest.param(
            CallTypes.aimage_edit,
            {"prompt": _TEXT_PARTS_PROMPT},
            {"prompt": "card for [EMAIL]"},
            id="edit_text_parts_prompt",
        ),
    ],
)
async def test_prompt_text_in_any_shape_is_replaced_by_the_guarded_text(
    call_type: CallTypes, data: dict[str, object], expected: dict[str, object]
) -> None:
    result: Final = await get_guardrail_translation_mapping(call_type)().process_input_messages(
        data, _EmailMaskingGuardrail(guardrail_name="mask-email")
    )

    assert {key: result[key] for key in ("prompt", "messages") if key in result} == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", [CallTypes.aimage_generation, CallTypes.aimage_edit])
@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param([{"type": "text", "text": {"value": "card"}}], id="part_text_is_an_object"),
        pytest.param(["card for ", "jane@example.com"], id="list_of_plain_strings"),
        pytest.param(12345, id="number"),
        pytest.param({"type": "text", "text": "card for jane@example.com"}, id="single_part_object"),
    ],
)
async def test_a_prompt_the_guardrail_cannot_read_is_refused_as_a_bad_request(
    call_type: CallTypes, prompt: object
) -> None:
    with pytest.raises(BadRequestError, match="Invalid prompt"):
        await get_guardrail_translation_mapping(call_type)().process_input_messages(
            {"model": "gpt-image-1", "prompt": prompt, "messages": [{"role": "user", "content": prompt}]},
            _EmailMaskingGuardrail(guardrail_name="mask-email"),
        )


class _PromptReadingGuardrail(CustomGuardrail):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(guardrail_name=guardrail_name)
        self.prompts: list[object] = []  # mutable-ok: the double records the request prompt each call hands it

    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], request_data: Mapping[str, object], **_: object
    ) -> dict[str, list[str]]:
        self.prompts.append(request_data.get("prompt"))
        return {"texts": list(inputs["texts"])}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "data"),
    [
        pytest.param(
            CallTypes.aimage_generation,
            {"prompt": _TEXT_PARTS_PROMPT, "messages": [{"role": "user", "content": _TEXT_PARTS_PROMPT}]},
            id="generation",
        ),
        pytest.param(CallTypes.aimage_edit, {"prompt": _TEXT_PARTS_PROMPT}, id="edit"),
    ],
)
async def test_a_guardrail_reading_the_request_prompt_sees_the_text_it_scans(
    call_type: CallTypes, data: dict[str, object]
) -> None:
    guardrail: Final = _PromptReadingGuardrail(guardrail_name="vendor")

    await get_guardrail_translation_mapping(call_type)().process_input_messages(data, guardrail)

    assert guardrail.prompts == ["card for jane@example.com"]


class _LoggingThenBlockingGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], request_data: dict[str, object], **_: object
    ) -> dict[str, list[str]]:
        request_data["block_log"] = "blocked"  # rebind-ok: a guardrail may write into the request it is given
        raise ValueError("blocked")


@pytest.mark.asyncio
async def test_a_key_a_blocking_guardrail_writes_reaches_the_live_request() -> None:
    data: Final[dict[str, object]] = {
        "prompt": _TEXT_PARTS_PROMPT,
        "messages": [{"role": "user", "content": _TEXT_PARTS_PROMPT}],
    }

    with pytest.raises(ValueError, match="blocked"):
        await OpenAIImageGenerationHandler().process_input_messages(
            data, _LoggingThenBlockingGuardrail(guardrail_name="block-and-log")
        )

    assert data["block_log"] == "blocked"


@pytest.mark.asyncio
async def test_a_logged_image_request_without_a_prompt_is_not_scanned() -> None:
    guardrail: Final = _RecordingGuardrail(guardrail_name="log-scan")
    data: Final = {"messages": [{"role": "user", "content": "card for jane@example.com"}]}

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(data, guardrail)

    assert (result, guardrail.seen) == (data, [])


@pytest.mark.asyncio
async def test_a_blocked_word_a_hook_splits_across_messages_is_still_blocked() -> None:
    with pytest.raises(ValueError, match="blocked"):
        await OpenAIImageGenerationHandler().process_input_messages(
            {
                "prompt": "a scene",
                "messages": [
                    {"role": "system", "content": "a forbid"},
                    {"role": "user", "content": [{"type": "text", "text": "den scene"}]},
                ],
            },
            _BlockingGuardrail(guardrail_name="block-forbidden"),
        )


class _LastTextRedactingGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], **_: object
    ) -> dict[str, list[str]]:
        return {"texts": [inputs["texts"][-1].replace("jane@example.com", "[REDACTED]")]}


@pytest.mark.asyncio
async def test_a_guardrail_returning_only_its_last_text_keeps_every_hook_message_in_the_prompt() -> None:
    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {
            "prompt": "a kite",
            "messages": [
                {"role": "system", "content": "Draw "},
                {"role": "user", "content": [{"type": "text", "text": "a kite for jane@example.com"}]},
            ],
        },
        _LastTextRedactingGuardrail(guardrail_name="redact"),
    )

    assert result["prompt"] == "Draw a kite for [REDACTED]"


class _RequestTaggingGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], request_data: dict[str, object], **_: object
    ) -> dict[str, list[str]]:
        request_data["guardrail_note"] = "checked"  # rebind-ok: a guardrail may write into the request it is given
        return {"texts": list(inputs["texts"])}


@pytest.mark.asyncio
async def test_a_key_the_guardrail_writes_into_the_request_is_kept() -> None:
    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "a kite", "messages": [{"role": "user", "content": [{"type": "input_text", "text": "a red kite"}]}]},
        _RequestTaggingGuardrail(guardrail_name="tag"),
    )

    assert result["guardrail_note"] == "checked"
    assert result["prompt"] == "a red kite"


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([{"role": "user", "content": "a kite"}], id="prompt_mirrored_by_the_endpoint"),
        pytest.param(
            [{"role": "system", "content": "Flat style. "}, {"role": "user", "content": "a kite"}],
            id="plain_text_messages_from_a_hook",
        ),
        pytest.param(
            [{"role": "user", "content": [{"type": "input_text", "text": "a kite"}]}],
            id="content_parts_from_a_hook",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_key_a_guardrail_writes_reaches_the_live_request_when_its_return_value_is_dropped(
    messages: list[dict[str, str | list[dict[str, str]]]],
) -> None:
    live_request: Final[dict[str, object]] = {"prompt": "a kite", "messages": messages}

    await OpenAIImageGenerationHandler().process_input_messages(
        live_request, _RequestTaggingGuardrail(guardrail_name="tag", run_in_parallel=True)
    )

    written: Final = {key: live_request.get(key) for key in ("prompt", "messages", "guardrail_note")}
    assert written == {"prompt": "a kite", "messages": messages, "guardrail_note": "checked"}


class _StampsUserAfterOthersFinish(CustomGuardrail):
    def __init__(self, stamp: str | None, others_finished: asyncio.Event, **kwargs: object) -> None:
        super().__init__(**kwargs)  # pyright: ignore[reportArgumentType]  # forwards the guardrail's own keyword arguments
        self.stamp: Final = stamp
        self.others_finished: Final = others_finished

    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], request_data: dict[str, object], **_: object
    ) -> dict[str, list[str]]:
        if self.stamp is None:
            await self.others_finished.wait()
        else:
            request_data["user"] = self.stamp  # rebind-ok: a guardrail may write into the request it is given
            self.others_finished.set()
        return {"texts": list(inputs["texts"])}


@pytest.mark.asyncio
async def test_a_slow_guardrail_that_writes_nothing_keeps_what_a_faster_parallel_guardrail_wrote() -> None:
    live_request: Final[dict[str, object]] = {
        "prompt": "a kite",
        "user": "from-the-client",
        "messages": [{"role": "user", "content": [{"type": "input_text", "text": "a kite"}]}],
    }
    stamped: Final = asyncio.Event()
    handler: Final = OpenAIImageGenerationHandler()

    await asyncio.gather(
        handler.process_input_messages(
            live_request, _StampsUserAfterOthersFinish(None, stamped, guardrail_name="slow", run_in_parallel=True)
        ),
        handler.process_input_messages(
            live_request, _StampsUserAfterOthersFinish("stamped", stamped, guardrail_name="fast", run_in_parallel=True)
        ),
    )

    assert live_request["user"] == "stamped"


def _bedrock_masking_emails(request: httpx.Request) -> httpx.Response:
    texts: Final = [block["text"]["text"] for block in json.loads(request.content)["content"]]
    outputs: Final = [{"text": text.replace("jane@example.com", "{EMAIL}")} for text in texts]
    return httpx.Response(200, json={"action": "GUARDRAIL_INTERVENED", "outputs": outputs})


@pytest.mark.asyncio
async def test_image_prompt_from_hook_parts_is_masked_by_a_latest_user_message_bedrock_guardrail() -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_masking_emails)),
        experimental_use_latest_role_message_only=True,
    )
    messages: Final = [
        {"role": "user", "content": [{"type": "input_text", "text": "a kite for "}, {"text": "jane@example.com"}]},
    ]

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": messages}, guardrail
    )

    assert result["prompt"] == "a kite for {EMAIL}"
    assert result["messages"] == [{"role": "user", "content": "a kite for {EMAIL}"}]


class _HookRole(str, Enum):
    SYSTEM = "system"
    USER = "user"


@pytest.mark.parametrize(
    "message",
    [
        {"content": "a kite for jane@example.com"},
        {"role": None, "content": "a kite for jane@example.com"},
        {"role": _HookRole.USER, "content": "a kite for jane@example.com"},
        {"role": Role.USER, "content": "a kite for jane@example.com"},
        {"role": "User", "content": "a kite for jane@example.com"},
        {"role": "System", "content": "a kite for jane@example.com"},
        {"role": "model", "content": "a kite for jane@example.com"},
    ],
    ids=["no role", "None role", "str enum role", "enum role", "capitalized role", "capitalized system role", "unknown role"],
)
@pytest.mark.asyncio
async def test_a_hook_user_message_is_masked_whatever_shape_its_role_takes(message: dict[str, object]) -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_masking_emails)),
        experimental_use_latest_role_message_only=True,
    )

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": [message]}, guardrail
    )

    assert result["prompt"] == "a kite for {EMAIL}"


class _TranscriptGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], request_data: Mapping[str, Sequence[Mapping[str, str]]], **_: object
    ) -> dict[str, list[str]]:
        return {"texts": [" ".join(f"{message['role']}: {message['content']}" for message in request_data["messages"])]}


@pytest.mark.asyncio
async def test_a_guardrail_reads_each_hook_message_role_by_its_plain_name() -> None:
    messages: Final = [
        {"role": _HookRole.SYSTEM, "content": "a"},
        {"role": Role.SYSTEM, "content": "b"},
        {"role": "user", "content": "c"},
        {"role": UserString("assistant"), "content": "d"},
    ]

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": messages}, _TranscriptGuardrail(guardrail_name="transcript")
    )

    assert result["prompt"] == "system: a system: b user: c assistant: d"


class _IntRole(IntEnum):
    USER = 1


@pytest.mark.parametrize("role", [None, "System", "User", " user", "model", 7, _IntRole.USER, UserString("System")])
@pytest.mark.asyncio
async def test_a_role_the_handler_cannot_place_sends_the_guardrail_the_whole_prompt_as_one_user_message(
    role: object,
) -> None:
    messages: Final = [{"role": "system", "content": "a "}, {"role": role, "content": "b"}]

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": messages}, _TranscriptGuardrail(guardrail_name="transcript")
    )

    assert result["prompt"] == "user: a b"


def _bedrock_blocking_skulls(request: httpx.Request) -> httpx.Response:
    texts: Final = [block["text"]["text"] for block in json.loads(request.content)["content"]]
    if any("skull" in text for text in texts):
        return httpx.Response(
            200,
            json={
                "action": "GUARDRAIL_INTERVENED",
                "outputs": [{"text": "blocked"}],
                "assessments": [{"topicPolicy": {"topics": [{"name": "skulls", "type": "DENY", "action": "BLOCKED"}]}}],
            },
        )
    return httpx.Response(200, json={"action": "NONE", "outputs": []})


@pytest.mark.asyncio
async def test_hook_system_text_stays_out_of_a_latest_user_message_bedrock_scan() -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_blocking_skulls)),
        experimental_use_latest_role_message_only=True,
    )
    messages: Final = [
        {"role": "system", "content": "Draw it with a skull motif. "},
        {"role": "user", "content": [{"type": "text", "text": "A birthday card"}]},
    ]

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A card", "messages": messages}, guardrail
    )

    expected: Final = "Draw it with a skull motif. A birthday card"
    assert result["prompt"] == expected
    assert result["messages"] == [{"role": "user", "content": expected}]


@pytest.mark.asyncio
async def test_a_system_message_object_a_hook_appends_stays_out_of_a_latest_user_message_bedrock_scan() -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_blocking_skulls)),
        experimental_use_latest_role_message_only=True,
    )
    messages: Final = [
        {"role": "user", "content": "A birthday card."},
        Message(role="system", content=" Draw it with a skull motif."),
    ]

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A card", "messages": messages}, guardrail
    )

    assert result["prompt"] == "A birthday card. Draw it with a skull motif."



@pytest.mark.parametrize("note", [{"role": "System"}, {"role": "Assistant"}, {"role": "model"}, {}])
@pytest.mark.asyncio
async def test_a_note_with_an_odd_role_after_the_user_text_does_not_hide_it_from_a_latest_user_message_bedrock_scan(
    note: dict[str, str],
) -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_blocking_skulls)),
        experimental_use_latest_role_message_only=True,
    )
    messages: Final = [
        {"role": "user", "content": [{"type": "text", "text": "A skull on a card."}]},
        {**note, "content": " Keep it bright."},
    ]

    with pytest.raises(HTTPException) as blocked:
        await OpenAIImageGenerationHandler().process_input_messages(
            {"prompt": "A card", "messages": messages}, guardrail
        )

    assert blocked.value.status_code == 400


@pytest.mark.parametrize("role", ["System", "Assistant"])
@pytest.mark.asyncio
async def test_an_email_in_a_note_with_an_odd_role_is_masked_by_a_latest_user_message_bedrock_guardrail(
    role: str,
) -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_masking_emails)),
        experimental_use_latest_role_message_only=True,
    )
    messages: Final = [
        {"role": "user", "content": "a kite for jane@example.com"},
        {"role": role, "content": " drawn by jane@example.com"},
    ]

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": messages}, guardrail
    )

    assert result["prompt"] == "a kite for {EMAIL} drawn by {EMAIL}"


@pytest.mark.parametrize(
    ("messages", "expected_prompt"),
    [
        (
            [{"role": "system", "content": "Flat style. "}, {"role": "user", "content": "a kite for jane@example.com"}],
            "Flat style. a kite for {EMAIL}",
        ),
        (
            [
                {"role": UserString("system"), "content": "Flat style. "},
                {"role": "user", "content": "a kite for jane@example.com"},
            ],
            "Flat style. a kite for {EMAIL}",
        ),
        (
            [
                {"role": "system", "content": "Flat style. "},
                {"role": "user", "content": [{"type": "input_text", "text": "a kite for jane@example.com"}]},
            ],
            "Flat style. a kite for {EMAIL}",
        ),
        (
            [{"role": "user", "content": "a kite for jane@example.com"}, {"role": "system", "content": " Flat style."}],
            "a kite for {EMAIL} Flat style.",
        ),
        (
            [
                {"role": "user", "content": "drawn for jane@example.com, "},
                {"role": "assistant", "content": "noted, "},
                {"role": "user", "content": "a kite for jane@example.com"},
            ],
            "drawn for jane@example.com, noted, a kite for {EMAIL}",
        ),
    ],
    ids=["system then user", "str-like system role", "system then input_text user", "user then system", "two users"],
)
@pytest.mark.asyncio
async def test_a_latest_user_message_bedrock_guardrail_masks_its_part_of_a_prompt_a_hook_joins_from_several_messages(
    messages: list[dict[str, object]], expected_prompt: str
) -> None:
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_masking_emails)),
        experimental_use_latest_role_message_only=True,
    )

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": messages}, guardrail
    )

    assert result["prompt"] == expected_prompt
    assert result["messages"] == [{"role": "user", "content": expected_prompt}]


@pytest.mark.asyncio
async def test_a_latest_user_message_bedrock_guardrail_masks_the_prompt_when_a_hook_sets_messages_the_endpoint_ignores() -> (
    None
):
    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-pre",
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(_bedrock_masking_emails)),
        experimental_use_latest_role_message_only=True,
    )
    hook_messages: Final = (
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "A kite for jane@example.com"},
                {"type": "text", "text": " Flat style."},
            ],
        },
    )

    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite for jane@example.com", "messages": hook_messages}, guardrail
    )

    assert result["prompt"] == "A kite for {EMAIL}"


class _MessagesRecordingGuardrail(CustomGuardrail):
    async def apply_guardrail(  # pyright: ignore[reportIncompatibleMethodOverride]  # test double takes only what it reads
        self, inputs: Mapping[str, list[str]], request_data: Mapping[str, object], **_: object
    ) -> dict[str, list[str]]:
        return {"texts": [json.dumps(request_data["messages"])]}


@pytest.mark.parametrize("hook_messages", [[], (), "a hook note", {"note": "a hook note"}], ids=["empty list", "tuple", "string", "dict"])
@pytest.mark.asyncio
async def test_a_guardrail_reading_messages_sees_the_prompt_when_a_hook_sets_messages_the_endpoint_ignores(
    hook_messages: object,
) -> None:
    result: Final = await OpenAIImageGenerationHandler().process_input_messages(
        {"prompt": "A kite", "messages": hook_messages}, _MessagesRecordingGuardrail(guardrail_name="messages-reader")
    )

    assert json.loads(result["prompt"]) == [{"role": "user", "content": "A kite"}]
    assert result["messages"] == hook_messages

