"""Tests for sanitizing Gemini thought-signed and foreign tool call IDs on Responses API."""

from typing import Final, cast

from pydantic import JsonValue, TypeAdapter

from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.llms.azure.responses.transformation import AzureOpenAIResponsesAPIConfig
from litellm.llms.bedrock.responses.transformation import BedrockOpenAIResponsesConfig
from litellm.llms.bedrock_mantle.responses.transformation import BedrockMantleResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.llms.openrouter.responses.transformation import OpenRouterResponsesAPIConfig
from litellm.types.llms.openai import ResponseInputParam
from litellm.types.router import GenericLiteLLMParams


def _transformed_input_items(
    cfg: OpenAIResponsesAPIConfig,
    model: str,
    replayed_input: list[dict[str, JsonValue]],
    litellm_params: GenericLiteLLMParams | None = None,
) -> list[dict[str, JsonValue]]:
    typed_input: Final = cast(  # cast-ok: test payloads represent JSON Responses input dicts
        ResponseInputParam, replayed_input
    )
    raw_result: Final = cast(  # cast-ok: OpenAIResponsesAPIConfig returns bare dict
        dict[str, object],
        cfg.transform_responses_api_request(  # pyright: ignore[reportUnknownMemberType]  # BaseResponsesAPIConfig returns bare dict
            model=model,
            input=typed_input,
            response_api_optional_request_params={},
            litellm_params=litellm_params or GenericLiteLLMParams(),
            headers={},
        ),
    )
    return TypeAdapter(list[dict[str, JsonValue]]).validate_python(raw_result["input"])


def test_transform_strips_thought_signature_from_item_ids_and_call_ids() -> None:
    """Replayed Gemini tool call and tool output items carrying __thought__
    signatures must have both id and call_id sanitized identically on the
    outbound request across OpenAI, Azure, Bedrock, and Bedrock Mantle, while
    leaving the caller's original history untouched."""
    long_sig: Final = "A" * 1650
    raw_call_id: Final = f"call_gemini_123{THOUGHT_SIGNATURE_SEPARATOR}{long_sig}"
    raw_shell_id: Final = f"call_shell_456{THOUGHT_SIGNATURE_SEPARATOR}{long_sig}"
    replayed_input: Final[list[dict[str, JsonValue]]] = [
        {
            "type": "function_call",
            "id": f"fc_{raw_call_id}",
            "call_id": raw_call_id,
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
        },
        {
            "type": "function_call_output",
            "id": f"fco_{raw_call_id}",
            "call_id": raw_call_id,
            "output": "sunny",
        },
        {
            "type": "custom_tool_call",
            "id": f"ctc_{raw_call_id}",
            "call_id": raw_call_id,
            "name": "run_terminal",
            "input": "ls",
        },
        {
            "type": "custom_tool_call_output",
            "call_id": raw_call_id,
            "output": "ok",
        },
        {
            "type": "local_shell_call",
            "id": "lsc_1",
            "call_id": raw_shell_id,
            "action": {"type": "exec", "command": ["pwd"]},
        },
        {
            "type": "local_shell_call_output",
            "call_id": raw_shell_id,
            "output": "/tmp",
        },
    ]

    configs: Final[tuple[tuple[OpenAIResponsesAPIConfig, str], ...]] = (
        (OpenAIResponsesAPIConfig(), "gpt-5"),
        (AzureOpenAIResponsesAPIConfig(), "azure/gpt-5"),
        (BedrockOpenAIResponsesConfig(), "global.openai.gpt-5.6-sol"),
        (BedrockMantleResponsesAPIConfig(), "bedrock_mantle/openai.gpt-6.2-sol"),
    )
    for cfg, target_model in configs:
        items = _transformed_input_items(cfg, target_model, replayed_input)

        assert items[0]["id"] == "fc_call_gemini_123"
        assert items[0]["call_id"] == "call_gemini_123"
        assert items[1]["id"] == "fco_call_gemini_123"
        assert items[1]["call_id"] == "call_gemini_123"
        assert items[2]["id"] == "ctc_call_gemini_123"
        assert items[2]["call_id"] == "call_gemini_123"
        assert items[3]["call_id"] == "call_gemini_123"
        assert items[4]["call_id"] == "call_shell_456"
        assert items[5]["call_id"] == "call_shell_456"
        for item in items:
            item_id = item.get("id")
            if isinstance(item_id, str):
                assert len(item_id) <= 64
            item_call_id = item.get("call_id")
            if isinstance(item_call_id, str):
                assert len(item_call_id) <= 64

    # Caller's history retains the full signed call_id for switching back to Gemini
    assert replayed_input[0]["call_id"] == raw_call_id
    assert replayed_input[1]["call_id"] == raw_call_id
    assert replayed_input[4]["call_id"] == raw_shell_id


def test_transform_hashes_non_portable_or_oversized_call_ids_deterministically() -> None:
    """call_ids that remain outside [A-Za-z0-9_-]{1,64} after stripping
    __thought__ must hash deterministically so call and output still match,
    while oversized or invalid item ids are dropped."""
    dotted_call_id: Final = f"functions.Bash:0{THOUGHT_SIGNATURE_SEPARATOR}{'C' * 900}"
    oversized_call_id: Final = f"{'call_' + 'x' * 70}{THOUGHT_SIGNATURE_SEPARATOR}{'D' * 900}"
    replayed_input: Final[list[dict[str, JsonValue]]] = [
        {
            "type": "function_call",
            "id": "fc_" + ("x" * 70),
            "call_id": dotted_call_id,
            "name": "bash",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "id": f"fco_functions.Bash:0{THOUGHT_SIGNATURE_SEPARATOR}{'C' * 900}",
            "call_id": dotted_call_id,
            "output": "ok",
        },
        {
            "type": "function_call",
            "call_id": oversized_call_id,
            "name": "bash",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": oversized_call_id,
            "output": "ok2",
        },
    ]

    items: Final = _transformed_input_items(
        BedrockMantleResponsesAPIConfig(),
        "bedrock_mantle/openai.gpt-6.2-sol",
        replayed_input,
    )

    assert "id" not in items[0]
    assert "id" not in items[1]
    call_id_0: Final = items[0]["call_id"]
    call_id_2: Final = items[2]["call_id"]
    assert isinstance(call_id_0, str)
    assert isinstance(call_id_2, str)
    assert call_id_0 == items[1]["call_id"]
    assert call_id_0.startswith("call_")
    assert len(call_id_0) <= 64
    assert call_id_2 == items[3]["call_id"]
    assert call_id_2.startswith("call_")
    assert len(call_id_2) <= 64
    assert call_id_0 != call_id_2


def test_transform_preserves_signed_call_ids_only_when_target_is_gemini() -> None:
    """OpenAI-compatible providers keep signed call_ids when the resolved
    deployment targets Gemini (directly or via model_info.base_model alias),
    and sanitize when the resolved deployment targets a non-Gemini model."""
    raw_call_id: Final = f"call_gemini_1{THOUGHT_SIGNATURE_SEPARATOR}{'E' * 900}"
    replayed_input: Final[list[dict[str, JsonValue]]] = [
        {
            "type": "function_call",
            "id": "fc_call_gemini_1",
            "call_id": raw_call_id,
            "name": "get_weather",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": raw_call_id,
            "output": "sunny",
        },
    ]

    cfg: Final = OpenRouterResponsesAPIConfig()

    direct_gemini: Final = _transformed_input_items(cfg, "openrouter/google/gemini-3-pro", replayed_input)
    assert direct_gemini[0]["call_id"] == raw_call_id
    assert direct_gemini[1]["call_id"] == raw_call_id

    aliased_gemini: Final = _transformed_input_items(
        cfg,
        "coding-primary",
        replayed_input,
        litellm_params=GenericLiteLLMParams(model_info={"base_model": "gemini-3-flash"}),
    )
    assert aliased_gemini[0]["call_id"] == raw_call_id
    assert aliased_gemini[1]["call_id"] == raw_call_id

    non_gemini: Final = _transformed_input_items(cfg, "openrouter/openai/gpt-5", replayed_input)
    assert non_gemini[0]["call_id"] == "call_gemini_1"
    assert non_gemini[1]["call_id"] == "call_gemini_1"


def test_transform_foreign_tool_call_item_id_behavior_preserved() -> None:
    """OpenAI/Azure still drop non-fc_/ctc_ item ids while other non-Gemini
    providers keep portable foreign item ids untouched."""
    replayed_input: Final[list[dict[str, JsonValue]]] = [
        {
            "type": "function_call",
            "id": "toolu_01Foreign",
            "call_id": "toolu_01Foreign",
            "name": "get_weather",
            "arguments": "{}",
        },
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "content": [],
        },
    ]

    openai_items: Final = _transformed_input_items(OpenAIResponsesAPIConfig(), "gpt-5", replayed_input)
    assert "id" not in openai_items[0]
    assert openai_items[0]["call_id"] == "toolu_01Foreign"
    assert openai_items[1]["id"] == "msg_1"

    openrouter_items: Final = _transformed_input_items(
        OpenRouterResponsesAPIConfig(), "openrouter/some-model", replayed_input
    )
    assert openrouter_items[0]["id"] == "toolu_01Foreign"
    assert openrouter_items[0]["call_id"] == "toolu_01Foreign"
