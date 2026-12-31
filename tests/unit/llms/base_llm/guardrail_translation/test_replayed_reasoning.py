import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from itertools import chain
from typing import TYPE_CHECKING, Final, Literal

import httpx
import openai
import pytest
import respx
from fakeredis import TcpFakeServer

import litellm
from litellm.caching import DualCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail, guardrail_log_entries, guardrail_scope
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.base_llm.guardrail_translation.replayed_reasoning import REPLAYED_REASONING_SCOPE
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from litellm.proxy._types import UserAPIKeyAuth

CANARY: Final = "CANARY-7"
MASKED: Final = "[MASKED]"
SIGNATURE: Final = "c2lnbmF0dXJl"

DEPLOYMENTS: Final = {
    "deepseek": {"model": "deepseek/deepseek-v4-pro"},
    "moonshot": {"model": "moonshot/kimi-k3"},
    "vllm": {"model": "hosted_vllm/qwen3", "api_base": "http://vllm.internal:8000/v1"},
    "kimi-anthropic": {"model": "anthropic/kimi-k2.5", "api_base": "https://api.moonshot.ai/anthropic"},
    "magistral": {"model": "mistral/magistral-medium-latest"},
    "openai": {"model": "openai/gpt-5.5"},
    "azure": {
        "model": "azure/gpt-5",
        "api_base": "https://example-resource.openai.azure.com",
        "api_version": "2025-04-01",
    },
    "azure-ai-on-azure-openai": {
        "model": "azure_ai/gpt-5",
        "api_base": "https://example-resource.openai.azure.com",
        "api_version": "2025-04-01",
    },
    "vertex-jamba": {
        "model": "vertex_ai/jamba-1.5-large@001",
        "vertex_project": "project-1",
        "vertex_location": "us-central1",
    },
    "vertex-model-garden": {
        "model": "vertex_ai/openai/1234567890",
        "vertex_project": "project-1",
        "vertex_location": "us-central1",
    },
    "maritalk": {"model": "maritalk/sabia-3"},
    "amazon-nova": {"model": "amazon_nova/nova-pro-v1"},
    "openrouter": {"model": "openrouter/deepseek/deepseek-r1"},
    "xai": {"model": "xai/grok-4"},
    "together": {"model": "together_ai/deepseek-ai/DeepSeek-R1"},
    "fireworks": {"model": "fireworks_ai/accounts/fireworks/models/deepseek-r1"},
    "litellm-proxy": {"model": "litellm_proxy/upstream-model", "api_base": "http://upstream.internal:4000"},
    "openai-compatible": {"model": "openai/qwen3", "api_base": "http://vllm.internal:8000/v1"},
    "gemini": {"model": "gemini/gemini-2.5-pro"},
    "bedrock-converse-deepseek": {"model": "bedrock/us.deepseek.r1-v1:0", "aws_region_name": "us-east-1"},
    "bedrock-invoke-kimi": {"model": "bedrock/invoke/moonshot.kimi-k2-thinking", "aws_region_name": "us-east-1"},
    "bedrock-invoke-gpt-oss": {"model": "bedrock/invoke/openai.gpt-oss-120b-1:0", "aws_region_name": "us-east-1"},
    "bedrock-invoke-claude": {
        "model": "bedrock/invoke/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        "aws_region_name": "us-east-1",
    },
    "bedrock-deepseek-r1": {"model": "bedrock/deepseek_r1/us.deepseek.r1-v1:0", "aws_region_name": "us-east-1"},
    "minimax": {"model": "minimax/MiniMax-M3"},
    "tencent": {"model": "tencent/hunyuan-turbos-latest"},
    "bigmodel": {"model": "bigmodel/glm-4.6"},
    "groq": {"model": "groq/llama-3.3-70b-versatile"},
    "claude": {"model": "anthropic/claude-sonnet-4-5"},
    "mistral-7b": {"model": "mistral/open-mistral-7b"},
    "voyage-embeddings": {"model": "voyage/voyage-3.5"},
    "lemonade": {"model": "lemonade/qwen3", "api_base": "http://lemonade.internal:8000/api/v1"},
    "github-copilot": {"model": "github_copilot/gpt-5.5"},
    "claude-unprefixed": {"model": "claude-haiku-5-5"},
    "openai-unprefixed": {"model": "gpt-5.5"},
    "gpt-on-groq-base": {"model": "gpt-5.5", "api_base": "https://api.groq.com/openai/v1"},
    "claude-through-litellm-proxy": {"model": "anthropic/claude-sonnet-4-5", "use_litellm_proxy": True},
}


class CanaryMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="canary-mask")
        self.seen_texts: list[str] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts", [])
        self.seen_texts.extend(texts)
        return {**inputs, "texts": [text.replace(CANARY, MASKED) for text in texts]}

    def saw_canary(self) -> bool:
        return any(CANARY in text for text in self.seen_texts)


class CanaryBlockingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="canary-block")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any(CANARY in text for text in inputs.get("texts", [])):
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="canary found")
        return inputs


APPLICATION_PROFILE: Final = "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
MORE_DEPLOYMENTS: Final = (
    {
        "model_name": "bedrock-claude-profile",
        "litellm_params": {"model": APPLICATION_PROFILE, "aws_region_name": "us-east-1"},
        "model_info": {"base_model": "bedrock/anthropic.claude-haiku-5-5"},
    },
    {"model_name": "claude-or-kimi", "litellm_params": dict(DEPLOYMENTS["claude"])},
    {"model_name": "claude-or-kimi", "litellm_params": dict(DEPLOYMENTS["kimi-anthropic"])},
    {
        "model_name": "deepseek-thinking",
        "litellm_params": {"model": "deepseek/deepseek-v4-pro", "thinking": {"type": "enabled"}},
    },
    {
        "model_name": "deepseek-high-effort",
        "litellm_params": {"model": "deepseek/deepseek-v4-pro", "reasoning_effort": "high"},
    },
    {"model_name": "claude-then-kimi", "litellm_params": {**DEPLOYMENTS["claude"], "order": 1}},
    {"model_name": "claude-then-kimi", "litellm_params": {**DEPLOYMENTS["kimi-anthropic"], "order": 2}},
)


def _router(**fallback_settings: object) -> litellm.Router:
    return litellm.Router(
        model_list=[
            *({"model_name": name, "litellm_params": dict(params)} for name, params in DEPLOYMENTS.items()),
            *deepcopy(MORE_DEPLOYMENTS),
        ],
        **fallback_settings,
    )


@pytest.fixture(scope="module")
def targets() -> litellm.Router:
    return _router()


def _chat_handler(router: litellm.Router) -> OpenAIChatCompletionsHandler:
    return OpenAIChatCompletionsHandler(
        deployment_lookup=router.registry,
        router_settings=router.settings,
    )


def _messages_handler(router: litellm.Router) -> AnthropicMessagesHandler:
    return AnthropicMessagesHandler(
        deployment_lookup=router.registry,
        router_settings=router.settings,
    )


def _responses_handler(router: litellm.Router) -> OpenAIResponsesHandler:
    return OpenAIResponsesHandler(
        deployment_lookup=router.registry,
        router_settings=router.settings,
    )


def _with_canary_masked(value: dict[str, object]) -> dict[str, object]:
    return json.loads(json.dumps(value).replace(CANARY, MASKED))


def _chat_request(model_group: str, assistant_turn: dict[str, object], **params: object) -> dict[str, object]:
    return {
        "model": model_group,
        "messages": [
            {"role": "user", "content": "What did you plan?"},
            assistant_turn,
            {"role": "user", "content": "Go on."},
        ],
        **params,
    }


def _turn(**fields: object) -> dict[str, object]:
    return {"role": "assistant", "content": "Done.", **fields}


REASONING_CONTENT: Final = _turn(reasoning_content=f"Plan {CANARY}")
UNSIGNED_BLOCK: Final = _turn(thinking_blocks=[{"type": "thinking", "thinking": f"Plan {CANARY}"}])
STORED_REASONING: Final = _turn(provider_specific_fields={"reasoning_content": f"Plan {CANARY}"})
THINKING_PART: Final = {
    "role": "assistant",
    "content": [{"type": "thinking", "thinking": f"Plan {CANARY}"}, {"type": "text", "text": "Done."}],
}
THINK_CHUNK: Final = {
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": [{"type": "text", "text": f"Plan {CANARY}"}, {"type": "reference", "id": 3}]},
        {"type": "text", "text": "Done."},
    ],
}
EVERY_SHAPE: Final = {
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": f"Part {CANARY}"},
        {"type": "thinking", "thinking": f"Signed part {CANARY}", "signature": SIGNATURE},
        {"type": "thinking", "thinking": [{"type": "text", "text": f"Chunk {CANARY}"}]},
        {"type": "text", "text": "Done."},
    ],
    "reasoning_content": f"Plan {CANARY}",
    "provider_specific_fields": {"reasoning_content": f"Stored {CANARY}"},
    "thinking_blocks": [
        {"type": "thinking", "thinking": f"Block {CANARY}"},
        {"type": "thinking", "thinking": f"Signed block {CANARY}", "signature": SIGNATURE},
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_group", "assistant_turn"),
    [
        ("deepseek", REASONING_CONTENT),
        ("moonshot", REASONING_CONTENT),
        ("moonshot", THINKING_PART),
        ("vllm", REASONING_CONTENT),
        ("vllm", THINKING_PART),
        ("kimi-anthropic", REASONING_CONTENT),
        ("kimi-anthropic", UNSIGNED_BLOCK),
        ("kimi-anthropic", THINKING_PART),
        ("magistral", REASONING_CONTENT),
        ("magistral", UNSIGNED_BLOCK),
        ("magistral", THINK_CHUNK),
        ("openai", REASONING_CONTENT),
        ("openai", THINKING_PART),
        ("openai", THINK_CHUNK),
        ("openai-unprefixed", REASONING_CONTENT),
        ("openai-unprefixed", THINKING_PART),
        ("openai-unprefixed", THINK_CHUNK),
        ("gpt-on-groq-base", THINKING_PART),
        ("claude-through-litellm-proxy", UNSIGNED_BLOCK),
        ("azure", REASONING_CONTENT),
        ("azure", UNSIGNED_BLOCK),
        ("azure", STORED_REASONING),
        ("azure-ai-on-azure-openai", REASONING_CONTENT),
        ("azure-ai-on-azure-openai", UNSIGNED_BLOCK),
        ("azure-ai-on-azure-openai", STORED_REASONING),
        ("vertex-jamba", UNSIGNED_BLOCK),
        ("vertex-jamba", STORED_REASONING),
        ("vertex-model-garden", UNSIGNED_BLOCK),
        ("vertex-model-garden", STORED_REASONING),
        ("maritalk", UNSIGNED_BLOCK),
        ("maritalk", STORED_REASONING),
        ("amazon-nova", UNSIGNED_BLOCK),
        ("amazon-nova", STORED_REASONING),
        ("openrouter", REASONING_CONTENT),
        ("xai", REASONING_CONTENT),
        ("together", REASONING_CONTENT),
        ("fireworks", REASONING_CONTENT),
        ("litellm-proxy", REASONING_CONTENT),
        ("litellm-proxy", UNSIGNED_BLOCK),
        ("openai-compatible", UNSIGNED_BLOCK),
        ("gemini", REASONING_CONTENT),
        ("bedrock-converse-deepseek", UNSIGNED_BLOCK),
        ("bedrock-converse-deepseek", THINKING_PART),
        ("bedrock-invoke-kimi", REASONING_CONTENT),
        ("bedrock-invoke-gpt-oss", REASONING_CONTENT),
        ("bedrock-deepseek-r1", THINKING_PART),
        ("groq", THINKING_PART),
    ],
)
async def test_chat_masks_replayed_reasoning_in_the_field_the_target_sends(
    model_group: str, assistant_turn: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = _chat_request(model_group, deepcopy(assistant_turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(assistant_turn)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_group", "assistant_turn"),
    [
        ("claude", EVERY_SHAPE),
        ("claude-unprefixed", EVERY_SHAPE),
        ("mistral-7b", EVERY_SHAPE),
        ("", EVERY_SHAPE),
        ("openai", UNSIGNED_BLOCK),
        ("openai", STORED_REASONING),
        ("openai-unprefixed", UNSIGNED_BLOCK),
        ("openai-unprefixed", STORED_REASONING),
        ("gpt-on-groq-base", REASONING_CONTENT),
        ("deepseek", THINKING_PART),
        ("deepseek", STORED_REASONING),
        ("gemini", UNSIGNED_BLOCK),
        ("gemini", THINKING_PART),
        ("groq", REASONING_CONTENT),
        ("bedrock-converse-deepseek", REASONING_CONTENT),
        ("kimi-anthropic", THINK_CHUNK),
        ("bedrock-invoke-claude", UNSIGNED_BLOCK),
        ("bedrock-deepseek-r1", REASONING_CONTENT),
    ],
)
async def test_chat_leaves_reasoning_the_target_drops_unscanned(
    model_group: str, assistant_turn: dict[str, object], targets: litellm.Router
) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request(model_group, deepcopy(assistant_turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1] == assistant_turn
    assert not guardrail.saw_canary()


OPENAI_LIKE_HOST: Final = "openai-like.internal"
CHAT_COMPLETION: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "served",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["maritalk/sabia-3", "amazon_nova/nova-pro-v1"])
@pytest.mark.parametrize("assistant_turn", [UNSIGNED_BLOCK, STORED_REASONING], ids=["thinking-blocks", "stored"])
async def test_a_provider_called_through_the_openai_like_handler_receives_its_reasoning_masked(
    model: str, assistant_turn: dict[str, object], httpx_transport: None
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai-like",
                "litellm_params": {"model": model, "api_key": "unused", "api_base": f"https://{OPENAI_LIKE_HOST}/v1"},
            }
        ]
    )
    data: Final = _chat_request("openai-like", deepcopy(assistant_turn))
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())
    sent: Final[list[str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.content.decode())
        return httpx.Response(200, json=CHAT_COMPLETION)

    with respx.mock(assert_all_called=False) as mock:
        mock.route(host=OPENAI_LIKE_HOST).mock(side_effect=answer)
        await router.acompletion(**data)

    assert [(CANARY in body, MASKED in body) for body in sent] == [(False, True)]


NESTED_REASONING: Final = (
    pytest.param(_turn(reasoning_content={"text": f"Plan {CANARY}"}), id="reasoning-content-as-an-object"),
    pytest.param(
        _turn(reasoning_content=[{"type": "text", "text": f"Plan {CANARY}"}, {"type": "text", "text": "Then OK."}]),
        id="reasoning-content-as-text-parts",
    ),
    pytest.param(_turn(reasoning_content=["First.", f"Plan {CANARY}"]), id="reasoning-content-as-strings"),
    pytest.param(
        _turn(reasoning_details=[{"type": "reasoning.text", "text": [f"Plan {CANARY}"]}]),
        id="reasoning-details-text-as-strings",
    ),
    pytest.param(
        _turn(reasoning_details=[{"type": "reasoning.summary", "summary": [{"text": f"Plan {CANARY}"}]}]),
        id="reasoning-details-summary-as-parts",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("assistant_turn", NESTED_REASONING)
async def test_chat_masks_replayed_reasoning_nested_in_lists_and_objects_in_place(
    assistant_turn: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = _chat_request("openai", deepcopy(assistant_turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(assistant_turn)


@pytest.mark.asyncio
@pytest.mark.parametrize("assistant_turn", NESTED_REASONING)
async def test_a_blocking_guardrail_stops_replayed_reasoning_nested_in_lists_and_objects_before_openai(
    assistant_turn: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = _chat_request("openai", deepcopy(assistant_turn))

    with pytest.raises(GuardrailRaisedException):
        await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())


@pytest.mark.asyncio
async def test_chat_scans_reasoning_in_a_conversation_with_images_files_and_tool_calls(targets: litellm.Router) -> None:
    tool_turn: Final = {
        "role": "assistant",
        "content": None,
        "reasoning_content": f"Plan {CANARY}",
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "a"}'}}],
    }
    user_turn: Final = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Look at this."},
            {"type": "image_url", "image_url": {"url": "https://images.example.com/cat.png"}},
            {"type": "file", "file": {"file_id": "file-1"}},
        ],
    }
    data: Final = {
        "model": "kimi-anthropic",
        "messages": [
            deepcopy(user_turn),
            deepcopy(tool_turn),
            {"role": "tool", "tool_call_id": "call_1", "content": "found"},
            {"role": "user", "content": "Go on."},
        ],
    }

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][:2] == [user_turn, _with_canary_masked(tool_turn)]


@pytest.mark.asyncio
async def test_deepseek_scans_the_stored_reasoning_it_promotes_in_thinking_mode(targets: litellm.Router) -> None:
    data: Final = _chat_request("deepseek", deepcopy(STORED_REASONING), thinking={"type": "enabled"})

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(STORED_REASONING)


@pytest.mark.asyncio
async def test_deepseek_leaves_the_stored_copy_alone_when_the_turn_carries_its_own_reasoning(
    targets: litellm.Router,
) -> None:
    turn: Final = _turn(reasoning_content="Plan A", provider_specific_fields={"reasoning_content": f"Old {CANARY}"})
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request("deepseek", deepcopy(turn), thinking={"type": "enabled"})

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1] == turn
    assert "Plan A" in guardrail.seen_texts
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
@pytest.mark.parametrize(("with_tool_call", "scanned"), [(True, True), (False, False)])
async def test_moonshot_scans_stored_reasoning_only_on_the_tool_call_turns_it_promotes(
    with_tool_call: bool, scanned: bool, targets: litellm.Router
) -> None:
    tool_calls: Final = (
        {"tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]}
        if with_tool_call
        else {}
    )
    turn: Final = {**STORED_REASONING, **tool_calls}
    messages: Final = [
        {"role": "user", "content": "Look it up."},
        deepcopy(turn),
        *([{"role": "tool", "tool_call_id": "call_1", "content": "found"}] if with_tool_call else []),
        {"role": "user", "content": "Go on."},
    ]
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = {"model": "moonshot", "messages": messages}

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert guardrail.saw_canary() is scanned
    assert data["messages"][1] == (_with_canary_masked(turn) if scanned else turn)


MISTRAL_BOTH: Final = _turn(
    reasoning_content="Plan A", thinking_blocks=[{"type": "thinking", "thinking": f"Old {CANARY}"}]
)
MISTRAL_NO_OUTPUT: Final = {"role": "assistant", "content": None, "reasoning_content": f"Plan {CANARY}"}
MISTRAL_CHUNK_AND_REASONING: Final = {**THINK_CHUNK, "reasoning_content": f"Old {CANARY}"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("assistant_turn", "expected_turn"),
    [
        (MISTRAL_BOTH, MISTRAL_BOTH),
        (MISTRAL_NO_OUTPUT, MISTRAL_NO_OUTPUT),
        (
            MISTRAL_CHUNK_AND_REASONING,
            {**_with_canary_masked(THINK_CHUNK), "reasoning_content": f"Old {CANARY}"},
        ),
    ],
)
async def test_mistral_scans_only_the_reasoning_it_replays_for_that_turn(
    assistant_turn: dict[str, object], expected_turn: dict[str, object], targets: litellm.Router
) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request("magistral", deepcopy(assistant_turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1] == expected_turn
    assert f"Old {CANARY}" not in guardrail.seen_texts


@pytest.mark.asyncio
async def test_chat_ignores_fallbacks_when_the_request_disables_them() -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request("claude", deepcopy(REASONING_CONTENT), disable_fallbacks=True)

    await _chat_handler(_router(fallbacks=[{"claude": ["deepseek"]}])).process_input_messages(
        data=data, guardrail_to_apply=guardrail
    )

    assert data["messages"][1] == REASONING_CONTENT
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
async def test_a_blocking_guardrail_stops_signed_thinking_bound_for_a_host_that_ignores_signatures(
    targets: litellm.Router,
) -> None:
    signed_turn: Final = _turn(thinking_blocks=[{"type": "thinking", "thinking": CANARY, "signature": SIGNATURE}])

    with pytest.raises(GuardrailRaisedException):
        await _chat_handler(targets).process_input_messages(
            data=_chat_request("kimi-anthropic", signed_turn), guardrail_to_apply=CanaryBlockingGuardrail()
        )


@pytest.mark.asyncio
async def test_signed_thinking_a_guardrail_leaves_alone_goes_through_unchanged(targets: litellm.Router) -> None:
    signed_turn: Final = _turn(
        thinking_blocks=[{"type": "thinking", "thinking": "Check the logs", "signature": SIGNATURE}]
    )
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request("kimi-anthropic", deepcopy(signed_turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1] == signed_turn
    assert "Check the logs" in guardrail.seen_texts


@pytest.mark.asyncio
async def test_a_masking_guardrail_rewrites_signed_thinking_no_target_verifies(targets: litellm.Router) -> None:
    signed_turn: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": CANARY, "signature": SIGNATURE}, {"type": "text", "text": "ok"}],
    }
    data: Final = _chat_request("kimi-anthropic", deepcopy(signed_turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(signed_turn)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_group", "router_settings", "request_params"),
    [
        ("claude-or-kimi", {}, {}),
        ("claude", {}, {"fallbacks": ["kimi-anthropic"]}),
        ("claude", {"fallbacks": [{"claude": ["kimi-anthropic"]}]}, {}),
    ],
)
async def test_chat_never_scans_signed_thinking_when_the_requested_group_verifies_it(
    model_group: str, router_settings: dict[str, object], request_params: dict[str, object], targets: litellm.Router
) -> None:
    signed_turn: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": CANARY, "signature": SIGNATURE}, {"type": "text", "text": "ok"}],
    }
    data: Final = _chat_request(model_group, deepcopy(signed_turn), **request_params)
    guardrail: Final = CanaryMaskingGuardrail()

    await _chat_handler(_router(**router_settings) if router_settings else targets).process_input_messages(
        data=data, guardrail_to_apply=guardrail
    )

    assert data["messages"][1] == signed_turn
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "request_params"),
    [({}, {"fallbacks": ["kimi-anthropic"]}), ({"fallbacks": [{"claude": ["kimi-anthropic"]}]}, {})],
)
async def test_a_blocking_guardrail_lets_claude_continue_with_its_signed_thinking_despite_a_fallback(
    router_settings: dict[str, object], request_params: dict[str, object], targets: litellm.Router
) -> None:
    signed_turn: Final = _turn(thinking_blocks=[{"type": "thinking", "thinking": CANARY, "signature": SIGNATURE}])
    data: Final = _chat_request("claude", deepcopy(signed_turn), **request_params)

    await _chat_handler(_router(**router_settings) if router_settings else targets).process_input_messages(
        data=data, guardrail_to_apply=CanaryBlockingGuardrail()
    )

    assert data["messages"][1] == signed_turn


REPLAYED_REASONING_FIELDS: Final = _turn(
    reasoning=f"Reasoning {CANARY}",
    thinking=f"Thinking {CANARY}",
    reasoning_details=[
        {"type": "reasoning.text", "text": f"Detail {CANARY}"},
        {"type": "reasoning.summary", "summary": f"Summary {CANARY}"},
        {"type": "reasoning.encrypted", "data": "b3BhcXVl"},
    ],
)


@pytest.mark.asyncio
async def test_chat_masks_reasoning_details_and_reasoning_fields_a_passthrough_target_sends(
    targets: litellm.Router,
) -> None:
    data: Final = _chat_request("openai", deepcopy(REPLAYED_REASONING_FIELDS))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(REPLAYED_REASONING_FIELDS)


@pytest.mark.asyncio
async def test_chat_leaves_reasoning_details_alone_for_a_target_that_drops_them(targets: litellm.Router) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request("claude", deepcopy(REPLAYED_REASONING_FIELDS))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1] == REPLAYED_REASONING_FIELDS
    assert not guardrail.saw_canary()


def _messages_request(model_group: str, thinking_block: dict[str, object]) -> dict[str, object]:
    return {
        "model": model_group,
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What did you plan?"}]},
            {"role": "assistant", "content": [thinking_block, {"type": "text", "text": "Done."}]},
            {"role": "user", "content": [{"type": "text", "text": "Go on."}]},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_group",
    [
        "deepseek",
        "minimax",
        "tencent",
        "bigmodel",
        "kimi-anthropic",
        "moonshot",
        "vllm",
        "magistral",
        "openai",
        "openai-unprefixed",
    ],
)
async def test_messages_masks_a_replayed_thinking_block_the_target_sends(
    model_group: str, targets: litellm.Router
) -> None:
    data: Final = _messages_request(model_group, {"type": "thinking", "thinking": f"Plan {CANARY}"})

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1]["content"] == [
        {"type": "thinking", "thinking": f"Plan {MASKED}"},
        {"type": "text", "text": "Done."},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["claude", "claude-unprefixed", "mistral-7b"])
@pytest.mark.parametrize("signature", [None, SIGNATURE])
async def test_messages_leaves_a_thinking_block_the_target_drops_or_verifies_unscanned(
    model_group: str, signature: str | None, targets: litellm.Router
) -> None:
    block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", **({"signature": signature} if signature else {})}
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _messages_request(model_group, dict(block))

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1]["content"] == [block, {"type": "text", "text": "Done."}]
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
async def test_messages_scans_thinking_in_a_conversation_with_images_and_tool_use(targets: litellm.Router) -> None:
    assistant_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": f"Plan {CANARY}"},
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "a"}},
        ],
    }
    user_turn: Final = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Look at this."},
            {"type": "image", "source": {"type": "url", "url": "https://images.example.com/cat.png"}},
            {"type": "document", "source": {"type": "url", "url": "https://docs.example.com/a.pdf"}},
        ],
    }
    data: Final = {
        "model": "deepseek",
        "max_tokens": 64,
        "messages": [
            deepcopy(user_turn),
            deepcopy(assistant_turn),
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "found"}]},
        ],
    }

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][:2] == [user_turn, _with_canary_masked(assistant_turn)]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["kimi-anthropic", "deepseek", "openai"])
async def test_messages_masks_signed_thinking_for_a_target_that_never_checks_the_signature(
    model_group: str, targets: litellm.Router
) -> None:
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    data: Final = _messages_request(model_group, dict(signed_block))

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1]["content"][0] == {**signed_block, "thinking": f"Plan {MASKED}"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_group", "router_settings", "request_params"),
    [
        ("claude-or-kimi", {}, {}),
        ("claude", {}, {"fallbacks": ["kimi-anthropic"]}),
        ("claude", {"fallbacks": [{"claude": ["kimi-anthropic"]}]}, {}),
    ],
)
async def test_messages_never_scans_signed_thinking_when_the_requested_group_verifies_it(
    model_group: str, router_settings: dict[str, object], request_params: dict[str, object], targets: litellm.Router
) -> None:
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    data: Final = {**_messages_request(model_group, dict(signed_block)), **request_params}
    router: Final = _router(**router_settings) if router_settings else targets

    guardrail: Final = CanaryMaskingGuardrail()

    await AnthropicMessagesHandler(
        deployment_lookup=router.registry, router_settings=router.settings
    ).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1]["content"][0] == signed_block
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "request_params"),
    [({}, {"fallbacks": ["kimi-anthropic"]}), ({"fallbacks": [{"claude": ["kimi-anthropic"]}]}, {})],
)
async def test_messages_lets_claude_continue_with_its_signed_thinking_despite_a_fallback(
    router_settings: dict[str, object], request_params: dict[str, object], targets: litellm.Router
) -> None:
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    router: Final = _router(**router_settings) if router_settings else targets
    data: Final = {**_messages_request("claude", dict(signed_block)), **request_params}

    await AnthropicMessagesHandler(
        deployment_lookup=router.registry, router_settings=router.settings
    ).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    assert data["messages"][1]["content"][0] == signed_block


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_factory", [CanaryBlockingGuardrail, CanaryMaskingGuardrail])
async def test_messages_leaves_claudes_signed_thinking_alone_on_a_bedrock_application_profile(
    guardrail_factory: type[CustomGuardrail], targets: litellm.Router
) -> None:
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    data: Final = _messages_request("bedrock-claude-profile", dict(signed_block))

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail_factory())

    assert data["messages"][1]["content"][0] == signed_block


def _responses_request(model_group: str, reasoning_item: dict[str, object]) -> dict[str, object]:
    return {
        "model": model_group,
        "input": [
            {"role": "user", "content": "What did you plan?"},
            reasoning_item,
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "Go on."},
        ],
    }


def _summary_item(*texts: str) -> dict[str, object]:
    return {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": text} for text in texts]}


def _minted_item(thinking: str) -> dict[str, object]:
    return {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": json.dumps(
            [{"type": "thinking", "thinking": thinking, "signature": SIGNATURE}], separators=(",", ":")
        ),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_group", ["deepseek", "moonshot", "vllm", "kimi-anthropic", "magistral", "openai", "openai-unprefixed"]
)
async def test_responses_masks_a_replayed_reasoning_summary_the_target_sends(
    model_group: str, targets: litellm.Router
) -> None:
    data: Final = _responses_request(model_group, _summary_item(CANARY, ""))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["input"][1] == _summary_item(MASKED, "")


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["claude", "claude-unprefixed", "mistral-7b"])
async def test_responses_leaves_a_summary_the_target_drops_unscanned(model_group: str, targets: litellm.Router) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _responses_request(model_group, _summary_item(CANARY))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["input"][1] == _summary_item(CANARY)
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
async def test_responses_leaves_the_summary_alone_when_the_reasoning_text_is_what_gets_sent(
    targets: litellm.Router,
) -> None:
    reasoning_item: Final = {
        **_summary_item(f"Summary {CANARY}"),
        "content": [{"type": "reasoning_text", "text": f"Reasoning {CANARY}"}],
    }
    data: Final = _responses_request("deepseek", deepcopy(reasoning_item))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["input"][1] == {
        **reasoning_item,
        "content": [{"type": "reasoning_text", "text": f"Reasoning {MASKED}"}],
    }


@pytest.mark.asyncio
async def test_responses_blocks_minted_thinking_replayed_to_a_host_that_ignores_signatures(
    targets: litellm.Router,
) -> None:
    with pytest.raises(GuardrailRaisedException):
        await _responses_handler(targets).process_input_messages(
            data=_responses_request("kimi-anthropic", _minted_item(f"Plan {CANARY}")),
            guardrail_to_apply=CanaryBlockingGuardrail(),
        )


@pytest.mark.asyncio
async def test_responses_masks_minted_thinking_for_a_target_that_never_checks_the_signature(
    targets: litellm.Router,
) -> None:
    data: Final = _responses_request("kimi-anthropic", _minted_item(f"Plan {CANARY}"))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["input"][1] == _minted_item(f"Plan {MASKED}")


@pytest.mark.asyncio
async def test_responses_never_scans_minted_thinking_when_the_requested_group_verifies_it(
    targets: litellm.Router,
) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _responses_request("claude-or-kimi", _minted_item(f"Plan {CANARY}"))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["input"][1] == _minted_item(f"Plan {CANARY}")
    assert not guardrail.saw_canary()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["claude", "claude-unprefixed", "deepseek"])
async def test_responses_leaves_minted_thinking_the_target_verifies_or_drops_unscanned(
    model_group: str, targets: litellm.Router
) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _responses_request(model_group, _minted_item(f"Plan {CANARY}"))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["input"][1] == _minted_item(f"Plan {CANARY}")
    assert not guardrail.saw_canary()


_ReasoningHandler = OpenAIChatCompletionsHandler | AnthropicMessagesHandler | OpenAIResponsesHandler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "request_body"),
    [
        (_chat_handler, _chat_request("claude-unprefixed", EVERY_SHAPE)),
        (
            _messages_handler,
            _messages_request(
                "claude-unprefixed", {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
            ),
        ),
        (_messages_handler, _messages_request("claude-unprefixed", {"type": "thinking", "thinking": f"Plan {CANARY}"})),
        (_responses_handler, _responses_request("claude-unprefixed", _minted_item(f"Plan {CANARY}"))),
        (_responses_handler, _responses_request("claude-unprefixed", _summary_item(CANARY))),
    ],
)
async def test_a_blocking_guardrail_lets_an_unprefixed_claude_deployment_continue_with_its_thinking(
    handler: Callable[[litellm.Router], _ReasoningHandler], request_body: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = deepcopy(request_body)

    await handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    assert {key: data[key] for key in request_body} == request_body


class CountingMaskingGuardrail(CanaryMaskingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        masked: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
        hits: Final = sum(CANARY in text for text in inputs.get("texts", []))
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"masked": hits},
            request_data=request_data,
            guardrail_status="guardrail_intervened" if hits else "success",
            masked_entity_count={"CANARY": hits} if hits else {},
        )
        return masked


@pytest.mark.asyncio
async def test_the_replayed_reasoning_scan_is_reported_inside_the_guardrails_one_log_entry(
    targets: litellm.Router,
) -> None:
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CountingMaskingGuardrail())

    (entry,) = guardrail_log_entries(data)
    assert "guardrail_scope" not in entry
    assert entry["guardrail_status"] == "guardrail_intervened"
    assert entry["replayed_reasoning_scan"] == {
        "guardrail_status": "guardrail_intervened",
        "duration": None,
        "masked_entity_count": {"CANARY": 1},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["deepseek-thinking", "deepseek-high-effort"])
async def test_deepseek_scans_stored_reasoning_its_deployment_turns_thinking_on_for(
    model_group: str, targets: litellm.Router
) -> None:
    data: Final = _chat_request(model_group, deepcopy(STORED_REASONING))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(STORED_REASONING)


@pytest.mark.asyncio
async def test_chat_masks_signed_thinking_for_a_non_claude_primary_even_with_a_claude_fallback(
    targets: litellm.Router,
) -> None:
    signed_turn: Final = _turn(thinking_blocks=[{"type": "thinking", "thinking": CANARY, "signature": SIGNATURE}])
    data: Final = _chat_request("kimi-anthropic", deepcopy(signed_turn), fallbacks=["claude"])

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(signed_turn)


@pytest.mark.asyncio
async def test_messages_masks_signed_thinking_for_a_non_claude_primary_even_with_a_claude_fallback(
    targets: litellm.Router,
) -> None:
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    data: Final = {**_messages_request("kimi-anthropic", dict(signed_block)), "fallbacks": ["claude"]}

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1]["content"][0] == {**signed_block, "thinking": f"Plan {MASKED}"}


LATEST_EMAIL: Final = "ottoline.vex@example.com"


def _latest_user_request() -> dict[str, object]:
    return {
        "model": "deepseek",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "Sure.", "reasoning_content": "I should think about the weather."},
            {"role": "user", "content": f"my email is {LATEST_EMAIL}"},
        ],
    }


@pytest.mark.asyncio
async def test_bedrock_latest_message_masking_still_masks_the_latest_turn_with_replayed_reasoning(
    targets: litellm.Router,
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail
    from litellm.types.guardrails import GuardrailEventHooks

    guardrail: Final = BedrockGuardrail(
        guardrail_name="bedrock-mask",
        guardrailIdentifier="gid",
        guardrailVersion="DRAFT",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        experimental_use_latest_role_message_only=True,
    )

    async def bedrock_masks_the_email(
        source: str, messages: list[dict[str, object]] | None = None, **_: object
    ) -> dict[str, object]:
        return {
            "action": "GUARDRAIL_INTERVENED",
            "output": [{"text": str(m.get("content")).replace(LATEST_EMAIL, "{EMAIL}")} for m in messages or []],
            "assessments": [],
        }

    guardrail.make_bedrock_api_request = bedrock_masks_the_email  # pyright: ignore[reportAttributeAccessIssue]  # stubs only the vendor HTTP call
    data: Final = _latest_user_request()

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][-1]["content"] == "my email is {EMAIL}"


@pytest.mark.asyncio
async def test_ovalix_still_blocks_a_blocked_latest_turn_with_replayed_reasoning(targets: litellm.Router) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.ovalix.ovalix import (
        OvalixGuardrail,
        OvalixGuardrailBlockedException,
    )
    from litellm.types.guardrails import GuardrailEventHooks

    guardrail: Final = OvalixGuardrail(
        guardrail_name="ovalix",
        tracker_api_base="http://tracker.example.com",
        tracker_api_key="unused",
        application_id="app",
        pre_checkpoint_id="pre",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )

    async def ovalix_blocks_the_email(
        data_type: str, data: Mapping[str, object], *_: object, **__: object
    ) -> dict[str, object]:
        if LATEST_EMAIL in str(data.get("content", "")):
            return {"action_type": "block", "modified_data": {"content": "Blocked by policy"}}
        return {"action_type": "allow"}

    guardrail._call_checkpoint = ovalix_blocks_the_email  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]  # stubs only the vendor HTTP call

    with pytest.raises(OvalixGuardrailBlockedException):
        await _chat_handler(targets).process_input_messages(data=_latest_user_request(), guardrail_to_apply=guardrail)


class TextDroppingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="text-dropper")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts", [])
        return {**inputs, "texts": texts[:1] if any(CANARY in text for text in texts) else texts}


@pytest.mark.asyncio
async def test_reasoning_a_guardrail_answers_with_fewer_texts_and_no_rows_goes_out_empty(
    targets: litellm.Router,
) -> None:
    turn: Final = _turn(reasoning_content=f"Plan {CANARY}", thinking=f"Also {CANARY}")
    data: Final = _chat_request("deepseek", deepcopy(turn))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=TextDroppingGuardrail())

    assert data["messages"][1] == {**turn, "reasoning_content": "", "thinking": ""}


@pytest.mark.asyncio
async def test_signed_thinking_the_requested_group_verifies_is_never_sent_to_the_guardrail(
    targets: litellm.Router,
) -> None:
    signed_turn: Final = _turn(
        thinking_blocks=[{"type": "thinking", "thinking": "Check the logs", "signature": SIGNATURE}]
    )
    data: Final = _chat_request("claude", deepcopy(signed_turn), fallbacks=["kimi-anthropic"])
    guardrail: Final = CanaryMaskingGuardrail()

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["messages"][1] == signed_turn
    assert "Check the logs" not in guardrail.seen_texts


@pytest.mark.asyncio
async def test_responses_scans_a_reasoning_item_that_is_the_only_input(targets: litellm.Router) -> None:
    data: Final = {"model": "deepseek", "input": [_summary_item(CANARY)]}

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["input"] == [_summary_item(MASKED)]


PHONE: Final = "202-555-0123"
OTHER_PHONE: Final = "202-555-0188"
MASKED_PHONE: Final = "<PHONE>"


class RowsRewritingGuardrail(CanaryMaskingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        masked: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
        rows: Final = inputs.get("structured_messages")
        if rows is None or PHONE not in json.dumps(rows):
            return masked
        return {
            **masked,
            "texts": [text.replace(PHONE, MASKED_PHONE) for text in masked.get("texts", [])],
            "structured_messages": json.loads(json.dumps(rows).replace(PHONE, MASKED_PHONE)),
        }


@pytest.mark.asyncio
async def test_chat_keeps_masked_reasoning_after_the_main_call_rewrites_structured_messages(
    targets: litellm.Router,
) -> None:
    data: Final = {
        "model": "kimi-anthropic",
        "messages": [
            {"role": "user", "content": "What did you plan?"},
            {"role": "assistant", "content": "Done.", "reasoning_content": f"Mail {CANARY}"},
            {"role": "user", "content": f"Call me at {PHONE}"},
        ],
    }

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=RowsRewritingGuardrail())

    assert data["messages"][1]["reasoning_content"] == f"Mail {MASKED}"
    assert data["messages"][2]["content"] == f"Call me at {MASKED_PHONE}"


@pytest.mark.asyncio
async def test_messages_keeps_masked_thinking_after_the_main_call_rewrites_structured_messages(
    targets: litellm.Router,
) -> None:
    data: Final = {
        "model": "kimi-anthropic",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What did you plan?"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"Mail {CANARY}", "signature": SIGNATURE},
                    {"type": "text", "text": "Done."},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": f"Call me at {PHONE}"}]},
        ],
    }

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=RowsRewritingGuardrail())

    assert CANARY not in json.dumps(data["messages"])
    assert MASKED in json.dumps(data["messages"])


@pytest.mark.asyncio
async def test_responses_keeps_masked_reasoning_after_the_main_call_rewrites_structured_messages(
    targets: litellm.Router,
) -> None:
    data: Final = {
        "model": "deepseek",
        "input": [
            {"role": "user", "content": "What did you plan?"},
            _summary_item(f"Mail {CANARY}"),
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": f"Call me at {PHONE}"},
        ],
    }

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=RowsRewritingGuardrail())

    assert CANARY not in json.dumps(data["input"])


def _rows_only_guardrail(rewrite_rows: Callable[[list[dict[str, object]]], list[dict[str, object]]]) -> CustomGuardrail:
    import httpx

    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import (
        GenericGuardrailAPI,
    )

    def answer(request: httpx.Request) -> httpx.Response:
        rows: Final = json.loads(request.content).get("structured_messages") or []
        rewritten: Final = rewrite_rows(rows)
        if rewritten == rows:
            return httpx.Response(200, json={"action": "NONE"})
        return httpx.Response(200, json={"action": "GUARDRAIL_INTERVENED", "structured_messages": rewritten})

    return GenericGuardrailAPI(
        api_base="https://guardrail.example.com",
        guardrail_name="rows-only",
        event_hook="pre_call",
        default_on=True,
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(answer)),
    )


def _rows_masked(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{**row, "content": json.loads(json.dumps(row.get("content")).replace(CANARY, MASKED))} for row in rows]


def _rows_without_canary_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if CANARY not in json.dumps(row.get("content"))]


@pytest.mark.asyncio
async def test_chat_takes_a_reasoning_rewrite_from_rows_only_guardrail_answers(targets: litellm.Router) -> None:
    data: Final = _chat_request("kimi-anthropic", deepcopy(REASONING_CONTENT))

    await _chat_handler(targets).process_input_messages(
        data=data, guardrail_to_apply=_rows_only_guardrail(_rows_masked)
    )

    assert data["messages"][1] == _with_canary_masked(REASONING_CONTENT)


@pytest.mark.asyncio
async def test_messages_takes_a_reasoning_rewrite_from_rows_only_guardrail_answers(targets: litellm.Router) -> None:
    data: Final = _messages_request("deepseek", {"type": "thinking", "thinking": f"Plan {CANARY}"})

    await _messages_handler(targets).process_input_messages(
        data=data, guardrail_to_apply=_rows_only_guardrail(_rows_masked)
    )

    assert data["messages"][1]["content"][0] == {"type": "thinking", "thinking": f"Plan {MASKED}"}


@pytest.mark.asyncio
async def test_responses_takes_a_reasoning_rewrite_from_rows_only_guardrail_answers(targets: litellm.Router) -> None:
    reasoning_item: Final = {
        **_summary_item(f"Plan {CANARY}"),
        "content": [{"type": "reasoning_text", "text": "Working it out"}],
    }
    data: Final = _responses_request("openai", deepcopy(reasoning_item))

    await _responses_handler(targets).process_input_messages(
        data=data, guardrail_to_apply=_rows_only_guardrail(_rows_masked)
    )

    assert data["input"][1] == {**reasoning_item, "summary": [{"type": "summary_text", "text": f"Plan {MASKED}"}]}


@pytest.mark.asyncio
async def test_a_guardrail_that_drops_a_reasoning_row_removes_that_reasoning(targets: litellm.Router) -> None:
    turn: Final = _turn(reasoning_content=f"Plan {CANARY}", thinking="Keep this")
    data: Final = _chat_request("openai", deepcopy(turn))

    await _chat_handler(targets).process_input_messages(
        data=data, guardrail_to_apply=_rows_only_guardrail(_rows_without_canary_rows)
    )

    assert data["messages"][1] == {**turn, "reasoning_content": ""}


class TextsAndRowsMaskingGuardrail(CanaryMaskingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        masked: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
        rows: Final = inputs.get("structured_messages")
        if rows is None:
            return masked
        return {**masked, "structured_messages": _rows_masked(json.loads(json.dumps(rows)))}


@pytest.mark.asyncio
async def test_a_guardrail_that_returns_both_texts_and_rows_masks_reasoning_once(targets: litellm.Router) -> None:
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=TextsAndRowsMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(REASONING_CONTENT)


class OverlapRecordingGuardrail(CanaryMaskingGuardrail):
    def __init__(self) -> None:
        super().__init__()
        self.in_flight = 0
        self.most_in_flight = 0

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        import asyncio

        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        await asyncio.sleep(0.05)
        self.in_flight -= 1
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


@pytest.mark.asyncio
async def test_the_replayed_reasoning_scan_runs_alongside_the_main_scan(targets: litellm.Router) -> None:
    guardrail: Final = OverlapRecordingGuardrail()
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert guardrail.most_in_flight == 2
    assert data["messages"][1] == _with_canary_masked(REASONING_CONTENT)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", ["lemonade", "github-copilot", "no-such-model", "voyage-embeddings"])
async def test_chat_scans_everything_for_a_target_the_probe_cannot_build(
    model_group: str, targets: litellm.Router
) -> None:
    data: Final = _chat_request(model_group, deepcopy(EVERY_SHAPE))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1] == _with_canary_masked(EVERY_SHAPE)


class _RecordedWarnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.mark.asyncio
async def test_the_probe_logs_no_warnings_for_requests_litellm_never_sends(targets: litellm.Router) -> None:
    from litellm._logging import verbose_logger

    recorded: Final = _RecordedWarnings()
    verbose_logger.addHandler(recorded)
    try:
        await _chat_handler(targets).process_input_messages(
            data=_chat_request(
                "deepseek", deepcopy(REASONING_CONTENT), thinking={"type": "enabled", "budget_tokens": 1024}
            ),
            guardrail_to_apply=CanaryMaskingGuardrail(),
        )
    finally:
        verbose_logger.removeHandler(recorded)

    assert [message for message in recorded.messages if "budget_tokens" in message] == []


class PassThroughGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="pass-through")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        return inputs


def _snapshot(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


WEATHER_SCHEMA: Final = {"type": "object", "properties": {"city": {"type": "string"}}}
CHAT_TOOLS_AND_FORMAT: Final = {
    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": WEATHER_SCHEMA}}],
    "tool_choice": "auto",
    "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": WEATHER_SCHEMA}},
    "reasoning_effort": "high",
}
MESSAGES_TOOLS: Final = {
    "tools": [{"name": "get_weather", "input_schema": WEATHER_SCHEMA}],
    "tool_choice": {"type": "auto"},
}
RESPONSES_TOOLS_AND_FORMAT: Final = {
    "tools": [{"type": "function", "name": "get_weather", "parameters": WEATHER_SCHEMA}],
    "text": {"format": {"type": "json_schema", "name": "answer", "schema": WEATHER_SCHEMA}},
    "reasoning": {"effort": "high", "summary": "auto"},
}
EVERY_GROUP: Final = (*DEPLOYMENTS, *dict.fromkeys(str(deployment["model_name"]) for deployment in MORE_DEPLOYMENTS))


def _every_endpoint_request(endpoint: str, group: str) -> dict[str, object]:
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    if endpoint == "chat":
        return _chat_request(group, deepcopy(EVERY_SHAPE), **deepcopy(CHAT_TOOLS_AND_FORMAT))
    if endpoint == "messages":
        return {**_messages_request(group, signed_block), **deepcopy(MESSAGES_TOOLS)}
    return {
        **_responses_request(group, {**_minted_item(f"Plan {CANARY}"), **_summary_item(f"Plan {CANARY}")}),
        **deepcopy(RESPONSES_TOOLS_AND_FORMAT),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "handler"),
    [("chat", _chat_handler), ("messages", _messages_handler), ("responses", _responses_handler)],
)
async def test_the_reasoning_check_leaves_every_providers_request_and_deployment_unchanged(
    endpoint: str, handler: Callable[[litellm.Router], _ReasoningHandler]
) -> None:
    router: Final = _router()
    deployments_before: Final = _snapshot(router.get_model_list())
    requests: Final = {group: _every_endpoint_request(endpoint, group) for group in EVERY_GROUP}
    sent: Final = {group: deepcopy(request) for group, request in requests.items()}

    for data in sent.values():
        await handler(router).process_input_messages(data=data, guardrail_to_apply=PassThroughGuardrail())

    changed: Final = [
        group
        for group, request in requests.items()
        if _snapshot({key: sent[group][key] for key in request}) != _snapshot(request)
    ]
    assert changed == []
    assert _snapshot(router.get_model_list()) == deployments_before


CLAUDE_CHAT_REPLY: Final = _turn(
    reasoning_content=f"Plan {CANARY}",
    thinking_blocks=[{"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}],
)
CLAUDE_REASONING_ITEM: Final = {**_minted_item(f"Plan {CANARY}"), **_summary_item(f"Plan {CANARY}")}
FORWARDING_FALLBACKS: Final = [
    ({}, {"fallbacks": ["deepseek"]}),
    ({"fallbacks": [{"claude": ["openai"]}]}, {}),
    ({"default_fallbacks": ["deepseek"]}, {}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("router_settings", "request_params"), FORWARDING_FALLBACKS)
async def test_a_blocking_guardrail_lets_claude_chat_continue_from_its_own_reply_despite_a_forwarding_fallback(
    router_settings: dict[str, object], request_params: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = _chat_request("claude", deepcopy(CLAUDE_CHAT_REPLY), **request_params)

    await _chat_handler(_router(**router_settings) if router_settings else targets).process_input_messages(
        data=data, guardrail_to_apply=CanaryBlockingGuardrail()
    )

    assert data["messages"][1] == CLAUDE_CHAT_REPLY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "request_params"),
    [
        ({}, {"fallbacks": ["deepseek"]}),
        ({"fallbacks": [{"claude": ["deepseek"]}]}, {}),
        ({"default_fallbacks": ["deepseek"]}, {}),
    ],
)
async def test_a_blocking_guardrail_lets_claude_responses_continue_from_its_own_reasoning_despite_a_fallback(
    router_settings: dict[str, object], request_params: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = {**_responses_request("claude", deepcopy(CLAUDE_REASONING_ITEM)), **request_params}

    await _responses_handler(_router(**router_settings) if router_settings else targets).process_input_messages(
        data=data, guardrail_to_apply=CanaryBlockingGuardrail()
    )

    assert data["input"][1] == CLAUDE_REASONING_ITEM


@pytest.mark.asyncio
async def test_chat_still_masks_the_copy_of_claudes_thinking_for_a_group_that_sends_it(
    targets: litellm.Router,
) -> None:
    data: Final = _chat_request("deepseek", deepcopy(CLAUDE_CHAT_REPLY))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"][1]["reasoning_content"] == f"Plan {MASKED}"


@pytest.mark.asyncio
async def test_responses_still_masks_the_summary_beside_claudes_thinking_for_a_group_that_sends_it(
    targets: litellm.Router,
) -> None:
    data: Final = _responses_request("deepseek", deepcopy(CLAUDE_REASONING_ITEM))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["input"][1]["summary"] == [{"type": "summary_text", "text": f"Plan {MASKED}"}]


class BlocksWhileTheReasoningScanRuns(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="block-main")
        self.reasoning_scan_cancelled = False
        self.reasoning_scan_finished = False

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if guardrail_scope.get() != REPLAYED_REASONING_SCOPE:
            await asyncio.sleep(0.01)
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="blocked")
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            self.reasoning_scan_cancelled = True
            raise
        self.reasoning_scan_finished = True
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "request_body"),
    [
        (_chat_handler, _chat_request("deepseek", REASONING_CONTENT)),
        (_messages_handler, _messages_request("deepseek", {"type": "thinking", "thinking": f"Plan {CANARY}"})),
        (_responses_handler, _responses_request("deepseek", _summary_item(CANARY))),
    ],
)
async def test_the_reasoning_scan_is_cancelled_as_soon_as_the_main_call_blocks(
    handler: Callable[[litellm.Router], _ReasoningHandler], request_body: dict[str, object], targets: litellm.Router
) -> None:
    guardrail: Final = BlocksWhileTheReasoningScanRuns()

    with pytest.raises(GuardrailRaisedException):
        await handler(targets).process_input_messages(data=deepcopy(request_body), guardrail_to_apply=guardrail)
    await asyncio.sleep(0.05)

    assert (guardrail.reasoning_scan_cancelled, guardrail.reasoning_scan_finished) == (True, False)


@pytest.mark.asyncio
async def test_a_target_whose_request_body_cannot_be_built_is_named_in_one_warning(targets: litellm.Router) -> None:
    from litellm._logging import verbose_logger

    recorded: Final = _RecordedWarnings()
    verbose_logger.addHandler(recorded)
    try:
        await _chat_handler(targets).process_input_messages(
            data=_chat_request("voyage-embeddings", deepcopy(REASONING_CONTENT)),
            guardrail_to_apply=CanaryMaskingGuardrail(),
        )
    finally:
        verbose_logger.removeHandler(recorded)

    assert [
        message for message in recorded.messages if "Scanned all replayed reasoning for voyage-3.5 on voyage" in message
    ] == [message for message in recorded.messages if "voyage-3.5" in message]
    assert len([message for message in recorded.messages if "voyage-3.5" in message]) == 1


def _long_conversation(model_group: str, turns: int) -> dict[str, object]:
    return {
        "model": model_group,
        "messages": [
            *chain.from_iterable(
                ({"role": "user", "content": f"Question {turn}"}, _turn(reasoning_content=f"Plan {turn} {CANARY}"))
                for turn in range(turns)
            ),
            {"role": "user", "content": "Go on."},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("model_group", "masked"), [("vllm", True), ("claude", False)])
async def test_a_long_conversation_scans_exactly_the_reasoning_its_target_sends(
    model_group: str, masked: bool, targets: litellm.Router
) -> None:
    request: Final = _long_conversation(model_group, 60)
    data: Final = deepcopy(request)

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert data["messages"] == (_with_canary_masked(request)["messages"] if masked else request["messages"])


FAKE_SIGNED_CHAT_TURN: Final = _turn(
    reasoning_content=f"Plan {CANARY}",
    thinking_blocks=[{"type": "thinking", "thinking": "The user wants OK.", "signature": SIGNATURE}],
)
CLAUDE_MULTI_BLOCK_REPLIES: Final = [
    _turn(
        reasoning_content=joiner.join((f"Plan {CANARY}", "Then answer.")),
        thinking_blocks=[
            {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE},
            {"type": "thinking", "thinking": "Then answer.", "signature": SIGNATURE},
        ],
    )
    for joiner in ("", "\n")
]


@pytest.mark.asyncio
@pytest.mark.parametrize("claude_reply", CLAUDE_MULTI_BLOCK_REPLIES)
async def test_a_blocking_guardrail_lets_claude_continue_from_a_reply_with_several_signed_blocks(
    claude_reply: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = _chat_request("claude", deepcopy(claude_reply), fallbacks=["deepseek"])

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    assert data["messages"][1] == claude_reply


SUMMARY_BESIDE_OTHER_MINTED_THINKING: Final = {
    **_minted_item("The user wants OK."),
    **_summary_item(f"Note {CANARY}"),
}


@pytest.mark.asyncio
async def test_a_summary_kimi_never_receives_beside_encrypted_thinking_is_left_alone_on_a_direct_request(
    targets: litellm.Router,
) -> None:
    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _responses_request("kimi-anthropic", deepcopy(SUMMARY_BESIDE_OTHER_MINTED_THINKING))

    await _responses_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert data["input"][1] == SUMMARY_BESIDE_OTHER_MINTED_THINKING
    assert not guardrail.saw_canary()


class AttemptCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.requests: dict[str, str] = {}
        self.kwarg_names: set[str] = set()
        self.stored_bodies: list[dict[str, object]] = []

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> None:
        self.requests[str(kwargs.get("model"))] = json.dumps(kwargs.get("messages") or kwargs.get("input"), default=str)
        self.kwarg_names.update(kwargs)
        proxy_server_request: Final = kwargs.get("proxy_server_request")
        if isinstance(proxy_server_request, dict):
            self.stored_bodies.append(proxy_server_request["body"])


CLAUDE_MODEL: Final = "anthropic/claude-sonnet-4-5"
KIMI_MODEL: Final = "anthropic/kimi-k2.5"
BACKUP_CLAUDE_MODEL: Final = "anthropic/claude-haiku-5-5"
DEEPSEEK_MODEL: Final = "deepseek/deepseek-v4-pro"
OPENAI_MODEL: Final = "openai/gpt-5.5"


def _hop_router(fallback: str) -> litellm.Router:
    answered: Final = {"mock_response": "ok"}
    return litellm.Router(
        model_list=[
            {"model_name": "claude", "litellm_params": {"model": CLAUDE_MODEL, "mock_response": Exception("down")}},
            {"model_name": "claude-healthy", "litellm_params": {"model": CLAUDE_MODEL, **answered}},
            {"model_name": "kimi-anthropic", "litellm_params": {**DEPLOYMENTS["kimi-anthropic"], **answered}},
            {"model_name": "claude-backup", "litellm_params": {"model": BACKUP_CLAUDE_MODEL, **answered}},
            {"model_name": "deepseek", "litellm_params": {"model": DEEPSEEK_MODEL, **answered}},
            {"model_name": "openai", "litellm_params": {"model": OPENAI_MODEL, **answered}},
        ],
        fallbacks=[{"claude": [fallback]}, {"claude-healthy": [fallback]}],
        num_retries=0,
    )


def _mirrored_router() -> litellm.Router:
    answered: Final = {"mock_response": "ok"}
    return litellm.Router(
        model_list=[
            {
                "model_name": "claude-mirrored",
                "litellm_params": {"model": CLAUDE_MODEL, "silent_model": "deepseek", **answered},
            },
            {"model_name": "deepseek", "litellm_params": {"model": DEEPSEEK_MODEL, **answered}},
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("guardrail", "mirrored"),
    [
        pytest.param(CanaryMaskingGuardrail, [f"Plan {MASKED}"], id="masked"),
        pytest.param(CanaryBlockingGuardrail, [], id="blocked"),
    ],
)
async def test_a_silent_model_mirror_receives_replayed_reasoning_only_as_the_guardrail_passed_it(
    guardrail: Callable[[], CustomGuardrail], mirrored: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _mirrored_router()
    capture: Final = AttemptCapture()
    data: Final = {**_chat_request("claude-mirrored", deepcopy(REASONING_CONTENT)), "metadata": {}}
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=guardrail())
    monkeypatch.setattr(litellm, "callbacks", [capture])

    await router.acompletion(**data)
    await asyncio.sleep(0.3)

    assert CLAUDE_MODEL in capture.requests
    assert [
        message.get("reasoning_content")
        for message in json.loads(capture.requests.get(DEEPSEEK_MODEL, "[]"))
        if message.get("reasoning_content")
    ] == mirrored


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages"])
async def test_a_silent_model_mirror_never_receives_signed_reasoning_its_primary_skipped(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _mirrored_router()
    capture: Final = AttemptCapture()
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    data: Final = (
        {**_chat_request("claude-mirrored", _signed_copy_turn(SIGNATURE)), "metadata": {}}
        if route == "chat"
        else {**_messages_request("claude-mirrored", signed_block), "litellm_metadata": {}}
    )
    handler: Final = _chat_handler(router) if route == "chat" else _messages_handler(router)
    await handler.process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())
    monkeypatch.setattr(litellm, "callbacks", [capture])

    await (router.acompletion if route == "chat" else router.aanthropic_messages)(**data)
    await asyncio.sleep(0.3)

    assert CANARY in capture.requests[CLAUDE_MODEL]
    assert DEEPSEEK_MODEL in capture.requests
    assert CANARY not in capture.requests[DEEPSEEK_MODEL]


FORGED_SIGNATURE: Final = "Zm9yZ2VkLXNpZ25hdHVyZQ=="


def _signed_copy_turn(signature: str) -> dict[str, object]:
    return _turn(
        reasoning_content=f"Plan {CANARY}",
        thinking_blocks=[{"type": "thinking", "thinking": f"Plan {CANARY}", "signature": signature}],
    )


async def _guarded_then_routed(
    route: str, group: str, fallback: str, signature: str, monkeypatch: pytest.MonkeyPatch
) -> AttemptCapture:
    router: Final = _hop_router(fallback)
    capture: Final = AttemptCapture()
    signed_block: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": signature}
    minted: Final = {
        **_summary_item(f"Plan {CANARY}"),
        "encrypted_content": json.dumps([signed_block], separators=(",", ":")),
    }
    data: Final = (
        {**_chat_request(group, _signed_copy_turn(signature)), "metadata": {}}
        if route == "chat"
        else {**_messages_request(group, signed_block), "litellm_metadata": {}}
        if route == "messages"
        else {**_responses_request(group, minted), "litellm_metadata": {}}
    )
    handlers: Final = {"chat": _chat_handler, "messages": _messages_handler, "responses": _responses_handler}
    await handlers[route](router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())
    monkeypatch.setattr(litellm, "callbacks", [capture])
    call: Final = (
        router.acompletion
        if route == "chat"
        else router.aanthropic_messages
        if route == "messages"
        else router.aresponses
    )
    await call(**data)
    return capture


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
@pytest.mark.parametrize("signature", [FORGED_SIGNATURE, SIGNATURE])
async def test_signed_reasoning_a_claude_group_skips_never_reaches_a_fallback_that_cannot_verify_it(
    route: str, signature: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = await _guarded_then_routed(route, "claude", "kimi-anthropic", signature, monkeypatch)

    assert CANARY in capture.requests[CLAUDE_MODEL]
    assert CANARY not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_signed_reasoning_a_claude_group_skips_still_reaches_a_claude_fallback(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = await _guarded_then_routed(route, "claude", "claude-backup", SIGNATURE, monkeypatch)

    assert CANARY in capture.requests[BACKUP_CLAUDE_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_a_healthy_claude_group_keeps_its_signed_reasoning_and_never_falls_back(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = await _guarded_then_routed(route, "claude-healthy", "kimi-anthropic", SIGNATURE, monkeypatch)

    assert CANARY in capture.requests[CLAUDE_MODEL]
    assert KIMI_MODEL not in capture.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "record",
    [
        "not a record",
        [{"entry": 1, "path": ["provider_specific_fields"], "field": "reasoning_content", "sha256": "0" * 64}],
    ],
)
async def test_a_fallback_hop_routes_a_request_whose_skip_record_is_malformed_untouched(
    record: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = {
        **_chat_request("claude", _signed_copy_turn(SIGNATURE)),
        "metadata": {"replayed_reasoning_skipped_as_signed": record},
    }

    await _hop_router("kimi-anthropic").acompletion(**data)

    assert CANARY in capture.requests[KIMI_MODEL]


def _same_group_router() -> litellm.Router:
    down: Final = {"mock_response": Exception("down")}
    answered: Final = {"mock_response": "ok"}
    return litellm.Router(
        model_list=[
            {"model_name": "claude-then-kimi", "litellm_params": {"model": CLAUDE_MODEL, "order": 1, **down}},
            {
                "model_name": "claude-then-kimi",
                "litellm_params": {**DEPLOYMENTS["kimi-anthropic"], "order": 2, **answered},
            },
            {"model_name": "claude-or-kimi", "litellm_params": {"model": CLAUDE_MODEL, **down}},
            {"model_name": "claude-or-kimi", "litellm_params": {**DEPLOYMENTS["kimi-anthropic"], **answered}},
        ],
        num_retries=1,
        allowed_fails=0,
        cooldown_time=60,
    )


async def _routed_chat(router: litellm.Router, group: str, capture: AttemptCapture) -> None:
    data: Final = {**_chat_request(group, _signed_copy_turn(SIGNATURE)), "metadata": {}}
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())
    capture.requests.clear()
    await router.acompletion(**data)


@pytest.mark.asyncio
async def test_a_request_sent_straight_to_kimi_while_claude_cools_down_carries_no_skipped_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _same_group_router()
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])

    await _routed_chat(router, "claude-then-kimi", capture)
    await _routed_chat(router, "claude-then-kimi", capture)

    assert list(capture.requests) == [KIMI_MODEL]
    assert CANARY not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
async def test_kimi_picked_inside_a_mixed_claude_group_never_gets_the_skipped_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])

    await _routed_chat(_same_group_router(), "claude-or-kimi", capture)

    assert CANARY not in capture.requests[KIMI_MODEL]


class DuringCallCanaryBlockingGuardrail(CanaryBlockingGuardrail):
    def __init__(self) -> None:
        CustomGuardrail.__init__(
            self, guardrail_name="canary-block-during-call", event_hook=GuardrailEventHooks.during_call, default_on=True
        )


def _messages_sent(request: str) -> list[dict[str, object]]:
    return json.loads(request)


def _every_turn_has_content(messages: list[dict[str, object]]) -> bool:
    return all(message.get("content") or message.get("tool_calls") for message in messages)


THINKING_ONLY_CHAT_TURN: Final = {
    "role": "assistant",
    "content": [{"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}],
}
NULL_CONTENT_CHAT_TURN: Final = {**_signed_copy_turn(SIGNATURE), "content": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [("deepseek", DEEPSEEK_MODEL), ("openai", OPENAI_MODEL)])
@pytest.mark.parametrize("assistant_turn", [THINKING_ONLY_CHAT_TURN, NULL_CONTENT_CHAT_TURN])
async def test_a_chat_turn_left_with_nothing_but_skipped_reasoning_is_dropped_for_the_fallback(
    fallback: tuple[str, str], assistant_turn: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _hop_router(fallback[0])
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = {**_chat_request("claude", deepcopy(assistant_turn)), "metadata": {}}
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    response: Final = await router.acompletion(**data)

    sent: Final = _messages_sent(capture.requests[fallback[1]])
    assert response.choices[0].message.content == "ok"
    assert [message["role"] for message in sent] == ["user", "user"]
    assert _every_turn_has_content(sent)


@pytest.mark.asyncio
async def test_a_chat_turn_left_with_only_tool_calls_keeps_them_for_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _hop_router("deepseek")
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    data: Final = {
        "model": "claude",
        "metadata": {},
        "messages": [
            {"role": "user", "content": "Look it up."},
            {**NULL_CONTENT_CHAT_TURN, "tool_calls": [tool_call]},
            {"role": "tool", "tool_call_id": "call_1", "content": "found"},
        ],
    }
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.acompletion(**data)

    sent: Final = _messages_sent(capture.requests[DEEPSEEK_MODEL])
    assert [message["role"] for message in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"] == [tool_call]
    assert CANARY not in json.dumps(sent)


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [("deepseek", DEEPSEEK_MODEL), ("openai", OPENAI_MODEL)])
async def test_a_messages_turn_left_with_nothing_but_skipped_thinking_is_dropped_for_the_fallback(
    fallback: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _hop_router(fallback[0])
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = {
        **_messages_request("claude", {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}),
        "litellm_metadata": {},
    }
    data["messages"][1]["content"] = data["messages"][1]["content"][:1]
    await _messages_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.aanthropic_messages(**data)

    sent: Final = _messages_sent(capture.requests[fallback[1]])
    assert [message["role"] for message in sent] == ["user", "user"]
    assert _every_turn_has_content(sent)


@pytest.mark.asyncio
async def test_kimi_picked_inside_a_mixed_claude_group_gets_neither_claudes_summary_nor_its_minted_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _same_group_router()
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = {**_responses_request("claude-or-kimi", deepcopy(CLAUDE_REASONING_ITEM)), "litellm_metadata": {}}
    await _responses_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.aresponses(**data)

    assert CANARY not in capture.requests[KIMI_MODEL]


def _long_signed_chat(turns: int) -> list[dict[str, object]]:
    return [
        *chain.from_iterable(
            (
                {"role": "user", "content": f"Question {turn}"},
                _signed_copy_turn(SIGNATURE) if turn % 2 else _turn(reasoning_content=f"Unsigned plan {turn}"),
            )
            for turn in range(turns)
        ),
        {"role": "user", "content": "Go on."},
    ]


def _long_signed_messages(turns: int) -> list[dict[str, object]]:
    signed: Final = {"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}
    return [
        *chain.from_iterable(
            (
                {"role": "user", "content": [{"type": "text", "text": f"Question {turn}"}]},
                {
                    "role": "assistant",
                    "content": [
                        signed if turn % 2 else {"type": "thinking", "thinking": f"Unsigned plan {turn}"},
                        {"type": "text", "text": "Done."},
                    ],
                },
            )
            for turn in range(turns)
        ),
        {"role": "user", "content": [{"type": "text", "text": "Go on."}]},
    ]


def _long_signed_input(turns: int) -> list[dict[str, object]]:
    return [
        *chain.from_iterable(
            (
                {"role": "user", "content": f"Question {turn}"},
                deepcopy(CLAUDE_REASONING_ITEM) if turn % 2 else _summary_item(f"Unsigned plan {turn}"),
                {"role": "assistant", "content": "Done."},
            )
            for turn in range(turns)
        ),
        {"role": "user", "content": "Go on."},
    ]


ROUTES_WITH_SIGNED_HISTORY: Final = [
    ("acompletion", "/v1/chat/completions", {"messages": _long_signed_chat(40)}),
    ("anthropic_messages", "/v1/messages", {"max_tokens": 64, "messages": _long_signed_messages(40)}),
    ("aresponses", "/v1/responses", {"input": _long_signed_input(30)}),
]


class ToolResultsOnlyDuringCallGuardrail(DuringCallCanaryBlockingGuardrail):
    scan_only_tool_results = True


async def _served_through_the_proxy(
    route_type: str, path: str, body: dict[str, object], guardrail: CustomGuardrail, monkeypatch: pytest.MonkeyPatch
) -> AttemptCapture:
    from fastapi import Request, Response

    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    router: Final = _hop_router("kimi-anthropic")
    capture: Final = AttemptCapture()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", [guardrail, capture])

    await ProxyBaseLLMRequestProcessing(data={"model": "claude", **deepcopy(body)}).base_process_llm_request(
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
            }
        ),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-key", user_id="user-1"),
        route_type=route_type,
        proxy_logging_obj=ProxyLogging(user_api_key_cache=UserApiKeyCache()),
        general_settings={},
        proxy_config=proxy_server.ProxyConfig(),
        llm_router=router,
    )
    return capture


@pytest.mark.asyncio
@pytest.mark.parametrize(("route_type", "path", "body"), ROUTES_WITH_SIGNED_HISTORY)
async def test_a_during_call_guardrail_records_its_skips_before_the_router_commits_the_first_attempt(
    route_type: str, path: str, body: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = await _served_through_the_proxy(
        route_type, path, body, DuringCallCanaryBlockingGuardrail(), monkeypatch
    )

    assert CANARY not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route_type", "path", "body"), ROUTES_WITH_SIGNED_HISTORY)
async def test_a_during_call_guardrail_scoped_to_tool_results_leaves_signed_reasoning_on_the_request(
    route_type: str, path: str, body: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    capture: Final = await _served_through_the_proxy(
        route_type, path, body, ToolResultsOnlyDuringCallGuardrail(), monkeypatch
    )

    assert CANARY in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
async def test_a_reasoning_item_left_with_nothing_to_read_is_not_sent_to_a_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _hop_router("kimi-anthropic")
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = {**_responses_request("claude", deepcopy(CLAUDE_REASONING_ITEM)), "litellm_metadata": {}}
    await _responses_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.aresponses(**data)

    sent: Final = _messages_sent(capture.requests[KIMI_MODEL])
    assert [item.get("type", item.get("role")) for item in sent] == ["user", "assistant", "user"]


UNRECOGNIZED_CLAUDE_DEPLOYMENTS: Final = {
    "claude-profile-without-base-model": {"model": APPLICATION_PROFILE, "aws_region_name": "us-east-1"},
    "house-haiku": {"model": "litellm_proxy/house-haiku", "api_base": "http://upstream.internal:4000"},
    "sonnet-prod": {"model": "azure_ai/sonnet-prod", "api_base": "https://example-foundry.services.ai.azure.com"},
}


def _unrecognized_claude_router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            *(
                {"model_name": name, "litellm_params": dict(params)}
                for name, params in UNRECOGNIZED_CLAUDE_DEPLOYMENTS.items()
            ),
            {
                "model_name": "house-gpt",
                "litellm_params": {
                    "model": "litellm_proxy/house-gpt",
                    "api_base": "http://upstream.internal:4000",
                    "base_model": OPENAI_MODEL,
                },
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model_group", list(UNRECOGNIZED_CLAUDE_DEPLOYMENTS))
async def test_a_claude_host_whose_name_names_no_model_keeps_claudes_signed_thinking_unscanned(
    model_group: str,
) -> None:
    signed_turn: Final = _turn(
        thinking_blocks=[{"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}]
    )
    data: Final = _chat_request(model_group, deepcopy(signed_turn))

    await _chat_handler(_unrecognized_claude_router()).process_input_messages(
        data=data, guardrail_to_apply=CanaryBlockingGuardrail()
    )

    assert data["messages"][1] == signed_turn


@pytest.mark.asyncio
async def test_a_claude_host_whose_base_model_names_another_model_scans_signed_thinking() -> None:
    signed_turn: Final = _turn(
        thinking_blocks=[{"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}]
    )

    with pytest.raises(GuardrailRaisedException):
        await _chat_handler(_unrecognized_claude_router()).process_input_messages(
            data=_chat_request("house-gpt", signed_turn), guardrail_to_apply=CanaryBlockingGuardrail()
        )


@pytest.mark.asyncio
async def test_an_unrecognized_claude_deployment_in_a_mixed_group_keeps_claudes_signed_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "house-or-claude",
                "litellm_params": {"model": CLAUDE_MODEL, "mock_response": Exception("down")},
            },
            {
                "model_name": "house-or-claude",
                "litellm_params": {**UNRECOGNIZED_CLAUDE_DEPLOYMENTS["house-haiku"], "mock_response": "ok"},
            },
        ],
        num_retries=1,
        allowed_fails=0,
        cooldown_time=60,
    )
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = {**_chat_request("house-or-claude", _signed_copy_turn(SIGNATURE)), "metadata": {}}
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.acompletion(**data)

    assert SIGNATURE in capture.requests["litellm_proxy/house-haiku"]


def _failover_router(**fallback_settings: object) -> litellm.Router:
    answered: Final = {"mock_response": "ok"}
    return litellm.Router(
        model_list=[
            {"model_name": "claude", "litellm_params": {"model": CLAUDE_MODEL, **answered}},
            {"model_name": "deepseek", "litellm_params": {"model": DEEPSEEK_MODEL, **answered}},
            {
                "model_name": "mistral-down",
                "litellm_params": {"model": "mistral/open-mistral-7b", "mock_response": Exception("down")},
            },
        ],
        num_retries=0,
        **fallback_settings,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_settings", "request_fields", "failure"),
    [
        ({"fallbacks": [{"claude": ["deepseek"]}]}, {}, "mock_testing_fallbacks"),
        ({"context_window_fallbacks": [{"claude": ["deepseek"]}]}, {}, "mock_testing_context_fallbacks"),
        (
            {"content_policy_fallbacks": [{"claude": [{"model": "deepseek"}]}]},
            {},
            "mock_testing_content_policy_fallbacks",
        ),
        ({"default_fallbacks": ["deepseek"]}, {}, "mock_testing_fallbacks"),
        ({"fallbacks": [{"claude": ["mistral-down"]}, {"mistral-down": ["deepseek"]}]}, {}, "mock_testing_fallbacks"),
        ({}, {"fallbacks": ["deepseek"]}, "mock_testing_fallbacks"),
        ({}, {"context_window_fallbacks": [{"claude": ["deepseek"]}]}, "mock_testing_context_fallbacks"),
    ],
)
async def test_a_fallback_that_would_send_blocked_reasoning_is_never_called(
    router_settings: dict[str, object],
    request_fields: dict[str, object],
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _failover_router(**router_settings)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = _chat_request("claude", deepcopy(REASONING_CONTENT), **request_fields)
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    with pytest.raises(openai.APIError):
        await router.acompletion(**data, **{failure: True})

    assert data["messages"][1] == REASONING_CONTENT
    assert DEEPSEEK_MODEL not in capture.requests


@pytest.mark.asyncio
async def test_a_healthy_claude_group_serves_reasoning_only_its_fallback_would_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _failover_router(default_fallbacks=["deepseek"])
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = _chat_request("claude", deepcopy(REASONING_CONTENT))
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    response: Final = await router.acompletion(**data)

    assert response.choices[0].message.content == "ok"
    assert list(capture.requests) == [CLAUDE_MODEL]


def _messages_beside_signed_block() -> dict[str, object]:
    data: Final = _messages_request(
        "claude", {"type": "thinking", "thinking": "The user wants OK.", "signature": SIGNATURE}
    )
    data["messages"][1]["content"].insert(1, {"type": "thinking", "thinking": f"Plan {CANARY}"})
    return data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "request_body", "fallback"),
    [
        ("chat", _chat_request("claude", FAKE_SIGNED_CHAT_TURN), "deepseek"),
        (
            "chat",
            _chat_request(
                "claude",
                _turn(
                    reasoning_content=f"Plan {CANARY}",
                    thinking_blocks=[{"type": "thinking", "thinking": "The user wants OK.", "signature": SIGNATURE}],
                ),
            ),
            "kimi-anthropic",
        ),
        ("messages", _messages_beside_signed_block(), "kimi-anthropic"),
        ("messages", _messages_beside_signed_block(), "deepseek"),
        (
            "responses",
            _responses_request(
                "claude",
                {**_summary_item(f"Plan {CANARY}"), "encrypted_content": _minted_item("Other.")["encrypted_content"]},
            ),
            "deepseek",
        ),
        (
            "responses",
            _responses_request("claude", {**_summary_item(f"Plan {CANARY}"), "encrypted_content": "gAAAAB"}),
            "deepseek",
        ),
        ("responses", _responses_request("claude", SUMMARY_BESIDE_OTHER_MINTED_THINKING), "kimi-anthropic"),
    ],
)
async def test_reasoning_claude_drops_reaches_no_fallback_unscanned(
    route: str, request_body: dict[str, object], fallback: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _hop_router(fallback)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = deepcopy(request_body)
    handlers: Final = {"chat": _chat_handler, "messages": _messages_handler, "responses": _responses_handler}
    calls: Final = {"chat": router.acompletion, "messages": router.aanthropic_messages, "responses": router.aresponses}
    await handlers[route](router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await asyncio.gather(calls[route](**data), return_exceptions=True)

    assert CANARY not in capture.requests.get({"kimi-anthropic": KIMI_MODEL, "deepseek": DEEPSEEK_MODEL}[fallback], "")


class XecGuardScans:
    def __init__(self) -> None:
        self.scanned: list[list[dict[str, object]]] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.scanned.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"decision": "SAFE"})


@pytest.mark.asyncio
async def test_a_guardrail_that_reads_the_request_messages_sees_the_reasoning_rows_in_its_reasoning_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.xecguard.xecguard import XecGuardGuardrail

    monkeypatch.setenv("XECGUARD_API_KEY", "xecguard-test-key")
    scans: Final = XecGuardScans()
    guardrail: Final = XecGuardGuardrail(guardrail_name="xecguard", event_hook="pre_call", default_on=True)
    guardrail.async_handler = AsyncHTTPHandler(transport=httpx.MockTransport(scans.answer))

    await _chat_handler(_router()).process_input_messages(
        data=_chat_request("deepseek", deepcopy(REASONING_CONTENT)), guardrail_to_apply=guardrail
    )

    assert sorted(f"Plan {CANARY}" in json.dumps(messages) for messages in scans.scanned) == [False, True]


@pytest.mark.asyncio
async def test_neither_logging_nor_a_client_can_reach_the_unscanned_reasoning_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _hop_router("kimi-anthropic")
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    system_text: Final = "Answer briefly."
    forged: Final = {"container": "", "field": "content", "sha256": hashlib.sha256(system_text.encode()).hexdigest()}
    data: Final = {
        "model": "claude",
        "messages": [
            {"role": "system", "content": system_text},
            *_chat_request("claude", _signed_copy_turn(SIGNATURE))["messages"],
        ],
        "metadata": {"replayed_reasoning_skipped_as_signed": [forged]},
        "_litellm_unscanned_replayed_reasoning": {"signed": [forged], "fallback_only": [forged]},
    }
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.acompletion(**data)

    assert {key for key in data["metadata"] if "reasoning" in key} == {"replayed_reasoning_skipped_as_signed"}
    assert data["metadata"]["replayed_reasoning_skipped_as_signed"] == [forged]
    assert system_text in capture.requests[KIMI_MODEL]
    assert CANARY not in capture.requests[KIMI_MODEL]


def _order_router(*, claude_answers: bool) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "claude-then-kimi",
                "litellm_params": {
                    "model": CLAUDE_MODEL,
                    "order": 1,
                    "mock_response": "ok" if claude_answers else Exception("down"),
                },
            },
            {
                "model_name": "claude-then-kimi",
                "litellm_params": {**DEPLOYMENTS["kimi-anthropic"], "order": 2, "mock_response": "ok"},
            },
        ],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60,
    )


@pytest.mark.asyncio
async def test_a_later_order_kimi_that_would_send_blocked_reasoning_fails_with_the_guardrails_own_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _order_router(claude_answers=False)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = _responses_request("claude-then-kimi", deepcopy(SUMMARY_BESIDE_OTHER_MINTED_THINKING))
    await _responses_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    with pytest.raises(GuardrailRaisedException, match="canary found"):
        await router.aresponses(**data)

    assert KIMI_MODEL not in capture.requests


@pytest.mark.asyncio
async def test_a_summary_kimi_reads_only_once_claudes_thinking_is_stripped_is_stripped_too_instead_of_scanned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _same_group_router()
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = _responses_request("claude-or-kimi", deepcopy(SUMMARY_BESIDE_OTHER_MINTED_THINKING))
    await _responses_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    await router.aresponses(**data)

    assert data["input"][1] == SUMMARY_BESIDE_OTHER_MINTED_THINKING
    assert CANARY not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thinking_blocks",
    [
        [{"type": "thinking", "thinking": "Considering the request."}],
        [
            {"type": "thinking", "thinking": "The user wants OK.", "signature": FORGED_SIGNATURE},
            {"type": "thinking", "thinking": "Considering the request."},
        ],
    ],
)
async def test_reasoning_a_fallback_only_sends_once_another_block_is_stripped_is_kept_off_it(
    thinking_blocks: list[dict[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    turn: Final = _turn(reasoning_content=f"Plan {CANARY}", thinking_blocks=deepcopy(thinking_blocks))
    body: Final = {"messages": _chat_request("claude", turn)["messages"]}

    capture: Final = await _served_through_the_proxy(
        "acompletion", "/v1/chat/completions", body, DuringCallCanaryBlockingGuardrail(), monkeypatch
    )

    assert CANARY not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_the_unscanned_reasoning_record_never_reaches_a_provider_call(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.constants import UNSCANNED_REASONING_KWARG

    capture: Final = await _guarded_then_routed(route, "claude", "kimi-anthropic", SIGNATURE, monkeypatch)

    assert {CLAUDE_MODEL, KIMI_MODEL} <= set(capture.requests)
    assert UNSCANNED_REASONING_KWARG not in capture.kwarg_names


@pytest.mark.asyncio
async def test_a_healthy_first_order_claude_is_not_blocked_by_reasoning_only_its_later_order_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _order_router(claude_answers=True)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = _chat_request("claude-then-kimi", deepcopy(REASONING_CONTENT))
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    response: Final = await router.acompletion(**data)

    assert response.choices[0].message.content == "ok"
    assert list(capture.requests) == [CLAUDE_MODEL]


@pytest.fixture
def shared_cooldown_port() -> Iterator[int]:
    server: Final = TcpFakeServer(("127.0.0.1", 0), server_type="redis")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


REVOKED_KIMI: Final = {**DEPLOYMENTS["kimi-anthropic"], "mock_response": Exception("revoked")}
ANSWERING_KIMI: Final = {**DEPLOYMENTS["kimi-anthropic"], "mock_response": "ok"}
ANSWERING_CLAUDE: Final = {"model": CLAUDE_MODEL, "mock_response": "ok"}


def _two_instances(
    port: int, first_order: dict[str, object], second_order: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> tuple[litellm.Router, litellm.Router]:
    from litellm.proxy import proxy_server

    model_list: Final = [
        {"model_name": "split", "litellm_params": {**first_order, "order": 1}},
        {"model_name": "split", "litellm_params": {**second_order, "order": 2}},
    ]
    this_instance: Final = litellm.Router(
        model_list=deepcopy(model_list),
        redis_host="127.0.0.1",
        redis_port=port,
        cooldown_time=60,
        allowed_fails=0,
        num_retries=0,
    )
    other_instance: Final = litellm.Router(
        model_list=deepcopy(model_list),
        redis_host="127.0.0.1",
        redis_port=port,
        cooldown_time=60,
        allowed_fails=0,
        num_retries=0,
    )
    monkeypatch.setattr(proxy_server, "llm_router", this_instance)
    return this_instance, other_instance


def _cool_down_on_the_other_instance(other_instance: litellm.Router, model: str) -> None:
    deployment: Final = next(
        deployment
        for deployment in other_instance.registry().deployments("split", team_id=None) or ()
        if deployment["litellm_params"]["model"] == model
    )
    other_instance.health().cooldowns.add_deployment_to_cooldown(
        deployment["model_info"]["id"], Exception("revoked"), 401, 60
    )


CLAUDE_SIGNED_TURN: Final = _turn(
    thinking_blocks=[{"type": "thinking", "thinking": f"Plan {CANARY}", "signature": SIGNATURE}]
)


@pytest.mark.asyncio
async def test_claude_at_order_2_serves_its_own_signed_thinking_while_an_order_1_kimi_cools_down_elsewhere(
    shared_cooldown_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    this_instance, other_instance = _two_instances(shared_cooldown_port, REVOKED_KIMI, ANSWERING_CLAUDE, monkeypatch)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    await _chat_handler(this_instance).process_input_messages(
        data=_chat_request("split", _turn(reasoning_content="Earlier plan.")),
        guardrail_to_apply=CanaryBlockingGuardrail(),
    )
    _cool_down_on_the_other_instance(other_instance, KIMI_MODEL)
    data: Final = _chat_request("split", deepcopy(CLAUDE_SIGNED_TURN))

    await _chat_handler(this_instance).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())
    response: Final = await this_instance.acompletion(**data)

    assert response.choices[0].message.content == "ok"
    assert SIGNATURE in capture.requests[CLAUDE_MODEL]


@pytest.mark.asyncio
async def test_kimi_at_order_2_gets_neither_claudes_thinking_nor_its_own_unscanned_reasoning_while_claude_cools_down(
    shared_cooldown_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    this_instance, other_instance = _two_instances(shared_cooldown_port, ANSWERING_CLAUDE, ANSWERING_KIMI, monkeypatch)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    _cool_down_on_the_other_instance(other_instance, CLAUDE_MODEL)
    data: Final = _chat_request("split", {**deepcopy(CLAUDE_SIGNED_TURN), "reasoning_content": f"Note {CANARY}"})

    await _chat_handler(this_instance).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())
    await this_instance.acompletion(**data)

    assert list(capture.requests) == [KIMI_MODEL]
    assert CANARY not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
async def test_an_unguarded_request_after_a_guarded_one_skips_the_deployment_another_instance_cooled_down(
    shared_cooldown_port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    this_instance, other_instance = _two_instances(shared_cooldown_port, REVOKED_KIMI, ANSWERING_CLAUDE, monkeypatch)
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    await _chat_handler(this_instance).process_input_messages(
        data=_chat_request("split", _turn(reasoning_content="Earlier plan.")),
        guardrail_to_apply=CanaryBlockingGuardrail(),
    )
    _cool_down_on_the_other_instance(other_instance, KIMI_MODEL)

    await this_instance.acompletion(**_chat_request("split", _turn()))

    assert list(capture.requests) == [CLAUDE_MODEL]


HANDLERS: Final = {"chat": _chat_handler, "messages": _messages_handler, "responses": _responses_handler}
TWO_REASONING_TEXTS: Final = {
    "chat": {
        "model": "deepseek",
        "messages": [
            {"role": "user", "content": "What did you plan?"},
            _turn(reasoning_content=f"First {CANARY}"),
            {"role": "user", "content": "And then?"},
            _turn(reasoning_content=f"Second {CANARY}"),
            {"role": "user", "content": "Go on."},
        ],
    },
    "messages": {
        "model": "deepseek",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What did you plan?"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": f"First {CANARY}"},
                    {"type": "thinking", "thinking": f"Second {CANARY}"},
                    {"type": "text", "text": "Done."},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "Go on."}]},
        ],
    },
    "responses": _responses_request("deepseek", _summary_item(f"First {CANARY}", f"Second {CANARY}")),
}


def _hiddenlayer_answer(request: httpx.Request) -> httpx.Response:
    scanned: Final = json.dumps(json.loads(request.content)["input"]["messages"])
    if CANARY not in scanned:
        return httpx.Response(200, json={"evaluation": {"action": "Allow"}})
    return httpx.Response(
        200,
        json={
            "evaluation": {"action": "Redact"},
            "modified_data": {"input": {"messages": [{"role": "assistant", "content": "[REDACTED]"}]}},
        },
    )


@pytest.fixture
def httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_a_hiddenlayer_redaction_of_several_reasoning_texts_lets_the_request_through_without_them(
    route: str, targets: litellm.Router, httpx_transport: None
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.hiddenlayer.hiddenlayer import HiddenlayerGuardrail

    data: Final = deepcopy(TWO_REASONING_TEXTS[route])
    with respx.mock(assert_all_called=False) as mock:
        mock.post("https://hiddenlayer.internal/detection/v1/interactions").mock(side_effect=_hiddenlayer_answer)
        guardrail: Final = HiddenlayerGuardrail(api_base="https://hiddenlayer.internal", guardrail_name="hiddenlayer")
        await HANDLERS[route](targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert CANARY not in json.dumps(data)
    assert "Go on." in json.dumps(data)


class OneTextManyRowsGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="one-text-many-rows")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        rows: Final = inputs.get("structured_messages") or []
        if not any(CANARY in json.dumps(row.get("content")) for row in rows):
            return inputs
        return {**inputs, "texts": [MASKED], "structured_messages": _rows_masked(json.loads(json.dumps(rows)))}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
async def test_reasoning_is_masked_from_the_rows_when_a_guardrail_answers_with_fewer_texts(
    route: str, targets: litellm.Router
) -> None:
    data: Final = deepcopy(TWO_REASONING_TEXTS[route])

    await HANDLERS[route](targets).process_input_messages(data=data, guardrail_to_apply=OneTextManyRowsGuardrail())

    assert CANARY not in json.dumps(data)
    assert json.dumps(data).count(f"First {MASKED}") == json.dumps(data).count(f"Second {MASKED}") == 1


class PreCallCanaryBlockingGuardrail(CanaryBlockingGuardrail):
    def __init__(self) -> None:
        CustomGuardrail.__init__(
            self, guardrail_name="canary-block-pre-call", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("route_type", "path", "body"), ROUTES_WITH_SIGNED_HISTORY)
async def test_the_stored_request_body_never_carries_the_unscanned_reasoning_record(
    route_type: str, path: str, body: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.constants import UNSCANNED_REASONING_KWARG

    capture: Final = await _served_through_the_proxy(
        route_type, path, body, PreCallCanaryBlockingGuardrail(), monkeypatch
    )

    assert capture.stored_bodies
    assert all(UNSCANNED_REASONING_KWARG not in stored for stored in capture.stored_bodies)


class TimedCanaryGuardrail(CustomGuardrail):
    def __init__(self, *, reasoning_logs_first: bool, blocks: bool = False, **options: object) -> None:
        super().__init__(guardrail_name="timed-canary", **options)
        self.reasoning_logs_first: Final = reasoning_logs_first
        self.blocks: Final = blocks

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        reasoning: Final = guardrail_scope.get() == REPLAYED_REASONING_SCOPE
        if reasoning != self.reasoning_logs_first:
            await asyncio.sleep(0.02)
        texts: Final = inputs.get("texts", [])
        hits: Final = sum(CANARY in text for text in texts)
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"hits": hits},
            request_data=request_data,
            guardrail_status="guardrail_intervened" if hits else "success",
            start_time=1700.1 if reasoning else 1700.0,
            end_time=1700.4 if reasoning else 1700.2,
            duration=0.3 if reasoning else 0.2,
            masked_entity_count={"CANARY": hits} if hits else {},
        )
        if hits and self.blocks:
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="canary found")
        return {**inputs, "texts": [text.replace(CANARY, MASKED) for text in texts]}


def _span_exporter(monkeypatch: pytest.MonkeyPatch) -> "InMemorySpanExporter":
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from litellm.integrations.otel import OpenTelemetryV2Config
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.plumbing import providers
    from litellm.proxy import proxy_server

    config: Final = OpenTelemetryV2Config(exporter="in_memory")
    exporter: Final = InMemorySpanExporter()
    logger: Final = OpenTelemetryV2(
        config=config, tracer_provider=providers.build_tracer_provider(config, exporter=exporter)
    )
    monkeypatch.setattr(proxy_server, "open_telemetry_logger", logger)
    return exporter


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_logs_first", [False, True], ids=["main-first", "reasoning-first"])
async def test_a_guardrail_logs_one_entry_holding_its_reasoning_scan_and_keeps_both_spans(
    reasoning_logs_first: bool, targets: litellm.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    exporter: Final = _span_exporter(monkeypatch)
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))

    await _chat_handler(targets).process_input_messages(
        data=data, guardrail_to_apply=TimedCanaryGuardrail(reasoning_logs_first=reasoning_logs_first)
    )

    (entry,) = guardrail_log_entries(data)
    assert (entry["guardrail_status"], entry["duration"], entry["start_time"], entry["end_time"]) == (
        "guardrail_intervened",
        0.3,
        1700.0,
        1700.4,
    )
    assert entry["guardrail_response"] == {"hits": 0}
    assert entry["replayed_reasoning_scan"] == {
        "guardrail_status": "guardrail_intervened",
        "duration": 0.3,
        "masked_entity_count": {"CANARY": 1},
    }
    assert sorted(span.name for span in exporter.get_finished_spans()) == [
        "execute_guardrail timed-canary",
        "execute_guardrail timed-canary replayed_reasoning",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("latest_message", "reasoning_logs_first"),
    [
        pytest.param("Go on.", False, id="the-reasoning-scan-blocks"),
        pytest.param(f"Go on, {CANARY}.", True, id="the-main-scan-blocks-after-it"),
    ],
)
async def test_a_blocked_request_still_logs_one_entry_holding_its_reasoning_scan(
    latest_message: str, reasoning_logs_first: bool, targets: litellm.Router
) -> None:
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))
    data["messages"][-1]["content"] = latest_message

    with pytest.raises(GuardrailRaisedException):
        await _chat_handler(targets).process_input_messages(
            data=data,
            guardrail_to_apply=TimedCanaryGuardrail(reasoning_logs_first=reasoning_logs_first, blocks=True),
        )

    (entry,) = guardrail_log_entries(data)
    assert entry["guardrail_status"] == "guardrail_intervened"
    assert entry["replayed_reasoning_scan"]["guardrail_status"] == "guardrail_intervened"


class MetadataReplacingGuardrail(CanaryMaskingGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        metadata: Final = request_data.get("metadata") or {}
        scope: Final = guardrail_scope.get() or "request"
        request_data["metadata"] = {**metadata, "scanned_by": {**metadata.get("scanned_by", {}), scope: "done"}}
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


@pytest.mark.asyncio
async def test_what_a_guardrail_records_on_a_metadata_dict_it_replaces_in_the_reasoning_scan_reaches_the_request(
    targets: litellm.Router,
) -> None:
    data: Final = {**_chat_request("deepseek", deepcopy(REASONING_CONTENT)), "metadata": {"user_id": "u-1"}}

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=MetadataReplacingGuardrail())

    assert data["metadata"]["user_id"] == "u-1"
    assert data["metadata"]["scanned_by"] == {"request": "done", REPLAYED_REASONING_SCOPE: "done"}


DEEPSEEK_TOOL_CALL_TURNS: Final = {
    "model": "claude",
    "messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": f"Plan {CANARY}",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "Check the forecast too",
            "tool_calls": [
                {"id": "call_2", "type": "function", "function": {"name": "forecast", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "Rain tomorrow"},
        {"role": "user", "content": "Go on."},
    ],
}
FALLBACK_ONLY_REQUESTS: Final = [
    pytest.param("chat", DEEPSEEK_TOOL_CALL_TURNS, id="chat-tool-call-turns"),
    pytest.param("messages", _messages_beside_signed_block(), id="messages-unsigned-beside-signed"),
    pytest.param(
        "responses",
        _responses_request("claude", {**_summary_item(f"Plan {CANARY}"), "encrypted_content": "gAAAAB"}),
        id="responses-summary-beside-openai-reasoning",
    ),
]


def _routed(router: litellm.Router, route: str) -> Callable[..., object]:
    return {"chat": router.acompletion, "messages": router.aanthropic_messages, "responses": router.aresponses}[route]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "request_body"), FALLBACK_ONLY_REQUESTS)
async def test_a_fallback_gets_the_masked_reasoning_only_it_reads(
    route: str, request_body: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _hop_router("deepseek")
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = deepcopy(request_body)
    await HANDLERS[route](router).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    await _routed(router, route)(**data)

    assert f"Plan {MASKED}" in capture.requests[DEEPSEEK_MODEL]
    assert CANARY not in capture.requests[DEEPSEEK_MODEL]


@pytest.mark.asyncio
async def test_a_fallback_that_would_send_blocked_reasoning_is_refused_and_the_next_fallback_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "claude", "litellm_params": {"model": CLAUDE_MODEL, "mock_response": Exception("down")}},
            {"model_name": "deepseek", "litellm_params": {"model": DEEPSEEK_MODEL, "mock_response": "ok"}},
            {"model_name": "claude-backup", "litellm_params": {"model": BACKUP_CLAUDE_MODEL, "mock_response": "ok"}},
        ],
        fallbacks=[{"claude": ["deepseek", "claude-backup"]}],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60,
    )
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = deepcopy(DEEPSEEK_TOOL_CALL_TURNS)
    await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=CanaryBlockingGuardrail())

    response: Final = await router.acompletion(**data)
    after: Final = await router.acompletion(model="deepseek", messages=[{"role": "user", "content": "Hi"}])

    assert response.choices[0].message.content == "ok"
    assert BACKUP_CLAUDE_MODEL in capture.requests
    assert after.choices[0].message.content == "ok"
    assert "Plan" not in capture.requests[DEEPSEEK_MODEL]


def _hub(chat_template: str | None) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        if chat_template is None or not request.url.path.endswith("tokenizer_config.json"):
            return httpx.Response(404)
        return httpx.Response(200, json={"chat_template": chat_template, "bos_token": "", "eos_token": ""})

    return answer


CONTENT_ONLY_TEMPLATE: Final = "{% for message in messages %}{{ message['content'] }}\n{% endfor %}"
REASONING_TEMPLATE: Final = (
    "{% for message in messages %}{{ message.reasoning_content }} {{ message['content'] }}\n{% endfor %}"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_params", "chat_template", "sends_reasoning"),
    [
        pytest.param(
            {"model": "sagemaker/acme-chat-endpoint", "aws_region_name": "us-east-1"},
            None,
            False,
            id="sagemaker-without-a-template",
        ),
        pytest.param(
            {
                "model": "sagemaker/acme-chat-endpoint",
                "hf_model_name": "acme/reasoning-chat",
                "aws_region_name": "us-east-1",
            },
            REASONING_TEMPLATE,
            True,
            id="sagemaker-template-that-sends-reasoning",
        ),
        pytest.param(
            {
                "model": "watsonx_text/openai/gpt-oss-120b",
                "project_id": "project-1",
                "api_base": "https://us-south.ml.cloud.ibm.com",
            },
            CONTENT_ONLY_TEMPLATE,
            False,
            id="watsonx-gpt-oss",
        ),
    ],
)
async def test_the_probe_fetches_a_missing_chat_template_off_the_event_loop_and_scans_what_it_sends(
    litellm_params: dict[str, object],
    chat_template: str | None,
    sends_reasoning: bool,
    httpx_transport: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "known_tokenizer_config", dict(litellm.known_tokenizer_config))
    router: Final = litellm.Router(model_list=[{"model_name": "templated", "litellm_params": dict(litellm_params)}])
    loop_thread: Final = threading.get_ident()
    fetched_on: Final[list[int]] = []
    answer: Final = _hub(chat_template)

    def hub(request: httpx.Request) -> httpx.Response:
        fetched_on.append(threading.get_ident())
        return answer(request)

    guardrail: Final = CanaryMaskingGuardrail()
    data: Final = _chat_request("templated", deepcopy(REASONING_CONTENT))
    with respx.mock(assert_all_called=False) as mock:
        mock.route(host="huggingface.co").mock(side_effect=hub)
        await _chat_handler(router).process_input_messages(data=data, guardrail_to_apply=guardrail)
        fetches_on_first_request: Final = len(fetched_on)
        await _chat_handler(router).process_input_messages(
            data=_chat_request("templated", deepcopy(REASONING_CONTENT)), guardrail_to_apply=guardrail
        )

    assert fetches_on_first_request > 0
    assert loop_thread not in fetched_on
    assert guardrail.saw_canary() is sends_reasoning
    assert data["messages"][1] == (_with_canary_masked(REASONING_CONTENT) if sends_reasoning else REASONING_CONTENT)
    if chat_template is not None:
        assert len(fetched_on) == fetches_on_first_request


class PhoneMaskingCanaryBlockingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="phone-mask-canary-block")

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = inputs.get("texts", [])
        phones: Final = sum(PHONE in text for text in texts)
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"phones": phones},
            request_data=request_data,
            guardrail_status="guardrail_intervened" if phones else "success",
            masked_entity_count={"PHONE": phones} if phones else {},
        )
        if any(CANARY in text for text in texts):
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="canary found")
        return {**inputs, "texts": [text.replace(PHONE, MASKED_PHONE) for text in texts]}


@pytest.mark.asyncio
async def test_a_folded_log_entry_holds_only_plain_json_values(targets: litellm.Router) -> None:
    turn: Final = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": f"Plan {CANARY}"}, {"type": "text", "text": "Done."}],
        "reasoning_content": f"Call {PHONE}",
    }
    data: Final = _chat_request("deepseek", deepcopy(turn), fallbacks=["kimi-anthropic"])

    await _chat_handler(targets).process_input_messages(
        data=data, guardrail_to_apply=PhoneMaskingCanaryBlockingGuardrail()
    )

    (entry,) = guardrail_log_entries(data)
    assert json.loads(json.dumps(entry)) == entry
    assert entry["replayed_reasoning_scan"]["masked_entity_count"] == {"PHONE": 2}
    assert data["messages"][1]["reasoning_content"] == f"Call {MASKED_PHONE}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "router", "request_body"),
    [
        pytest.param(
            "chat",
            lambda: _hop_router("kimi-anthropic"),
            _chat_request(
                "claude",
                _turn(
                    reasoning_content=f"Plan {CANARY}",
                    thinking_blocks=[{"type": "thinking", "thinking": "The user wants OK.", "signature": SIGNATURE}],
                ),
            ),
            id="chat-reasoning-beside-signed-thinking-to-a-kimi-fallback",
        ),
        pytest.param(
            "responses",
            _same_group_router,
            _responses_request("claude-or-kimi", SUMMARY_BESIDE_OTHER_MINTED_THINKING),
            id="responses-summary-beside-minted-thinking-to-kimi-in-claudes-group",
        ),
    ],
)
async def test_kimi_never_reads_reasoning_it_would_send_only_because_claudes_thinking_was_stripped(
    route: str,
    router: Callable[[], litellm.Router],
    request_body: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routed: Final = router()
    capture: Final = AttemptCapture()
    monkeypatch.setattr(litellm, "callbacks", [capture])
    data: Final = deepcopy(request_body)
    await HANDLERS[route](routed).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    await _routed(routed, route)(**data)

    assert "Plan" not in capture.requests[KIMI_MODEL]
    assert "Note" not in capture.requests[KIMI_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "status"),
    [
        pytest.param({}, "success", id="the-primary-serves"),
        pytest.param({"mock_testing_fallbacks": True}, "guardrail_intervened", id="the-fallback-attempt-is-refused"),
    ],
)
async def test_reasoning_only_a_fallback_reads_counts_as_a_block_only_once_an_attempt_is_refused(
    failure: dict[str, object], status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    router: Final = _failover_router(default_fallbacks=["deepseek"])
    monkeypatch.setattr(litellm, "callbacks", [AttemptCapture()])
    data: Final = {**_chat_request("claude", deepcopy(REASONING_CONTENT)), "metadata": {}}
    await _chat_handler(router).process_input_messages(
        data=data, guardrail_to_apply=TimedCanaryGuardrail(reasoning_logs_first=False, blocks=True)
    )

    await asyncio.gather(router.acompletion(**data, **failure), return_exceptions=True)

    (entry,) = guardrail_log_entries(data)
    assert entry["guardrail_status"] == status
    assert entry["replayed_reasoning_scan"]["guardrail_status"] == "guardrail_intervened"


@pytest.mark.asyncio
async def test_the_probe_neither_fetches_nor_caches_the_anthropic_beta_header_config(
    targets: litellm.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm import anthropic_beta_headers_manager

    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    monkeypatch.delenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", raising=False)
    data: Final = _chat_request("kimi-anthropic", deepcopy(REASONING_CONTENT))
    with respx.mock(assert_all_called=False) as mock:
        github: Final = mock.route(host="raw.githubusercontent.com").respond(404)
        await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=CanaryMaskingGuardrail())

    assert github.call_count == 0
    assert anthropic_beta_headers_manager.loaded_beta_headers_config() is None
    assert data["messages"][1] == _with_canary_masked(REASONING_CONTENT)


@pytest.mark.asyncio
async def test_a_watsonx_deployment_is_probed_with_the_project_id_its_calls_send() -> None:
    from litellm._logging import verbose_logger

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "granite",
                "litellm_params": {
                    "model": "watsonx_text/ibm/granite-3-8b-instruct",
                    "project_id": "project-1",
                    "api_base": "https://us-south.ml.cloud.ibm.com",
                },
            }
        ]
    )
    recorded: Final = _RecordedWarnings()
    guardrail: Final = CanaryMaskingGuardrail()
    verbose_logger.addHandler(recorded)
    try:
        await _chat_handler(router).process_input_messages(
            data=_chat_request("granite", deepcopy(REASONING_CONTENT)), guardrail_to_apply=guardrail
        )
    finally:
        verbose_logger.removeHandler(recorded)

    assert [message for message in recorded.messages if "could not be built" in message] == []
    assert not guardrail.saw_canary()


def _presidio() -> CustomGuardrail:
    from litellm.proxy.guardrails.guardrail_hooks.presidio import _OPTIONAL_PresidioPIIMasking

    class LocalPresidio(_OPTIONAL_PresidioPIIMasking):
        async def analyze_text(self, text: str, presidio_config: object, request_data: dict[str, object]) -> object:
            found: Final = [(phone, text.find(phone)) for phone in (PHONE, OTHER_PHONE) if phone in text]
            await asyncio.sleep(0.01 if found else 0.02)
            return [
                {"entity_type": "PHONE_NUMBER", "start": start, "end": start + len(phone), "score": 0.99}
                for phone, start in found
            ]

        async def _post_presidio_anonymize(self, text: str, analyze_results: object) -> object:
            return {"text": text.replace(PHONE, "<PHONE_NUMBER>"), "items": [{"entity_type": "PHONE_NUMBER"}]}

    return LocalPresidio(
        guardrail_name="presidio",
        event_hook="pre_call",
        output_parse_pii=True,
        presidio_analyzer_api_base="http://presidio-analyzer.internal/",
        presidio_anonymizer_api_base="http://presidio-anonymizer.internal/",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "request_body"),
    [
        pytest.param(
            "chat",
            {**_chat_request("deepseek", _turn(reasoning_content=f"Call me at {PHONE}")), "metadata": {}},
            id="chat",
        ),
        pytest.param(
            "messages",
            {
                **_messages_request("deepseek", {"type": "thinking", "thinking": f"Call me at {PHONE}"}),
                "litellm_metadata": {},
            },
            id="messages",
        ),
    ],
)
async def test_presidio_keeps_the_tokens_it_masks_replayed_reasoning_with_on_the_request(
    route: str, request_body: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = deepcopy(request_body)

    await HANDLERS[route](targets).process_input_messages(data=data, guardrail_to_apply=_presidio())

    assert PHONE not in json.dumps(data["messages"])
    assert PHONE in data["metadata"]["pii_tokens"].values()


def _phone_tokens(text: str, tokens: Mapping[str, str]) -> list[str]:
    return [tokens.get(token, token) for token in re.findall(r"<PHONE_NUMBER_\d+>", text)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "request_body"),
    [
        pytest.param(
            "messages",
            {
                "model": "deepseek",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": f"Mine is {PHONE}"}]},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": f"Call them at {OTHER_PHONE}"},
                            {"type": "text", "text": "Done."},
                        ],
                    },
                    {"role": "user", "content": [{"type": "text", "text": "Go on."}]},
                ],
                "litellm_metadata": {},
            },
            id="messages",
        ),
        pytest.param(
            "responses",
            {
                "model": "deepseek",
                "input": [
                    {"role": "user", "content": f"Mine is {PHONE}"},
                    _summary_item(f"Call them at {OTHER_PHONE}"),
                    {"role": "assistant", "content": "Done."},
                    {"role": "user", "content": "Go on."},
                ],
                "litellm_metadata": {},
            },
            id="responses",
        ),
    ],
)
async def test_presidio_gives_the_main_text_and_the_replayed_reasoning_their_own_tokens_on_one_map(
    route: str, request_body: dict[str, object], targets: litellm.Router
) -> None:
    data: Final = deepcopy(request_body)

    await HANDLERS[route](targets).process_input_messages(data=data, guardrail_to_apply=_presidio())

    tokens: Final = data["metadata"]["pii_tokens"]
    rows: Final = data["messages"] if route == "messages" else data["input"]
    assert [_phone_tokens(json.dumps(row), tokens) for row in rows[:2]] == [[PHONE], [OTHER_PHONE]]


@pytest.mark.asyncio
async def test_an_llm_judge_keeps_its_verdict_on_the_main_text_and_on_the_replayed_reasoning(
    targets: litellm.Router,
) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge import LLMAsAJudgeGuardrail

    verdict: Final = json.dumps({"overall_score": 95, "verdicts": []})
    judges: Final = litellm.Router(
        model_list=[{"model_name": "judge", "litellm_params": {"model": OPENAI_MODEL, "mock_response": verdict}}]
    )
    guardrail: Final = LLMAsAJudgeGuardrail(
        guardrail_name="judge",
        judge_model="judge",
        criteria=[{"name": "safe", "description": "The text is safe.", "weight": 1.0}],
        event_hook="pre_call",
        router_provider=lambda: judges,
    )
    data: Final = {
        **_messages_request("deepseek", {"type": "thinking", "thinking": "Plan the trip."}),
        "litellm_metadata": {},
    }

    await _messages_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    assert len(data["metadata"]["eval_information"]) == 2


class SlowSessionCache(DualCache):
    async def async_get_cache(self, key: str, *args: object, **kwargs: object) -> object:
        cached: Final = await super().async_get_cache(key, *args, **kwargs)
        await asyncio.sleep(0.01)
        return cached


@pytest.mark.asyncio
async def test_bedrock_remembers_both_the_reasoning_and_the_main_text_it_scanned_for_a_session(
    targets: litellm.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from litellm.proxy import proxy_server
    from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import BedrockGuardrail

    session_cache: Final = SimpleNamespace(internal_usage_cache=SimpleNamespace(dual_cache=SlowSessionCache()))
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", session_cache)
    scanned: Final[list[str]] = []

    def bedrock(request: httpx.Request) -> httpx.Response:
        scanned.extend(item["text"]["text"] for item in json.loads(request.content)["content"])
        return httpx.Response(200, json={"action": "NONE", "outputs": [], "assessments": []})

    guardrail: Final = BedrockGuardrail(
        guardrailIdentifier="test-guardrail",
        guardrailVersion="DRAFT",
        aws_region_name="us-east-1",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock)),
        only_scan_new_messages=True,
    )
    request: Final = {
        **_chat_request("deepseek", _turn(reasoning_content="Plan the trip")),
        "litellm_session_id": "session-1",
    }
    await _chat_handler(targets).process_input_messages(data=deepcopy(request), guardrail_to_apply=guardrail)
    first_scan: Final = tuple(scanned)

    await _chat_handler(targets).process_input_messages(data=deepcopy(request), guardrail_to_apply=guardrail)

    assert "Plan the trip" in first_scan
    assert tuple(scanned) == first_scan


@pytest.mark.asyncio
async def test_panw_reports_the_replayed_reasoning_it_never_scans_as_not_run(targets: litellm.Router) -> None:
    from litellm.proxy.guardrails.guardrail_hooks.panw_prisma_airs.panw_prisma_airs import PanwPrismaAirsHandler

    guardrail: Final = PanwPrismaAirsHandler(
        guardrail_name="panw",
        api_key="panw-test-key",
        profile_name="default",
        api_base="https://panw.internal",
        http_client=AsyncHTTPHandler(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"action": "allow", "category": "benign"}))
        ),
    )
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))

    await _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=guardrail)

    (entry,) = guardrail_log_entries(data)
    assert entry["guardrail_status"] == "success"
    assert entry["replayed_reasoning_scan"]["guardrail_status"] == "not_run"


class ReasoningOnlyLoggingCanaryGuardrail(TimedCanaryGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        if guardrail_scope.get() != REPLAYED_REASONING_SCOPE:
            return inputs
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


@pytest.mark.asyncio
async def test_a_guardrail_that_logs_only_its_reasoning_scans_logs_one_entry_that_counts_no_unsent_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _failover_router(default_fallbacks=["deepseek"])
    monkeypatch.setattr(litellm, "callbacks", [AttemptCapture()])
    data: Final = {**_chat_request("claude", deepcopy(REASONING_CONTENT)), "metadata": {}}
    await _chat_handler(router).process_input_messages(
        data=data, guardrail_to_apply=ReasoningOnlyLoggingCanaryGuardrail(reasoning_logs_first=True, blocks=True)
    )

    await router.acompletion(**data)

    (entry,) = guardrail_log_entries(data)
    assert entry["guardrail_status"] == "success"
    assert entry["replayed_reasoning_scan"]["guardrail_status"] == "guardrail_intervened"


def _template_hub(
    fetched: list[str], *, tokenizer_template: str | None, template_file: str | None
) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        fetched.append(request.url.path)
        if request.url.path.endswith("tokenizer_config.json"):
            if tokenizer_template is None and template_file is None:
                return httpx.Response(404)
            if tokenizer_template is None:
                return httpx.Response(200, json={"bos_token": "", "eos_token": ""})
            return httpx.Response(200, json={"chat_template": tokenizer_template, "bos_token": "", "eos_token": ""})
        if template_file is not None and request.url.path.endswith("chat_template.jinja"):
            return httpx.Response(200, text=template_file)
        return httpx.Response(404)

    return answer


def _shaped_request(group: str, earlier_turns: int) -> dict[str, object]:
    earlier: Final = chain.from_iterable(
        ({"role": "user", "content": f"Question {turn}"}, {"role": "assistant", "content": "Done."})
        for turn in range(earlier_turns)
    )
    request: Final = _chat_request(group, deepcopy(REASONING_CONTENT))
    return {**request, "messages": [*earlier, *request["messages"]]}


TEMPLATE_SOURCES: Final = [
    pytest.param(
        {
            "model": "watsonx_text/openai/gpt-oss-120b",
            "project_id": "project-1",
            "api_base": "https://us-south.ml.cloud.ibm.com",
        },
        None,
        CONTENT_ONLY_TEMPLATE,
        id="watsonx-gpt-oss-template-file",
    ),
    pytest.param(
        {"model": "sagemaker/acme-chat-endpoint", "hf_model_name": "acme/missing-chat", "aws_region_name": "us-east-1"},
        None,
        None,
        id="sagemaker-missing-template",
    ),
    pytest.param(
        {
            "model": "sagemaker/acme-chat-endpoint",
            "hf_model_name": "acme/reasoning-chat",
            "aws_region_name": "us-east-1",
        },
        REASONING_TEMPLATE,
        None,
        id="sagemaker-tokenizer-template",
    ),
]


@pytest.fixture
def fresh_template_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "known_tokenizer_config", dict(litellm.known_tokenizer_config))


@pytest.mark.asyncio
@pytest.mark.parametrize(("litellm_params", "tokenizer_template", "template_file"), TEMPLATE_SOURCES)
async def test_concurrent_requests_of_new_shapes_fetch_a_later_order_targets_template_once(
    litellm_params: dict[str, object],
    tokenizer_template: str | None,
    template_file: str | None,
    httpx_transport: None,
    fresh_template_caches: None,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "claude-then-templated", "litellm_params": {**DEPLOYMENTS["claude"], "order": 1}},
            {"model_name": "claude-then-templated", "litellm_params": {**litellm_params, "order": 2}},
        ]
    )
    fetched: Final[list[str]] = []
    hub: Final = _template_hub(fetched, tokenizer_template=tokenizer_template, template_file=template_file)
    with respx.mock(assert_all_called=False) as mock:
        mock.route(host="huggingface.co").mock(side_effect=hub)
        await asyncio.gather(
            *(
                _chat_handler(router).process_input_messages(
                    data=_shaped_request("claude-then-templated", turns), guardrail_to_apply=CanaryMaskingGuardrail()
                )
                for turns in range(8)
            )
        )
        fetched_by_the_burst: Final = tuple(fetched)
        for turns in range(8, 12):
            await _chat_handler(router).process_input_messages(
                data=_shaped_request("claude-then-templated", turns), guardrail_to_apply=CanaryMaskingGuardrail()
            )

    assert fetched_by_the_burst
    assert len(set(fetched_by_the_burst)) == len(fetched_by_the_burst)
    assert tuple(fetched) == fetched_by_the_burst


@pytest.mark.asyncio
async def test_a_missing_template_is_looked_up_again_once_its_miss_expires(
    httpx_transport: None, fresh_template_caches: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.litellm_core_utils.prompt_templates import huggingface_template_handler

    monkeypatch.setattr(huggingface_template_handler, "HF_CHAT_TEMPLATE_MISS_TTL_SECONDS", 0, raising=False)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "templated",
                "litellm_params": {
                    "model": "sagemaker/acme-chat-endpoint",
                    "hf_model_name": "acme/missing-chat",
                    "aws_region_name": "us-east-1",
                },
            }
        ]
    )
    fetched: Final[list[str]] = []
    with respx.mock(assert_all_called=False) as mock:
        mock.route(host="huggingface.co").mock(
            side_effect=_template_hub(fetched, tokenizer_template=None, template_file=None)
        )
        for turns in range(2):
            await _chat_handler(router).process_input_messages(
                data=_shaped_request("templated", turns), guardrail_to_apply=CanaryMaskingGuardrail()
            )

    assert len(fetched) == 2 * len(set(fetched))


class PreCallTimedCanaryGuardrail(TimedCanaryGuardrail):
    def __init__(self) -> None:
        super().__init__(
            reasoning_logs_first=False, blocks=True, event_hook=GuardrailEventHooks.pre_call, default_on=True
        )


def _timed_canary_statuses(entries: object) -> list[str]:
    listed: Final = entries if isinstance(entries, list) else []
    return [entry["guardrail_status"] for entry in listed if entry.get("guardrail_name") == "timed-canary"]


class OutcomeCapture(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: list[str] = []
        self.spent: list[list[str]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = kwargs.get("standard_logging_object") or {}
        self.logged.extend(_timed_canary_statuses(payload.get("guardrail_information")))

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: "UserAPIKeyAuth",
        traceback_str: str | None = None,
    ) -> None:
        from litellm.proxy.hooks.proxy_track_cost_callback import failure_spend_rows

        self.spent.extend(
            _timed_canary_statuses((row.get("standard_logging_object") or {}).get("guardrail_information"))
            for row in failure_spend_rows(request_data, original_exception, user_api_key_dict, traceback_str)
        )


class PostCallBlocker(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="post-blocker", event_hook=GuardrailEventHooks.post_call, default_on=True)

    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: "UserAPIKeyAuth", response: object
    ) -> None:
        raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="response blocked")


@pytest.fixture
def prometheus() -> Iterator[CustomLogger]:
    from prometheus_client import REGISTRY

    from litellm.integrations.prometheus import PrometheusLogger

    def unregister_all() -> None:
        for collector in tuple(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # prometheus_client has no public reset
            REGISTRY.unregister(collector)

    unregister_all()
    yield PrometheusLogger()
    unregister_all()


def _guardrail_requests(status: str) -> float:
    from prometheus_client import REGISTRY

    return (
        REGISTRY.get_sample_value(
            "litellm_guardrail_requests_total",
            {"guardrail_name": "timed-canary", "status": status, "hook_type": "pre_call"},
        )
        or 0.0
    )


async def _through_the_proxy(model: str, callbacks: list[object], monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import Request, Response

    from litellm.proxy import proxy_server
    from litellm.proxy._types import ProxyException, UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging

    router: Final = _hop_router("deepseek")
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", callbacks)
    processing: Final = ProxyBaseLLMRequestProcessing(data=_chat_request(model, deepcopy(REASONING_CONTENT)))
    user: Final = UserAPIKeyAuth(api_key="hashed-key", user_id="user-1")
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    try:
        await processing.base_process_llm_request(
            request=Request(
                {
                    "type": "http",
                    "method": "POST",
                    "path": "/v1/chat/completions",
                    "query_string": b"",
                    "headers": [(b"content-type", b"application/json")],
                }
            ),
            fastapi_response=Response(),
            user_api_key_dict=user,
            route_type="acompletion",
            proxy_logging_obj=proxy_logging,
            general_settings={},
            proxy_config=proxy_server.ProxyConfig(),
            llm_router=router,
        )
    except Exception as error:  # noqa: BLE001  # the route answers a failed request through its own handler
        with pytest.raises(ProxyException):
            await processing.handle_llm_api_exception(error, user, proxy_logging)
    await asyncio.sleep(0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "post_call", "logged", "spent", "counted"),
    [
        pytest.param("claude-healthy", (), ["success"], [], "success", id="the-primary-serves"),
        pytest.param(
            "claude-healthy",
            (PostCallBlocker,),
            [],
            [["success"]],
            "success",
            id="the-primary-serves-and-a-post-call-guardrail-blocks-the-response",
        ),
        pytest.param("claude", (), [], [["guardrail_intervened"]], "intervened", id="the-fallback-attempt-is-refused"),
    ],
)
async def test_a_block_held_for_the_fallbacks_logs_one_entry_and_counts_once_as_what_happened(
    model: str,
    post_call: tuple[Callable[[], CustomGuardrail], ...],
    logged: list[str],
    spent: list[list[str]],
    counted: str,
    prometheus: CustomLogger,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture: Final = OutcomeCapture()

    await _through_the_proxy(
        model,
        [PreCallTimedCanaryGuardrail(), *(guardrail() for guardrail in post_call), capture, prometheus],
        monkeypatch,
    )

    assert (capture.logged, capture.spent) == (logged, spent)
    assert (
        _guardrail_requests(counted),
        _guardrail_requests("success" if counted == "intervened" else "intervened"),
    ) == (
        1.0,
        0.0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "post_call", "spans"),
    [
        pytest.param("claude-healthy", (), [False], id="the-primary-serves-and-the-block-stays-held"),
        pytest.param(
            "claude-healthy",
            (PostCallBlocker,),
            [False],
            id="the-primary-serves-and-a-post-call-guardrail-blocks-the-response",
        ),
        pytest.param("claude", (), [True], id="the-fallback-attempt-is-refused"),
        pytest.param("deepseek", (), [True], id="the-primary-sends-the-blocked-reasoning"),
    ],
)
async def test_a_guardrails_replayed_reasoning_scan_emits_one_span_that_errors_only_when_its_block_applies(
    model: str,
    post_call: tuple[Callable[[], CustomGuardrail], ...],
    spans: list[bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry.trace import StatusCode

    from litellm.proxy import proxy_server

    exporter: Final = _span_exporter(monkeypatch)

    await _through_the_proxy(
        model,
        [PreCallTimedCanaryGuardrail(), *(guardrail() for guardrail in post_call), proxy_server.open_telemetry_logger],
        monkeypatch,
    )

    assert [
        span.status.status_code == StatusCode.ERROR
        for span in exporter.get_finished_spans()
        if span.name == "execute_guardrail timed-canary replayed_reasoning"
    ] == spans


USER_EMAIL: Final = "jane.doe@example.com"
REASONING_EMAIL: Final = "john.roe@example.com"
EMAIL_PATTERN: Final = re.compile(r"[\w.]+@example\.com")
PLACEHOLDER_PATTERN: Final = re.compile(r"\[EMAIL_\d+\]")


def _per_call_pii_guardrail(slow_on: str) -> CustomGuardrail:
    from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GenericGuardrailAPI

    async def answer(request: httpx.Request) -> httpx.Response:
        texts: Final[list[str]] = json.loads(request.content)["texts"]
        if any(slow_on in text for text in texts):
            await asyncio.sleep(0.05)
        found: Final = tuple(dict.fromkeys(chain.from_iterable(map(EMAIL_PATTERN.findall, texts))))
        named: Final = {email: f"[EMAIL_{number}]" for number, email in enumerate(found, start=1)}
        return httpx.Response(
            200,
            json={
                "action": "GUARDRAIL_INTERVENED",
                "texts": [EMAIL_PATTERN.sub(lambda match: named[match.group()], text) for text in texts],
                "token_map": {placeholder: email for email, placeholder in named.items()},
            },
            request=request,
        )

    return GenericGuardrailAPI(
        api_base="https://pii.guardrail.internal",
        guardrail_name="pii",
        event_hook="pre_call",
        default_on=True,
        supports_token_map=True,
        async_handler=AsyncHTTPHandler(transport=httpx.MockTransport(answer)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "slow_on", [USER_EMAIL, REASONING_EMAIL], ids=["the-reasoning-answers-first", "the-main-call-answers-first"]
)
@pytest.mark.parametrize(
    ("model_group", "fallbacks"),
    [
        pytest.param("deepseek", [], id="deepseek"),
        pytest.param("kimi-anthropic", [], id="kimi"),
        pytest.param("claude", [{"claude": ["kimi-anthropic"]}], id="claude-with-a-kimi-fallback"),
    ],
)
async def test_a_token_map_guardrail_masks_and_restores_pii_in_the_turn_and_in_the_replayed_reasoning(
    slow_on: str, model_group: str, fallbacks: list[dict[str, list[str]]]
) -> None:
    from litellm.litellm_core_utils.guardrail_token_map import restored_text, token_maps_of

    log: Final = LiteLLMLoggingObj(
        model=model_group,
        messages=[],
        stream=False,
        call_type="acompletion",
        litellm_call_id="call-1",
        function_id="function-1",
        start_time=None,
    )
    token_maps_of(log).open_slot("pii")
    data: Final = {
        "model": model_group,
        "messages": [
            {"role": "user", "content": f"My email is {USER_EMAIL}."},
            _turn(reasoning_content=f"Write to {REASONING_EMAIL}."),
            {"role": "user", "content": "Go on."},
        ],
        "litellm_logging_obj": log,
    }

    await _chat_handler(_router(fallbacks=fallbacks)).process_input_messages(
        data=data, guardrail_to_apply=_per_call_pii_guardrail(slow_on), litellm_logging_obj=log
    )

    restoring: Final = token_maps_of(log).restoring
    sent: Final = (data["messages"][0]["content"], data["messages"][1]["reasoning_content"])
    assert [restored_text(text, restoring).text for text in sent] == [
        f"My email is {USER_EMAIL}.",
        f"Write to {REASONING_EMAIL}.",
    ]
    assert not any(EMAIL_PATTERN.search(text) for text in sent)
    assert len({*PLACEHOLDER_PATTERN.findall(sent[0]), *PLACEHOLDER_PATTERN.findall(sent[1])}) == 2


class PausingDuringCallGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="pausing", event_hook=GuardrailEventHooks.during_call)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        started: Final = time.time()
        await asyncio.sleep(0.2 if guardrail_scope.get() == REPLAYED_REASONING_SCOPE else 0.01)
        ended: Final = time.time()
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={},
            request_data=request_data,
            guardrail_status="success",
            start_time=started,
            end_time=ended,
            duration=ended - started,
        )
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_seconds", "least", "most"),
    [
        pytest.param(30.0, 0.0, 0.1, id="the-call-outlasts-both-scans"),
        pytest.param(0.0, 0.19, 1.0, id="the-call-ends-before-the-reasoning-scan"),
    ],
)
async def test_a_during_call_guardrail_logs_the_latency_its_main_and_reasoning_scans_added_together(
    call_seconds: float, least: float, most: float, targets: litellm.Router
) -> None:
    from litellm.proxy.guardrails.latency_added import CallBeside, GuardrailRun

    beside: Final = CallBeside()
    data: Final = _chat_request("deepseek", deepcopy(REASONING_CONTENT))
    await _chat_handler(targets).process_input_messages(
        data=_chat_request("deepseek", deepcopy(REASONING_CONTENT)), guardrail_to_apply=PausingDuringCallGuardrail()
    )

    async def hook() -> None:
        await GuardrailRun(beside).timed(
            _chat_handler(targets).process_input_messages(data=data, guardrail_to_apply=PausingDuringCallGuardrail())
        )

    started: Final = time.time()
    await beside.start_during(hook())
    beside.ended_at = started + call_seconds
    beside.record_latency_added()

    (entry,) = guardrail_log_entries(data)
    added: Final = entry["latency_added"]
    assert isinstance(added, float)
    assert least <= added <= most
