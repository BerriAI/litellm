import base64
import uuid
from collections.abc import Mapping
from typing import Final

import pytest

from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    MISTRAL_THINKING_SIGNATURE,
    encrypted_reasoning_signature,
)
from litellm.llms.anthropic.common_utils import strip_unsignable_thinking_blocks_for_claude
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.azure_ai.anthropic.messages_transformation import AzureAnthropicMessagesConfig
from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeMessagesConfig,
)
from litellm.llms.bedrock_mantle.messages.transformation import BedrockMantleAnthropicMessagesConfig
from litellm.llms.databricks.messages.transformation import DatabricksAnthropicMessagesConfig
from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig
from litellm.llms.github_copilot.messages.transformation import GithubCopilotAnthropicMessagesConfig
from litellm.llms.minimax.messages.transformation import MinimaxMessagesConfig
from litellm.llms.openai_like.messages.transformation import OpenAILikeAnthropicMessagesConfig
from litellm.llms.opencode.messages.transformation import OpenCodeGoMessagesConfig, OpenCodeMessagesConfig
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation import (
    VertexAIPartnerModelsAnthropicMessagesConfig,
)
from litellm.types.router import GenericLiteLLMParams

_CLAUDE_SIGNATURE: Final = base64.b64encode(bytes(range(256)) * 3).decode()
_OTHER_PROVIDER_SIGNATURES: Final = (
    pytest.param("c5" * 32, id="minimax-hex-digest"),
    pytest.param(str(uuid.uuid5(uuid.NAMESPACE_DNS, "deepseek.com")), id="deepseek-uuid"),
    pytest.param(MISTRAL_THINKING_SIGNATURE, id="mistral-placeholder"),
)


def _transform(messages):
    return AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-4-5",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params={},
        headers={},
    )


def test_reasoning_replayed_from_the_responses_bridge_never_reaches_anthropic():
    """Claude Code resumed on a Claude model echoes the thinking blocks a gpt turn produced."""
    messages = [
        {"role": "user", "content": "Solve it."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": encrypted_reasoning_signature("gAAAA_1")},
                {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAAA_2")},
                {"type": "text", "text": "The answer."},
            ],
        },
        {"role": "user", "content": "And the next one?"},
    ]
    request = _transform(messages)
    assert request["messages"][1]["content"] == [{"type": "text", "text": "The answer."}]
    assert len(messages[1]["content"]) == 3


def test_anthropic_signed_thinking_blocks_are_forwarded_untouched():
    messages = [
        {"role": "user", "content": "Solve it."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
                {"type": "redacted_thinking", "data": "EmwKAhgBEgy_anthropic_minted"},
                {"type": "text", "text": "The answer."},
            ],
        },
    ]
    assert _transform(messages)["messages"] == messages


def _history_with_a_gemini_thought(signature_fields: Mapping[str, str | None]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Read numbers.txt."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
                {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "numbers.txt"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "3 7 12"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Gemini reasoning", **signature_fields},
                {"type": "text", "text": "Two subsets."},
            ],
        },
        {"role": "user", "content": "Now count the odd ones."},
    ]


@pytest.mark.parametrize(
    ("config", "model", "api_base"),
    [
        (AnthropicMessagesConfig(), "claude-sonnet-4-5", None),
        (AnthropicMessagesConfig(), "claude-sonnet-4-5", "https://example.services.ai.azure.com/anthropic"),
        (AnthropicMessagesConfig(), "claude-sonnet-4-5", "https://llm-gateway.example.com/anthropic"),
        (OpenAILikeAnthropicMessagesConfig(), "claude-sonnet-4-5", "https://llm-gateway.example.com/anthropic"),
        (AzureAnthropicMessagesConfig(), "claude-sonnet-4-5", "https://example.services.ai.azure.com/anthropic"),
        (VertexAIPartnerModelsAnthropicMessagesConfig(), "claude-sonnet-4-5@20250929", None),
        (AmazonAnthropicClaudeMessagesConfig(), "us.anthropic.claude-sonnet-4-5-20250929-v1:0", None),
        (BedrockMantleAnthropicMessagesConfig(), "anthropic.claude-mythos-preview", None),
        (
            DatabricksAnthropicMessagesConfig(),
            "databricks-claude-sonnet-4-5",
            "https://example.cloud.databricks.com/serving-endpoints",
        ),
        (GithubCopilotAnthropicMessagesConfig(), "claude-sonnet-4.5", None),
    ],
)
@pytest.mark.parametrize("signature_fields", [{"signature": ""}, {"signature": None}, {}])
def test_a_thought_another_provider_served_without_a_signature_never_reaches_claude(
    config: BaseAnthropicMessagesConfig,
    model: str,
    api_base: str | None,
    signature_fields: Mapping[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    messages: Final = _history_with_a_gemini_thought(signature_fields)
    request: Final = config.transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={
            "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 4000},
        },
        litellm_params=GenericLiteLLMParams(api_base=api_base),
        headers={},
    )
    assert request["messages"][1] == messages[1]
    assert request["messages"][3]["content"] == [{"type": "text", "text": "Two subsets."}]
    assert request["thinking"] == {"type": "enabled", "budget_tokens": 4000}


@pytest.mark.parametrize(
    ("config", "model", "api_base"),
    [
        (DeepSeekAnthropicMessagesConfig(), "deepseek-v4-pro", None),
        (DeepSeekAnthropicMessagesConfig(), "claude-sonnet-4-5", None),
        (MinimaxMessagesConfig(), "MiniMax-M3", None),
        (AnthropicMessagesConfig(), "kimi-k3", None),
        (AnthropicMessagesConfig(), "claude-sonnet-4-5", "https://api.deepseek.com/anthropic"),
        (AnthropicMessagesConfig(), "claude-sonnet-4-5", "https://api.minimax.io/anthropic"),
        (OpenAILikeAnthropicMessagesConfig(), "kimi-k3", "https://api.moonshot.ai/anthropic"),
        (OpenAILikeAnthropicMessagesConfig(), "claude-sonnet-4-5", "https://api.deepseek.com/anthropic"),
        (BedrockMantleAnthropicMessagesConfig(), "openai.gpt-oss-120b", None),
    ],
)
@pytest.mark.parametrize("signature", [pytest.param("", id="unsigned"), *_OTHER_PROVIDER_SIGNATURES])
def test_a_backend_that_does_not_verify_claude_signatures_gets_its_own_thoughts_back_as_they_came(
    config: BaseAnthropicMessagesConfig,
    model: str,
    api_base: str | None,
    signature: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    messages: Final = _history_with_a_gemini_thought({"signature": signature})
    request: Final = config.transform_anthropic_messages_request(
        model=model,
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 8192},
        litellm_params=GenericLiteLLMParams(api_base=api_base),
        headers={},
    )
    assert request["messages"][3]["content"] == messages[3]["content"]


def test_a_claude_name_behind_an_env_base_url_on_deepseek_gets_its_unsigned_thoughts_back(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    messages: Final = _history_with_a_gemini_thought({"signature": ""})
    request: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-4-5",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 8192},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert request["messages"][3]["content"] == messages[3]["content"]


_CLAUDE_SIGNED_TURN: Final = {
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "claude plan", "signature": _CLAUDE_SIGNATURE},
        {"type": "text", "text": "Refined."},
    ],
}


def _open_model_turn(thinking_block: dict[str, object]) -> dict[str, object]:
    return {"role": "assistant", "content": [thinking_block, {"type": "text", "text": "Draft."}]}


@pytest.mark.parametrize(
    "thinking_block",
    [
        pytest.param({"type": "thinking", "thinking": "open model plan", "signature": ""}, id="empty"),
        pytest.param({"type": "thinking", "thinking": "open model plan", "signature": None}, id="null"),
        pytest.param({"type": "thinking", "thinking": "open model plan"}, id="missing"),
        *(
            pytest.param({"type": "thinking", "thinking": "open model plan", "signature": param.values[0]}, id=param.id)
            for param in _OTHER_PROVIDER_SIGNATURES
        ),
    ],
)
def test_thinking_claude_cannot_verify_never_reaches_claude_while_claude_s_own_stays(
    thinking_block: dict[str, object],
) -> None:
    messages: Final = [
        {"role": "user", "content": "Solve it."},
        _open_model_turn(thinking_block),
        {"role": "user", "content": "Refine it."},
        _CLAUDE_SIGNED_TURN,
        {"role": "user", "content": "Thanks."},
    ]

    sent: Final = _transform(messages)["messages"]

    assert sent[1]["content"] == [{"type": "text", "text": "Draft."}]
    assert sent[3] == _CLAUDE_SIGNED_TURN
    assert messages[1]["content"][0] == thinking_block


@pytest.mark.parametrize("api_base", ["https://litellm.gateway.example.com", "https://llm-gateway.example.com/anthropic"])
@pytest.mark.parametrize("signature", _OTHER_PROVIDER_SIGNATURES)
def test_a_gateway_in_front_of_a_claude_name_gets_other_providers_signed_thinking_but_no_unsigned_thinking(
    api_base: str, signature: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_BASE", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    messages: Final = [
        {"role": "user", "content": "Solve it."},
        _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": signature}),
        {"role": "user", "content": "Refine it."},
        _open_model_turn({"type": "thinking", "thinking": "Gemini plan", "signature": ""}),
        {"role": "user", "content": "Thanks."},
    ]

    sent: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="claude-sonnet-5-6-mixed",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(api_base=api_base),
        headers={},
    )["messages"]

    assert sent[1] == messages[1]
    assert sent[3]["content"] == [{"type": "text", "text": "Draft."}]


@pytest.mark.parametrize("signature", _OTHER_PROVIDER_SIGNATURES)
def test_another_litellm_proxy_in_front_of_a_claude_name_gets_other_providers_signed_thinking(signature: str) -> None:
    turn: Final = _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": signature})

    sent: Final = strip_unsignable_thinking_blocks_for_claude(
        [{"role": "user", "content": "Solve it."}, turn, {"role": "user", "content": "Refine it."}],
        "claude-sonnet-5-6-mixed",
        None,
        custom_llm_provider="litellm_proxy",
        api_base="https://litellm.gateway.example.com",
    )

    assert sent[1] == turn


@pytest.mark.parametrize(
    ("config", "api_base", "keeps_signed_thinking"),
    [
        pytest.param(OpenCodeMessagesConfig(), None, False, id="opencode_zen"),
        pytest.param(OpenCodeGoMessagesConfig(), None, False, id="opencode_go"),
        pytest.param(OpenCodeMessagesConfig(), "https://opencode.ai/zen", False, id="opencode_zen_base"),
        pytest.param(OpenCodeMessagesConfig(), "https://llm-gateway.example.com/opencode", True, id="gateway_base"),
    ],
)
@pytest.mark.parametrize("signature", _OTHER_PROVIDER_SIGNATURES)
def test_opencode_s_claude_gets_other_providers_signed_thinking_only_behind_a_gateway(
    config: OpenCodeMessagesConfig,
    api_base: str | None,
    keeps_signed_thinking: bool,
    signature: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENCODE_API_BASE", raising=False)
    monkeypatch.delenv("OPENCODE_GO_API_BASE", raising=False)
    turn: Final = _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": signature})
    messages: Final = [{"role": "user", "content": "Solve it."}, turn, {"role": "user", "content": "Refine it."}]

    sent: Final = config.transform_anthropic_messages_request(
        model="claude-haiku-5-5",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(api_base=api_base),
        headers={},
    )["messages"]

    assert sent[1] == (turn if keeps_signed_thinking else {"role": "assistant", "content": [{"type": "text", "text": "Draft."}]})


def test_unsigned_thinking_is_still_replayed_to_an_open_model() -> None:
    messages: Final = [
        {"role": "user", "content": "Solve it."},
        _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": ""}),
        {"role": "user", "content": "Refine it."},
    ]

    sent: Final = DeepSeekAnthropicMessagesConfig().transform_anthropic_messages_request(
        model="deepseek-v4-pro",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )["messages"]

    assert sent[1]["content"][0]["thinking"] == "open model plan"


def _pending_tool_turn(opening: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "List the files."},
        {
            "role": "assistant",
            "content": [*opening, {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.txt"}]},
    ]


@pytest.mark.parametrize("signature", [pytest.param("", id="unsigned"), *_OTHER_PROVIDER_SIGNATURES])
def test_thinking_claude_cannot_verify_that_opens_the_pending_tool_turn_is_dropped_too(signature: str) -> None:
    messages: Final = [
        {"role": "user", "content": "Solve it."},
        _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": signature}),
        *_pending_tool_turn([{"type": "thinking", "thinking": "call ls", "signature": signature}]),
    ]

    sent: Final = _transform(messages)["messages"]

    assert sent[1]["content"] == [{"type": "text", "text": "Draft."}]
    assert sent[3]["content"] == [{"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}]
    assert sent[4] == messages[4]


def test_unsigned_thinking_is_dropped_when_the_pending_tool_turn_never_opened_with_thinking() -> None:
    messages: Final = [
        {"role": "user", "content": "Solve it."},
        _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": ""}),
        *_pending_tool_turn([]),
    ]

    sent: Final = _transform(messages)["messages"]

    assert sent[1]["content"] == [{"type": "text", "text": "Draft."}]
    assert sent[2:] == messages[2:]


@pytest.mark.parametrize(
    ("base_model", "sent_opening"),
    [
        ("anthropic/claude-sonnet-4-5", {"type": "text", "text": "Draft."}),
        ("deepseek/deepseek-v4-pro", {"type": "thinking", "thinking": "open model plan", "signature": ""}),
        (None, {"type": "thinking", "thinking": "open model plan", "signature": ""}),
    ],
    ids=["claude-base-model", "open-base-model", "no-base-model"],
)
def test_an_alias_strips_unsigned_thinking_only_when_its_base_model_names_claude(
    base_model: str | None, sent_opening: dict[str, object]
) -> None:
    messages: Final = [
        {"role": "user", "content": "Solve it."},
        _open_model_turn({"type": "thinking", "thinking": "open model plan", "signature": ""}),
        {"role": "user", "content": "Refine it."},
    ]

    sent: Final = AnthropicMessagesConfig().transform_anthropic_messages_request(
        model="prod-sonnet",
        messages=messages,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(base_model=base_model),
        headers={},
    )["messages"]

    assert sent[1]["content"][0] == sent_opening
