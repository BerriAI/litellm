from typing import Final

from litellm.litellm_core_utils.prompt_templates.factory import (
    BedrockConverseMessagesProcessor,
    anthropic_messages_pt,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    DUMMY_GEMINI_THOUGHT_SIGNATURE,
    GEMINI_THOUGHT_SIGNATURE_PREFIX,
    gemini_thought_signature,
    is_bridge_reasoning_block,
    is_gemini_thought_signature_block,
    is_unsignable_thinking_block,
    responses_reasoning_items_from_thinking_blocks,
    thought_signature_of_block,
)

_GEMINI_SIG: Final = "EoUMCoIMAWkUfRNAt6WiTWGx73C1cgarbMkd0STsaBTv0DSrICGKWeyBN9og=="


def test_gemini_thought_signature_helpers_distinguish_bridge_dummy_and_claude_blocks() -> None:
    wrapped: Final = gemini_thought_signature(_GEMINI_SIG)
    assert wrapped == f"{GEMINI_THOUGHT_SIGNATURE_PREFIX}{_GEMINI_SIG}"
    assert gemini_thought_signature(wrapped) == wrapped

    thinking_block: Final = {"type": "thinking", "thinking": "plan", "signature": wrapped}
    redacted_block: Final = {"type": "redacted_thinking", "data": wrapped}
    dummy_block: Final = {
        "type": "thinking",
        "thinking": "plan",
        "signature": gemini_thought_signature(DUMMY_GEMINI_THOUGHT_SIGNATURE),
    }
    claude_block: Final = {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_claude"}

    assert is_gemini_thought_signature_block(thinking_block) is True
    assert is_gemini_thought_signature_block(redacted_block) is True
    assert is_bridge_reasoning_block(thinking_block) is True
    assert is_bridge_reasoning_block(redacted_block) is True
    assert is_unsignable_thinking_block(thinking_block) is True
    assert is_unsignable_thinking_block(redacted_block) is True
    assert thought_signature_of_block(thinking_block) == _GEMINI_SIG
    assert thought_signature_of_block(redacted_block) == _GEMINI_SIG
    assert thought_signature_of_block(dummy_block) is None

    assert is_gemini_thought_signature_block(claude_block) is False
    assert is_bridge_reasoning_block(claude_block) is False
    assert is_unsignable_thinking_block(claude_block) is False
    assert thought_signature_of_block(claude_block) is None

    assert responses_reasoning_items_from_thinking_blocks([thinking_block, redacted_block]) == (
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}]},
    )


def test_bedrock_converse_and_anthropic_pt_drop_gemini_bridge_blocks_and_keep_claude_blocks() -> None:
    gemini_thinking: Final = {
        "type": "thinking",
        "thinking": "Gemini plan",
        "signature": gemini_thought_signature("EoUMCoIMAWkUfRNA=="),
    }
    gemini_redacted: Final = {
        "type": "redacted_thinking",
        "data": gemini_thought_signature("EscLCsQLAWkUfRP4=="),
    }
    claude_thinking: Final = {"type": "thinking", "thinking": "Claude plan", "signature": "claude-signature"}

    for to_claude in (True, False):
        converse_blocks = BedrockConverseMessagesProcessor.translate_thinking_blocks_to_reasoning_content_blocks(
            [gemini_thinking, gemini_redacted, claude_thinking],
            to_claude=to_claude,
        )
        assert converse_blocks == [
            {"reasoningContent": {"reasoningText": {"text": "Claude plan", "signature": "claude-signature"}}}
        ]

    chat_translated: Final = anthropic_messages_pt(
        model="claude-sonnet-5-5",
        messages=[
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Final answer.",
                "thinking_blocks": [gemini_thinking, gemini_redacted, claude_thinking],
            },
        ],
        llm_provider="anthropic",
    )
    assert chat_translated[1]["content"] == [
        {"type": "thinking", "thinking": "Claude plan", "signature": "claude-signature"},
        {"type": "text", "text": "Final answer."},
    ]
