import copy
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.llms.github_copilot.chat.transformation import GithubCopilotConfig

FIRST: Final = {"type": "thinking", "thinking": "Linz?", "signature": "sig-one"}
SECOND: Final = {"type": "thinking", "thinking": "Yes, Linz.", "signature": "sig-two"}
PLACED: Final = [FIRST, {**SECOND, "text_offset": 5}]
TURN: Final = {"role": "assistant", "content": "Plan.Done.", "thinking_blocks": PLACED}
MESSAGES: Final = [{"role": "user", "content": "q"}, TURN, {"role": "user", "content": "next"}]
WRITTEN: Final = [FIRST, {"type": "text", "text": "Plan."}, SECOND, {"type": "text", "text": "Done."}]
UPSTREAM: Final = "https://upstream.example.com"
REPLY: Final = {
    "id": "x",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "type": "message",
    "role": "assistant",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "input_tokens": 1, "output_tokens": 1},
}


def _assistant_turn_sent_upstream(model: str, **params: str) -> dict[str, object]:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.post(url__startswith=UPSTREAM).mock(return_value=httpx.Response(200, json=REPLY))
        litellm.completion(
            model=model,
            messages=copy.deepcopy(MESSAGES),
            api_base=UPSTREAM,
            num_retries=0,
            **{"api_key": "k", **params},
        )
        return json.loads(route.calls.last.request.content)["messages"][1]


@pytest.mark.parametrize(
    ("model", "params"),
    [
        ("snowflake/llama4-maverick", {"api_key": "pat/x"}),
        ("azure/claude", {"api_version": "2024-10-21"}),
        ("watsonx/ibm/granite", {"token": "x", "project_id": "p"}),
    ],
)
def test_a_provider_that_is_not_litellm_gets_the_thinking_blocks_without_text_offset(
    model: str, params: dict[str, str]
) -> None:
    assert _assistant_turn_sent_upstream(model, **params) == {**TURN, "thinking_blocks": [FIRST, SECOND]}


def test_snowflake_claude_gets_thinking_and_text_in_the_order_written() -> None:
    assert _assistant_turn_sent_upstream("snowflake/claude-sonnet-5", api_key="pat/x") == {
        "role": "assistant",
        "content": WRITTEN,
    }


def test_github_copilot_gets_the_thinking_blocks_without_text_offset() -> None:
    sent: Final = GithubCopilotConfig()._transform_messages(copy.deepcopy(MESSAGES), "claude-opus-5")
    assert sent[1] == {**TURN, "thinking_blocks": [FIRST, SECOND]}


@pytest.mark.parametrize("model", ["litellm_proxy/claude", "openai/claude", "custom_openai/claude"])
def test_a_proxy_behind_litellm_gets_plain_blocks_and_can_still_restore_the_order(model: str) -> None:
    sent: Final = _assistant_turn_sent_upstream(model)

    assert sent == {
        **TURN,
        "thinking_blocks": [FIRST, SECOND],
        "provider_specific_fields": {"thinking_text_offsets": [None, 5]},
    }
    replayed: Final = anthropic_messages_pt([MESSAGES[0], sent, MESSAGES[2]], "claude-opus-5-6", "anthropic")
    assert replayed[1] == {"role": "assistant", "content": WRITTEN}


def test_blank_text_between_thinking_blocks_is_not_sent_as_its_own_text_block() -> None:
    turn: Final = {**TURN, "content": "\n\nDone.", "thinking_blocks": [FIRST, {**SECOND, "text_offset": 2}]}
    replayed: Final = anthropic_messages_pt([MESSAGES[0], turn, MESSAGES[2]], "claude-opus-5-6", "anthropic")
    assert replayed[1]["content"] == [FIRST, SECOND, {"type": "text", "text": "Done."}]
