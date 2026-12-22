import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException
from typing_extensions import ReadOnly

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.lakera_ai import lakeraAI_Moderation
from litellm.types.guardrails import LakeraCategoryThresholds


@pytest.mark.asyncio
async def test_prompt_check_appends_replayed_server_tool_call_arguments_to_system_message(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    route: Final = respx_mock.post("https://api.lakera.ai/v1/prompt_injection").mock(
        return_value=httpx.Response(200, json={"results": [{"flagged": False}]})
    )
    moderation: Final = lakeraAI_Moderation(api_key="test-key", moderation_check="pre_call")

    await moderation._check(
        data={
            "messages": [
                {"role": "system", "content": "You are a shopping assistant."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_01",
                            "type": "function",
                            "function": {"name": "lookup_order", "arguments": '{"order_id": "A-17"}'},
                        }
                    ],
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01",
                                "type": "function",
                                "function": {"name": "web_fetch", "arguments": '{"url": "https://example.com"}'},
                            }
                        ]
                    },
                },
            ]
        },
        user_api_key_dict=UserAPIKeyAuth(),
        call_type="completion",
    )

    assert json.loads(route.calls.last.request.content)["input"][0] == {
        "role": "system",
        "content": 'You are a shopping assistant. Function Input: {"url": "https://example.com"} {"order_id": "A-17"}',
    }


@pytest.mark.asyncio
async def test_prompt_check_scans_a_replayed_turn_that_only_has_server_tool_calls(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "add_function_to_prompt", False)
    route: Final = respx_mock.post("https://api.lakera.ai/v1/prompt_injection").mock(
        return_value=httpx.Response(200, json={"results": [{"flagged": False}]})
    )
    moderation: Final = lakeraAI_Moderation(api_key="test-key", moderation_check="pre_call")

    await moderation._check(
        data={
            "messages": [
                {"role": "system", "content": "You are a shopping assistant."},
                {
                    "role": "assistant",
                    "content": "Searching.",
                    "tool_calls": None,
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "order A-17"}'},
                            }
                        ]
                    },
                },
            ]
        },
        user_api_key_dict=UserAPIKeyAuth(),
        call_type="completion",
    )

    assert json.loads(route.calls.last.request.content)["input"][0] == {
        "role": "system",
        "content": 'You are a shopping assistant. Function Input: {"query": "order A-17"}',
    }


@pytest.mark.asyncio
async def test_prompt_check_scans_text_of_responses_input_items(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.lakera.ai/v1/prompt_injection").mock(
        return_value=httpx.Response(200, json={"results": [{"flagged": False}]})
    )
    moderation: Final = lakeraAI_Moderation(api_key="test-key", moderation_check="pre_call")

    await moderation._check(
        data={
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "first part"}]},
                {"role": "user", "content": "second part"},
                "third part",
                {"role": "user", "text": "item text", "content": "item content"},
                {"role": "assistant", "content": [{"type": "refusal", "refusal": "refusal text"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "reasoning summary"}]},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": '{"q": "call arguments"}'},
                {"type": "custom_tool_call", "call_id": "call_2", "name": "shell", "input": "custom tool input"},
                {"type": "function_call_output", "call_id": "call_1", "output": "function output"},
                {
                    "type": "computer_call_output",
                    "call_id": "call_3",
                    "output": [{"type": "input_text", "text": "computer output"}],
                },
                {"type": "tool_result", "tool_use_id": "call_4", "content": "tool result"},
                {"role": "user", "content": [{"type": "input_image", "image_url": "https://example.com/cat.png"}]},
                {"role": "user", "content": [{"type": "input_image", "url": "https://example.com/dog.png"}]},
                {"role": "user", "content": [{"type": "input_file", "filename": "notes.txt", "file_data": "file text"}]},
                {"type": "image_generation_call", "id": "ig_1", "result": "aW1hZ2U="},
                {"role": "user", "content": [{"type": "input_json", "data": {"note": "json note"}}]},
                {"type": "shell_call", "call_id": "call_5", "action": {"commands": ["shell command"]}},
            ]
        },
        user_api_key_dict=UserAPIKeyAuth(),
        call_type="responses",
    )

    assert json.loads(route.calls.last.request.content)["input"].split("\n") == [
        "first part",
        "second part",
        "third part",
        "item text",
        "item content",
        "refusal text",
        "reasoning summary",
        "lookup",
        '{"q": "call arguments"}',
        "shell",
        "custom tool input",
        "function output",
        "computer output",
        "tool result",
        "https://example.com/cat.png",
        "https://example.com/dog.png",
        "notes.txt",
        "file text",
        "aW1hZ2U=",
        '{"note": "json note"}',
        "shell command",
    ]


@pytest.mark.asyncio
async def test_prompt_check_skips_embedding_token_arrays(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.lakera.ai/v1/prompt_injection").mock(
        return_value=httpx.Response(200, json={"results": [{"flagged": False}]})
    )
    moderation: Final = lakeraAI_Moderation(api_key="test-key", moderation_check="pre_call")

    await moderation._check(
        data={"input": [[15339, 1917], [2028]]},
        user_api_key_dict=UserAPIKeyAuth(),
        call_type="embeddings",
    )

    assert not route.called


class _ThresholdsWithExtraCategory(LakeraCategoryThresholds, total=False):
    moderated_content: ReadOnly[float]


THRESHOLDS: Final = LakeraCategoryThresholds(jailbreak=0.9, prompt_injection=0.9)
BLOCKED_BY_FLAG: Final = "Violated content safety policy"


@pytest.mark.parametrize(
    "thresholds, result, expected_error",
    [
        pytest.param(None, {"flagged": False}, None, id="no_thresholds_not_flagged_passes"),
        pytest.param(None, {"flagged": True}, BLOCKED_BY_FLAG, id="no_thresholds_flagged_blocks"),
        pytest.param(
            THRESHOLDS,
            {"flagged": False, "categories": {"jailbreak": False}, "category_scores": {"jailbreak": 0.1}},
            None,
            id="not_flagged_passes",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.7}},
            None,
            id="flagged_in_thresholded_category_under_threshold_passes",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": True, "prompt_injection": True},
                "category_scores": {"jailbreak": 0.7, "prompt_injection": 0.8},
            },
            None,
            id="flagged_in_every_thresholded_category_under_threshold_passes",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.95}},
            "Violated jailbreak threshold",
            id="jailbreak_over_threshold_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.9}},
            "Violated jailbreak threshold",
            id="jailbreak_equal_to_threshold_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": True, "prompt_injection": True},
                "category_scores": {"jailbreak": 0.95, "prompt_injection": 0.95},
            },
            "Violated jailbreak threshold",
            id="both_over_threshold_reports_jailbreak_first",
        ),
        pytest.param(
            LakeraCategoryThresholds(jailbreak=0.9),
            {
                "flagged": True,
                "categories": {"jailbreak": True, "prompt_injection": False},
                "category_scores": {"jailbreak": 0.7, "prompt_injection": 0.1},
            },
            None,
            id="false_category_outside_partial_thresholds_is_ignored",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": False, "category_scores": {"prompt_injection": 0.95}},
            "Violated prompt_injection threshold",
            id="prompt_injection_over_threshold_blocks_when_not_flagged",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": False, "prompt_injection": False, "unknown_links": True},
                "category_scores": {"jailbreak": 0.1, "prompt_injection": 0.1},
            },
            BLOCKED_BY_FLAG,
            id="flagged_only_in_unthresholded_category_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {
                "flagged": True,
                "categories": {"jailbreak": True, "unknown_links": True},
                "category_scores": {"jailbreak": 0.7},
            },
            BLOCKED_BY_FLAG,
            id="flagged_in_thresholded_and_unthresholded_category_blocks",
        ),
        pytest.param(
            LakeraCategoryThresholds(jailbreak=0.9),
            {"flagged": True, "categories": {"prompt_injection": True}, "category_scores": {"prompt_injection": 0.5}},
            BLOCKED_BY_FLAG,
            id="flagged_in_category_missing_from_partial_thresholds_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "category_scores": {"jailbreak": 0.1, "prompt_injection": 0.1}},
            BLOCKED_BY_FLAG,
            id="flagged_without_categories_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": False, "prompt_injection": False}},
            BLOCKED_BY_FLAG,
            id="flagged_with_no_true_category_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}},
            BLOCKED_BY_FLAG,
            id="flagged_with_category_scores_missing_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": None},
            BLOCKED_BY_FLAG,
            id="flagged_with_category_scores_null_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {}},
            BLOCKED_BY_FLAG,
            id="flagged_with_category_scores_empty_blocks",
        ),
        pytest.param(
            _ThresholdsWithExtraCategory(jailbreak=0.9, moderated_content=0.5),
            {"flagged": True, "categories": {"moderated_content": True}, "category_scores": {"jailbreak": 0.1}},
            BLOCKED_BY_FLAG,
            id="flagged_in_category_with_a_threshold_that_is_never_compared_blocks",
        ),
        pytest.param(
            LakeraCategoryThresholds(),
            {"flagged": True, "categories": {"jailbreak": True}, "category_scores": {"jailbreak": 0.7}},
            BLOCKED_BY_FLAG,
            id="empty_thresholds_flagged_blocks",
        ),
        pytest.param(
            THRESHOLDS,
            {"flagged": False, "categories": {"unknown_links": True}, "category_scores": {"jailbreak": 0.1}},
            None,
            id="not_flagged_with_unthresholded_category_passes",
        ),
    ],
)
def test_check_response_flagged_applies_flag_for_categories_without_a_threshold(
    thresholds: LakeraCategoryThresholds | None, result: Mapping[str, object], expected_error: str | None
) -> None:
    moderation: Final = lakeraAI_Moderation(api_key="test-key", category_thresholds=thresholds)
    response: Final = {"results": [result]}

    if expected_error is None:
        moderation._check_response_flagged(response)
        return

    with pytest.raises(HTTPException) as exc_info:
        moderation._check_response_flagged(response)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {"error": expected_error, "lakera_ai_response": response}


@pytest.mark.asyncio
async def test_prompt_check_adds_extra_body_to_a_chat_check_without_replacing_the_messages(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    route: Final = respx_mock.post("https://api.lakera.ai/v1/prompt_injection").mock(
        return_value=httpx.Response(200, json={"results": [{"flagged": False}]})
    )
    moderation: Final = lakeraAI_Moderation(
        api_key="<API_KEY>", moderation_check="pre_call", guardrail_name="lakera-guard"
    )

    await moderation._check(
        data={
            "messages": [{"role": "user", "content": "hello"}],
            "guardrails": [{"lakera-guard": {"extra_body": {"project_id": "support", "input": "something else"}}}],
        },
        user_api_key_dict=UserAPIKeyAuth(),
        call_type="completion",
    )

    assert json.loads(route.calls.last.request.content) == {
        "input": [{"role": "user", "content": "hello"}],
        "project_id": "support",
    }
