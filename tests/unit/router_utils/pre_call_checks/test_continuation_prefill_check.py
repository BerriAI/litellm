import json
from typing import Final

import pytest
import respx

import litellm
from litellm.router_utils.pre_call_checks.continuation_prefill_check import (
    MID_STREAM_CONTINUATION_KWARG,
    MID_STREAM_CONTINUATION_MARKER,
    RESPONSES_CONTINUATION_KWARG,
    ContinuationOutput,
    ContinuationPrefillDeploymentCheck,
    ResponsesContinuation,
    ResponsesContinuationSeam,
    constrains_continuation,
    constrains_responses_continuation,
    continuation_output_ceilings,
    deployment_supports_prefill,
    deployment_takes_responses_prefill,
    responses_continuation_input,
    responses_continuation_input_for,
)
from litellm.types.llms.openai import OutputTextDeltaEvent, ResponsesAPIStreamEvents
from litellm.types.utils import with_deployment_extra_body

PREFILL_MODEL = "anthropic/prefill-capable-test-model"
CLAUDE_PREFILL_MODEL = "anthropic/claude-prefill-capable-test-model"
CLAUDE_NON_PREFILL_MODEL = "anthropic/claude-prefill-rejecting-test-model"
NON_PREFILL_MODEL = "openai/prefill-unknown-test-model"
UNMAPPED_MODEL = "openai/unmapped-test-model"
SERVED_PREFILL_MODEL = "served-prefill-capable-test-model"
SERVED_NON_PREFILL_MODEL = "served-prefill-unknown-test-model"
SERVED_MODEL_WITH_OLLAMA_OPT_OUT = "served-prefill-capable-test-model-with-ollama-opt-out"
SERVED_MODEL_WITH_ROUTER_REGISTERED_OLLAMA_ROW = "served-prefill-capable-test-model-with-empty-ollama-row"


@pytest.fixture(autouse=True)
def _synthetic_cost_map_entries() -> None:
    litellm.register_model(
        {
            PREFILL_MODEL: {"litellm_provider": "anthropic", "mode": "chat", "supports_assistant_prefill": True},
            NON_PREFILL_MODEL: {"litellm_provider": "openai", "mode": "chat"},
            SERVED_PREFILL_MODEL: {"litellm_provider": "deepseek", "mode": "chat", "supports_assistant_prefill": True},
            SERVED_NON_PREFILL_MODEL: {"litellm_provider": "deepseek", "mode": "chat"},
            SERVED_MODEL_WITH_OLLAMA_OPT_OUT: {
                "litellm_provider": "deepseek",
                "mode": "chat",
                "supports_assistant_prefill": True,
            },
            SERVED_MODEL_WITH_ROUTER_REGISTERED_OLLAMA_ROW: {
                "litellm_provider": "deepseek",
                "mode": "chat",
                "supports_assistant_prefill": True,
            },
            f"ollama_chat/{SERVED_MODEL_WITH_ROUTER_REGISTERED_OLLAMA_ROW}": {},
            f"ollama_chat/{SERVED_MODEL_WITH_OLLAMA_OPT_OUT}": {
                "litellm_provider": "ollama_chat",
                "mode": "chat",
                "supports_assistant_prefill": False,
            },
            CLAUDE_PREFILL_MODEL: {"litellm_provider": "anthropic", "mode": "chat", "supports_assistant_prefill": True},
            CLAUDE_NON_PREFILL_MODEL: {
                "litellm_provider": "anthropic",
                "mode": "chat",
                "supports_assistant_prefill": False,
            },
        },
        persist_across_reloads=False,
    )
    litellm.get_model_info.cache_clear()


def _deployment(model: str, dep_id: str) -> dict[str, object]:
    return {"litellm_params": {"model": model}, "model_info": {"id": dep_id}}


def test_deployment_supports_prefill_reads_capability():
    assert deployment_supports_prefill(_deployment(PREFILL_MODEL, "a")) is True
    assert deployment_supports_prefill(_deployment(NON_PREFILL_MODEL, "b")) is False
    assert deployment_supports_prefill({"litellm_params": {"model": PREFILL_MODEL}}) is True
    assert deployment_supports_prefill({"litellm_params": {"model": PREFILL_MODEL}, "model_info": "bogus"}) is True


@pytest.mark.parametrize(
    "model,expected",
    [
        (f"ollama_chat/{SERVED_PREFILL_MODEL}", True),
        (f"ollama/{SERVED_PREFILL_MODEL}", True),
        (f"ollama_chat/{SERVED_NON_PREFILL_MODEL}", False),
        (f"ollama_chat/{SERVED_MODEL_WITH_ROUTER_REGISTERED_OLLAMA_ROW}", True),
        (f"ollama_chat/{SERVED_MODEL_WITH_OLLAMA_OPT_OUT}", False),
        ("ollama_chat/model-with-no-row-anywhere", False),
        ("ollama_chat/", False),
        (f"openai/{SERVED_PREFILL_MODEL}", False),
    ],
)
def test_ollama_deployment_without_its_own_row_takes_the_served_models_prefill_support(model: str, expected: bool):
    assert deployment_supports_prefill(_deployment(model, "ollama")) is expected, model


def test_deployment_model_info_override_wins_over_cost_map():
    # model_info True opts in a model that is not in the cost map
    assert (
        deployment_supports_prefill(
            {"litellm_params": {"model": "vendor/custom-model"}, "model_info": {"supports_assistant_prefill": True}}
        )
        is True
    )
    # model_info False opts out a model the cost map would otherwise allow
    assert (
        deployment_supports_prefill(
            {"litellm_params": {"model": PREFILL_MODEL}, "model_info": {"supports_assistant_prefill": False}}
        )
        is False
    )
    # model_info without the key falls through to the cost map
    assert deployment_supports_prefill(_deployment(PREFILL_MODEL, "z")) is True


@pytest.mark.parametrize(
    "deployment,expected",
    [
        ({"litellm_params": {"model": "bedrock/arn:custom-import", "base_model": PREFILL_MODEL}}, True),
        ({"litellm_params": {"model": "azure/my-deployment"}, "model_info": {"base_model": PREFILL_MODEL}}, True),
        (
            {
                "litellm_params": {"model": "azure/my-deployment", "base_model": NON_PREFILL_MODEL},
                "model_info": {"base_model": PREFILL_MODEL},
            },
            True,
        ),
        (
            {
                "litellm_params": {"model": PREFILL_MODEL, "base_model": NON_PREFILL_MODEL},
                "model_info": {"base_model": NON_PREFILL_MODEL},
            },
            False,
        ),
    ],
    ids=[
        "litellm_params_base_model",
        "model_info_base_model",
        "model_info_base_model_wins",
        "base_model_wins_over_model",
    ],
)
def test_deployment_supports_prefill_reads_the_cost_map_key_of_the_base_model(deployment, expected):
    assert deployment_supports_prefill(deployment) is expected


def test_deployment_supports_prefill_rejects_malformed_deployments():
    assert deployment_supports_prefill({}) is False
    assert deployment_supports_prefill({"litellm_params": {}}) is False
    assert deployment_supports_prefill("not-a-dict") is False


@pytest.mark.asyncio
async def test_filter_is_noop_without_continuation_marker():
    """A normal (non-continuation) request must be passed through untouched, even
    if some deployments cannot prefill."""
    check = ContinuationPrefillDeploymentCheck()
    deployments = [_deployment(PREFILL_MODEL, "a"), _deployment(NON_PREFILL_MODEL, "b")]

    for request_kwargs in ({}, None, {MID_STREAM_CONTINUATION_KWARG: False}):
        result = await check.async_filter_deployments(
            model="group", healthy_deployments=deployments, messages=None, request_kwargs=request_kwargs
        )
        assert result == deployments


@pytest.mark.asyncio
async def test_filter_ignores_forged_client_flag():
    """A client cannot steer routing: a plain truthy value under the marker key
    (which the proxy could forward from the request body) is not the internal
    sentinel, so the filter leaves the deployment list untouched."""
    check = ContinuationPrefillDeploymentCheck()
    deployments = [_deployment(PREFILL_MODEL, "a"), _deployment(NON_PREFILL_MODEL, "b")]

    for forged in (True, "true", 1, {"any": "json"}):
        result = await check.async_filter_deployments(
            model="group",
            healthy_deployments=deployments,
            messages=None,
            request_kwargs={MID_STREAM_CONTINUATION_KWARG: forged},
        )
        assert result == deployments


@pytest.mark.asyncio
async def test_filter_keeps_only_prefill_capable_on_continuation():
    check = ContinuationPrefillDeploymentCheck()
    deployments = [_deployment(PREFILL_MODEL, "a"), _deployment(NON_PREFILL_MODEL, "b")]

    result = await check.async_filter_deployments(
        model="group",
        healthy_deployments=deployments,
        messages=None,
        request_kwargs={MID_STREAM_CONTINUATION_KWARG: MID_STREAM_CONTINUATION_MARKER},
    )
    assert [d["model_info"]["id"] for d in result] == ["a"]


@pytest.mark.asyncio
async def test_filter_empties_group_when_no_prefill_capable_deployment():
    """No prefill-capable deployment -> empty result, so the router advances the
    fallback chain and ultimately surfaces the original error."""
    check = ContinuationPrefillDeploymentCheck()
    deployments = [_deployment(NON_PREFILL_MODEL, "b"), _deployment(UNMAPPED_MODEL, "c")]

    result = await check.async_filter_deployments(
        model="group",
        healthy_deployments=deployments,
        messages=None,
        request_kwargs={MID_STREAM_CONTINUATION_KWARG: MID_STREAM_CONTINUATION_MARKER},
    )
    assert result == []


@pytest.mark.asyncio
async def test_filter_drops_deployments_whose_own_params_constrain_the_continuation():
    check = ContinuationPrefillDeploymentCheck()
    plain = _deployment(PREFILL_MODEL, "plain")
    constrained = [
        {"litellm_params": {"model": PREFILL_MODEL, **params}, "model_info": {"id": dep_id}}
        for dep_id, params in (
            ("json", {"response_format": {"type": "json_object"}}),
            ("two_choices", {"extra_body": {"n": 2}}),
            ("forced_tool", {"tool_choice": {"type": "function", "function": {"name": "f"}}}),
            ("merged_reasoning", {"merge_reasoning_content_in_choices": True}),
        )
    ]

    result = await check.async_filter_deployments(
        model="group",
        healthy_deployments=[plain, *constrained],
        messages=None,
        request_kwargs={MID_STREAM_CONTINUATION_KWARG: MID_STREAM_CONTINUATION_MARKER},
    )
    assert [d["model_info"]["id"] for d in result] == ["plain"]


def _text_chunk(text: str) -> litellm.ModelResponseStream:
    return litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": text}}])


@pytest.mark.parametrize(
    "prefill_content,fallback_texts,expected_texts",
    [
        ("Hello", ("", "Hel", "lo wor", "ld"), ("", "", " wor", "ld")),
        ("Hello", ("Hello",), ("",)),
        ("Hello", (" world",), (" world",)),
        ("Hello", ("Hel", "p me"), ("Hel", "p me")),
        ("Hello", ("Hel",), ("Hel",)),
        (
            [{"type": "text", "text": "Sure: "}, {"type": "text", "text": "Hello"}],
            ("Sure: Hello", " world"),
            ("", " world"),
        ),
    ],
    ids=[
        "echo_split_across_chunks_is_dropped",
        "exact_echo_then_end_is_dropped",
        "continuation_without_echo_passes_through",
        "near_echo_is_kept_in_order",
        "stream_ending_mid_match_is_kept",
        "content_block_prefill_echo_is_dropped",
    ],
)
@pytest.mark.asyncio
async def test_continuation_output_drops_only_a_full_echo_of_the_prefill(
    prefill_content, fallback_texts, expected_texts
):
    output = ContinuationOutput("Hello", {"role": "assistant", "content": prefill_content, "prefix": True}, "group", ())

    async def fallback_stream():
        for text in fallback_texts:
            yield _text_chunk(text)

    released = [chunk async for chunk in output.splice(fallback_stream())]

    assert tuple(chunk.choices[0].delta.content for chunk in released) == expected_texts


@pytest.mark.parametrize(
    "prefill,fallback_texts,expected_texts",
    [
        ("Transformers use ", ("self-attention",), ("self-attention",)),
        ("Hello ", ("Hello ", " world"), ("", "world")),
        ("Hello \n", ("\nworld",), ("\nworld",)),
        ("A.\n\n", ("\n Hi", "\nthere"), (" Hi", "\nthere")),
        ("\n\n", ("\nHi",), ("\nHi",)),
        ("\nHello\n", ("\n",), ("",)),
    ],
    ids=[
        "continuation_without_whitespace_passes_through",
        "echo_then_re_emitted_space_are_both_dropped",
        "different_whitespace_is_kept",
        "seam_ends_at_the_first_divergence",
        "whitespace_only_prefill_has_no_seam",
        "re_emitted_whitespace_at_stream_end_is_dropped",
    ],
)
@pytest.mark.asyncio
async def test_continuation_output_drops_only_whitespace_the_client_already_has(
    prefill, fallback_texts, expected_texts
):
    output = ContinuationOutput(prefill, {"role": "assistant", "content": prefill, "prefix": True}, "group", ())

    async def fallback_stream():
        for text in fallback_texts:
            yield _text_chunk(text)

    released = [chunk async for chunk in output.splice(fallback_stream())]

    assert tuple(chunk.choices[0].delta.content for chunk in released) == expected_texts


@pytest.mark.parametrize(
    "request_kwargs,expected",
    [
        ({"max_tokens": 100}, {"max_tokens": 70}),
        ({"max_tokens": 100, "max_completion_tokens": 40}, {"max_tokens": 70, "max_completion_tokens": 10}),
        ({}, {}),
        (
            {"max_tokens": 100, "extra_body": {"max_tokens": 50, "top_k": 3}},
            {"max_tokens": 70, "extra_body": {"max_tokens": 20, "top_k": 3}},
        ),
        ({"extra_body": {"max_completion_tokens": 45}}, {"extra_body": {"max_completion_tokens": 15}}),
        ({"extra_body": {"top_k": 3}}, {}),
    ],
    ids=[
        "max_tokens",
        "both_ceilings",
        "no_ceiling",
        "extra_body_max_tokens",
        "extra_body_only",
        "extra_body_no_ceiling",
    ],
)
def test_continuation_output_ceilings_take_the_emitted_tokens_off_every_ceiling_the_request_sends(
    request_kwargs, expected
):
    assert continuation_output_ceilings(request_kwargs, 30) == expected


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"max_tokens": 30},
        {"max_tokens": 20},
        {"max_tokens": 100, "max_completion_tokens": 30},
        {"max_tokens": 100, "extra_body": {"max_tokens": 30}},
    ],
    ids=["max_tokens_met", "max_tokens_exceeded", "one_of_two_met", "extra_body_met"],
)
def test_continuation_output_ceilings_decline_once_a_ceiling_has_no_tokens_left(request_kwargs):
    assert continuation_output_ceilings(request_kwargs, 30) is None


@respx.mock
def test_a_continuation_still_sends_the_extra_body_the_deployment_configures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx.post("https://gateway.internal/v1/chat/completions").respond(
        200,
        json={
            "id": "chatcmpl-continued",
            "object": "chat.completion",
            "created": 0,
            "model": "configured-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    request: Final = with_deployment_extra_body({"extra_body": {"model": "configured-model", "max_tokens": 45}})
    continued: Final = continuation_output_ceilings(request, 30)
    assert continued is not None

    litellm.completion(
        model="custom_openai/served-model",
        messages=[{"role": "user", "content": "continue"}],
        api_base="https://gateway.internal/v1",
        api_key="<API_KEY>",
        extra_body=continued["extra_body"],
    )

    assert json.loads(upstream.calls.last.request.content) == {
        "model": "configured-model",
        "messages": [{"role": "user", "content": "continue"}],
        "max_tokens": 15,
    }


@pytest.mark.parametrize(
    "sent,expected",
    [
        ({"text": {"format": {"type": "json_schema", "name": "n", "schema": {"type": "object"}}}}, True),
        ({"text": {"format": {"type": "json_object"}}}, True),
        ({"text": {"format": {"type": "text"}}}, False),
        ({"text": {"verbosity": "low"}}, False),
        ({"tool_choice": "required"}, True),
        ({"tool_choice": "auto"}, False),
        ({"tool_choice": {"type": "function", "name": "lookup"}}, True),
        ({"tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "f"}]}}, True),
        ({"tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "f"}]}}, True),
        ({"tool_choice": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}}}, True),
        ({"tool_choice": {"type": "web_search_preview"}}, True),
    ],
    ids=[
        "json_schema",
        "json_object",
        "text_format",
        "verbosity_only",
        "required_tool",
        "auto_tool",
        "forced_function",
        "allowed_tools_required",
        "allowed_tools_auto",
        "chat_allowed_tools_auto",
        "hosted_tool",
    ],
)
def test_constrains_continuation_reads_the_responses_text_format(sent, expected):
    assert constrains_continuation(sent) is expected


@pytest.mark.parametrize(
    "sent,expected",
    [
        ({"tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "f"}]}}, False),
        ({"tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "f"}]}}, True),
        ({"tool_choice": {"type": "function", "name": "lookup"}}, True),
        ({"tool_choice": {"type": "web_search_preview"}}, True),
        ({"tool_choice": "required"}, True),
        ({"tool_choice": "auto"}, False),
        (
            {
                "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": []},
                "text": {"format": {"type": "json_object"}},
            },
            True,
        ),
    ],
    ids=[
        "allowed_tools_auto",
        "allowed_tools_required",
        "forced_function",
        "hosted_tool",
        "required_tool",
        "auto_tool",
        "allowed_tools_auto_with_json",
    ],
)
def test_constrains_responses_continuation_lets_allowed_tools_in_auto_mode_answer_in_text(sent, expected):
    assert constrains_responses_continuation(sent) is expected


@pytest.mark.parametrize(
    "deployment,expected",
    [
        (_deployment(CLAUDE_PREFILL_MODEL, "a"), True),
        (_deployment(CLAUDE_NON_PREFILL_MODEL, "b"), False),
        (_deployment(PREFILL_MODEL, "c"), False),
        (
            {"litellm_params": {"model": "anthropic/support-model-v1"}, "model_info": {"id": "d", "base_model": CLAUDE_PREFILL_MODEL}},
            True,
        ),
    ],
    ids=["claude_with_prefill", "claude_without_prefill", "prefill_capable_but_not_claude", "claude_named_by_base_model"],
)
def test_deployment_takes_responses_prefill_only_on_claude_with_prefill(deployment, expected):
    assert deployment_takes_responses_prefill(deployment) is expected


def _continuation_kwargs() -> dict[str, object]:
    continuation = ResponsesContinuation("Count to 5.", "1, 2, ")
    return {RESPONSES_CONTINUATION_KWARG: continuation, "input": responses_continuation_input(continuation)}


@pytest.mark.parametrize(
    "prior_input,expected_prior",
    [
        (
            "Count to 5.",
            [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Count to 5."}]}],
        ),
        (
            [
                {"role": "user", "content": "Count to 5."},
                {"type": "function_call_output", "call_id": "c", "output": "x"},
            ],
            [
                {"role": "user", "content": "Count to 5."},
                {"type": "function_call_output", "call_id": "c", "output": "x"},
            ],
        ),
        (None, []),
    ],
    ids=["string_input", "item_list_input", "no_input"],
)
def test_responses_continuation_input_keeps_the_prior_input_then_the_partial_then_a_request_to_continue(
    prior_input, expected_prior
):
    built = responses_continuation_input(ResponsesContinuation(prior_input, "1, 2, "))

    partial = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "1, 2, "}]}
    assert built[:-1] == [*expected_prior, partial]
    assert built[-1]["role"] == "user"
    assert "already ends with whitespace" in built[-1]["content"][0]["text"]


def test_responses_continuation_request_asks_for_a_leading_space_only_after_a_word():
    built = responses_continuation_input(ResponsesContinuation("Hi", "Transformers use"))

    assert "begin with a space" in built[-1]["content"][0]["text"]


def test_responses_continuation_accumulates_across_hops():
    continuation = ResponsesContinuation("Count to 5.", "1, ").extended("2, ")

    assert continuation == ResponsesContinuation("Count to 5.", "1, 2, ")


@pytest.mark.parametrize(
    "deployment,expected_roles",
    [
        (_deployment(CLAUDE_PREFILL_MODEL, "a"), ["user", "assistant"]),
        (_deployment(CLAUDE_NON_PREFILL_MODEL, "b"), ["user", "assistant", "user"]),
        (_deployment(NON_PREFILL_MODEL, "c"), ["user", "assistant", "user"]),
    ],
    ids=["claude_prefill", "claude_without_prefill", "openai"],
)
def test_responses_continuation_input_for_shapes_the_input_for_the_deployment_that_serves_it(
    deployment, expected_roles
):
    shaped = responses_continuation_input_for(_continuation_kwargs(), deployment)

    assert [item["role"] for item in shaped] == expected_roles


def test_responses_continuation_input_for_keeps_what_the_router_stripped_from_the_input():
    continuation = ResponsesContinuation(
        [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
            {"role": "user", "content": "Count to 5."},
        ],
        "1, 2, ",
    )
    stripped_input = responses_continuation_input(continuation)[1:]

    shaped = responses_continuation_input_for(
        {RESPONSES_CONTINUATION_KWARG: continuation, "input": stripped_input}, _deployment(CLAUDE_PREFILL_MODEL, "a")
    )

    assert shaped == stripped_input[:-1]


def test_responses_continuation_input_for_leaves_an_input_without_its_request_to_continue_alone():
    kwargs = {**_continuation_kwargs(), "input": [{"role": "user", "content": "Count to 5."}]}

    assert responses_continuation_input_for(kwargs, _deployment(CLAUDE_PREFILL_MODEL, "a")) == kwargs["input"]


def test_responses_continuation_input_for_leaves_a_request_without_a_continuation_alone():
    kwargs = {"input": "Count to 5."}

    assert responses_continuation_input_for(kwargs, _deployment(CLAUDE_PREFILL_MODEL, "a")) == "Count to 5."


def _delta(text: str) -> OutputTextDeltaEvent:
    return OutputTextDeltaEvent(
        type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA, item_id="m", output_index=0, content_index=0, delta=text
    )


@pytest.mark.parametrize(
    "emitted,fallback_texts,expected_texts",
    [
        ("1, 2, ", (" 3, 4", ", 5"), ("3, 4", ", 5")),
        ("1, 2, ", (" ", " 3"), ("", " 3")),
        ("1, 2,", (" 3",), (" 3",)),
        ("1, 2, ", ("3",), ("3",)),
        ("A.\n\n", ("\n Hi",), (" Hi",)),
        ("", (" Hi",), (" Hi",)),
    ],
    ids=[
        "re_sent_space_is_dropped",
        "seam_split_across_events",
        "no_trailing_whitespace_keeps_the_space",
        "no_re_sent_space_passes_through",
        "seam_ends_at_the_first_divergence",
        "fresh_start_passes_through",
    ],
)
@pytest.mark.asyncio
async def test_responses_continuation_seam_drops_only_whitespace_the_client_already_has(
    emitted, fallback_texts, expected_texts
):
    async def fallback_stream():
        for text in fallback_texts:
            yield _delta(text)

    released = [event async for event in ResponsesContinuationSeam(emitted).splice(fallback_stream())]

    assert tuple(event.delta for event in released) == expected_texts
