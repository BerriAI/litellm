from collections.abc import Callable
from typing import Final

import pytest

import litellm
from litellm.constants import OPENAI_CONTAINER_MINIMUM_SESSION_FRACTION
from litellm.cost.shared.tool_call_cost_tracking import (
    StandardBuiltInToolCostTracking,
)
from litellm.types.llms.openai import FileSearchTool, ResponsesAPIResponse, WebSearchOptions
from litellm.types.utils import ModelResponse, ServerToolUse, StandardBuiltInToolsParams, Usage


def test_web_search_cost_low():
    web_search_options = WebSearchOptions(search_context_size="low")
    model_info = litellm.get_model_info("gpt-4o-search-preview")

    cost = StandardBuiltInToolCostTracking.get_cost_for_web_search(
        web_search_options=web_search_options, model_info=model_info
    )

    assert cost == model_info["search_context_cost_per_query"]["search_context_size_low"]


def test_web_search_cost_medium():
    web_search_options = WebSearchOptions(search_context_size="medium")
    model_info = litellm.get_model_info("gpt-4o-search-preview")

    cost = StandardBuiltInToolCostTracking.get_cost_for_web_search(
        web_search_options=web_search_options, model_info=model_info
    )

    assert cost == model_info["search_context_cost_per_query"]["search_context_size_medium"]


def test_web_search_cost_high():
    web_search_options = WebSearchOptions(search_context_size="high")
    model_info = litellm.get_model_info("gpt-4o-search-preview")

    cost = StandardBuiltInToolCostTracking.get_cost_for_web_search(
        web_search_options=web_search_options, model_info=model_info
    )

    assert cost == model_info["search_context_cost_per_query"]["search_context_size_high"]


def test_get_web_search_options_reads_tools_when_options_are_null() -> None:
    options: Final = StandardBuiltInToolCostTracking.get_web_search_options(
        {"web_search_options": None, "tools": [{"type": "web_search_preview"}]}
    )

    assert options == {"type": "web_search_preview"}


def test_get_web_search_options_accepts_non_list_tool_iterables():
    options = StandardBuiltInToolCostTracking.get_web_search_options({"tools": ({"type": "web_search_preview"},)})

    assert options == {"type": "web_search_preview"}


def test_get_file_search_tool_call_does_not_validate_tool_payload():
    tool = {"type": "file_search", "vector_store_ids": "not-a-list"}

    assert StandardBuiltInToolCostTracking.get_file_search_tool_call({"tools": [tool]}) == tool


# Test file search cost calculation
def test_file_search_cost():
    file_search = FileSearchTool(type="file_search")
    cost = StandardBuiltInToolCostTracking.get_cost_for_file_search(file_search=file_search)
    assert cost == 0.0025  # $2.50/1000 calls = 0.0025 per call


# Test edge cases
def test_none_inputs():
    # Test with None inputs
    assert StandardBuiltInToolCostTracking.get_cost_for_web_search(web_search_options=None, model_info=None) == 0.0
    assert StandardBuiltInToolCostTracking.get_cost_for_file_search(file_search=None) == 0.0


# Test the main get_cost_for_built_in_tools method
def test_get_cost_for_built_in_tools_web_search():
    model = "gpt-4"
    standard_built_in_tools_params = StandardBuiltInToolsParams(
        web_search_options=WebSearchOptions(search_context_size="medium")
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        usage=None,
        response_object=None,
        standard_built_in_tools_params=standard_built_in_tools_params,
    )

    assert isinstance(cost, float)


def test_get_cost_for_built_in_tools_file_search():
    """
    Test that the cost for a file search is 0.00 when no response object is provided
    """
    model = "gpt-4"
    standard_built_in_tools_params = StandardBuiltInToolsParams(file_search=FileSearchTool(type="file_search"))

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=None,
        usage=None,
        standard_built_in_tools_params=standard_built_in_tools_params,
    )

    assert cost == 0.00


def test_get_cost_for_anthropic_web_search_with_server_tool_use_dict():
    """
    Anthropic-compatible passthrough responses can construct Usage from a raw
    usage payload. Ensure dict server_tool_use values are normalized before
    built-in tool cost tracking reads server_tool_use.web_search_requests.
    """
    from litellm.types.utils import ServerToolUse, Usage

    usage = Usage(server_tool_use={"web_search_requests": 1})

    assert isinstance(usage.server_tool_use, ServerToolUse)
    assert StandardBuiltInToolCostTracking.response_object_includes_web_search_call(response_object=None, usage=usage)


def test_anthropic_web_search_zero_requests_from_raw_response_charges_zero():
    """
    Regression: a raw Anthropic dict reporting zero web search requests must price
    the call at zero rather than charging the default medium-tier fee.
    """
    model = "claude-3-7-sonnet-20250219"
    raw_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "server_tool_use": {"web_search_requests": 0},
        },
    }

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        usage=None,
        response_object=raw_response,
        custom_llm_provider="anthropic",
        standard_built_in_tools_params=None,
    )

    assert cost == 0.0


def test_anthropic_response_usage_block_preserves_server_tool_use():
    """
    Regression: AnthropicResponse.model_validate(...).model_dump() must keep
    server_tool_use so the /v1/messages logging fallback does not strip the
    web-search usage before cost tracking sees it.
    """
    from litellm.types.llms.anthropic import AnthropicResponse

    raw_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-7-sonnet-20250219",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "server_tool_use": {"web_search_requests": 2},
        },
    }

    dumped_usage = AnthropicResponse.model_validate(raw_response).model_dump()["usage"]

    assert dumped_usage["server_tool_use"] == {"web_search_requests": 2}


def test_completion_cost_includes_web_search_without_standard_built_in_tools_params():
    """
    Test that completion_cost includes web search cost even when
    standard_built_in_tools_params is None.

    Regression test: the early-exit guard `if standard_built_in_tools_params:`
    in completion_cost was skipping get_cost_for_built_in_tools entirely,
    causing under-counted costs for providers like Vertex AI Gemini that
    report web search usage via usage.prompt_tokens_details.web_search_requests.
    """
    from litellm.types.utils import Choices, Message, PromptTokensDetailsWrapper, Usage

    response = ModelResponse(
        id="test-id",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(content="test", role="assistant"),
            )
        ],
        created=1234567890,
        model="gemini-2.5-flash",
        object="chat.completion",
    )
    response.usage = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=1),
    )

    cost = litellm.completion_cost(
        completion_response=response,
        model="gemini-2.5-flash",
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    web_search_cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gemini-2.5-flash",
        usage=response.usage,
        response_object=response,
        standard_built_in_tools_params=None,
        custom_llm_provider="vertex_ai",
    )

    assert web_search_cost > 0, "Web search cost should be non-zero"
    assert cost >= web_search_cost, f"completion_cost ({cost}) should include web search cost ({web_search_cost})"


@pytest.mark.parametrize(
    "model",
    [
        "vertex_ai/gemini-3.1-flash-lite",  # resolves directly via get_model_info
        "gemini/gemini-3.1-flash-lite",  # provider-prefixed, resolves via model_cost fallback
    ],
)
def test_gemini_3x_web_search_billed_per_query(model, local_model_cost_map):
    """
    Gemini 3.x bills web search per individual query (web_search_billing_unit == "per_query"),
    so N searches cost N * $0.014.

    Regression for the bug where the billing unit was dropped between the pricing JSON and the
    cost calculator: the field was missing from the ModelInfoBase TypedDict and from the
    ModelInfoBase(...) constructor in _get_model_info_helper, so get_model_info returned it as
    None and cost_per_web_search_request fell back to the per_prompt clamp, collapsing N queries
    to a single charge. The "gemini/..." case additionally covers response_cost_calculator
    resolving a provider-prefixed model name that get_model_info cannot map under vertex_ai.
    """
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    web_search_requests = 2
    model_info = litellm.get_model_info(model)
    assert model_info["web_search_billing_unit"] == "per_query"
    per_query_cost = model_info["search_context_cost_per_query"]["search_context_size_medium"]
    expected_cost = per_query_cost * web_search_requests

    usage = Usage(
        prompt_tokens=11,
        completion_tokens=100,
        total_tokens=111,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=11, web_search_requests=web_search_requests),
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        usage=usage,
        response_object=None,
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    assert cost == pytest.approx(expected_cost), (
        f"Expected {web_search_requests} x ${per_query_cost} = ${expected_cost} per_query search fee, got ${cost}"
    )


def test_gemini_combined_search_and_maps_costs_are_additive(local_model_cost_map):
    """A prompt grounded with both Google Search and Google Maps pays both fees."""
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    model = "gemini/gemini-3.5-flash"
    model_info = litellm.get_model_info(model)
    search_rate = model_info["search_context_cost_per_query"]["search_context_size_medium"]
    maps_rate = model_info["google_maps_grounding_cost_per_query"]

    usage = Usage(
        prompt_tokens=15,
        completion_tokens=100,
        total_tokens=115,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            text_tokens=15, web_search_requests=2, google_maps_grounding_requests=1
        ),
    )
    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        usage=usage,
        response_object=None,
        custom_llm_provider="gemini",
        standard_built_in_tools_params=None,
    )
    assert cost == pytest.approx(search_rate * 2 + maps_rate)


def test_gemini_2x_web_search_still_billed_per_prompt(local_model_cost_map):
    """
    Gemini 2.x bills web search per grounded prompt: multiple internal queries are one flat
    $0.035 fee. Guards the per_prompt clamp against the per_query plumbing, which makes
    web_search_billing_unit always present on the resolved ModelInfo (None for 2.x), so the
    clamp must treat a None billing unit as per_prompt rather than skipping the clamp.
    """
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    model = "vertex_ai/gemini-2.5-flash"
    model_info = litellm.get_model_info(model)
    assert not model_info.get("web_search_billing_unit")
    expected_cost = model_info["search_context_cost_per_query"]["search_context_size_medium"]

    usage = Usage(
        prompt_tokens=11,
        completion_tokens=100,
        total_tokens=111,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=11, web_search_requests=2),
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        usage=usage,
        response_object=None,
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    assert cost == pytest.approx(expected_cost), (
        f"Expected flat ${expected_cost} per_prompt search fee (2 queries clamped to 1), got ${cost}"
    )


def test_web_search_provider_prefix_fallback_does_not_misprice_non_gemini_model(
    local_model_cost_map,
):
    """
    Regression for the provider-prefix fallback in _handle_web_search_cost. When the initial
    get_model_info lookup fails for a "/"-containing model, the retry re-resolves model_info from
    the prefix and must adopt that prefix's provider for routing. Otherwise an unrelated model
    (here Azure, which carries no web search pricing) is re-resolved but still routed through
    the request's vertex_ai Gemini calculator, which charges its $0.035 per_prompt default for a
    model that should cost nothing for web search.
    """
    from litellm.types.utils import PromptTokensDetailsWrapper, Usage

    model = "azure/gpt-4o"
    model_info = litellm.get_model_info(model)
    assert model_info["litellm_provider"] == "azure"
    assert not model_info.get("search_context_cost_per_query")

    usage = Usage(
        prompt_tokens=11,
        completion_tokens=100,
        total_tokens=111,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=11, web_search_requests=2),
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        usage=usage,
        response_object=None,
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    assert cost == 0.0, (
        "A non-Gemini provider-prefixed model with no web search pricing must not be charged "
        f"the vertex_ai per_prompt default via the prefix fallback, got ${cost}"
    )


def _openai_responses_with_web_search_calls(model, num_calls):
    from openai.types.responses.response_function_web_search import (
        ActionSearch,
        ResponseFunctionWebSearch,
    )

    output = [
        ResponseFunctionWebSearch(
            id=f"ws_{i}",
            type="web_search_call",
            status="completed",
            action=ActionSearch(type="search", query="latest news"),
        )
        for i in range(num_calls)
    ]
    return ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model=model,
        object="response",
        output=output,
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def test_openai_responses_web_search_multiplied_by_call_count(local_model_cost_map):
    """
    Regression for LIT-5013 bug 2: web_search_call detection was binary, so a Responses output with
    multiple web searches was charged once. gpt-4o-search-preview carries per-call pricing; N calls
    must bill N times, and a single call must still bill exactly once.
    """
    from litellm.types.utils import Usage

    model = "gpt-4o-search-preview"
    per_call = litellm.get_model_info(model)["search_context_cost_per_query"]["search_context_size_medium"]
    usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    for num_calls in (1, 3):
        response = _openai_responses_with_web_search_calls(model, num_calls=num_calls)
        cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
            model=model,
            response_object=response,
            usage=usage,
            custom_llm_provider="openai",
            standard_built_in_tools_params=None,
        )
        assert cost == pytest.approx(num_calls * per_call), (
            f"{num_calls} web searches must bill {num_calls} x ${per_call}, got ${cost}"
        )


def test_web_search_call_count_reads_dict_output_items(local_model_cost_map):
    """
    Regression: output items that fail OpenAI SDK validation (e.g. xAI web_search_call
    items without an "action" field) stay plain dicts in the output union. The per-call
    counter must read their "type" key like the detection gate does, instead of flooring
    a multi-search response to a single billable search.
    """
    from litellm.types.utils import Usage

    model = "gpt-4o-search-preview"
    per_call = litellm.get_model_info(model)["search_context_cost_per_query"]["search_context_size_medium"]

    response = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 1754900000,
            "model": model,
            "object": "response",
            "status": "completed",
            "output": [{"type": "web_search_call", "id": f"ws_{i}", "status": "completed"} for i in range(3)],
        }
    )
    assert all(isinstance(item, dict) for item in response.output)

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=response,
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    assert cost == pytest.approx(3 * per_call), f"3 dict-shaped web searches must bill 3 x ${per_call}, got ${cost}"


# Note: File search integration test removed due to complex annotation detection logic
# The unit tests in test_azure_assistant_cost_tracking.py provide comprehensive coverage


def test_response_includes_output_type_reads_dict_output_items():
    """
    Regression: output items that fail OpenAI SDK validation (e.g. xAI web_search_call
    items without an "action" field) stay plain dicts in the output union. The gate must
    read their "type" key instead of returning False and skipping the web search fee.
    """

    response = ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 1754900000,
            "model": "grok-4",
            "object": "response",
            "status": "completed",
            "output": [{"type": "web_search_call", "id": "ws_1", "status": "completed"}],
        }
    )

    assert isinstance(response.output[0], dict)
    assert StandardBuiltInToolCostTracking.response_includes_output_type(
        response_object=response, output_type="web_search_call"
    )
    assert not StandardBuiltInToolCostTracking.response_includes_output_type(
        response_object=response, output_type="file_search_call"
    )


def test_web_search_gate_reads_server_side_tool_usage_details_without_citations():
    """
    Regression: xAI chat responses bridged from the Responses API only carry
    usage.server_side_tool_usage_details; a searched answer with no url_citation
    annotations must still be billed for its web search calls.
    """
    from litellm.cost.chat.providers.xai import _DEFAULT_WEB_SEARCH_COST_PER_CALL
    from litellm.types.utils import Usage

    usage = Usage(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        server_side_tool_usage_details={"web_search_calls": 3},
    )
    response = ModelResponse(model="xai/grok-4.5")

    assert StandardBuiltInToolCostTracking.response_object_includes_web_search_call(
        response_object=response, usage=usage
    )
    assert not StandardBuiltInToolCostTracking.response_object_includes_web_search_call(
        response_object=response,
        usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="xai/grok-4.5",
        response_object=response,
        usage=usage,
        custom_llm_provider="xai",
        standard_built_in_tools_params=None,
    )
    assert cost == 3 * _DEFAULT_WEB_SEARCH_COST_PER_CALL


_BEDROCK_MANTLE_WEB_SEARCH_MODELS = (
    "bedrock_mantle/openai.gpt-5.6-sol",
    "bedrock_mantle/openai.gpt-5.6-terra",
    "bedrock_mantle/openai.gpt-5.6-luna",
    "bedrock_mantle/openai.gpt-5.5",
    "bedrock_mantle/openai.gpt-5.4",
)

_BEDROCK_MANTLE_WEB_SEARCH_RATE = 0.012


def _openai_responses_response(model, output, usage=None, tools=None):
    return ResponsesAPIResponse.model_validate(
        {
            "id": "resp_1",
            "created_at": 1754900000,
            "model": model,
            "object": "response",
            "status": "completed",
            "output": output,
            "usage": usage or {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            **({"tools": tools} if tools is not None else {}),
        }
    )


_ASSISTANT_MESSAGE_OUTPUT_ITEM = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "done", "annotations": []}],
}

_GPT_IMAGE_1_HIGH_1024_COST_KEY = "high/1024-x-1024/gpt-image-1"
_GPT_IMAGE_1_TOOLS = [{"type": "image_generation", "model": "gpt-image-1"}]


@pytest.mark.parametrize("custom_llm_provider", ["openai", None])
def test_responses_image_generation_call_billed_as_tool_usage_cost(local_model_cost_map, custom_llm_provider):
    """A completed image_generation_call bills at the tools[].model rate for its quality/size, provider given or inferred."""
    expected_image_cost = litellm.model_cost[_GPT_IMAGE_1_HIGH_1024_COST_KEY]["input_cost_per_image"]
    response = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "quality": "high",
                "size": "1024x1024",
                "result": "AAAA",
            },
            dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM),
        ],
        tools=_GPT_IMAGE_1_TOOLS,
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider=custom_llm_provider,
        standard_built_in_tools_params=None,
    )

    assert cost > 0
    assert cost == pytest.approx(expected_image_cost)


def test_responses_image_generation_call_without_tool_model_bills_zero(local_model_cost_map):
    """With no tools[].model to price against, the image tool part bills $0 instead of guessing a model or raising."""
    response = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "quality": "high",
                "size": "1024x1024",
                "result": "AAAA",
            }
        ],
        usage=_image_gen_token_usage(10, 0, 50, 0),
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    assert cost == 0.0


def test_responses_web_search_and_image_generation_costs_are_additive(local_model_cost_map):
    """A response billed for web search must still also bill its image_generation_call items."""
    model = "gpt-4o-search-preview"
    image_cost = litellm.model_cost[_GPT_IMAGE_1_HIGH_1024_COST_KEY]["input_cost_per_image"]
    image_item = {
        "type": "image_generation_call",
        "id": "ig_1",
        "status": "completed",
        "quality": "high",
        "size": "1024x1024",
        "result": "AAAA",
    }
    web_search_item = {"type": "web_search_call", "id": "ws_1", "status": "completed"}

    combined = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=_openai_responses_response(model, [web_search_item, image_item], tools=_GPT_IMAGE_1_TOOLS),
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )
    web_search_only = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=_openai_responses_response(model, [web_search_item]),
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )
    image_only = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=_openai_responses_response(model, [image_item], tools=_GPT_IMAGE_1_TOOLS),
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    assert image_only == pytest.approx(image_cost)
    assert web_search_only > 0
    assert combined == pytest.approx(web_search_only + image_only)


def test_responses_web_search_and_file_search_costs_are_additive(local_model_cost_map: None) -> None:
    model: Final = "gpt-4o-search-preview"
    tools: Final = StandardBuiltInToolsParams(file_search=FileSearchTool(type="file_search"))
    web_search: Final[dict[str, object]] = {"type": "web_search_call", "id": "ws_1", "status": "completed"}
    file_search: Final[dict[str, object]] = {
        "type": "file_search_call",
        "id": "fs_1",
        "status": "completed",
        "queries": ["test"],
    }

    def tool_cost(*output: dict[str, object]) -> float:
        return StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
            model=model,
            response_object=_openai_responses_response(model, list(output)),
            custom_llm_provider="openai",
            standard_built_in_tools_params=tools,
        )

    web_cost: Final = tool_cost(web_search)
    file_cost: Final = tool_cost(file_search)
    assert web_cost > 0
    assert file_cost > 0
    assert tool_cost(web_search, file_search) == pytest.approx(web_cost + file_cost)


def _file_search_tool_cost(model: str, provider: str, statuses: list[str]) -> float:
    output: Final[list[dict[str, object]]] = [
        {"type": "file_search_call", "id": f"fs_{index}", "status": status, "queries": ["test"]}
        for index, status in enumerate(statuses)
    ]
    return StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=_openai_responses_response(model, output),
        custom_llm_provider=provider,
        standard_built_in_tools_params=StandardBuiltInToolsParams(file_search=FileSearchTool(type="file_search")),
    )


@pytest.mark.parametrize("model", ["gpt-4.1-mini", "gpt-4o-search-preview"])
def test_responses_file_search_cost_scales_with_file_search_calls_that_ran(
    local_model_cost_map: None, model: str
) -> None:
    one_call: Final = _file_search_tool_cost(model, "openai", ["completed"])
    assert one_call > 0
    assert _file_search_tool_cost(model, "openai", ["completed"] * 4) == pytest.approx(4 * one_call)
    assert _file_search_tool_cost(model, "openai", ["completed", "completed", "searching"]) == pytest.approx(
        2 * one_call
    )
    assert _file_search_tool_cost(model, "openai", ["completed", "incomplete"]) == pytest.approx(2 * one_call)
    assert _file_search_tool_cost(model, "openai", ["incomplete"]) == pytest.approx(one_call)


def test_responses_file_search_cost_stays_one_fee_for_other_providers(local_model_cost_map: None) -> None:
    assert _file_search_tool_cost("grok-4", "xai", ["completed"] * 4) == pytest.approx(
        _file_search_tool_cost("grok-4", "xai", ["completed"])
    )


def _file_search_calls(count: int) -> list[dict[str, object]]:
    return [
        {"type": "file_search_call", "id": f"fs_{i}", "status": "completed", "queries": ["test"]} for i in range(count)
    ]


def _code_run(container_id: str) -> dict[str, object]:
    return {
        "type": "code_interpreter_call",
        "id": f"ci_{container_id}",
        "status": "completed",
        "code": "print(1)",
        "container_id": container_id,
        "outputs": [],
    }


def _code_interpreter(**container: object) -> dict[str, object]:
    return {"type": "code_interpreter", "container": {"type": "auto", **container}}


_CALLER_CREATED_CONTAINER: Final[dict[str, object]] = {"type": "code_interpreter", "container": "cntr_1"}
# What the provider was sent when LiteLLM runs the code in its own sandbox
_SANDBOX_FUNCTION_TOOL: Final[dict[str, object]] = {
    "type": "function",
    "name": "litellm_code_execution",
    "parameters": {},
    "strict": False,
}


@pytest.mark.parametrize(
    ("tool", "container_ids", "provider", "gigabytes_billed"),
    [
        pytest.param(_code_interpreter(), ("cntr_1",), "openai", 1, id="default-size"),
        pytest.param(_code_interpreter(memory_limit=None), ("cntr_1",), "openai", 1, id="null-size"),
        pytest.param(_code_interpreter(memory_limit="4g"), ("cntr_1",), "openai", 4, id="4g"),
        pytest.param(_code_interpreter(memory_limit="64g"), ("cntr_1",), "openai", 64, id="64g"),
        pytest.param(_code_interpreter(), ("cntr_1", "cntr_1"), "openai", 1, id="two-runs-in-one-container"),
        pytest.param(_code_interpreter(), ("cntr_1", "cntr_2"), "openai", 2, id="two-containers"),
        pytest.param(_code_interpreter(), (), "openai", 0, id="no-code-ran"),
        pytest.param(_CALLER_CREATED_CONTAINER, ("cntr_1",), "openai", 0, id="charged-at-creation"),
        pytest.param(_SANDBOX_FUNCTION_TOOL, ("cntr_1",), "openai", 0, id="litellm-sandbox"),
        pytest.param(_code_interpreter(), ("cntr_1",), "azure", 0, id="azure-session-fee"),
        pytest.param(_code_interpreter(), ("cntr_1",), "xai", 0, id="another-provider"),
    ],
)
def test_responses_code_interpreter_bills_each_openai_container_once(
    local_model_cost_map: None,
    tool: dict[str, object],
    container_ids: tuple[str, ...],
    provider: str,
    gigabytes_billed: int,
) -> None:
    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-6.3-astra",
        response_object=_openai_responses_response(
            "gpt-6.3-astra", [_code_run(container_id) for container_id in container_ids], tools=[tool]
        ),
        custom_llm_provider=provider,
    )

    session_price: Final = litellm.model_cost["openai/container"]["code_interpreter_cost_per_session"]
    assert session_price > 0
    assert cost == pytest.approx(gigabytes_billed * session_price * OPENAI_CONTAINER_MINIMUM_SESSION_FRACTION)


@pytest.mark.parametrize(
    ("answered_tool", "requested_memory_limit", "container_ids", "gigabytes_billed"),
    [
        pytest.param(_code_interpreter(memory_limit=None), "4g", ("cntr_1",), 4, id="size-from-the-request"),
        pytest.param(_code_interpreter(), "4g", ("cntr_1",), 4, id="streamed-answer-without-the-field"),
        pytest.param(_code_interpreter(memory_limit=None), None, ("cntr_1",), 1, id="no-size-anywhere"),
        pytest.param(_code_interpreter(memory_limit="16g"), "4g", ("cntr_1",), 16, id="the-answer-wins"),
        pytest.param(
            _code_interpreter(memory_limit=None), "4g", ("cntr_1", "cntr_1"), 4, id="two-runs-in-one-container"
        ),
        pytest.param(_code_interpreter(memory_limit=None), "4g", ("cntr_1", "cntr_2"), 8, id="two-containers"),
        pytest.param(_code_interpreter(memory_limit=None), "4g", (), 0, id="no-code-ran"),
        pytest.param(_CALLER_CREATED_CONTAINER, "4g", ("cntr_1",), 0, id="charged-at-creation"),
    ],
)
def test_responses_container_size_falls_back_to_the_request(
    local_model_cost_map: None,
    answered_tool: dict[str, object],
    requested_memory_limit: str | None,
    container_ids: tuple[str, ...],
    gigabytes_billed: int,
) -> None:
    """OpenAI answers `"memory_limit": null` for a container it made with 4 GB, so only the request says 4."""
    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-6.3-astra",
        response_object=_openai_responses_response(
            "gpt-6.3-astra", [_code_run(container_id) for container_id in container_ids], tools=[answered_tool]
        ),
        custom_llm_provider="openai",
        standard_built_in_tools_params=(
            None
            if requested_memory_limit is None
            else StandardBuiltInToolsParams(code_interpreter_memory_limit=requested_memory_limit)
        ),
    )

    session_price: Final = litellm.model_cost["openai/container"]["code_interpreter_cost_per_session"]
    assert cost == pytest.approx(gigabytes_billed * session_price * OPENAI_CONTAINER_MINIMUM_SESSION_FRACTION)


@pytest.mark.parametrize(
    ("tools", "memory_limit"),
    [
        pytest.param([_code_interpreter(memory_limit="4g")], "4g", id="auto-container-with-a-size"),
        pytest.param([{"type": "file_search"}, _code_interpreter(memory_limit="16g")], "16g", id="after-another-tool"),
        pytest.param(
            [_code_interpreter(memory_limit="4g"), _code_interpreter(memory_limit="64g")], "4g", id="first-tool"
        ),
        pytest.param([_code_interpreter()], None, id="no-size"),
        pytest.param([_CALLER_CREATED_CONTAINER], None, id="container-by-id"),
        pytest.param([_SANDBOX_FUNCTION_TOOL], None, id="no-code-interpreter"),
        pytest.param(None, None, id="no-tools"),
    ],
)
def test_get_code_interpreter_memory_limit_reads_the_requested_size(
    tools: list[dict[str, object]] | None, memory_limit: str | None
) -> None:
    assert StandardBuiltInToolCostTracking.get_code_interpreter_memory_limit({"tools": tools}) == memory_limit


def test_responses_requested_container_size_reaches_completion_cost(local_model_cost_map: None) -> None:
    def cost(tool_params: StandardBuiltInToolsParams | None) -> float:
        return litellm.completion_cost(
            completion_response=_openai_responses_response(
                "gpt-6.3-astra", [_code_run("cntr_1")], tools=[_code_interpreter(memory_limit=None)]
            ),
            model="gpt-6.3-astra",
            custom_llm_provider="openai",
            standard_built_in_tools_params=tool_params,
        )

    one_gigabyte: Final = cost(None) - litellm.completion_cost(
        completion_response=_openai_responses_response("gpt-6.3-astra", [], tools=[_code_interpreter()]),
        model="gpt-6.3-astra",
        custom_llm_provider="openai",
    )
    assert one_gigabyte > 0
    assert cost(StandardBuiltInToolsParams(code_interpreter_memory_limit="4g")) - cost(None) == pytest.approx(
        3 * one_gigabyte
    )


def test_responses_container_and_file_search_costs_are_additive(local_model_cost_map: None) -> None:
    def cost(*output: dict[str, object]) -> float:
        return litellm.completion_cost(
            completion_response=_openai_responses_response("gpt-6.3-astra", list(output), tools=[_code_interpreter()]),
            model="gpt-6.3-astra",
            custom_llm_provider="openai",
            standard_built_in_tools_params=StandardBuiltInToolsParams(file_search=FileSearchTool(type="file_search")),
        )

    tokens: Final = cost()
    container: Final = cost(_code_run("cntr_1")) - tokens
    searches: Final = cost(*_file_search_calls(2)) - tokens
    assert container > 0
    assert searches > 0
    assert cost(_code_run("cntr_1"), *_file_search_calls(2)) == pytest.approx(tokens + container + searches)


def test_responses_container_without_a_configured_price_bills_zero(local_model_cost_map: None) -> None:
    del litellm.model_cost["openai/container"]

    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-6.3-astra",
        response_object=_openai_responses_response("gpt-6.3-astra", [_code_run("cntr_1")], tools=[_code_interpreter()]),
        custom_llm_provider="openai",
    )

    assert cost == 0.0


def test_responses_incomplete_image_generation_call_not_billed(local_model_cost_map):
    """A failed image_generation_call produced no billable image, so it must cost $0."""
    response = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "failed",
                "quality": "high",
                "size": "1024x1024",
                "result": None,
            },
            dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM),
        ],
        tools=_GPT_IMAGE_1_TOOLS,
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    assert cost == 0.0


def test_completion_cost_includes_responses_image_generation_tool_cost(local_model_cost_map):
    """The image tool fee must flow through completion_cost on top of the token-only baseline."""
    image_item = {
        "type": "image_generation_call",
        "id": "ig_1",
        "status": "completed",
        "quality": "high",
        "size": "1024x1024",
        "result": "AAAA",
    }
    response_with_image = _openai_responses_response(
        "gpt-5", [image_item, dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM)], tools=_GPT_IMAGE_1_TOOLS
    )
    response_without_image = _openai_responses_response("gpt-5", [dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM)])

    cost_with_image = litellm.completion_cost(
        completion_response=response_with_image,
        model="gpt-5",
        custom_llm_provider="openai",
        call_type="aresponses",
    )
    cost_without_image = litellm.completion_cost(
        completion_response=response_without_image,
        model="gpt-5",
        custom_llm_provider="openai",
        call_type="aresponses",
    )

    assert cost_with_image > cost_without_image
    assert cost_with_image - cost_without_image == pytest.approx(
        litellm.model_cost[_GPT_IMAGE_1_HIGH_1024_COST_KEY]["input_cost_per_image"]
    )


def test_responses_usage_tool_usage_web_search_billed_without_output_item(local_model_cost_map):
    """usage.tool_usage.web_search.num_requests bills web search even when no web_search_call item is present."""
    model = "gpt-5.4-mini"
    per_call = litellm.get_model_info(model)["search_context_cost_per_query"]["search_context_size_medium"]

    for num_requests in (1, 2):
        response = _openai_responses_response(
            model,
            [dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM)],
            usage={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "tool_usage": {"web_search": {"num_requests": num_requests}},
            },
        )
        cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
            model=model,
            response_object=response,
            usage=None,
            custom_llm_provider="openai",
            standard_built_in_tools_params=None,
        )
        assert cost == pytest.approx(num_requests * per_call)


@pytest.mark.parametrize("model", ["azure/gpt-5-mini", "azure/gpt-5.6-luna"])
def test_azure_responses_web_search_billed_per_bing_request(local_model_cost_map, model):
    """Azure OpenAI web_search is Grounding with Bing: $0.014 per reported Bing request, including rows
    whose OpenAI twin prices search but the Azure row used to bill it at $0."""
    for num_requests in (1, 5):
        response = _openai_responses_response(
            model,
            [dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM)],
            usage={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "tool_usage": {"web_search": {"num_requests": num_requests}},
            },
        )
        cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
            model=model,
            response_object=response,
            usage=None,
            custom_llm_provider="azure",
            standard_built_in_tools_params=None,
        )
        assert cost == pytest.approx(num_requests * 0.014)


def _image_gen_token_usage(input_text, input_image, output_image, output_text):
    return {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "tool_usage": {
            "image_gen": {
                "input_tokens": input_text + input_image,
                "output_tokens": output_image + output_text,
                "total_tokens": input_text + input_image + output_image + output_text,
                "input_tokens_details": {"image_tokens": input_image, "text_tokens": input_text},
                "output_tokens_details": {"image_tokens": output_image, "text_tokens": output_text},
            }
        },
    }


def _expected_image_gen_token_cost(model_info, input_text, input_image, output_image, output_text):
    return (
        input_text * (model_info.get("input_cost_per_token") or 0)
        + input_image * (model_info.get("input_cost_per_image_token") or 0)
        + output_image * (model_info.get("output_cost_per_image_token") or 0)
        + output_text * (model_info.get("output_cost_per_token") or 0)
    )


def test_responses_image_tool_model_from_tools_bills_token_usage(local_model_cost_map):
    """The image tool's tools[].model is used and usage.tool_usage.image_gen tokens bill at that model's rates."""
    tool_model = "gpt-image-2"
    model_info = litellm.get_model_info(tool_model, custom_llm_provider="openai")
    tools = [{"type": "image_generation", "model": tool_model, "quality": "low", "size": "1024x1024"}]
    output = [
        {
            "type": "image_generation_call",
            "id": "ig_1",
            "status": "completed",
            "quality": "low",
            "size": "1024x1024",
            "result": "AAAA",
        },
        dict(_ASSISTANT_MESSAGE_OUTPUT_ITEM),
    ]

    response = _openai_responses_response("gpt-5", output, usage=_image_gen_token_usage(10, 0, 50, 0), tools=tools)
    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )
    assert cost > 0
    assert cost == pytest.approx(_expected_image_gen_token_cost(model_info, 10, 0, 50, 0))

    response_more_tokens = _openai_responses_response(
        "gpt-5", output, usage=_image_gen_token_usage(10, 0, 80, 0), tools=tools
    )
    cost_more = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response_more_tokens,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )
    assert cost_more != cost
    assert cost_more == pytest.approx(_expected_image_gen_token_cost(model_info, 10, 0, 80, 0))


def test_responses_zero_image_gen_tokens_fall_back_to_per_image_pricing(local_model_cost_map):
    """An all-zero image_gen usage block keeps the per-image path for the tool's model/quality/size."""
    tool_model = "gpt-image-1"
    quality = "low"
    size = "1024x1024"
    tools = [{"type": "image_generation", "model": tool_model, "quality": quality, "size": size}]
    response = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "quality": quality,
                "size": size,
                "result": "AAAA",
            }
        ],
        usage=_image_gen_token_usage(0, 0, 0, 0),
        tools=tools,
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    from litellm.cost.shared.image_pricing import default_image_cost_calculator

    assert cost == pytest.approx(
        default_image_cost_calculator(
            model=tool_model,
            custom_llm_provider="openai",
            quality=quality,
            n=1,
            size=size,
        )
    )
    assert cost > 0


def test_responses_auto_size_image_generation_call_billed_at_default_size(local_model_cost_map):
    """An image_generation_call with size "auto" bills at the default size instead of erroring to $0."""
    from litellm.cost.shared.image_pricing import default_image_cost_calculator

    response = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "quality": "high",
                "size": "auto",
                "result": "AAAA",
            }
        ],
        tools=_GPT_IMAGE_1_TOOLS,
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    assert cost == pytest.approx(
        default_image_cost_calculator(
            model="gpt-image-1",
            custom_llm_provider="openai",
            quality="high",
            n=1,
            size=None,
        )
    )
    assert cost > 0


def test_responses_image_gen_total_without_token_details_falls_back_to_per_image(local_model_cost_map):
    """A positive image_gen total with no token details falls back to per-image pricing, not $0."""
    tool_model = "gpt-image-1"
    quality = "low"
    size = "1024x1024"
    response = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "quality": quality,
                "size": size,
                "result": "AAAA",
            }
        ],
        usage={
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "tool_usage": {"image_gen": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10}},
        },
        tools=[{"type": "image_generation", "model": tool_model, "quality": quality, "size": size}],
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    from litellm.cost.shared.image_pricing import default_image_cost_calculator

    assert cost == pytest.approx(
        default_image_cost_calculator(
            model=tool_model,
            custom_llm_provider="openai",
            quality=quality,
            n=1,
            size=size,
        )
    )
    assert cost > 0


@pytest.mark.parametrize(
    ("model_key", "web_search_requests", "medium_cost_per_query", "expected_cost"),
    [
        ("azure_ai/claude-haiku-4-5", 2, 0.01, 0.02),
        ("azure_ai/claude-sonnet-4-5", 3, 0.01, 0.03),
        ("azure_ai/claude-haiku-4-5", 1, 0.01, 0.01),
        ("azure_ai/claude-haiku-4-5", 2, 0.0, 0.0),
        ("4d696a77-1451-438a-85be-9750c7fb4eb7", 2, 0.01, 0.02),
        ("4d696a77-1451-438a-85be-9750c7fb4eb7", 3, 0.01, 0.03),
        ("4d696a77-1451-438a-85be-9750c7fb4eb7", 2, 0.0, 0.0),
    ],
)
def test_azure_ai_claude_web_search_billed_per_server_tool_use_request(
    model_key: str, web_search_requests: int, medium_cost_per_query: float, expected_cost: float
) -> None:
    from litellm.llms import get_cost_for_web_search_request
    from litellm.types.utils import ModelInfo, SearchContextCostPerQuery, ServerToolUse, Usage

    model_info = ModelInfo(
        key=model_key,
        litellm_provider="azure_ai",
        mode="chat",
        max_tokens=None,
        max_input_tokens=None,
        max_output_tokens=None,
        input_cost_per_token=1e-6,
        output_cost_per_token=5e-6,
        search_context_cost_per_query=SearchContextCostPerQuery(search_context_size_medium=medium_cost_per_query),
    )
    usage = Usage(
        prompt_tokens=1840,
        completion_tokens=412,
        total_tokens=2252,
        server_tool_use=ServerToolUse(web_search_requests=web_search_requests),
    )

    cost = get_cost_for_web_search_request(custom_llm_provider="azure_ai", usage=usage, model_info=model_info)

    assert cost == pytest.approx(expected_cost), (
        f"azure_ai claude must bill {web_search_requests} searches at {medium_cost_per_query} each, got {cost}"
    )


def test_azure_ai_non_claude_web_search_keeps_generic_fallback() -> None:
    from litellm.llms import get_cost_for_web_search_request
    from litellm.types.utils import ModelInfo, SearchContextCostPerQuery, Usage

    model_info = ModelInfo(
        key="azure_ai/gpt-5.4-mini-2026-03-17",
        litellm_provider="azure_ai",
        mode="chat",
        max_tokens=None,
        max_input_tokens=None,
        max_output_tokens=None,
        input_cost_per_token=1e-6,
        output_cost_per_token=5e-6,
        search_context_cost_per_query=SearchContextCostPerQuery(search_context_size_medium=0.01),
    )
    usage = Usage(prompt_tokens=1840, completion_tokens=412, total_tokens=2252)

    assert get_cost_for_web_search_request(custom_llm_provider="azure_ai", usage=usage, model_info=model_info) is None


def _register_priced_deployment(
    model: str, search_cost_per_query: float | None, deployment_id: str | None = None
) -> str:
    from litellm import Router

    token_rates: Final = {"input_cost_per_token": 3e-6, "output_cost_per_token": 1.5e-5}
    search_rates: Final = (
        {}
        if search_cost_per_query is None
        else {
            "search_context_cost_per_query": {
                "search_context_size_low": search_cost_per_query,
                "search_context_size_medium": search_cost_per_query,
                "search_context_size_high": search_cost_per_query,
            }
        }
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "priced-deployment",
                "litellm_params": {"model": model, "api_key": "k", "vertex_project": "p", "vertex_location": "global"},
                "model_info": {**token_rates, **search_rates, **({} if deployment_id is None else {"id": deployment_id})},
            }
        ]
    )
    return router.model_list[0]["model_info"]["id"]


def _claude_chat_response(
    web_search_requests: int, model: str = "claude-sonnet-5-5"
) -> tuple[object, Usage | None]:
    usage: Final = Usage(
        prompt_tokens=1840,
        completion_tokens=412,
        total_tokens=2252,
        server_tool_use=ServerToolUse(web_search_requests=web_search_requests),
    )
    return ModelResponse(model=model, usage=usage), usage


def _claude_messages_response(
    web_search_requests: int, model: str = "claude-sonnet-5-5"
) -> tuple[object, Usage | None]:
    return {
        "id": "msg_vertex_claude_web_search",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "scripted answer"}],
        "usage": {
            "input_tokens": 1840,
            "output_tokens": 412,
            "server_tool_use": {"web_search_requests": web_search_requests},
        },
    }, None


@pytest.mark.parametrize("build_response", [_claude_chat_response, _claude_messages_response])
@pytest.mark.parametrize(("web_search_requests", "search_cost_per_query"), [(2, 0.01), (3, 0.01), (2, 0.0)])
def test_vertex_claude_deployment_priced_web_search_billed_per_request(
    local_model_cost_map: None,
    build_response: Callable[[int], tuple[object, Usage | None]],
    web_search_requests: int,
    search_cost_per_query: float,
) -> None:
    deployment_id: Final = _register_priced_deployment("vertex_ai/claude-sonnet-5-5", search_cost_per_query)
    response_object, usage = build_response(web_search_requests)

    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=deployment_id,
        response_object=response_object,
        usage=usage,
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    assert cost == pytest.approx(web_search_requests * search_cost_per_query)


@pytest.mark.parametrize("build_response", [_claude_chat_response, _claude_messages_response])
@pytest.mark.parametrize(
    ("deployment_model", "served_model", "custom_llm_provider"),
    # Google bills Claude web search on Sonnet 4.5 and Haiku 4.5 too:
    # https://cloud.google.com/model-garden/partner-models/pricing (read 2026-10-30)
    [
        ("vertex_ai/claude-sonnet-5-5", "claude-sonnet-5-5", "vertex_ai"),
        ("vertex_ai/claude-sonnet-4-5@20250929", "claude-sonnet-4-5-20250929", "vertex_ai"),
        ("vertex_ai/claude-haiku-4-5@20251001", "claude-haiku-4-5-20251001", "vertex_ai"),
        ("anthropic/claude-sonnet-5-5", "claude-sonnet-5-5", "anthropic"),
        ("azure_ai/claude-sonnet-5-5", "claude-sonnet-5-5", "azure_ai"),
    ],
)
@pytest.mark.parametrize("deployment_id", [None, "claude-token-priced"], ids=["hashed_id", "claude_in_id"])
def test_claude_deployment_with_token_rates_only_bills_served_model_search_price(
    local_model_cost_map: None,
    build_response: Callable[[int, str], tuple[object, Usage | None]],
    deployment_model: str,
    served_model: str,
    custom_llm_provider: str,
    deployment_id: str | None,
) -> None:
    served_search_pricing: Final = (
        litellm.get_model_info(model=deployment_model).get("search_context_cost_per_query") or {}
    )
    served_search_price: Final = served_search_pricing.get("search_context_size_medium") or 0.0
    registered_id: Final = _register_priced_deployment(deployment_model, None, deployment_id)
    response_object, usage = build_response(2, served_model)

    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=registered_id,
        response_object=response_object,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        standard_built_in_tools_params=None,
    )

    assert served_search_price > 0
    assert cost == pytest.approx(2 * served_search_price)


def test_vertex_claude_deployment_with_token_rates_only_and_unmapped_served_model_bills_no_search(
    local_model_cost_map: None,
) -> None:
    deployment_id: Final = _register_priced_deployment("vertex_ai/claude-sonnet-5-5", None)
    usage: Final = Usage(
        prompt_tokens=1840,
        completion_tokens=412,
        total_tokens=2252,
        server_tool_use=ServerToolUse(web_search_requests=2),
    )

    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=deployment_id,
        response_object=ModelResponse(model="claude-unmapped-preview", usage=usage),
        usage=usage,
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    assert cost == 0.0


@pytest.mark.parametrize("deployment_id", [None, "claude-code-gemini"], ids=["hashed_id", "claude_in_id"])
def test_vertex_gemini_deployment_priced_web_search_stays_per_prompt(
    local_model_cost_map: None, deployment_id: str | None
) -> None:
    search_cost_per_prompt: Final = 0.03
    registered_id: Final = _register_priced_deployment(
        "vertex_ai/gemini-2.5-flash", search_cost_per_prompt, deployment_id
    )
    usage: Final = Usage(
        prompt_tokens=1840,
        completion_tokens=412,
        total_tokens=2252,
        server_tool_use=ServerToolUse(web_search_requests=2),
    )

    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=registered_id,
        response_object=ModelResponse(model="gemini-2.5-flash", usage=usage),
        usage=usage,
        custom_llm_provider="vertex_ai",
        standard_built_in_tools_params=None,
    )

    assert cost == pytest.approx(search_cost_per_prompt)


@pytest.mark.parametrize(
    "kwargs",
    [{"tools": 5}, {"web_search_options": None}, {"web_search_options": 5}],
    ids=["int_tools", "null_web_search_options", "int_web_search_options"],
)
def test_built_in_tool_lookups_ignore_malformed_request_values(kwargs: dict[str, object]) -> None:
    assert StandardBuiltInToolCostTracking.get_web_search_options(kwargs) is None
    assert StandardBuiltInToolCostTracking.get_file_search_tool_call(kwargs) is None


def test_per_call_web_search_path_bills_the_count_the_usage_reports(local_model_cost_map):
    """
    A provider with no web search calculator of its own (an OpenAI-compatible JSON provider) that
    reports server_tool_use.web_search_requests is billed that many per-call searches, not one.
    """
    from litellm.types.utils import ServerToolUse, Usage

    model = "empiriolabs/qwen3-7-plus"
    per_search = litellm.model_cost[model]["search_context_cost_per_query"]["search_context_size_medium"]
    response = ModelResponse(model="qwen3-7-plus")
    usage = Usage(
        prompt_tokens=4, completion_tokens=5, total_tokens=9, server_tool_use=ServerToolUse(web_search_requests=3)
    )

    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=response,
        usage=usage,
        custom_llm_provider="empiriolabs",
        standard_built_in_tools_params=None,
    )
    assert cost == pytest.approx(3 * per_search)


def _cost(model: str, provider: str, server_tool_use: ServerToolUse | None) -> float:
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100, server_tool_use=server_tool_use)
    return litellm.completion_cost(ModelResponse(model=model, usage=usage), model=model, custom_llm_provider=provider)


@pytest.mark.parametrize("web_search_requests", [0, 1, 3])
@pytest.mark.parametrize(
    ("row", "model", "provider"),
    [
        pytest.param(
            "global.anthropic.claude-sonnet-5-5", "global.anthropic.claude-sonnet-5-5", "bedrock", id="bedrock"
        ),
        pytest.param(
            "global.anthropic.claude-sonnet-5-5",
            "global.anthropic.claude-sonnet-5-5",
            "bedrock_converse",
            id="bedrock_converse",
        ),
        pytest.param(
            "bedrock_mantle/anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5", "bedrock_mantle", id="mantle"
        ),
    ],
)
def test_bedrock_claude_web_search_fee_follows_the_reported_count(
    local_model_cost_map: None, row: str, model: str, provider: str, web_search_requests: int
) -> None:
    """A tool search only response reports zero web searches and must not be billed one."""
    per_search: Final = litellm.model_cost[row]["search_context_cost_per_query"]["search_context_size_medium"]
    server_tool_use: Final = ServerToolUse(web_search_requests=web_search_requests, tool_search_requests=1)
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100, server_tool_use=server_tool_use)

    assert per_search > 0
    assert _cost(model, provider, server_tool_use) - _cost(model, provider, None) == pytest.approx(
        web_search_requests * per_search
    )
    assert StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=ModelResponse(model=model, usage=usage),
        usage=usage,
        custom_llm_provider=provider,
        standard_built_in_tools_params=None,
    ) == pytest.approx(web_search_requests * per_search)


@pytest.mark.parametrize("web_search_requests", [-1, -5])
@pytest.mark.parametrize(
    ("row", "model", "provider"),
    [
        pytest.param(
            "global.anthropic.claude-sonnet-5-5", "global.anthropic.claude-sonnet-5-5", "bedrock", id="bedrock"
        ),
        pytest.param(
            "global.anthropic.claude-sonnet-5-5",
            "global.anthropic.claude-sonnet-5-5",
            "bedrock_converse",
            id="bedrock_converse",
        ),
        pytest.param(
            "bedrock_mantle/anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5", "bedrock_mantle", id="mantle"
        ),
    ],
)
def test_bedrock_negative_web_search_count_bills_the_same_fee_in_completion_cost_and_the_fee_helper(
    local_model_cost_map: None, row: str, model: str, provider: str, web_search_requests: int
) -> None:
    per_search: Final = litellm.model_cost[row]["search_context_cost_per_query"]["search_context_size_medium"]
    server_tool_use: Final = ServerToolUse(web_search_requests=web_search_requests)
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100, server_tool_use=server_tool_use)
    helper_fee: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=ModelResponse(model=model, usage=usage),
        usage=usage,
        custom_llm_provider=provider,
        standard_built_in_tools_params=None,
    )

    assert per_search > 0
    assert helper_fee == pytest.approx(per_search)
    assert _cost(model, provider, server_tool_use) - _cost(model, provider, None) == pytest.approx(helper_fee)


def _image_tool_deployment(deployment_id: str, rates: dict[str, float]) -> dict[str, object]:
    return {
        "model_name": "gpt-image-2",
        "litellm_params": {"model": "openai/gpt-image-2", "api_key": "sk-test"},
        "model_info": {"id": deployment_id, "mode": "image_generation", **rates},
    }


@pytest.mark.parametrize(
    ("discounts", "billed_discount"),
    (((0.5,), 0.5), ((0.5, 0.5), 0.5), ((0.0,), 0.0), ((0.5, 0.25), 1.0), ((0.5, None), 1.0), ((None,), 1.0)),
    ids=(
        "one_deployment_with_custom_rates",
        "deployments_with_the_same_rates",
        "zero_rated_deployment",
        "deployments_with_different_rates_keep_list_price",
        "custom_rates_beside_an_unpriced_deployment_keep_list_price",
        "unpriced_deployment_keeps_list_price",
    ),
)
def test_responses_image_tool_bills_the_rates_of_the_deployments_named_after_the_tool_model(
    local_model_cost_map: None, discounts: tuple[float | None, ...], billed_discount: float
) -> None:
    listed: Final = litellm.get_model_info("gpt-image-2", custom_llm_provider="openai")
    rate_fields: Final = ("input_cost_per_token", "input_cost_per_image_token", "output_cost_per_image_token")
    router: Final = litellm.Router(
        model_list=[
            _image_tool_deployment(
                f"image-tool-deployment-{position}",
                {} if discount is None else {field: listed[field] * discount for field in rate_fields},
            )
            for position, discount in enumerate(discounts)
        ]
    )
    response: Final = _openai_responses_response(
        "gpt-5",
        [{"type": "image_generation_call", "id": "ig_1", "status": "completed"}],
        usage=_image_gen_token_usage(40, 300, 1000, 0),
        tools=[{"type": "image_generation", "model": "gpt-image-2"}],
    )
    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5", response_object=response, usage=None, custom_llm_provider="openai"
    )
    list_price: Final = _expected_image_gen_token_cost(listed, 40, 300, 1000, 0)
    assert list_price > 0
    assert cost == pytest.approx(list_price * billed_discount, rel=1e-9)
    assert router.registry().all()


def test_responses_image_tool_without_token_details_keeps_per_image_billing_beside_a_custom_rate_deployment(
    local_model_cost_map: None,
) -> None:
    def cost() -> float:
        return StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
            model="gpt-5",
            response_object=_openai_responses_response(
                "gpt-5",
                [
                    {
                        "type": "image_generation_call",
                        "id": "ig_1",
                        "status": "completed",
                        "quality": "low",
                        "size": "1024x1024",
                    }
                ],
                usage={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "tool_usage": {"image_gen": {"input_tokens": 340, "output_tokens": 1000, "total_tokens": 1340}},
                },
                tools=[{"type": "image_generation", "model": "gpt-image-1", "quality": "low", "size": "1024x1024"}],
            ),
            usage=None,
            custom_llm_provider="openai",
        )

    per_image_cost: Final = cost()
    listed: Final = litellm.get_model_info("gpt-image-1", custom_llm_provider="openai")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-image-1",
                "litellm_params": {"model": "openai/gpt-image-1", "api_key": "sk-test"},
                "model_info": {
                    "id": "image-tool-deployment-without-details",
                    "output_cost_per_image_token": listed["output_cost_per_image_token"] * 0.5,
                },
            }
        ]
    )
    assert per_image_cost > 0
    assert cost() == pytest.approx(per_image_cost, rel=1e-9)
    assert router.registry().all()


def test_responses_image_tool_ignores_the_rates_of_a_request_scoped_router(local_model_cost_map: None) -> None:
    listed: Final = litellm.get_model_info("gpt-image-2", custom_llm_provider="openai")
    router: Final = litellm.Router(
        model_list=[
            _image_tool_deployment("image-tool-deployment-from-user-config", {"output_cost_per_image_token": 0.0})
        ]
    )
    router.observe(request_scoped=True)
    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=_openai_responses_response(
            "gpt-5",
            [{"type": "image_generation_call", "id": "ig_1", "status": "completed"}],
            usage=_image_gen_token_usage(40, 300, 1000, 0),
            tools=[{"type": "image_generation", "model": "gpt-image-2"}],
        ),
        usage=None,
        custom_llm_provider="openai",
    )
    assert cost == pytest.approx(_expected_image_gen_token_cost(listed, 40, 300, 1000, 0), rel=1e-9)


def test_responses_image_tool_keeps_the_operator_rates_when_a_request_scoped_router_reuses_the_deployment_id(
    local_model_cost_map: None,
) -> None:
    listed: Final = litellm.get_model_info("gpt-image-2", custom_llm_provider="openai")
    rate_fields: Final = ("input_cost_per_token", "input_cost_per_image_token", "output_cost_per_image_token")
    operator_router: Final = litellm.Router(
        model_list=[
            _image_tool_deployment("image-tool-shared-id", {field: listed[field] * 0.5 for field in rate_fields})
        ]
    )
    request_router: Final = litellm.Router(
        model_list=[_image_tool_deployment("image-tool-shared-id", dict.fromkeys(rate_fields, 0.0))]
    )
    request_router.observe(request_scoped=True)
    cost: Final = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=_openai_responses_response(
            "gpt-5",
            [{"type": "image_generation_call", "id": "ig_1", "status": "completed"}],
            usage=_image_gen_token_usage(40, 300, 1000, 0),
            tools=[{"type": "image_generation", "model": "gpt-image-2"}],
        ),
        usage=None,
        custom_llm_provider="openai",
    )
    list_price: Final = _expected_image_gen_token_cost(listed, 40, 300, 1000, 0)
    assert list_price > 0
    assert cost == pytest.approx(list_price * 0.5, rel=1e-9)
    assert operator_router.registry().all()


@pytest.mark.parametrize("custom_llm_provider", ["openai", None])
@pytest.mark.parametrize("reasoning_tokens", [0, 257])
def test_responses_image_generation_svg_usage_billed(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    custom_llm_provider: str | None,
    reasoning_tokens: int,
) -> None:
    """Responses image_generation_call svg_usage bills author-model tokens without double-billing reasoning_tokens."""
    author_rates = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-7,
        "output_cost_per_token": 5e-7,
    }
    monkeypatch.setitem(litellm.model_cost, "gpt-6-luna", author_rates)
    monkeypatch.setitem(litellm.model_cost, "openai/gpt-6-luna", author_rates)
    litellm.get_model_info.cache_clear()

    tools = [
        {
            "type": "image_generation",
            "model": "gpt-image-1",
            "output_format": "svg",
            "svg": {"model": "gpt-6-luna"},
        }
    ]
    svg_usage = {
        "input_tokens": 2235,
        "model": "gpt-6-luna",
        "output_tokens": 332,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": 2567,
    }
    base_item: dict[str, object] = {
        "type": "image_generation_call",
        "id": "ig_1",
        "status": "completed",
        "output_format": "svg",
        "result": "PHN2Zy8+",
    }
    response_with_svg = _openai_responses_response(
        "gpt-5-nano",
        [{**base_item, "svg_usage": svg_usage}],
        tools=tools,
    )
    response_without_svg = _openai_responses_response(
        "gpt-5-nano",
        [base_item],
        tools=tools,
    )

    cost_with = litellm.completion_cost(
        completion_response=response_with_svg,
        model="gpt-5-nano",
        custom_llm_provider=custom_llm_provider,
        call_type="aresponses",
    )
    cost_without = litellm.completion_cost(
        completion_response=response_without_svg,
        model="gpt-5-nano",
        custom_llm_provider=custom_llm_provider,
        call_type="aresponses",
    )

    expected_svg_cost = 2235 * 1e-7 + 332 * 5e-7
    assert cost_with - cost_without == pytest.approx(expected_svg_cost)


def test_responses_image_generation_svg_usage_additive_with_token_usage_and_multiple_calls(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """svg_usage is summed across completed calls, added to tool_usage.image_gen cost, and supports tools[].svg.model fallback."""
    author_rates = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-7,
        "output_cost_per_token": 5e-7,
    }
    monkeypatch.setitem(litellm.model_cost, "gpt-6-luna", author_rates)
    monkeypatch.setitem(litellm.model_cost, "openai/gpt-6-luna", author_rates)
    litellm.get_model_info.cache_clear()

    tool_model = "gpt-image-2"
    model_info = litellm.get_model_info(tool_model, custom_llm_provider="openai")
    tools = [
        {
            "type": "image_generation",
            "model": tool_model,
            "output_format": "svg",
            "svg": {"model": "gpt-6-luna"},
        }
    ]
    output = [
        {
            "type": "image_generation_call",
            "id": "ig_1",
            "status": "completed",
            "output_format": "svg",
            "result": "PHN2Zy8+",
            "svg_usage": {"model": "gpt-6-luna", "input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
        },
        {
            "type": "image_generation_call",
            "id": "ig_2",
            "status": "completed",
            "output_format": "svg",
            "result": "PHN2Zy8+",
            # Omit model here to verify fallback to tools[].svg.model
            "svg_usage": {"input_tokens": 500, "output_tokens": 100, "total_tokens": 600},
        },
        {
            "type": "image_generation_call",
            "id": "ig_failed",
            "status": "failed",
            "output_format": "svg",
            "result": None,
            "svg_usage": {"model": "gpt-6-luna", "input_tokens": 9999, "output_tokens": 9999, "total_tokens": 19998},
        },
    ]

    response = _openai_responses_response(
        "gpt-5",
        output,
        usage=_image_gen_token_usage(10, 0, 50, 0),
        tools=tools,
    )
    cost = StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    )

    expected_image_cost = _expected_image_gen_token_cost(model_info, 10, 0, 50, 0)
    expected_svg_cost = (1000 + 500) * 1e-7 + (200 + 100) * 5e-7
    assert cost == pytest.approx(expected_image_cost + expected_svg_cost)


def test_responses_image_generation_svg_usage_without_tool_model_and_invalid_svg_usage(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """svg_usage is still billed when tools[].model is omitted, and invalid/unmapped svg_usage fails safe."""
    author_rates = {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": 1e-7,
        "output_cost_per_token": 5e-7,
    }
    monkeypatch.setitem(litellm.model_cost, "gpt-6-luna", author_rates)
    monkeypatch.setitem(litellm.model_cost, "openai/gpt-6-luna", author_rates)
    litellm.get_model_info.cache_clear()

    response_no_tool_model = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "output_format": "svg",
                "svg_usage": {"model": "gpt-6-luna", "input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            }
        ],
    )
    assert StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response_no_tool_model,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    ) == pytest.approx(100 * 1e-7 + 50 * 5e-7)

    response_bad_svg = _openai_responses_response(
        "gpt-5",
        [
            {
                "type": "image_generation_call",
                "id": "ig_1",
                "status": "completed",
                "quality": "high",
                "size": "1024x1024",
                "svg_usage": {"model": "unmapped-svg-author", "input_tokens": 100, "output_tokens": 50},
            },
            {
                "type": "image_generation_call",
                "id": "ig_2",
                "status": "completed",
                "quality": "high",
                "size": "1024x1024",
                "svg_usage": {"model": "gpt-6-luna", "input_tokens": -5, "output_tokens": 50},
            },
        ],
        tools=_GPT_IMAGE_1_TOOLS,
    )
    expected_image_cost = 2 * litellm.model_cost[_GPT_IMAGE_1_HIGH_1024_COST_KEY]["input_cost_per_image"]
    assert StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model="gpt-5",
        response_object=response_bad_svg,
        usage=None,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    ) == pytest.approx(expected_image_cost)


def test_bedrock_search_result_citations_add_no_web_search_cost(local_model_cost_map):
    """Bedrock Converse cites the caller's own search results with url_citation annotations, and AWS bills no web
    search for them, so the annotations must not add the model's search_context_cost_per_query."""
    from litellm.types.utils import Choices, Message

    model: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

    def cited_response(annotations: list[dict[str, object]] | None) -> ModelResponse:
        response: Final = ModelResponse(
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="The default port is 7443.", role="assistant", annotations=annotations),
                )
            ],
            model=model,
        )
        response.usage = Usage(prompt_tokens=1384, completion_tokens=60, total_tokens=1444)
        return response

    annotated: Final = cited_response(
        [
            {
                "type": "url_citation",
                "url_citation": {
                    "start_index": 0,
                    "end_index": 25,
                    "title": "Docs",
                    "url": "https://docs.example.com/0",
                },
            }
        ]
    )

    assert StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model, response_object=annotated, usage=annotated.usage, custom_llm_provider="bedrock"
    ) == pytest.approx(0.0)
    assert litellm.completion_cost(
        completion_response=annotated, model=model, custom_llm_provider="bedrock"
    ) == pytest.approx(
        litellm.completion_cost(completion_response=cited_response(None), model=model, custom_llm_provider="bedrock")
    )


def test_a_zero_reported_count_outside_bedrock_still_bills_the_search_the_response_shows(
    local_model_cost_map: None,
) -> None:
    model: Final = "gpt-4o-search-preview"
    per_search: Final = litellm.model_cost[model]["search_context_cost_per_query"]["search_context_size_medium"]
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        server_tool_use=ServerToolUse(web_search_requests=0),
    )

    assert per_search > 0
    assert StandardBuiltInToolCostTracking.get_cost_for_built_in_tools(
        model=model,
        response_object=ModelResponse(model=model, usage=usage),
        usage=usage,
        custom_llm_provider="openai",
        standard_built_in_tools_params=None,
    ) == pytest.approx(per_search)
