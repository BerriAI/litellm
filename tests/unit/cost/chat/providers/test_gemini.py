import pytest

import litellm
from litellm.cost.entry import completion_cost
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import LiteLLMResponseObjectHandler
from litellm.types.interactions import InteractionsAPIResponse
from litellm.cost.chat.providers.gemini import (
    cost_per_google_maps_grounding_request,
    cost_per_web_search_request,
)
from litellm.cost.image.providers.gemini_edit import (
    cost_calculator as gemini_image_edit_cost_calculator,
)
from litellm.cost.image.providers.gemini import (
    cost_calculator as gemini_image_generation_cost_calculator,
)
from litellm.types.utils import (
    ChatCompletionAudioResponse,
    Choices,
    ImageObject,
    ImageResponse,
    ImageUsage,
    ImageUsageInputTokensDetails,
    Message,
    ModelResponse,
    PromptTokensDetailsWrapper,
    TextCompletionResponse,
    Usage,
)


def _make_usage(web_search_requests: int) -> Usage:
    return Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            web_search_requests=web_search_requests,
        ),
    )


def test_per_query_billing():
    """web_search_billing_unit=per_query charges per search query."""
    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
        "search_context_cost_per_query": {
            "search_context_size_medium": 0.014,
        },
    }
    cost = cost_per_web_search_request(usage=_make_usage(3), model_info=model_info)
    assert cost == pytest.approx(0.014 * 3)


def test_per_prompt_billing():
    """web_search_billing_unit=per_prompt (default) clamps to 1."""
    model_info = {
        "key": "gemini/gemini-2.5-flash",
        "search_context_cost_per_query": {
            "search_context_size_medium": 0.035,
        },
    }
    cost = cost_per_web_search_request(usage=_make_usage(3), model_info=model_info)
    assert cost == pytest.approx(0.035 * 1)


def test_default_billing_unit_is_per_prompt():
    """Without web_search_billing_unit, defaults to per_prompt (clamp to 1)."""
    model_info = {"key": "gemini/gemini-2.0-flash"}
    cost = cost_per_web_search_request(usage=_make_usage(2), model_info=model_info)
    assert cost == pytest.approx(0.035 * 1)


def test_zero_requests():
    """Zero web search requests should return zero cost."""
    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
    }
    cost = cost_per_web_search_request(usage=_make_usage(0), model_info=model_info)
    assert cost == 0.0


def test_no_usage_details():
    """Missing prompt_tokens_details should return zero cost."""
    model_info = {"key": "gemini/gemini-3-flash-preview"}
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    cost = cost_per_web_search_request(usage=usage, model_info=model_info)
    assert cost == 0.0


def _make_server_tool_use_usage(web_search_requests: int) -> Usage:
    from litellm.types.utils import ServerToolUse

    return Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        server_tool_use=ServerToolUse(web_search_requests=web_search_requests),
    )


def test_server_tool_use_fallback_per_query_billing():
    """Usage reconstructed from an Anthropic-format response carries the count in
    server_tool_use, not prompt_tokens_details; per_query billing prices each request."""
    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
        "search_context_cost_per_query": {
            "search_context_size_medium": 0.014,
        },
    }
    cost = cost_per_web_search_request(usage=_make_server_tool_use_usage(3), model_info=model_info)
    assert cost == pytest.approx(0.014 * 3)


def test_server_tool_use_fallback_per_prompt_clamps_to_one():
    """per_prompt billing clamps the server_tool_use count to one grounded prompt."""
    model_info = {
        "key": "gemini/gemini-2.5-flash",
        "search_context_cost_per_query": {
            "search_context_size_medium": 0.035,
        },
    }
    cost = cost_per_web_search_request(usage=_make_server_tool_use_usage(4), model_info=model_info)
    assert cost == pytest.approx(0.035 * 1)


def test_prompt_tokens_details_take_precedence_over_server_tool_use():
    """The native Gemini field wins when both counts are present."""
    from litellm.types.utils import ServerToolUse

    model_info = {
        "key": "gemini/gemini-3-flash-preview",
        "web_search_billing_unit": "per_query",
        "search_context_cost_per_query": {
            "search_context_size_medium": 0.014,
        },
    }
    usage = Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=PromptTokensDetailsWrapper(web_search_requests=2),
        server_tool_use=ServerToolUse(web_search_requests=5),
    )
    cost = cost_per_web_search_request(usage=usage, model_info=model_info)
    assert cost == pytest.approx(0.014 * 2)


def _make_maps_usage(google_maps_grounding_requests: int) -> Usage:
    return Usage(
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            google_maps_grounding_requests=google_maps_grounding_requests,
        ),
    )


def test_maps_per_query_billing():
    """web_search_billing_unit=per_query charges per Maps query."""
    model_info = {
        "key": "gemini/gemini-3.5-flash",
        "web_search_billing_unit": "per_query",
        "google_maps_grounding_cost_per_query": 0.014,
    }
    cost = cost_per_google_maps_grounding_request(usage=_make_maps_usage(3), model_info=model_info)
    assert cost == pytest.approx(0.014 * 3)


def test_maps_per_prompt_billing_clamps_to_one():
    """Without web_search_billing_unit, Maps grounding is one flat fee per grounded prompt."""
    model_info = {
        "key": "gemini/gemini-2.5-flash",
        "google_maps_grounding_cost_per_query": 0.025,
    }
    cost = cost_per_google_maps_grounding_request(usage=_make_maps_usage(3), model_info=model_info)
    assert cost == pytest.approx(0.025)


def test_maps_default_rate_per_query():
    """A per_query model missing the pricing key falls back to Google's $14/1K queries."""
    model_info = {"key": "gemini/gemini-3.9-flash", "web_search_billing_unit": "per_query"}
    cost = cost_per_google_maps_grounding_request(usage=_make_maps_usage(2), model_info=model_info)
    assert cost == pytest.approx(0.014 * 2)


def test_maps_default_rate_per_prompt():
    """A per_prompt model missing the pricing key falls back to Google's $25/1K grounded prompts."""
    model_info = {"key": "gemini/gemini-2.6-flash"}
    cost = cost_per_google_maps_grounding_request(usage=_make_maps_usage(2), model_info=model_info)
    assert cost == pytest.approx(0.025)


def test_maps_zero_requests():
    model_info = {"key": "gemini/gemini-3.5-flash", "web_search_billing_unit": "per_query"}
    assert cost_per_google_maps_grounding_request(usage=_make_maps_usage(0), model_info=model_info) == 0.0


def test_maps_no_usage_details():
    usage = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
    model_info = {"key": "gemini/gemini-3.5-flash"}
    assert cost_per_google_maps_grounding_request(usage=usage, model_info=model_info) == 0.0










def _image_response_with_web_search(web_search_requests):
    usage = ImageUsage(
        input_tokens=20,
        input_tokens_details=ImageUsageInputTokensDetails(
            text_tokens=20,
            image_tokens=0,
        ),
        output_tokens=1120,
        total_tokens=1140,
    )
    if web_search_requests is not None:
        usage.web_search_requests = web_search_requests
    return ImageResponse(data=[ImageObject(b64_json="img1")], usage=usage)






@pytest.mark.parametrize(
    "traffic_type, expected_service_tier",
    [
        ("ON_DEMAND", None),
        ("ON_DEMAND_PRIORITY", "priority"),
        ("FLEX", "flex"),
        ("BATCH", "flex"),
        # Vertex AI reports flex/shared-capacity traffic as ON_DEMAND_FLEX.
        ("ON_DEMAND_FLEX", "flex"),
        # trafficType is matched case-insensitively.
        ("on_demand_flex", "flex"),
        (None, None),
        ("SOMETHING_UNKNOWN", None),
    ],
)
def test_map_traffic_type_to_service_tier(
    traffic_type: str | None, expected_service_tier: str | None
):
    """
    Gemini/Vertex usageMetadata.trafficType maps to the LiteLLM service_tier
    that selects flex/priority cost keys. ON_DEMAND_FLEX (Vertex's flex opt-in
    value) must map to "flex" so flex-tier requests are not billed as standard.
    """
    from litellm.cost.shared.response_usage import _map_traffic_type_to_service_tier

    assert (
        _map_traffic_type_to_service_tier(traffic_type) == expected_service_tier
    )


# Alias targets are the `modelVersion` returned by
# POST https://generativelanguage.googleapis.com/v1beta/models/<alias>:generateContent on 2026-09-15
@pytest.mark.parametrize(
    "alias,target",
    [
        ("gemini/gemini-flash-latest", "gemini/gemini-3.8-flash"),
        ("gemini/gemini-flash-lite-latest", "gemini/gemini-3.5-flash-lite"),
        ("gemini/gemini-pro-latest", "gemini/gemini-3.1-pro-preview"),
    ],
)
def test_latest_aliases_cost_the_same_as_their_current_target(
    monkeypatch, alias, target
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    usage = Usage(
        prompt_tokens=1_000,
        completion_tokens=500,
        total_tokens=1_500,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
    )

    def cost_of(model: str) -> float:
        return completion_cost(
            completion_response=ModelResponse(model=model, usage=usage),
            model=model,
            custom_llm_provider="gemini",
        )

    alias_cost = cost_of(alias)
    target_cost = cost_of(target)
    assert alias_cost == pytest.approx(target_cost)
    assert alias_cost > 0


@pytest.mark.parametrize(
    "prefixed,bare",
    [
        ("gemini/gemini-flash-latest", "gemini-flash-latest"),
        ("gemini/gemini-flash-lite-latest", "gemini-flash-lite-latest"),
    ],
)
def test_flash_latest_alias_spellings_price_identically(monkeypatch, prefixed, bare):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    prefixed_entry = litellm.model_cost[prefixed]
    bare_entry = litellm.model_cost[bare]

    for cost_key in (
        "input_cost_per_token",
        "output_cost_per_token",
        "cache_read_input_token_cost",
    ):
        assert prefixed_entry[cost_key] == bare_entry[cost_key]


def _rows_priced_per_song() -> list[str]:
    return [
        model
        for model, row in litellm.get_model_cost_map(url="").items()
        if row.get("litellm_provider") == "gemini"
        and row.get("mode") == "chat"
        and "audio" in (row.get("supported_output_modalities") or ())
        and row.get("output_cost_per_image")
    ]


def _song_response(model: str, completion_tokens: int, with_audio: bool = True) -> ModelResponse:
    return ModelResponse(
        model=model,
        choices=[
            Choices(
                message=Message(
                    content="[[A0]]",
                    audio=ChatCompletionAudioResponse(data="", expires_at=0, transcript="") if with_audio else None,
                )
            )
        ],
        usage=Usage(prompt_tokens=11, completion_tokens=completion_tokens, total_tokens=11 + completion_tokens),
    )


def _chat_cost(response: ModelResponse) -> float:
    return completion_cost(completion_response=response, model=response.model, custom_llm_provider="gemini")


@pytest.mark.parametrize("model", _rows_priced_per_song())
@pytest.mark.parametrize("completion_tokens", [0, 700, 1900])
def test_a_generated_song_costs_the_rows_flat_price_whatever_its_token_count(monkeypatch, model, completion_tokens):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    cost = _chat_cost(_song_response(model, completion_tokens))

    assert cost == pytest.approx(litellm.model_cost[model]["output_cost_per_image"]), model


@pytest.mark.parametrize("model", _rows_priced_per_song())
def test_a_song_request_that_returns_no_audio_costs_nothing(monkeypatch, model):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    assert _chat_cost(_song_response(model, completion_tokens=0, with_audio=False)) == 0.0, model


@pytest.mark.parametrize("model", _rows_priced_per_song())
@pytest.mark.parametrize("with_audio", [True, False])
def test_a_text_completion_costs_the_rows_flat_price_for_the_song_its_chat_response_carried(
    monkeypatch, model, with_audio
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    text_completion = LiteLLMResponseObjectHandler.convert_chat_to_text_completion(
        response=_song_response(model, completion_tokens=0, with_audio=with_audio),
        text_completion_response=TextCompletionResponse(),
    )

    cost = completion_cost(completion_response=text_completion, model=model, custom_llm_provider="gemini")

    assert cost == pytest.approx(with_audio * litellm.model_cost[model]["output_cost_per_image"]), model


@pytest.mark.parametrize(
    "output_modalities,expected_extra",
    [(["audio", "text"], 0.25), (["text", "image"], 0.0), (["text", "image", "audio"], 0.0), (None, 0.0)],
)
def test_only_a_row_that_returns_audio_and_no_images_reads_the_per_image_price_as_a_song(
    monkeypatch, output_modalities, expected_extra
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    model = "gemini/priced-per-token-and-per-image"
    litellm.model_cost[model] = {
        "litellm_provider": "gemini",
        "mode": "chat",
        "input_cost_per_token": 0.001,
        "output_cost_per_token": 0.002,
        "output_cost_per_image": 0.25,
        "supported_output_modalities": output_modalities,
    }

    cost = _chat_cost(_song_response(model, completion_tokens=20))

    assert cost == pytest.approx(11 * 0.001 + 20 * 0.002 + expected_extra)


@pytest.mark.parametrize(
    ("provider", "is_deployment_row"), [("gemini", False), ("vertex_ai", False), ("vertex_ai", True)]
)
def test_a_deployment_row_override_bills_its_own_flat_song_price(provider, is_deployment_row):
    row = {
        "input_cost_per_token": 0,
        "output_cost_per_token": 0,
        "output_cost_per_image": 0.25,
        "supported_output_modalities": ["audio"],
    }
    prompt_cost, song_cost = litellm.cost_per_token(
        model="lyria-not-in-the-cost-map",
        custom_llm_provider=provider,
        usage_object=Usage(prompt_tokens=11, completion_tokens=0, total_tokens=11),
        response=_song_response("lyria-not-in-the-cost-map", completion_tokens=0),
        requested_model_info_override=row,
        deployment_row=row if is_deployment_row else None,
    )

    assert (prompt_cost, song_cost) == (0.0, 0.25)


@pytest.mark.parametrize("model", _rows_priced_per_song())
@pytest.mark.parametrize(
    ("steps", "songs"),
    [
        (
            [
                {"type": "model_output", "content": [{"type": "text", "text": "lyrics"}]},
                {"type": "thought", "signature": ""},
                {"type": "model_output", "content": [{"type": "audio", "mime_type": "audio/mpeg", "data": ""}]},
            ],
            1,
        ),
        ([{"type": "model_output", "content": [{"type": "text", "text": "lyrics"}]}], 0),
        (None, 0),
    ],
)
def test_an_interaction_costs_the_rows_flat_price_for_each_song_it_returns(monkeypatch, model, steps, songs):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    interaction = InteractionsAPIResponse(
        model=model.removeprefix("gemini/"),
        status="completed",
        steps=steps,
        usage={"total_input_tokens": 11, "total_output_tokens": 0, "total_tokens": 11},
    )

    cost = completion_cost(completion_response=interaction, model=model, custom_llm_provider="gemini")

    assert cost == pytest.approx(songs * litellm.model_cost[model]["output_cost_per_image"]), model


def _vertex_interactions_rows_priced_per_song() -> list[str]:
    return [
        model
        for model, row in litellm.get_model_cost_map(url="").items()
        if row.get("litellm_provider") == "vertex_ai"
        and "/v1beta/interactions" in (row.get("supported_endpoints") or ())
        and "audio" in (row.get("supported_output_modalities") or ())
        and row.get("output_cost_per_image")
    ]


_SONG_BLOCK = {"type": "audio", "mime_type": "audio/mpeg", "data": "c29uZw=="}
_LYRICS_BLOCK = {"type": "text", "text": "lyrics"}


@pytest.mark.parametrize("model", _vertex_interactions_rows_priced_per_song())
@pytest.mark.parametrize(
    "body,songs",
    [
        ({"outputs": [_LYRICS_BLOCK, _SONG_BLOCK]}, 1),
        ({"outputs": [_LYRICS_BLOCK, _SONG_BLOCK, _SONG_BLOCK]}, 2),
        ({"outputs": [_LYRICS_BLOCK]}, 0),
        ({"steps": [{"type": "model_output", "content": [_LYRICS_BLOCK, _SONG_BLOCK]}]}, 1),
        (
            {
                "steps": [{"type": "model_output", "content": [_SONG_BLOCK]}],
                "usage": {"total_input_tokens": 11, "total_output_tokens": 533, "total_tokens": 544},
            },
            1,
        ),
        ({}, 0),
    ],
)
def test_a_vertex_interaction_costs_the_rows_flat_price_for_each_song_it_returns(monkeypatch, model, body, songs):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    interaction = InteractionsAPIResponse(model=model.removeprefix("vertex_ai/"), status="completed", **body)

    cost = completion_cost(completion_response=interaction, model=model, custom_llm_provider="vertex_ai")

    assert cost == pytest.approx(songs * litellm.model_cost[model]["output_cost_per_image"]), (model, body)
