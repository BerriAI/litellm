"""
This file is used to calculate the cost of the Gemini API.

Handles the context caching for Gemini API.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.cost.shared.web_search_requests import google_maps_grounding_requests
from litellm.rust_bridge._rust import provider_tool_fee

if TYPE_CHECKING:
    from litellm.types.utils import ModelInfo, Usage


def cost_per_generated_song(songs: int, model_info: "ModelInfo") -> float:
    """
    Lyria bills a flat price per generated song and reports no output tokens to bill, so the
    song is read off the response. The row carries the price in ``output_cost_per_image``.
    """
    output_modalities: Final = model_info.get("supported_output_modalities") or ()
    return provider_tool_fee(
        {
            "fee": "generated_song",
            "songs": songs,
            "per_song": model_info.get("output_cost_per_image"),
            "audio_only": "audio" in output_modalities and "image" not in output_modalities,
        }
    )


def generated_songs(response: object | None) -> int:
    from litellm.types.interactions import InteractionsAPIResponse
    from litellm.types.utils import ModelResponse, TextCompletionResponse

    if isinstance(response, TextCompletionResponse):
        songs: Final = response.hidden_params.get("generated_audio_outputs", 0)
        return songs if isinstance(songs, int) else 0
    if isinstance(response, ModelResponse):
        return sum(
            1 for choice in response.choices if getattr(getattr(choice, "message", None), "audio", None) is not None
        )
    if isinstance(response, InteractionsAPIResponse):
        streamed: Final = response.hidden_params.get("generated_audio_outputs", 0)
        return sum(_audio_blocks(step) for step in response.steps or ()) or (
            streamed if isinstance(streamed, int) else 0
        )
    return 0


class _InteractionBlock(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    type: str | None = None


class _InteractionOutputStep(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="ignore")

    type: Literal["model_output"]
    content: tuple[_InteractionBlock, ...] = ()


def _audio_blocks(step: Mapping[str, object]) -> int:
    try:
        output: Final = _InteractionOutputStep.model_validate(step)
    except ValidationError:
        return 0
    return sum(1 for block in output.content if block.type == "audio")


def cost_per_web_search_request(usage: "Usage", model_info: "ModelInfo") -> float:
    """
    Calculates the cost of web search (grounding with Google Search).

    Billing mode is determined by ``web_search_billing_unit`` in model_info:
    - ``"per_query"``: charged per individual search query (Gemini 3.x).
    - ``"per_prompt"`` (default): charged per grounded prompt (Gemini 2.x),
      regardless of how many queries were executed internally.

    Reads the per-request cost from ``search_context_cost_per_query`` in
    ``model_info`` when available, falling back to $0.035 for models not
    yet updated in the pricing JSON.
    """
    from litellm.cost.shared.web_search_requests import get_web_search_requests_from_usage
    from litellm.types.utils import PromptTokensDetailsWrapper

    search_costs: Final = model_info.get("search_context_cost_per_query") or {}

    requests_from_prompt_details: Final = (
        usage.prompt_tokens_details.web_search_requests
        if (
            usage is not None
            and usage.prompt_tokens_details is not None
            and isinstance(usage.prompt_tokens_details, PromptTokensDetailsWrapper)
            and hasattr(usage.prompt_tokens_details, "web_search_requests")
            and usage.prompt_tokens_details.web_search_requests is not None
        )
        else None
    )
    requests_from_server_tool_use: Final = get_web_search_requests_from_usage(usage)
    number_of_web_search_requests: Final = requests_from_prompt_details or requests_from_server_tool_use or 0

    return provider_tool_fee(
        {
            "fee": "google_search_grounding",
            "requests": number_of_web_search_requests,
            "listed": search_costs.get("search_context_size_medium"),
            "billing_unit": model_info.get("web_search_billing_unit"),
        }
    )


def cost_per_google_maps_grounding_request(usage: "Usage", model_info: "ModelInfo") -> float:
    """
    Calculates the cost of Grounding with Google Maps.

    Billing follows ``web_search_billing_unit`` in model_info the same way Google Search grounding
    does: ``"per_query"`` (Gemini 3.x) multiplies the executed Maps queries, ``"per_prompt"``
    (default, Gemini 2.x) charges one flat fee per grounded prompt.

    The rate comes from ``google_maps_grounding_cost_per_query`` in ``model_info``, falling back
    to Google's list price for that billing unit when the pricing JSON has no entry yet.
    """
    return provider_tool_fee(
        {
            "fee": "google_maps_grounding",
            "requests": google_maps_grounding_requests(usage) or 0,
            "listed": model_info.get("google_maps_grounding_cost_per_query"),
            "billing_unit": model_info.get("web_search_billing_unit"),
        }
    )
