from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.shared.constants import (
    A2A_CALL_TYPES,
    AREALTIME_CALL_TYPE,
    MCP_CALL_TYPE,
    RERANK_CALL_TYPES,
    SEARCH_CALL_TYPES,
    SPEECH_CALL_TYPES,
    TRANSCRIPTION_CALL_TYPES,
    VIDEO_CALL_TYPES,
)
from litellm.types.utils import (
    CallTypesLiteral,
    CostPerToken,
    ImageResponse,
    LiteLLMRealtimeStreamLoggingObject,
    ModelInfo,
    StandardBuiltInToolsParams,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LitellmLoggingObject


@dataclass(frozen=True, slots=True)
class CostRequest:
    call_type: CallTypesLiteral
    litellm_logging_obj: LitellmLoggingObject | None
    completion_response: object = None
    model: str | None = None
    custom_llm_provider: str | None = None
    pricing_provider: str | None = None
    region_name: str | None = None
    optional_params: Mapping[str, object] | None = None
    custom_pricing: bool | None = None
    base_model: str | None = None
    router_model_id: str | None = None
    service_tier: str | None = None
    data_residency: str | None = None
    vertex_location: str | None = None
    size: str | None = None
    quality: str | None = None
    n: int | None = None
    requested_model_info_override: ModelInfo | None = None
    prompt: str = ""
    messages: Sequence[object] = ()
    completion: str | Sequence[str] | None = ""
    total_time: float | None = 0.0
    custom_cost_per_token: CostPerToken | None = None
    custom_cost_per_second: float | None = None
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None


@dataclass(frozen=True, slots=True)
class A2ARoute:
    pass


@dataclass(frozen=True, slots=True)
class McpRoute:
    pass


@dataclass(frozen=True, slots=True)
class SearchRoute:
    pass


@dataclass(frozen=True, slots=True)
class ImageRoute:
    response: ImageResponse


@dataclass(frozen=True, slots=True)
class VideoRoute:
    pass


@dataclass(frozen=True, slots=True)
class RealtimeRoute:
    response: LiteLLMRealtimeStreamLoggingObject


@dataclass(frozen=True, slots=True)
class RerankRoute:
    pass


@dataclass(frozen=True, slots=True)
class SpeechRoute:
    pass


@dataclass(frozen=True, slots=True)
class TranscriptionRoute:
    pass


@dataclass(frozen=True, slots=True)
class TokenRoute:
    pass


CostRoute: TypeAlias = (
    A2ARoute
    | McpRoute
    | SearchRoute
    | ImageRoute
    | VideoRoute
    | RealtimeRoute
    | RerankRoute
    | SpeechRoute
    | TranscriptionRoute
    | TokenRoute
)

_A2A_ROUTE: Final = A2ARoute()
_MCP_ROUTE: Final = McpRoute()
_SEARCH_ROUTE: Final = SearchRoute()
_VIDEO_ROUTE: Final = VideoRoute()
_RERANK_ROUTE: Final = RerankRoute()
_SPEECH_ROUTE: Final = SpeechRoute()
_TRANSCRIPTION_ROUTE: Final = TranscriptionRoute()
_TOKEN_ROUTE: Final = TokenRoute()


def cost_route(request: CostRequest) -> CostRoute:
    if request.call_type in A2A_CALL_TYPES:
        return _A2A_ROUTE
    if request.call_type == MCP_CALL_TYPE:
        return _MCP_ROUTE
    if request.call_type in SEARCH_CALL_TYPES:
        return _SEARCH_ROUTE
    if CostCalculatorUtils.call_type_has_image_response(request.call_type) and isinstance(
        request.completion_response, ImageResponse
    ):
        return ImageRoute(request.completion_response)
    if request.call_type in VIDEO_CALL_TYPES:
        return _VIDEO_ROUTE
    if request.call_type == AREALTIME_CALL_TYPE and isinstance(
        request.completion_response, LiteLLMRealtimeStreamLoggingObject
    ):
        return RealtimeRoute(request.completion_response)
    if request.call_type in RERANK_CALL_TYPES:
        return _RERANK_ROUTE
    if request.call_type in SPEECH_CALL_TYPES:
        return _SPEECH_ROUTE
    if request.call_type in TRANSCRIPTION_CALL_TYPES:
        return _TRANSCRIPTION_ROUTE
    return _TOKEN_ROUTE
