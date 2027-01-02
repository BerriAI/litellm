from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm.cost.shared.constants import (
    A2A_CALL_TYPES,
    AREALTIME_CALL_TYPE,
    IMAGE_CALL_TYPES,
    MCP_CALL_TYPES,
    RERANK_CALL_TYPES,
    SEARCH_CALL_TYPES,
    SPEECH_CALL_TYPES,
    TRANSCRIPTION_CALL_TYPES,
    VIDEO_CALL_TYPES,
    VIDEO_STATUS_COST_CALL_TYPES,
)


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
class RerankRoute:
    pass


@dataclass(frozen=True, slots=True)
class SpeechRoute:
    pass


@dataclass(frozen=True, slots=True)
class TranscriptionRoute:
    pass


@dataclass(frozen=True, slots=True)
class ImageRoute:
    pass


@dataclass(frozen=True, slots=True)
class VideoRoute:
    pass


@dataclass(frozen=True, slots=True)
class VideoStatusRoute:
    """A video status poll: its first completed answer carries the input video seconds deferred from creation."""


@dataclass(frozen=True, slots=True)
class RealtimeRoute:
    pass


@dataclass(frozen=True, slots=True)
class TokenRoute:
    """Every call type without pricing of its own, including ones litellm has never seen, priced from token counts."""


CostRoute: TypeAlias = (
    A2ARoute
    | McpRoute
    | SearchRoute
    | RerankRoute
    | SpeechRoute
    | TranscriptionRoute
    | ImageRoute
    | VideoRoute
    | VideoStatusRoute
    | RealtimeRoute
    | TokenRoute
)

_A2A: Final = A2ARoute()
_MCP: Final = McpRoute()
_SEARCH: Final = SearchRoute()
_RERANK: Final = RerankRoute()
_SPEECH: Final = SpeechRoute()
_TRANSCRIPTION: Final = TranscriptionRoute()
_IMAGE: Final = ImageRoute()
_VIDEO: Final = VideoRoute()
_VIDEO_STATUS: Final = VideoStatusRoute()
_REALTIME: Final = RealtimeRoute()
_TOKEN: Final = TokenRoute()


def cost_route(call_type: str) -> CostRoute:
    if call_type in A2A_CALL_TYPES:
        return _A2A
    if call_type in MCP_CALL_TYPES:
        return _MCP
    if call_type in SEARCH_CALL_TYPES:
        return _SEARCH
    if call_type in RERANK_CALL_TYPES:
        return _RERANK
    if call_type in SPEECH_CALL_TYPES:
        return _SPEECH
    if call_type in TRANSCRIPTION_CALL_TYPES:
        return _TRANSCRIPTION
    if call_type in IMAGE_CALL_TYPES:
        return _IMAGE
    if call_type in VIDEO_CALL_TYPES:
        return _VIDEO
    if call_type in VIDEO_STATUS_COST_CALL_TYPES:
        return _VIDEO_STATUS
    if call_type == AREALTIME_CALL_TYPE:
        return _REALTIME
    return _TOKEN
