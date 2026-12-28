from dataclasses import dataclass
from typing import Literal

from typing_extensions import TypedDict


@dataclass(frozen=True, slots=True)
class RealtimeMeteredUsage:
    """Per-session xAI realtime usage counted from raw wire frames."""

    push_to_talk: bool
    audio_seconds_sent: float
    audio_seconds_received: float
    text_messages: int


class XAIXSearchTool(TypedDict, total=False):
    """XAI X (Twitter) search tool configuration"""

    type: Literal["x_search"]
    allowed_x_handles: list[str] | None  # Max 10 handles
    excluded_x_handles: list[str] | None  # Max 10 handles
    from_date: str | None  # ISO8601 format: YYYY-MM-DD
    to_date: str | None  # ISO8601 format: YYYY-MM-DD
    enable_image_understanding: bool | None
    enable_video_understanding: bool | None
