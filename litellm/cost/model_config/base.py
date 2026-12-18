from typing import Literal

from pydantic import BaseModel, ConfigDict


class BaseModelConfig(BaseModel):
    """The keys every provider's `<provider>_model_config` shares: what a model does on every API that serves it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    reasoning_effort_levels: tuple[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"], ...] | None = (
        None
    )
    supports_audio_input: bool = False
    supports_audio_output: bool = False
    supports_computer_use: bool = False
    supports_function_calling: bool = False
    supports_low_reasoning_effort: bool = False
    supports_max_reasoning_effort: bool = False
    supports_minimal_reasoning_effort: bool = False
    supports_none_reasoning_effort: bool = False
    supports_parallel_function_calling: bool = False
    supports_pdf_input: bool = False
    supports_reasoning: bool = False
    supports_sampling_params: bool = False
    supports_system_messages: bool = False
    supports_video_input: bool = False
    supports_vision: bool = False
    supports_xhigh_reasoning_effort: bool = False
