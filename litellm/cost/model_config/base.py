from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool


class BaseModelConfig(BaseModel):
    """The keys every provider's `<provider>_model_config` shares: what a model does on every API that serves it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    reasoning_effort_levels: tuple[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"], ...] | None = (
        None
    )
    supports_audio_input: StrictBool | None = None
    supports_audio_output: StrictBool | None = None
    supports_computer_use: StrictBool | None = None
    supports_function_calling: StrictBool | None = None
    supports_low_reasoning_effort: StrictBool | None = None
    supports_max_reasoning_effort: StrictBool | None = None
    supports_minimal_reasoning_effort: StrictBool | None = None
    supports_none_reasoning_effort: StrictBool | None = None
    supports_parallel_function_calling: StrictBool | None = None
    supports_pdf_input: StrictBool | None = None
    supports_reasoning: StrictBool | None = None
    supports_sampling_params: StrictBool | None = None
    supports_system_messages: StrictBool | None = None
    supports_video_input: StrictBool | None = None
    supports_vision: StrictBool | None = None
    supports_xhigh_reasoning_effort: StrictBool | None = None
