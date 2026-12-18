from typing import Literal

from typing_extensions import ReadOnly, TypedDict


class BaseModelConfig(TypedDict, total=False):
    """The keys every provider's `<provider>_model_config` shares: what a model does on every API that serves it."""

    default_reasoning_effort: ReadOnly[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]]
    reasoning_effort_levels: ReadOnly[tuple[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"], ...]]
    supports_audio_input: ReadOnly[bool]
    supports_audio_output: ReadOnly[bool]
    supports_computer_use: ReadOnly[bool]
    supports_function_calling: ReadOnly[bool]
    supports_low_reasoning_effort: ReadOnly[bool]
    supports_max_reasoning_effort: ReadOnly[bool]
    supports_minimal_reasoning_effort: ReadOnly[bool]
    supports_none_reasoning_effort: ReadOnly[bool]
    supports_parallel_function_calling: ReadOnly[bool]
    supports_pdf_input: ReadOnly[bool]
    supports_reasoning: ReadOnly[bool]
    supports_sampling_params: ReadOnly[bool]
    supports_system_messages: ReadOnly[bool]
    supports_video_input: ReadOnly[bool]
    supports_vision: ReadOnly[bool]
    supports_xhigh_reasoning_effort: ReadOnly[bool]
