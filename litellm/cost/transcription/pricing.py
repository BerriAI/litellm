from collections.abc import Mapping, Sequence
from typing import Final, Literal, TypeAlias

from typing_extensions import assert_never

import litellm
from litellm.types.utils import ModelInfo, ModelInfoBase

_TranscriptionRateKey: TypeAlias = Literal[
    "input_cost_per_second",
    "output_cost_per_second",
    "input_cost_per_audio_token",
    "output_cost_per_audio_token",
    "input_cost_per_token",
    "output_cost_per_token",
]


TRANSCRIPTION_TOKEN_RATE_KEYS: Final[tuple[_TranscriptionRateKey, ...]] = (
    "input_cost_per_token",
    "output_cost_per_token",
    "input_cost_per_audio_token",
    "output_cost_per_audio_token",
)


TRANSCRIPTION_SECOND_RATE_KEYS: Final[tuple[_TranscriptionRateKey, ...]] = (
    "input_cost_per_second",
    "output_cost_per_second",
)


def _model_info_rate(info: ModelInfoBase, key: _TranscriptionRateKey) -> float | None:
    match key:
        case "input_cost_per_second":
            return info.get("input_cost_per_second")
        case "output_cost_per_second":
            return info.get("output_cost_per_second")
        case "input_cost_per_audio_token":
            return info.get("input_cost_per_audio_token")
        case "output_cost_per_audio_token":
            return info.get("output_cost_per_audio_token")
        case "input_cost_per_token":
            return info.get("input_cost_per_token")
        case "output_cost_per_token":
            return info.get("output_cost_per_token")
        case _:
            assert_never(key)


def declared_transcription_rate(info: ModelInfoBase | None, keys: tuple[_TranscriptionRateKey, ...]) -> float | None:
    """First of ``keys`` this entry prices, read off the raw ``litellm.model_cost`` entry
    because ``get_model_info`` synthesizes zero token rates for entries that omit them."""
    if info is None:
        return None
    declared: Final = litellm.model_cost.get(info.get("key"))
    if declared is None:
        return None
    return next(
        (
            float(value)
            for key in keys
            if declared.get(key) is not None and (value := _model_info_rate(info, key)) is not None
        ),
        None,
    )


def first_declared_transcription_rate(
    keys: tuple[_TranscriptionRateKey, ...], infos: Sequence[ModelInfoBase | None]
) -> float | None:
    rates: Final = (declared_transcription_rate(info, keys) for info in infos)
    return next((rate for rate in rates if rate is not None), None)


def _transcription_rate(keys: tuple[_TranscriptionRateKey, ...], *infos: ModelInfoBase | None) -> float:
    return first_declared_transcription_rate(keys, infos) or 0.0


def transcription_clip_rates(model_info: ModelInfo | None, override_info: ModelInfo | None) -> Mapping[str, float]:
    """What a transcribed clip bills per second and per token, each at the first of the override and the model row
    that declares it. Audio tokens bill at the text input price of a row with no audio token price."""
    return {
        "second": _transcription_rate(("input_cost_per_second",), override_info, model_info),
        "audio_token": _transcription_rate(
            ("input_cost_per_audio_token", "input_cost_per_token"), override_info, model_info
        ),
        "text_input": _transcription_rate(("input_cost_per_token",), override_info, model_info),
        "text_output": _transcription_rate(("output_cost_per_token",), override_info, model_info),
    }
