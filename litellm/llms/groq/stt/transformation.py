"""
Translate from OpenAI's `/v1/audio/transcriptions` to Groq's `/v1/audio/transcriptions`
"""

import types
from collections.abc import Mapping, Sequence
from typing import Final, Literal

from pydantic import TypeAdapter, ValidationError

import litellm

_TIMESTAMP_GRANULARITIES: Final = TypeAdapter(tuple[Literal["word", "segment"], ...])


class GroqSTTConfig:
    frequency_penalty: int | None = None
    function_call: str | Mapping[str, object] | None = None
    functions: Sequence[object] | None = None
    logit_bias: dict[str, object] | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: int | None = None
    stop: str | Sequence[object] | None = None
    temperature: int | None = None
    top_p: int | None = None
    response_format: dict[str, object] | None = None
    tools: Sequence[object] | None = None
    tool_choice: str | Mapping[str, object] | None = None

    def __init__(
        self,
        frequency_penalty: int | None = None,
        function_call: str | Mapping[str, object] | None = None,
        functions: Sequence[object] | None = None,
        logit_bias: dict[str, object] | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        presence_penalty: int | None = None,
        stop: str | Sequence[object] | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        response_format: dict[str, object] | None = None,
        tools: Sequence[object] | None = None,
        tool_choice: str | Mapping[str, object] | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = types.MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("__")
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                ),
            )
            and v is not None
        }

    def get_supported_openai_params_stt(self):
        return [
            "prompt",
            "response_format",
            "temperature",
            "language",
            "timestamp_granularities",
        ]

    def get_supported_openai_response_formats_stt(self) -> list[str]:
        return ["json", "verbose_json", "text"]

    def _groq_accepts_timestamp_granularities(self, value: object, response_format: object) -> bool:
        if response_format != "verbose_json" or not value or not isinstance(value, (str, list, tuple)):
            return False
        try:
            _TIMESTAMP_GRANULARITIES.validate_python([value] if isinstance(value, str) else value)
        except ValidationError:
            return False
        return True

    def map_openai_params_stt(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        response_formats: Final = self.get_supported_openai_response_formats_stt()
        should_drop: Final = litellm.drop_params is True or drop_params is True
        for param, value in non_default_params.items():
            if param == "response_format":
                if value in response_formats:
                    optional_params[param] = value
                else:
                    if litellm.drop_params is True or drop_params is True:
                        pass
                    else:
                        raise litellm.utils.UnsupportedParamsError(
                            message=f"Groq doesn't support response_format={value}. To drop unsupported openai params from the call, set `litellm.drop_params = True`",
                            status_code=400,
                        )
            elif param == "timestamp_granularities" and not self._groq_accepts_timestamp_granularities(
                value, non_default_params.get("response_format")
            ):
                if not should_drop:
                    raise litellm.utils.UnsupportedParamsError(
                        message=(
                            "Groq only supports timestamp_granularities of 'word' and 'segment' "
                            "with response_format=verbose_json, "
                            f"got timestamp_granularities={value}. "
                            "To drop unsupported openai params from the call, "
                            "set `litellm.drop_params = True`"
                        ),
                        status_code=400,
                    )
            else:
                optional_params[param] = (
                    [value] if param == "timestamp_granularities" and isinstance(value, str) else value
                )
        return optional_params
