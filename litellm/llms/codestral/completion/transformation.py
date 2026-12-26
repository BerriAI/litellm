import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, keyword_arguments
from litellm.llms.openai.completion.transformation import OpenAITextCompletionConfig
from litellm.types.llms.databricks import GenericStreamingChunk

_DECODED_JSON: Final = TypeAdapter(object)
_REQUIRED_COUNTS: Final = ("prompt_tokens", "completion_tokens")


class _StreamChunkFields(TypedDict, total=False, extra_items=object):
    pass


def _with_usage(chunk: GenericStreamingChunk, usage_fields: Mapping[str, object] | None) -> GenericStreamingChunk:
    if usage_fields is None or any(usage_fields.get(count) is None for count in _REQUIRED_COUNTS):
        return chunk
    reported: Final = MappingProxyType({key: value for key, value in usage_fields.items() if value is not None})
    with_usage: Final[GenericStreamingChunk] = {
        **chunk,
        "usage": litellm.Usage(**_StreamChunkFields(**keyword_arguments(reported, litellm.Usage))),
    }
    return with_usage


class CodestralTextCompletionConfig(OpenAITextCompletionConfig):
    """
    Reference: https://docs.mistral.ai/api/#operation/createFIMCompletion
    """

    suffix: str | None = None
    temperature: int | None = None
    max_tokens: int | None = None
    min_tokens: int | None = None
    stream: bool | None = None
    random_seed: int | None = None

    def __init__(
        self,
        suffix: str | None = None,
        temperature: int | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        min_tokens: int | None = None,
        stream: bool | None = None,
        random_seed: int | None = None,
        stop: str | None = None,
    ) -> None:
        locals_: Final[dict[str, object]] = locals().copy()
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str):
        return [
            "suffix",
            "temperature",
            "top_p",
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "seed",
            "stop",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        for param, value in non_default_params.items():
            if param == "suffix":
                optional_params["suffix"] = value
            if param == "temperature":
                optional_params["temperature"] = value
            if param == "top_p":
                optional_params["top_p"] = value
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            if param == "stream" and value is True:
                optional_params["stream"] = value
            if param == "stop":
                optional_params["stop"] = value
            if param == "seed":
                optional_params["random_seed"] = value
            if param == "min_tokens":
                optional_params["min_tokens"] = value

        return optional_params

    def _chunk_parser(self, chunk_data: str) -> GenericStreamingChunk:
        text = ""
        is_finished = False
        finish_reason = None
        logprobs = None

        chunk_data = litellm.CustomStreamWrapper.strip_sse_data_from_chunk(chunk_data) or ""
        chunk_data = chunk_data.strip()
        if len(chunk_data) == 0 or chunk_data == "[DONE]":
            return {
                "text": "",
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }
        try:
            chunk_data_dict: Final = json.loads(chunk_data)
        except json.JSONDecodeError:
            return {
                "text": "",
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }

        decoded_chunk: Final = _DECODED_JSON.validate_python(chunk_data_dict)
        original_chunk: Final = litellm.ModelResponseStream(
            **_StreamChunkFields(**keyword_arguments(decoded_chunk, litellm.ModelResponseStream))
        )
        payload: Final = as_str_mapping(decoded_chunk)
        usage_fields: Final = None if payload is None else as_str_mapping(payload.get("usage"))
        _choices: Final = chunk_data_dict.get("choices", []) or []
        if len(_choices) == 0:
            return _with_usage(
                {
                    "text": "",
                    "is_finished": is_finished,
                    "finish_reason": finish_reason,
                },
                usage_fields,
            )
        _choice: Final = _choices[0]
        text = _choice.get("delta", {}).get("content", "")

        if _choice.get("finish_reason") is not None:
            is_finished = True
            finish_reason = _choice.get("finish_reason")
            logprobs = _choice.get("logprobs")

        return _with_usage(
            GenericStreamingChunk(
                text=text,
                original_chunk=original_chunk,
                is_finished=is_finished,
                finish_reason=finish_reason,
                logprobs=logprobs,
            ),
            usage_fields,
        )

    def chunk_parser(
        self,
        chunk_data: str,
    ) -> GenericStreamingChunk:
        return self._chunk_parser(chunk_data)
