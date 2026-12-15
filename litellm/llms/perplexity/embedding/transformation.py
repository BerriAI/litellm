"""
Perplexity AI Embedding API

Docs: https://docs.perplexity.ai/api-reference/embeddings-post

Supports models:
  - pplx-embed-v1-0.6b  (1024 dims, 32 K context)
  - pplx-embed-v1-4b    (2560 dims, 32 K context)

Perplexity returns embeddings as base64-encoded signed int8 values by default.
This module decodes them into float arrays for OpenAI-compatible responses.
With encoding_format="base64_binary" each embedding is one packed bit per dimension,
which is returned as the base64 string Perplexity sent.
"""

import base64
import builtins
import struct
from collections.abc import Mapping, Sequence
from typing import Final, Literal

import httpx
from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import provider_reported_usage_cost
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, Usage

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_INT: Final = TypeAdapter(int, config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)


@with_config(ConfigDict(extra="allow", strict=True))
class _PerplexityEmbeddingResponse(TypedDict, total=False):
    model: ReadOnly[str | None]
    object: ReadOnly[Literal["list"]]
    data: ReadOnly[Sequence[builtins.object] | Mapping[str, builtins.object] | Literal[""]]
    usage: ReadOnly[builtins.object]


_EMBEDDING_RESPONSE_ADAPTER: Final = TypeAdapter(_PerplexityEmbeddingResponse)


class PerplexityEmbeddingError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict | httpx.Headers = {},
    ):
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(method="POST", url="https://api.perplexity.ai/v1/embeddings")
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(
            status_code=status_code,
            message=message,
            headers=headers,
        )


class PerplexityEmbeddingConfig(BaseEmbeddingConfig):
    """
    Reference: https://docs.perplexity.ai/api-reference/embeddings-post
    """

    def __init__(self) -> None:
        pass

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        if api_base:
            clean_api_base: Final = api_base.rstrip("/")
            if not clean_api_base.endswith("/embeddings"):
                return join_api_base(clean_api_base, "v1/embeddings")
            return clean_api_base
        return "https://api.perplexity.ai/v1/embeddings"

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "dimensions",
            "encoding_format",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        for k, v in non_default_params.items():
            if k == "dimensions":
                optional_params["dimensions"] = v
            elif k == "encoding_format" and v != "float":
                optional_params["encoding_format"] = v
        return optional_params

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        if api_key is None:
            api_key = get_secret_str("PERPLEXITYAI_API_KEY") or get_secret_str("PERPLEXITY_API_KEY")
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        return {
            "model": model,
            "input": input,
            **optional_params,
        }

    @staticmethod
    def _decode_base64_embedding(embedding_value: object) -> object:
        """
        Decode a Perplexity embedding into a list of floats.

        Perplexity returns base64-encoded signed int8 values by default.
        If the value is already a list of numbers (e.g. from a mock or
        future float format), it is returned as-is.
        """
        if isinstance(embedding_value, list):
            return embedding_value
        if isinstance(embedding_value, str):
            raw_bytes: Final = base64.b64decode(embedding_value)
            count: Final = len(raw_bytes)
            int8_values: Final[tuple[int, ...]] = struct.unpack(f"{count}b", raw_bytes)
            return [float(v) / 127.0 for v in int8_values]
        return embedding_value

    def transform_embedding_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: Mapping[str, object] = {},
        optional_params: Mapping[str, object] = {},
        litellm_params: Mapping[str, object] = {},
    ) -> EmbeddingResponse:
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise PerplexityEmbeddingError(
                message=unparseable_response_message(raw_response, e), status_code=raw_response.status_code
            ) from None

        try:
            response_data: Final[_PerplexityEmbeddingResponse] = _EMBEDDING_RESPONSE_ADAPTER.validate_python(
                raw_response_json
            )
        except ValidationError as e:
            raise PerplexityEmbeddingError(
                message=unparseable_response_message(raw_response, e), status_code=raw_response.status_code
            ) from None

        model_response.model = response_data.get("model", model)
        model_response.object = response_data.get("object", "list")

        raw_data: Final = response_data.get("data", [])
        returns_packed_binary: Final = request_data.get("encoding_format") == "base64_binary"
        decoded_data: Final[list[dict[str, object]]] = []
        for item in raw_data:
            decoded_item = dict(_JSON_OBJECT.validate_python(item))
            if not returns_packed_binary:
                decoded_item["embedding"] = self._decode_base64_embedding(decoded_item.get("embedding"))
            decoded_data.append(decoded_item)
        model_response.data = decoded_data

        usage_data: Final = _JSON_OBJECT.validate_python(response_data.get("usage", {}))
        usage: Final = Usage(
            prompt_tokens=_INT.validate_python(
                usage_data.get("prompt_tokens", 0) or usage_data.get("total_tokens", 0) or 0
            ),
            total_tokens=_INT.validate_python(usage_data.get("total_tokens", 0) or 0),
            cost=provider_reported_usage_cost(usage_data, "perplexity"),
        )
        model_response.usage = usage
        return model_response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict | httpx.Headers,
    ) -> BaseLLMException:
        return PerplexityEmbeddingError(message=error_message, status_code=status_code, headers=headers)
