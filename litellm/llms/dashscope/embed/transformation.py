"""
Transformation logic from OpenAI /v1/embeddings format to DashScope's /v1/embeddings format.

Supports
- text-embedding-v4
- text-embedding-v3

Endpoint
- https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings

Docs - https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api
"""

from collections.abc import Mapping
from typing import Final, Protocol, runtime_checkable

import httpx2 as httpx
from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import json_contains
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, Usage

from ..common_utils import DashScopeError, resolve_dashscope_openai_api_base

DEFAULT_API_BASE: Final = "https://dashscope.aliyuncs.com/compatible-mode/v1"

_DECODED_JSON: Final = TypeAdapter(object)


@runtime_checkable
class _SupportsGetItem(Protocol):
    def __getitem__(self, key: str, /) -> object: ...


def _subscript(value: object, key: str) -> object:
    if isinstance(value, _SupportsGetItem):
        return value[key]
    raise TypeError(f"'{type(value).__name__}' object is not subscriptable")


@with_config(ConfigDict(extra="allow", strict=True))
class _DashScopeUsage(TypedDict, total=False):
    prompt_tokens: NotRequired[ReadOnly[int]]
    total_tokens: NotRequired[ReadOnly[int]]


@with_config(ConfigDict(extra="allow", strict=True))
class _DashScopeEmbeddingResponse(TypedDict, total=False):
    data: NotRequired[ReadOnly[list[object]]]
    model: NotRequired[ReadOnly[str | None]]
    usage: NotRequired[ReadOnly[_DashScopeUsage | None]]
    id: NotRequired[ReadOnly[object]]


_DASHSCOPE_EMBEDDING_RESPONSE: Final = TypeAdapter(_DashScopeEmbeddingResponse)


class DashScopeEmbeddingConfig(BaseEmbeddingConfig):
    """
    Reference: https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api

    DashScope exposes an OpenAI-compatible /v1/embeddings endpoint, so the
    request and response shapes are nearly identical to OpenAI's.
    """

    def __init__(self) -> None:
        pass

    def get_supported_openai_params(self, model: str) -> list[str]:
        # DashScope's compatible-mode embeddings API accepts the same params as OpenAI.
        # `dimensions` / `encoding_format` are only honored by text-embedding-v3 / v4;
        # earlier versions silently ignore them server-side.
        return ["dimensions", "encoding_format", "user"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool = False,
    ) -> dict[str, object]:
        supported: Final = self.get_supported_openai_params(model)
        for k, v in non_default_params.items():
            if v is None:
                continue
            if k in supported:
                optional_params[k] = v
            # unsupported params are dropped when drop_params=True;
            # the upstream _check_valid_arg already raised UnsupportedParamsError
            # for drop_params=False before this method is called.
        return optional_params

    def _resolve_api_key(self, api_key: str | None) -> str:
        resolved_api_key: Final = api_key if api_key is not None else get_secret_str("DASHSCOPE_API_KEY")
        if resolved_api_key is None:
            raise ValueError(
                "DashScope API key is required. Set 'DASHSCOPE_API_KEY' env var or pass api_key explicitly."
            )
        return resolved_api_key

    def _resolve_embedding_api_base(self, api_base: str | None) -> str:
        return resolve_dashscope_openai_api_base(api_base, default=DEFAULT_API_BASE)

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._resolve_api_key(api_key)}",
            **headers,
        }

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(self._resolve_embedding_api_base(api_base), "embeddings")

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        data: Final[dict[str, object]] = {
            "model": model,
            "input": input,
        }
        for key in ("dimensions", "encoding_format", "user"):
            value = optional_params.get(key)
            if value is not None:
                data[key] = value
        return data

    def transform_embedding_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None,
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> EmbeddingResponse:
        try:
            response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise DashScopeError(
                status_code=raw_response.status_code,
                message=f"Failed to parse DashScope response as JSON: {e}",
            )

        logging_obj.post_call(
            input=request_data.get("input"),
            api_key=api_key,
            additional_args={"complete_input_dict": request_data},
            original_response=response_json,
        )

        if json_contains(response_json, "error"):
            error: Final = _subscript(response_json, "error")
            message: Final = error.get("message", str(error)) if isinstance(error, dict) else str(error)
            raise DashScopeError(
                status_code=raw_response.status_code,
                message=message,
            )

        parsed_response: Final = _DASHSCOPE_EMBEDDING_RESPONSE.validate_python(response_json)
        model_response.object = "list"
        model_response.data = parsed_response.get("data", [])
        model_response.model = parsed_response.get("model", model)

        usage: Final = parsed_response.get("usage") or {}
        prompt_tokens: Final = usage.get("prompt_tokens", 0)
        total_tokens: Final = usage.get("total_tokens", prompt_tokens)
        setattr(
            model_response,
            "usage",
            Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=total_tokens,
            ),
        )

        if "id" in parsed_response:
            setattr(model_response, "id", parsed_response["id"])

        return model_response

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict | httpx.Headers,
    ) -> BaseLLMException:
        if isinstance(headers, dict):
            headers = httpx.Headers(headers)
        return DashScopeError(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
