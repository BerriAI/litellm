"""
Docker Model Runner Embedding API Configuration.

Docker Model Runner provides OpenAI-compatible embeddings via:
/engines/v1/embeddings

Docs: https://docs.docker.com/ai/model-runner/api-reference/
"""

from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse
from litellm.utils import (
    convert_to_model_response_object,  # pyright: ignore[reportUnknownVariableType]  # legacy converter has a partially unknown signature
)

_RESPONSE_OBJECT: Final = TypeAdapter(dict[str, object])


class DockerModelRunnerEmbeddingError(BaseLLMException):
    pass


class DockerModelRunnerEmbeddingConfig(BaseEmbeddingConfig):
    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: signature dictated by BaseEmbeddingConfig
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        default_headers: Final[dict[str, object]] = {  # mutable-ok: API request headers
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key or 'dummy-key'}",
        }
        return {**default_headers, **headers}

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base_url: Final = (
            api_base or get_secret_str("DOCKER_MODEL_RUNNER_API_BASE") or "http://localhost:12434/engines/v1"
        ).rstrip("/")
        return base_url if base_url.endswith("/embeddings") else f"{base_url}/embeddings"

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        normalized_input: Final = [input] if isinstance(input, str) else input
        return {
            "model": model,
            "input": normalized_input,
            **optional_params,
        }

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
        logging_obj.post_call(original_response=raw_response.text)  # pyright: ignore[reportUnknownMemberType]  # legacy logging hook has partially unknown parameters
        response_json: Final = _RESPONSE_OBJECT.validate_python(raw_response.json())
        converted: Final = convert_to_model_response_object(
            response_object=response_json,
            model_response_object=model_response,
            response_type="embedding",
        )
        if not isinstance(converted, EmbeddingResponse):
            raise TypeError("Docker Model Runner returned a non-embedding response")
        return converted

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: signature dictated by BaseEmbeddingConfig
        return [
            "timeout",
            "dimensions",
            "encoding_format",
            "user",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],  # mutable-ok: signature dictated by BaseEmbeddingConfig
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: provider transform contract
        mapped: Final = {k: v for k, v in non_default_params.items() if k in self.get_supported_openai_params(model)}
        return {**optional_params, **mapped}

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: signature dictated by BaseEmbeddingConfig
    ) -> BaseLLMException:
        return DockerModelRunnerEmbeddingError(
            message=error_message,
            status_code=status_code,
            headers=headers,
        )
