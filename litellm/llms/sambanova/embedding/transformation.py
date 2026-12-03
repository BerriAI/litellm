"""
This is OpenAI compatible - no transformation is applied

"""

from collections.abc import Mapping
from typing import Final, Literal

import httpx
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import ReadOnly, Required, TypedDict

from litellm.litellm_core_utils.core_helpers import require_get
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, Usage

from ..common_utils import SambaNovaError

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_INT: Final = TypeAdapter(int)
_DECODED_JSON: Final = TypeAdapter(object)


class _EmbeddingListEnvelope(TypedDict, total=False):
    model: ReadOnly[str | None]
    object: ReadOnly[Required[Literal["list"]]]


class SambaNovaEmbeddingConfig(BaseEmbeddingConfig):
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
        if api_base is None:
            raise ValueError("api_base is required for SambaNova embeddings")
        return ensure_api_route(api_base, "embeddings")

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
        if api_key is None:
            api_key = get_secret_str("SAMBANOVA_API_KEY")

        default_headers: Final[dict[str, object]] = {
            "Authorization": f"Bearer {api_key}",
            "accept": "application/json",
            "Content-Type": "application/json",
        }

        # If 'Authorization' is provided in headers, it overrides the default.
        if "Authorization" in headers:
            default_headers["Authorization"] = headers["Authorization"]

        # Merge other headers, overriding any default ones except Authorization
        return {**default_headers, **headers}

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Non additional params supported, placeholder method for future supported params
        https://docs.sambanova.ai/cloud/api-reference/endpoints/embeddings-api
        """
        return []

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        No transformation is applied - SambaNova is openai compatible
        """
        supported_openai_params: Final = self.get_supported_openai_params(model)
        for param, value in non_default_params.items():
            if param in supported_openai_params:
                optional_params[param] = value
        return optional_params

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        return {
            "input": input,
            "model": model,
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
        try:
            raw_response_json: Final = raw_response.json()
        except Exception:
            raise SambaNovaError(
                message=raw_response.text,
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        envelope: Final[_EmbeddingListEnvelope] = raw_response_json
        model_response.model = envelope.get("model")
        model_response.data = raw_response_json.get("data")
        model_response.object = envelope.get("object")

        response_body: Final = require_get(_DECODED_JSON.validate_python(raw_response_json))
        usage_payload: Final = _JSON_OBJECT.validate_python(response_body.get("usage", {}))
        usage: Final = Usage(
            prompt_tokens=_INT.validate_python(usage_payload.get("prompt_tokens", 0) or 0),
            total_tokens=_INT.validate_python(usage_payload.get("total_tokens", 0) or 0),
        )

        model_response.usage = usage
        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return SambaNovaError(message=error_message, status_code=status_code, headers=headers)
