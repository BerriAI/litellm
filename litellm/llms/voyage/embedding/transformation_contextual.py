"""
This module is used to transform the request and response for the Voyage contextualized embeddings API.
This would be used for all the contextualized embeddings models in Voyage.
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
from litellm.llms.voyage.common_utils import get_voyage_api_base, get_voyage_api_key
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, Usage

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_INT: Final = TypeAdapter(int)
_DECODED_JSON: Final = TypeAdapter(object)


class _EmbeddingListEnvelope(TypedDict, total=False):
    model: ReadOnly[str | None]
    object: ReadOnly[Required[Literal["list"]]]


class VoyageError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict[str, object] | httpx.Headers = {},
    ):
        self.status_code = status_code
        self.message = message
        self.request = httpx.Request(
            method="POST",
            url="https://api.voyageai.com/v1/contextualizedembeddings",
        )
        self.response = httpx.Response(status_code=status_code, request=self.request)
        super().__init__(
            status_code=status_code,
            message=message,
            headers=headers,
        )


class VoyageContextualEmbeddingConfig(BaseEmbeddingConfig):
    """
    Reference: https://docs.voyageai.com/reference/embeddings-api
    """

    def __init__(self) -> None:
        pass

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(get_voyage_api_base(api_base, api_key), "contextualizedembeddings")

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: base class signature
        return ["encoding_format", "dimensions"]

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: base class signature
        optional_params: dict[str, object],  # mutable-ok: base class signature
        model: str,
        drop_params: bool,
    ) -> dict:  # mutable-ok: base class signature
        """
        Map OpenAI params to Voyage params

        Reference: https://docs.voyageai.com/reference/contextualized-embeddings-api
        """
        if "encoding_format" in non_default_params:
            optional_params["encoding_format"] = non_default_params["encoding_format"]
        if "dimensions" in non_default_params:
            optional_params["output_dimension"] = non_default_params["dimensions"]
        return optional_params

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: base class signature
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {get_voyage_api_key(api_key)}",
        }

    AUTO_CHUNK_SIZE: Final = 32000

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues | list[list[str]],
        optional_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        return {
            "inputs": [input] if isinstance(input, str) else input,
            "model": model,
            **self._auto_chunk_params(input, optional_params),
            **optional_params,
        }

    @classmethod
    def _auto_chunk_params(
        cls,
        input: AllEmbeddingInputValues | list[list[str]],
        optional_params: Mapping[str, object],
    ) -> Mapping[str, object]:
        is_flat: Final = isinstance(input, str) or all(isinstance(item, str) for item in input)
        if not is_flat or optional_params.get("input_type") == "query":
            return {}
        return {
            "enable_auto_chunking": True,
            "chunk_size": cls.AUTO_CHUNK_SIZE,
            "input_type": "document",
        }

    def transform_embedding_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: dict[str, object] = {},
        optional_params: dict[str, object] = {},
        litellm_params: dict[str, object] = {},
    ) -> EmbeddingResponse:
        try:
            raw_response_json: Final = raw_response.json()
        except Exception:
            raise VoyageError(
                message=raw_response.text,
                status_code=raw_response.status_code,
            )

        envelope: Final[_EmbeddingListEnvelope] = raw_response_json
        model_response.model = envelope.get("model")
        model_response.data = raw_response_json.get("data")
        model_response.object = envelope.get("object")

        response_body: Final = require_get(_DECODED_JSON.validate_python(raw_response_json))
        usage_payload: Final = _JSON_OBJECT.validate_python(response_body.get("usage", {}))
        usage: Final = Usage(
            prompt_tokens=_INT.validate_python(usage_payload.get("total_tokens", 0) or 0),
            total_tokens=_INT.validate_python(usage_payload.get("total_tokens", 0) or 0),
        )
        model_response.usage = usage
        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return VoyageError(message=error_message, status_code=status_code, headers=headers)

    @staticmethod
    def is_contextualized_embeddings(model: str) -> bool:
        return "context" in model.lower()
