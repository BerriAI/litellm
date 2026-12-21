"""
CometAPI Embedding API support - OpenAI compatible
"""

from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.core_helpers import require_get
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, Usage

from ..common_utils import CometAPIException

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_INT: Final = TypeAdapter(int)
_DECODED_JSON: Final = TypeAdapter(object)


class CometAPIEmbeddingConfig(BaseEmbeddingConfig):
    """
    Configuration class for CometAPI Embedding API.

    Since CometAPI is OpenAI-compatible, this class provides OpenAI-standard
    embedding functionality with CometAPI-specific authentication and endpoints.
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
        """
        Get the complete URL for the CometAPI embedding endpoint.
        """
        return join_api_base("https://api.cometapi.com/v1" if api_base is None else api_base, "embeddings")

    def validate_environment(
        self,
        headers: dict,
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:
        """
        Validate and set up authentication headers for CometAPI.
        """
        if api_key is None:
            api_key = get_secret_str("COMETAPI_KEY")

        default_headers: Final = {
            "Authorization": f"Bearer {api_key}",
            "accept": "application/json",
            "Content-Type": "application/json",
        }

        if "Authorization" in headers:
            default_headers["Authorization"] = headers["Authorization"]

        return {**default_headers, **headers}

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the supported OpenAI parameters for embedding requests.
        CometAPI supports standard OpenAI embedding parameters.
        """
        return [
            "dimensions",
            "encoding_format",
            "user",
        ]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict:
        """
        Map OpenAI parameters to CometAPI format.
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
        """
        Transform the embedding request into CometAPI format.
        """
        return {"input": input, "model": model, **optional_params}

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
        """
        Transform CometAPI response into standard EmbeddingResponse format.
        """
        try:
            raw_response_json: Final = raw_response.json()
        except Exception as e:
            raise CometAPIException(
                message=unparseable_response_message(raw_response, e),
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            ) from None

        model_response.model = raw_response_json.get("model")
        model_response.data = raw_response_json.get("data")
        model_response.object = raw_response_json.get("object")

        response_body: Final = require_get(_DECODED_JSON.validate_python(raw_response_json))
        usage_payload: Final = _JSON_OBJECT.validate_python(response_body.get("usage", {}))
        usage: Final = Usage(
            prompt_tokens=_INT.validate_python(usage_payload.get("prompt_tokens", 0) or 0),
            total_tokens=_INT.validate_python(usage_payload.get("total_tokens", 0) or 0),
        )

        model_response.usage = usage
        return model_response

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        """
        Get the appropriate error class for CometAPI exceptions.
        """
        return CometAPIException(message=error_message, status_code=status_code, headers=headers)
