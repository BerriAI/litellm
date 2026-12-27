"""
Translate from OpenAI's `/v1/embeddings` to Sagemaker's `/invoke`

In the Huggingface TGI format.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import AllEmbeddingInputValues

from httpx2._models import Headers, Response
from pydantic import TypeAdapter

from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.llms.voyage.embedding.transformation import VoyageEmbeddingConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import EmbeddingResponse, Usage

from ..common_utils import SagemakerError
from .cohere_transformation import SagemakerCohereEmbeddingConfig
from .jumpstart_transformation import SagemakerJumpStartEmbeddingConfig
from .openai_transformation import SagemakerOpenAIEmbeddingConfig

OPENAI_COMPATIBLE_ROUTE: Final = "openai/"
JUMPSTART_ROUTE: Final = "jumpstart/"
ROUTES: Final = (OPENAI_COMPATIBLE_ROUTE, JUMPSTART_ROUTE)
_DECODED_JSON: Final = TypeAdapter(object)


def _model_specific_config(model: str) -> BaseEmbeddingConfig | None:
    if model.startswith(OPENAI_COMPATIBLE_ROUTE):
        return SagemakerOpenAIEmbeddingConfig()
    if model.startswith(JUMPSTART_ROUTE):
        return SagemakerJumpStartEmbeddingConfig()
    model_lower: Final = model.lower()
    if "voyage" in model_lower:
        return VoyageEmbeddingConfig(forwards_float_encoding_format=True)
    if "cohere" in model_lower:
        return SagemakerCohereEmbeddingConfig()
    return None


class SagemakerEmbeddingConfig(BaseEmbeddingConfig):
    """
    SageMaker embedding configuration factory for supporting embedding parameters
    """

    def __init__(self) -> None:
        pass

    @classmethod
    def get_model_config(cls, model: str) -> "BaseEmbeddingConfig":
        """
        Factory method to get the appropriate embedding config based on model type

        Args:
            model: The model name, optionally prefixed with the `openai/` route for
                endpoints whose container serves the OpenAI embeddings API, or the `jumpstart/`
                route for JumpStart Hugging Face sentence-similarity containers

        Returns:
            Appropriate embedding config instance
        """
        specific_config: Final = _model_specific_config(model)
        return cls() if specific_config is None else specific_config

    @staticmethod
    def get_endpoint_name(model: str) -> str:
        return next((model.removeprefix(route) for route in ROUTES if model.startswith(route)), model)

    def get_supported_openai_params(self, model: str) -> list[str]:
        specific_config: Final = _model_specific_config(model)
        return [] if specific_config is None else specific_config.get_supported_openai_params(model)

    def map_openai_params(
        self,
        non_default_params: dict[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        return optional_params

    def get_error_class(self, error_message: str, status_code: int, headers: dict | Headers) -> BaseLLMException:
        return SagemakerError(message=error_message, status_code=status_code, headers=headers)

    def transform_embedding_request(
        self,
        model: str,
        input: "AllEmbeddingInputValues",
        optional_params: dict[str, object],
        headers: dict[str, object],
    ) -> dict[str, object]:
        """
        Transform embedding request for Hugging Face models on SageMaker
        """
        # HF models expect "inputs" field (plural)
        return {"inputs": input, **optional_params}

    def transform_embedding_response(
        self,
        model: str,
        raw_response: Response,
        model_response: "EmbeddingResponse",
        logging_obj: "LiteLLMLoggingObj",
        api_key: str | None = None,
        request_data: dict = {},
        optional_params: dict[str, object] = {},
        litellm_params: dict[str, object] = {},
    ) -> "EmbeddingResponse":
        """
        Transform embedding response for Hugging Face models on SageMaker
        """
        try:
            response_data: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise SagemakerError(
                message=f"Failed to parse response: {e}",
                status_code=raw_response.status_code,
            )

        # Handle both raw array format (TEI) and wrapped format (standard HF)
        if isinstance(response_data, list):
            # TEI and some HF models return raw embedding arrays directly
            embeddings = response_data
        elif isinstance(response_data, dict) and "embedding" in response_data:
            # Standard HF format with "embedding" key
            embeddings = response_data["embedding"]
        else:
            raise SagemakerError(
                status_code=500,
                message=f"Unexpected response format. Expected list or dict with 'embedding' key, got: {type(response_data).__name__}",
            )

        if not isinstance(embeddings, list):
            raise SagemakerError(
                status_code=422,
                message=f"HF response not in expected format - {embeddings}",
            )

        output_data: Final = []
        for idx, embedding in enumerate(embeddings):
            output_data.append({"object": "embedding", "index": idx, "embedding": embedding})

        model_response.object = "list"
        model_response.data = output_data
        model_response.model = model

        # Calculate usage from request data
        input_texts: Final = request_data.get("inputs", [])
        input_tokens = 0
        for text in input_texts:
            input_tokens += len(text.split())  # Simple word count fallback

        model_response.usage = Usage(
            prompt_tokens=input_tokens,
            completion_tokens=0,
            total_tokens=input_tokens,
        )

        return model_response

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: dict[str, object],
        litellm_params: dict[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:
        """
        Validate environment for SageMaker embeddings
        """
        return {"Content-Type": "application/json"}
