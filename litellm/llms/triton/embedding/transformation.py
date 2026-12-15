from collections.abc import Mapping, Sequence
from typing import Final

import httpx
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.llms.base_llm.chat.transformation import AllMessageValues, BaseLLMException
from litellm.llms.base_llm.embedding.transformation import (
    BaseEmbeddingConfig,
    LiteLLMLoggingObj,
)
from litellm.llms.base_llm.unparseable_response import unparseable_response_message
from litellm.types.llms.openai import AllEmbeddingInputValues
from litellm.types.utils import EmbeddingResponse, Usage
from litellm.utils import token_counter

from ..common_utils import TritonError


class _TritonEmbeddingOutput(TypedDict):
    shape: ReadOnly[Sequence[int]]
    data: ReadOnly[Sequence[float]]


class _TritonEmbeddingResponse(TypedDict):
    outputs: ReadOnly[Sequence[_TritonEmbeddingOutput]]
    model_name: NotRequired[ReadOnly[str]]


class TritonEmbeddingConfig(BaseEmbeddingConfig):
    """
    Transformations for triton /embeddings endpoint (This is a trtllm model)
    """

    def __init__(self) -> None:
        pass

    def get_supported_openai_params(self, model: str) -> list[str]:
        return []

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        Map OpenAI params to Triton Embedding params
        """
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
    ) -> dict[str, object]:
        return {}

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        return {
            "inputs": [
                {
                    "name": "input_text",
                    "shape": [len(input)],
                    "datatype": "BYTES",
                    "data": input,
                }
            ]
        }

    def transform_embedding_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: EmbeddingResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: dict[str, object] = {},
        optional_params: Mapping[str, object] = {},
        litellm_params: Mapping[str, object] = {},
    ) -> EmbeddingResponse:
        try:
            raw_response_json: Final[_TritonEmbeddingResponse] = raw_response.json()
        except Exception as e:
            raise TritonError(
                message=unparseable_response_message(raw_response, e), status_code=raw_response.status_code
            ) from None

        _embedding_output: Final[list[dict[str, object]]] = []

        _outputs: Final = raw_response_json["outputs"]
        for output in _outputs:
            _shape = output["shape"]
            _data = output["data"]
            _split_output_data = self.split_embedding_by_shape(_data, _shape)

            for idx, embedding in enumerate(_split_output_data):
                _embedding_output.append(
                    {
                        "object": "embedding",
                        "index": idx,
                        "embedding": embedding,
                    }
                )

        model_response.model = raw_response_json.get("model_name", "None")
        model_response.data = _embedding_output
        model_response.usage = self._build_embedding_usage(model=model, request_data=request_data)
        return model_response

    def _build_embedding_usage(self, model: str, request_data: dict) -> Usage:
        input_data: Final = request_data.get("inputs", [])
        input_text_values: list[str] = []
        for item in input_data:
            if isinstance(item, dict) and item.get("name") == "input_text":
                data_values = item.get("data", [])
                if isinstance(data_values, list):
                    input_text_values = [str(value) for value in data_values]
                break

        prompt_tokens = 0
        for text in input_text_values:
            if not text:
                continue
            try:
                prompt_tokens += token_counter(model=model, text=text)
            except Exception:
                prompt_tokens += len(text.split())

        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return TritonError(message=error_message, status_code=status_code, headers=headers)

    @staticmethod
    def split_embedding_by_shape(data: Sequence[float], shape: Sequence[int]) -> list[Sequence[float]]:
        if len(shape) != 2:
            raise ValueError("Shape must be of length 2.")
        embedding_size: Final = shape[1]
        return [data[i * embedding_size : (i + 1) * embedding_size] for i in range(shape[0])]
