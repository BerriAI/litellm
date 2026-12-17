"""
Transformation logic from OpenAI /v1/embeddings format to Bedrock Amazon Titan V2 /invoke format.

Why separate file? Make it easy to see how transformation works

Convers
- v2 request format

Docs - https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html
"""

import types
from collections.abc import Mapping
from typing import Final

from litellm.llms.base_llm.unparseable_response import reply_wording_note
from litellm.types.llms.bedrock import (
    AmazonTitanV2EmbeddingRequest,
    AmazonTitanV2EmbeddingResponse,
)
from litellm.types.utils import Embedding, EmbeddingResponse, Usage


class AmazonTitanV2Config:
    """
    Reference: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html

    normalize: boolean - flag indicating whether or not to normalize the output embeddings. Defaults to true
    dimensions: int - The number of dimensions the output embeddings should have. The following values are accepted: 1024 (default), 512, 256.
    """

    normalize: bool | None = None
    dimensions: int | None = None

    def __init__(self, normalize: bool | None = None, dimensions: int | None = None) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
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

    def get_supported_openai_params(self) -> list[str]:
        return ["dimensions", "encoding_format"]

    def map_openai_params(
        self, non_default_params: Mapping[str, object], optional_params: dict[str, object]
    ) -> dict[str, object]:
        for k, v in non_default_params.items():
            if k == "dimensions":
                optional_params["dimensions"] = v
            elif k == "encoding_format":
                # Map OpenAI encoding_format to AWS embeddingTypes
                if v == "float":
                    optional_params["embeddingTypes"] = ["float"]
                elif v == "base64":
                    # base64 maps to binary format in AWS
                    optional_params["embeddingTypes"] = ["binary"]
                else:
                    # For any other encoding format, default to float
                    optional_params["embeddingTypes"] = ["float"]
        return optional_params

    def _transform_request(self, input: str, inference_params: dict) -> AmazonTitanV2EmbeddingRequest:
        return AmazonTitanV2EmbeddingRequest(inputText=input, **inference_params)

    def transform_request(
        self,
        input: str,
        inference_params: dict[str, object],  # mutable-ok: mirrors override contract
    ) -> AmazonTitanV2EmbeddingRequest:
        return self._transform_request(input, inference_params)

    def _transform_response(self, response_list: list[dict], model: str) -> EmbeddingResponse:
        total_prompt_tokens = 0

        transformed_responses: Final[list[Embedding]] = []
        for index, response in enumerate(response_list):
            _parsed_response = AmazonTitanV2EmbeddingResponse(**response)

            # According to AWS docs, embeddingsByType is always present
            # If binary was requested (encoding_format="base64"), use binary data
            # Otherwise, use float data from embeddingsByType or fallback to embedding field
            embedding_data: list[float] | list[int]

            if "embeddingsByType" in _parsed_response and "binary" in _parsed_response["embeddingsByType"]:
                # Use binary data if available (for encoding_format="base64")
                embedding_data = _parsed_response["embeddingsByType"]["binary"]
            elif "embeddingsByType" in _parsed_response and "float" in _parsed_response["embeddingsByType"]:
                # Use float data from embeddingsByType
                embedding_data = _parsed_response["embeddingsByType"]["float"]
            elif "embedding" in _parsed_response:
                # Fallback to legacy embedding field
                embedding_data = _parsed_response["embedding"]
            else:
                raise ValueError(
                    "No embedding data found in response, it has no 'embeddingsByType' binary or float list "
                    f"and no 'embedding' field{reply_wording_note(_parsed_response)}"
                ) from None

            transformed_responses.append(
                Embedding(
                    embedding=embedding_data,
                    index=index,
                    object="embedding",
                )
            )
            total_prompt_tokens += _parsed_response["inputTextTokenCount"]

        usage: Final = Usage(
            prompt_tokens=total_prompt_tokens,
            completion_tokens=0,
            total_tokens=total_prompt_tokens,
        )
        return EmbeddingResponse(model=model, usage=usage, data=transformed_responses)

    def transform_response(
        self,
        response_list: list[dict[str, object]],  # mutable-ok: mirrors override contract
        model: str,
    ) -> EmbeddingResponse:
        return self._transform_response(response_list, model)
