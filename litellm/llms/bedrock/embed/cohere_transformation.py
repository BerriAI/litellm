"""
Transformation logic from OpenAI /v1/embeddings format to Bedrock Cohere /invoke format.

Why separate file? Make it easy to see how transformation works
"""

from collections.abc import Iterable, Mapping
from typing import Final

from litellm.llms.cohere.embed.transformation import CohereEmbeddingConfig
from litellm.types.llms.bedrock import CohereEmbeddingRequest


class BedrockCohereEmbeddingConfig:
    def __init__(self) -> None:
        pass

    def get_supported_openai_params(self) -> list[str]:
        return ["encoding_format", "dimensions"]

    def map_openai_params(self, non_default_params: Mapping[str, object], optional_params: dict[str, object]) -> dict:
        for k, v in non_default_params.items():
            if k == "encoding_format":
                optional_params["embedding_types"] = [
                    "float" if fmt == "base64" else fmt for fmt in (tuple(v) if isinstance(v, list) else (v,))
                ]
            elif k == "dimensions":
                optional_params["output_dimension"] = v
        return optional_params

    def _is_v3_model(self, model: str) -> bool:
        return "3" in model

    def _transform_request(
        self,
        model: str,
        input: list[str],
        inference_params: dict[str, object],
        custom_llm_provider: str,
        extra_body_fields: Iterable[str] = (),
    ) -> CohereEmbeddingRequest:
        transformed_request: Final = CohereEmbeddingConfig()._transform_request(
            model, input, inference_params, custom_llm_provider, extra_body_fields
        )

        new_transformed_request: Final = CohereEmbeddingRequest(
            input_type=transformed_request["input_type"],
        )
        for k in CohereEmbeddingRequest.__annotations__:
            if k in transformed_request and not (k == "inputs" and k in inference_params):
                new_transformed_request[k] = transformed_request[k]

        return new_transformed_request

    def transform_request(
        self,
        model: str,
        input: list[str],  # mutable-ok: mirrors override contract
        inference_params: dict[str, object],  # mutable-ok: mirrors override contract
        custom_llm_provider: str = "bedrock",
        extra_body_fields: Iterable[str] = (),
    ) -> CohereEmbeddingRequest:
        return self._transform_request(model, input, inference_params, custom_llm_provider, extra_body_fields)
