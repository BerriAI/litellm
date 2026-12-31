from collections.abc import Mapping, Sequence

import httpx

from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse

from ..common_utils import authorization, endpoint


class TextMineEmbeddingConfig(BaseEmbeddingConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseEmbeddingConfig requires a list
        return ["dimensions", "encoding_format"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig requires a dict
        return {
            **optional_params,
            **{k: v for k, v in non_default_params.items() if k in self.get_supported_openai_params(model)},
        }

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig requires a dict
        return dict(authorization(api_key, headers))

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return endpoint(api_base, "embeddings")

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig requires a dict
        if not input or (not isinstance(input, str) and not all(isinstance(item, str) for item in input)):
            raise ValueError("TextMine embeddings require strings")
        return {"model": f"textmine/{model}", "input": input, **optional_params}

    def transform_embedding_request_for_call(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
        api_base: str | None,
        extra_body: Mapping[str, object] | None,
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig requires a dict
        if extra_body and extra_body.keys() - {"input_type"}:
            raise ValueError("Only input_type is supported in the TextMine request body extension")
        return self.transform_embedding_request(model, input, optional_params, headers)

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
        return EmbeddingResponse.model_validate_json(raw_response.content)

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: Mapping[str, object] | httpx.Headers,
    ) -> BaseLLMException:
        return BaseLLMException(message=error_message, status_code=status_code, headers=dict(headers))
