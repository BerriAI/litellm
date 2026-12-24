from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final

import httpx

from litellm.litellm_core_utils.core_helpers import set_response_cost_in_hidden_params
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import decoded_json
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig
from litellm.llms.opencode.common_utils import (
    OPENCODE_GO_PROVIDER,
    OPENCODE_PROVIDER,
    OpenCodeError,
    opencode_api_base,
    opencode_api_base_without_version,
    opencode_headers,
    opencode_reported_cost,
)
from litellm.types.llms.openai import AllEmbeddingInputValues
from litellm.types.utils import EmbeddingResponse
from litellm.utils import (
    convert_to_model_response_object,  # pyright: ignore[reportUnknownVariableType]  # legacy helper has partially unknown response union
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj


class OpenCodeEmbeddingConfig(BaseEmbeddingConfig):
    llm_provider: ClassVar[str] = OPENCODE_PROVIDER

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseConfig contract returns a plain dict
        return opencode_headers(headers, litellm_params, api_key, model, self.llm_provider, generate_session_id=False)

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        return ensure_api_route(
            opencode_api_base_without_version(opencode_api_base(api_base, model=model, provider=self.llm_provider)),
            "v1/embeddings",
        )

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig contract returns a plain dict
        normalized_input: Final = [input] if isinstance(input, str) else input
        normalized_model: Final = model.removeprefix(f"{self.llm_provider}/")
        return {
            "model": normalized_model,
            "input": normalized_input,
            **optional_params,
        }

    def transform_embedding_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: EmbeddingResponse,
        logging_obj: "_LiteLLMLoggingObj",
        api_key: str | None,
        request_data: Mapping[str, object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
    ) -> EmbeddingResponse:
        logging_obj.post_call(original_response=raw_response.text)  # pyright: ignore[reportUnknownMemberType]  # Logging.post_call takes untyped payloads
        response_json: Final = decoded_json(raw_response)
        response: Final = convert_to_model_response_object(
            response_object=response_json,
            model_response_object=model_response,
            response_type="embedding",
        )
        if not isinstance(response, EmbeddingResponse):
            raise TypeError("OpenCode embedding response did not produce an EmbeddingResponse")
        if isinstance(response_json, Mapping):
            reported_cost: Final = opencode_reported_cost(response_json.get("usage"), self.llm_provider)
            if reported_cost is not None:
                set_response_cost_in_hidden_params(response, reported_cost)
        return response

    def get_supported_openai_params(
        self, model: str
    ) -> list[str]:  # mutable-ok: BaseEmbeddingConfig contract returns a list
        return ["timeout", "dimensions", "encoding_format", "user"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig contract returns a plain dict
        supported_params: Final = frozenset(self.get_supported_openai_params(model))
        return {
            **optional_params,
            **{param: value for param, value in non_default_params.items() if param in supported_params},
        }

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, str] | httpx.Headers
    ) -> OpenCodeError:
        return OpenCodeError(
            status_code=status_code,
            message=error_message,
            headers=headers if isinstance(headers, httpx.Headers) else dict(headers),
        )


class OpenCodeGoEmbeddingConfig(OpenCodeEmbeddingConfig):
    llm_provider: ClassVar[str] = OPENCODE_GO_PROVIDER
