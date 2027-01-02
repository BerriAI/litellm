from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import AllEmbeddingInputValues

from httpx2._models import Headers, Response
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.embedding.transformation import BaseEmbeddingConfig, with_base64_embeddings
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import Embedding, EmbeddingResponse, Usage

from ..common_utils import SagemakerError

SUPPORTED_OPENAI_PARAMS: Final = ("encoding_format",)
SERVED_ENCODING_FORMATS: Final = ("float", "base64")
EMBEDDING_MODE: Final = "embedding"
_TEXTS: Final = TypeAdapter(list[str])
_DROP_PARAM_NAMES: Final = TypeAdapter(tuple[object, ...])


class JumpStartEmbeddingsPayload(BaseModel):
    model_config = ConfigDict(frozen=True)
    embedding: tuple[tuple[float, ...], ...]


def _text_inputs(input: "AllEmbeddingInputValues") -> list[str]:  # mutable-ok: the request body is JSON
    if isinstance(input, str):
        return [input]
    try:
        texts: Final = _TEXTS.validate_python(input)
    except ValidationError as e:
        raise SagemakerError(
            status_code=400,
            message="The jumpstart/ route only takes text input, not token ids.",
        ) from e
    if not texts:
        raise SagemakerError(status_code=400, message="input cannot be an empty list.")
    return texts


def _prompt_tokens(request_data: Mapping[str, object] | None) -> int:
    try:
        texts: Final = _TEXTS.validate_python((request_data or {}).get("text_inputs"))
    except ValidationError:
        return 0
    return sum(token_counter(text=text) for text in texts)


def dropped_body_fields(additional_drop_params: object) -> frozenset[str]:
    if not isinstance(additional_drop_params, (list, tuple)):
        return frozenset()
    names: Final = _DROP_PARAM_NAMES.validate_python(additional_drop_params)
    return frozenset(name for name in names if isinstance(name, str)) - {"text_inputs"}


def jumpstart_extra_body_params(config: BaseEmbeddingConfig, extra_body: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(config, SagemakerJumpStartEmbeddingConfig) or "mode" not in extra_body:
        return {}
    return {"mode": extra_body["mode"]}


def without_dropped_jumpstart_fields(
    config: BaseEmbeddingConfig, request_data: Mapping[str, object], dropped: frozenset[str]
) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig takes the request body as a dict
    if not isinstance(config, SagemakerJumpStartEmbeddingConfig):
        return dict(request_data)
    return {k: v for k, v in request_data.items() if k not in dropped}


class SagemakerJumpStartEmbeddingConfig(BaseEmbeddingConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseConfig returns a list
        return list(SUPPORTED_OPENAI_PARAMS)

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: Mapping[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: callers keep adding to the mapped params
        encoding_format: Final = non_default_params.get("encoding_format")
        if encoding_format is None or encoding_format in SERVED_ENCODING_FORMATS:
            mapped: Final = {k: v for k, v in non_default_params.items() if k in SUPPORTED_OPENAI_PARAMS}
            return {**optional_params, **mapped}
        if drops_unsupported_params(drop_params):
            return dict(optional_params)
        raise UnsupportedParamsError(
            llm_provider="sagemaker",
            model=model,
            message=f"encoding_format={encoding_format!r} is not supported, use one of {SERVED_ENCODING_FORMATS}. "
            "To drop it, set `drop_params=True`.",
        )

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, str] | Headers,  # mutable-ok: SagemakerError takes the same header types
    ) -> BaseLLMException:
        return SagemakerError(message=error_message, status_code=status_code, headers=headers)

    def transform_embedding_request(
        self,
        model: str,
        input: "AllEmbeddingInputValues",
        optional_params: Mapping[str, object],
        headers: Mapping[str, str],
    ) -> dict[str, object]:  # mutable-ok: BaseEmbeddingConfig returns the request body as a dict
        requested_mode: Final = optional_params.get("mode", EMBEDDING_MODE)
        if requested_mode != EMBEDDING_MODE:
            raise SagemakerError(
                status_code=400,
                message=f"The jumpstart/ route only serves mode {EMBEDDING_MODE!r}, not {requested_mode!r}. "
                "Remove `mode` from the request.",
            )
        caller_fields: Final = {k: v for k, v in optional_params.items() if k not in SUPPORTED_OPENAI_PARAMS}
        return {
            **caller_fields,
            "text_inputs": _text_inputs(input),
            "mode": EMBEDDING_MODE,
        }

    def transform_embedding_response(
        self,
        model: str,
        raw_response: Response,
        model_response: "EmbeddingResponse",
        logging_obj: "LiteLLMLoggingObj",
        api_key: str | None = None,
        request_data: Mapping[str, object] | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> "EmbeddingResponse":
        try:
            payload: Final = JumpStartEmbeddingsPayload.model_validate_json(raw_response.content)
        except ValidationError as e:
            raise SagemakerError(
                status_code=422,
                message=f"Unexpected JumpStart response. Expected {{'embedding': [[...]]}}: {e}",
            )

        prompt_tokens: Final = _prompt_tokens(request_data)
        response: Final = model_response.model_copy(
            update={
                "object": "list",
                "data": [
                    Embedding(object="embedding", index=idx, embedding=list(vector))
                    for idx, vector in enumerate(payload.embedding)
                ],
                "model": model,
                "usage": Usage(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens),
            }
        )
        wants_base64: Final = (optional_params or {}).get("encoding_format") == "base64"
        return with_base64_embeddings(response) if wants_base64 else response

    def validate_environment(
        self,
        headers: Mapping[str, str],
        model: str,
        messages: Sequence[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, str]:  # mutable-ok: BaseConfig returns the request headers as a dict
        return {"Content-Type": "application/json"}
