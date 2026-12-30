"""
Transformation logic from OpenAI /v1/embeddings format to Cohere's /v1/embed format.

Why separate file? Make it easy to see how transformation works

Convers
- v3 embedding models
- v2 embedding models

Docs - https://docs.cohere.com/v2/reference/embed
"""

import base64
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence, Sized
from enum import Enum
from itertools import chain, starmap
from typing import Final, Protocol, TypeAlias, cast
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

import litellm
from litellm import COHERE_DEFAULT_EMBEDDING_INPUT_TYPE
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import is_base64_data_uri
from litellm.litellm_core_utils.token_counter import get_image_type
from litellm.llms.base_llm import BaseEmbeddingConfig
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.bedrock import (
    CohereEmbeddingImageContent,
    CohereEmbeddingImageUrl,
    CohereEmbeddingInput,
    CohereEmbeddingRequest,
    CohereEmbeddingRequestWithModel,
    CohereEmbeddingTextContent,
)
from litellm.types.llms.openai import AllEmbeddingInputValues, AllMessageValues
from litellm.types.utils import EmbeddingResponse, PromptTokensDetailsWrapper, Usage
from litellm.utils import is_base64_encoded, is_explicitly_disabled_factory, supports_factory

from ..common_utils import CohereError

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)
COHERE_DEFAULT_EMBED_URL: Final = "https://api.cohere.ai/v2/embed"
_COHERE_ROUTE_SUFFIX: Final = re.compile(r"(?:/v\d+)?(?:/(?:chat|rerank))?/*$", re.IGNORECASE)
_COHERE_V1_EMBED_PATH: Final = re.compile(r"/v1/embed/*$", re.IGNORECASE)
_COHERE_EMBED_MODEL_WITHOUT_MIXED_INPUT: Final = re.compile(
    r"embed-(?:(?:english|multilingual)(?:-light)?-)?v[23]\b", re.IGNORECASE
)
_COHERE_EMBED_MODEL_WITH_MIXED_INPUT: Final = re.compile(r"embed-v(?:[4-9]|[1-9]\d)", re.IGNORECASE)
_MIXED_INPUT_FLAG: Final = "supports_embedding_mixed_input"
_COHERE_IMAGE_TYPES: Final = frozenset(("png", "jpeg", "gif", "webp"))
_CALLER_INPUT_FIELDS: Final = frozenset(("texts", "images", "inputs"))
_IMAGE_SIGNATURE_CHARS: Final = 24


def _embed_url_from_cohere_api_base(cohere_api_base: str) -> str:
    parts: Final = urlsplit(cohere_api_base)
    if parts.path.rstrip("/").lower().endswith("/embed"):
        return cohere_api_base
    prefix: Final = _COHERE_ROUTE_SUFFIX.sub("", parts.path, count=1)
    return urlunsplit(parts._replace(path=f"{prefix}/v2/embed"))


class _SupportsEncode(Protocol):
    """Tokenizer handle: the embedding usage path only encodes text to measure its token length."""

    def encode_ordinary(self, text: str, /) -> Sized: ...


class CohereImageTokenBilling(Enum):
    SEPARATE_FROM_INPUT_TOKENS = "separate_from_input_tokens"
    FOLDED_INTO_INPUT_TOKENS = "folded_into_input_tokens"


class CohereEmbeddingRowShape(Enum):
    OPENAI = "openai"
    TYPED = "typed"


class CohereBilledUnits(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    input_tokens: int | None = None
    image_tokens: int | None = None
    images: int | None = None


class _CohereEmbedMeta(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    billed_units: CohereBilledUnits = Field(default_factory=CohereBilledUnits)


_CohereEmbeddings: TypeAlias = Mapping[str, Sequence[object]] | Sequence[object]


class _CohereEmbedBody(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    embeddings: _CohereEmbeddings
    meta: _CohereEmbedMeta = Field(default_factory=_CohereEmbedMeta)


def _embedding_rows(vectors: Sequence[object]) -> Iterator[Mapping[str, object]]:
    return ({"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(vectors))


def _typed_embedding_rows(embedding_type: str, vectors: Sequence[object]) -> Iterator[Mapping[str, object]]:
    return ({**row, "type": embedding_type} for row in _embedding_rows(vectors))


def _response_rows(embeddings: _CohereEmbeddings, row_shape: CohereEmbeddingRowShape) -> Iterable[Mapping[str, object]]:
    if not isinstance(embeddings, Mapping):
        return _embedding_rows(embeddings)
    match row_shape:
        case CohereEmbeddingRowShape.OPENAI:
            return chain.from_iterable(map(_embedding_rows, embeddings.values()))
        case CohereEmbeddingRowShape.TYPED:
            return chain.from_iterable(starmap(_typed_embedding_rows, embeddings.items()))


def _prompt_usage(prompt_tokens: int, prompt_tokens_details: PromptTokensDetailsWrapper | None) -> Usage:
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        total_tokens=prompt_tokens,
        prompt_tokens_details=prompt_tokens_details,
    )


def _billed_usage(billed_units: CohereBilledUnits, image_billing: CohereImageTokenBilling) -> Usage:
    match image_billing:
        case CohereImageTokenBilling.SEPARATE_FROM_INPUT_TOKENS:
            image_units: Final = (billed_units.image_tokens or 0) + (billed_units.images or 0)
            return _prompt_usage(
                (billed_units.input_tokens or 0) + image_units,
                PromptTokensDetailsWrapper(
                    text_tokens=billed_units.input_tokens,
                    image_tokens=image_units or None,
                    image_count=billed_units.images,
                ),
            )
        case CohereImageTokenBilling.FOLDED_INTO_INPUT_TOKENS:
            return _prompt_usage(billed_units.input_tokens or 0, None)


def _cohere_embed_usage(
    billed_units: CohereBilledUnits,
    input_texts: Iterable[str],
    encoding: _SupportsEncode,
    image_billing: CohereImageTokenBilling,
) -> Usage:
    if billed_units.input_tokens is None and billed_units.image_tokens is None and billed_units.images is None:
        return _prompt_usage(sum(len(encoding.encode_ordinary(text)) for text in input_texts), None)
    return _billed_usage(billed_units, image_billing)


def cohere_embedding_response(
    body: Mapping[str, object],
    model: str | None,
    encoding: _SupportsEncode,
    input_texts: Iterable[str],
    image_billing: CohereImageTokenBilling,
    row_shape: CohereEmbeddingRowShape,
) -> EmbeddingResponse:
    cohere_body: Final = _CohereEmbedBody.model_validate(body)
    return EmbeddingResponse(
        model=model,
        data=list(_response_rows(cohere_body.embeddings, row_shape)),
        usage=_cohere_embed_usage(cohere_body.meta.billed_units, input_texts, encoding, image_billing),
    )


def _cohere_embedding_content(item: str, is_image: bool) -> CohereEmbeddingTextContent | CohereEmbeddingImageContent:
    if is_image:
        return CohereEmbeddingImageContent(type="image_url", image_url=CohereEmbeddingImageUrl(url=item))
    return CohereEmbeddingTextContent(type="text", text=item)


def is_cohere_embedding_image(item: object) -> bool:
    if not isinstance(item, str) or not is_base64_data_uri(item):
        return False
    signature: Final = item[item.index(",") + 1 :][:_IMAGE_SIGNATURE_CHARS]
    return get_image_type(base64.b64decode(signature)) in _COHERE_IMAGE_TYPES


def sets_mixed_input_flag(model: str, custom_llm_provider: str) -> bool:
    return supports_factory(model, custom_llm_provider, _MIXED_INPUT_FLAG) or is_explicitly_disabled_factory(
        model, custom_llm_provider, _MIXED_INPUT_FLAG
    )


def takes_mixed_input(model: str, custom_llm_provider: str) -> bool:
    if supports_factory(model, custom_llm_provider, _MIXED_INPUT_FLAG):
        return True
    if is_explicitly_disabled_factory(model, custom_llm_provider, _MIXED_INPUT_FLAG):
        return False
    if custom_llm_provider == "sagemaker":
        return _COHERE_EMBED_MODEL_WITH_MIXED_INPUT.search(model) is not None
    return _COHERE_EMBED_MODEL_WITHOUT_MIXED_INPUT.search(model) is None


def _is_other_base64_data(item: object, is_image: bool) -> bool:
    return not is_image and isinstance(item, str) and is_base64_encoded(item)


def _mixes_images_and_text(input: Sequence[object], image_flags: Sequence[bool]) -> bool:
    return any(image_flags) and not all(image_flags) and not any(map(_is_other_base64_data, input, image_flags))


def sends_cohere_inputs(
    model: str, input: Sequence[object], custom_llm_provider: str, caller_fields: Iterable[str] = ()
) -> bool:
    return (
        _CALLER_INPUT_FIELDS.isdisjoint(caller_fields)
        and _mixes_images_and_text(input, tuple(map(is_cohere_embedding_image, input)))
        and takes_mixed_input(model, custom_llm_provider)
    )


def cohere_embedding_request(
    model: str, input: Sequence[str], custom_llm_provider: str, caller_fields: Iterable[str] = ()
) -> CohereEmbeddingRequestWithModel:
    if not sends_cohere_inputs(model, input, custom_llm_provider, caller_fields):
        return cohere_request_by_last_item(model, input)
    return CohereEmbeddingRequestWithModel(
        model=model,
        inputs=tuple(
            CohereEmbeddingInput(content=(_cohere_embedding_content(item, is_cohere_embedding_image(item)),))
            for item in input
        ),
        input_type=COHERE_DEFAULT_EMBEDDING_INPUT_TYPE,
    )


def cohere_request_by_last_item(model: str, input: Sequence[str]) -> CohereEmbeddingRequestWithModel:
    if input and is_base64_encoded(input[-1]):
        return CohereEmbeddingRequestWithModel(model=model, images=list(input), input_type="image")
    return CohereEmbeddingRequestWithModel(
        model=model, texts=list(input), input_type=COHERE_DEFAULT_EMBEDDING_INPUT_TYPE
    )


class CohereEmbeddingConfig(BaseEmbeddingConfig):
    """
    Reference: https://docs.cohere.com/v2/reference/embed
    """

    def __init__(self) -> None:
        pass

    def get_supported_openai_params(self, model: str) -> list[str]:
        return ["encoding_format", "dimensions"]

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool = False,
    ) -> dict[str, object]:
        for k, v in non_default_params.items():
            if k == "encoding_format":
                if isinstance(v, list):
                    optional_params["embedding_types"] = v
                else:
                    optional_params["embedding_types"] = [v]
            elif k == "dimensions":
                optional_params["output_dimension"] = v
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
        default_headers: Final = {
            "Content-Type": "application/json",
        }
        if api_key:
            default_headers["Authorization"] = f"Bearer {api_key}"
        headers = {**default_headers, **headers}
        return headers

    def _is_v3_model(self, model: str) -> bool:
        return "3" in model

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        if api_base:
            return api_base
        cohere_api_base: Final = os.getenv("COHERE_API_BASE")
        if not cohere_api_base:
            return COHERE_DEFAULT_EMBED_URL
        return _embed_url_from_cohere_api_base(cohere_api_base)

    def _transform_request(
        self,
        model: str,
        input: Sequence[str],
        inference_params: Mapping[str, object],
        custom_llm_provider: str,
        extra_body_fields: Iterable[str] = (),
        endpoint_takes_inputs: bool = True,
    ) -> CohereEmbeddingRequestWithModel:
        transformed_request: Final = (
            cohere_embedding_request(model, input, custom_llm_provider, (*inference_params, *extra_body_fields))
            if endpoint_takes_inputs
            else cohere_request_by_last_item(model, input)
        )
        for k, v in inference_params.items():
            transformed_request[k] = v

        return transformed_request

    def transform_embedding_request(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: dict[str, object],
        headers: Mapping[str, object],
    ) -> dict[str, object]:
        return self.transform_embedding_request_for_call(model, input, optional_params, headers, None, None)

    def transform_embedding_request_for_call(
        self,
        model: str,
        input: AllEmbeddingInputValues,
        optional_params: Mapping[str, object],
        headers: Mapping[str, object],
        api_base: str | None,
        extra_body: Mapping[str, object] | None,
    ) -> dict[str, object]:  # mutable-ok: the embedding handler merges extra_body into the returned body
        if isinstance(input, list) and (isinstance(input[0], list) or isinstance(input[0], int)):
            raise ValueError("Input must be a list of strings")
        return cast(
            dict,
            self._transform_request(
                model=model,
                input=cast(list[str], input) if isinstance(input, list) else [input],
                inference_params=optional_params,
                custom_llm_provider="cohere",
                extra_body_fields=tuple(extra_body or ()),
                endpoint_takes_inputs=api_base is None or _COHERE_V1_EMBED_PATH.search(urlsplit(api_base).path) is None,
            ),
        )

    def transform_native_embed_response(
        self,
        response: httpx.Response,
        api_key: str | None,
        logging_obj: LiteLLMLoggingObj,
        data: Mapping[str, object] | CohereEmbeddingRequest,
        model: str,
        encoding: _SupportsEncode,
        input: Sequence[str],
        row_shape: CohereEmbeddingRowShape,
    ) -> EmbeddingResponse:
        response_json: Final = _DECODED_JSON.validate_python(response.json())
        ## LOGGING
        logging_obj.post_call(
            input=input,
            api_key=api_key,
            additional_args={"complete_input_dict": data},
            original_response=response_json,
        )
        return cohere_embedding_response(
            _JSON_OBJECT.validate_python(response_json),
            model,
            encoding,
            input,
            CohereImageTokenBilling.SEPARATE_FROM_INPUT_TOKENS,
            row_shape,
        )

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
        return self.transform_native_embed_response(
            response=raw_response,
            api_key=api_key,
            logging_obj=logging_obj,
            data=request_data,
            model=model,
            encoding=litellm.encoding,
            input=logging_obj.model_call_details["input"],
            row_shape=CohereEmbeddingRowShape.OPENAI,
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        return CohereError(
            status_code=status_code,
            message=error_message,
        )
