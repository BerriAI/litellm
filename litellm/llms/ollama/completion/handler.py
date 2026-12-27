"""
Ollama /chat/completion calls handled in llm_http_handler.py

[TODO]: migrate embeddings to a base handler as well.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Protocol

import httpx2 as httpx
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import LITELLM_MODEL_PREFIX_HIDDEN_PARAM
from litellm.litellm_core_utils.core_helpers import iter_items, require_get, subscript
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.embedding.transformation import split_extra_body
from litellm.llms.ollama.common_utils import OllamaError
from litellm.types.mcp import has_header
from litellm.types.utils import EmbeddingResponse


class TokenEncoder(Protocol):
    """The tokenizer surface used to estimate prompt tokens."""

    def encode(self, text: str, /) -> Sequence[int]: ...


_DECODED_JSON: Final = TypeAdapter(object)
_TOKEN_COUNT: Final = TypeAdapter(int)
_NON_JSON_BODY_PREVIEW_CHARS: Final = 200


def _decode_ollama_embedding_response(response: httpx.Response) -> object | OllamaError:
    try:
        return _DECODED_JSON.validate_python(response.json())
    except ValueError:
        verbose_logger.debug(
            "Ollama embedding endpoint returned a non-JSON body starting with %r",
            response.text[:_NON_JSON_BODY_PREVIEW_CHARS],
        )
        return OllamaError(
            status_code=httpx.codes.BAD_GATEWAY,
            message=(
                f"Ollama embedding endpoint answered HTTP {response.status_code} with a body that is not JSON, "
                "so api_base is probably a proxy or sign-in page and not Ollama's /api/embed"
            ),
            headers={},
        )


def _prepare_ollama_embedding_payload(
    model: str, prompts: list[str], optional_params: Mapping[str, object]
) -> dict[str, object]:
    data: Final[dict[str, object]] = {"model": model, "input": prompts}
    special_optional_params: Final = ["truncate", "options", "keep_alive", "dimensions"]

    body_params, extra_body = split_extra_body(optional_params)
    for k, v in body_params.items():
        if k in special_optional_params:
            data[k] = v
        else:
            data.setdefault("options", {})
            if isinstance(data["options"], dict):
                data["options"].update({k: v})
    return {**extra_body, **data}


def _process_ollama_embedding_response(
    response_json: object,
    prompts: list[str],
    model: str,
    model_response: EmbeddingResponse,
    encoding: TokenEncoder | None,
) -> EmbeddingResponse:
    output_data: Final[list[Mapping[str, object]]] = []
    embeddings: Final = subscript(response_json, "embeddings")

    for idx, emb in enumerate(iter_items(embeddings)):
        output_data.append({"object": "embedding", "index": idx, "embedding": emb})

    reported_tokens: Final = require_get(response_json).get("prompt_eval_count", None)
    input_tokens = None if reported_tokens is None else _TOKEN_COUNT.validate_python(reported_tokens or 0)

    if input_tokens is None:
        if encoding is not None:
            input_tokens = len(encoding.encode("".join(prompts)))
            verbose_logger.debug("Ollama response missing prompt_eval_count; estimated with encoding.")
        else:
            input_tokens = 0
            verbose_logger.warning("Missing prompt_eval_count and no encoding provided; defaulted to 0.")

    model_response.object = "list"
    model_response.data = output_data
    model_response.model = "ollama/" + model
    set_hidden_param(model_response, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, "ollama/")
    model_response.usage = litellm.Usage(
        prompt_tokens=input_tokens,
        completion_tokens=0,
        total_tokens=input_tokens,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    return model_response


def _ollama_embedding_headers(api_key: str | None, headers: Mapping[str, str] | None) -> Mapping[str, str]:
    return MappingProxyType(
        {
            **({"Authorization": f"Bearer {api_key}"} if api_key and not has_header(headers, "Authorization") else {}),
            **(headers or {}),
        }
    )


async def ollama_aembeddings(
    api_base: str,
    model: str,
    prompts: list[str],
    model_response: EmbeddingResponse,
    optional_params: Mapping[str, object],
    logging_obj: object,
    encoding: TokenEncoder | None,
    *,
    api_key: str | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> EmbeddingResponse:
    data: Final = _prepare_ollama_embedding_payload(model, prompts, optional_params)

    response: Final = await litellm.module_level_aclient.post(
        url=ensure_api_route(api_base, "api/embed"),
        json=data,
        headers=dict(_ollama_embedding_headers(api_key, headers)),
        timeout=timeout,
    )
    response_json: Final = _decode_ollama_embedding_response(response)
    if isinstance(response_json, OllamaError):
        raise response_json

    return _process_ollama_embedding_response(
        response_json=response_json,
        prompts=prompts,
        model=model,
        model_response=model_response,
        encoding=encoding,
    )


def ollama_embeddings(
    api_base: str,
    model: str,
    prompts: list[str],
    optional_params: Mapping[str, object],
    model_response: EmbeddingResponse,
    logging_obj: object,
    encoding: TokenEncoder | None = None,
    *,
    api_key: str | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float | httpx.Timeout | None = None,
) -> EmbeddingResponse:
    data: Final = _prepare_ollama_embedding_payload(model, prompts, optional_params)

    response: Final = litellm.module_level_client.post(
        url=ensure_api_route(api_base, "api/embed"),
        json=data,
        headers=dict(_ollama_embedding_headers(api_key, headers)),
        timeout=timeout,
    )
    response_json: Final = _decode_ollama_embedding_response(response)
    if isinstance(response_json, OllamaError):
        raise response_json

    return _process_ollama_embedding_response(
        response_json=response_json,
        prompts=prompts,
        model=model,
        model_response=model_response,
        encoding=encoding,
    )
