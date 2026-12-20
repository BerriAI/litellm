"""Support for SafeSlice's `/v1/rerank` endpoint (https://api.vitalfew.dev/v1/rerank)."""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from httpx import Response
from pydantic import ConfigDict, TypeAdapter

from litellm._uuid import uuid
from litellm.llms.base_llm.chat.transformation import BaseLLMException, LiteLLMLoggingObj
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.rerank import (
    RerankBilledUnits,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)

SAFESLICE_API_BASE: Final = "https://api.vitalfew.dev/v1"
SAFESLICE_CANONICAL_MODEL: Final = "safeslice/safeslice-v2"

_COHERE_SUPPORTED_PARAMS: Final[tuple[str, ...]] = (
    "query",
    "documents",
    "top_n",
    "rank_fields",
    "return_documents",
    "max_chunks_per_doc",
)

_SAFESLICE_EXTRA_PARAMS: Final[tuple[str, ...]] = (
    "firewall_profile",
    "hybrid_bm25",
    "comment_prefix",
    "provider",
    "user",
    "session_id",
    "trace",
)

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_INT: Final = TypeAdapter(int)
_FLOAT: Final = TypeAdapter(float)
_STR: Final = TypeAdapter(str)


def _normalize_model(model: str) -> str:
    stripped: Final = model.strip()
    if not stripped:
        return SAFESLICE_CANONICAL_MODEL
    if stripped.startswith("safeslice/safeslice/"):
        return stripped.removeprefix("safeslice/")
    if "/" not in stripped:
        return f"safeslice/{stripped}"
    return stripped


def _as_mapping(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return _JSON_OBJECT.validate_python(value)
    return {}


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _first_int(*values: object) -> int | None:
    for value in values:
        parsed: Final = _optional_int(value)
        if parsed is not None:
            return parsed
    return None


def _transform_document(raw_doc: object) -> RerankResponseDocument | None:
    if isinstance(raw_doc, str):
        return RerankResponseDocument(text=raw_doc)
    if isinstance(raw_doc, Mapping):
        text: Final = raw_doc.get("text")
        if isinstance(text, str):
            return RerankResponseDocument(text=text)
    return None


def _transform_result(item: Mapping[str, object]) -> RerankResponseResult:
    index: Final = _INT.validate_python(item["index"])
    relevance_score: Final = _FLOAT.validate_python(item["relevance_score"])
    doc: Final = _transform_document(item.get("document"))
    if doc is not None:
        return RerankResponseResult(index=index, relevance_score=relevance_score, document=doc)
    return RerankResponseResult(index=index, relevance_score=relevance_score)


class SafeSliceRerankConfig(BaseRerankConfig):
    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:  # mutable-ok: BaseRerankConfig contract
        return [*_COHERE_SUPPORTED_PARAMS, *_SAFESLICE_EXTRA_PARAMS]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object],
        model: str,
        drop_params: bool,
        query: str,
        documents: Sequence[str | Mapping[str, object]],
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: Sequence[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        explicit_fields: Final[Mapping[str, object]] = {
            "query": query,
            "documents": list(documents),
            **({"top_n": top_n} if top_n is not None else {}),
            **({"rank_fields": list(rank_fields)} if rank_fields is not None else {}),
            **({"return_documents": return_documents} if return_documents is not None else {}),
            **({"max_chunks_per_doc": max_chunks_per_doc} if max_chunks_per_doc is not None else {}),
        }
        # SafeSlice enforces extra="forbid"; forward only explicitly supported fields.
        extra_fields: Final = {
            key: non_default_params[key]
            for key in _SAFESLICE_EXTRA_PARAMS
            if key in non_default_params and non_default_params[key] is not None
        }
        return {**explicit_fields, **extra_fields}

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        raw_base: Final = (api_base or get_secret_str("SAFESLICE_API_BASE") or SAFESLICE_API_BASE).rstrip("/")
        if raw_base.endswith(("/v1/rerank", "/v2/rerank")):
            return raw_base
        if raw_base.endswith(("/v1", "/v2")):
            return f"{raw_base}/rerank"
        return f"{raw_base}/v1/rerank"

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        key: Final = (api_key or get_secret_str("SAFESLICE_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "SafeSlice API key not found. Pass `api_key=...` or set the SAFESLICE_API_KEY environment variable."
            )
        provider_headers: Final[Mapping[str, object]] = {
            "accept": "application/json",
            "content-type": "application/json",
            "authorization": f"Bearer {key}",
        }
        caller_headers: Final = {name: value for name, value in headers.items() if name.lower() not in provider_headers}
        return {**caller_headers, **provider_headers}

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:  # mutable-ok: BaseRerankConfig contract
        allowed_keys: Final = frozenset((*_COHERE_SUPPORTED_PARAMS, *_SAFESLICE_EXTRA_PARAMS))
        filtered_params: Final = {
            key: value for key, value in optional_rerank_params.items() if key in allowed_keys and value is not None
        }
        return {"model": _normalize_model(model), **filtered_params}

    def transform_rerank_response(
        self,
        model: str,
        raw_response: Response,
        model_response: RerankResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: Mapping[str, object] = {},
        optional_params: Mapping[str, object] = {},
        litellm_params: Mapping[str, object] = {},
    ) -> RerankResponse:
        if raw_response.status_code != 200:
            raise BaseLLMException(
                status_code=raw_response.status_code,
                message=raw_response.text,
                headers=raw_response.headers,
            )

        logging_obj.post_call(original_response=raw_response.text)

        json_response: Final = _JSON_OBJECT.validate_python(raw_response.json())
        raw_results: Final = json_response.get("results")
        if raw_results is None:
            raise ValueError(f"No results found in SafeSlice rerank response={json_response}")

        transformed_results: Final = [_transform_result(item) for item in _JSON_OBJECTS.validate_python(raw_results)]

        raw_meta: Final = _as_mapping(json_response.get("meta"))
        raw_usage: Final = _as_mapping(json_response.get("usage"))
        raw_billed: Final = _as_mapping(raw_meta.get("billed_units"))
        raw_tokens: Final = _as_mapping(raw_meta.get("tokens"))

        search_units: Final = _first_int(raw_billed.get("search_units"), raw_usage.get("search_units"))
        input_tokens: Final = _first_int(
            raw_tokens.get("input_tokens"),
            raw_billed.get("input_tokens"),
            raw_usage.get("prompt_tokens"),
            raw_usage.get("input_tokens"),
        )
        output_tokens: Final = _first_int(
            raw_tokens.get("output_tokens"),
            raw_billed.get("output_tokens"),
            raw_usage.get("completion_tokens"),
            raw_usage.get("output_tokens"),
        )
        total_tokens: Final = _first_int(
            raw_billed.get("total_tokens"),
            raw_usage.get("total_tokens"),
            input_tokens + (output_tokens or 0) if input_tokens is not None else None,
        )

        billed_units: Final = RerankBilledUnits(
            **({"search_units": search_units} if search_units is not None else {}),
            **({"input_tokens": input_tokens} if input_tokens is not None else {}),
            **({"total_tokens": total_tokens} if total_tokens is not None else {}),
        )
        tokens: Final = RerankTokens(
            **({"input_tokens": input_tokens} if input_tokens is not None else {}),
            **({"output_tokens": output_tokens} if output_tokens is not None else {}),
        )
        rerank_meta: Final = RerankResponseMeta(billed_units=billed_units, tokens=tokens)

        return RerankResponse(
            id=_STR.validate_python(json_response.get("id") or str(uuid.uuid4())),
            results=transformed_results,
            meta=rerank_meta,
            usage=raw_usage if "usage" in json_response else None,
        )
