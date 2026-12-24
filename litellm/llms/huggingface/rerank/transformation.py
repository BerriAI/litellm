import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

import httpx
from pydantic import BaseModel
from typing_extensions import TypedDict

import litellm
from litellm._uuid import uuid
from litellm.litellm_core_utils.url_utils import encode_url_path_segments, ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.rerank import (
    OptionalRerankParams,
    RerankBilledUnits,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)
from litellm.utils import token_counter

from ..common_utils import HuggingFaceError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    LoggingClass = LiteLLMLoggingObj
else:
    LoggingClass = Any


HF_INFERENCE_MODELS_URL: Final = "https://router.huggingface.co/hf-inference/models"
_HF_INFERENCE_WRONG_TASK_MARKER: Final = "not supported for task"


def _configured_api_base(api_base: object) -> str | None:
    for candidate in (api_base, os.getenv("HF_API_BASE"), os.getenv("HUGGINGFACE_API_BASE")):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


class _HFInferenceRerankBody(BaseModel, frozen=True):
    inputs: Mapping[str, object]
    parameters: Mapping[str, object]


class _SentRerankRequest(BaseModel, frozen=True):
    query: object = ""
    texts: object = ()
    return_text: object = None
    return_documents: object = None
    top_n: object = None


def _sent_rerank_request(request_data: Mapping[str, object]) -> _SentRerankRequest:
    if "inputs" not in request_data:
        return _SentRerankRequest.model_validate(request_data)
    body: Final = _HFInferenceRerankBody.model_validate(request_data)
    return _SentRerankRequest.model_validate({**body.inputs, **body.parameters})


def _document_text(document: object) -> str | None:
    if isinstance(document, str):
        return document
    text: Final = document.get("text") if isinstance(document, Mapping) else None
    return text if isinstance(text, str) else None


def _hf_inference_texts(documents: object) -> tuple[str, ...]:
    texts: Final = tuple(_document_text(document) for document in documents) if isinstance(documents, list) else ()
    sendable_texts: Final = tuple(text for text in texts if text)
    if not texts or len(sendable_texts) != len(texts):
        raise HuggingFaceError(
            status_code=400,
            message="HuggingFace rerank without an api_base needs every document to be a non-empty string"
            ' or a {"text": ...} object',
        )
    return sendable_texts


def _require_positive_top_n(top_n: object) -> None:
    if top_n is None:
        return
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise HuggingFaceError(status_code=400, message=f"top_n must be a positive integer, got {top_n!r}")


class HuggingFaceRerankResponseItem(TypedDict):
    """Type definition for HuggingFace rerank API response items."""

    index: int
    score: float
    text: str | None  # Optional, included when return_text=True


class HuggingFaceRerankResponse(TypedDict):
    """Type definition for HuggingFace rerank API complete response."""

    # The response is a list of HuggingFaceRerankResponseItem


# Type alias for the actual response structure
HuggingFaceRerankResponseList = list[HuggingFaceRerankResponseItem]


class HuggingFaceRerankConfig(BaseRerankConfig):
    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        """
        A configured api_base is a TEI server or Inference Endpoint, which serves `/rerank`.
        Without one the call goes to Hugging Face's hf-inference text-ranking route for the model.
        """
        configured_api_base: Final = _configured_api_base(api_base)
        if configured_api_base is None:
            try:
                return f"{HF_INFERENCE_MODELS_URL}/{encode_url_path_segments(model, field_name='model')}"
            except ValueError as error:
                raise HuggingFaceError(status_code=400, message=str(error)) from error
        return ensure_api_route(configured_api_base, "rerank")

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:
        return [
            "query",
            "documents",
            "top_n",
            "return_documents",
            "truncate",
            "truncation_direction",
        ]

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object] | None,
        model: str,
        drop_params: bool,
        query: str,
        documents: list[str | dict[str, object]],
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: list[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict:
        optional_rerank_params: Final = {}
        if non_default_params is not None:
            for k, v in non_default_params.items():
                if k == "documents" and v is not None:
                    optional_rerank_params["texts"] = v
                elif k == "return_documents" and v is not None and isinstance(v, bool):
                    optional_rerank_params["return_text"] = v
                elif k == "top_n" and v is not None:
                    optional_rerank_params["top_n"] = v
                elif k == "truncate" and isinstance(v, bool):
                    optional_rerank_params["truncate"] = v
                elif k == "truncation_direction" and v is not None:
                    optional_rerank_params["truncation_direction"] = v
                elif k == "query" and v is not None:
                    optional_rerank_params["query"] = v

        return OptionalRerankParams(**optional_rerank_params)

    def validate_environment(
        self,
        headers: dict,
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
        api_base: str | None = None,
    ) -> dict:
        # Get API credentials
        configured_api_key, _ = self.get_api_credentials(api_key=api_key, api_base=api_base)
        sends_to_hf_inference: Final = _configured_api_base(api_base or (litellm_params or {}).get("api_base")) is None
        api_key = configured_api_key or (get_secret_str("HF_TOKEN") if sends_to_hf_inference else None)

        default_headers: Final = {
            "accept": "application/json",
            "content-type": "application/json",
        }

        if api_key:
            default_headers["Authorization"] = f"Bearer {api_key}"

        if "Authorization" in headers:
            default_headers["Authorization"] = headers["Authorization"]

        return {**default_headers, **headers}

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: OptionalRerankParams | Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if "query" not in optional_rerank_params:
            raise ValueError("query is required for HuggingFace rerank")
        if "texts" not in optional_rerank_params:
            raise ValueError("Cohere 'documents' param is required for HuggingFace rerank")
        if _configured_api_base((litellm_params or {}).get("api_base")) is None:
            _require_positive_top_n(optional_rerank_params.get("top_n"))
            return {
                "inputs": {
                    "query": optional_rerank_params["query"],
                    "texts": _hf_inference_texts(optional_rerank_params["texts"]),
                },
                "parameters": {k: v for k, v in optional_rerank_params.items() if k not in ("query", "texts")},
            }

        request_body: Final[dict[str, object]] = {
            "raw_scores": False,
            "truncation_direction": "Right",
        }

        request_body.update(optional_rerank_params)

        return request_body

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: LoggingClass,
        api_key: str | None = None,
        request_data: dict = {},
        optional_params: Mapping[str, object] = {},
        litellm_params: Mapping[str, object] = {},
    ) -> RerankResponse:
        try:
            raw_response_json: Final[HuggingFaceRerankResponseList] = raw_response.json()
        except Exception:
            raise HuggingFaceError(
                message=getattr(raw_response, "text", str(raw_response)),
                status_code=getattr(raw_response, "status_code", 500),
            )

        sent: Final = _sent_rerank_request(request_data)
        is_hf_inference_request: Final = "inputs" in request_data
        sent_texts: Final = sent.texts if isinstance(sent.texts, (list, tuple)) else ()
        document_texts: Final = tuple(_document_text(document) for document in sent_texts)

        query: Final = sent.query if isinstance(sent.query, str) else ""
        input_text: Final = query + " " + "".join(f"{text} " for text in document_texts if text is not None)
        try:
            estimated_output_tokens = token_counter(model=model, text=str(raw_response_json))
            estimated_input_tokens = token_counter(model=model, text=input_text)
        except Exception:
            # Fallback to reasonable estimates if token counting fails
            estimated_output_tokens = len(raw_response_json) * 10 if raw_response_json else 10
            estimated_input_tokens = len(input_text) * 4

        _billed_units: Final = RerankBilledUnits(search_units=1)
        _tokens: Final = RerankTokens(input_tokens=estimated_input_tokens, output_tokens=estimated_output_tokens)
        rerank_meta = RerankResponseMeta(api_version={"version": "1.0"}, billed_units=_billed_units, tokens=_tokens)

        should_return_documents: Final = bool(sent.return_text or sent.return_documents)

        results: Final[list[RerankResponseResult]] = []
        for item in raw_response_json:
            # Extract required fields with defaults to handle None values
            index = item.get("index")
            score = item.get("score")

            # Skip items that don't have required fields
            if index is None or score is None:
                continue

            # Create RerankResponseResult with required fields
            result = RerankResponseResult(index=index, relevance_score=score)

            # Add optional document field if needed
            if should_return_documents:
                text_content = item.get("text", "")

                # 1. First try to use text returned directly from API if available
                if text_content:
                    result["document"] = RerankResponseDocument(text=text_content)
                # 2. If no text in API response but original documents are available, use those
                elif 0 <= index < len(document_texts):
                    original_text = document_texts[index]
                    if original_text is not None:
                        result["document"] = RerankResponseDocument(text=original_text)

            results.append(result)

        top_n: Final = sent.top_n if is_hf_inference_request and isinstance(sent.top_n, int) else None
        return RerankResponse(
            id=str(uuid.uuid4()),
            results=results if top_n is None else results[:top_n],
            meta=rerank_meta,
        )

    def get_error_class(
        self, error_message: str, status_code: int, headers: Mapping[str, object] | httpx.Headers
    ) -> BaseLLMException:
        if status_code == 400 and _HF_INFERENCE_WRONG_TASK_MARKER in error_message:
            return HuggingFaceError(
                message=f"{error_message} Hugging Face does not serve this model for text ranking on its hf-inference"
                " route. Pass an api_base for a TEI server or Inference Endpoint that serves it for rerank.",
                status_code=status_code,
            )
        return HuggingFaceError(message=error_message, status_code=status_code)

    def get_api_credentials(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[str | None, str | None]:
        """
        Get API key and base URL from multiple sources.
        Returns tuple of (api_key, api_base).

        Parameters:
            api_key: API key provided directly to this function, takes precedence over all other sources
            api_base: API base provided directly to this function, takes precedence over all other sources
        """
        # Get API key from multiple sources
        final_api_key: Final = api_key or litellm.huggingface_key or get_secret_str("HUGGINGFACE_API_KEY")

        # Get API base from multiple sources
        final_api_base: Final = (
            api_base or litellm.api_base or get_secret_str("HF_API_BASE") or get_secret_str("HUGGINGFACE_API_BASE")
        )

        return final_api_key, final_api_base
