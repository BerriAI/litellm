"""
Translate between Cohere's `/rerank` format and Deepinfra's `/rerank` format.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isnan
from operator import index
from typing import Final, Protocol, SupportsIndex

import httpx
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict, assert_never

from litellm._uuid import uuid
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.rerank.transformation import (
    BaseLLMException,
    BaseRerankConfig,
)
from litellm.secret_managers.main import get_secret_str
from litellm.types.rerank import (
    OptionalRerankParams,
    RerankBilledUnits,
    RerankResponse,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)
from litellm.types.utils import ModelInfo

_DECODED_JSON: Final = TypeAdapter(object)


class _DeepinfraInferenceStatus(TypedDict, total=False):
    """The ``inference_status`` block of a DeepInfra rerank response."""

    status: ReadOnly[str]
    runtime_ms: ReadOnly[float]
    cost: ReadOnly[float]
    tokens_generated: ReadOnly[int]
    tokens_input: ReadOnly[int]


class _DeepinfraRerankResponse(TypedDict, total=False):
    """Body of a DeepInfra ``/rerank`` response."""

    scores: ReadOnly[Sequence[float]]
    input_tokens: ReadOnly[int]
    request_id: ReadOnly[str | None]
    inference_status: ReadOnly[_DeepinfraInferenceStatus]


class _DeepinfraRerankResponseSource(Protocol):
    """The DeepInfra ``/rerank`` HTTP response, read for the body it decodes to."""

    def json(self) -> _DeepinfraRerankResponse: ...


def _deepinfra_rerank_body(response: _DeepinfraRerankResponseSource) -> _DeepinfraRerankResponse:
    """Decode the body of a DeepInfra ``/rerank`` response."""
    return response.json()


@dataclass(frozen=True, slots=True)
class _InvalidTopN:
    pass


def _whole_number(value: object) -> int | None:
    match value:
        case bool():
            return None
        case str() if value.isascii() and value.isdigit():
            return int(value)
        case float() if value.is_integer():
            return int(value)
        case SupportsIndex():
            return index(value)
        case _:
            return None


def _parse_top_n(top_n: object) -> int | None | _InvalidTopN:
    if top_n is None:
        return None
    count: Final = _whole_number(top_n)
    return _InvalidTopN() if count is None or count < 1 else count


class DeepinfraRerankConfig(BaseRerankConfig):
    """
    Deepinfra Rerank - Follows the same Spec as Cohere Rerank
    """

    def __init__(self) -> None:
        super().__init__()
        self._client_side_top_n: int | None = None

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        """
        Constructs the complete DeepInfra inference endpoint URL for rerank.

        Args:
            api_base (Optional[str]): The base URL for the DeepInfra API.
            model (str): The model identifier.

        Returns:
            str: The complete URL for the DeepInfra rerank inference endpoint.

        Raises:
            ValueError: If api_base is None.
        """
        if not api_base:
            raise ValueError(
                "Deepinfra API Base is required. api_base=None. Set in call or via `DEEPINFRA_API_BASE` env var."
            )

        # Remove 'openai' from the base if present
        api_base_clean = api_base.replace("openai", "") if "openai" in api_base else api_base

        # Remove any trailing slashes for consistency, then add one
        api_base_clean = api_base_clean.rstrip("/") + "/"

        # Compose the full endpoint
        return f"{api_base_clean}inference/{model}"

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if api_key is None:
            api_key = get_secret_str("DEEPINFRA_API_KEY")

        if api_key is None:
            raise ValueError("Deepinfra API key is required. Please set 'DEEPINFRA_API_KEY' environment variable")

        return {
            "Authorization": f"Bearer {api_key}",
            "accept": "application/json",
            "content-type": "application/json",
            **headers,
        }

    def map_cohere_rerank_params(
        self,
        non_default_params: Mapping[str, object],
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
    ) -> dict[str, object]:
        # Start with the basic parameters
        optional_rerank_params: Final = {}
        if query:
            optional_rerank_params["queries"] = [query] * len(
                documents
            )  # Deepinfra rerank requires queries to be of same length as documents

        if non_default_params is not None:
            for k, v in non_default_params.items():
                if k == "queries" and v is not None:
                    # This should override the query parameter if it is provided
                    optional_rerank_params["queries"] = v
                elif k == "documents" and v is not None:
                    optional_rerank_params["documents"] = v
                elif k == "service_tier" and v is not None:
                    optional_rerank_params["service_tier"] = v
                elif k == "instruction" and v is not None:
                    optional_rerank_params["instruction"] = v
                elif k == "webhook" and v is not None:
                    optional_rerank_params["webhook"] = v
        if top_n is not None and not (drop_params and isinstance(_parse_top_n(top_n), _InvalidTopN)):
            optional_rerank_params["top_n"] = top_n
        return OptionalRerankParams(**optional_rerank_params)

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: Mapping[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if optional_rerank_params is None:
            return {}
        top_n: Final = _parse_top_n(optional_rerank_params.get("top_n"))
        match top_n:
            case _InvalidTopN():
                raise BaseLLMException(status_code=400, message="top_n must be a positive integer")
            case int() | None:
                self._client_side_top_n = top_n
            case _:
                assert_never(top_n)
        return {k: v for k, v in optional_rerank_params.items() if k != "top_n"}

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: dict[str, object] = {},
        optional_params: dict[str, object] = {},
        litellm_params: dict[str, object] = {},
    ) -> RerankResponse:
        try:
            response_json: Final = _deepinfra_rerank_body(raw_response)
            logging_obj.post_call(original_response=raw_response.text)

            # Extract the scores from the response
            scores: Final = response_json.get("scores", [])
            input_tokens: Final = response_json.get("input_tokens", 0)
            request_id: Final = response_json.get("request_id")

            # Create inference status information
            inference_status: Final = response_json.get("inference_status", {})
            status: Final = inference_status.get("status", "unknown")
            runtime_ms: Final = inference_status.get("runtime_ms", 0)
            cost: Final = inference_status.get("cost", 0.0)
            tokens_generated: Final = inference_status.get("tokens_generated", 0)
            tokens_input: Final = inference_status.get("tokens_input", 0)

            results: Final[list[RerankResponseResult]] = sorted(
                (RerankResponseResult(index=i, relevance_score=float(score)) for i, score in enumerate(scores)),
                key=lambda result: float("-inf") if isnan(result["relevance_score"]) else result["relevance_score"],
                reverse=True,
            )[: self._client_side_top_n]

            # Create metadata for the response
            tokens: Final = RerankTokens(
                input_tokens=input_tokens,
                output_tokens=0,  # DeepInfra doesn't provide output tokens for rerank
            )
            billed_units: Final = RerankBilledUnits(total_tokens=input_tokens)
            meta: Final = RerankResponseMeta(tokens=tokens, billed_units=billed_units)

            rerank_response = RerankResponse(id=request_id or str(uuid.uuid4()), results=results, meta=meta)

            # Store additional information in hidden params
            rerank_response.hidden_params = {
                "status": status,
                "runtime_ms": runtime_ms,
                "cost": cost,
                "tokens_generated": tokens_generated,
                "tokens_input": tokens_input,
                "model": model,
            }

            return rerank_response

        except Exception:
            # If there's an error parsing the response, fall back to the parent implementation
            rerank_response = super().transform_rerank_response(
                model=model,
                raw_response=raw_response,
                model_response=model_response,
                logging_obj=logging_obj,
                api_key=api_key,
                request_data=request_data,
                optional_params=optional_params,
                litellm_params=litellm_params,
            )

            rerank_response.hidden_params["model"] = model
            return rerank_response

    def calculate_rerank_cost(
        self,
        model: str,
        custom_llm_provider: str | None = None,
        billed_units: RerankBilledUnits | None = None,
        model_info: ModelInfo | None = None,
    ) -> tuple[float, float]:
        if model_info is None or billed_units is None:
            return 0.0, 0.0
        if model_info.get("input_cost_per_query") is not None and billed_units.get("search_units") is not None:
            return super().calculate_rerank_cost(
                model=model,
                custom_llm_provider=custom_llm_provider,
                billed_units=billed_units,
                model_info=model_info,
            )
        input_cost_per_token: Final = model_info.get("input_cost_per_token")
        total_tokens: Final = billed_units.get("total_tokens")
        if input_cost_per_token is None or total_tokens is None:
            return 0.0, 0.0
        return input_cost_per_token * total_tokens, 0.0

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:
        return ["query", "documents", "top_n"]

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        # Deepinfra errors may come as JSON: {"detail": {"error": "..."}}
        import json

        # Try to extract a more specific error message if possible
        try:
            error_data = error_message
            if isinstance(error_message, str):
                error_data = _DECODED_JSON.validate_python(json.loads(error_message))
            if isinstance(error_data, dict):
                # Check for {"detail": {"error": "..."}}
                detail: Final = error_data.get("detail")
                if isinstance(detail, dict) and "error" in detail:
                    error_message = detail["error"]
                elif isinstance(detail, str):
                    error_message = detail
        except Exception:
            # If parsing fails, just use the original error_message
            pass

        raise BaseLLMException(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
