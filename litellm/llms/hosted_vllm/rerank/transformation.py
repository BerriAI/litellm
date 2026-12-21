"""
Transformation logic for Hosted VLLM rerank
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm._uuid import uuid
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.llms.base_llm.unparseable_response import (
    UnparseableReplyError,
    reply_wording_note,
    unparseable_response_message,
)
from litellm.llms.openai.common_utils import decoded_json_object
from litellm.secret_managers.main import get_secret_str
from litellm.types.rerank import (
    HostedVLLMRerankTruncationParams,
    OptionalRerankParams,
    RerankBilledUnits,
    RerankRequest,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)
from litellm.types.utils import ModelInfo

_DECODED_JSON: Final = TypeAdapter(object)


class HostedVLLMRerankError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict | httpx.Headers | None = None,
    ):
        super().__init__(status_code=status_code, message=message, headers=headers)


def validated_truncation_params(non_default_params: Mapping[str, object] | None) -> HostedVLLMRerankTruncationParams:
    try:
        return HostedVLLMRerankTruncationParams.model_validate(non_default_params or MappingProxyType({}))
    except ValidationError as error:
        raise UnsupportedParamsError(status_code=400, message=f"hosted_vllm rerank: {error}") from error


class HostedVLLMRerankConfig(BaseRerankConfig):
    def __init__(self) -> None:
        pass

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: Mapping[str, object] | None = None,
    ) -> str:
        if api_base:
            # Remove trailing slashes and ensure clean base URL
            api_base = api_base.rstrip("/")
            # Preserve backward compatibility
            if api_base.endswith("/v1/rerank"):
                api_base = api_base.replace("/v1/rerank", "/rerank")
            elif not api_base.endswith("/rerank"):
                api_base = join_api_base(api_base, "rerank")
            return api_base
        raise ValueError("api_base must be provided for Hosted VLLM rerank")

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:
        return [
            "query",
            "documents",
            "top_n",
            "rank_fields",
            "return_documents",
            "max_tokens_per_doc",
            "instruction",
            "truncate_prompt_tokens",
            "truncation_side",
            "max_tokens_per_query",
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
    ) -> dict[str, object]:
        """
        Map parameters for Hosted VLLM rerank
        """
        if max_chunks_per_doc is not None:
            raise ValueError("Hosted VLLM does not support max_chunks_per_doc")

        mapped_params: Final = OptionalRerankParams(
            query=query,
            documents=documents,
            top_n=top_n,
            rank_fields=rank_fields,
            return_documents=return_documents,
        )

        # `instruction` is a vLLM-supported passthrough (folded into the model's
        # chat_template_kwargs). Only forward it when explicitly set so omitting
        # it leaves the request unchanged.
        if instruction is not None:
            mapped_params["instruction"] = instruction

        truncation: Final = validated_truncation_params(non_default_params)
        forwarded: Final[OptionalRerankParams] = {
            **mapped_params,
            "max_tokens_per_doc": max_tokens_per_doc,
            "truncate_prompt_tokens": truncation.truncate_prompt_tokens,
            "truncation_side": truncation.truncation_side,
            "max_tokens_per_query": truncation.max_tokens_per_query,
        }
        return dict(forwarded)

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: Mapping[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if api_key is None:
            api_key = get_secret_str("HOSTED_VLLM_API_KEY") or "fake-api-key"

        default_headers: Final[dict[str, object]] = {
            "Authorization": f"Bearer {api_key}",
            "accept": "application/json",
            "content-type": "application/json",
        }

        # If 'Authorization' is provided in headers, it overrides the default.
        if "Authorization" in headers:
            default_headers["Authorization"] = headers["Authorization"]

        # Merge other headers, overriding any default ones except Authorization
        return {**default_headers, **headers}

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: dict,
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if "query" not in optional_rerank_params:
            raise ValueError("query is required for Hosted VLLM rerank")
        if "documents" not in optional_rerank_params:
            raise ValueError("documents is required for Hosted VLLM rerank")

        truncation: Final = HostedVLLMRerankTruncationParams.model_validate(optional_rerank_params)
        rerank_request: Final = RerankRequest(
            model=model,
            query=optional_rerank_params["query"],
            documents=optional_rerank_params["documents"],
            top_n=optional_rerank_params.get("top_n", None),
            rank_fields=optional_rerank_params.get("rank_fields", None),
            return_documents=optional_rerank_params.get("return_documents", None),
            instruction=optional_rerank_params.get("instruction", None),
            max_tokens_per_doc=truncation.max_tokens_per_doc,
            truncate_prompt_tokens=truncation.truncate_prompt_tokens,
            truncation_side=truncation.truncation_side,
            max_tokens_per_query=truncation.max_tokens_per_query,
        )
        return rerank_request.model_dump(exclude_none=True)

    def transform_rerank_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: RerankResponse,
        logging_obj: LiteLLMLoggingObj,
        api_key: str | None = None,
        request_data: Mapping[str, object] = {},
        optional_params: Mapping[str, object] = {},
        litellm_params: Mapping[str, object] = {},
    ) -> RerankResponse:
        """
        Process response from Hosted VLLM rerank API
        """
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise UnparseableReplyError(
                unparseable_response_message(raw_response, e), provider_status_code=raw_response.status_code
            ) from None

        reply: Final = dict(decoded_json_object(raw_response_json))
        if reply.get("results") is None:
            raise ValueError(f"No results found in the response{reply_wording_note(reply)}")
        return self._transform_response(reply)

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        return HostedVLLMRerankError(message=error_message, status_code=status_code, headers=headers)

    def calculate_rerank_cost(
        self,
        model: str,
        custom_llm_provider: str | None = None,
        billed_units: RerankBilledUnits | None = None,
        model_info: ModelInfo | None = None,
    ) -> tuple[float, float]:
        price_per_token: Final = model_info.get("input_cost_per_token") if model_info is not None else None
        total_tokens: Final = billed_units.get("total_tokens") if billed_units is not None else None
        if not price_per_token or not total_tokens:
            return super().calculate_rerank_cost(
                model=model,
                custom_llm_provider=custom_llm_provider,
                billed_units=billed_units,
                model_info=model_info,
            )
        return price_per_token * total_tokens, 0.0

    def _transform_response(self, response: dict) -> RerankResponse:
        # Extract usage information
        usage_data: Final = response.get("usage", {})
        _billed_units: Final = RerankBilledUnits(search_units=1, total_tokens=usage_data.get("total_tokens", 0))
        _tokens: Final = RerankTokens(input_tokens=usage_data.get("total_tokens", 0))
        rerank_meta: Final = RerankResponseMeta(billed_units=_billed_units, tokens=_tokens)

        # Extract results
        _results: Final[list[dict] | None] = response.get("results")

        if _results is None:
            raise ValueError("No results found in the response")

        rerank_results: Final[list[RerankResponseResult]] = []

        for result in _results:
            # Validate required fields exist
            if not all(key in result for key in ["index", "relevance_score"]):
                raise ValueError("Missing required fields (index, relevance_score) in a rerank result")

            # Get document data if it exists
            document_data = result.get("document", {})
            document = RerankResponseDocument(text=str(document_data.get("text", ""))) if document_data else None

            # Create typed result
            rerank_result = RerankResponseResult(
                index=int(result["index"]),
                relevance_score=float(result["relevance_score"]),
            )

            # Only add document if it exists
            if document:
                rerank_result["document"] = document

            rerank_results.append(rerank_result)

        return RerankResponse(
            id=response.get("id") or str(uuid.uuid4()),
            results=rerank_results,
            meta=TypeAdapter(RerankResponseMeta).validate_python(response["meta"])
            if "meta" in response and response["meta"] is not None
            else rerank_meta,
        )
