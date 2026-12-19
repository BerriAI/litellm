"""
Transformation logic for IBM watsonx.ai's /ml/v1/text/rerank endpoint.

Docs - https://cloud.ibm.com/apidocs/watsonx-ai#text-rerank
"""

import uuid
from collections.abc import Iterable, Mapping, Sequence
from typing import Final, cast

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import LiteLLMLoggingObj
from litellm.llms.base_llm.rerank.transformation import BaseRerankConfig
from litellm.llms.base_llm.unparseable_response import reply_wording_note
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.watsonx import (
    WatsonXAIEndpoint,
)
from litellm.types.rerank import (
    RerankResponse,
    RerankResponseMeta,
    RerankTokens,
)

from ..common_utils import IBMWatsonXMixin, generate_watsonx_token, get_api_params

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(hide_input_in_errors=True))
_JSON_OBJECTS: Final = TypeAdapter(Iterable[Mapping[str, object]], config=ConfigDict(hide_input_in_errors=True))
_OPTIONAL_INT: Final[TypeAdapter[int | None]] = TypeAdapter(int | None, config=ConfigDict(hide_input_in_errors=True))
_STR: Final = TypeAdapter(str, config=ConfigDict(hide_input_in_errors=True))
_DECODED_JSON: Final = TypeAdapter(object)


class IBMWatsonXRerankConfig(IBMWatsonXMixin, BaseRerankConfig):
    """
    IBM watsonx.ai Rerank API configuration
    """

    def get_complete_url(
        self,
        api_base: str | None,
        model: str,
        optional_params: dict | None = None,
    ) -> str:
        base_url: Final = self._get_base_url(api_base=api_base)
        endpoint: Final = WatsonXAIEndpoint.RERANK.value

        url: Final = join_api_base(base_url, endpoint)

        params: Final = optional_params or {}

        complete_url: Final = self._add_api_version_to_url(url=url, api_version=(params.get("api_version", None)))
        return complete_url

    def get_supported_cohere_rerank_params(self, model: str) -> list[str]:
        return [
            "query",
            "documents",
            "top_n",
            "return_documents",
            "max_tokens_per_doc",
        ]

    def validate_environment(
        self,
        headers: dict[str, object],
        model: str,
        api_key: str | None = None,
        optional_params: dict[str, object] | None = None,
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        optional_params = optional_params or {}

        default_headers: Final = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if "Authorization" in headers:
            return {**default_headers, **headers}
        token = cast(
            str | None,
            optional_params.pop("token", None) or get_secret_str("WATSONX_TOKEN"),
        )
        zen_api_key: Final = cast(
            str | None,
            optional_params.pop("zen_api_key", None) or get_secret_str("WATSONX_ZENAPIKEY"),
        )
        if token:
            headers["Authorization"] = f"Bearer {token}"
        elif zen_api_key:
            headers["Authorization"] = f"ZenApiKey {zen_api_key}"
        else:
            token = generate_watsonx_token(api_key=api_key, token=token)
            # build auth headers
            headers["Authorization"] = f"Bearer {token}"
        return {**default_headers, **headers}

    def map_cohere_rerank_params(
        self,
        non_default_params: dict | None,
        model: str,
        drop_params: bool,
        query: str,
        documents: Sequence[str | Mapping[str, object]],
        custom_llm_provider: str | None = None,
        top_n: int | None = None,
        rank_fields: list[str] | None = None,
        return_documents: bool | None = True,
        max_chunks_per_doc: int | None = None,
        max_tokens_per_doc: int | None = None,
        instruction: str | None = None,
    ) -> dict[str, object]:
        """
        Map Cohere rerank params to IBM watsonx.ai rerank params
        """
        optional_rerank_params: Final = {}
        if non_default_params is not None:
            for k, v in non_default_params.items():
                if k == "query" and v is not None:
                    optional_rerank_params["query"] = v
                elif k == "documents" and v is not None:
                    optional_rerank_params["inputs"] = [{"text": el} if isinstance(el, str) else el for el in v]
                elif k == "top_n" and v is not None:
                    optional_rerank_params.setdefault("parameters", {}).setdefault("return_options", {})["top_n"] = v
                elif k == "return_documents" and v is not None and isinstance(v, bool):
                    optional_rerank_params.setdefault("parameters", {}).setdefault("return_options", {})["inputs"] = v
                elif k == "max_tokens_per_doc" and v is not None:
                    optional_rerank_params.setdefault("parameters", {})["truncate_input_tokens"] = v

                # IBM watsonx.ai require one of below parameters
                elif k == "project_id" and v is not None:
                    optional_rerank_params["project_id"] = v
                elif k == "space_id" and v is not None:
                    optional_rerank_params["space_id"] = v

        return dict(optional_rerank_params)

    def transform_rerank_request(
        self,
        model: str,
        optional_rerank_params: dict[str, object],
        headers: Mapping[str, object],
        litellm_params: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """
        Transform request to IBM watsonx.ai rerank format
        """
        watsonx_api_params: Final = get_api_params(params=optional_rerank_params, model=model)
        watsonx_auth_payload: Final = self._prepare_payload(
            model=model,
            api_params=watsonx_api_params,
        )

        return optional_rerank_params | watsonx_auth_payload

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
        Transform IBM watsonx.ai rerank response to LiteLLM RerankResponse format
        """
        try:
            raw_response_json: Final = _DECODED_JSON.validate_python(raw_response.json())
        except Exception as e:
            raise self.get_error_class(
                error_message=f"Failed to parse response: {e}",
                status_code=raw_response.status_code,
                headers=raw_response.headers,
            )

        payload: Final = _JSON_OBJECT.validate_python(raw_response_json)
        _results: Final = payload.get("results")
        if _results is None:
            raise ValueError(f"No results found in the response{reply_wording_note(payload)}")

        transformed_results: Final = []

        for result in _JSON_OBJECTS.validate_python(_results):
            transformed_result: dict[str, object] = {
                "index": result["index"],
                "relevance_score": result["score"],
            }

            if "input" in result:
                if isinstance(result["input"], str):
                    transformed_result["document"] = {"text": result["input"]}
                else:
                    transformed_result["document"] = result["input"]

            transformed_results.append(transformed_result)

        response_id: Final = _STR.validate_python(payload.get("id") or str(uuid.uuid4()))

        # Extract usage information
        _tokens: Final = RerankTokens(
            input_tokens=_OPTIONAL_INT.validate_python(payload.get("input_token_count", 0)),
        )
        rerank_meta: Final = RerankResponseMeta(tokens=_tokens)

        return RerankResponse(
            id=response_id,
            results=transformed_results,
            meta=rerank_meta,
        )
