"""
Transformation logic from Cohere's /v1/rerank format to Together AI's  `/v1/rerank` format.

Why separate file? Make it easy to see how transformation works
"""

from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm._uuid import uuid
from litellm.llms.base_llm.unparseable_response import reply_wording_note
from litellm.types.rerank import (
    RerankBilledUnits,
    RerankResponse,
    RerankResponseDocument,
    RerankResponseMeta,
    RerankResponseResult,
    RerankTokens,
)


class TogetherAIRerankConfig:
    def _transform_response(self, response: dict) -> RerankResponse:
        _billed_units: Final = TypeAdapter(RerankBilledUnits).validate_python(response.get("usage", {}))
        _tokens: Final = RerankTokens(**response.get("usage", {}))
        rerank_meta: Final = RerankResponseMeta(billed_units=_billed_units, tokens=_tokens)

        _results: Final[list[dict] | None] = response.get("results")

        if _results is None:
            raise ValueError("No results found in the response, it has no 'results' field") from None

        rerank_results: Final[list[RerankResponseResult]] = []

        for result in _results:
            # Validate required fields exist
            if not all(key in result for key in ["index", "relevance_score"]):
                raise ValueError(
                    "Missing required fields in a result, each needs 'index' and 'relevance_score'"
                ) from None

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
            meta=rerank_meta,
        )  # Return response

    def transform_response(
        self,
        response: dict[str, object],  # mutable-ok: mirrors override contract
    ) -> RerankResponse:
        return self._transform_response(response)


def require_results(response: Mapping[str, object]) -> None:
    if response.get("results") is None:
        raise ValueError(f"No results found in the response, it has no 'results' field{reply_wording_note(response)}")
