from collections.abc import Awaitable, Mapping, Sequence
from itertools import chain, repeat
from typing import Final, Literal, Protocol, TypeVar

from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.prompt_templates.common_utils import retrieval_query_index
from litellm.types.llms.openai import AllMessageValues, ChatCompletionUserMessage
from litellm.types.rerank import RerankResponse
from litellm.types.utils import ModelResponse
from litellm.types.vector_stores import VectorStoreSearchResponse

_ItemT = TypeVar("_ItemT")


class _ResultContentView(TypedDict):
    """Content entry carried by a vector store search result."""

    type: ReadOnly[NotRequired[str]]
    text: ReadOnly[str]


class _SearchResultView(TypedDict):
    """Vector store search result, as far as :class:`RAGQuery` reads it."""

    content: ReadOnly[NotRequired[Sequence[_ResultContentView]]]
    text: ReadOnly[NotRequired[str]]


class _StoreContentView(TypedDict):
    type: ReadOnly[NotRequired[str | None]]
    text: ReadOnly[NotRequired[str | None]]


class _StoreResultView(TypedDict):
    content: ReadOnly[NotRequired[Sequence[_StoreContentView] | None]]


class _RerankResultView(TypedDict):
    index: ReadOnly[NotRequired[int]]


class _RerankResultsView(TypedDict):
    results: ReadOnly[Sequence[_RerankResultView]]


class _RerankResultsSource(Protocol):
    def get(
        self, key: Literal["results"], default: Sequence[_RerankResultView], /
    ) -> Sequence[_RerankResultView] | None: ...


class _MessageView(TypedDict):
    message: ReadOnly[object]


def _iterable_items(items: Sequence[_ItemT] | None) -> Sequence[_ItemT]:
    if items is None:
        raise TypeError("'NoneType' object is not iterable")
    return items


def _result_texts(result: _StoreResultView) -> tuple[str, ...]:
    return tuple(
        text
        for content in _iterable_items(result.get("content", []))
        if content.get("type") == "text" and (text := content.get("text"))
    )


class RAGQuery:
    CONTENT_PREFIX_STRING = "Context:\n\n"

    @staticmethod
    def extract_query_from_messages(messages: list[AllMessageValues]) -> str | None:
        """
        Extract the query from the last user message.
        """
        query_index: Final = retrieval_query_index(messages)
        if query_index is None:
            return None

        query_message: Final = messages[query_index]
        if not isinstance(query_message, dict) or "content" not in query_message:
            return None

        content: Final = query_message["content"]

        if isinstance(content, str):
            return content
        elif isinstance(content, list) and len(content) > 0:
            # Handle list of content items, extract text from first text item
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                    return item["text"]

        return None

    @staticmethod
    def build_context_message(
        context_chunks: Sequence[_StoreResultView | _SearchResultView | str | None] | None,
    ) -> ChatCompletionUserMessage:
        """
        Process search results and build a context message.
        """
        context_content = RAGQuery.CONTENT_PREFIX_STRING

        for chunk in _iterable_items(context_chunks):
            if isinstance(chunk, dict):
                result_content: Sequence[_StoreContentView | _ResultContentView] | None = chunk.get("content")
                if result_content:
                    for content_item in result_content:
                        content_text: str | None = content_item.get("text")
                        if content_text:
                            context_content += content_text + "\n\n"
                elif "text" in chunk:  # Fallback for simple dict with text
                    context_content += chunk["text"] + "\n\n"
            elif isinstance(chunk, str):
                context_content += chunk + "\n\n"

        return {
            "role": "user",
            "content": context_content,
        }

    @staticmethod
    def add_search_results_to_response(
        response: ModelResponse,
        search_results: Mapping[str, object],
        rerank_results: object = None,
    ) -> ModelResponse:
        """
        Add search results to the response choices.
        """
        if hasattr(response, "choices") and response.choices:
            for choice in response.choices:
                message_view: _MessageView = {"message": getattr(choice, "message", None)}
                message = message_view["message"]
                if message is not None:
                    # Get existing provider_specific_fields or create new dict
                    provider_fields = getattr(message, "provider_specific_fields", None) or dict[str, object]()

                    # Add search results
                    provider_fields["search_results"] = search_results
                    if rerank_results:
                        provider_fields["rerank_results"] = rerank_results

                    # Set the provider_specific_fields
                    setattr(message, "provider_specific_fields", provider_fields)
        return response

    @staticmethod
    def extract_documents_from_search(
        search_response: VectorStoreSearchResponse,
    ) -> list[str | dict[str, object]]:
        """Extract text documents from vector store search response."""
        results: Final[Sequence[_StoreResultView]] = _iterable_items(search_response.get("data", []))
        return list(chain.from_iterable(map(_result_texts, results)))

    @staticmethod
    def get_top_chunks_from_rerank(
        search_response: VectorStoreSearchResponse,
        rerank_response: _RerankResultsSource | Awaitable[RerankResponse],
    ) -> list[_StoreResultView]:
        """Get the original search results corresponding to the top reranked results.

        Rerank indexes count the documents from extract_documents_from_search, where a result
        contributes one document per text part, so they are mapped back to the owning result.
        """
        results: Final[Sequence[_StoreResultView]] = _iterable_items(search_response.get("data", []))
        document_owners: Final = tuple(
            chain.from_iterable(repeat(position, len(_result_texts(result))) for position, result in enumerate(results))
        )
        reranked: Final[_RerankResultsView] = {
            "results": _iterable_items(
                require_attributes(rerank_response, _RerankResultsSource, "get").get("results", [])
            )
        }
        ranked_owners: Final = dict.fromkeys(
            document_owners[index]
            for item in reranked["results"]
            if (index := item.get("index")) is not None and index < len(document_owners)
        )
        return [results[position] for position in ranked_owners]
