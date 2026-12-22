from typing import Final

import pytest

from litellm.rag.rag_query import RAGQuery
from litellm.types.vector_stores import VectorStoreSearchResponse, VectorStoreSearchResult


def _result(file_id: str, *texts: str) -> VectorStoreSearchResult:
    return VectorStoreSearchResult(file_id=file_id, content=[{"type": "text", "text": text} for text in texts])


def _reranked_file_ids(results: list[VectorStoreSearchResult], ranked_texts: tuple[str, ...]) -> list[str]:
    search_response: Final = VectorStoreSearchResponse(data=results)
    documents: Final = RAGQuery.extract_documents_from_search(search_response)
    ranking: Final = {"results": [{"index": documents.index(text)} for text in ranked_texts]}
    return [chunk["file_id"] for chunk in RAGQuery.get_top_chunks_from_rerank(search_response, ranking)]


@pytest.mark.parametrize(
    ("results", "ranked_texts", "expected"),
    [
        ([_result("a", "a1"), _result("b", "b1")], ("b1", "a1"), ["b", "a"]),
        ([_result("a", "a1", "a2"), _result("b", "b1"), _result("c", "c1")], ("c1", "b1"), ["c", "b"]),
        ([_result("empty"), _result("a", "a1"), _result("b", "b1")], ("a1",), ["a"]),
        ([_result("a", "a1", "a2"), _result("b", "b1")], ("a2", "b1", "a1"), ["a", "b"]),
    ],
    ids=["one text each", "earlier result has two texts", "earlier result has no text", "same result ranked twice"],
)
def test_reranked_chunks_are_the_results_the_ranked_texts_came_from(
    results: list[VectorStoreSearchResult], ranked_texts: tuple[str, ...], expected: list[str]
) -> None:
    assert _reranked_file_ids(results, ranked_texts) == expected


def test_a_rerank_index_past_the_last_document_is_ignored() -> None:
    search_response: Final = VectorStoreSearchResponse(data=[_result("a", "a1")])

    assert RAGQuery.get_top_chunks_from_rerank(search_response, {"results": [{"index": 1}]}) == []
