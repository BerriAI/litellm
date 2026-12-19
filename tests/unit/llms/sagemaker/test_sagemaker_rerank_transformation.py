from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

from litellm.llms.sagemaker.common_utils import SagemakerError
from litellm.llms.sagemaker.rerank.transformation import SagemakerRerankConfig
from litellm.types.rerank import RerankResponse

_CONFIG: Final = SagemakerRerankConfig()
_QUERY: Final = "Which city is the capital of France?"
_DOCUMENTS: Final = ["Carson City is the capital of Nevada.", "Paris is the capital of France.", "Pandas eat bamboo."]
_UNSORTED_TEI_REPLY: Final = [
    {"index": 2, "score": 0.000949522},
    {"index": 1, "score": 0.97259945},
    {"index": 0, "score": 0.00405077},
]


def _cohere_response(tei_reply: object, top_n: int | None, return_documents: bool | None) -> RerankResponse:
    return _CONFIG.transform_rerank_response(
        model="bge-reranker",
        raw_response=httpx.Response(200, json=tei_reply),
        model_response=RerankResponse(),
        logging_obj=MagicMock(),
        optional_params={
            "query": _QUERY,
            "documents": _DOCUMENTS,
            "top_n": top_n,
            "return_documents": return_documents,
        },
    )


@pytest.mark.parametrize(
    ("top_n", "return_documents", "expected_results"),
    [
        (
            None,
            None,
            [
                {"index": 1, "relevance_score": 0.97259945},
                {"index": 0, "relevance_score": 0.00405077},
                {"index": 2, "relevance_score": 0.000949522},
            ],
        ),
        (
            2,
            False,
            [{"index": 1, "relevance_score": 0.97259945}, {"index": 0, "relevance_score": 0.00405077}],
        ),
        (
            1,
            True,
            [{"index": 1, "relevance_score": 0.97259945, "document": {"text": _DOCUMENTS[1]}}],
        ),
    ],
)
def test_a_tei_reply_maps_to_cohere_results_ranked_by_score(
    top_n: int | None, return_documents: bool | None, expected_results: list[dict[str, object]]
) -> None:
    response: Final = _cohere_response(_UNSORTED_TEI_REPLY, top_n, return_documents)

    assert response.results == expected_results
    assert response.meta == {"billed_units": {"search_units": 1}}


@pytest.mark.parametrize(
    "reply",
    [{"error": "Model is overloaded"}, [{"index": 0}], [{"index": -1, "score": 0.5}]],
)
def test_a_reply_that_is_not_a_tei_rerank_list_answers_500(reply: object) -> None:
    with pytest.raises(SagemakerError) as raised:
        _cohere_response(reply, None, None)

    assert raised.value.status_code == 500


def test_a_document_object_sends_its_text_field() -> None:
    body: Final = _CONFIG.transform_rerank_request(
        model="bge-reranker",
        optional_rerank_params={
            "query": _QUERY,
            "documents": [{"text": _DOCUMENTS[1], "title": "France"}, _DOCUMENTS[2]],
        },
        headers={},
    )

    assert body == {"query": _QUERY, "texts": [_DOCUMENTS[1], _DOCUMENTS[2]]}


@pytest.mark.parametrize(
    "optional_rerank_params",
    [
        {"query": _QUERY, "documents": [{"title": "France"}]},
        {"query": _QUERY, "documents": [{"text": 3}]},
        {"query": _QUERY, "documents": _DOCUMENTS, "top_n": 0},
    ],
)
def test_a_request_tei_cannot_take_answers_400(optional_rerank_params: dict[str, object]) -> None:
    with pytest.raises(SagemakerError) as raised:
        _CONFIG.transform_rerank_request(
            model="bge-reranker", optional_rerank_params=optional_rerank_params, headers={}
        )

    assert raised.value.status_code == 400
