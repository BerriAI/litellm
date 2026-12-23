import importlib
import json
import sys
from typing import Final

import httpx
import pytest
from openai import OpenAI
from openai._legacy_response import LegacyAPIResponse
from openai._models import FinalRequestOptions
from openai.types import CreateEmbeddingResponse

from litellm.llms.openai import embedding_response
from litellm.llms.openai.embedding_response import embedding_response_dict


def _raw_response(content: bytes, content_type: str = "application/json") -> LegacyAPIResponse[CreateEmbeddingResponse]:
    return LegacyAPIResponse(
        raw=httpx.Response(200, content=content, headers={"content-type": content_type}),
        cast_to=CreateEmbeddingResponse,
        client=OpenAI(api_key="unused", base_url="http://unused.invalid"),
        stream=False,
        stream_cls=None,
        options=FinalRequestOptions(method="post", url="/embeddings"),
    )


def _body(*embeddings: object, **extra: object) -> bytes:
    return json.dumps(
        {
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"object": "embedding", "index": index, "embedding": embedding}
                for index, embedding in enumerate(embeddings)
            ],
            **extra,
        }
    ).encode()


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(
            _body([0.25, -1.5, 3e-7], [1.0, 2.0, 3.0], usage={"prompt_tokens": 9, "total_tokens": 9}), id="floats"
        ),
        pytest.param(_body([1, 2.5, 0], usage={"prompt_tokens": 1, "total_tokens": 1}), id="integers-become-floats"),
        pytest.param(_body([0.5, "0.25", None, True]), id="values-the-sdk-leaves-alone"),
        pytest.param(_body([]), id="empty-vector"),
        pytest.param(_body(), id="no-items"),
        pytest.param(_body([0.5], usage=None, provider_field={"nested": [1, 2]}), id="unknown-top-level-field"),
        pytest.param(
            json.dumps({"data": [{"embedding": [0.5], "index": 0, "sparse": {"1": 0.5}}], "model": None}).encode(),
            id="missing-and-extra-item-fields",
        ),
    ],
)
def test_embedding_response_dict_equals_the_sdk_parse(content: bytes) -> None:
    fast: Final = embedding_response_dict(_raw_response(content))
    sdk: Final = _raw_response(content).parse().model_dump()

    assert fast == sdk
    assert [[type(value) for value in item["embedding"]] for item in fast["data"]] == [
        [type(value) for value in item["embedding"]] for item in sdk["data"]
    ]


@pytest.mark.parametrize(
    ("content", "content_type"),
    [
        pytest.param(_body("AACAPwAAAEA="), "application/json", id="base64-vector"),
        pytest.param(_body([0.5], "AACAPw=="), "application/json", id="mixed-float-and-base64"),
        pytest.param(json.dumps({"data": [[0.5]]}).encode(), "application/json", id="item-is-not-an-object"),
        pytest.param(json.dumps({"data": None}).encode(), "application/json", id="data-is-null"),
        pytest.param(json.dumps([{"embedding": [0.5]}]).encode(), "application/json", id="body-is-a-list"),
        pytest.param(b"upstream unavailable", "application/json", id="invalid-json"),
        pytest.param(_body([0.5]), "text/plain", id="not-json-content-type"),
    ],
)
def test_embedding_response_dict_leaves_other_bodies_to_the_sdk(content: bytes, content_type: str) -> None:
    assert embedding_response_dict(_raw_response(content, content_type)) is None


def test_embedding_response_dict_equals_the_sdk_parse_without_meteorjson(monkeypatch: pytest.MonkeyPatch) -> None:
    content: Final = _body([0.25, -1.5, 3e-7], [1, 2.5], usage={"prompt_tokens": 9, "total_tokens": 9})
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, "meteorjson", None)
        without_meteorjson: Final = importlib.reload(embedding_response)
        fast: Final = without_meteorjson.embedding_response_dict(_raw_response(content))
    importlib.reload(embedding_response)

    assert fast == _raw_response(content).parse().model_dump()
