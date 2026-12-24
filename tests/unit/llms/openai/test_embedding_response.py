import importlib
import json
import sys
import warnings
from typing import Final

import httpx
import pytest
from openai import OpenAI

from litellm.llms.openai import embedding_response
from litellm.llms.openai.embedding_response import embedding_response_dict


def _sdk_parse(content: bytes) -> dict[str, object]:
    transport: Final = httpx.MockTransport(
        lambda _request: httpx.Response(200, content=content, headers={"content-type": "application/json"})
    )
    with OpenAI(api_key="unused", http_client=httpx.Client(transport=transport)) as client, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            client.embeddings.with_raw_response.create(input="unused", model="unused", encoding_format="float")
            .parse()
            .model_dump()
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
        pytest.param(_body([0.5, "0.25", None, True, [1]]), id="values-that-are-not-numbers"),
        pytest.param(_body("AACAPwAAAEA="), id="base64-vector"),
        pytest.param(_body([0.5], "AACAPw=="), id="mixed-float-and-base64"),
        pytest.param(_body([]), id="empty-vector"),
        pytest.param(_body(), id="no-items"),
        pytest.param(_body([0.5], usage=None, provider_field={"nested": [1, 2]}), id="unknown-top-level-field"),
        pytest.param(
            json.dumps({"data": [{"embedding": [0.5], "index": 0, "sparse": {"1": 0.5}}], "model": None}).encode(),
            id="missing-and-extra-item-fields",
        ),
        pytest.param(json.dumps({"data": [[0.5], {"index": 0}]}).encode(), id="items-without-a-vector"),
        pytest.param(json.dumps({"data": None}).encode(), id="data-is-null"),
        pytest.param(json.dumps({"error": {"message": "overloaded"}}).encode(), id="no-data"),
    ],
)
def test_embedding_response_dict_equals_the_sdk_parse(content: bytes) -> None:
    fast: Final = embedding_response_dict(content)
    sdk: Final = _sdk_parse(content)

    assert fast == sdk
    assert json.dumps(fast) == json.dumps(sdk)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"upstream unavailable", id="invalid-json"),
        pytest.param(b"", id="empty-body"),
    ],
)
def test_embedding_response_dict_rejects_a_body_that_is_not_json(content: bytes) -> None:
    with pytest.raises(json.JSONDecodeError):
        embedding_response_dict(content)


def test_embedding_response_dict_rejects_a_json_body_that_is_not_an_object() -> None:
    with pytest.raises(TypeError, match="Unexpected embedding response"):
        embedding_response_dict(json.dumps([{"embedding": [0.5]}]).encode())


def test_embedding_response_dict_equals_the_sdk_parse_without_meteorjson(monkeypatch: pytest.MonkeyPatch) -> None:
    content: Final = _body([0.25, -1.5, 3e-7], [1, 2.5], usage={"prompt_tokens": 9, "total_tokens": 9})
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, "meteorjson", None)
        without_meteorjson: Final = importlib.reload(embedding_response)
        fast: Final = without_meteorjson.embedding_response_dict(content)
    importlib.reload(embedding_response)

    assert fast == _sdk_parse(content)
