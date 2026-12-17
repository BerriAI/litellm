import json
from typing import Final

import pytest
from botocore.exceptions import EndpointConnectionError

from litellm.proxy.memory.s3_vectors import S3Index, space_tag


class Index:
    def __init__(self, tag: str) -> None:
        self.tag = tag

    def query_vectors(self, **kwargs: object) -> object:
        assert kwargs["filter"] == {"space": {"$in": [self.tag]}}
        assert kwargs["queryVector"] == {"float32": [1.0, 0.0]}
        return {"vectors": [{"key": "fact", "distance": 0.25}]}

    def put_vectors(self, **kwargs: object) -> object:
        assert kwargs == {
            "vectorBucketName": "example",
            "indexName": "facts",
            "vectors": [{"key": "fact", "data": {"float32": [1.0, 0.0]}, "metadata": {"space": self.tag}}],
        }
        return {}

    def delete_vectors(self, **kwargs: object) -> object:
        assert kwargs == {"vectorBucketName": "example", "indexName": "facts", "keys": ["fact"]}
        return {}


@pytest.mark.asyncio
async def test_filtered_search_uses_opaque_model_specific_scope_and_returns_cosine_similarity() -> None:
    tag: Final = space_tag("personal", "member", "first")
    assert tag != space_tag("team", "member", "first")
    assert tag != space_tag("personal", "member", "second")
    index: Final = S3Index("example:facts", Index(tag))
    assert await index.put("fact", (1.0, 0.0), tag)
    assert json.loads(await index.query((1.0, 0.0), (tag,))) == {"fact": 0.75}
    assert json.loads(await index.query((1.0, 0.0), ())) == {}
    await index.delete("fact")


class Unavailable:
    def query_vectors(self, **kwargs: object) -> object:
        raise EndpointConnectionError(endpoint_url="example")

    put_vectors = query_vectors
    delete_vectors = query_vectors


@pytest.mark.asyncio
async def test_unavailable_index_does_not_block_keyword_memory() -> None:
    index: Final = S3Index("example:facts", Unavailable())
    assert not await index.put("fact", (1.0,), "tag")
    assert json.loads(await index.query((1.0,), ("tag",))) == {}
    await index.delete("fact")
