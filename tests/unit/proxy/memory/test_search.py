from unittest.mock import AsyncMock

import httpx
import pytest

import litellm
from litellm.proxy.memory.search import s3, space_tag
from litellm.rag.ingestion.s3_vectors_ingestion import S3VectorsRAGIngestion


@pytest.mark.asyncio
async def test_memory_uses_the_configured_index_and_filters_by_space(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    monkeypatch.setattr(litellm, "memory_s3_vector_index", "example-memory:facts")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    response = httpx.Response(
        200, json={"vectors": [{"key": "match", "distance": 0.1}]}, request=httpx.Request("POST", "https://example.com")
    )
    send = AsyncMock(return_value=response)
    monkeypatch.setattr(S3VectorsRAGIngestion, "_sign_and_execute_request", send)
    tag = space_tag("personal", "one")
    assert tag != space_tag("team", "one")
    assert tag != space_tag("personal", "two")
    result = await s3("QueryVectors", {"filter": {"space": {"$in": [tag]}}, "queryVector": {"float32": [1.0]}})
    assert result and result.vectors[0].key == "match"
    body = json.loads(send.call_args.kwargs["data"])
    assert body["vectorBucketName"] == "example-memory" and body["indexName"] == "facts"
    assert body["filter"] == {"space": {"$in": [tag]}}
    send.side_effect = httpx.ReadTimeout("Unavailable")
    assert await s3("QueryVectors", {"queryVector": {"float32": [1.0]}}) is None
