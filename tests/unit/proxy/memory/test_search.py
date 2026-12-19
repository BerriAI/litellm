import json
from typing import Final

import httpx
import pytest

import litellm
from litellm.proxy.memory.search import MemoryVectors, s3, space_tag


@pytest.mark.asyncio
async def test_memory_uses_the_configured_index_and_filters_by_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "memory_s3_vector_index", "example-memory:facts")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    tag: Final = space_tag("personal", "one")
    assert tag != space_tag("team", "one")
    assert tag != space_tag("personal", "two")

    class TestVectors(MemoryVectors):
        async def _sign_and_execute_request(
            self, method: str, url: str, data: str | None = None, headers: dict[str, str] | None = None
        ) -> httpx.Response:
            body = json.loads(data or "{}")
            assert body["vectorBucketName"] == "example-memory" and body["indexName"] == "facts"
            policy = json.loads(self._effective_web_identity_session_policy_document)
            assert set(policy["Statement"][0]["Action"]) == {
                "s3vectors:PutVectors",
                "s3vectors:QueryVectors",
                "s3vectors:GetVectors",
                "s3vectors:DeleteVectors",
            }
            if "filter" not in body:
                raise httpx.ReadTimeout("Unavailable")
            assert body["filter"] == {"space": {"$in": [tag]}}
            return httpx.Response(
                200, json={"vectors": [{"key": "match", "distance": 0.1}]}, request=httpx.Request(method, url)
            )

    result = await s3(
        "QueryVectors", {"filter": {"space": {"$in": [tag]}}, "queryVector": {"float32": [1.0]}}, client=TestVectors
    )
    assert result and result.vectors[0].key == "match"
    assert await s3("QueryVectors", {"queryVector": {"float32": [1.0]}}, client=TestVectors) is None
