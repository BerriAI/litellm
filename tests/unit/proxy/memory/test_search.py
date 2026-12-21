import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.semantic_text_index import embedding_spend_metadata, router_embedder
from litellm.proxy.memory.search import MemoryVectors, embed, s3, space_tag
from litellm.types.router import AllowedModelRegion


@pytest.mark.parametrize("region", ("eu", "us", None))
@pytest.mark.asyncio
async def test_memory_embeddings_use_the_callers_region_after_hooks(region: AllowedModelRegion | None) -> None:
    caller: Final = UserAPIKeyAuth(allowed_model_region=region)
    hooks: Final = MagicMock()
    hooks.pre_call_hook = AsyncMock(return_value={"model": "embed", "input": ["note"], "metadata": {}})
    router: Final = MagicMock()
    router.aembedding = AsyncMock(return_value=MagicMock())
    router.aembedding.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}

    assert await embed("note", router_embedder(router, "embed", caller, hooks)) == (1.0,)
    sent: Final = router.aembedding.await_args.kwargs
    if region is None:
        assert "allowed_model_region" not in sent
    else:
        assert sent["allowed_model_region"] == region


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


def test_memory_spend_inherits_tags_once() -> None:
    auth: Final = UserAPIKeyAuth(metadata={"tags": ["release"]}, team_metadata={"tags": ["mobile", "release"]})
    assert embedding_spend_metadata(auth)["tags"] == ["release", "mobile"]


@pytest.mark.asyncio
async def test_denied_embedding_model_leaves_keyword_search_available() -> None:
    auth: Final = UserAPIKeyAuth(models=["chat"])
    hooks: Final = MagicMock()
    hooks.pre_call_hook = AsyncMock(return_value={"model": "embed", "input": ["note"], "metadata": {}})
    router: Final = MagicMock()
    router.registry.return_value.access_groups.return_value = {}
    router.aembedding = AsyncMock()
    encode: Final = router_embedder(router, "embed", auth, hooks, check_model_access=True)
    assert await embed("note", encode) == ()
    router.aembedding.assert_not_awaited()
