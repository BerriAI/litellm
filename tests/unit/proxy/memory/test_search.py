import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.semantic_text_index import router_embedder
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


@pytest.mark.parametrize(("verdict", "embedded"), (("allowed", True), ("denied", False), ("denied_for_now", False)))
@pytest.mark.asyncio
async def test_memory_embeds_only_when_the_caller_may_call_the_embedding_model(
    monkeypatch: pytest.MonkeyPatch, verdict: str, embedded: bool
) -> None:
    from litellm.llms.anthropic.messages import caller_model_checks
    from litellm.proxy import proxy_server
    from litellm.proxy.memory import scoped

    checked: Final = AsyncMock(return_value=verdict)
    router: Final = MagicMock()
    router.aembedding = AsyncMock(return_value=MagicMock())
    router.aembedding.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    hooks: Final = MagicMock()
    hooks.pre_call_hook = AsyncMock(return_value={"model": "embed", "input": ["note"], "metadata": {}})
    monkeypatch.setattr(caller_model_checks, "caller_can_call_model", checked)
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", "embed")
    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", hooks)

    store: Final = await scoped.store_for(UserAPIKeyAuth(user_id="user-1", request_route="/v1/memory"))

    assert await embed("note", store.encode) == ((1.0,) if embedded else ())
    assert router.aembedding.await_count == (1 if embedded else 0)
    caller, model, used_router = checked.await_args.args
    assert (caller.user_id, caller.request_route, model, used_router) == ("user-1", "/v1/embeddings", "embed", router)
