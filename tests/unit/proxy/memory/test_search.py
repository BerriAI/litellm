import json
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from starlette.datastructures import Headers

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import (
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    UserAPIKeyAuth,
)
from litellm.proxy.common_utils.semantic_text_index import embedding_spend_metadata, router_embedder
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.memory.search import MemoryVectors, embed, s3, space_tag
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.router import AllowedModelRegion
from tests.unit.llms.anthropic.messages.conftest import ProxyAuthState
from tests.unit.proxy.rust_auth_stores import install_rust_auth_stores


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
async def test_tagged_key_embeds_on_an_untagged_model_when_tag_filtering_is_on() -> None:
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]}, team_metadata={"tags": ["mobile"]})
    hooks: Final = ProxyLogging(UserApiKeyCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": [3.0, 4.0],
                },
            }
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )

    vectors: Final = await router_embedder(router, "embed", caller, hooks)(("note",))

    assert vectors == ((3.0, 4.0),), "inherited spend tags must not pick the deployment for an internal embedding"
    assert embedding_spend_metadata(caller)["tags"] == ["release", "mobile"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prefix", "policy_tag"),
    (("", "&region:eu"), ("", "!region:us"), ("route:", "route:&region:eu"), ("route:", "!region:us")),
)
async def test_key_tag_policy_still_limits_which_deployment_embeds_the_text(prefix: str, policy_tag: str) -> None:
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release", policy_tag]})
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": vector,
                    "tags": tags,
                },
            }
            for vector, tags in (([1.0, 0.0], ["region:eu", "default"]), ([0.0, 1.0], ["region:us", "default"]))
        ],
        enable_tag_filtering=True,
        tag_routing_prefix=prefix,
        num_retries=0,
    )
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}


class _AppendHookTagInPlace(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        data["metadata"].setdefault("tags", []).append("hook-pool")
        return data


class _RouteToHookTag(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        return {**data, "metadata": {**data["metadata"], "tags": [*data["metadata"].get("tags", ()), "hook-pool"]}}


@pytest.mark.asyncio
@pytest.mark.parametrize("hook", (_RouteToHookTag(), _AppendHookTagInPlace()), ids=("copied", "in-place"))
@pytest.mark.parametrize("key_tags", (["release"], ["release", "!region:us"], []), ids=("tagged", "policy", "untagged"))
async def test_a_tag_added_by_a_pre_call_hook_picks_the_deployment_that_embeds_the_text(
    key_tags: list[str], hook: CustomLogger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [hook])
    caller: Final = UserAPIKeyAuth(metadata={"tags": key_tags})
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": vector,
                    "tags": tags,
                },
            }
            for vector, tags in (([1.0, 0.0], ["hook-pool"]), ([0.0, 1.0], ["default"]))
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}, "the hook's tag must route the embedding even when the key carries its own tags"


@pytest.mark.asyncio
async def test_a_hook_tag_picks_the_deployment_when_the_embedding_model_is_an_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RouteToHookTag()])
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]})
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": vector,
                    "tags": tags,
                },
            }
            for vector, tags in (([1.0, 0.0], ["hook-pool"]), ([0.0, 1.0], ["default"]))
        ],
        model_group_alias={"embed-alias": "embed"},
        enable_tag_filtering=True,
        num_retries=0,
    )
    embedder: Final = router_embedder(router, "embed-alias", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}, "the hook's tag must route the embedding through an alias too"


def _embed_pool(model_name: str, model: str) -> list[dict[str, object]]:
    return [
        {
            "model_name": model_name,
            "litellm_params": {"model": model, "api_key": "<API_KEY>", "mock_response": vector, "tags": tags},
        }
        for vector, tags in (([1.0, 0.0], ["hook-pool"]), ([0.0, 1.0], ["default"]))
    ]


@pytest.mark.asyncio
async def test_a_hook_tag_picks_the_deployment_when_the_alias_points_at_a_wildcard_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RouteToHookTag()])
    router: Final = Router(
        model_list=_embed_pool("openai/*", "openai/*"),
        model_group_alias={"embed-alias": "openai/text-embedding-3-small"},
        enable_tag_filtering=True,
        num_retries=0,
    )
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]})
    embedder: Final = router_embedder(router, "embed-alias", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}, "the hook's tag must route an alias whose target only a wildcard deployment serves"


@pytest.mark.parametrize(
    "fallbacks",
    [
        pytest.param([{"embed": ["embed-backup"]}], id="list of names"),
        pytest.param([{"embed": [{"model": "embed-backup"}]}], id="model entries"),
        pytest.param([{"*": ["embed-backup"]}], id="catch-all"),
    ],
)
@pytest.mark.asyncio
async def test_a_hook_tag_picks_the_backup_deployment_after_the_main_model_fails(
    monkeypatch: pytest.MonkeyPatch,
    fallbacks: list[dict[str, object]],
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RouteToHookTag()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": "error",
                    "tags": ["default"],
                },
            },
            *_embed_pool("embed-backup", "openai/text-embedding-3-small"),
        ],
        fallbacks=fallbacks,
        enable_tag_filtering=True,
        num_retries=0,
    )
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]})
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}, "the hook's tag must still pick the backup group's deployment after a fallback"


@pytest.mark.asyncio
async def test_a_hook_tag_is_found_two_fallbacks_away_and_a_fallback_loop_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RouteToHookTag()])
    failing: Final = [
        {
            "model_name": name,
            "litellm_params": {
                "model": "openai/text-embedding-3-small",
                "api_key": "<API_KEY>",
                "mock_response": "error",
                "tags": ["default"],
            },
        }
        for name in ("embed", "embed-middle")
    ]
    router: Final = Router(
        model_list=[*failing, *_embed_pool("embed-backup", "openai/text-embedding-3-small")],
        fallbacks=[{"embed": ["embed-middle"]}, {"embed-middle": ["embed-backup"]}, {"embed-backup": ["embed"]}],
        enable_tag_filtering=True,
        num_retries=0,
    )
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]})
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}, "the hook's tag must reach a backup two fallbacks away, and a fallback loop must end"


@pytest.mark.asyncio
async def test_a_hook_tag_only_an_unrelated_model_carries_only_labels_the_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_RouteToHookTag()])
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": [0.0, 1.0],
                },
            },
            {
                "model_name": "chat",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "<API_KEY>", "tags": ["hook-pool"]},
            },
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]})
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    assert await embedder(("note",)) == ((0.0, 1.0),), "a tag no reachable deployment carries must not refuse the call"


class _AddPrefixedTag(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        return {**data, "metadata": {**data["metadata"], "tags": [*data["metadata"]["tags"], "route:tenant-private"]}}


@pytest.mark.asyncio
async def test_a_hook_tag_with_the_routing_prefix_still_refuses_when_no_deployment_carries_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_AddPrefixedTag()])
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release"]})
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": [1.0, 0.0],
                    "tags": ["default"],
                },
            }
        ],
        enable_tag_filtering=True,
        tag_routing_prefix="route:",
        num_retries=0,
    )
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    with pytest.raises(ValueError, match="Not allowed to access model due to tags configuration"):
        await embedder(("note",))


class _RenameKeyTag(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        return {**data, "metadata": {**data["metadata"], "tags": ["renamed"]}}


class _AddDictTag(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        return {**data, "metadata": {**data["metadata"], "tags": [*data["metadata"]["tags"], {"cost-center": "42"}]}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hook", "caller"),
    (
        (_RenameKeyTag(), UserAPIKeyAuth(metadata={"tags": ["release"]})),
        (_AddDictTag(), UserAPIKeyAuth(metadata={"tags": ["release"]})),
        (_RenameKeyTag(), UserAPIKeyAuth()),
    ),
    ids=("renamed", "dictionary", "untagged caller"),
)
async def test_a_hook_tag_no_deployment_carries_only_labels_the_embedding(
    hook: CustomLogger, caller: UserAPIKeyAuth, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [hook])
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": [1.0, 0.0],
                    "tags": ["other-pool"],
                },
            }
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    assert await embedder(("note",)) == ((1.0, 0.0),), "a tag that selects no deployment must not fail the embedding"


class _ReplaceTagsWithHookTag(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        return {**data, "metadata": {**data["metadata"], "tags": ["hook-pool"]}}


class _DropTags(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        return {**data, "metadata": {key: value for key, value in data["metadata"].items() if key != "tags"}}


class _ClearTagsInPlaceThenAddHookTag(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):  # noqa: ANN001, ANN201  # mirrors the untyped CustomLogger hook signature
        data["metadata"]["tags"].clear()
        data["metadata"]["tags"].append("hook-pool")
        return data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hook",
    (_ReplaceTagsWithHookTag(), _DropTags(), _ClearTagsInPlaceThenAddHookTag()),
    ids=("replaced", "dropped", "mutated-in-place"),
)
async def test_a_pre_call_hook_that_rewrites_tags_cannot_lift_the_key_exclusion(
    hook: CustomLogger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [hook])
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["release", "!region:us"]})
    router: Final = Router(
        model_list=[
            {
                "model_name": "embed",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "<API_KEY>",
                    "mock_response": vector,
                    "tags": tags,
                },
            }
            for vector, tags in (([1.0, 0.0], ["hook-pool"]), ([0.0, 1.0], ["hook-pool", "region:us"]))
        ],
        enable_tag_filtering=True,
        num_retries=0,
    )
    embedder: Final = router_embedder(router, "embed", caller, ProxyLogging(UserApiKeyCache()))

    served: Final = {(await embedder(("note",)))[0] for _ in range(20)}

    assert served == {(1.0, 0.0)}, "the key excludes region:us whatever the hook does to tags"


_EMBED: Final = "memory-embed"
_MEMBER: Final = (
    LiteLLM_UserTable(user_id="user-1", teams=["t-1"]),
    LiteLLM_TeamMembership(user_id="user-1", team_id="t-1"),
)


@pytest.mark.parametrize(
    ("caller", "rows", "embedded"),
    (
        (UserAPIKeyAuth(api_key="key-ok", user_id="user-1", spend=0.5, max_budget=1.0), (), True),
        (UserAPIKeyAuth(api_key="key-spent", user_id="user-1", spend=2.0, max_budget=1.0), (), False),
        (
            UserAPIKeyAuth(api_key="key-team", user_id="user-1", team_id="t-1"),
            (LiteLLM_TeamTableCachedObj(team_id="t-1", models=[_EMBED], spend=2.0, max_budget=1.0), *_MEMBER),
            False,
        ),
        (
            UserAPIKeyAuth(api_key="key-team", user_id="user-1", team_id="t-1"),
            (LiteLLM_TeamTableCachedObj(team_id="t-1", models=[_EMBED], spend=0.5, max_budget=1.0), *_MEMBER),
            True,
        ),
        (
            UserAPIKeyAuth(api_key="key-traced", user_id="user-1", team_id="t-1"),
            (
                LiteLLM_TeamTableCachedObj(team_id="t-1", models=[_EMBED], metadata={"require_trace_id": True}),
                *_MEMBER,
            ),
            True,
        ),
        (UserAPIKeyAuth(api_key="key-other", user_id="user-1", models=["chat-only"]), (), False),
    ),
    ids=(
        "within-budget",
        "key-budget-spent",
        "team-budget-spent",
        "team-within-budget",
        "team-requires-trace-id",
        "model-not-allowed",
    ),
)
@pytest.mark.asyncio
async def test_memory_embeds_only_for_callers_the_embeddings_route_would_serve(
    proxy_auth_state: ProxyAuthState,
    monkeypatch: pytest.MonkeyPatch,
    caller: UserAPIKeyAuth,
    rows: tuple[LiteLLM_TeamTableCachedObj | LiteLLM_UserTable | LiteLLM_TeamMembership, ...],
    embedded: bool,
) -> None:
    from litellm.proxy.memory import scoped

    router: Final = Router(
        model_list=[
            {
                "model_name": _EMBED,
                "litellm_params": {"model": "openai/embed", "api_key": "placeholder", "input_cost_per_token": 0.001},
            }
        ]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    proxy_auth_state.seed(*rows)
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)

    store: Final = await scoped.store_for(caller.model_copy(update={"request_route": "/v1/memory"}))

    assert await embed("note", store.encode) == ((1.0,) if embedded else ())
    assert provider.await_count == (1 if embedded else 0)


@pytest.mark.parametrize(
    ("general_settings", "key_metadata", "team_metadata", "headers", "embedded"),
    (
        ({"enforce_user_param": True}, {}, {}, {}, True),
        ({}, {"required_customer_headers": ["x-customer-id"]}, {}, {"X-Customer-Id": "acme"}, True),
        ({}, {}, {"required_customer_headers": ["x-customer-id"]}, {"x-customer-id": "acme"}, True),
        ({"required_customer_headers": ["x-customer-id"]}, {}, {}, {"x-customer-id": "acme"}, True),
        ({}, {"required_customer_headers": ["x-customer-id"]}, {}, {}, False),
        ({}, {}, {"require_trace_id": True}, {"x-customer-id": "acme"}, True),
    ),
    ids=("user-param", "key-header", "team-header", "proxy-header", "header-missing", "team-trace"),
)
@pytest.mark.asyncio
async def test_memory_embeds_for_callers_whose_request_meets_the_embeddings_route_rules(
    proxy_auth_state: ProxyAuthState,
    monkeypatch: pytest.MonkeyPatch,
    general_settings: Mapping[str, object],
    key_metadata: Mapping[str, object],
    team_metadata: Mapping[str, object],
    headers: Mapping[str, str],
    embedded: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.memory import scoped

    router: Final = Router(
        model_list=[{"model_name": _EMBED, "litellm_params": {"model": "openai/embed", "api_key": "placeholder"}}]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    proxy_auth_state.seed(LiteLLM_TeamTableCachedObj(team_id="t-1", models=[_EMBED], metadata=team_metadata), *_MEMBER)
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)
    caller: Final = UserAPIKeyAuth(
        api_key="key-rules", user_id="user-1", team_id="t-1", metadata=key_metadata, request_route="/v1/memory"
    )

    store: Final = await scoped.store_for(caller, headers)

    assert await embed("note", store.encode) == ((1.0,) if embedded else ())


@pytest.mark.asyncio
async def test_memory_embeds_for_a_custom_auth_caller_whose_team_has_no_litellm_row(
    proxy_auth_state: ProxyAuthState, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.memory import scoped

    router: Final = Router(
        model_list=[{"model_name": _EMBED, "litellm_params": {"model": "openai/embed", "api_key": "placeholder"}}]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    stores: Final = install_rust_auth_stores(monkeypatch)
    # Custom auth vouches for the caller, and common checks stay off, as when `custom_auth_run_common_checks` is unset
    monkeypatch.setattr(proxy_server, "user_custom_auth", AsyncMock())
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)
    caller: Final = UserAPIKeyAuth(
        api_key="custom-auth-token", user_id="user-1", team_id="team-not-in-litellm", request_route="/v1/memory"
    )

    store: Final = await scoped.store_for(caller)

    assert await embed("note", store.encode) == (1.0,), "a team id LiteLLM has no row for must not drop the embedding"
    assert ("team-not-in-litellm", False) in stores.team.lookups, "the team was never looked up, so nothing was proven"


@pytest.mark.parametrize(
    ("general_settings", "headers"),
    (
        ({}, ()),
        ({"reject_clientside_metadata_tags": True}, (("x-litellm-tags", "billing"),)),
        ({}, (("x-litellm-customer-id", "spent-customer"),)),
        (
            {"required_customer_headers": ["x-customer-id"]},
            (("x-customer-id", "acme"), ("x-customer-id", "")),
        ),
    ),
    ids=("customer-sharing-the-user-id", "client-tags", "customer-header", "duplicate-header-ending-blank"),
)
@pytest.mark.asyncio
async def test_memory_embeds_whatever_else_the_memory_request_carries(
    proxy_auth_state: ProxyAuthState,
    monkeypatch: pytest.MonkeyPatch,
    general_settings: Mapping[str, object],
    headers: tuple[tuple[str, str], ...],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.memory import scoped

    router: Final = Router(
        model_list=[{"model_name": _EMBED, "litellm_params": {"model": "openai/embed", "api_key": "placeholder"}}]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    proxy_auth_state.seed(
        LiteLLM_TeamTableCachedObj(team_id="t-1", models=[_EMBED]),
        *_MEMBER,
        *(
            LiteLLM_EndUserTable(
                user_id=customer, blocked=False, spend=2.0, litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0)
            )
            for customer in ("user-1", "spent-customer")
        ),
    )
    monkeypatch.setattr(proxy_server, "general_settings", general_settings)
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)
    caller: Final = UserAPIKeyAuth(api_key="key-rules", user_id="user-1", team_id="t-1", request_route="/v1/memory")

    store: Final = await scoped.store_for(caller, Headers(raw=[(k.encode(), v.encode()) for k, v in headers]))

    assert await embed("note", store.encode) == (1.0,), f"{headers} kept the memory from being embedded"


@pytest.mark.asyncio
async def test_memory_embeddings_keep_the_callers_redaction_opt_in_but_not_the_opt_out(
    proxy_auth_state: ProxyAuthState, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.memory import scoped

    router: Final = Router(
        model_list=[{"model_name": _EMBED, "litellm_params": {"model": "openai/embed", "api_key": "placeholder"}}]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)
    caller: Final = UserAPIKeyAuth(api_key="key-redact", user_id="user-1", request_route="/v1/memory")
    headers: Final = {
        "X-LiteLLM-Enable-Message-Redaction": "true",
        "litellm-disable-message-redaction": "true",
        "authorization": "Bearer secret",
    }

    store: Final = await scoped.store_for(caller, headers)

    assert await embed("note", store.encode) == (1.0,)
    assert provider.await_args.kwargs["metadata"]["headers"] == {"x-litellm-enable-message-redaction": "true"}


@pytest.mark.parametrize(
    "headers",
    ({}, {"X-LiteLLM-Trace-Id": "trace-1"}, {"x-litellm-trace-id": ""}),
    ids=("no-trace", "caller-trace", "blank-trace"),
)
@pytest.mark.asyncio
async def test_memory_embeds_for_an_agent_whose_calls_require_a_trace(
    proxy_auth_state: ProxyAuthState, monkeypatch: pytest.MonkeyPatch, headers: Mapping[str, str]
) -> None:
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.auth import agent_permission_handler
    from litellm.proxy.memory import scoped

    router: Final = Router(
        model_list=[{"model_name": _EMBED, "litellm_params": {"model": "openai/embed", "api_key": "placeholder"}}]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    agent: Final = MagicMock(enabled=True, litellm_params={"require_trace_id_on_calls_by_agent": True})
    monkeypatch.setattr(agent_registry.global_agent_registry, "get_agent_by_id", lambda agent_id: agent)
    monkeypatch.setattr(
        agent_permission_handler, "verified_human_agent_grants", AsyncMock(return_value=frozenset({"agent-1"}))
    )
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)
    caller: Final = UserAPIKeyAuth(
        api_key="key-agent", user_id="user-1", agent_id="agent-1", request_route="/v1/memory"
    )
    caller.jwt_agent_id = "agent-1"

    store: Final = await scoped.store_for(caller, headers)

    assert await embed("note", store.encode) == (1.0,)


@pytest.mark.parametrize(
    ("allowed", "shared", "limits"),
    (
        (False, False, {"replacement": 1}),
        (True, False, {"replacement": 1}),
        (True, True, {_EMBED: 1}),
        (True, True, {_EMBED: 100, "replacement": 1}),
    ),
    ids=("denied", "separate", "shared", "stricter-alias"),
)
@pytest.mark.asyncio
async def test_memory_checks_the_model_selected_by_a_hook(
    proxy_auth_state: ProxyAuthState,
    monkeypatch: pytest.MonkeyPatch,
    allowed: bool,
    shared: bool,
    limits: Mapping[str, int],
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook
    from litellm.proxy.hooks.parallel_request_limiter_v3_native import native_parallel_request_limiter
    from litellm.proxy.memory import scoped
    from litellm.proxy.utils import hash_token

    class ReplaceModel(CustomLogger):
        async def async_pre_call_hook(self, data: Mapping[str, object], **kwargs: object) -> Mapping[str, object]:
            return {**data, "model": "replacement"}

    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/embed", "api_key": "placeholder"}}
            for name in (_EMBED, "replacement")
        ]
    )
    provider: Final = AsyncMock(return_value=MagicMock())
    provider.return_value.model_dump.return_value = {"data": [{"embedding": [1.0]}]}
    monkeypatch.setattr(router, "aembedding", provider)
    proxy_auth_state.serve(router)
    logging: Final = proxy_server.proxy_logging_obj
    limiter: Final = ParallelRequestLimiterHook(
        internal_usage_cache=logging.internal_usage_cache,
        time_provider=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        model_group_resolver=lambda name: _EMBED if shared and name == "replacement" else None,
    )
    monkeypatch.setitem(logging.proxy_hook_mapping, "parallel_request_limiter", limiter)
    monkeypatch.setattr(litellm, "callbacks", [ReplaceModel(), native_parallel_request_limiter(limiter)])
    monkeypatch.setattr(litellm, "beta_memory_features_enabled", True)
    monkeypatch.setattr(litellm, "memory_embedding_model", _EMBED)
    caller: Final = UserAPIKeyAuth(
        user_id="user-1",
        api_key=hash_token("memory-test"),
        models=[_EMBED, "replacement"] if allowed else [_EMBED],
        request_route="/v1/memory",
        metadata={"model_rpm_limit": limits},
    )
    store: Final = await scoped.store_for(caller)

    assert await embed("note", store.encode) == ((1.0,) if allowed else ())
    assert await embed("another", store.encode) == ()
    assert [call.kwargs["model"] for call in provider.await_args_list] == (["replacement"] if allowed else [])
