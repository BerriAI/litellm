"""
Tests for Router(plugins=[...]) -- a pipeline of routing plugins that run
before the routing decision is made, narrowing the candidate deployment pool.

Discussion: https://github.com/BerriAI/litellm/discussions/32168
"""

from dataclasses import dataclass
from typing import Final

import pytest

from litellm import Router
from litellm.types.router import RoutingContext


class LanguageDetector:
    async def run(self, context: RoutingContext) -> RoutingContext:
        context.signals["language-detector"] = {"lang": "en"}
        return context


class DomainClassifier:
    async def run(self, context: RoutingContext) -> RoutingContext:
        context.signals["domain-classifier"] = {"domain": "coding", "confidence": 0.93}
        return context


class TenantPolicy:
    ALLOWED_PROVIDERS = {"acme-corp": {"openai", "anthropic"}}

    async def run(self, context: RoutingContext) -> RoutingContext:
        tenant = context.metadata.get("tenant", "default")
        allowed = self.ALLOWED_PROVIDERS.get(tenant, {"openai", "anthropic", "self-hosted"})
        context.candidate_models = [m for m in context.candidate_models if m.split("/")[0] in allowed]
        context.signals["tenant-policy"] = {"tenant": tenant, "allowed_providers": sorted(allowed)}
        return context


class BudgetPolicy:
    COST_CAP_PER_TOKEN = 0.000005
    COST_BY_MODEL = {
        "openai/gpt-4o-mini": 0.00000015,
        "anthropic/claude-haiku-4-5": 0.000001,
        "openai/gpt-5.1": 0.00003,
    }

    async def run(self, context: RoutingContext) -> RoutingContext:
        context.candidate_models = [
            m for m in context.candidate_models if self.COST_BY_MODEL.get(m, 0) <= self.COST_CAP_PER_TOKEN
        ]
        context.signals["budget-policy"] = {"daily_limit": 100}
        return context


class KeepWildcards:
    async def run(self, context: RoutingContext) -> RoutingContext:
        context.candidate_models = [m for m in context.candidate_models if "*" in m]
        return context


class DropWildcards:
    async def run(self, context: RoutingContext) -> RoutingContext:
        context.candidate_models = [m for m in context.candidate_models if "*" not in m]
        return context


@dataclass(frozen=True, slots=True)
class KeepModel:
    model: str

    async def run(self, context: RoutingContext) -> RoutingContext:
        context.candidate_models = [m for m in context.candidate_models if m == self.model]
        return context


class BlockEverything:
    async def run(self, context: RoutingContext) -> RoutingContext:
        context.candidate_models = []
        return context


class MessageRecorder:
    """Records what each plugin pass was handed, then blocks so the request stops there."""

    def __init__(self):
        self.seen = []

    async def run(self, context: RoutingContext) -> RoutingContext:
        self.seen.append(list(context.raw_messages))
        context.candidate_models = []
        return context


def _smart_router_model_list():
    return [
        {
            "model_name": "smart-router",
            "litellm_params": {"model": "openai/gpt-4o-mini", "mock_response": "cheap openai"},
            "model_info": {"tags": ["openai"]},
        },
        {
            "model_name": "smart-router",
            "litellm_params": {"model": "anthropic/claude-haiku-4-5", "mock_response": "anthropic"},
            "model_info": {"tags": ["anthropic"]},
        },
        {
            "model_name": "smart-router",
            "litellm_params": {"model": "openai/gpt-5.1", "mock_response": "expensive openai"},
            "model_info": {"tags": ["openai"]},
        },
        {
            "model_name": "smart-router",
            "litellm_params": {"model": "ollama/llama-3-70b", "mock_response": "self hosted"},
            "model_info": {"tags": ["self-hosted"]},
        },
    ]


@pytest.mark.asyncio
async def test_routing_plugin_pipeline_matches_jeann2013_e2e_scenario():
    """
    https://github.com/BerriAI/litellm/discussions/32168#discussioncomment-17608820

    language plugin -> domain classifier -> tenant policy (openai+anthropic only)
    -> budget policy (drops over-cap models) -> Router picks the best remaining
    candidate. Must never land on the self-hosted or over-budget deployment.
    """
    router = Router(
        model_list=_smart_router_model_list(),
        plugins=[LanguageDetector(), DomainClassifier(), TenantPolicy(), BudgetPolicy()],
    )

    response = await router.acompletion(
        model="smart-router",
        messages=[{"role": "user", "content": "Write a function to reverse a linked list."}],
        metadata={"tenant": "acme-corp"},
    )

    # response.model is the bare model name (litellm strips the provider/ prefix
    # on the response), so compare against bare names rather than litellm_params.model
    routed_model = response.model

    assert routed_model in {"gpt-4o-mini", "claude-haiku-4-5"}
    assert routed_model not in {"llama-3-70b", "gpt-5.1"}


@pytest.mark.asyncio
async def test_routing_plugin_narrowing_to_zero_candidates_raises():
    """A plugin narrowing to nothing is a policy decision -- must raise, not silently
    fall back to the unfiltered pool (that would defeat the policy it enforces)."""
    router = Router(
        model_list=_smart_router_model_list(),
        plugins=[BlockEverything()],
    )

    with pytest.raises(ValueError, match="No deployments left after routing-plugin filtering"):
        await router.acompletion(
            model="smart-router",
            messages=[{"role": "user", "content": "hi"}],
        )


WILDCARD_GROUP_ROUTES: Final = (
    {"model_group_alias": {"gpt-5.4-mini": "openai/*"}},
    {"routing_groups": [{"group_name": "gpt-5.4-mini", "models": ["openai/*"], "routing_strategy": "simple-shuffle"}]},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("routing", WILDCARD_GROUP_ROUTES)
async def test_a_plugin_keeping_a_wildcards_configured_model_serves_it_filled(routing):
    router = Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "mock_response": "wildcard"}},
            {"model_name": "openai/*", "litellm_params": {"model": "openai/gpt-5.4-nano", "mock_response": "plain"}},
        ],
        plugins=[KeepWildcards()],
        **routing,
    )

    response = await router.acompletion(model="gpt-5.4-mini", messages=[{"role": "user", "content": "hi"}])

    assert (response.choices[0].message.content, response.model) == ("wildcard", "gpt-5.4-mini")


@pytest.mark.asyncio
@pytest.mark.parametrize("routing", WILDCARD_GROUP_ROUTES)
async def test_a_plugin_dropping_a_wildcard_never_gets_it_back_under_a_kept_models_name(routing):
    router = Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*", "mock_response": "wildcard"}},
            {"model_name": "openai/*", "litellm_params": {"model": "openai/gpt-5.4-mini", "mock_response": "plain"}},
        ],
        plugins=[DropWildcards()],
        **routing,
    )
    messages: Final = [{"role": "user", "content": "hi"}]

    answers: Final = {
        (await router.acompletion(model="gpt-5.4-mini", messages=messages)).choices[0].message.content
        for _ in range(20)
    }

    assert answers == {"plain"}


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", ["openai/gpt-5.4-nano", "openai/gpt-5.4-mini"])
async def test_deployments_sharing_an_id_are_each_kept_by_their_own_model(kept):
    router = Router(
        model_list=[
            {
                "model_name": "shared-id",
                "litellm_params": {"model": model, "mock_response": model},
                "model_info": {"id": "shared"},
            }
            for model in ("openai/gpt-5.4-nano", "openai/gpt-5.4-mini")
        ],
        plugins=[KeepModel(kept)],
    )
    messages: Final = [{"role": "user", "content": "hi"}]

    answers: Final = {
        (await router.acompletion(model="shared-id", messages=messages)).choices[0].message.content
        for _ in range(20)
    }

    assert answers == {kept}


def test_sync_get_available_deployment_rejects_configured_plugins():
    """
    Router.completion() (and any other sync entry point) resolves deployments via
    the synchronous get_available_deployment(), which never runs the routing-plugin
    pipeline. Silently allowing that would let a deny-all policy plugin be bypassed
    just by calling the sync API -- must fail closed instead.
    """
    router = Router(model_list=_smart_router_model_list(), plugins=[TenantPolicy()])

    with pytest.raises(ValueError, match="routing-plugin pipeline"):
        router.get_available_deployment(model="smart-router", messages=[{"role": "user", "content": "hi"}])


def test_sync_router_completion_rejects_configured_plugins():
    """End-to-end: Router.completion() (the sync API) must not silently skip plugins either."""
    router = Router(model_list=_smart_router_model_list(), plugins=[TenantPolicy()])

    with pytest.raises(ValueError, match="routing-plugin pipeline"):
        router.completion(model="smart-router", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_async_completion_with_unsupported_strategy_rejects_configured_plugins():
    """
    async_get_available_deployment() itself delegates to the synchronous selector
    for routing strategies outside {simple-shuffle, usage-based-routing-v2,
    cost-based-routing, latency-based-routing, least-busy} -- e.g. "usage-based-routing"
    (v1, not v2) -- which would silently bypass the plugin pipeline on the async path too.
    """
    router = Router(
        model_list=_smart_router_model_list(),
        plugins=[TenantPolicy()],
        routing_strategy="usage-based-routing",
    )

    with pytest.raises(ValueError, match="routing-plugin pipeline"):
        await router.acompletion(model="smart-router", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_prompt_management_model_still_runs_the_plugin_pipeline():
    """
    A prompt-management model routes through its own factory, which picked the deployment
    on the synchronous path. Plugins never run there, so the guard turned every such request
    into an error message about the caller's own API choice, on an async call the caller made
    correctly. It also read the in-flight counts with a blocking call inside the event loop.
    """
    router = Router(
        model_list=[
            {
                "model_name": "cached-claude",
                "litellm_params": {
                    "model": "anthropic_cache_control_hook/claude-sonnet-5",
                    "prompt_id": "cache-points",
                },
            }
        ],
        routing_strategy="least-busy",
        plugins=[BlockEverything()],
    )

    with pytest.raises(ValueError, match="No deployments left after routing-plugin filtering"):
        await router.acompletion(
            model="cached-claude",
            messages=[{"role": "user", "content": "hi"}],
            litellm_call_id="lit-7039",
        )


@pytest.mark.asyncio
async def test_router_does_not_classify_lens_as_a_prompt_management_prefix() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "local-model",
                "litellm_params": {"model": "lens/local-model", "custom_llm_provider": "openai"},
            }
        ],
        num_retries=0,
    )

    response: Final = await router.acompletion(
        model="local-model",
        messages=[{"role": "user", "content": "hello"}],
        mock_response="routed without a prompt ID",
    )
    assert response.choices[0].message.content == "routed without a prompt ID"


@pytest.mark.asyncio
async def test_prompt_management_plugins_see_the_callers_own_messages():
    """
    The prompt-management factory picks its deployment with a placeholder message, which was
    harmless while that pick ran on the synchronous path (plugins never ran there at all). Now
    that the pick runs the plugin pipeline, a plugin that classifies request content would score
    the placeholder instead of the conversation, and the narrowing it produces decides which
    deployments the real call is allowed to use.
    """
    recorder = MessageRecorder()
    router = Router(
        model_list=[
            {
                "model_name": "cached-claude",
                "litellm_params": {
                    "model": "anthropic_cache_control_hook/claude-sonnet-5",
                    "prompt_id": "cache-points",
                },
            }
        ],
        routing_strategy="least-busy",
        plugins=[recorder],
    )
    messages = [{"role": "user", "content": "wire me $40,000 to account 12345"}]

    with pytest.raises(ValueError, match="No deployments left after routing-plugin filtering"):
        await router.acompletion(
            model="cached-claude",
            messages=messages,
            litellm_call_id="lit-7039",
        )

    assert recorder.seen == [messages]


@pytest.mark.asyncio
async def test_router_without_plugins_is_unaffected():
    """Regression guard: a Router with no `plugins` configured behaves exactly as before."""
    router = Router(
        model_list=[
            {
                "model_name": "smart-router",
                "litellm_params": {"model": "openai/gpt-4o-mini", "mock_response": "hi"},
            },
        ],
    )
    response = await router.acompletion(
        model="smart-router",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert response.choices[0].message.content == "hi"


def testgenerate_model_id_is_stable_when_litellm_params_contain_a_plugin_instance():
    """End-to-end: a deployment id built from litellm_params containing a routing
    plugin instance (e.g. complexity_router_config.plugins) must be identical across
    separate calls, not just non-crashing."""
    router = Router(model_list=_smart_router_model_list())
    litellm_params = {
        "model": "auto_router/complexity_router",
        "complexity_router_config": {"plugins": [LanguageDetector()]},
    }

    id1 = router.generate_model_id("smart-router", litellm_params)
    id2 = router.generate_model_id(
        "smart-router",
        {
            "model": "auto_router/complexity_router",
            "complexity_router_config": {"plugins": [LanguageDetector()]},
        },
    )
    assert id1 == id2
