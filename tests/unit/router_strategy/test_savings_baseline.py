from math import isclose
from typing import Final

import pytest

from litellm.proxy.spend_tracking.savings import autorouter_savings_for_request
from litellm.router import Router
from litellm.router_api import RoutingContext
from litellm.router_strategy.savings_baseline import (
    Baseline,
    _models_in,
    _most_expensive,
    canonical_model,
    resolve_baseline,
)


@pytest.fixture
def parent() -> RoutingContext:
    return Router(
        model_list=[
            {"model_name": "cheap", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}},
            {"model_name": "top", "litellm_params": {"model": "anthropic/claude-opus-5"}},
            {"model_name": "pool", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}},
            {"model_name": "pool", "litellm_params": {"model": "anthropic/claude-opus-5"}},
        ]
    )._core_ctx


class TestCanonicalModel:
    def test_qualifies_a_bare_name_with_the_provider_that_owns_it(self):
        assert canonical_model("claude-opus-5") == "anthropic/claude-opus-5"

    def test_keeps_an_already_qualified_name_qualified(self):
        assert canonical_model("anthropic/claude-opus-5") == "anthropic/claude-opus-5"

    def test_honours_a_separately_declared_provider(self):
        assert canonical_model("claude-opus-5", "openai") == "openai/claude-opus-5"

    def test_returns_none_for_a_name_no_provider_claims(self):
        assert canonical_model("") is None

    @pytest.mark.parametrize(
        "model, provider, expected",
        [
            ("github_copilot/gpt-4o", None, "github_copilot/gpt-4o"),
            ("chatgpt/gpt-5", None, "chatgpt/gpt-5"),
            ("gpt-4o", "github_copilot", "github_copilot/gpt-4o"),
        ],
    )
    def test_never_resolves_a_provider_whose_lookup_authenticates(self, model, provider, expected, monkeypatch):
        """Resolving github_copilot or chatgpt runs their OAuth device flow, so the baseline must
        qualify these by string alone. A raising sentinel cannot prove the lookup was skipped,
        because canonical_model swallows resolver errors into None."""
        import litellm

        lookups: list = []

        def _record(*args, **kwargs):
            lookups.append((args, kwargs))
            raise RuntimeError("provider resolution must not run for an authenticating provider")

        monkeypatch.setattr(litellm, "get_llm_provider", _record)

        assert canonical_model(model, provider) == expected
        assert lookups == []


class TestModelsForGroup:
    def test_resolves_a_group_to_the_models_its_deployments_call(self, parent):
        assert [c.model for c in _models_in(parent, "cheap")] == ["anthropic/claude-haiku-4-5"]

    def test_returns_every_deployment_in_a_pooled_group(self, parent):
        assert sorted(c.model for c in _models_in(parent, "pool")) == [
            "anthropic/claude-haiku-4-5",
            "anthropic/claude-opus-5",
        ]

    def test_resolves_a_model_group_alias_to_the_deployments_it_routes_to(self):
        ctx: RoutingContext = Router(
            model_list=[
                {
                    "model_name": "top",
                    "litellm_params": {"model": "anthropic/claude-opus-5"},
                    "model_info": {"id": "top-1"},
                }
            ],
            model_group_alias={"big": "top", "hidden-big": {"model": "top", "hidden": True}},
        )._core_ctx
        assert [_models_in(ctx, name) for name in ("big", "hidden-big")] == [
            (Baseline("anthropic/claude-opus-5", "top-1"),)
        ] * 2

    def test_treats_an_unknown_group_as_a_model_name(self, parent):
        """A tier can point straight at a provider model rather than a configured group."""
        assert [c.model for c in _models_in(parent, "claude-opus-5")] == ["anthropic/claude-opus-5"]


class TestMostExpensive:
    """Ranking runs through the router, because what a deployment costs is the
    router's answer to give: it merges configured prices over the built-in map."""

    def test_picks_by_output_rate(self, parent):
        picked = _most_expensive(parent, [Baseline("anthropic/claude-haiku-4-5"), Baseline("anthropic/claude-opus-5")])
        assert picked.model == "anthropic/claude-opus-5"

    def test_ignores_models_with_no_per_token_price(self, parent):
        """A free model as baseline would report the whole real spend as a loss."""
        picked = _most_expensive(
            parent, [Baseline("not-a-real-model-anywhere"), Baseline("anthropic/claude-haiku-4-5")]
        )
        assert picked.model == "anthropic/claude-haiku-4-5"

    def test_returns_none_when_nothing_can_be_priced(self, parent):
        assert _most_expensive(parent, [Baseline("not-a-real-model-anywhere")]) is None

    def test_returns_none_for_an_empty_candidate_set(self, parent):
        assert _most_expensive(parent, []) is None


class TestResolveBaseline:
    def test_derives_the_priciest_candidate(self, parent):
        assert resolve_baseline(parent, ["cheap", "top"]).model == "anthropic/claude-opus-5"

    def test_never_raises_so_a_metric_cannot_fail_a_live_request(self):
        """Read on the routing path while decorating a request that is about to be
        served; a dashboard counterfactual must not be able to take routing down."""

        class Exploding:
            def registry(self):
                raise RuntimeError("router is mid-reload")

        assert resolve_baseline(Exploding(), ["anything"]) is None

    def test_an_empty_candidate_set_zeroes_the_driver_rather_than_inventing_one(self, parent):
        assert resolve_baseline(parent, []) is None


@pytest.mark.parametrize(
    ("strategy", "role", "prompt", "cause"),
    [
        ("adaptive", "user", "hi", "bandit"),
        ("quality", "user", "hi", "quality_tier"),
        ("quality", "user", "use-fast", "keyword"),
        ("quality", "system", "be brief", "default_fallback"),
    ],
)
async def test_standalone_router_savings_use_configured_deployment_prices(
    strategy: str, role: str, prompt: str, cause: str
) -> None:
    fast_input: Final = 0.000001
    fast_output: Final = 0.000002
    smart_input: Final = 0.00001
    smart_output: Final = 0.00002
    groups: Final = ["savings-fast", "savings-smart"]
    router: Final = Router(
        model_list=[
            {
                "model_name": "savings-auto",
                "litellm_params": {
                    "model": f"auto_router/{strategy}_router",
                    f"{strategy}_router_config": {
                        "available_models": groups,
                        **(
                            {"weights": {"quality": 0.0, "cost": 1.0}}
                            if strategy == "adaptive"
                            else {"default_model": "savings-fast"}
                        ),
                    },
                },
            },
            {
                "model_name": "savings-fast",
                "litellm_params": {"model": "openai/savings-fast"},
                "model_info": {
                    "id": "savings-fast-id",
                    "input_cost_per_token": fast_input,
                    "output_cost_per_token": fast_output,
                    "litellm_routing_preferences": {"quality_tier": 1, "keywords": ["use-fast"]},
                },
            },
            {
                "model_name": "savings-smart",
                "litellm_params": {"model": "openai/savings-smart"},
                "model_info": {
                    "id": "savings-smart-id",
                    "input_cost_per_token": smart_input,
                    "output_cost_per_token": smart_output,
                    "litellm_routing_preferences": {"quality_tier": 4},
                },
            },
        ]
    )

    result: Final = await RoutingContext(router).pre_routing_hook(
        model="savings-auto", request_kwargs={}, messages=[{"role": role, "content": prompt}]
    )

    assert result is not None and result.routing_decision is not None
    assert result.model == "savings-fast"
    assert result.routing_decision.get("cause") == cause
    savings: Final = autorouter_savings_for_request(
        model="savings-fast",
        custom_llm_provider="openai",
        routing_decision=result.routing_decision,
        usage_object={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        model_id="savings-fast-id",
        llm_router=lambda: router,
    )
    expected: Final = 9 * (smart_input - fast_input) + 3 * (smart_output - fast_output)
    assert savings is not None and isclose(savings, expected), (savings, expected)
    assert result.routing_decision.get("savings_baseline_model") == "openai/savings-smart"
    assert result.routing_decision.get("savings_baseline_deployment_id") == "savings-smart-id"


class TestDeploymentsPricedByBaseModel:
    """`litellm_params.model` is not always a model.

    On Azure it is the deployment name, which is absent from the cost map, so pricing it
    directly drops the candidate. If that candidate was the priciest, the baseline quietly
    becomes the second priciest and every saving is understated; if the whole pool is
    Azure, nothing prices and the driver reports zero with nothing at default log level
    saying why. `model_info.base_model` is what names the real model, which is the chain
    router.py already resolves pricing through.
    """

    @staticmethod
    def _router(*deployments: dict) -> RoutingContext:
        return Router(model_list=list(deployments))._core_ctx

    def test_model_info_base_model_is_preferred_over_the_deployment_name(self):
        router = self._router(
            {
                "model_name": "big",
                "litellm_params": {"model": "azure/my-gpt5-deployment"},
                "model_info": {"base_model": "azure/gpt-4.1"},
            },
        )
        assert [c.model for c in _models_in(router, "big")] == ["azure/gpt-4.1"]

    def test_litellm_params_base_model_is_the_other_accepted_spelling(self):
        router = self._router(
            {
                "model_name": "big",
                "litellm_params": {"model": "azure/my-gpt5-deployment", "base_model": "azure/gpt-4.1"},
            },
        )
        assert [c.model for c in _models_in(router, "big")] == ["azure/gpt-4.1"]

    def test_a_deployment_without_a_base_model_still_prices_by_its_model(self):
        router = self._router({"model_name": "big", "litellm_params": {"model": "anthropic/claude-opus-5"}})
        assert [c.model for c in _models_in(router, "big")] == ["anthropic/claude-opus-5"]

    def test_an_azure_deployment_can_win_the_priciest_candidate(self):
        """Without the base_model hop the Azure candidate never prices, so the cheaper
        model wins by default and the reported saving shrinks."""
        router = self._router(
            {"model_name": "cheap", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}},
            {
                "model_name": "big",
                "litellm_params": {"model": "azure/my-gpt5-deployment"},
                "model_info": {"base_model": "azure/gpt-4.1"},
            },
        )
        assert resolve_baseline(router, ["cheap", "big"]).model == "azure/gpt-4.1"

    def test_an_all_azure_pool_still_has_a_baseline(self):
        """Otherwise nothing prices, the driver is disabled and the card reads $0.00."""
        router = self._router(
            {
                "model_name": "big",
                "litellm_params": {"model": "azure/my-gpt5-deployment"},
                "model_info": {"base_model": "azure/gpt-4.1"},
            },
        )
        assert resolve_baseline(router, ["big"]).model == "azure/gpt-4.1"

    def test_a_bedrock_profile_base_model_without_prices_is_priced_as_the_served_model(self, monkeypatch):
        import litellm

        cheap = "anthropic.savings-cheap-served-test"
        big = "anthropic.savings-big-served-test"
        profile = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/savings-test"
        monkeypatch.setattr(
            litellm,
            "model_cost",
            {
                **litellm.model_cost,
                cheap: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.01,
                    "output_cost_per_token": 0.02,
                },
                big: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.03,
                    "output_cost_per_token": 0.04,
                },
            },
        )
        router = self._router(
            {"model_name": "by-arn", "litellm_params": {"model": f"bedrock/{profile}"}},
            {"model_name": "cheap", "litellm_params": {"model": f"bedrock/converse/{cheap}"}},
            {
                "model_name": "big",
                "litellm_params": {"model": f"bedrock/converse/{big}", "model_id": profile},
                "model_info": {"base_model": f"bedrock/{profile}"},
            },
        )
        assert resolve_baseline(router, ["cheap", "big"]).model == f"bedrock/converse/{big}"

    def test_a_bedrock_prefixed_profile_base_model_is_priced_at_its_profile_row(self, monkeypatch):
        import litellm

        cheap = "anthropic.savings-profile-cheap-test"
        served = "anthropic.savings-profile-served-test"
        profile = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/savings-row-test"
        monkeypatch.setattr(
            litellm,
            "model_cost",
            {
                **litellm.model_cost,
                cheap: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.01,
                    "output_cost_per_token": 0.02,
                },
                served: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.001,
                    "output_cost_per_token": 0.002,
                },
                profile: {
                    "litellm_provider": "bedrock",
                    "mode": "chat",
                    "input_cost_per_token": 0.05,
                    "output_cost_per_token": 0.06,
                },
            },
        )
        router = self._router(
            {"model_name": "cheap", "litellm_params": {"model": f"bedrock/converse/{cheap}"}},
            {
                "model_name": "profile",
                "litellm_params": {"model": f"bedrock/converse/{served}"},
                "model_info": {"base_model": f"bedrock/{profile}"},
            },
        )
        assert resolve_baseline(router, ["cheap", "profile"]).model == f"bedrock/{profile}"


class TestDeploymentPricingOverrides:
    """A deployment may not be charged the public rate for the model it names."""

    def test_a_configured_price_decides_the_baseline_not_the_public_rate(self):
        """A deployment configured far above its public rate is what the traffic would
        really have cost. Ranking on the public rate picks the wrong counterfactual and
        then prices it at a rate nobody pays."""
        router = Router(
            model_list=[
                {"model_name": "cheap", "litellm_params": {"model": "anthropic/claude-haiku-4-5"}},
                {"model_name": "top", "litellm_params": {"model": "anthropic/claude-opus-5"}},
            ]
        )
        assert resolve_baseline(router._core_ctx, ["cheap", "top"]).model == "anthropic/claude-opus-5"

        overridden = Router(
            model_list=[
                {
                    "model_name": "cheap",
                    "litellm_params": {
                        "model": "anthropic/claude-haiku-4-5",
                        "input_cost_per_token": 0.001,
                        "output_cost_per_token": 0.002,
                    },
                },
                {"model_name": "top", "litellm_params": {"model": "anthropic/claude-opus-5"}},
            ]
        )
        assert resolve_baseline(overridden._core_ctx, ["cheap", "top"]).model == "anthropic/claude-haiku-4-5"
