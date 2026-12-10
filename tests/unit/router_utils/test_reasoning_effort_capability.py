from typing import Final

import pytest

import litellm
from litellm.router_utils.reasoning_effort_capability import (
    deployment_is_catalog_mapped,
    intersect_supported_reasoning_efforts,
    nearest_declared_reasoning_effort,
    resolve_supported_reasoning_efforts,
)


class TestDeploymentIsCatalogMapped:
    def test_a_mode_the_catalog_supplied_marks_the_deployment_mapped(self):
        assert deployment_is_catalog_mapped({"mode": "chat"}, {}) is True

    def test_a_deployment_the_catalog_never_described_is_not_mapped(self):
        assert deployment_is_catalog_mapped(None, {}) is False
        assert deployment_is_catalog_mapped({"max_input_tokens": 200000}, {}) is False

    def test_a_mode_the_operator_wrote_does_not_make_the_deployment_mapped(self):
        # Every deployment is registered in the cost map under its own id, so an operator-written
        # mode reads back identically to one the catalog supplied and would otherwise let an
        # off-map deployment empty the levels its mapped siblings agree on.
        assert deployment_is_catalog_mapped({"mode": "chat"}, {"mode": "chat", "id": "abc"}) is False


class TestProvenanceSeparatesUnknownFromNonReasoning:
    def test_an_off_map_deployment_resolves_to_unknown(self):
        # get_model_info answers supports_reasoning None both for a deployment the map never
        # described and for a mapped non-reasoning model, so reading an unset flag as () would let
        # one custom deployment empty every level its mapped siblings agree on.
        assert resolve_supported_reasoning_efforts({}, deployment_is_mapped=False) is None
        assert resolve_supported_reasoning_efforts({"supports_reasoning": None}, deployment_is_mapped=False) is None

    def test_a_mapped_deployment_the_map_calls_non_reasoning_supports_no_efforts(self):
        assert resolve_supported_reasoning_efforts({}, deployment_is_mapped=True) == ()
        assert resolve_supported_reasoning_efforts({"supports_reasoning": None}, deployment_is_mapped=True) == ()

    def test_an_explicit_false_supports_no_efforts_off_the_map_too(self):
        # The operator's own escape hatch: saying so on an off-map deployment must still empty the
        # group, since nothing else can tell the resolver that model takes no effort level.
        assert resolve_supported_reasoning_efforts({"supports_reasoning": False}, deployment_is_mapped=False) == ()


class TestResolveSupportedReasoningEfforts:
    def test_a_reasoning_model_with_no_flags_at_all_resolves_to_unknown(self):
        # Most of the map's reasoning entries carry no effort flag, and the o1, o3-mini, o4-mini, xai
        # and bedrock nova entries among them accept neither none nor minimal, so composing a set out
        # of the opt-out defaults alone would advertise levels those providers reject.
        assert resolve_supported_reasoning_efforts({"supports_reasoning": True}, deployment_is_mapped=True) is None

    def test_explicit_false_removes_an_opt_out_level(self):
        # The gpt-5.5-pro shape from the model map: only medium/high/xhigh are accepted upstream.
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "supports_none_reasoning_effort": False,
                "supports_minimal_reasoning_effort": False,
                "supports_low_reasoning_effort": False,
                "supports_xhigh_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("medium", "high", "xhigh")

    def test_explicit_true_adds_the_opt_in_levels(self):
        # The claude-opus shape: xhigh and max explicitly true, everything else absent.
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "supports_xhigh_reasoning_effort": True,
                "supports_max_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("none", "minimal", "low", "medium", "high", "xhigh", "max")

    def test_opt_in_flag_set_false_stays_excluded(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "supports_minimal_reasoning_effort": True,
                "supports_xhigh_reasoning_effort": False,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("none", "minimal", "low", "medium", "high")

    def test_per_level_flag_without_supports_reasoning_treats_as_implicit_true(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_minimal_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("none", "minimal", "low", "medium", "high")

    def test_explicit_supports_reasoning_false_wins_over_per_level_flags(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": False,
                "supports_minimal_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ()


class TestBareModelNameFallback:
    def test_a_prefixed_entry_inherits_the_flags_of_its_unprefixed_twin(self):
        """azure/gpt-5-mini carries no effort flag while gpt-5-mini carries three, and the request
        path resolves capability flags through that same twin (#20885). Reading only the prefixed
        entry would answer unknown for a model the map fully describes."""
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model="gpt-5-mini", custom_llm_provider="azure"))

        assert resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True) == (
            "minimal",
            "low",
            "medium",
            "high",
        )

    def test_the_prefixed_entry_wins_over_its_twin_per_flag(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "litellm_provider": "azure",
                "key": "azure/gpt-5-mini",
                "supports_xhigh_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("minimal", "low", "medium", "high", "xhigh")


class TestNoneLevelPolarity:
    def test_none_stays_opt_out_off_azure(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "litellm_provider": "openai",
                "key": "openai/some-reasoner",
                "supports_max_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved is not None and "none" in resolved

    def test_none_stays_opt_out_on_an_azure_model_outside_the_gpt_5_family(self):
        """AzureOpenAIGPT5Config is selected by is_model_gpt_5_model, so an azure o-series or
        anthropic deployment never reaches the gate that refuses none unless its row turns none off."""
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "litellm_provider": "azure",
                "key": "azure/o-series-deployment",
                "supports_max_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved is not None and "none" in resolved

    def test_azure_gpt_5_without_the_flag_does_not_advertise_none(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "litellm_provider": "azure",
                "key": "azure/gpt-5-turbo",
                "supports_minimal_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("minimal", "low", "medium", "high")

    def test_azure_gpt_5_with_the_flag_advertises_none(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "litellm_provider": "azure",
                "key": "azure/gpt-5-turbo",
                "supports_none_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved is not None and "none" in resolved

    def test_an_always_thinking_model_advertises_none_only_with_between_tools_thinking(self):
        always_thinking: Final = {
            "supports_reasoning": True,
            "litellm_provider": "anthropic",
            "key": "claude-opus-5-5",
            "thinking_always_on": True,
            "supports_xhigh_reasoning_effort": True,
            "supports_max_reasoning_effort": True,
        }
        refused: Final = resolve_supported_reasoning_efforts(always_thinking, deployment_is_mapped=True)
        accepted: Final = resolve_supported_reasoning_efforts(
            {**always_thinking, "supports_between_tools_thinking": True}, deployment_is_mapped=True
        )
        assert refused is not None and "none" not in refused
        assert accepted is not None and "none" in accepted

    @pytest.mark.parametrize(
        ("provider", "model_key"),
        [("kyma", "kyma/claude-fable-5"), ("github_copilot", "github_copilot/claude-fable-5")],
    )
    def test_a_provider_that_takes_reasoning_effort_as_is_keeps_none_on_an_always_thinking_model(
        self, provider, model_key
    ):
        gateway_row: Final = {
            "supports_reasoning": True,
            "litellm_provider": provider,
            "key": model_key,
            "thinking_always_on": True,
        }
        resolved: Final = resolve_supported_reasoning_efforts(gateway_row, deployment_is_mapped=True)
        assert resolved is not None and "none" in resolved

    @pytest.mark.parametrize(
        "model_key",
        ["azure/gpt-5", "azure/gpt-5-mini", "azure/gpt-5-nano", "azure/gpt-5.2", "azure/gpt-5.6"],
    )
    def test_azure_advertisement_matches_the_azure_request_gate(self, model_key):
        """AzureOpenAIGPT5Config raises UnsupportedParamsError on reasoning_effort='none' for models
        it does not flag, so advertising the level there would offer routing a 400."""
        from litellm.llms.azure.chat.gpt_5_transformation import AzureOpenAIGPT5Config
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model=model_key.split("/", 1)[1], custom_llm_provider="azure"))
        resolved = resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True)

        assert resolved is not None
        gate_accepts_none = AzureOpenAIGPT5Config.supports_reasoning_effort_level(model_key, "none")
        assert ("none" in resolved) is gate_accepts_none


class TestClaudeOnGoogleCloud:
    def test_it_advertises_the_reasoning_efforts_first_party_claude_does(self, local_model_cost_map: None):
        from litellm.utils import get_model_info_helper

        route_models: Final = tuple(
            key.split("/", 1)[1]
            for key, row in litellm.model_cost.items()
            if row.get("litellm_provider") == "anthropic_google_cloud"
        )
        shared_models: Final = tuple(
            model for model in route_models if litellm.model_cost.get(model, {}).get("litellm_provider") == "anthropic"
        )

        def efforts(model: str, provider: str) -> tuple[str, ...] | None:
            return resolve_supported_reasoning_efforts(
                dict(get_model_info_helper(model=model, custom_llm_provider=provider)), deployment_is_mapped=True
            )

        assert shared_models
        assert {model: efforts(model, "anthropic_google_cloud") for model in shared_models} == {
            model: efforts(model, "anthropic") for model in shared_models
        }


class TestIntersectSupportedReasoningEfforts:
    def test_unknown_never_narrows(self):
        assert intersect_supported_reasoning_efforts(["medium", "high"], None) == ("medium", "high")
        assert intersect_supported_reasoning_efforts(None, ["medium", "high"]) == ("medium", "high")
        assert intersect_supported_reasoning_efforts(None, None) is None

    def test_intersection_keeps_canonical_order(self):
        assert intersect_supported_reasoning_efforts(
            ["max", "high", "medium", "xhigh"], ["xhigh", "medium", "minimal"]
        ) == ("medium", "xhigh")

    def test_disjoint_sets_intersect_to_empty(self):
        assert intersect_supported_reasoning_efforts(["max"], ["minimal"]) == ()


class TestDeclaredEffortList:
    """reasoning_effort_levels is what the catalog DECLARES per deployment;
    ModelGroupInfo.supported_reasoning_efforts is what a group COMPUTED. test_router.py pins that
    the computed one is never seeded from model_info, so the two names must stay apart."""

    def test_a_declared_list_answers_where_no_flag_could(self):
        """No flag can drop medium, so before this key the entry could only stay silent or
        over-advertise a level the model does not document."""
        resolved = resolve_supported_reasoning_efforts(
            {"supports_reasoning": True, "reasoning_effort_levels": ["low", "high", "max"]},
            deployment_is_mapped=True,
        )
        assert resolved == ("low", "high", "max")

    def test_a_declared_list_wins_whole_over_the_flags(self):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "reasoning_effort_levels": ["low", "high", "max"],
                "supports_none_reasoning_effort": True,
                "supports_minimal_reasoning_effort": True,
                "supports_xhigh_reasoning_effort": True,
                "supports_max_reasoning_effort": False,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("low", "high", "max")

    def test_a_declaration_is_reordered_into_the_advertisement_order(self):
        resolved = resolve_supported_reasoning_efforts(
            {"supports_reasoning": True, "reasoning_effort_levels": ["max", "low", "high"]},
            deployment_is_mapped=True,
        )
        assert resolved == ("low", "high", "max")

    def test_a_declared_empty_list_empties_the_group(self):
        assert (
            resolve_supported_reasoning_efforts(
                {"supports_reasoning": True, "reasoning_effort_levels": []},
                deployment_is_mapped=True,
            )
            == ()
        )

    @pytest.mark.parametrize("declared", [["low", "bogus"], ["bogus"], ["low", 7, None]])
    def test_an_unknown_level_is_dropped_rather_than_raised(self, declared):
        """A config.yaml model_info block bypasses the map's enum schema, and one mistyped level
        must not fail every sibling on the proxy."""
        resolved = resolve_supported_reasoning_efforts(
            {"supports_reasoning": True, "reasoning_effort_levels": declared},
            deployment_is_mapped=True,
        )
        assert resolved == tuple(effort for effort in ("low",) if effort in declared)

    @pytest.mark.parametrize("malformed", ["low,high,max", {"low": True}, 3, True])
    def test_a_malformed_declaration_falls_through_to_the_flags(self, malformed):
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "reasoning_effort_levels": malformed,
                "supports_max_reasoning_effort": True,
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("none", "minimal", "low", "medium", "high", "max")

    def test_a_model_the_map_calls_non_reasoning_ignores_its_declaration(self):
        assert (
            resolve_supported_reasoning_efforts(
                {"supports_reasoning": False, "reasoning_effort_levels": ["low", "high", "max"]},
                deployment_is_mapped=True,
            )
            == ()
        )

    def test_a_declaration_is_read_through_the_bare_twin(self, monkeypatch):
        monkeypatch.setitem(
            litellm.model_cost,
            "some-declared-reasoner",
            {"supports_reasoning": True, "reasoning_effort_levels": ["low", "max"]},
        )
        resolved = resolve_supported_reasoning_efforts(
            {
                "supports_reasoning": True,
                "litellm_provider": "openai",
                "key": "openai/some-declared-reasoner",
            },
            deployment_is_mapped=True,
        )
        assert resolved == ("low", "max")


KIMI_K3_PASSTHROUGH_KEYS = (
    "moonshot/kimi-k3",
    "together_ai/moonshotai/Kimi-K3",
    "fireworks_ai/kimi-k3",
    "fireworks_ai/kimi-k3-fast",
    "fireworks_ai/kimi-k3-us",
    "fireworks_ai/accounts/fireworks/models/kimi-k3",
    "fireworks_ai/accounts/fireworks/routers/kimi-k3-fast",
    "fireworks_ai/accounts/fireworks/routers/kimi-k3-us",
)
KIMI_K3_PERPLEXITY_KEY = "perplexity/perplexity/kimi-k3"


class TestKimiK3AdvertisesItsDocumentedLevels:
    @pytest.mark.parametrize("model_key", KIMI_K3_PASSTHROUGH_KEYS)
    def test_a_passthrough_entry_advertises_the_models_own_levels(self, local_model_cost_map, model_key):
        """platform.kimi.ai documents exactly low, high and max, and these providers forward the
        level unchanged. Undeclared, each entry resolves to unknown and the dashboard falls back to
        a capability-blind list that omits max."""
        entry = dict(litellm.model_cost[model_key], key=model_key)

        assert resolve_supported_reasoning_efforts(entry, deployment_is_mapped=True) == ("low", "high", "max")

    def test_the_foundry_entry_advertises_every_level_foundry_takes(self, local_model_cost_map):
        """Foundry's Kimi K3 answered 200 for every level from none to max on a live deployment,
        checked on 2026-11-14 for PR #51747, so its row declares all seven."""
        entry = dict(litellm.model_cost["azure_ai/FW-Kimi-K3"], key="azure_ai/FW-Kimi-K3")

        assert resolve_supported_reasoning_efforts(entry, deployment_is_mapped=True) == (
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    def test_the_perplexity_entry_advertises_the_wider_set_it_maps_down(self, local_model_cost_map):
        """Perplexity's Agent API takes a six-value enum and maps it down internally, so this
        deployment is legitimately wider than a passthrough. One blanket list could not say both."""
        entry = dict(litellm.model_cost[KIMI_K3_PERPLEXITY_KEY], key=KIMI_K3_PERPLEXITY_KEY)

        assert resolve_supported_reasoning_efforts(entry, deployment_is_mapped=True) == (
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    @pytest.mark.parametrize("model, provider", [("kimi-k3", "moonshot"), ("kimi-k3", "fireworks_ai")])
    def test_the_declaration_survives_model_info_hydration(self, local_model_cost_map, model, provider):
        """The hydration line is the load-bearing seam: without it the key the map carries never
        reaches the resolver and reads as absent everywhere downstream."""
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model=model, custom_llm_provider=provider))

        assert model_info["reasoning_effort_levels"] == ["low", "high", "max"]
        assert resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True) == ("low", "high", "max")

    def test_a_kimi_k3_deployment_now_narrows_a_mixed_group(self, local_model_cost_map):
        """kimi used to contribute unknown, which never narrows, so the group advertised whatever
        its other deployments agreed on."""
        kimi = resolve_supported_reasoning_efforts(
            dict(litellm.model_cost["fireworks_ai/kimi-k3"], key="fireworks_ai/kimi-k3"),
            deployment_is_mapped=True,
        )

        assert intersect_supported_reasoning_efforts(("none", "minimal", "low", "medium", "high", "xhigh"), kimi) == (
            "low",
            "high",
        )


class TestGpt6AstraAdvertisesItsDocumentedLevels:
    def test_the_entry_advertises_low_through_max_without_none(self, local_model_cost_map):
        """OpenAI documents low, medium, high, xhigh and max for gpt-6-astra. Unlike gpt-5.6-sol it
        does not take none, so a group must not offer none and must offer max."""
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model="gpt-6-astra", custom_llm_provider="openai"))

        assert resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True) == (
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )

    @pytest.mark.parametrize(
        "model,custom_llm_provider",
        [
            ("azure/gpt-6-astra", "azure"),
            ("azure/us/gpt-6-astra", "azure"),
            ("azure/eu/gpt-6-astra", "azure"),
            ("azure_ai/gpt-6-astra", "azure_ai"),
        ],
    )
    def test_an_azure_hosted_deployment_advertises_the_levels_both_its_routes_accept(
        self, local_model_cost_map, model, custom_llm_provider
    ):
        """Verified live on 2026-10-01 against a Foundry gpt-6-astra deployment (model
        gpt-6-astra-2026-09-03): none returns 400 unsupported_value on chat and on Responses, naming
        low, medium, high and xhigh as the levels it takes; Responses also honors max with reasoning
        tokens billed while chat refuses it, as OpenAI's chat does. The flag is route-blind, so the
        row keeps max off and the advertised set stops at the level every route accepts.
        Earlier evidence (2026-09-05, commit e79f3ec5205) had none accepted on chat; the deployment
        no longer behaves that way."""
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider))

        assert resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True) == (
            "low",
            "medium",
            "high",
            "xhigh",
        )


class TestGpt6SolAndLunaAdvertiseNoneThroughMax:
    @pytest.mark.parametrize("model", ["gpt-6-sol", "gpt-6-luna"])
    def test_the_entry_advertises_none_through_max(self, local_model_cost_map, model):
        """OpenAI documents none, low, medium (default), high, xhigh and max for both. Unlike
        gpt-6-astra they take none."""
        from litellm.utils import get_model_info_helper

        model_info = dict(get_model_info_helper(model=model, custom_llm_provider="openai"))

        assert resolve_supported_reasoning_efforts(model_info, deployment_is_mapped=True) == (
            "none",
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        )


class TestNearestDeclaredReasoningEffort:
    def test_a_declared_level_is_kept(self):
        assert nearest_declared_reasoning_effort("high", ("none", "high")) == "high"
        assert nearest_declared_reasoning_effort("none", ("none", "high")) == "none"

    def test_an_undeclared_level_rounds_up_to_the_next_declared_one(self):
        assert nearest_declared_reasoning_effort("medium", ("none", "high")) == "high"
        assert nearest_declared_reasoning_effort("minimal", ("low", "high", "max")) == "low"
        assert nearest_declared_reasoning_effort("xhigh", ("low", "high", "max")) == "max"

    def test_none_is_a_switch_that_is_never_rounded_in_either_direction(self):
        assert nearest_declared_reasoning_effort("none", ("low", "high", "max")) == "none"
        assert nearest_declared_reasoning_effort("medium", ("none",)) == "medium"

    def test_a_level_above_the_ceiling_takes_the_strongest_declared_one(self):
        assert nearest_declared_reasoning_effort("max", ("none", "high")) == "high"
        assert nearest_declared_reasoning_effort("xhigh", ("none", "low", "medium", "high")) == "high"

    def test_a_level_outside_the_strength_order_is_left_for_upstream(self):
        assert nearest_declared_reasoning_effort("turbo", ("none", "high")) == "turbo"
        assert nearest_declared_reasoning_effort("medium", ()) == "medium"


class TestAzureGpt6SolAndLunaAdvertiseTheOpenAiLevels:
    @pytest.mark.parametrize(
        "model,custom_llm_provider",
        [
            ("azure/gpt-6-sol", "azure"),
            ("azure/gpt-6-luna", "azure"),
            ("azure/eu/gpt-6-sol", "azure"),
            ("azure/eu/gpt-6-luna", "azure"),
            ("azure_ai/gpt-6-sol", "azure_ai"),
            ("azure_ai/gpt-6-luna", "azure_ai"),
        ],
    )
    def test_the_azure_entry_advertises_the_same_levels_as_openai(
        self, local_model_cost_map, model, custom_llm_provider
    ):
        """The Foundry deployments of sol and luna take the same effort set OpenAI documents for
        the direct API, so the resolved levels must match the OpenAI-direct entry."""
        from litellm.utils import get_model_info_helper

        azure_info = dict(get_model_info_helper(model=model, custom_llm_provider=custom_llm_provider))
        openai_info = dict(get_model_info_helper(model=model.rsplit("/", 1)[1], custom_llm_provider="openai"))

        assert resolve_supported_reasoning_efforts(
            azure_info, deployment_is_mapped=True
        ) == resolve_supported_reasoning_efforts(openai_info, deployment_is_mapped=True)
