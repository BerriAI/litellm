from types import SimpleNamespace
from typing import Final, cast

import pytest
from pydantic import JsonValue

from litellm.proxy.management_endpoints.tpm_allocation_endpoints import (
    _GroupUsageRow,
    _KeyDbRow,
    _KeyUsageRow,
    _RouterTopology,
    _TeamDbRow,
    _build_keys_by_group,
    _build_model_group_entry,
    _build_teams_by_group,
    _extract_key_tpm_limits,
    _extract_positive_int_limits,
    _extract_router_topology,
    _index_429_counts,
    _index_group_usage,
    _index_key_usage,
    _Key429Row,
    _resolve_model_group,
    _round_pct,
)
from litellm.router import Router


def test_extract_positive_int_limits_filters_booleans_zero_and_negatives() -> None:
    raw: Final[dict[str, JsonValue]] = {
        "gpt-4o": 1000,
        "gpt-4o-float": 250.9,
        "zero-model": 0,
        "neg-model": -50,
        "bool-true": True,
        "str-val": "500",
        "none-val": None,
    }
    assert _extract_positive_int_limits(raw) == {"gpt-4o": 1000, "gpt-4o-float": 250}
    assert _extract_positive_int_limits("not-a-dict") == {}
    assert _extract_positive_int_limits(None) == {}


def test_extract_key_tpm_limits_prefers_metadata_over_model_max_budget() -> None:
    metadata: Final[dict[str, JsonValue]] = {"model_tpm_limit": {"gpt-4o": 5000}}
    model_max_budget: Final[dict[str, JsonValue]] = {"gpt-4o": {"tpm_limit": 2000}}

    limits, source = _extract_key_tpm_limits(metadata, model_max_budget)
    assert limits == {"gpt-4o": 5000}
    assert source == "key_metadata"

    budget_limits, budget_source = _extract_key_tpm_limits({}, model_max_budget)
    assert budget_limits == {"gpt-4o": 2000}
    assert budget_source == "key_model_max_budget"

    empty_limits, empty_source = _extract_key_tpm_limits(None, None)
    assert empty_limits == {}
    assert empty_source == "key_metadata"


def test_resolve_model_group_maps_deployment_ids_and_aliases_with_notes() -> None:
    dep_map: Final = {"dep-east-1": "gpt-4o"}
    alias_map: Final = {"fast-chat": "gpt-4o"}

    dep_group, dep_note = _resolve_model_group("dep-east-1", dep_map, alias_map)
    assert dep_group == "gpt-4o"
    assert dep_note is not None and "dep-east-1" in dep_note and "gpt-4o" in dep_note

    alias_group, alias_note = _resolve_model_group("fast-chat", dep_map, alias_map)
    assert alias_group == "gpt-4o"
    assert alias_note is not None and "separate bucket" in alias_note

    direct_group, direct_note = _resolve_model_group("gpt-4o", dep_map, alias_map)
    assert direct_group == "gpt-4o"
    assert direct_note is None


def test_extract_router_topology_groups_deployments_aliases_and_fallbacks() -> None:
    fake_registry: Final = SimpleNamespace(
        deployments=lambda: [
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": "dep-1"},
            },
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "azure/gpt-4o", "custom_llm_provider": "azure"},
                "model_info": {"id": "dep-2"},
            },
        ],
        aliases=lambda: {"chat-prod": "gpt-4o"},
    )
    fake_settings: Final = SimpleNamespace(
        fallbacks=[{"gpt-4o": ["claude-3-5-sonnet"]}],
        context_window_fallbacks=[{"gpt-4o": ["gemini-1.5-pro"]}],
        content_policy_fallbacks=[],
    )
    fake_router: Final = SimpleNamespace(
        registry=lambda: fake_registry,
        settings=lambda: fake_settings,
    )
    topology: Final = _extract_router_topology(cast(Router, fake_router))  # cast-ok: unit double for router fields
    assert len(topology.deployments_by_group["gpt-4o"]) == 2
    assert topology.deployment_id_to_group == {"dep-1": "gpt-4o", "dep-2": "gpt-4o"}
    assert topology.alias_to_group == {"chat-prod": "gpt-4o"}
    assert len(topology.aliases_by_group["gpt-4o"]) == 1
    assert topology.aliases_by_group["gpt-4o"][0].alias == "chat-prod"
    fb_targets: Final = {(fb.target_model_group, fb.fallback_type) for fb in topology.fallbacks_by_group["gpt-4o"]}
    assert fb_targets == {("claude-3-5-sonnet", "general"), ("gemini-1.5-pro", "context_window")}

    empty: Final = _extract_router_topology(None)
    assert empty.deployments_by_group == {}


def test_round_pct_handles_zero_and_positive_denominators() -> None:
    assert _round_pct(50.0, 0.0) == 0.0
    assert _round_pct(50.0, -10.0) == 0.0
    assert _round_pct(1.0, 3.0) == pytest.approx(33.33)


def test_build_keys_teams_and_model_group_entry_computes_utilization_and_ratios() -> None:
    topology: Final = _RouterTopology(
        deployments_by_group={},
        deployment_id_to_group={"dep-1": "gpt-4o"},
        alias_to_group={},
        aliases_by_group={},
        fallbacks_by_group={},
    )
    key_usage: Final = _index_key_usage(
        (
            _KeyUsageRow(
                api_key="k-busy",
                raw_model="gpt-4o",
                peak_tpm=800.0,
                median_tpm=400.0,
                avg_tpm=500.0,
                total_tokens=2000,
                active_minutes=4,
            ),
            _KeyUsageRow(
                api_key="k-busy",
                raw_model="dep-1",
                peak_tpm=900.0,
                median_tpm=300.0,
                avg_tpm=600.0,
                total_tokens=600,
                active_minutes=1,
            ),
            _KeyUsageRow(
                api_key="k-idle",
                raw_model="gpt-4o",
                peak_tpm=100.0,
                median_tpm=50.0,
                avg_tpm=75.0,
                total_tokens=150,
                active_minutes=2,
            ),
        ),
        topology,
    )
    group_usage: Final = _index_group_usage(
        (_GroupUsageRow(raw_model="gpt-4o", peak_tpm=950.0, median_tpm=450.0),),
        topology,
    )
    counts_429: Final = _index_429_counts(
        (_Key429Row(api_key="k-busy", raw_model="dep-1", rate_limit_429_count=3),),
        topology,
    )
    keys_by_group: Final = _build_keys_by_group(
        (
            _KeyDbRow(
                token="k-idle",
                key_alias="idle",
                team_id="t1",
                metadata={"model_tpm_limit": {"gpt-4o": 1000}},
            ),
            _KeyDbRow(
                token="k-busy",
                key_alias="busy",
                team_id="t1",
                metadata={"model_tpm_limit": {"dep-1": 1000}},
            ),
        ),
        {"t1": "Core Team"},
        key_usage,
        counts_429,
        topology,
        underutilized_threshold_pct=20.0,
    )
    teams_by_group: Final = _build_teams_by_group(
        (_TeamDbRow(team_id="t1", team_alias="Core Team", metadata={"model_tpm_limit": {"gpt-4o": 500}}),),
        topology,
    )

    entry: Final = _build_model_group_entry(
        "gpt-4o",
        topology,
        keys_by_group["gpt-4o"],
        teams_by_group["gpt-4o"],
        quota=2000,
        group_usage=group_usage["gpt-4o"],
    )
    assert entry.granted_key_tpm == 2000
    assert entry.granted_team_tpm == 500
    assert entry.total_granted_tpm == 2500
    assert entry.granted_vs_quota_pct == pytest.approx(125.0)
    assert entry.used_vs_quota_pct == pytest.approx(47.5)
    assert entry.total_429_count == 3
    assert entry.underutilized_key_count == 1
    assert [k.key_alias for k in entry.keys] == ["busy", "idle"]
    assert entry.keys[0].peak_tpm == pytest.approx(900.0)
    assert entry.keys[0].total_tokens == 2600
    assert entry.keys[0].is_underutilized is False
    assert entry.keys[0].bucket_note is not None
    assert entry.keys[1].peak_utilization_pct == pytest.approx(10.0)
    assert entry.keys[1].is_underutilized is True
