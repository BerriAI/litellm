"""
Unit tests for AttachmentRegistry - tests policy attachment matching.

Tests the main entry point: get_attached_policies()
"""

import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from types import FrameType
from typing import Final, Protocol
from unittest.mock import AsyncMock, MagicMock

import pytest

import litellm
import litellm.proxy.policy_engine.policy_registry as policy_registry_module
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.policy_engine.attachment_registry import (
    AttachmentRegistry,
    get_attachment_registry,
)
from litellm.proxy.policy_engine.policy_registry import PolicyRegistry
from litellm.types.proxy.policy_engine import (
    GuardrailPipeline,
    PipelineStep,
    Policy,
    PolicyCondition,
    PolicyGuardrails,
    PolicyMatchContext,
)


class _TraceFunction(Protocol):
    def __call__(self, frame: FrameType, event: str, arg: object) -> "_TraceFunction | None": ...


def _lines_run_resolving(registry: AttachmentRegistry, context: PolicyMatchContext) -> tuple[Sequence[str], int]:
    lines_run = 0  # rebind-ok: the trace hook counts line events into this closure cell

    def trace(frame: FrameType, event: str, arg: object) -> _TraceFunction | None:
        nonlocal lines_run
        if event == "line":
            lines_run += 1  # rebind-ok: the trace hook counts line events into this closure cell
        return trace

    previous_tracer: Final = sys.gettrace()
    sys.settrace(trace)
    try:
        attached: Final = registry.get_attached_policies(context)
    finally:
        sys.settrace(previous_tracer)
    return attached, lines_run


class TestGetAttachedPolicies:
    """Test get_attached_policies - the main entry point."""

    def test_global_scope_matches_all_requests(self):
        """Test global scope (*) matches any request context."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "global-baseline", "scope": "*"},
            ]
        )

        # Should match any context
        context = PolicyMatchContext(team_alias="any-team", key_alias="any-key", model="any-model")
        attached = registry.get_attached_policies(context)
        assert "global-baseline" in attached

    def test_team_specific_attachment(self):
        """Test team-specific attachment matches only that team."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "healthcare-policy", "teams": ["healthcare-team"]},
            ]
        )

        # Match
        context = PolicyMatchContext(team_alias="healthcare-team", key_alias="key", model="gpt-4")
        assert "healthcare-policy" in registry.get_attached_policies(context)

        # No match - different team
        context_other = PolicyMatchContext(team_alias="finance-team", key_alias="key", model="gpt-4")
        assert "healthcare-policy" not in registry.get_attached_policies(context_other)

    def test_key_wildcard_pattern_attachment(self):
        """Test key pattern attachment with wildcard."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "dev-policy", "keys": ["dev-key-*"]},
            ]
        )

        # Match - key starts with dev-key-
        context = PolicyMatchContext(team_alias="team", key_alias="dev-key-123", model="gpt-4")
        assert "dev-policy" in registry.get_attached_policies(context)

        # No match - different prefix
        context_prod = PolicyMatchContext(team_alias="team", key_alias="prod-key-123", model="gpt-4")
        assert "dev-policy" not in registry.get_attached_policies(context_prod)

    def test_model_specific_attachment(self):
        """Test model-specific attachment."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "gpt4-policy", "models": ["gpt-4", "gpt-4-turbo"]},
            ]
        )

        # Match
        context = PolicyMatchContext(team_alias="team", key_alias="key", model="gpt-4")
        assert "gpt4-policy" in registry.get_attached_policies(context)

        # No match
        context_other = PolicyMatchContext(team_alias="team", key_alias="key", model="gpt-3.5")
        assert "gpt4-policy" not in registry.get_attached_policies(context_other)

    def test_model_wildcard_pattern(self):
        """Test model wildcard pattern like bedrock/*."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "bedrock-policy", "models": ["bedrock/*"]},
            ]
        )

        # Match
        context = PolicyMatchContext(team_alias="team", key_alias="key", model="bedrock/claude-3")
        assert "bedrock-policy" in registry.get_attached_policies(context)

        # No match
        context_other = PolicyMatchContext(team_alias="team", key_alias="key", model="openai/gpt-4")
        assert "bedrock-policy" not in registry.get_attached_policies(context_other)

    def test_multiple_attachments_match_same_context(self):
        """Test multiple attachments can match the same context."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "global-baseline", "scope": "*"},
                {"policy": "healthcare-policy", "teams": ["healthcare-team"]},
                {"policy": "gpt4-policy", "models": ["gpt-4"]},
            ]
        )

        context = PolicyMatchContext(team_alias="healthcare-team", key_alias="key", model="gpt-4")
        attached = registry.get_attached_policies(context)

        # All three should match
        assert "global-baseline" in attached
        assert "healthcare-policy" in attached
        assert "gpt4-policy" in attached
        assert len(attached) == 3

    def test_matches_are_ordered_from_broadest_to_narrowest_scope(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "model-policy", "models": ["gpt-4"]},
                {"policy": "team-policy", "teams": ["t1"]},
                {"policy": "global-policy", "scope": "*"},
            ]
        )

        context = PolicyMatchContext(team_alias="t1", model="gpt-4")

        assert registry.get_attached_policies(context) == [
            "global-policy",
            "team-policy",
            "model-policy",
        ]

    def test_prioritized_attachments_run_before_unprioritized_attachments(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "unprioritized-tag", "tags": ["prod"]},
                {"policy": "prioritized-tag", "tags": ["prod"], "priority": 5},
                {"policy": "prioritized-model", "models": ["gpt-4"], "priority": 0},
            ]
        )

        context = PolicyMatchContext(model="gpt-4", tags=["prod"])

        assert registry.get_attached_policies(context) == [
            "prioritized-model",
            "prioritized-tag",
            "unprioritized-tag",
        ]

    def test_prioritized_attachments_order_by_priority_across_scope_tiers(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "team-policy", "teams": ["team-a"], "priority": 2},
                {"policy": "model-policy", "models": ["gpt-4"], "priority": 1},
            ]
        )

        context = PolicyMatchContext(team_alias="team-a", model="gpt-4")

        assert registry.get_attached_policies(context) == ["model-policy", "team-policy"]

    def test_equal_priority_attachments_fall_back_to_scope_tier_order(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "model-policy", "models": ["gpt-4"], "priority": 1},
                {"policy": "tag-policy", "tags": ["prod"], "priority": 1},
                {"policy": "global-policy", "scope": "*", "priority": 1},
            ]
        )

        context = PolicyMatchContext(model="gpt-4", tags=["prod"])

        assert registry.get_attached_policies(context) == ["global-policy", "tag-policy", "model-policy"]

    def test_duplicate_policy_uses_highest_priority_attachment(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "shared-policy", "scope": "*"},
                {"policy": "global-policy", "scope": "*"},
                {"policy": "shared-policy", "models": ["gpt-4"], "priority": 0},
            ]
        )

        context = PolicyMatchContext(model="gpt-4")

        assert registry.get_attached_policies_with_reasons(context) == [
            {"policy_name": "shared-policy", "matched_via": "model:gpt-4"},
            {"policy_name": "global-policy", "matched_via": "scope:*"},
        ]

    def test_combined_team_and_model_attachment_uses_model_specificity(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "team-policy", "teams": ["t1"]},
                {"policy": "team-model-policy", "teams": ["t1"], "models": ["gpt-4"]},
            ]
        )

        context = PolicyMatchContext(team_alias="t1", model="gpt-4")

        assert registry.get_attached_policies(context) == [
            "team-policy",
            "team-model-policy",
        ]

    def test_duplicate_policy_uses_broadest_matching_attachment(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "shared-policy", "models": ["gpt-4"]},
                {"policy": "model-policy", "models": ["gpt-4"]},
                {"policy": "shared-policy", "scope": "*"},
            ]
        )

        context = PolicyMatchContext(model="gpt-4")

        assert registry.get_attached_policies(context) == [
            "shared-policy",
            "model-policy",
        ]
        assert registry.get_attached_policies_with_reasons(context)[0]["matched_via"] == "scope:*"

    def test_duplicate_policy_prefers_single_scope_over_combined_scope(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "shared-policy", "teams": ["t1"], "models": ["gpt-4"]},
                {"policy": "shared-policy", "models": ["gpt-4"]},
            ]
        )

        context = PolicyMatchContext(team_alias="t1", model="gpt-4")

        assert registry.get_attached_policies_with_reasons(context)[0]["matched_via"] == "model:gpt-4"

    def test_same_policy_multiple_attachments_no_duplicates(self):
        """Test same policy attached multiple ways doesn't duplicate."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "multi-policy", "scope": "*"},
                {"policy": "multi-policy", "teams": ["healthcare-team"]},
            ]
        )

        context = PolicyMatchContext(team_alias="healthcare-team", key_alias="key", model="gpt-4")
        attached = registry.get_attached_policies(context)

        # Should only appear once
        assert attached.count("multi-policy") == 1

    def test_many_distinct_policies_resolve_in_linear_time(self):
        small_policy_count: Final = 1_000
        small_registry: Final = AttachmentRegistry()
        small_registry.load_attachments(
            [{"policy": f"policy-{index}", "scope": "*"} for index in range(small_policy_count)]
        )
        small_context: Final = PolicyMatchContext(team_alias="team", key_alias="key", model="gpt-4")
        small_attached, small_lines = _lines_run_resolving(small_registry, small_context)

        large_policy_count: Final = 4_000
        large_registry: Final = AttachmentRegistry()
        large_registry.load_attachments(
            [{"policy": f"policy-{index}", "scope": "*"} for index in range(large_policy_count)]
        )
        large_context: Final = PolicyMatchContext(team_alias="team", key_alias="key", model="gpt-4")
        large_attached, large_lines = _lines_run_resolving(large_registry, large_context)

        assert small_attached == [f"policy-{index}" for index in range(small_policy_count)]
        assert large_attached == [f"policy-{index}" for index in range(large_policy_count)]
        assert large_lines < 8 * small_lines, (
            f"{large_lines} line events for {large_policy_count} policies vs {small_lines} for {small_policy_count}, "
            "dedup is no longer one pass"
        )

    def test_no_attachments_returns_empty(self):
        """Test empty attachments returns empty list."""
        registry = AttachmentRegistry()
        registry.load_attachments([])

        context = PolicyMatchContext(team_alias="team", key_alias="key", model="gpt-4")
        attached = registry.get_attached_policies(context)
        assert attached == []

    def test_no_matching_attachments_returns_empty(self):
        """Test no matching attachments returns empty list."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "healthcare-policy", "teams": ["healthcare-team"]},
            ]
        )

        context = PolicyMatchContext(team_alias="finance-team", key_alias="key", model="gpt-4")
        attached = registry.get_attached_policies(context)
        assert attached == []

    def test_combined_team_and_model_attachment(self):
        """Test attachment with both team and model constraints."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {
                    "policy": "strict-policy",
                    "teams": ["healthcare-team"],
                    "models": ["gpt-4"],
                },
            ]
        )

        # Match - both team and model match
        context = PolicyMatchContext(team_alias="healthcare-team", key_alias="key", model="gpt-4")
        assert "strict-policy" in registry.get_attached_policies(context)

        # No match - team matches but model doesn't
        context_wrong_model = PolicyMatchContext(team_alias="healthcare-team", key_alias="key", model="gpt-3.5")
        assert "strict-policy" not in registry.get_attached_policies(context_wrong_model)

        # No match - model matches but team doesn't
        context_wrong_team = PolicyMatchContext(team_alias="finance-team", key_alias="key", model="gpt-4")
        assert "strict-policy" not in registry.get_attached_policies(context_wrong_team)


class TestTagBasedAttachments:
    """Test tag-based policy attachment matching."""

    def test_tag_matching_and_wildcards(self):
        """Test tag matching: exact match, wildcard match, and no-match cases."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "hipaa-policy", "tags": ["healthcare"]},
                {"policy": "health-policy", "tags": ["health-*"]},
            ]
        )

        # Exact tag match
        context = PolicyMatchContext(
            team_alias="team",
            key_alias="key",
            model="gpt-4",
            tags=["healthcare"],
        )
        attached = registry.get_attached_policies(context)
        assert "hipaa-policy" in attached
        assert "health-policy" not in attached  # "healthcare" doesn't match "health-*"

        # Wildcard tag match
        context_wildcard = PolicyMatchContext(
            team_alias="team",
            key_alias="key",
            model="gpt-4",
            tags=["health-prod"],
        )
        attached_wildcard = registry.get_attached_policies(context_wildcard)
        assert "health-policy" in attached_wildcard
        assert "hipaa-policy" not in attached_wildcard

        # No match — wrong tag
        context_no_match = PolicyMatchContext(
            team_alias="team",
            key_alias="key",
            model="gpt-4",
            tags=["finance"],
        )
        assert registry.get_attached_policies(context_no_match) == []

        # No match — no tags on context
        context_no_tags = PolicyMatchContext(
            team_alias="team",
            key_alias="key",
            model="gpt-4",
            tags=None,
        )
        assert registry.get_attached_policies(context_no_tags) == []

    def test_tag_combined_with_team(self):
        """Test attachment with both tags and teams requires BOTH to match (AND logic)."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {
                    "policy": "strict-policy",
                    "teams": ["team-a"],
                    "tags": ["healthcare"],
                },
            ]
        )

        # Match — both team and tag match
        context = PolicyMatchContext(
            team_alias="team-a",
            key_alias="key",
            model="gpt-4",
            tags=["healthcare"],
        )
        assert "strict-policy" in registry.get_attached_policies(context)

        # No match — tag matches but team doesn't
        context_wrong_team = PolicyMatchContext(
            team_alias="team-b",
            key_alias="key",
            model="gpt-4",
            tags=["healthcare"],
        )
        assert "strict-policy" not in registry.get_attached_policies(context_wrong_team)

        # No match — team matches but tag doesn't
        context_wrong_tag = PolicyMatchContext(
            team_alias="team-a",
            key_alias="key",
            model="gpt-4",
            tags=["finance"],
        )
        assert "strict-policy" not in registry.get_attached_policies(context_wrong_tag)


class TestMatchAttribution:
    """Test get_attached_policies_with_reasons — the attribution logic that
    powers response headers and the Policy Simulator UI."""

    def test_reasons_for_global_tag_team_attachments(self):
        """Test that match reasons correctly describe WHY each policy matched."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "global-baseline", "scope": "*"},
                {"policy": "hipaa-policy", "tags": ["healthcare"]},
                {"policy": "team-policy", "teams": ["health-team"]},
            ]
        )

        context = PolicyMatchContext(
            team_alias="health-team",
            key_alias="key",
            model="gpt-4",
            tags=["healthcare"],
        )
        results = registry.get_attached_policies_with_reasons(context)
        reasons = {r["policy_name"]: r["matched_via"] for r in results}

        assert reasons["global-baseline"] == "scope:*"
        assert "tag:healthcare" in reasons["hipaa-policy"]
        assert "team:health-team" in reasons["team-policy"]

    def test_tags_only_attachment_matches_any_team_key_model(self):
        """Test the primary use case: tags-only attachment with no team/key/model
        constraint matches any request that carries the tag."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "hipaa-guardrails", "tags": ["healthcare"]},
            ]
        )

        # Should match regardless of team/key/model
        context = PolicyMatchContext(
            team_alias="random-team",
            key_alias="random-key",
            model="claude-3",
            tags=["healthcare"],
        )
        attached = registry.get_attached_policies(context)
        assert "hipaa-guardrails" in attached

        # Should not match without the tag
        context_no_tag = PolicyMatchContext(
            team_alias="random-team",
            key_alias="random-key",
            model="claude-3",
        )
        assert registry.get_attached_policies(context_no_tag) == []

    def test_attachment_with_no_scope_matches_everything(self):
        """Test that an attachment with no scope/teams/keys/models/tags
        matches everything because teams/keys/models default to ['*']."""
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "catch-all"},
            ]
        )

        context = PolicyMatchContext(
            team_alias="any-team",
            key_alias="any-key",
            model="gpt-4",
        )
        attached = registry.get_attached_policies(context)
        assert "catch-all" in attached


def _install_policies(monkeypatch: pytest.MonkeyPatch, policies: Mapping[str, Policy]) -> None:
    registry: Final = PolicyRegistry()
    for name, policy in policies.items():
        registry.add_policy(name, policy)
    monkeypatch.setattr(policy_registry_module, "get_policy_registry", lambda: registry)


class TestDefaultAttachments:
    """`default: true` attachments apply only when no non-default attachment matches."""

    @staticmethod
    def _registry() -> AttachmentRegistry:
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "guardrail-y", "scope": "*", "default": True},
                {"policy": "guardrail-x", "tags": ["opt-in"]},
            ]
        )
        return registry

    def test_opted_in_request_gets_only_the_opt_in_policy(self):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="gpt-5.2", tags=["opt-in"])

        assert self._registry().get_attached_policies(context) == ["guardrail-x"]

    def test_request_without_opt_in_falls_back_to_default_policy(self):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="gpt-5.2")

        assert self._registry().get_attached_policies(context) == ["guardrail-y"]

    def test_default_attachment_still_honors_its_own_scope(self):
        registry = AttachmentRegistry()
        registry.load_attachments([{"policy": "team-default", "teams": ["team-a"], "default": True}])

        assert registry.get_attached_policies(PolicyMatchContext(team_alias="team-a", key_alias="k", model="m")) == [
            "team-default"
        ]
        assert registry.get_attached_policies(PolicyMatchContext(team_alias="team-b", key_alias="k", model="m")) == []

    def test_all_matching_defaults_apply_when_nothing_else_matches(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "default-a", "scope": "*", "default": True},
                {"policy": "default-b", "teams": ["team-a"], "default": True},
                {"policy": "opt-in", "tags": ["opt-in"]},
            ]
        )
        context = PolicyMatchContext(team_alias="team-a", key_alias="k", model="m")

        assert registry.get_attached_policies(context) == ["default-a", "default-b"]

    def test_non_default_attachments_remain_additive(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "baseline", "scope": "*"},
                {"policy": "opt-in", "tags": ["opt-in"]},
                {"policy": "fallback", "scope": "*", "default": True},
            ]
        )
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="m", tags=["opt-in"])

        assert registry.get_attached_policies(context) == ["baseline", "opt-in"]

    def test_default_match_reason_is_labelled(self):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="m")

        results = self._registry().get_attached_policies_with_reasons(context)

        assert results == [{"policy_name": "guardrail-y", "matched_via": "default:scope:*"}]

    def test_inapplicable_opt_in_policy_does_not_suppress_default(self, monkeypatch: pytest.MonkeyPatch):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="gpt-5.2", tags=["opt-in"])
        policies = {
            "guardrail-y": Policy(guardrails=PolicyGuardrails(add=["y"])),
            "guardrail-x": Policy(guardrails=PolicyGuardrails(add=["x"]), condition=PolicyCondition(model="claude.*")),
        }
        _install_policies(monkeypatch, policies)

        results = self._registry().get_attached_policies_with_reasons(context, only_applying=True)

        assert results == [{"policy_name": "guardrail-y", "matched_via": "default:scope:*"}]

    def test_attachment_to_missing_policy_does_not_suppress_default(self, monkeypatch: pytest.MonkeyPatch):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="gpt-5.2", tags=["opt-in"])
        policies = {"guardrail-y": Policy(guardrails=PolicyGuardrails(add=["y"]))}
        _install_policies(monkeypatch, policies)

        assert self._registry().get_attached_policies(context, only_applying=True) == ["guardrail-y"]

    def test_applicable_opt_in_policy_still_wins_with_predicate(self, monkeypatch: pytest.MonkeyPatch):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="gpt-5.2", tags=["opt-in"])
        policies = {
            "guardrail-y": Policy(guardrails=PolicyGuardrails(add=["y"])),
            "guardrail-x": Policy(guardrails=PolicyGuardrails(add=["x"]), condition=PolicyCondition(model="gpt.*")),
        }
        _install_policies(monkeypatch, policies)

        assert self._registry().get_attached_policies(context, only_applying=True) == ["guardrail-x"]

    def test_default_defaults_to_false_when_omitted(self):
        registry = AttachmentRegistry()
        registry.load_attachments([{"policy": "p"}])

        assert registry.get_all_attachments()[0].default is False


def _pipeline_policy(guardrail: str, mode: str) -> Policy:
    return Policy(
        guardrails=PolicyGuardrails(add=[guardrail]),
        pipeline=GuardrailPipeline(mode=mode, steps=[PipelineStep(guardrail=guardrail, on_pass="next")]),
    )


class TestDefaultAttachmentsPerHook:
    """A default is dropped only when a matching non-default attachment runs on one of its hooks."""

    POLICIES: Final = {
        "default-input": _pipeline_policy("input-scan", "pre_call"),
        "default-output": _pipeline_policy("output-scan", "post_call"),
        "default-flat": Policy(guardrails=PolicyGuardrails(add=["flat-scan"])),
        "custom-input": _pipeline_policy("custom-input-scan", "pre_call"),
        "custom-output": _pipeline_policy("custom-output-scan", "post_call"),
        "custom-flat": Policy(guardrails=PolicyGuardrails(add=["custom-flat-scan"])),
    }
    GUARDRAILS: Final = tuple(
        CustomGuardrail(guardrail_name=name, event_hook=hook)
        for name, hook in (
            ("input-scan", "pre_call"),
            ("output-scan", "post_call"),
            ("custom-input-scan", "pre_call"),
            ("custom-output-scan", "post_call"),
        )
    )

    @staticmethod
    def _registry() -> AttachmentRegistry:
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "default-input", "scope": "*", "default": True},
                {"policy": "default-output", "scope": "*", "default": True},
                {"policy": "default-flat", "scope": "*", "default": True},
                {"policy": "custom-input", "tags": ["custom-input"]},
                {"policy": "custom-output", "tags": ["custom-output"]},
                {"policy": "custom-flat", "tags": ["custom-flat"]},
                {"policy": "unregistered", "tags": ["unregistered"]},
            ]
        )
        return registry

    @pytest.fixture(autouse=True)
    def _policies_and_guardrails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install_policies(monkeypatch, self.POLICIES)
        monkeypatch.setattr(litellm, "callbacks", list(self.GUARDRAILS))

    @pytest.mark.parametrize(
        ("tags", "expected"),
        [
            pytest.param(None, ["default-input", "default-output", "default-flat"], id="no-override"),
            pytest.param(["custom-input"], ["default-output", "custom-input"], id="pre-call-pipeline-override"),
            pytest.param(["custom-output"], ["default-input", "custom-output"], id="post-call-pipeline-override"),
            pytest.param(["custom-flat"], ["custom-flat"], id="flat-override"),
            pytest.param(["unregistered"], ["unregistered"], id="override-missing-from-registry"),
            pytest.param(
                ["custom-input", "custom-output"], ["custom-input", "custom-output"], id="both-pipeline-overrides"
            ),
        ],
    )
    def test_defaults_survive_overrides_on_other_hooks(self, tags: list[str] | None, expected: list[str]):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="m", tags=tags)

        attached = self._registry().get_attached_policies(context)

        assert attached == expected

    def test_kept_default_keeps_its_default_label(self):
        context = PolicyMatchContext(team_alias="t", key_alias="k", model="m", tags=["custom-input"])

        results = self._registry().get_attached_policies_with_reasons(context)

        assert results == [
            {"policy_name": "default-output", "matched_via": "default:scope:*"},
            {"policy_name": "custom-input", "matched_via": "tag:custom-input"},
        ]


class TestAttachmentRegistrySingleton:
    """Test global singleton behavior."""

    def test_get_attachment_registry_returns_same_instance(self):
        """Test get_attachment_registry returns same instance."""
        registry1 = get_attachment_registry()
        registry2 = get_attachment_registry()
        assert registry1 is registry2

    def test_parse_attachment_reads_priority(self):
        registry = AttachmentRegistry()
        registry.load_attachments(
            [
                {"policy": "prioritized", "priority": 4},
                {"policy": "unprioritized"},
            ]
        )

        attachments = registry.get_all_attachments()

        assert attachments[0].priority == 4
        assert attachments[1].priority is None


def _make_db_attachment_row(
    attachment_id: str = "att-1",
    policy_name: str = "db-policy",
    scope: str | None = None,
    teams: list[str] | None = None,
    priority: int | None = None,
    is_default: bool = False,
) -> MagicMock:
    row = MagicMock()
    row.attachment_id = attachment_id
    row.policy_name = policy_name
    row.scope = scope
    row.teams = teams or []
    row.keys = []
    row.models = []
    row.tags = []
    row.priority = priority
    row.is_default = is_default
    row.created_at = datetime.now(timezone.utc)
    row.updated_at = datetime.now(timezone.utc)
    row.created_by = None
    row.updated_by = None
    return row


def _prisma_with_attachment_rows(rows: list[MagicMock]) -> MagicMock:
    prisma = MagicMock()
    prisma.configure_mock(**{"db.litellm_policyattachmenttable.find_many": AsyncMock(return_value=rows)})
    return prisma


class TestConfigAttachmentsPreservedAcrossDbSync:
    """Config-defined attachments must survive sync_attachments_from_db (regression for issue #35255)."""

    @pytest.mark.asyncio
    async def test_sync_with_empty_db_preserves_config_attachments(self):
        registry = AttachmentRegistry()
        registry.load_attachments([{"policy": "config-policy", "scope": "*"}])

        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([]))

        context = PolicyMatchContext(team_alias="any-team", key_alias="any-key", model="gpt-5.2")
        assert registry.get_attached_policies(context) == ["config-policy"]

    @pytest.mark.asyncio
    async def test_sync_merges_db_attachments_with_config_attachments(self):
        registry = AttachmentRegistry()
        registry.load_attachments([{"policy": "config-policy", "scope": "*"}])
        db_row = _make_db_attachment_row(policy_name="db-policy", teams=["db-team"])

        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([db_row]))

        assert len(registry.get_all_attachments()) == 2
        assert len(registry.get_config_attachments()) == 1
        context = PolicyMatchContext(team_alias="db-team", key_alias="k", model="gpt-5.2")
        attached = registry.get_attached_policies(context)
        assert "config-policy" in attached
        assert "db-policy" in attached

    @pytest.mark.asyncio
    async def test_repeated_syncs_do_not_duplicate_config_attachments(self):
        registry = AttachmentRegistry()
        registry.load_attachments([{"policy": "config-policy", "scope": "*"}])

        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([]))
        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([]))

        assert len(registry.get_all_attachments()) == 1

    @pytest.mark.asyncio
    async def test_sync_round_trips_db_attachment_priority(self):
        registry = AttachmentRegistry()
        db_row = _make_db_attachment_row(priority=7)

        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([db_row]))

        assert registry.get_all_attachments()[0].priority == 7

    @pytest.mark.asyncio
    async def test_sync_round_trips_db_attachment_default_flag(self):
        registry = AttachmentRegistry()
        db_row = _make_db_attachment_row(is_default=True)

        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([db_row]))

        assert registry.get_all_attachments()[0].default is True

    @pytest.mark.asyncio
    async def test_an_unchanged_sync_keeps_the_attachment_container(self):
        registry = AttachmentRegistry()
        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([_make_db_attachment_row()]))
        before = registry.current_attachments()

        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([_make_db_attachment_row()]))

        assert registry.current_attachments() is before

    @pytest.mark.asyncio
    async def test_clear_removes_config_snapshot_so_sync_does_not_resurrect(self):
        registry = AttachmentRegistry()
        registry.load_attachments([{"policy": "config-policy", "scope": "*"}])

        registry.clear()
        await registry.sync_attachments_from_db(_prisma_with_attachment_rows([]))

        assert registry.get_all_attachments() == []
        assert registry.get_config_attachments() == ()
