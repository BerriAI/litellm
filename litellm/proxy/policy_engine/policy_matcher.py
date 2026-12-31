"""
Policy Matcher - Matches requests against policy attachments.

Uses existing wildcard pattern matching helpers to determine which policies
apply to a given request based on team alias, key alias, and model.

Policies are matched via policy_attachments which define WHERE each policy applies.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import cache, reduce
from itertools import chain, groupby
from types import MappingProxyType
from typing import Final

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.policy_engine.policy_resolver import PolicyResolver
from litellm.types.guardrails import GUARDRAIL_EVENT_HOOK_VALUES, GuardrailEventHooks, Mode
from litellm.types.proxy.policy_engine import Policy, PolicyMatchContext, PolicyScope
from litellm.types.proxy.policy_engine.pipeline_types import VALID_PIPELINE_MODES


def _hook_values(value: str | Sequence[str] | None) -> tuple[str, ...]:
    match value:
        case None:
            return ()
        case str():
            return (value,)
        case _:
            return tuple(value)


def _event_hook_values(
    event_hook: GuardrailEventHooks | Sequence[GuardrailEventHooks] | Mode | None,
) -> tuple[str, ...]:
    match event_hook:
        case None:
            return tuple(GUARDRAIL_EVENT_HOOK_VALUES)
        case Mode():
            return tuple(chain.from_iterable(_hook_values(v) for v in (*event_hook.tags.values(), event_hook.default)))
        case _:
            return _hook_values(event_hook)


def _guardrail_name(guardrail: CustomGuardrail) -> str:
    return guardrail.guardrail_name or ""


def _add_guardrails_that_can_run(guardrails: frozenset[str], policy: Policy) -> frozenset[str]:
    added: Final = guardrails.union(policy.guardrails.get_add())
    if policy.condition is not None:
        return added
    return added.difference(policy.guardrails.get_remove())


class PolicyMatcher:
    """
    Matches incoming requests against policy attachments.

    Supports wildcard patterns:
    - "*" matches everything
    - "prefix-*" matches anything starting with "prefix-"

    Uses policy_attachments to determine which policies apply to a request.
    """

    @staticmethod
    def matches_pattern(value: str | None, patterns: list[str]) -> bool:
        """
        Check if a value matches any of the given patterns.

        Uses the existing RouteChecks.route_matches_wildcard_pattern helper.

        Args:
            value: The value to check (e.g., team alias, key alias, model)
            patterns: List of patterns to match against

        Returns:
            True if value matches any pattern, False otherwise
        """
        # If no value provided, only match if patterns include "*"
        if value is None:
            return "*" in patterns

        for pattern in patterns:
            # Use existing wildcard pattern matching helper
            if RouteChecks.route_matches_wildcard_pattern(route=value, pattern=pattern):
                return True

        return False

    @staticmethod
    def scope_matches(scope: PolicyScope, context: PolicyMatchContext) -> bool:
        """
        Check if a policy scope matches the given context.

        A scope matches if ALL of its fields match:
        - teams matches context.team_alias
        - keys matches context.key_alias
        - models matches context.model

        Args:
            scope: The policy scope to check
            context: The request context

        Returns:
            True if scope matches context, False otherwise
        """
        # Check teams
        if not PolicyMatcher.matches_pattern(context.team_alias, scope.get_teams()):
            return False

        # Check keys
        if not PolicyMatcher.matches_pattern(context.key_alias, scope.get_keys()):
            return False

        # Check models
        if not PolicyMatcher.matches_pattern(context.model, scope.get_models()):
            return False

        # Check tags (only if scope specifies tags)
        # Unlike teams/keys/models, empty tags means "do not check" rather than "match all"
        scope_tags: Final = scope.get_tags()
        if scope_tags:
            if not context.tags:
                return False
            # Match if ANY context tag matches ANY scope tag pattern
            if not any(PolicyMatcher.matches_pattern(tag, scope_tags) for tag in context.tags):
                return False

        return True

    @staticmethod
    def get_matching_policies(
        context: PolicyMatchContext,
    ) -> list[str]:
        """
        Get list of policy names that match the given context via attachments.

        Args:
            context: The request context to match against

        Returns:
            List of policy names that match the context
        """
        from litellm.proxy.policy_engine.attachment_registry import (
            get_attachment_registry,
        )

        registry: Final = get_attachment_registry()
        if not registry.is_initialized():
            verbose_proxy_logger.debug("AttachmentRegistry not initialized, returning empty list")
            return []

        policies: Final = PolicyMatcher._registry_policies()
        return registry.get_attached_policies(
            context, PolicyMatcher.policy_applies(context, policies), PolicyMatcher.policy_hooks(policies)
        )

    @staticmethod
    def policy_applies(
        context: PolicyMatchContext,
        policies: dict[str, Policy] | None = None,
    ) -> Callable[[str], bool]:
        """
        Predicate telling whether a policy exists and any policy in its
        inheritance chain applies to the context. Admissions where the
        policy's own condition missed but an ancestor applies are logged at
        INFO, once per attachment scan.
        """
        resolved: Final = policies if policies is not None else PolicyMatcher._registry_policies()

        def applies(policy_name: str) -> bool:
            applying: Final = PolicyMatcher._applying_chain_members(
                policy_name=policy_name, context=context, policies=resolved
            )
            if applying and policy_name not in applying:
                verbose_proxy_logger.info(
                    "Policy '%s' applied through ancestor '%s' although its own condition did not match "
                    "(team_alias=%s, key_alias=%s, model=%s)",
                    policy_name,
                    applying[0],
                    context.team_alias,
                    context.key_alias,
                    context.model,
                )
            return bool(applying)

        return applies

    @staticmethod
    def policy_hooks(
        policies: Mapping[str, Policy] | None = None,
        guardrail_callbacks: Sequence[object] | None = None,
    ) -> Callable[[str], frozenset[str]]:
        """
        Lookup of the hooks a policy runs on: its pipeline's mode when every guardrail the policy can run,
        inherited ones included and a remove behind a condition ignored, is a step of that pipeline whose
        initialized guardrail callbacks, tag-based modes included, run on that mode alone, else every hook.
        """
        resolved: Final = policies if policies is not None else PolicyMatcher._registry_policies()
        callbacks: Final = guardrail_callbacks if guardrail_callbacks is not None else litellm.callbacks

        @cache
        def hooks_by_guardrail() -> Mapping[str, tuple[str, ...]]:
            guardrails: Final = sorted(
                (cb for cb in callbacks if isinstance(cb, CustomGuardrail) and cb.guardrail_name is not None),
                key=_guardrail_name,
            )
            return MappingProxyType(
                {
                    name: tuple(chain.from_iterable(_event_hook_values(cb.event_hook) for cb in group))
                    for name, group in groupby(guardrails, key=_guardrail_name)
                }
            )

        def runs_only_on(guardrail_name: str, mode: str) -> bool:
            hooks: Final = hooks_by_guardrail().get(guardrail_name, ())
            return bool(hooks) and all(hook == mode for hook in hooks)

        def hooks(policy_name: str) -> frozenset[str]:
            policy: Final = resolved.get(policy_name)
            if policy is None or policy.pipeline is None:
                return VALID_PIPELINE_MODES
            mode: Final = policy.pipeline.mode
            steps: Final = frozenset(step.guardrail for step in policy.pipeline.steps)
            inheritance_chain: Final = PolicyResolver.resolve_inheritance_chain(
                policy_name=policy_name, policies=resolved
            )
            guardrails: Final = reduce(
                _add_guardrails_that_can_run, (resolved[name] for name in inheritance_chain), frozenset[str]()
            )
            if not steps.issuperset(guardrails) or not all(runs_only_on(step, mode) for step in steps):
                return VALID_PIPELINE_MODES
            return frozenset({mode})

        return hooks

    @staticmethod
    def pipeline_steps_any_of(
        guardrail_names: frozenset[str],
        context: PolicyMatchContext,
        policies: Mapping[str, Policy] | None = None,
    ) -> Callable[[str], bool]:
        """
        Predicate telling whether a policy's pipeline runs for the context and has one of these guardrails as
        a step. A default policy that would put a guardrail the caller enabled directly under its pipeline's
        verdict steps aside for any override, so the guardrail keeps running on its own.
        """
        from litellm.proxy.policy_engine.condition_evaluator import ConditionEvaluator

        resolved: Final = policies if policies is not None else PolicyMatcher._registry_policies()

        def steps_any(policy_name: str) -> bool:
            policy: Final = resolved.get(policy_name)
            return (
                policy is not None
                and policy.pipeline is not None
                and any(step.guardrail in guardrail_names for step in policy.pipeline.steps)
                and (policy.condition is None or ConditionEvaluator.evaluate(policy.condition, context))
            )

        return steps_any

    @staticmethod
    def _applying_chain_members(
        policy_name: str,
        context: PolicyMatchContext,
        policies: dict[str, Policy],
    ) -> tuple[str, ...]:
        from litellm.proxy.policy_engine.condition_evaluator import ConditionEvaluator

        chain: Final = PolicyResolver.resolve_inheritance_chain(policy_name=policy_name, policies=policies)
        return tuple(
            name
            for name in chain
            if (policy := policies.get(name)) is not None
            and (policy.condition is None or ConditionEvaluator.evaluate(policy.condition, context))
        )

    @staticmethod
    def _registry_policies() -> dict[str, Policy]:
        from litellm.proxy.policy_engine.policy_registry import get_policy_registry

        registry: Final = get_policy_registry()
        return registry.get_all_policies() if registry.is_initialized() else {}

    @staticmethod
    def get_policies_with_matching_conditions(
        policy_names: Sequence[str],
        context: PolicyMatchContext,
        policies: dict[str, Policy] | None = None,
    ) -> list[str]:
        """
        Filter policies to only those that apply to the given context.

        A policy applies when any policy in its inheritance chain has no
        condition or a condition that evaluates to True for the context. The
        resolver then drops only the chain members whose own condition fails,
        so a child whose condition misses still contributes the guardrails of
        its unconditional ancestors. A missing policy resolves to an empty
        chain and does not apply.

        Args:
            policy_names: List of policy names to filter
            context: The request context to evaluate conditions against
            policies: Dictionary of all policies (if None, uses global registry)

        Returns:
            List of policy names that apply to the context
        """
        resolved: Final = policies if policies is not None else PolicyMatcher._registry_policies()
        return [
            policy_name
            for policy_name in policy_names
            if PolicyMatcher._applying_chain_members(policy_name, context, resolved)
        ]
