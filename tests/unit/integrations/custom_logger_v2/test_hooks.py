from collections import Counter

import pytest

from litellm.integrations.custom_logger_v2 import (
    HOOK_SPECS,
    Abort,
    CallOutcome,
    Field,
    Hook,
    InvalidDeclarationError,
    LifecycleKind,
    Reroute,
    Respond,
    Subscription,
)
from litellm.integrations.custom_logger_v2.hooks import Filter, allowed_outcomes, allowed_writes

F = Field

_LIFECYCLE_HOOKS = [hook for hook in Hook if not HOOK_SPECS[hook].request_path]
_EVENT_SPECS = [spec for hook_spec in HOOK_SPECS.values() for spec in hook_spec.events.values()]
_ATTEMPT_ENDED = frozenset({LifecycleKind.attempt_ended})


def test_every_hook_has_exactly_one_table_row() -> None:
    assert set(HOOK_SPECS) == set(Hook)


def test_each_legacy_method_maps_onto_one_hook_point() -> None:
    counts = Counter(method for spec in _EVENT_SPECS for method in spec.legacy_methods)
    assert [method for method, count in counts.items() if count > 1] == []


def test_legacy_methods_are_real_custom_logger_methods() -> None:
    from litellm.integrations.custom_logger import CustomLogger

    missing = sorted(
        method
        for spec in _EVENT_SPECS
        for method in spec.legacy_methods
        if not callable(getattr(CustomLogger, method, None))
    )
    assert missing == []


def test_legacy_guardrail_events_are_real_guardrail_event_hooks() -> None:
    from litellm.types.guardrails import GuardrailEventHooks

    events = {event for spec in _EVENT_SPECS for event in spec.legacy_guardrail_events}
    assert events <= {member.value for member in GuardrailEventHooks}
    assert events == {"pre_call", "during_call", "post_call", "post_mcp_call"}


def test_outcomes_are_allowed_only_on_request_path_hooks() -> None:
    with_outcomes = {hook for hook in Hook if any(spec.outcomes for spec in HOOK_SPECS[hook].events.values())}
    assert with_outcomes <= {hook for hook in Hook if HOOK_SPECS[hook].request_path}


def test_reroute_is_allowed_only_before_the_provider_call_on_pre_call() -> None:
    rerouting = {hook for hook in Hook if any(Reroute in spec.outcomes for spec in HOOK_SPECS[hook].events.values())}
    assert rerouting == {Hook.pre_call}


def test_reroute_is_the_only_non_terminal_outcome() -> None:
    assert (Abort.terminal, Respond.terminal, Reroute.terminal) == (True, True, False)


@pytest.mark.parametrize("hook", _LIFECYCLE_HOOKS)
def test_abort_on_a_lifecycle_hook_is_rejected(hook: Hook) -> None:
    with pytest.raises(InvalidDeclarationError, match="allows no outcome"):
        Subscription(hook=hook, handler="h", may_abort=True)


def test_abort_on_response_headers_is_rejected_because_its_errors_are_swallowed() -> None:
    with pytest.raises(InvalidDeclarationError, match="allows no outcome"):
        Subscription(hook=Hook.response_headers, handler="h", writes=frozenset({F.response_headers}), may_abort=True)


@pytest.mark.parametrize(
    ("hook", "field"),
    [
        (Hook.during_call, F.messages),
        (Hook.post_call, F.messages),
        (Hook.pre_call, F.response),
        (Hook.pre_call, F.deprecated_kwargs),
        (Hook.lifecycle_event, F.metadata),
        (Hook.lifecycle_event, F.provider_request_body),
        (Hook.log_prepare, F.messages),
    ],
)
def test_write_the_hook_cannot_apply_is_rejected(hook: Hook, field: Field) -> None:
    with pytest.raises(InvalidDeclarationError, match=f"writes {field.value}, which this hook point cannot apply"):
        Subscription(hook=hook, handler="h", writes=frozenset({field}))


@pytest.mark.parametrize(
    ("hook", "filter"),
    [
        (Hook.pre_call, CallOutcome.success),
        (Hook.lifecycle_event, CallOutcome.failure),
        (Hook.post_call, _ATTEMPT_ENDED),
        (Hook.post_deployment_call, _ATTEMPT_ENDED),
        (Hook.log_prepare, _ATTEMPT_ENDED),
    ],
)
def test_a_filter_on_a_hook_that_does_not_take_it_is_rejected(hook: Hook, filter: Filter) -> None:
    with pytest.raises(InvalidDeclarationError, match="which this hook point does not take"):
        Subscription(hook=hook, handler="h", filter=filter)


def test_an_empty_kinds_filter_is_rejected() -> None:
    with pytest.raises(InvalidDeclarationError, match="empty set of kinds"):
        Subscription(hook=Hook.lifecycle_event, handler="h", filter=frozenset())


@pytest.mark.parametrize(
    ("hook", "filter", "writes", "outcomes"),
    [
        (Hook.post_call, CallOutcome.success, {F.response, F.guardrail_info}, {Abort, Respond}),
        (Hook.post_call, CallOutcome.failure, {F.error, F.budget_reservation}, {Abort}),
        (Hook.post_call, None, set(), {Abort}),
        (Hook.post_deployment_call, CallOutcome.success, {F.response}, {Abort, Respond}),
        (Hook.post_deployment_call, CallOutcome.failure, {F.error}, {Abort}),
        (Hook.lifecycle_event, _ATTEMPT_ENDED, {F.budget_reservation}, set()),
        (Hook.lifecycle_event, _ATTEMPT_ENDED | {LifecycleKind.call_ended}, set(), set()),
        (Hook.lifecycle_event, None, set(), set()),
    ],
)
def test_a_filter_allows_what_every_event_it_runs_on_allows(
    hook: Hook, filter: Filter | None, writes: set[Field], outcomes: set[type[Abort] | type[Respond]]
) -> None:
    assert (allowed_writes(hook, filter), allowed_outcomes(hook, filter)) == (writes, outcomes)


@pytest.mark.parametrize(
    ("hook", "filter", "writes"),
    [
        (Hook.post_call, CallOutcome.success, F.error),
        (Hook.post_call, CallOutcome.failure, F.response),
        (Hook.post_call, None, F.response),
        (Hook.lifecycle_event, _ATTEMPT_ENDED | {LifecycleKind.router_event}, F.budget_reservation),
    ],
)
def test_a_write_its_filter_does_not_allow_is_rejected(hook: Hook, filter: Filter | None, writes: Field) -> None:
    with pytest.raises(InvalidDeclarationError, match=f"writes {writes.value}, which this hook point cannot apply"):
        Subscription(hook=hook, handler="h", filter=filter, writes=frozenset({writes}))


def test_respond_is_rejected_for_a_subscription_that_also_runs_on_failure() -> None:
    from litellm.integrations.custom_logger_v2.enforcement import ContractViolation, Enforced

    unfiltered = Subscription(hook=Hook.post_call, handler="h", may_abort=True)
    success = Subscription(hook=Hook.post_call, handler="h", filter=CallOutcome.success, may_abort=True)
    respond = Respond(response={"ok": True})
    Enforced().check(success, respond)
    with pytest.raises(ContractViolation, match="returned Respond, which post_call does not allow"):
        Enforced().check(unfiltered, respond)


def test_pre_call_may_write_tools_model_and_input() -> None:
    writes = frozenset({F.tools, F.model, F.input, F.messages, F.metadata, F.guardrail_info})
    assert Subscription(hook=Hook.pre_call, handler="h", writes=writes, may_abort=True).writes == writes


def test_log_prepare_may_rewrite_the_standard_logging_payload() -> None:
    writes = frozenset({F.standard_logging_payload})
    assert Subscription(hook=Hook.log_prepare, handler="h", writes=writes).writes == writes


def test_stream_chunk_cannot_be_subscribed_while_streams_are_out_of_scope() -> None:
    with pytest.raises(InvalidDeclarationError, match="no V2 subscription support"):
        Subscription(hook=Hook.stream_chunk, handler="h", reads=frozenset({F.stream_chunk}))


@pytest.mark.parametrize(
    ("writes", "may_abort"),
    [(frozenset({F.metadata}), False), (frozenset[Field](), True)],
)
def test_awaited_subscription_that_writes_or_aborts_is_rejected(writes: frozenset[Field], may_abort: bool) -> None:
    with pytest.raises(InvalidDeclarationError, match="awaited subscription must neither write nor abort"):
        Subscription(hook=Hook.pre_call, handler="h", writes=writes, may_abort=may_abort, awaited=True)


def test_awaited_read_only_subscription_is_accepted_on_a_lifecycle_hook() -> None:
    subscription = Subscription(
        hook=Hook.lifecycle_event,
        handler="release",
        filter=frozenset({LifecycleKind.call_ended}),
        reads=frozenset({F.key_identity}),
        awaited=True,
    )
    assert (subscription.awaited, subscription.writes, subscription.may_abort) == (True, frozenset(), False)


@pytest.mark.parametrize(
    ("writes", "may_abort"),
    [(frozenset[Field](), False), (frozenset({F.messages}), True)],
)
def test_parallel_is_only_for_abort_only_subscriptions(writes: frozenset[Field], may_abort: bool) -> None:
    with pytest.raises(InvalidDeclarationError, match="parallel is only for"):
        Subscription(hook=Hook.pre_call, handler="h", writes=writes, may_abort=may_abort, parallel=True)
