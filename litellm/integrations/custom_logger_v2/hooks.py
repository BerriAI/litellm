from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from litellm.integrations.custom_logger_v2.enums import (
    DERIVED_ONLY,
    Activation,
    CallOutcome,
    Field,
    FilterKind,
    Hook,
    LifecycleKind,
)
from litellm.integrations.custom_logger_v2.outcomes import Abort, Reroute, Respond

LegacyGuardrailEvent: TypeAlias = Literal["pre_call", "during_call", "post_call", "post_mcp_call"]
OutcomeType: TypeAlias = type[Abort] | type[Respond] | type[Reroute]
HookEvent: TypeAlias = CallOutcome | LifecycleKind
Filter: TypeAlias = CallOutcome | frozenset[LifecycleKind]


class InvalidDeclarationError(TypeError):
    pass


@dataclass(frozen=True, slots=True)
class EventSpec:
    legacy_methods: tuple[str, ...] = ()
    writes: frozenset[Field] = frozenset()
    legacy_rewrites: bool = True
    outcomes: frozenset[OutcomeType] = frozenset()
    legacy_guardrail_events: frozenset[LegacyGuardrailEvent] = frozenset()


@dataclass(frozen=True, slots=True)
class HookSpec:
    request_path: bool
    events: Mapping[HookEvent | None, EventSpec]
    filter: FilterKind | None = None
    subscribable: bool = True
    fail_fast_parallel: bool = False


_NO_OUTCOME: Final[frozenset[OutcomeType]] = frozenset()
_ABORT: Final[frozenset[OutcomeType]] = frozenset({Abort})
_ABORT_OR_RESPOND: Final[frozenset[OutcomeType]] = frozenset({Abort, Respond})
_ANY_OUTCOME: Final[frozenset[OutcomeType]] = frozenset({Abort, Respond, Reroute})


def _only(spec: EventSpec) -> Mapping[HookEvent | None, EventSpec]:
    return MappingProxyType({None: spec})


def _lifecycle(specs: Mapping[LifecycleKind, EventSpec]) -> Mapping[HookEvent | None, EventSpec]:
    return MappingProxyType({kind: specs.get(kind, EventSpec()) for kind in LifecycleKind})


HOOK_SPECS: Final[Mapping[Hook, HookSpec]] = MappingProxyType(
    {
        Hook.pre_call: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_pre_call_hook",),
                    writes=frozenset(
                        {
                            Field.messages,
                            Field.optional_params,
                            Field.metadata,
                            Field.request_headers,
                            Field.guardrail_info,
                            Field.tools,
                            Field.model,
                            Field.input,
                            Field.budget_reservation,
                            Field.rate_limit_statuses,
                        }
                    ),
                    outcomes=_ANY_OUTCOME,
                    legacy_guardrail_events=frozenset({"pre_call"}),
                )
            ),
        ),
        Hook.pre_route: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_pre_routing_hook",),
                    writes=frozenset({Field.model, Field.messages}),
                    outcomes=_ABORT_OR_RESPOND,
                )
            ),
        ),
        Hook.filter_deployments: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_filter_deployments",),
                    writes=frozenset({Field.candidate_deployments}),
                    outcomes=_ABORT,
                )
            ),
        ),
        Hook.prompt_resolve: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("get_chat_completion_prompt", "async_get_chat_completion_prompt"),
                    writes=frozenset({Field.messages, Field.optional_params, Field.model}),
                    outcomes=_ABORT_OR_RESPOND,
                )
            ),
        ),
        Hook.pre_deployment_call: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_pre_call_deployment_hook", "async_pre_request_hook"),
                    writes=frozenset({Field.provider_request_body, Field.request_headers}),
                    outcomes=_ABORT_OR_RESPOND,
                )
            ),
        ),
        Hook.during_call: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_moderation_hook",),
                    outcomes=_ABORT_OR_RESPOND,
                    legacy_guardrail_events=frozenset({"during_call"}),
                )
            ),
            fail_fast_parallel=True,
        ),
        Hook.post_deployment_call: HookSpec(
            request_path=True,
            filter=FilterKind.on,
            events=MappingProxyType(
                {
                    CallOutcome.success: EventSpec(
                        legacy_methods=(
                            "async_post_call_success_deployment_hook",
                            "async_post_call_streaming_deployment_hook",
                        ),
                        writes=frozenset({Field.response}),
                        outcomes=_ABORT_OR_RESPOND,
                    ),
                    CallOutcome.failure: EventSpec(
                        legacy_methods=("async_post_call_failure_deployment_hook",),
                        writes=frozenset({Field.error}),
                        outcomes=_ABORT,
                    ),
                }
            ),
        ),
        Hook.post_call: HookSpec(
            request_path=True,
            filter=FilterKind.on,
            events=MappingProxyType(
                {
                    CallOutcome.success: EventSpec(
                        legacy_methods=("async_post_call_success_hook",),
                        writes=frozenset({Field.response, Field.guardrail_info}),
                        outcomes=_ABORT_OR_RESPOND,
                        legacy_guardrail_events=frozenset({"post_call"}),
                    ),
                    CallOutcome.failure: EventSpec(
                        legacy_methods=("async_post_call_failure_hook",),
                        writes=frozenset({Field.error, Field.budget_reservation}),
                        outcomes=_ABORT,
                    ),
                }
            ),
        ),
        Hook.stream_chunk: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=(
                        "async_post_call_streaming_hook",
                        "async_post_call_streaming_iterator_hook",
                        "log_stream_event",
                    ),
                    writes=frozenset({Field.stream_chunk}),
                    outcomes=_ABORT,
                )
            ),
            subscribable=False,
        ),
        Hook.response_headers: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_post_call_response_headers_hook",),
                    writes=frozenset({Field.response_headers}),
                    outcomes=_NO_OUTCOME,
                )
            ),
        ),
        Hook.log_prepare: HookSpec(
            request_path=False,
            events=_only(
                EventSpec(
                    legacy_methods=(
                        "logging_hook",
                        "async_logging_hook",
                        "redact_standard_logging_payload_from_model_call_details",
                    ),
                    writes=frozenset({Field.standard_logging_payload}),
                )
            ),
        ),
        Hook.lifecycle_event: HookSpec(
            request_path=False,
            filter=FilterKind.kinds,
            # call_ended is not dispatched: the five ports settle on attempt_ended and none needs a once-per-call end.
            # The other kinds without methods are dispatched once their v1 methods move off router_event/audit_event.
            events=_lifecycle(
                {
                    LifecycleKind.provider_request_sent: EventSpec(legacy_methods=("log_pre_api_call",)),
                    LifecycleKind.provider_response_received: EventSpec(legacy_methods=("log_post_api_call",)),
                    LifecycleKind.attempt_ended: EventSpec(
                        legacy_methods=(
                            "log_success_event",
                            "log_failure_event",
                            "async_log_success_event",
                            "async_log_failure_event",
                        ),
                        writes=frozenset({Field.budget_reservation}),
                        legacy_rewrites=False,
                    ),
                    LifecycleKind.router_event: EventSpec(
                        legacy_methods=(
                            "log_success_fallback_event",
                            "log_failure_fallback_event",
                            "log_model_group_rate_limit_error",
                        )
                    ),
                    LifecycleKind.audit_event: EventSpec(
                        legacy_methods=("async_log_audit_log_event", "async_log_batch_line_items")
                    ),
                }
            ),
        ),
        Hook.list_models: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_filter_listed_models",),
                    writes=frozenset({Field.model_list}),
                    outcomes=_ABORT,
                )
            ),
        ),
        Hook.mcp_tool_result: HookSpec(
            request_path=True,
            events=_only(
                EventSpec(
                    legacy_methods=("async_post_mcp_tool_call_hook",),
                    writes=frozenset({Field.tool_result}),
                    outcomes=_ABORT_OR_RESPOND,
                    legacy_guardrail_events=frozenset({"post_mcp_call"}),
                )
            ),
        ),
    }
)


def _points_of(hook: Hook) -> tuple[tuple[Hook, HookEvent | None], ...]:
    return tuple((hook, event) for event in HOOK_SPECS[hook].events)


POINTS: Final[tuple[tuple[Hook, HookEvent | None], ...]] = tuple(chain.from_iterable(map(_points_of, Hook)))


def filter_of(event: HookEvent | None) -> Filter | None:
    match event:
        case LifecycleKind():
            return frozenset({event})
        case _:
            return event


def filter_matches(filter: Filter | None, event: HookEvent | None) -> bool:
    match filter:
        case None:
            return True
        case CallOutcome():
            return event is filter
        case _:
            return isinstance(event, LifecycleKind) and event in filter


def filters_overlap(left: Filter | None, right: Filter | None) -> bool:
    match (left, right):
        case (None, _) | (_, None):
            return True
        case (CallOutcome(), CallOutcome()):
            return left is right
        case (frozenset(), frozenset()):
            return not left.isdisjoint(right)
        case _:
            return False


def _filter_kind(filter: Filter) -> FilterKind:
    return FilterKind.on if isinstance(filter, CallOutcome) else FilterKind.kinds


def check_event(hook: Hook, event: HookEvent | None) -> EventSpec:
    spec: Final = HOOK_SPECS[hook].events.get(event)
    if spec is None:
        raise ValueError(f"{hook.value} does not fire with {event!r}")
    return spec


def _matched(hook: Hook, filter: Filter | None) -> tuple[EventSpec, ...]:
    return tuple(spec for event, spec in HOOK_SPECS[hook].events.items() if filter_matches(filter, event))


def allowed_writes(hook: Hook, filter: Filter | None) -> frozenset[Field]:
    return reduce(frozenset.intersection, (spec.writes for spec in _matched(hook, filter)), frozenset(Field))


def allowed_outcomes(hook: Hook, filter: Filter | None) -> frozenset[OutcomeType]:
    return reduce(frozenset.intersection, (spec.outcomes for spec in _matched(hook, filter)), _ANY_OUTCOME)


@dataclass(frozen=True, slots=True)
class Subscription:
    hook: Hook
    handler: str
    filter: Filter | None = None
    reads: frozenset[Field] = frozenset()
    writes: frozenset[Field] = frozenset()
    may_abort: bool = False
    parallel: bool = False
    awaited: bool = False
    activation: Activation | None = None
    legacy: bool = False

    def __post_init__(self) -> None:
        problem: Final = subscription_problem(self)
        if problem is not None:
            raise InvalidDeclarationError(f"{self.handler} on {self.hook.value}: {problem}")

    @property
    def key(self) -> tuple[Hook, Filter | None]:
        return (self.hook, self.filter)

    def matches(self, event: HookEvent | None) -> bool:
        return filter_matches(self.filter, event)


def _filter_problem(hook: Hook, filter: Filter | None) -> str | None:
    if filter is None:
        return None
    if HOOK_SPECS[hook].filter is not _filter_kind(filter):
        return f"filters by {_filter_kind(filter).value}, which this hook point does not take"
    if not filter:
        return "filters by an empty set of kinds, so it never runs"
    return None


def subscription_problem(subscription: Subscription) -> str | None:
    spec: Final = HOOK_SPECS[subscription.hook]
    if not spec.subscribable:
        return "this hook point has no V2 subscription support yet"
    filter_problem: Final = _filter_problem(subscription.hook, subscription.filter)
    if filter_problem is not None:
        return filter_problem
    derived: Final = subscription.writes & DERIVED_ONLY
    if derived:
        return (
            f"writes {', '.join(sorted(field.value for field in derived))}, "
            "which are derived from the hook's arguments and never writable"
        )
    legacy_writes: Final = frozenset({Field.deprecated_kwargs}) if subscription.legacy else frozenset[Field]()
    forbidden: Final = subscription.writes - allowed_writes(subscription.hook, subscription.filter) - legacy_writes
    if forbidden:
        return f"writes {', '.join(sorted(field.value for field in forbidden))}, which this hook point cannot apply"
    if subscription.may_abort and not allowed_outcomes(subscription.hook, subscription.filter):
        return "may_abort is set, but this hook point allows no outcome"
    if subscription.awaited and (subscription.writes or subscription.may_abort):
        return "an awaited subscription must neither write nor abort"
    if subscription.parallel and (subscription.writes or not subscription.may_abort):
        return "parallel is only for subscriptions that may abort and write nothing"
    return None


def overlapping_hooks(subscriptions: Iterable[Subscription]) -> frozenset[Hook]:
    ordered: Final = tuple(subscriptions)
    return frozenset(
        later.hook
        for index, later in enumerate(ordered)
        if any(
            earlier.hook is later.hook and filters_overlap(earlier.filter, later.filter) for earlier in ordered[:index]
        )
    )


def subscription_for(subscriptions: Iterable[Subscription], hook: Hook, event: HookEvent | None) -> Subscription | None:
    return next(
        (subscription for subscription in subscriptions if subscription.hook is hook and subscription.matches(event)),
        None,
    )


@dataclass(frozen=True, slots=True)
class Point:
    hook: Hook
    event: HookEvent | None = None

    def __post_init__(self) -> None:
        _ = check_event(self.hook, self.event)

    @property
    def spec(self) -> EventSpec:
        return HOOK_SPECS[self.hook].events[self.event]
