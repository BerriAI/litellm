from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import pytest

from litellm.integrations.custom_logger_v2 import (
    Abort,
    Activation,
    CallContext,
    CallOutcome,
    CustomLoggerV2,
    Field,
    Hook,
    InvalidDeclarationError,
    LifecycleKind,
    Patch,
    Selection,
    Subscription,
    build_manifest,
    on,
)
from litellm.integrations.custom_logger_v2.hooks import Filter

F = Field
ATTEMPT_ENDED = frozenset({LifecycleKind.attempt_ended})
CALL_ENDED = frozenset({LifecycleKind.call_ended})


def _sub(subscriptions: tuple[Subscription, ...], hook: Hook, filter: Filter | None = None) -> Subscription:
    return next(subscription for subscription in subscriptions if subscription.key == (hook, filter))


class Prometheus(CustomLoggerV2):
    @on(
        Hook.lifecycle_event,
        kinds=(LifecycleKind.attempt_ended,),
        reads={F.outcome, F.deployment, F.key_identity, F.usage, F.cost, F.request_tags},
    )
    async def attempt_ended(self, view: object, ctx: CallContext[None]) -> None: ...

    @on(
        Hook.lifecycle_event,
        kinds=(LifecycleKind.call_ended,),
        reads={F.outcome, F.deployment, F.key_identity, F.error},
    )
    async def call_ended(self, view: object, ctx: CallContext[None]) -> None: ...


class PiiMask(CustomLoggerV2):
    @dataclass
    class request_state:
        tokens: dict[str, str] = field(default_factory=dict)

    @on(Hook.pre_call, reads={F.messages}, writes={F.messages}, may_abort=True)
    async def mask(self, view: object, ctx: CallContext[object]) -> Patch | None: ...

    @on(Hook.post_call, on=CallOutcome.success, reads={F.response}, writes={F.response})
    async def unmask(self, view: object, ctx: CallContext[object]) -> Patch | None: ...


class ParallelRequestLimiter(CustomLoggerV2):
    selection = Selection("parallel_request_limiter", activation=Activation.required)

    @on(Hook.pre_call, reads={F.key_identity}, may_abort=True)
    async def acquire(self, view: object, ctx: CallContext[None]) -> Abort | None: ...

    @on(Hook.response_headers, reads={F.key_identity}, writes={F.response_headers})
    async def headers(self, view: object, ctx: CallContext[None]) -> Patch: ...

    @on(Hook.lifecycle_event, kinds=(LifecycleKind.call_ended,), reads={F.key_identity, F.usage, F.outcome})
    async def release(self, view: object, ctx: CallContext[None]) -> None: ...


def test_prometheus_example_declares_two_read_only_lifecycle_subscriptions() -> None:
    assert Prometheus.subscriptions == (
        Subscription(
            hook=Hook.lifecycle_event,
            handler="attempt_ended",
            filter=ATTEMPT_ENDED,
            reads=frozenset({F.outcome, F.deployment, F.key_identity, F.usage, F.cost, F.request_tags}),
        ),
        Subscription(
            hook=Hook.lifecycle_event,
            handler="call_ended",
            filter=CALL_ENDED,
            reads=frozenset({F.outcome, F.deployment, F.key_identity, F.error}),
        ),
    )


def test_pii_mask_example_declares_its_writes_and_request_state() -> None:
    assert PiiMask.subscriptions == (
        Subscription(
            hook=Hook.pre_call,
            handler="mask",
            reads=frozenset({F.messages}),
            writes=frozenset({F.messages}),
            may_abort=True,
        ),
        Subscription(
            hook=Hook.post_call,
            handler="unmask",
            filter=CallOutcome.success,
            reads=frozenset({F.response}),
            writes=frozenset({F.response}),
        ),
    )
    assert build_manifest(PiiMask()).request_state is PiiMask.request_state


def test_parallel_request_limiter_example_is_required_and_aborts_without_writing() -> None:
    manifest = build_manifest(ParallelRequestLimiter())
    assert manifest.selection == Selection("parallel_request_limiter", activation=Activation.required)
    assert manifest.subscriptions == (
        Subscription(hook=Hook.pre_call, handler="acquire", reads=frozenset({F.key_identity}), may_abort=True),
        Subscription(
            hook=Hook.response_headers,
            handler="headers",
            reads=frozenset({F.key_identity}),
            writes=frozenset({F.response_headers}),
        ),
        Subscription(
            hook=Hook.lifecycle_event,
            handler="release",
            filter=CALL_ENDED,
            reads=frozenset({F.key_identity, F.usage, F.outcome}),
        ),
    )


def test_a_declaration_the_hook_rejects_fails_when_the_class_is_defined() -> None:
    with pytest.raises(InvalidDeclarationError, match="writes response, which this hook point cannot apply"):

        class Broken(CustomLoggerV2):
            @on(Hook.pre_call, writes={F.response})
            async def handle(self, view: object, ctx: CallContext[None]) -> None: ...


def test_during_call_abort_subscriptions_are_parallel_unless_they_opt_out() -> None:
    class Moderation(CustomLoggerV2):
        @on(Hook.during_call, reads={F.messages}, may_abort=True)
        async def moderate(self, view: object, ctx: CallContext[None]) -> Abort | None: ...

    class SerialModeration(CustomLoggerV2):
        @on(Hook.during_call, reads={F.messages}, may_abort=True, parallel=False)
        async def moderate(self, view: object, ctx: CallContext[None]) -> Abort | None: ...

    class Watcher(CustomLoggerV2):
        @on(Hook.during_call, reads={F.messages})
        async def watch(self, view: object, ctx: CallContext[None]) -> None: ...

    assert _sub(Moderation.subscriptions, Hook.during_call).parallel is True
    assert _sub(SerialModeration.subscriptions, Hook.during_call).parallel is False
    assert _sub(Watcher.subscriptions, Hook.during_call).parallel is False


def test_pre_call_abort_subscriptions_stay_serial_by_default() -> None:
    assert _sub(ParallelRequestLimiter.subscriptions, Hook.pre_call).parallel is False


def test_two_handlers_for_one_hook_in_one_class_are_rejected() -> None:
    with pytest.raises(InvalidDeclarationError, match="handlers whose filters overlap for pre_call"):

        class Twice(CustomLoggerV2):
            @on(Hook.pre_call, reads={F.messages})
            async def first(self, view: object, ctx: CallContext[None]) -> None: ...

            @on(Hook.pre_call, reads={F.metadata})
            async def second(self, view: object, ctx: CallContext[None]) -> None: ...


@pytest.mark.parametrize(
    ("hook", "writes", "may_abort", "awaited"),
    [
        (Hook.pre_call, frozenset({F.metadata}), False, False),
        (Hook.pre_call, frozenset[Field](), True, False),
        (Hook.post_call, frozenset[Field](), False, True),
    ],
)
def test_sync_handler_that_blocks_the_request_is_rejected(
    hook: Hook, writes: frozenset[Field], may_abort: bool, awaited: bool
) -> None:
    with pytest.raises(InvalidDeclarationError, match="handle must be async"):

        class Sync(CustomLoggerV2):
            @on(hook, writes=writes, may_abort=may_abort, awaited=awaited)
            def handle(self, view: object, ctx: CallContext[None]) -> None: ...


def test_sync_handler_is_allowed_for_off_path_reads() -> None:
    class SyncLogger(CustomLoggerV2):
        @on(Hook.lifecycle_event, kinds=(LifecycleKind.attempt_ended,), reads={F.usage})
        def log(self, view: object, ctx: CallContext[None]) -> None: ...

    assert _sub(SyncLogger.subscriptions, Hook.lifecycle_event, ATTEMPT_ENDED).handler == "log"


async def test_undecorated_override_keeps_the_parent_subscription_and_runs_the_override() -> None:
    override_patch = Patch().set(F.messages, ["masked"])

    class Masked(PiiMask):
        async def mask(self, view: object, ctx: CallContext[object]) -> Patch | None:
            return override_patch

    subscription = _sub(Masked.subscriptions, Hook.pre_call)
    handler: Callable[[object, CallContext[object]], Awaitable[Patch | None]] = getattr(Masked(), subscription.handler)
    assert subscription is _sub(PiiMask.subscriptions, Hook.pre_call)
    assert await handler(None, CallContext(hook=Hook.pre_call, call=None, state=None)) is override_patch


def test_redecorated_override_replaces_the_parent_subscription() -> None:
    class WiderMask(PiiMask):
        @on(Hook.pre_call, reads={F.messages, F.tools}, writes={F.messages, F.tools}, may_abort=True)
        async def mask(self, view: object, ctx: CallContext[object]) -> Patch | None: ...

    assert _sub(WiderMask.subscriptions, Hook.pre_call).writes == frozenset({F.messages, F.tools})
    assert _sub(WiderMask.subscriptions, Hook.post_call, CallOutcome.success) is _sub(
        PiiMask.subscriptions, Hook.post_call, CallOutcome.success
    )


def test_new_handler_for_an_inherited_hook_replaces_the_parent_handler() -> None:
    class Renamed(PiiMask):
        @on(Hook.pre_call, reads={F.messages})
        async def inspect_only(self, view: object, ctx: CallContext[object]) -> None: ...

    assert _sub(Renamed.subscriptions, Hook.pre_call) == Subscription(
        hook=Hook.pre_call, handler="inspect_only", reads=frozenset({F.messages})
    )


def test_redecorating_an_inherited_handler_for_another_hook_is_rejected() -> None:
    with pytest.raises(InvalidDeclarationError, match="mask is decorated for pre_route but also inherits"):

        class Moved(PiiMask):
            @on(Hook.pre_route, reads={F.messages})
            async def mask(self, view: object, ctx: CallContext[object]) -> Patch | None: ...


def test_replacing_an_inherited_handler_with_a_non_callable_is_rejected() -> None:
    with pytest.raises(InvalidDeclarationError, match="unmask handles post_call but is not callable"):

        class Removed(PiiMask):
            unmask = None  # pyright: ignore[reportAssignmentType]  # the test removes the handler on purpose


def test_multiple_inheritance_merges_hooks_and_the_nearest_class_wins() -> None:
    class Masking(CustomLoggerV2):
        @on(Hook.pre_call, reads={F.messages}, writes={F.messages})
        async def mask(self, view: object, ctx: CallContext[None]) -> Patch | None: ...

    class Auditing(CustomLoggerV2):
        @on(Hook.lifecycle_event, kinds=(LifecycleKind.call_ended,), reads={F.outcome})
        async def audit(self, view: object, ctx: CallContext[None]) -> None: ...

        @on(Hook.pre_call, reads={F.metadata})
        async def peek(self, view: object, ctx: CallContext[None]) -> None: ...

    class MaskingAudit(Masking, Auditing):
        pass

    assert MaskingAudit.subscriptions == (
        _sub(Masking.subscriptions, Hook.pre_call),
        _sub(Auditing.subscriptions, Hook.lifecycle_event, CALL_ENDED),
    )


def test_success_and_failure_handlers_for_one_hook_live_side_by_side() -> None:
    class Settles(CustomLoggerV2):
        @on(Hook.post_call, on=CallOutcome.success, awaited=True)
        async def succeeded(self, view: object, ctx: CallContext[None]) -> None: ...

        @on(Hook.post_call, on=CallOutcome.failure, writes={F.error})
        async def failed(self, view: object, ctx: CallContext[None]) -> None: ...

    assert {(subscription.filter, subscription.handler) for subscription in Settles.subscriptions} == {
        (CallOutcome.success, "succeeded"),
        (CallOutcome.failure, "failed"),
    }


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"on": CallOutcome.success}, {"on": CallOutcome.success}),
        ({}, {"on": CallOutcome.failure}),
    ],
)
def test_post_call_handlers_whose_outcomes_overlap_are_rejected(
    first: dict[str, CallOutcome], second: dict[str, CallOutcome]
) -> None:
    with pytest.raises(InvalidDeclarationError, match="handlers whose filters overlap for post_call"):

        class Overlapping(CustomLoggerV2):
            @on(Hook.post_call, **first)
            async def one(self, view: object, ctx: CallContext[None]) -> None: ...

            @on(Hook.post_call, **second)
            async def two(self, view: object, ctx: CallContext[None]) -> None: ...


def test_lifecycle_handlers_sharing_a_kind_are_rejected_and_disjoint_ones_are_kept() -> None:
    class Disjoint(CustomLoggerV2):
        @on(Hook.lifecycle_event, kinds={LifecycleKind.attempt_ended})
        async def ended(self, view: object, ctx: CallContext[None]) -> None: ...

        @on(Hook.lifecycle_event, kinds={LifecycleKind.router_event, LifecycleKind.audit_event})
        async def routed(self, view: object, ctx: CallContext[None]) -> None: ...

    assert [subscription.handler for subscription in Disjoint.subscriptions] == ["ended", "routed"]
    with pytest.raises(InvalidDeclarationError, match="handlers whose filters overlap for lifecycle_event"):

        class Shared(Disjoint):
            @on(Hook.lifecycle_event, kinds={LifecycleKind.audit_event})
            async def audited(self, view: object, ctx: CallContext[None]) -> None: ...


def test_a_subclass_adding_an_unfiltered_handler_over_an_inherited_outcome_handler_is_rejected() -> None:
    with pytest.raises(InvalidDeclarationError, match="handlers whose filters overlap for post_call"):

        class Everything(PiiMask):
            @on(Hook.post_call)
            async def every_end(self, view: object, ctx: CallContext[object]) -> None: ...


def test_a_handler_filtered_by_both_an_outcome_and_kinds_is_rejected() -> None:
    with pytest.raises(InvalidDeclarationError, match="never both"):
        _ = on(Hook.post_call, on=CallOutcome.success, kinds={LifecycleKind.attempt_ended})
