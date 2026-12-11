import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import replace
from itertools import chain
from types import MappingProxyType
from typing import ClassVar, Final, TypeAlias, TypeVar

from litellm.integrations.custom_logger_v2.enums import (
    RETIRED_HOOKS,
    Activation,
    CallOutcome,
    Hook,
    LifecycleKind,
    RetiredHook,
)
from litellm.integrations.custom_logger_v2.hooks import (
    Filter,
    InvalidDeclarationError,
    Subscription,
    overlapping_hooks,
)
from litellm.integrations.custom_logger_v2.keys import Key, KeyProblem, resolve_keys
from litellm.integrations.custom_logger_v2.selection import Selection

HandlerT = TypeVar("HandlerT", bound=Callable[..., object])

SubscriptionKey: TypeAlias = tuple[Hook, Filter | None]

_SUBSCRIPTION_ATTR: Final = "__custom_logger_v2_subscription__"


def _filter(outcome: CallOutcome | None, kinds: Iterable[LifecycleKind] | None) -> Filter | None:
    if outcome is not None and kinds is not None:
        raise InvalidDeclarationError("a subscription filters by on or by kinds, never both")
    return outcome if kinds is None else frozenset(kinds)


def _resolved_hook(
    hook: Hook | RetiredHook, outcome: CallOutcome | None, kinds: Iterable[LifecycleKind] | None
) -> tuple[Hook, Filter | None]:
    if isinstance(hook, Hook):
        return hook, _filter(outcome, kinds)
    if outcome is not None or kinds is not None:
        raise InvalidDeclarationError(f"{hook.value} already implies its filter, so it takes neither on nor kinds")
    return RETIRED_HOOKS[hook]


def on(
    hook: Hook | RetiredHook,
    *,
    on: CallOutcome | None = None,
    kinds: Iterable[LifecycleKind] | None = None,
    reads: Set[Key] = frozenset(),
    writes: Set[Key] = frozenset(),
    may_abort: bool = False,
    parallel: bool | None = None,
    awaited: bool = False,
) -> Callable[[HandlerT], HandlerT]:
    resolved_hook, subscription_filter = _resolved_hook(hook, on, kinds)

    def decorate(handler: HandlerT) -> HandlerT:
        declared: Final = resolve_keys(resolved_hook, subscription_filter, reads, writes)
        if isinstance(declared, KeyProblem):
            raise InvalidDeclarationError(f"{handler.__name__} on {resolved_hook.value}: {declared.message}")
        subscription: Final = Subscription(
            hook=resolved_hook,
            handler=handler.__name__,
            filter=subscription_filter,
            reads=declared.reads,
            writes=declared.writes,
            may_abort=may_abort,
            parallel=(resolved_hook is Hook.during_call and may_abort) if parallel is None else parallel,
            awaited=awaited,
        )
        setattr(handler, _SUBSCRIPTION_ATTR, subscription)
        return handler

    return decorate


def _declared_subscription(value: object) -> Subscription | None:
    marker: Final[object] = getattr(value, _SUBSCRIPTION_ATTR, None)
    return marker if isinstance(marker, Subscription) else None


def _namespace(cls: type) -> Mapping[str, object]:
    return vars(cls)


def _overlap_error(cls: type, subscriptions: Iterable[Subscription]) -> InvalidDeclarationError | None:
    overlapping: Final = sorted(hook.value for hook in overlapping_hooks(subscriptions))
    if not overlapping:
        return None
    return InvalidDeclarationError(
        f"{cls.__name__} declares handlers whose filters overlap for {', '.join(overlapping)}"
    )


def _declared_in(cls: type) -> Mapping[SubscriptionKey, Subscription]:
    declared: Final = tuple(
        replace(subscription, handler=name)
        for name, value in _namespace(cls).items()
        if (subscription := _declared_subscription(value)) is not None
    )
    overlap: Final = _overlap_error(cls, declared)
    if overlap is not None:
        raise overlap
    return MappingProxyType({subscription.key: subscription for subscription in declared})


def _nearest(layers: Sequence[Mapping[SubscriptionKey, Subscription]], key: SubscriptionKey) -> Subscription:
    return next(layer[key] for layer in layers if key in layer)


def _resolved(layers: Sequence[Mapping[SubscriptionKey, Subscription]]) -> tuple[Subscription, ...]:
    keys: Final = dict.fromkeys(chain.from_iterable(reversed(layers)))
    nearest: Final = tuple(_nearest(layers, key) for key in keys)
    return tuple(sorted(nearest, key=lambda subscription: tuple(Hook).index(subscription.hook)))


def _handler_problem(cls: type, subscription: Subscription) -> str | None:
    handler: Final[object] = getattr(cls, subscription.handler, None)
    if not callable(handler):
        return f"{subscription.handler} handles {subscription.hook.value} but is not callable"
    redeclared: Final = _declared_subscription(handler)
    if redeclared is not None and redeclared.key != subscription.key:
        return (
            f"{subscription.handler} is decorated for {redeclared.hook.value} but also inherits "
            f"the {subscription.hook.value} subscription"
        )
    blocking: Final = bool(subscription.writes) or subscription.may_abort or subscription.awaited
    if blocking and not inspect.iscoroutinefunction(handler):
        return f"{subscription.handler} must be async because it writes, may abort or is awaited"
    return None


class CustomLoggerV2:
    _own_subscriptions: ClassVar[Mapping[SubscriptionKey, Subscription]] = MappingProxyType({})
    subscriptions: ClassVar[tuple[Subscription, ...]] = ()
    request_state: ClassVar[type | None] = None
    declared_hooks: ClassVar[frozenset[Hook]] = frozenset()

    selection: Selection | None = None
    enabled_hooks: frozenset[Hook | RetiredHook] | None = None
    parallel: bool = False
    activation_overrides: Mapping[Hook | RetiredHook, Activation] = MappingProxyType({})

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        cls._own_subscriptions = _declared_in(cls)
        layers: Final = tuple(base._own_subscriptions for base in cls.__mro__ if issubclass(base, CustomLoggerV2))
        resolved: Final = _resolved(layers)
        overlap: Final = _overlap_error(cls, resolved)
        if overlap is not None:
            raise overlap
        problems: Final = tuple(
            problem for subscription in resolved if (problem := _handler_problem(cls, subscription)) is not None
        )
        if problems:
            raise InvalidDeclarationError(f"{cls.__name__}: {'; '.join(problems)}")
        cls.subscriptions = resolved
        CustomLoggerV2.declared_hooks = CustomLoggerV2.declared_hooks | {subscription.hook for subscription in resolved}
