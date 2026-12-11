import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import ClassVar, Final, Generic, TypeVar

from litellm.integrations.custom_logger_v3.capabilities import BoundCapabilities, CapabilityDeclaration
from litellm.integrations.custom_logger_v3.contract import Activation, FailPolicy, Hook
from litellm.integrations.custom_logger_v3.executor import Participant
from litellm.integrations.custom_logger_v3.keys import Key, KeyParseError, parse_key
from litellm.integrations.custom_logger_v3.manifest import CapabilityDecl, Manifest, OutputDecl, Selection, Subscription
from litellm.integrations.custom_logger_v3.outcomes import Ask
from litellm.integrations.custom_logger_v3.view import View

SelfT = TypeVar("SelfT", bound="CallbackV3")

_WORD_BOUNDARY: Final = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def snake_case(name: str) -> str:
    return _WORD_BOUNDARY.sub("_", name).lower()


class InvalidDeclarationError(TypeError):
    pass


@dataclass(frozen=True, slots=True)
class HandlerDecl:
    hook: Hook
    reads: tuple[Key, ...] | None
    writes: tuple[Key, ...]
    may_abort: bool
    parallel: bool
    awaited: bool
    fail_policy: FailPolicy
    deadline_ms: int | None


@dataclass(frozen=True, slots=True)
class HookHandler(Generic[SelfT]):
    decl: HandlerDecl
    ask: Callable[[SelfT, View, BoundCapabilities], object]
    on_decide: Callable[[SelfT, View, BoundCapabilities, Ask], object] | None = None

    def decide(self, step: Callable[[SelfT, View, BoundCapabilities, Ask], object]) -> "HookHandler[SelfT]":
        return replace(self, on_decide=step)

    @property
    def name(self) -> str:
        return self.ask.__name__


def _key(text: Key | str) -> Key:
    if not isinstance(text, str):
        return text
    parsed: Final = parse_key(text)
    if isinstance(parsed, KeyParseError):
        raise InvalidDeclarationError(f"{text!r} is not a v3 key: {parsed}")
    return parsed


def hook(
    hook: Hook | str,
    *,
    reads: Sequence[Key | str] | None = None,
    writes: Sequence[Key | str] = (),
    may_abort: bool = False,
    parallel: bool | None = None,
    awaited: bool = False,
    fail_policy: FailPolicy | None = None,
    deadline_ms: int | None = None,
) -> Callable[[Callable[[SelfT, View, BoundCapabilities], object]], HookHandler[SelfT]]:
    blocking: Final = bool(writes) or may_abort or awaited
    decl: Final = HandlerDecl(
        hook=Hook(hook),
        reads=None if reads is None else tuple(_key(key) for key in reads),
        writes=tuple(_key(key) for key in writes),
        may_abort=may_abort,
        parallel=(may_abort and not writes) if parallel is None else parallel,
        awaited=awaited,
        fail_policy=fail_policy or (FailPolicy.fail_closed if blocking else FailPolicy.fail_open),
        deadline_ms=deadline_ms,
    )
    return partial(HookHandler, decl)


async def _awaited(returned: object) -> object:
    return await returned if inspect.isawaitable(returned) else returned


def _own_handlers(cls: type) -> Mapping[Hook, HookHandler["CallbackV3"]]:
    found: Final = tuple(value for value in vars(cls).values() if isinstance(value, HookHandler))
    by_ask: Final = {id(handler.ask): handler for handler in found if handler.on_decide is None}
    decided: Final = {id(handler.ask): handler for handler in found if handler.on_decide is not None}
    return _by_hook(cls, tuple({**by_ask, **decided}.values()))


def _declared_handlers(cls: type) -> Mapping[Hook, HookHandler["CallbackV3"]]:
    layers: Final = tuple(_own_handlers(base) for base in cls.__mro__)
    return MappingProxyType(
        {hook: handler for hook in Hook if (handler := _nearest(layers, hook)) is not None}
    )


def _nearest(
    layers: tuple[Mapping[Hook, HookHandler["CallbackV3"]], ...], hook: Hook
) -> HookHandler["CallbackV3"] | None:
    return next((layer[hook] for layer in layers if hook in layer), None)


def _declared_capabilities(cls: type) -> Mapping[str, CapabilityDecl]:
    return MappingProxyType(
        {
            name: value.decl(name)
            for name in dir(cls)
            if isinstance(value := getattr(cls, name, None), CapabilityDeclaration)
        }
    )


def _by_hook(cls: type, handlers: tuple[HookHandler["CallbackV3"], ...]) -> Mapping[Hook, HookHandler["CallbackV3"]]:
    hooks: Final = tuple(handler.decl.hook for handler in handlers)
    duplicated: Final = sorted({hook.value for hook in hooks if hooks.count(hook) > 1})
    if duplicated:
        raise InvalidDeclarationError(f"{cls.__name__} declares more than one handler for {', '.join(duplicated)}")
    return MappingProxyType({handler.decl.hook: handler for handler in handlers})


class CallbackV3:
    name: ClassVar[str] = ""
    activation: ClassVar[Activation] = Activation.default_on
    outputs: ClassVar[tuple[OutputDecl, ...]] = ()
    handlers: ClassVar[Mapping[Hook, HookHandler["CallbackV3"]]] = MappingProxyType({})
    capabilities: ClassVar[Mapping[str, CapabilityDecl]] = MappingProxyType({})

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if not cls.name:
            cls.name = snake_case(cls.__name__)
        cls.handlers = _declared_handlers(cls)
        cls.capabilities = _declared_capabilities(cls)

    @classmethod
    def manifest(cls) -> Manifest:
        return Manifest(
            selection=Selection(name=cls.name, activation=cls.activation),
            subscriptions=tuple(_subscription(handler) for handler in cls.handlers.values()),
            outputs=cls.outputs,
            capabilities=tuple(cls.capabilities.values()),
        )

    def participant(self, hook: Hook) -> Participant | None:
        handler: Final = self.handlers.get(hook)
        if handler is None:
            return None
        decide: Final = handler.on_decide
        return Participant(
            name=self.name,
            subscription=_subscription(handler),
            fail_policy=handler.decl.fail_policy,
            deadline_ms=handler.decl.deadline_ms,
            capabilities=self.capabilities,
            ask=partial(_ask, handler.ask, self),
            decide=None if decide is None else partial(_decide, decide, self),
        )


def _subscription(handler: HookHandler[CallbackV3]) -> Subscription:
    decl: Final = handler.decl
    return Subscription(
        hook=decl.hook,
        handler=handler.name,
        reads=decl.reads,
        writes=decl.writes,
        may_abort=decl.may_abort,
        parallel=decl.parallel,
        awaited=decl.awaited,
    )


def _ask(
    step: Callable[[CallbackV3, View, BoundCapabilities], object], owner: CallbackV3, view: View, caps: BoundCapabilities
) -> Awaitable[object]:
    return _awaited(step(owner, view, caps))


def _decide(
    step: Callable[[CallbackV3, View, BoundCapabilities, Ask], object],
    owner: CallbackV3,
    view: View,
    caps: BoundCapabilities,
    asked: Ask,
) -> Awaitable[object]:
    return _awaited(step(owner, view, caps, asked))
