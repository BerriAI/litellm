import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import asdict
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, Discriminator, TypeAdapter

from litellm.integrations.custom_logger_v2.call import CallContext
from litellm.integrations.custom_logger_v2.enums import (
    BY_REFERENCE,
    DERIVED_ONLY,
    Activation,
    CallOutcome,
    Field,
    FieldTier,
    Hook,
    HookValue,
    LifecycleKind,
    OptOutBy,
    Record,
    Surface,
)
from litellm.integrations.custom_logger_v2.hooks import (
    HOOK_SPECS,
    EventSpec,
    HookEvent,
    OutcomeType,
    allowed_outcomes,
    allowed_writes,
)
from litellm.integrations.custom_logger_v2.keys import (
    FIELD_HOMES,
    HOOK_VALUES,
    KEY_FIELDS,
    READ_ONLY_SURFACES,
    WRITABLE_RECORDS,
)
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2, on
from litellm.integrations.custom_logger_v2.outcomes import Abort, Patch
from litellm.integrations.custom_logger_v2.selection import Selection
from litellm.rust_bridge.execution import Execution, drive
from litellm.types.integrations.custom_logger_v2 import Strict


class RustHandle(Protocol):
    def manifest(self) -> str: ...

    def request_state(self) -> object: ...

    def handle(
        self,
        hook: str,
        event: str | None,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        state: object,
        /,
    ) -> Awaitable[object]: ...


@runtime_checkable
class HostedRust(Protocol):
    def start(
        self,
        hook: str,
        event: str | None,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        state: object,
        host: object,
        /,
    ) -> Execution: ...


@runtime_checkable
class FlushableRust(Protocol):
    def flush(self) -> Awaitable[object]: ...


def _streamless(execution: Execution, head: object) -> object:
    raise RuntimeError("a rust callback cannot open a stream")


class _Wire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WireOnFilter(_Wire):
    on: CallOutcome


class WireKindsFilter(_Wire):
    kinds: frozenset[LifecycleKind]


class WireSubscription(_Wire):
    hook: Hook
    filter: WireOnFilter | WireKindsFilter | None
    reads: frozenset[Field]
    writes: frozenset[Field]
    may_abort: bool
    parallel: bool
    awaited: bool
    activation: Activation | None


class WireSelection(_Wire):
    name: str
    aliases: frozenset[str]
    activation: Activation
    opt_out_by: frozenset[OptOutBy]
    honors_no_log: bool


class WireManifest(_Wire):
    selection: WireSelection
    subscriptions: tuple[WireSubscription, ...]
    has_request_state: bool


class _SetOp(_Wire):
    op: Literal["set"]
    field: Field
    value: object


class _MergeOp(_Wire):
    op: Literal["merge"]
    field: Field
    keys: Mapping[str, object]


class _WirePatch(_Wire):
    ops: tuple[Annotated[_SetOp | _MergeOp, Discriminator("op")], ...]


class WireAbortError(_Wire):
    kind: str
    fields: Mapping[str, object]


class WireAbort(_Wire):
    status: int
    message: str
    code: str | None
    headers: Mapping[str, str]
    error: WireAbortError | None = None


class _WireVerdict(_Wire):
    patch: _WirePatch | None = None
    abort: WireAbort | None = None


_VERDICT: Final[TypeAdapter[_WireVerdict | None]] = TypeAdapter(_WireVerdict | None)

AbortErrorFactory: TypeAlias = Callable[[WireAbort], Exception]

_LOGGER: Final = logging.getLogger("LiteLLM")

ABORT_ERRORS: Final[dict[str, AbortErrorFactory]] = {}  # mutable-ok: each port registers its error kind at import


def register_abort_error(kind: str, factory: AbortErrorFactory) -> None:
    ABORT_ERRORS[kind] = factory


def _patch(wire: _WirePatch) -> Patch:
    patch: Patch = Patch()  # rebind-ok: built one op at a time
    for op in wire.ops:
        patch = patch.set(op.field, op.value) if isinstance(op, _SetOp) else patch.merge(op.field, op.keys)
    return patch


def _exception(wire: WireAbort) -> Exception | None:
    if wire.error is None:
        return None
    factory: Final = ABORT_ERRORS.get(wire.error.kind)
    if factory is None:
        _LOGGER.error("no abort error is registered for kind %r, raising the generic abort error", wire.error.kind)
        return None
    return factory(wire)


def verdict(returned: object) -> Patch | Abort | None:
    wire: Final = _VERDICT.validate_python(returned)
    if wire is None:
        return None
    if wire.abort is not None:
        return Abort(
            status=wire.abort.status,
            message=wire.abort.message,
            code=wire.abort.code,
            headers=wire.abort.headers,
            exception=_exception(wire.abort),
        )
    return None if wire.patch is None else _patch(wire.patch)


def _plain(value: object) -> object:
    if isinstance(value, Strict):
        return value.model_dump(mode="python")
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, tuple):
        return tuple(map(_plain, value))  # pyright: ignore[reportUnknownArgumentType]  # a typed field's tuple of records or scalars
    return value


_ABSENT: Final = object()


class RustState:
    __slots__ = ("handle",)
    rust: ClassVar[RustHandle]

    def __init__(self) -> None:
        self.handle: Final = type(self).rust.request_state()


Projection: TypeAlias = Callable[[object], object]

NO_PROJECTIONS: Final[Mapping[Field, Projection]] = MappingProxyType({})


class RustLogger(CustomLoggerV2):
    def __init__(
        self, rust: RustHandle, projections: Mapping[Field, Projection] = NO_PROJECTIONS, host: object = None
    ) -> None:
        self.rust: Final = rust
        self.projections: Final = projections
        self.host: Final = host

    async def run_rust(
        self, hook: Hook, reads: frozenset[Field], view: object, ctx: CallContext[object]
    ) -> Patch | Abort | None:
        fields: Final = {
            field.value: self.projections.get(field, _plain)(value)
            for field in reads
            if (value := getattr(view, field.value, _ABSENT)) is not _ABSENT
        }
        call: Final = None if ctx.call is None else asdict(ctx.call)
        state: Final = ctx.state.handle if isinstance(ctx.state, RustState) else None
        return verdict(await self._handled(hook, ctx.event, fields, call, state))

    async def flush_rust(self) -> None:
        if isinstance(self.rust, FlushableRust):
            _ = await self.rust.flush()

    def _handled(
        self,
        hook: Hook,
        event: HookEvent | None,
        fields: Mapping[str, object],
        call: Mapping[str, object] | None,
        state: object,
    ) -> Awaitable[object]:
        event_name: Final = None if event is None else event.value
        if self.host is None:
            return self.rust.handle(hook.value, event_name, fields, call, state)
        if not isinstance(self.rust, HostedRust):
            raise TypeError(f"{type(self.rust).__name__} cannot serve host calls")
        return drive(self.rust.start(hook.value, event_name, fields, call, state, self.host), _streamless)


def _handler(
    hook: Hook, reads: frozenset[Field]
) -> Callable[[RustLogger, object, CallContext[object]], Awaitable[Patch | Abort | None]]:
    async def handle(self: RustLogger, view: object, ctx: CallContext[object]) -> Patch | Abort | None:
        return await self.run_rust(hook, reads, view, ctx)

    return handle


def _handler_name(subscription: WireSubscription) -> str:
    match subscription.filter:
        case WireOnFilter():
            return f"on_{subscription.hook.value}_{subscription.filter.on.value}"
        case WireKindsFilter():
            return f"on_{subscription.hook.value}_{'_'.join(sorted(kind.value for kind in subscription.filter.kinds))}"
        case None:
            return f"on_{subscription.hook.value}"


def _namespace(rust: RustHandle, manifest: WireManifest) -> dict[str, object]:  # mutable-ok: class namespace
    subscriptions: Final = manifest.subscriptions
    handlers: Final[dict[str, object]] = {  # mutable-ok: class namespace
        _handler_name(subscription): on(
            subscription.hook,
            on=subscription.filter.on if isinstance(subscription.filter, WireOnFilter) else None,
            kinds=subscription.filter.kinds if isinstance(subscription.filter, WireKindsFilter) else None,
            reads=subscription.reads,
            writes=subscription.writes,
            may_abort=subscription.may_abort,
            parallel=subscription.parallel,
            awaited=subscription.awaited,
        )(_handler(subscription.hook, subscription.reads))
        for subscription in subscriptions
    }
    selection: Final = manifest.selection
    return {
        **handlers,
        "selection": Selection(
            name=selection.name,
            aliases=selection.aliases,
            activation=selection.activation,
            opt_out_by=selection.opt_out_by,
            honors_no_log=selection.honors_no_log,
        ),
        "activation_overrides": MappingProxyType(
            {s.hook: s.activation for s in subscriptions if s.activation is not None}
        ),
        "request_state": (
            type(f"{selection.name}_state", (RustState,), {"rust": rust, "__slots__": ()})
            if manifest.has_request_state
            else None
        ),
    }


def rust_logger(
    rust: RustHandle,
    projections: Mapping[Field, Projection] = NO_PROJECTIONS,
    host: object = None,
    base: type[RustLogger] = RustLogger,
) -> RustLogger:
    manifest: Final = WireManifest.model_validate_json(rust.manifest())
    cls: Final = type(manifest.selection.name, (base,), _namespace(rust, manifest))
    return cls(rust, projections, host)


async def flush_rust_loggers(callbacks: Iterable[object]) -> None:
    loggers: Final = tuple(
        {id(callback): callback for callback in callbacks if isinstance(callback, RustLogger)}.values()
    )
    results: Final = await asyncio.gather(*(logger.flush_rust() for logger in loggers), return_exceptions=True)
    for logger, result in zip(loggers, results, strict=True):
        if isinstance(result, BaseException):
            _LOGGER.error("flushing rust callback %s failed: %r", type(logger).__name__, result, exc_info=result)


def _names(fields: frozenset[Field]) -> list[str]:  # mutable-ok: a JSON row
    return sorted(field.value for field in fields)


def _outcome_names(outcomes: frozenset[OutcomeType]) -> list[str]:  # mutable-ok: a JSON row
    return sorted(outcome.__name__.lower() for outcome in outcomes)


def _event_row(event: HookEvent | None, spec: EventSpec) -> Mapping[str, object]:
    return {
        "name": None if event is None else event.value,
        "writes": _names(spec.writes),
        "outcomes": _outcome_names(spec.outcomes),
    }


def _hook_row(bit: int, hook: Hook) -> Mapping[str, object]:
    spec: Final = HOOK_SPECS[hook]
    return {
        "name": hook.value,
        "bit": bit,
        "request_path": spec.request_path,
        "subscribable": spec.subscribable,
        "filter": None if spec.filter is None else spec.filter.value,
        "writes": _names(allowed_writes(hook, None)),
        "outcomes": _outcome_names(allowed_outcomes(hook, None)),
        "events": [_event_row(event, event_spec) for event, event_spec in spec.events.items() if event is not None],
    }


def _home(field: Field) -> Mapping[str, str]:
    match FIELD_HOMES[field]:
        case None:
            return {"kind": "private"}
        case Surface() as surface:
            return {"kind": "surface", "name": surface.value}
        case Record() as record:
            return {"kind": "record", "name": record.value}
        case HookValue() as value:
            return {"kind": "hook_value", "name": value.value}


def contract_table() -> Mapping[str, object]:
    return {
        "hooks": [_hook_row(bit, hook) for bit, hook in enumerate(Hook)],
        "call_outcomes": [outcome.value for outcome in CallOutcome],
        "lifecycle_kinds": [kind.value for kind in LifecycleKind],
        "fields": [
            {"name": field.value, "bit": field.bit, "tier": field.tier.name, "home": _home(field)} for field in Field
        ],
        "surfaces": [
            {
                "name": surface.value,
                "writable": surface not in READ_ONLY_SURFACES,
                "fields": _names(KEY_FIELDS[surface]),
            }
            for surface in Surface
        ],
        "records": [
            {"name": record.value, "writable": record in WRITABLE_RECORDS, "fields": _names(KEY_FIELDS[record])}
            for record in Record
        ],
        "hook_values": [
            {
                "name": value.value,
                "hook": spec.hook.value,
                "writable": spec.writable,
                "fields": _names(KEY_FIELDS[value]),
            }
            for value, spec in HOOK_VALUES.items()
        ],
        "tiers": [{"name": tier.name, "rank": tier.value} for tier in FieldTier],
        "derived_only": sorted(field.value for field in DERIVED_ONLY),
        "by_reference": sorted(field.value for field in BY_REFERENCE),
        "activations": [activation.value for activation in Activation],
        "opt_out_by": [scope.value for scope in OptOutBy],
    }


__all__ = [
    "ABORT_ERRORS",
    "FlushableRust",
    "HostedRust",
    "Projection",
    "RustHandle",
    "RustLogger",
    "RustState",
    "WireAbort",
    "contract_table",
    "flush_rust_loggers",
    "register_abort_error",
    "rust_logger",
    "verdict",
]
