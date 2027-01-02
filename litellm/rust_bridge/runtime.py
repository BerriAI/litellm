from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final, Generic, NoReturn, TypeAlias, TypeVar

from typing_extensions import assert_never

from litellm._logging import redact_aws_sigv4_echoes
from litellm.exceptions import APIError
from litellm.rust_bridge import _rust
from litellm.rust_bridge.bindings import NativeBinding
from litellm.rust_bridge.catalog import Route, RouteContext, Rules, decision
from litellm.rust_bridge.configuration import Decision
from litellm.rust_bridge.response_metadata import mark_rust_response

NativeT = TypeVar("NativeT")
ResultT = TypeVar("ResultT")
ErrorT = TypeVar("ErrorT", bound=BaseException)

# Routes that make real egress calls — upstream_proxy must be honoured or refused.
# Token counter and tokenizer are local operations with no outbound connection.
_EGRESS_ROUTES: Final = frozenset(Route) - frozenset({Route.TOKEN_COUNTER, Route.TOKENIZER})


@dataclass(frozen=True, slots=True)
class RustHandled(Generic[ResultT]):
    value: ResultT


@dataclass(frozen=True, slots=True)
class RustDeclined:
    reason: str


@dataclass(frozen=True, slots=True)
class RustUnavailable:
    pass


RustAttempt: TypeAlias = RustHandled[ResultT] | RustDeclined | RustUnavailable


@dataclass(frozen=True, slots=True)
class BridgeErrorContext:
    route: str
    provider: str
    model: str


@dataclass(frozen=True, slots=True)
class NoPythonImplementation:
    pass


NO_PYTHON: Final = NoPythonImplementation()


class NoPythonImplementationError(RuntimeError):
    pass


def _guard_upstream_proxy(context: RouteContext, selected: Decision) -> None:
    """Refuse egress routes dispatched to Rust when an upstream proxy is active.

    The Rust bridge manages its own HTTP client and cannot honour the
    upstream_proxy ContextVar.  Silently skipping it would let traffic leave
    through the wrong path, so we raise instead.
    """
    if selected is Decision.PYTHON:
        return
    if context.route not in _EGRESS_ROUTES:
        return
    from litellm.llms.custom_httpx.upstream_proxy import current_upstream_proxy

    if current_upstream_proxy() is not None:
        remedy: Final = (
            "This route runs only on the Rust bridge, so remove upstream_proxy from this deployment."
            if selected is Decision.RUST_REQUIRED
            else "Set LITELLM_RUST=false to route this deployment through Python."
        )
        raise ValueError(
            f"upstream_proxy cannot be used with {context.route.value} when the Rust bridge handles it "
            f"(provider={context.provider!r}, model={context.model!r}). {remedy}"
        )


def run(
    context: RouteContext,
    *,
    binding: NativeBinding[NativeT],
    native: Callable[[NativeT], ResultT],
    python: Callable[[], ResultT] | NoPythonImplementation,
    rules: Rules | None = None,
) -> ResultT:
    selected: Final = decision(context, rules)
    _guard_upstream_proxy(context, selected)
    if isinstance(python, NoPythonImplementation):
        _require_rust(context, selected)
        return _required(_attempt_native(context, binding, native), context)
    match selected:
        case Decision.PYTHON:
            return python()
        case Decision.RUST_WITH_FALLBACK | Decision.RUST_REQUIRED:
            result: Final = _attempt_native(context, binding, native)
            if isinstance(result, RustHandled) or selected is Decision.RUST_REQUIRED:
                return _required(result, context)
            return python()
        case _:
            assert_never(selected)


async def arun(
    context: RouteContext,
    *,
    binding: NativeBinding[NativeT],
    native: Callable[[NativeT], Awaitable[ResultT]],
    python: Callable[[], Awaitable[ResultT]] | NoPythonImplementation,
    rules: Rules | None = None,
) -> ResultT:
    selected: Final = decision(context, rules)
    _guard_upstream_proxy(context, selected)
    if isinstance(python, NoPythonImplementation):
        _require_rust(context, selected)
        return _required(await _aattempt_native(context, binding, native), context)
    match selected:
        case Decision.PYTHON:
            return await python()
        case Decision.RUST_WITH_FALLBACK | Decision.RUST_REQUIRED:
            result: Final = await _aattempt_native(context, binding, native)
            if isinstance(result, RustHandled) or selected is Decision.RUST_REQUIRED:
                return _required(result, context)
            return await python()
        case _:
            assert_never(selected)


def _require_rust(context: RouteContext, selected: Decision) -> None:
    if selected is not Decision.RUST_REQUIRED:
        raise NoPythonImplementationError(
            f"{context.route.value} has no Python implementation, so its catalog rules must resolve to "
            f"RUST_REQUIRED, but provider={context.provider!r} model={context.model!r} resolved to {selected.name}"
        )


def _attempt_native(
    context: RouteContext, binding: NativeBinding[NativeT], native: Callable[[NativeT], ResultT]
) -> RustAttempt[ResultT]:
    loaded: Final = binding.load()
    return attempt(
        native_call=None if loaded is None else lambda: native(loaded),
        adapt=_identity,
        context=_error_context(context),
    )


async def _aattempt_native(
    context: RouteContext, binding: NativeBinding[NativeT], native: Callable[[NativeT], Awaitable[ResultT]]
) -> RustAttempt[ResultT]:
    loaded: Final = binding.load()
    return await aattempt(
        native_call=None if loaded is None else lambda: native(loaded),
        adapt=_identity,
        context=_error_context(context),
    )


def _required(result: RustAttempt[ResultT], context: RouteContext) -> ResultT:
    if isinstance(result, RustHandled):
        return mark_rust_response(result.value, context.route)
    _raise_required(result, _error_context(context))


def _identity(value: ResultT) -> ResultT:
    return value


def _error_context(context: RouteContext) -> BridgeErrorContext:
    return BridgeErrorContext(route=context.route.value, provider=context.provider or "", model=context.model or "")


def attempt(
    *,
    native_call: Callable[[], NativeT] | None,
    adapt: Callable[[NativeT], ResultT],
    context: BridgeErrorContext,
) -> RustAttempt[ResultT]:
    if native_call is None:
        return RustUnavailable()
    try:
        value: Final = native_call()
    except _rust.RustBridgeDeclined as error:
        return RustDeclined(reason=_decline_reason(error))
    except _rust.RustUpstreamError as error:
        raise _upstream_failure(error, context) from without_signing_details(error)
    return RustHandled(adapt(value))


async def aattempt(
    *,
    native_call: Callable[[], Awaitable[NativeT]] | None,
    adapt: Callable[[NativeT], ResultT],
    context: BridgeErrorContext,
) -> RustAttempt[ResultT]:
    if native_call is None:
        return RustUnavailable()
    try:
        value: Final = await native_call()
    except _rust.RustBridgeDeclined as error:
        return RustDeclined(reason=_decline_reason(error))
    except _rust.RustUpstreamError as error:
        raise _upstream_failure(error, context) from without_signing_details(error)
    return RustHandled(adapt(value))


def without_signing_details(error: ErrorT) -> ErrorT:
    args: Final[tuple[object, ...]] = error.args
    error.args = tuple(  # rebind-ok: a chained native error keeps its status and headers, not AWS's signing echo
        redact_aws_sigv4_echoes(arg) if isinstance(arg, str) else arg for arg in args
    )
    return error


def _decline_reason(error: BaseException) -> str:
    reason: Final[object] = error.args[0] if error.args else str(error)
    return reason if isinstance(reason, str) else str(reason)


def _raise_required(
    result: RustDeclined | RustUnavailable,
    context: BridgeErrorContext,
) -> NoReturn:
    raise RuntimeError(f"Rust {context.route} bridge {_required_reason(result)}")


def _required_reason(result: RustDeclined | RustUnavailable) -> str:
    match result:
        case RustUnavailable():
            return "is unavailable"
        case RustDeclined(reason=reason):
            return f"declined the request: {reason}"


def _upstream_failure(error: BaseException, context: BridgeErrorContext) -> APIError:
    args: Final[tuple[object, ...]] = error.args
    status_value: Final = args[0] if args else 0
    message_value: Final = args[1] if len(args) > 1 else str(error)
    status: Final = status_value if isinstance(status_value, int) else 0
    message: Final = message_value if isinstance(message_value, str) else str(message_value)
    return APIError(
        status_code=status or 500,
        message=f"litellm rust {context.route}: {redact_aws_sigv4_echoes(message)}",
        llm_provider=context.provider,
        model=context.model,
    )
