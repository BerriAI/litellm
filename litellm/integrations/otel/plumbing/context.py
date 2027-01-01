"""Trace-context + Baggage helpers."""

import os
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar, Token
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from opentelemetry import baggage
from opentelemetry.context import Context, attach, detach, get_current
from opentelemetry.trace import (
    INVALID_SPAN,
    Link,
    NonRecordingSpan,
    Span,
    SpanContext,
    get_current_span,
    set_span_in_context,
)
from opentelemetry.trace.propagation.tracecontext import (
    TraceContextTextMapPropagator,
)

from litellm._internal_context import in_post_response_phase
from litellm.integrations.otel.model.metadata import usable_user_id
from litellm.integrations.otel.model.semconv import HTTP, User

if TYPE_CHECKING:
    from litellm.integrations.otel.model.destination import OtelDestination

_PROPAGATOR: Final = TraceContextTextMapPropagator()
_W3C_TRACE_HEADERS: Final = frozenset(("traceparent", "tracestate"))
_request_traces_excluded: Final[ContextVar[bool]] = ContextVar("litellm_otel_request_traces_excluded", default=False)


def request_traces_excluded() -> bool:
    return _request_traces_excluded.get()


@contextmanager
def request_trace_scope(excluded: bool) -> Generator[None]:
    token: Final = _request_traces_excluded.set(excluded)
    try:
        yield
    finally:
        _request_traces_excluded.reset(token)


# The request's root span — the FastAPI-owned SERVER span — captured ONCE when the
# proxy first resolves it, so request-level spans (the LLM call, guardrails) can
# parent to it EXPLICITLY instead of to whatever span happens to be active at the
# instant they are emitted. Ambient-only parenting (``get_current_span()``) is
# wrong at two boundaries:
#   * inside the ``auth`` phase span the active span is the auth span, so an LLM /
#     guardrail span emitted there would nest under auth instead of being its
#     sibling; and
#   * in a detached success task (pass-through logs success from a fire-and-forget
#     ``asyncio.create_task``) the server span may not be active at all, orphaning
#     the span into a brand-new trace.
# A ``ContextVar`` (not a request attribute) so it rides the request task's context
# and is inherited by ``asyncio.create_task`` children — i.e. the async logging
# callbacks that close the span. It is never reset: the contextvar dies with the
# request task, so there is nothing to leak.
_request_root_span: Final["ContextVar[Span | None]"] = ContextVar("litellm_otel_request_root_span", default=None)


def set_request_root_span(span: Span) -> None:
    """Anchor the request's root (server) span for explicit child parenting.

    No-ops for a non-recordable span so a bad capture can never replace a good one
    with a phantom parent. Idempotent — the proxy captures the same server span at
    more than one entry point.
    """
    if is_recordable_span(span):
        _request_root_span.set(span)


def request_root_span() -> "Span | None":
    """The anchored request root span, or ``None`` outside a proxy request."""
    span: Final = _request_root_span.get()
    return span if is_recordable_span(span) else None


def request_root_http_route() -> str | None:
    """``http.route`` exactly as the request's root SERVER span reports it.

    Read off the span rather than re-derived, so the LLM call span cannot disagree
    with its own parent about which endpoint served the request: the template the
    instrumentation matched, or the literal path where
    ``mount._passthrough_span_name_hook`` rewrote it, are already in the attribute.
    An MCP call anchors that same server span, so it reports the ``/mcp`` mount
    point the instrumentation matched. Attributes stay readable after a span ends,
    so this answers just as well from the async logging callback.

    None when no server span is anchored, which is the SDK path and any deployment
    where the FastAPI instrumentation did not mount.
    """
    span: Final = request_root_span()
    from opentelemetry.sdk.trace import ReadableSpan

    route: Final = span.attributes.get(HTTP.ROUTE) if isinstance(span, ReadableSpan) and span.attributes else None
    return route if isinstance(route, str) and route else None


_litellm_server_span: Final["ContextVar[Span | None]"] = ContextVar(
    "litellm_otel_traceresponse_server_span", default=None
)


def claim_server_span(span: Span) -> None:
    _litellm_server_span.set(span)


def claimed_server_span() -> "Span | None":
    return _litellm_server_span.get()


# The W3C trace-context carrier (``traceparent``/``tracestate``/``baggage``) the
# MCP client propagated in the current request's ``params._meta``. The MCP gateway
# sets it per message so the MCP span can record the client's span as a span
# link. A ``ContextVar`` because, like the root-span anchor, it must
# ride the request task and be readable by the inline success-logging callback.
_mcp_message_trace_carrier: Final["ContextVar[Mapping[str, str] | None]"] = ContextVar(
    "litellm_otel_mcp_message_trace_carrier", default=None
)


def set_mcp_message_trace_carrier(
    carrier: "Mapping[str, str] | None",
) -> "Token[Mapping[str, str] | None]":
    """Stash the current MCP message's propagated trace-context carrier.

    Returns the reset token; the caller must reset it once the message is handled
    so the carrier never leaks to the next message on the same session task.
    """
    return _mcp_message_trace_carrier.set(carrier)


def reset_mcp_message_trace_carrier(token: "Token[Mapping[str, str] | None]") -> None:
    _mcp_message_trace_carrier.reset(token)


# The transport span of the HTTP request carrying the CURRENT MCP message.
#
# ``_request_root_span`` above cannot be used for MCP: a *stateful* streamable-HTTP
# session runs every message on the single task spawned by that session's
# ``initialize`` POST, so the ContextVar the ASGI request task writes at auth time
# is frozen at ``initialize`` there and never sees the later ``tools/call`` POSTs.
# Reading it from the message handler parents every tool call in the session to the
# first request's server span and aims that call's ``error.*`` at it — a span that
# ended long ago, so the SDK drops the write and the failure reaches no request at
# all. The gateway instead resolves the current message's transport span on the
# request task and hands it over the same way it hands over per-request auth, and
# the handler publishes it here for the span emitter and the failure hook.
_mcp_message_transport_span: Final["ContextVar[Span | None]"] = ContextVar(
    "litellm_otel_mcp_message_transport_span", default=None
)


def set_mcp_message_transport_span(span: object) -> "Token[Span | None]":
    """Publish the transport span of the request carrying the current MCP message.

    Also re-anchors the request root, so everything else the message emits or stamps
    — the identity attributes seeded onto the server span, a guardrail span, a
    proxy-level failure — lands on this request instead of on the one that opened
    the session. The MCP SDK dispatches each message on its own task, so the anchor
    is scoped to this message; the handler re-publishes it for the next one either
    way. Only a transport still open for writes is anchored: replacing the anchor
    with a request that already answered would just move the dropped writes from one
    finished span to another.

    Takes ``object`` because the gateway reads it back out of the ASGI scope, whose
    values are untyped; anything that is not a usable span is stored as ``None``
    rather than trusted.

    Returns the reset token; the caller must reset it once the message is handled
    so the transport never leaks to the next message on the same session task.
    """
    transport: Final = span if isinstance(span, Span) and is_recordable_span(span) else None
    if transport is not None and transport.is_recording():
        set_request_root_span(transport)
    return _mcp_message_transport_span.set(transport)


def reset_mcp_message_transport_span(token: "Token[Span | None]") -> None:
    _mcp_message_transport_span.reset(token)


def mcp_message_transport_span() -> "Span | None":
    """The published transport span, only while it is still open for writes.

    Recording — not merely valid — is the bar here because this span is the target
    of ``error.*`` stamping from another task, and the publisher's validity check
    cannot speak for a span that has since ended. A finished span keeps a valid
    context forever, so it would otherwise be handed back for a write the SDK then
    refuses. The POST carrying a ``tools/call`` stays open until the result is
    written, so it is recording for the life of the call; a notification POST can
    answer first, and this returns ``None`` for it rather than writing into the void.
    """
    span: Final = _mcp_message_transport_span.get()
    if span is None or not span.is_recording():
        return None
    return span


def _mcp_transport_span_context() -> "SpanContext | None":
    """The transport span an MCP message span should attach to.

    Prefers the transport the gateway published for this specific message; falls
    back to the ambient request anchor for paths that emit an MCP span on the
    request task itself (the REST MCP endpoints). Parenting needs only the
    immutable context, and unlike ``mcp_message_transport_span`` it stays correct
    against a transport that has already finished, so this does not require the
    span to still be recording.
    """
    published: Final = _mcp_message_transport_span.get()
    if published is not None:
        return published.get_span_context()
    span: Final = request_root_span()
    return span.get_span_context() if span is not None else None


def set_request_baggage(values: Mapping[str, str], context: Context | None = None) -> Context:
    """Return a context with ``values`` written into Baggage."""
    ctx = context
    for key, value in values.items():
        ctx = baggage.set_baggage(key, value, context=ctx)
    return ctx if ctx is not None else (context or get_current())


def context_from_span(span: Span, context: Context | None = None) -> Context:
    """A context with ``span`` as the active span (for explicit parenting)."""
    return set_span_in_context(span, context=context)


def resolve_parent_context(threaded: Span | None = None) -> Context:
    """The context a child span should parent under.

    Ambient-first: parent to the active OTel context (the server span, restored
    by the logging worker or active in the request task), falling back to a span
    passed explicitly (``threaded``) only when the ambient context has no
    recordable span — e.g. a background service call with no request on the
    stack. When neither is recordable the ambient context is returned unchanged,
    so the span starts a new root trace.

    Only service/DB spans pass ``threaded`` (the ``parent_otel_span`` handed to
    the service hook). Request-level spans — the LLM call and guardrails — are
    created where the server span is genuinely ambient, so they never need it.
    """
    ctx = get_current()
    if is_recordable_span(threaded) and not is_recordable_span(get_current_span(ctx)):
        ctx = context_from_span(threaded, context=ctx)
    return ctx


def resolve_service_span_context(
    threaded: Span | None = None, end_time_ns: int | None = None
) -> tuple[Context, tuple[Link, ...]]:
    """Parent context + links for a service/DB span that ended at ``end_time_ns``.

    Work the caller did not wait for starts its own root trace with a span link
    back to the parent instead of stretching the parent's trace: anything logged
    from the post-response phase (success callbacks, the response-cache write,
    see :func:`litellm._internal_context.post_response_phase`), whether or not
    the server span has closed yet, and anything that finished after its parent
    ended. Baggage stays on the returned context.
    """
    ctx: Final = resolve_parent_context(threaded)
    parent: Final = get_current_span(ctx)
    if not _is_post_response(parent, end_time_ns):
        return ctx, ()
    return set_span_in_context(INVALID_SPAN, ctx), (Link(parent.get_span_context()),)


_post_response_root: Final["ContextVar[SpanContext | None]"] = ContextVar(
    "litellm_otel_post_response_root", default=None
)


@contextmanager
def post_response_root(span: Span) -> Generator[None]:
    """Nest the post-response service calls inside this block under ``span``."""
    token: Final = _post_response_root.set(span.get_span_context())
    try:
        yield
    finally:
        _post_response_root.reset(token)


def _is_post_response(parent: Span, end_time_ns: int | None) -> bool:
    from opentelemetry.sdk.trace import ReadableSpan

    if not isinstance(parent, ReadableSpan):
        return False
    if in_post_response_phase():
        return parent.get_span_context() != _post_response_root.get()
    if parent.end_time is None:
        return False
    return end_time_ns is None or end_time_ns > parent.end_time


_active_phase_span: Final["ContextVar[Span | None]"] = ContextVar("litellm_otel_active_phase_span", default=None)


@contextmanager
def active_phase(span: Span) -> Generator[None]:
    """Make ``span`` the phase that request-level spans opened inside the block nest under.

    A ContextVar rather than the ambient span so a close callback whose task was
    spawned inside the phase still parents to it, while one spawned after the
    phase exited sees no phase at all.
    """
    token: Final = _active_phase_span.set(span)
    try:
        yield
    finally:
        _active_phase_span.reset(token)


def active_phase_span() -> Span | None:
    return _active_phase_span.get()


def resolve_request_span_context() -> Context:
    """The parent context for a request-level span (the LLM call, a guardrail).

    These are direct children of the request's root server span — siblings of the
    ``auth`` phase span and of each other, never nested under whatever span is
    momentarily active. So prefer the explicitly anchored root span; fall back to
    ambient context only when there is no anchor (the SDK / no-proxy path), where
    the span legitimately starts its own root trace.

    Unlike :func:`resolve_parent_context` (used by DB/service spans, which DO want
    to nest under the active phase span, e.g. an auth DB lookup under ``auth``),
    this never returns the momentarily active span when an anchor exists.
    """
    root: Final = request_root_span()
    if root is not None:
        return context_from_span(root)
    return get_current()


def resolve_internal_call_span_context() -> Context:
    """The parent context for an LLM call litellm itself makes while working a request.

    The auto-router classifier runs inside ``route {model_group}``; that phase, opened
    with :func:`active_phase`, owns the sub-call so it reads as part of routing rather
    than as a second provider attempt beside the caller's own ``chat``. With no phase
    open the sub-call anchors like any request-level span.
    """
    phase: Final = active_phase_span()
    if phase is not None:
        return context_from_span(phase)
    return resolve_request_span_context()


def resolve_mcp_span_context(
    carrier: "Mapping[str, str] | None" = None,
) -> "tuple[Context, tuple[Link, ...]]":
    """Parent context + links for an MCP message span.

    The span always nests under the transport span of the request carrying this
    message, so a tool call and the ``POST`` that carried it stay in one trace.
    The transport comes from :func:`_mcp_transport_span_context`, which is the
    *current message's* POST rather than whatever request happened to open the
    session, so a long-lived session does not glue every message under its first
    request.

    When the client propagates W3C trace context in the request's ``params._meta``
    (SEP-414), that remote context is recorded as a span *link*, never the parent.
    The OTel GenAI MCP semconv prefers the inverse (remote parent, transport link),
    but the gateway's tracing backend only ever receives the gateway's half of such
    a trace: parenting into the client's trace id roots the span in a trace whose
    root span never reaches the backend, so the span is unreachable from the trace
    view and the transport transaction shows a dangling link (observed with
    clients that propagate synthetic trace ids). Anchoring to the gateway's own
    request and linking the client's context keeps every trace renderable while
    preserving the client-side correlation.

    With no transport at all the span starts its own root trace, still carrying
    the link — the client context is only ever a link, so this event keeps one
    shape everywhere. Both returned contexts are built on an explicitly empty
    base, so ambient (stale session) state can never leak in, and the span
    inherits the transport's sampling decision exactly like every other
    request-level span — a client's sampled flag neither forces nor suppresses
    recording.

    Only trace context (``traceparent``/``tracestate``) is extracted, never the
    client's W3C Baggage: ``params._meta`` is caller-controlled, and the otel
    baggage processor stamps allowlisted baggage keys (``litellm.team.id``,
    ``litellm.metadata.*``, ...) onto the span as attributes, so honoring remote
    baggage would let a client spoof a span's identity attribution. The base context
    for extraction is explicitly empty so an absent or malformed ``traceparent`` can
    never fall through to the ambient (stale session) span.
    """
    source: Final = carrier if carrier is not None else _mcp_message_trace_carrier.get()
    propagated: Final = get_current_span(_PROPAGATOR.extract(dict(source or {}), context=Context()))
    links: Final = (Link(propagated.get_span_context()),) if is_recordable_span(propagated) else ()
    transport: Final = _mcp_transport_span_context()
    if transport is None:
        return Context(), links
    return context_from_span(NonRecordingSpan(transport), context=Context()), links


def is_recordable_span(obj: object) -> bool:
    """True if ``obj`` is a live span with a valid context (safe to parent under)."""
    if not isinstance(obj, Span):
        return False
    try:
        ctx: Final = obj.get_span_context()
    except Exception:
        return False
    return ctx is not None and ctx.is_valid


def extract_traceparent(headers: Mapping[str, str]) -> Context | None:
    """Extract a remote parent context from incoming HTTP headers, if present."""
    if not any(key.lower() == "traceparent" for key in headers):
        return None
    carrier: Final = {str(key).lower(): value for key, value in headers.items()}
    return _PROPAGATOR.extract(carrier)


@contextmanager
def _attached_context(context: Context) -> Generator[None]:
    token: Final = attach(context)
    try:
        yield
    finally:
        detach(token)


def mcp_operation_trace_scope(*, queued: bool) -> AbstractContextManager[None]:
    """Capture the submitting message's parent before a persistent worker takes ownership."""
    current: Final = get_current_span()
    message: Final = mcp_message_transport_span()
    root: Final = request_root_span() if message is None and not current.get_span_context().is_valid else None
    anchor: Final = root if root is not None and root.is_recording() else message
    parent: Final = getattr(current, "parent", None)
    span: Final = (
        anchor
        if anchor is not None and anchor.get_span_context() not in (current.get_span_context(), parent)
        else current
    )
    if not queued and span is current:
        return nullcontext()
    return _attached_context(set_span_in_context(span, Context() if queued else get_current()))


def mcp_trace_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    span: Final = get_current_span()
    if not span.get_span_context().is_valid:
        return {}
    propagated: Final = inject_trace_context(headers, parent_span=span)
    return {key: propagated[key] for key in _W3C_TRACE_HEADERS if key in propagated}


def _outgoing_trace_context(parent_span: object) -> Context | None:
    if isinstance(parent_span, Span) and is_recordable_span(parent_span):
        return context_from_span(parent_span)

    root: Final = request_root_span()
    if root is not None:
        return context_from_span(root)

    current: Final = get_current()
    if is_recordable_span(get_current_span(current)):
        return current
    return None


def _propagated_context(headers: Mapping[str, str], request_context: Context) -> Context:
    """``request_context`` when it continues the trace ``headers`` already name, else the
    caller's own context, so an explicit upstream ``traceparent`` (``x-pass-traceparent``)
    is never swapped for an unrelated trace and its ``tracestate`` survives. Always
    ``request_context`` when the proxy ignores context propagation, so the upstream joins
    the proxy's own trace even when a route forwards the caller's ``traceparent``."""
    from litellm.integrations.otel.model.config import ignores_context_propagation

    caller: Final = extract_traceparent(headers)
    if caller is None or ignores_context_propagation():
        return request_context
    caller_span: Final = get_current_span(caller).get_span_context()
    request_span: Final = get_current_span(request_context).get_span_context()
    if not caller_span.is_valid or caller_span.trace_id == request_span.trace_id:
        return request_context
    return caller


def inject_trace_context(headers: Mapping[str, str], parent_span: object = None) -> dict[str, str]:
    """``headers`` plus W3C ``traceparent``/``tracestate`` for this request's span.

    Parent preference: ``parent_span`` (the request span auth stashed on the key), then
    the anchored request root span, then the ambient active span. Only trace context is
    injected, never Baggage. Unchanged when no valid span exists anywhere. A ``traceparent``
    already in ``headers`` from a different trace is forwarded as-is instead of replaced, unless the proxy ignores
    context propagation.
    """
    context: Final = _outgoing_trace_context(parent_span)
    if context is None:
        return dict(headers)
    carrier: Final = {key: value for key, value in headers.items() if key.lower() not in _W3C_TRACE_HEADERS}
    propagated: Final = _propagated_context(headers, context)
    _PROPAGATOR.inject(carrier, context=propagated)
    caller: Final = _ignored_caller_of(propagated)
    if caller is not None:
        sent: Final = carrier.get("tracestate")
        carrier["tracestate"] = f"{caller},{sent}" if sent else caller
    return carrier


def _ignored_caller_of(propagated: Context) -> str | None:
    """The ``tracestate`` member naming the trace id of the caller this request did not continue, when the proxy
    ignores context propagation, so a call the upstream makes back to the proxy keeps the caller's LiteLLM trace
    id and spend-log session."""
    from litellm.integrations.otel.model.config import CALLER_TRACE_STATE_KEY, ignores_context_propagation

    if not ignores_context_propagation():
        return None
    try:
        from litellm.integrations.otel.plumbing.named_trace import ignored_caller_trace_id
    except ImportError:  # the OTel SDK is not installed, so no server span of ours remembered a caller
        return None

    sent_span: Final = get_current_span(propagated)
    root: Final = request_root_span()
    in_root_trace: Final = (
        root is not None and root.get_span_context().trace_id == sent_span.get_span_context().trace_id
    )
    caller: Final = ignored_caller_trace_id(sent_span) or (ignored_caller_trace_id(root) if in_root_trace else None)
    return None if caller is None else f"{CALLER_TRACE_STATE_KEY}={caller:032x}"


# The OTLP destinations this request's key or team pointed its traces at, resolved
# once during auth. A ``ContextVar`` for the same reason the root span above is one:
# it rides the request task's context into the ``asyncio.create_task`` children that
# close the LLM span, and it is visible to every ``SpanProcessor.on_end`` that fires
# on the request task. Stateful MCP handlers set and reset it per message; the
# request-task value otherwise dies with that task.
_request_destinations: Final['ContextVar[tuple["OtelDestination", ...]]'] = ContextVar(
    "litellm_otel_request_destinations", default=()
)


#: The trace whose sampling was decided when its request arrived, and the anchored
#: destinations whose rates drop that trace whether or not a span of it fails.
_NOTHING_SAMPLED_OUT: Final['tuple[int, tuple["OtelDestination", ...]]'] = (0, ())
_request_sampled_out: Final['ContextVar[tuple[int, tuple["OtelDestination", ...]]]'] = ContextVar(
    "litellm_otel_request_sampled_out", default=_NOTHING_SAMPLED_OUT
)


def set_request_destinations(destinations: 'tuple["OtelDestination", ...]') -> "Token[tuple[OtelDestination, ...]]":
    """Anchor the destinations this request exports to and return a reset token. A
    sampling decision made for an earlier anchoring does not carry over."""
    _request_sampled_out.set(_NOTHING_SAMPLED_OUT)
    return _request_destinations.set(destinations)


def set_request_sampled_out(trace_id: int, destinations: 'tuple["OtelDestination", ...]') -> None:
    """Record the anchored destinations that will drop every span of ``trace_id``."""
    _request_sampled_out.set((trace_id, destinations) if trace_id and destinations else _NOTHING_SAMPLED_OUT)


def exporting_request_destinations(trace_id: int) -> 'tuple["OtelDestination", ...]':
    """The anchored destinations a span of ``trace_id`` can still be exported to: all of
    them, less the ones already known to drop that trace. The dropped ones stay anchored,
    so the operator's exporter keeps standing down for their backend."""
    anchored: Final = _request_destinations.get()
    decided_trace, dropped = _request_sampled_out.get()
    if not dropped or trace_id != decided_trace:
        return anchored
    return tuple(destination for destination in anchored if not any(destination is gone for gone in dropped))


def reset_request_destinations(token: "Token[tuple[OtelDestination, ...]]") -> None:
    _request_destinations.reset(token)


GENERIC_OTEL_NAMES: Final = frozenset(("otel", "opentelemetry"))

_request_disabled_backends: Final[ContextVar[frozenset[str]]] = ContextVar(
    "litellm_otel_request_disabled_backends", default=frozenset()
)


def set_request_disabled_backends(names: frozenset[str]) -> Token[frozenset[str]]:
    return _request_disabled_backends.set(names)


def reset_request_disabled_backends(token: Token[frozenset[str]]) -> None:
    _request_disabled_backends.reset(token)


def request_disabled_backends() -> frozenset[str]:
    return _request_disabled_backends.get()


def request_disables(names: frozenset[str]) -> bool:
    """Whether this request turned off a backend that answers to any of ``names``."""
    return not names.isdisjoint(_request_disabled_backends.get())


_request_user_id: Final[ContextVar[str | None]] = ContextVar("litellm_otel_request_user_id", default=None)


def set_request_user_id(user_id: str | None) -> None:
    """Name the caller, inside the ``auth`` span so that span carries the id too. Each span reads the id as it ends,
    on the task that ended it, so a request's id never labels another request's span."""
    _request_user_id.set(user_id)


def request_user_id() -> str | None:
    return _request_user_id.get()


def inbound_user_id() -> str | None:
    """The ``user.id`` in the W3C Baggage around this call, which an unauthenticated caller can write too, so it is
    read only once the request has passed auth."""
    return usable_user_id(baggage.get_baggage(User.ID))


def request_destinations() -> 'tuple["OtelDestination", ...]':
    """The destinations resolved for this request, empty outside a proxy request."""
    return _request_destinations.get()


# The request's flattened metadata as identity seeding last read it, kept beside the
# destinations so the fan-out can export the extra ``metadata_keys`` a destination asked
# for onto that destination's spans alone, never into the Baggage every exporter reads.
_request_metadata: Final["ContextVar[Mapping[str, str]]"] = ContextVar(
    "litellm_otel_request_metadata", default=MappingProxyType({})
)


def set_request_metadata(metadata: Mapping[str, str]) -> None:
    """Record the flattened metadata of the request on this context."""
    _request_metadata.set(metadata)


def request_metadata() -> Mapping[str, str]:
    """The flattened metadata seeded for this request, empty before seeding or outside one."""
    return _request_metadata.get()


_ending_span_masked_observations: Final["ContextVar[frozenset[str]]"] = ContextVar(
    "litellm_otel_ending_span_masked_observations", default=frozenset()
)


@contextmanager
def ending_with_masked_observations(observations: frozenset[str]) -> Generator[None]:
    """Hand the span ending inside this block's masked Langfuse observations to each ``SpanProcessor.on_end`` it
    fires, without the attribute slots a span at its limit cannot spare."""
    token: Final = _ending_span_masked_observations.set(observations)
    try:
        yield
    finally:
        _ending_span_masked_observations.reset(token)


def ending_span_masked_observations() -> frozenset[str]:
    return _ending_span_masked_observations.get()


_ending_datastore: Final[ContextVar[tuple[SpanContext, str] | None]] = ContextVar(
    "litellm_otel_ending_datastore", default=None
)


@contextmanager
def ending_with_datastore(context: SpanContext, system: str) -> Generator[None]:
    token: Final = _ending_datastore.set((context, system))
    try:
        yield
    finally:
        _ending_datastore.reset(token)


def ending_datastore_for(context: SpanContext | None) -> str | None:
    ending: Final = _ending_datastore.get()
    if context is None or ending is None:
        return None
    recorded, system = ending
    return system if (context.trace_id, context.span_id) == (recorded.trace_id, recorded.span_id) else None


#: ``litellm_settings: otel_tenant_destination_mode`` and its env equivalent.
ADDITIVE_DESTINATION_MODE: Final = "additive"
OTEL_TENANT_DESTINATION_MODE_ENV: Final = "LITELLM_OTEL_TENANT_DESTINATION_MODE"


def tenant_destinations_are_additive() -> bool:
    """Whether a tenant destination exports alongside the operator's own exporter.

    Override is the default: the tenant's traffic reaches the tenant's account and
    nowhere else. Operators running one org-wide backend across every team set this
    to ``additive`` so the same trace lands in both places.
    """
    import litellm

    configured: Final = litellm.otel_tenant_destination_mode or os.environ.get(OTEL_TENANT_DESTINATION_MODE_ENV)
    return isinstance(configured, str) and configured.strip().lower() == ADDITIVE_DESTINATION_MODE


def destination_backends() -> frozenset[str]:
    """Backends this request resolved a tenant destination for.

    The fan-out already carries the whole trace to those destinations, so the
    per-request tracer route must never send a second copy, in either mode.
    """
    return frozenset(d.callback_name for d in _request_destinations.get() if d.callback_name)


def suppressed_backends() -> frozenset[str]:
    """Backends whose operator-level exporters this request must NOT reach.

    Empty under ``additive``, where the operator keeps its copy of every span.
    """
    if tenant_destinations_are_additive():
        return frozenset()
    return destination_backends()
