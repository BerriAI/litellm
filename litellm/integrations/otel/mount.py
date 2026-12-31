"""FastAPI server-span instrumentation — the proxy mounts this at app creation.

``opentelemetry-instrumentation-fastapi`` creates the SERVER span for each HTTP
route and extracts inbound ``traceparent`` headers. This module owns the one call
site that attaches it to the proxy app, plus the passthrough span-naming hook, so
``proxy_server`` stays free of OTel details.

The ``FastAPIInstrumentor`` import is kept lazy (inside :func:`instrument_fastapi_app`,
after the gate check) so importing this module never requires the optional
``opentelemetry-instrumentation-fastapi`` package and pulls in nothing OTel-related
when the feature gate is off.
"""

import os
import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable
from urllib.parse import unquote

from litellm._logging import verbose_logger
from litellm.constants import BODY_READ_AHEAD_NS
from litellm.integrations.otel.model.config import is_otel_v2_enabled
from litellm.litellm_core_utils.url_utils import redact_key_params_anywhere, redact_key_query, redact_key_query_param

if TYPE_CHECKING:
    from fastapi import FastAPI
    from opentelemetry.trace import Span, TracerProvider
    from starlette.types import ASGIApp, Receive, Scope, Send

# Routes excluded from server-span tracing by default: high-frequency pollers and
# static UI/docs assets, none of which are LLM traffic. Entries are substring-matched
# against the request path (unanchored, so they survive a ``server_root_path`` prefix
# and each entry also covers everything beneath it — e.g. ``/health`` covers
# ``/health/readiness``). Operators override the whole set via the standard
# ``OTEL_PYTHON_FASTAPI_EXCLUDED_URLS`` env var (set "" to trace everything).
_DEFAULT_EXCLUDED_ROUTES: Final = (
    "/health",  # load-balancer liveness/readiness polling
    "/metrics",  # Prometheus scrape (also drops the /model/metrics admin analytics)
    "/litellm-asset-prefix",  # hashed UI asset bundles
    "/_next",  # Next.js static JS/CSS chunks (root-level mount)
    "/ui",  # admin UI single-page app
    "/swagger",  # static Swagger UI assets
    "/scalar",
    "/docs",  # FastAPI Swagger docs page
    "/openapi.json",  # OpenAPI schema
    "favicon",  # /favicon.ico + /get_favicon
    "/.well-known",  # UI config discovery
)
_DEFAULT_EXCLUDED_URLS: Final = ",".join(_DEFAULT_EXCLUDED_ROUTES)


class _RequestTraceExclusionMiddleware:
    def __init__(
        self, app: "ASGIApp", excluded_urls: str, max_request_body_bytes: "Callable[[Scope], int | None]"
    ) -> None:
        from opentelemetry.util.http import parse_excluded_urls

        from litellm.integrations.otel.plumbing.named_trace import LookaheadBudget

        self.app = app
        self.excluded_urls = parse_excluded_urls(excluded_urls)
        self.lookahead_budget: Final = LookaheadBudget()
        self.max_request_body_bytes: Final = max_request_body_bytes

    async def __call__(self, scope: "Scope", receive: "Receive", send: "Send") -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        from opentelemetry.instrumentation.asgi import (  # pyright: ignore[reportMissingTypeStubs]  # upstream ships no py.typed marker
            get_host_port_url_tuple,  # pyright: ignore[reportUnknownVariableType]  # upstream URL helper has no annotations
        )

        from litellm.integrations.otel.plumbing.context import (
            request_trace_scope,
            request_traces_excluded,
        )
        from litellm.integrations.otel.plumbing.named_trace import read_named_trace, request_trace_naming

        url: Final = str(get_host_port_url_tuple(scope)[2])  # pyright: ignore[reportUnknownArgumentType]  # upstream constructs a str URL but leaves its return type unannotated
        excluded: Final = request_traces_excluded() or self.excluded_urls.url_disabled(url)
        if excluded or scope["type"] != "http":
            with request_trace_scope(excluded):
                await self.app(scope, receive, send)
            return
        started_ns: Final = time.time_ns()
        async with read_named_trace(scope, receive, self.lookahead_budget, self.max_request_body_bytes(scope)) as (
            naming,
            request_receive,
        ):
            _stamp_read_ahead(scope, time.time_ns() - started_ns)
            with request_trace_scope(excluded), request_trace_naming(naming, started_ns):
                await self.app(scope, request_receive, send)


class _SupportsSetDefault(Protocol):
    def setdefault(self, key: str, default: object, /) -> object: ...


def _stamp_read_ahead(scope: _SupportsSetDefault, read_ahead_ns: int) -> None:
    state: Final[object] = scope.setdefault("state", {})
    if isinstance(state, dict):
        state[BODY_READ_AHEAD_NS] = read_ahead_ns


# Passthrough routes are catch-alls (e.g. "/openai/{endpoint:path}"), so the
# default OTel server-span name "{method} {route}" collapses every upstream
# endpoint into "POST /openai/{endpoint:path}". The hook below renames those spans
# to the real request path so each endpoint is distinguishable. Non-catch-all
# routes keep their low-cardinality template name.
PASSTHROUGH_PREFIXES: Final = frozenset(
    {
        "openai",
        "openai_passthrough",
        "anthropic",
        "azure",
        "azure_ai",
        "bedrock",
        "cohere",
        "cursor",
        "gemini",
        "mistral",
        "vllm",
        "vertex_ai",
        "vertex-ai",
        "assemblyai",
        "eu.assemblyai",
        "milvus",
    }
)


class _RenameableSpan(Protocol):
    def is_recording(self) -> bool: ...

    def update_name(self, name: str) -> None: ...

    def set_attribute(self, key: str, value: str) -> None: ...


def _passthrough_span_name_hook(span: "_RenameableSpan | None", scope: Mapping[str, object]) -> None:
    """FastAPI ``server_request_hook``: give passthrough server spans a useful name.

    The instrumentation matches the route at span creation, so both the span name
    and ``http.route`` are set to the catch-all template (``/openai/{endpoint:path}``)
    before this hook runs. Rewrite both to the real request path so each upstream
    endpoint is distinguishable. (The ASGI ``http receive``/``http send`` sub-spans
    can't be renamed from here — their name is captured at creation — so they are
    dropped via ``exclude_spans`` at instrumentation time.)
    """
    try:
        if span is None or not span.is_recording():
            return
        path: Final = redact_key_params_anywhere(str(scope.get("path") or ""))
        method: Final = str(scope.get("method") or "")
        first_segment: Final = path.lstrip("/").split("/", 1)[0]
        if first_segment in PASSTHROUGH_PREFIXES:
            span.update_name(f"{method} {path}".strip())
            span.set_attribute("http.route", path)
    except Exception:
        pass


_URL_ATTRIBUTES: Final = frozenset({"http.url", "http.target", "url.full"})
_URL_QUERY_ATTRIBUTE: Final = "url.query"


@runtime_checkable
class _AttributedSpan(Protocol):
    @property
    def attributes(self) -> "Mapping[str, object] | None": ...

    def set_attribute(self, key: str, value: str) -> None: ...


def _masked_url_attribute(key: str, value: str, queries: tuple[tuple[str, str], ...]) -> str:
    if key == _URL_QUERY_ATTRIBUTE:
        return redact_key_query(value)
    sent: Final = next(((query, masked) for query, masked in queries if query and value.endswith(f"?{query}")), None)
    if sent is None:
        return redact_key_query_param(value)
    query, masked = sent
    return f"{redact_key_params_anywhere(value.removesuffix(query))}{masked}"


def _key_masked_url_attributes(attributes: Mapping[str, object], raw_query: str) -> Mapping[str, str]:
    masked_raw_query: Final = redact_key_query(raw_query)
    queries: Final = ((raw_query, masked_raw_query), (unquote(raw_query), unquote(masked_raw_query)))
    urls: Final = {
        key: value
        for key, value in attributes.items()
        if (key in _URL_ATTRIBUTES or key == _URL_QUERY_ATTRIBUTE) and isinstance(value, str)
    }
    masked: Final = {key: _masked_url_attribute(key, value, queries) for key, value in urls.items()}
    return {key: value for key, value in masked.items() if value != urls[key]}


def _mask_key_query_attributes(span: object, scope: Mapping[str, object]) -> None:
    if not isinstance(span, _AttributedSpan):
        return
    raw_query: Final = scope.get("query_string")
    query: Final = raw_query.decode("utf-8", "replace") if isinstance(raw_query, bytes) else ""
    for key, value in _key_masked_url_attributes(span.attributes or {}, query).items():
        span.set_attribute(key, value)


_unrouted_server_span: Final[ContextVar["tuple[Span, Scope, int] | None"]] = ContextVar(
    "litellm_otel_unrouted_server_span", default=None
)


def _remember_unrouted(span: "Span", scope: "Scope", routes: int) -> None:
    from opentelemetry.sdk.trace import ReadableSpan

    unrouted: Final = isinstance(span, ReadableSpan) and "http.route" not in (span.attributes or {})
    _unrouted_server_span.set((span, dict(scope), routes) if unrouted else None)


def name_server_span_after_route_load(routes: int) -> None:
    """Name the server span of a request whose route was not registered yet when the span started.

    ``routes`` is the size of the route table now. The span is matched against the scope it started with, so it
    gets the name every later request to the route gets.
    """
    unrouted: Final = _unrouted_server_span.get()
    if unrouted is None or unrouted[2] == routes:
        return
    try:
        from opentelemetry.instrumentation.fastapi import (
            _get_default_span_details,  # pyright: ignore[reportPrivateUsage]  # upstream has no public way to name a span
        )
    except ImportError:
        return
    span, scope, _ = unrouted
    name, attributes = _get_default_span_details(scope)
    span.update_name(name)
    span.set_attributes(attributes)


@runtime_checkable
class _WrapsAnApp(Protocol):
    app: "ASGIApp"


def _holder_of_server_error_middleware(stack: object, server_error_type: type) -> "_WrapsAnApp | None":
    """Return the middleware another tracer wrapped directly around Starlette's error middleware.

    ``None`` when the stack is Starlette's own, or when a wrapper does not expose ``app``.
    """
    wrapper: object = stack  # rebind-ok: steps down the wrappers in the loop
    while isinstance(wrapper, _WrapsAnApp) and not isinstance(wrapper, server_error_type):
        if isinstance(wrapper.app, server_error_type):
            return wrapper
        wrapper = wrapper.app
    return None


def instrument_fastapi_app(
    app: "FastAPI",
    tracer_provider: "TracerProvider | None" = None,
    max_request_body_bytes: "Callable[[Scope], int | None]" = lambda _scope: None,
) -> None:
    """Attach OTel server-span instrumentation to the proxy FastAPI app.

    Safe no-op when the V2 gate is off or ``opentelemetry-instrumentation-fastapi``
    is unavailable. This MUST be called at app-creation time — once the lifespan
    runs, the middleware stack is frozen and middleware added later never runs, so
    a late call is skipped without registering anything.

    No ``TracerProvider`` is passed, so the instrumentation binds to the OTel global
    ``ProxyTracerProvider``; the proxy publishes the real provider as the global
    after config load (see ``proxy_startup_event``), and the proxy delegates to it.
    That way server spans and gen-ai spans share one provider and the same trace.

    Once instrumented, every sampled HTTP response this app sends carries a
    ``traceresponse`` header naming its server span, unless the response already
    relays an upstream's ``traceresponse`` or another response propagator is already
    registered. Other OTel-instrumented apps in the same process get no header. A relayed
    ``traceresponse`` from an upstream that restarted the trace becomes a link on the
    server span. The server span also gets ``litellm.call_id`` from the response's
    ``x-litellm-call-id`` header. ``tracer_provider`` defaults to the global provider.
    ``max_request_body_bytes`` is the largest body the app accepts for a request, ``None`` for no limit, so
    the trace a body names is never read past what the app would take.
    """
    try:
        if not is_otel_v2_enabled():
            return
        if app.middleware_stack is not None:
            verbose_logger.debug("Skipping OTel V2 FastAPI instrumentation: the app has already started")
            return
        if getattr(app, "_is_instrumented_by_opentelemetry", False):
            return

        # Lazy: only the V2-enabled path needs the optional
        # ``opentelemetry-instrumentation-fastapi`` package, which is not part of the
        # base ``litellm[proxy]`` install. Importing it at module top would make
        # ``proxy_server``'s unconditional ``import`` of this module crash when the
        # package is absent, even with the gate off.
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.propagators import (
            get_global_response_propagator,
            set_global_response_propagator,  # pyright: ignore[reportUnknownVariableType]  # upstream leaves its parameter unannotated
        )
        from starlette.middleware.errors import ServerErrorMiddleware

        from litellm.integrations.otel.plumbing.context import claim_server_span
        from litellm.integrations.otel.plumbing.named_trace import ArrivalTimedTracerProvider, forget_named_trace
        from litellm.integrations.otel.trace_response import UpstreamFirstTraceResponsePropagator

        def server_request_hook(span: "Span | None", scope: "Scope") -> None:
            forget_named_trace()
            if span is not None:
                claim_server_span(span)
            _mask_key_query_attributes(span, scope)
            _passthrough_span_name_hook(span, scope)
            if span is not None:
                _remember_unrouted(span, scope, len(app.routes))

        excluded_urls: Final = os.environ.get("OTEL_PYTHON_FASTAPI_EXCLUDED_URLS", _DEFAULT_EXCLUDED_URLS)
        plain_stack: Final = app.build_middleware_stack
        outer_wrappers: Final[list[tuple[ASGIApp, _WrapsAnApp]]] = []  # mutable-ok: filled while one stack is built

        def server_error_stack() -> "ASGIApp":
            stack: Final = plain_stack()
            holder: Final = _holder_of_server_error_middleware(stack, ServerErrorMiddleware)
            if holder is None:
                return stack
            outer_wrappers.append((stack, holder))
            return holder.app

        app.build_middleware_stack = server_error_stack  # rebind-ok: the instrumentation skips any other outermost type
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=ArrivalTimedTracerProvider(tracer_provider or trace.get_tracer_provider()),
            excluded_urls=excluded_urls,
            server_request_hook=server_request_hook,
            # Drop the ASGI "http receive"/"http send" lifecycle sub-spans: they
            # are low-value noise and (for passthrough) carry the catch-all route
            # template in their name, which can't be rewritten from a hook.
            exclude_spans=["receive", "send"],
        )
        instrumented_stack: Final = app.build_middleware_stack

        def build_middleware_stack() -> "ASGIApp":
            outer_wrappers.clear()
            instrumented: Final = instrumented_stack()
            if not outer_wrappers:
                return _RequestTraceExclusionMiddleware(instrumented, excluded_urls, max_request_body_bytes)
            whole_stack, holder = outer_wrappers[-1]
            holder.app = instrumented
            return _RequestTraceExclusionMiddleware(whole_stack, excluded_urls, max_request_body_bytes)

        app.build_middleware_stack = build_middleware_stack  # rebind-ok: wrap the complete ASGI stack
        if get_global_response_propagator() is None:
            set_global_response_propagator(UpstreamFirstTraceResponsePropagator())
    except Exception as e:
        verbose_logger.debug("Skipping OTel V2 FastAPI instrumentation: %s", e)


def trace_response_expose_headers() -> tuple[str, ...]:
    return ("traceresponse",) if is_otel_v2_enabled() else ()


def trace_response_headers(span: "Span | None") -> Mapping[str, str]:
    """Response headers naming ``span`` for a response built outside the FastAPI instrumentation.

    Starlette runs the ``Exception`` handler outside every middleware, so its 500 never reaches the response
    propagator and the handler has to add these itself.
    """
    if span is None or not is_otel_v2_enabled():
        return MappingProxyType({})
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.asgi import (  # pyright: ignore[reportMissingTypeStubs]  # the ASGI instrumentation ships no py.typed marker
            asgi_getter,
            asgi_setter,
        )
        from opentelemetry.instrumentation.propagators import get_global_response_propagator

        from litellm.integrations.otel.plumbing.context import claim_server_span
    except ImportError:
        return MappingProxyType({})
    claim_server_span(span)
    propagator: Final = get_global_response_propagator()  # pyright: ignore[reportUnknownVariableType]  # upstream leaves inject unannotated
    if propagator is None:
        return MappingProxyType({})
    start: Final[dict[str, object]] = {"type": "http.response.start"}  # mutable-ok: the propagator writes into it
    propagator.inject(start, context=trace.set_span_in_context(span), setter=asgi_setter)  # pyright: ignore[reportUnknownMemberType]  # upstream leaves inject unannotated
    return MappingProxyType({key: ", ".join(asgi_getter.get(start, key) or ()) for key in asgi_getter.keys(start)})  # pyright: ignore[reportUnknownMemberType]  # the ASGI instrumentation ships no py.typed marker
