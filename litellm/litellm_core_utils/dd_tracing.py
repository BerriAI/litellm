"""
Handles Tracing on DataDog Traces.

If the ddtrace package is not installed, the tracer will be a no-op.
"""

import importlib
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeVar

from pydantic import TypeAdapter

from litellm.litellm_core_utils.core_helpers import has_attributes
from litellm.secret_managers.main import get_secret_bool

if TYPE_CHECKING:
    from ddtrace.trace import Tracer as DD_TRACER
else:
    DD_TRACER = Any

_F = TypeVar("_F")


class _TagStrSpan(Protocol):
    def set_tag_str(self, key: str, value: str, /) -> object: ...


class _TagSpan(Protocol):
    def set_tag(self, key: str, value: str, /) -> object: ...


class NullSpan:
    """A no-op span implementation."""

    def __enter__(self):
        return self

    def __exit__(self, *args: object):
        pass

    def finish(self):
        pass


@contextmanager
def null_tracer(name: object, **kwargs: object):
    """Context manager that yields a no-op span."""
    yield NullSpan()


class NullTracer:
    """A no-op tracer implementation."""

    def trace(self, name: object, **kwargs: object):
        return NullSpan()

    def wrap(self, name: object = None, **kwargs: object):
        # If called with no arguments (as @tracer.wrap())
        if callable(name):
            return name

        # If called with arguments (as @tracer.wrap(name="something"))
        def decorator(f: _F) -> _F:
            return f

        return decorator


def _should_use_dd_tracer():
    """Returns True if `USE_DDTRACE` is set to True in .env"""
    return get_secret_bool("USE_DDTRACE", False) is True


def should_use_dd_profiler() -> bool:
    """Returns True if `USE_DDPROFILER` is set to True in .env"""
    return get_secret_bool("USE_DDPROFILER", False) is True


_should_use_dd_profiler = should_use_dd_profiler


# Initialize tracer
should_use_dd_tracer: Final = _should_use_dd_tracer()
tracer: NullTracer | DD_TRACER = NullTracer()
# We need to ensure tracer is never None and always has the required methods
if should_use_dd_tracer:
    try:
        from ddtrace import tracer as dd_tracer

        # Define the type to match what's expected by the code using this module
        tracer = dd_tracer
    except ImportError:
        tracer = NullTracer()
else:
    tracer = NullTracer()


def get_active_span() -> object:
    """
    Return the active Datadog span, checking current span first and then root span.
    """
    try:
        current_span_fn: Final = getattr(tracer, "current_span", None)
        if callable(current_span_fn):
            current_span: Final = current_span_fn()
            if current_span is not None:
                return current_span

        current_root_span_fn: Final = getattr(tracer, "current_root_span", None)
        if callable(current_root_span_fn):
            return current_root_span_fn()
    except Exception:
        return None
    return None


def set_active_span_tag(tag_key: str, tag_value: str) -> bool:
    """
    Best-effort helper to set a tag on the active Datadog span.

    Returns:
        bool: True if a span tag was set, False otherwise.
    """
    if not tag_key or tag_value is None:
        return False

    span: Final = get_active_span()
    if span is None:
        return False

    try:
        if has_attributes(span, _TagStrSpan, "set_tag_str"):
            span.set_tag_str(tag_key, str(tag_value))
            return True
        if has_attributes(span, _TagSpan, "set_tag"):
            span.set_tag(tag_key, str(tag_value))
            return True
    except Exception:
        return False
    return False


class _UrlTaggedSpan(Protocol):
    def get_tag(self, key: str, /) -> object: ...

    def set_tag(self, key: str, value: str, /) -> object: ...


class _TraceProcessorConfigurable(Protocol):
    enabled: bool

    def configure(self, *, trace_processors: Sequence[object]) -> object: ...


def _mask_span_url(span: object) -> None:
    from litellm.litellm_core_utils.url_utils import redact_key_params_anywhere, redact_key_query

    if not has_attributes(span, _UrlTaggedSpan, "get_tag", "set_tag"):
        return
    url: Final = span.get_tag("http.url")
    if isinstance(url, str):
        span.set_tag("http.url", redact_key_params_anywhere(url))
    query: Final = span.get_tag("http.query.string")
    if isinstance(query, str):
        span.set_tag("http.query.string", redact_key_query(query))


@dataclass(frozen=True, slots=True)
class KeyQueryMaskTraceFilter:
    def process_trace(self, trace: Sequence[object]) -> Sequence[object]:
        for span in trace:
            _mask_span_url(span)
        return trace


_PROCESSORS: Final = TypeAdapter(tuple[object, ...])


def _registered_trace_processors(dd_global_tracer: object) -> tuple[object, ...] | None:
    registered: Final[object] = getattr(getattr(dd_global_tracer, "_span_aggregator", None), "user_processors", None)
    if not isinstance(registered, (list, tuple)):
        return None
    return tuple(
        processor
        for processor in _PROCESSORS.validate_python(registered)
        if not isinstance(processor, KeyQueryMaskTraceFilter)
    )


def _dd_global_tracer() -> object:
    try:
        return getattr(importlib.import_module("ddtrace.trace"), "tracer", None)
    except ImportError:
        return None


def mask_key_queries_in_dd_traces() -> None:
    dd_global_tracer: Final = _dd_global_tracer()
    if not (
        has_attributes(dd_global_tracer, _TraceProcessorConfigurable, "configure", "enabled")
        and dd_global_tracer.enabled
    ):
        return
    registered: Final = _registered_trace_processors(dd_global_tracer)
    if registered is not None:
        dd_global_tracer.configure(trace_processors=[KeyQueryMaskTraceFilter(), *registered])
