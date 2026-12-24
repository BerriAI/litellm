from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Generator
    from types import TracebackType

    from opentelemetry.trace import Span, Tracer


_agent_scope: Final[ContextVar[bool]] = ContextVar("litellm_trace_agent_active", default=False)


def is_agent_tracing_active() -> bool:
    return _agent_scope.get()


def _get_agent_tracer() -> Tracer:
    from opentelemetry import trace

    import litellm
    from litellm.integrations.opentelemetry import OpenTelemetry
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.presets import PRESET_BY_CALLBACK
    from litellm.litellm_core_utils import litellm_logging

    cached_loggers: Final = tuple(
        logger
        for logger in litellm_logging._in_memory_loggers  # pyright: ignore[reportPrivateUsage]  # shared callback cache
        if isinstance(logger, (OpenTelemetry, OpenTelemetryV2))
    )

    def callback_priority(configured: object) -> int:
        name: Final = (
            (configured.callback_name or "otel")
            if isinstance(configured, (OpenTelemetry, OpenTelemetryV2))
            else configured
        )
        if not isinstance(name, str):
            return 2
        if name == "lens":
            return 0
        return 1 if name == "otel" else 2

    def resolve_tracer(configured: object) -> Tracer | None:
        if isinstance(configured, (OpenTelemetry, OpenTelemetryV2)):
            return configured.tracer
        if not isinstance(configured, str):
            return None
        cached: Final = next((logger for logger in cached_loggers if logger.callback_name == configured), None)
        if cached is not None:
            return cached.tracer
        if configured not in ("otel", "lens") and configured not in PRESET_BY_CALLBACK:
            return None
        callback: Final = litellm_logging.init_custom_logger_compatible_class(
            configured, internal_usage_cache=None, llm_router=None
        )
        if isinstance(callback, (OpenTelemetry, OpenTelemetryV2)):
            return callback.tracer
        return None

    configured_callbacks: Final = (
        *litellm.callbacks,
        *litellm.success_callback,
        *litellm._async_success_callback,  # pyright: ignore[reportPrivateUsage]  # shared logging registry
    )
    for tracer in map(resolve_tracer, sorted(configured_callbacks, key=callback_priority)):
        if tracer is not None:
            return tracer
    if cached_loggers:
        return min(cached_loggers, key=callback_priority).tracer
    return trace.get_tracer("litellm")


@contextmanager
def _agent_span(name: str) -> Generator[Span]:
    from opentelemetry.trace import Status, StatusCode

    with _get_agent_tracer().start_as_current_span(
        name,
        attributes={"openinference.span.kind": "AGENT", "gen_ai.agent.name": name},
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        token: Final = _agent_scope.set(True)
        try:
            yield span
        except BaseException as error:
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            raise
        finally:
            _agent_scope.reset(token)


class _TraceAgent:
    def __init__(self, name: str) -> None:
        self._scope: Final = _agent_span(name)

    def __enter__(self) -> Span:
        return self._scope.__enter__()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> bool | None:
        return self._scope.__exit__(exc_type, exc, traceback)

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> bool | None:
        return self.__exit__(exc_type, exc, traceback)


def trace_agent(name: str) -> _TraceAgent:
    """Trace a pipeline as one named agent run with per-call spans."""
    return _TraceAgent(name)
