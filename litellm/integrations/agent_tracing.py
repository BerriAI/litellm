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
    from litellm.litellm_core_utils.litellm_logging import init_custom_logger_compatible_class

    for configured in (
        *litellm.callbacks,
        *litellm.success_callback,
        *litellm._async_success_callback,  # pyright: ignore[reportPrivateUsage]  # shared logging registry
    ):
        callback: Final = (
            init_custom_logger_compatible_class(configured, internal_usage_cache=None, llm_router=None)
            if isinstance(configured, str) and configured in ("otel", "lens")
            else configured
        )
        if isinstance(callback, (OpenTelemetry, OpenTelemetryV2)):
            return callback.tracer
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
        except Exception as error:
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
