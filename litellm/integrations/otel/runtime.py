"""SDK-free entrypoints for proxy-core call sites (auth, …).

Proxy code may run without the OpenTelemetry SDK installed, so it must not import
``litellm.integrations.otel.logger`` (which imports the SDK at module scope) at
module load. These wrappers import it lazily and no-op when the SDK is absent or
V2 is not the active logger — so a call site can wrap a request phase or seed
identity unconditionally.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from functools import cache, wraps
from typing import TYPE_CHECKING, Final, ParamSpec, TypeAlias, TypeVar

if TYPE_CHECKING:
    from opentelemetry.trace import Span

PhaseEventAttributes: TypeAlias = Mapping[str, str | int]
PhaseAttributes: TypeAlias = Mapping[str, str | int | float | bool]
_P = ParamSpec("_P")
_T = TypeVar("_T")


@cache
def _otel_runtime() -> (
    tuple[
        Callable[[str], AbstractContextManager[Span | None]],
        Callable[..., None],
        Callable[[str, PhaseEventAttributes | None], None],
        Callable[[PhaseAttributes], None],
        Callable[[str, float | None, Span | None, bool], AbstractContextManager[None]],
        Callable[[object], None],
        Callable[[], bool],
        Callable[[object], AbstractContextManager[None]],
    ]
    | None
):
    """Resolve the SDK-backed hooks once and cache the outcome, absence included.

    CPython never caches a failed import, so without this memoization every call
    site re-attempts the import on each request; when the OTel SDK is not installed
    that re-scans ``sys.path`` and contends on the import lock on the hot path.
    """
    try:
        from litellm.integrations.otel import logger
    except Exception:
        return None
    return (
        logger.phase_span,
        logger.seed_request_identity,
        logger.phase_event,
        logger.phase_attributes,
        logger.background_job_span,
        logger.stamp_server_span_metadata,
        logger.server_span_metadata_keys_listed,
        logger.server_span_overlay_from,
    )


@contextmanager
def background_job_span(
    name: str, *, start_time: float | None = None, parent: Span | None = None, detached: bool = False
) -> Generator[None]:
    runtime: Final = _otel_runtime()
    if runtime is None:
        yield
        return
    with runtime[4](name, start_time, parent, detached):
        yield


def traced_background_job(name: str, job: Callable[_P, Awaitable[_T]]) -> Callable[_P, Coroutine[object, object, _T]]:
    @wraps(job)
    async def run(
        *args: _P.args,
        **kwargs: _P.kwargs,  # kwargs-ok: ParamSpec forwards the wrapped job's signature
    ) -> _T:
        with background_job_span(name):
            return await job(*args, **kwargs)

    return run


@contextmanager
def phase_span(name: str) -> Generator[Span | None]:
    """Run a request phase inside a live active span so its DB/service calls nest.

    Yields ``None`` (a plain no-op) when the OTel SDK is unavailable or V2 is not
    the active logger.
    """
    runtime: Final = _otel_runtime()
    if runtime is None:
        yield None
        return
    with runtime[0](name) as span:
        yield span


def phase_event(name: str, attributes: PhaseEventAttributes | None = None) -> None:
    """Mark a point in the request on its span (no-op without V2)."""
    runtime: Final = _otel_runtime()
    if runtime is None:
        return
    runtime[2](name, attributes)


def seed_request_identity(user_api_key_dict: object, model: object = None, request_data: object = None) -> None:
    """Seed request-identity Baggage (no-op without V2)."""
    runtime: Final = _otel_runtime()
    if runtime is None:
        return
    runtime[1](user_api_key_dict, model=model, request_data=request_data)


def phase_attributes(attributes: PhaseAttributes) -> None:
    runtime: Final = _otel_runtime()
    if runtime is None:
        return
    runtime[3](attributes)


def stamp_server_span_metadata(request_data: object) -> None:
    runtime: Final = _otel_runtime()
    if runtime is None:
        return
    runtime[5](request_data)


def server_span_metadata_keys_listed() -> bool:
    """Whether the v2 logger lists any ``server_span_metadata_keys`` (False without V2)."""
    runtime: Final = _otel_runtime()
    return runtime is not None and runtime[6]()


def keep_server_span_metadata(request_data: Mapping[str, object], logging_obj: object) -> None:
    """Keep the ``spend_logs_metadata`` ``request_data`` holds now for the server span, over a later re-read of the
    request that replaces it (no-op unless V2 lists ``server_span_metadata_keys``)."""
    if not server_span_metadata_keys_listed():
        return
    from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_metadata_variable_name_from_kwargs
    from litellm.litellm_core_utils.litellm_logging import Logging

    metadata: Final = as_str_mapping(request_data.get(get_metadata_variable_name_from_kwargs(request_data))) or {}
    values: Final = as_str_mapping(metadata.get("spend_logs_metadata"))
    if isinstance(logging_obj, Logging) and values:
        logging_obj.overlay_server_span_spend_logs_metadata(values)


@contextmanager
def server_span_overlay_from(logging_obj: object) -> Generator[None]:
    """Let the stamps made inside read ``logging_obj``'s server span overlay (no-op without V2)."""
    runtime: Final = _otel_runtime()
    if runtime is None:
        yield
        return
    with runtime[7](logging_obj):
        yield
