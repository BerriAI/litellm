"""Opt-in execution timing for custom callback hooks, recorded through the Prometheus logger.

Only callbacks the proxy loaded from a dotted config entry carry a registration name, so the
``callback_name`` label is bounded by the config. Names live in a weak registration table outside
the callback instance, so ``LoggingCallbackManager`` leaves its deduplication key untouched and
registering a name never changes which callbacks run.
"""

import os
from collections.abc import Generator
from contextlib import contextmanager
from threading import RLock
from time import perf_counter
from typing import TYPE_CHECKING, Final, Literal, TypeAlias
from weakref import ReferenceType, ref

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger

if TYPE_CHECKING:
    from litellm.integrations.prometheus import PrometheusLogger

TimedHook: TypeAlias = Literal["async_pre_call_hook", "async_log_success_event"]
ExecutionPath: TypeAlias = Literal["request_path", "background"]

_NAMES: Final[dict[int, tuple[ReferenceType[CustomLogger], str]]] = {}  # mutable-ok: weak map keyed by id(callback)
_NAMES_LOCK: Final = RLock()


def callback_timing_enabled() -> bool:
    return (
        litellm.prometheus_callback_execution_metrics is True
        or os.getenv("LITELLM_CALLBACK_TIMING_METRICS", "").lower() == "true"
    )


def _is_local_dotted_entry(entry: str) -> bool:
    if "://" in entry or "." not in entry:
        return False
    parts: Final = entry.split(".")
    return all(bool(part) and not any(ch.isspace() for ch in part) for part in parts)


def register_callback_name(entry: str, callback: object) -> None:
    """Remember the config entry a custom callback was loaded from, the first time it is loaded."""
    if not isinstance(callback, CustomLogger) or not _is_local_dotted_entry(entry):
        return
    key: Final = id(callback)

    def discard(dead_ref: ReferenceType[CustomLogger]) -> None:
        with _NAMES_LOCK:
            current: Final = _NAMES.get(key)
            if current is not None and current[0] is dead_ref:
                _NAMES.pop(key, None)

    with _NAMES_LOCK:
        existing: Final = _NAMES.get(key)
        if existing is not None and existing[0]() is callback:
            return
        _NAMES[key] = (ref(callback, discard), entry)


def registered_callback_name(callback: CustomLogger) -> str | None:
    """Return the dotted config entry a custom callback was loaded from, if any."""
    with _NAMES_LOCK:
        entry: Final = _NAMES.get(id(callback))
    return entry[1] if entry is not None and entry[0]() is callback else None


def timed_callback_name(callback: CustomLogger, hook: TimedHook) -> str | None:
    """The label a hook invocation is recorded under, or None when it is not timed."""
    from litellm.integrations.custom_logger import subclass_overrides_hook

    name: Final = registered_callback_name(callback)
    if name is None or not callback_timing_enabled() or not subclass_overrides_hook(type(callback), hook):
        return None
    return name


def _active_prometheus_logger() -> "PrometheusLogger | None":
    from litellm.integrations.prometheus import PrometheusLogger
    from litellm.litellm_core_utils.litellm_logging import (
        get_custom_logger_compatible_class,
        init_custom_logger_compatible_class,
    )

    direct: Final = PrometheusLogger.get_instance()
    if direct is not None:
        return direct
    for registered in litellm.logging_callback_manager.get_custom_loggers_for_type(PrometheusLogger):
        if isinstance(registered, PrometheusLogger):
            return registered
    cached: Final = get_custom_logger_compatible_class("prometheus")
    if isinstance(cached, PrometheusLogger):
        return cached
    if "prometheus" in litellm.logging_callback_manager.get_all_callbacks():
        initialized: Final = init_custom_logger_compatible_class(
            "prometheus",
            internal_usage_cache=None,
            llm_router=None,
        )
        if isinstance(initialized, PrometheusLogger):
            return initialized
    return None


def _observe(callback_name: str, hook: TimedHook, execution_path: ExecutionPath, seconds: float) -> None:
    logger: Final = _active_prometheus_logger()
    if logger is not None:
        logger.observe_callback_execution(callback_name, hook, execution_path, seconds)


@contextmanager
def measure_callback_execution(
    callback_name: str | None, hook: TimedHook, execution_path: ExecutionPath
) -> Generator[None]:
    """Record one observation per invocation, including when the hook raises or is cancelled."""
    if callback_name is None:
        yield
        return
    started: Final = perf_counter()
    try:
        yield
    finally:
        elapsed: Final = perf_counter() - started
        try:
            _observe(callback_name, hook, execution_path, elapsed)
        except Exception:  # noqa: BLE001  # reporting must not replace the hook's result or exception
            verbose_logger.debug("Callback execution time could not be recorded", exc_info=True)
