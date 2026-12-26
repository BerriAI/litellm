"""Return freed glibc heap pages to the OS after generation-2 GC on Linux.

Under sustained multi-threaded proxy traffic (Python + Rust + OTel exporter
threads), glibc malloc can retain hundreds of MiB of freed chunks across
per-thread arenas even when Python's own traced heap is flat, causing steady
anonymous RSS growth up to the container's cgroup memory limit. Calling
``malloc_trim(0)`` after generation-2 collections (throttled to at most once
per ``LITELLM_MALLOC_TRIM_MIN_INTERVAL_SECONDS``) releases those free pages
via ``madvise(MADV_DONTNEED)`` with negligible overhead.

No-op on non-Linux platforms and non-glibc libcs (e.g. musl). Opt out with
``LITELLM_DISABLE_MALLOC_TRIM=true``.
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import time
from collections.abc import Callable, Mapping
from typing import Final

_DISABLE_ENV: Final = "LITELLM_DISABLE_MALLOC_TRIM"
_MIN_INTERVAL_ENV: Final = "LITELLM_MALLOC_TRIM_MIN_INTERVAL_SECONDS"
_DEFAULT_MIN_INTERVAL_SECONDS: Final = 5.0
_TRUTHY: Final = frozenset({"1", "true", "yes", "on"})

_TrimFn = Callable[[int], int]

_active_callback: Callable[[str, Mapping[str, int]], None] | None = None


def _is_disabled() -> bool:
    return os.environ.get(_DISABLE_ENV, "").strip().lower() in _TRUTHY


def _min_interval_seconds() -> float:
    raw: Final = os.environ.get(_MIN_INTERVAL_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_MIN_INTERVAL_SECONDS
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _DEFAULT_MIN_INTERVAL_SECONDS


def _load_glibc_malloc_trim() -> _TrimFn | None:
    if sys.platform != "linux":
        return None
    try:
        libc: Final = ctypes.CDLL("libc.so.6")
        fn: Final = libc.malloc_trim
        fn.argtypes = [ctypes.c_size_t]
        fn.restype = ctypes.c_int
    except (OSError, AttributeError):
        return None
    return fn


def trim_glibc_heap(trim_fn: _TrimFn | None = None) -> bool:
    """Invoke glibc ``malloc_trim(0)`` when available; return True if memory was released."""
    fn: Final = trim_fn if trim_fn is not None else _load_glibc_malloc_trim()
    if fn is None:
        return False
    try:
        return bool(fn(0))
    except Exception:  # noqa: BLE001  # never let allocator trimming disrupt request handling
        return False


def install_gen2_malloc_trim_hook(
    *,
    trim_fn: _TrimFn | None = None,
    clock: Callable[[], float] = time.monotonic,
    min_interval_seconds: float | None = None,
) -> bool:
    """Register an idempotent post-gen-2 GC callback that trims glibc arenas.

    Returns ``True`` when the hook is active, ``False`` if disabled or unavailable.
    """
    global _active_callback
    if _is_disabled():
        return False
    if _active_callback is not None and _active_callback in gc.callbacks:
        return True
    fn: Final = trim_fn if trim_fn is not None else _load_glibc_malloc_trim()
    if fn is None:
        return False

    interval: Final = _min_interval_seconds() if min_interval_seconds is None else max(0.0, min_interval_seconds)
    last_trim: Final[list[float]] = [float("-inf")]  # mutable-ok: single-slot timestamp for gc callback throttle

    def _on_gc(phase: str, info: Mapping[str, int]) -> None:
        if phase != "stop" or info.get("generation") != 2:
            return
        now: Final = clock()
        if now - last_trim[0] < interval:
            return
        last_trim[0] = now
        _ = trim_glibc_heap(fn)

    gc.callbacks.append(_on_gc)
    _active_callback = _on_gc  # rebind-ok: tracks the single process-wide gc.callbacks entry
    return True


def uninstall_gen2_malloc_trim_hook() -> None:
    """Remove the post-gen-2 GC ``malloc_trim`` callback if installed."""
    global _active_callback
    callback: Final = _active_callback
    _active_callback = None  # rebind-ok: clears the single process-wide gc.callbacks entry
    if callback is not None and callback in gc.callbacks:
        gc.callbacks.remove(callback)