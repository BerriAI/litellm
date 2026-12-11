"""Raises the GC's first-generation threshold while a lazy import runs, then freezes what a large import allocated.

Modules, classes, and functions live for the whole process, so traversing them in a collection finds nothing to free.
"""

import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

_LOCK: Final = threading.Lock()
_PAUSED_THRESHOLD: Final = 1_000_000
_FREEZE_ABOVE: Final = 20_000
_depth = 0
_saved: tuple[int, int, int] | None = None


@contextmanager
def paused_gc() -> Iterator[None]:
    global _depth, _saved
    with _LOCK:
        if _depth == 0 and gc.isenabled() and gc.get_threshold()[0] < _PAUSED_THRESHOLD:
            _saved = gc.get_threshold()
            gc.set_threshold(_PAUSED_THRESHOLD, *_saved[1:])
        _depth += 1
    try:
        yield
    finally:
        with _LOCK:
            _depth -= 1
            if _depth == 0 and _saved is not None:
                if gc.get_threshold()[0] == _PAUSED_THRESHOLD:
                    if gc.get_count()[0] > _FREEZE_ABOVE:
                        gc.freeze()
                    gc.set_threshold(*_saved)
                _saved = None
