from __future__ import annotations

import gc
from typing import Final

import pytest

from litellm.proxy.common_utils import malloc_trim


@pytest.fixture(autouse=True)
def _clean_hook():
    malloc_trim.uninstall_gen2_malloc_trim_hook()
    yield
    malloc_trim.uninstall_gen2_malloc_trim_hook()


def test_install_triggers_only_on_gen2_stop_and_respects_throttle() -> None:
    calls: Final[list[int]] = []
    now = [100.0]

    def fake_trim(pad: int) -> int:
        calls.append(pad)
        return 1

    installed = malloc_trim.install_gen2_malloc_trim_hook(
        trim_fn=fake_trim,
        clock=lambda: now[0],
        min_interval_seconds=5.0,
    )
    assert installed is True
    # Idempotent second install does not duplicate the callback.
    assert malloc_trim.install_gen2_malloc_trim_hook(trim_fn=fake_trim) is True

    hook = malloc_trim._active_callback
    assert hook is not None
    assert gc.callbacks.count(hook) == 1

    # Ignored phases and generations.
    hook("start", {"generation": 2})
    hook("stop", {"generation": 0})
    hook("stop", {"generation": 1})
    assert calls == []

    # First gen-2 stop runs malloc_trim(0).
    hook("stop", {"generation": 2})
    assert calls == [0]

    # Within min_interval_seconds -> throttled.
    now[0] = 102.0
    hook("stop", {"generation": 2})
    assert calls == [0]

    # After min_interval_seconds -> runs again.
    now[0] = 105.0
    hook("stop", {"generation": 2})
    assert calls == [0, 0]

    malloc_trim.uninstall_gen2_malloc_trim_hook()
    assert hook not in gc.callbacks


def test_install_respects_disable_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_MALLOC_TRIM", "true")
    called: Final[list[int]] = []

    installed = malloc_trim.install_gen2_malloc_trim_hook(trim_fn=lambda pad: (called.append(pad), 1)[1])
    assert installed is False
    assert malloc_trim._active_callback is None
    assert called == []


def test_non_linux_or_missing_libc_is_clean_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(malloc_trim.sys, "platform", "darwin")
    assert malloc_trim.trim_glibc_heap() is False
    assert malloc_trim.install_gen2_malloc_trim_hook() is False
    assert malloc_trim._active_callback is None