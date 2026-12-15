from __future__ import annotations

import ctypes
import gc
from types import SimpleNamespace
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
    now: Final[list[float]] = [100.0]

    def fake_trim(pad: int) -> int:
        calls.append(pad)
        return 1

    assert (
        malloc_trim.install_gen2_malloc_trim_hook(
            trim_fn=fake_trim,
            clock=lambda: now[0],
            min_interval_seconds=5.0,
        )
        is True
    )
    assert malloc_trim.install_gen2_malloc_trim_hook(trim_fn=fake_trim) is True

    gc.collect(0)
    gc.collect(1)
    assert calls == []

    gc.collect(2)
    assert calls == [0]

    now[0] = 102.0
    gc.collect(2)
    assert calls == [0]

    now[0] = 105.0
    gc.collect(2)
    assert calls == [0, 0]

    malloc_trim.uninstall_gen2_malloc_trim_hook()
    now[0] = 120.0
    gc.collect(2)
    assert calls == [0, 0]


def test_install_respects_disable_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_DISABLE_MALLOC_TRIM", "true")
    called: Final[list[int]] = []

    assert (
        malloc_trim.install_gen2_malloc_trim_hook(trim_fn=lambda pad: (called.append(pad), 1)[1])
        is False
    )
    gc.collect(2)
    assert called == []


def test_non_linux_is_clean_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(malloc_trim.sys, "platform", "darwin")
    assert malloc_trim.trim_glibc_heap() is False
    assert malloc_trim.install_gen2_malloc_trim_hook() is False


def test_linux_loads_glibc_malloc_trim(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: Final[list[int]] = []
    loaded: Final[list[str]] = []

    class _FakeTrimFn:
        argtypes: list[object] = []
        restype: object = None

        def __call__(self, pad: int) -> int:
            calls.append(pad)
            return 1

    fake_fn: Final = _FakeTrimFn()

    def _fake_cdll(name: str) -> SimpleNamespace:
        loaded.append(name)
        return SimpleNamespace(malloc_trim=fake_fn)

    monkeypatch.setattr(malloc_trim.sys, "platform", "linux")
    monkeypatch.setattr(malloc_trim.ctypes, "CDLL", _fake_cdll)

    assert malloc_trim.trim_glibc_heap() is True
    assert loaded == ["libc.so.6"]
    assert fake_fn.argtypes == [ctypes.c_size_t]
    assert fake_fn.restype is ctypes.c_int
    assert calls == [0]

    assert malloc_trim.install_gen2_malloc_trim_hook(min_interval_seconds=0.0) is True
    gc.collect(2)
    assert calls == [0, 0]


def test_linux_missing_libc_is_clean_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_os_error(name: str) -> object:
        raise OSError(f"{name}: not found")

    monkeypatch.setattr(malloc_trim.sys, "platform", "linux")
    monkeypatch.setattr(malloc_trim.ctypes, "CDLL", _raise_os_error)

    assert malloc_trim.trim_glibc_heap() is False
    assert malloc_trim.install_gen2_malloc_trim_hook() is False


def test_linux_missing_malloc_trim_symbol_is_clean_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(malloc_trim.sys, "platform", "linux")
    monkeypatch.setattr(malloc_trim.ctypes, "CDLL", lambda name: SimpleNamespace())

    assert malloc_trim.trim_glibc_heap() is False
    assert malloc_trim.install_gen2_malloc_trim_hook() is False