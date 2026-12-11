import builtins
import json
import threading

from litellm.budget_manager import BudgetManager


class _StallingFile:
    def __init__(self, handle, stalled: threading.Event, release: threading.Event):
        self._handle = handle
        self._stalled = stalled
        self._release = release

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._handle.close()

    def write(self, data: str) -> int:
        if "10" in data and not self._stalled.is_set():
            self._stalled.set()
            assert self._release.wait(timeout=30), "the stalled save was never released"
        return self._handle.write(data)

    def close(self) -> None:
        self._handle.close()


def _threads_started_by(action) -> set[threading.Thread]:
    before = set(threading.enumerate())
    action()
    return set(threading.enumerate()) - before


def test_a_slow_earlier_save_does_not_overwrite_a_later_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stalled = threading.Event()
    release = threading.Event()
    real_open = builtins.open
    gated: list[object] = []

    def open_with_first_save_stalled(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if "w" in mode and str(file).startswith("user_cost.json") and not gated:
            gated.append(handle)
            return _StallingFile(handle, stalled, release)
        return handle

    monkeypatch.setattr(builtins, "open", open_with_first_save_stalled)
    manager = BudgetManager(project_name="demo")

    first_save = _threads_started_by(
        lambda: manager.create_budget(total_budget=10, user="alice", duration="daily", created_at=1.0)
    )
    assert stalled.wait(timeout=30)
    second_save = _threads_started_by(
        lambda: manager.create_budget(total_budget=20, user="alice", duration="daily", created_at=1.0)
    )
    for thread in second_save:
        thread.join(timeout=30)
    release.set()
    for thread in first_save:
        thread.join(timeout=30)

    with real_open(tmp_path / "user_cost.json") as saved:
        assert json.load(saved) == manager.user_dict
    assert manager.get_total_budget("alice") == 20
