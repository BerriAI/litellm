import os
import tempfile
import threading
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.granian_respawn import READY_DIRECTORY_ENV, mark_worker_ready, respawn_after_startup


def test_respawn_turns_on_once_every_worker_is_ready() -> None:
    respawn: Final = threading.Event()
    with respawn_after_startup(respawn.set, workers=2):
        directory: Final = Path(os.environ[READY_DIRECTORY_ENV])
        mark_worker_ready()
        mark_worker_ready()
        assert respawn.wait(timeout=10)
        assert not directory.exists()


def test_respawn_stays_off_while_a_worker_is_still_starting() -> None:
    respawn: Final = threading.Event()
    with respawn_after_startup(respawn.set, workers=2):
        directory: Final = Path(os.environ[READY_DIRECTORY_ENV])
        mark_worker_ready()
        assert not respawn.wait(timeout=0.5)
    assert not directory.exists()
    assert READY_DIRECTORY_ENV not in os.environ


def test_the_server_runs_without_respawn_when_the_host_has_no_temp_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))
    respawn: Final = threading.Event()
    with respawn_after_startup(respawn.set, workers=1):
        mark_worker_ready()
    assert not respawn.is_set()


def test_a_worker_still_starts_after_the_ready_directory_was_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(READY_DIRECTORY_ENV, str(tmp_path / "removed"))
    mark_worker_ready()
    assert not (tmp_path / "removed").exists()
