import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.common_utils.load_config_utils import (
    LAST_GOOD_CONFIG_DIR_ENV,
    LAST_GOOD_CONFIG_KEY_ENV,
    LastGoodBucketConfigStore,
    last_good_bucket_config_store,
)
from backend.launch import BACKEND_APP, _remove_directory_created_by, main


def _without_a_store(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (LAST_GOOD_CONFIG_DIR_ENV, LAST_GOOD_CONFIG_KEY_ENV):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)


def _served(argv: Sequence[str]) -> list[tuple[tuple[str, ...], LastGoodBucketConfigStore | None]]:
    served: Final[list[tuple[tuple[str, ...], LastGoodBucketConfigStore | None]]] = []
    main(argv, serve=lambda served_argv: served.append((tuple(served_argv), last_good_bucket_config_store(os.environ))))
    return served


def test_workers_inherit_a_last_good_store_when_the_config_comes_from_a_bucket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    _without_a_store(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    [(argv, store)] = _served(("--workers", "2"))

    assert argv == (BACKEND_APP, "--workers", "2")
    assert store is not None and os.path.isdir(store.directory)


def test_a_backend_without_a_bucket_config_starts_without_a_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_CONFIG_BUCKET_NAME", raising=False)
    _without_a_store(monkeypatch)

    assert _served(("--workers", "2")) == [((BACKEND_APP, "--workers", "2"), None)]


def test_a_host_without_a_usable_temp_directory_still_starts_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_temp_directory(prefix: str) -> str:
        raise PermissionError("read-only file system")

    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    _without_a_store(monkeypatch)
    monkeypatch.setattr(tempfile, "mkdtemp", no_temp_directory)

    assert _served(("--workers", "2")) == [((BACKEND_APP, "--workers", "2"), None)]


def test_only_the_launcher_process_removes_the_directory(tmp_path: Path) -> None:
    directory: Final = tmp_path / "last-good"
    directory.mkdir()

    _remove_directory_created_by(os.getpid() + 1, str(directory))
    assert directory.is_dir()

    _remove_directory_created_by(os.getpid(), str(directory))
    assert not directory.exists()


def test_the_launcher_exports_the_store_without_loading_litellm(tmp_path: Path) -> None:
    launched: Final = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import os, sys; sys.path.insert(0, sys.argv[1]); from backend.launch import main; "
            'main((), serve=lambda argv: print("litellm" in sys.modules, '
            'directory := os.environ["LITELLM_CONFIG_BUCKET_LAST_GOOD_DIR"], os.path.isdir(directory)))',
            str(Path(__file__).resolve().parents[2] / "litellm" / "runtime"),
        ],
        env={**os.environ, "LITELLM_CONFIG_BUCKET_NAME": "litellm-configs", "TMPDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert launched.returncode == 0, launched.stderr
    litellm_loaded, directory, directory_existed = launched.stdout.split()
    assert (litellm_loaded, directory_existed) == ("False", "True")
    assert not os.path.exists(directory)


def test_a_uvicorn_worker_reimports_the_launcher_without_loading_litellm() -> None:
    reimported: Final = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import runpy, sys; sys.path.insert(0, sys.argv[1]); "
            'runpy.run_module("backend.launch", run_name="__mp_main__", alter_sys=True); '
            'print("litellm" in sys.modules)',
            str(Path(__file__).resolve().parents[2] / "litellm" / "runtime"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert reimported.returncode == 0, reimported.stderr
    assert reimported.stdout.strip() == "False"
