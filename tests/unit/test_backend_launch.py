import base64
import os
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
    for var in (LAST_GOOD_CONFIG_DIR_ENV, LAST_GOOD_CONFIG_KEY_ENV, "WEB_CONCURRENCY", "UVICORN_WORKERS"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)


def _served(argv: Sequence[str]) -> list[tuple[tuple[str, ...], LastGoodBucketConfigStore | None]]:
    served: Final[list[tuple[tuple[str, ...], LastGoodBucketConfigStore | None]]] = []
    main(argv, serve=lambda served_argv: served.append((tuple(served_argv), last_good_bucket_config_store(os.environ))))
    return served


@pytest.mark.parametrize(
    ("argv", "worker_env"),
    [
        (("--workers", "2"), {}),
        (("--reload",), {}),
        ((), {"WEB_CONCURRENCY": "2"}),
        ((), {"UVICORN_WORKERS": "2"}),
    ],
)
def test_workers_a_supervisor_can_restart_inherit_a_last_good_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: tuple[str, ...], worker_env: dict[str, str]
) -> None:
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    _without_a_store(monkeypatch)
    for name, value in worker_env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    [(served_argv, store)] = _served(argv)

    assert served_argv == (BACKEND_APP, *argv)
    assert store is not None and os.path.dirname(store.directory) == str(tmp_path)
    assert os.path.isdir(store.directory)


def test_the_store_key_the_launcher_exports_comes_from_openssl(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    _without_a_store(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "urandom", bytes)

    [(_, store)] = _served(("--workers", "2"))

    assert store is not None
    assert os.environ[LAST_GOOD_CONFIG_KEY_ENV] != base64.urlsafe_b64encode(bytes(32)).decode()


@pytest.mark.parametrize("argv", [(), ("--workers", "1")])
def test_a_backend_served_by_one_process_leaves_no_store_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: tuple[str, ...]
) -> None:
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    _without_a_store(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    assert _served(argv) == [((BACKEND_APP, *argv), None)]
    assert list(tmp_path.iterdir()) == []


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
