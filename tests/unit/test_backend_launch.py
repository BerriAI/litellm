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
from backend.launch import BACKEND_APP, main


def test_workers_inherit_a_last_good_store_when_the_config_comes_from_a_bucket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LITELLM_CONFIG_BUCKET_NAME", "litellm-configs")
    for var in (LAST_GOOD_CONFIG_DIR_ENV, LAST_GOOD_CONFIG_KEY_ENV):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    served: Final[list[tuple[tuple[str, ...], LastGoodBucketConfigStore | None]]] = []

    def serve(argv: Sequence[str]) -> None:
        served.append((tuple(argv), last_good_bucket_config_store(os.environ)))

    main(("--workers", "2"), serve=serve)

    [(argv, store)] = served
    assert argv == (BACKEND_APP, "--workers", "2")
    assert store is not None and os.path.isdir(store.directory)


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
