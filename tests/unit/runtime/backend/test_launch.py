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
from litellm.runtime.backend.launch import BACKEND_APP, main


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
