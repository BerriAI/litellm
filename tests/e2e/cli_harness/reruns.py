from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter

ASSERTION_FAILURE: Final = "^(AssertionError|MissingFeature): "
_RERUN_PATTERNS: Final = TypeAdapter[list[str] | None](list[str] | None)


def rerun_failed_assertions_once(config: pytest.Config, items: list[pytest.Item], suite_dir: Path) -> None:
    configured: Final = _RERUN_PATTERNS.validate_python(config.getoption("only_rerun", default=None))
    rerun_on: Final = (*(configured or ()), ASSERTION_FAILURE)
    for item in items:
        if suite_dir in item.path.parents:
            item.add_marker(pytest.mark.flaky(only_rerun=rerun_on))
