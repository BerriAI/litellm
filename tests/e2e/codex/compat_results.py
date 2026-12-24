from __future__ import annotations

from typing import Final

from cli_harness.compat_results import (
    CellResult as CellResult,
    Failed as Failed,
    KnownGap as KnownGap,
    NotTested as NotTested,
    Outcome as Outcome,
    Passed as Passed,
    append_result as append_result,
    read_results as read_results,
    results_hook,
)
from cli_harness.compat_results import row_name as _row_name

RESULTS_PATH_ENV: Final = "CODEX_COMPAT_RESULTS_PATH"
ROW_CLASS_PREFIX: Final = "TestCodex"

pytest_runtest_makereport: Final = results_hook(results_path_env=RESULTS_PATH_ENV, row_class_prefix=ROW_CLASS_PREFIX)


def row_name(class_name: str) -> str:
    return _row_name(class_name, row_class_prefix=ROW_CLASS_PREFIX)
