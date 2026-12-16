from __future__ import annotations

from typing import Final

from cli_harness.compat_results import results_hook

RESULTS_PATH_ENV: Final = "ANTIGRAVITY_COMPAT_RESULTS_PATH"
ROW_CLASS_PREFIX: Final = "TestAntigravity"

pytest_runtest_makereport: Final = results_hook(results_path_env=RESULTS_PATH_ENV, row_class_prefix=ROW_CLASS_PREFIX)
