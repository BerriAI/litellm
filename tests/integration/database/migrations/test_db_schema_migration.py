import os
import subprocess
import sys
from typing import Final

import pytest


@pytest.mark.skipif(
    "DATABASE_URL" not in os.environ,
    reason="requires a postgres database (DATABASE_URL)",
)
def test_schema_migration_in_sync() -> None:
    result: Final = subprocess.run(
        (sys.executable, ".github/scripts/ci/check_migration_schema.py"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
