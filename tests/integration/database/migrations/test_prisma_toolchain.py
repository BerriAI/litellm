import json
import os
import sys
from pathlib import Path

import psycopg
import pytest
from litellm_proxy_extras.utils import ProxyExtrasDBManager

FAKE_PRISMA = """#!{python}
import json
import os
import pathlib
import sys

with pathlib.Path(os.environ["FAKE_PRISMA_LOG"]).open("a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
"""


@pytest.fixture
def prisma_calls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    script = bin_dir / "prisma"
    script.write_text(FAKE_PRISMA.format(python=sys.executable))
    script.chmod(0o755)
    log_path = tmp_path / "prisma-calls.jsonl"
    monkeypatch.setenv("FAKE_PRISMA_LOG", str(log_path))
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log_path


def test_database_setup_migrates_without_invoking_the_prisma_cli(prisma_calls: Path) -> None:
    assert ProxyExtrasDBManager.setup_database()
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        assert connection.execute(
            "SELECT EXISTS (SELECT 1 FROM _prisma_migrations WHERE finished_at IS NOT NULL)"
        ).fetchone() == (True,)
    calls = [json.loads(line) for line in prisma_calls.read_text().splitlines()] if prisma_calls.exists() else []
    assert calls == []
