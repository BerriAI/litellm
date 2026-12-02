import fnmatch
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Final

REPO: Final = Path(__file__).parents[3]


def _wheel_excludes() -> tuple[str, ...]:
    maturin: Final = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["maturin"]
    return tuple(
        entry if isinstance(entry, str) else entry["path"]
        for entry in maturin["exclude"]
        if isinstance(entry, str) or entry.get("format") == "wheel"
    )


def _link_or_copy(source: str, destination: str) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def test_linter_runs_from_only_the_files_the_wheel_ships(tmp_path: Path) -> None:
    excludes: Final = _wheel_excludes()

    def left_out_of_the_wheel(directory: str, names: list[str]) -> set[str]:
        relative = Path(directory).relative_to(REPO).as_posix()
        return {name for name in names if any(fnmatch.fnmatchcase(f"{relative}/{name}", glob) for glob in excludes)}

    shutil.copytree(REPO / "litellm", tmp_path / "litellm", ignore=left_out_of_the_wheel, copy_function=_link_or_copy)
    (tmp_path / "config.yaml").write_text("general_settings:\n  database_statement_timeout: 30\n", encoding="utf-8")
    result: Final = subprocess.run(
        [sys.executable, "-P", "-m", "litellm.proxy.lint_config", "--strict", "config.yaml"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout) == (0, "config.yaml: no problems found\n"), result.stderr
