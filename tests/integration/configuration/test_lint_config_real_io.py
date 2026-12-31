import fnmatch
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

REPO: Final = Path(__file__).parents[3]
RUN_LINTER_FROM_FIRST_ARGUMENT: Final = (
    "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
    "runpy.run_module('litellm.proxy.lint_config', run_name='__main__', alter_sys=True)"
)


def _wheel_excludes() -> tuple[str, ...]:
    backend: Final = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["build-backend"]
    return (*backend.get("source-exclude", ()), *backend.get("wheel-exclude", ()))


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
        [sys.executable, "-I", "-c", RUN_LINTER_FROM_FIRST_ARGUMENT, str(tmp_path), "--strict", "config.yaml"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode, result.stdout) == (0, "config.yaml: no problems found\n"), result.stderr
