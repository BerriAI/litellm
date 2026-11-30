import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from typing_extensions import assert_never

from sdk_watch.sandbox import Finished, Run, TimedOut, run_captured, sandbox_env

LINT_TIMEOUT_SECONDS: Final = 1800
LINT_OUTPUT_CHARS: Final = 4000
UNFORMATTED_DIRS: Final = re.compile(
    r"^litellm/(enterprise|ui|vscode-extension|rust|proxy-extras|packaging|cli|scripts|runtime)/"
)
GATES: Final = ("ruff_strict_gate.py", "type_discipline_gate.py", "test_quality_gate.py", "type_check_gate.py")
CHECKOUT_SCRIPT: Final = """set -e
[ -d "$1/.git" ] || git -c safe.directory='*' clone --quiet --shared --no-checkout \\
    --upload-pack="git -c safe.directory='*' upload-pack" "$2" "$1"
cd "$1"
git checkout --quiet --detach --force "$3"
[ ! -s "$4" ] || git apply --index "$4"
"""

Command = tuple[Path, tuple[str, ...]]
Commands = Callable[[Path, Path, tuple[str, ...]], tuple[Command, ...]]


@dataclass(frozen=True, slots=True)
class LintFailure:
    command: str
    output: str

    def render(self) -> str:
        return f"$ {self.command}\n{self.output[-LINT_OUTPUT_CHARS:]}"


def lint_commands(tree: Path, venv: Path, changed: tuple[str, ...]) -> tuple[Command, ...]:
    python: Final = str(venv / "bin" / "python")
    ruff: Final = str(venv / "bin" / "ruff")
    formatted: Final = tuple(path for path in changed if UNFORMATTED_DIRS.match(path) is None)
    format_check: Final = (
        ((tree, (ruff, "format", "--check", "--exclude", "/enterprise/", *formatted)),) if formatted else ()
    )
    gates: Final = tuple((tree, (python, f"litellm/scripts/{gate}", "--base", "HEAD")) for gate in GATES)
    return (
        *format_check,
        (tree / "litellm", (ruff, "check", ".")),
        (tree, (ruff, "check", "--config", ".github/linters/ruff-tests.toml", "tests")),
        (tree, (python, "litellm/scripts/check_mcp_operation_boundary.py")),
        *gates,
    )


def lint_failures(repo: Path, user: str | None, commands: Commands = lint_commands) -> tuple[LintFailure, ...]:
    _git(repo, "add", "--intent-to-add", "--all")
    changed: Final = tuple(
        _git(repo, "diff", "--name-only", "--diff-filter=ACMR", "HEAD", "--", ":(glob)litellm/**/*.py").split()
    )
    tree: Final = Path(sandbox_env(user)["HOME"]) / ".cache" / "sdk-watch-lint"
    with tempfile.NamedTemporaryFile(suffix=".patch") as patch:
        patch.write(_git(repo, "diff", "--binary", "HEAD").encode())
        patch.flush()
        os.chmod(patch.name, 0o644)
        base: Final = _git(repo, "rev-parse", "HEAD").strip()
        checkout: Final = ("sh", "-c", CHECKOUT_SCRIPT, "sh", str(tree), str(repo), base, patch.name)
        prepared: Final = run_captured(checkout, Path("/"), user, LINT_TIMEOUT_SECONDS)
    if not _passed(prepared):
        return (_failure(f"check out the change into {tree}", prepared),)
    venv: Final = repo / ".venv"
    venv_first: Final = ("env", f"PATH={venv / 'bin'}:{sandbox_env(user)['PATH']}")
    runs: Final = tuple(
        (command, run_captured((*venv_first, *command), cwd, user, LINT_TIMEOUT_SECONDS))
        for cwd, command in commands(tree, venv, changed)
    )
    return tuple(
        _failure(shlex.join(command).replace(f"{tree}/", ""), run) for command, run in runs if not _passed(run)
    )


def _passed(run: Run) -> bool:
    return isinstance(run, Finished) and run.exit_code == 0


def _failure(command: str, run: Run) -> LintFailure:
    match run:
        case Finished(exit_code=exit_code, output=output):
            return LintFailure(command=command, output=f"exit code {exit_code}\n{output}")
        case TimedOut(output=output):
            return LintFailure(command=command, output=f"timed out after {LINT_TIMEOUT_SECONDS} s\n{output}")
        case _:
            assert_never(run)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(("git", "-C", str(repo), *args), capture_output=True, text=True, check=True).stdout
