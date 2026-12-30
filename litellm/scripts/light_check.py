"""Fast pre-push lint over only the files a branch changed.

Runs the same checkers as the whole-tree gates (ruff, ruff strict, type discipline,
test quality, basedpyright) but only on the changed files, once on the working tree and
once on the merge base, and fails when a rule's count across those files grew. That is
the gates' delta rule narrowed to the diff, so it finishes in seconds. It can't see an
error the change causes in a file it didn't touch, which is why CI keeps the whole-tree
gates as the final word. Each run's output is saved to check_light.log in the worktree's git dir, replacing the last
run's, and a FAIL lists every file it is about on its own `check-light: failed on <path>` line.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Final, NamedTuple

from default_branch import resolve_base_ref
from lint_base_counts import REPO_GIT, Git, resolve_base_point
from type_check_gate import (
    ANY_CAPS,
    BASEDPYRIGHT_THREADS,
    TYPECHECK_ENV_DIR,
    ensure_typecheck_env,
    node_options_with_heap,
)

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
LOG_NAME: Final = "check_light.log"
SCRIPTS: Final = "litellm/scripts"
STRICT_CONFIG: Final = ".github/linters/ruff-strict.toml"
TESTS_CONFIG: Final = ".github/linters/ruff-tests.toml"
BASE_OVERLAY: Final = (
    "pyproject.toml",
    STRICT_CONFIG,
    TESTS_CONFIG,
    f"{SCRIPTS}/check_type_discipline.py",
    f"{SCRIPTS}/check_test_quality.py",
)

_HUNK: Final = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_LIT_LINE: Final = re.compile(r"^(?P<file>.+?):(?P<line>\d+): (?P<code>[A-Z]+\d+) (?P<message>.*)$")


class Finding(NamedTuple):
    file: str
    line: int
    rule: str
    message: str


class Scope(NamedTuple):
    head: tuple[str, ...]
    base: tuple[str, ...]
    added: frozenset[str]


class Check(NamedTuple):
    name: str
    in_scope: Callable[[str], bool]
    run: Callable[[Path, Sequence[str]], tuple[Finding, ...]]


class Breach(NamedTuple):
    check: str
    rule: str
    base: int
    head: int
    findings: tuple[Finding, ...]


def _is_litellm(path: str) -> bool:
    return path.startswith("litellm/")


def _is_test(path: str) -> bool:
    return path.startswith("tests/")


def parse_scope(name_status: str, untracked: Sequence[str] = ()) -> Scope:
    """Changed Python files from `git diff --name-status -M`: the paths to check on
    the working tree, and the paths the same files had on the merge base (a rename's
    old name, nothing for an added file) so a moved file is compared with itself."""
    rows: Final = tuple(line.split("\t") for line in name_status.splitlines() if line.strip())
    head: Final = tuple(row[-1] for row in rows if not row[0].startswith("D"))
    base: Final = tuple(row[1] for row in rows if not row[0].startswith("A"))
    return Scope(
        tuple(sorted({path for path in (*head, *untracked) if path.endswith(".py")})),
        tuple(sorted({path for path in base if path.endswith(".py")})),
        frozenset((*(row[-1] for row in rows if row[0].startswith("A")), *untracked)),
    )


def parse_changed_lines(diff_text: str) -> Mapping[str, frozenset[int]]:
    hunks: Final = tuple(
        (path, range(int(match.group(1)), int(match.group(1)) + int(match.group(2) or 1)))
        for path, match in _hunks(diff_text)
        if match.group(2) != "0"
    )
    return {path: frozenset(chain.from_iterable(lines for p, lines in hunks if p == path)) for path, _ in hunks}


def _hunks(diff_text: str) -> Iterator[tuple[str, re.Match[str]]]:
    for section in f"\n{diff_text}".split("\n+++ b/")[1:]:
        lines: Final = section.splitlines()
        for line in lines[1:]:
            if match := _HUNK.match(line):
                yield lines[0], match


def breaches(
    check: str,
    head: Sequence[Finding],
    base: Sequence[Finding],
    changed: Mapping[str, frozenset[int]],
    whole_files: frozenset[str] = frozenset(),
) -> tuple[Breach, ...]:
    """Rules whose count over the changed files is higher on the working tree than on
    the merge base, each with its findings on the lines the change added."""
    head_counts: Final = Counter(f.rule for f in head)
    base_counts: Final = Counter(f.rule for f in base)
    return tuple(
        Breach(
            check,
            rule,
            base_counts[rule],
            count,
            tuple(
                f
                for f in sorted(head)
                if f.rule == rule and (f.file in whole_files or f.line in changed.get(f.file, frozenset()))
            ),
        )
        for rule, count in sorted(head_counts.items())
        if count > base_counts[rule]
    )


def render(breach: Breach) -> str:
    header: Final = f"{breach.check} {breach.rule}: {breach.base} -> {breach.head} in the changed files"
    if not breach.findings:
        return (
            f"{header}\n  none sit on a changed line, so the change moved or re-triggered one elsewhere in these files"
        )
    return "\n".join((header, *(f"  {f.file}:{f.line}: {f.message}" for f in breach.findings)))


def _run(cmd: Sequence[str], cwd: Path, env: Mapping[str, str] | None = None) -> str:
    proc: Final = subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True, env=dict(env) if env else None)
    if proc.returncode not in (0, 1):
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"{cmd[0]} exited {proc.returncode}")
    return proc.stdout


def _relative(raw: str, root: Path) -> str:
    path: Final = Path(raw)
    return (path if path.is_absolute() else root / path).resolve().relative_to(root.resolve()).as_posix()


def _ruff(config: str | None) -> Callable[[Path, Sequence[str]], tuple[Finding, ...]]:
    def run(root: Path, files: Sequence[str]) -> tuple[Finding, ...]:
        out: Final = _run(
            (
                "ruff",
                "check",
                "--force-exclude",
                "--output-format",
                "json",
                *(("--config", str(root / config)) if config else ()),
                *files,
            ),
            root,
        )
        return tuple(
            Finding(
                _relative(item["filename"], root), item["location"]["row"], item["code"] or "syntax", item["message"]
            )
            for item in json.loads(out or "[]")
        )

    return run


def _lit_checker(script: str) -> Callable[[Path, Sequence[str]], tuple[Finding, ...]]:
    def run(root: Path, files: Sequence[str]) -> tuple[Finding, ...]:
        out: Final = _run((sys.executable, str(root / SCRIPTS / script), *files), root)
        return tuple(
            Finding(_relative(m.group("file"), root), int(m.group("line")), m.group("code"), m.group("message"))
            for line in out.splitlines()
            if (m := _LIT_LINE.match(line)) is not None
        )

    return run


def _basedpyright(root: Path, files: Sequence[str]) -> tuple[Finding, ...]:
    bin_dir: Final = TYPECHECK_ENV_DIR / "bin"
    out: Final = _run(
        (
            str(bin_dir / "basedpyright"),
            "--outputjson",
            "--project",
            str(root / "pyproject.toml"),
            "--pythonpath",
            str(bin_dir / "python"),
            "--threads",
            str(BASEDPYRIGHT_THREADS),
            *files,
        ),
        root,
        {**os.environ, "NODE_OPTIONS": node_options_with_heap(os.environ)},
    )
    return tuple(
        Finding(
            _relative(diag["file"], root),
            diag["range"]["start"]["line"] + 1,
            diag.get("rule") or "<uncoded>",
            diag["message"].splitlines()[0],
        )
        for diag in json.loads(out or "{}").get("generalDiagnostics", [])
        if diag.get("severity") == "error"
    )


CHECKS: Final = (
    Check("ruff", _is_litellm, _ruff(None)),
    Check("ruff-strict", _is_litellm, _ruff(STRICT_CONFIG)),
    Check("ruff-tests", _is_test, _ruff(TESTS_CONFIG)),
    Check("type-discipline", _is_litellm, _lit_checker("check_type_discipline.py")),
    Check("test-quality", _is_test, _lit_checker("check_test_quality.py")),
    Check("basedpyright", _is_litellm, _basedpyright),
)


_CI_FORMAT_SKIPPED: Final = re.compile(
    r"^litellm/(enterprise|ui|vscode-extension|rust|proxy-extras|packaging|cli|scripts|runtime)/"
)


def format_targets(files: Sequence[str]) -> tuple[str, ...]:
    return tuple(f for f in files if _is_litellm(f) and not _CI_FORMAT_SKIPPED.match(f))


def unformatted(files: Sequence[str], root: Path = REPO_ROOT) -> tuple[str, ...]:
    targets: Final = format_targets(files)
    if not targets:
        return ()
    out: Final = _run(("ruff", "format", "--check", "--exclude", "/enterprise/", *targets), root)
    return tuple(
        line.removeprefix("Would reformat: ") for line in out.splitlines() if line.startswith("Would reformat")
    )


@contextlib.contextmanager
def base_tree(ref: str, root: Path = REPO_ROOT) -> Iterator[Path]:
    """The merge base checked out beside the repo, with today's configs and checkers
    copied in so both sides are judged by the same rules."""
    parent: Final = Path(tempfile.mkdtemp(prefix="light_check_"))
    worktree: Final = parent / "wt"
    try:
        _run(("git", "worktree", "add", "--detach", str(worktree), ref), root)
        for relative in BASE_OVERLAY:
            (worktree / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(root / relative, worktree / relative)
        yield worktree
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)], cwd=root, capture_output=True, text=True
        )
        shutil.rmtree(parent, ignore_errors=True)


def _only(files: Sequence[str], check: Check) -> tuple[str, ...]:
    return tuple(f for f in files if check.in_scope(f))


def _check_breaches(
    check: Check, scope: Scope, changed: Mapping[str, frozenset[int]], base_root: Path
) -> tuple[Breach, ...]:
    head: Final = _only(scope.head, check)
    base: Final = _only(scope.base, check)
    if not head:
        return ()
    return breaches(
        check.name, check.run(REPO_ROOT, head), check.run(base_root, base) if base else (), changed, scope.added
    )


def run_checks(scope: Scope, changed: Mapping[str, frozenset[int]], base_root: Path) -> tuple[Breach, ...]:
    return tuple(chain.from_iterable(_check_breaches(check, scope, changed, base_root) for check in CHECKS))


def exit_code(found: Sequence[Breach], reformat: Sequence[str]) -> int:
    return 1 if reformat or any(b.rule not in ANY_CAPS for b in found) else 0


def _breach_files(breach: Breach, scope: Scope) -> tuple[str, ...]:
    if breach.findings:
        return tuple(f.file for f in breach.findings)
    return next((_only(scope.head, check) for check in CHECKS if check.name == breach.check), scope.head)


def failing_files(found: Sequence[Breach], reformat: Sequence[str], scope: Scope) -> tuple[str, ...]:
    failing: Final = (b for b in found if b.rule not in ANY_CAPS)
    return tuple(sorted({*reformat, *chain.from_iterable(_breach_files(b, scope) for b in failing)}))


def start_log(git: Git = REPO_GIT) -> Path | None:
    path: Final = Path(git(["rev-parse", "--path-format=absolute", "--git-path", LOG_NAME]).strip())
    try:
        path.write_text("")
    except OSError as error:
        print(
            f"check-light: cannot write {path} ({error.strerror}), so this run's output is not saved", file=sys.stderr
        )
        return None
    return path


def printer(log: Path | None) -> Callable[[str], None]:
    def say(line: str) -> None:
        print(line, flush=True)
        if log is not None:
            with log.open("a") as handle:
                handle.write(f"{line}\n")

    return say


def shared_base_point(base_ref: str, git: Git = REPO_GIT) -> str:
    if not git(["merge-base", base_ref, "HEAD"]).strip():
        raise SystemExit(
            f"check-light: HEAD shares no history with {base_ref}, which happens in a shallow clone. "
            + "Run `git fetch --unshallow origin` and retry."
        )
    return resolve_base_point(base_ref, git)


def main() -> int:
    parser: Final = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default=None, help="Comparison ref (default: origin's default branch)")
    args: Final = parser.parse_args()
    started: Final = time.monotonic()
    say: Final = printer(start_log())

    def git(*cmd: str) -> str:
        return _run(("git", *cmd), REPO_ROOT)

    base_point: Final = shared_base_point(resolve_base_ref(args.base, REPO_ROOT))
    scope: Final = parse_scope(
        git("diff", "--name-status", "-M", base_point),
        git("ls-files", "--others", "--exclude-standard").splitlines(),
    )
    if not scope.head:
        say("check-light: no changed Python files. PASS")
        return 0
    say(f"check-light: {len(scope.head)} changed Python file(s) against {base_point[:12]}")
    if any(_is_litellm(f) for f in scope.head):
        ensure_typecheck_env()
    with base_tree(base_point) as base_root:
        found: Final = run_checks(
            scope, parse_changed_lines(git("diff", base_point, "--unified=0", "--no-color", "--", "*.py")), base_root
        )
    reformat: Final = unformatted(scope.head)
    for breach in found:
        say(render(breach))
        if breach.rule in ANY_CAPS:
            say(f"  not failing: CI allows {breach.rule} to grow while the codebase total stays under its cap")
    for path in reformat:
        say(f"ruff-format: {path} would be reformatted (fix: uv run --no-sync ruff format {path})")
    elapsed: Final = f"{time.monotonic() - started:.0f}s"
    if exit_code(found, reformat):
        for path in failing_files(found, reformat, scope):
            say(f"check-light: failed on {path}")
        say(f"check-light: FAIL in {elapsed}")
        return 1
    say(f"check-light: PASS in {elapsed}. CI still runs the whole-tree gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
