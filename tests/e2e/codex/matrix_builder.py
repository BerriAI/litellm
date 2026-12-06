from __future__ import annotations

import re
import subprocess
import sys
from argparse import ArgumentParser
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import chain
from datetime import datetime, timezone
from functools import partial, reduce
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, FilePath, TypeAdapter

from codex.compat_results import CellResult, Failed, KnownGap, NotTested, Outcome, Passed, read_results
from codex.setups import SETUPS

SCHEMA_VERSION: Final = "1"
REGRESSION_EXIT_CODE: Final = 3
OUT_OF_ORDER_EXIT_CODE: Final = 4
UNMERGED_EXIT_CODE: Final = 5
BUILD_REFUSED_EXIT_CODE: Final = 6
_COMMIT_SHA: Final = re.compile(r"[0-9a-f]{40}")
MISSING: Final = "missing"
CODEX_DIR: Final = Path(__file__).resolve().parent

type IsAncestor = Callable[[str, str], bool | None]
type IsMerged = Callable[[str], bool | None]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MatrixRow(_Frozen):
    id: str
    name: str
    providers: Mapping[str, Outcome]


class Matrix(_Frozen):
    schema_version: Literal["1"]
    generated_at: str
    litellm_version: str
    codex_version: str
    providers: tuple[str, ...]
    features: tuple[MatrixRow, ...]


class Regression(_Frozen):
    feature_id: str
    feature_name: str
    provider: str
    old_status: Literal["pass"]
    new_status: str
    error: str


class BuildArgs(_Frozen):
    command: Literal["build"]
    results: tuple[FilePath, ...]
    out: Path
    litellm_version: str | None
    codex_version: str


@dataclass(frozen=True, slots=True)
class _Refusal:
    reason: str


class RegressionArgs(_Frozen):
    command: Literal["regressions"]
    old: FilePath
    new: FilePath


class PublishArgs(_Frozen):
    command: Literal["publish"]
    new: FilePath
    published: FilePath
    accept_regressions: bool


CLI_ARGS: Final = TypeAdapter[BuildArgs | RegressionArgs | PublishArgs](
    Annotated[BuildArgs | RegressionArgs | PublishArgs, Field(discriminator="command")]
)
REGRESSIONS: Final = TypeAdapter(tuple[Regression, ...])


def setup_columns(results: tuple[CellResult, ...]) -> tuple[str, ...]:
    declared: Final = tuple(setup.id for setup in SETUPS if isinstance(setup.id, str))
    extra: Final = sorted(frozenset(result.setup for result in results) - frozenset(declared))
    return (*declared, *extra)


def latest_attempts(attempts: tuple[tuple[CellResult, ...], ...]) -> tuple[CellResult, ...]:
    results: Final = tuple(chain.from_iterable(attempts))
    first_failures: Final = MappingProxyType(
        {result.nodeid: result.outcome.error for result in reversed(results) if isinstance(result.outcome, Failed)}
    )
    finals: Final = (MappingProxyType({result.nodeid: result for result in attempt}) for attempt in attempts)
    merged: Final = reduce(_merge_retry, finals, MappingProxyType[str, CellResult]({}))
    return tuple(_note_rerun(result, first_failures.get(result.nodeid)) for result in merged.values())


def _merge_retry(earlier: Mapping[str, CellResult], retry: Mapping[str, CellResult]) -> Mapping[str, CellResult]:
    kept: Final = {
        nodeid: result for nodeid, result in retry.items() if not _hides_a_failure(result, earlier.get(nodeid))
    }
    return MappingProxyType({**earlier, **kept})


def _hides_a_failure(retry: CellResult, earlier: CellResult | None) -> bool:
    return (
        isinstance(retry.outcome, NotTested | KnownGap) and earlier is not None and isinstance(earlier.outcome, Failed)
    )


def _note_rerun(result: CellResult, first_failure: str | None) -> CellResult:
    if first_failure is None or not isinstance(result.outcome, Passed | KnownGap):
        return result
    outcome: Final = result.outcome.model_copy(update={"first_attempt_error": first_failure})
    return result.model_copy(update={"outcome": outcome})


def aggregate(outcomes: tuple[Outcome, ...]) -> Outcome:
    failures: Final = tuple(outcome.error for outcome in outcomes if isinstance(outcome, Failed))
    if failures:
        return Failed(error="; ".join(failures))
    rerun_errors: Final = "; ".join(_first_attempt_errors(outcomes)) or None
    gaps: Final = tuple(outcome for outcome in outcomes if isinstance(outcome, KnownGap))
    if gaps:
        return gaps[0].model_copy(update={"first_attempt_error": rerun_errors})
    if any(isinstance(outcome, Passed) for outcome in outcomes):
        return Passed(first_attempt_error=rerun_errors)
    skips: Final = tuple(outcome for outcome in outcomes if isinstance(outcome, NotTested))
    return skips[0] if skips else NotTested()


def _first_attempt_errors(outcomes: tuple[Outcome, ...]) -> tuple[str, ...]:
    return tuple(
        outcome.first_attempt_error
        for outcome in outcomes
        if isinstance(outcome, Passed | KnownGap) and outcome.first_attempt_error
    )


def build_matrix(
    attempts: tuple[tuple[CellResult, ...], ...],
    *,
    columns: tuple[str, ...],
    litellm_version: str,
    codex_version: str,
    generated_at: datetime,
) -> Matrix:
    latest: Final = latest_attempts(attempts)
    names: Final = MappingProxyType({result.row: result.row_name for result in latest})
    return Matrix(
        schema_version=SCHEMA_VERSION,
        generated_at=generated_at.isoformat(),
        litellm_version=litellm_version,
        codex_version=codex_version,
        providers=columns,
        features=tuple(
            MatrixRow(
                id=row,
                name=names[row],
                providers=MappingProxyType({column: _cell(latest, row, column) for column in columns}),
            )
            for row in sorted(names, key=lambda row: names[row])
        ),
    )


def _cell(attempts: tuple[CellResult, ...], row: str, column: str) -> Outcome:
    return aggregate(tuple(result.outcome for result in attempts if result.row == row and result.setup == column))


def _cells(matrix: Matrix) -> Iterator[tuple[MatrixRow, str, Outcome]]:
    for row in matrix.features:
        for column, outcome in row.providers.items():
            yield row, column, outcome


def find_regressions(old: Matrix, new: Matrix) -> tuple[Regression, ...]:
    new_cells: Final = MappingProxyType({(row.id, column): outcome for row, column, outcome in _cells(new)})
    return tuple(
        Regression(
            feature_id=row.id,
            feature_name=row.name,
            provider=column,
            old_status="pass",
            new_status=_status(new_cells.get((row.id, column))),
            error=_detail(new_cells.get((row.id, column))),
        )
        for row, column, outcome in _cells(old)
        if isinstance(outcome, Passed) and not isinstance(new_cells.get((row.id, column)), Passed)
    )


def _status(outcome: Outcome | None) -> str:
    return MISSING if outcome is None else outcome.status


def _detail(outcome: Outcome | None) -> str:
    match outcome:
        case Failed(error=error):
            return error
        case KnownGap(reason=reason) | NotTested(reason=str() as reason):
            return reason
        case Passed() | NotTested() | None:
            return ""


def _build(args: BuildArgs) -> int:
    attempts: Final = tuple(read_results(path) for path in args.results)
    results: Final = tuple(chain.from_iterable(attempts))
    match _litellm_version(frozenset(result.litellm_revision for result in results), args.litellm_version):
        case _Refusal(reason=reason):
            _ = sys.stderr.write(reason + "\n")
            return BUILD_REFUSED_EXIT_CODE
        case str() as litellm_version:
            _write(
                build_matrix(
                    attempts,
                    columns=setup_columns(results),
                    litellm_version=litellm_version,
                    codex_version=args.codex_version,
                    generated_at=datetime.now(timezone.utc),
                ),
                args.out,
            )
            return 0


def _litellm_version(tested: frozenset[str | None], typed: str | None) -> str | _Refusal:
    match tuple(tested), typed:
        case () | (None,), str() as version:
            return version
        case (str() as revision,), None:
            return revision
        case (str() as revision,), str() as version if version == revision:
            return revision
        case (str() as revision,), str() as version:
            return _Refusal(f"The results tested LiteLLM {revision}, not the {version} that --litellm-version names")
        case () | (None,), None:
            return _Refusal(
                "The results name no LiteLLM commit, so pass the one the build tested with --litellm-version"
            )
        case _:
            names: Final = ", ".join(sorted(revision or "none" for revision in tested))
            return _Refusal(f"The results name several LiteLLM commits ({names}), so they are not from one build")


def _regressions(args: RegressionArgs) -> int:
    return REGRESSION_EXIT_CODE if _report_regressions(_read(args.old), _read(args.new)) else 0


def _publish(args: PublishArgs, is_ancestor: IsAncestor, is_merged: IsMerged) -> int:
    published: Final = _read(args.published)
    new: Final = _read(args.new)
    unmerged: Final = _unmerged(new, is_merged)
    if unmerged is not None:
        _ = sys.stderr.write(unmerged + "\n")
        return UNMERGED_EXIT_CODE
    out_of_order: Final = _out_of_order(published, new, is_ancestor)
    if out_of_order is not None:
        _ = sys.stderr.write(out_of_order + "\n")
        return OUT_OF_ORDER_EXIT_CODE
    if _report_regressions(published, new) and not args.accept_regressions:
        return REGRESSION_EXIT_CODE
    _write(new, args.published)
    return 0


def _unmerged(new: Matrix, is_merged: IsMerged) -> str | None:
    if _COMMIT_SHA.fullmatch(new.litellm_version) is None:
        return f"The new table names LiteLLM {new.litellm_version}, which is not a full commit SHA"
    match is_merged(new.litellm_version):
        case True:
            return None
        case False:
            return f"The new table tested LiteLLM {new.litellm_version}, which is not on origin's default branch"
        case None:
            return (
                f"This checkout cannot tell whether LiteLLM {new.litellm_version} is on origin's default branch. "
                "Check that origin is reachable and this clone has the commit with its history, unshallowing a "
                "shallow clone, and run publish again"
            )


def _out_of_order(published: Matrix, new: Matrix, is_ancestor: IsAncestor) -> str | None:
    if _COMMIT_SHA.fullmatch(published.litellm_version) is None:
        return (
            f"The published table names LiteLLM {published.litellm_version}, which is not a full commit SHA, so "
            "publish cannot tell whether the new table is newer. Check the new table and copy it over by hand"
        )
    match is_ancestor(published.litellm_version, new.litellm_version):
        case True:
            return None
        case False:
            return (
                f"The new table tested LiteLLM {new.litellm_version}, "
                f"which does not come after the published table's {published.litellm_version}"
            )
        case None:
            return (
                f"This checkout cannot tell whether LiteLLM {new.litellm_version} comes after "
                f"{published.litellm_version}. Fetch both commits with their history, unshallowing a shallow clone, "
                "and run publish again"
            )


def git_is_ancestor(older: str, newer: str, *, repo: Path) -> bool | None:
    check: Final = subprocess.run(
        ("git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer), capture_output=True, check=False
    )
    match check.returncode:
        case 0:
            return True
        case 1:
            return False if _git(repo, "rev-parse", "--is-shallow-repository") == "false" else None
        case _:
            return None


def git_is_merged(commit: str, *, repo: Path) -> bool | None:
    remote_head: Final = _git(repo, "ls-remote", "--symref", "origin", "HEAD") or ""
    branch: Final = next(
        (line.split()[1].removeprefix("refs/heads/") for line in remote_head.splitlines() if line.startswith("ref: ")),
        None,
    )
    if branch is None:
        return None
    if _git(repo, "fetch", "--quiet", "origin", f"+refs/heads/{branch}:refs/remotes/origin/{branch}") is None:
        return None
    return git_is_ancestor(commit, f"origin/{branch}", repo=repo)


def _git(repo: Path, *args: str) -> str | None:
    result: Final = subprocess.run(("git", "-C", str(repo), *args), capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _read(path: Path) -> Matrix:
    return Matrix.model_validate_json(path.read_bytes())


def _write(matrix: Matrix, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    _ = out.write_text(matrix.model_dump_json(indent=2, exclude_none=True) + "\n")


def _report_regressions(old: Matrix, new: Matrix) -> tuple[Regression, ...]:
    regressions: Final = find_regressions(old, new)
    _ = sys.stdout.write(REGRESSIONS.dump_json(regressions, indent=2).decode() + "\n")
    return regressions


def main(
    argv: tuple[str, ...],
    is_ancestor: IsAncestor = partial(git_is_ancestor, repo=CODEX_DIR),
    is_merged: IsMerged = partial(git_is_merged, repo=CODEX_DIR),
) -> int:
    parser: Final = ArgumentParser(prog="python -m codex.matrix_builder")
    commands: Final = parser.add_subparsers(dest="command", required=True)
    build: Final = commands.add_parser("build")
    _ = build.add_argument("--results", nargs="+", required=True)
    _ = build.add_argument("--out", required=True)
    _ = build.add_argument("--litellm-version", dest="litellm_version")
    _ = build.add_argument("--codex-version", dest="codex_version", required=True)
    regressions: Final = commands.add_parser("regressions")
    _ = regressions.add_argument("--old", required=True)
    _ = regressions.add_argument("--new", required=True)
    publish: Final = commands.add_parser("publish")
    _ = publish.add_argument("--new", required=True)
    _ = publish.add_argument("--published", required=True)
    _ = publish.add_argument("--accept-regressions", dest="accept_regressions", action="store_true")
    match CLI_ARGS.validate_python(vars(parser.parse_args(argv))):
        case BuildArgs() as build_args:
            return _build(build_args)
        case RegressionArgs() as regression_args:
            return _regressions(regression_args)
        case PublishArgs() as publish_args:
            return _publish(publish_args, is_ancestor, is_merged)


if __name__ == "__main__":
    raise SystemExit(main(tuple(sys.argv[1:])))
