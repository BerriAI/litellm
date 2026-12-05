from __future__ import annotations

import ast
import os
import re
import textwrap
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Annotated, Final, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from codex.run import CodexRun

RESULTS_PATH_ENV: Final = "CODEX_COMPAT_RESULTS_PATH"
DETAIL_LIMIT: Final = 500
_ROW_FILE_PREFIX: Final = "test_"
_ROW_FILE_SUFFIX: Final = "_e2e.py"
_ROW_CLASS_PREFIX: Final = "TestCodex"
_WORD_BOUNDARY: Final = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_RUN_DUMP_PREFIX: Final = f"{CodexRun.__name__}("
_STDERR_TAIL: Final = 400
_WARNING_PREFIX: Final = "WARNING:"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Passed(_Frozen):
    status: Literal["pass"] = "pass"
    first_attempt_error: str | None = None


class Failed(_Frozen):
    status: Literal["fail"] = "fail"
    error: str = Field(min_length=1)


class KnownGap(_Frozen):
    status: Literal["known_gap"] = "known_gap"
    reason: str = Field(min_length=1)
    first_attempt_error: str | None = None


class NotTested(_Frozen):
    status: Literal["not_tested"] = "not_tested"
    reason: str | None = None


type Outcome = Annotated[Passed | Failed | KnownGap | NotTested, Field(discriminator="status")]


class CellResult(_Frozen):
    nodeid: str
    row: str
    row_name: str
    setup: str
    outcome: Outcome


_CELL_RESULT: Final = TypeAdapter(CellResult)


@dataclass(frozen=True, slots=True)
class _Cell:
    row: str
    row_name: str
    setup: str


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report: Final = yield
    destination: Final = os.environ.get(RESULTS_PATH_ENV)
    result: Final = cell_result(item, call, report)
    if destination and result is not None:
        append_result(Path(destination), result)
    return report


def cell_result(item: pytest.Item, call: pytest.CallInfo[None], report: pytest.TestReport) -> CellResult | None:
    cell: Final = _cell(item)
    outcome: Final = _outcome(item, call, report)
    if cell is None or outcome is None:
        return None
    return CellResult(nodeid=report.nodeid, row=cell.row, row_name=cell.row_name, setup=cell.setup, outcome=outcome)


def row_name(class_name: str) -> str:
    words: Final = _WORD_BOUNDARY.split(class_name.removeprefix(_ROW_CLASS_PREFIX))
    name: Final = " ".join(word if word.isupper() else word.lower() for word in words)
    return name[:1].upper() + name[1:]


def append_result(path: Path, result: CellResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as results:
        _ = results.write(result.model_dump_json(exclude_none=True).encode() + b"\n")


def read_results(path: Path) -> tuple[CellResult, ...]:
    return tuple(_CELL_RESULT.validate_json(line) for line in path.read_text().splitlines() if line.strip())


def _cell(item: pytest.Item) -> _Cell | None:
    name: Final = item.path.name
    row_class: Final = item.getparent(pytest.Class)
    is_row_file: Final = name.startswith(_ROW_FILE_PREFIX) and name.endswith(_ROW_FILE_SUFFIX)
    if not is_row_file or row_class is None or not isinstance(item, pytest.Function) or not hasattr(item, "callspec"):
        return None
    if "deployment" not in item.callspec.params:
        return None
    return _Cell(
        row=name.removeprefix(_ROW_FILE_PREFIX).removesuffix(_ROW_FILE_SUFFIX),
        row_name=row_name(row_class.name),
        setup=item.callspec.id,
    )


def _outcome(item: pytest.Item, call: pytest.CallInfo[None], report: pytest.TestReport) -> Outcome | None:
    expected_failure: Final[object] = vars(report).get("wasxfail")
    match report.when, report.outcome:
        case "teardown", _:
            return None
        case _, "skipped" if isinstance(expected_failure, str):
            return KnownGap(reason=expected_failure or "marked as an expected failure")
        case _, "failed":
            return Failed(error=_failure(item, call, report))
        case _, "skipped":
            return NotTested(reason=_skip_reason(report))
        case "call", "passed":
            return Passed()
        case _:
            return None


def _failure(item: pytest.Item, call: pytest.CallInfo[None], report: pytest.TestReport) -> str:
    text: Final = _exception_failure(item, call.excinfo) if call.excinfo is not None else report.longreprtext
    first_line: Final = next((line.strip() for line in text.splitlines() if line.strip()), f"{report.when} failed")
    return first_line if len(first_line) <= DETAIL_LIMIT else f"{first_line[: DETAIL_LIMIT - 3]}..."


def _exception_failure(item: pytest.Item, excinfo: pytest.ExceptionInfo[BaseException]) -> str:
    test_entries: Final = tuple(entry for entry in excinfo.traceback if entry.path == item.path)
    runs: Final = tuple(chain.from_iterable(_codex_runs(entry.locals) for entry in test_entries))
    stops: Final = tuple(dict.fromkeys(_stop_cause(run) for run in runs if run.exit_code != 0))
    if stops:
        return "; ".join(stops)
    if not test_entries:
        return excinfo.exconly()
    statement: Final = str(test_entries[-1].statement)
    raised_by_assert: Final = isinstance(excinfo.value, AssertionError) and excinfo.traceback[-1].path == item.path
    if str(excinfo.value).startswith(_RUN_DUMP_PREFIX) or (raised_by_assert and _asserts_with_a_dump(statement)):
        return f"This check failed: {' '.join(statement.split())}"
    return excinfo.exconly()


def _asserts_with_a_dump(statement: str) -> bool:
    try:
        tree: Final = ast.parse(textwrap.dedent(statement))
    except SyntaxError:
        return False
    match tree.body:
        case [ast.Assert(msg=None | ast.Constant(value=str()) | ast.JoinedStr())]:
            return False
        case [ast.Assert()]:
            return True
        case _:
            return False


def _stop_cause(run: CodexRun) -> str:
    if run.errors:
        return f"Codex stopped with the error: {run.errors[-1].message}"
    output: Final = (line for line in run.stderr.splitlines() if not line.lstrip().startswith(_WARNING_PREFIX))
    stderr_tail: Final = " ".join(" ".join(output).split())[-_STDERR_TAIL:]
    return f"Codex exited with code {run.exit_code}: {stderr_tail}".removesuffix(": ")


def _codex_runs(frame_locals: Mapping[str, object]) -> tuple[CodexRun, ...]:
    return tuple(value for value in frame_locals.values() if isinstance(value, CodexRun))


def _skip_reason(report: pytest.TestReport) -> str | None:
    match report.longrepr:
        case (str(), int(), str() as message):
            return message.removeprefix("Skipped: ")
        case _:
            return None
