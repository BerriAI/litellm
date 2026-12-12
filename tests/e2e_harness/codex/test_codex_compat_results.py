from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import pytest
from codex.compat_results import (
    RESULTS_PATH_ENV,
    REVISION_FILE,
    Failed,
    KnownGap,
    NotTested,
    Outcome,
    Passed,
    read_results,
    row_name,
)
from codex.matrix_builder import MatrixRow, build_matrix

pytest_plugins = ("pytester",)

E2E_DIR: Final = Path(__file__).resolve().parents[2] / "e2e"
COLUMNS: Final = ("openai", "vertex_ai", "azure_openai", "bedrock_runtime")
CONFTEST: Final = """
import pytest
from codex.compat_results import pytest_runtest_makereport as pytest_runtest_makereport


@pytest.fixture
def setup(deployment):
    if deployment == "unregistered":
        raise RuntimeError("could not register the model")
    return deployment
"""
ROW_FILES: Final = MappingProxyType(
    {
        "test_alpha_row_e2e.py": """
import pytest


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param("passes", id="openai"),
        pytest.param("breaks", id="vertex_ai", marks=pytest.mark.xfail(strict=True, reason="the gateway drops it")),
        pytest.param("passes", id="azure_openai", marks=pytest.mark.xfail(strict=True, reason="fixed upstream")),
        pytest.param("skips", id="bedrock_runtime"),
    ),
)
class TestCodexAlphaRow:
    def test_cell(self, deployment):
        if deployment == "breaks":
            raise AssertionError("no web_search item")
        if deployment == "skips":
            pytest.skip("no AWS credentials")
""",
        "test_beta_e2e.py": """
import pytest


@pytest.mark.parametrize(
    "deployment", (pytest.param("answers", id="openai"), pytest.param("unregistered", id="vertex_ai"))
)
class TestCodexBeta:
    def test_cell(self, setup):
        assert setup == "the marker", "the answer lacked the marker"
""",
        "test_flaky_e2e.py": """
import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("deployment", (pytest.param("flaky", id="openai"),))
class TestCodexFlaky:
    def test_cell(self, deployment):
        first_attempt = Path(os.environ["FIRST_ATTEMPT_FLAG"])
        if not first_attempt.exists():
            first_attempt.write_text("done")
            raise AssertionError("the first attempt failed")
""",
        "test_helper.py": """
import pytest


@pytest.mark.parametrize("deployment", (pytest.param("passes", id="openai"),))
class TestCodexHelper:
    def test_cell(self, deployment):
        pass
""",
        "test_unparametrized_e2e.py": """
class TestCodexUnparametrized:
    def test_cell(self):
        pass


def test_outside_a_class():
    pass
""",
    }
)
EXPECTED_CELLS: Final[MappingProxyType[tuple[str, str], Outcome]] = MappingProxyType(
    {
        ("alpha_row", "openai"): Passed(),
        ("alpha_row", "vertex_ai"): KnownGap(reason="the gateway drops it"),
        ("alpha_row", "azure_openai"): Failed(error="[XPASS(strict)] fixed upstream"),
        ("alpha_row", "bedrock_runtime"): NotTested(reason="no AWS credentials"),
        ("beta", "openai"): Failed(error="AssertionError: the answer lacked the marker"),
        ("beta", "vertex_ai"): Failed(error="RuntimeError: could not register the model"),
        ("beta", "azure_openai"): NotTested(),
        ("beta", "bedrock_runtime"): NotTested(),
        ("flaky", "openai"): Passed(first_attempt_error="AssertionError: the first attempt failed"),
        ("flaky", "vertex_ai"): NotTested(),
        ("flaky", "azure_openai"): NotTested(),
        ("flaky", "bedrock_runtime"): NotTested(),
    }
)
CODEX_RUNS: Final = """
from codex.run import CodexError, CodexRun

RATE_LIMITED = CodexError(message="exceeded retry limit, last status: 429 Too Many Requests", status_code=429)
RECONNECTING = CodexError(message="Reconnecting... 1/5", status_code=None)
WARNING = "WARNING: proceeding, even though we could not create PATH aliases under /tmp/codex-cli-home-k3j9x2/.codex"
PANIC = "thread 'main' panicked at src/main.rs:9:5:\\n  boom\\n"
SHORT_STDERR = WARNING + "\\nReading prompt from stdin...\\n" + PANIC
LONG_STDERR = "Reading prompt from stdin...\\n" + "retrying the request\\n" * 30 + PANIC


def codex_run(exit_code, errors=(), stderr=""):
    return CodexRun(
        exit_code=exit_code,
        thread_id="thread",
        commands=(),
        patched_files=(),
        mcp_calls=(),
        answer="",
        usage=None,
        errors=errors,
        stderr=stderr,
        web_searches=0,
    )
"""
FAILURES_ROW: Final = """
import pytest
from codex_runs import LONG_STDERR, RATE_LIMITED, RECONNECTING, SHORT_STDERR, codex_run
from codex.setups import require_feature


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param((1, (RECONNECTING, RATE_LIMITED, RATE_LIMITED)), id="openai"),
        pytest.param((0, ()), id="vertex_ai"),
        pytest.param((0, (RECONNECTING,)), id="azure_openai"),
        pytest.param((101, (), SHORT_STDERR), id="bedrock_runtime"),
        pytest.param((101, (), LONG_STDERR), id="bedrock_mantle"),
    ),
)
class TestCodexFailures:
    def test_cell(self, deployment):
        run = codex_run(*deployment)
        assert run.answer == "the marker", run


@pytest.mark.parametrize("deployment", (pytest.param("missing", id="openai"),))
class TestCodexMissingFeature:
    def test_cell(self, deployment):
        run = codex_run(0)
        require_feature(run.answer == "the marker", run)


def wait_for_spend_logs():
    raise TimeoutError("no spend log row")


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param("subagent", id="openai"),
        pytest.param("effort", id="vertex_ai"),
        pytest.param("stopped", id="azure_openai"),
    ),
)
class TestCodexOtherChecks:
    def test_cell(self, deployment):
        run = codex_run(1, (RATE_LIMITED,)) if deployment == "stopped" else codex_run(0)
        subagents = ("forked",)
        requested = ("high", "medium", None)
        if deployment == "stopped":
            wait_for_spend_logs()
        if deployment == "subagent":
            assert not subagents, (
                subagents,
                run,
            )
        assert all(effort == "high" for effort in requested), requested
"""
LATER_STEP_ROW: Final = """
import subprocess

import pytest
from codex_runs import codex_run


@pytest.mark.parametrize(
    "deployment",
    (
        pytest.param("times_out", id="openai"),
        pytest.param("no_thread", id="vertex_ai"),
        pytest.param("wrong_answer", id="azure_openai"),
        pytest.param("no_message", id="bedrock_runtime"),
    ),
)
class TestCodexLaterStep:
    def test_cell(self, deployment):
        run = codex_run(0)
        if deployment == "times_out":
            raise subprocess.TimeoutExpired(cmd="codex exec resume", timeout=600)
        if deployment == "no_thread":
            assert {}["thread_id"] is not None, run
        if deployment == "no_message":
            assert run.web_searches > 0
        assert run.answer == "the marker", "the answer lacked the marker"
"""
RECORDED_PHASES: Final = 8
INNER_PLUGINS_OFF: Final = ("-p", "no:cacheprovider", "-p", "no:asyncio", "-p", "no:pytest-retry")


def _suite(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> Path:
    results: Final = pytester.path / "results" / "codex.jsonl"
    monkeypatch.setenv(RESULTS_PATH_ENV, str(results))
    monkeypatch.setenv("FIRST_ATTEMPT_FLAG", str(pytester.path / "first-attempt"))
    _ = pytester.makeconftest(CONFTEST)
    for name, source in ROW_FILES.items():
        _ = (pytester.path / name).write_text(source)
    return results


def _cells(results: Path) -> MappingProxyType[tuple[str, str], Outcome]:
    matrix: Final = build_matrix(
        (read_results(results),),
        columns=COLUMNS,
        litellm_version="1.0.0",
        codex_version="0.1.0",
        generated_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    return MappingProxyType(dict(chain.from_iterable(_row_cells(row) for row in matrix.features)))


def _row_cells(row: MatrixRow) -> Iterator[tuple[tuple[str, str], Outcome]]:
    return (((row.id, column), outcome) for column, outcome in row.providers.items())


def test_every_row_cell_records_its_outcome_and_a_rerun_keeps_the_last_attempt(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    results: Final = _suite(pytester, monkeypatch)

    run: Final = pytester.runpytest_inprocess(*INNER_PLUGINS_OFF, "--reruns", "1", "--only-rerun", "first")

    run.assert_outcomes(passed=5, failed=2, errors=1, skipped=1, xfailed=1)
    assert run.parseoutcomes()["rerun"] == 1
    assert _cells(results) == EXPECTED_CELLS
    assert next(result.row_name for result in read_results(results) if result.row == "alpha_row") == "Alpha row"


def test_xdist_workers_record_each_attempt_once(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    results: Final = _suite(pytester, monkeypatch)
    monkeypatch.setenv("PYTHONPATH", str(E2E_DIR))

    run: Final = pytester.runpytest_subprocess(*INNER_PLUGINS_OFF, "-n", "2", "--reruns", "1", "--only-rerun", "first")

    run.assert_outcomes(passed=5, failed=2, errors=1, skipped=1, xfailed=1)
    assert run.parseoutcomes()["rerun"] == 1
    assert len(read_results(results)) == RECORDED_PHASES
    assert _cells(results) == EXPECTED_CELLS


def test_nothing_is_written_without_the_results_path(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    results: Final = _suite(pytester, monkeypatch)
    monkeypatch.delenv(RESULTS_PATH_ENV)

    _ = pytester.runpytest_inprocess(*INNER_PLUGINS_OFF)

    assert not results.parent.exists()


@pytest.mark.parametrize(("revision_file", "recorded"), (("f" * 40 + "\n", "f" * 40), ("\n", None), (None, None)))
def test_every_result_names_the_litellm_commit_the_runner_baked_into_the_suite(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, revision_file: str | None, recorded: str | None
) -> None:
    results: Final = _suite(pytester, monkeypatch)
    if revision_file is not None:
        _ = (pytester.path / REVISION_FILE).write_text(revision_file)

    _ = pytester.runpytest_inprocess(*INNER_PLUGINS_OFF)

    assert frozenset(result.litellm_revision for result in read_results(results)) == {recorded}


def test_a_failed_cell_gives_why_codex_stopped_or_the_failed_check_instead_of_the_whole_run(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    results: Final = pytester.path / "results" / "codex.jsonl"
    monkeypatch.setenv(RESULTS_PATH_ENV, str(results))
    _ = pytester.makeconftest(CONFTEST)
    _ = (pytester.path / "codex_runs.py").write_text(CODEX_RUNS)
    _ = (pytester.path / "test_failures_e2e.py").write_text(FAILURES_ROW)
    _ = (pytester.path / "test_later_step_e2e.py").write_text(LATER_STEP_ROW)

    pytester.runpytest_inprocess(*INNER_PLUGINS_OFF).assert_outcomes(failed=13)

    outcomes: Final = {(result.row_name, result.setup): result.outcome for result in read_results(results)}
    long_stderr: Final = outcomes[("Failures", "bedrock_mantle")]
    assert isinstance(long_stderr, Failed)
    assert long_stderr.error.startswith("Codex exited with code 101: ")
    assert long_stderr.error.endswith("retrying the request thread 'main' panicked at src/main.rs:9:5: boom")
    assert "Reading prompt from stdin" not in long_stderr.error
    assert {key: outcome for key, outcome in outcomes.items() if key != ("Failures", "bedrock_mantle")} == {
        ("Failures", "openai"): Failed(
            error="Codex stopped with the error: exceeded retry limit, last status: 429 Too Many Requests"
        ),
        ("Failures", "vertex_ai"): Failed(error='This check failed: assert run.answer == "the marker", run'),
        ("Failures", "azure_openai"): Failed(error='This check failed: assert run.answer == "the marker", run'),
        ("Failures", "bedrock_runtime"): Failed(
            error="Codex exited with code 101: Reading prompt from stdin... thread 'main' panicked at "
            + "src/main.rs:9:5: boom"
        ),
        ("Other checks", "openai"): Failed(error="This check failed: assert not subagents, ( subagents, run, )"),
        ("Other checks", "vertex_ai"): Failed(error="AssertionError: ('high', 'medium', None)"),
        ("Other checks", "azure_openai"): Failed(
            error="Codex stopped with the error: exceeded retry limit, last status: 429 Too Many Requests"
        ),
        ("Missing feature", "openai"): Failed(
            error='This check failed: require_feature(run.answer == "the marker", run)'
        ),
        ("Later step", "openai"): Failed(
            error="subprocess.TimeoutExpired: Command 'codex exec resume' timed out after 600 seconds"
        ),
        ("Later step", "vertex_ai"): Failed(error="KeyError: 'thread_id'"),
        ("Later step", "azure_openai"): Failed(error="AssertionError: the answer lacked the marker"),
        ("Later step", "bedrock_runtime"): Failed(error="AssertionError: assert 0 > 0"),
    }


@pytest.mark.parametrize(
    ("class_name", "expected"),
    (
        ("TestCodexWebSearch", "Web search"),
        ("TestCodexMCPTool", "MCP tool"),
        ("TestCodexUnderTheRealModelName", "Under the real model name"),
        ("TestCodexHeartbeatWithNoCallID", "Heartbeat with no call ID"),
    ),
)
def test_a_row_name_is_its_class_name_in_words_with_acronyms_kept(class_name: str, expected: str) -> None:
    assert row_name(class_name) == expected
