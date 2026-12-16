"""MCP suite's `client` fixture.

The shared lifecycle (resources/scoped_key), proxy liveness handling, and the
`e2e`/`covers` markers live in the parent tests/e2e/conftest.py. McpClient holds
the shared ProxyClient, so the `resources` fixture tears down whatever this suite
creates (keys via the ProxyClient, MCP servers via the deferred cleanups).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Final, Protocol, cast

import pytest
from datadog_mcp import DdLogsReader
from mcp_client import McpClient, build_client
from proxy_client import ProxyClient
from run_hosted import (
    RESULTS_PATH_ENV,
    REVISION_ENV,
    RUN_ID_ENV,
    Phase,
    PhaseOutcome,
    PhaseRecord,
    Stage,
    append_phase_record,
    current_outcome_facts,
    normalize_nodeid,
    reset_outcome_facts,
    utc_now_iso,
)


class _DdLogsReaderBuilder(Protocol):
    def __call__(self) -> DdLogsReader: ...


def _build_dd_logs_reader() -> DdLogsReader:
    # Load logging/datadog_reader.py by path so basedpyright does not require a
    # package layout. Register the module in sys.modules before exec so
    # dataclasses inside it can resolve cls.__module__ (otherwise Python 3.12
    # raises AttributeError: 'NoneType' object has no attribute '__dict__').
    path = Path(__file__).resolve().parent.parent / "logging" / "datadog_reader.py"
    name = "e2e_logging_datadog_reader"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    builder = cast(_DdLogsReaderBuilder, getattr(module, "build_dd_logs_reader"))
    return builder()


@pytest.fixture(scope="session")
def client(proxy: ProxyClient) -> McpClient:
    return build_client(proxy)


@pytest.fixture(scope="session")
def dd_logs() -> DdLogsReader:
    return _build_dd_logs_reader()


def _phase_literal(when: str) -> Phase | None:
    if when == "setup":
        return "setup"
    if when == "call":
        return "call"
    if when == "teardown":
        return "teardown"
    return None


def _outcome_literal(outcome: str) -> PhaseOutcome | None:
    if outcome == "passed":
        return "passed"
    if outcome == "failed":
        return "failed"
    if outcome == "skipped":
        return "skipped"
    return None


def _record_phase_report(path: Path, report: pytest.TestReport) -> None:
    phase: Final = _phase_literal(report.when)
    outcome: Final = _outcome_literal(report.outcome)
    if phase is None or outcome is None:
        return
    facts: Final = current_outcome_facts()
    stage: Stage | None = facts.stage
    if phase == "setup" and outcome == "failed":
        stage = "setup"
    elif phase == "call" and outcome == "failed" and stage is None:
        stage = "assertion" if facts.decoded else "invocation"
    elif phase == "teardown" and outcome == "failed":
        stage = "cleanup"
    cleanup_ok: Final = False if (phase == "teardown" and outcome == "failed") else facts.cleanup_ok
    record: Final = PhaseRecord(
        run_id=os.environ.get(RUN_ID_ENV) or "unknown",
        revision=os.environ.get(REVISION_ENV) or "unknown",
        nodeid=normalize_nodeid(report.nodeid),
        phase=phase,
        outcome=outcome,
        was_xfail=isinstance(vars(report).get("wasxfail"), str),
        duration_seconds=max(0.0, float(report.duration)),
        recorded_at_utc=utc_now_iso(),
        setup_verified=facts.setup_verified,
        invocation_count=facts.invocation_count,
        decoded=facts.decoded,
        cleanup_ok=cleanup_ok,
        stage=stage,
    )
    append_phase_record(path, record)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    reset_outcome_facts()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[None]
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    report: Final = yield
    destination: Final = os.environ.get(RESULTS_PATH_ENV)
    if destination:
        _record_phase_report(Path(destination), report)
    if report.when == "teardown":
        reset_outcome_facts()
    return report
