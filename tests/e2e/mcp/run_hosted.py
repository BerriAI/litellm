from __future__ import annotations

import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

ProviderId = Literal["linear", "github", "notion", "atlassian", "slack"]
Stage = Literal["setup", "discovery", "invocation", "response", "assertion", "cleanup"]
Phase = Literal["setup", "call", "teardown"]
PhaseOutcome = Literal["passed", "failed", "skipped"]
NativeReadStatus = Literal["pass", "fail", "missing", "skipped", "invalid"]
CleanupStatus = Literal["passed", "failed", "unknown"]
AggregateStatus = Literal["pass", "fail", "partial", "invalid"]
DirectComparisonStatus = Literal["pass", "fail"]
Attribution = Literal["gateway_investigation", "unknown"]
JUnitOutcome = Literal["passed", "failed", "error", "skipped"]

SCHEMA_VERSION: Final = "1"
RESULTS_PATH_ENV: Final = "E2E_MCP_HOSTED_RESULTS_PATH"
RUN_ID_ENV: Final = "E2E_MCP_HOSTED_RUN_ID"
REVISION_ENV: Final = "E2E_MCP_HOSTED_REVISION"
RUN_ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
REVISION_PATTERN: Final = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

PROVIDERS: Final[tuple[ProviderId, ...]] = ("linear", "github", "notion", "atlassian", "slack")
EXPECTED_NODES: Final[Mapping[ProviderId, str]] = MappingProxyType(
    {
        "linear": "mcp/test_linear_native_e2e.py::test_linear_native_read",
        "github": "mcp/test_github_native_e2e.py::test_github_native_read",
        "notion": "mcp/test_notion_native_e2e.py::test_notion_native_read",
        "atlassian": "mcp/test_atlassian_native_e2e.py::test_atlassian_native_read",
        "slack": "mcp/test_slack_native_e2e.py::test_slack_native_read",
    }
)
NODE_TO_PROVIDER: Final[Mapping[str, ProviderId]] = MappingProxyType(
    {node: provider for provider, node in EXPECTED_NODES.items()}
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True, slots=True)
class HostedOutcomeFacts:
    setup_verified: bool = False
    invocation_count: int = 0
    decoded: bool = False
    cleanup_ok: bool | None = None
    stage: Stage | None = None


_CURRENT_FACTS: Final[ContextVar[HostedOutcomeFacts]] = ContextVar(
    "e2e_mcp_hosted_outcome_facts", default=HostedOutcomeFacts()
)


def reset_outcome_facts() -> None:
    _ = _CURRENT_FACTS.set(HostedOutcomeFacts())


def current_outcome_facts() -> HostedOutcomeFacts:
    return _CURRENT_FACTS.get()


def record_setup_verified() -> None:
    current: Final = _CURRENT_FACTS.get()
    _ = _CURRENT_FACTS.set(
        HostedOutcomeFacts(
            setup_verified=True,
            invocation_count=current.invocation_count,
            decoded=current.decoded,
            cleanup_ok=current.cleanup_ok,
            stage=current.stage,
        )
    )


def record_read_outcome(
    *,
    stage: Stage | None,
    invocation_count: int,
    decoded: bool,
    cleanup_ok: bool,
) -> None:
    current: Final = _CURRENT_FACTS.get()
    _ = _CURRENT_FACTS.set(
        HostedOutcomeFacts(
            setup_verified=current.setup_verified,
            invocation_count=invocation_count,
            decoded=decoded,
            cleanup_ok=cleanup_ok,
            stage=stage,
        )
    )


class PhaseRecord(_Frozen):
    run_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    nodeid: str = Field(min_length=1)
    phase: Phase
    outcome: PhaseOutcome
    was_xfail: bool = False
    duration_seconds: float = Field(ge=0.0)
    recorded_at_utc: str = Field(min_length=1)
    setup_verified: bool = False
    invocation_count: int = Field(default=0, ge=0)
    decoded: bool = False
    cleanup_ok: bool | None = None
    stage: Stage | None = None


class JUnitCase(_Frozen):
    nodeid: str = Field(min_length=1)
    outcome: JUnitOutcome
    duration_seconds: float = Field(ge=0.0)
    package: str | None = None
    covers: tuple[str, ...] = ()


class HistoryRecord(_Frozen):
    recorded_at_utc: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    evidence_url: str | None = None


class DirectComparison(_Frozen):
    status: DirectComparisonStatus
    attribution: Attribution
    recorded_at_utc: str = Field(min_length=1)
    evidence_url: str | None = None


class ProviderReport(_Frozen):
    revision: str
    run_id: str
    provider: ProviderId
    native_read: NativeReadStatus
    stage: Stage | None
    elapsed_seconds: float | None
    first_attempt_count: int = Field(ge=0)
    invocation_count: int = Field(ge=0)
    cleanup: CleanupStatus
    last_successful_read: HistoryRecord | None = None
    last_fresh_consent: HistoryRecord | None = None
    reason: str | None = None
    transient_pass: bool = False
    direct_comparison: DirectComparison | None = None


class HostedRunSummary(_Frozen):
    schema_version: Literal["1"] = SCHEMA_VERSION
    generated_at_utc: str
    run_id: str
    revision: str
    aggregate_status: AggregateStatus
    passed_count: int = Field(ge=0, le=5)
    expected_count: Literal[5] = 5
    manifest_complete: bool
    pytest_exit_code: int | None
    unexpected_nodes: tuple[str, ...] = ()
    providers: tuple[ProviderReport, ...]


_PHASE_RECORD: Final = TypeAdapter(PhaseRecord)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_nodeid(nodeid: str) -> str:
    normalized: Final = nodeid.replace("\\", "/").lstrip("./")
    return normalized.removeprefix("tests/e2e/")


def append_phase_record(path: Path, record: PhaseRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        _ = handle.write(record.model_dump_json().encode("utf-8") + b"\n")
        handle.flush()


def read_phase_records(path: Path) -> tuple[PhaseRecord, ...]:
    if not path.exists():
        return ()
    return tuple(
        _PHASE_RECORD.validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    )


def _nodeid_from_junit(classname: str, name: str, source: str | None) -> str:
    if source:
        file_part: Final = normalize_nodeid(source.rsplit(":", 1)[0])
        module_dotted: Final = file_part.removesuffix(".py").replace("/", ".")
        clean_class: Final = classname.removeprefix("tests.e2e.")
        if clean_class.startswith(module_dotted + "."):
            class_part = clean_class[len(module_dotted) + 1 :].replace(".", "::")
            return f"{file_part}::{class_part}::{name}"
        return f"{file_part}::{name}"
    parts: Final = tuple(part for part in classname.removeprefix("tests.e2e.").split(".") if part)
    if not parts:
        return normalize_nodeid(name)
    test_idx: Final = next((idx for idx, part in enumerate(parts) if part.startswith("test_")), len(parts) - 1)
    file_path: Final = "/".join(parts[: test_idx + 1]) + ".py"
    classes: Final = parts[test_idx + 1 :]
    if classes:
        return f"{file_path}::{'::'.join(classes)}::{name}"
    return f"{file_path}::{name}"


def read_junit_cases(path: Path) -> tuple[JUnitCase, ...]:
    if not path.exists():
        return ()
    tree: Final = ET.parse(path)
    root: Final = tree.getroot()
    cases: Final[list[JUnitCase]] = []
    for testcase in root.iter("testcase"):
        classname = testcase.attrib.get("classname", "")
        name = testcase.attrib.get("name", "")
        raw_time = testcase.attrib.get("time", "0")
        try:
            duration = max(0.0, float(raw_time))
        except ValueError:
            duration = 0.0
        package: str | None = None
        source: str | None = None
        covers: tuple[str, ...] = ()
        props = testcase.find("properties")
        if props is not None:
            for prop in props.findall("property"):
                prop_name = prop.attrib.get("name")
                prop_value = prop.attrib.get("value", "")
                if prop_name == "package":
                    package = prop_value
                elif prop_name == "source":
                    source = prop_value
                elif prop_name == "covers":
                    covers = tuple(cell for cell in prop_value.split(",") if cell)
        if testcase.find("failure") is not None:
            outcome: JUnitOutcome = "failed"
        elif testcase.find("error") is not None:
            outcome = "error"
        elif testcase.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        cases.append(
            JUnitCase(
                nodeid=_nodeid_from_junit(classname, name, source),
                outcome=outcome,
                duration_seconds=duration,
                package=package,
                covers=covers,
            )
        )
    return tuple(cases)


@dataclass(frozen=True, slots=True)
class _Attempt:
    records: tuple[PhaseRecord, ...]
    setup: PhaseRecord | None
    call: PhaseRecord | None
    teardown: PhaseRecord | None

    @property
    def revisions(self) -> frozenset[str]:
        return frozenset(record.revision for record in self.records)

    @property
    def run_ids(self) -> frozenset[str]:
        return frozenset(record.run_id for record in self.records)

    @property
    def terminal(self) -> bool:
        return self.teardown is not None

    @property
    def elapsed_seconds(self) -> float:
        return round(sum(record.duration_seconds for record in self.records), 6)

    @property
    def invocation_count(self) -> int:
        if self.call is not None:
            return self.call.invocation_count
        return max((record.invocation_count for record in self.records), default=0)

    @property
    def was_xfail(self) -> bool:
        return any(record.was_xfail for record in self.records)

    @property
    def skipped(self) -> bool:
        return not self.was_xfail and any(
            record.outcome == "skipped" for record in (self.setup, self.call) if record is not None
        )

    @property
    def cleanup(self) -> CleanupStatus:
        if self.teardown is not None and self.teardown.outcome == "failed":
            return "failed"
        if any(record.cleanup_ok is False for record in self.records):
            return "failed"
        if self.teardown is not None and self.teardown.outcome == "passed":
            return "passed"
        return "unknown"

    @property
    def failure_stage(self) -> Stage | None:
        if self.setup is not None and self.setup.outcome == "failed":
            return "setup"
        if self.call is not None and self.call.outcome == "failed":
            if self.call.stage is not None:
                return self.call.stage
            return "assertion" if self.call.decoded else "invocation"
        if self.teardown is not None and self.teardown.outcome == "failed":
            return "cleanup"
        return None

    @property
    def passed_cleanly(self) -> bool:
        return (
            self.setup is not None
            and self.setup.outcome == "passed"
            and self.call is not None
            and self.call.outcome == "passed"
            and self.teardown is not None
            and self.teardown.outcome == "passed"
            and not self.was_xfail
            and self.call.setup_verified
            and self.call.invocation_count == 1
            and self.call.decoded
            and self.call.cleanup_ok is True
            and self.cleanup == "passed"
        )

    @property
    def finished_at_utc(self) -> str:
        return self.records[-1].recorded_at_utc


def _group_attempts(records: Sequence[PhaseRecord]) -> tuple[_Attempt, ...]:
    grouped: Final[list[list[PhaseRecord]]] = []
    for record in records:
        if not grouped:
            grouped.append([record])
            continue
        current = grouped[-1]
        seen_phases = {entry.phase for entry in current}
        if record.phase == "setup" or "teardown" in seen_phases or record.phase in seen_phases:
            grouped.append([record])
        else:
            current.append(record)
    attempts: Final[list[_Attempt]] = []
    for bucket in grouped:
        by_phase = {entry.phase: entry for entry in bucket}
        attempts.append(
            _Attempt(
                records=tuple(bucket),
                setup=by_phase.get("setup"),
                call=by_phase.get("call"),
                teardown=by_phase.get("teardown"),
            )
        )
    return tuple(attempts)


def _prior_history(
    history: HostedRunSummary | None,
) -> Mapping[ProviderId, tuple[HistoryRecord | None, HistoryRecord | None]]:
    if history is None:
        return MappingProxyType({provider: (None, None) for provider in PROVIDERS})
    indexed: Final = MappingProxyType(
        {row.provider: (row.last_successful_read, row.last_fresh_consent) for row in history.providers}
    )
    return MappingProxyType({provider: indexed.get(provider, (None, None)) for provider in PROVIDERS})


def _junit_matches_clean_pass(cases: Sequence[JUnitCase]) -> bool:
    if len(cases) != 1:
        return False
    case: Final = cases[0]
    return case.outcome == "passed" and case.package == "mcp" and len(case.covers) > 0


def _reconcile_provider(
    provider: ProviderId,
    *,
    run_id: str,
    revision: str,
    attempts: tuple[_Attempt, ...],
    junit_cases: tuple[JUnitCase, ...],
    prior_read: HistoryRecord | None,
    prior_consent: HistoryRecord | None,
    evidence_url: str | None,
) -> ProviderReport:
    if not attempts:
        if not junit_cases:
            return ProviderReport(
                revision=revision,
                run_id=run_id,
                provider=provider,
                native_read="missing",
                stage=None,
                elapsed_seconds=None,
                first_attempt_count=0,
                invocation_count=0,
                cleanup="unknown",
                last_successful_read=prior_read,
                last_fresh_consent=prior_consent,
                reason="missing_node",
            )
        first_junit = junit_cases[0]
        if first_junit.outcome == "skipped":
            status: NativeReadStatus = "skipped"
            reason = "skipped"
        elif first_junit.outcome in ("failed", "error"):
            status = "fail"
            reason = "missing_phase_evidence"
        else:
            status = "invalid"
            reason = "missing_n1_n6_evidence"
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read=status,
            stage=None,
            elapsed_seconds=round(sum(case.duration_seconds for case in junit_cases), 6),
            first_attempt_count=len(junit_cases),
            invocation_count=0,
            cleanup="unknown",
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason=reason,
        )

    first: Final = attempts[0]
    all_revisions: Final[frozenset[str]] = frozenset(rev for attempt in attempts for rev in attempt.revisions)
    all_run_ids: Final[frozenset[str]] = frozenset(rid for attempt in attempts for rid in attempt.run_ids)
    total_elapsed: Final = round(sum(attempt.elapsed_seconds for attempt in attempts), 6)
    total_invocations: Final = sum(attempt.invocation_count for attempt in attempts)

    if all_revisions != frozenset((revision,)):
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="invalid",
            stage=first.failure_stage,
            elapsed_seconds=total_elapsed,
            first_attempt_count=len(attempts),
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="wrong_revision",
        )

    if all_run_ids != frozenset((run_id,)):
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="invalid",
            stage=first.failure_stage,
            elapsed_seconds=total_elapsed,
            first_attempt_count=len(attempts),
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="wrong_run_id",
        )

    if len(attempts) > 1:
        later_passed = any(attempt.passed_cleanly for attempt in attempts[1:])
        if not first.passed_cleanly:
            return ProviderReport(
                revision=revision,
                run_id=run_id,
                provider=provider,
                native_read="fail",
                stage=first.failure_stage,
                elapsed_seconds=total_elapsed,
                first_attempt_count=len(attempts),
                invocation_count=total_invocations,
                cleanup=first.cleanup,
                last_successful_read=prior_read,
                last_fresh_consent=prior_consent,
                reason="retried_after_failure",
                transient_pass=later_passed,
            )
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="invalid",
            stage=None,
            elapsed_seconds=total_elapsed,
            first_attempt_count=len(attempts),
            invocation_count=total_invocations,
            cleanup=attempts[-1].cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="duplicate_attempt",
        )

    if not first.terminal:
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="fail",
            stage=first.failure_stage or "cleanup",
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup="unknown",
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="canceled_or_incomplete",
        )

    if first.skipped:
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="skipped",
            stage=None,
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="skipped",
        )

    if first.was_xfail:
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="fail",
            stage=first.failure_stage,
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="xfailed",
        )

    if first.setup is None or first.setup.outcome != "passed":
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="fail",
            stage="setup",
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="setup_error",
        )

    if first.call is None or first.call.outcome != "passed":
        stage = first.failure_stage or "assertion"
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="fail",
            stage=stage,
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason=f"{stage}_failed",
        )

    if first.teardown is None or first.teardown.outcome != "passed" or first.cleanup != "passed":
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="fail",
            stage="cleanup",
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup="failed",
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="cleanup_error",
        )

    if not first.passed_cleanly or not _junit_matches_clean_pass(junit_cases):
        return ProviderReport(
            revision=revision,
            run_id=run_id,
            provider=provider,
            native_read="invalid",
            stage=None,
            elapsed_seconds=total_elapsed,
            first_attempt_count=1,
            invocation_count=total_invocations,
            cleanup=first.cleanup,
            last_successful_read=prior_read,
            last_fresh_consent=prior_consent,
            reason="missing_n1_n6_evidence",
        )

    return ProviderReport(
        revision=revision,
        run_id=run_id,
        provider=provider,
        native_read="pass",
        stage=None,
        elapsed_seconds=total_elapsed,
        first_attempt_count=1,
        invocation_count=1,
        cleanup="passed",
        last_successful_read=HistoryRecord(
            recorded_at_utc=first.finished_at_utc,
            revision=revision,
            run_id=run_id,
            evidence_url=evidence_url,
        ),
        last_fresh_consent=prior_consent,
        reason=None,
    )


def reconcile_run(
    *,
    run_id: str,
    revision: str,
    phase_records: Sequence[PhaseRecord],
    junit_cases: Sequence[JUnitCase],
    pytest_exit_code: int | None,
    generated_at_utc: str | None = None,
    history: HostedRunSummary | None = None,
    evidence_url: str | None = None,
    manifest_corrupted: bool = False,
) -> HostedRunSummary:
    records_by_provider: Final[dict[ProviderId, list[PhaseRecord]]] = {provider: [] for provider in PROVIDERS}
    junit_by_provider: Final[dict[ProviderId, list[JUnitCase]]] = {provider: [] for provider in PROVIDERS}
    unexpected: Final[list[str]] = []

    for record in phase_records:
        normalized = normalize_nodeid(record.nodeid)
        provider = NODE_TO_PROVIDER.get(normalized)
        if provider is None:
            unexpected.append(normalized)
        else:
            records_by_provider[provider].append(record)

    for case in junit_cases:
        normalized = normalize_nodeid(case.nodeid)
        provider = NODE_TO_PROVIDER.get(normalized)
        if provider is None:
            unexpected.append(normalized)
        else:
            junit_by_provider[provider].append(case)

    unique_unexpected: Final = tuple(dict.fromkeys(unexpected))
    prior: Final = _prior_history(history)

    rows: Final = tuple(
        _reconcile_provider(
            provider,
            run_id=run_id,
            revision=revision,
            attempts=_group_attempts(records_by_provider[provider]),
            junit_cases=tuple(junit_by_provider[provider]),
            prior_read=prior[provider][0],
            prior_consent=prior[provider][1],
            evidence_url=evidence_url,
        )
        for provider in PROVIDERS
    )

    passed_count: Final = sum(1 for row in rows if row.native_read == "pass")
    missing_count: Final = sum(1 for row in rows if row.native_read == "missing")
    invalid_count: Final = sum(1 for row in rows if row.native_read == "invalid")
    manifest_complete: Final = (
        not manifest_corrupted
        and len(unique_unexpected) == 0
        and missing_count == 0
        and invalid_count == 0
        and all(row.reason != "canceled_or_incomplete" for row in rows)
    )

    if manifest_corrupted or unique_unexpected or invalid_count > 0:
        aggregate_status: AggregateStatus = "invalid"
    elif missing_count > 0:
        aggregate_status = "partial"
    elif passed_count == len(PROVIDERS) and pytest_exit_code == 0:
        aggregate_status = "pass"
    else:
        aggregate_status = "fail"

    return HostedRunSummary(
        generated_at_utc=generated_at_utc or utc_now_iso(),
        run_id=run_id,
        revision=revision,
        aggregate_status=aggregate_status,
        passed_count=passed_count,
        manifest_complete=manifest_complete,
        pytest_exit_code=pytest_exit_code,
        unexpected_nodes=unique_unexpected,
        providers=rows,
    )


def record_direct_comparison(
    row: ProviderReport,
    *,
    direct_passed: bool,
    recorded_at_utc: str,
    evidence_url: str | None = None,
) -> ProviderReport:
    if row.native_read != "fail":
        raise ValueError("direct comparison applies only after a failed native read")
    comparison: Final = DirectComparison(
        status="pass" if direct_passed else "fail",
        attribution="gateway_investigation" if direct_passed else "unknown",
        recorded_at_utc=recorded_at_utc,
        evidence_url=evidence_url,
    )
    return row.model_copy(update={"direct_comparison": comparison})


def format_console_table(summary: HostedRunSummary) -> str:
    header: Final = (
        f"Hosted MCP Report | run={summary.run_id} | rev={summary.revision} | "
        f"status={summary.aggregate_status} | passed={summary.passed_count}/{summary.expected_count} | "
        f"utc={summary.generated_at_utc}"
    )
    columns: Final = (
        f"{'provider':<10} {'native_read':<12} {'stage':<11} {'attempts':<8} "
        f"{'elapsed_s':<10} {'cleanup':<8} {'last_ok_utc':<20} {'last_consent_utc':<20}"
    )
    lines: Final[list[str]] = [header, columns]
    for row in summary.providers:
        elapsed = "-" if row.elapsed_seconds is None else f"{row.elapsed_seconds:.2f}"
        last_ok = row.last_successful_read.recorded_at_utc if row.last_successful_read else "unknown"
        last_consent = row.last_fresh_consent.recorded_at_utc if row.last_fresh_consent else "unknown"
        stage = row.stage or "-"
        lines.append(
            f"{row.provider:<10} {row.native_read:<12} {stage:<11} {row.first_attempt_count:<8} "
            f"{elapsed:<10} {row.cleanup:<8} {last_ok:<20} {last_consent:<20}"
        )
    if summary.unexpected_nodes:
        lines.append(f"unexpected_nodes={len(summary.unexpected_nodes)}")
    return "\n".join(lines)


def build_pytest_command(junit_path: Path, *, python_executable: str = sys.executable) -> tuple[str, ...]:
    return (
        python_executable,
        "-m",
        "pytest",
        "tests/e2e/mcp",
        "-m",
        "mcp_hosted",
        "--reruns",
        "0",
        f"--junitxml={junit_path}",
    )


def _run_pytest_subprocess(command: tuple[str, ...], env: Mapping[str, str]) -> int:
    completed: Final = subprocess.run(command, env=dict(env), check=False)
    return completed.returncode


def _validate_identifier(value: str, pattern: re.Pattern[str], label: str) -> str:
    if not pattern.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def run_hosted_suite(
    *,
    run_id: str,
    revision: str,
    output_dir: Path,
    env: Mapping[str, str] | None = None,
    history_path: Path | None = None,
    evidence_url: str | None = None,
    runner: Callable[[tuple[str, ...], Mapping[str, str]], int] = _run_pytest_subprocess,
    python_executable: str = sys.executable,
) -> tuple[HostedRunSummary, int]:
    validated_run_id: Final = _validate_identifier(run_id, RUN_ID_PATTERN, "run_id")
    validated_revision: Final = _validate_identifier(revision, REVISION_PATTERN, "revision")
    source_env: Final = os.environ if env is None else env
    if source_env.get("E2E_MCP_HOSTED") != "1":
        raise ValueError("E2E_MCP_HOSTED must be 1")
    if source_env.get("E2E_FIXTURE_MODE") != "live":
        raise ValueError("E2E_FIXTURE_MODE must be live")

    prior_history: Final = (
        HostedRunSummary.model_validate_json(history_path.read_text(encoding="utf-8"))
        if history_path is not None
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=False)
    junit_path: Final = output_dir / "hosted.xml"
    phases_path: Final = output_dir / "phases.jsonl"
    summary_path: Final = output_dir / "summary.json"

    child_env: Final = dict(source_env)
    child_env[RESULTS_PATH_ENV] = str(phases_path)
    child_env[RUN_ID_ENV] = validated_run_id
    child_env[REVISION_ENV] = validated_revision

    command: Final = build_pytest_command(junit_path, python_executable=python_executable)
    pytest_exit_code: int | None = None
    manifest_corrupted = False
    try:
        pytest_exit_code = runner(command, child_env)
    finally:
        phase_records: tuple[PhaseRecord, ...] = ()
        junit_cases: tuple[JUnitCase, ...] = ()
        try:
            phase_records = read_phase_records(phases_path)
        except Exception:
            manifest_corrupted = True
        try:
            junit_cases = read_junit_cases(junit_path)
        except Exception:
            manifest_corrupted = True

        summary: Final = reconcile_run(
            run_id=validated_run_id,
            revision=validated_revision,
            phase_records=phase_records,
            junit_cases=junit_cases,
            pytest_exit_code=pytest_exit_code,
            history=prior_history,
            evidence_url=evidence_url,
            manifest_corrupted=manifest_corrupted,
        )
        _ = summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")

    exit_code: Final = 0 if summary.aggregate_status == "pass" else 1
    return summary, exit_code


class _CliArgs(Namespace):
    run_id: str = ""
    revision: str = ""
    output_dir: Path | None = None
    history: Path | None = None
    evidence_url: str | None = None


def main(argv: Sequence[str] | None = None) -> int:
    parser: Final = ArgumentParser(description="Run and reconcile the five hosted MCP native read checks.")
    _ = parser.add_argument("--run-id", required=True, help="Unique identifier for this hosted run.")
    _ = parser.add_argument("--revision", required=True, help="Git revision being verified.")
    _ = parser.add_argument("--output-dir", type=Path, default=None, help="New directory for run outputs.")
    _ = parser.add_argument("--history", type=Path, default=None, help="Optional prior summary.json for history.")
    _ = parser.add_argument("--evidence-url", default=None, help="Optional evidence link for this run.")
    parsed: Final = parser.parse_args(argv, namespace=_CliArgs())
    output_dir: Final = (
        parsed.output_dir if parsed.output_dir is not None else Path("hosted-mcp-results") / parsed.run_id
    )
    try:
        summary, exit_code = run_hosted_suite(
            run_id=parsed.run_id,
            revision=parsed.revision,
            output_dir=output_dir,
            history_path=parsed.history,
            evidence_url=parsed.evidence_url,
        )
    except (FileExistsError, ValueError) as exc:
        _ = sys.stderr.write(f"hosted MCP run rejected: {exc}\n")
        return 2
    _ = sys.stdout.write(f"{format_console_table(summary)}\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
