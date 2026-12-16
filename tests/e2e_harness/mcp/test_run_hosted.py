from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
from run_hosted import (
    EXPECTED_NODES,
    PROVIDERS,
    RESULTS_PATH_ENV,
    REVISION_ENV,
    RUN_ID_ENV,
    HistoryRecord,
    HostedRunSummary,
    JUnitCase,
    PhaseOutcome,
    PhaseRecord,
    ProviderId,
    ProviderReport,
    Stage,
    append_phase_record,
    format_console_table,
    main,
    read_junit_cases,
    reconcile_run,
    record_direct_comparison,
    run_hosted_suite,
)

RUN_ID: Final = "hosted-run-001"
REV: Final = "abc1234def5678"
OLD_REV: Final = "0000000oldrev"
UTC_TS: Final = "2026-12-16T05:00:00Z"
OLD_READ_TS: Final = "2026-12-15T01:00:00Z"
OLD_CONSENT_TS: Final = "2026-12-14T12:00:00Z"


def _pass_phases(
    provider: ProviderId,
    *,
    run_id: str = RUN_ID,
    revision: str = REV,
    duration: float = 0.2,
    recorded_at: str = UTC_TS,
    setup_verified: bool = True,
    invocation_count: int = 1,
    decoded: bool = True,
    cleanup_ok: bool | None = True,
) -> tuple[PhaseRecord, ...]:
    nodeid: Final = EXPECTED_NODES[provider]
    return (
        PhaseRecord(
            run_id=run_id,
            revision=revision,
            nodeid=nodeid,
            phase="setup",
            outcome="passed",
            duration_seconds=duration,
            recorded_at_utc=recorded_at,
            setup_verified=setup_verified,
        ),
        PhaseRecord(
            run_id=run_id,
            revision=revision,
            nodeid=nodeid,
            phase="call",
            outcome="passed",
            duration_seconds=duration,
            recorded_at_utc=recorded_at,
            setup_verified=setup_verified,
            invocation_count=invocation_count,
            decoded=decoded,
            cleanup_ok=cleanup_ok,
        ),
        PhaseRecord(
            run_id=run_id,
            revision=revision,
            nodeid=nodeid,
            phase="teardown",
            outcome="passed",
            duration_seconds=duration,
            recorded_at_utc=recorded_at,
            setup_verified=setup_verified,
            invocation_count=invocation_count,
            decoded=decoded,
            cleanup_ok=cleanup_ok,
        ),
    )


def _fail_phases(
    provider: ProviderId,
    *,
    stage: Stage,
    run_id: str = RUN_ID,
    revision: str = REV,
    recorded_at: str = UTC_TS,
) -> tuple[PhaseRecord, ...]:
    nodeid: Final = EXPECTED_NODES[provider]
    if stage == "setup":
        return (
            PhaseRecord(
                run_id=run_id,
                revision=revision,
                nodeid=nodeid,
                phase="setup",
                outcome="failed",
                duration_seconds=0.1,
                recorded_at_utc=recorded_at,
                stage="setup",
            ),
            PhaseRecord(
                run_id=run_id,
                revision=revision,
                nodeid=nodeid,
                phase="teardown",
                outcome="passed",
                duration_seconds=0.05,
                recorded_at_utc=recorded_at,
                stage="setup",
            ),
        )
    if stage == "cleanup":
        return (
            PhaseRecord(
                run_id=run_id,
                revision=revision,
                nodeid=nodeid,
                phase="setup",
                outcome="passed",
                duration_seconds=0.1,
                recorded_at_utc=recorded_at,
                setup_verified=True,
            ),
            PhaseRecord(
                run_id=run_id,
                revision=revision,
                nodeid=nodeid,
                phase="call",
                outcome="passed",
                duration_seconds=0.2,
                recorded_at_utc=recorded_at,
                setup_verified=True,
                invocation_count=1,
                decoded=True,
                cleanup_ok=True,
            ),
            PhaseRecord(
                run_id=run_id,
                revision=revision,
                nodeid=nodeid,
                phase="teardown",
                outcome="failed",
                duration_seconds=0.05,
                recorded_at_utc=recorded_at,
                setup_verified=True,
                invocation_count=1,
                decoded=True,
                cleanup_ok=False,
                stage="cleanup",
            ),
        )
    invocations: Final = 0 if stage == "discovery" else 1
    decoded: Final = stage == "assertion"
    return (
        PhaseRecord(
            run_id=run_id,
            revision=revision,
            nodeid=nodeid,
            phase="setup",
            outcome="passed",
            duration_seconds=0.1,
            recorded_at_utc=recorded_at,
            setup_verified=True,
        ),
        PhaseRecord(
            run_id=run_id,
            revision=revision,
            nodeid=nodeid,
            phase="call",
            outcome="failed",
            duration_seconds=0.2,
            recorded_at_utc=recorded_at,
            setup_verified=True,
            invocation_count=invocations,
            decoded=decoded,
            cleanup_ok=True,
            stage=stage,
        ),
        PhaseRecord(
            run_id=run_id,
            revision=revision,
            nodeid=nodeid,
            phase="teardown",
            outcome="passed",
            duration_seconds=0.05,
            recorded_at_utc=recorded_at,
            setup_verified=True,
            invocation_count=invocations,
            decoded=decoded,
            cleanup_ok=True,
            stage=stage,
        ),
    )


def _junit(
    provider: ProviderId,
    *,
    outcome: PhaseOutcome = "passed",
    package: str | None = "mcp",
    covers: tuple[str, ...] = ("mcp.list_tools.api_key.succeeds", "mcp.call_tool.api_key.succeeds"),
) -> JUnitCase:
    return JUnitCase(
        nodeid=EXPECTED_NODES[provider],
        outcome=outcome,
        duration_seconds=0.6,
        package=package,
        covers=covers,
    )


def _row(summary: HostedRunSummary, provider: ProviderId) -> ProviderReport:
    return next(item for item in summary.providers if item.provider == provider)


def test_five_of_five_clean_pass_updates_read_history_without_inferring_consent() -> None:
    phases: Final = tuple(record for provider in PROVIDERS for record in _pass_phases(provider))
    junit: Final = tuple(_junit(provider) for provider in PROVIDERS)
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
        evidence_url="https://ci.example/runs/1",
    )
    assert summary.aggregate_status == "pass"
    assert summary.passed_count == 5
    assert summary.expected_count == 5
    assert summary.manifest_complete is True
    assert tuple(row.provider for row in summary.providers) == PROVIDERS
    for row in summary.providers:
        assert row.native_read == "pass"
        assert row.stage is None
        assert row.first_attempt_count == 1
        assert row.invocation_count == 1
        assert row.cleanup == "passed"
        assert row.last_successful_read == HistoryRecord(
            recorded_at_utc=UTC_TS,
            revision=REV,
            run_id=RUN_ID,
            evidence_url="https://ci.example/runs/1",
        )
        assert row.last_fresh_consent is None


def test_four_of_five_with_missing_node_keeps_denominator_at_five() -> None:
    present: Final[tuple[ProviderId, ...]] = ("linear", "github", "notion", "atlassian")
    phases: Final = tuple(record for provider in present for record in _pass_phases(provider))
    junit: Final = tuple(_junit(provider) for provider in present)
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    assert summary.aggregate_status == "partial"
    assert summary.passed_count == 4
    assert summary.expected_count == 5
    assert summary.manifest_complete is False
    slack: Final = _row(summary, "slack")
    assert slack.native_read == "missing"
    assert slack.first_attempt_count == 0
    assert slack.cleanup == "unknown"
    assert slack.reason == "missing_node"


def test_single_node_invocation_is_partial_evidence_only() -> None:
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=_pass_phases("linear"),
        junit_cases=(_junit("linear"),),
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    assert summary.aggregate_status == "partial"
    assert summary.passed_count == 1
    assert summary.expected_count == 5
    assert _row(summary, "linear").native_read == "pass"
    for missing_provider in ("github", "notion", "atlassian", "slack"):
        assert _row(summary, missing_provider).native_read == "missing"


def test_failed_first_attempt_followed_by_success_stays_failed_and_visible() -> None:
    others: Final[tuple[ProviderId, ...]] = ("github", "notion", "atlassian", "slack")
    phases: Final = (
        *_fail_phases("linear", stage="invocation"),
        *_pass_phases("linear"),
        *(record for provider in others for record in _pass_phases(provider)),
    )
    junit: Final = (_junit("linear"), *(_junit(provider) for provider in others))
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    linear: Final = _row(summary, "linear")
    assert linear.native_read == "fail"
    assert linear.stage == "invocation"
    assert linear.first_attempt_count == 2
    assert linear.transient_pass is True
    assert linear.reason == "retried_after_failure"
    assert linear.last_successful_read is None
    assert summary.passed_count == 4
    assert summary.aggregate_status == "fail"


def test_skipped_provider_cannot_count_as_pass() -> None:
    others: Final[tuple[ProviderId, ...]] = ("linear", "github", "atlassian", "slack")
    skip_phases: Final = (
        PhaseRecord(
            run_id=RUN_ID,
            revision=REV,
            nodeid=EXPECTED_NODES["notion"],
            phase="setup",
            outcome="skipped",
            duration_seconds=0.01,
            recorded_at_utc=UTC_TS,
        ),
        PhaseRecord(
            run_id=RUN_ID,
            revision=REV,
            nodeid=EXPECTED_NODES["notion"],
            phase="teardown",
            outcome="passed",
            duration_seconds=0.01,
            recorded_at_utc=UTC_TS,
        ),
    )
    phases: Final = (*skip_phases, *(record for provider in others for record in _pass_phases(provider)))
    junit: Final = (_junit("notion", outcome="skipped"), *(_junit(provider) for provider in others))
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    notion: Final = _row(summary, "notion")
    assert notion.native_read == "skipped"
    assert notion.reason == "skipped"
    assert summary.passed_count == 4
    assert summary.aggregate_status == "fail"


def test_duplicate_passing_attempts_invalidate_provider() -> None:
    others: Final[tuple[ProviderId, ...]] = ("linear", "notion", "atlassian", "slack")
    phases: Final = (
        *_pass_phases("github"),
        *_pass_phases("github"),
        *(record for provider in others for record in _pass_phases(provider)),
    )
    junit: Final = (_junit("github"), _junit("github"), *(_junit(provider) for provider in others))
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    github: Final = _row(summary, "github")
    assert github.native_read == "invalid"
    assert github.first_attempt_count == 2
    assert github.reason == "duplicate_attempt"
    assert summary.passed_count == 4
    assert summary.aggregate_status == "invalid"


def test_stale_success_in_history_never_makes_current_failure_pass() -> None:
    prior_read: Final = HistoryRecord(
        recorded_at_utc=OLD_READ_TS,
        revision=OLD_REV,
        run_id="hosted-run-000",
        evidence_url="https://ci.example/runs/0",
    )
    prior_consent: Final = HistoryRecord(
        recorded_at_utc=OLD_CONSENT_TS,
        revision=OLD_REV,
        run_id="consent-run-000",
        evidence_url="https://ci.example/consent/0",
    )
    prior_summary: Final = HostedRunSummary(
        generated_at_utc=OLD_READ_TS,
        run_id="hosted-run-000",
        revision=OLD_REV,
        aggregate_status="pass",
        passed_count=5,
        manifest_complete=True,
        pytest_exit_code=0,
        providers=tuple(
            ProviderReport(
                revision=OLD_REV,
                run_id="hosted-run-000",
                provider=provider,
                native_read="pass",
                stage=None,
                elapsed_seconds=0.5,
                first_attempt_count=1,
                invocation_count=1,
                cleanup="passed",
                last_successful_read=prior_read,
                last_fresh_consent=prior_consent if provider == "slack" else None,
            )
            for provider in PROVIDERS
        ),
    )
    others: Final[tuple[ProviderId, ...]] = ("linear", "github", "notion", "atlassian")
    phases: Final = (
        *(record for provider in others for record in _pass_phases(provider)),
        *_fail_phases("slack", stage="discovery"),
    )
    junit: Final = (*(_junit(provider) for provider in others), _junit("slack", outcome="failed"))
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=1,
        generated_at_utc=UTC_TS,
        history=prior_summary,
    )
    slack: Final = _row(summary, "slack")
    assert slack.native_read == "fail"
    assert slack.stage == "discovery"
    assert slack.last_successful_read == prior_read
    assert slack.last_fresh_consent == prior_consent
    assert _row(summary, "linear").last_fresh_consent is None
    assert summary.passed_count == 4
    assert summary.aggregate_status == "fail"


def test_mixed_results_preserve_all_six_distinct_failure_stages() -> None:
    phases: Final = (
        *_fail_phases("linear", stage="setup"),
        *_fail_phases("github", stage="discovery"),
        *_fail_phases("notion", stage="invocation"),
        *_fail_phases("atlassian", stage="response"),
        *_fail_phases("slack", stage="assertion"),
    )
    junit: Final = tuple(_junit(provider, outcome="failed") for provider in PROVIDERS)
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=1,
        generated_at_utc=UTC_TS,
    )
    assert summary.passed_count == 0
    assert summary.aggregate_status == "fail"
    assert {row.provider: row.stage for row in summary.providers} == {
        "linear": "setup",
        "github": "discovery",
        "notion": "invocation",
        "atlassian": "response",
        "slack": "assertion",
    }


def test_wrong_revision_invalidates_provider_and_aggregate() -> None:
    others: Final[tuple[ProviderId, ...]] = ("github", "notion", "atlassian", "slack")
    phases: Final = (
        *_pass_phases("linear", revision=OLD_REV),
        *(record for provider in others for record in _pass_phases(provider)),
    )
    junit: Final = tuple(_junit(provider) for provider in PROVIDERS)
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    linear: Final = _row(summary, "linear")
    assert linear.native_read == "invalid"
    assert linear.reason == "wrong_revision"
    assert summary.passed_count == 4
    assert summary.aggregate_status == "invalid"
    assert summary.manifest_complete is False


def test_failed_teardown_records_cleanup_stage_and_fails() -> None:
    others: Final[tuple[ProviderId, ...]] = ("linear", "github", "notion", "slack")
    phases: Final = (
        *(record for provider in others for record in _pass_phases(provider)),
        *_fail_phases("atlassian", stage="cleanup"),
    )
    junit: Final = (*(_junit(provider) for provider in others), _junit("atlassian", outcome="failed"))
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=1,
        generated_at_utc=UTC_TS,
    )
    atlassian: Final = _row(summary, "atlassian")
    assert atlassian.native_read == "fail"
    assert atlassian.stage == "cleanup"
    assert atlassian.cleanup == "failed"
    assert atlassian.reason == "cleanup_error"
    assert summary.passed_count == 4
    assert summary.aggregate_status == "fail"


def test_canceled_attempt_without_teardown_fails_as_incomplete() -> None:
    incomplete: Final = _pass_phases("linear")[:2]
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=incomplete,
        junit_cases=(),
        pytest_exit_code=2,
        generated_at_utc=UTC_TS,
    )
    linear: Final = _row(summary, "linear")
    assert linear.native_read == "fail"
    assert linear.cleanup == "unknown"
    assert linear.reason == "canceled_or_incomplete"
    assert summary.manifest_complete is False


def test_unexpected_datadog_node_invalidates_aggregate() -> None:
    datadog_node: Final = (
        "mcp/test_mcp_datadog_e2e.py::TestDatadogMcpRoundTrip::test_search_logs_finds_seeded_completion"
    )
    phases: Final = (
        *(record for provider in PROVIDERS for record in _pass_phases(provider)),
        PhaseRecord(
            run_id=RUN_ID,
            revision=REV,
            nodeid=datadog_node,
            phase="call",
            outcome="passed",
            duration_seconds=1.0,
            recorded_at_utc=UTC_TS,
        ),
    )
    junit: Final = (
        *(_junit(provider) for provider in PROVIDERS),
        JUnitCase(nodeid=datadog_node, outcome="passed", duration_seconds=1.0, package="mcp", covers=("mcp.call",)),
    )
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    assert summary.aggregate_status == "invalid"
    assert summary.manifest_complete is False
    assert summary.unexpected_nodes == (datadog_node,)


def test_direct_comparison_records_attribution_without_changing_first_attempt() -> None:
    failed_summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=_fail_phases("linear", stage="invocation"),
        junit_cases=(_junit("linear", outcome="failed"),),
        pytest_exit_code=1,
        generated_at_utc=UTC_TS,
    )
    linear_fail: Final = _row(failed_summary, "linear")
    gateway_diag: Final = record_direct_comparison(
        linear_fail,
        direct_passed=True,
        recorded_at_utc=UTC_TS,
        evidence_url="https://ci.example/direct/1",
    )
    assert gateway_diag.native_read == "fail"
    assert gateway_diag.first_attempt_count == 1
    assert gateway_diag.direct_comparison is not None
    assert gateway_diag.direct_comparison.status == "pass"
    assert gateway_diag.direct_comparison.attribution == "gateway_investigation"

    unknown_diag: Final = record_direct_comparison(
        linear_fail,
        direct_passed=False,
        recorded_at_utc=UTC_TS,
    )
    assert unknown_diag.direct_comparison is not None
    assert unknown_diag.direct_comparison.status == "fail"
    assert unknown_diag.direct_comparison.attribution == "unknown"

    passing_summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=_pass_phases("linear"),
        junit_cases=(_junit("linear"),),
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    with pytest.raises(ValueError, match="failed native read"):
        _ = record_direct_comparison(_row(passing_summary, "linear"), direct_passed=True, recorded_at_utc=UTC_TS)


def test_missing_n1_n6_evidence_or_junit_metadata_cannot_pass() -> None:
    phases: Final = (
        *_pass_phases("linear", invocation_count=0),
        *_pass_phases("github", setup_verified=False),
        *_pass_phases("notion"),
        *_pass_phases("atlassian"),
        *_pass_phases("slack"),
    )
    junit: Final = (
        _junit("linear"),
        _junit("github"),
        _junit("notion", covers=()),
        _junit("atlassian", package="other"),
        _junit("slack"),
    )
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=0,
        generated_at_utc=UTC_TS,
    )
    for bad in ("linear", "github", "notion", "atlassian"):
        assert _row(summary, bad).native_read == "invalid"
        assert _row(summary, bad).reason == "missing_n1_n6_evidence"
    assert _row(summary, "slack").native_read == "pass"
    assert summary.passed_count == 1
    assert summary.aggregate_status == "invalid"


def _write_junit_xml(path: Path, cases: tuple[tuple[str, str, str, str], ...]) -> None:
    body_lines: Final[list[str]] = ['<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">']
    for classname, name, source, outcome in cases:
        body_lines.append(f'<testcase classname="{classname}" name="{name}" time="0.5">')
        body_lines.append(
            "<properties>"
            '<property name="package" value="mcp"/>'
            '<property name="covers" value="mcp.list_tools.api_key.succeeds,mcp.call_tool.api_key.succeeds"/>'
            f'<property name="source" value="{source}"/>'
            "</properties>"
        )
        if outcome == "failed":
            body_lines.append('<failure message="HOSTED-SENTINEL-SECRET-987654">failed</failure>')
        body_lines.append("</testcase>")
    body_lines.append("</testsuite></testsuites>")
    _ = path.write_text("\n".join(body_lines), encoding="utf-8")


def test_wrapper_invokes_exact_pytest_command_reconciles_nonzero_exit_and_never_overwrites(tmp_path: Path) -> None:
    out_dir: Final = tmp_path / "run-a"
    observed_commands: Final[list[tuple[str, ...]]] = []
    sentinel: Final = "HOSTED-SENTINEL-SECRET-987654"

    def fake_runner(command: tuple[str, ...], env: Mapping[str, str]) -> int:
        observed_commands.append(command)
        phases_file = Path(env[RESULTS_PATH_ENV])
        run_id = env[RUN_ID_ENV]
        revision = env[REVISION_ENV]
        for record in _pass_phases("linear", run_id=run_id, revision=revision):
            append_phase_record(phases_file, record)
        for record in _fail_phases("github", stage="response", run_id=run_id, revision=revision):
            append_phase_record(phases_file, record)
        junit_arg = next(arg for arg in command if arg.startswith("--junitxml="))
        _write_junit_xml(
            Path(junit_arg.removeprefix("--junitxml=")),
            (
                (
                    "mcp.test_linear_native_e2e",
                    "test_linear_native_read",
                    "tests/e2e/mcp/test_linear_native_e2e.py:23",
                    "passed",
                ),
                (
                    "mcp.test_github_native_e2e",
                    "test_github_native_read",
                    "tests/e2e/mcp/test_github_native_e2e.py:30",
                    "failed",
                ),
            ),
        )
        return 1

    env: Final = {
        "E2E_MCP_HOSTED": "1",
        "E2E_FIXTURE_MODE": "live",
        "E2E_MCP_LINEAR_KEY": sentinel,
        "E2E_MCP_LINEAR_DESCRIPTION_MARKER": sentinel,
    }
    summary, exit_code = run_hosted_suite(
        run_id=RUN_ID,
        revision=REV,
        output_dir=out_dir,
        env=env,
        runner=fake_runner,
    )
    assert exit_code == 1
    assert observed_commands == [
        (
            sys.executable,
            "-m",
            "pytest",
            "tests/e2e/mcp",
            "-m",
            "mcp_hosted",
            "--reruns",
            "0",
            f"--junitxml={out_dir / 'hosted.xml'}",
        )
    ]
    assert summary.aggregate_status == "partial"
    assert summary.passed_count == 1
    assert _row(summary, "linear").native_read == "pass"
    assert _row(summary, "github").native_read == "fail"
    assert _row(summary, "github").stage == "response"
    assert _row(summary, "notion").native_read == "missing"

    summary_text: Final = (out_dir / "summary.json").read_text(encoding="utf-8")
    phases_text: Final = (out_dir / "phases.jsonl").read_text(encoding="utf-8")
    table_text: Final = format_console_table(summary)
    assert sentinel not in summary_text
    assert sentinel not in phases_text
    assert sentinel not in table_text
    parsed_summary: Final = HostedRunSummary.model_validate(json.loads(summary_text))
    assert parsed_summary == summary

    with pytest.raises(FileExistsError):
        _ = run_hosted_suite(run_id=RUN_ID, revision=REV, output_dir=out_dir, env=env, runner=fake_runner)


def test_incomplete_history_defaults_missing_providers_to_unknown() -> None:
    prior_read: Final = HistoryRecord(
        recorded_at_utc=OLD_READ_TS,
        revision=OLD_REV,
        run_id="hosted-run-000",
    )
    prior_summary: Final = HostedRunSummary(
        generated_at_utc=OLD_READ_TS,
        run_id="hosted-run-000",
        revision=OLD_REV,
        aggregate_status="partial",
        passed_count=1,
        manifest_complete=False,
        pytest_exit_code=1,
        providers=(
            ProviderReport(
                revision=OLD_REV,
                run_id="hosted-run-000",
                provider="linear",
                native_read="pass",
                stage=None,
                elapsed_seconds=0.5,
                first_attempt_count=1,
                invocation_count=1,
                cleanup="passed",
                last_successful_read=prior_read,
            ),
        ),
    )
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=(),
        junit_cases=(),
        pytest_exit_code=1,
        generated_at_utc=UTC_TS,
        history=prior_summary,
    )
    assert _row(summary, "linear").last_successful_read == prior_read
    for provider in ("github", "notion", "atlassian", "slack"):
        assert _row(summary, provider).last_successful_read is None


def test_interrupted_run_never_reports_pass() -> None:
    phases: Final = tuple(record for provider in PROVIDERS for record in _pass_phases(provider))
    junit: Final = tuple(_junit(provider) for provider in PROVIDERS)
    summary: Final = reconcile_run(
        run_id=RUN_ID,
        revision=REV,
        phase_records=phases,
        junit_cases=junit,
        pytest_exit_code=None,
        generated_at_utc=UTC_TS,
    )
    assert summary.passed_count == len(PROVIDERS)
    assert summary.aggregate_status == "fail"


def test_invalid_history_does_not_reserve_output_directory(tmp_path: Path) -> None:
    history_path: Final = tmp_path / "invalid-history.json"
    output_dir: Final = tmp_path / "run"
    _ = history_path.write_text("{", encoding="utf-8")
    env: Final = {"E2E_MCP_HOSTED": "1", "E2E_FIXTURE_MODE": "live"}

    with pytest.raises(ValueError, match="Invalid JSON"):
        _ = run_hosted_suite(
            run_id=RUN_ID,
            revision=REV,
            output_dir=output_dir,
            env=env,
            history_path=history_path,
        )

    assert not output_dir.exists()


@pytest.mark.parametrize(
    "env,expected_error",
    [
        ({"E2E_MCP_HOSTED": "0", "E2E_FIXTURE_MODE": "live"}, "E2E_MCP_HOSTED must be 1"),
        ({"E2E_MCP_HOSTED": "1", "E2E_FIXTURE_MODE": "replay"}, "E2E_FIXTURE_MODE must be live"),
    ],
)
def test_wrapper_rejects_disabled_opt_in_or_non_live_mode(
    tmp_path: Path, env: dict[str, str], expected_error: str
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        _ = run_hosted_suite(run_id=RUN_ID, revision=REV, output_dir=tmp_path / "out", env=env)


def test_junit_reader_normalizes_hosted_and_datadog_nodes(tmp_path: Path) -> None:
    xml_path: Final = tmp_path / "hosted.xml"
    _write_junit_xml(
        xml_path,
        (
            (
                "mcp.test_slack_native_e2e",
                "test_slack_native_read",
                "tests/e2e/mcp/test_slack_native_e2e.py:29",
                "passed",
            ),
            (
                "mcp.test_mcp_datadog_e2e.TestDatadogMcpRoundTrip",
                "test_search_logs_finds_seeded_completion",
                "tests/e2e/mcp/test_mcp_datadog_e2e.py:52",
                "passed",
            ),
        ),
    )
    cases: Final = read_junit_cases(xml_path)
    assert [case.nodeid for case in cases] == [
        EXPECTED_NODES["slack"],
        "mcp/test_mcp_datadog_e2e.py::TestDatadogMcpRoundTrip::test_search_logs_finds_seeded_completion",
    ]


def test_cli_rejects_existing_output_dir_with_exit_code_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    existing: Final = tmp_path / "existing"
    existing.mkdir()
    monkeypatch.setenv("E2E_MCP_HOSTED", "1")
    monkeypatch.setenv("E2E_FIXTURE_MODE", "live")
    assert main(["--run-id", RUN_ID, "--revision", REV, "--output-dir", str(existing)]) == 2
