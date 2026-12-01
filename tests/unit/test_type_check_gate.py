import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Final

import pytest

import type_check_gate as gate

ROOT = gate.REPO_ROOT


def _bpr(file, severity, rule):
    diag = {"file": str(file), "severity": severity, "message": "msg"}
    if rule is not None:
        diag["rule"] = rule
    return diag


def test_basedpyright_counts_per_rule_from_json_not_warnings():
    # basedpyright wraps long messages across lines, so the (reportRule) lands on
    # a continuation line away from the `- error:` marker; --outputjson avoids it.
    payload = json.dumps(
        {
            "generalDiagnostics": [
                _bpr(f"{ROOT}/litellm/utils.py", "error", "reportUnknownVariableType"),
                _bpr(f"{ROOT}/litellm/utils.py", "error", "reportUnknownVariableType"),
                _bpr(f"{ROOT}/litellm/main.py", "error", "reportArgumentType"),
                _bpr(f"{ROOT}/litellm/main.py", "warning", "reportUnusedImport"),
            ]
        }
    )
    assert gate.count_basedpyright(payload) == {
        "reportUnknownVariableType": 2,
        "reportArgumentType": 1,
    }


def test_basedpyright_error_without_a_rule_is_bucketed():
    payload = json.dumps(
        {"generalDiagnostics": [_bpr(f"{ROOT}/litellm/x.py", "error", None)]}
    )
    assert gate.count_basedpyright(payload) == {gate.UNCODED: 1}


def test_paths_outside_repo_are_skipped():
    payload = json.dumps(
        {
            "generalDiagnostics": [
                _bpr("/tmp/elsewhere.py", "error", "reportArgumentType")
            ]
        }
    )
    assert gate.count_basedpyright(payload) == {}


def test_symlinked_root_keeps_diagnostics_in_tree(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    payload = json.dumps(
        {
            "generalDiagnostics": [
                _bpr(link / "litellm" / "x.py", "error", "reportArgumentType")
            ]
        }
    )
    assert gate.count_basedpyright(payload, root=link) == {"reportArgumentType": 1}


def test_node_options_with_heap_sets_the_flag_in_a_bare_env():
    assert gate.node_options_with_heap({}) == gate.NODE_HEAP_OPTION


def test_node_options_with_heap_appends_after_caller_flags_so_it_wins():
    # node resolves a repeated --max-old-space-size last-wins, so ours must come
    # after any caller-set value while keeping their other flags.
    merged = gate.node_options_with_heap(
        {"NODE_OPTIONS": "--max-old-space-size=4096 --no-warnings"}
    )
    assert merged == f"--max-old-space-size=4096 --no-warnings {gate.NODE_HEAP_OPTION}"


def _stub_env(tmp_path, script_body):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "basedpyright"
    stub.write_text(f"#!/bin/sh\n{script_body}\n")
    stub.chmod(0o755)
    return tmp_path


@pytest.mark.parametrize(
    ("cpus", "memory_gib", "expected"),
    [
        (4, 15.6, 2),  # GitHub ubuntu-latest: four workers exhaust RAM and swap
        (8, 31.0, 4),
        (4, 7.5, 1),
        (16, 2.0, 1),
        (2, 64.0, 2),
        (None, 64.0, 1),
    ],
)
def test_basedpyright_threads_fit_cpus_and_physical_memory(cpus: int | None, memory_gib: float, expected: int) -> None:
    assert gate.basedpyright_threads(cpus, int(memory_gib * 1024**3)) == expected


def test_basedpyright_threads_fall_back_to_cpus_when_memory_is_unknown() -> None:
    assert gate.basedpyright_threads(8, None) == 4


def test_physical_memory_is_page_count_times_page_size(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: Final = {"SC_PHYS_PAGES": 4_000_000, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(os, "sysconf", sizes.__getitem__)
    assert gate.physical_memory_bytes() == 4_000_000 * 4096


def test_physical_memory_is_unknown_when_the_platform_cannot_report_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def unsupported(name: str) -> int:
        raise ValueError(name)

    monkeypatch.setattr(os, "sysconf", unsupported)
    assert gate.physical_memory_bytes() is None


def test_worker_count_is_sized_from_this_machines_cpus_and_memory() -> None:
    assert gate.BASEDPYRIGHT_THREADS == gate.basedpyright_threads(os.cpu_count(), gate.physical_memory_bytes())


def test_run_basedpyright_passes_the_sized_worker_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    commands: Final[list[list[str]]] = []

    def record(cmd: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    monkeypatch.setattr(subprocess, "run", record)
    monkeypatch.setattr(gate, "BASEDPYRIGHT_THREADS", 3)
    gate.run_basedpyright(cwd=tmp_path, env_dir=tmp_path)
    [argv] = commands
    assert argv[argv.index("--threads") + 1] == "3"


def test_run_basedpyright_exports_the_raised_heap_to_the_child(tmp_path, monkeypatch):
    captured = tmp_path / "node_options.txt"
    env_dir = _stub_env(
        tmp_path,
        f'echo "$NODE_OPTIONS" > "{captured}"\necho \'{{"generalDiagnostics": []}}\'',
    )
    monkeypatch.delenv("NODE_OPTIONS", raising=False)
    assert json.loads(gate.run_basedpyright(cwd=tmp_path, env_dir=env_dir)) == {
        "generalDiagnostics": []
    }
    assert captured.read_text().strip() == gate.NODE_HEAP_OPTION


def test_run_basedpyright_pins_import_resolution_to_the_owned_env(tmp_path):
    # basedpyright auto-detects a `.venv` in the project root, and that beats
    # PATH order and VIRTUAL_ENV; only an explicit --pythonpath keeps the
    # caller's fatter venv (whose extra typed packages flip diagnostics vs CI)
    # out of the measurement.
    captured = tmp_path / "argv.txt"
    env_dir = _stub_env(
        tmp_path,
        f'echo "$@" > "{captured}"\necho \'{{"generalDiagnostics": []}}\'',
    )
    gate.run_basedpyright(cwd=tmp_path, env_dir=env_dir)
    argv = captured.read_text().split()
    assert argv[argv.index("--pythonpath") + 1] == str(env_dir / "bin" / "python")
    assert argv[argv.index("--project") + 1] == str(tmp_path / "pyproject.toml")


def test_run_basedpyright_fails_loudly_on_a_crash_exit_code(tmp_path):
    import pytest

    # 134 is SIGABRT, what node dies with on a heap OOM; it must never read as a
    # clean zero-error run.
    env_dir = _stub_env(tmp_path, "exit 134")
    with pytest.raises(SystemExit):
        gate.run_basedpyright(cwd=tmp_path, env_dir=env_dir)


def test_malformed_basedpyright_json_exits_loudly_not_as_zero_errors():
    import pytest

    with pytest.raises(SystemExit):
        gate.count_basedpyright("startup warning\n{not json")


def test_empty_basedpyright_payload_counts_zero():
    # Empty (not malformed) output parses to zero; the vacuous-run guard, not the
    # parser, is what rejects an empty run.
    assert gate.count_basedpyright("") == {}


def test_fingerprints_carry_the_dependency_group_set():
    # Counts measured under one group set must never be compared against
    # another's: the fingerprint difference re-keys every cache entry and
    # artifact name, so a changed canonical set falls back to recompute.
    assert gate.environment_fingerprints() == gate.environment_fingerprints()
    assert gate.environment_fingerprints(
        dep_groups=("proxy-dev",)
    ) != gate.environment_fingerprints(dep_groups=("proxy-dev", "e2e-dev"))
    assert gate.environment_fingerprints()[-1] == "groups:" + ",".join(
        gate.TYPECHECK_DEP_GROUPS
    )


def test_fingerprints_cover_the_prisma_schema():
    schema_hash = hashlib.sha256(gate.PRISMA_SCHEMA.read_bytes()).hexdigest()
    assert schema_hash in gate.environment_fingerprints()


def test_env_commands_sync_the_canonical_groups_then_generate_prisma():
    sync, generate = gate.typecheck_env_commands(Path("/envdir"))
    assert sync[:3] == ("uv", "sync", "--frozen")
    adjacent = list(zip(sync, sync[1:]))
    for group in gate.TYPECHECK_DEP_GROUPS:
        assert ("--group", group) in adjacent
    assert generate == (
        str(Path("/envdir") / "bin" / "python"),
        str(gate.PRISMA_GENERATE_SCRIPT),
    )


def test_env_interpreter_pin_tracks_pyrightconfigs_python_version():
    configured = gate.tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pyright"]["pythonVersion"]
    assert gate.typecheck_python_version() == configured
    sync = gate.typecheck_env_commands()[0]
    assert sync[sync.index("--python") + 1] == configured


def test_env_interpreter_pin_reads_project_toml(tmp_path):
    config: Final = tmp_path / "pyproject.toml"
    config.write_text('[tool.pyright]\npythonVersion = "3.12"\n')
    assert gate.typecheck_python_version(config) == "3.12"


def test_env_interpreter_pin_handles_missing_empty_or_invalid_config(tmp_path):
    config: Final = tmp_path / "pyproject.toml"
    assert gate.typecheck_python_version(config) is None
    for content in ("", "[tool.pyright", "[tool.pyright]\npythonVersion = 312\n"):
        config.write_text(content)
        assert gate.typecheck_python_version(config) is None


def test_ensure_env_targets_the_owned_dir_and_runs_sync_then_generate(tmp_path):
    calls = []

    def runner(cmd, env):
        calls.append((cmd[:2], env["UV_PROJECT_ENVIRONMENT"]))
        return 0

    assert gate.ensure_typecheck_env(env_dir=tmp_path, run=runner) == tmp_path
    assert calls == [
        (("uv", "sync"), str(tmp_path)),
        ((str(tmp_path / "bin" / "python"), str(gate.PRISMA_GENERATE_SCRIPT)), str(tmp_path)),
    ]


def test_ensure_env_fails_loudly_and_stops_at_the_first_failed_step(tmp_path):
    import pytest

    calls = []

    def failing(cmd, env):
        calls.append(cmd)
        return 2

    with pytest.raises(SystemExit):
        gate.ensure_typecheck_env(env_dir=tmp_path, run=failing)
    assert len(calls) == 1


def test_ensure_env_announces_a_cold_provision(tmp_path, capsys):
    def runner(cmd, env):
        return 0

    gate.ensure_typecheck_env(env_dir=tmp_path / "fresh", run=runner)
    assert "provisioning" in capsys.readouterr().err


def test_ensure_env_is_silent_when_the_env_already_exists(tmp_path, capsys):
    def runner(cmd, env):
        return 0

    gate.ensure_typecheck_env(env_dir=tmp_path, run=runner)
    assert capsys.readouterr().err == ""


def test_changing_the_dependency_groups_rekeys_the_base_counts() -> None:
    default: Final = gate.checker_identity().artifact_name("abc123")
    assert gate.checker_identity().artifact_name("abc123") == default
    assert gate.checker_identity(("proxy-dev",)).artifact_name("abc123") != default


@pytest.mark.parametrize("rule", ["reportAny", "reportExplicitAny"])
def test_any_rules_may_grow_past_their_base_up_to_the_cap_and_no_further(
    rule: str, capsys: pytest.CaptureFixture[str]
) -> None:
    cap: Final = gate.ANY_CAPS[rule]
    base: Final = {rule: cap - 5, "reportArgumentType": 3}
    gate.judge({rule: cap, "reportArgumentType": 3}, base, "a" * 40)
    assert "OK" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:
        gate.judge({rule: cap + 1, "reportArgumentType": 3}, base, "a" * 40)
    assert exit_info.value.code == 1
    assert f"BREACHED RULES: {rule} {cap + 1}/{cap} (+6)" in capsys.readouterr().out


def test_an_any_rule_already_over_its_cap_at_base_does_not_fail_a_bystander(
    capsys: pytest.CaptureFixture[str],
) -> None:
    over: Final = gate.ANY_CAPS["reportAny"] + 50
    gate.judge({"reportAny": over}, {"reportAny": over}, "a" * 40)
    assert "OK" in capsys.readouterr().out


def test_rules_without_a_cap_may_not_grow_past_their_base(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        gate.judge({"reportArgumentType": 4}, {"reportArgumentType": 3}, "a" * 40)
    assert "BREACHED RULES: reportArgumentType 4/3 (+1)" in capsys.readouterr().out


def test_no_head_output_is_refused_as_vacuous_before_any_base_lookup(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        gate.cmd_check({}, "irrelevant-base-ref")
    assert exit_info.value.code == 1
    assert "vacuous" in capsys.readouterr().out
