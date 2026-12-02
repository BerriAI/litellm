from __future__ import annotations

import importlib.util
from pathlib import Path
from subprocess import CompletedProcess
from typing import Final

import pytest

_SCRIPT: Final = Path(__file__).resolve().parents[2] / ".github/scripts/ci/ensure_rust_bridge.py"
_SPEC: Final = importlib.util.spec_from_file_location("ensure_rust_bridge", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_HELPER: Final = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_HELPER)


@pytest.mark.parametrize("public_key_changed", (False, True))
def test_main_artifact_matches_or_rejects_dirty_public_key(
    monkeypatch: pytest.MonkeyPatch, public_key_changed: bool
) -> None:
    commands: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...], **kwargs: object) -> CompletedProcess[bytes]:
        commands.append(command)
        changed = public_key_changed and command[:3] == ("git", "diff", "--quiet")
        return CompletedProcess(command, 1 if changed else 0, b"", b"")

    monkeypatch.setattr(_HELPER.subprocess, "run", run)

    assert _HELPER._same_build_inputs(Path("/repo"), "main-commit") is not public_key_changed
    assert "litellm/proxy/auth/public_key.pem" in commands[0]


def test_successful_main_run_is_trusted_but_pull_request_run_is_not() -> None:
    main_run: Final = {
        "path": ".github/workflows/test-unit.yml",
        "head_branch": "main",
        "event": "push",
        "head_repository": {"full_name": "BerriAI/litellm"},
        "conclusion": "success",
        "id": 1,
        "run_attempt": 2,
        "head_sha": "main-commit",
    }

    assert _HELPER._trusted_run(main_run) is not None
    assert _HELPER._trusted_run({**main_run, "head_branch": "feature"}) is None
    assert _HELPER._trusted_run({**main_run, "event": "pull_request"}) is None


@pytest.mark.parametrize("use_project_override", (False, True))
def test_install_uses_uv_project_environment_and_ignores_virtual_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_project_override: bool
) -> None:
    repository = tmp_path / "repository"
    artifact = tmp_path / "artifact"
    project_environment = repository / ".venv"
    override_environment = tmp_path / "uv-project-environment"
    virtual_environment = tmp_path / "virtual-environment"
    python_paths = (
        project_environment / "bin/python",
        override_environment / "bin/python",
        virtual_environment / "bin/python",
    )
    for python in python_paths:
        python.parent.mkdir(parents=True)
        python.touch()
    (artifact / "litellm-1.whl").parent.mkdir(parents=True)
    (artifact / "litellm-1.whl").touch()
    (artifact / "litellm_proxy-1.whl").touch()
    native = artifact / _HELPER.BRIDGE
    native.parent.mkdir(parents=True)
    native.touch()
    (repository / "litellm/rust_bridge").mkdir(parents=True)
    commands: list[tuple[str, ...]] = []

    def run(command: tuple[str, ...], **_kwargs: object) -> CompletedProcess[str]:
        commands.append(command)
        return CompletedProcess(command, 0, "", "")

    if use_project_override:
        monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(override_environment))
    else:
        monkeypatch.delenv("UV_PROJECT_ENVIRONMENT", raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", str(virtual_environment))
    monkeypatch.setattr(_HELPER.subprocess, "run", run)

    _HELPER._install(artifact, repository)

    install = next(command for command in commands if command[:3] == ("uv", "pip", "install"))
    expected = override_environment if use_project_override else project_environment
    assert str(expected / "bin/python") in install
