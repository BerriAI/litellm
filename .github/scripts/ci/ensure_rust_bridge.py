from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, cast

REPOSITORY: Final = "BerriAI/litellm"
BRIDGE: Final = "litellm/rust_bridge/_rust.abi3.so"
BUILD_INPUTS: Final = (
    "litellm/rust",
    "litellm/packaging/litellm-proxy",
    "litellm/rust_bridge",
    "litellm/proxy/auth/public_key.pem",
    "model_prices_and_context_window.json",
    "pyproject.toml",
    ".github/packaging/build_backend.py",
    ".github/packaging/cli_package.py",
    ".github/actions/build-rust-bridge/action.yml",
    ".github/actions/cache-cargo-build/action.yml",
    ".github/actions/restore-rust-bridge/action.yml",
)


def _run(command: Sequence[str], repository: Path, env: Mapping[str, str] | None = None) -> None:
    subprocess.run(command, cwd=repository, env=env, check=True, capture_output=True, text=True)


def _trusted_run(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, dict):
        return None
    run = cast(Mapping[str, object], value)
    head_repository = run.get("head_repository")
    if (
        run.get("head_branch") == "main"
        and run.get("event") in ("push", "schedule", "workflow_dispatch")
        and isinstance(head_repository, dict)
        and cast(Mapping[str, object], head_repository).get("full_name") == REPOSITORY
        and run.get("conclusion") == "success"
        and isinstance(run.get("id"), int)
        and isinstance(run.get("run_attempt"), int)
        and isinstance(run.get("head_sha"), str)
    ):
        return run
    return None


def _same_build_inputs(repository: Path, commit: str) -> bool:
    try:
        if subprocess.run(
            ("git", "diff", "--quiet", commit, "--", *BUILD_INPUTS),
            cwd=repository,
            capture_output=True,
            check=False,
        ).returncode:
            return False
        untracked = subprocess.run(
            ("git", "ls-files", "--others", "--exclude-standard", "--", *BUILD_INPUTS),
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return not untracked.stdout.strip()


def _restore_main_artifact(repository: Path, destination: Path) -> Path | None:
    try:
        response = subprocess.run(
            (
                "gh",
                "api",
                f"repos/{REPOSITORY}/actions/workflows/test-unit.yml/runs?branch=main&status=completed&per_page=20",
            ),
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = cast(dict[str, object], json.loads(response.stdout))
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return None
    runs = payload.get("workflow_runs")
    if not isinstance(runs, list):
        return None
    for value in cast(list[object], runs):
        run = _trusted_run(value)
        if run is None or not _same_build_inputs(repository, cast(str, run["head_sha"])):
            continue
        run_id, attempt = cast(int, run["id"]), cast(int, run["run_attempt"])
        artifact = destination / f"{run_id}-{attempt}"
        try:
            _run(
                (
                    "gh",
                    "run",
                    "download",
                    str(run_id),
                    "--repo",
                    REPOSITORY,
                    "--name",
                    f"rust-bridge-{run_id}-{attempt}",
                    "--dir",
                    str(artifact),
                ),
                repository,
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        if (
            tuple(artifact.glob("litellm-*.whl"))
            and tuple(artifact.glob("litellm_proxy-*.whl"))
            and (artifact / BRIDGE).is_file()
        ):
            return artifact
    return None


def _build_local(repository: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["SQLX_OFFLINE"] = "true"
    environment.pop("DATABASE_URL", None)
    maturin = ("uv", "run", "--no-project", "--with", "maturin==1.15.0")
    _run((*maturin, "python", ".github/packaging/build_backend.py", str(destination)), repository, environment)
    native = repository / BRIDGE
    _run(("strip", "--strip-debug", str(native)), repository)
    copied = destination / BRIDGE
    copied.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(native, copied)
    _run(
        (*maturin, "maturin", "build", "--profile", "dev", "--strip", "--out", str(destination)),
        repository / "litellm/packaging/litellm-proxy",
        environment,
    )
    return destination


def _install(directory: Path, repository: Path) -> None:
    environment = Path(os.environ.get("UV_PROJECT_ENVIRONMENT") or str(repository / ".venv"))
    python = (environment if environment.is_absolute() else repository / environment) / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"The project environment is missing {python}")
    roots = tuple(directory.glob("litellm-*.whl"))
    if not roots or not tuple(directory.glob("litellm_proxy-*.whl")):
        raise FileNotFoundError("The bridge artifact is missing a LiteLLM or gateway wheel")
    _run(
        (
            sys.executable,
            str(repository / ".github/packaging/cli_package.py"),
            "--source",
            str(repository / "litellm/cli"),
            *(str(wheel) for wheel in roots),
        ),
        repository,
    )
    wheels = tuple(sorted(directory.glob("*.whl")))
    _run(("uv", "pip", "install", "--no-deps", "--python", str(python), *(str(wheel) for wheel in wheels)), repository)
    shutil.copy2(directory / BRIDGE, repository / BRIDGE)
    _run((str(python), "-c", "import litellm.rust_bridge._rust"), repository)


def ensure_rust_bridge(repository: Path) -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Rust bridge setup supports Linux x86_64 only")
    with tempfile.TemporaryDirectory(prefix="litellm-rust-bridge-") as temporary:
        directory = Path(temporary)
        artifact = _restore_main_artifact(repository, directory)
        if artifact is not None:
            try:
                _install(artifact, repository)
                logging.info("Rust bridge installed from a matching successful main run.")
                return
            except (OSError, subprocess.CalledProcessError):
                pass
        _install(_build_local(repository, directory / "local"), repository)
        logging.info("Rust bridge built and installed locally.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ensure_rust_bridge(Path(__file__).resolve().parents[3])
