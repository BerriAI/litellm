"""Regression tests for change-based job gating.

`.github/scripts/ci/classify_changes.sh` is the pure decision function behind
`path_filter.sh`: given the list of files a PR changed (on stdin) and a job
category, it prints `run` or `skip`. The gating contract we lock in here:

  * docs-only changes (``*.md``, ``*.mdx``, ``docs/``) run nothing
  * client-only changes (``ui/``) run client jobs but skip backend jobs
  * any backend change runs both client and backend jobs
  * ``ui`` tracks ``ui/`` plus CI config, so a backend-only change skips it
    where ``client`` would still run, while a change to the workflows that
    define the dashboard jobs still exercises them

If this logic silently regresses, real test jobs get skipped, so these cases
are the guardrail against that.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "ci"
SCRIPT = SCRIPTS_DIR / "classify_changes.sh"
PATH_FILTER = SCRIPTS_DIR / "path_filter.sh"


def classify(category: str, changed: list[str]) -> str:
    result = subprocess.run(
        ["bash", str(SCRIPT), category],
        input="\n".join(changed),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


DOCS = ["README.md", "litellm/anywhere.md"]
CLIENT = ["litellm/ui/litellm-dashboard/src/App.tsx"]
BACKEND = ["litellm/main.py"]
CI = [".github/workflows/test-unit.yml"]


@pytest.mark.parametrize(
    "category,changed,expected",
    [
        ("windows-release", ["litellm/rust/crates/inference/src/lib.rs"], "run"),
        ("windows-release", ["litellm/rust_bridge/dispatch.py"], "run"),
        ("windows-release", ["litellm/rust/rust-toolchain.toml"], "run"),
        ("windows-release", ["pyproject.toml"], "run"),
        ("windows-release", ["uv.lock"], "run"),
        ("windows-release", ["tests/windows_tests/check_windows_wheel_install.py"], "run"),
        ("windows-release", [".github/scripts/ci/classify_changes.sh"], "run"),
        ("windows-release", ["litellm/main.py"], "skip"),
        ("windows-release", ["tests/unit/test_utils.py"], "skip"),
        ("windows-release", ["litellm/ui/litellm-dashboard/src/App.tsx"], "skip"),
        ("windows-release", ["docs/my-website/docs/index.md"], "skip"),
        # docs-only: skip everything
        ("backend", DOCS, "skip"),
        ("client", DOCS, "skip"),
        ("ui", DOCS, "skip"),
        ("backend", [], "skip"),
        ("client", [], "skip"),
        ("ui", [], "skip"),
        # client-only: backend skips, client runs
        ("backend", CLIENT, "skip"),
        ("client", CLIENT, "run"),
        ("ui", CLIENT, "run"),
        ("backend", CLIENT + DOCS, "skip"),
        ("client", CLIENT + DOCS, "run"),
        ("ui", CLIENT + DOCS, "run"),
        # any backend change: both run ("backend runs both")
        ("backend", BACKEND, "run"),
        ("client", BACKEND, "run"),
        ("ui", BACKEND, "skip"),
        ("backend", BACKEND + DOCS, "run"),
        ("client", BACKEND + DOCS, "run"),
        ("ui", BACKEND + DOCS, "skip"),
        ("backend", BACKEND + CLIENT, "run"),
        ("client", BACKEND + CLIENT, "run"),
        ("ui", BACKEND + CLIENT, "run"),
        ("cost-map-only", ["model_prices_and_context_window.json"], "run"),
        ("cost-map-only", ["litellm/model_prices_and_context_window_backup.json"], "run"),
        (
            "cost-map-only",
            ["model_prices_and_context_window.json", "tests/unit/proxy/test_y.py"],
            "run",
        ),
        (
            "cost-map-only",
            ["model_prices_and_context_window.json", "litellm/utils.py"],
            "skip",
        ),
        ("cost-map-only", ["tests/unit/proxy/test_y.py"], "skip"),
        ("cost-map-only", ["model_prices_and_context_window.json", "docs/pricing.md"], "skip"),
        ("cost-map-only", ["model_prices_and_context_window.json", "docs/foo.mdx"], "skip"),
        ("cost-map-only", [], "skip"),
        ("cost-map-only", DOCS, "skip"),
    ],
)
def test_classify_decisions(category: str, changed: list[str], expected: str) -> None:
    assert classify(category, changed) == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    (
        ("litellm/caching/redis_cache.py", "run"),
        ("tests/unit/caching/test_redis_cluster_cache.py", "run"),
        ("tests/integration/sdk/test_redis_cluster_iam_auth.py", "run"),
        (".github/workflows/test-unit.yml", "run"),
        ("tests/integration/run.py", "run"),
        ("uv.lock", "run"),
        (".github/workflows/test-integration.yml", "skip"),
        ("litellm/router.py", "skip"),
        ("docs/my-website/redis.md", "skip"),
    ),
)
def test_redis_compat_path_filter(changed: str, expected: str) -> None:
    assert classify("redis-compat", [changed]) == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    (
        ("litellm/proxy/db/prisma_engine.py", "run"),
        ("litellm/proxy/db/prisma_client.py", "run"),
        ("tests/unit/proxy/db/test_prisma_engine.py", "run"),
        ("tests/unit/proxy/db/test_prisma_planned_engine_restart.py", "run"),
        ("tests/unit/proxy/db/conftest.py", "run"),
        ("tests/_process_helpers.py", "run"),
        ("litellm/integrations/custom_logger_v2/dispatcher.py", "run"),
        ("tests/unit/integrations/custom_logger_v2/test_dispatcher.py", "run"),
        ("litellm/litellm_core_utils/total_deadline.py", "run"),
        ("litellm/proxy/common_utils/rerank_shortlist.py", "run"),
        ("tests/unit/proxy/common_utils/test_rerank_shortlist.py", "run"),
        (".github/workflows/test-unit.yml", "run"),
        ("uv.lock", "run"),
        ("litellm/proxy/db/log_db_metrics.py", "skip"),
        ("tests/unit/proxy/db/test_prisma_client.py", "skip"),
        ("litellm/integrations/custom_logger_v2/user-guide.md", "skip"),
        ("tests/unit/integrations/custom_logger_v2/test_planner.py", "skip"),
        ("litellm/router.py", "skip"),
    ),
)
def test_python_310_path_filter(changed: str, expected: str) -> None:
    assert classify("python-310", [changed]) == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    (
        ("litellm/deploy/helm/litellm/values.yaml", "run"),
        ("litellm/deploy/helm/litellm/tests/deployment_tests.yaml", "run"),
        ("litellm/deploy/helm/litellm/templates/_helpers.tpl", "run"),
        (".github/workflows/test-unit.yml", "run"),
        ("litellm/deploy/docker/Dockerfile", "skip"),
        ("litellm/proxy/proxy_server.py", "skip"),
        ("litellm/ui/litellm-dashboard/src/App.tsx", "skip"),
        ("docs/my-website/helm.md", "skip"),
    ),
)
def test_helm_path_filter(changed: str, expected: str) -> None:
    assert classify("helm", [changed]) == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    (
        ("litellm/ui/litellm-dashboard/src/App.tsx", "run"),
        ("litellm/ui/litellm-dashboard/package-lock.json", "run"),
        ("litellm/deploy/docker/Dockerfile", "run"),
        ("litellm/deploy/docker/Dockerfile.dockerignore", "run"),
        (".github/workflows/test-unit.yml", "run"),
        ("litellm/ui/some_other_tool/main.py", "skip"),
        ("tests/e2e/ui/test_login.py", "skip"),
        ("litellm/proxy/proxy_server.py", "skip"),
        ("README.md", "skip"),
    ),
)
def test_dashboard_build_path_filter(changed: str, expected: str) -> None:
    assert classify("dashboard-build", [changed]) == expected


@pytest.mark.parametrize(
    ("changed", "expected"),
    (
        ("model_prices_and_context_window.json", "run"),
        ("litellm/rust/crates/model-catalog/src/schema.rs", "run"),
        ("litellm/rust/crates/cost/src/money.rs", "run"),
        ("litellm/rust/Cargo.lock", "run"),
        (".github/workflows/test-unit.yml", "run"),
        ("litellm/model_prices_and_context_window_backup.json", "skip"),
        ("litellm/rust_bridge/src/lib.rs", "skip"),
        ("litellm/proxy/proxy_server.py", "skip"),
        ("litellm/ui/litellm-dashboard/src/App.tsx", "skip"),
        ("docs/my-website/cost_map.md", "skip"),
    ),
)
def test_model_catalog_schema_path_filter(changed: str, expected: str) -> None:
    assert classify("model-catalog-schema", [changed]) == expected


def test_markdown_under_ui_counts_as_client_not_docs() -> None:
    assert classify("client", ["litellm/ui/litellm-dashboard/README.md"]) == "run"
    assert classify("backend", ["litellm/ui/litellm-dashboard/README.md"]) == "skip"
    assert classify("ui", ["litellm/ui/litellm-dashboard/README.md"]) == "run"


def test_ci_config_changes_reach_every_category() -> None:
    """A workflow edit has to exercise the jobs it defines, otherwise the change
    ships unvalidated: the dashboard jobs would skip on the very pull request
    that rewrites them."""
    assert classify("ui", CI) == "run"
    assert classify("backend", CI) == "run"
    assert classify("client", CI) == "run"
    assert classify("helm", CI) == "run"
    assert classify("dashboard-build", CI) == "run"
    assert classify("model-catalog-schema", CI) == "run"


def test_markdown_under_dot_github_is_still_docs() -> None:
    """`.github/**` counting as CI config must not drag the pull request template
    and other markdown back into running the full suite."""
    assert classify("ui", [".github/pull_request_template.md"]) == "skip"
    assert classify("backend", [".github/pull_request_template.md"]) == "skip"


def test_ui_and_client_diverge_on_a_backend_only_change() -> None:
    """`client` gates the dashboard end-to-end jobs, which drive a real
    proxy and so must run on backend changes. `ui` gates the dashboard build and
    its unit tests, which cannot see the backend at all."""
    assert classify("client", BACKEND) == "run"
    assert classify("ui", BACKEND) == "skip"


def test_non_docs_directory_with_docs_in_name_is_backend() -> None:
    assert classify("backend", ["documentation_tests/foo.py"]) == "run"


def test_unknown_category_fails_open_to_run() -> None:
    assert classify("mystery", DOCS) == "run"


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def _pr_repo(tmp_path: Path, feature_files: dict[str, str]) -> Path:
    """A repo whose HEAD is a feature branch off `main` with `feature_files` changed."""
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    work = tmp_path / "work"
    work.mkdir()
    _git(work, "init", "-q", "-b", "main")
    _git(work, "config", "user.email", "t@t")
    _git(work, "config", "user.name", "t")
    _git(work, "remote", "add", "origin", str(remote))
    (work / "litellm_inference.py").write_text("x\n")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", "base")
    _git(work, "push", "-q", "origin", "main")
    _git(work, "checkout", "-q", "-b", "litellm_feature")
    for rel, content in feature_files.items():
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    _git(work, "add", "-A")
    _git(work, "commit", "-qm", "feature")
    return work


def _run_path_filter(work: Path, tmp_path: Path, category: str, scripts_dir: Path, is_pr: bool = True):
    env = dict(os.environ)
    env["GITHUB_EVENT_NAME"] = "pull_request" if is_pr else "push"
    env["GITHUB_OUTPUT"] = str(tmp_path / "output")
    return subprocess.run(
        ["bash", str(scripts_dir / "path_filter.sh"), category],
        cwd=work,
        capture_output=True,
        text=True,
        env=env,
    )


def test_path_filter_skips_docs_only_pr(tmp_path: Path) -> None:
    work = _pr_repo(tmp_path, {"README.md": "# docs\n"})
    result = _run_path_filter(work, tmp_path, "backend", SCRIPTS_DIR)
    assert result.returncode == 0
    assert "decision=skip" in result.stdout
    assert (tmp_path / "output").read_text() == "decision=skip\n"


def test_path_filter_runs_backend_pr(tmp_path: Path) -> None:
    work = _pr_repo(tmp_path, {"litellm/new.py": "y\n"})
    result = _run_path_filter(work, tmp_path, "backend", SCRIPTS_DIR)
    assert result.returncode == 0
    assert "running job" in result.stdout
    assert "halt" not in result.stdout


def test_path_filter_fails_open_when_not_a_pr(tmp_path: Path) -> None:
    work = _pr_repo(tmp_path, {"README.md": "# docs\n"})
    result = _run_path_filter(work, tmp_path, "backend", SCRIPTS_DIR, is_pr=False)
    assert result.returncode == 0
    assert "not a pull request" in result.stdout
    assert "halt" not in result.stdout


def test_path_filter_fails_open_when_classifier_errors(tmp_path: Path) -> None:
    """Regression: a broken classifier must run the job, never silently halt it."""
    broken_scripts = tmp_path / "broken_scripts"
    broken_scripts.mkdir()
    shutil.copy(PATH_FILTER, broken_scripts / "path_filter.sh")
    (broken_scripts / "classify_changes.sh").write_text("#!/usr/bin/env bash\nexit 1\n")
    (broken_scripts / "classify_changes.sh").chmod(0o755)

    work = _pr_repo(tmp_path, {"README.md": "# docs\n"})
    result = _run_path_filter(work, tmp_path, "backend", broken_scripts)
    assert result.returncode == 0
    assert "classify_changes.sh failed" in result.stdout
    assert "halt" not in result.stdout
