from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

import pytest

REPOSITORY: Path = Path(__file__).resolve().parents[2]
MODEL_PRICE_PATH = "model_prices_and_context_window.json"
LICENSE_PUBLIC_KEY_PATH = "litellm/proxy/auth/public_key.pem"
TRUSTED_RUN: Mapping[str, object] = {
    "id": 42,
    "run_attempt": 1,
    "path": ".github/workflows/test-unit.yml@refs/heads/main",
    "head_branch": "main",
    "head_sha": "a" * 40,
    "event": "push",
    "conclusion": "success",
    "workflow_ref": "BerriAI/litellm/.github/workflows/test-unit.yml@refs/heads/main",
}
TRUSTED_PROVENANCE: Mapping[str, str] = {
    "repository": "BerriAI/litellm",
    "workflow_path": ".github/workflows/test-unit.yml",
    "run_id": "42",
    "run_attempt": "1",
    "head_branch": "main",
    "head_sha": "a" * 40,
    "event": "push",
    "ref": "refs/heads/main",
    "workflow_ref": "BerriAI/litellm/.github/workflows/test-unit.yml@refs/heads/main",
}


class CacheTools(Protocol):
    MANIFEST_NAME: str
    LOCAL_MANIFEST_NAME: str
    VERIFIED_RUN_NAME: str
    ARTIFACT_REQUIRED: str
    BUILD_PLATFORM: Mapping[str, str]
    platform: ModuleType
    subprocess: ModuleType

    def fingerprint_from_hashes(
        self, input_hashes: Mapping[str, str], build_platform: Mapping[str, str] | None = None
    ) -> dict[str, object]: ...

    def host_platform(self) -> dict[str, str]: ...

    def make_artifact_manifest(
        self,
        directory: Path,
        artifact_fingerprint: Mapping[str, object],
        provenance: Mapping[str, str],
        *,
        gateway: bool,
    ) -> dict[str, object]: ...

    def resolve_artifact(
        self,
        remote_directory: Path | None,
        expected_fingerprint: Mapping[str, object],
        run: Mapping[str, object] | None,
        local_directory: Path,
        runtime: Mapping[str, str],
        build_local: Callable[[Path], None],
    ) -> Path: ...

    def _matching_main_artifacts(
        self, expected_fingerprint: Mapping[str, object]
    ) -> tuple[tuple[Mapping[str, object], str], ...]: ...

    def _run_json(self, command: Sequence[str]) -> object | None: ...

    def _install_directory(self, directory: Path, repository: Path) -> None: ...

    def _build_local(self, repository: Path, output: Path) -> None: ...


class WheelTools(Protocol):
    def map_wheel(self, wheel: Path, *, source: Path | None = None) -> None: ...


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cache_tools() -> CacheTools:
    return cast(
        CacheTools,
        _load_module(REPOSITORY / ".github/scripts/ci/ensure_rust_bridge.py", "rust_bridge_cache"),
    )


def _fingerprint(cache: CacheTools) -> dict[str, object]:
    return cache.fingerprint_from_hashes(
        {
            "litellm/rust/crates/python-bridge/src/lib.rs": "rust-source-hash",
            MODEL_PRICE_PATH: "model-price-hash",
            LICENSE_PUBLIC_KEY_PATH: "license-public-key-hash",
        }
    )


def _artifact_directory(directory: Path, cache: CacheTools, fingerprint: Mapping[str, object]) -> Path:
    (directory / "litellm").mkdir(parents=True)
    (directory / "litellm-1.0-cp310-abi3-linux_x86_64.whl").write_bytes(b"root wheel")
    (directory / "litellm_proxy-1.0-py3-none-linux_x86_64.whl").write_bytes(b"gateway wheel")
    native: Path = directory / cache.ARTIFACT_REQUIRED
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native extension")
    manifest = cache.make_artifact_manifest(
        directory,
        fingerprint,
        TRUSTED_PROVENANCE,
        gateway=True,
    )
    (directory / cache.MANIFEST_NAME).write_text(json.dumps(manifest))
    return directory


def _fallback_builder(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "local-build-used").write_text("built")


def _assert_local_fallback(
    cache: CacheTools,
    tmp_path: Path,
    artifact: Path | None,
    fingerprint: Mapping[str, object],
    run: Mapping[str, object] | None,
) -> None:
    local = tmp_path / "local"
    selected = cache.resolve_artifact(artifact, fingerprint, run, local, cache.host_platform(), _fallback_builder)
    assert selected == local
    assert (local / "local-build-used").read_text() == "built"


def test_install_uses_uv_project_environment_before_active_virtualenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_tools: CacheTools
) -> None:
    repository: Final = tmp_path / "repo"
    package_helper: Final = repository / ".github/packaging/cli_package.py"
    package_helper.parent.mkdir(parents=True)
    shutil.copy2(REPOSITORY / ".github/packaging/cli_package.py", package_helper)
    (repository / "litellm/rust_bridge").mkdir(parents=True)

    project_environment: Final = tmp_path / "project-environment"
    project_python: Final = project_environment / "bin/python"
    project_python.parent.mkdir(parents=True)
    project_python.touch()
    active_environment: Final = tmp_path / "active-environment"
    active_python: Final = active_environment / "bin/python"
    active_python.parent.mkdir(parents=True)
    active_python.touch()
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(project_environment))
    monkeypatch.setenv("VIRTUAL_ENV", str(active_environment))

    artifact: Final = tmp_path / "artifact"
    artifact.mkdir()
    root_wheel: Final = artifact / "litellm-1.0-py3-none-any.whl"
    with zipfile.ZipFile(root_wheel, "w") as archive:
        archive.writestr("litellm/cli/__init__.py", b"")
        archive.writestr("litellm-1.0.dist-info/RECORD", b"")
    (artifact / "litellm_proxy-1.0-py3-none-any.whl").write_bytes(b"gateway wheel")
    native: Final = artifact / cache_tools.ARTIFACT_REQUIRED
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native extension")

    installs: list[tuple[str, ...]] = []
    imports: list[tuple[str, ...]] = []

    def record_install(
        command: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None
    ) -> None:
        installs.append(tuple(command))

    def record_import(
        command: Sequence[str],
        *,
        cwd: Path,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        imports.append(tuple(command))
        return subprocess.CompletedProcess(command, 0, stdout="imported.so\n", stderr="")

    monkeypatch.setattr(cache_tools, "_run", record_install)
    monkeypatch.setattr(cache_tools.subprocess, "run", record_import)
    cache_tools._install_directory(artifact, repository)

    install = next(command for command in installs if command[1:3] == ("pip", "install"))
    python_option = install.index("--python")
    assert install[python_option + 1] == str(project_python)
    assert imports[0][0] == str(project_python)


def test_local_build_avoids_gnu_strip_options_on_macos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_tools: CacheTools
) -> None:
    repository: Final = tmp_path / "repo"
    output: Final = tmp_path / "output"
    commands: list[tuple[str, ...]] = []

    def build(
        command: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None
    ) -> None:
        commands.append(tuple(command))
        if "build_backend.py" in command:
            native: Final = repository / cache_tools.ARTIFACT_REQUIRED
            native.parent.mkdir(parents=True)
            native.write_bytes(b"native extension")
            (output / "litellm-1.0-cp310-abi3-macosx_10_12_x86_64.whl").write_bytes(b"root wheel")
        else:
            (output / "litellm_proxy-1.0-py3-none-any.whl").write_bytes(b"gateway wheel")

    monkeypatch.setattr(cache_tools.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(cache_tools, "_run", build)
    cache_tools._build_local(repository, output)

    gateway_build = next(command for command in commands if command.count("maturin") == 1)
    assert all(command[0] != "strip" for command in commands)
    assert "--strip" not in gateway_build


def test_rust_source_model_map_and_builder_platform_invalidate_the_key(cache_tools: CacheTools) -> None:
    original = _fingerprint(cache_tools)
    changed_rust = cache_tools.fingerprint_from_hashes(
        {
            "litellm/rust/crates/python-bridge/src/lib.rs": "changed-rust-source",
            MODEL_PRICE_PATH: "model-price-hash",
            LICENSE_PUBLIC_KEY_PATH: "license-public-key-hash",
        }
    )
    changed_prices = cache_tools.fingerprint_from_hashes(
        {
            "litellm/rust/crates/python-bridge/src/lib.rs": "rust-source-hash",
            MODEL_PRICE_PATH: "changed-model-price-hash",
            LICENSE_PUBLIC_KEY_PATH: "license-public-key-hash",
        }
    )
    changed_public_key = cache_tools.fingerprint_from_hashes(
        {
            "litellm/rust/crates/python-bridge/src/lib.rs": "rust-source-hash",
            MODEL_PRICE_PATH: "model-price-hash",
            LICENSE_PUBLIC_KEY_PATH: "changed-license-public-key-hash",
        }
    )
    platform = dict(cache_tools.BUILD_PLATFORM)
    platform["builder_image"] = "another-image-digest"
    changed_platform = cache_tools.fingerprint_from_hashes(
        {
            "litellm/rust/crates/python-bridge/src/lib.rs": "rust-source-hash",
            MODEL_PRICE_PATH: "model-price-hash",
            LICENSE_PUBLIC_KEY_PATH: "license-public-key-hash",
        },
        platform,
    )

    assert original["key"] != changed_rust["key"]
    assert original["key"] != changed_prices["key"]
    assert original["base_key"] == changed_prices["base_key"]
    assert original["key"] != changed_public_key["key"]
    assert original["base_key"] != changed_public_key["base_key"]
    assert original["key"] != changed_platform["key"]
    assert original["base_key"] != changed_platform["base_key"]


def test_trusted_matching_main_artifact_is_restored_without_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    fingerprint = _fingerprint(cache_tools)
    remote = _artifact_directory(tmp_path / "remote", cache_tools, fingerprint)
    local = tmp_path / "local"
    selected = cache_tools.resolve_artifact(
        remote,
        fingerprint,
        TRUSTED_RUN,
        local,
        cache_tools.host_platform(),
        lambda _: pytest.fail("A matching main artifact must not trigger a local build"),
    )

    assert selected == remote
    assert not local.exists()


def test_main_artifact_is_restored_when_run_api_omits_workflow_ref(tmp_path: Path, cache_tools: CacheTools) -> None:
    fingerprint = _fingerprint(cache_tools)
    remote = _artifact_directory(tmp_path / "remote", cache_tools, fingerprint)
    run = {key: value for key, value in TRUSTED_RUN.items() if key != "workflow_ref"}

    selected = cache_tools.resolve_artifact(
        remote,
        fingerprint,
        run,
        tmp_path / "local",
        cache_tools.host_platform(),
        lambda _: pytest.fail("A matching main artifact must not trigger a local build"),
    )

    assert selected == remote


def test_fingerprint_mismatch_falls_back_to_local_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    fingerprint = _fingerprint(cache_tools)
    remote = _artifact_directory(tmp_path / "remote", cache_tools, fingerprint)
    changed = cache_tools.fingerprint_from_hashes(
        {
            "litellm/rust/crates/python-bridge/src/lib.rs": "changed-rust-source",
            MODEL_PRICE_PATH: "model-price-hash",
        }
    )

    _assert_local_fallback(cache_tools, tmp_path, remote, changed, TRUSTED_RUN)


def test_corrupt_artifact_falls_back_to_local_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    fingerprint = _fingerprint(cache_tools)
    remote = _artifact_directory(tmp_path / "remote", cache_tools, fingerprint)
    (remote / cache_tools.ARTIFACT_REQUIRED).write_bytes(b"corrupt extension")

    _assert_local_fallback(cache_tools, tmp_path, remote, fingerprint, TRUSTED_RUN)


def test_invalid_manifest_encoding_falls_back_to_local_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    fingerprint = _fingerprint(cache_tools)
    remote = _artifact_directory(tmp_path / "remote", cache_tools, fingerprint)
    (remote / cache_tools.MANIFEST_NAME).write_bytes(b"\xff\xfe")

    _assert_local_fallback(cache_tools, tmp_path, remote, fingerprint, TRUSTED_RUN)


def test_pull_request_artifact_falls_back_to_local_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    fingerprint = _fingerprint(cache_tools)
    remote = _artifact_directory(tmp_path / "remote", cache_tools, fingerprint)
    untrusted_run = {**TRUSTED_RUN, "head_branch": "feature-branch", "event": "pull_request"}

    _assert_local_fallback(cache_tools, tmp_path, remote, fingerprint, untrusted_run)


def test_unavailable_authentication_falls_back_to_local_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    _assert_local_fallback(cache_tools, tmp_path, None, _fingerprint(cache_tools), None)


def test_missing_or_expired_main_artifact_falls_back_to_local_build(tmp_path: Path, cache_tools: CacheTools) -> None:
    _assert_local_fallback(cache_tools, tmp_path, None, _fingerprint(cache_tools), TRUSTED_RUN)


def test_artifact_search_finds_an_older_run_with_the_exact_content_key(
    cache_tools: CacheTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    fingerprint = _fingerprint(cache_tools)
    newest = {**TRUSTED_RUN, "id": 43}
    older = {**TRUSTED_RUN, "id": 42}

    def response(command: Sequence[str]) -> object:
        endpoint = command[-1]
        if "workflows/test-unit.yml/runs" in endpoint:
            return {"workflow_runs": [newest, older]}
        run_id = endpoint.split("/")[-2]
        artifact_name = (
            f"{fingerprint['key']}-{run_id}-1" if run_id == "42" else f"rust-bridge-v3-outdated-{run_id}-1"
        )
        return {"artifacts": [{"name": artifact_name, "expired": False}]}

    monkeypatch.setattr(cache_tools, "_run_json", response)

    assert cache_tools._matching_main_artifacts(fingerprint) == ((older, f"{fingerprint['key']}-42-1"),)


def test_artifact_search_skips_when_github_api_is_unavailable(
    cache_tools: CacheTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache_tools, "_run_json", lambda _: None)

    assert cache_tools._matching_main_artifacts(_fingerprint(cache_tools)) == ()


def test_cached_editable_wheel_paths_are_rebased_to_the_active_checkout(tmp_path: Path) -> None:
    package_tools = cast(
        WheelTools,
        _load_module(REPOSITORY / ".github/packaging/cli_package.py", "cli_package_test"),
    )
    checkout = tmp_path / "active-checkout"
    source = checkout / "litellm/cli"
    source.mkdir(parents=True)
    wheel = tmp_path / "litellm-1.0-cp310-abi3-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("litellm.pth", "/home/runner/work/litellm/litellm\n")
        archive.writestr("_litellm_cli_editable.py", "/home/runner/work/litellm/litellm/cli")
        archive.writestr("_litellm_cli_editable.pth", "import _litellm_cli_editable\n")
        archive.writestr("litellm/cli/__init__.py", "stale source")
        archive.writestr("litellm/rust_bridge/_rust.abi3.so", b"native extension")
        archive.writestr("litellm-1.0.dist-info/RECORD", "")

    package_tools.map_wheel(wheel, source=source)

    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("litellm.pth").decode() == f"{source.parents[1]}\n"
        assert str(source) in archive.read("_litellm_cli_editable.py").decode()
        assert "/home/runner/work/litellm" not in archive.read("_litellm_cli_editable.py").decode()
        assert "litellm/cli/__init__.py" not in archive.namelist()
        assert "litellm_cli/__init__.py" not in archive.namelist()
