#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Final, Protocol, TypedDict, cast
from zipfile import BadZipFile

REPOSITORY: Final = "BerriAI/litellm"
ARTIFACT_PREFIX: Final = "rust-bridge-v3"
MANIFEST_NAME: Final = "rust-bridge-manifest.json"
VERIFIED_RUN_NAME: Final = ".verified-run.json"
MODEL_PRICE_PATH: Final = "model_prices_and_context_window.json"
BUILDER_IMAGE: Final = "ghcr.io/pyo3/maturin@sha256:0d1711efd2d3aab276f738bdcda48d378bceef2eeb7f8a8caf59451defddee72"
BUILD_PLATFORM: Final[Mapping[str, str]] = {
    "os": "linux",
    "machine": "x86_64",
    "libc": "glibc",
    "glibc_floor": "2.17",
    "python_abi": "cp310-abi3",
    "rust_target": "x86_64-unknown-linux-gnu",
    "builder_image": BUILDER_IMAGE,
    "maturin": "1.15.0",
    "cargo_profile": "dev",
    "cargo_incremental": "0",
    "cargo_profile_dev_debug": "0",
}
BUILD_FILES: Final = (
    "pyproject.toml",
    MODEL_PRICE_PATH,
    "litellm/proxy/auth/public_key.pem",
    ".github/actions/build-rust-bridge/action.yml",
    ".github/actions/restore-rust-bridge/action.yml",
    ".github/actions/cache-cargo-build/action.yml",
    ".github/workflows/test-unit.yml",
    ".github/scripts/ensure_rust_bridge.py",
    ".github/scripts/ci/ensure_rust_bridge.py",
)
BUILD_DIRS: Final = (
    "litellm/rust",
    "litellm/packaging/litellm-proxy",
    ".github/packaging",
    "litellm/rust_bridge",
)
EXCLUDED_PARTS: Final = frozenset((".git", "__pycache__", "node_modules", "target", ".venv"))
ARTIFACT_REQUIRED: Final = "litellm/rust_bridge/_rust.abi3.so"


class RuntimePlatform(TypedDict):
    os: str
    machine: str
    libc: str
    libc_version: str
    python_implementation: str
    python_version: str


class Fingerprint(TypedDict):
    key: str
    base_key: str
    source_key: str
    inputs: Mapping[str, str]
    build_platform: Mapping[str, str]


class Provenance(TypedDict):
    repository: str
    workflow_path: str
    run_id: str
    run_attempt: str
    head_branch: str
    head_sha: str
    event: str
    ref: str
    workflow_ref: str


class WorkflowRun(TypedDict):
    id: int
    run_attempt: int
    path: str
    head_branch: str
    head_sha: str
    event: str
    conclusion: str | None
    workflow_ref: str | None


class ArtifactManifest(TypedDict):
    schema_version: int
    fingerprint: Fingerprint
    provenance: Provenance
    gateway: bool
    files: Mapping[str, str]


class Arguments(Protocol):
    command: str
    github_output: Path | None
    directory: Path
    restored_key: str | None
    gateway: bool


def _canonical_hash(value: object) -> str:
    encoded: Final = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path: Path) -> str:
    digest: Final = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_input_hashes(repository: Path) -> dict[str, str]:
    required: Final = tuple(repository / item for item in BUILD_FILES)
    missing: Final = tuple(str(path.relative_to(repository)) for path in required if not path.is_file())
    if missing:
        raise FileNotFoundError(f"Missing Rust bridge build inputs: {', '.join(missing)}")
    directory_files: Final = tuple(
        path
        for relative in BUILD_DIRS
        for path in (repository / relative).rglob("*")
        if path.is_file()
        and path.suffix != ".so"
        and not EXCLUDED_PARTS.intersection(path.relative_to(repository).parts)
    )
    files: Final = tuple(sorted(set((*required, *directory_files))))
    return {path.relative_to(repository).as_posix(): _file_hash(path) for path in files}


def fingerprint_from_hashes(
    input_hashes: Mapping[str, str], build_platform: Mapping[str, str] | None = None
) -> Fingerprint:
    files: Final = dict(sorted(input_hashes.items()))
    target: Final = dict(BUILD_PLATFORM if build_platform is None else build_platform)
    base_files: Final = {name: value for name, value in files.items() if name != MODEL_PRICE_PATH}
    if MODEL_PRICE_PATH not in files:
        raise ValueError(f"The fingerprint must include {MODEL_PRICE_PATH}")
    base_key: Final = _canonical_hash({"schema_version": 3, "build_platform": target, "inputs": base_files})
    price_hash: Final = files[MODEL_PRICE_PATH]
    key: Final = f"{ARTIFACT_PREFIX}-{base_key}-{price_hash}"
    return {
        "key": key,
        "base_key": base_key,
        "source_key": _canonical_hash({"schema_version": 3, "inputs": files}),
        "inputs": files,
        "build_platform": target,
    }


def fingerprint(repository: Path) -> Fingerprint:
    return fingerprint_from_hashes(_build_input_hashes(repository))


def host_platform() -> RuntimePlatform:
    libc: Final = platform.libc_ver()
    glibc_value: str | None = None
    try:
        glibc_value = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        pass
    if glibc_value and glibc_value.startswith("glibc "):
        libc_name, libc_version = "glibc", glibc_value.removeprefix("glibc ")
    else:
        libc_name, libc_version = libc
    return {
        "os": sys.platform,
        "machine": platform.machine().lower(),
        "libc": libc_name.lower(),
        "libc_version": libc_version,
        "python_implementation": platform.python_implementation(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def _version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(match.group(0)) for match in re.finditer(r"\d+", value))


def compatible_host(runtime: RuntimePlatform, build_platform: Mapping[str, str]) -> bool:
    try:
        required_glibc: Final = build_platform.get("glibc_floor", build_platform.get("libc_version", ""))
        return (
            runtime["os"] == "linux"
            and runtime["machine"] == build_platform["machine"]
            and runtime["libc"] == "glibc"
            and bool(required_glibc)
            and _version_tuple(runtime["libc_version"]) >= _version_tuple(required_glibc)
            and runtime["python_implementation"] == "CPython"
            and _version_tuple(runtime["python_version"]) >= (3, 10)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _artifact_file_hashes(directory: Path) -> dict[str, str]:
    excluded: Final = frozenset((MANIFEST_NAME, VERIFIED_RUN_NAME))
    paths: Final = tuple(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.relative_to(directory).as_posix() not in excluded
    )
    return {path.relative_to(directory).as_posix(): _file_hash(path) for path in sorted(paths)}


def _valid_inventory(files: Mapping[str, str], *, gateway_required: bool = False) -> bool:
    paths: Final = tuple(PurePosixPath(name) for name in files)
    if any(path.is_absolute() or ".." in path.parts for path in paths):
        return False
    root_wheels: Final = tuple(path for path in paths if path.name.startswith("litellm-") and path.suffix == ".whl")
    proxy_wheels: Final = tuple(
        path for path in paths if path.name.startswith("litellm_proxy-") and path.suffix == ".whl"
    )
    return (
        len(root_wheels) == 1
        and ARTIFACT_REQUIRED in files
        and (len(proxy_wheels) == 1 if gateway_required else len(proxy_wheels) in (0, 1))
        and len(paths) == 2 + len(proxy_wheels)
    )


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        value: object = cast(object, json.loads(path.read_text()))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return _read_mapping(value)


def _read_mapping(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    raw: Final = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in raw):
        return None
    return cast(dict[str, object], raw)


def _string_map(value: object) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    raw: Final = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in raw):
        return None
    entries: Final = cast(dict[str, object], raw)
    if any(not isinstance(item, str) for item in entries.values()):
        return None
    return {key: item for key, item in entries.items() if isinstance(item, str)}


def _parse_fingerprint(value: object) -> Fingerprint | None:
    value = _read_mapping(value)
    if value is None:
        return None
    key = value.get("key")
    base_key = value.get("base_key")
    source_key = value.get("source_key")
    inputs = _string_map(value.get("inputs"))
    build_platform = _string_map(value.get("build_platform"))
    if (
        not isinstance(key, str)
        or not isinstance(base_key, str)
        or not isinstance(source_key, str)
        or inputs is None
        or build_platform is None
        or any(name not in build_platform for name in BUILD_PLATFORM)
    ):
        return None
    return cast(Fingerprint, {
        "key": key,
        "base_key": base_key,
        "source_key": source_key,
        "inputs": inputs,
        "build_platform": build_platform,
    })


def _parse_provenance(value: object) -> Provenance | None:
    values = _string_map(value)
    fields: Final = (
        "repository",
        "workflow_path",
        "run_id",
        "run_attempt",
        "head_branch",
        "head_sha",
        "event",
        "ref",
        "workflow_ref",
    )
    if values is None or any(name not in values for name in fields):
        return None
    provenance = cast(Provenance, values)
    return provenance if _trusted_provenance(provenance) else None


def _parse_workflow_run(value: object) -> WorkflowRun | None:
    value = _read_mapping(value)
    if value is None:
        return None
    run_id = value.get("id")
    attempt = value.get("run_attempt")
    path, branch, sha, event = (value.get(name) for name in ("path", "head_branch", "head_sha", "event"))
    conclusion = value.get("conclusion")
    workflow_ref = value.get("workflow_ref")
    if (
        not isinstance(run_id, int)
        or isinstance(run_id, bool)
        or not isinstance(attempt, int)
        or isinstance(attempt, bool)
        or not all(isinstance(item, str) for item in (path, branch, sha, event))
        or (conclusion is not None and not isinstance(conclusion, str))
        or (workflow_ref is not None and not isinstance(workflow_ref, str))
    ):
        return None
    run = cast(WorkflowRun, {
        "id": run_id,
        "run_attempt": attempt,
        "path": path,
        "head_branch": branch,
        "head_sha": sha,
        "event": event,
        "conclusion": conclusion,
        "workflow_ref": workflow_ref,
    })
    return run if is_trusted_run(run) else None


def _read_manifest(path: Path) -> ArtifactManifest | None:
    value = _read_json(path)
    if value is None:
        return None
    schema_version = value.get("schema_version")
    fingerprint_value = _parse_fingerprint(value.get("fingerprint"))
    provenance = _parse_provenance(value.get("provenance"))
    gateway = value.get("gateway")
    files = _string_map(value.get("files"))
    if (
        type(schema_version) is not int
        or schema_version != 3
        or fingerprint_value is None
        or provenance is None
        or not isinstance(gateway, bool)
        or files is None
    ):
        return None
    return cast(ArtifactManifest, {
        "schema_version": schema_version,
        "fingerprint": fingerprint_value,
        "provenance": provenance,
        "gateway": gateway,
        "files": files,
    })


def _files_match(directory: Path, files: Mapping[str, str], *, gateway: bool) -> bool:
    actual: Final = _artifact_file_hashes(directory)
    return _valid_inventory(actual, gateway_required=gateway) and actual == files


def _trusted_provenance(source: Provenance) -> bool:
    return (
        source["repository"] == REPOSITORY
        and source["workflow_path"] == ".github/workflows/test-unit.yml"
        and source["head_branch"] == "main"
        and source["event"] in ("push", "workflow_dispatch")
        and source["ref"] == "refs/heads/main"
        and source["run_id"].isdigit()
        and source["run_attempt"].isdigit()
        and re.fullmatch(r"[0-9a-f]{40}", source["head_sha"]) is not None
        and source["workflow_ref"] == f"{REPOSITORY}/.github/workflows/test-unit.yml@refs/heads/main"
    )


def is_trusted_run(run: WorkflowRun) -> bool:
    return (
        run["head_branch"] == "main"
        and run["event"] in ("push", "workflow_dispatch")
        and run["conclusion"] == "success"
        and run["path"].split("@", maxsplit=1)[0] == ".github/workflows/test-unit.yml"
        and run["id"] > 0
        and run["run_attempt"] > 0
        and re.fullmatch(r"[0-9a-f]{40}", run["head_sha"]) is not None
    )


def _manifest_matches_run(manifest: ArtifactManifest, run: WorkflowRun) -> bool:
    source: Final = manifest["provenance"]
    workflow_ref_matches = (
        source["workflow_ref"] == run["workflow_ref"]
        if run["workflow_ref"] is not None
        else source["workflow_ref"] == f"{REPOSITORY}/.github/workflows/test-unit.yml@refs/heads/main"
    )
    return (
        source["repository"] == REPOSITORY
        and source["workflow_path"] == ".github/workflows/test-unit.yml"
        and source["run_id"] == str(run["id"])
        and source["run_attempt"] == str(run["run_attempt"])
        and source["head_branch"] == run["head_branch"]
        and source["head_sha"] == run["head_sha"]
        and source["event"] == run["event"]
        and source["ref"] == f"refs/heads/{run['head_branch']}"
        and workflow_ref_matches
    )


def verify_remote_artifact(
    directory: Path,
    expected_fingerprint: Fingerprint,
    run: object | None,
    runtime: RuntimePlatform | None = None,
) -> bool:
    manifest: Final = _read_manifest(directory / MANIFEST_NAME)
    if manifest is None or not manifest["gateway"] or not _files_match(
        directory, manifest["files"], gateway=True
    ):
        return False
    if manifest["fingerprint"] != expected_fingerprint:
        return False
    trusted_run: Final = _parse_workflow_run(run)
    if trusted_run is None or not _manifest_matches_run(manifest, trusted_run):
        return False
    return compatible_host(runtime or host_platform(), manifest["fingerprint"]["build_platform"])


def resolve_artifact(
    remote_directory: Path | None,
    expected_fingerprint: Fingerprint,
    run: object | None,
    local_directory: Path,
    runtime: RuntimePlatform,
    build_local: Callable[[Path], None],
) -> Path:
    if (
        remote_directory is not None
        and run is not None
        and verify_remote_artifact(remote_directory, expected_fingerprint, run, runtime)
    ):
        return remote_directory
    if _local_cache_valid(local_directory):
        return local_directory
    build_local(local_directory)
    return local_directory


def current_provenance() -> Provenance:
    workflow_ref: Final = os.environ.get("GITHUB_WORKFLOW_REF", "")
    workflow_path: Final = (
        ".github/workflows/" + workflow_ref.split(".github/workflows/", maxsplit=1)[1].split("@", maxsplit=1)[0]
        if ".github/workflows/" in workflow_ref
        else ""
    )
    return {
        "repository": REPOSITORY,
        "workflow_path": workflow_path,
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        "head_branch": os.environ.get("GITHUB_REF_NAME", ""),
        "head_sha": os.environ.get("GITHUB_SHA", ""),
        "event": os.environ.get("GITHUB_EVENT_NAME", ""),
        "ref": os.environ.get("GITHUB_REF", ""),
        "workflow_ref": workflow_ref,
    }


def make_artifact_manifest(
    directory: Path,
    artifact_fingerprint: Fingerprint,
    provenance: Provenance,
    *,
    gateway: bool,
) -> ArtifactManifest:
    files: Final = _artifact_file_hashes(directory)
    if not _valid_inventory(files, gateway_required=gateway):
        raise ValueError("The Rust bridge artifact does not contain the expected wheels and native library")
    return {
        "schema_version": 3,
        "fingerprint": artifact_fingerprint,
        "provenance": provenance,
        "gateway": gateway,
        "files": files,
    }


def write_artifact_manifest(
    directory: Path,
    repository: Path,
    restored_key: str | None = None,
    gateway: bool = False,
) -> None:
    current: Final = fingerprint(repository)
    if restored_key:
        prior: Final = _read_manifest(directory / MANIFEST_NAME)
        if (
            prior is None
            or not _files_match(directory, prior["files"], gateway=prior["gateway"])
        ):
            raise ValueError("The restored Rust bridge manifest or artifact files are invalid")
        cached: Final = prior["fingerprint"]
        if cached["key"] != restored_key or cached["base_key"] != current["base_key"]:
            raise ValueError("The restored Rust bridge cache key does not match its manifest")
        artifact_fingerprint: Fingerprint = cached
        artifact_gateway = prior["gateway"]
    else:
        artifact_fingerprint = current
        artifact_gateway = gateway
    manifest: Final = make_artifact_manifest(
        directory,
        artifact_fingerprint,
        current_provenance(),
        gateway=artifact_gateway,
    )
    (directory / MANIFEST_NAME).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


def _local_cache_valid(directory: Path) -> bool:
    return directory.is_dir() and _valid_inventory(_artifact_file_hashes(directory), gateway_required=True)


def _run(command: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None) -> None:
    subprocess.run(tuple(command), cwd=cwd, env=environment, check=True)


def _run_json(command: Sequence[str]) -> object | None:
    try:
        result: Final = subprocess.run(tuple(command), capture_output=True, text=True, check=False)
    except (OSError, UnicodeDecodeError):
        return None
    if result.returncode != 0:
        return None
    try:
        return cast(object, json.loads(result.stdout))
    except json.JSONDecodeError:
        return None


def _trusted_main_runs() -> tuple[WorkflowRun, ...]:
    response: Final = _read_mapping(_run_json(
        (
            "gh",
            "api",
            f"repos/{REPOSITORY}/actions/workflows/test-unit.yml/runs?branch=main&status=completed&per_page=20",
        )
    ))
    raw_runs = response.get("workflow_runs") if response is not None else None
    if not isinstance(raw_runs, list):
        return ()
    items: Final = cast(list[object], raw_runs)
    return tuple(
        run
        for item in items
        if (run := _parse_workflow_run(item)) is not None
    )


def _run_artifacts(run: WorkflowRun, expected: Fingerprint) -> tuple[str, ...]:
    run_id: Final = run["id"]
    attempt: Final = run["run_attempt"]
    name: Final = f"{expected['key']}-{run_id}-{attempt}"
    response: Final = _read_mapping(
        _run_json(("gh", "api", f"repos/{REPOSITORY}/actions/runs/{run_id}/artifacts?per_page=100"))
    )
    artifacts = response.get("artifacts") if response is not None else None
    if not isinstance(artifacts, list):
        return ()
    items: Final = cast(list[object], artifacts)
    return tuple(
        name
        for item in items
        if (artifact := _read_mapping(item)) is not None
        and artifact.get("name") == name
        and artifact.get("expired") is False
    )


def _matching_main_artifacts(expected: Fingerprint) -> tuple[tuple[WorkflowRun, str], ...]:
    return tuple(
        (run, name)
        for run in _trusted_main_runs()
        for name in _run_artifacts(run, expected)
    )


def _cache_root() -> Path:
    base: Final = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "litellm" / "rust-bridge"


def _download_remote_artifact(
    expected: Fingerprint, remote_directory: Path
) -> tuple[Path, WorkflowRun] | None:
    for run, artifact_name in _matching_main_artifacts(expected):
        with tempfile.TemporaryDirectory(prefix="litellm-rust-bridge-") as temporary:
            download_directory = Path(temporary) / "artifact"
            download_directory.mkdir()
            try:
                result = subprocess.run(
                    (
                        "gh",
                        "run",
                        "download",
                        str(run["id"]),
                        "--repo",
                        REPOSITORY,
                        "--name",
                        artifact_name,
                        "--dir",
                        str(download_directory),
                    ),
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except OSError:
                continue
            if result.returncode != 0 or not verify_remote_artifact(download_directory, expected, run):
                continue
            if remote_directory.exists():
                shutil.rmtree(remote_directory)
            remote_directory.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(download_directory, remote_directory)
            (remote_directory / VERIFIED_RUN_NAME).write_text(json.dumps(run, sort_keys=True) + "\n")
            return remote_directory, run
    return None


def _verified_cached_run(directory: Path, expected: Fingerprint) -> WorkflowRun | None:
    run = _parse_workflow_run(_read_json(directory / VERIFIED_RUN_NAME))
    return run if run is not None and verify_remote_artifact(directory, expected, run) else None


def _build_local(repository: Path, output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    environment: Final[Mapping[str, str]] = {
        **{key: value for key, value in os.environ.items() if key not in ("DATABASE_URL", "SQLX_OFFLINE")},
        "SQLX_OFFLINE": "true",
        "CARGO_INCREMENTAL": "0",
        "CARGO_PROFILE_DEV_DEBUG": "0",
        "UV_PYTHON": "3.12",
    }
    _run(
        (
            "uv",
            "run",
            "--no-project",
            "--with",
            "maturin==1.15.0",
            "python",
            ".github/packaging/build_backend.py",
            str(output),
        ),
        cwd=repository,
        environment=environment,
    )
    native: Final = repository / ARTIFACT_REQUIRED
    if platform.system() != "Darwin":
        _run(("strip", "--strip-debug", str(native)), cwd=repository)
    native_copy: Final = output / ARTIFACT_REQUIRED
    native_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(native, native_copy)
    strip_arguments: Final[tuple[str, ...]] = () if platform.system() == "Darwin" else ("--strip",)
    _run(
        (
            "uv",
            "run",
            "--no-project",
            "--with",
            "maturin==1.15.0",
            "maturin",
            "build",
            "--profile",
            "dev",
            *strip_arguments,
            "--out",
            str(output),
        ),
        cwd=repository / "litellm/packaging/litellm-proxy",
        environment=environment,
    )
    if not _valid_inventory(_artifact_file_hashes(output), gateway_required=True):
        raise ValueError("The local Rust bridge build did not produce the expected wheels and native library")


def _install_directory(directory: Path, repository: Path) -> None:
    project_environment: Final = os.environ.get("UV_PROJECT_ENVIRONMENT")
    active_environment: Final = os.environ.get("VIRTUAL_ENV")
    environment: Final = Path(
        project_environment or active_environment or str(repository / ".venv")
    )
    if not environment.is_absolute():
        environment = repository / environment
    python: Final = environment / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"The project environment is missing {python}")
    with tempfile.TemporaryDirectory(prefix="litellm-rust-bridge-install-") as temporary:
        staged: Final = Path(temporary) / "artifact"
        shutil.copytree(directory, staged)
        for name in (MANIFEST_NAME, VERIFIED_RUN_NAME):
            (staged / name).unlink(missing_ok=True)
        root_wheels: Final = tuple(staged.glob("litellm-*.whl"))
        proxy_wheels: Final = tuple(staged.glob("litellm_proxy-*.whl"))
        if len(root_wheels) != 1 or len(proxy_wheels) != 1:
            raise ValueError("The Rust bridge artifact must contain one LiteLLM wheel and one gateway wheel")
        spec = importlib.util.spec_from_file_location(
            "litellm_cli_package", repository / ".github/packaging/cli_package.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError("Could not load the editable wheel packaging helper")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        map_wheel = cast(Callable[..., None], getattr(module, "map_wheel"))
        map_wheel(root_wheels[0], source=repository / "litellm/cli")
        _run(
            (
                "uv",
                "pip",
                "install",
                "--python",
                str(python),
                "--no-deps",
                str(root_wheels[0]),
                str(proxy_wheels[0]),
            ),
            cwd=repository,
        )
        shutil.copy2(staged / ARTIFACT_REQUIRED, repository / ARTIFACT_REQUIRED)
    imported: Final = subprocess.run(
        (str(python), "-c", "from litellm.rust_bridge import _rust; print(_rust.__file__)"),
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
    )
    sys.stdout.write(f"Rust bridge import: {imported.stdout.strip()}\n")


def ensure_rust_bridge(repository: Path) -> str:
    expected: Final = fingerprint(repository)
    runtime: Final = host_platform()
    cache_root: Final = _cache_root()
    remote_directory = cache_root / "remote" / expected["key"]
    local_platform_key: Final = _canonical_hash(runtime)[:16]
    local_directory: Final = cache_root / "local" / f"{expected['source_key']}-{local_platform_key}"

    remote_run: WorkflowRun | None = _verified_cached_run(remote_directory, expected)
    if remote_run is None:
        downloaded: Final = _download_remote_artifact(expected, remote_directory)
        if downloaded is not None:
            remote_directory, remote_run = downloaded
    selected = resolve_artifact(
        remote_directory if remote_run is not None else None,
        expected,
        remote_run,
        local_directory,
        runtime,
        lambda output: _build_local(repository, output),
    )
    if selected == remote_directory:
        try:
            _install_directory(selected, repository)
            return "main artifact"
        except (BadZipFile, OSError, ValueError, subprocess.CalledProcessError):
            selected = resolve_artifact(
                None,
                expected,
                None,
                local_directory,
                runtime,
                lambda output: _build_local(repository, output),
            )
    try:
        _install_directory(selected, repository)
    except (BadZipFile, OSError, ValueError, subprocess.CalledProcessError):
        _build_local(repository, local_directory)
        _install_directory(local_directory, repository)
    return "local build"


def _write_github_outputs(output: Path, expected: Fingerprint) -> None:
    with output.open("a") as stream:
        stream.write(f"key={expected['key']}\n")
        stream.write(f"restore_prefix={ARTIFACT_PREFIX}-{expected['base_key']}-\n")
        stream.write(f"builder_image={BUILD_PLATFORM['builder_image']}\n")


def main(argv: Sequence[str] | None = None) -> int:
    repository: Final = Path(__file__).resolve().parents[3]
    parser: Final = argparse.ArgumentParser()
    commands: Final = parser.add_subparsers(dest="command", required=True)
    fingerprint_command: Final = commands.add_parser("fingerprint")
    fingerprint_command.add_argument("--github-output", type=Path)
    manifest_command: Final = commands.add_parser("write-manifest")
    manifest_command.add_argument("--directory", type=Path, required=True)
    manifest_command.add_argument("--restored-key")
    manifest_command.add_argument("--gateway", action="store_true")
    commands.add_parser("install")
    arguments: Final[Arguments] = cast(Arguments, parser.parse_args(argv))
    if arguments.command == "fingerprint":
        expected: Final = fingerprint(repository)
        if arguments.github_output is None:
            sys.stdout.write(json.dumps(expected, sort_keys=True) + "\n")
        else:
            _write_github_outputs(arguments.github_output, expected)
    elif arguments.command == "write-manifest":
        write_artifact_manifest(arguments.directory, repository, arguments.restored_key, arguments.gateway)
    else:
        result: Final = ensure_rust_bridge(repository)
        sys.stdout.write(f"Rust bridge ready from {result}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
