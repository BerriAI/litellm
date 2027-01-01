import sys
from importlib import import_module
from modulefinder import ModuleFinder
from pathlib import Path
from typing import Final
from unittest.mock import patch

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import NormalizedName, canonicalize_name
from packaging.version import Version

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
PYPROJECT: Final = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())
LOCK: Final = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
OPTIONAL_DEPENDENCIES: Final = PYPROJECT["project"]["optional-dependencies"]
AIOHTTP_POOL_POISONING_RANGE: Final = SpecifierSet(">=3.14.0,<3.14.2")
AIOHTTP_POOL_POISONING_RELEASES: Final = ("3.14.0", "3.14.1")
AIOHTTP_POOL_POISONING_SOURCE: Final = "aio-libs/aiohttp#12953, fixed in aiohttp 3.14.2"
ANYIO_STRANDED_LOCK_WAITER_FIX: Final = Version("4.14.0")
ANYIO_STRANDED_LOCK_WAITER_SOURCE: Final = "agronholm/anyio#1145, fixed in anyio 4.14.0 released 2026-06-15"
PROTOBUF_PURE_PYTHON_RECURSION_FIX: Final = Version("6.31.1")
PROTOBUF_PURE_PYTHON_RECURSION_SOURCE: Final = (
    "CVE-2025-4565, unbounded recursion in the pure-Python backend, fixed in protobuf 6.31.1"
)
GRPCIO_STATUS_REQUIRING_PATCHED_PROTOBUF: Final = Version("1.74.0")
GRPCIO_STATUS_PROTOBUF_SOURCE: Final = (
    "grpcio-status 1.74.0 requires protobuf>=6.31.1. 1.71.2 requires protobuf<6.0dev and held the lock on 5.29.6"
)
CLI_RUNTIME_DEPENDENCIES: Final = frozenset({"rich", "pyyaml", "requests"})
PROXY_INSTALL_PLATFORMS: Final = (
    ("linux", "Linux", "posix"),
    ("darwin", "Darwin", "posix"),
    ("win32", "Windows", "nt"),
)
PROXY_SERVER_ONLY_DEPENDENCIES: Final = frozenset(
    {
        "fastapi",
        "uvicorn",
        "gunicorn",
        "granian",
        "starlette",
        "boto3",
        "polars",
        "soundfile",
        "mcp",
        "cryptography",
        "apscheduler",
        "rq",
        "litellm-enterprise",
        "litellm-proxy-extras",
    }
)


def _locked_package(name: str) -> dict[str, object]:
    return next(package for package in LOCK["package"] if canonicalize_name(package["name"]) == name)


def _requirement_names(requirements: list[str]) -> frozenset[NormalizedName]:
    return frozenset(canonicalize_name(Requirement(requirement).name) for requirement in requirements)


def _requirements_named(requirements: list[str], name: str) -> tuple[Requirement, ...]:
    wanted: Final = canonicalize_name(name)
    return tuple(
        requirement
        for requirement in (Requirement(raw) for raw in requirements)
        if canonicalize_name(requirement.name) == wanted
    )


def _proxy_requirements_installed_on(
    sys_platform: str, platform_system: str, os_name: str
) -> frozenset[NormalizedName]:
    environment: Final = {
        "sys_platform": sys_platform,
        "platform_system": platform_system,
        "os_name": os_name,
        "extra": "proxy",
    }
    return frozenset(
        canonicalize_name(requirement.name)
        for requirement in map(Requirement, OPTIONAL_DEPENDENCIES["proxy"])
        if requirement.marker is None or requirement.marker.evaluate(environment)
    )


def test_importing_litellm_reports_the_declared_release_version() -> None:
    import litellm

    assert litellm._version.version == PYPROJECT["project"]["version"]


def test_runtime_repair_excludes_incompatible_local_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm._version import version

    local: Final = f"{Version(version).public}+local.1"
    runtime: Final = tmp_path / "litellm_runtime"
    runtime.mkdir()
    (runtime / "__init__.py").touch()
    (runtime / "_rust.py").write_text(f"__version__ = {local!r}\n")
    dist: Final = tmp_path / f"litellm_runtime-{version}.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(f"Metadata-Version: 2.4\nName: litellm-runtime\nVersion: {version}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with patch.dict(sys.modules):
        for module in ("litellm_runtime", "litellm_runtime._rust", "litellm.rust_bridge", "litellm.rust_bridge._rust"):
            sys.modules.pop(module, None)
        with pytest.raises(ImportError, match="Incompatible litellm-runtime") as error:
            import_module("litellm.rust_bridge")
        assert "litellm.rust_bridge._rust" not in sys.modules
    assert local in str(error.value)
    repair: Final = Requirement(str(error.value).split("pip install --force-reinstall ", 1)[1].split("'", 1)[0])
    assert repair.name == "litellm-runtime"
    assert version in repair.specifier
    assert local not in repair.specifier


def test_a_bundler_scanning_source_imports_collects_the_native_runtime() -> None:
    import litellm.rust_bridge as bridge

    native: Final = Path(bridge._rust.__file__)
    finder: Final = ModuleFinder(path=[str(native.parents[1])], excludes=["litellm"])
    finder.load_package(bridge.__name__, str(Path(bridge.__file__).parent))

    collected: Final = finder.modules.get(bridge._rust.__name__)
    assert collected is not None and Path(collected.__file__) == native


def test_gateway_binary_package_ships_at_the_litellm_release_version() -> None:
    manifest: Final = tomllib.loads((PROJECT_ROOT / "litellm/packaging/litellm-proxy/pyproject.toml").read_text())

    assert manifest["project"]["version"] == PYPROJECT["project"]["version"]
    assert _locked_package("litellm-proxy")["version"] == PYPROJECT["project"]["version"]


def test_native_runtime_ships_at_the_litellm_release_version() -> None:
    manifest: Final = tomllib.loads((PROJECT_ROOT / "litellm/packaging/litellm-runtime/pyproject.toml").read_text())
    version: Final = PYPROJECT["project"]["version"]
    assert manifest["project"]["version"] == version
    assert _locked_package("litellm-runtime")["version"] == version


@pytest.mark.parametrize("manifest", ["pyproject.toml", "litellm/packaging/litellm-core/pyproject.toml"])
def test_sdk_requires_its_own_runtime_release(manifest: str) -> None:
    project: Final = tomllib.loads((PROJECT_ROOT / manifest).read_text())["project"]
    requirements: Final = tuple(
        req for req in map(Requirement, project["dependencies"]) if canonicalize_name(req.name) == "litellm-runtime"
    )
    assert project["version"] == PYPROJECT["project"]["version"]
    assert requirements == (Requirement(f"litellm-runtime=={project['version']}"),)


def test_every_declared_extra_is_locked_with_its_requirements() -> None:
    declared: Final = {
        canonicalize_name(extra): _requirement_names(requirements)
        for extra, requirements in OPTIONAL_DEPENDENCIES.items()
    }
    locked: Final = _locked_package("litellm")
    locked_extras: Final = {
        canonicalize_name(extra): frozenset(canonicalize_name(entry["name"]) for entry in entries)
        for extra, entries in locked["optional-dependencies"].items()
    }
    provided: Final = frozenset(canonicalize_name(extra) for extra in locked["metadata"]["provides-extras"])
    assert declared
    assert all(declared.values())
    assert frozenset(declared) == provided
    assert declared == locked_extras


def test_cli_extra_is_a_thin_client_install() -> None:
    cli: Final = _requirement_names(OPTIONAL_DEPENDENCIES["cli"])
    assert CLI_RUNTIME_DEPENDENCIES - cli == frozenset()
    assert cli & PROXY_SERVER_ONLY_DEPENDENCIES == frozenset()


@pytest.mark.parametrize(("sys_platform", "platform_system", "os_name"), PROXY_INSTALL_PLATFORMS)
def test_proxy_extra_installs_tzdata_beside_its_scheduler_on_every_platform(
    sys_platform: str, platform_system: str, os_name: str
) -> None:
    installed: Final = _proxy_requirements_installed_on(sys_platform, platform_system, os_name)
    assert canonicalize_name("apscheduler") in installed
    assert canonicalize_name("tzdata") in installed


def test_declared_aiohttp_floor_excludes_pool_poisoning_releases() -> None:
    declared: Final = tuple(
        Requirement(requirement)
        for requirement in PYPROJECT["project"]["dependencies"]
        if canonicalize_name(Requirement(requirement).name) == "aiohttp"
    )
    assert len(declared) == 1
    assert (
        tuple(release for release in AIOHTTP_POOL_POISONING_RELEASES if declared[0].specifier.contains(release)) == ()
    ), AIOHTTP_POOL_POISONING_SOURCE


def test_locked_aiohttp_version_is_not_pool_poisoning() -> None:
    locked: Final = _locked_package("aiohttp")["version"]
    assert isinstance(locked, str)
    assert not AIOHTTP_POOL_POISONING_RANGE.contains(locked), AIOHTTP_POOL_POISONING_SOURCE


def test_declared_anyio_floor_is_at_or_above_stranded_lock_waiter_fix() -> None:
    declared: Final = tuple(
        Requirement(requirement)
        for requirement in PYPROJECT["project"]["dependencies"]
        if canonicalize_name(Requirement(requirement).name) == "anyio"
    )
    assert len(declared) == 1, ANYIO_STRANDED_LOCK_WAITER_SOURCE
    assert declared[0].marker is None, ANYIO_STRANDED_LOCK_WAITER_SOURCE
    assert any(
        specifier.operator == ">=" and Version(specifier.version) >= ANYIO_STRANDED_LOCK_WAITER_FIX
        for specifier in declared[0].specifier
    ), ANYIO_STRANDED_LOCK_WAITER_SOURCE


def test_locked_protobuf_is_past_the_pure_python_recursion_fix() -> None:
    locked: Final = _locked_package("protobuf")["version"]
    assert isinstance(locked, str)
    assert Version(locked) >= PROTOBUF_PURE_PYTHON_RECURSION_FIX, PROTOBUF_PURE_PYTHON_RECURSION_SOURCE


def test_grpcio_status_pin_requires_protobuf_past_the_pure_python_recursion_fix() -> None:
    declared: Final = (
        *_requirements_named(OPTIONAL_DEPENDENCIES["grpc"], "grpcio-status"),
        *_requirements_named(OPTIONAL_DEPENDENCIES["proxy-runtime"], "grpcio-status"),
    )
    assert len(declared) == 2, GRPCIO_STATUS_PROTOBUF_SOURCE
    assert all(
        any(
            specifier.operator == "==" and Version(specifier.version) >= GRPCIO_STATUS_REQUIRING_PATCHED_PROTOBUF
            for specifier in requirement.specifier
        )
        for requirement in declared
    ), GRPCIO_STATUS_PROTOBUF_SOURCE


def test_locked_grpcio_status_requires_protobuf_past_the_pure_python_recursion_fix() -> None:
    locked: Final = _locked_package("grpcio-status")["version"]
    assert isinstance(locked, str)
    assert Version(locked) >= GRPCIO_STATUS_REQUIRING_PATCHED_PROTOBUF, GRPCIO_STATUS_PROTOBUF_SOURCE


def test_ci_group_uses_google_genai_instead_of_the_protobuf_5_sdk() -> None:
    ci_names: Final = _requirement_names(PYPROJECT["dependency-groups"]["ci"])
    assert canonicalize_name("google-genai") in ci_names
    assert canonicalize_name("google-generativeai") not in ci_names, PROTOBUF_PURE_PYTHON_RECURSION_SOURCE


def test_semantic_cache_supported_redisvl_range_matches_the_declared_proxy_extra() -> None:
    from litellm.caching.redis_semantic_cache import SUPPORTED_REDISVL_VERSIONS

    declared: Final = tuple(
        Requirement(requirement).specifier
        for requirement in OPTIONAL_DEPENDENCIES["extra_proxy"]
        if canonicalize_name(Requirement(requirement).name) == "redisvl"
    )
    assert declared == (SpecifierSet(SUPPORTED_REDISVL_VERSIONS),)
