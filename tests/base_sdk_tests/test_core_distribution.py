import email
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Final

import pytest
from packaging.requirements import Requirement

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


ROOT: Final = Path(__file__).resolve().parents[2]
PACKAGING: Final = ROOT / "litellm/packaging"
BUILD_SPEC: Final = importlib.util.spec_from_file_location("staging", PACKAGING / "staging.py")
assert BUILD_SPEC is not None and BUILD_SPEC.loader is not None
BUILD: Final = importlib.util.module_from_spec(BUILD_SPEC)
BUILD_SPEC.loader.exec_module(BUILD)
SOURCES: Final = BUILD.SOURCES
stage_standalone_distribution: Final = BUILD.stage_standalone_distribution
STOCK_BACKENDS: Final = {"litellm-core": "uv_build", "litellm-proxy": "maturin"}


@pytest.fixture
def source_repository(tmp_path: Path) -> Path:
    source: Final = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    return source


@pytest.mark.parametrize("package", ["litellm-core", "litellm-proxy"])
def test_staging_stamps_release_version_without_modifying_sources(
    tmp_path: Path, source_repository: Path, package: str
) -> None:
    source: Final = source_repository
    for name in dict.fromkeys((*SOURCES, *BUILD.NATIVE_SOURCES)):
        path: Final = source / name
        if name == "litellm":
            path.mkdir()
            (path / "__init__.py").write_text("shared litellm")
        elif name == "litellm/rust":
            path.mkdir()
            (path / "Cargo.toml").write_text("shared rust")
            for configuration in ("rust-toolchain.toml", ".cargo/config.toml"):
                target: Final = path / configuration
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / "litellm" / "rust" / configuration).read_bytes())
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"shared {name}")
    for name in BUILD.PROXY_SOURCES:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(f"shared {name}")
    (source / "pyproject.toml").write_text('[project]\nname = "litellm"\nversion = "9.8.7rc1"\n')
    manifest: Final = source / "litellm" / "packaging" / package / "pyproject.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((ROOT / "litellm" / "packaging" / package / "pyproject.toml").read_bytes())
    original: Final = manifest.read_bytes()
    stage: Final = tmp_path / "stage"
    stage_standalone_distribution(source, stage, package=package)
    staged_project: Final = tomllib.loads((stage / "pyproject.toml").read_text())
    assert staged_project["project"]["name"] == package
    assert staged_project["project"]["version"] == "9.8.7rc1"
    checkout_build: Final = tomllib.loads(original.decode())["build-system"]
    assert checkout_build["backend-path"] == ["."]
    assert staged_project["build-system"] == {
        "requires": checkout_build["requires"],
        "build-backend": STOCK_BACKENDS[package],
    }, "The source archive must build without the checkout's build backend"
    if package == "litellm-proxy":
        assert staged_project["tool"]["maturin"]["targets"] == [{"name": "litellm-gateway", "kind": "bin"}]
        assert not (stage / "litellm" / "__init__.py").exists()
        assert all((stage / name).read_bytes() == (source / name).read_bytes() for name in BUILD.PROXY_SOURCES)
        assert all(
            (stage / name).exists()
            for name in (
                "litellm/rust",
                "litellm/rust/.cargo/config.toml",
                "litellm/rust/rust-toolchain.toml",
                "model_prices_and_context_window.json",
            )
        )
    assert manifest.read_bytes() == original
    assert (source / "pyproject.toml").read_text() == '[project]\nname = "litellm"\nversion = "9.8.7rc1"\n'
    expected: Final = SOURCES if package == "litellm-core" else BUILD.NATIVE_SOURCES
    assert all(
        (stage / name).read_bytes() == (source / name).read_bytes() for name in expected if (source / name).is_file()
    )
    if package == "litellm-core":
        assert "litellm-runtime==9.8.7rc1" in staged_project["project"]["dependencies"]
        assert (stage / "litellm" / "__init__.py").read_text() == "shared litellm"
        assert not (stage / "litellm/rust").exists()
    else:
        assert (stage / "litellm/rust/Cargo.toml").read_text() == "shared rust"


def test_gateway_staging_refuses_manifest_without_in_tree_rust_path(tmp_path: Path, source_repository: Path) -> None:
    source: Final = source_repository
    for name in dict.fromkeys((*SOURCES, *BUILD.NATIVE_SOURCES)):
        path: Final = source / name
        if name == "litellm":
            path.mkdir()
        elif name == "litellm/rust":
            path.mkdir()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"shared {name}")
    (source / "pyproject.toml").write_text('[project]\nname = "litellm"\nversion = "9.8.7"\n')
    manifest: Final = source / "litellm" / "packaging" / "litellm-proxy" / "pyproject.toml"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        (ROOT / "litellm" / "packaging" / "litellm-proxy" / "pyproject.toml")
        .read_text()
        .replace("../../rust/", "../../missing-rust/")
    )
    with pytest.raises(SystemExit, match="no longer points at"):
        stage_standalone_distribution(source, tmp_path / "stage", package="litellm-proxy")


@pytest.mark.parametrize("package", ["litellm-core", "litellm-proxy"])
def test_staging_refuses_manifest_whose_backend_it_cannot_replace(
    tmp_path: Path, source_repository: Path, package: str
) -> None:
    (source_repository / "pyproject.toml").write_text('[project]\nname = "litellm"\nversion = "9.8.7"\n')
    for name in dict.fromkeys((*SOURCES, *BUILD.NATIVE_SOURCES)):
        path: Final = source_repository / name
        if name in ("litellm", "litellm/rust"):
            path.mkdir()
        else:
            path.write_text(f"shared {name}")
    manifest: Final = source_repository / "litellm" / "packaging" / package / "pyproject.toml"
    manifest.parent.mkdir(parents=True)
    checkout: Final = (PACKAGING / package / "pyproject.toml").read_text()
    manifest.write_text(checkout.replace('backend-path = ["."]\n', ""))
    assert manifest.read_text() != checkout
    with pytest.raises(SystemExit, match="must keep build-backend"):
        stage_standalone_distribution(source_repository, tmp_path / "stage", package=package)


@pytest.fixture(scope="module")
def distribution_directory() -> Path:
    directory: Final = os.environ.get("CORE_DISTRIBUTION_DIR")
    if directory is None:
        pytest.skip("CORE_DISTRIBUTION_DIR is supplied by the installed-distribution CI job")
    return Path(directory)


@pytest.fixture(scope="module")
def distributions(distribution_directory: Path) -> tuple[Path, Path]:
    wheels: Final = tuple(distribution_directory.glob("litellm_core-*.whl"))
    sdists: Final = tuple(distribution_directory.glob("litellm_core-*.tar.gz"))
    assert len(wheels) == len(sdists) == 1
    return wheels[0], sdists[0]


def test_core_wheel_metadata_and_resources(distributions: tuple[Path, Path]) -> None:
    with zipfile.ZipFile(distributions[0]) as wheel:
        names: Final = wheel.namelist()
        metadata: Final = email.message_from_bytes(
            wheel.read(next(n for n in names if n.endswith(".dist-info/METADATA")))
        )
        assert metadata["Name"] == "litellm-core"
        assert metadata["Version"] == tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        assert not metadata.get_all("Provides-Extra")
        assert not any(n.endswith(".dist-info/entry_points.txt") for n in names)
        requirements: Final = tomllib.loads((ROOT / "litellm/packaging/litellm-core/pyproject.toml").read_text())[
            "project"
        ]["dependencies"]
        for python_version in ("3.10", "3.11", "3.12", "3.13", "3.14"):
            environment: Final = {"python_version": python_version, "python_full_version": python_version + ".0"}
            assert {
                (requirement.name, requirement.specifier, frozenset(requirement.extras))
                for item in metadata.get_all("Requires-Dist", ())
                for requirement in (Requirement(item),)
                if requirement.marker is None or requirement.marker.evaluate(environment)
            } == {
                (requirement.name, requirement.specifier, frozenset(requirement.extras))
                for item in requirements
                for requirement in (Requirement(item),)
                if requirement.marker is None or requirement.marker.evaluate(environment)
            }
        assert "litellm/model_prices_and_context_window_backup.json" in names
        assert "litellm/router_strategy/complexity_router/fuse_presets.json" in names
        assert "litellm/proxy/proxy_cli.py" in names
        assert "litellm/rust_bridge/_rust.pyi" in names
        assert not any(n.startswith("litellm/proxy/_experimental/out/") for n in names)


def test_full_sdk_ships_the_dashboard_without_local_proxy_files(source_repository: Path, tmp_path: Path) -> None:
    for name in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        ".github/packaging/build_backend.py",
        ".github/packaging/cli_package.py",
    ):
        destination: Final = source_repository / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    export: Final = "litellm/proxy/_experimental/out/index.html"
    installed: Final = "litellm/proxy/_ui/index.html"
    private: Final = ("litellm/proxy/.env", "litellm/proxy/api_log.json", "litellm/proxy/config.yaml")
    for member in ("litellm/__init__.py", "litellm/cli/__init__.py", export, *private):
        path: Final = source_repository / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    subprocess.run(
        ["uv", "build", "--python", sys.executable, "--out-dir", str(tmp_path)], cwd=source_repository, check=True
    )
    (wheel,) = tmp_path.glob("*.whl")
    (sdist,) = tmp_path.glob("*.tar.gz")
    with zipfile.ZipFile(wheel) as package, tarfile.open(sdist) as archive:
        wheel_files: Final = set(package.namelist())
        sdist_files: Final = {name.partition("/")[2] for name in archive.getnames()}
        assert package.read(installed) == b"fixture"
    assert export not in wheel_files
    assert export in sdist_files
    for files in (wheel_files, sdist_files):
        assert files.isdisjoint(private), files.intersection(private)


@pytest.mark.parametrize("distribution", ["litellm", "litellm_core"])
def test_sdk_artifacts_exclude_local_configuration(distribution_directory: Path, distribution: str) -> None:
    (sdk_wheel,) = distribution_directory.glob(f"{distribution}-*.whl")
    (sdk_sdist,) = distribution_directory.glob(f"{distribution}-*.tar.gz")
    configurations: Final = (
        "litellm/proxy/_new_secret_config.yaml",
        "litellm/proxy/_new_new_secret_config.yaml",
        "litellm/proxy/_super_secret_config.yaml",
    )
    with zipfile.ZipFile(sdk_wheel) as wheel, tarfile.open(sdk_sdist) as archive:
        for name in configurations:
            assert name not in wheel.namelist(), f"{distribution} wheel contains ignored configuration {name}"
            assert not any(member.name.endswith(f"/{name}") for member in archive.getmembers())


@pytest.mark.parametrize(
    "relative_path",
    ["litellm/proxy/auth/public_key.pem", "litellm/litellm_core_utils/tokenizers/anthropic_tokenizer.json"],
)
def test_proxy_sdist_carries_the_files_the_gateway_embeds(tmp_path: Path, relative_path: str) -> None:
    subprocess.run(
        ["uv", "build", "--sdist", "--python", sys.executable, "--out-dir", str(tmp_path)],
        cwd=PACKAGING / "litellm-proxy",
        check=True,
    )
    sdist: Final = next(tmp_path.glob("litellm_proxy-*.tar.gz"))
    with tarfile.open(sdist) as archive:
        name: Final = f"{sdist.name.removesuffix('.tar.gz')}/{relative_path}"
        assert name in archive.getnames(), f"Proxy source distribution is missing {relative_path}"
        content: Final = archive.extractfile(name)
        assert content is not None
        assert content.read() == (ROOT / relative_path).read_bytes()


def test_core_sdist_rebuilds_without_repository(distributions: tuple[Path, Path], tmp_path: Path) -> None:
    with tarfile.open(distributions[1]) as archive:
        archive.extractall(tmp_path, filter="data")
    source: Final = next(tmp_path.glob("litellm_core-*"))
    assert not (source / "build_backend.py").exists(), "The source archive carries the checkout's build backend"
    assert tomllib.loads((source / "pyproject.toml").read_text())["project"]["name"] == "litellm-core"
    result: Final = subprocess.run(
        ["uv", "build", "--python", sys.executable, "--wheel", "--out-dir", str(tmp_path / "rebuilt")],
        cwd=source,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    rebuilt: Final = next((tmp_path / "rebuilt").glob("*.whl"))
    with zipfile.ZipFile(distributions[0]) as original, zipfile.ZipFile(rebuilt) as wheel:
        assert set(original.namelist()) == set(wheel.namelist())
        for name in original.namelist():
            if (name.startswith("litellm/") or name.endswith("/METADATA")) and not name.endswith((".so", ".pyd")):
                assert original.read(name) == wheel.read(name), name


def test_core_wheel_built_from_the_checkout_matches_the_one_built_from_the_sdist(
    distributions: tuple[Path, Path], tmp_path: Path
) -> None:
    subprocess.run(
        ["uv", "build", "--wheel", "--python", sys.executable, "--out-dir", str(tmp_path)],
        cwd=PACKAGING / "litellm-core",
        check=True,
    )
    (direct,) = tmp_path.glob("litellm_core-*.whl")
    with zipfile.ZipFile(distributions[0]) as from_sdist, zipfile.ZipFile(direct) as wheel:
        assert set(wheel.namelist()) == set(from_sdist.namelist())


def test_staging_copies_sources_without_build_artifacts(tmp_path: Path, source_repository: Path) -> None:
    source: Final = source_repository
    for name in SOURCES:
        (source / name).mkdir()
        (source / name / "shared.txt").write_text("source payload")
        (source / name / "stale.so").write_text("old native extension")
        (source / name / "__pycache__").mkdir()
        (source / name / "__pycache__/old.pyc").write_bytes(b"stale bytecode")
    (source / "pyproject.toml").write_text('[project]\nname = "litellm"\nversion = "1.2.3"\n')
    manifest: Final = source / "litellm/packaging/litellm-core/pyproject.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((ROOT / "litellm/packaging/litellm-core/pyproject.toml").read_bytes())
    stage: Final = tmp_path / "stage"
    stage_standalone_distribution(source, stage)
    assert all((stage / name / "shared.txt").read_text() == "source payload" for name in SOURCES)
    assert not tuple(stage.rglob("*.so"))
    assert not tuple(stage.rglob("*.pyc"))
    assert all((source / name / "stale.so").is_file() for name in SOURCES)


def test_staging_preserves_gitignore_rules(tmp_path: Path, source_repository: Path) -> None:
    source: Final = source_repository
    for name in SOURCES:
        (source / name).mkdir()
        (source / name / "shared.txt").write_text("shared payload")
    (source / "pyproject.toml").write_text('[project]\nname = "litellm"\nversion = "1.2.3"\n')
    manifest: Final = source / "litellm/packaging/litellm-core/pyproject.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((ROOT / "litellm/packaging/litellm-core/pyproject.toml").read_bytes())
    (source / ".gitignore").write_text("*.cfg\n!keep.cfg\nbuild-artifacts/\n")
    (source / "litellm/.gitignore").write_text(".env\n")
    (source / ".git/info/exclude").write_text("litellm/private-local.json\n")
    (source / "litellm/private-local.json").write_text("synthetic packaging canary")
    for name in ("tracked.cfg", "local secret.cfg", "keep.cfg", ".env"):
        (source / "litellm" / name).write_text("synthetic packaging canary")
    (source / "litellm/build-artifacts").mkdir()
    (source / "litellm/build-artifacts/local.txt").write_text("generated artifact")
    subprocess.run(["git", "add", "--force", "litellm/tracked.cfg"], cwd=source, check=True)
    stage: Final = tmp_path / "stage"
    stage_standalone_distribution(source, stage)
    assert (stage / "litellm/keep.cfg").read_text() == "synthetic packaging canary"
    assert (stage / "litellm/shared.txt").read_text() == "shared payload"
    assert not (stage / "litellm/tracked.cfg").exists()
    assert not (stage / "litellm/local secret.cfg").exists()
    assert not (stage / "litellm/.env").exists()
    assert not (stage / "litellm/private-local.json").exists()
    assert not (stage / "litellm/build-artifacts").exists()
    assert (source / "litellm/tracked.cfg").is_file()


def test_staging_rejects_missing_release_version(tmp_path: Path) -> None:
    manifest: Final = tmp_path / "litellm/packaging/litellm-core/pyproject.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((ROOT / "litellm/packaging/litellm-core/pyproject.toml").read_bytes())
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "litellm"\n')
    with pytest.raises(subprocess.CalledProcessError):
        stage_standalone_distribution(tmp_path, tmp_path / "stage")
    assert not (tmp_path / "stage").exists()


@pytest.mark.parametrize("distribution", ["litellm", "litellm_core"])
def test_python_distributions_are_universal_and_pin_the_built_runtime(
    distribution_directory: Path, distribution: str
) -> None:
    (runtime,) = distribution_directory.glob("litellm_runtime-*.whl")
    (wheel,) = distribution_directory.glob(f"{distribution}-*.whl")
    (sdist,) = distribution_directory.glob(f"{distribution}-*.tar.gz")
    assert wheel.name.endswith("-py3-none-any.whl")
    with zipfile.ZipFile(wheel) as package, tarfile.open(sdist) as archive:
        names: Final = package.namelist()
        assert "litellm/rust_bridge/_rust.pyi" in names
        assert not any(
            name.endswith((".so", ".pyd", "Cargo.toml", "Cargo.lock")) for name in (*names, *archive.getnames())
        )
        info: Final = archive.extractfile(f"{sdist.name.removesuffix('.tar.gz')}/PKG-INFO")
        assert info is not None
        wheel_metadata: Final = package.read(next(name for name in names if name.endswith(".dist-info/METADATA")))
        for payload in (info.read(), wheel_metadata):
            requirements: Final = email.message_from_bytes(payload).get_all("Requires-Dist", ())
            pins: Final = tuple(req for req in map(Requirement, requirements) if req.name == "litellm-runtime")
            assert pins == (Requirement(f"litellm-runtime=={runtime.name.split('-')[1]}"),)


@pytest.fixture(scope="module", params=["litellm", "litellm_core"])
def wheel_pair(
    distribution_directory: Path, request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, str, str]:
    distribution: Final[str] = request.param
    (sdk,) = distribution_directory.glob(f"{distribution}-*.whl")
    (runtime,) = distribution_directory.glob("litellm_runtime-*.whl")
    target: Final = tmp_path_factory.mktemp(distribution) / "bundle"
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--target", str(target), str(sdk), str(runtime)],
        check=True,
    )
    for name in (distribution, "litellm_runtime"):
        (record,) = target.glob(f"{name}-*.dist-info")
        record.rename(target.parent / record.name)
    return target, distribution, sdk.name.split("-")[1]


@pytest.mark.parametrize(
    ("sdk_record", "runtime_record"),
    [
        ("stale", "current"),
        ("current", "stale"),
        ("current", None),
        (None, "current"),
        (None, None),
    ],
)
def test_import_uses_the_wheel_pair_when_install_records_are_stale_or_absent(
    wheel_pair: tuple[Path, str, str], tmp_path: Path, sdk_record: str | None, runtime_record: str | None
) -> None:
    target, distribution, release = wheel_pair
    for name, record in ((distribution, sdk_record), ("litellm_runtime", runtime_record)):
        if record is None:
            continue
        version: Final = release if record == "current" else "0"
        info: Final = tmp_path / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name.replace('_', '-')}\nVersion: {version}\n")
    probe: Final = """
import sys
sys.path[:0] = sys.argv[1:]
import litellm
from litellm.rust_bridge import _rust
from litellm_runtime import _rust as native
assert _rust is native
assert native.__version__ == litellm._version.version
print(litellm._version.version)
"""
    command: Final = [sys.executable, "-ISB", "-c", probe, str(tmp_path), str(target)]
    assert subprocess.check_output(command, text=True).strip() == release


@pytest.mark.parametrize("incomplete", ["litellm", "litellm_runtime"])
def test_install_records_cannot_replace_a_missing_sdk_release_or_runtime_binary(
    wheel_pair: tuple[Path, str, str], tmp_path: Path, incomplete: str
) -> None:
    target, distribution, release = wheel_pair
    missing: Final = "_release.py" if incomplete == "litellm" else "_rust.*"
    shutil.copytree(target / incomplete, tmp_path / incomplete, ignore=shutil.ignore_patterns(missing))
    name: Final = distribution if incomplete == "litellm" else incomplete
    (record,) = target.parent.glob(f"{name}-*.dist-info")
    shutil.copytree(record, tmp_path / record.name)
    probe: Final = """
import sys
sys.path[:0] = sys.argv[1:]
try:
    import litellm
except ImportError as error:
    assert "litellm_runtime._rust" not in sys.modules
    print(error)
else:
    raise AssertionError("An incomplete wheel loaded the native runtime")
"""
    command: Final = [sys.executable, "-ISB", "-c", probe, str(tmp_path), str(target)]
    message: Final = subprocess.check_output(command, text=True).strip()
    if incomplete == "litellm":
        assert "litellm._release" in message
    else:
        assert "Missing LiteLLM runtime" in message
        assert f"python -m pip install --force-reinstall litellm-runtime==={release}" in message


def test_editable_sdk_pins_its_own_runtime_version(tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--target", str(tmp_path), "--no-deps", "-e", str(ROOT)],
        check=True,
    )
    (metadata,) = tmp_path.glob("litellm-*.dist-info/METADATA")
    project: Final = email.message_from_bytes(metadata.read_bytes())
    dependencies: Final = project.get_all("Requires-Dist", ())
    requirements: Final = tuple(req for req in map(Requirement, dependencies) if req.name == "litellm-runtime")
    assert requirements == (Requirement(f"litellm-runtime=={project['Version']}"),)
