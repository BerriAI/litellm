import email
import os
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


ROOT: Final = Path(__file__).resolve().parents[2]
PACKAGE: Final = "litellm/packaging/litellm-runtime"


@pytest.fixture
def distribution_directory() -> Path:
    directory: Final = os.environ.get("CORE_DISTRIBUTION_DIR")
    if directory is None:
        pytest.skip("CORE_DISTRIBUTION_DIR is supplied by the installed-distribution CI job")
    return Path(directory)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    source: Final = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "--quiet", str(source)], check=True)
    paths: Final = subprocess.check_output(
        ["git", "ls-files", "-z", "litellm/rust", PACKAGE, "LICENSE", "model_prices_and_context_window.json"],
        cwd=ROOT,
        text=True,
    )
    for name in paths.rstrip("\0").split("\0"):
        target: Final = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    subprocess.run(["git", "add", "litellm/rust/crates"], cwd=source, check=True)
    return source


def build_source_archive(source: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "build", "--sdist", "--python", sys.executable],
        cwd=source / PACKAGE,
        capture_output=True,
        text=True,
        check=False,
    )


def test_runtime_source_build_rejects_a_stale_lockfile(source: Path) -> None:
    lock: Final = source / "litellm/rust/Cargo.lock"
    lock.write_text(lock.read_text().replace('name = "litellm-python-bridge"', 'name = "removed-bridge"'))
    result: Final = build_source_archive(source)
    assert result.returncode != 0 and "--locked" in result.stderr, result.stderr


def reorder_build_system_keys(manifest: str) -> str:
    backend: Final = 'build-backend = "build_backend"\n'
    assert backend in manifest
    return manifest.replace(backend, "").replace("[tool.maturin]", backend + "\n[tool.maturin]")


def append_table(manifest: str) -> str:
    return manifest + '\n[project.urls]\nRepository = "https://github.com/BerriAI/litellm"\n'


@pytest.mark.parametrize("edit", [reorder_build_system_keys, append_table])
def test_runtime_source_build_rejects_a_manifest_it_cannot_rewrite(source: Path, edit: Callable[[str], str]) -> None:
    manifest: Final = source / PACKAGE / "pyproject.toml"
    manifest.write_text(edit(manifest.read_text()))
    result: Final = build_source_archive(source)
    assert result.returncode != 0 and "source archive manifest" in result.stderr, result.stderr


def test_runtime_source_archive_embeds_the_release_its_metadata_reports(source: Path) -> None:
    manifest: Final = source / PACKAGE / "pyproject.toml"
    current: Final = tomllib.loads(manifest.read_text())["project"]["version"]
    manifest.write_text(manifest.read_text().replace(f'version = "{current}"', f'version = "{current}-rc.1"', 1))
    result: Final = build_source_archive(source)
    assert result.returncode == 0, result.stderr
    (sdist,) = (source / PACKAGE / "dist").glob("*.tar.gz")
    root: Final = sdist.name.removesuffix(".tar.gz")
    with tarfile.open(sdist) as archive:
        info: Final = archive.extractfile(f"{root}/PKG-INFO")
        release: Final = archive.extractfile(f"{root}/litellm_runtime/_release.py")
        assert info is not None and release is not None
        reported: Final = email.message_from_bytes(info.read())["Version"]
        assert release.read().decode() == f"version = {reported!r}\n"


def test_runtime_source_build_preserves_locked_workspace(tmp_path: Path) -> None:
    subprocess.run(
        ["uv", "build", "--sdist", "--python", sys.executable, "--out-dir", str(tmp_path)],
        cwd=ROOT / PACKAGE,
        check=True,
    )
    (sdist,) = tmp_path.glob("litellm_runtime-*.tar.gz")
    with tarfile.open(sdist) as archive:
        archive.extractall(tmp_path, filter="data")
    source: Final = tmp_path / sdist.name.removesuffix(".tar.gz")
    for archived, tracked in (
        ("LICENSE", "LICENSE"),
        ("model_prices_and_context_window.json", "model_prices_and_context_window.json"),
        ("litellm/rust/Cargo.lock", "litellm/rust/Cargo.lock"),
        ("rust-toolchain.toml", "litellm/rust/rust-toolchain.toml"),
        (".cargo/config.toml", "litellm/rust/.cargo/config.toml"),
    ):
        assert (source / archived).read_bytes() == (ROOT / tracked).read_bytes()
    subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=source / "litellm/rust",
        stdout=subprocess.DEVNULL,
        check=True,
    )


def test_runtime_installs_without_sdk_and_embeds_current_catalog(tmp_path: Path, distribution_directory: Path) -> None:
    dist: Final = distribution_directory
    version: Final = tomllib.loads((ROOT / PACKAGE / "pyproject.toml").read_text())["project"]["version"]
    (wheel,) = dist.glob("litellm_runtime-*.whl")
    (sdist,) = dist.glob("litellm_runtime-*.tar.gz")
    with tarfile.open(sdist) as archive:
        info: Final = archive.extractfile(f"litellm_runtime-{version}/PKG-INFO")
        assert info is not None
        assert email.message_from_bytes(info.read())["Version"] == version
    with zipfile.ZipFile(wheel) as package:
        metadata: Final = email.message_from_bytes(package.read(f"litellm_runtime-{version}.dist-info/METADATA"))
        assert metadata["Name"] == "litellm-runtime"
        assert metadata["Version"] == version
        assert not metadata.get_all("Requires-Dist")
    env: Final = tmp_path / "runtime"
    subprocess.run(["uv", "venv", "--python", sys.executable, str(env)], check=True)
    python: Final = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(["uv", "pip", "install", "--python", str(python), str(wheel)], check=True)
    probe: Final = """
import importlib.util
import sys
from litellm_runtime import _rust

assert importlib.util.find_spec("litellm") is None
sys.stdout.buffer.write(_rust.bundled_model_cost_map())
"""
    catalog: Final = subprocess.check_output([str(python), "-I", "-c", probe], cwd=tmp_path)
    assert catalog == (ROOT / "model_prices_and_context_window.json").read_bytes()


@pytest.mark.parametrize(
    ("archived", "tracked"),
    [
        ("rust-toolchain.toml", "litellm/rust/rust-toolchain.toml"),
        (".cargo/config.toml", "litellm/rust/.cargo/config.toml"),
        ("model_prices_and_context_window.json", "model_prices_and_context_window.json"),
    ],
)
def test_runtime_sdist_preserves_native_build_configuration(
    distribution_directory: Path, archived: str, tracked: str
) -> None:
    sdists: Final = tuple(distribution_directory.glob("litellm_runtime-*.tar.gz"))
    assert len(sdists) == 1
    with tarfile.open(sdists[0]) as archive:
        name: Final = f"{sdists[0].name.removesuffix('.tar.gz')}/{archived}"
        assert name in archive.getnames(), f"Runtime source distribution is missing {archived}"
        content: Final = archive.extractfile(name)
        assert content is not None
        assert content.read() == (ROOT / tracked).read_bytes()
