import email
import importlib.util
import zipfile
from pathlib import Path
from typing import Final

import pytest
from packaging.requirements import Requirement

ROOT: Final = Path(__file__).resolve().parents[2]
SPEC: Final = importlib.util.spec_from_file_location(
    "build_thin_distribution", ROOT / "litellm/scripts/build_thin_distribution.py"
)
assert SPEC is not None and SPEC.loader is not None
BUILD: Final = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BUILD)

VERSION: Final = "9.8.7"
SHARED: Final = {"litellm/__init__.py": b"sdk", "litellm/llms/bedrock/chat.py": b"bedrock"}
LITELLM_ONLY: Final = {"litellm/proxy/proxy_cli.py": b"cli", "litellm/proxy/_experimental/out/index.html": b"ui"}
LITELLM_METADATA: Final = (
    "Metadata-Version: 2.4\n"
    "Name: litellm\n"
    f"Version: {VERSION}\n"
    "Requires-Dist: httpx>=0.28.0\n"
    "Requires-Dist: boto3>=1.43.117\n"
    "Requires-Dist: tiktoken>=0.8.0; python_version < '3.14'\n"
    "Requires-Dist: fastapi>=0.120.1; extra == 'proxy'\n"
    "Provides-Extra: proxy\n"
    "\n"
    "The long description\n"
)


def _wheel(directory: Path, name: str, files: dict[str, bytes], metadata: str, native: bytes | None) -> Path:
    tag: Final = "py3-none-any" if native is None else "cp310-abi3-manylinux_2_28_x86_64"
    path: Final = directory / f"{name}-{VERSION}-{tag}.whl"
    dist_info: Final = f"{name}-{VERSION}.dist-info"
    with zipfile.ZipFile(path, "w") as wheel:
        for filename, content in files.items():
            wheel.writestr(filename, content)
        if native is not None:
            wheel.writestr("litellm/rust_bridge/_rust.abi3.so", native)
        wheel.writestr(f"{dist_info}/METADATA", metadata)
        wheel.writestr(f"{dist_info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n")
        wheel.writestr(f"{dist_info}/entry_points.txt", "[console_scripts]\nlitellm=litellm:run_server\n")
        wheel.writestr(f"{dist_info}/RECORD", "")
    return path


@pytest.fixture
def wheels(tmp_path: Path) -> tuple[Path, Path]:
    core_metadata: Final = f"Metadata-Version: 2.4\nName: litellm-core\nVersion: {VERSION}\n\n"
    return (
        _wheel(tmp_path, "litellm", {**SHARED, **LITELLM_ONLY}, LITELLM_METADATA, b"one build of the bridge"),
        _wheel(tmp_path, "litellm_core", SHARED, core_metadata, b"another build of the bridge"),
    )


def test_thin_wheel_ships_only_what_core_lacks_and_requires_core_with_every_provider(
    tmp_path: Path, wheels: tuple[Path, Path]
) -> None:
    thin: Final = BUILD.build_thin_wheel(*wheels, tmp_path / "out")

    assert thin.name == f"litellm-{VERSION}-py3-none-any.whl"
    with zipfile.ZipFile(thin) as wheel:
        names: Final = set(wheel.namelist())
        dist_info: Final = f"litellm-{VERSION}.dist-info"
        assert {name for name in names if not name.startswith(dist_info)} == set(LITELLM_ONLY)
        assert wheel.read(f"{dist_info}/entry_points.txt") == b"[console_scripts]\nlitellm=litellm:run_server\n"
        metadata: Final = email.message_from_bytes(wheel.read(f"{dist_info}/METADATA"))
        requirements: Final = [Requirement(value) for value in metadata.get_all("Requires-Dist", ())]
        assert [str(requirement) for requirement in requirements if requirement.marker is None] == [
            f"litellm-core[all]=={VERSION}"
        ]
        assert [requirement.name for requirement in requirements if requirement.marker is not None] == ["fastapi"]
        assert metadata.get_all("Provides-Extra") == ["proxy"]
        assert metadata.get_payload() == "The long description\n"
        tags: Final = email.message_from_bytes(wheel.read(f"{dist_info}/WHEEL"))
        assert tags.get_all("Tag") == ["py3-none-any"]
        assert tags["Root-Is-Purelib"] == "false", "the files must land beside litellm-core, which installs to platlib"
        recorded: Final = {
            line.split(",")[0]: line.split(",")[1:] for line in wheel.read(f"{dist_info}/RECORD").decode().splitlines()
        }
        assert set(recorded) == names
        assert all(
            fields == BUILD._record_line(name, wheel.read(name)).split(",")[1:]
            for name, fields in recorded.items()
            if name != f"{dist_info}/RECORD"
        )


def test_thin_wheel_is_refused_when_the_core_wheel_is_another_version(
    tmp_path: Path, wheels: tuple[Path, Path]
) -> None:
    other: Final = wheels[1].rename(tmp_path / wheels[1].name.replace(VERSION, "9.8.8"))
    with pytest.raises(SystemExit, match="is not the litellm-core wheel of"):
        BUILD.build_thin_wheel(wheels[0], other, tmp_path / "out")


def test_thin_wheel_is_refused_when_a_shared_file_differs_between_the_wheels(tmp_path: Path) -> None:
    full: Final = _wheel(tmp_path, "litellm", {**SHARED, **LITELLM_ONLY}, LITELLM_METADATA, None)
    core: Final = _wheel(
        tmp_path, "litellm_core", {**SHARED, "litellm/__init__.py": b"another tree"}, "Name: litellm-core\n\n", None
    )
    with pytest.raises(SystemExit, match=r"litellm/__init__\.py differs between the wheels"):
        BUILD.build_thin_wheel(full, core, tmp_path / "out")


def test_thin_wheel_keeps_its_platform_tag_when_it_still_ships_a_native_file(tmp_path: Path) -> None:
    full: Final = _wheel(tmp_path, "litellm", SHARED, LITELLM_METADATA, b"bridge")
    core: Final = _wheel(tmp_path, "litellm_core", SHARED, "Name: litellm-core\n\n", None)
    thin: Final = BUILD.build_thin_wheel(full, core, tmp_path / "out")
    assert thin.name == full.name
    with zipfile.ZipFile(thin) as wheel:
        assert "Tag: cp310-abi3-manylinux_2_28_x86_64" in wheel.read(f"litellm-{VERSION}.dist-info/WHEEL").decode()
