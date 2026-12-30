import hashlib
from base64 import urlsafe_b64encode
from pathlib import Path
from typing import Final

import pytest
from packaging.requirements import Requirement

from litellm._version import UNKNOWN
from litellm.rust_bridge.runtime_release import (
    NoRuntime,
    OtherRelease,
    SameRelease,
    UnknownSdkRelease,
    Verdict,
    judge,
    refusal,
    release_on_disk,
)

SDK: Final = "1.115.1"


@pytest.mark.parametrize(
    ("sdk", "runtime", "verdict"),
    [
        pytest.param(SDK, SDK, SameRelease(), id="same release"),
        pytest.param(SDK, "1.115.0", OtherRelease("1.115.0"), id="older runtime"),
        pytest.param(SDK, "1.116.0", OtherRelease("1.116.0"), id="newer runtime"),
        pytest.param(SDK, f"{SDK}+local.1", OtherRelease(f"{SDK}+local.1"), id="local build of the same version"),
        pytest.param(SDK, f"{SDK}rc1", OtherRelease(f"{SDK}rc1"), id="prerelease of the same version"),
        pytest.param(SDK, None, NoRuntime(), id="no runtime"),
        pytest.param(UNKNOWN, None, NoRuntime(), id="no runtime and an unknown SDK version"),
        pytest.param(UNKNOWN, "1.115.0", UnknownSdkRelease(), id="unknown SDK version"),
    ],
)
def test_the_sdk_accepts_only_the_runtime_released_at_its_own_version(
    sdk: str, runtime: str | None, verdict: Verdict
) -> None:
    assert judge(sdk, runtime) == verdict


@pytest.mark.parametrize(
    ("sdk", "importable", "verdict"),
    [
        pytest.param(UNKNOWN, True, UnknownSdkRelease(), id="no install records and a runtime on the path"),
        pytest.param(UNKNOWN, False, NoRuntime(), id="no install records and no runtime"),
        pytest.param(SDK, True, NoRuntime(), id="a recorded SDK and an unrecorded runtime"),
    ],
)
def test_a_bundle_stripped_of_install_records_loads_the_runtime_it_carries(
    sdk: str, importable: bool, verdict: Verdict
) -> None:
    assert judge(sdk, None, runtime_importable=importable) == verdict


def _sha256(content: str) -> str:
    return urlsafe_b64encode(hashlib.sha256(content.encode()).digest()).rstrip(b"=").decode()


def _folder(tmp_path: Path, name: str, package: str, on_disk: str | None, *recorded: str) -> Path:
    folder: Final = tmp_path / name
    for release in recorded:
        record = folder / f"{package}-{release}.dist-info"
        record.mkdir(parents=True)
        (record / "METADATA").write_text(
            f"Metadata-Version: 2.4\nName: {package.replace('_', '-')}\nVersion: {release}\n"
        )
        (record / "RECORD").write_text(
            f"{package}/__init__.py,sha256={_sha256('')},0\n"
            f"{package}/code.py,sha256={_sha256(release)},{len(release)}\n"
            f"{package}-{release}.dist-info/METADATA,sha256={_sha256(release)},1\n"
        )
    (folder / package).mkdir(parents=True)
    (folder / package / "__init__.py").write_text("")
    if on_disk is not None:
        (folder / package / "code.py").write_text(on_disk)
    return folder / package


@pytest.mark.parametrize(
    ("on_disk", "recorded", "release"),
    [
        pytest.param("1.117.0", ("1.117.0",), "1.117.0", id="one record"),
        pytest.param("1.117.0", ("1.115.1", "1.117.0"), "1.117.0", id="upgraded over an older release"),
        pytest.param("1.115.1", ("1.115.1", "1.117.0"), "1.115.1", id="downgraded over a newer release"),
        pytest.param("1.116.0", ("1.115.1", "1.117.0"), None, id="files match neither record"),
        pytest.param(None, ("1.115.1", "1.117.0"), None, id="recorded file missing"),
        pytest.param("1.117.0", (), None, id="no record"),
    ],
)
def test_the_release_on_disk_is_the_record_whose_files_are_in_the_folder(
    tmp_path: Path, on_disk: str | None, recorded: tuple[str, ...], release: str | None
) -> None:
    assert release_on_disk(_folder(tmp_path, "sdk", "litellm", on_disk, *recorded), "litellm") == release


def test_the_release_on_disk_is_found_when_older_records_list_each_of_its_files(tmp_path: Path) -> None:
    folder: Final = tmp_path / "sdk"
    files: Final = {"1.115.0": ("a0", "b0"), "1.116.0": ("a1", "b0"), "1.117.0": ("a1", "b1")}
    for release, (a, b) in files.items():
        record = folder / f"litellm-{release}.dist-info"
        record.mkdir(parents=True)
        (record / "METADATA").write_text(f"Metadata-Version: 2.4\nName: litellm\nVersion: {release}\n")
        (record / "RECORD").write_text(
            f"litellm/a.py,sha256={_sha256(a)},2\nlitellm/b.py,sha256={_sha256(b)},2\n"
            f"litellm-{release}.dist-info/METADATA,sha256={_sha256(release)},1\n"
        )
    (folder / "litellm").mkdir()
    (folder / "litellm" / "a.py").write_text("a1")
    (folder / "litellm" / "b.py").write_text("b0")

    assert release_on_disk(folder / "litellm", "litellm") == "1.116.0"


@pytest.mark.parametrize(
    ("sdk_recorded", "runtime_on_disk", "runtime_recorded", "verdict"),
    [
        pytest.param(("1.115.1", "1.117.0"), "1.117.0", ("1.117.0",), SameRelease(), id="old SDK record"),
        pytest.param(
            ("1.115.1", "1.117.0"), "1.117.0", ("1.115.1", "1.117.0"), SameRelease(), id="old SDK and runtime records"
        ),
        pytest.param(
            ("1.117.0",), "1.118.0", ("1.117.0", "1.118.0"), OtherRelease("1.118.0"), id="only the runtime upgraded"
        ),
        pytest.param(
            ("1.115.1", "1.117.0"), "1.115.1", ("1.115.1",), OtherRelease("1.115.1"), id="only the SDK upgraded"
        ),
    ],
)
def test_an_upgrade_that_leaves_old_install_records_compares_the_releases_on_disk(
    tmp_path: Path,
    sdk_recorded: tuple[str, ...],
    runtime_on_disk: str,
    runtime_recorded: tuple[str, ...],
    verdict: Verdict,
) -> None:
    sdk: Final = release_on_disk(_folder(tmp_path, "sdk", "litellm", "1.117.0", *sdk_recorded), "litellm")
    runtime: Final = release_on_disk(
        _folder(tmp_path, "runtime", "litellm_runtime", runtime_on_disk, *runtime_recorded), "litellm-runtime"
    )

    assert sdk is not None
    assert judge(sdk, runtime) == verdict


@pytest.mark.parametrize("verdict", [SameRelease(), UnknownSdkRelease()])
def test_an_accepted_runtime_loads_without_an_error(verdict: Verdict) -> None:
    assert refusal(SDK, verdict) is None


@pytest.mark.parametrize(
    ("verdict", "problem"),
    [
        pytest.param(NoRuntime(), "Missing LiteLLM runtime", id="no runtime"),
        pytest.param(OtherRelease("1.115.0"), "Incompatible litellm-runtime 1.115.0", id="other release"),
    ],
)
def test_a_refused_runtime_is_an_import_error_with_the_command_that_installs_the_sdk_release(
    verdict: Verdict, problem: str
) -> None:
    error: Final = refusal(SDK, verdict)

    assert isinstance(error, ImportError)
    assert problem in str(error)
    command: Final = str(error).split("'")[1]
    assert Requirement(command.removeprefix("python -m pip install ")) == Requirement(f"litellm-runtime==={SDK}")


def test_a_missing_runtime_under_an_unknown_sdk_version_points_at_the_locked_sync() -> None:
    error: Final = refusal(UNKNOWN, NoRuntime())

    assert isinstance(error, ImportError)
    assert "uv sync --frozen" in str(error)
