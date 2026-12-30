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
    releases_recorded_beside,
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


def _folder_recording(tmp_path: Path, name: str, package: str, *releases: str) -> Path:
    folder: Final = tmp_path / name
    for release in releases:
        record = folder / f"{package}-{release}.dist-info"
        record.mkdir(parents=True)
        (record / "METADATA").write_text(
            f"Metadata-Version: 2.4\nName: {package.replace('_', '-')}\nVersion: {release}\n"
        )
    return folder / package


@pytest.mark.parametrize(
    ("sdk_records", "runtime_records", "found_sdk", "found_runtime", "verdict"),
    [
        pytest.param(("1.115.1", "1.117.0"), ("1.117.0",), "1.115.1", "1.117.0", SameRelease(), id="old SDK record"),
        pytest.param(
            ("1.117.0", "1.118.0"),
            ("1.117.0", "1.118.0"),
            "1.117.0",
            "1.118.0",
            SameRelease(),
            id="old SDK and runtime records",
        ),
        pytest.param(("1.115.1",), ("1.117.0",), "1.115.1", "1.117.0", OtherRelease("1.117.0"), id="no shared release"),
        pytest.param((), ("1.117.0",), "1.115.1", "1.117.0", OtherRelease("1.117.0"), id="SDK recorded elsewhere"),
    ],
)
def test_an_upgrade_that_leaves_old_install_records_in_the_folder_still_loads_its_runtime(
    tmp_path: Path,
    sdk_records: tuple[str, ...],
    runtime_records: tuple[str, ...],
    found_sdk: str,
    found_runtime: str,
    verdict: Verdict,
) -> None:
    sdk: Final = releases_recorded_beside(_folder_recording(tmp_path, "sdk", "litellm", *sdk_records), "litellm")
    runtime: Final = releases_recorded_beside(
        _folder_recording(tmp_path, "runtime", "litellm_runtime", *runtime_records), "litellm-runtime"
    )

    assert judge(found_sdk, found_runtime, sdk, runtime) == verdict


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
