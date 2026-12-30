from typing import Final

import pytest
from packaging.requirements import Requirement

from litellm._version import UNKNOWN, MetadataRelease, Release, WheelRelease
from litellm.rust_bridge.runtime_release import (
    NoRuntime,
    OtherRelease,
    SameRelease,
    UnknownSdkRelease,
    UnverifiedRuntime,
    Verdict,
    judge,
    refusal,
)

SDK: Final = "1.115.1"
WHEEL: Final = WheelRelease(SDK)
EDITABLE: Final = MetadataRelease(SDK)


@pytest.mark.parametrize(
    ("sdk", "runtime", "verdict"),
    [
        pytest.param(WHEEL, WHEEL, SameRelease(), id="matching wheels"),
        pytest.param(WHEEL, EDITABLE, UnverifiedRuntime(), id="metadata alone cannot verify a runtime"),
        pytest.param(EDITABLE, WHEEL, SameRelease(), id="editable SDK with runtime wheel"),
        pytest.param(EDITABLE, EDITABLE, SameRelease(), id="both editable"),
        pytest.param(WHEEL, WheelRelease("1.115.0"), OtherRelease("1.115.0"), id="older runtime"),
        pytest.param(WHEEL, WheelRelease("1.116.0"), OtherRelease("1.116.0"), id="newer runtime"),
        pytest.param(WHEEL, WheelRelease(f"{SDK}+local.1"), OtherRelease(f"{SDK}+local.1"), id="local build"),
        pytest.param(WHEEL, WheelRelease(f"{SDK}rc1"), OtherRelease(f"{SDK}rc1"), id="prerelease"),
        pytest.param(WHEEL, None, NoRuntime(), id="no runtime"),
        pytest.param(None, None, NoRuntime(), id="no runtime and an unknown SDK version"),
        pytest.param(None, WheelRelease("1.115.0"), UnknownSdkRelease(), id="source SDK with runtime wheel"),
        pytest.param(None, EDITABLE, UnknownSdkRelease(), id="source SDK with editable runtime"),
    ],
)
def test_the_sdk_accepts_only_the_runtime_released_at_its_own_version(
    sdk: Release | None, runtime: Release | None, verdict: Verdict
) -> None:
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
