from typing import Final

import pytest
from packaging.requirements import Requirement

from litellm._version import UNKNOWN
from litellm.rust_bridge.runtime_release import (
    NoRuntime,
    OtherRelease,
    SameRelease,
    UnknownRuntimeRelease,
    UnknownSdkRelease,
    Verdict,
    judge,
    judge_again,
    refusal,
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
    ("refused", "importable", "sdk_beside", "runtime_beside", "verdict"),
    [
        pytest.param(NoRuntime(), True, frozenset(), frozenset(), UnknownRuntimeRelease(), id="runtime copied in without metadata"),
        pytest.param(NoRuntime(), False, frozenset({SDK}), frozenset(), NoRuntime(), id="no runtime module"),
        pytest.param(
            OtherRelease(SDK),
            True,
            frozenset({"1.110.0", SDK}),
            frozenset({SDK}),
            SameRelease(),
            id="metadata of an older SDK left beside the installed one",
        ),
        pytest.param(
            OtherRelease("1.110.0"),
            True,
            frozenset({SDK}),
            frozenset({"1.110.0", SDK}),
            SameRelease(),
            id="metadata of an older runtime left beside the installed one",
        ),
        pytest.param(
            OtherRelease("1.110.0"),
            True,
            frozenset({SDK}),
            frozenset({"1.110.0"}),
            OtherRelease("1.110.0"),
            id="other release with no leftover metadata",
        ),
        pytest.param(
            OtherRelease("1.110.0"),
            True,
            frozenset({"1.110.0", SDK}),
            frozenset({"1.110.0"}),
            OtherRelease("1.110.0"),
            id="SDK upgraded without its runtime, with the older SDK metadata left behind",
        ),
        pytest.param(
            OtherRelease(f"{SDK}+local.1"),
            True,
            frozenset({SDK}),
            frozenset({SDK, f"{SDK}+local.1"}),
            OtherRelease(f"{SDK}+local.1"),
            id="local build of the same version beside the release",
        ),
        pytest.param(
            OtherRelease("not a version"),
            True,
            frozenset({SDK}),
            frozenset({SDK, "not a version"}),
            OtherRelease("not a version"),
            id="unreadable version beside the release",
        ),
    ],
)
def test_a_refused_runtime_still_loads_when_the_metadata_is_gone_or_an_upgrade_left_older_metadata_behind(
    refused: NoRuntime | OtherRelease,
    importable: bool,
    sdk_beside: frozenset[str],
    runtime_beside: frozenset[str],
    verdict: Verdict,
) -> None:
    assert judge_again(refused, importable=importable, sdk_beside=sdk_beside, runtime_beside=runtime_beside) == verdict


@pytest.mark.parametrize("verdict", [SameRelease(), UnknownSdkRelease(), UnknownRuntimeRelease()])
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
