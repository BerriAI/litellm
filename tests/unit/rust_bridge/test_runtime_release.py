from typing import Final

import pytest
from packaging.requirements import Requirement

from litellm._version import MetadataRelease, Release, WheelRelease
from litellm.rust_bridge.runtime_release import refusal

SDK: Final = "1.115.1"
WHEEL: Final = WheelRelease(SDK)
EDITABLE: Final = MetadataRelease(SDK)


@pytest.mark.parametrize(
    ("sdk", "runtime"),
    [
        pytest.param(WHEEL, WHEEL, id="matching wheels"),
        pytest.param(EDITABLE, WHEEL, id="editable SDK with runtime wheel"),
        pytest.param(EDITABLE, EDITABLE, id="both editable"),
        pytest.param(None, WheelRelease("1.115.0"), id="source SDK with runtime wheel"),
        pytest.param(None, EDITABLE, id="source SDK with editable runtime"),
    ],
)
def test_an_accepted_runtime_loads_without_an_error(sdk: Release | None, runtime: Release) -> None:
    assert refusal(sdk, runtime) is None


@pytest.mark.parametrize("sdk", [WHEEL, EDITABLE], ids=["wheel SDK", "editable SDK"])
@pytest.mark.parametrize(
    ("runtime", "problem"),
    [
        pytest.param(None, "Missing LiteLLM runtime", id="no runtime"),
        *(
            pytest.param(WheelRelease(version), f"Incompatible litellm-runtime {version}.", id=name)
            for name, version in (
                ("older runtime", "1.115.0"),
                ("newer runtime", "1.116.0"),
                ("local build", f"{SDK}+local.1"),
                ("prerelease", f"{SDK}rc1"),
            )
        ),
    ],
)
def test_a_refused_runtime_is_an_import_error_with_the_command_that_installs_the_sdk_release(
    sdk: Release, runtime: Release | None, problem: str
) -> None:
    error: Final = refusal(sdk, runtime)

    assert isinstance(error, ImportError)
    assert problem in str(error)
    command: Final = str(error).split("'")[1]
    assert Requirement(command.removeprefix("python -m pip install ")) == Requirement(f"litellm-runtime==={SDK}")


@pytest.mark.parametrize("recorded", [SDK, "1.115.0"], ids=["matching record", "other record"])
def test_a_wheel_sdk_reinstalls_a_runtime_known_only_by_its_install_record(recorded: str) -> None:
    error: Final = refusal(WHEEL, MetadataRelease(recorded))

    assert isinstance(error, ImportError)
    assert f"python -m pip install --force-reinstall litellm-runtime==={SDK}" in str(error)


def test_a_missing_runtime_under_an_unknown_sdk_version_points_at_the_locked_sync() -> None:
    error: Final = refusal(None, None)

    assert isinstance(error, ImportError)
    assert "uv sync --frozen" in str(error)
