from types import ModuleType
from typing import Final

import pytest

from litellm._version import UNKNOWN
from litellm.rust_bridge.runtime_release import checked_runtime

SDK: Final = "1.115.1"


class Runtime(ModuleType):
    __version__: str

    def __init__(self, version: str) -> None:
        super().__init__("_rust")
        self.__version__ = version


@pytest.mark.parametrize("sdk", [SDK, UNKNOWN])
def test_the_bridge_exposes_the_checked_module_itself(sdk: str) -> None:
    runtime: Final = Runtime(SDK)
    assert checked_runtime(sdk, runtime) is runtime


@pytest.mark.parametrize(
    "version",
    [
        pytest.param("1.115.0", id="older runtime"),
        pytest.param("1.116.0", id="newer runtime"),
        pytest.param(f"{SDK}+local.1", id="local build"),
        pytest.param(f"{SDK}rc1", id="prerelease"),
    ],
)
def test_a_mismatch_names_the_loaded_version_and_reinstalls_the_required_release(version: str) -> None:
    error: Final = checked_runtime(SDK, Runtime(version))

    assert isinstance(error, ImportError)
    assert f"Incompatible litellm-runtime {version}." in str(error)
    assert f"python -m pip install --force-reinstall litellm-runtime==={SDK}" in str(error)


@pytest.mark.parametrize("sdk", [SDK, UNKNOWN])
@pytest.mark.parametrize(
    ("runtime", "problem"),
    [
        (None, "Missing LiteLLM runtime"),
        (ModuleType("_rust"), "no embedded version"),
        (Runtime(""), "no embedded version"),
    ],
)
def test_missing_and_unversioned_runtimes_require_repair(sdk: str, runtime: ModuleType | None, problem: str) -> None:
    error: Final = checked_runtime(sdk, runtime)

    assert isinstance(error, ImportError)
    assert problem in str(error)
    command: Final = "uv sync --frozen" if sdk == UNKNOWN else f"pip install --force-reinstall litellm-runtime==={sdk}"
    assert command in str(error)
