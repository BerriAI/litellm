from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Final, TypeAlias

from typing_extensions import assert_never

from litellm._version import UNKNOWN, WHEEL_VERSION
from litellm._version import version as sdk_version


@dataclass(frozen=True, slots=True)
class SameRelease:
    pass


@dataclass(frozen=True, slots=True)
class UnknownSdkRelease:
    pass


@dataclass(frozen=True, slots=True)
class NoRuntime:
    pass


@dataclass(frozen=True, slots=True)
class OtherRelease:
    runtime: str


Verdict: TypeAlias = SameRelease | UnknownSdkRelease | NoRuntime | OtherRelease


def _installed_runtime() -> str | None:
    try:
        return version("litellm-runtime")
    except PackageNotFoundError:
        return None


def check_runtime(runtime_wheel: str | None) -> ImportError | None:
    use_metadata: Final = WHEEL_VERSION is None and runtime_wheel is None
    runtime: Final = _installed_runtime() if use_metadata else runtime_wheel
    return refusal(sdk_version, judge(sdk_version, runtime))


def judge(sdk: str, runtime: str | None) -> Verdict:
    if runtime is None:
        return NoRuntime()
    if sdk == UNKNOWN:
        return UnknownSdkRelease()
    if runtime == sdk:
        return SameRelease()
    return OtherRelease(runtime)


def repair(sdk: str) -> str:
    return "uv sync --frozen" if sdk == UNKNOWN else f"python -m pip install litellm-runtime==={sdk}"


def refusal(sdk: str, verdict: Verdict) -> ImportError | None:
    match verdict:
        case SameRelease() | UnknownSdkRelease():
            return None
        case NoRuntime():
            return ImportError(f"Missing LiteLLM runtime. Run '{repair(sdk)}'.")
        case OtherRelease(runtime):
            return ImportError(f"Incompatible litellm-runtime {runtime}. Run '{repair(sdk)}'.")
        case _:
            assert_never(verdict)
