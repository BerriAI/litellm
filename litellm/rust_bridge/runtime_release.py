from dataclasses import dataclass
from typing import TypeAlias

from typing_extensions import assert_never

from litellm._version import UNKNOWN, MetadataRelease, Release, WheelRelease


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


@dataclass(frozen=True, slots=True)
class UnverifiedRuntime:
    pass


Verdict: TypeAlias = SameRelease | UnknownSdkRelease | NoRuntime | UnverifiedRuntime | OtherRelease


def judge(sdk: Release | None, runtime: Release | None) -> Verdict:
    match sdk, runtime:
        case _, None:
            return NoRuntime()
        case None, _:
            return UnknownSdkRelease()
        case WheelRelease(), MetadataRelease():
            return UnverifiedRuntime()
        case _ if sdk.version == runtime.version:
            return SameRelease()
        case _:
            return OtherRelease(runtime.version)


def repair(sdk: str) -> str:
    return "uv sync --frozen" if sdk == UNKNOWN else f"python -m pip install litellm-runtime==={sdk}"


def refusal(sdk: str, verdict: Verdict) -> ImportError | None:
    match verdict:
        case SameRelease() | UnknownSdkRelease():
            return None
        case NoRuntime():
            return ImportError(f"Missing LiteLLM runtime. Run '{repair(sdk)}'.")
        case UnverifiedRuntime():
            return ImportError(
                "litellm-runtime has no embedded version. "
                f"Run 'python -m pip install --force-reinstall litellm-runtime==={sdk}'."
            )
        case OtherRelease(runtime):
            return ImportError(f"Incompatible litellm-runtime {runtime}. Run '{repair(sdk)}'.")
        case _:
            assert_never(verdict)
