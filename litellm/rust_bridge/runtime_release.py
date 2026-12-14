from dataclasses import dataclass
from typing import TypeAlias

from typing_extensions import assert_never

from litellm._version import UNKNOWN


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
