from dataclasses import dataclass
from typing import Final, TypeAlias

from packaging.version import InvalidVersion, Version
from typing_extensions import assert_never

from litellm._version import UNKNOWN


@dataclass(frozen=True, slots=True)
class SameRelease:
    pass


@dataclass(frozen=True, slots=True)
class UnknownSdkRelease:
    pass


@dataclass(frozen=True, slots=True)
class UnknownRuntimeRelease:
    pass


@dataclass(frozen=True, slots=True)
class NoRuntime:
    pass


@dataclass(frozen=True, slots=True)
class OtherRelease:
    runtime: str


Verdict: TypeAlias = SameRelease | UnknownSdkRelease | UnknownRuntimeRelease | NoRuntime | OtherRelease


def judge(sdk: str, runtime: str | None) -> Verdict:
    if runtime is None:
        return NoRuntime()
    if sdk == UNKNOWN:
        return UnknownSdkRelease()
    if runtime == sdk:
        return SameRelease()
    return OtherRelease(runtime)


def _newest(releases: frozenset[str]) -> str | None:
    try:
        return max(releases, key=Version, default=None)
    except InvalidVersion:
        return None


def judge_again(
    refused: NoRuntime | OtherRelease, *, importable: bool, sdk_beside: frozenset[str], runtime_beside: frozenset[str]
) -> Verdict:
    match refused:
        case NoRuntime():
            return UnknownRuntimeRelease() if importable else refused
        case OtherRelease():
            newest_sdk: Final = _newest(sdk_beside)
            return SameRelease() if newest_sdk is not None and newest_sdk == _newest(runtime_beside) else refused
        case _:
            assert_never(refused)


def repair(sdk: str) -> str:
    return "uv sync --frozen" if sdk == UNKNOWN else f"python -m pip install litellm-runtime==={sdk}"


def refusal(sdk: str, verdict: Verdict) -> ImportError | None:
    match verdict:
        case SameRelease() | UnknownSdkRelease() | UnknownRuntimeRelease():
            return None
        case NoRuntime():
            return ImportError(f"Missing LiteLLM runtime. Run '{repair(sdk)}'.")
        case OtherRelease(runtime):
            return ImportError(f"Incompatible litellm-runtime {runtime}. Run '{repair(sdk)}'.")
        case _:
            assert_never(verdict)
