from dataclasses import dataclass
from importlib.metadata import distributions
from pathlib import Path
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


def releases_recorded_beside(package: Path, name: str) -> frozenset[str]:
    return frozenset(found.version for found in distributions(name=name, path=[str(package.parent)]))


def judge(
    sdk: str,
    runtime: str | None,
    sdk_records: frozenset[str] = frozenset(),
    runtime_records: frozenset[str] = frozenset(),
    runtime_importable: bool = False,
) -> Verdict:
    if runtime is None:
        return UnknownSdkRelease() if sdk == UNKNOWN and runtime_importable else NoRuntime()
    if sdk == UNKNOWN:
        return UnknownSdkRelease()
    if runtime == sdk or not sdk_records.isdisjoint(runtime_records):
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
