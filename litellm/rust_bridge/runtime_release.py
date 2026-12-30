import hashlib
from base64 import urlsafe_b64encode
from dataclasses import dataclass
from importlib.metadata import Distribution, distributions
from pathlib import Path
from typing import Final, TypeAlias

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


def _files_only_in(record: Distribution, others: frozenset[tuple[str, str]]) -> tuple[tuple[Path, str], ...]:
    return tuple(
        sorted(
            (Path(str(record.locate_file(file))), file.hash.value)
            for file in record.files or []
            if file.hash is not None
            and file.hash.mode == "sha256"
            and not file.parts[0].endswith(".dist-info")
            and (str(file), file.hash.value) not in others
        )
    )


def _listed(record: Distribution) -> frozenset[tuple[str, str]]:
    return frozenset((str(file), file.hash.value) for file in record.files or [] if file.hash is not None)


def _on_disk(file: Path, sha256: str) -> bool:
    if not file.is_file():
        return False
    return urlsafe_b64encode(hashlib.sha256(file.read_bytes()).digest()).rstrip(b"=").decode() == sha256


def _is_on_disk_rather_than(record: Distribution, other: Distribution) -> bool:
    own: Final = _files_only_in(record, _listed(other))
    if own:
        return _on_disk(*own[0])
    theirs: Final = _files_only_in(other, _listed(record))
    return bool(theirs) and not _on_disk(*theirs[0])


def _is_the_release_on_disk(record: Distribution, records: tuple[Distribution, ...]) -> bool:
    return all(_is_on_disk_rather_than(record, other) for other in records if other is not record)


def release_on_disk(package: Path, name: str) -> str | None:
    records: Final = tuple(distributions(name=name, path=[str(package.parent)]))
    if len(records) == 1:
        return records[0].version
    return next((record.version for record in records if _is_the_release_on_disk(record, records)), None)


def judge(sdk: str, runtime: str | None, runtime_importable: bool = False) -> Verdict:
    if runtime is None:
        return UnknownSdkRelease() if sdk == UNKNOWN and runtime_importable else NoRuntime()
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
