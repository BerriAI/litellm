import importlib.metadata
from dataclasses import dataclass
from typing import Final, TypeAlias

from litellm._release import version as _wheel_version


@dataclass(frozen=True, slots=True)
class WheelRelease:
    version: str


@dataclass(frozen=True, slots=True)
class MetadataRelease:
    version: str


Release: TypeAlias = WheelRelease | MetadataRelease


def installed_release(distribution: str) -> MetadataRelease | None:
    try:
        value: Final = importlib.metadata.version(distribution)
    except Exception:
        return None
    return MetadataRelease(value) if value else None


_legacy: Final = installed_release("litellm")
_core: Final = installed_release("litellm-core")

if _legacy is not None and _core is not None:
    raise RuntimeError(
        "litellm and litellm-core are both installed and share the litellm namespace. "
        "Install them in separate environments."
    )

UNKNOWN: Final = "unknown"

release: Final = WheelRelease(_wheel_version) if _wheel_version is not None else _legacy or _core
version = release.version if release is not None else UNKNOWN
