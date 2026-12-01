"""Migration naming and checksum rules, which live in LiteLLM's Rust migration engine."""

from collections.abc import Iterable
from typing import Final

LEGACY_BASELINE: Final = "0_init"


def pending_names(bundled: Iterable[str], finished: Iterable[str]) -> tuple[str, ...]:
    from litellm.rust_bridge import _native

    return tuple(_native.migration_pending_names(tuple(bundled), tuple(finished)))


def unrecognized_history(bundled: Iterable[str], active: Iterable[str]) -> tuple[str, ...]:
    from litellm.rust_bridge import _native

    return tuple(_native.migration_unrecognized_history(tuple(bundled), tuple(active)))


def newer_than_build(bundled: Iterable[str], finished: Iterable[str]) -> tuple[str, ...]:
    from litellm.rust_bridge import _native

    return tuple(_native.migration_newer_than_build(tuple(bundled), tuple(finished)))


def matches_migration_checksum(name: str, source: bytes, checksum: str) -> bool:
    from litellm.rust_bridge import _native

    return _native.migration_accepts_checksum(name, source, checksum)


__all__ = [
    "LEGACY_BASELINE",
    "matches_migration_checksum",
    "newer_than_build",
    "pending_names",
    "unrecognized_history",
]
