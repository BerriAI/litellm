"""Migration naming and checksum rules, which live in LiteLLM's Rust migration engine."""

from collections.abc import Iterable


def newer_than_build(bundled: Iterable[str], finished: Iterable[str]) -> tuple[str, ...]:
    from litellm.rust_bridge import _native

    return tuple(_native.migration_newer_than_build(tuple(bundled), tuple(finished)))


__all__ = [
    "newer_than_build",
]
