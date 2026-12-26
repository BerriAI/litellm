"""Which secrets a service's key may be read from."""

from collections.abc import Sequence


def ref_allowed(ref: str, prefixes: Sequence[str]) -> bool:
    return any(prefix and ref.startswith(prefix) for prefix in prefixes)
