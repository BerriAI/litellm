from collections.abc import Sequence
from functools import cache
from types import MappingProxyType
from typing import Annotated, Final

from pydantic import BeforeValidator, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger


def _bytearray_to_none(entry: object) -> object:
    return None if isinstance(entry, bytearray) else entry


_ALLOWLIST: Final = TypeAdapter(tuple[Annotated[str, BeforeValidator(_bytearray_to_none)], ...])


_MALFORMED_WARNINGS: Final = MappingProxyType(
    {
        "public_routes": "general_settings.public_routes must be a list of route strings, so %s makes no route public",
        "allowed_routes": "general_settings.allowed_routes must be a list of route strings, so %s allows no route",
        "allowed_ips": "general_settings.allowed_ips must be a list of strings, so %s admits no client",
    }
)


@cache
def _warn_matches_nothing(setting: str, configured: str) -> None:
    known: Final = _MALFORMED_WARNINGS.get(setting)
    if known is not None:
        verbose_proxy_logger.warning(known, configured)
        return
    verbose_proxy_logger.warning(
        "general_settings.%s must be a list of strings, so %s matches nothing", setting, configured
    )


def _is_collection(configured: object) -> bool:
    return isinstance(configured, (Sequence, set, frozenset)) and not isinstance(configured, (str, bytes, bytearray))


def _string_list(configured: object) -> tuple[str, ...] | None:
    if not _is_collection(configured):
        return None
    try:
        return _ALLOWLIST.validate_python(configured)
    except ValidationError:
        return None


def configured_allowlist(setting: str, configured: object) -> tuple[str, ...]:
    entries: Final = _string_list(configured)
    if entries is not None:
        return entries
    if configured is not None and configured != "":
        _warn_matches_nothing(setting, repr(configured))
    return ()
