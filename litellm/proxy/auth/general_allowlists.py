from collections.abc import Sequence
from functools import cache
from typing import Annotated, Final

from pydantic import BeforeValidator, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger


def _bytearray_to_none(entry: object) -> object:
    return None if isinstance(entry, bytearray) else entry


_ALLOWLIST: Final = TypeAdapter(tuple[Annotated[str, BeforeValidator(_bytearray_to_none)], ...])


@cache
def _warn_matches_nothing(setting: str, configured: str) -> None:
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
    if not configured:
        return ()
    entries: Final = _string_list(configured)
    if entries is None:
        _warn_matches_nothing(setting, repr(configured))
        return ()
    return entries
