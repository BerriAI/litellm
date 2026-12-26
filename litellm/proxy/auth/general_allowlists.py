from functools import cache
from typing import Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger

_ALLOWLIST: Final = TypeAdapter(tuple[str, ...])


@cache
def _warn_malformed(setting: str) -> None:
    verbose_proxy_logger.warning(
        "general_settings.%s is not a list of strings, so it admits nothing. Write it as a list, e.g. %s: [...]",
        setting,
        setting,
    )


def configured_allowlist(setting: str, configured: object) -> tuple[str, ...]:
    try:
        return _ALLOWLIST.validate_python(configured)
    except ValidationError:
        _warn_malformed(setting)
        return ()
