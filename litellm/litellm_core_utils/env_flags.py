import logging
from collections.abc import Mapping, Sequence
from typing import Final

from pydantic import TypeAdapter, ValidationError

_LAX_BOOL: Final = TypeAdapter(bool)


def lax_bool(value: object) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    try:
        return _LAX_BOOL.validate_python(value.strip() if isinstance(value, str) else value)
    except ValidationError:
        return None


DROP_PARAMS_ENV_VAR: Final = "LITELLM_DROP_PARAMS"


def env_flag(environ: Mapping[str, str], name: str, logger: logging.Logger) -> bool:
    configured: Final = environ.get(name, "").strip()
    if configured == "":
        return False
    normalized: Final = lax_bool(configured)
    if normalized is None:
        logger.warning("%s=%r is not a flag value, treating it as on. Set it to true or false", name, configured)
        return True
    return normalized


def drop_params_env_flag(environ: Mapping[str, str], logger: logging.Logger) -> bool:
    return env_flag(environ, DROP_PARAMS_ENV_VAR, logger)


def as_object_list(value: object) -> Sequence[object] | None:
    return value if isinstance(value, list) else None
