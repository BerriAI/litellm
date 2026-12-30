"""Settings from ``litellm_settings.meteroid_params``, falling back to ``METEROID_*`` environment variables."""

import os
import re
from typing import Final, get_args

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.integrations.custom_logger import CallbackSettingsError
from litellm.litellm_core_utils.env_utils import get_env_float_in_range, get_env_int_in_range
from litellm.secret_managers.main import get_secret_str, str_to_bool
from litellm.types.integrations.meteroid import (
    DEFAULT_API_BASE,
    DEFAULT_CUSTOMER_SOURCES,
    DEFAULT_EVENT_CODE,
    MAX_CALLS_PER_REQUEST,
    AccessCheck,
    BalanceCheck,
    CustomerSource,
    FeatureCheck,
    MeteroidInitParams,
    MeteroidSettings,
)

_ENV_REFERENCE_PREFIX: Final = "os.environ/"
_CUSTOMER_SOURCES: Final = TypeAdapter(tuple[CustomerSource, ...])
_CURRENCY: Final = re.compile(r"[A-Z]{3}")
_ACCESS_CHECK_VALUES: Final = "off, balance, balance:<currency> or feature:<feature code>"


def configured_params() -> MeteroidInitParams:
    """A value of the wrong type or an unknown key stops the proxy at startup: ignored, a misspelled
    ``access_check`` would leave calls unchecked."""
    configured: Final = litellm.meteroid_params
    if configured is None:
        return MeteroidInitParams()
    try:
        return MeteroidInitParams.model_validate(configured)
    except ValidationError as error:
        # Without the inputs: a misspelled key's value can be the API key.
        problems: Final = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or 'value'}: {problem['msg']}"
            for problem in error.errors(include_input=False, include_url=False)
        )
        raise CallbackSettingsError(f"Meteroid: wrong meteroid_params, {problems}") from error


def _secret(configured: str | None, env_var: str) -> str | None:
    """A configured value or ``os.environ/NAME`` reference, else the environment variable."""
    if configured is not None:
        resolved: Final = get_secret_str(configured)
        if resolved:
            return resolved
        if not configured.startswith(_ENV_REFERENCE_PREFIX):
            return configured
    return get_secret_str(env_var)


def _customer_sources(configured: tuple[CustomerSource, ...] | None) -> tuple[CustomerSource, ...]:
    if configured:
        return configured
    raw: Final = os.getenv("METEROID_CUSTOMER_FROM")
    if not raw:
        return DEFAULT_CUSTOMER_SOURCES
    names: Final = tuple(name.strip() for name in raw.split(",") if name.strip())
    unknown: Final = tuple(name for name in names if name not in get_args(CustomerSource))
    if unknown:
        # Dropped, a typo would bill whoever the remaining sources name.
        raise CallbackSettingsError(
            f"Meteroid: METEROID_CUSTOMER_FROM names unknown sources {', '.join(unknown)}, "
            f"not one of {', '.join(get_args(CustomerSource))}"
        )
    return _CUSTOMER_SOURCES.validate_python(names) or DEFAULT_CUSTOMER_SOURCES


def _flag(configured: bool | None, env_var: str, default: bool) -> bool:
    if configured is not None:
        return configured
    parsed: Final = str_to_bool(os.getenv(env_var))
    return default if parsed is None else parsed


def parse_access_check(raw: str | None) -> AccessCheck:
    """``off``, ``balance``, ``balance:EUR`` or ``feature:<code>``. Anything else stops the proxy at startup."""
    value: Final = (raw or "off").strip()
    kind, _, argument = value.partition(":")
    match kind.strip().lower(), argument.strip():
        case "off", "":
            return None
        case "balance", "":
            return BalanceCheck()
        case "balance", currency if _CURRENCY.fullmatch(currency.upper()):
            return BalanceCheck(currency=currency.upper())
        case "feature", feature if feature:
            return FeatureCheck(feature=feature)
        case _:
            raise CallbackSettingsError(f"Meteroid: METEROID_ACCESS_CHECK={value} is not one of {_ACCESS_CHECK_VALUES}")


def resolve_settings(params: MeteroidInitParams) -> MeteroidSettings:
    api_key: Final = _secret(params.api_key, "METEROID_API_KEY")
    if not api_key:
        raise CallbackSettingsError(
            "Meteroid logging requires an API key. Set METEROID_API_KEY, "
            "or litellm_settings.meteroid_params.api_key in config.yaml"
        )
    return MeteroidSettings(
        api_key=api_key,
        api_base=_secret(params.api_base, "METEROID_API_BASE") or DEFAULT_API_BASE,
        event_code=params.event_code or os.getenv("METEROID_EVENT_CODE") or DEFAULT_EVENT_CODE,
        customer_sources=_customer_sources(params.customer_from),
        batch_size=params.batch_size or get_env_int_in_range("METEROID_BATCH_SIZE", 100, 1, MAX_CALLS_PER_REQUEST),
        flush_interval=params.flush_interval or get_env_float_in_range("METEROID_FLUSH_INTERVAL", 5.0, 0.1, 3600.0),
        access_check=parse_access_check(params.access_check or os.getenv("METEROID_ACCESS_CHECK")),
        access_timeout=params.access_timeout or get_env_float_in_range("METEROID_ACCESS_TIMEOUT", 1.0, 0.01, 30.0),
        access_fail_open=_flag(params.access_fail_open, "METEROID_ACCESS_FAIL_OPEN", False),
    )
