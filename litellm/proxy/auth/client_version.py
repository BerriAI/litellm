import re
from typing import Final

from fastapi import status
from packaging.version import InvalidVersion, Version

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import ProxyErrorTypes, ProxyException

MIN_CLIENT_VERSIONS_SETTING: Final = "min_client_versions"

_TOKEN: Final = r"[!#$%&'*+.^_`|~0-9A-Za-z-]+"
_FIRST_PRODUCT: Final = re.compile(rf"\s*({_TOKEN})(?:/({_TOKEN}))?")


def _version(text: str | None) -> Version | None:
    if text is None:
        return None
    try:
        return Version(text)
    except InvalidVersion:
        return None


def _configured_version(configured_minimum: object) -> Version | None:
    match configured_minimum:
        case bool():
            return None
        case str():
            return _version(configured_minimum)
        case int() | float():
            return _version(str(configured_minimum))
        case _:
            return None


def _minimum_for(client: str, configured: object) -> Version | None:
    minimums: Final = as_str_mapping(configured)
    if minimums is None:
        verbose_proxy_logger.warning(
            "general_settings.%s must map client names to versions, so it is not enforced", MIN_CLIENT_VERSIONS_SETTING
        )
        return None
    configured_minimum: Final = next(
        (minimum for name, minimum in minimums.items() if str(name).casefold() == client.casefold()), None
    )
    minimum: Final = _configured_version(configured_minimum)
    if configured_minimum is not None and minimum is None:
        verbose_proxy_logger.warning(
            "general_settings.%s sets %r for %s, which is not a version, so it is not enforced",
            MIN_CLIENT_VERSIONS_SETTING,
            configured_minimum,
            client,
        )
    return minimum


def client_version_refusal(user_agent: str | None, configured: object) -> ProxyException | None:
    if not configured or user_agent is None:
        return None
    product: Final = _FIRST_PRODUCT.match(user_agent)
    if product is None:
        return None
    client: Final = product.group(1)
    sent: Final = product.group(2)
    minimum: Final = _minimum_for(client, configured)
    if minimum is None:
        return None
    sent_version: Final = _version(sent)
    if sent_version is not None and sent_version >= minimum:
        return None
    return ProxyException(
        message=(
            f"This LiteLLM gateway requires {client} {minimum} or newer, and this request came from "
            f"{client} {sent or 'with no version'}. Update {client} and try again."
        ),
        type=ProxyErrorTypes.client_version_too_old,
        param=None,
        code=status.HTTP_400_BAD_REQUEST,
    )
