from collections.abc import Mapping
from typing import Final

from litellm.types.utils import OIDC_SECRET_REFERENCE_PREFIX as _OIDC_SECRET_REFERENCE_PREFIX


def _api_key_secret_reference(fields: Mapping[str, object]) -> tuple[str, ...]:
    """The call path reads an ``oidc/`` api_key reference from the proxy's own filesystem or environment
    and sends the result upstream, so it is server-owned the same way a federation field is."""
    api_key: Final = fields.get("api_key")
    return ("api_key",) if isinstance(api_key, str) and api_key.startswith(_OIDC_SECRET_REFERENCE_PREFIX) else ()


def holds_api_key_secret_reference(fields: Mapping[str, object]) -> bool:
    return bool(_api_key_secret_reference(fields))
