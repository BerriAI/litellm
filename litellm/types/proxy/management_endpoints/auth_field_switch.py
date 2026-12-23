"""The private switch for the MCP account fields on management endpoints. Off until the last piece ships."""

import os
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.secret_managers.main import str_to_bool


def auth_profile_admin_enabled() -> bool:
    """Whether ``additional_auth`` and ``mcp_auth_profiles`` are taken by the existing endpoints."""
    value: Final = os.getenv("LITELLM_ENABLE_MCP_AUTH_PROFILE_ADMIN")
    return str_to_bool(value) is True


def without_additional_auth_while_off(values: object) -> object:
    """A request body as main reads it: the accounts field is dropped before validation while the switch is off."""
    sent: Final = as_str_mapping(values)
    if auth_profile_admin_enabled() or sent is None or "additional_auth" not in sent:
        return values
    return {name: value for name, value in sent.items() if name != "additional_auth"}
