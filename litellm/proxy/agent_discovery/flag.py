"""The switch for cloud agent discovery. It loads with discovery off, so it imports nothing heavy."""

from __future__ import annotations

import sys
from typing import Final

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    enable_resource_discovery: StrictBool = False


def resource_discovery_enabled() -> bool:
    """Whether this proxy has the `enable_resource_discovery` general setting on. Without a proxy it is off."""
    settings: Final = attribute_or_none(sys.modules.get("litellm.proxy.proxy_server"), "general_settings")
    try:
        return _Settings.model_validate(settings).enable_resource_discovery
    except ValidationError:
        return False
