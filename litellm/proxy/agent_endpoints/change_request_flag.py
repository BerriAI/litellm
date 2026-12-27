from __future__ import annotations

import sys
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none


class _Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    enable_change_requests: bool = False


def change_requests_enabled() -> bool:
    """Whether this proxy has the `enable_change_requests` general setting on. Without a proxy it is off."""
    # Looked up, never imported: the alerting code that asks this also runs in the SDK, where FastAPI may be missing.
    settings: Final = attribute_or_none(sys.modules.get("litellm.proxy.proxy_server"), "general_settings")
    try:
        return _Settings.model_validate(settings).enable_change_requests
    except ValidationError:
        return False
