from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter, ValidationError

_ENABLED: Final = TypeAdapter(bool)
_SETTINGS: Final = TypeAdapter(Mapping[str, object])


def change_requests_enabled() -> bool:
    """Whether this proxy has the `enable_change_requests` general setting on. Without a proxy it is off."""
    # Looked up, never imported: the alerting code that asks this also runs in the SDK, where FastAPI may be missing.
    settings: Final = getattr(sys.modules.get("litellm.proxy.proxy_server"), "general_settings", None)
    try:
        return _ENABLED.validate_python(_SETTINGS.validate_python(settings).get("enable_change_requests", False))
    except ValidationError:
        return False
