from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Final

from pydantic import InstanceOf, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none

_FLAG: Final = TypeAdapter(bool)
_SETTINGS: Final = TypeAdapter(InstanceOf[Mapping[str, object]])


def general_setting_is_on(name: str) -> bool:
    """Whether this proxy has a boolean general setting on. Without a proxy, or with an unreadable value, it is off."""
    # Looked up, never imported: SDK code asks this too, where FastAPI may be missing.
    server: Final = sys.modules.get("litellm.proxy.proxy_server")
    try:
        settings: Final = _SETTINGS.validate_python(attribute_or_none(server, "general_settings"))
        return _FLAG.validate_python(settings.get(name, False))
    except ValidationError:
        return False
