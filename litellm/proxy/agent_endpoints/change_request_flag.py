from __future__ import annotations

import os
from typing import Final

from litellm.secret_managers.main import str_to_bool


def change_requests_enabled() -> bool:
    """Change requests ship in parts, so they stay hidden unless this is on."""
    value: Final = os.getenv("LITELLM_ENABLE_AGENT_CHANGE_REQUESTS")
    return str_to_bool(value) is True
