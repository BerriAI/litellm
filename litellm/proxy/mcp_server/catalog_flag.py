from __future__ import annotations

import os
from typing import Final

from litellm.secret_managers.main import str_to_bool


def mcp_catalog_enabled() -> bool:
    """The larger MCP catalog ships in parts, so it stays hidden unless this is on."""
    value: Final = os.getenv("LITELLM_ENABLE_MCP_CATALOG")
    return str_to_bool(value) is True
