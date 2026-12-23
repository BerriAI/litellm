from __future__ import annotations

import os
from typing import Final

from typing_extensions import override

from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.secret_managers.main import str_to_bool


def mcp_catalog_enabled() -> bool:
    """The larger MCP catalog ships in parts, so it stays hidden unless this is on."""
    value: Final = os.getenv("LITELLM_ENABLE_MCP_CATALOG")
    return str_to_bool(value) is True


class CatalogGatedRoute(SwitchedRoute):
    """A route that does not exist while the catalog switch is off."""

    @property
    @override
    def switched_off(self) -> bool:
        return not mcp_catalog_enabled()
