"""The private switch that keeps roles hidden while they ship in parts."""

import os

from typing_extensions import override

from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.secret_managers.main import str_to_bool


def roles_enabled() -> bool:
    """Roles ship in parts, so everything roles-related stays hidden unless this is on."""
    return str_to_bool(os.getenv("LITELLM_ENABLE_ROLES")) is True


class RolesGatedRoute(SwitchedRoute):
    """A route that does not exist while roles are off, and that no API docs or generated types list until release."""

    @property
    @override
    def switched_off(self) -> bool:
        return not roles_enabled()
