"""The general setting that turns roles on. Roles are in beta and off until an admin sets it."""

from collections.abc import Callable
from typing import Final

from typing_extensions import override

from litellm.proxy.common_utils.general_settings_flag import general_setting_is_on
from litellm.proxy.common_utils.switched_route import SwitchedRoute

_BETA_NOTE: Final = "Beta: answers 404 unless `general_settings.enable_custom_roles` is true."


def roles_enabled() -> bool:
    return general_setting_is_on("enable_custom_roles")


class RolesGatedRoute(SwitchedRoute):
    """A route that does not exist while roles are off."""

    listed = True
    ui_setting = "enable_custom_roles"

    def __init__(
        self,
        path: str,
        endpoint: Callable[..., object],
        **options: object,  # kwargs-ok: passes FastAPI's own route options through
    ) -> None:
        super().__init__(path, endpoint, **options)
        # Including a router builds its routes again from their descriptions, so the note is added once.
        if not self.description.endswith(_BETA_NOTE):
            self.description = f"{self.description}\n\n{_BETA_NOTE}".lstrip()

    @property
    @override
    def switched_off(self) -> bool:
        return not roles_enabled()
