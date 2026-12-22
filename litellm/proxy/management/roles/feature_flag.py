"""The private switch that keeps roles hidden while they ship in parts."""

import os
from collections.abc import Callable

from fastapi.routing import APIRoute
from starlette.routing import Match
from starlette.types import Scope

from litellm.secret_managers.main import str_to_bool


def roles_enabled() -> bool:
    """Roles ship in parts, so everything roles-related stays hidden unless this is on."""
    return str_to_bool(os.getenv("LITELLM_ENABLE_ROLES")) is True


class RolesGatedRoute(APIRoute):
    """A route that does not exist while roles are off, and that no API docs or generated types list until release."""

    def __init__(
        self,
        path: str,
        endpoint: Callable[..., object],
        **options: object,  # kwargs-ok: passes FastAPI's own route options through
    ) -> None:
        super().__init__(path, endpoint, **options)  # pyright: ignore[reportArgumentType]  # FastAPI's own options

    @property
    def include_in_schema(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]  # always hidden
        return False

    @include_in_schema.setter
    def include_in_schema(self, value: bool) -> None:
        """Ignored: FastAPI and the dashboard's type generator both set this, and the route stays hidden."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and not roles_enabled():
            return Match.NONE, {}
        return match, child
