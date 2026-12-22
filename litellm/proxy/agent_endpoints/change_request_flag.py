from __future__ import annotations

import os
from typing import Final

from fastapi.routing import APIRoute
from starlette.routing import Match
from starlette.types import Scope

from litellm.secret_managers.main import str_to_bool


def change_requests_enabled() -> bool:
    """Change requests ship in parts, so they stay hidden unless this is on."""
    value: Final = os.getenv("LITELLM_ENABLE_AGENT_CHANGE_REQUESTS")
    return str_to_bool(value) is True


class ChangeRequestGatedRoute(APIRoute):
    """A route that does not exist while change requests are off."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and not change_requests_enabled():
            return Match.NONE, {}
        return match, child
