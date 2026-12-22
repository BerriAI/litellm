from __future__ import annotations

import os
from collections.abc import Callable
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
    """A route that does not exist while change requests are off, and that no API docs list until they are released."""

    def __init__(
        self,
        path: str,
        endpoint: Callable[..., object],
        **options: object,  # kwargs-ok: passes FastAPI's own route options through
    ) -> None:
        super().__init__(path, endpoint, **options)  # pyright: ignore[reportArgumentType]  # FastAPI's own options
        self.include_in_schema = False

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and not change_requests_enabled():
            return Match.NONE, {}
        return match, child
