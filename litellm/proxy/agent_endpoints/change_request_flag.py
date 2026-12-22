from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from fastapi.routing import APIRoute
from pydantic import TypeAdapter, ValidationError
from starlette.routing import Match
from starlette.types import Scope

_FLAG: Final = TypeAdapter(bool)


def change_requests_enabled(settings: Mapping[str, object] | None = None) -> bool:
    """Whether change requests are on. A setting that is missing, invalid, or unreadable means off."""
    try:
        source: Final = _general_settings() if settings is None else settings
        return _FLAG.validate_python(source.get("enable_change_requests", False))
    except (ValidationError, TypeError, ValueError, LookupError, AttributeError, RuntimeError):
        return False


def _general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view()


class ChangeRequestGatedRoute(APIRoute):
    """A route that does not exist while change requests are off."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and not change_requests_enabled():
            return Match.NONE, {}
        return match, child
