from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

from fastapi.routing import APIRoute
from starlette.routing import Match
from starlette.types import Scope


class SwitchedRoute(APIRoute):
    """A route behind a switch. While it is off it does not exist.

    A feature subclasses this and says when it is off. Its routes stay out of the API docs until it sets `listed`.
    Whatever asks whether a path is taken, or lists routes, asks this class, never a feature's own.
    """

    listed: ClassVar[bool] = False

    def __init__(
        self,
        path: str,
        endpoint: Callable[..., object],
        **options: object,  # kwargs-ok: passes FastAPI's own route options through
    ) -> None:
        super().__init__(path, endpoint, **options)  # pyright: ignore[reportArgumentType]  # FastAPI's own options

    @property
    def switched_off(self) -> bool:
        raise NotImplementedError

    @property
    def include_in_schema(self) -> bool:  # pyright: ignore[reportIncompatibleVariableOverride]  # fixed by the class
        return self.listed

    @include_in_schema.setter
    def include_in_schema(self, value: bool) -> None:
        """Ignored: FastAPI and the dashboard's type generator both set this, and `listed` alone decides."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and self.switched_off:
            return Match.NONE, {}
        return match, child
