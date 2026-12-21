from __future__ import annotations

from collections.abc import Callable, Coroutine, Iterable, Mapping
from typing import Final

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from pydantic import TypeAdapter, ValidationError
from starlette.routing import BaseRoute, Match
from starlette.types import Message, Scope

from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type

DECISION_ROUTES: Final = (
    "/v1/change_requests/{id}/decide",
    "/v1/change_requests/{id}/withdraw",
    "/v1/agents/{agent_id}/rollback",
)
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


def generic_not_found_exception() -> HTTPException:
    return HTTPException(status_code=404, detail="Not Found")


class ChangeRequestGatedRoute(APIRoute):
    """A route that does not exist while change requests are off."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and not change_requests_enabled():
            return Match.NONE, {}
        return match, child

    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                if request.method != "POST" or not is_form_content_type(request.headers.get("content-type", "")):
                    return await handler(request)

                async def empty_only() -> Message:
                    message: Final = await request.receive()
                    if message.get("body"):
                        raise HTTPException(
                            400, detail={"code": "invalid_body", "message": "Send a JSON object.", "field": "body"}
                        )
                    return message

                checked: Final = Request(request.scope, receive=empty_only)
                await checked.body()
                return await handler(checked)
            except ProxyException as exc:
                if exc.code == "404" and exc.param == "change_request":
                    raise generic_not_found_exception() from exc
                if exc.code != "400" or exc.param != "request_body" or exc.type != "invalid_request_error":
                    raise
                raise HTTPException(
                    400, detail={"code": "invalid_body", "message": "Send a JSON object.", "field": "body"}
                ) from exc

        return handle


def documented_routes(routes: Iterable[BaseRoute]) -> tuple[BaseRoute, ...]:
    """``routes`` without the ones that do not exist right now."""
    enabled: Final = change_requests_enabled()
    return tuple(route for route in routes if enabled or not isinstance(route, ChangeRequestGatedRoute))
