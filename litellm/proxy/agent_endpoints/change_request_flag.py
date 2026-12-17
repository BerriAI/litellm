from __future__ import annotations

from collections.abc import Callable, Coroutine, Mapping
from typing import Final, Literal, TypeAlias

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from pydantic import TypeAdapter, ValidationError
from starlette.routing import Match
from starlette.types import Scope

from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.http_parsing_utils import is_form_content_type

ENABLE_CHANGE_REQUESTS_SETTING: Final = "enable_change_requests"
ChangeRequestOperation: TypeAlias = Literal["propose", "list", "get", "decide", "withdraw", "rollback"]
_ComponentRef: TypeAlias = tuple[str, str]

_BOOL_ADAPTER: Final = TypeAdapter(bool)
_COMPONENT_REF_PREFIX: Final = "#/components/"
_OPENAPI_HTTP_METHODS: Final[frozenset[str]] = frozenset(
    {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
)


def parse_enable_change_requests(value: object) -> bool:
    try:
        return _BOOL_ADAPTER.validate_python(value)
    except ValidationError:
        return False


def change_requests_enabled(settings: Mapping[str, object] | None = None) -> bool:
    try:
        source: Final = _load_general_settings() if settings is None else settings
        return parse_enable_change_requests(source.get(ENABLE_CHANGE_REQUESTS_SETTING, False))
    except (ValidationError, TypeError, ValueError, LookupError, AttributeError, RuntimeError):
        return False


def _load_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view()


def generic_not_found_exception() -> HTTPException:
    return HTTPException(status_code=404, detail="Not Found")


def require_change_requests_enabled(settings: Mapping[str, object] | None = None) -> None:
    if not change_requests_enabled(settings):
        raise generic_not_found_exception()


class ChangeRequestGatedRoute(APIRoute):
    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        match, child = super().matches(scope)
        if match is not Match.NONE and not change_requests_enabled():
            return Match.NONE, {}
        return match, child

    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()

        async def handle(request: Request) -> Response:
            # Auth parses forms with request.form(), consuming the stream. Withdrawal
            # needs the original byte count, not the number of parsed form fields.
            if request.method == "POST" and is_form_content_type(request.headers.get("content-type", "")):
                await request.body()
            try:
                return await handler(request)
            except ProxyException as exc:
                if exc.code == "404" and exc.param == "change_request":
                    raise generic_not_found_exception() from exc
                if exc.code != "400" or exc.param != "request_body" or exc.type != "invalid_request_error":
                    raise
                raise HTTPException(
                    400, detail={"code": "invalid_body", "message": "Send a JSON object.", "field": "body"}
                ) from exc

        return handle


def _is_id_segment(segment: str) -> bool:
    return bool(segment) and segment not in (".", "..")


def classify_change_request_route(path: str, method: str) -> ChangeRequestOperation | None:
    if not path.startswith("/"):
        return None
    normalized_path: Final = path[:-1] if len(path) > 1 and path.endswith("/") else path
    segments: Final = normalized_path[1:].split("/")
    match segments, method.upper():
        case ["v1", "change_requests"], "POST":
            return "propose"
        case ["v1", "change_requests"], "GET":
            return "list"
        case ["v1", "change_requests", seg], "GET" if _is_id_segment(seg):
            return "get"
        case ["v1", "change_requests", seg, "decide"], "POST" if _is_id_segment(seg):
            return "decide"
        case ["v1", "change_requests", seg, "withdraw"], "POST" if _is_id_segment(seg):
            return "withdraw"
        case ["v1", "agents", seg, "rollback"], "POST" if _is_id_segment(seg):
            return "rollback"
        case _:
            return None


def is_change_request_route(path: str, method: str) -> bool:
    return classify_change_request_route(path, method) is not None


def is_change_request_path(path: str) -> bool:
    return any(classify_change_request_route(path, m) is not None for m in ("GET", "POST"))
