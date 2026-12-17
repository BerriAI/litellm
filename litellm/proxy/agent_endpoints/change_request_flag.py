from __future__ import annotations

from collections import deque
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from itertools import chain
from typing import Final, Literal, TypeAlias

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from pydantic import TypeAdapter, ValidationError
from starlette.routing import Match
from starlette.types import Scope

from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.custom_openapi_spec import JsonObject, JsonValue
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


def _iter_direct_refs(roots: Sequence[JsonValue]) -> Iterator[_ComponentRef]:
    stack: Final = deque(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith(_COMPONENT_REF_PREFIX):
                parts = ref[len(_COMPONENT_REF_PREFIX) :].split("/")
                if len(parts) >= 2 and parts[0] and parts[1]:
                    yield (
                        parts[0].replace("~1", "/").replace("~0", "~"),
                        parts[1].replace("~1", "/").replace("~0", "~"),
                    )
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def _reachable_component_refs(roots: Sequence[JsonValue], components: JsonObject) -> frozenset[_ComponentRef]:
    seen: Final = dict.fromkeys(_iter_direct_refs(roots))
    pending: Final = deque(seen)
    while pending:
        section_name, item_name = pending.popleft()
        section_map = components.get(section_name)
        if isinstance(section_map, dict) and item_name in section_map:
            for ref in _iter_direct_refs((section_map[item_name],)):
                if ref not in seen:
                    seen[ref] = None
                    pending.append(ref)
    return frozenset(seen)


def _iter_operation_tags(operations: Sequence[JsonValue]) -> Iterator[str]:
    for op in operations:
        raw_tags = op.get("tags") if isinstance(op, dict) else None
        if isinstance(raw_tags, list):
            yield from (tag for tag in raw_tags if isinstance(tag, str))


def _partition_path_item(
    path_str: str, path_item: JsonValue
) -> tuple[JsonValue | None, tuple[JsonValue, ...], tuple[JsonValue, ...]]:
    if not isinstance(path_item, dict) or not is_change_request_path(path_str):
        ops: Final = (
            tuple(v for k, v in path_item.items() if k.lower() in _OPENAPI_HTTP_METHODS)
            if isinstance(path_item, dict)
            else ()
        )
        return path_item, ops, ()

    remaining: Final[JsonObject] = {k: v for k, v in path_item.items() if not is_change_request_route(path_str, k)}
    dropped: Final = tuple(v for k, v in path_item.items() if is_change_request_route(path_str, k))
    kept_ops: Final = tuple(v for k, v in remaining.items() if k.lower() in _OPENAPI_HTTP_METHODS)
    if kept_ops:
        return remaining, kept_ops, dropped
    return None, (), (*dropped, *remaining.values())


def _pruned_section(
    section_name: str, section_value: JsonValue, orphaned: frozenset[_ComponentRef]
) -> JsonValue | None:
    if not isinstance(section_value, dict):
        return section_value
    kept_section: Final[JsonObject] = {
        name: val for name, val in section_value.items() if (section_name, name) not in orphaned
    }
    return kept_section if (kept_section or not section_value) else None


def _prune_components(raw_components: JsonObject, orphaned: frozenset[_ComponentRef]) -> JsonObject:
    pairs: Final = ((name, _pruned_section(name, val, orphaned)) for name, val in raw_components.items())
    return {name: val for name, val in pairs if val is not None}


def filter_change_request_openapi_schema(schema: JsonObject, *, enabled: bool) -> JsonObject:
    if enabled:
        return schema
    raw_paths: Final = schema.get("paths")
    if not isinstance(raw_paths, dict):
        return schema

    entries: Final = tuple((p, *_partition_path_item(p, item)) for p, item in raw_paths.items())
    removed_ops: Final = tuple(chain.from_iterable(dropped for _, _, _, dropped in entries))
    if not removed_ops:
        return schema

    kept_paths: Final[JsonObject] = {p: item for p, item, _, _ in entries if item is not None}
    kept_ops: Final = tuple(chain.from_iterable(kept for _, _, kept, _ in entries))
    result: Final[JsonObject] = {**schema, "paths": kept_paths}

    raw_components: Final = schema.get("components")
    if isinstance(raw_components, dict):
        kept_roots: Final[tuple[JsonValue, ...]] = (
            kept_paths,
            *(v for k, v in schema.items() if k not in ("paths", "components", "tags")),
        )
        orphaned: Final = _reachable_component_refs(removed_ops, raw_components) - _reachable_component_refs(
            kept_roots, raw_components
        )
        if orphaned:
            result["components"] = _prune_components(raw_components, orphaned)

    raw_tags: Final = schema.get("tags")
    if isinstance(raw_tags, list):
        orphaned_tags: Final = frozenset(_iter_operation_tags(removed_ops)) - frozenset(_iter_operation_tags(kept_ops))
        if orphaned_tags:
            result["tags"] = [
                tag for tag in raw_tags if not (isinstance(tag, dict) and tag.get("name") in orphaned_tags)
            ]

    return result
