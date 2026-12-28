"""Which dataplane routes the passthrough may carry, read from the category each route declares on itself.

`dataplane_routes.json` lists every HTTP route a dataplane serves with the category its route metadata declares.
`python -m litellm.proxy.control_plane.proxy.allowlist` regenerates it from the proxy app, and the route parity test
fails when the committed copy differs or a mounted route declares no category. A switched route is carried only
when it names the dataplane setting that reports its switch, and the entry records that setting: the passthrough
asks the dataplane for it before each call, because while the switch is off the dataplane hands the path to whatever
pass-through the customer configured there. A switched route that names no setting is left out. A request
is decided by the routes that match it with the most literal segments, read left to right, the way a literal route
shadows a path parameter, and is allowed only when all of them are management routes.
"""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import unquote

from fastapi.routing import APIRoute
from pydantic import TypeAdapter
from starlette.routing import compile_path

from litellm.proxy.common_utils.switched_route import SwitchedRoute
from litellm.proxy.route_metadata import RouteCategory, category_of

if TYPE_CHECKING:
    from starlette.routing import BaseRoute

ROUTE_TABLE_FILE: Final = Path(__file__).with_name("dataplane_routes.json")
NOT_SERVED: Final = "the dataplane serves no route for this method and path, so it is denied"
DENIAL_REASONS: Final[Mapping[RouteCategory, str]] = MappingProxyType(
    {
        RouteCategory.INFERENCE: "only management routes are proxied, inference goes straight to the dataplane",
        RouteCategory.AUTH: "auth bootstrap and OAuth routes never go through the control plane",
        RouteCategory.USER_CREDENTIALS: "per-user credentials stay on the dataplane the user calls",
        RouteCategory.CALLER_KEY: (
            "routes scoped to the caller's own virtual key need that key, which the control plane never forwards"
        ),
        RouteCategory.DATAPLANE_LOCAL: (
            "dataplane config, debug and lifecycle routes act on one process and never go through the control plane"
        ),
        RouteCategory.RUNS_CALLER_INPUT: (
            "guardrail apply, prompt test and AI helper routes run models, guardrails or code on caller input, "
            "which is dataplane traffic"
        ),
        RouteCategory.CONNECTION_TEST: "connection tests make the dataplane dial caller supplied endpoints",
        RouteCategory.FILE_UPLOAD: "file uploads are multipart and the passthrough only forwards JSON bodies",
        RouteCategory.HEALTH_PROBE: (
            "health checks beyond readiness and liveness call providers or expose dataplane internals"
        ),
        RouteCategory.PUBLIC: (
            "UI assets, API docs and public discovery are served by each dataplane to its own clients"
        ),
        RouteCategory.LENS: "Lens serves its own login, UI and collection API on each dataplane",
        RouteCategory.SCIM: "SCIM provisioning authenticates the identity provider against each dataplane",
    }
)


@dataclass(frozen=True, slots=True)
class DataplaneRoute:
    path: str
    methods: tuple[str, ...]
    category: RouteCategory
    switch: str | None = None


@dataclass(frozen=True, slots=True)
class UnmarkedRoute:
    path: str
    endpoint: str


@dataclass(frozen=True, slots=True)
class Allowed:
    path: str
    switches: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class Denied:
    path: str
    reason: str


_ROUTE_TABLE: Final = TypeAdapter(tuple[DataplaneRoute, ...])


def unmarked_routes(routes: Iterable["BaseRoute"]) -> tuple[UnmarkedRoute, ...]:
    return tuple(
        UnmarkedRoute(route.path, f"{route.endpoint.__module__}.{route.endpoint.__qualname__}")
        for route in routes
        if isinstance(route, APIRoute) and category_of(route) is None
    )


def route_table(routes: Iterable["BaseRoute"]) -> tuple[DataplaneRoute, ...]:
    return tuple(
        sorted(
            {
                DataplaneRoute(
                    route.path,
                    tuple(sorted(route.methods)),
                    category,
                    route.ui_setting if isinstance(route, SwitchedRoute) else None,
                )
                for route in routes
                if isinstance(route, APIRoute) and (category := category_of(route)) is not None
            },
            key=lambda entry: (entry.path, entry.methods),
        )
    )


def load_route_table(file: Path = ROUTE_TABLE_FILE) -> tuple[DataplaneRoute, ...]:
    return _ROUTE_TABLE.validate_json(file.read_bytes())


def dump_route_table(table: tuple[DataplaneRoute, ...]) -> str:
    entries: Final = (json.dumps(entry) for entry in _ROUTE_TABLE.dump_python(table, mode="json", exclude_none=True))
    return "[\n" + ",\n".join(entries) + "\n]\n"


@dataclass(frozen=True, slots=True)
class _CompiledRoute:
    pattern: re.Pattern[str]
    literal_segments: tuple[bool, ...]
    methods: frozenset[str]
    category: RouteCategory
    switch: str | None


def compile_route_table(table: Iterable[DataplaneRoute]) -> tuple[_CompiledRoute, ...]:
    return tuple(
        _CompiledRoute(
            compile_path(entry.path)[0],
            tuple("{" not in segment for segment in entry.path.split("/")),
            frozenset(entry.methods),
            entry.category,
            entry.switch,
        )
        for entry in table
    )


_DATAPLANE_ROUTES: Final = compile_route_table(load_route_table())


def _normalize(raw_path: str) -> str | None:
    """Decode once and refuse anything still encoded, so the path we check is the path httpx sends."""
    decoded: Final = unquote(raw_path)
    if any(reserved in decoded for reserved in ("%", "?", "#", "\\")) or not decoded.isprintable():
        return None
    path: Final = "/" + decoded.lstrip("/")
    return path[:-1] if path != "/" and path.endswith("/") and not path.endswith("//") else path


def decide(method: str, raw_path: str, routes: tuple[_CompiledRoute, ...] = _DATAPLANE_ROUTES) -> Allowed | Denied:
    path: Final = _normalize(raw_path)
    if path is None:
        return Denied("/" + raw_path.lstrip("/"), "encoded or reserved path characters are not allowed")
    segments: Final = path.split("/")[1:]
    if any(segment in {".", ".."} for segment in segments) or "" in segments[:-1]:
        return Denied(path, "path traversal is not allowed")
    served_method: Final = "GET" if method == "HEAD" else method
    matching: Final = tuple(
        route for route in routes if served_method in route.methods and route.pattern.fullmatch(path) is not None
    )
    if not matching:
        return Denied(path, NOT_SERVED)
    most_literal: Final = max(route.literal_segments for route in matching)
    serving: Final = tuple(route for route in matching if route.literal_segments == most_literal)
    denied: Final = next((route.category for route in serving if route.category is not RouteCategory.MANAGEMENT), None)
    if denied is not None:
        return Denied(path, DENIAL_REASONS[denied])
    switches: Final = frozenset(route.switch for route in serving if route.switch is not None)
    # A dataplane does not answer HEAD on a switched route itself, so a pass-through on that path would.
    if switches and not all(method in route.methods for route in serving):
        return Denied(path, NOT_SERVED)
    return Allowed(path, switches)


def mounted_dataplane_routes() -> tuple["BaseRoute", ...]:
    import importlib

    from fastapi import FastAPI

    from litellm.proxy._lazy_features import LAZY_FEATURES, register_feature_routes
    from litellm.proxy.proxy_server import app

    lazy: Final = FastAPI()
    for feature in LAZY_FEATURES:
        register_feature_routes(lazy, feature, importlib.import_module(feature.module_path))
    # A switched off route leaves its path to a customer pass-through, so one whose switch cannot be read stays out.
    return tuple(
        route
        for route in (*app.routes, *lazy.routes)
        if not isinstance(route, SwitchedRoute) or route.ui_setting is not None
    )


def main() -> None:
    routes: Final = mounted_dataplane_routes()
    unmarked: Final = unmarked_routes(routes)
    if unmarked:
        raise SystemExit("\n".join(("declare a route category on these routes:", *map(str, unmarked))))
    ROUTE_TABLE_FILE.write_text(dump_route_table(route_table(routes)))


if __name__ == "__main__":
    main()
