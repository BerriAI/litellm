"""Which dataplane routes the passthrough may carry, read from the access each route declares on itself.

`dataplane_routes.json` lists every HTTP route a dataplane serves with the access its route metadata declares.
`python -m litellm.proxy.control_plane.proxy.allowlist` regenerates it from the proxy app, and the route parity test
fails when the committed copy differs or a mounted route declares no access. A request is decided by the routes that
match it with the most literal segments, read left to right, the way a literal route shadows a path parameter, and is
allowed only when all of them are management routes.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final
from urllib.parse import unquote

from fastapi.routing import APIRoute
from pydantic import TypeAdapter
from starlette.routing import compile_path

from litellm.proxy.control_plane.proxy.access import DENIAL_REASONS, ControlPlaneAccess, route_access

if TYPE_CHECKING:
    from starlette.routing import BaseRoute

ROUTE_TABLE_FILE: Final = Path(__file__).with_name("dataplane_routes.json")
NOT_SERVED: Final = "the dataplane serves no route for this method and path, so it is denied"


@dataclass(frozen=True, slots=True)
class DataplaneRoute:
    path: str
    methods: tuple[str, ...]
    access: ControlPlaneAccess


@dataclass(frozen=True, slots=True)
class UnmarkedRoute:
    path: str
    endpoint: str


@dataclass(frozen=True, slots=True)
class Allowed:
    path: str


@dataclass(frozen=True, slots=True)
class Denied:
    path: str
    reason: str


_ROUTE_TABLE: Final = TypeAdapter(tuple[DataplaneRoute, ...])


def unmarked_routes(routes: Iterable["BaseRoute"]) -> tuple[UnmarkedRoute, ...]:
    return tuple(
        UnmarkedRoute(route.path, f"{route.endpoint.__module__}.{route.endpoint.__qualname__}")
        for route in routes
        if isinstance(route, APIRoute) and route_access(route) is None
    )


def route_table(routes: Iterable["BaseRoute"]) -> tuple[DataplaneRoute, ...]:
    return tuple(
        sorted(
            {
                DataplaneRoute(route.path, tuple(sorted(route.methods)), access)
                for route in routes
                if isinstance(route, APIRoute) and (access := route_access(route)) is not None
            },
            key=lambda entry: (entry.path, entry.methods),
        )
    )


def load_route_table(file: Path = ROUTE_TABLE_FILE) -> tuple[DataplaneRoute, ...]:
    return _ROUTE_TABLE.validate_json(file.read_bytes())


def dump_route_table(table: tuple[DataplaneRoute, ...]) -> str:
    entries: Final = (json.dumps(entry) for entry in _ROUTE_TABLE.dump_python(table, mode="json"))
    return "[\n" + ",\n".join(entries) + "\n]\n"


@dataclass(frozen=True, slots=True)
class _CompiledRoute:
    pattern: re.Pattern[str]
    literal_segments: tuple[bool, ...]
    methods: frozenset[str]
    access: ControlPlaneAccess


def compile_route_table(table: Iterable[DataplaneRoute]) -> tuple[_CompiledRoute, ...]:
    return tuple(
        _CompiledRoute(
            compile_path(entry.path)[0],
            tuple("{" not in segment for segment in entry.path.split("/")),
            frozenset(entry.methods),
            entry.access,
        )
        for entry in table
    )


_DATAPLANE_ROUTES: Final = compile_route_table(load_route_table())


def _normalize(raw_path: str) -> str | None:
    """Decode once and refuse anything still encoded, so the path we check is the path httpx sends."""
    decoded: Final = unquote(raw_path)
    if any(reserved in decoded for reserved in ("%", "?", "#", "\\")):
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
        route for route in routes if served_method in route.methods and route.pattern.match(path) is not None
    )
    if not matching:
        return Denied(path, NOT_SERVED)
    most_literal: Final = max(route.literal_segments for route in matching)
    serving: Final = (route.access for route in matching if route.literal_segments == most_literal)
    denied: Final = next((access for access in serving if access is not ControlPlaneAccess.MANAGEMENT), None)
    return Allowed(path) if denied is None else Denied(path, DENIAL_REASONS[denied])


def mounted_dataplane_routes() -> tuple["BaseRoute", ...]:
    import importlib

    from fastapi import FastAPI

    from litellm.proxy._lazy_features import LAZY_FEATURES, register_feature_routes
    from litellm.proxy.proxy_server import app

    lazy: Final = FastAPI()
    for feature in LAZY_FEATURES:
        register_feature_routes(lazy, feature, importlib.import_module(feature.module_path))
    return (*app.routes, *lazy.routes)


def main() -> None:
    routes: Final = mounted_dataplane_routes()
    unmarked: Final = unmarked_routes(routes)
    if unmarked:
        raise SystemExit("\n".join(("declare control plane access on these routes:", *map(str, unmarked))))
    ROUTE_TABLE_FILE.write_text(dump_route_table(route_table(routes)))


if __name__ == "__main__":
    main()
