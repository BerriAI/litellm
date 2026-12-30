"""Starlette matches routes in registration order, so the routes that take the most traffic go first."""

import os
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from itertools import chain, takewhile
from typing import Final, TypeVar

from starlette.routing import BaseRoute, Route

from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    LITELLM_AHEAD_OF_BUILTIN_CLAIM,
    LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
)

_Endpoint = TypeVar("_Endpoint", bound=Callable[..., object])

HOT_ROUTE_PATHS: Final[frozenset[str]] = frozenset(
    (
        "/health/liveliness",
        "/health/liveness",
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/messages",
    )
)


def builtin_pass_through_routes_first() -> bool:
    return os.getenv("LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST", "false").lower() == "true"


def _is_hot(route: BaseRoute) -> bool:
    return isinstance(route, Route) and route.path in HOT_ROUTE_PATHS


def hot_routes_first(routes: Sequence[BaseRoute]) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    return sorted(routes, key=lambda route: not _is_hot(route))


BUILTIN_PREFIX_CLAIM: Final[re.Pattern[str]] = re.compile(r"^(/[^{}]+/)\{[A-Za-z_][A-Za-z0-9_]*:path\}$")


def ahead_of_builtin_claim(endpoint: _Endpoint) -> _Endpoint:
    """A built-in route under a prefix a built-in `/<prefix>/{name:path}` catch-all claims is matched ahead of that
    catch-all. A configured pass-through under the prefix still goes ahead of both."""
    setattr(endpoint, LITELLM_AHEAD_OF_BUILTIN_CLAIM, True)
    return endpoint


def _is_ahead_of_claim(route: BaseRoute) -> bool:
    return getattr(getattr(route, "endpoint", None), LITELLM_AHEAD_OF_BUILTIN_CLAIM, False) is True


def _claim_prefix(route: BaseRoute) -> str | None:
    match: Final = BUILTIN_PREFIX_CLAIM.match(getattr(route, "path", ""))
    return match.group(1) if match else None


def _prefix_candidates(path: str) -> tuple[str, ...]:
    return tuple(path[: k + 1] for k in range(1, len(path)) if path[k] == "/")


def shadowed_by_builtin_claim(path: str, builtin_routes: Collection[BaseRoute]) -> bool:
    candidates: Final = frozenset(_prefix_candidates(path))
    return any((prefix := _claim_prefix(route)) is not None and prefix in candidates for route in builtin_routes)


def _earliest_claims(routes: Sequence[BaseRoute], builtin_ids: frozenset[int]) -> Mapping[str, int]:
    claimed: Final = tuple(
        (index, prefix)
        for index in range(len(routes) - 1, -1, -1)
        if id(routes[index]) in builtin_ids and (prefix := _claim_prefix(routes[index])) is not None
    )
    return {prefix: index for index, prefix in claimed}


def _covering(path: str, starts: Mapping[str, int]) -> int | None:
    hits: Final = tuple(starts[candidate] for candidate in _prefix_candidates(path) if candidate in starts)
    return min(hits) if hits else None


def _moved_ahead(
    routes: Sequence[BaseRoute], targets: Mapping[int, int]
) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    return list(
        chain.from_iterable(
            (
                *tuple(routes[moving] for moving in targets if targets[moving] == index),
                *(() if index in targets else (route,)),
            )
            for index, route in enumerate(routes)
        )
    )


def _hoisted(
    routes: Sequence[BaseRoute], starts: Mapping[str, int], moves: Callable[[BaseRoute], bool]
) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    def target(index: int) -> int | None:
        if not moves(routes[index]):
            return None
        start: Final = _covering(getattr(routes[index], "path", ""), starts)
        return start if start is not None and start < index else None

    return _moved_ahead(routes, {index: start for index in range(len(routes)) if (start := target(index)) is not None})


def builtin_routes_ahead_of_their_claim(
    routes: Sequence[BaseRoute], builtin_routes: Collection[BaseRoute]
) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    builtin_ids: Final = frozenset(id(route) for route in builtin_routes)
    return _hoisted(
        routes,
        _earliest_claims(routes, builtin_ids),
        lambda route: id(route) in builtin_ids and _is_ahead_of_claim(route),
    )


def configured_pass_through_routes_first(
    routes: Sequence[BaseRoute], builtin_routes: Collection[BaseRoute]
) -> list[BaseRoute]:  # mutable-ok: assigned to Router.routes, a list
    builtin_ids: Final = frozenset(id(route) for route in builtin_routes)
    ordered: Final = builtin_routes_ahead_of_their_claim(routes, builtin_routes)

    def ahead_of(claim: int, prefix: str) -> int:
        def under_claim(index: int) -> bool:
            route: Final = ordered[index]
            return (
                id(route) in builtin_ids and _is_ahead_of_claim(route) and getattr(route, "path", "").startswith(prefix)
            )

        return claim - sum(1 for _ in takewhile(under_claim, range(claim - 1, -1, -1)))

    starts: Final = {
        prefix: ahead_of(claim, prefix) for prefix, claim in _earliest_claims(ordered, builtin_ids).items()
    }

    def is_configured(route: BaseRoute) -> bool:
        return isinstance(route, Route) and getattr(route.endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, False) is True

    return _hoisted(ordered, starts, is_configured)
