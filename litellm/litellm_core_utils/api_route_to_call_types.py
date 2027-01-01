"""
Dictionary mapping API routes to their corresponding CallTypes in LiteLLM.

This dictionary maps each API endpoint to the CallTypes that can be used for that route.
Each route can have both async (prefixed with 'a') and sync call types.

Route patterns may contain placeholders like {agent_id}, {model}, {batch_id}; these
match a single path segment when resolving call types for a concrete path. A segment
written with FastAPI's path converter ({model:path}) matches one or more segments.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from litellm.types.utils import API_ROUTE_TO_CALL_TYPES, CallTypes

_RESPONSES_API_CALL_TYPES: Final = frozenset({CallTypes.responses, CallTypes.aresponses})


def _segment_matches(route_segment: str, pattern_segment: str) -> bool:
    """
    Match one concrete path segment against one pattern segment.
    A bare placeholder ({param}) matches any segment; a placeholder with a
    literal suffix ({model}:generateContent) requires the segment to end with
    that suffix, and the value before it may be empty, as the router's path
    converter allows.
    """
    if not pattern_segment.startswith("{"):
        return route_segment == pattern_segment
    placeholder_end: Final = pattern_segment.find("}")
    if placeholder_end == -1:
        return route_segment == pattern_segment
    literal_suffix: Final = pattern_segment[placeholder_end + 1 :]
    if not literal_suffix:
        return True
    return route_segment.endswith(literal_suffix)


def _pattern_tail_spans_segments(pattern_tail: str) -> bool:
    """
    Whether the pattern's last segment is a suffixed placeholder
    ({model}:generateContent) that may absorb extra route segments, mirroring
    FastAPI's {model_name:path} converter for slash-containing model names.
    """
    return pattern_tail.startswith("{") and "}" in pattern_tail and not pattern_tail.endswith("}")


def _is_path_placeholder(pattern_segment: str) -> bool:
    return pattern_segment.startswith("{") and pattern_segment.endswith(":path}")


def _segments_match(route_parts: Sequence[str], pattern_parts: Sequence[str]) -> bool:
    return all(_segment_matches(r, p) for r, p in zip(route_parts, pattern_parts, strict=True))


def _path_placeholder_matches(route_parts: Sequence[str], pattern_parts: Sequence[str], placeholder_index: int) -> bool:
    prefix: Final = pattern_parts[:placeholder_index]
    suffix: Final = pattern_parts[placeholder_index + 1 :]
    if len(route_parts) <= len(prefix) + len(suffix):
        return False
    route_suffix: Final = route_parts[len(route_parts) - len(suffix) :]
    return _segments_match(route_parts[:placeholder_index], prefix) and _segments_match(route_suffix, suffix)


@dataclass(frozen=True, slots=True)
class _RoutePattern:
    parts: tuple[str, ...]
    path_placeholder_index: int | None
    call_types: Sequence[CallTypes]


def _parse_route_pattern(pattern: str, call_types: Sequence[CallTypes]) -> _RoutePattern:
    parts: Final = tuple(pattern.strip("/").split("/"))
    path_placeholder_index: Final = next(
        (index for index, segment in enumerate(parts) if _is_path_placeholder(segment)), None
    )
    return _RoutePattern(parts, path_placeholder_index, call_types)


_ROUTE_PATTERNS: Final = tuple(
    _parse_route_pattern(pattern, call_types) for pattern, call_types in API_ROUTE_TO_CALL_TYPES.items()
)


def _route_parts_match_pattern(route_parts: Sequence[str], pattern: _RoutePattern) -> bool:
    """
    Pattern segments like {param} match any single path segment, a {param:path}
    segment matches one or more, and a suffixed placeholder in the last segment
    may span multiple segments.
    """
    pattern_parts: Final = pattern.parts
    if pattern.path_placeholder_index is not None:
        return _path_placeholder_matches(route_parts, pattern_parts, pattern.path_placeholder_index)
    if len(route_parts) < len(pattern_parts):
        return False
    if len(route_parts) > len(pattern_parts) and not _pattern_tail_spans_segments(pattern_parts[-1]):
        return False
    head_count: Final = len(pattern_parts) - 1
    merged_parts: Final = (*route_parts[:head_count], "/".join(route_parts[head_count:]))
    return all(_segment_matches(r, p) for r, p in zip(merged_parts, pattern_parts))


def get_call_types_for_route(route: str) -> Sequence[CallTypes] | None:
    """
    Get the CallTypes for a given API route.

    Supports both exact keys and dynamic patterns (e.g. /a2a/my-agent/message/send
    matches /a2a/{agent_id}/message/send).

    Args:
        route: API route path (e.g., "/chat/completions" or "/a2a/my-pydantic-agent/message/send")

    Returns:
        CallTypes for that route, or None if route not found
    """
    exact: Final = API_ROUTE_TO_CALL_TYPES.get(route, None)
    if exact is not None:
        return exact
    route_parts: Final = route.strip("/").split("/")
    return next(
        (pattern.call_types for pattern in _ROUTE_PATTERNS if _route_parts_match_pattern(route_parts, pattern)), None
    )


def is_responses_api_route(route: str | None) -> bool:
    if route is None:
        return False
    call_types: Final = get_call_types_for_route(route)
    return call_types is not None and not _RESPONSES_API_CALL_TYPES.isdisjoint(call_types)


def get_routes_for_call_type(call_type: CallTypes) -> list[str]:
    """
    Get all routes that use a specific CallType.

    Args:
        call_type: The CallType to search for

    Returns:
        List of routes that use this CallType
    """
    return [route for route, types in API_ROUTE_TO_CALL_TYPES.items() if call_type in types]
