#!/usr/bin/env python3
"""List the POST operations in the proxy's OpenAPI document that Swagger UI cannot explain.

Every finding is one line, ``<METHOD> <path> <code>``, so litellm/scripts/openapi_docs_gate.py can
count them per rule the same delta-vs-base way as the other lint gates. The rules:

OA001  no request body schema (the handler reads ``request.body()`` and never told FastAPI
       what is in it, see ``inline_request_body`` in custom_openapi_spec.py for the fix)
OA002  no description (the handler has no docstring and the route no ``description=``)
OA003  neither a 200 nor a 201 response has a schema

Request bodies and responses may define content inline or reuse local OpenAPI components.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Mapping
from typing import Final, NamedTuple
from urllib.parse import unquote

GATED_METHODS: Final = frozenset({"post"})
SCHEMA_MEDIA_TYPES: Final = (
    "application/json",
    "application/sdp",
    "multipart/form-data",
    "application/proto",
    "application/connect+proto",
    "text/event-stream",
)


class Violation(NamedTuple):
    method: str
    path: str
    code: str


def _as_mapping(node: object) -> Mapping[str, object]:
    return node if isinstance(node, Mapping) else {}


def _content_schema(container: object) -> object:
    content: Final = _as_mapping(_as_mapping(container).get("content"))
    return next(
        (schema for media_type in SCHEMA_MEDIA_TYPES if (schema := _as_mapping(content.get(media_type)).get("schema"))),
        None,
    )


def _schema_container(container: object, components: Mapping[str, object], kind: str) -> Mapping[str, object]:
    current = _as_mapping(container)  # rebind-ok: follow each reference in the component chain
    prefix: Final = f"#/components/{kind}/"
    group: Final = _as_mapping(components.get(kind))
    visited: Final[set[str]] = set()
    while "$ref" in current:
        ref = current["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return {}
        pointer = unquote(ref)
        if not pointer.startswith(prefix):
            return {}
        key = pointer.removeprefix(prefix)
        if not key or "/" in key or key in visited:
            return {}
        visited.add(key)
        current = _as_mapping(group.get(key))  # rebind-ok: advance to the referenced component
    return current


def _operation_codes(operation: Mapping[str, object], components: Mapping[str, object]) -> Iterator[str]:
    if not _content_schema(_schema_container(operation.get("requestBody"), components, "requestBodies")):
        yield "OA001"
    description: Final = operation.get("description")
    if not isinstance(description, str) or not description.strip():
        yield "OA002"
    responses: Final = _as_mapping(operation.get("responses"))
    if not any(_content_schema(_schema_container(responses.get(status), components, "responses")) for status in ("200", "201")):
        yield "OA003"


def violations(spec: Mapping[str, object]) -> tuple[Violation, ...]:
    paths: Final = _as_mapping(spec.get("paths"))
    components: Final = _as_mapping(spec.get("components"))
    return tuple(
        Violation(method.upper(), path, code)
        for path, operations in sorted(paths.items())
        for method, operation in sorted(_as_mapping(operations).items())
        if method in GATED_METHODS
        for code in _operation_codes(_as_mapping(operation), components)
    )  # comprehension-ok: one pass over path, method and code is the whole scan


def proxy_spec() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import app

    return _as_mapping(app.openapi())


def main(argv: list[str] = sys.argv[1:]) -> int:
    spec: Final = json.loads(open(argv[0]).read()) if argv else proxy_spec()
    for violation in violations(spec):
        print(f"{violation.method} {violation.path} {violation.code}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
