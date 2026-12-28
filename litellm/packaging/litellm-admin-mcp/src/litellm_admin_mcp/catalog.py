"""Shared route selection for the standalone connector and gateway permissions."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
import re


@dataclass(frozen=True)
class Operation:
    name: str
    method: str
    path: str
    operation_id: str
    summary: str
    read_only_override: bool | None = None
    category: str = "management"

    @property
    def read_only(self) -> bool:
        return self.method == "GET" if self.read_only_override is None else self.read_only_override


# Stable names for existing clients, signed-out discovery, and special request/response handlers.
OPERATIONS = tuple(Operation(**entry) for entry in json.loads(
    files("litellm_admin_mcp").joinpath("operations.json").read_text()
))
BY_NAME = {operation.name: operation for operation in OPERATIONS}
BY_ROUTE = {(operation.method, operation.path): operation for operation in OPERATIONS}


@lru_cache(maxsize=4096)
def operation_for(method: str, path: str, category: str | None, operation_id: str, summary: str) -> Operation | None:
    alias = BY_ROUTE.get((method, path))
    if alias is not None:
        return alias if category in (None, alias.category) else None
    if category not in {"management", "scim"} or method not in {"GET", "POST", "PATCH", "PUT", "DELETE"}:
        return None
    if not operation_id or not re.fullmatch(r"/(?:[A-Za-z0-9._~-]+|\{\w+\})(?:/(?:[A-Za-z0-9._~-]+|\{\w+\}))*", path):
        return None
    if any(part in {".", ".."} for part in path.split("/")) or path.startswith("/public/"):
        return None
    # Bind the name to the verb and route even when paths normalize to the same identifier.
    stem = re.sub(r"[^a-z0-9]+", "_", (method + path).lower()).strip("_")
    if re.fullmatch(r"/[a-z0-9]+(?:/[a-z0-9]+)*", path) and len(stem) <= 64 and stem not in BY_NAME:
        return Operation(stem, method, path, operation_id, summary or stem, category=category)
    suffix = sha256(f"{method} {path}".encode()).hexdigest()[:12]
    return Operation(f"{stem[:51]}_{suffix}", method, path, operation_id, summary or stem, category=category)


def discover(paths: dict) -> dict[str, Operation]:
    operations = {}
    for path, methods in paths.items():
        for verb, entry in methods.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("operationId"), str):
                continue
            item = operation_for(verb.upper(), path, entry.get("x-litellm-route-category"),
                                 entry["operationId"], entry.get("summary") or "")
            if item is None:
                continue
            if item.name in operations:
                raise ValueError("Duplicate management tool name")
            operations[item.name] = item
    return operations
