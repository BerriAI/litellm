"""Operator-registered HTTPS operations that a scoped credential may authenticate."""

import hashlib
import os
import re
from collections.abc import Mapping
from functools import lru_cache
from importlib.util import find_spec
from itertools import combinations
from types import MappingProxyType
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

# The first hosted client already sends this literal. Keep it valid during client upgrades.
PLACEHOLDERS: Final = ("litellm-placeholder", "moyai-placeholder")


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")
    host: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]+\.[a-z][a-z0-9-]+$")
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    path: str = Field(pattern=r"^/(?:[a-zA-Z0-9_-]+|\{id\})(?:/(?:[a-zA-Z0-9_-]+|\{id\}))*$")
    header: Literal["Authorization", "X-API-Key"] = "Authorization"

    @field_validator("path")
    @classmethod
    def one_resource(cls, path: str) -> str:
        if path.count("{id}") > 1:
            raise ValueError("Supply one exact HTTPS route, optionally with a numeric {id}")
        return path

    @property
    def revision(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def route(self, resource: str | None) -> str:
        if ("{id}" in self.path) != (resource is not None):
            raise HTTPException(403, "Operation unavailable")
        if resource is not None and not re.fullmatch(r"[0-9]{1,32}", resource):
            raise HTTPException(403, "Invalid resource")
        return self.path.replace("{id}", resource or "")

    def header_value(self, value: str) -> str:
        return f"Bearer {value}" if self.header == "Authorization" else value


def _overlap(left: Target, right: Target) -> bool:
    if left.host != right.host or left.method != right.method:
        return False
    first, second = left.path.split("/"), right.path.split("/")
    if len(first) != len(second):
        return False
    return all(
        a == b or (a == "{id}" and b.isdigit() and len(b) <= 32) or (b == "{id}" and a.isdigit() and len(a) <= 32)
        for a, b in zip(first, second, strict=True)
    )


@lru_cache(maxsize=1)
def _parse(raw: str) -> Mapping[str, Target]:
    try:
        entries: Final = TypeAdapter(list[Target]).validate_json(raw)
    except ValidationError:
        raise HTTPException(503, "Invalid credential target configuration") from None
    targets: Final = {item.id: item for item in entries}
    if len(targets) != len(entries):
        raise HTTPException(503, "Ambiguous credential targets")
    if any(_overlap(left, right) for left, right in combinations(entries, 2)):
        raise HTTPException(503, "Overlapping credential routes")
    return MappingProxyType(targets)


def registered_targets() -> Mapping[str, Target]:
    return _parse(os.getenv("LITELLM_CREDENTIAL_TARGETS", "[]"))


def resolver_endpoint() -> str | None:
    if not os.getenv("LITELLM_CREDENTIAL_JWKS") or find_spec("opensandbox") is None:
        return None
    endpoint: Final = os.getenv("LITELLM_CREDENTIAL_RESOLVER_ENDPOINT") or os.getenv("PROXY_BASE_URL", "")
    return endpoint.rstrip("/") if endpoint.startswith("https://") else None
