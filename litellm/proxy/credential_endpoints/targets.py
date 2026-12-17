"""Operator-defined destinations for scoped credentials."""

import hashlib
import os
import re
from collections.abc import Mapping
from functools import lru_cache
from itertools import chain, combinations
from types import MappingProxyType
from typing import Final, Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator


class Target(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    id: str = Field(pattern=r"^[a-zA-Z0-9_.:-]{1,128}$")
    use: Literal["shell", "tool"] = "shell"
    host: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9.-]+\.[a-z][a-z0-9-]+$")
    port: int | None = Field(default=None, ge=1, le=65535)
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "GET"
    path: str | None = None
    operation: str = Field(default="default", pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    header: Literal["Authorization", "X-API-Key"] = "Authorization"
    tools: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_destination(self) -> "Target":
        if self.use == "tool":
            if (
                not self.host
                or not self.tools
                or self.header != "Authorization"
                or not re.fullmatch(r"/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]+/?", self.path or "")
                or any(not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,256}", tool) for tool in self.tools)
            ):
                raise ValueError("Supply the connector host, exact path and exposed tools")
        elif (
            self.port is not None
            or not self.host
            or self.tools
            or not self.path
            or self.path.count("{id}") > 1
            or not re.fullmatch(r"/(?:[a-zA-Z0-9_-]+|\{id\})(?:/(?:[a-zA-Z0-9_-]+|\{id\}))*", self.path)
        ):
            raise ValueError("Supply one exact HTTPS route, optionally with a numeric {id}")
        return self

    @property
    def authority(self) -> str:
        return f"{self.host}:{self.port}" if self.port else (self.host or "")

    @property
    def revision(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    def route(self, resource: str | None) -> str:
        if not self.path or ("{id}" in self.path) != (resource is not None):
            raise HTTPException(403, "Operation unavailable")
        if resource is not None and not re.fullmatch(r"[0-9]{1,32}", resource):
            raise HTTPException(403, "Invalid resource")
        return self.path.replace("{id}", resource or "")


def _overlap(left: Target, right: Target) -> bool:
    if left.host != right.host or left.method != right.method or not left.path or not right.path:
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
    tools: Final = tuple(chain.from_iterable(item.tools for item in entries))
    if len(targets) != len(entries) or len(tools) != len(set(tools)):
        raise HTTPException(503, "Ambiguous credential targets")
    routes: Final = (entry for entry in entries if entry.use == "shell")
    if any(_overlap(left, right) for left, right in combinations(routes, 2)):
        raise HTTPException(503, "Overlapping credential routes")
    return MappingProxyType(targets)


def registered_targets() -> Mapping[str, Target]:
    return _parse(os.getenv("LITELLM_CREDENTIAL_TARGETS", "[]"))


def require_target(use: str, target: str) -> Target:
    entry: Final = registered_targets().get(target)
    if not entry or entry.use != use:
        raise HTTPException(403, "Unregistered credential target")
    return entry
