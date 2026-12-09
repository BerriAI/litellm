import hashlib
import math
import os
import re
import time
from collections import OrderedDict
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Final, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from langchain_core.messages import SystemMessage

Label = Literal["production", "staging"]
VariableValue = str | int | float | bool
_PLACEHOLDER: Final = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
_TTL: Final = 5.0
_MAX_CACHE_ENTRIES: Final = 128


class ScalarVariable(BaseModel):
    type: Literal["str", "int", "float", "bool"]
    required: bool = True


class EnumVariable(BaseModel):
    type: Literal["enum"]
    values: list[str]
    required: bool = True


Variable = Annotated[ScalarVariable | EnumVariable, Field(discriminator="type")]


def _stringify(variable: Variable, value: VariableValue, name: str) -> str:
    if isinstance(variable, EnumVariable):
        if isinstance(value, str) and value in variable.values:
            return value
        raise ValueError(f"Variable {name!r} must be one of {variable.values!r}")
    kind = variable.type
    if kind == "str" and isinstance(value, str):
        return value
    if kind == "int" and type(value) is int:
        return str(value)
    if kind == "float" and type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(number):
                return str(number)
    if kind == "bool" and type(value) is bool:
        return "true" if value else "false"
    raise ValueError(f"Variable {name!r} must be {kind}")


class AgentPrompt(BaseModel):
    template: str
    variables: dict[str, Variable] = Field(default_factory=dict)
    output_schema: dict[str, object] | None = None

    def render(self, **variables: VariableValue) -> str:
        missing = {name for name, spec in self.variables.items() if spec.required and name not in variables}
        extra = variables.keys() - self.variables.keys()
        if missing or extra:
            errors: list[str] = []
            if missing:
                errors.append(f"Missing variables: {', '.join(sorted(missing))}")
            if extra:
                errors.append(f"Unknown variables: {', '.join(sorted(extra))}")
            raise ValueError("; ".join(errors))
        rendered = {
            name: _stringify(spec, variables[name], name) if name in variables else ""
            for name, spec in self.variables.items()
        }
        return _PLACEHOLDER.sub(lambda match: rendered[match[1]], self.template)

    def to_langchain_messages(self, **variables: VariableValue) -> list["SystemMessage"]:
        from langchain_core.messages import SystemMessage

        return [SystemMessage(content=self.render(**variables))]


class AgentParams(BaseModel):
    model_config = ConfigDict(strict=True)

    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    tools: list[dict[str, object]] | None = None


class AgentConfig(BaseModel):
    id: str
    agent: str
    name: str | None = None
    linked_agent: str | None = None
    version: int
    model: str
    params: AgentParams
    prompts: dict[str, AgentPrompt]
    author: str
    created_at: str
    message: str

    def prompt(self, name: str) -> AgentPrompt:
        if name not in self.prompts:
            raise KeyError(f"No prompt named {name!r} in config for {self.agent!r} (v{self.version})")
        return self.prompts[name]

    def to_langchain_messages(self, name: str = "system", /, **variables: VariableValue) -> list["SystemMessage"]:
        return self.prompt(name).to_langchain_messages(**variables)

    @property
    def metadata(self) -> dict[str, str | int]:
        return {"lens.config.id": self.id, "lens.config.version": self.version}


class _RuntimeConfig(BaseModel):
    model: str
    params: AgentParams
    prompts: dict[str, AgentPrompt]


class _RuntimeRevision(BaseModel):
    id: str
    agent: str
    name: str | None = None
    linked_agent: str | None = None
    version: int
    author: str
    created_at: str
    message: str
    config: _RuntimeConfig

    def as_config(self) -> AgentConfig:
        return AgentConfig(
            id=self.id,
            agent=self.agent,
            name=self.name or self.agent,
            linked_agent=self.agent if self.name is None else self.linked_agent,
            version=self.version,
            author=self.author,
            created_at=self.created_at,
            message=self.message,
            model=self.config.model,
            params=self.config.params,
            prompts=self.config.prompts,
        )


_CacheKey = tuple[str, bytes, str, Label | int]
_cache: Final[OrderedDict[_CacheKey, tuple[float, AgentConfig]]] = OrderedDict()
_lock: Final = Lock()


def _request_args(
    agent: str | None,
    name: str | None,
    label: Label,
    version: int | None,
    api_base: str | None,
    api_key: str | None,
) -> tuple[_CacheKey, dict[str, str | int], str]:
    base = (api_base if api_base is not None else os.getenv("LITELLM_PROXY_API_BASE", "")).strip().rstrip("/")
    key = (api_key if api_key is not None else os.getenv("LITELLM_PROXY_API_KEY", "")).strip()
    if not base or not key:
        raise ValueError("Set LITELLM_PROXY_API_BASE and LITELLM_PROXY_API_KEY, or pass api_base and api_key")
    url = urlsplit(base)
    if url.scheme not in {"https", "http"} or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("api_base must be an HTTP(S) gateway URL without credentials, query, or fragment")
    if url.path.endswith("/v1"):
        base = base[:-3]
    if (agent is None) == (name is None):
        raise ValueError("Pass either an agent or a prompt name")
    identifier = name if name is not None else agent
    if not identifier or not identifier.strip():
        raise ValueError("agent or prompt name must not be empty")
    if version is not None and (type(version) is not int or version < 1):
        raise ValueError("version must be a positive integer")
    if label not in ("production", "staging"):
        raise ValueError("label must be production or staging")
    selector: Label | int = label if version is None else version
    params: dict[str, str | int] = {"name" if name is not None else "agent": identifier}
    if version is None:
        params["label"] = label
    else:
        params["version"] = version
    return (f"{base}/lens/agents/config", hashlib.sha256(key.encode()).digest(), identifier, selector), params, key


def _cached(key: _CacheKey) -> AgentConfig | None:
    with _lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        deadline, config = entry
        if deadline <= time.monotonic():
            del _cache[key]
            return None
        _cache.move_to_end(key)
    return config.model_copy(deep=True)


def _remember(key: _CacheKey, response: httpx.Response, started: float) -> AgentConfig:
    response.raise_for_status()
    config = _RuntimeRevision.model_validate_json(response.content).as_config()
    with _lock:
        entry = _cache.get(key)
        deadline = started + _TTL
        if (entry is None or entry[0] <= deadline) and time.monotonic() < deadline:
            _cache[key] = (deadline, config.model_copy(deep=True))
            _cache.move_to_end(key)
            if len(_cache) > _MAX_CACHE_ENTRIES:
                _cache.popitem(last=False)
    return config


def get_agent_config(
    agent: str | None = None,
    label: Label = "production",
    version: int | None = None,
    *,
    name: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> AgentConfig:
    cache_key, params, key = _request_args(agent, name, label, version, api_base, api_key)
    cached = _cached(cache_key)
    if cached is not None:
        return cached
    started = time.monotonic()
    response = httpx.get(cache_key[0], params=params, headers={"Authorization": f"Bearer {key}"}, timeout=10.0)
    return _remember(cache_key, response, started)


async def aget_agent_config(
    agent: str | None = None,
    label: Label = "production",
    version: int | None = None,
    *,
    name: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
) -> AgentConfig:
    cache_key, params, key = _request_args(agent, name, label, version, api_base, api_key)
    cached = _cached(cache_key)
    if cached is not None:
        return cached
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(cache_key[0], params=params, headers={"Authorization": f"Bearer {key}"})
    return _remember(cache_key, response, started)
