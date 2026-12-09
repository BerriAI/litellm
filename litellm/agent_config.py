import asyncio
import hashlib
import math
import os
import re
import time
from collections import OrderedDict
from concurrent.futures import Future
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Final, Literal, cast
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired, TypedDict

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
    reasoning_effort: str | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None


class _JsonSchema(TypedDict):
    name: str
    schema: dict[str, object]


class _ResponseFormat(TypedDict):
    type: Literal["json_schema"]
    json_schema: _JsonSchema


class CompletionKwargs(TypedDict):
    model: str
    messages: list[dict[str, str]]
    metadata: dict[str, str | int]
    temperature: NotRequired[float]
    max_tokens: NotRequired[int]
    top_p: NotRequired[float]
    tools: NotRequired[list[dict[str, object]]]
    response_format: NotRequired[_ResponseFormat]
    reasoning_effort: NotRequired[str]
    stop: NotRequired[str | list[str]]
    seed: NotRequired[int]
    presence_penalty: NotRequired[float]
    frequency_penalty: NotRequired[float]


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

    def completion_kwargs(self, prompt_name: str = "system", /, **variables: VariableValue) -> CompletionKwargs:
        """Render a system message and return model, parameters, and Lens linkage for completion."""
        prompt = self.prompt(prompt_name)
        kwargs: CompletionKwargs = {
            "model": self.model,
            "messages": [{"role": "system", "content": prompt.render(**variables)}],
            "metadata": self.metadata,
        }
        if self.params.temperature is not None:
            kwargs["temperature"] = self.params.temperature
        if self.params.max_tokens is not None:
            kwargs["max_tokens"] = self.params.max_tokens
        if self.params.top_p is not None:
            kwargs["top_p"] = self.params.top_p
        if self.params.tools is not None:
            kwargs["tools"] = self.params.tools
        if self.params.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.params.reasoning_effort
        if self.params.stop is not None:
            kwargs["stop"] = self.params.stop
        if self.params.seed is not None:
            kwargs["seed"] = self.params.seed
        if self.params.presence_penalty is not None:
            kwargs["presence_penalty"] = self.params.presence_penalty
        if self.params.frequency_penalty is not None:
            kwargs["frequency_penalty"] = self.params.frequency_penalty
        if prompt.output_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": prompt_name, "schema": prompt.output_schema},
            }
        return kwargs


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


class AgentConfigError(Exception):
    """A Lens configuration request failed."""

    def __init__(self, status_code: int | None, reason: str) -> None:
        self.status_code = status_code
        self.reason = reason
        super().__init__(
            f"Lens configuration request failed{f' (HTTP {status_code})' if status_code else ''}: {reason}"
        )


_CacheKey = tuple[str, bytes, str, str, Label | int, str | None]
_FlightKey = tuple[_CacheKey, float]
_cache: Final[OrderedDict[_CacheKey, tuple[float, AgentConfig]]] = OrderedDict()
_lock: Final = Lock()
_flights: Final[dict[_FlightKey, Future[AgentConfig]]] = {}
_fetch_tasks: Final[set[asyncio.Task[AgentConfig]]] = set()


def _request_args(
    agent: str | None,
    name: str | None,
    label: Label,
    version: int | None,
    api_base: str | None,
    api_key: str | None,
    team: str | None,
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
    if team is not None:
        params["team"] = team
    if version is None:
        params["label"] = label
    else:
        params["version"] = version
    return (
        (
            f"{base}/lens/agents/config",
            hashlib.sha256(key.encode()).digest(),
            "name" if name is not None else "agent",
            identifier,
            selector,
            team,
        ),
        params,
        key,
    )


def _start_fetch(flight_key: _FlightKey, refresh: bool) -> tuple[Future[AgentConfig], bool]:
    with _lock:
        key = flight_key[0]
        if not refresh and (entry := _cache.get(key)) is not None and entry[0] > time.monotonic():
            _cache.move_to_end(key)
            cached: Future[AgentConfig] = Future()
            cached.set_result(entry[1])
            return cached, False
        if (pending := _flights.get(flight_key)) is not None:
            return pending, False
        fetch: Future[AgentConfig] = Future()
        _flights[flight_key] = fetch
        return fetch, True


def _finish_fetch(flight_key: _FlightKey, fetch: Future[AgentConfig], result: AgentConfig | BaseException) -> None:
    with _lock:
        del _flights[flight_key]
        if isinstance(result, BaseException):
            fetch.set_exception(result)
        else:
            fetch.set_result(result)


def decode_agent_config(response: httpx.Response) -> AgentConfig:
    response.raise_for_status()
    return _RuntimeRevision.model_validate_json(response.content).as_config()


def _remember(key: _CacheKey, response: httpx.Response, started: float) -> AgentConfig:
    config = decode_agent_config(response)
    with _lock:
        entry = _cache.get(key)
        deadline = started + _TTL
        if (entry is None or entry[0] <= deadline) and time.monotonic() < deadline:
            _cache[key] = (deadline, config.model_copy(deep=True))
            _cache.move_to_end(key)
            if len(_cache) > _MAX_CACHE_ENTRIES:
                _cache.popitem(last=False)
    return config


def _recover(cache_key: _CacheKey, error: httpx.HTTPError, enabled: bool) -> AgentConfig:
    if enabled and (
        isinstance(error, httpx.TransportError)
        or isinstance(error, httpx.HTTPStatusError)
        and error.response.status_code >= 500
    ):
        with _lock:
            if (entry := _cache.get(cache_key)) is not None:
                _cache.move_to_end(cache_key)
                return entry[1].model_copy(deep=True)
    if isinstance(error, httpx.HTTPStatusError):
        reason = error.response.reason_phrase
        try:
            payload = cast(object, error.response.json())
        except ValueError:
            pass
        else:
            if isinstance(payload, dict) and isinstance(
                detail := cast("dict[str, object]", payload).get("detail"), str
            ):
                reason = detail
        raise AgentConfigError(error.response.status_code, reason) from None
    reason = "Gateway request timed out" if isinstance(error, httpx.TimeoutException) else "Could not reach the gateway"
    raise AgentConfigError(None, reason) from None


async def _fetch_async(flight_key: _FlightKey, params: dict[str, str | int], key: str) -> AgentConfig:
    cache_key, timeout = flight_key
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(cache_key[0], params=params, headers={"Authorization": f"Bearer {key}"})
    return _remember(cache_key, response, started)


def get_agent_config(
    agent: str | None = None,
    label: Label = "production",
    version: int | None = None,
    *,
    name: str | None = None,
    team: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    timeout: float = 10.0,
    refresh: bool = False,
    fallback: bool = False,
) -> AgentConfig:
    """Fetch a Lens prompt by name (or legacy agent), using the gateway URL and key.

    Defaults to `LITELLM_PROXY_API_BASE` and `LITELLM_PROXY_API_KEY` for connection settings.
    The production label is cached for five seconds, as are other selectors. Set
    `refresh=True` to bypass the cache after a promotion or rollback. HTTP operations
    time out after 10 seconds by default. Set `fallback=True` to allow a last-known-good
    result on transport errors or 5xx responses, regardless of its age while cached.
    By default Lens searches the gateway key's team; pass `team=` to select a
    different team if the key is authorized. Request failures raise `AgentConfigError`.

    Example: `litellm.completion(**litellm.get_agent_config(name="support").completion_kwargs())`.
    """
    cache_key, params, key = _request_args(agent, name, label, version, api_base, api_key, team)
    flight_key = (cache_key, timeout)
    fetch, leader = _start_fetch(flight_key, refresh)
    if leader:
        started = time.monotonic()
        try:
            response = httpx.get(
                cache_key[0], params=params, headers={"Authorization": f"Bearer {key}"}, timeout=timeout
            )
            result: AgentConfig | BaseException = _remember(cache_key, response, started)
        except BaseException as error:
            result = error
        _finish_fetch(flight_key, fetch, result)
    try:
        return fetch.result().model_copy(deep=True)
    except httpx.HTTPError as error:
        return _recover(cache_key, error, fallback)


async def aget_agent_config(
    agent: str | None = None,
    label: Label = "production",
    version: int | None = None,
    *,
    name: str | None = None,
    team: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    timeout: float = 10.0,
    refresh: bool = False,
    fallback: bool = False,
) -> AgentConfig:
    """Fetch a Lens prompt asynchronously with the same cache and options as get_agent_config."""
    cache_key, params, key = _request_args(agent, name, label, version, api_base, api_key, team)
    flight_key = (cache_key, timeout)
    fetch, leader = _start_fetch(flight_key, refresh)
    if leader:

        def publish(task: asyncio.Task[AgentConfig]) -> None:
            _fetch_tasks.discard(task)
            try:
                result: AgentConfig | BaseException = task.result()
            except BaseException as error:
                result = error
            _finish_fetch(flight_key, fetch, result)

        task = asyncio.create_task(_fetch_async(flight_key, params, key))
        _fetch_tasks.add(task)
        task.add_done_callback(publish)
    waiting = asyncio.wrap_future(fetch)
    try:
        return (await asyncio.shield(waiting)).model_copy(deep=True)
    except asyncio.CancelledError:
        waiting.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        raise
    except httpx.HTTPError as error:
        return _recover(cache_key, error, fallback)
