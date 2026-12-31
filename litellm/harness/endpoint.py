"""Per-session local model endpoint every CLI harness talks to.

The runtime inside the sandbox points its Anthropic / OpenAI base URL at this endpoint and
authenticates with a random per-session token. The endpoint either reverse-proxies to a LiteLLM
AI Gateway (gateway mode) or calls the LiteLLM SDK directly (SDK mode), and counts usage + cost.

starlette and uvicorn are optional: they are imported only when an endpoint starts.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import math
import secrets
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol

import httpx
import openai
from pydantic import ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.constants import (
    DEFAULT_POLLING_INTERVAL,
    HARNESS_ENDPOINT_HOST,
    HARNESS_ENDPOINT_REQUEST_TIMEOUT_SECONDS,
    HARNESS_ENDPOINT_STARTUP_TIMEOUT_SECONDS,
    HARNESS_PROCESS_KILL_GRACE_SECONDS,
    HARNESS_SESSION_TOKEN_BYTES,
)
from litellm.harness.context import CostTracker, GatewayTarget
from litellm.harness.errors import HarnessError, HarnessInstallFailed
from litellm.harness.types import Harness, Usage
from litellm.litellm_core_utils.core_helpers import decoded_json_object, has_attributes
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.types.litellm_params import STREAM_USAGE_INJECTED_FIELD
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.utils import ModelResponse

if TYPE_CHECKING:
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route
    from uvicorn import Config, Server

verbose_logger: Final = logging.getLogger("LiteLLM")
_JSON_VALUE_ADAPTER: Final = TypeAdapter(object, config=ConfigDict(strict=True))
_JSON_OBJECT_ADAPTER: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True))
_PORT_ADAPTER: Final = TypeAdapter(int, config=ConfigDict(strict=True))

MISSING_DEPS_MESSAGE = "litellm.harness needs starlette and uvicorn: pip install starlette uvicorn"

ROUTE_MESSAGES = "messages"
ROUTE_CHAT = "chat/completions"
ROUTE_RESPONSES = "responses"
POST_ROUTES = (ROUTE_MESSAGES, ROUTE_CHAT, ROUTE_RESPONSES)
ROUTE_PREFIXES: Final = ("", "/v1")

# What an SDK call or its stream can raise: LiteLLM maps provider failures onto openai's
# exception hierarchy; transport errors, bad request kwargs and unserializable chunks remain.
SDK_ERRORS: Final = (openai.OpenAIError, httpx.HTTPError, HarnessError, ValueError, TypeError)

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
DROPPED_REQUEST_HEADERS = HOP_BY_HOP_HEADERS | frozenset(
    (
        "authorization",
        "x-api-key",
        "accept-encoding",
    )
)
DROPPED_RESPONSE_HEADERS = HOP_BY_HOP_HEADERS | frozenset(("content-encoding",))
COST_HEADER = "x-litellm-response-cost"
SSE_MEDIA_TYPE = "text/event-stream"


class _ApplicationsModule(Protocol):
    """The starlette.applications attributes the endpoint uses."""

    Starlette: type[Starlette]


class _RoutingModule(Protocol):
    """The starlette.routing attributes the endpoint uses."""

    Route: type[Route]


class _ResponsesModule(Protocol):
    """The starlette.responses attributes the endpoint uses."""

    JSONResponse: type[JSONResponse]
    StreamingResponse: type[StreamingResponse]


class _UvicornModule(Protocol):
    Config: type[Config]
    Server: type[Server]


class _CapturesSignals(Protocol):
    capture_signals: Callable[[], contextlib.AbstractContextManager[None]]


class _InstallsSignalHandlers(Protocol):
    install_signal_handlers: Callable[[], None]


@dataclass(frozen=True)
class _ServerDeps:
    uvicorn: _UvicornModule
    applications: _ApplicationsModule
    routing: _RoutingModule
    responses: _ResponsesModule


def _load_server_deps() -> _ServerDeps:
    """Import starlette + uvicorn on demand; they are not litellm dependencies."""
    try:
        import uvicorn
        from starlette import applications, responses, routing
    except ImportError as e:
        raise HarnessInstallFailed(MISSING_DEPS_MESSAGE) from e
    return _ServerDeps(
        uvicorn=uvicorn,
        applications=applications,
        routing=routing,
        responses=responses,
    )


@dataclass
class UsageTracker:
    """Running token + cost totals for one session."""

    input_tokens: int = 0
    output_tokens: int = 0
    costs: CostTracker = field(default_factory=CostTracker)
    calls: int = 0

    def add(self, input_tokens: int = 0, output_tokens: int = 0, cost: float | None = None) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.costs.add(cost)
        self.calls += 1

    @property
    def cost(self) -> float | None:
        return self.costs.total

    def snapshot(self) -> Usage:
        return Usage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            calls=self.calls,
        )


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    return 0


def usage_from_mapping(usage: object) -> tuple[int, int]:
    """(input, output) from a usage dict using OpenAI or Anthropic/Responses field names."""
    if not isinstance(usage, Mapping):
        return 0, 0
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    return _as_int(input_tokens), _as_int(output_tokens)


@dataclass(frozen=True, slots=True)
class PromptCache:
    """Prompt tokens read from or written to the provider's cache. Anthropic's usage counts them outside input_tokens,
    while OpenAI's prompt_tokens and the Responses API's input_tokens already include them."""

    read_tokens: int = 0
    creation_tokens: int = 0
    outside_input: bool = False

    def prompt_tokens(self, input_tokens: int) -> int:
        if self.outside_input:
            return input_tokens + self.read_tokens + self.creation_tokens
        return input_tokens


NO_PROMPT_CACHE: Final = PromptCache()


def json_object(value: object) -> Mapping[str, object]:
    try:
        return _JSON_OBJECT_ADAPTER.validate_python(value)
    except ValidationError:
        return MappingProxyType({})


def prompt_cache_from_mapping(usage: object) -> PromptCache:
    """Cache token counts from a usage dict using OpenAI, Anthropic, or Responses field names."""
    fields: Final = json_object(usage)
    details: Final = json_object(fields.get("prompt_tokens_details", fields.get("input_tokens_details")))
    return PromptCache(
        read_tokens=_as_int(fields.get("cache_read_input_tokens") or details.get("cached_tokens")),
        creation_tokens=_as_int(
            fields.get("cache_creation_input_tokens")
            or details.get("cache_write_tokens")
            or details.get("cache_creation_tokens")
        ),
        outside_input="prompt_tokens" not in fields and "input_tokens_details" not in fields,
    )


def usage_mapping_of_body(body: object) -> Mapping[str, object]:
    fields: Final = json_object(body)
    usage: Final = json_object(fields.get("usage"))
    return usage if usage else json_object(json_object(fields.get("response")).get("usage"))


def usage_mapping_of_json(raw: bytes) -> Mapping[str, object]:
    try:
        return usage_mapping_of_body(_JSON_VALUE_ADAPTER.validate_python(json.loads(raw)))
    except ValueError:
        return MappingProxyType({})


class SSEUsageParser:
    """Collects token usage from an SSE byte stream as it passes through."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0
        self.prompt_cache = NO_PROMPT_CACHE
        self._buffer = b""

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            self._feed_line(line)

    def close(self) -> None:
        if self._buffer:
            self._feed_line(self._buffer)
            self._buffer = b""

    def _feed_line(self, line: bytes) -> None:
        text = line.strip()
        if not text.startswith(b"data:"):
            return
        payload = text[len(b"data:") :].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            event: Final[object] = _JSON_VALUE_ADAPTER.validate_python(json.loads(payload))
        except (ValueError, RecursionError):
            return
        if isinstance(event, Mapping):
            self.absorb(_JSON_OBJECT_ADAPTER.validate_python(event))

    def absorb(self, event: Mapping[str, object]) -> None:
        event_type = event.get("type")
        if event_type == "message_start":
            self._absorb_message_start(event)
        elif event_type == "message_delta":
            self._absorb_message_delta(event)
        elif event_type in ("response.completed", "response.incomplete"):
            self._absorb_response_completed(event)
        elif isinstance(event.get("usage"), Mapping):
            self._absorb_usage(event["usage"])

    def _absorb_message_start(self, event: Mapping[str, object]) -> None:
        self._absorb_usage(json_object(event.get("message")).get("usage"))

    def _absorb_message_delta(self, event: Mapping[str, object]) -> None:
        # message_delta output_tokens is cumulative for the whole message.
        self._absorb_usage(event.get("usage"))

    def _absorb_response_completed(self, event: Mapping[str, object]) -> None:
        self._absorb_usage(json_object(event.get("response")).get("usage"))

    def _absorb_usage(self, usage: object) -> None:
        self._set(*usage_from_mapping(usage))
        prompt_cache: Final = prompt_cache_from_mapping(usage)
        if prompt_cache.read_tokens or prompt_cache.creation_tokens:
            self.prompt_cache = prompt_cache

    def _set(self, input_tokens: int, output_tokens: int) -> None:
        if input_tokens:
            self.input_tokens = input_tokens
        if output_tokens:
            self.output_tokens = output_tokens


def compute_cost(
    model: str | None, input_tokens: int, output_tokens: int, prompt_cache: PromptCache = NO_PROMPT_CACHE
) -> float | None:
    """Cost from LiteLLM's price map, or None when the token price is unknown."""
    if not (input_tokens or output_tokens):
        return 0.0
    if not model:
        return None
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=prompt_cache.prompt_tokens(input_tokens),
            completion_tokens=output_tokens,
            cache_read_input_tokens=prompt_cache.read_tokens,
            cache_creation_input_tokens=prompt_cache.creation_tokens,
        )
        return float(prompt_cost) + float(completion_cost)
    except Exception:  # accounting must never break a call; the price-map lookup raises bare Exception
        verbose_logger.debug("harness endpoint: cost lookup failed for %s", model, exc_info=True)
        return None


def header_cost(headers: Mapping[str, str]) -> float | None:
    raw = headers.get(COST_HEADER)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def hidden_cost(response: object) -> float | None:
    hidden = getattr(response, "_hidden_params", None)
    if not isinstance(hidden, Mapping):
        return None
    try:
        cost = hidden.get("response_cost")
        return None if cost is None else float(cost)
    except (TypeError, ValueError):
        return None


def _cost_value(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    try:
        cost: Final = float(value)
    except (OverflowError, TypeError, ValueError):
        return None
    return cost if math.isfinite(cost) else None


def response_cost(response: ModelResponse) -> float | None:
    hidden: Final = json_object(getattr(response, "_hidden_params", None))
    additional_headers: Final = json_object(hidden.get("additional_headers"))
    gateway_cost: Final = _cost_value(additional_headers.get("llm_provider-x-litellm-response-cost"))
    if gateway_cost is not None:
        return gateway_cost
    recorded_cost: Final = _cost_value(hidden.get("response_cost"))
    if recorded_cost is not None:
        return recorded_cost
    try:
        calculated_cost: Final[object] = litellm.completion_cost(completion_response=response)
    except Exception:  # noqa: BLE001  # Price lookup raises bare Exception for unknown models.
        return None
    return _cost_value(calculated_cost)


def extract_token(headers: Mapping[str, str]) -> str | None:
    auth = headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[len("bearer ") :].strip()
    return headers.get("x-api-key")


def gateway_headers(
    incoming: Mapping[str, str],
    gateway: GatewayTarget,
    harness: Harness,
    metadata: Mapping[str, object] | None,
) -> Mapping[str, str]:
    """Incoming headers minus hop-by-hop/auth/x-litellm-*, plus gateway auth, tags, metadata."""
    kept = (
        (name, value)
        for name, value in incoming.items()
        if name.lower() not in DROPPED_REQUEST_HEADERS and not name.lower().startswith("x-litellm-")
    )
    metadata_json = json.dumps(dict(metadata), default=str) if metadata else None  # mutable-ok: for json.dumps
    metadata_header = (("x-litellm-spend-logs-metadata", metadata_json),) if metadata_json is not None else ()
    added = (
        ("authorization", f"Bearer {gateway.api_key}"),
        ("x-litellm-tags", f"harness,{harness.value}"),
        *metadata_header,
    )
    return MappingProxyType(dict(itertools.chain(kept, added)))


def response_headers(upstream: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType(
        {name: value for name, value in upstream.items() if name.lower() not in DROPPED_RESPONSE_HEADERS}
    )


def sanitize(message: str, secret_values: tuple[str | None, ...]) -> str:
    for value in secret_values:
        if value:
            message = message.replace(value, "***")
    return message


def error_status(exc: BaseException) -> int:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 400 <= status <= 599:
        return status
    return 500


def error_body(exc: BaseException, message: str) -> dict[str, dict[str, str]]:  # mutable-ok: JSONResponse body
    return {"error": {"type": type(exc).__name__, "message": message}}  # mutable-ok: JSONResponse body


class _DumpsModel(Protocol):
    def model_dump(self, *, mode: str, exclude_none: bool) -> object: ...


class _DumpsModelJson(Protocol):
    def model_dump_json(self) -> object: ...


def to_jsonable(obj: object) -> object:
    if has_attributes(obj, _DumpsModel, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, Mapping):
        return dict(obj)  # mutable-ok: plain-dict copy so json.dumps can serialize any Mapping
    return obj


def encode_anthropic_chunk(chunk: object) -> bytes:
    if isinstance(chunk, bytes):
        return chunk
    if isinstance(chunk, str):
        return chunk.encode()
    data = to_jsonable(chunk)
    event_type = data.get("type", "message") if isinstance(data, Mapping) else "message"
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()


def encode_chat_chunk(chunk: object) -> bytes:
    if has_attributes(chunk, _DumpsModelJson, "model_dump_json"):
        return f"data: {chunk.model_dump_json()}\n\n".encode()
    return f"data: {json.dumps(to_jsonable(chunk))}\n\n".encode()


def encode_responses_chunk(chunk: object) -> bytes:
    data = to_jsonable(chunk)
    event_type = data.get("type", "message") if isinstance(data, Mapping) else "message"
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()


STREAM_ENCODERS = MappingProxyType(
    {
        ROUTE_MESSAGES: encode_anthropic_chunk,
        ROUTE_CHAT: encode_chat_chunk,
        ROUTE_RESPONSES: encode_responses_chunk,
    }
)
STREAM_TRAILERS = MappingProxyType({ROUTE_CHAT: b"data: [DONE]\n\n"})


def route_of(path: str) -> str:
    stripped = path.strip("/")
    stripped = stripped.removeprefix("v1/")
    return stripped


def _noop() -> None:
    return None


def _signal_capture(server: object) -> _CapturesSignals | None:
    return server if has_attributes(server, _CapturesSignals, "capture_signals") else None


def _signal_handler_installer(server: object) -> _InstallsSignalHandlers | None:
    return server if has_attributes(server, _InstallsSignalHandlers, "install_signal_handlers") else None


class ModelEndpoint:
    """Local HTTP endpoint for one harness session. Use as an async context manager."""

    def __init__(
        self,
        harness: Harness,
        model: str | None,
        gateway: GatewayTarget | None,
        api_key: str | None = None,
        api_base: str | None = None,
        metadata: Mapping[str, object] | None = None,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.harness = harness
        self.model = model
        self.gateway = gateway
        self.api_key = api_key
        self.api_base = api_base
        self.metadata: Mapping[str, object] = MappingProxyType(dict(metadata or ()))
        self.token = secrets.token_urlsafe(HARNESS_SESSION_TOKEN_BYTES)
        self.usage = UsageTracker()
        self.port = 0
        self._injected_client = client
        self._deps: _ServerDeps | None = None
        self._client: httpx.AsyncClient | None = None
        self._server: Server | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def url(self) -> str:
        return f"http://{HARNESS_ENDPOINT_HOST}:{self.port}"

    async def __aenter__(self) -> ModelEndpoint:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def start(self) -> None:
        self._deps = _load_server_deps()
        if self.gateway is not None:
            self._client = self._gateway_client()
        self._server = self._build_server(self._deps)
        self._task = asyncio.create_task(self._server.serve())
        try:
            await asyncio.wait_for(self._wait_started(self._server), HARNESS_ENDPOINT_STARTUP_TIMEOUT_SECONDS)
        except BaseException:
            await self.stop()
            raise
        self.port = _PORT_ADAPTER.validate_python(self._server.servers[0].sockets[0].getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(BaseException):
                await self._task
            self._task = None
        # Never close the client: the shared cached one may still serve other requests,
        # and an injected one belongs to its caller.
        self._client = None

    def _gateway_client(self) -> httpx.AsyncClient:
        """LiteLLM's shared cached async client, unless one was injected."""
        if self._injected_client is not None:
            return self._injected_client
        handler = get_async_httpx_client(
            llm_provider=httpxSpecialProvider.AgentHarness,
            params={  # mutable-ok: get_async_httpx_client takes a dict params argument
                "timeout": HARNESS_ENDPOINT_REQUEST_TIMEOUT_SECONDS
            },
        )
        return handler.client

    async def _wait_started(self, server: Server) -> None:
        while not server.started:
            if self._task is not None and self._task.done():
                raise HarnessError("harness model endpoint failed to start")
            await asyncio.sleep(DEFAULT_POLLING_INTERVAL)

    def _build_server(self, deps: _ServerDeps) -> Server:
        config: Final = deps.uvicorn.Config(
            self._build_app(deps),
            host=HARNESS_ENDPOINT_HOST,
            port=0,
            log_config=None,
            log_level="warning",
            access_log=False,
            lifespan="off",
            timeout_graceful_shutdown=math.ceil(HARNESS_PROCESS_KILL_GRACE_SECONDS),
        )
        server: Final = deps.uvicorn.Server(config)
        # Never touch the host process's signal handlers.
        signal_capture: Final = _signal_capture(server)
        if signal_capture is not None:
            signal_capture.capture_signals = contextlib.nullcontext
        handler_installer: Final = _signal_handler_installer(server)
        if handler_installer is not None:
            handler_installer.install_signal_handlers = _noop
        return server

    def _build_app(self, deps: _ServerDeps) -> Starlette:
        Route = deps.routing.Route
        post_routes = tuple(
            Route(
                f"{prefix}/{route}",
                self._handle,
                methods=["POST"],  # mutable-ok: Starlette Route takes a methods list
            )
            for prefix, route in itertools.product(ROUTE_PREFIXES, POST_ROUTES)
        )
        get_routes = tuple(
            Route(f"{prefix}/models", self._models, methods=["GET"])  # mutable-ok: Starlette Route takes a methods list
            for prefix in ROUTE_PREFIXES
        )
        return deps.applications.Starlette(
            routes=[*post_routes, *get_routes]  # mutable-ok: Starlette takes a routes list
        )

    @property
    def _responses(self) -> _ResponsesModule:
        if self._deps is None:
            raise HarnessError("harness model endpoint is not started")
        return self._deps.responses

    def _authorized(self, request: Request) -> bool:
        token = extract_token(request.headers)
        return token is not None and secrets.compare_digest(token.encode(), self.token.encode())

    def _json(self, body: object, status_code: int = 200) -> Response:
        return self._responses.JSONResponse(body, status_code=status_code)

    def _unauthorized(self) -> Response:
        return self._json(
            {"error": {"type": "authentication_error", "message": "invalid token"}},  # mutable-ok: JSONResponse body
            401,
        )

    def _error(self, exc: BaseException, status_code: int | None = None) -> Response:
        message = sanitize(str(exc), self._secrets())
        return self._json(error_body(exc, message), status_code or error_status(exc))

    def _secrets(self) -> tuple[str | None, ...]:
        gateway_key = self.gateway.api_key if self.gateway else None
        return (gateway_key, self.api_key, self.token)

    async def _models(self, request: Request) -> Response:
        if not self._authorized(request):
            return self._unauthorized()
        entry = {"id": self.model, "object": "model", "created": 0, "owned_by": "litellm"}  # mutable-ok: JSON body
        data = (entry,) if self.model else ()
        return self._json({"object": "list", "data": data})  # mutable-ok: JSON response body for Starlette JSONResponse

    async def _handle(self, request: Request) -> Response:
        if not self._authorized(request):
            return self._unauthorized()
        try:
            parsed_body: Final[object] = _JSON_VALUE_ADAPTER.validate_python(json.loads(await request.body()))
        except ValueError as e:
            return self._error(e, 400)
        if not isinstance(parsed_body, dict):
            return self._error(ValueError("request body must be a JSON object"), 400)
        body: Final = _JSON_OBJECT_ADAPTER.validate_python(parsed_body)
        route = route_of(request.url.path)
        if self.gateway is not None:
            return await self._forward(request, route, body)
        return await self._call_sdk(route, body)

    def _cost_model(self, body: Mapping[str, object]) -> str | None:
        model = self.model or body.get("model")
        return model if isinstance(model, str) else None

    def _record(
        self,
        model: str | None,
        input_tokens: int,
        output_tokens: int,
        cost: float | None,
        prompt_cache: PromptCache,
    ) -> None:
        if cost is None:
            cost = compute_cost(model, input_tokens, output_tokens, prompt_cache)
        self.usage.add(input_tokens, output_tokens, cost)

    async def _forward(self, request: Request, route: str, body: Mapping[str, object]) -> Response:
        if self._client is None or self.gateway is None:
            raise HarnessError("gateway client is not started")
        if self.model:
            body = {**body, "model": self.model}  # mutable-ok: JSON request body re-sent upstream via httpx json=
        upstream_request = self._client.build_request(
            "POST",
            f"{self.gateway.api_base}/v1/{route}",
            json=body,
            headers=gateway_headers(request.headers, self.gateway, self.harness, self.metadata),
        )
        try:
            upstream = await self._client.send(upstream_request, stream=True)
        except httpx.HTTPError as e:
            return self._error(e, 502)
        return self._responses.StreamingResponse(
            self._relay(upstream, self._cost_model(body)),
            status_code=upstream.status_code,
            headers=response_headers(upstream.headers),
        )

    async def _relay(self, upstream: httpx.Response, model: str | None) -> AsyncIterator[bytes]:
        is_sse = SSE_MEDIA_TYPE in upstream.headers.get("content-type", "")
        parser = SSEUsageParser()
        collected = bytearray()
        try:
            async for chunk in upstream.aiter_bytes():
                if is_sse:
                    parser.feed(chunk)
                else:
                    collected.extend(chunk)
                yield chunk
        finally:
            await upstream.aclose()
            if upstream.status_code < 400:
                self._record_relayed(upstream, model, parser, is_sse, bytes(collected))

    def _record_relayed(
        self,
        upstream: httpx.Response,
        model: str | None,
        parser: SSEUsageParser,
        is_sse: bool,
        collected: bytes,
    ) -> None:
        if is_sse:
            parser.close()
            self._record(
                model, parser.input_tokens, parser.output_tokens, header_cost(upstream.headers), parser.prompt_cache
            )
            return
        usage: Final = usage_mapping_of_json(collected)
        self._record(model, *usage_from_mapping(usage), header_cost(upstream.headers), prompt_cache_from_mapping(usage))

    def _sdk_kwargs(
        self, body: Mapping[str, object]
    ) -> dict[str, object]:  # mutable-ok: SDK call kwargs, mutated by _invoke_sdk then splatted
        kwargs: dict[str, object] = {**body}  # mutable-ok: SDK call kwargs built from the JSON body, then overridden
        if self.model:
            kwargs["model"] = self.model
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        return kwargs

    async def _invoke_sdk(
        self,
        route: str,
        kwargs: dict[str, Any],  # mutable-ok: SDK call kwargs built by _sdk_kwargs
    ) -> object:
        if route == ROUTE_MESSAGES:
            return await litellm.anthropic.messages.acreate(**kwargs)
        if route == ROUTE_CHAT:
            if not kwargs.get("stream"):
                return await litellm.acompletion(**decoded_json_object(kwargs))
            requested_stream_options: Final = kwargs.get("stream_options")
            if requested_stream_options is not None and not isinstance(requested_stream_options, dict):
                return await litellm.acompletion(**{**kwargs, STREAM_USAGE_INJECTED_FIELD: True})
            stream_options = requested_stream_options or {}  # mutable-ok: empty default for a JSON field
            return await litellm.acompletion(
                **{
                    **kwargs,
                    "stream_options": {"include_usage": True, **stream_options},
                    STREAM_USAGE_INJECTED_FIELD: "include_usage" not in stream_options,
                }
            )
        return await litellm.aresponses(**decoded_json_object(kwargs))

    async def _call_sdk(self, route: str, body: Mapping[str, object]) -> Response:
        kwargs = self._sdk_kwargs(body)
        model = self._cost_model(kwargs)
        try:
            response = await self._invoke_sdk(route, kwargs)
        except SDK_ERRORS as e:
            verbose_logger.debug("harness endpoint: SDK call failed: %s", type(e).__name__)
            return self._error(e)
        if kwargs.get("stream") and isinstance(response, AsyncIterable):
            return self._responses.StreamingResponse(
                self._sdk_stream(route, response, model), media_type=SSE_MEDIA_TYPE
            )
        data: Final = to_jsonable(response)
        usage: Final = usage_mapping_of_body(data)
        self._record(model, *usage_from_mapping(usage), hidden_cost(response), prompt_cache_from_mapping(usage))
        return self._json(data)

    async def _sdk_stream(self, route: str, iterator: AsyncIterable[object], model: str | None) -> AsyncIterator[bytes]:
        encode = STREAM_ENCODERS[route]
        parser = SSEUsageParser()
        try:
            async for chunk in iterator:
                encoded = encode(chunk)
                parser.feed(encoded)
                yield encoded
            trailer = STREAM_TRAILERS.get(route)
            if trailer:
                yield trailer
        except SDK_ERRORS as e:
            message = sanitize(str(e), self._secrets())
            yield f"event: error\ndata: {json.dumps(error_body(e, message))}\n\n".encode()
        finally:
            parser.close()
            self._record(model, parser.input_tokens, parser.output_tokens, None, parser.prompt_cache)
