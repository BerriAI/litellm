"""
Token counter for Vertex AI Partner Models (Anthropic Claude, Meta Llama)

This handler provides token counting for partner models hosted on Vertex AI.
Unlike Gemini models which use Google's token counting API, partner models use
their respective publisher-specific count-tokens endpoints.
"""

import asyncio
import hashlib
import itertools
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

from litellm.anthropic_beta_headers_manager import aload_beta_headers_config, filter_and_transform_beta_headers
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.core_helpers import (
    decoded_json_object,
    drops_unsupported_params,
    json_contains,
    require_attributes,
    subscript,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.anthropic.common_utils import (
    OBJECT_LIST_ADAPTER,
    AnthropicModelInfo,
    anthropic_message_objects,
    context_management_betas,
    count_tokens_feature_betas,
    is_claude_model_target,
    json_message_without_provider_specific_fields,
    strip_unsigned_thinking_from_anthropic_messages,
    tools_without_custom_field,
)
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.llms.vertex_ai.common_utils import get_vertex_base_url
from litellm.llms.vertex_ai.responses.transformation import is_vertex_muse_model
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase, credential_cache_identity
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES, VertexPartnerProvider

_COUNT_TOKENS_PUBLISHERS: Final = (
    ("claude", "anthropic"),
    ("llama", "meta"),
    ("meta/", "meta"),
)


_REQUEST_MESSAGES: Final = TypeAdapter(Sequence[object])
_JSON_LIST: Final = TypeAdapter(list[JsonValue])
_CONTEXT_MANAGEMENT: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_DECODED_JSON: Final = TypeAdapter(object)
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_INPUT_TOKENS: Final = TypeAdapter(int)

_SERVER_TOOL_TYPE_PREFIX: Final = "web_search_"
_STAND_IN_NAME_PREFIX: Final = "litellm_stand_in_"
_PROBE_ANCHOR_NAME: Final = "litellm_probe_anchor"
_VERTEX_ANTHROPIC_VERSION: Final = "vertex-2023-10-16"
_OVERHEAD_PROBE_MESSAGES: Final = ({"role": "user", "content": "hi"},)
_NO_TOOL_CHOICE: Final = MappingProxyType({"type": "none"})
_SERVER_TOOL_OVERHEAD_TTL_SECONDS: Final = 24 * 60 * 60
_PROBE_REFUSAL_TTL_SECONDS: Final = 5 * 60
_RETRYABLE_CLIENT_ERROR_STATUSES: Final = frozenset({401, 408, 429})
_COUNT_TOKENS_TIMEOUT_SECONDS: Final = 30.0


def count_tokens_request_body(
    request_data: Mapping[str, object], model: str, drop_params: object
) -> Mapping[str, object]:
    claude: Final = is_claude_model_target("vertex_ai", model)
    messages: Final = request_data.get("messages")
    claude_messages: Final = (
        anthropic_message_objects(_JSON_LIST.validate_python(messages))
        if claude and isinstance(messages, list)
        else None
    )
    tools: Final = request_data.get("tools")
    return {
        **request_data,
        **(
            {}
            if claude_messages is None
            else {
                "messages": [
                    json_message_without_provider_specific_fields(message)
                    for message in strip_unsigned_thinking_from_anthropic_messages(claude_messages)
                ]
            }
        ),
        **(
            {
                "tools": tools_without_custom_field(
                    OBJECT_LIST_ADAPTER.validate_python(tools),
                    hoist_defer_loading=claude,
                    drop_custom=drops_unsupported_params(drop_params),
                )
            }
            if isinstance(tools, list)
            else {}
        ),
    }


class _SplitsOnSeparator(Protocol):
    def split(self, sep: str, /) -> object: ...


def _model_without_version_suffix(model: object) -> object:
    if not json_contains(model, "@"):
        return model
    return subscript(require_attributes(model, _SplitsOnSeparator, "split").split("@"), 0)


def count_tokens_publisher(model: str) -> str | None:
    if is_vertex_muse_model(model):
        return None
    return next((publisher for marker, publisher in _COUNT_TOKENS_PUBLISHERS if marker in model), None)


def _authorization(access_token: str) -> Mapping[str, str]:
    return {"Authorization": f"Bearer {access_token}"}


def count_tokens_headers(access_token: str, request_data: Mapping[str, object]) -> Mapping[str, str]:
    authorization: Final = _authorization(access_token)
    betas: Final = (
        *count_tokens_feature_betas(
            "vertex_ai", request_data, _REQUEST_MESSAGES.validate_python(request_data["messages"])
        ),
        *filter_and_transform_beta_headers(
            [
                *context_management_betas(_CONTEXT_MANAGEMENT.validate_python(request_data.get("context_management"))),
                *AnthropicModelInfo().thinking_betas(request_data.get("thinking")),
            ],
            "vertex_ai",
        ),
    )
    return {**authorization, "anthropic-beta": ",".join(betas)} if betas else authorization


class ServerToolOverheads(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: object) -> None: ...


_SERVER_TOOL_OVERHEADS: Final[ServerToolOverheads] = InMemoryCache(default_ttl=_SERVER_TOOL_OVERHEAD_TTL_SECONDS)
_SERVER_TOOL_PROBES: Final[ServerToolOverheads] = InMemoryCache(default_ttl=_PROBE_REFUSAL_TTL_SECONDS)


class JsonPoster(Protocol):
    async def post(self, url: str, *, json: object, headers: Mapping[str, str], timeout: float) -> httpx.Response: ...


@dataclass(frozen=True, slots=True)
class CountTokensEndpoints:
    count_url: str
    inference_url: str


@dataclass(frozen=True, slots=True)
class _ServerTool:
    type: str
    name: str
    deferred: bool
    index: int

    @property
    def stand_in_name(self) -> str:
        return f"{_STAND_IN_NAME_PREFIX}{self.name}"

    @property
    def stand_in(self) -> Mapping[str, object]:
        return _client_tool(self.stand_in_name, self.deferred)

    @property
    def probed(self) -> Mapping[str, object]:
        return {"type": self.type, "name": self.name, **_defer_loading(self.deferred)}

    def probe_tools(self, measured: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
        return (
            *(_client_tool(f"{_PROBE_ANCHOR_NAME}_{position}", deferred=False) for position in range(self.index)),
            measured,
            _client_tool(_PROBE_ANCHOR_NAME, deferred=False),
        )


@dataclass(frozen=True, slots=True)
class _ServerToolCost:
    overhead: int
    stand_in_name_cost: int

    def input_tokens(self, forced: bool) -> int:
        return self.overhead - self.stand_in_name_cost if forced else self.overhead


def _is_lasting_refusal(error: BaseException) -> bool:
    return (
        isinstance(error, httpx.HTTPStatusError)
        and 400 <= error.response.status_code < 500
        and error.response.status_code not in _RETRYABLE_CLIENT_ERROR_STATUSES
    )


@dataclass(frozen=True, slots=True)
class _ServerToolCostProbe:
    task: asyncio.Task[_ServerToolCost]
    started_at: float

    def reusable(self, now: float) -> bool:
        if not self.task.done():
            return self.task.get_loop() is asyncio.get_running_loop()
        if self.task.cancelled():
            return False
        error: Final = self.task.exception()
        return error is None or (_is_lasting_refusal(error) and now - self.started_at < _PROBE_REFUSAL_TTL_SECONDS)


class _CountTokensResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int


class _InferenceUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int


class _InferenceResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    usage: _InferenceUsage


def _defer_loading(deferred: bool) -> Mapping[str, bool]:
    return {"defer_loading": True} if deferred else {}


def _client_tool(name: str, deferred: bool) -> Mapping[str, object]:
    return {"name": name, "input_schema": {"type": "object"}, **_defer_loading(deferred)}


def _server_tool(index: int, tool: object) -> _ServerTool | None:
    if not isinstance(tool, dict):
        return None
    fields: Final = _JSON_OBJECT.validate_python(tool)
    tool_type: Final = fields.get("type")
    name: Final = fields.get("name")
    if isinstance(tool_type, str) and isinstance(name, str) and tool_type.startswith(_SERVER_TOOL_TYPE_PREFIX):
        return _ServerTool(type=tool_type, name=name, deferred=fields.get("defer_loading") is True, index=index)
    return None


def _stand_in_or_tool(index: int, tool: object) -> object:
    server_tool: Final = _server_tool(index, tool)
    return tool if server_tool is None else server_tool.stand_in


def _forced_tool_name(tool_choice: object) -> object:
    if not isinstance(tool_choice, dict):
        return None
    fields: Final = _JSON_OBJECT.validate_python(tool_choice)
    return fields.get("name") if fields.get("type") == "tool" else None


def _tool_choice_with_stand_in(tool_choice: object, server_tools: Sequence[_ServerTool]) -> object:
    forced_name: Final = _forced_tool_name(tool_choice)
    chosen: Final = next((tool for tool in server_tools if tool.name == forced_name), None)
    return (
        tool_choice if chosen is None else {**_JSON_OBJECT.validate_python(tool_choice), "name": chosen.stand_in_name}
    )


def _with_hoisted_defer_loading(request_data: Mapping[str, object], model: str) -> Mapping[str, object]:
    tools: Final = request_data.get("tools")
    if not isinstance(tools, list) or not is_claude_model_target("vertex_ai", model):
        return request_data
    return {
        **request_data,
        "tools": tools_without_custom_field(
            OBJECT_LIST_ADAPTER.validate_python(tools), hoist_defer_loading=True, drop_custom=False
        ),
    }


def _with_server_tool_stand_ins(
    request_data: Mapping[str, object],
) -> tuple[Mapping[str, object], tuple[_ServerTool, ...]]:
    tools: Final = request_data.get("tools")
    if not isinstance(tools, list):
        return request_data, ()
    tool_list: Final = OBJECT_LIST_ADAPTER.validate_python(tools)
    server_tools: Final = tuple(tool for tool in itertools.starmap(_server_tool, enumerate(tool_list)) if tool)
    if not server_tools:
        return request_data, ()
    return (
        {
            **request_data,
            "tools": list(itertools.starmap(_stand_in_or_tool, enumerate(tool_list))),
            **(
                {"tool_choice": _tool_choice_with_stand_in(request_data["tool_choice"], server_tools)}
                if "tool_choice" in request_data
                else {}
            ),
        },
        server_tools,
    )


async def _posted_json(client: JsonPoster, url: str, headers: Mapping[str, str], body: Mapping[str, object]) -> object:
    response: Final = await client.post(url, json=dict(body), headers=headers, timeout=_COUNT_TOKENS_TIMEOUT_SECONDS)
    return _DECODED_JSON.validate_python(response.json())


def _count_probe(model: str, tools: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {
        "model": model,
        "messages": list(_OVERHEAD_PROBE_MESSAGES),
        "tools": list(tools),
        "tool_choice": dict(_NO_TOOL_CHOICE),
    }


async def _probed_input_tokens(
    client: JsonPoster, url: str, headers: Mapping[str, str], body: Mapping[str, object]
) -> int:
    return _CountTokensResponse.model_validate(await _posted_json(client, url, headers, body)).input_tokens


async def _measured_server_tool_cost(
    client: JsonPoster,
    endpoints: CountTokensEndpoints,
    headers: Mapping[str, str],
    model: str,
    tool: _ServerTool,
) -> _ServerToolCost:
    billed: Final = await _posted_json(
        client,
        endpoints.inference_url,
        headers,
        {
            "anthropic_version": _VERTEX_ANTHROPIC_VERSION,
            "messages": list(_OVERHEAD_PROBE_MESSAGES),
            "tools": list(tool.probe_tools(tool.probed)),
            "tool_choice": dict(_NO_TOOL_CHOICE),
            "max_tokens": 1,
        },
    )
    stand_in_count, loaded_stand_in_count, loaded_same_name_count = await asyncio.gather(
        _probed_input_tokens(
            client, endpoints.count_url, headers, _count_probe(model, tool.probe_tools(tool.stand_in))
        ),
        _probed_input_tokens(
            client,
            endpoints.count_url,
            headers,
            _count_probe(model, tool.probe_tools(_client_tool(tool.stand_in_name, deferred=False))),
        ),
        _probed_input_tokens(
            client,
            endpoints.count_url,
            headers,
            _count_probe(model, tool.probe_tools(_client_tool(tool.name, deferred=False))),
        ),
    )
    return _ServerToolCost(
        overhead=_InferenceResponse.model_validate(billed).usage.input_tokens - stand_in_count,
        stand_in_name_cost=loaded_stand_in_count - loaded_same_name_count,
    )


async def _server_tool_cost(
    client: JsonPoster,
    endpoints: CountTokensEndpoints,
    access_token: str,
    credentials: VERTEX_CREDENTIALS_TYPES | None,
    model: str,
    tool: _ServerTool,
    overheads: ServerToolOverheads,
    probes: ServerToolOverheads,
    now: float,
) -> _ServerToolCost:
    measured_key: Final = f"{endpoints.count_url}|{endpoints.inference_url}|{tool.type}|{tool.name}|{tool.deferred}"
    measured: Final = overheads.get_cache(measured_key)
    if isinstance(measured, _ServerToolCost):
        return measured
    credential: Final = hashlib.sha256((credential_cache_identity(credentials) or "").encode()).hexdigest()
    probe_key: Final = f"{measured_key}|{tool.index}|{credential}"
    cached: Final = probes.get_cache(probe_key)
    probe: Final = (
        cached
        if isinstance(cached, _ServerToolCostProbe) and cached.reusable(now)
        else _ServerToolCostProbe(
            asyncio.create_task(
                _measured_server_tool_cost(client, endpoints, _authorization(access_token), model, tool)
            ),
            started_at=now,
        )
    )
    if probe is not cached:
        probes.set_cache(probe_key, probe)
    cost: Final = await asyncio.shield(probe.task)
    overheads.set_cache(measured_key, cost)
    return cost


async def count_input_tokens(
    client: JsonPoster,
    endpoints: CountTokensEndpoints,
    access_token: str,
    credentials: VERTEX_CREDENTIALS_TYPES | None,
    request_data: Mapping[str, object],
    model: str,
    drop_params: object,
    server_tool_overheads: ServerToolOverheads = _SERVER_TOOL_OVERHEADS,
    server_tool_probes: ServerToolOverheads = _SERVER_TOOL_PROBES,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    counted_request, server_tools = _with_server_tool_stand_ins(_with_hoisted_defer_loading(request_data, model))
    counted: Final = await _posted_json(
        client,
        endpoints.count_url,
        count_tokens_headers(access_token, request_data),
        count_tokens_request_body(counted_request, model, drop_params),
    )
    costs: Final = await asyncio.gather(
        *(
            _server_tool_cost(
                client,
                endpoints,
                access_token,
                credentials,
                model,
                tool,
                server_tool_overheads,
                server_tool_probes,
                clock(),
            )
            for tool in server_tools
        )
    )
    forced_name: Final = _forced_tool_name(request_data.get("tool_choice"))
    return _INPUT_TOKENS.validate_python(decoded_json_object(counted).get("input_tokens", 0)) + sum(
        cost.input_tokens(forced=tool.name == forced_name) for tool, cost in zip(server_tools, costs, strict=True)
    )


class VertexAIPartnerModelsTokenCounter(VertexBase):
    """
    Token counter for Vertex AI Partner Models.

    Handles token counting for models like Claude (Anthropic) and Llama (Meta)
    that are available through Vertex AI's partner model program.
    """

    def _get_publisher_for_model(self, model: str) -> str:
        publisher: Final = count_tokens_publisher(model)
        if publisher is None:
            raise ValueError(f"Unknown partner model: {model}")
        return publisher

    def _build_count_tokens_endpoint(
        self,
        model: str,
        project_id: str,
        vertex_location: str,
        api_base: str | None = None,
    ) -> str:
        """
        Build the count-tokens endpoint URL for a partner model.

        Args:
            model: The model name
            project_id: Google Cloud project ID
            vertex_location: Vertex AI location (e.g., "us-east5")
            api_base: Optional custom API base URL

        Returns:
            Full endpoint URL for the count-tokens API
        """
        publisher: Final = self._get_publisher_for_model(model)

        # Use custom api_base if provided, otherwise construct default
        base_url: Final = api_base or get_vertex_base_url(vertex_location)

        # Construct the count-tokens endpoint
        # Format: /v1/projects/{project}/locations/{location}/publishers/{publisher}/models/count-tokens:rawPredict
        endpoint: Final = join_api_base(
            base_url,
            f"v1/projects/{project_id}/locations/{vertex_location}/"
            f"publishers/{publisher}/models/count-tokens:rawPredict",
        )

        return endpoint

    @staticmethod
    def _strip_version_suffix(model: str) -> str:
        """
        Strip version suffixes (e.g. @default, @20251001) from model names.

        The Vertex AI count-tokens endpoint rejects model names that include
        version suffixes — for example, "claude-sonnet-4-6@default" returns
        "not supported for token counting" while "claude-sonnet-4-6" works.
        """
        if "@" in model:
            return model.split("@")[0]
        return model

    async def handle_count_tokens_request(
        self,
        model: str,
        request_data: Mapping[str, object],
        litellm_params: dict[str, Any],
    ) -> dict[str, object]:
        """
        Handle token counting request for a Vertex AI partner model.

        Args:
            model: The model name
            request_data: Request payload (Anthropic Messages API format)
            litellm_params: LiteLLM parameters containing credentials, project, location

        Returns:
            Dict containing token count information

        Raises:
            ValueError: If required parameters are missing or invalid
        """
        # Strip version suffixes (@default, @20251001, etc.) — the Vertex AI
        # count-tokens endpoint does not accept versioned model names.
        model = self._strip_version_suffix(model)
        if "model" in request_data:
            requested_model: Final = request_data["model"]
            request_data = {
                **request_data,
                "model": (
                    self._strip_version_suffix(requested_model)
                    if isinstance(requested_model, str)
                    else _model_without_version_suffix(requested_model)
                ),
            }

        # Validate request
        if "messages" not in request_data:
            raise ValueError("messages required for token counting")

        # Extract Vertex AI credentials and settings
        vertex_credentials: Final = self.get_vertex_ai_credentials(litellm_params)
        vertex_project: Final = self.get_vertex_ai_project(litellm_params)

        # Check for count_tokens specific location override
        vertex_count_tokens_location: Final = litellm_params.get("vertex_count_tokens_location")
        vertex_location_raw: Final = self.get_vertex_ai_location(litellm_params)

        # Determine final location with precedence:
        # 1. vertex_count_tokens_location (if provided)
        # 2. vertex_location (if provided)
        # 3. Default to us-east5 for Claude models when no location is set
        # Supported regions: us-east5, europe-west1, asia-southeast1
        # https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/count-tokens
        if vertex_count_tokens_location:
            vertex_location: str = vertex_count_tokens_location
        elif vertex_location_raw:
            vertex_location = vertex_location_raw
        elif "claude" in model.lower():
            vertex_location = "us-east5"
        else:
            vertex_location = "us-east5"

        # Get access token and resolved project ID
        access_token, project_id = await self._ensure_access_token_async(
            credentials=vertex_credentials,
            project_id=vertex_project,
            custom_llm_provider="vertex_ai",
        )

        # Build the endpoint URL
        endpoint_url: Final = self._build_count_tokens_endpoint(
            model=model,
            project_id=project_id,
            vertex_location=vertex_location,
            api_base=litellm_params.get("api_base"),
        )

        if request_data.get("context_management") is not None:
            await aload_beta_headers_config()

        from litellm import LlmProviders

        input_tokens: Final = await count_input_tokens(
            client=get_async_httpx_client(llm_provider=LlmProviders.VERTEX_AI),
            endpoints=CountTokensEndpoints(
                count_url=endpoint_url,
                inference_url=self.create_vertex_url(
                    vertex_location=self.get_vertex_region(vertex_location_raw, model),
                    vertex_project=project_id,
                    partner=VertexPartnerProvider.claude,
                    stream=False,
                    model=model,
                    api_base=litellm_params.get("api_base"),
                ),
            ),
            access_token=access_token,
            credentials=vertex_credentials,
            request_data=request_data,
            model=model,
            drop_params=litellm_params.get("drop_params"),
        )
        return {"input_tokens": input_tokens, "tokenizer_used": "vertex_ai_partner_models"}
