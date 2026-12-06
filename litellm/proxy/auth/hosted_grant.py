"""Operations a server-held Moyai login may perform on behalf of a user."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException
from starlette.routing import compile_path

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.llms.litellm_proxy.skills.constants import LITELLM_SKILL_ID_PREFIX
from litellm.proxy._types import (
    ANTHROPIC_MODEL_ROUTES,
    GOOGLE_MODEL_ROUTES,
    MODEL_LIST_ROUTES,
    RAG_ROUTES,
    LiteLLMRoutes,
)
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway
from litellm.rust_bridge._rust import auth_managed_route
from litellm.types.llms.watsonx import WatsonXAIEndpoint

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

_MODEL_ROUTES: Final = frozenset(
    (
        *LiteLLMRoutes.openai_routes.value,
        *ANTHROPIC_MODEL_ROUTES,
        *GOOGLE_MODEL_ROUTES,
        *RAG_ROUTES,
        *LiteLLMRoutes.apply_guardrail_routes.value,
        *LiteLLMRoutes.model_info_routes.value,
    )
).intersection(LiteLLMRoutes.llm_api_routes.value)
_MODEL_PATHS: Final = tuple(
    compile_path(path.removesuffix("*") + "{subpath:path}" if path.endswith("*") else path)[0]
    for path in _MODEL_ROUTES
    if "{" in path or path.endswith("*")
)
_PROVIDER_PREFIXES: Final = tuple(LiteLLMRoutes.mapped_pass_through_routes.value)
_PROVIDER_PREDICTION_PATHS: Final = tuple(
    compile_path(path)[0]
    for path in (
        "/nvidia_nim/{model:path}/v1/infer",
        "/nvidia_nim/v2/models/{model}/infer",
        "/cohere/v1/chat",
        "/cohere/v2/chat",
        "/cohere/v1/embed",
        "/cohere/v2/embed",
        "/cohere/v1/generate",
        "/anthropic/v1/count_tokens",
        "/gemini/countTokens",
        "/deepgram/v1/listen",
        "/deepgram/v1/speak",
        "/assemblyai/v2/transcript",
        "/eu.assemblyai/v2/transcript",
        "/azure_speech/speechtotext/transcriptions:transcribe",
        "/azure_speech/speech/recognition/{mode}/cognitiveservices/v1",
        *(f"/watsonx{path.value}" for path in WatsonXAIEndpoint if "/text/" in path.value),
    )
)
_VERTEX_PREDICTION: Final = re.compile(
    r"/(?:vertex_ai|vertex-ai)/v1(?:beta1)?/projects/[^/]+/locations/[^/]+/(?:publishers/[^/]+/models|endpoints)/[^/]+:"
    r"(?:countTokens|generateContent|streamGenerateContent|predict|predictLongRunning|rawPredict|streamRawPredict)"
)
_RESOURCE_OPERATIONS: Final = tuple(
    (method, compile_path(path)[0])
    for method, path in (
        ("GET", "/mcp-rest/tools/list"),
        ("POST", "/mcp-rest/tools/call"),
        ("GET", "/skill-hub/skills"),
        ("GET", "/skill-hub/skills/{name}"),
        ("GET", "/skill-hub/skills/{name}/archive"),
        ("POST", "/skill-hub/skills/upload"),
        ("GET", "/agents"),
        ("POST", "/a2a/{agent_id}/message/send"),
    )
)


class HostedGrant(str, Enum):
    MODELS = "hosted_model_routes"
    RESOURCES = "moyai.resources"

    @property
    def oauth_scope(self) -> str | None:
        return self.value if self is HostedGrant.RESOURCES else None

    @classmethod
    def from_credential(cls, credential: UserAPIKeyAuth) -> HostedGrant | None:
        groups: Final = as_object_list(attribute_or_none(credential, "allowed_routes")) or ()
        if cls.RESOURCES.value in groups:
            return cls.RESOURCES
        return cls.MODELS if cls.MODELS.value in groups else None

    def allows_resource(self, method: str, route: str) -> bool:
        return self is HostedGrant.RESOURCES and any(
            verb == method and path.fullmatch(route) for verb, path in _RESOURCE_OPERATIONS
        )


def _matches_model_route(method: str, route: str) -> bool:
    if route in MODEL_LIST_ROUTES or route in LiteLLMRoutes.model_info_routes.value or route == "/auto_router/session":
        return method == "GET"
    if route not in _MODEL_ROUTES and not any(path.fullmatch(route) for path in _MODEL_PATHS):
        return False
    if auth_managed_route(route) == "model":
        return method == "POST"
    return True


def is_hosted_model_route(method: str, route: str) -> bool:
    prefix: Final = next((p for p in _PROVIDER_PREFIXES if route.startswith(p + "/")), None)
    if prefix is None:
        return _matches_model_route(method, route)
    if any(part in (".", "..") for part in route.split("/")):
        return False
    if _matches_model_route(method, route):
        return True
    upstream: Final = route[len(prefix) :]
    if _matches_model_route(method, upstream):
        return True
    if method == "GET":
        return route == f"/watsonx{WatsonXAIEndpoint.AVAILABLE_MODELS.value}"
    if method != "POST":
        return False
    if prefix == "/bedrock":
        from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import BEDROCK_ENDPOINT_ACTIONS

        model, _, operation = upstream.removeprefix("/model/").rpartition("/")
        return upstream.startswith("/model/") and bool(model) and operation in BEDROCK_ENDPOINT_ACTIONS
    return bool(_VERTEX_PREDICTION.fullmatch(route)) or any(
        path.fullmatch(route) for path in _PROVIDER_PREDICTION_PATHS
    )


def _messages_names_gateway_resource(body: Mapping[str, object]) -> bool:
    container: Final = as_str_mapping(body.get("container")) or {}
    for skill in as_object_list(container.get("skills")) or ():
        skill_id = (as_str_mapping(skill) or {}).get("skill_id")
        if isinstance(skill_id, str) and skill_id.startswith(LITELLM_SKILL_ID_PREFIX):
            return True
    servers: Final = (as_str_mapping(server) or {} for server in as_object_list(body.get("mcp_servers")) or ())
    return may_name_litellm_mcp_gateway({"type": "mcp", "server_url": server.get("url")} for server in servers)


def require_hosted_model_request(body: Mapping[str, object], url_model: object = None) -> None:
    model: Final = body.get("model")
    agent_call: Final = any(isinstance(name, str) and name.startswith("a2a/") for name in (model, url_model))
    messages_resource: Final = _messages_names_gateway_resource(body)
    if agent_call or messages_resource or may_name_litellm_mcp_gateway(as_object_list(body.get("tools"))):
        raise HTTPException(403, "Use the delegated resource endpoint for this operation")
