"""Operations a server-held Moyai login may perform on behalf of a user."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Final

from fastapi import HTTPException
from starlette.routing import compile_path

from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, attribute_or_none
from litellm.llms.litellm_proxy.skills.constants import LITELLM_SKILL_ID_PREFIX
from litellm.proxy.auth.dpop import DPOP_JKT_METADATA_KEY
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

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
        if attribute_or_none(credential, "is_session_token") is not True:
            return None
        metadata: Final = as_str_mapping(attribute_or_none(credential, "metadata")) or {}
        if not isinstance(metadata.get(DPOP_JKT_METADATA_KEY), str):
            return None
        groups: Final = as_object_list(attribute_or_none(credential, "allowed_routes")) or ()
        if cls.RESOURCES.value in groups:
            return cls.RESOURCES
        # Older server-held sessions carried the generic llm_api_routes group.
        return cls.MODELS

    def allows_resource(self, method: str, route: str) -> bool:
        return self is HostedGrant.RESOURCES and any(
            verb == method and path.fullmatch(route) for verb, path in _RESOURCE_OPERATIONS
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
