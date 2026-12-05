"""Operations a server-held Moyai login may perform on behalf of a user."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException
from starlette.routing import compile_path

from litellm.litellm_core_utils.core_helpers import as_object_list, attribute_or_none
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth

_MODEL_OPERATIONS: Final = frozenset(
    (method, prefix + path)
    for prefix in ("", "/v1")
    for method, path in (
        ("GET", "/models"),
        ("POST", "/chat/completions"),
        ("POST", "/responses"),
        ("POST", "/responses/compact"),
    )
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

    def require_operation(self, method: str | None, route: str) -> Literal["model", "resource"]:
        if (method, route) in _MODEL_OPERATIONS:
            return "model"
        if self is HostedGrant.RESOURCES and any(
            verb == method and path.fullmatch(route) for verb, path in _RESOURCE_OPERATIONS
        ):
            return "resource"
        raise HTTPException(403, "This operation is outside the scope of the Gateway sign-in")


def require_hosted_model_request(body: Mapping[str, object]) -> None:
    model: Final = body.get("model")
    if (isinstance(model, str) and model.startswith("a2a/")) or may_name_litellm_mcp_gateway(
        as_object_list(body.get("tools"))
    ):
        raise HTTPException(403, "Use the delegated resource endpoint for this operation")
