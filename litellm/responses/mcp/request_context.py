"""
The per-request context an MCP gateway handler needs.

Listing and executing MCP tools both need the caller's identity, their MCP auth
headers, and the request's trace/tag identifiers. Every gateway surface resolves
the same set from its own kwargs, so resolving it in one place keeps a new
surface from silently dropping a field: omitting the auth headers, for instance,
still executes the tool, just with no credentials.
"""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from pydantic import TypeAdapter
from typing_extensions import NotRequired, ReadOnly, TypedDict

from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.reasoning_effort_capability import model_group_from_metadata

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


async def resolve_inference_mcp_auth(raw_auth: object) -> "UserAPIKeyAuth | None":
    if raw_auth is None:
        return None
    from litellm.proxy.mcp_server.ui_session_utils import acting_user_auth
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    auth: Final = require_attributes(raw_auth, UserAPIKeyAuth, "dashboard_model_access_auth")
    session: Final = auth.dashboard_model_access_auth()
    if session.mcp_explicit_grants_only or any(
        scope is not None
        for scope in (
            session.object_permission,
            session.object_permission_id,
            session.mcp_toolset_id,
            session.mcp_session_resource_server_ids,
        )
    ):
        return auth
    acting: Final = await acting_user_auth(session)
    if acting is session:
        return acting
    return acting.model_copy(
        update={
            "end_user_id": session.end_user_id,
            "mcp_authorization_is_admission_credential": bool(session.api_key),
        }
    )


class _AuthCarryingMetadata(TypedDict):
    """The one key this module reads out of a request's ``metadata`` / ``litellm_metadata``."""

    user_api_key_auth: ReadOnly[NotRequired["UserAPIKeyAuth | None"]]


@dataclass(frozen=True, slots=True)
class MCPRequestContext:
    """Everything a gateway handler must forward to MCP tool listing and execution."""

    user_api_key_auth: "UserAPIKeyAuth | None"
    mcp_auth_header: str | None = None
    mcp_server_auth_headers: dict[str, dict[str, str]] | None = None
    oauth2_headers: dict[str, str] | None = None
    raw_headers: dict[str, str] | None = None
    request_tags: list[str] | None = None
    litellm_trace_id: str | None = None
    litellm_call_id: str | None = None
    guardrail_context: Mapping[str, object] | None = None

    @classmethod
    def resolve(
        cls,
        kwargs: Mapping[str, Any],
        tools: Iterable[object] | None,
        mcp_auth: "UserAPIKeyAuth | None" = None,
    ) -> "MCPRequestContext":
        """
        Build the context from a gateway handler's kwargs.

        ``user_api_key_auth`` is read from both metadata keys because routes differ:
        LITELLM_METADATA_ROUTES (``/v1/messages``, ``/responses``) carry it in
        ``litellm_metadata`` while ``/chat/completions`` uses ``metadata``.
        """
        from litellm.responses.mcp.litellm_proxy_mcp_handler import (
            LiteLLM_Proxy_MCP_Handler,
        )
        from litellm.responses.utils import ResponsesAPIRequestUtils

        user_api_key_auth: Final = cls.caller_auth(kwargs)

        (
            mcp_auth_header,
            mcp_server_auth_headers,
            oauth2_headers,
            raw_headers,
        ) = ResponsesAPIRequestUtils.extract_mcp_headers_from_request(
            secret_fields=kwargs.get("secret_fields"),
            tools=tools,
            mcp_auth=mcp_auth,
        )

        return cls(
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            request_tags=LiteLLM_Proxy_MCP_Handler.get_parent_request_tags(dict(kwargs)),
            litellm_trace_id=kwargs.get("litellm_trace_id"),
            litellm_call_id=kwargs.get("litellm_call_id"),
            guardrail_context=cls.resolve_guardrail_context(kwargs),
        )

    @staticmethod
    def caller_auth(kwargs: Mapping[str, Any]) -> "UserAPIKeyAuth | None":
        litellm_metadata: Final[_AuthCarryingMetadata] = kwargs.get("litellm_metadata") or {}
        metadata: Final[_AuthCarryingMetadata] = kwargs.get("metadata") or {}
        return (
            kwargs.get("user_api_key_auth")
            or litellm_metadata.get("user_api_key_auth")
            or metadata.get("user_api_key_auth")
        )

    @staticmethod
    def resolve_guardrail_context(kwargs: Mapping[str, object]) -> Mapping[str, object]:
        metadata_keys: Final = (
            "guardrails",
            "guardrail_config",
            "_guardrail_pipelines",
            "_pipeline_managed_guardrails",
            "applied_policies",
            "policy_sources",
            "tags",
        )
        buckets: Final = tuple(
            TypeAdapter(dict[str, object]).validate_python(kwargs[key])
            for key in ("litellm_metadata", "metadata")
            if isinstance(kwargs.get(key), Mapping)
        )
        sources: Final = (*buckets, kwargs)
        metadata: Final = MappingProxyType(
            {
                **MappingProxyType(
                    {
                        key: deepcopy(value)
                        for bucket in buckets
                        for key, value in bucket.items()
                        if key in metadata_keys
                    }
                ),
                "guardrails": deepcopy(
                    tuple(
                        selection
                        for source in sources
                        for selection in TypeAdapter(list[object]).validate_python(source.get("guardrails") or ())
                    )
                ),
                "guardrail_config": deepcopy(
                    {
                        key: value
                        for source in sources
                        for key, value in TypeAdapter(dict[str, object])
                        .validate_python(source.get("guardrail_config") or MappingProxyType({}))
                        .items()
                    }
                ),
            }
        )
        model_group: Final = model_group_from_metadata(kwargs.get("litellm_metadata"), kwargs.get("metadata"))
        return MappingProxyType(
            {
                **MappingProxyType({key: kwargs[key] for key in ("model",) if key in kwargs}),
                **({"model_group": model_group} if model_group is not None else {}),
                "metadata": metadata,
            }
        )
