"""
Helper functions for appending A2A agents to model lists.

Used by proxy model endpoints to make agents appear in UI alongside models.
"""

from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.agents import AgentResponse
from litellm.types.proxy.management_endpoints.model_management_endpoints import (
    ModelGroupInfoProxy,
)


async def _agents_as_models(caller: UserAPIKeyAuth) -> tuple[AgentResponse, ...]:
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import AgentRequestHandler, RestrictedAgentAccess
    from litellm.proxy.agent_endpoints.governed_access import agents_for_discovery

    access: Final = await AgentRequestHandler.resolve_agent_access(user_api_key_auth=caller)
    legacy: Final = (
        tuple(
            agent
            for agent_id in access.agent_ids
            if (agent := global_agent_registry.get_agent_by_id(agent_id)) is not None
        )
        if isinstance(access, RestrictedAgentAccess)
        else ()
    )
    return await agents_for_discovery(legacy, caller)


async def append_agents_to_model_group(
    model_groups: list[ModelGroupInfoProxy],
    user_api_key_dict: UserAPIKeyAuth,
) -> list[ModelGroupInfoProxy]:
    """
    Append A2A agents to model groups list for UI display.

    Converts agents to model format with "a2a/<agent-name>" naming
    so they appear in playground and work with LiteLLM routing.
    """
    try:
        model_groups.extend(
            ModelGroupInfoProxy(
                model_group=f"a2a/{agent.agent_name}",
                mode="chat",
                providers=["a2a"],
            )
            for agent in await _agents_as_models(user_api_key_dict)
        )
    except Exception as e:
        verbose_proxy_logger.debug("Error appending agents to model_group/info: %s", e)

    return model_groups


async def append_agents_to_model_info(
    models: list[dict[str, object]],
    user_api_key_dict: UserAPIKeyAuth,
) -> list[dict[str, object]]:
    """
    Append A2A agents to model info list for UI display.

    Converts agents to model format with "a2a/<agent-name>" naming
    so they appear in models page and work with LiteLLM routing.
    """
    try:
        models.extend(
            {
                "model_name": f"a2a/{agent.agent_name}",
                "litellm_params": {
                    "model": f"a2a/{agent.agent_name}",
                    "custom_llm_provider": "a2a",
                },
                "model_info": {
                    "id": agent.agent_id,
                    "mode": "chat",
                    "db_model": True,
                    "created_by": agent.created_by,
                    "created_at": agent.created_at,
                    "updated_at": agent.updated_at,
                },
            }
            for agent in await _agents_as_models(user_api_key_dict)
        )
    except Exception as e:
        verbose_proxy_logger.debug("Error appending agents to v2/model/info: %s", e)

    return models
