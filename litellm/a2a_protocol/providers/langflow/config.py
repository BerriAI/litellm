from typing import TYPE_CHECKING
from litellm._providers import providers as _shared_providers

_lazy_providers = _shared_providers.bound(globals())
from collections.abc import AsyncIterator

from litellm.a2a_protocol.litellm_completion_bridge.handler import (
    A2A_USER_API_KEY_HASH_PARAM,
    A2ACompletionBridgeHandler,
)
from litellm.a2a_protocol.providers.base import BaseA2AProviderConfig

if TYPE_CHECKING:
    from litellm.llms.langflow.a2a import merge_a2a_session_into_litellm_params


class LangFlowA2AConfig(BaseA2AProviderConfig):
    """A2A bridge for LangFlow: scopes contextId to the authenticated key as the
    LangFlow session_id, then uses completion."""

    async def handle_non_streaming(
        self,
        request_id: str,
        params: dict[str, object],
        api_base: str | None = None,
        **kwargs,
    ) -> dict[str, object]:
        litellm_params = kwargs.get("litellm_params")
        if not litellm_params:
            raise ValueError(
                "litellm_params is required for LangFlowA2AConfig (must contain custom_llm_provider and model)"
            )
        litellm_params = _lazy_providers.merge_a2a_session_into_litellm_params(
            litellm_params, params, litellm_params.get(A2A_USER_API_KEY_HASH_PARAM)
        )
        return await A2ACompletionBridgeHandler.handle_non_streaming(
            request_id=request_id,
            params=params,
            litellm_params=litellm_params,
            api_base=api_base,
            _skip_a2a_provider_routing=True,
        )

    async def handle_streaming(
        self,
        request_id: str,
        params: dict[str, object],
        api_base: str | None = None,
        **kwargs,
    ) -> AsyncIterator[dict[str, object]]:
        litellm_params = kwargs.get("litellm_params")
        if not litellm_params:
            raise ValueError(
                "litellm_params is required for LangFlowA2AConfig (must contain custom_llm_provider and model)"
            )
        litellm_params = _lazy_providers.merge_a2a_session_into_litellm_params(
            litellm_params, params, litellm_params.get(A2A_USER_API_KEY_HASH_PARAM)
        )
        async for chunk in A2ACompletionBridgeHandler.handle_streaming(
            request_id=request_id,
            params=params,
            litellm_params=litellm_params,
            api_base=api_base,
            _skip_a2a_provider_routing=True,
        ):
            yield chunk


def __getattr__(name: str) -> object:
    return getattr(_lazy_providers, name)
