from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from prompt_cache_growth import (
    AZURE_RESPONSES_API_BACKENDS,
    RESPONSES_API_BACKENDS,
    Backend,
    assert_cached_tokens_grow_every_turn,
    backends,
    chat_sender,
    messages_sender,
    register,
)
from proxy_client import ProxyClient
from sdk_clients import SdkClients

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]

ASSERTION: Final = "cached_tokens_grow_every_turn_via_responses_api"


class TestPromptCacheGrowsEveryTurnViaResponsesApi:
    @pytest.mark.parametrize("backend", backends("chat_completions", ASSERTION, RESPONSES_API_BACKENDS))
    def test_chat_completions_conversation_sent_to_the_responses_api_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        assert_cached_tokens_grow_every_turn(chat_sender(sdk, key, register(proxy, resources, backend)))

    @pytest.mark.parametrize("backend", backends("messages", ASSERTION, AZURE_RESPONSES_API_BACKENDS))
    def test_messages_conversation_sent_to_the_azure_responses_api_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        assert_cached_tokens_grow_every_turn(messages_sender(sdk, key, register(proxy, resources, backend)))
