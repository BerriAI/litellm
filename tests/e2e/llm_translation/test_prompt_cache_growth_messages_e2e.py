from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from prompt_cache_growth import Deployment, assert_cached_tokens_grow_every_turn, deployments, messages_sender, register
from proxy_client import ProxyClient
from sdk_clients import SdkClients

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]


class TestMessagesPromptCacheGrowsEveryTurn:
    @pytest.mark.parametrize("deployment", deployments("messages", "cached_tokens_grow_every_turn"))
    def test_messages_conversation_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, deployment: Deployment
    ) -> None:
        key: Final = resources.key()
        assert_cached_tokens_grow_every_turn(messages_sender(sdk, key, register(proxy, resources, deployment)))
