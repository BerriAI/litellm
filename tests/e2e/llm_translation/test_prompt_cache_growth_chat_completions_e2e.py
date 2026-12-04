from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from models import LiteLLMParamsBody
from prompt_cache_growth import assert_cached_tokens_grow_every_turn, chat_sender, deployments, register
from proxy_client import ProxyClient
from sdk_clients import SdkClients

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]


class TestChatCompletionsPromptCacheGrowsEveryTurn:
    @pytest.mark.parametrize("deployment", deployments("chat_completions", "cached_tokens_grow_every_turn"))
    def test_chat_completions_conversation_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, deployment: LiteLLMParamsBody
    ) -> None:
        key: Final = resources.key()
        assert_cached_tokens_grow_every_turn(chat_sender(sdk, key, register(proxy, resources, deployment)))
