from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from prompt_cache_growth import Backend, assert_cached_tokens_grow_every_turn, backends, register, responses_sender
from proxy_client import ProxyClient
from sdk_clients import SdkClients

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]


class TestResponsesPromptCacheGrowsEveryTurn:
    @pytest.mark.parametrize("backend", backends("responses", "cached_tokens_grow_every_turn"))
    def test_responses_conversation_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, backend: Backend
    ) -> None:
        key: Final = resources.key()
        assert_cached_tokens_grow_every_turn(responses_sender(sdk, key, register(proxy, resources, backend)))
