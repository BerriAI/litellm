from __future__ import annotations

from typing import Final

import pytest
from lifecycle import ResourceManager
from models import LiteLLMParamsBody
from prompt_cache_growth import (
    assert_cached_tokens_grow_every_turn,
    chained_responses_sender,
    deployments,
    register,
)
from proxy_client import ProxyClient
from sdk_clients import SdkClients

pytestmark = [pytest.mark.e2e, pytest.mark.provider_live]


class TestPreviousResponseIdPromptCacheGrowsEveryTurn:
    @pytest.mark.parametrize("deployment", deployments("responses", "cached_tokens_grow_with_previous_response_id"))
    def test_responses_conversation_continued_by_previous_response_id_reads_more_cached_tokens_every_turn(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, deployment: LiteLLMParamsBody
    ) -> None:
        key: Final = resources.key()
        assert_cached_tokens_grow_every_turn(chained_responses_sender(sdk, key, register(proxy, resources, deployment)))
