"""Live e2e on non-streamed /v1/chat/completions: a conversation another model started keeps going on the launch model,
and the other way round.

The streamed legs are in `test_model_switch_chat_e2e.py`. A non-streamed reply goes through another response builder,
so the history the reader gets back can differ from the streamed one."""

from __future__ import annotations

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import Switch
from model_launch.launch_params import register_switch, switches
from model_launch.replayed_history import (
    assert_switched_conversation_continues,
    hold_switched_chat_conversation,
    unsigned_thinking_refusal_gap,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestModelSwitch:
    @switches(Route.CHAT_COMPLETIONS, Mode.NONSTREAM, known_failure=unsigned_thinking_refusal_gap)
    def test_chat_conversation_switches_model(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = register_switch(proxy, resources, switch)
        assert_switched_conversation_continues(
            lambda: hold_switched_chat_conversation(sdk.openai(resources.key()), writer, reader, stream=False)
        )
