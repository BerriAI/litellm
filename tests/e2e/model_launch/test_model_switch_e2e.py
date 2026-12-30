"""Live e2e: a conversation another model started keeps going on the launch model, and the other way round.

A router fallback, a user picking another model, or a new release replacing the old one all hand a history written by
one model to another. Each case holds two turns on the model that writes the history and two on the one that reads it,
over the previous model in the family, the same model on its fallback backend, and a model of another family."""

from __future__ import annotations

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import Switch
from model_launch.launch_params import register, switches
from model_launch.replayed_history import (
    assert_switched_conversation_continues,
    hold_switched_chat_conversation,
    hold_switched_messages_conversation,
    hold_switched_responses_conversation,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


def _register_both(proxy: ProxyClient, resources: ResourceManager, switch: Switch) -> tuple[str, str]:
    return (
        register(proxy, resources, switch.writer, switch.writer_route),
        register(proxy, resources, switch.reader, switch.reader_route),
    )


class TestModelSwitch:
    @switches(Route.RESPONSES, Mode.STREAM)
    def test_streamed_responses_conversation_switches_model(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = _register_both(proxy, resources, switch)
        assert_switched_conversation_continues(
            lambda: hold_switched_responses_conversation(sdk.openai(resources.key()), writer, reader)
        )

    @switches(Route.CHAT_COMPLETIONS, Mode.STREAM)
    def test_streamed_chat_conversation_switches_model(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = _register_both(proxy, resources, switch)
        assert_switched_conversation_continues(
            lambda: hold_switched_chat_conversation(sdk.openai(resources.key()), writer, reader)
        )

    @switches(Route.MESSAGES, Mode.STREAM)
    def test_streamed_messages_conversation_switches_model(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = _register_both(proxy, resources, switch)
        assert_switched_conversation_continues(
            lambda: hold_switched_messages_conversation(sdk.anthropic(resources.key()), writer, reader)
        )
