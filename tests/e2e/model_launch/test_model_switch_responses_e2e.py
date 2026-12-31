"""Live e2e on /v1/responses: a conversation another model started keeps going on the launch model, and the other way round.

A router fallback, a user picking another model, or a new release replacing the old one all hand a history written by
one model to another. Each case holds two turns on the model that writes the history and two on the one that reads it,
over the previous model in the family, the same model on its fallback backend, and a model of another family."""

from __future__ import annotations

import pytest
from e2e_metadata import Mode, Route
from lifecycle import ResourceManager
from llm_translation.sdk_clients import SdkClients
from model_launch.launch_models import Switch
from model_launch.launch_params import register_switch, switches
from model_launch.replayed_history import (
    assert_switched_conversation_continues,
    hold_switched_responses_conversation,
    older_release_switch_gap,
)
from proxy_client import ProxyClient

pytestmark = pytest.mark.e2e


class TestModelSwitch:
    @switches(Route.RESPONSES, Mode.STREAM, known_failure=older_release_switch_gap)
    def test_streamed_responses_conversation_switches_model(
        self, proxy: ProxyClient, resources: ResourceManager, sdk: SdkClients, switch: Switch
    ) -> None:
        writer, reader = register_switch(proxy, resources, switch)
        assert_switched_conversation_continues(
            lambda: hold_switched_responses_conversation(sdk.openai(resources.key()), writer, reader, stream=True)
        )
