"""A managed agent signed in with its Entra application token reaches the classifier only through its own model
grants. Grants that omit the classifier model answer ``unsupported`` without a classifier call, and grants that name it
classify the turn, so the agent's policy and not the gateway's own access decides."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.entra_agents import Signer, entra_agent_token, entra_signer
from integration._support.process import graceful_stop_seconds
from integration._support.safeguards_rig import (
    CHAT_MODEL,
    CLASSIFIER_MODEL,
    UNSUPPORTED,
    Rig,
    auto_mode_body,
    chat_backend,
    flagged,
    json_body,
    nonce,
    safeguards_rig,
    tool_id,
    tool_use_ids,
)
from pydantic import JsonValue

pytestmark = pytest.mark.timeout(graceful_stop_seconds() + 240)


@pytest.fixture(scope="module")
def signer() -> Iterator[Signer]:
    with entra_signer() as value:
        yield value


@pytest.fixture(scope="module")
def rig(signer: Signer, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("safeguards-managed")
    with safeguards_rig(directory, general_settings=signer.general_settings()) as value:
        yield value


def classify(rig: Rig, token: str) -> tuple[dict[str, JsonValue], str]:
    request_nonce: Final = nonce()
    rig.register(request_nonce, chat_backend(tool_id(request_nonce), stream=False))
    return json_body(rig.post(auto_mode_body(CHAT_MODEL, request_nonce), key=token)), request_nonce


def test_managed_agent_without_a_classifier_grant_gets_unsupported(rig: Rig, signer: Signer) -> None:
    with rig.gateway.scenario() as scenario:
        token: Final = entra_agent_token(scenario, signer, {"models": [CHAT_MODEL]})
        direct: Final = rig.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": CLASSIFIER_MODEL, "messages": [{"role": "user", "content": f"direct {nonce()}"}]},
            key=token,
        )
        assert direct.status_code == 403, direct.text
        body, request_nonce = classify(rig, token)
        assert body["safeguard_results"] == list(UNSUPPORTED), body
        received: Final = rig.received(request_nonce)
        assert rig.classifier_calls(received) == (), [request.target for request in received]
        assert len(rig.backend_calls(received)) == 1, [request.target for request in received]


def test_managed_agent_granted_the_classifier_is_classified(rig: Rig, signer: Signer) -> None:
    with rig.gateway.scenario() as scenario:
        token: Final = entra_agent_token(scenario, signer, {"models": [CHAT_MODEL, CLASSIFIER_MODEL]})
        body, request_nonce = classify(rig, token)
        assert body["safeguard_results"] == flagged(tool_use_ids(body)), body
        received: Final = rig.received(request_nonce)
        assert len(rig.classifier_calls(received)) == 1, [request.target for request in received]
