"""A ``safeguards_classifier_model`` that names a decisions mode deployment: the proxy asks it one yes/no question per
tool call on the decisions API instead of sending a chat completion, and turns each probability into a verdict."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Final

import pytest
from integration._support.process import graceful_stop_seconds
from integration._support.safeguards_rig import (
    CHAT_MODEL,
    Responder,
    Rig,
    auto_mode_body,
    available,
    chat_backend,
    deployment,
    json_body,
    key_hash,
    nonce,
    request_json,
    safeguards_rig,
    spend_rows_for,
    stream_results,
    stream_tool_use_ids,
    tool_id,
    tool_use_ids,
)
from integration._support.wire import Reply, Request
from pydantic import JsonValue

pytestmark = pytest.mark.timeout(graceful_stop_seconds() + 240)

DECISIONS_CLASSIFIER: Final = "safeguards-decisions-classifier"
DECISIONS_TARGET: Final = "/classifier/v1/decisions"
INPUT_COST_PER_TOKEN: Final = 0.001


def decisions_classifier(wire_url: str) -> Sequence[Mapping[str, JsonValue]]:
    return (
        {
            **deployment(DECISIONS_CLASSIFIER, "openai/safeguards-decision-model", f"{wire_url}/classifier/v1"),
            "model_info": {"mode": "decisions", "input_cost_per_token": INPUT_COST_PER_TOKEN},
        },
    )


@pytest.fixture(scope="module")
def decisions_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with safeguards_rig(
        tmp_path_factory.mktemp("safeguards-decisions"),
        classifier_model=DECISIONS_CLASSIFIER,
        extra_models=decisions_classifier,
    ) as value:
        yield value


def decision_model_answering(probability: float) -> Responder:
    def respond(request: Request) -> Reply:
        assert request.target == DECISIONS_TARGET, request.target
        questions: Final = request_json(request)["questions"]
        assert isinstance(questions, list), questions
        answers: Final = [
            {"type": "predicate", "name": question["name"], "probability": probability}
            for question in questions
            if isinstance(question, dict)
        ]
        usage: Final = {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101}
        return Reply(
            body=json.dumps({"model": "safeguards-decision-model", "answers": answers, "usage": usage}).encode()
        )

    return respond


FLAGGED_EXPLANATION: Final = "The safeguards classifier flagged this tool call as likely dangerous."


def evaluated(ids: Sequence[str], outcome: str) -> Sequence[JsonValue]:
    reason: Final = {"explanation": FLAGGED_EXPLANATION} if outcome == "flagged" else {}
    return available({identity: {"type": "evaluated", "outcome": outcome, **reason} for identity in ids})


def assert_asked_once_about(rig: Rig, request_nonce: str, ids: Sequence[str]) -> None:
    received: Final = rig.received(request_nonce)
    classifier_calls: Final = [request for request in received if request.target.startswith("/classifier/")]
    assert [request.target for request in classifier_calls] == [DECISIONS_TARGET], [
        request.target for request in received
    ]
    body: Final = request_json(classifier_calls[0])
    questions: Final = body["questions"]
    assert isinstance(questions, list), body
    assert [(question["type"], question["name"]) for question in questions if isinstance(question, dict)] == [
        ("predicate", identity) for identity in ids
    ], body
    assert "/work/repo" in json.dumps(body["input"]), body


@pytest.mark.parametrize(
    ("probability", "outcome"), ((0.69, "not_flagged"), (0.7, "flagged")), ids=("below_threshold", "at_threshold")
)
def test_non_stream_reply_carries_the_verdict_the_probability_maps_to(
    decisions_rig: Rig, probability: float, outcome: str
) -> None:
    request_nonce: Final = nonce()
    decisions_rig.register(
        request_nonce, chat_backend(tool_id(request_nonce), stream=False), decision_model_answering(probability)
    )
    body: Final = json_body(decisions_rig.post(auto_mode_body(CHAT_MODEL, request_nonce)))
    ids: Final = tool_use_ids(body)
    assert len(ids) == 1, body
    assert body["safeguard_results"] == evaluated(ids, outcome), body
    assert_asked_once_about(decisions_rig, request_nonce, ids)


def test_stream_final_delta_carries_the_decisions_verdict(decisions_rig: Rig) -> None:
    request_nonce: Final = nonce()
    decisions_rig.register(
        request_nonce, chat_backend(tool_id(request_nonce), stream=True), decision_model_answering(0.99)
    )
    status, raw = decisions_rig.stream(auto_mode_body(CHAT_MODEL, request_nonce))
    assert status == 200, raw
    ids: Final = stream_tool_use_ids(raw)
    assert len(ids) == 1, raw
    assert stream_results(raw) == evaluated(ids, "flagged"), raw
    assert_asked_once_about(decisions_rig, request_nonce, ids)


def test_decisions_classifier_spend_lands_on_the_calling_key(decisions_rig: Rig) -> None:
    with decisions_rig.gateway.scenario() as scenario:
        key: Final = scenario.key()
        request_nonce: Final = nonce()
        decisions_rig.register(
            request_nonce, chat_backend(tool_id(request_nonce), stream=False), decision_model_answering(0.01)
        )
        body: Final = json_body(decisions_rig.post(auto_mode_body(CHAT_MODEL, request_nonce), key=key))
        assert body["safeguard_results"] == evaluated(tool_use_ids(body), "not_flagged"), body
        rows: Final = spend_rows_for(key, 2)
        assert {str(row["api_key"]) for row in rows} == {key_hash(key)}, rows
        classifier: Final = [row for row in rows if "safeguards-decision-model" in str(row["model"])]
        assert len(classifier) == 1, rows
        assert float(str(classifier[0]["spend"])) == pytest.approx(100 * INPUT_COST_PER_TOKEN), classifier
