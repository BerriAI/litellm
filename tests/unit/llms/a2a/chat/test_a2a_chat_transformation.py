"""Tests for litellm/llms/a2a/chat/transformation.py response transform."""

import json
import uuid
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError

import litellm
from litellm.llms.a2a.chat.streaming_iterator import A2AModelResponseIterator
from litellm.llms.a2a.chat.transformation import A2AConfig
from litellm.llms.a2a.common_utils import A2AError
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponse


def _raw_response(text: str) -> MagicMock:
    raw = MagicMock()
    raw.status_code = 200
    raw.headers = {}
    raw.json.return_value = {
        "jsonrpc": "2.0",
        "id": "resp-1",
        "result": {
            "kind": "message",
            "parts": [{"kind": "text", "text": text}],
        },
    }
    return raw


def test_transform_response_sets_usage():
    """Regression: A2AConfig.transform_response must populate usage so per-token
    pricing computes real cost and callers don't get usage 0/0/0."""
    result = A2AConfig().transform_response(
        model="a2a/test-agent",
        raw_response=_raw_response("hello from the agent"),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi there agent"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens > 0
    assert result.usage.completion_tokens > 0
    assert result.usage.total_tokens == (result.usage.prompt_tokens + result.usage.completion_tokens)


def test_transform_request_asks_the_agent_for_a_blocking_send():
    """Chat completions need the final answer in one response. Microsoft Foundry agents default to a
    non-blocking send that returns a submitted task, so the request must opt into blocking."""
    request = A2AConfig().transform_request(
        model="a2a/test-agent",
        messages=[{"role": "user", "content": "hi there agent"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["method"] == "message/send"
    assert request["params"]["configuration"] == {"blocking": True}


def test_transform_request_streams_without_a_send_configuration():
    request = A2AConfig().transform_request(
        model="a2a/test-agent",
        messages=[{"role": "user", "content": "hi there agent"}],
        optional_params={"stream": True},
        litellm_params={},
        headers={},
    )

    assert request["method"] == "message/stream"
    assert "configuration" not in request["params"]


def test_streaming_completion_posts_only_jsonrpc_members_to_the_agent():
    posted_bodies: Final[list[dict[str, object]]] = []

    def agent(request: httpx.Request) -> httpx.Response:
        posted_bodies.append(json.loads(request.content))
        event: Final = {"jsonrpc": "2.0", "id": "1", "result": {"kind": "message", "parts": [{"kind": "text", "text": "pong"}]}}
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=f"data: {json.dumps(event)}\n\n".encode()
        )

    chunks: Final = litellm.completion(
        model="a2a/test-agent",
        api_base="http://agent.example.com",
        messages=[{"role": "user", "content": "ping"}],
        stream=True,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(agent))),
    )

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "pong"
    assert [sorted(body) for body in posted_bodies] == [["id", "jsonrpc", "method", "params"]]
    assert posted_bodies[0]["method"] == "message/stream"


@pytest.mark.parametrize("optional_params", [{}, {"stream": True}])
def test_transform_request_tags_the_message_with_its_kind(optional_params: dict):
    """A2A 0.3 messages carry a `kind` discriminator; Microsoft Foundry rejects a message without it as
    missing a required property, so both send methods must tag the message."""
    request = A2AConfig().transform_request(
        model="a2a/test-agent",
        messages=[{"role": "user", "content": "hi there agent"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["params"]["message"]["kind"] == "message"


def test_get_model_response_iterator_parses_the_agent_stream():
    iterator = A2AConfig().get_model_response_iterator(
        streaming_response=iter(
            [
                '{"jsonrpc":"2.0","id":"1","result":{"kind":"task","status":{"state":"completed"},'
                '"artifacts":[{"parts":[{"kind":"text","text":"7"}]}]}}'
            ]
        ),
        sync_stream=True,
    )

    chunk = next(iterator)

    assert isinstance(iterator, A2AModelResponseIterator)
    assert chunk["text"] == "7"
    assert chunk["finish_reason"] == "stop"


def test_resolve_agent_config_from_registry_returns_the_explicit_headers_object_untouched():
    headers: dict[str, object] = {"X-Test": "value"}
    optional_params: dict[str, object] = {"stream": True}

    resolved = A2AConfig.resolve_agent_config_from_registry(
        agent_name="test-agent",
        api_base="http://explicit.example",
        api_key="explicit-key",
        headers=headers,
        optional_params=optional_params,
    )

    assert resolved[2] is headers
    assert resolved[:2] == ("http://explicit.example", "explicit-key")
    assert optional_params == {"stream": True}


def _transform(payload: object, headers: dict[str, str] | None = None) -> ModelResponse:
    return A2AConfig().transform_response(
        model="a2a/test-agent",
        raw_response=httpx.Response(200, json=payload, headers=headers),
        model_response=ModelResponse(),
        logging_obj=None,
        request_data={},
        messages=[{"role": "user", "content": "hi there agent"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    ("result", "expected_text"),
    [
        ({"kind": "message", "parts": [{"kind": "text", "text": "direct"}]}, "direct"),
        ({"message": {"parts": [{"kind": "text", "text": "nested"}]}}, "nested"),
        ({"kind": "task", "status": {"message": {"parts": [{"kind": "text", "text": "status"}]}}}, "status"),
        ({"kind": "task", "artifacts": [{"parts": [{"kind": "text", "text": "artifact"}]}]}, "artifact"),
        (None, ""),
        ("plain text", ""),
        ([{"kind": "text", "text": "not a result object"}], ""),
    ],
)
def test_transform_response_extracts_the_text_of_each_result_shape(result: object, expected_text: str):
    response = _transform({"jsonrpc": "2.0", "id": "resp-1", "result": result, "extra": None})

    assert response.choices[0].message.content == expected_text
    assert response.choices[0].finish_reason == "stop"
    assert response.id == "resp-1"
    assert response.model == "a2a/test-agent"


@pytest.mark.parametrize("state", ["submitted", "working", "input-required", "auth-required"])
def test_transform_response_rejects_a_task_that_has_not_finished(state: str):
    """The status message of a running task is progress, not an answer.

    Returning it with `finish_reason="stop"` made an agent that restarted mid-run look like it
    answered "your request keeps running"; the real answer, which the task reaches later, was
    never surfaced. A chat completion cannot carry a pending task, so this is an error.
    """
    payload = {
        "jsonrpc": "2.0",
        "id": "resp-1",
        "result": {
            "kind": "task",
            "id": "t1",
            "status": {"state": state, "message": {"parts": [{"kind": "text", "text": "still going"}]}},
        },
    }

    with pytest.raises(A2AError) as exc_info:
        _transform(payload, headers={"x-agent": "billing"})

    prefix = f"A2A task 't1' is not complete (state={state!r}). "
    if state in ("submitted", "working"):
        assert exc_info.value.message == prefix + "Poll tasks/get for task 't1' to collect the result."
    else:
        assert (
            exc_info.value.message
            == prefix + f"Task 't1' is waiting for {'input' if state == 'input-required' else 'authentication'}."
        )
    assert exc_info.value.status_code == 502
    assert exc_info.value.headers["x-agent"] == "billing"


@pytest.mark.parametrize("state", ["failed", "canceled", "rejected"])
def test_transform_response_rejects_a_task_that_ended_without_an_answer(state: str):
    payload = {
        "jsonrpc": "2.0",
        "id": "resp-1",
        "result": {
            "kind": "task",
            "id": "t1",
            "status": {"state": state, "message": {"parts": [{"kind": "text", "text": "gave up"}]}},
        },
    }

    with pytest.raises(A2AError) as exc_info:
        _transform(payload)

    assert (
        exc_info.value.message
        == f"A2A task 't1' is not complete (state={state!r}). Task 't1' is {state} and will never produce an answer."
    )


def test_transform_response_reads_the_answer_of_a_completed_task():
    """A finished task is the normal path and still answers from its status message."""
    payload = {
        "jsonrpc": "2.0",
        "id": "resp-1",
        "result": {
            "kind": "task",
            "id": "t1",
            "status": {"state": "completed", "message": {"parts": [{"kind": "text", "text": "42"}]}},
        },
    }

    response = _transform(payload)

    assert response.choices[0].message.content == "42"
    assert response.choices[0].finish_reason == "stop"


@pytest.mark.parametrize("payload", [{}, {"jsonrpc": "2.0", "result": {"parts": [{"kind": "text", "text": "4"}]}}])
def test_transform_response_generates_an_id_when_the_agent_sends_none(payload: dict[str, object]):
    response = _transform(payload)

    assert str(uuid.UUID(response.id)) == response.id


@pytest.mark.parametrize(
    ("error", "expected_message"),
    [
        ({"code": -32600, "message": "Invalid Request"}, "A2A error: Invalid Request"),
        ({"code": -32600}, "A2A error: Unknown error"),
        ({}, "A2A error: Unknown error"),
        ({"message": None}, "A2A error: None"),
        ({"message": 429}, "A2A error: 429"),
        ({"message": {"detail": "nested"}}, "A2A error: {'detail': 'nested'}"),
    ],
)
def test_transform_response_raises_the_agent_error_with_its_message(error: dict[str, object], expected_message: str):
    payload = {"jsonrpc": "2.0", "id": "1", "error": error, "result": {"parts": [{"kind": "text", "text": "4"}]}}

    with pytest.raises(A2AError) as exc_info:
        _transform(payload, headers={"x-agent": "billing"})

    assert exc_info.value.message == expected_message
    assert exc_info.value.status_code == 200
    assert exc_info.value.headers["x-agent"] == "billing"


@pytest.mark.parametrize("error", [None, "429 Too Many Requests", 429, False, ["Request timed out"]])
def test_transform_response_rejects_an_error_member_that_is_not_an_object(error: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform({"jsonrpc": "2.0", "id": "1", "error": error, "result": {"parts": []}})

    assert [(detail["type"], detail["loc"]) for detail in exc_info.value.errors()] == [("dict_type", ())]
    assert "input_value" not in str(exc_info.value)


@pytest.mark.parametrize("payload", [[], [{"result": {"parts": []}}], ["rate limit"], "upstream unavailable"])
def test_transform_response_rejects_a_body_that_is_not_an_object(payload: object):
    with pytest.raises(ValidationError) as exc_info:
        _transform(payload)

    assert [(detail["type"], detail["loc"]) for detail in exc_info.value.errors()] == [("dict_type", ())]
    assert "input_value" not in str(exc_info.value)


def test_transform_response_reports_an_undecodable_body_as_an_agent_error():
    with pytest.raises(A2AError) as exc_info:
        A2AConfig().transform_response(
            model="a2a/test-agent",
            raw_response=httpx.Response(502, content=b"<html>Bad Gateway</html>"),
            model_response=ModelResponse(),
            logging_obj=None,
            request_data={},
            messages=[{"role": "user", "content": "hi there agent"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert exc_info.value.status_code == 502
    assert exc_info.value.message.startswith("Failed to parse A2A response: ")


_SPOKEN_QUESTION: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What does the audio say?"},
            {
                "type": "input_audio",
                "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=", "format": "wav"},
            },
        ],
    }
]
_TEXT_ONLY: Final = [{"role": "user", "content": [_SPOKEN_QUESTION[0]["content"][0]]}]


def test_estimated_usage_leaves_out_the_audio_a2a_never_sends():
    def prompt_tokens(messages: list[AllMessageValues]) -> int:
        return (
            A2AConfig()
            .transform_response(
                model="a2a/test-agent",
                raw_response=_raw_response("hello from the agent"),
                model_response=ModelResponse(),
                logging_obj=MagicMock(),
                request_data={},
                messages=messages,
                optional_params={},
                litellm_params={},
                encoding=None,
            )
            .usage.prompt_tokens
        )

    assert prompt_tokens(_SPOKEN_QUESTION) == prompt_tokens(_TEXT_ONLY)
