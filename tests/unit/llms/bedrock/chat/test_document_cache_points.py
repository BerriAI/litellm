import base64
import json
from collections.abc import Iterator
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

_MODEL: Final = "us.anthropic.claude-sonnet-4-6"
_CONVERSE_URL: Final = f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{_MODEL}/converse"
_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
}
_MARK: Final = {"type": "ephemeral"}
_QUESTION: Final = {"type": "text", "text": "What is the answer?"}
_CREDENTIALS: Final = {
    "aws_access_key_id": "test-access-key-id",
    "aws_secret_access_key": "test-secret-access-key",
    "aws_region_name": "us-east-1",
}


def _file(mime: str, marked: bool = True) -> dict[str, object]:
    data: Final = base64.b64encode(b"The answer is 42.").decode()
    part: Final = {"type": "file", "file": {"file_data": f"data:{mime};base64,{data}", "filename": "notes"}}
    return {**part, "cache_control": _MARK} if marked else part


def _marked(part: dict[str, object]) -> dict[str, object]:
    return {**part, "cache_control": _MARK}


def _block_kinds(message: dict) -> list[str]:
    return [next(iter(block)) for block in message["content"]]


def _cache_points(node: object) -> Iterator[object]:
    if isinstance(node, dict):
        yield from ((node["cachePoint"],) if "cachePoint" in node else ())
        yield from (point for value in node.values() for point in _cache_points(value))
    elif isinstance(node, list):
        yield from (point for item in node for point in _cache_points(item))


_LAST_MESSAGE_CASES: Final = [
    pytest.param(
        [_QUESTION, _file("text/plain")],
        ["text", "cachePoint", "document", "cachePoint"],
        id="txt_last_gets_a_cache_point_ahead_and_keeps_its_own",
    ),
    pytest.param(
        [_QUESTION, _file("text/csv")],
        ["text", "cachePoint", "document", "cachePoint"],
        id="csv_last_gets_a_cache_point_ahead_and_keeps_its_own",
    ),
    pytest.param(
        [_QUESTION, _file("text/plain", marked=False), _file("text/markdown")],
        ["text", "cachePoint", "document", "document", "cachePoint"],
        id="cache_point_goes_ahead_of_every_trailing_text_document",
    ),
    pytest.param(
        [_marked(_QUESTION), _file("text/plain")],
        ["text", "cachePoint", "document", "cachePoint"],
        id="client_marks_on_question_and_file_stay_as_sent",
    ),
    pytest.param(
        [_file("text/plain"), _QUESTION],
        ["document", "text", "cachePoint"],
        id="cache_point_moves_past_a_leading_document_to_the_question",
    ),
    pytest.param(
        [_file("text/plain"), _marked(_QUESTION)],
        ["document", "text", "cachePoint"],
        id="moved_cache_point_does_not_stack_on_the_question_mark",
    ),
    pytest.param(
        [_file("text/plain"), _file("text/markdown"), _QUESTION],
        ["document", "document", "text", "cachePoint"],
        id="cache_points_after_leading_documents_land_once_after_the_question",
    ),
    pytest.param(
        [_file("text/plain")],
        ["document", "text", "cachePoint"],
        id="document_only_turn_keeps_cache_point_after_placeholder",
    ),
    pytest.param(
        [_QUESTION, _file("application/pdf")],
        ["text", "document", "cachePoint"],
        id="pdf_keeps_its_cache_point",
    ),
    pytest.param(
        [_QUESTION, _file("application/pdf", marked=False), _file("text/plain")],
        ["text", "document", "cachePoint", "document", "cachePoint"],
        id="cache_point_goes_ahead_of_a_text_document_after_a_pdf",
    ),
]


def _completion_body(respx_mock: respx.MockRouter, messages: list[dict], **kwargs: object) -> dict:
    route: Final = respx_mock.post(_CONVERSE_URL).mock(return_value=httpx.Response(200, json=_REPLY))
    litellm.completion(
        model=f"bedrock/converse/{_MODEL}", messages=messages, client=HTTPHandler(), **_CREDENTIALS, **kwargs
    )
    return json.loads(route.calls[0].request.content)


async def _acompletion_body(respx_mock: respx.MockRouter, messages: list[dict]) -> dict:
    route: Final = respx_mock.post(_CONVERSE_URL).mock(return_value=httpx.Response(200, json=_REPLY))
    await litellm.acompletion(
        model=f"bedrock/converse/{_MODEL}",
        messages=messages,
        client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        **_CREDENTIALS,
    )
    return json.loads(route.calls[0].request.content)


@pytest.mark.parametrize(("content", "expected_kinds"), _LAST_MESSAGE_CASES)
def test_completion_sends_document_cache_points_bedrock_accepts(
    content: list[dict], expected_kinds: list[str], respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(respx_mock, [{"role": "user", "content": content}])

    assert _block_kinds(body["messages"][-1]) == expected_kinds


@pytest.mark.parametrize(("content", "expected_kinds"), _LAST_MESSAGE_CASES)
@pytest.mark.asyncio
async def test_acompletion_sends_document_cache_points_bedrock_accepts(
    content: list[dict], expected_kinds: list[str], respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = await _acompletion_body(respx_mock, [{"role": "user", "content": content}])

    assert _block_kinds(body["messages"][-1]) == expected_kinds


def test_cache_point_in_an_earlier_turn_still_gets_one_ahead_of_the_trailing_document(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(
        respx_mock,
        [
            {"role": "user", "content": [_marked({"type": "text", "text": "Earlier question"})]},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": [_QUESTION, _file("text/plain")]},
        ],
    )

    assert _block_kinds(body["messages"][-1]) == ["text", "cachePoint", "document", "cachePoint"]


def test_cache_point_moves_ahead_of_the_document_when_the_request_is_at_its_cache_point_limit(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(
        respx_mock,
        [
            {"role": "system", "content": [_marked({"type": "text", "text": "You answer from files."})]},
            {"role": "user", "content": [_marked({"type": "text", "text": "Earlier question"})]},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": [_QUESTION, _file("text/plain")]},
        ],
        tools=[
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
                "cache_control": _MARK,
            }
        ],
    )

    assert _block_kinds(body["messages"][-1]) == ["text", "cachePoint", "document"]
    assert len(list(_cache_points(body))) == 4


def test_the_spare_cache_point_goes_to_the_newest_message_with_a_trailing_document(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(
        respx_mock,
        [
            {"role": "system", "content": [_marked({"type": "text", "text": "You answer from files."})]},
            {"role": "user", "content": [_QUESTION, _file("text/plain")]},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": [_QUESTION, _file("text/plain")]},
        ],
    )

    assert [_block_kinds(message) for message in body["messages"]] == [
        ["text", "cachePoint", "document"],
        ["text"],
        ["text", "cachePoint", "document", "cachePoint"],
    ]
