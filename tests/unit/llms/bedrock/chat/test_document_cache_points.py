import base64
import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

_CLAUDE: Final = "us.anthropic.claude-sonnet-4-6"
_NOVA: Final = "us.amazon.nova-2-lite-v1:0"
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


def _converse_url(model: str) -> str:
    return f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/converse"


def _file(mime: str, marked: bool = True) -> dict[str, object]:
    data: Final = base64.b64encode(b"The answer is 42.").decode()
    part: Final = {"type": "file", "file": {"file_data": f"data:{mime};base64,{data}", "filename": "notes"}}
    return {**part, "cache_control": _MARK} if marked else part


def _marked(part: dict[str, object]) -> dict[str, object]:
    return {**part, "cache_control": _MARK}


def _after_an_answer(content: list[dict], answer: dict[str, object] | None = None) -> list[dict]:
    return [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": [answer or {"type": "text", "text": "Earlier answer"}]},
        {"role": "user", "content": content},
    ]


def _block_kinds(body: dict) -> list[list[str]]:
    return [[next(iter(block)) for block in message["content"]] for message in body["messages"]]


def _completion_body(respx_mock: respx.MockRouter, messages: list[dict], model: str = _CLAUDE) -> dict:
    route: Final = respx_mock.post(_converse_url(model)).mock(return_value=httpx.Response(200, json=_REPLY))
    litellm.completion(model=f"bedrock/converse/{model}", messages=messages, client=HTTPHandler(), **_CREDENTIALS)
    return json.loads(route.calls[0].request.content)


async def _acompletion_body(respx_mock: respx.MockRouter, messages: list[dict]) -> dict:
    route: Final = respx_mock.post(_converse_url(_CLAUDE)).mock(return_value=httpx.Response(200, json=_REPLY))
    await litellm.acompletion(
        model=f"bedrock/converse/{_CLAUDE}",
        messages=messages,
        client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        **_CREDENTIALS,
    )
    return json.loads(route.calls[0].request.content)


_CLAUDE_CASES: Final = [
    pytest.param(
        [{"role": "user", "content": [_QUESTION, _file("text/plain")]}],
        [["text", "document"]],
        id="txt_last_in_the_first_message_loses_its_cache_point",
    ),
    pytest.param(
        _after_an_answer([_QUESTION, _file("text/plain")]),
        [["text"], ["text", "cachePoint"], ["text", "document"]],
        id="txt_last_moves_its_cache_point_to_the_end_of_the_answer_before_it",
    ),
    pytest.param(
        _after_an_answer([_QUESTION, _file("text/csv")]),
        [["text"], ["text", "cachePoint"], ["text", "document"]],
        id="csv_last_moves_its_cache_point_to_the_end_of_the_answer_before_it",
    ),
    pytest.param(
        _after_an_answer([_QUESTION, _file("text/plain")], answer=_marked({"type": "text", "text": "Earlier answer"})),
        [["text"], ["text", "cachePoint"], ["text", "document"]],
        id="moved_cache_point_does_not_stack_on_a_marked_answer",
    ),
    pytest.param(
        _after_an_answer([_QUESTION, _file("application/pdf", marked=False), _file("text/plain")]),
        [["text"], ["text", "cachePoint"], ["text", "document", "document"]],
        id="text_document_after_a_pdf_moves_its_cache_point_to_the_answer",
    ),
    pytest.param(
        [{"role": "user", "content": [_file("text/plain"), _QUESTION]}],
        [["document", "text", "cachePoint"]],
        id="cache_point_after_a_leading_document_moves_to_the_message_end",
    ),
    pytest.param(
        [{"role": "user", "content": [_file("text/plain"), _marked(_QUESTION)]}],
        [["document", "text", "cachePoint"]],
        id="moved_cache_point_does_not_stack_on_the_question_mark",
    ),
    pytest.param(
        [{"role": "user", "content": [_file("text/plain"), _file("text/markdown"), _QUESTION]}],
        [["document", "document", "text", "cachePoint"]],
        id="cache_points_after_leading_documents_land_once_at_the_message_end",
    ),
    pytest.param(
        [{"role": "user", "content": [_marked(_QUESTION), _file("text/plain")]}],
        [["text", "cachePoint", "document", "cachePoint"]],
        id="client_marks_on_question_and_file_stay_as_sent",
    ),
    pytest.param(
        [{"role": "user", "content": [_file("text/plain")]}],
        [["document", "text", "cachePoint"]],
        id="document_only_turn_keeps_cache_point_after_placeholder",
    ),
    pytest.param(
        [{"role": "user", "content": [_QUESTION, _file("application/pdf")]}],
        [["text", "document", "cachePoint"]],
        id="pdf_keeps_its_cache_point",
    ),
]


@pytest.mark.parametrize(("messages", "expected_kinds"), _CLAUDE_CASES)
def test_completion_sends_claude_only_cache_points_bedrock_accepts(
    messages: list[dict], expected_kinds: list[list[str]], respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(respx_mock, messages)

    assert _block_kinds(body) == expected_kinds


@pytest.mark.parametrize(("messages", "expected_kinds"), _CLAUDE_CASES)
@pytest.mark.asyncio
async def test_acompletion_sends_claude_only_cache_points_bedrock_accepts(
    messages: list[dict], expected_kinds: list[list[str]], respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = await _acompletion_body(respx_mock, messages)

    assert _block_kinds(body) == expected_kinds


@pytest.mark.parametrize(
    ("content", "expected_kinds"),
    [
        pytest.param([_QUESTION, _file("text/plain")], [["text", "document", "cachePoint"]], id="txt_last"),
        pytest.param([_file("text/plain"), _QUESTION], [["document", "cachePoint", "text"]], id="txt_first"),
    ],
)
def test_completion_sends_nova_cache_points_where_the_client_put_them(
    content: list[dict], expected_kinds: list[list[str]], respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(respx_mock, [{"role": "user", "content": content}], model=_NOVA)

    assert _block_kinds(body) == expected_kinds


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id"
_FLAG: Final = "bedrock_supports_converse_cache_point_after_non_pdf_document"


def _routed_body(respx_mock: respx.MockRouter, model: str, model_info: dict) -> dict:
    route: Final = respx_mock.post(_converse_url(model.replace(":", "%3A").replace("/", "%2F"))).mock(
        return_value=httpx.Response(200, json=_REPLY)
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "deployment",
                "litellm_params": {"model": f"bedrock/converse/{model}", **_CREDENTIALS},
                "model_info": model_info,
            }
        ]
    )
    router.completion(
        model="deployment",
        messages=[{"role": "user", "content": [_QUESTION, _file("text/plain")]}],
        client=HTTPHandler(),
    )
    return json.loads(route.calls[0].request.content)


@pytest.mark.parametrize(
    ("model", "model_info", "expected_kinds"),
    [
        pytest.param(_PROFILE_ARN, {}, [["text", "document", "cachePoint"]], id="unmapped_arn_keeps_its_cache_point"),
        pytest.param(_PROFILE_ARN, {_FLAG: False}, [["text", "document"]], id="deployment_flag_off_moves_it"),
        pytest.param(_CLAUDE, {_FLAG: True}, [["text", "document", "cachePoint"]], id="deployment_flag_on_keeps_it"),
    ],
)
def test_deployment_model_info_decides_before_the_cost_map(
    model: str,
    model_info: dict,
    expected_kinds: list[list[str]],
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
) -> None:
    body: Final = _routed_body(respx_mock, model, model_info)

    assert _block_kinds(body) == expected_kinds
