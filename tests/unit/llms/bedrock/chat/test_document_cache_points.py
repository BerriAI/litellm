import base64
import logging
from collections.abc import Mapping, Sequence
from typing import Final

import httpx2 as httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.llms.bedrock.common_utils import get_bedrock_base_model
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.bedrock import RequestObject

_CLAUDE: Final = "us.anthropic.claude-sonnet-4-6"
_NOVA: Final = "us.amazon.nova-2-lite-v1:0"
_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
}
_MARK: Final = {"type": "ephemeral"}
_QUESTION: Final = {"type": "text", "text": "What is the answer?"}
_REQUEST: Final = TypeAdapter(RequestObject)
_CREDENTIALS: Final = {
    "aws_access_key_id": "test-access-key-id",
    "aws_secret_access_key": "test-secret-access-key",
    "aws_region_name": "us-east-1",
}


def _converse_url(model: str) -> str:
    return f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/converse"


def _file(mime: str, marked: bool = True) -> Mapping[str, object]:
    data: Final = base64.b64encode(b"The answer is 42.").decode()
    part: Final = {"type": "file", "file": {"file_data": f"data:{mime};base64,{data}", "filename": "notes"}}
    return {**part, "cache_control": _MARK} if marked else part


def _marked(part: Mapping[str, object], ttl: str | None = None) -> Mapping[str, object]:
    return {**part, "cache_control": _MARK if ttl is None else {**_MARK, "ttl": ttl}}


def _after_an_answer(
    content: Sequence[Mapping[str, object]], answer: Mapping[str, object] | None = None
) -> list[Mapping[str, object]]:
    return [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": [answer or {"type": "text", "text": "Earlier answer"}]},
        {"role": "user", "content": content},
    ]


def _block_kinds(body: RequestObject) -> list[list[str]]:
    return [[next(iter(block)) for block in message["content"]] for message in body["messages"]]


def _cache_point_ttls(body: RequestObject) -> list[str | None]:
    return [block["cachePoint"].get("ttl") for block in body["messages"][0]["content"] if "cachePoint" in block]


def _completion_body(
    respx_mock: respx.MockRouter, messages: Sequence[Mapping[str, object]], model: str = _CLAUDE
) -> RequestObject:
    route: Final = respx_mock.post(_converse_url(model)).mock(return_value=httpx.Response(200, json=_REPLY))
    litellm.completion(model=f"bedrock/converse/{model}", messages=list(messages), client=HTTPHandler(), **_CREDENTIALS)
    return _REQUEST.validate_json(route.calls[0].request.content)


async def _acompletion_body(respx_mock: respx.MockRouter, messages: Sequence[Mapping[str, object]]) -> RequestObject:
    route: Final = respx_mock.post(_converse_url(_CLAUDE)).mock(return_value=httpx.Response(200, json=_REPLY))
    await litellm.acompletion(
        model=f"bedrock/converse/{_CLAUDE}",
        messages=list(messages),
        client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
        **_CREDENTIALS,
    )
    return _REQUEST.validate_json(route.calls[0].request.content)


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
        [{"role": "user", "content": [_file("text/plain", marked=False), _marked(_QUESTION, ttl="5m"), _QUESTION]}],
        [["document", "text", "cachePoint", "text"]],
        id="unmarked_document_leaves_the_question_mark_alone",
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
    messages: Sequence[Mapping[str, object]],
    expected_kinds: list[list[str]],
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
) -> None:
    body: Final = _completion_body(respx_mock, messages)

    assert _block_kinds(body) == expected_kinds


@pytest.mark.parametrize(("messages", "expected_kinds"), _CLAUDE_CASES)
@pytest.mark.asyncio
async def test_acompletion_sends_claude_only_cache_points_bedrock_accepts(
    messages: Sequence[Mapping[str, object]],
    expected_kinds: list[list[str]],
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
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
    content: Sequence[Mapping[str, object]],
    expected_kinds: list[list[str]],
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
) -> None:
    body: Final = _completion_body(respx_mock, [{"role": "user", "content": content}], model=_NOVA)

    assert _block_kinds(body) == expected_kinds


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id"
_FLAG: Final = "bedrock_supports_converse_cache_point_after_non_pdf_document"


def _routed_body(respx_mock: respx.MockRouter, model: str, model_info: Mapping[str, object]) -> RequestObject:
    url: Final = _converse_url(model.removeprefix("nova/").replace(":", "%3A").replace("/", "%2F"))
    route: Final = respx_mock.post(url).mock(return_value=httpx.Response(200, json=_REPLY))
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
    return _REQUEST.validate_json(route.calls[0].request.content)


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
    model_info: Mapping[str, object],
    expected_kinds: list[list[str]],
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
) -> None:
    body: Final = _routed_body(respx_mock, model, model_info)

    assert _block_kinds(body) == expected_kinds


def test_a_refused_hour_long_cache_point_never_lands_after_a_kept_five_minute_one(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    content: Final = [_marked(_file("text/plain", marked=False), ttl="1h"), _marked(_QUESTION, ttl="5m"), _QUESTION]

    body: Final = _completion_body(respx_mock, [{"role": "user", "content": content}])

    assert _block_kinds(body) == [["document", "text", "cachePoint", "text"]]
    assert _cache_point_ttls(body) == ["5m"]


def test_the_first_refused_cache_point_keeps_its_ttl_when_several_move_to_the_message_end(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    content: Final = [
        _marked(_file("text/plain", marked=False), ttl="1h"),
        _marked(_file("text/csv", marked=False), ttl="5m"),
        _QUESTION,
    ]

    body: Final = _completion_body(respx_mock, [{"role": "user", "content": content}])

    assert _block_kinds(body) == [["document", "document", "text", "cachePoint"]]
    assert _cache_point_ttls(body) == ["1h"]


_UNMAPPED_CLAUDE: Final = "anthropic.claude-unmapped-test-v1:0"
_LLAMA: Final = "us.meta.llama3-3-70b-instruct-v1:0"


def test_a_claude_id_missing_from_the_cost_map_still_moves_a_refused_cache_point(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _routed_body(respx_mock, _UNMAPPED_CLAUDE, {})

    assert _block_kinds(body) == [["text", "document"]]


def test_an_unidentified_profile_arn_warns_once_how_to_fix_a_refused_cache_point(
    respx_mock: respx.MockRouter, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    arn: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/warned-profile"

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _routed_body(respx_mock, arn, {})
        _routed_body(respx_mock, arn, {})

    warnings: Final = [message for message in map(logging.LogRecord.getMessage, caplog.records) if _FLAG in message]
    assert len(warnings) == 1
    assert arn in warnings[0] and "application inference profile" in warnings[0]


@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        pytest.param("us.zai.glm-5.4", {}, id="glm"),
        pytest.param(_LLAMA, {"supports_bedrock_converse_cache_point": True}, id="llama_with_cache_points"),
        pytest.param(f"nova/{_NOVA}", {}, id="nova_route"),
    ],
)
def test_a_model_outside_claude_keeps_its_cache_point_where_the_client_put_it(
    model: str, model_info: Mapping[str, object], respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _routed_body(respx_mock, model, model_info)

    assert _block_kinds(body) == [["text", "document", "cachePoint"]]


_REGION_PATH_CLAUDE_MODELS: Final = [
    pytest.param("bedrock/converse/us-east-1/us.anthropic.claude-sonnet-4-6", id="region_path_converse"),
    pytest.param("bedrock/us-east-1/global.anthropic.claude-sonnet-4-6", id="region_path_global"),
]


def _region_path_body(respx_mock: respx.MockRouter, model: str) -> RequestObject:
    converse: Final = r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/.+/converse"
    route: Final = respx_mock.post(url__regex=converse).mock(return_value=httpx.Response(200, json=_REPLY))
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": [_QUESTION, _file("text/plain")]}],
        client=HTTPHandler(),
        **_CREDENTIALS,
    )
    return _REQUEST.validate_json(route.calls[0].request.content)


@pytest.mark.parametrize("model", _REGION_PATH_CLAUDE_MODELS)
def test_a_claude_deployment_named_with_a_region_path_moves_a_refused_cache_point(
    model: str, respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _region_path_body(respx_mock, model)

    assert _block_kinds(body) == [["text", "document"]]


@pytest.mark.parametrize("model", _REGION_PATH_CLAUDE_MODELS)
def test_a_flag_on_the_base_model_row_decides_for_a_region_path_claude_id(
    model: str, respx_mock: respx.MockRouter, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost[get_bedrock_base_model(_CLAUDE)], _FLAG, True)

    body: Final = _region_path_body(respx_mock, model)

    assert _block_kinds(body) == [["text", "document", "cachePoint"]]


_ONE_PIXEL_PNG: Final = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
_IMAGE: Final = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_ONE_PIXEL_PNG}"}}


@pytest.mark.parametrize(
    ("content", "expected_kinds"),
    [
        pytest.param(
            [_file("application/pdf"), _QUESTION],
            [["document", "cachePoint", "text"]],
            id="marked_pdf_before_the_question_stays_as_sent",
        ),
        pytest.param(
            [_file("text/plain"), _QUESTION, _IMAGE],
            [["document", "text", "image", "cachePoint"]],
            id="cache_point_after_a_leading_document_moves_past_a_closing_image",
        ),
    ],
)
def test_completion_places_cache_points_around_pdfs_and_images(
    content: Sequence[Mapping[str, object]],
    expected_kinds: list[list[str]],
    respx_mock: respx.MockRouter,
    local_model_cost_map: None,
) -> None:
    body: Final = _completion_body(respx_mock, [{"role": "user", "content": content}])

    assert _block_kinds(body) == expected_kinds


def test_a_refused_cache_point_moves_to_an_answer_that_ends_in_a_tool_call(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    route: Final = respx_mock.post(_converse_url(_CLAUDE)).mock(return_value=httpx.Response(200, json=_REPLY))

    litellm.completion(
        model=f"bedrock/converse/{_CLAUDE}",
        messages=[
            {"role": "user", "content": "Look it up"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_lookup", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_lookup", "content": "found"},
            {"role": "user", "content": [_QUESTION, _file("text/plain")]},
        ],
        tools=[
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}
        ],
        client=HTTPHandler(),
        **_CREDENTIALS,
    )

    kinds: Final = _block_kinds(_REQUEST.validate_json(route.calls[0].request.content))
    assert kinds[1] == ["toolUse", "cachePoint"]
    assert "cachePoint" not in kinds[-1]


def test_a_cache_point_after_a_leading_document_moves_past_a_closing_pdf(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _completion_body(
        respx_mock,
        [{"role": "user", "content": [_file("text/plain"), _QUESTION, _file("application/pdf", marked=False)]}],
    )

    assert _block_kinds(body) == [["document", "text", "document", "cachePoint"]]


def test_a_profile_arn_that_sets_the_flag_logs_no_warning(
    respx_mock: respx.MockRouter, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    arn: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/declared-profile"

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _routed_body(respx_mock, arn, {_FLAG: True})

    assert not [message for message in map(logging.LogRecord.getMessage, caplog.records) if _FLAG in message]


def test_a_profile_arn_with_a_misspelled_flag_still_warns_how_to_fix_a_refused_cache_point(
    respx_mock: respx.MockRouter, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    arn: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/misspelled-profile"

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _routed_body(respx_mock, arn, {_FLAG: "flase"})

    warnings: Final = [message for message in map(logging.LogRecord.getMessage, caplog.records) if _FLAG in message]
    assert [message for message in warnings if arn in message]


def test_a_moved_cache_point_is_logged_as_a_warning(
    respx_mock: respx.MockRouter, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _completion_body(respx_mock, [{"role": "user", "content": [_file("text/plain"), _QUESTION]}])

    warnings: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert [message for message in warnings if _CLAUDE in message and "cachePoint" in message]


def test_a_nested_cost_map_flag_on_a_nova_row_decides(
    respx_mock: respx.MockRouter, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    row: Final = litellm.model_cost[_NOVA]
    nested: Final = {
        **(row.get("bedrock_provider_config") or {}),
        "supports_converse_cache_point_after_non_pdf_document": False,
    }
    monkeypatch.setitem(row, "bedrock_provider_config", nested)

    body: Final = _completion_body(respx_mock, [{"role": "user", "content": [_QUESTION, _file("text/plain")]}], _NOVA)

    assert _block_kinds(body) == [["text", "document"]]


def test_a_flag_on_the_base_model_row_decides_for_a_cross_region_claude_id(
    respx_mock: respx.MockRouter, local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost[get_bedrock_base_model(_CLAUDE)], _FLAG, True)

    body: Final = _completion_body(respx_mock, [{"role": "user", "content": [_QUESTION, _file("text/plain")]}])

    assert _block_kinds(body) == [["text", "document", "cachePoint"]]


def test_a_deployment_flag_written_as_a_string_is_read_as_a_boolean(
    respx_mock: respx.MockRouter, local_model_cost_map: None
) -> None:
    body: Final = _routed_body(respx_mock, _CLAUDE, {_FLAG: "true"})

    assert _block_kinds(body) == [["text", "document", "cachePoint"]]
