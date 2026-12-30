import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import chain, groupby
from operator import itemgetter
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk

import litellm
from litellm.caching.redis_semantic_cache import RedisSemanticCache
from litellm.completion_extras.litellm_responses_transformation import history
from litellm.exceptions import MidStreamFallbackError
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import convert_to_streaming_response
from litellm.llms.ollama.completion.transformation import OllamaConfig
from litellm.types.llms.openai import ChatCompletionToolMessage
from litellm.types.utils import ChatCompletionMessageToolCall, ModelResponseStream

OPENAI_RESPONSES_URL: Final = "https://api.openai.com/v1/responses"
AZURE_API_BASE: Final = "https://litellm-history-test.openai.azure.com"
XAI_API_BASE: Final = "https://api.x.ai/v1"
MODEL: Final = "gpt-5.6"
OPENAI_MODEL: Final = f"openai/responses/{MODEL}"
AZURE_MODEL: Final = f"azure/responses/{MODEL}"
XAI_MODEL: Final = "xai/responses/grok-4.7"
ROUTES: Final = MappingProxyType(
    {
        "openai": (OPENAI_RESPONSES_URL, MappingProxyType({})),
        "azure": (
            AZURE_API_BASE,
            MappingProxyType({"api_base": AZURE_API_BASE, "api_version": "2025-04-01-preview"}),
        ),
        "xai": (XAI_API_BASE, MappingProxyType({"api_base": XAI_API_BASE})),
    }
)
TOOLS: Final = (
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
)
USER: Final = {"role": "user", "content": "Weather in Paris? Narrate as you go."}

COMMENTARY: Final = {
    "type": "message",
    "id": "msg_commentary",
    "status": "completed",
    "role": "assistant",
    "phase": "commentary",
    "content": [{"type": "output_text", "text": "Checking the weather.", "annotations": []}],
}
FIRST_REASONING: Final = {
    "type": "reasoning",
    "id": "rs_first",
    "summary": [{"type": "summary_text", "text": "Paris is likely wet."}],
    "encrypted_content": "enc_first",
}
SECOND_REASONING: Final = {"type": "reasoning", "id": "rs_second", "summary": [], "encrypted_content": "enc_second"}
WEATHER_CALL: Final = {
    "type": "function_call",
    "id": "fc_weather",
    "call_id": "call_weather_paris",
    "name": "get_weather",
    "arguments": '{"city":"Paris"}',
    "status": "completed",
}
FINAL_ANSWER: Final = {
    "type": "message",
    "id": "msg_final",
    "status": "completed",
    "role": "assistant",
    "phase": "final_answer",
    "content": [
        {"type": "output_text", "text": "Paris: ", "annotations": []},
        {"type": "output_text", "text": "light rain.", "annotations": []},
    ],
}
OUTPUT: Final = (COMMENTARY, FIRST_REASONING, SECOND_REASONING, WEATHER_CALL, FINAL_ANSWER)
REPLAYED: Final = (
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Checking the weather."}],
        "phase": "commentary",
    },
    {
        "type": "reasoning",
        "id": "rs_first",
        "summary": [{"type": "summary_text", "text": "Paris is likely wet."}],
        "encrypted_content": "enc_first",
    },
    {"type": "reasoning", "id": "rs_second", "summary": [], "encrypted_content": "enc_second"},
    {"type": "function_call", "call_id": "call_weather_paris", "name": "get_weather", "arguments": '{"city":"Paris"}'},
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Paris: "}, {"type": "output_text", "text": "light rain."}],
        "phase": "final_answer",
    },
)
NOTE_AFTER_CALL_OUTPUT: Final = (FIRST_REASONING, SECOND_REASONING, WEATHER_CALL, COMMENTARY, FINAL_ANSWER)
NOTE_AFTER_CALL_REPLAYED: Final = (*REPLAYED[1:4], REPLAYED[0], REPLAYED[4])
TOOL_RESULT: Final = {"role": "tool", "tool_call_id": "call_weather_paris", "content": "light rain"}
FOLLOW_UP: Final = {
    "type": "message",
    "id": "msg_follow_up",
    "status": "completed",
    "role": "assistant",
    "phase": "final_answer",
    "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
}


def _response(output: Sequence[Mapping[str, object]], status: str = "completed") -> dict[str, object]:
    return {
        "id": "resp_history",
        "object": "response",
        "created_at": 1789788253,
        "status": status,
        "model": MODEL,
        "output": list(output),
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


def _added_item(item: Mapping[str, object]) -> Mapping[str, object]:
    match item.get("type"):
        case "message":
            return {**item, "status": "in_progress", "content": []}
        case "function_call":
            return {**item, "status": "in_progress", "arguments": ""}
        case "custom_tool_call":
            return {**item, "status": "in_progress", "input": ""}
        case _:
            return item


def _delta_events(index: int, item: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    match item.get("type"):
        case "message":
            parts: Final = item["content"]
            assert isinstance(parts, list)
            return tuple(
                {
                    "type": "response.output_text.delta",
                    "item_id": item["id"],
                    "output_index": index,
                    "content_index": part_index,
                    "delta": part["text"],
                }
                for part_index, part in enumerate(parts)
            )
        case "function_call":
            return (
                {
                    "type": "response.function_call_arguments.delta",
                    "item_id": item["id"],
                    "output_index": index,
                    "delta": item["arguments"],
                },
            )
        case "custom_tool_call":
            return (
                {
                    "type": "response.custom_tool_call_input.delta",
                    "item_id": item["id"],
                    "output_index": index,
                    "delta": item["input"],
                },
            )
        case _:
            return ()


def _item_events(index: int, item: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return (
        {"type": "response.output_item.added", "output_index": index, "item": _added_item(item)},
        *_delta_events(index, item),
        {"type": "response.output_item.done", "output_index": index, "item": item},
    )


def _sse(output: Sequence[Mapping[str, object]], terminal_event: str | None = "response.completed") -> httpx.Response:
    item_events: Final = tuple(event for index, item in enumerate(output) for event in _item_events(index, item))
    terminal: Final = (
        ()
        if terminal_event is None
        else (
            {
                "type": terminal_event,
                "response": _response(output, "completed" if terminal_event == "response.completed" else "incomplete"),
            },
        )
    )
    events: Final = (
        {"type": "response.created", "response": {**_response((), "in_progress"), "usage": None}},
        *item_events,
        *terminal,
    )
    body: Final = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def _route(model: str) -> tuple[str, Mapping[str, str]]:
    return ROUTES[model.split("/", 1)[0]]


def _assistant_turn(
    output: Sequence[Mapping[str, object]],
    *,
    stream: bool,
    model: str = OPENAI_MODEL,
    terminal_event: str | None = "response.completed",
    status: str = "completed",
    response_format: Mapping[str, object] | None = None,
) -> dict[str, object]:
    reply: Final = httpx.Response(
        200, content=json.dumps(_response(output, status)), headers={"content-type": "application/json"}
    )
    upstream_url, route_params = _route(model)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=upstream_url).mock(return_value=_sse(output, terminal_event) if stream else reply)
        response: Final = litellm.completion(
            model=model,
            messages=[USER],
            tools=list(TOOLS),
            api_key="synthetic",
            stream=stream,
            response_format=response_format,
            **route_params,
        )
        message: Final = (
            (litellm.stream_chunk_builder(list(response), messages=[USER]) if stream else response).choices[0].message
        )
    return json.loads(json.dumps(message.model_dump()))


def _next_turn_input(
    assistant: Mapping[str, object],
    model: str = OPENAI_MODEL,
    tools: Sequence[Mapping[str, object]] = TOOLS,
    drop_params: bool = False,
    reasoning_effort: object = None,
) -> list[Mapping[str, object]]:
    upstream_url, route_params = _route(model)
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=upstream_url).mock(
            return_value=httpx.Response(200, json=_response((FOLLOW_UP,)))
        )
        litellm.completion(
            model=model,
            messages=[USER, dict(assistant), TOOL_RESULT],
            tools=list(tools),
            api_key="synthetic",
            drop_params=drop_params,
            **({} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}),
            **route_params,
        )
    return json.loads(upstream.calls[0].request.content)["input"]


def _replayed_fields(message: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = message.get("provider_specific_fields")
    return fields if isinstance(fields, Mapping) else {}


def _types(items: Sequence[Mapping[str, object]]) -> list[object]:
    return [item.get("type") for item in items]


@pytest.mark.parametrize("model", [OPENAI_MODEL, AZURE_MODEL], ids=["openai", "azure"])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_next_turn_replays_every_item_phase_and_boundary_once_in_order(stream: bool, model: str) -> None:
    assistant: Final = _assistant_turn(NOTE_AFTER_CALL_OUTPUT, stream=stream, model=model)

    sent: Final = _next_turn_input(assistant, model=model)

    assert assistant["content"] == "Paris: light rain."
    assert _replayed_fields(assistant)["commentary"] == "Checking the weather."
    assert _replayed_fields(assistant)["phase"] == "final_answer"
    assert sent[1:-1] == list(NOTE_AFTER_CALL_REPLAYED)
    assert sent[-1]["type"] == "function_call_output"
    assert sent[-1]["call_id"] == "call_weather_paris"


def _edit_content(message: Mapping[str, object]) -> Mapping[str, object]:
    return {**message, "content": "Checking the weather. Paris: heavy rain."}


def test_tool_loop_saves_commentary_and_replays_the_original_item_order() -> None:
    def execute_weather(call: ChatCompletionMessageToolCall) -> ChatCompletionToolMessage:
        assert call.function.name == "get_weather"
        assert call.function.arguments == '{"city":"Paris"}'
        return ChatCompletionToolMessage(role="tool", tool_call_id=call.id or "", content="light rain")

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(url__startswith=OPENAI_RESPONSES_URL).mock(
            side_effect=(httpx.Response(200, json=_response(OUTPUT)), httpx.Response(200, json=_response((FOLLOW_UP,))))
        )
        answer: Final = litellm.run_tool_loop(
            model=f"openai/responses/{MODEL}",
            messages=[USER],
            tools=TOOLS,
            execute_tool=execute_weather,
            api_key="synthetic",
        )

    sent: Final = json.loads(upstream.calls[1].request.content)["input"]
    assert answer == "Done."
    assert sent[1:-1] == list(REPLAYED)
    assert sent[-1] == {
        "type": "function_call_output",
        "call_id": "call_weather_paris",
        "output": "light rain",
    }


def _mask_commentary(message: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = _replayed_fields(message)
    note: Final = fields["commentary"]
    assert isinstance(note, str)
    return {**message, "provider_specific_fields": {**fields, "commentary": "*" * len(note)}}


def _edit_phase(message: Mapping[str, object]) -> Mapping[str, object]:
    return {**message, "provider_specific_fields": {**_replayed_fields(message), "phase": "commentary"}}


def _edit_arguments(message: Mapping[str, object]) -> Mapping[str, object]:
    tool_calls: Final = message["tool_calls"]
    assert isinstance(tool_calls, list)
    edited_call: Final = {**tool_calls[0], "function": {**tool_calls[0]["function"], "arguments": '{"city":"Lyon"}'}}
    return {**message, "tool_calls": [edited_call]}


def _note_item(text: str) -> Mapping[str, object]:
    return {**REPLAYED[0], "content": [{"type": "output_text", "text": text}]}


@pytest.mark.parametrize(
    ("edit", "expected_note", "expected_text", "expected_phase", "expected_arguments"),
    [
        (
            _edit_content,
            "Checking the weather.",
            "Checking the weather. Paris: heavy rain.",
            "final_answer",
            '{"city":"Paris"}',
        ),
        (_mask_commentary, "*" * len("Checking the weather."), "Paris: light rain.", "final_answer", '{"city":"Paris"}'),
        (_edit_phase, "Checking the weather.", "Paris: light rain.", "commentary", '{"city":"Paris"}'),
        (_edit_arguments, "Checking the weather.", "Paris: light rain.", "final_answer", '{"city":"Lyon"}'),
    ],
    ids=["content", "masked-commentary", "phase", "arguments"],
)
def test_an_edited_chat_field_wins_over_the_recorded_items(
    edit: Callable[[Mapping[str, object]], Mapping[str, object]],
    expected_note: str,
    expected_text: str,
    expected_phase: str,
    expected_arguments: str,
) -> None:
    sent: Final = _next_turn_input(edit(_assistant_turn(OUTPUT, stream=False)))

    assert _types(sent[1:-1]) == ["reasoning", "reasoning", "message", "message", "function_call"]
    assert sent[3] == _note_item(expected_note)
    assert sent[4]["content"] == [{"type": "output_text", "text": expected_text}]
    assert sent[4]["phase"] == expected_phase
    assert sent[5]["arguments"] == expected_arguments


def test_recorded_reasoning_another_model_minted_is_not_replayed_to_openai() -> None:
    minted_on_bedrock: Final = {
        **FIRST_REASONING,
        "encrypted_content": "litellm_reasoning_origin:bedrock/openai.gpt-6.1-sol:enc_first",
    }
    assistant: Final = _assistant_turn((minted_on_bedrock, SECOND_REASONING, WEATHER_CALL), stream=False)
    assert "openai_responses_replay" in _replayed_fields(assistant)

    sent: Final = _next_turn_input(assistant)

    assert [item.get("encrypted_content") for item in sent[1:-1]] == ["enc_second", None]
    assert _types(sent[1:-1]) == ["reasoning", "function_call"]


def _without_replay(fields: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in fields.items() if key != "openai_responses_replay"}


def _with_replay(fields: Mapping[str, object], replay: object) -> Mapping[str, object]:
    return {**fields, "openai_responses_replay": replay}


def _replay_of(fields: Mapping[str, object]) -> Mapping[str, object]:
    replay: Final = fields["openai_responses_replay"]
    assert isinstance(replay, Mapping)
    return replay


@pytest.mark.parametrize(
    "corrupt",
    [
        _without_replay,
        lambda fields: _with_replay(fields, {**_replay_of(fields), "checksum": "0" * 64}),
        lambda fields: _with_replay(fields, {**_replay_of(fields), "version": 2}),
        lambda fields: _with_replay(fields, {**_replay_of(fields), "items": [{"type": "message", "parts": [-1]}]}),
        lambda fields: _with_replay(fields, "not a replay"),
    ],
    ids=["missing", "checksum", "version", "items", "not-a-mapping"],
)
def test_missing_or_corrupt_replay_metadata_falls_back_to_the_chat_fields(
    corrupt: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> None:
    assistant: Final = _assistant_turn(OUTPUT, stream=False)

    sent: Final = _next_turn_input({**assistant, "provider_specific_fields": corrupt(_replayed_fields(assistant))})

    assert _types(sent[1:-1]) == ["reasoning", "reasoning", "message", "message", "function_call"]
    assert sent[3] == _note_item("Checking the weather.")
    assert sent[4]["content"] == [{"type": "output_text", "text": "Paris: light rain."}]
    assert sent[4]["phase"] == "final_answer"


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_an_unphased_answer_after_commentary_is_never_labeled_commentary(stream: bool) -> None:
    unphased_answer: Final = {key: value for key, value in FINAL_ANSWER.items() if key != "phase"}
    assistant: Final = _assistant_turn((WEATHER_CALL, COMMENTARY, unphased_answer), stream=stream)

    sent: Final = _next_turn_input(_edit_content(assistant))

    assert _replayed_fields(assistant).get("phase") is None
    assert _types(sent[1:-1]) == ["message", "message", "function_call"]
    assert sent[1] == _note_item("Checking the weather.")
    assert "phase" not in sent[2]


@pytest.mark.parametrize("separate", [False, True])
def test_saved_turn_with_old_separators_preserves_empty_and_multipart_message_boundaries(separate: bool) -> None:
    commentary: Final = {
        "type": "message",
        "role": "assistant",
        "phase": "commentary",
        "content": [{"type": "output_text", "text": ""}, {"type": "output_text", "text": "note"}],
    }
    empty: Final = {**commentary, "content": []}
    answer: Final = {
        "type": "message",
        "role": "assistant",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": "Paris"}, {"type": "output_text", "text": "!"}],
    }
    items: Final = (
        (empty, commentary, answer, empty, commentary) if separate else (empty, commentary, empty, commentary)
    )
    provider_fields: Final = {"commentary": "\n\nnote\n\n\n\nnote"} if separate else {}
    message: Final = {
        "role": "assistant",
        "content": "Paris!" if separate else "\n\nnote\n\n\n\nnote",
        "provider_specific_fields": provider_fields,
    }
    empty_entry: Final = {"type": "message", "phase": "commentary", "parts": []}
    note_entry: Final = {**empty_entry, "parts": [0, 4]}
    entries: Final = (
        empty_entry,
        note_entry,
        *([{"type": "message", "phase": "final_answer", "parts": [5, 1]}] if separate else []),
        empty_entry,
        note_entry,
    )
    replayed: Final = history.replay_items(_resealed(message, entries), replay_tool_search=True)
    assert replayed is not None
    assert replayed.items == items


def _with_text(item: Mapping[str, object], text: str) -> Mapping[str, object]:
    return {**item, "content": [{"type": "output_text", "text": text, "annotations": []}]}


@pytest.mark.parametrize("edited", [False, True], ids=["unchanged", "edited"])
def test_cache_and_ollama_flatten_a_replayed_turn_in_provider_order(edited: bool) -> None:
    first: Final = _with_text(COMMENTARY, "First note. ")
    answer: Final = _with_text(FINAL_ANSWER, "Answer. ")
    later: Final = {**_with_text(COMMENTARY, "Later note."), "id": "msg_later"}
    assistant: Final = _assistant_turn((first, answer, later), stream=False)
    fields: Final = {**_replayed_fields(assistant), "commentary": "Edited note. "}
    turn: Final = {**assistant, "provider_specific_fields": fields} if edited else assistant
    expected: Final = "Edited note. Answer. " if edited else "First note. Answer. Later note."
    assert RedisSemanticCache._get_prompt_from_kwargs(messages=[turn]) == expected
    prompt: Final = OllamaConfig().transform_request("local-model", [turn], {}, {"text_completion": True}, {})
    assert prompt["prompt"] == expected


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("answer", [False, True], ids=["notes", "with-answer"])
def test_empty_progress_notes_preserve_replay_without_adding_paragraphs(stream: bool, answer: bool) -> None:
    empty: Final = {**COMMENTARY, "id": "msg_empty", "content": []}
    blank: Final = {**_with_text(COMMENTARY, ""), "id": "msg_blank"}
    second: Final = {**_with_text(COMMENTARY, " "), "id": "msg_space"}
    notes: Final = (empty, COMMENTARY, blank, second)
    assistant: Final = _assistant_turn((*notes, FINAL_ANSWER) if answer else notes, stream=stream)
    visible: Final = "Checking the weather.\n\n "
    assert assistant["content"] == ("Paris: light rain." if answer else visible)
    assert _replayed_fields(assistant).get("commentary") == (visible if answer else None)
    sent: Final = _next_turn_input(assistant)
    replayed: Final = [
        {**REPLAYED[0], "content": []},
        REPLAYED[0],
        {**REPLAYED[0], "content": [{"type": "output_text", "text": ""}]},
        {**REPLAYED[0], "content": [{"type": "output_text", "text": " "}]},
    ]
    assert sent[1:-1] == ([*replayed, REPLAYED[-1]] if answer else replayed)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_two_commentary_notes_before_a_tool_call_assemble_with_a_separator(stream: bool) -> None:
    second_note: Final = {**_with_text(COMMENTARY, "Looking up the weather now."), "id": "msg_second_note"}
    assistant: Final = _assistant_turn((COMMENTARY, second_note, WEATHER_CALL), stream=stream)

    assert assistant["content"] == "Checking the weather.\n\nLooking up the weather now."
    assert "commentary" not in _replayed_fields(assistant)
    sent: Final = _next_turn_input(assistant)
    assert sent[1:-1] == [
        REPLAYED[0],
        {**REPLAYED[0], "content": [{"type": "output_text", "text": "Looking up the weather now."}]},
        REPLAYED[3],
    ]


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize(
    "response_format",
    [{"type": "json_object"}, {"type": "json_schema", "json_schema": {"name": "city", "schema": {"type": "object"}}}],
    ids=["json_object", "json_schema"],
)
def test_a_structured_output_turn_returns_the_answer_and_keeps_the_note_apart(
    stream: bool, response_format: Mapping[str, object]
) -> None:
    second_answer: Final = {**_with_text(FINAL_ANSWER, '{"city":"Nice"}'), "id": "msg_second_answer"}
    output: Final = (COMMENTARY, _with_text(FINAL_ANSWER, '{"city":"Lyon"}'), second_answer)

    assistant: Final = _assistant_turn(output, stream=stream, response_format=response_format)

    assert assistant["content"] == '{"city":"Lyon"}'
    assert _replayed_fields(assistant)["commentary"] == "Checking the weather."
    assert _replayed_fields(assistant)["phase"] == "final_answer"


def _streamed_parts(chunk: ModelResponseStream) -> tuple[str, ...]:
    delta: Final = chunk.choices[0].delta if chunk.choices else None
    if delta is None:
        return ()
    return (
        *(("note",) if (delta.provider_specific_fields or {}).get("commentary") else ()),
        *((str(delta.content),) if delta.content else ()),
        *(("tool call",) if delta.tool_calls else ()),
    )


@pytest.mark.parametrize(
    "output, expected",
    [
        ((COMMENTARY, FINAL_ANSWER), ["note", "Paris: ", "light rain."]),
        (OUTPUT, ["Checking the weather.", "tool call", "Paris: ", "light rain."]),
    ],
    ids=["answer", "tool_call_then_answer"],
)
def test_a_streamed_note_arrives_before_the_answer(
    output: Sequence[Mapping[str, object]], expected: Sequence[str]
) -> None:
    upstream_url, route_params = _route(OPENAI_MODEL)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=upstream_url).mock(return_value=_sse(output))
        chunks: Final = list(
            litellm.completion(
                model=OPENAI_MODEL,
                messages=[USER],
                tools=list(TOOLS),
                api_key="synthetic",
                stream=True,
                **route_params,
            )
        )

    parts: Final = [part for part, _ in groupby(chain.from_iterable(map(_streamed_parts, chunks)))]
    assert parts == expected


SECOND_NOTE: Final = {**_with_text(COMMENTARY, "Looking up the weather now."), "id": "msg_second_note"}
LYON_CALL: Final = {**WEATHER_CALL, "id": "fc_lyon", "call_id": "call_weather_lyon", "arguments": '{"city":"Lyon"}'}


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize(
    ("output", "replayed"),
    [
        (OUTPUT, REPLAYED),
        (
            (COMMENTARY, SECOND_NOTE, WEATHER_CALL, FINAL_ANSWER),
            (_note_item("Checking the weather."), _note_item("Looking up the weather now."), *REPLAYED[3:]),
        ),
    ],
    ids=["one-note", "two-notes"],
)
def test_notes_before_a_tool_call_and_an_answer_replay_as_their_own_items_on_the_next_turn(
    stream: bool, output: Sequence[Mapping[str, object]], replayed: Sequence[Mapping[str, object]]
) -> None:
    assistant: Final = _assistant_turn(output, stream=stream)

    sent: Final = _next_turn_input(assistant)

    assert sent[1:-1] == list(replayed)


@pytest.mark.parametrize(
    "output, expected",
    [
        (
            (COMMENTARY, SECOND_NOTE, WEATHER_CALL),
            ["Checking the weather.\n\nLooking up the weather now.", "tool call"],
        ),
        (
            (COMMENTARY, WEATHER_CALL, SECOND_NOTE, LYON_CALL),
            ["Checking the weather.", "tool call", "\n\nLooking up the weather now.", "tool call"],
        ),
        (
            (COMMENTARY, WEATHER_CALL, SECOND_NOTE),
            ["Checking the weather.", "tool call", "\n\nLooking up the weather now."],
        ),
    ],
    ids=["notes_then_call", "note_before_each_call", "note_after_the_call"],
)
def test_a_streamed_tool_turn_sends_each_note_before_the_tool_call_that_follows_it(
    output: Sequence[Mapping[str, object]], expected: Sequence[str]
) -> None:
    upstream_url, route_params = _route(OPENAI_MODEL)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=upstream_url).mock(return_value=_sse(output))
        chunks: Final = list(
            litellm.completion(
                model=OPENAI_MODEL,
                messages=[USER],
                tools=list(TOOLS),
                api_key="synthetic",
                stream=True,
                **route_params,
            )
        )

    parts: Final = [part for part, _ in groupby(chain.from_iterable(map(_streamed_parts, chunks)))]
    assert parts == expected
    streamed: Final = _assistant_turn(output, stream=True)
    unstreamed: Final = _assistant_turn(output, stream=False)
    assert streamed["content"] == unstreamed["content"]
    assert _next_turn_input(streamed) == _next_turn_input(unstreamed)
    assert [item.get("phase") for item in _next_turn_input(streamed)[1:-1] if item["type"] == "message"] == [
        "commentary",
        "commentary",
    ]


@pytest.mark.asyncio
async def test_a_messages_client_bridged_through_chat_gets_the_notes_as_a_text_block_before_the_tool_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", True)
    upstream_url, route_params = _route(OPENAI_MODEL)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=upstream_url).mock(return_value=_sse((COMMENTARY, SECOND_NOTE, WEATHER_CALL)))
        served: Final = await litellm.anthropic.messages.acreate(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": "Weather in Paris? Narrate as you go."}],
            tools=[{"name": "get_weather", "input_schema": TOOLS[0]["function"]["parameters"]}],
            max_tokens=64,
            stream=True,
            api_key="synthetic",
            **route_params,
        )
        sse: Final = b"".join([event async for event in served]).decode()

    events: Final = [json.loads(line.removeprefix("data: ")) for line in sse.splitlines() if line.startswith("data: ")]
    filled: Final = {event["index"] for event in events if event["type"] == "content_block_delta"}
    started: Final = [event for event in events if event["type"] == "content_block_start" and event["index"] in filled]
    text: Final = "".join(
        event["delta"]["text"]
        for event in events
        if event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta"
    )
    assert [event["content_block"]["type"] for event in started] == ["text", "tool_use"]
    assert text == "Checking the weather.\n\nLooking up the weather now."


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_a_lone_surrogate_in_the_reply_still_gets_a_record(stream: bool) -> None:
    assistant: Final = _assistant_turn((_with_text(COMMENTARY, "Checking \ud83d"), WEATHER_CALL), stream=stream)

    assert "openai_responses_replay" in _replayed_fields(assistant)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_a_last_message_the_bridge_cannot_read_leaves_the_turn_without_a_phase(stream: bool) -> None:
    unreadable: Final = {**_with_text(FINAL_ANSWER, "It is raining in Paris."), "phase": "summary"}
    assistant: Final = _assistant_turn((COMMENTARY, WEATHER_CALL, unreadable), stream=stream)

    assert _replayed_fields(assistant).get("phase") is None


@pytest.mark.parametrize("model", [OPENAI_MODEL, AZURE_MODEL], ids=["openai", "azure"])
def test_a_phase_openai_does_not_define_is_dropped_under_drop_params(model: str) -> None:
    assistant: Final = _assistant_turn(OUTPUT, stream=False, model=model)

    sent: Final = _next_turn_input(
        {**assistant, "provider_specific_fields": {"phase": "analysis"}}, model=model, drop_params=True
    )

    assert _types(sent[1:-1]) == ["reasoning", "reasoning", "message", "function_call"]
    assert "phase" not in sent[3]


@pytest.mark.parametrize("model", [OPENAI_MODEL, AZURE_MODEL], ids=["openai", "azure"])
def test_a_phase_openai_does_not_define_is_rejected_without_drop_params(model: str) -> None:
    assistant: Final = _assistant_turn(OUTPUT, stream=False, model=model)
    upstream_url, route_params = _route(model)

    with respx.mock(assert_all_called=False) as router:
        upstream: Final = router.post(url__startswith=upstream_url).mock(
            return_value=httpx.Response(200, json=_response((FOLLOW_UP,)))
        )
        with pytest.raises(litellm.BadRequestError, match="'analysis'"):
            litellm.completion(
                model=model,
                messages=[USER, {**assistant, "phase": "analysis"}, TOOL_RESULT],
                tools=list(TOOLS),
                api_key="synthetic",
                **route_params,
            )

    assert not upstream.called


def _phase_runs(chunks: Sequence[object]) -> list[tuple[object, str]]:
    return [
        (phase, "".join(str(text) for text, _ in run))
        for phase, run in groupby(_text_chunk_phases(chunks), key=itemgetter(1))
    ]


def _cached_chunks(
    model: str, reasoning: bool = True, *, output: Sequence[Mapping[str, object]] = OUTPUT
) -> tuple[ModelResponseStream, ...]:
    assistant: Final = _assistant_turn(output, stream=False, model=model)
    reasoning_fields: Final = frozenset({"reasoning_content", "reasoning_items", "thinking_blocks"})
    message: Final = {key: value for key, value in assistant.items() if reasoning or key not in reasoning_fields}
    cached: Final = {
        "id": "chatcmpl-cached",
        "object": "chat.completion",
        "created": 1700000000,
        "model": MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
    }
    return tuple(convert_to_streaming_response(cached))


@pytest.mark.parametrize("model", [OPENAI_MODEL, AZURE_MODEL], ids=["openai", "azure"])
@pytest.mark.parametrize("reasoning", [True, False], ids=["with-reasoning", "text-only"])
def test_a_cached_turn_replayed_as_a_stream_labels_each_text_chunk_with_its_message_phase(
    model: str, reasoning: bool
) -> None:
    chunks: Final = _cached_chunks(model, reasoning)

    assert _phase_runs(chunks) == [("final_answer", "Paris: light rain.")]
    rebuilt: Final = litellm.stream_chunk_builder(list(chunks)).choices[0].message
    assert (
        rebuilt.provider_specific_fields
        == _assistant_turn(OUTPUT, stream=False, model=model)["provider_specific_fields"]
    )


@pytest.mark.parametrize("cached_stream", [False, True], ids=["live", "cache-hit"])
def test_commentary_only_turn_retains_separators_and_phase_on_streamed_content(cached_stream: bool) -> None:
    second: Final = {**_with_text(COMMENTARY, "Looking up the weather."), "id": "msg_second_note"}
    empty: Final = {**COMMENTARY, "id": "msg_empty", "content": []}
    output: Final = (empty, COMMENTARY, second, WEATHER_CALL)
    assistant: Final = _assistant_turn(output, stream=False)
    cached: Final = {
        "id": "chatcmpl-cached",
        "object": "chat.completion",
        "created": 1700000000,
        "model": MODEL,
        "choices": [{"index": 0, "message": assistant, "finish_reason": "tool_calls"}],
    }

    chunks: Final = (
        tuple(convert_to_streaming_response(cached)) if cached_stream else _streamed_chunks(OPENAI_MODEL, output=output)
    )

    assert _phase_runs(chunks) == [("commentary", "Checking the weather.\n\nLooking up the weather.")]


@pytest.mark.parametrize("fields", [None, ["not", "a", "mapping"]], ids=["no-fields", "malformed-fields"])
def test_an_assistant_message_the_app_wrote_replays_without_a_phase(fields: object) -> None:
    sent: Final = _next_turn_input(
        {
            "role": "assistant",
            "content": "Checking Paris.",
            "tool_calls": [
                {
                    "id": "call_weather_paris",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
            "provider_specific_fields": fields,
        }
    )

    assert _types(sent[1:-1]) == ["message", "function_call"]
    assert "phase" not in sent[1]


SEARCH_CALL: Final = {
    "type": "tool_search_call",
    "id": "tsc_weather",
    "arguments": {"paths": ["get_weather"]},
    "status": "completed",
}
SEARCH_OUTPUT: Final = {
    "type": "tool_search_output",
    "id": "tso_weather",
    "status": "completed",
    "tools": [{"name": "get_weather"}],
}


@pytest.mark.parametrize(
    ("tools", "expected"),
    [
        ((*TOOLS, {"type": "tool_search"}), ["tool_search_call", "tool_search_output", *_types(REPLAYED)]),
        (TOOLS, ["reasoning", "reasoning", "message", "message", "function_call"]),
    ],
    ids=["searching", "not-searching"],
)
def test_tool_search_items_replay_only_when_the_next_request_searches(
    tools: Sequence[Mapping[str, object]], expected: Sequence[str]
) -> None:
    assistant: Final = _assistant_turn((SEARCH_CALL, SEARCH_OUTPUT, *OUTPUT), stream=False)

    sent: Final = _next_turn_input(assistant, tools=tools)

    assert _types(sent[1:-1]) == list(expected)


DEADLINE: Final = {
    "type": "reasoning_deadline",
    "id": "rd_1",
    "deadline": "2026-12-16T00:00:00Z",
    "reason": "activated",
}
REMINDER: Final = {"type": "current_time_reminder", "id": "ctr_1", "current_time": "2026-12-15T00:00:00Z"}
CLOCK_CALL: Final = {"type": "clock_call", "id": "cc_1", "status": "completed"}
CLOCK_OUTPUT: Final = {"type": "clock_call_output", "id": "cco_1", "current_time": "2026-12-15T00:00:05Z"}


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize(
    ("reasoning_effort", "replayed"),
    [
        (
            {"experimental": {"persistent": {"deadline": "24h"}}},
            [DEADLINE, REMINDER, *REPLAYED[:2], CLOCK_CALL, CLOCK_OUTPUT, *REPLAYED[2:]],
        ),
        ("high", list(REPLAYED)),
    ],
    ids=["persistent-turn", "plain-turn"],
)
def test_persistent_reasoning_items_replay_where_openai_emitted_them_while_the_chat_stays_persistent(
    stream: bool, reasoning_effort: object, replayed: list[Mapping[str, object]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(litellm.model_cost, MODEL, {**litellm.model_cost[MODEL], "supports_persistent_reasoning": True})
    output: Final = (DEADLINE, REMINDER, COMMENTARY, FIRST_REASONING, CLOCK_CALL, CLOCK_OUTPUT, *OUTPUT[2:])
    assistant: Final = _assistant_turn(output, stream=stream)

    sent: Final = _next_turn_input(assistant, reasoning_effort=reasoning_effort)

    assert sent[1:-1] == replayed


WEB_SEARCH: Final = {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search"}}


@pytest.mark.parametrize(
    ("output", "stream", "terminal_event", "status"),
    [
        (NOTE_AFTER_CALL_OUTPUT, False, "response.completed", "incomplete"),
        (NOTE_AFTER_CALL_OUTPUT, True, "response.incomplete", "incomplete"),
        ((WEB_SEARCH, *NOTE_AFTER_CALL_OUTPUT), False, "response.completed", "completed"),
        ((WEB_SEARCH, *NOTE_AFTER_CALL_OUTPUT), True, "response.completed", "completed"),
    ],
    ids=["incomplete-json", "incomplete-stream", "unsupported-item-json", "unsupported-item-stream"],
)
def test_an_incomplete_or_unsupported_output_records_no_replay(
    output: Sequence[Mapping[str, object]], stream: bool, terminal_event: str, status: str
) -> None:
    assistant: Final = _assistant_turn(output, stream=stream, terminal_event=terminal_event, status=status)

    sent: Final = _next_turn_input(assistant)

    assert "openai_responses_replay" not in _replayed_fields(assistant)
    assert _types(sent[1:-1]) == ["reasoning", "reasoning", "message", "message", "function_call"]
    assert sent[3] == _note_item("Checking the weather.")


def _chunks_before_error(stream: Iterator[object]) -> Iterator[object]:
    try:
        yield from stream
    except MidStreamFallbackError:
        return


def _streamed_chunks(
    model: str, terminal_event: str | None = "response.completed", *, output: Sequence[Mapping[str, object]] = OUTPUT
) -> tuple[object, ...]:
    upstream_url, route_params = _route(model)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=upstream_url).mock(return_value=_sse(output, terminal_event))
        stream: Final = litellm.completion(
            model=model, messages=[USER], tools=list(TOOLS), api_key="synthetic", stream=True, **route_params
        )
        return tuple(_chunks_before_error(iter(stream)))


async def _async_streamed_chunks(model: str) -> tuple[object, ...]:
    upstream_url, route_params = _route(model)
    with respx.mock(assert_all_called=True) as router:
        router.post(url__startswith=upstream_url).mock(return_value=_sse(OUTPUT))
        stream: Final = await litellm.acompletion(
            model=model, messages=[USER], tools=list(TOOLS), api_key="synthetic", stream=True, **route_params
        )
        return tuple([chunk async for chunk in stream])


def test_an_interrupted_stream_records_no_replay() -> None:
    received: Final = _streamed_chunks(OPENAI_MODEL, terminal_event=None, output=NOTE_AFTER_CALL_OUTPUT)
    assistant: Final = litellm.stream_chunk_builder(list(received), messages=[USER]).choices[0].message.model_dump()

    assert assistant["content"] == "Paris: light rain."
    assert _replayed_fields(assistant) == {"commentary": "Checking the weather."}


def _text_chunk_phases(chunks: Sequence[object]) -> list[tuple[object, object]]:
    texts: Final = tuple(chunk for chunk in chunks if chunk.choices and chunk.choices[0].delta.content)
    return [(chunk.choices[0].delta.content, (chunk.provider_specific_fields or {}).get("phase")) for chunk in texts]


@pytest.mark.parametrize(
    ("model", "note_phase", "answer_phase"),
    [
        (OPENAI_MODEL, "commentary", "final_answer"),
        (AZURE_MODEL, "commentary", "final_answer"),
        (XAI_MODEL, "commentary", None),
    ],
    ids=["openai", "azure", "xai"],
)
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_each_streamed_text_chunk_carries_the_phase_of_its_message(
    model: str, note_phase: str | None, answer_phase: str | None, use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    chunks: Final = await _async_streamed_chunks(model) if use_async else _streamed_chunks(model)

    assert _text_chunk_phases(chunks) == [
        ("Checking the weather.", note_phase),
        ("Paris: ", answer_phase),
        ("light rain.", answer_phase),
    ]


def _openai_sdk_message(chunks: Sequence[object]) -> dict[str, object]:
    state: Final = ChatCompletionStreamState()
    for chunk in chunks:
        state.handle_chunk(
            ChatCompletionChunk.model_validate(
                {"model": MODEL, **json.loads(chunk.model_dump_json(exclude_none=True, exclude_unset=True))}
            )
        )
    return state.get_final_completion().choices[0].message.model_dump(exclude_none=True)


@pytest.mark.parametrize("model", [OPENAI_MODEL, AZURE_MODEL], ids=["openai", "azure"])
@pytest.mark.parametrize("stream_of", [_streamed_chunks, _cached_chunks], ids=["live", "cache-hit"])
def test_a_stream_assembled_by_the_openai_sdk_keeps_one_phase_and_replays_the_next_turn(
    model: str, stream_of: Callable[..., Sequence[object]]
) -> None:
    assistant: Final = _openai_sdk_message(stream_of(model, output=NOTE_AFTER_CALL_OUTPUT))

    sent: Final = _next_turn_input(assistant, model=model)

    assert _replayed_fields(assistant)["phase"] == "final_answer"
    assert sent[1:-1] == list(NOTE_AFTER_CALL_REPLAYED)


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_a_route_without_replay_records_no_phase_or_replay(stream: bool) -> None:
    assistant: Final = _assistant_turn(NOTE_AFTER_CALL_OUTPUT, stream=stream, model=XAI_MODEL)

    assert _replayed_fields(assistant) == {"commentary": "Checking the weather."}


def test_a_route_without_replay_ignores_a_recorded_replay() -> None:
    sent: Final = _next_turn_input(_assistant_turn(OUTPUT, stream=False), model=XAI_MODEL)

    assert _types(sent[1:-1]) == ["reasoning", "reasoning", "message", "message", "function_call"]
    assert sent[3] == {key: value for key, value in _note_item("Checking the weather.").items() if key != "phase"}
    assert all("phase" not in item for item in sent)


SECOND_THOUGHT: Final = {**SECOND_REASONING, "summary": [{"type": "summary_text", "text": "Lyon is likely dry."}]}


@pytest.mark.parametrize(
    ("model", "expected_ids", "expected_text"),
    [
        (OPENAI_MODEL, ["rs_first", "rs_second"], "Paris is likely wet. Lyon is likely dry."),
        (AZURE_MODEL, ["rs_first", "rs_second"], "Paris is likely wet. Lyon is likely dry."),
        (XAI_MODEL, ["rs_second"], "Lyon is likely dry."),
    ],
    ids=["openai", "azure", "xai"],
)
def test_only_replaying_routes_keep_every_reasoning_item_of_a_tool_call_turn(
    model: str, expected_ids: list[str], expected_text: str
) -> None:
    assistant: Final = _assistant_turn(
        (FIRST_REASONING, WEATHER_CALL, SECOND_THOUGHT, LYON_CALL), stream=False, model=model
    )

    reasoning_items: Final = assistant["reasoning_items"]
    assert isinstance(reasoning_items, list)
    assert [item["id"] for item in reasoning_items] == expected_ids
    assert assistant["reasoning_content"] == expected_text


@pytest.mark.parametrize(
    ("model", "expected_content"),
    [(OPENAI_MODEL, None), (AZURE_MODEL, None), (XAI_MODEL, "")],
    ids=["openai", "azure", "xai"],
)
def test_only_replaying_routes_end_a_streamed_tool_call_turn_with_null_content(
    model: str, expected_content: str | None
) -> None:
    assistant: Final = _assistant_turn((FIRST_REASONING, WEATHER_CALL), stream=True, model=model)

    assert assistant["content"] == expected_content


def _resealed(message: Mapping[str, object], items: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    chat: Final = history._chat_message(message)
    assert chat is not None
    entries: Final = history._Replay.model_validate({"version": 1, "items": items, "checksum": ""}).items
    replay: Final = {"version": 1, "items": list(items), "checksum": history._checksum(chat, entries)}
    return {**message, "provider_specific_fields": _with_replay(_replayed_fields(message), replay)}


def test_saved_turn_from_before_commentary_was_separated_replays_both_notes() -> None:
    first: Final = "Checking. "
    second: Final = "Still looking."
    message: Final = {
        "role": "assistant",
        "content": first + second,
        "provider_specific_fields": {"phase": "commentary"},
    }
    entries: Final = tuple({"type": "message", "parts": [len(text)], "phase": "commentary"} for text in (first, second))
    saved: Final = _resealed(message, entries)

    result: Final = history.replay_items(saved, replay_tool_search=False)

    assert result is not None
    assert result.items == tuple(
        {
            "type": "message",
            "role": "assistant",
            "phase": "commentary",
            "content": [{"type": "output_text", "text": text}],
        }
        for text in (first, second)
    )


@pytest.mark.parametrize(
    "items",
    [
        (
            {"type": "message", "parts": [21]},
            {"type": "function_call", "index": 1},
            {"type": "message", "parts": [7, 11]},
        ),
        (
            {"type": "message", "parts": [5]},
            {"type": "function_call", "index": 0},
            {"type": "message", "parts": [7, 11]},
        ),
    ],
    ids=["tool-call-index", "text-lengths"],
)
def test_a_resealed_record_that_does_not_fit_the_chat_fields_falls_back(items: Sequence[Mapping[str, object]]) -> None:
    assistant: Final = _assistant_turn((COMMENTARY, WEATHER_CALL, FINAL_ANSWER), stream=False)

    sent: Final = _next_turn_input(_resealed(assistant, items))

    assert _types(sent[1:-1]) == ["message", "message", "function_call"]
    assert sent[1] == _note_item("Checking the weather.")
    assert sent[2]["content"] == [{"type": "output_text", "text": "Paris: light rain."}]


PATCH_CALL: Final = {
    "type": "custom_tool_call",
    "id": "ctc_patch",
    "call_id": "call_patch_readme",
    "name": "apply_patch",
    "input": "*** Begin Patch\n*** End Patch",
    "status": "completed",
}


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_a_custom_tool_call_replays_with_its_custom_output(stream: bool) -> None:
    assistant: Final = _assistant_turn((COMMENTARY, PATCH_CALL), stream=stream)

    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(OPENAI_RESPONSES_URL).mock(
            return_value=httpx.Response(200, json=_response((FOLLOW_UP,)))
        )
        litellm.completion(
            model=OPENAI_MODEL,
            messages=[USER, assistant, {"role": "tool", "tool_call_id": "call_patch_readme", "content": "applied"}],
            tools=[{"type": "custom", "custom": {"name": "apply_patch"}}],
            api_key="synthetic",
        )
    sent: Final = json.loads(upstream.calls[0].request.content)["input"]

    assert sent[1:] == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checking the weather."}],
            "phase": "commentary",
        },
        {
            "type": "custom_tool_call",
            "call_id": "call_patch_readme",
            "name": "apply_patch",
            "input": PATCH_CALL["input"],
        },
        {"type": "custom_tool_call_output", "call_id": "call_patch_readme", "output": "applied"},
    ]


@pytest.mark.parametrize("model", [OPENAI_MODEL, XAI_MODEL])
@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
def test_separated_commentary_keeps_citations_relative_to_the_notes(stream: bool, model: str) -> None:
    citation: Final = {
        "type": "url_citation",
        "url": "https://example.com/weather",
        "title": "Weather",
        "start_index": 0,
        "end_index": 4,
    }
    first: Final = {
        **COMMENTARY,
        "content": [
            {"type": "output_text", "text": "See ", "annotations": []},
            {"type": "output_text", "text": "rain", "annotations": [citation]},
        ],
    }
    second: Final = {
        **COMMENTARY,
        "id": "msg_second",
        "content": [{"type": "output_text", "text": "rain again", "annotations": [citation]}],
    }
    answer: Final = {**FINAL_ANSWER, "content": [{"type": "output_text", "text": "rain", "annotations": [citation]}]}
    assistant: Final = _assistant_turn((first, _with_text(COMMENTARY, ""), second, answer), stream=stream, model=model)
    assert assistant["content"] == "rain"
    assert _replayed_fields(assistant)["commentary"] == "See rain\n\nrain again"
    assert _replayed_fields(assistant)["commentary_annotations"] == [
        {**citation, "start_index": 4, "end_index": 8},
        {**citation, "start_index": 10, "end_index": 14},
    ]
    assert assistant.get("annotations") == _assistant_turn((answer,), stream=stream, model=model).get("annotations")
    if not stream:
        assert assistant["annotations"] == [citation]


@pytest.mark.parametrize(
    "model", [OPENAI_MODEL, AZURE_MODEL, "anthropic/claude-sonnet-5-5", "vertex_ai/claude-sonnet-5-5"]
)
@pytest.mark.parametrize("edited", [False, True])
def test_history_token_estimate_counts_every_saved_note_once(model: str, edited: bool) -> None:
    assistant: Final = _assistant_turn((COMMENTARY, FINAL_ANSWER), stream=False)
    message: Final = {**assistant, "content": "Edited answer"} if edited else assistant
    expected: Final = {
        "role": "assistant",
        "content": message["content"],
        "reasoning_content": _replayed_fields(assistant)["commentary"],
    }
    assert litellm.token_counter(model=model, messages=[message]) == litellm.token_counter(
        model=model, messages=[expected]
    )


@pytest.mark.parametrize("effort", ["none", "low"])
def test_token_estimate_counts_the_note_both_chat_routes_send(effort: str) -> None:
    model: Final = f"openai/{MODEL}"
    assistant: Final = _assistant_turn((COMMENTARY, FINAL_ANSWER), stream=False)
    messages: Final = [dict(assistant), {"role": "user", "content": "Continue."}]
    native_chat: Final = effort == "none"
    reply: Final = (
        {
            "id": "chatcmpl_followup",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-6.2-sol",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        if native_chat
        else _response((FOLLOW_UP,))
    )
    with respx.mock(assert_all_called=True) as router:
        upstream: Final = router.post(
            "https://api.openai.com/v1/chat/completions" if native_chat else OPENAI_RESPONSES_URL
        ).respond(json=reply)
        litellm.completion(
            model=model, messages=messages, tools=list(TOOLS), reasoning_effort=effort, api_key="synthetic"
        )
    outbound: Final = json.loads(upstream.calls.last.request.content)
    if native_chat:
        assert outbound["messages"][0]["content"] == f"Checking the weather.\n\n{assistant['content']}"
    else:
        assert outbound["input"][0]["content"][0]["text"] == "Checking the weather."
    sent: Final = [
        {"role": "assistant", "content": assistant["content"], "reasoning_content": "Checking the weather."},
        messages[1],
    ]
    assert litellm.token_counter(model=model, messages=messages, tools=list(TOOLS)) == litellm.token_counter(
        model=model, messages=sent, tools=list(TOOLS)
    )
