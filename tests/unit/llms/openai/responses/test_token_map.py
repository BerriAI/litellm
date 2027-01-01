import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Final

import pytest

from litellm.litellm_core_utils.guardrail_token_map import token_map_of
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field
from litellm.llms.openai.responses.guardrail_translation.token_map import ResponsesTokenRestorer

_VALUE: Final = 'Jane "JD"\nDoe\\Team'
_TOKEN: Final = "<NAME>"
_RESTORER: Final = ResponsesTokenRestorer(token_map_of({_TOKEN: _VALUE}), False)


async def _events(events: Sequence[Mapping[str, object]]) -> AsyncIterator[object]:
    for event in events:
        yield event


def _delta(kind: str, part: str, index: int, content: int = 0) -> Mapping[str, object]:
    return {
        "type": f"response.{kind}.delta",
        "item_id": f"item_{index}",
        "output_index": index,
        "content_index": content,
        "delta": part,
    }


@pytest.mark.asyncio
async def test_interleaved_arguments_and_text_keep_their_ids_order_and_json() -> None:
    inputs: Final = (
        _delta("output_text", "Hello ", 0),
        _delta("function_call_arguments", '{"first":"<NA', 1),
        _delta("function_call_arguments", '{"second":"<N', 2),
        _delta("output_text", "<NA", 0),
        _delta("output_text", "Unrelated", 0, 1),
        _delta("function_call_arguments", 'ME>"}', 1),
        _delta("function_call_arguments", 'AME>"}', 2),
        _delta("output_text", "ME>", 0),
        _delta("refusal", "<NAME>", 3),
        _delta("reasoning_summary_text", "<NAME>", 4),
    )
    result: Final = [event async for event in _RESTORER.stream(_events(inputs))]
    saved_order: Final = ("type", "item_id", "output_index", "content_index")
    assert [[stream_item_field(e, k) for k in saved_order] for e in result] == [
        [e[k] for k in saved_order] for e in inputs
    ]

    def joined(index: int, part: int = 0) -> str:
        selected: Final = (e for e in result if stream_item_field(e, "output_index") == index)
        return "".join(
            str(stream_item_field(e, "delta")) for e in selected if stream_item_field(e, "content_index") == part
        )

    assert joined(0) == f"Hello {_VALUE}"
    assert joined(0, 1) == "Unrelated"
    assert json.loads(joined(1)) == {"first": _VALUE}
    assert json.loads(joined(2)) == {"second": _VALUE}
    assert joined(3) == joined(4) == _VALUE


def test_only_public_output_fields_are_restored_in_the_returned_copy() -> None:
    raw: Final = {
        "output": [
            {"type": "reasoning", "encrypted_content": _TOKEN, "summary": [{"type": "summary_text", "text": _TOKEN}]},
            {"type": "message", "content": [{"type": "refusal", "refusal": _TOKEN}]},
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps({"nested": _TOKEN})}]},
        ]
    }
    structured: Final = ResponsesTokenRestorer(_RESTORER.token_map, True)
    assert structured.reply(raw) == {
        "output": [
            {"type": "reasoning", "encrypted_content": _TOKEN, "summary": [{"type": "summary_text", "text": _VALUE}]},
            {"type": "message", "content": [{"type": "refusal", "refusal": _VALUE}]},
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps({"nested": _VALUE})}]},
        ]
    }
    assert _VALUE not in str(raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True])
async def test_settled_text_arrives_before_the_provider_sends_the_next_event(structured: bool) -> None:
    first: Final = _delta("output_text", '{"name":"' if structured else "Hello ", 0)

    async def upstream() -> AsyncIterator[object]:
        yield first
        pytest.fail("The first text delta was held back")

    served: Final = ResponsesTokenRestorer(_RESTORER.token_map, structured).stream(upstream())
    assert await anext(served) == first
    await served.aclose()


@pytest.mark.asyncio
async def test_structured_deltas_and_done_agree_for_json_held_inside_a_string() -> None:
    raw: Final = json.dumps({"body": json.dumps({"name": _TOKEN})})
    done: Final = {
        "type": "response.output_text.done",
        "item_id": "item_0",
        "output_index": 0,
        "content_index": 0,
        "text": raw,
    }
    pieces: Final = tuple(_delta("output_text", char, 0) for char in raw)
    structured: Final = ResponsesTokenRestorer(_RESTORER.token_map, True)
    events: Final = [e async for e in structured.stream(_events((*pieces, done)))]
    text: Final = "".join(str(stream_item_field(e, "delta")) for e in events[:-1])
    assert stream_item_field(events[-1], "text") == text
    assert json.loads(json.loads(text)["body"]) == {"name": _VALUE}


@pytest.mark.asyncio
async def test_a_field_without_a_text_done_event_finishes_at_its_part_boundary() -> None:
    stream: Final = ResponsesTokenRestorer(token_map_of({"ABC": "first", "ABCD": "second"}), False)
    part_done: Final = {
        "type": "response.content_part.done",
        "item_id": "item_0",
        "output_index": 0,
        "content_index": 0,
        "part": {"type": "output_text", "text": "ABC"},
    }

    async def upstream() -> AsyncIterator[object]:
        yield _delta("output_text", "ABC", 0)
        yield part_done
        pytest.fail("The text was held past the end of the content part")

    served: Final = stream.stream(upstream())
    assert stream_item_field(await anext(served), "delta") == "first"
    assert stream_item_field(await anext(served), "part") == {"type": "output_text", "text": "first"}
    await served.aclose()


@pytest.mark.asyncio
async def test_an_interrupted_stream_delivers_only_the_accepted_prefix_and_the_provider_error() -> None:
    first: Final = _delta("refusal", "<NA", 0)

    async def upstream() -> AsyncIterator[object]:
        yield first
        raise RuntimeError("stream interrupted")

    served: Final = _RESTORER.stream(upstream())
    assert await anext(served) == first
    with pytest.raises(RuntimeError, match="stream interrupted"):
        await anext(served)


@pytest.mark.asyncio
async def test_stream_snapshots_restore_the_same_visible_fields_as_the_complete_response() -> None:
    public: Final = {"type": "summary_text", "text": _TOKEN}
    reasoning: Final = {"type": "reasoning", "summary": [public], "encrypted_content": _TOKEN}
    call: Final = {"type": "function_call", "id": "fc_1", "name": _TOKEN, "arguments": json.dumps({"person": _TOKEN})}
    opaque: Final = {"type": "compaction", "encrypted_content": _TOKEN}
    response: Final = {"output": [reasoning, call, opaque]}
    inputs: Final = (
        {"type": "response.reasoning_summary_part.added", "part": public},
        {"type": "response.reasoning_summary_text.done", "text": _TOKEN},
        {"type": "response.reasoning_summary_part.done", "part": public},
        {"type": "response.output_item.added", "item": call},
        {"type": "response.output_item.done", "item": call},
        {"type": "response.completed", "response": response},
    )
    events: Final = [e async for e in _RESTORER.stream(_events(inputs))]
    summary: Final = {"type": "summary_text", "text": _VALUE}
    expected_call: Final = {**call, "arguments": json.dumps({"person": _VALUE})}
    assert [stream_item_field(events[i], "part") for i in (0, 2)] == [summary, summary]
    assert stream_item_field(events[1], "text") == _VALUE
    assert [stream_item_field(events[i], "item") for i in (3, 4)] == [expected_call, expected_call]
    assert (
        stream_item_field(events[-1], "response")
        == _RESTORER.reply(response)
        == {"output": [{**reasoning, "summary": [summary]}, expected_call, opaque]}
    )


@pytest.mark.asyncio
async def test_citations_still_select_the_same_words_in_the_reply_and_event_stream() -> None:
    raw: Final = f"📎 {_TOKEN} Report"
    visible: Final = f"📎 {_VALUE} Report"
    start: Final = raw.index("Report")
    url: Final = {"type": "url_citation", "start_index": start, "end_index": len(raw), "url": "https://example.org"}
    file: Final = {"type": "file_citation", "index": start, "file_id": "report"}
    path: Final = {"type": "file_path", "index": 2, "file_id": "report"}
    part: Final = {"type": "output_text", "text": raw, "annotations": [url, file, path]}
    msg: Final = {"type": "message", "content": [part]}
    corrected: Final = {**url, "start_index": visible.index("Report"), "end_index": len(visible)}
    expected: Final = {
        **part,
        "text": visible,
        "annotations": [corrected, {**file, "index": visible.index("Report")}, path],
    }
    assert _RESTORER.reply({"output": [msg]}) == {"output": [{**msg, "content": [expected]}]}
    location: Final = {"item_id": "item_0", "content_index": 0, "output_index": 0}
    added: Final = {
        "type": "response.output_text.annotation.added",
        **location,
        "annotation_index": 0,
        "annotation": url,
    }
    done: Final = {"type": "response.output_text.done", **location, "text": raw}
    part_done: Final = {"type": "response.content_part.done", **location, "part": part}
    inputs: Final = (_delta("output_text", raw[:4], 0), _delta("output_text", raw[4:], 0), done, added, part_done)
    result: Final = tuple([event async for event in _RESTORER.stream(_events(inputs))])
    assert result[-2:] == ({**added, "annotation": corrected}, {**part_done, "part": expected})


@pytest.mark.asyncio
@pytest.mark.parametrize("early", [True, False])
async def test_annotation_is_released_as_soon_as_its_split_alias_settles(early: bool) -> None:
    key: Final = {"item_id": "item_0", "output_index": 0, "content_index": 0}
    citation: Final = {"type": "file_citation", "index": len(_TOKEN), "file_id": "test"}
    added: Final = {
        "type": "response.output_text.annotation.added",
        **key,
        "annotation_index": 0,
        "annotation": citation,
    }

    async def source() -> AsyncIterator[object]:
        if early:
            yield added
        yield _delta("output_text", _TOKEN[:2], 0)
        yield _delta("output_text", _TOKEN[2:], 0)
        if not early:
            yield added
        pytest.fail("The stream waited after a settled citation")

    served: Final = _RESTORER.stream(source())
    first, _, third = await anext(served), await anext(served), await anext(served)
    assert (first if early else third) == {**added, "annotation": {**citation, "index": len(_VALUE)}}
    await served.aclose()


@pytest.mark.asyncio
async def test_early_citation_is_resolved_from_its_own_authoritative_part() -> None:
    raw: Final = f"X {_TOKEN} Y"
    visible: Final = f"X {_VALUE} Y"
    key: Final = {"item_id": "item_0", "output_index": 0, "content_index": 0}
    citation: Final = {"type": "url_citation", "start_index": 2, "end_index": 2 + len(_TOKEN)}
    added: Final = {
        "type": "response.output_text.annotation.added",
        **key,
        "annotation_index": 0,
        "annotation": citation,
    }
    done: Final = {"type": "response.content_part.done", **key, "part": {"type": "output_text", "text": raw}}
    result: Final = tuple([event async for event in _RESTORER.stream(_events((added, done)))])
    assert result == (
        {**added, "annotation": {**citation, "end_index": 2 + len(_VALUE)}},
        {**done, "part": {"type": "output_text", "text": visible}},
    )


def test_citation_in_structured_output_tracks_escaping_inside_an_embedded_json_string() -> None:
    raw: Final = json.dumps({"body": json.dumps({"contact": _TOKEN}), "source": "Report"})
    restored: Final = json.dumps({"body": json.dumps({"contact": _VALUE}), "source": "Report"})
    start: Final = raw.index("Report")
    annotation: Final = {"type": "container_file_citation", "start_index": start, "end_index": start + len("Report") - 1}
    part: Final = {"type": "output_text", "text": raw, "annotations": [annotation]}
    client: Final = ResponsesTokenRestorer(_RESTORER.token_map, True)
    expected: Final = {**annotation, "start_index": restored.index("Report"), "end_index": restored.index("Report") + 5}
    assert client.reply({"output": [{"type": "message", "content": [part]}]}) == {
        "output": [{"type": "message", "content": [{**part, "text": restored, "annotations": [expected]}]}]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["revenues", "member"])
@pytest.mark.parametrize("embedded", [False, True])
async def test_structured_citations_keep_repeated_scalars_and_member_names_separate(field: str, embedded: bool) -> None:
    def document(name: str) -> str:
        inner: Final = {"names": [name] * 10, "revenues": [42] * 10, "member": {"42": "Report"}}
        return json.dumps({"body": json.dumps(inner)}) if embedded else json.dumps(inner)

    raw: Final = document("42")
    restored: Final = document("Jane Smith")
    original: Final = raw.index("42", raw.index(field))
    shifted: Final = restored.index("42", restored.index(field))
    annotation: Final = {"type": "url_citation", "start_index": original, "end_index": original + 2}
    expected: Final = {**annotation, "start_index": shifted, "end_index": shifted + 2}
    part: Final = {"type": "output_text", "text": raw, "annotations": [annotation]}
    reply: Final = {"output": [{"type": "message", "content": [part]}]}
    client: Final = ResponsesTokenRestorer(token_map_of({"42": "Jane Smith"}), True)
    assert client.reply(reply) == {
        "output": [{"type": "message", "content": [{**part, "text": restored, "annotations": [expected]}]}]
    }

    location: Final = {"item_id": "item_0", "content_index": 0, "output_index": 0}
    added: Final = {"type": "response.output_text.annotation.added", **location, "annotation": annotation}
    done: Final = {"type": "response.output_text.done", **location, "text": raw}
    deltas: Final = tuple(_delta("output_text", raw[i : i + 7], 0) for i in range(0, len(raw), 7))
    events: Final = [event async for event in client.stream(_events((*deltas, added, done)))]
    assert events[-2:] == [{**added, "annotation": expected}, {**done, "text": restored}]


def test_citation_inside_a_changed_string_accounts_for_an_escaped_surrogate_pair() -> None:
    raw: Final = json.dumps({"label": "🔎 42 result"})
    visible: Final = json.dumps({"label": "🔎 Jane result"}, ensure_ascii=False)
    start: Final = raw.index("42")
    annotation: Final = {"type": "url_citation", "start_index": start, "end_index": start + 2}
    part: Final = {"type": "output_text", "text": raw, "annotations": [annotation]}
    client: Final = ResponsesTokenRestorer(token_map_of({"42": "Jane"}), True)
    changed: Final = {**annotation, "start_index": visible.index("Jane"), "end_index": visible.index("Jane") + 4}
    assert client.reply({"output": [{"type": "message", "content": [part]}]}) == {
        "output": [{"type": "message", "content": [{**part, "text": visible, "annotations": [changed]}]}]
    }
