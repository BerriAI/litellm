import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import accumulate, chain
from typing import Final

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from litellm._logging import verbose_logger
from litellm.llms.vertex_ai.gemini.streamed_function_call_args import (
    Advance,
    CallHeader,
    StreamedFunctionCallPart,
    advance,
)

JsonLeaf = str | int | float | bool | None
JsonValue = JsonLeaf | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class StreamedCall:
    index: int
    headers: tuple[CallHeader, ...]
    arguments: str


def _step(previous: Advance, part: Mapping[str, object]) -> Advance:
    return advance(previous.state, StreamedFunctionCallPart.model_validate(part), previous.next_index)


def _stream(parts: Iterable[Mapping[str, object]], first_index: int = 0) -> tuple[StreamedCall, ...]:
    steps: Final = tuple(accumulate(parts, _step, initial=Advance(state=None, fragments=(), next_index=first_index)))
    assert steps[-1].state is None, "the stream left a call open"
    fragments: Final = tuple(chain.from_iterable(step.fragments for step in steps))
    return tuple(
        StreamedCall(
            index=index,
            headers=tuple(f.header for f in fragments if f.index == index and f.header is not None),
            arguments="".join(f.arguments for f in fragments if f.index == index),
        )
        for index in sorted({fragment.index for fragment in fragments})
    )


def _call(
    name: str | None = None, *partial_args: Mapping[str, object], will_continue: bool = True
) -> dict[str, object]:
    return {
        "functionCall": {
            **({} if name is None else {"name": name}),
            **({"partialArgs": list(partial_args)} if partial_args else {}),
            **({"willContinue": True} if will_continue else {}),
        }
    }


def _text(path: str, value: str, will_continue: bool = False) -> dict[str, object]:
    return {"jsonPath": path, "stringValue": value, **({"willContinue": True} if will_continue else {})}


END: Final = {"functionCall": {}}


def _warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(r.getMessage() for r in caplog.records if r.name == verbose_logger.name)


def test_observed_vertex_shape_streams_arguments_that_match_the_whole_call():
    calls: Final = _stream(
        [
            {
                "functionCall": {"name": "get_weather", "id": "abc123", "willContinue": True},
                "thoughtSignature": "c2lnbmF0dXJl",
            },
            _call(None, _text("$.location", "Par", will_continue=True)),
            _call(None, _text("$.location", "is, Fra", will_continue=True)),
            _call(None, _text("$.location", "nce", will_continue=True)),
            _call(None, _text("$.location", "")),
            _call(None, _text("$.unit", "celsius", will_continue=True)),
            _call(None, _text("$.unit", "")),
            END,
        ]
    )

    assert calls == (
        StreamedCall(
            index=0,
            headers=(CallHeader(name="get_weather", gemini_id="abc123", thought_signature="c2lnbmF0dXJl"),),
            arguments='{"location": "Paris, France", "unit": "celsius"}',
        ),
    )


def test_arguments_arrive_before_the_call_ends():
    state: Final = advance(
        None, StreamedFunctionCallPart.model_validate(_call("get_weather", _text("$.location", "Ber", True))), 0
    )

    assert [f.arguments for f in state.fragments] == ['{"location": "Ber']
    assert state.state is not None


@pytest.mark.parametrize(
    "parts",
    [
        pytest.param([_call("get_weather", _text("$.place.city", "Oslo")), END], id="end-marker-follows"),
        pytest.param(
            [_call("get_weather", _text("$.place.city", "Oslo", True), will_continue=False)],
            id="whole-call-in-one-part",
        ),
    ],
)
def test_name_and_first_partial_args_in_one_part(parts: list[dict[str, object]]):
    calls: Final = _stream(parts)

    assert [(c.headers[0].name, c.arguments) for c in calls] == [("get_weather", '{"place": {"city": "Oslo"}}')]


def test_number_bool_and_null_leaves_keep_their_exact_json_text():
    calls: Final = _stream(
        [
            _call("create_event"),
            _call(None, {"jsonPath": "$.attendee_count", "numberValue": 50}),
            _call(None, {"jsonPath": "$.duration_hours", "numberValue": 1.5}),
            _call(None, {"jsonPath": "$.public", "boolValue": False}),
            _call(None, {"jsonPath": "$.room", "nullValue": None}),
            END,
        ]
    )

    assert calls[0].arguments == '{"attendee_count": 50, "duration_hours": 1.5, "public": false, "room": null}'


def test_nested_objects_and_arrays_are_opened_and_closed_around_their_leaves():
    calls: Final = _stream(
        [
            _call("create_event"),
            _call(None, _text("$.location.city", "Rome")),
            _call(None, _text("$.location.room", "B2")),
            _call(None, _text("$.tags[0]", "work")),
            _call(None, _text("$.tags[1]", "weekly")),
            _call(None, {"jsonPath": "$.options.reminders[0]", "numberValue": 10}),
            _call(None, {"jsonPath": "$.options.reminders[1]", "numberValue": 60}),
            _call(None, _text("$.title", "Sync")),
            END,
        ]
    )

    assert json.loads(calls[0].arguments) == {
        "location": {"city": "Rome", "room": "B2"},
        "tags": ["work", "weekly"],
        "options": {"reminders": [10, 60]},
        "title": "Sync",
    }


@pytest.mark.parametrize(
    ("path", "key"),
    [
        ("$['odd.key']", "odd.key"),
        ('$["odd.key"]', "odd.key"),
        ("$['it\\'s']", "it's"),
        ("$['a[0]']", "a[0]"),
        ("$['']", ""),
        ("$.naïve", "naïve"),
    ],
)
def test_bracket_quoted_and_unicode_keys_are_written_as_plain_object_keys(path: str, key: str):
    calls: Final = _stream([_call("f", _text(path, "v")), END])

    assert json.loads(calls[0].arguments) == {key: "v"}


def test_string_pieces_are_escaped_independently_and_join_to_the_original_text():
    original: Final = 'line "one"\n\ttab \\ back – ünïcödé 😀'
    pieces: Final = [original[:3], original[3:9], original[9:20], original[20:]]
    calls: Final = _stream(
        [
            _call("f"),
            *(_call(None, _text("$.text", piece, will_continue=True)) for piece in pieces),
            _call(None, _text("$.text", "")),
            END,
        ]
    )

    assert calls[0].arguments == json.dumps({"text": original}, ensure_ascii=False)


@pytest.mark.parametrize(
    "parts",
    [
        pytest.param([_call("list_files"), END], id="name-then-end-marker"),
        pytest.param([_call("list_files", will_continue=False)], id="name-without-will-continue"),
    ],
)
def test_call_without_arguments_streams_an_empty_object(parts: list[dict[str, object]]):
    calls: Final = _stream(parts)

    assert [(c.headers[0].name, c.arguments) for c in calls] == [("list_files", "{}")]


def test_parallel_calls_get_one_index_each_and_one_header_each():
    calls: Final = _stream(
        [
            _call("get_weather"),
            _call(None, _text("$.location", "Lima", True)),
            _call(None, _text("$.location", "")),
            END,
            _call("get_weather"),
            _call(None, _text("$.location", "Quito", True)),
            _call(None, _text("$.location", "")),
            END,
            _call("get_time", _text("$.zone", "UTC")),
            END,
        ],
        first_index=3,
    )

    assert [(c.index, len(c.headers), c.arguments) for c in calls] == [
        (3, 1, '{"location": "Lima"}'),
        (4, 1, '{"location": "Quito"}'),
        (5, 1, '{"zone": "UTC"}'),
    ]


def test_new_name_while_a_call_is_open_closes_that_call_first():
    calls: Final = _stream(
        [
            _call("get_weather"),
            _call(None, _text("$.location", "Lima", True)),
            _call("get_time"),
            _call(None, _text("$.zone", "UTC")),
            END,
        ]
    )

    assert [(c.index, c.headers[0].name, c.arguments) for c in calls] == [
        (0, "get_weather", '{"location": "Lima"}'),
        (1, "get_time", '{"zone": "UTC"}'),
    ]


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        pytest.param(
            [_text("$.location.city", "Rome"), _text("$.title", "Sync"), _text("$.location.room", "B2")],
            {"location": {"city": "Rome"}, "title": "Sync"},
            id="object-reopened-after-close",
        ),
        pytest.param(
            [_text("$.tags[0]", "a"), _text("$.title", "Sync"), _text("$.tags[1]", "b")],
            {"tags": ["a"], "title": "Sync"},
            id="array-reopened-after-close",
        ),
        pytest.param(
            [_text("$.title", "Sync"), _text("$.title", "Again")],
            {"title": "Sync"},
            id="finished-leaf-written-twice",
        ),
        pytest.param(
            [_text("$.title", "Sync"), _text("$.title.sub", "x")],
            {"title": "Sync"},
            id="leaf-used-as-container",
        ),
        pytest.param(
            [_text("$.tags[0]", "a"), _text("$.tags.name", "x")],
            {"tags": ["a"]},
            id="array-used-as-object",
        ),
        pytest.param(
            [_text("$.location.city", "Rome"), _text("$.location", "x")],
            {"location": {"city": "Rome"}},
            id="open-container-overwritten-by-leaf",
        ),
        pytest.param(
            [_text("$.tags[1]", "b"), _text("$.tags[0]", "a"), _text("$.tags[2]", "c")],
            {"tags": ["b", "c"]},
            id="array-index-going-back",
        ),
        pytest.param(
            [_text("$.title", "Sy", True), {"jsonPath": "$.title", "numberValue": 5}, _text("$.title", "nc")],
            {"title": "Sync"},
            id="number-into-open-string",
        ),
        pytest.param(
            [_text("$", "x"), _text("$.title", "Sync")],
            {"title": "Sync"},
            id="root-as-leaf",
        ),
        pytest.param(
            [_text("not a path", "x"), _text("$.title", "Sync")],
            {"title": "Sync"},
            id="malformed-path",
        ),
        pytest.param(
            [{"jsonPath": "$.title"}, _text("$.unit", "C")],
            {"unit": "C"},
            id="value-less-entry-without-open-string",
        ),
        pytest.param(
            [_text("$.tags[0]", "a"), {"jsonPath": "$.tags{}"}, _text("$.tags[1]", "b")],
            {"tags": ["a", "b"]},
            id="object-marker-on-open-array",
        ),
        pytest.param(
            [_text("$.location.city", "Rome"), _text("$.title", "Sync"), {"jsonPath": "$.location{}"}],
            {"location": {"city": "Rome"}, "title": "Sync"},
            id="marker-on-closed-container",
        ),
        pytest.param(
            [_text("$.title", "Sync"), {"jsonPath": "$.title[]"}],
            {"title": "Sync"},
            id="marker-on-finished-leaf",
        ),
        pytest.param(
            [_text("$.title", "Sy", True), {"jsonPath": "$.title{}"}, _text("$.title", "nc")],
            {"title": "Sync"},
            id="marker-into-open-string",
        ),
        pytest.param(
            [{"jsonPath": "$[]"}, _text("$.title", "Sync")],
            {"title": "Sync"},
            id="array-marker-on-root-object",
        ),
        pytest.param(
            [_text("$.tags[]", "x"), _text("$.title", "Sync")],
            {"title": "Sync"},
            id="value-on-a-marker-path",
        ),
    ],
)
def test_entries_that_cannot_be_appended_are_dropped_with_a_warning_and_the_call_stays_valid_json(
    entries: list[dict[str, object]], expected: dict[str, object], caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        calls: Final = _stream([_call("f"), *(_call(None, entry) for entry in entries), END])

    assert json.loads(calls[0].arguments) == expected
    assert len(_warnings(caplog)) == 1, _warnings(caplog)


@pytest.mark.parametrize(
    ("entries", "arguments"),
    [
        pytest.param([{"jsonPath": "$.tags[]"}, {"jsonPath": "$.options{}"}], '{"tags": [], "options": {}}', id="top"),
        pytest.param([{"jsonPath": "$.options.reminders[]"}], '{"options": {"reminders": []}}', id="in-new-object"),
        pytest.param([{"jsonPath": "$.rows[0]{}"}, {"jsonPath": "$.rows[1]{}"}], '{"rows": [{}, {}]}', id="in-array"),
    ],
)
def test_value_less_path_ending_in_brackets_or_braces_writes_an_empty_container(
    entries: list[dict[str, object]], arguments: str
):
    calls: Final = _stream([_call("create_event"), _call(None, *entries), END])

    assert calls[0].arguments == arguments


def test_marker_on_a_container_that_is_still_open_writes_nothing_and_logs_nothing(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        calls: Final = _stream(
            [
                _call("create_event"),
                _call(None, _text("$.location.city", "Rome")),
                _call(None, _text("$.location.room", "B2")),
                _call(None, {"jsonPath": "$.location{}"}),
                _call(None, {"jsonPath": "$.options.reminders[0]", "numberValue": 10}),
                _call(None, {"jsonPath": "$.options.reminders[]"}, {"jsonPath": "$.options{}"}),
                _call(None, _text("$.tags[0]", "work")),
                _call(None, {"jsonPath": "$.tags[]"}),
                _call(None, {"jsonPath": "${}"}),
                END,
            ]
        )

    expected: Final = {"location": {"city": "Rome", "room": "B2"}, "options": {"reminders": [10]}, "tags": ["work"]}
    assert calls[0].arguments == json.dumps(expected)
    assert _warnings(caplog) == ()


def test_entry_without_a_value_ends_the_open_string():
    calls: Final = _stream(
        [
            _call("f"),
            _call(None, _text("$.title", "Sy", True)),
            _call(None, _text("$.title", "nc", True)),
            _call(None, {"jsonPath": "$.title"}),
            _call(None, _text("$.title", "again")),
            _call(None, _text("$.unit", "C")),
            END,
        ]
    )

    assert calls[0].arguments == '{"title": "Sync", "unit": "C"}'


def test_moving_to_another_path_ends_the_open_string():
    calls: Final = _stream(
        [_call("f"), _call(None, _text("$.title", "Sync", True)), _call(None, _text("$.unit", "C")), END]
    )

    assert calls[0].arguments == '{"title": "Sync", "unit": "C"}'


def test_call_end_closes_an_unterminated_string_and_every_open_container():
    calls: Final = _stream([_call("f"), _call(None, _text("$.a.b[0].c", "x", True)), END])

    assert json.loads(calls[0].arguments) == {"a": {"b": [{"c": "x"}]}}


def test_fragments_without_an_open_call_are_ignored():
    assert _stream([_call(None, _text("$.location", "Lima")), END]) == ()


_KEYS: Final = st.text(min_size=0, max_size=8)
_LEAVES: Final = (
    st.text(max_size=30)
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.booleans()
    | st.none()
)
_VALUES: Final = st.recursive(
    _LEAVES,
    lambda children: st.lists(children, max_size=4) | st.dictionaries(_KEYS, children, max_size=4),
    max_leaves=12,
)
_ARGUMENTS: Final = st.dictionaries(_KEYS, _VALUES, max_size=5)


def _path(segments: tuple[str | int, ...]) -> str:
    return "$" + "".join(
        f"[{segment}]" if isinstance(segment, int) else "['" + segment.replace("\\", "\\\\").replace("'", "\\'") + "']"
        for segment in segments
    )


def _leaf_entries(path: str, leaf: JsonLeaf, cuts: list[int]) -> Iterable[dict[str, object]]:
    if isinstance(leaf, str):
        bounds: Final = sorted({0, len(leaf), *(cut % (len(leaf) + 1) for cut in cuts)})
        yield from (_text(path, leaf[start:end], True) for start, end in zip(bounds, bounds[1:]))
        yield _text(path, "")
    elif isinstance(leaf, bool):
        yield {"jsonPath": path, "boolValue": leaf}
    elif leaf is None:
        yield {"jsonPath": path, "nullValue": None}
    else:
        yield {"jsonPath": path, "numberValue": leaf}


def _entries(
    value: JsonValue, segments: tuple[str | int, ...], cuts: list[int], end_markers: bool
) -> Iterable[dict[str, object]]:
    if not isinstance(value, dict | list):
        yield from _leaf_entries(_path(segments), value, cuts)
        return
    members: Final = value.items() if isinstance(value, dict) else enumerate(value)
    for key, child in members:
        yield from _entries(child, (*segments, key), cuts, end_markers)
    if end_markers or not value:
        yield {"jsonPath": _path(segments) + ("{}" if isinstance(value, dict) else "[]")}


@settings(max_examples=300, deadline=None)
@given(
    arguments=_ARGUMENTS,
    cuts=st.lists(st.integers(min_value=0, max_value=40), max_size=4),
    end_markers=st.booleans(),
)
def test_any_argument_object_streams_to_the_same_text_as_the_whole_call(
    arguments: dict[str, JsonValue], cuts: list[int], end_markers: bool
):
    parts: Final = [_call("f"), *(_call(None, entry) for entry in _entries(arguments, (), cuts, end_markers)), END]

    calls: Final = _stream(parts)

    assert calls[0].arguments == json.dumps(arguments, ensure_ascii=False)
