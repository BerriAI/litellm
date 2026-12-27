"""
Tests for Gemini streaming tool call finish_reason mapping.

Gemini returns finishReason: "STOP" even when tool calls are present.
Per the OpenAI spec, finish_reason must be "tool_calls" when the model
called a tool. The ModelResponseIterator must track tool_calls across
streaming chunks and correctly set finish_reason on the final chunk.

Ref: https://github.com/BerriAI/litellm/issues/21041
"""

import json
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Final
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
    ModelResponseIterator,
)
from litellm.types.utils import ChatCompletionDeltaToolCall


def _make_logging_obj(**kwargs):
    """Create a minimal mock logging object for ModelResponseIterator."""
    logging_obj = MagicMock()
    logging_obj.optional_params = kwargs.get("optional_params", {})
    return logging_obj


def test_streaming_tool_call_finish_reason_is_tool_calls():
    """
    When Gemini streams tool calls across two chunks:
      - Chunk 1: has tool call parts, no finishReason
      - Chunk 2: has finishReason="STOP", no content

    The final chunk must have finish_reason="tool_calls" (not "stop").
    """
    logging_obj = _make_logging_obj()
    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Chunk 1: tool call with no finishReason
    chunk_with_tool_calls = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_current_weather",
                                "args": {"location": "Boston, MA"},
                            }
                        }
                    ],
                    "role": "model",
                },
                "index": 0,
            }
        ],
    }

    # Chunk 2: finishReason="STOP" with no content
    chunk_with_finish_reason = {
        "candidates": [
            {
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 20,
            "totalTokenCount": 70,
        },
    }

    # Process chunk 1
    response1 = iterator.chunk_parser(chunk_with_tool_calls)
    assert response1 is not None
    assert len(response1.choices) == 1
    assert response1.choices[0].delta.tool_calls is not None
    assert response1.choices[0].finish_reason is None
    assert iterator.has_seen_tool_calls is True

    # Process chunk 2 (final chunk)
    response2 = iterator.chunk_parser(chunk_with_finish_reason)
    assert response2 is not None
    assert len(response2.choices) == 1
    assert response2.choices[0].finish_reason == "tool_calls"


def test_streaming_no_tool_calls_finish_reason_is_stop():
    """
    When Gemini streams a regular text response (no tool calls),
    the final chunk with finishReason="STOP" should map to "stop".
    """
    logging_obj = _make_logging_obj()
    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Chunk 1: text content, no finishReason
    chunk_with_text = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello! How can I help?"}],
                    "role": "model",
                },
                "index": 0,
            }
        ],
    }

    # Chunk 2: finishReason="STOP" with no content
    chunk_with_finish_reason = {
        "candidates": [
            {
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 8,
            "totalTokenCount": 18,
        },
    }

    # Process chunk 1
    response1 = iterator.chunk_parser(chunk_with_text)
    assert response1 is not None
    assert len(response1.choices) == 1
    assert iterator.has_seen_tool_calls is False

    # Process chunk 2
    response2 = iterator.chunk_parser(chunk_with_finish_reason)
    assert response2 is not None
    assert len(response2.choices) == 1
    assert response2.choices[0].finish_reason == "stop"


def test_streaming_multiple_tool_calls_finish_reason():
    """
    When Gemini streams multiple tool calls across chunks,
    the final finish_reason must still be "tool_calls".
    """
    logging_obj = _make_logging_obj()
    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Chunk 1: first tool call
    chunk_tool_1 = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_weather",
                                "args": {"location": "NYC"},
                            }
                        },
                        {
                            "functionCall": {
                                "name": "get_time",
                                "args": {"timezone": "EST"},
                            }
                        },
                    ],
                    "role": "model",
                },
                "index": 0,
            }
        ],
    }

    # Chunk 2: finishReason="STOP" with no content
    chunk_finish = {
        "candidates": [
            {
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 30,
            "totalTokenCount": 80,
        },
    }

    response1 = iterator.chunk_parser(chunk_tool_1)
    assert response1 is not None
    assert iterator.has_seen_tool_calls is True

    response2 = iterator.chunk_parser(chunk_finish)
    assert response2 is not None
    assert len(response2.choices) == 1
    assert response2.choices[0].finish_reason == "tool_calls"


def test_streaming_content_filter_finish_reason_preserved():
    """
    When Gemini returns finishReason due to content filtering (not STOP),
    and no tool calls were seen, the content_filter reason should be preserved.
    """
    logging_obj = _make_logging_obj()
    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Chunk with finishReason="SAFETY" and no content
    chunk_safety = {
        "candidates": [
            {
                "finishReason": "SAFETY",
                "index": 0,
            }
        ],
    }

    response = iterator.chunk_parser(chunk_safety)
    assert response is not None
    assert len(response.choices) == 1
    assert response.choices[0].finish_reason == "content_filter"


def test_streaming_tool_call_finish_reason_with_empty_content_in_final_chunk():
    """
    When Gemini streams tool calls and the final chunk has BOTH empty content
    (e.g. parts: [{text: ""}]) AND finishReason="STOP", the finish_reason
    must still be "tool_calls".

    This covers models like gemini-3.1-flash-lite-preview that send the
    final chunk with content (empty text) instead of omitting it entirely.

    Ref: https://github.com/BerriAI/litellm/issues/22900
    """
    logging_obj = _make_logging_obj()
    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Chunk 1: tool call with no finishReason
    chunk_with_tool_calls = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_weather",
                                "args": {"location": "San Francisco"},
                            }
                        }
                    ],
                    "role": "model",
                },
                "index": 0,
            }
        ],
    }

    # Chunk 2: finishReason="STOP" WITH empty content (text: "")
    chunk_with_empty_content_and_finish = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": ""}],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 20,
            "totalTokenCount": 70,
        },
    }

    # Process chunk 1
    response1 = iterator.chunk_parser(chunk_with_tool_calls)
    assert response1 is not None
    assert len(response1.choices) == 1
    assert response1.choices[0].delta.tool_calls is not None
    assert iterator.has_seen_tool_calls is True

    # Process chunk 2 (final chunk with empty content)
    response2 = iterator.chunk_parser(chunk_with_empty_content_and_finish)
    assert response2 is not None
    assert len(response2.choices) == 1
    # Must be "tool_calls", NOT "stop"
    assert response2.choices[0].finish_reason == "tool_calls"


def test_streaming_metadata_only_chunk_does_not_yield_empty_choices():
    """
    web_search + reasoning makes Gemini emit mid-stream chunks that carry only
    grounding/thought metadata — no content part and no finishReason.
    _process_candidates skips content-less candidates, so without a fallback
    `choices` is empty and the downstream streaming handler hits
    `IndexError: list index out of range` on choices[0].

    Ref: https://github.com/BerriAI/litellm/issues/28884
    """
    logging_obj = _make_logging_obj()
    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=logging_obj,
    )

    # Grounding-only chunk: a candidate with groundingMetadata but no content
    # part and no finishReason (what web_search + reasoning produces mid-stream).
    metadata_only_chunk = {
        "candidates": [
            {
                "index": 0,
                "groundingMetadata": {"webSearchQueries": ["weather boston"]},
            }
        ]
    }

    response = iterator.chunk_parser(metadata_only_chunk)
    assert response is not None
    # Must expose at least one choice so downstream choices[0] is safe.
    assert len(response.choices) == 1
    assert response.choices[0].finish_reason is None
    assert response.choices[0].delta.content is None


def _iterator() -> ModelResponseIterator:
    return ModelResponseIterator(streaming_response=iter([]), sync_stream=True, logging_obj=_make_logging_obj())


def _parts_chunk(
    *parts: Mapping[str, object], candidate_index: int = 0, finish_reason: str | None = None
) -> dict[str, object]:
    candidate: Final = {"content": {"role": "model", "parts": list(parts)}, "index": candidate_index}
    return {"candidates": [{**candidate, **({"finishReason": finish_reason} if finish_reason else {})}]}


def _partial(path: str, value: str, will_continue: bool = False) -> dict[str, object]:
    return {
        "functionCall": {
            "partialArgs": [
                {"jsonPath": path, "stringValue": value, **({"willContinue": True} if will_continue else {})}
            ],
            "willContinue": True,
        }
    }


def _tool_deltas(
    iterator: ModelResponseIterator, chunks: Sequence[dict[str, object]]
) -> list[ChatCompletionDeltaToolCall]:
    deltas: Final = tuple(
        chain.from_iterable(iterator.chunk_parser(chunk).choices[0].delta.tool_calls or [] for chunk in chunks)
    )
    function_deltas: Final = [delta for delta in deltas if isinstance(delta, ChatCompletionDeltaToolCall)]
    assert len(function_deltas) == len(deltas)
    return function_deltas


_STREAMED_WEATHER_CALL: Final = [
    _parts_chunk(
        {
            "functionCall": {"name": "get_weather", "id": "abc123", "willContinue": True},
            "thoughtSignature": "c2lnbmF0dXJl",
        }
    ),
    _parts_chunk(_partial("$.location", "Par", True)),
    _parts_chunk(_partial("$.location", "is", True)),
    _parts_chunk(_partial("$.location", "")),
    _parts_chunk({"functionCall": {}}),
]


def test_streamed_function_call_arguments_arrive_as_openai_argument_fragments():
    deltas: Final = _tool_deltas(_iterator(), _STREAMED_WEATHER_CALL)

    first, *rest = deltas
    assert (first.index, first.id, first.type, first.function.name) == (
        0,
        "abc123__thought__c2lnbmF0dXJl",
        "function",
        "get_weather",
    )
    assert first.provider_specific_fields == {"thought_signature": "c2lnbmF0dXJl"}
    assert [(delta.index, delta.id, delta.function.name) for delta in rest] == [(0, None, None)] * len(rest)
    assert "".join(delta.function.arguments for delta in deltas) == '{"location": "Paris"}'
    assert len(rest) >= 2


def test_streamed_function_call_ends_with_tool_calls_finish_reason():
    iterator: Final = _iterator()
    _tool_deltas(iterator, _STREAMED_WEATHER_CALL)

    final: Final = iterator.chunk_parser(_parts_chunk({"text": ""}, finish_reason="STOP"))

    assert final.choices[0].finish_reason == "tool_calls"


def test_streamed_parallel_calls_use_one_index_per_call():
    deltas: Final = _tool_deltas(
        _iterator(),
        [
            *_STREAMED_WEATHER_CALL,
            _parts_chunk({"functionCall": {"name": "get_weather", "id": "def456", "willContinue": True}}),
            _parts_chunk(_partial("$.location", "Lima")),
            _parts_chunk({"functionCall": {}}),
        ],
    )

    by_index: Final = {
        index: "".join(d.function.arguments for d in deltas if d.index == index) for index in {d.index for d in deltas}
    }
    assert by_index == {0: '{"location": "Paris"}', 1: '{"location": "Lima"}'}
    assert [(d.index, d.id) for d in deltas if d.id is not None] == [
        (0, "abc123__thought__c2lnbmF0dXJl"),
        (1, "def456"),
    ]


def test_whole_function_call_after_a_streamed_one_closes_it_and_takes_the_next_index():
    deltas: Final = _tool_deltas(
        _iterator(),
        [
            _parts_chunk({"functionCall": {"name": "get_weather", "willContinue": True}}),
            _parts_chunk(_partial("$.location", "Lima", True)),
            _parts_chunk({"functionCall": {"name": "get_time", "args": {"zone": "UTC"}}}),
        ],
    )

    by_index: Final = {
        index: "".join(d.function.arguments for d in deltas if d.index == index) for index in {d.index for d in deltas}
    }
    assert by_index == {0: '{"location": "Lima"}', 1: '{"zone": "UTC"}'}


def test_text_next_to_a_streamed_function_call_part_is_kept():
    response: Final = _iterator().chunk_parser(
        _parts_chunk({"text": "Checking."}, {"functionCall": {"name": "get_weather", "willContinue": True}})
    )

    assert response.choices[0].delta.content == "Checking."
    assert [(d.index, d.function.name, d.function.arguments) for d in response.choices[0].delta.tool_calls] == [
        (0, "get_weather", "{")
    ]


def test_streamed_calls_of_different_candidates_do_not_share_an_open_call():
    iterator: Final = _iterator()
    chunks: Final = [
        _parts_chunk({"functionCall": {"name": "get_weather", "willContinue": True}}, candidate_index=0),
        _parts_chunk({"functionCall": {"name": "get_time", "willContinue": True}}, candidate_index=1),
        _parts_chunk(_partial("$.location", "Lima"), candidate_index=0),
        _parts_chunk(_partial("$.zone", "UTC"), candidate_index=1),
        _parts_chunk({"functionCall": {}}, candidate_index=0),
        _parts_chunk({"functionCall": {}}, candidate_index=1),
    ]
    responses: Final = [iterator.chunk_parser(chunk) for chunk in chunks]

    deltas: Final = list(
        chain.from_iterable(((r.choices[0].index, t) for t in r.choices[0].delta.tool_calls) for r in responses)
    )

    assert {c: "".join(t.function.arguments for i, t in deltas if i == c) for c in (0, 1)} == {
        0: '{"location": "Lima"}',
        1: '{"zone": "UTC"}',
    }


def test_stream_cut_off_inside_a_streamed_call_reports_length():
    iterator: Final = _iterator()
    deltas: Final = _tool_deltas(iterator, _STREAMED_WEATHER_CALL[:3])

    final: Final = iterator.chunk_parser(_parts_chunk({"text": ""}, finish_reason="MAX_TOKENS"))

    assert final.choices[0].finish_reason == "length"
    assert "".join(delta.function.arguments for delta in deltas) == '{"location": "Paris'


@pytest.mark.parametrize("finish_reason", ["MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL", "STOP"])
@pytest.mark.parametrize("finish_has_content", [True, False])
def test_stream_that_ends_inside_a_streamed_call_does_not_report_tool_calls(
    finish_reason: str, finish_has_content: bool
):
    iterator: Final = _iterator()
    _tool_deltas(iterator, _STREAMED_WEATHER_CALL[:3])
    finish_chunk: Final = (
        _parts_chunk({"text": ""}, finish_reason=finish_reason)
        if finish_has_content
        else {"candidates": [{"finishReason": finish_reason, "index": 0}]}
    )

    final: Final = iterator.chunk_parser(finish_chunk)

    assert final.choices[0].finish_reason == "stop"


@pytest.mark.parametrize(("finish_reason", "expected"), [("MAX_TOKENS", "length"), ("STOP", "stop")])
@pytest.mark.parametrize("optional_params", [{}, {"functions": [{"name": "get_weather"}]}])
def test_stream_that_ends_in_the_chunk_carrying_an_open_calls_fragment_keeps_the_provider_ending(
    finish_reason: str, expected: str, optional_params: dict[str, object]
):
    iterator: Final = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        logging_obj=_make_logging_obj(optional_params=optional_params),
    )
    chunks: Final = [
        *_STREAMED_WEATHER_CALL[:2],
        _parts_chunk(_partial("$.location", "is", True), finish_reason=finish_reason),
    ]

    final: Final = [iterator.chunk_parser(chunk) for chunk in chunks][-1].choices[0]

    calls: Final = final.delta.tool_calls or []
    assert ([call.function.arguments for call in calls] or [final.delta.function_call.arguments]) == ["is"]
    assert final.finish_reason == expected


def test_streamed_call_closed_in_the_finishing_chunk_reports_tool_calls():
    iterator: Final = _iterator()
    _tool_deltas(iterator, _STREAMED_WEATHER_CALL[:4])

    final: Final = iterator.chunk_parser(_parts_chunk({"functionCall": {}}, finish_reason="STOP"))

    assert final.choices[0].finish_reason == "tool_calls"


# Observed from Vertex with and without streamFunctionCallArguments on gemini-4-hydrogen, 2026-12-02
_EMPTY_CONTAINERS_STREAMED: Final = [
    _parts_chunk({"functionCall": {"name": "create_event", "id": "ev1", "willContinue": True}}),
    _parts_chunk(
        {
            "functionCall": {
                "partialArgs": [
                    {"jsonPath": "$.attendee_count", "numberValue": 50},
                    {"jsonPath": "$.duration_hours", "numberValue": 1.5},
                    {"jsonPath": "$.options{}"},
                    {"jsonPath": "$.public", "boolValue": False},
                    {"jsonPath": "$.tags[]"},
                ],
                "willContinue": True,
            }
        }
    ),
    _parts_chunk(_partial("$.title", "Team sync", True)),
    _parts_chunk(_partial("$.title", "")),
    _parts_chunk({"functionCall": {}}),
]
_EMPTY_CONTAINERS_WHOLE: Final = _parts_chunk(
    {
        "functionCall": {
            "name": "create_event",
            "args": {
                "public": False,
                "options": {},
                "attendee_count": 50,
                "title": "Team sync",
                "tags": [],
                "duration_hours": 1.5,
            },
            "id": "call_1",
        }
    }
)


def _arguments(chunks: Sequence[dict[str, object]]) -> str:
    joined: Final = "".join(delta.function.arguments for delta in _tool_deltas(_iterator(), chunks))
    return json.dumps(json.loads(joined), sort_keys=True)


def test_streamed_arguments_match_the_same_call_made_without_streaming():
    assert _arguments(_EMPTY_CONTAINERS_STREAMED) == _arguments([_EMPTY_CONTAINERS_WHOLE])


@pytest.fixture
def _gemini_httpx_transport(monkeypatch: pytest.MonkeyPatch):
    from litellm.caching.llm_caching_handler import LLMClientCache

    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    yield
    client_cache.flush_cache()


_STREAM_URL: Final = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
)
_STREAMED_WEATHER_EVENTS: Final = (
    *_STREAMED_WEATHER_CALL[:-1],
    _parts_chunk({"functionCall": {"partialArgs": [{"jsonPath": "$.days", "numberValue": 3}], "willContinue": True}}),
    _parts_chunk({"functionCall": {}}),
    {
        **_parts_chunk({"text": ""}, finish_reason="STOP"),
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 12, "totalTokenCount": 32},
    },
)


def _sse(*events: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        content="".join(f"data: {json.dumps(event)}\r\n\r\n" for event in events).encode(),
        headers={"content-type": "text/event-stream"},
    )


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_completion_stream_carries_streamed_arguments_that_rebuild_into_the_whole_call(
    respx_mock: respx.MockRouter,
):
    respx_mock.post(_STREAM_URL).mock(return_value=_sse(*_STREAMED_WEATHER_EVENTS))

    response: Final = await litellm.acompletion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Weather in Paris for 3 days?"}],
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        stream=True,
        api_key="test-api-key",
    )
    chunks: Final = [chunk async for chunk in response]

    fragments: Final = list(
        chain.from_iterable(
            (tool_call.function.arguments for tool_call in chunk.choices[0].delta.tool_calls or []) for chunk in chunks
        )
    )
    assert len(fragments) >= 4
    assert "".join(fragments) == '{"location": "Paris", "days": 3}'
    assert chunks[-1].choices[0].finish_reason == "tool_calls"
    rebuilt: Final = litellm.stream_chunk_builder(chunks=chunks)
    assert [(c.id, c.function.name, c.function.arguments) for c in rebuilt.choices[0].message.tool_calls] == [
        ("abc123__thought__c2lnbmF0dXJl", "get_weather", '{"location": "Paris", "days": 3}')
    ]


@pytest.mark.usefixtures("_gemini_httpx_transport")
@pytest.mark.respx(assert_all_called=True)
async def test_completion_stream_carries_streamed_arguments_to_a_legacy_functions_caller(
    respx_mock: respx.MockRouter,
):
    respx_mock.post(_STREAM_URL).mock(return_value=_sse(*_STREAMED_WEATHER_EVENTS))

    response: Final = await litellm.acompletion(
        model="gemini/gemini-2.5-flash",
        messages=[{"role": "user", "content": "Weather in Paris for 3 days?"}],
        functions=[{"name": "get_weather", "parameters": {"type": "object"}}],
        stream=True,
        api_key="test-api-key",
    )
    calls: Final = [chunk.choices[0].delta.function_call async for chunk in response]

    assert [(call.name, call.provider_specific_fields) for call in calls if call is not None and call.name] == [
        ("get_weather", {"thought_signature": "c2lnbmF0dXJl"})
    ]
    assert "".join(call.arguments for call in calls if call is not None) == '{"location": "Paris", "days": 3}'
