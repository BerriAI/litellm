from typing import Final

import pytest

from litellm.proxy.common_utils.chat_stream_snapshot_fields import UnsentSnapshots, send_snapshots_on_finish
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices


def _chunk(*choices: StreamingChoices) -> ModelResponseStream:
    return ModelResponseStream(id="chatcmpl-n", choices=list(choices), created=0, model="gemini-3-flash")


def _choice(index: int, fields: dict[str, object] | None = None, finish_reason: str | None = None) -> StreamingChoices:
    return StreamingChoices(
        index=index, delta=Delta(content="", provider_specific_fields=fields), finish_reason=finish_reason
    )


@pytest.mark.parametrize(
    "chunk",
    [
        pytest.param(_chunk(_choice(0)), id="text"),
        pytest.param(
            _chunk(_choice(0, {"citation": {"type": "char_location", "cited_text": "a"}, "container": {"id": "c"}})),
            id="fields-sent-as-deltas",
        ),
        pytest.param(_chunk(_choice(0, {"web_search_calls": [{"id": "ws_1"}]}, "stop")), id="finish-holding-nothing"),
    ],
)
def test_a_chunk_with_nothing_to_hold_or_release_goes_out_as_the_same_object(chunk: ModelResponseStream) -> None:
    unsent: Final = UnsentSnapshots()

    after, sent = send_snapshots_on_finish(unsent, chunk)

    assert sent is chunk
    assert after is unsent


def test_each_choice_gets_back_only_its_own_snapshots_when_it_finishes() -> None:
    first_results: Final = [{"tool_use_id": "srvtoolu_first"}]
    second_results: Final = [{"tool_use_id": "srvtoolu_second"}]

    held, searched = send_snapshots_on_finish(
        UnsentSnapshots(),
        _chunk(_choice(0, {"web_search_results": first_results}), _choice(1, {"web_search_results": second_results})),
    )
    still_held, first_finished = send_snapshots_on_finish(held, _chunk(_choice(0, finish_reason="stop")))
    nothing_held, second_finished = send_snapshots_on_finish(still_held, _chunk(_choice(1, finish_reason="stop")))

    assert [choice.delta.provider_specific_fields for choice in searched.choices] == [None, None]
    assert first_finished.choices[0].delta.provider_specific_fields == {"web_search_results": first_results}
    assert second_finished.choices[0].delta.provider_specific_fields == {"web_search_results": second_results}
    assert nothing_held == UnsentSnapshots()
