from typing import Final

import pytest

from litellm.litellm_core_utils.thinking_text_layout import TextRun, ThinkingRun, split_message_by_layout
from litellm.types.llms.openai import ChatCompletionAnnotation
from litellm.types.utils import Message

_FIRST: Final = "Ines kept a log of every watch she fixed."
_SECOND: Final = "Her own mark was inside the caseback."
_LAYOUT: Final = (
    ThinkingRun(blocks=1, chars=4),
    TextRun(chars=len(_FIRST)),
    ThinkingRun(blocks=1, chars=5),
    TextRun(chars=len(_SECOND)),
)


def _citation(start: int, end: int) -> ChatCompletionAnnotation:
    return {
        "type": "url_citation",
        "url_citation": {"start_index": start, "end_index": end, "url": "https://example.com/marks", "title": "Marks"},
    }


def _message(annotations: list[ChatCompletionAnnotation]) -> Message:
    return Message(
        content=_FIRST + _SECOND,
        reasoning_content="planweigh",
        thinking_blocks=[
            {"type": "thinking", "thinking": "plan", "signature": "c2lnLW9uZQ=="},
            {"type": "thinking", "thinking": "weigh", "signature": "c2lnLXR3bw=="},
        ],
        annotations=annotations,
    )


def _cited_texts(message: Message) -> list[str]:
    spans: Final = [annotation["url_citation"] for annotation in message.annotations or ()]
    return [(message.content or "")[span["start_index"] : span["end_index"]] for span in spans]


def test_each_text_run_keeps_only_its_own_citations_measured_from_its_start() -> None:
    every_watch: Final = _FIRST.index("every watch")
    split: Final = split_message_by_layout(
        _message([_citation(every_watch, every_watch + 11), _citation(len(_FIRST), len(_FIRST + _SECOND))]), _LAYOUT
    )

    assert split is not None
    text_messages: Final = [message for run, message in split if isinstance(run, TextRun)]
    assert [(message.content, _cited_texts(message)) for message in text_messages] == [
        (_FIRST, ["every watch"]),
        (_SECOND, [_SECOND]),
    ]


@pytest.mark.parametrize(
    "citation",
    [_citation(len(_FIRST) - 5, len(_FIRST) + 3), _citation(len(_FIRST), len(_FIRST + _SECOND) + 1)],
    ids=["spans_two_text_runs", "runs_past_the_text"],
)
def test_a_citation_no_single_text_run_holds_keeps_the_message_whole(citation: ChatCompletionAnnotation) -> None:
    assert split_message_by_layout(_message([citation]), _LAYOUT) is None
