from litellm.types.utils import ModelResponseStream
from litellm.responses.litellm_completion_transformation.streaming_iterator import LiteLLMCompletionStreamingIterator


class Chunks:
    logging_obj = None

    def __init__(self):
        self.parts = iter(
            [
                ({"content": "start"}, None),
                ({"reasoning_content": "plan"}, None),
                ({"content": "answer"}, None),
                ({}, "stop"),
            ]
        )

    def __next__(self):
        delta, finish = next(self.parts)
        return ModelResponseStream(
            id="chatcmpl-example",
            created=1,
            model="example",
            choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
        )


def test_reasoning_stream_boundary() -> None:
    events = LiteLLMCompletionStreamingIterator(
        model="example", litellm_custom_stream_wrapper=Chunks(), request_input="example", responses_api_request={}
    )
    items = [(event.type, event.output_index) for event in events if event.type == "response.output_item.added"]
    assert [index for _, index in items] == [0, 1, 2]
