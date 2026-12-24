from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices


def _make_choice():
    return StreamingChoices(
        index=3,
        delta=Delta(role="assistant", content="Hello"),
        finish_reason="stop",
    )


def test_single_streaming_choices_preserved():
    choice = _make_choice()
    result = ModelResponseStream(choices=choice)
    assert len(result.choices) == 1
    item = result.choices[0]
    assert item.index == 3
    assert item.delta.role == "assistant"
    assert item.delta.content == "Hello"
    assert item.finish_reason == "stop"


def test_single_dict_preserved():
    choice = _make_choice().model_dump()
    result = ModelResponseStream(choices=choice)
    assert len(result.choices) == 1
    item = result.choices[0]
    assert item.index == 3
    assert item.delta.role == "assistant"
    assert item.delta.content == "Hello"
    assert item.finish_reason == "stop"


def test_list_of_choices_preserved():
    choices = [_make_choice(), _make_choice()]
    result = ModelResponseStream(choices=choices)
    assert len(result.choices) == 2
    for item in result.choices:
        assert item.index == 3
        assert item.delta.content == "Hello"


def test_none_creates_default():
    result = ModelResponseStream(choices=None)
    assert len(result.choices) == 1
    item = result.choices[0]
    assert item.delta.content is None


def test_no_choices_arg_creates_default():
    result = ModelResponseStream()
    assert len(result.choices) == 1
