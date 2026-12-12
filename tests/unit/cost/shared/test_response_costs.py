import pytest

import litellm
from litellm.constants import MAX_STRING_LENGTH_STDOUT_LOG


def test_unpriced_binary_response_is_not_dumped_into_the_cost_error():
    video: bytes = b"\x00\x01mdat" * 500_000

    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response=video, call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        f"Passed completion_response=<{len(video)} bytes>, model=None"
    )


def test_oversized_text_response_is_cut_short_in_the_cost_error():
    response: str = "a" * (MAX_STRING_LENGTH_STDOUT_LOG + 10)

    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response=response, call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        f"Passed completion_response={'a' * MAX_STRING_LENGTH_STDOUT_LOG}... (10 more characters), model=None"
    )


def test_short_response_is_reported_whole_in_the_cost_error():
    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response="short response", call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        "Passed completion_response=short response, model=None"
    )
