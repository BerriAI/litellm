from typing import Final

import pytest

import litellm


def test_unpriced_binary_response_is_not_dumped_into_the_cost_error():
    video: Final[bytes] = b"\x00\x01mdat" * 500_000

    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response=video, call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        f"Passed completion_response=<{len(video)} bytes>, model=None"
    )


def test_text_response_is_reported_whole_in_the_cost_error():
    response: Final[str] = "a" * 10_000

    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response=response, call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        f"Passed completion_response={response}, model=None"
    )


def test_very_large_text_response_is_cut_short_in_the_cost_error():
    response: Final[str] = "a" * 100_010

    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response=response, call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        f"Passed completion_response={'a' * 100_000}... (10 more characters), model=None"
    )
