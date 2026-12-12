from typing import Final

import pytest

import litellm
from litellm.constants import MAX_STRING_LENGTH_STDOUT_LOG
from litellm.cost.shared import response_costs


def test_unpriced_binary_response_is_not_dumped_into_the_cost_error():
    video: Final[bytes] = b"\x00\x01mdat" * 500_000

    with pytest.raises(ValueError, match="Model is None") as error:
        litellm.completion_cost(completion_response=video, call_type="avideo_content")

    assert str(error.value) == (
        "Model is None and does not exist in passed completion_response. "
        f"Passed completion_response=<{len(video)} bytes>, model=None"
    )


def test_oversized_text_response_is_cut_short_in_the_cost_error():
    response: Final[str] = "a" * (MAX_STRING_LENGTH_STDOUT_LOG + 10)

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


def test_zero_limit_reports_text_whole_and_still_keeps_bytes_out(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(response_costs, "MAX_STRING_LENGTH_STDOUT_LOG", 0)
    response: Final[str] = "a" * (MAX_STRING_LENGTH_STDOUT_LOG + 10)

    with pytest.raises(ValueError, match="Model is None") as text_error:
        litellm.completion_cost(completion_response=response, call_type="avideo_content")
    with pytest.raises(ValueError, match="Model is None") as bytes_error:
        litellm.completion_cost(completion_response=b"mdat" * 10, call_type="avideo_content")

    assert str(text_error.value).endswith(f"Passed completion_response={response}, model=None")
    assert str(bytes_error.value).endswith("Passed completion_response=<40 bytes>, model=None")
