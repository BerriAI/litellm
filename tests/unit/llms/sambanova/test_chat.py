"""
Unit tests for SambaNova chat message transformation
"""

import asyncio
import importlib
import logging
from typing import Final

import pytest

import litellm
from litellm.llms.sambanova.chat import SambanovaConfig
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


def _image(image_url: object) -> dict[str, object]:
    return {"type": "image_url", "image_url": image_url}


_TEXT_PART: Final = {"type": "text", "text": "Compare these images."}
_ACCEPTED_IMAGE: Final = _image({"url": "data:image/png;base64,aGVsbG8="})
_UNACCEPTED_IMAGES: Final = [
    _image({"url": "https://example.test/chart.png"}),
    _image("data:image/gif;base64,aGVsbG8="),
    _image(None),
    {"type": "image_url"},
]


def _mixed_image_message(unaccepted_image: dict[str, object], unaccepted_first: bool) -> dict[str, object]:
    images: Final = [unaccepted_image, _ACCEPTED_IMAGE] if unaccepted_first else [_ACCEPTED_IMAGE, unaccepted_image]
    return {"role": "user", "content": [_TEXT_PART, *images]}


def _sambanova_request(message: dict[str, object], drop_params: bool) -> dict[str, object]:
    return SambanovaConfig().transform_request(
        model="gemma-4-31B-it",
        messages=[message],
        optional_params={},
        litellm_params={"drop_params": drop_params},
        headers={},
    )


class TestSambanovaContentListHandling:
    """
    Test that SambaNova properly transforms content lists to strings
    """

    def test_content_list_to_string_transformation(self):
        """
        Test content list with text objects is converted to string.

        SambaNova API doesn't support content as a list - only string content.
        """
        config = SambanovaConfig()

        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hello, how are you?"}],
            }
        ]

        transformed_messages = config.transform_messages(
            messages=messages, model="sambanova/gpt-oss-120b", is_async=False
        )

        assert len(transformed_messages) == 1
        assert transformed_messages[0]["role"] == "user"
        assert isinstance(transformed_messages[0]["content"], str)
        assert transformed_messages[0]["content"] == "Hello, how are you?"

    def test_content_list_multiple_text_blocks(self):
        """
        Test content list with multiple text blocks is converted to concatenated string.
        """
        config = SambanovaConfig()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello, "},
                    {"type": "text", "text": "how are you?"},
                ],
            }
        ]

        transformed_messages = config.transform_messages(
            messages=messages, model="sambanova/gpt-oss-120b", is_async=False
        )

        assert transformed_messages[0]["content"] == "Hello, how are you?"

    def test_string_content_unchanged(self):
        """
        Test that string content is passed through unchanged.
        """
        config = SambanovaConfig()

        messages = [{"role": "user", "content": "Hello, how are you?"}]

        transformed_messages = config.transform_messages(
            messages=messages, model="sambanova/gpt-oss-120b", is_async=False
        )

        assert transformed_messages[0]["content"] == "Hello, how are you?"

    def test_multiple_messages_transformation(self):
        """
        Test transformation of multiple messages with mixed content types.
        """
        config = SambanovaConfig()

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "What is the weather?"}],
            },
            {"role": "assistant", "content": "I need your location."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "I'm in "},
                    {"type": "text", "text": "San Francisco"},
                ],
            },
        ]

        transformed_messages = config.transform_messages(
            messages=messages, model="sambanova/gpt-oss-120b", is_async=False
        )

        assert len(transformed_messages) == 4
        assert transformed_messages[0]["content"] == "You are a helpful assistant."
        assert transformed_messages[1]["content"] == "What is the weather?"
        assert transformed_messages[2]["content"] == "I need your location."
        assert transformed_messages[3]["content"] == "I'm in San Francisco"

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("image_url", ["data:image/png;base64,aGVsbG8=", {"url": "data:image/png;base64,aGVsbG8="}])
    def test_user_content_list_of_text_and_images_reaches_the_request(self, is_async: bool, image_url: object):
        text_part: Final = {"type": "text", "text": "What is in this image?"}
        messages: Final = [
            {"role": "system", "content": [{"type": "text", "text": "You describe images."}]},
            {"role": "user", "content": [text_part, {"type": "image_url", "image_url": image_url}]},
        ]

        transformed: Final = SambanovaConfig().transform_messages(
            messages=messages, model="sambanova/gemma-4-31B-it", is_async=is_async
        )
        transformed_messages: Final = asyncio.run(transformed) if is_async else transformed

        assert transformed_messages == [
            {"role": "system", "content": "You describe images."},
            {
                "role": "user",
                "content": [text_part, {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}],
            },
        ]

    @pytest.mark.parametrize("unaccepted_image", _UNACCEPTED_IMAGES)
    @pytest.mark.parametrize("unaccepted_first", [False, True])
    def test_an_image_sambanova_does_not_accept_next_to_an_accepted_one_is_refused(
        self, unaccepted_image: dict[str, object], unaccepted_first: bool
    ):
        with pytest.raises(litellm.BadRequestError, match="1 other image"):
            _sambanova_request(_mixed_image_message(unaccepted_image, unaccepted_first), drop_params=False)

    @pytest.mark.parametrize("unaccepted_image", _UNACCEPTED_IMAGES)
    @pytest.mark.parametrize("unaccepted_first", [False, True])
    def test_accepted_images_are_still_sent_when_drop_params_removes_the_image_sambanova_does_not_accept(
        self, unaccepted_image: dict[str, object], unaccepted_first: bool, caplog: pytest.LogCaptureFixture
    ):
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            request: Final = _sambanova_request(
                _mixed_image_message(unaccepted_image, unaccepted_first), drop_params=True
            )

        assert request["messages"] == [{"role": "user", "content": [_TEXT_PART, _ACCEPTED_IMAGE]}]
        assert [r.getMessage() for r in caplog.records if "Dropping 1 other image part(s)" in r.getMessage()]

    def test_a_conversation_continues_after_an_earlier_turn_with_an_image_sambanova_does_not_accept(self):
        request: Final = SambanovaConfig().transform_request(
            model="gemma-4-31B-it",
            messages=[
                _mixed_image_message(_UNACCEPTED_IMAGES[0], unaccepted_first=True),
                {"role": "assistant", "content": "They differ."},
                {"role": "user", "content": "Thanks."},
            ],
            optional_params={},
            litellm_params={"drop_params": False},
            headers={},
        )

        assert request["messages"] == [
            {"role": "user", "content": [_TEXT_PART, _ACCEPTED_IMAGE]},
            {"role": "assistant", "content": "They differ."},
            {"role": "user", "content": "Thanks."},
        ]

    @pytest.mark.parametrize("drop_params", [False, True])
    @pytest.mark.parametrize("unaccepted_image", _UNACCEPTED_IMAGES)
    def test_a_message_whose_only_images_are_not_accepted_is_still_sent_as_a_string(
        self, drop_params: bool, unaccepted_image: dict[str, object]
    ):
        request: Final = _sambanova_request(
            {"role": "user", "content": [_TEXT_PART, unaccepted_image]}, drop_params=drop_params
        )

        assert request["messages"] == [{"role": "user", "content": "Compare these images."}]

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("media_type", ["image/PNG", "image/Jpeg", "image/JPG", "image/WEBP"])
    def test_accepted_image_subtype_matches_in_any_letter_case(self, is_async: bool, media_type: str):
        content: Final = [
            {"type": "text", "text": "What is this?"},
            _image({"url": f"data:{media_type};base64,aGVsbG8="}),
        ]

        transformed: Final = SambanovaConfig().transform_messages(
            messages=[{"role": "user", "content": content}], model="sambanova/gemma-4-31B-it", is_async=is_async
        )
        transformed_messages: Final = asyncio.run(transformed) if is_async else transformed

        assert transformed_messages == [{"role": "user", "content": content}]

    @pytest.mark.parametrize(
        "image_url",
        ["data:IMAGE/png;base64,aGVsbG8=", "DATA:image/png;base64,aGVsbG8=", "data:image/png;BASE64,aGVsbG8="],
    )
    def test_only_the_image_subtype_matches_in_any_letter_case(self, image_url: str):
        """SambaNova answered 400 for each of these prefixes and 200 for an uppercase subtype on 2026-12-25."""
        transformed_messages: Final = SambanovaConfig().transform_messages(
            messages=[{"role": "user", "content": [{"type": "text", "text": "What is this?"}, _image(image_url)]}],
            model="sambanova/gemma-4-31B-it",
            is_async=False,
        )

        assert transformed_messages == [{"role": "user", "content": "What is this?"}]

    @pytest.mark.parametrize("is_async", [False, True])
    def test_images_are_not_sent_to_a_model_without_vision_support(self, is_async: bool):
        messages: Final = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    _image({"url": "data:image/png;base64,aGVsbG8="}),
                ],
            },
        ]

        transformed: Final = SambanovaConfig().transform_messages(
            messages=messages, model="sambanova/a-model-missing-from-the-cost-map", is_async=is_async
        )
        transformed_messages: Final = asyncio.run(transformed) if is_async else transformed

        assert transformed_messages == [{"role": "user", "content": "What is this?"}]

    @pytest.mark.parametrize("is_async", [False, True])
    def test_other_content_lists_are_still_sent_as_strings(self, is_async: bool):
        image_part: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}}
        messages: Final = [
            {"role": "user", "content": [{"text": "untyped "}, {"type": "input_text", "text": "text parts"}]},
            {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "a chart"}, image_part]},
            {"role": "user", "content": [{"type": "text", "text": "no url"}, {"type": "image_url"}]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "null url"}, {"type": "image_url", "image_url": None}],
            },
            {"role": "user", "content": [{"type": "text", "text": "empty url"}, _image({"url": ""})]},
            {"role": "user", "content": [{"type": "text", "text": "a link"}, _image("https://example.test/chart.png")]},
            {
                "role": "user",
                "content": [{"type": "text", "text": "a video"}, _image("data:video/mp4;base64,aGVsbG8=")],
            },
            {"role": "user", "content": [{"type": "text", "text": "no text"}, {"type": "text"}, image_part]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "a clip"},
                    image_part,
                    {"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "wav"}},
                ],
            },
        ]

        transformed: Final = SambanovaConfig().transform_messages(
            messages=messages, model="sambanova/gemma-4-31B-it", is_async=is_async
        )
        transformed_messages: Final = asyncio.run(transformed) if is_async else transformed

        assert transformed_messages == [
            {"role": "user", "content": "untyped text parts"},
            {"role": "tool", "tool_call_id": "call_1", "content": "a chart"},
            {"role": "user", "content": "no url"},
            {"role": "user", "content": "null url"},
            {"role": "user", "content": "empty url"},
            {"role": "user", "content": "a link"},
            {"role": "user", "content": "a video"},
            {"role": "user", "content": "no text"},
            {"role": "user", "content": "a clip"},
        ]


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function", autouse=True)
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}
