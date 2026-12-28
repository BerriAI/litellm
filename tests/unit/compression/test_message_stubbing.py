from typing import Final

from litellm.compression.message_stubbing import NON_TEXT_REMOVED_NOTE, truncate_message


def test_a_truncated_message_says_when_its_image_was_left_behind() -> None:
    message: Final = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Floor plan notes:\n" + "Kitchen faces north.\n" * 200},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}},
        ],
    }

    truncated: Final = truncate_message(message, 500)

    assert str(truncated["content"]).startswith("Floor plan notes:")
    assert NON_TEXT_REMOVED_NOTE in str(truncated["content"])


def test_a_truncated_text_message_gets_no_attachment_note() -> None:
    message: Final = {"role": "user", "content": [{"type": "text", "text": "Kitchen faces north.\n" * 200}]}

    assert NON_TEXT_REMOVED_NOTE not in str(truncate_message(message, 500)["content"])
