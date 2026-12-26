import base64
from urllib.parse import quote

import pytest

from litellm.proxy.services.masking import KeyMask

SECRET = "/".join(("abc", "def+ghi", "jkl="))


@pytest.mark.parametrize(
    "spelled",
    [
        SECRET,
        SECRET.upper(),
        quote(SECRET, safe=""),
        SECRET.replace("/", "\\/"),
        base64.b64encode(SECRET.encode()).decode(),
        base64.urlsafe_b64encode(SECRET.encode()).decode(),
    ],
)
@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_every_spelling_of_the_key_is_blanked_however_the_reply_is_cut(spelled: str, size: int) -> None:
    body = f'{{"a": "{spelled}", "b": "{spelled}{spelled}"}} abc/de'.encode()
    mask = KeyMask((SECRET,))
    held, sent = b"", b""
    for start in range(0, len(body), size):
        ready, held = mask.split(held + body[start : start + size])
        sent += ready
    sent += mask.blank(held)

    stars = "*" * len(spelled)
    assert sent == f'{{"a": "{stars}", "b": "{stars}{stars}"}} abc/de'.encode()


def test_text_that_can_not_start_the_key_is_sent_at_once() -> None:
    assert KeyMask((SECRET,)).split(b"data: hello\n\n") == (b"data: hello\n\n", b"")


def test_without_a_key_nothing_is_changed() -> None:
    assert KeyMask(("",)).split(b"hello") == (b"hello", b"")
