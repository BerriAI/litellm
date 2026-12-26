from typing import Final

import httpx
import litellm
import pytest

from litellm.llms.higgsfield.common_utils import HiggsfieldError, aspect_ratio, auth_headers, readable_error


def test_configured_key_replaces_an_authorization_header_in_any_case() -> None:
    headers: Final = auth_headers({"authorization": "Key other", "x-trace": "1"}, "id:secret")

    assert headers == {"x-trace": "1", "Authorization": "Key id:secret", "Content-Type": "application/json"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"detail": "Not enough credits"}', "Not enough credits"),
        ('{"detail": {"message": "Model is disabled"}}', "Model is disabled"),
        ("upstream timeout", "upstream timeout"),
        ('{"other": 1}', '{"other": 1}'),
    ],
)
def test_readable_error(text: str, expected: str) -> None:
    assert readable_error(text) == expected


@pytest.mark.parametrize(
    ("size", "expected"), [((1024, 1024), "1:1"), ((1080, 1920), "9:16"), ((1024, 2048), "1:2"), ((1000, 100), None)]
)
def test_aspect_ratio_is_only_sent_when_a_supported_one_is_close(size: tuple[int, int], expected: str | None) -> None:
    assert aspect_ratio(size) == expected


def test_missing_key_is_an_authentication_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIGGSFIELD_API_KEY", raising=False)

    with pytest.raises(HiggsfieldError, match="HIGGSFIELD_API_KEY") as error:
        auth_headers({}, None)

    assert error.value.status_code == 401
