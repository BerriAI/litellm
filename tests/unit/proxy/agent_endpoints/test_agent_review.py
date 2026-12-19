from typing import Final

import pytest

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_fields import shown

MARKER: Final = REDACTED_BY_LITELM_STRING


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain words", "plain words"),
        ("https://a.example.com:8443/v1", "https://a.example.com:8443/v1"),
        ("http://[2001:db8::1]:8080/v1", "http://[2001:db8::1]:8080/v1"),
        ("https://user:pw@a.example.com/v1", f"https://a.example.com/v1?{MARKER}"),
        ("https://a.example.com/v1?sig=abc#frag", f"https://a.example.com/v1?{MARKER}"),
        ("langgraph/https://a.example.com/v1?t=1", f"langgraph/https://a.example.com/v1?{MARKER}"),
        (
            "See https://a.example.com/?a=1 and https://b.example.com/ now",
            f"See https://a.example.com/?{MARKER} and https://b.example.com/ now",
        ),
        ("https://a.example.com:notaport/v1", MARKER),
        ("file:///etc/passwd", MARKER),
        (
            "https://a.example.com/x,https://user:pw@b.example.com/y",
            f"https://a.example.com/x,https://b.example.com/y?{MARKER}",
        ),
        (
            "https://a.example.com,https://user:pw@b.example.com",
            f"https://a.example.com,https://b.example.com?{MARKER}",
        ),
        ("https://a.example.com/?to=https://b.example.com/&token=t", f"https://a.example.com/?{MARKER}"),
        ("https://a.example.com/run;token=t/next", f"https://a.example.com/run?{MARKER}"),
        ("/card.json?token=t", f"/card.json?{MARKER}"),
        ("/.well-known/agent.json", "/.well-known/agent.json"),
        ("Is it ready? Yes; mostly.", "Is it ready? Yes; mostly."),
    ],
)
def test_text_keeps_everything_but_the_parts_of_a_url_that_carry_credentials(text: str, expected: str) -> None:
    assert shown(text) == expected


@pytest.mark.parametrize("separator", [" ", ",", ""])
def test_text_with_thousands_of_urls_is_cleaned_to_its_end(separator: str) -> None:
    text: Final = separator.join(["https://user:pw@a.example.com/"] * 5000)
    cleaned: Final = shown(text)
    assert isinstance(cleaned, str)
    assert (cleaned.count("a.example.com"), "user:pw" in cleaned) == (5000, False)
