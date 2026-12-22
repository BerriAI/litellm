from typing import Final

import pytest
from hypothesis import given

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_fields import Leaf, leaves, shown
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agent, agents, strings

MARKER: Final = REDACTED_BY_LITELM_STRING
LOGIN: Final = ":".join(("user", "pw")) + "@"


@given(agents)
def test_no_setting_displays_a_secret_and_one_that_hides_something_says_so(snapshot: AgentSnapshot) -> None:
    for leaf in leaves(snapshot).values():
        assert [text for text in strings(leaf.display) if SECRET in text] == []
        assert leaf.hides_something or leaf.display == leaf.value


@pytest.mark.parametrize(
    ("path", "value", "display"),
    [
        (("litellm_params", "model"), "m", "m"),
        (("litellm_params", "agent_card_path"), "card.json", "card.json"),
        (("litellm_params", "agent_card_path"), "card.json?token=t", f"card.json?{MARKER}"),
        (
            ("litellm_params", "agent_card_path"),
            "/card.json?token=t&next=https://b.example.com",
            f"/card.json?{MARKER}",
        ),
        (("litellm_params", "api_key"), "k", MARKER),
        (("litellm_params", "api_key"), None, None),
        (("litellm_params", "a_setting_nobody_has_listed"), "v", MARKER),
        (("static_headers", "X-Internal"), "v", MARKER),
    ],
)
def test_only_settings_listed_as_public_are_displayed(
    path: tuple[str, ...], value: str | None, display: object
) -> None:
    assert Leaf(path, value).display == display


def test_lists_and_empty_objects_are_single_settings() -> None:
    found: Final = leaves(
        agent(litellm_params={"tags": ["a", "b"], "extra_body": {}, "databricks_oauth": {"scope": "s"}})
    )
    params: Final = {path[1:]: leaf.value for path, leaf in found.items() if path[0] == "litellm_params"}
    assert params == {("tags",): ("a", "b"), ("extra_body",): {}, ("databricks_oauth", "scope"): "s"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain words", "plain words"),
        ("https://a.example.com:8443/v1", "https://a.example.com:8443/v1"),
        ("http://[2001:db8::1]:8080/v1", "http://[2001:db8::1]:8080/v1"),
        (f"https://{LOGIN}a.example.com/v1", f"https://a.example.com/v1?{MARKER}"),
        ("https://a.example.com/v1?sig=abc#frag", f"https://a.example.com/v1?{MARKER}"),
        ("langgraph/https://a.example.com/v1?t=1", f"langgraph/https://a.example.com/v1?{MARKER}"),
        (
            "See https://a.example.com/?a=1 and https://b.example.com/ now",
            f"See https://a.example.com/?{MARKER} and https://b.example.com/ now",
        ),
        ("https://a.example.com:notaport/v1", MARKER),
        ("file:///etc/passwd", MARKER),
        (
            f"https://a.example.com/x,https://{LOGIN}b.example.com/y",
            f"https://a.example.com/x,https://b.example.com/y?{MARKER}",
        ),
        (
            f"https://a.example.com,https://{LOGIN}b.example.com",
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
    text: Final = separator.join([f"https://{LOGIN}a.example.com/"] * 5000)
    cleaned: Final = shown(text)
    assert isinstance(cleaned, str)
    assert (cleaned.count("a.example.com"), LOGIN in cleaned) == (5000, False)
