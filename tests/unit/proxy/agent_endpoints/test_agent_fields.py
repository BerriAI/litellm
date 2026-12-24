import re
from typing import Final

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_fields import (
    Leaf,
    is_public,
    leaves,
    name_of,
    public_url,
    shown,
)
from litellm.proxy.agent_endpoints.agent_snapshot import MAX_NESTING_DEPTH, AgentSnapshot
from tests.unit.proxy.agent_endpoints.agent_examples import SECRET, agent, agents, strings

MARKER: Final = REDACTED_BY_LITELM_STRING


def public_text(text: str) -> object:
    return Leaf(("agent_card_params", "description"), text).display


def public_address(text: str) -> object:
    return Leaf(("agent_card_params", "url"), text).display


def _login(password: str, user: str = "user") -> str:
    return ":".join((user, password)) + "@"


LOGIN: Final = _login("pw")


@pytest.mark.parametrize(
    ("path", "public"),
    [
        (("agent_name",), True),
        (("extra_headers",), True),
        (("execution_mode",), True),
        (("session_tpm_limit",), True),
        (("a_column_nobody_has_listed",), False),
        (("litellm_params",), True),
        (("agent_card_params",), True),
        (("agent_card_params", "url"), True),
        (("agent_card_params", "skills"), True),
        (("agent_card_params", "a_card_field_nobody_has_listed"), False),
        (("litellm_params", "model"), True),
        (("litellm_params", "agent_card_path"), True),
        (("litellm_params", "is_public"), True),
        (("litellm_params", "databricks_oauth", "scope"), True),
        (("litellm_params", "databricks_oauth", "client_secret"), False),
        (("litellm_params", "databricks_oauth", "a_setting_nobody_has_listed"), False),
        (("litellm_params", "api_key"), False),
        (("litellm_params", "extra_body"), False),
        (("litellm_params", "a_setting_nobody_has_listed"), False),
        (("litellm_params", "model", "api_key"), False),
        (("litellm_params", "is_public", "api_key"), False),
        (("litellm_params", "databricks_oauth", "scope", "api_key"), False),
        (("static_headers", "X-Internal"), False),
        (("kill_switch", "token"), False),
        ((), False),
    ],
)
def test_only_settings_listed_as_public_may_leave_the_proxy(path: tuple[str, ...], public: bool) -> None:
    assert is_public(path) is public


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plain words", "plain words"),
        ("m", "m"),
        ("card.json", "card.json"),
        ("https://a.example.com:8443/v1", "https://a.example.com:8443/v1"),
        ("http://[2001:db8::1]:8080/v1", "http://[2001:db8::1]:8080/v1"),
        (f"https://{LOGIN}a.example.com/v1", MARKER),
        ("https://a.example.com/v1?sig=abc#frag", f"https://a.example.com/v1?{MARKER}"),
        ("langgraph/https://a.example.com/v1?t=1", f"langgraph/https://a.example.com/v1?{MARKER}"),
        (
            "See https://a.example.com/?a=1 and https://b.example.com/ now",
            f"See https://a.example.com/?{MARKER} and https://b.example.com/ now",
        ),
        ("https://a.example.com:notaport/v1", MARKER),
        ("http://a.example.com:080/v1", "http://a.example.com:080/v1"),
        ("https://a.example.com:0443", "https://a.example.com:0443"),
        ("http://a.example.com:/v1", "http://a.example.com:/v1"),
        ("http://[2001:db8::1]:080/v1", "http://[2001:db8::1]:080/v1"),
        ("//a.example.com:080/v1", "//a.example.com:080/v1"),
        ("http://a.example.com:080/v1?sig=abc", f"http://a.example.com:080/v1?{MARKER}"),
        (f"http://{LOGIN}a.example.com:080/v1", MARKER),
        ("http://a.example.com:99999/v1", MARKER),
        ("file:///etc/passwd", MARKER),
        (f"https://a.example.com/x,https://{LOGIN}b.example.com/y", MARKER),
        (
            f"See https://{LOGIN}a.example.com then https://b.example.com/?a=1",
            f"See {MARKER} then https://b.example.com/?{MARKER}",
        ),
        ("https://a.example.com/?to=https://b.example.com/&token=t", f"https://a.example.com/?{MARKER}"),
        ("https://a.example.com/run;token=t/next", f"https://a.example.com/run?{MARKER}"),
        ("/card.json?token=t", f"/card.json?{MARKER}"),
        ("/card.json?token=t&next=https://b.example.com", f"/card.json?{MARKER}"),
        ("/.well-known/agent.json", "/.well-known/agent.json"),
        ("Is it ready? Yes; mostly.", "Is it ready? Yes; mostly."),
    ],
)
def test_text_keeps_everything_but_the_parts_of_a_url_that_carry_credentials(text: str, expected: str) -> None:
    assert public_text(text) == expected


@pytest.mark.parametrize(
    ("piece", "expected"),
    [
        ("https://a.example.com/?k=v ", f"https://a.example.com/?{MARKER} " * 5000),
        ("//a.example.com:443 ", "//a.example.com:443 " * 5000),
        (f"https://{LOGIN}a.example.com ", f"{MARKER} "),
        (f"https://{LOGIN}a.example.com,", MARKER),
        (f"//{_login('12 34')}a.example.com ", f"{MARKER} "),
    ],
)
def test_text_with_thousands_of_urls_is_cleaned_to_its_end(piece: str, expected: str) -> None:
    assert public_text(piece * 5000) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"//{LOGIN}a.example.com/card.json", MARKER),
        (f"See //{LOGIN}a.example.com/x now", f"See {MARKER} now"),
        (f"//{_login('12?part')}a.example.com", MARKER),
        ("//a.example.com/v1", "//a.example.com/v1"),
        (f"https://{_login('pa/ss')}a.example.com/v1", MARKER),
        (f"https://{_login('12/34')}a.example.com/v1", MARKER),
        (f"https://{_login('12?34')}a.example.com/v1", MARKER),
        (f"https://{_login('12#34')}a.example.com/v1", MARKER),
        (f"https://{_login('p@ss/word')}a.example.com/v1", MARKER),
        ("Mail a@example.com about https://a.example.com/v1", "Mail a@example.com about https://a.example.com/v1"),
    ],
)
def test_an_address_whose_sign_in_cannot_be_told_apart_is_not_shown(text: str, expected: str) -> None:
    assert public_text(text) == expected


@pytest.mark.parametrize("value", [f"{LOGIN}a.example.com/v1", f"https://{_login('12 34')}a.example.com/v1"])
def test_a_setting_that_holds_one_address_hides_a_sign_in_of_any_form(value: str) -> None:
    assert public_address(value) == MARKER


@pytest.mark.parametrize(
    ("value", "display"),
    [
        ("https://a.example.com/v1", "https://a.example.com/v1"),
        ("//a.example.com/v1", "//a.example.com/v1"),
        ("card.json", "card.json"),
        ("card.json?token=t", f"card.json?{MARKER}"),
    ],
)
def test_a_setting_that_holds_one_address_keeps_what_carries_no_credential(value: str, display: str) -> None:
    assert public_address(value) == display


def test_an_address_without_a_host_is_hidden() -> None:
    assert public_url("file:///etc/passwd") == MARKER


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"https://{_login('12 34')}a.example.com/v1", MARKER),
        (f"See https://{_login('12 34')}a.example.com/v1 now", f"See {MARKER} now"),
        (f"https://{_login('12' + chr(9) + '34')}a.example.com", MARKER),
        (f"https://{_login('12' + chr(10) + '34')}a.example.com", MARKER),
        (f"https://{_login('12' + chr(34) + '34')}a.example.com", MARKER),
        (f"https://{_login('12 a@b c')}a.example.com", MARKER),
        (f"https://{_login('12/ab cd')}a.example.com", MARKER),
        (f"https://{_login('p@ss/x y')}a.example.com", MARKER),
        (f"https://{_login('12 ://x')}a.example.com", MARKER),
        (f"https://a.example.com/?next=https://{_login('12 34')}b.example.com", MARKER),
        (f"https://a.example.com/#next=https://{_login('12 34')}b.example.com", MARKER),
        (f"https://a.example.com/run;next=https://{_login('12 34')}b.example.com", MARKER),
        (f"https://a.example.com/go/https://{_login('12 34')}b.example.com", MARKER),
        (f"/run https://{_login('12 ab?cd')}a.example.com", f"/run {MARKER}?{MARKER}"),
        (f"/card.json?next=https://{_login('12 34')}a.example.com", f"/card.json?{MARKER}"),
        ("https://a.example.com:443 or mail me@example.com", MARKER),
        ("See https://a.example.com or mail x@example.com today", f"See {MARKER} today"),
        ("https://a.example.com:443 is up", "https://a.example.com:443 is up"),
    ],
)
def test_nothing_from_a_url_to_the_last_at_sign_is_shown(text: str, expected: str) -> None:
    assert public_text(text) == expected


_SPECIAL: Final = (
    " ",
    chr(9),
    chr(10),
    chr(13),
    chr(34),
    "<",
    ">",
    "@",
    "/",
    "?",
    "#",
    ";",
    ":",
    "://",
    "//",
    "[",
    "]",
)
_passwords: Final = st.lists(
    st.sampled_from(_SPECIAL) | st.characters(exclude_categories=("Cs",)), min_size=1, max_size=12
).map("".join)
_OTHER_URL: Final = "https://o.example.com/"
# What stands before the sign-in, and the part of it that stays readable.
_BEFORE: Final = (
    ("", ""),
    ("see ", "see "),
    ("/see ", "/see "),
    (f"{_OTHER_URL}?next=", ""),
    (f"{_OTHER_URL}#next=", ""),
    (f"{_OTHER_URL}run;next=", ""),
    (f"{_OTHER_URL}go/", ""),
    (f"first {_OTHER_URL}?a=1 then ", "first "),
)
# What follows the host, and what is shown of it.
_AFTER: Final = (
    ("", ""),
    ("/api", ""),
    (" now", " now"),
    (f" and {_OTHER_URL}?a=1", f" and {_OTHER_URL}?{MARKER}"),
    (f",{_OTHER_URL}", ""),
    (f" and https://{LOGIN}b.example.com", ""),
)


_SLASHES: Final = st.sampled_from(("/", chr(92)))
_DROPPED: Final = st.sampled_from(("", "", "", chr(9), chr(10), chr(13)))


@st.composite
def _separators(draw: st.DrawFn) -> tuple[str, str]:
    """A scheme and what parts it from the host, in any form a URL parser reads as the start of a host."""
    colon: Final = draw(st.booleans())
    slashes: Final = draw(st.lists(st.tuples(_DROPPED, _SLASHES), min_size=1 if colon else 2, max_size=4))
    separator: Final = "".join(gap + slash for gap, slash in slashes) + draw(_DROPPED)
    # Without a ":", whatever stands before the first slash is ordinary text.
    return ("https", f":{separator}") if colon else ("", separator.lstrip())


@given(
    user=st.text("abu", min_size=1, max_size=5),
    password=_passwords,
    host=st.sampled_from(("a.example.com", "localhost", "[::1]")),
    start=_separators(),
    before=st.sampled_from(_BEFORE),
    after=st.sampled_from(_AFTER),
)
def test_no_password_is_shown_whatever_it_holds(
    user: str, password: str, host: str, start: tuple[str, str], before: tuple[str, str], after: tuple[str, str]
) -> None:
    address: Final = f"{start[0]}{start[1]}{_login(password, user)}{host}"
    text: Final = f"{before[0]}{address}{after[0]}"
    expected: Final = f"{before[1]}{MARKER}{after[1]}"
    # A path also loses its parameters, wherever in it they stand.
    cut: Final = text.startswith("/") and not text.startswith("//") and re.search("[;?#]", text) is not None
    assert public_text(text) == (f"{expected.split('?')[0]}?{MARKER}" if cut else expected)
    # A setting holding one address is hidden, or reads as it does with a plain password, which is not shown.
    plain: Final = public_address(text.replace(_login(password, user), _login("pw", user), 1))
    assert "pw" not in plain
    assert public_address(text) in (MARKER, plain)


@given(start=_separators(), mark=st.sampled_from("?#"), before=st.sampled_from(("", "see ", "/see ")))
def test_no_query_or_fragment_is_shown_however_the_address_starts(
    start: tuple[str, str], mark: str, before: str
) -> None:
    text: Final = f"{before}{start[0]}{start[1]}a.example.com/v1{mark}k=qzj"
    assert "qzj" not in public_text(text)
    assert "qzj" not in public_address(text)


@pytest.mark.parametrize(
    "start",
    [
        "///",
        "////",
        ":/",
        f":{chr(92) * 2}",
        chr(92) * 2,
        f"/{chr(92)}",
        f":/{chr(9)}/",
        f":{chr(10)}//",
        f"/{chr(13)}/",
    ],
)
def test_a_sign_in_is_hidden_however_its_address_starts(start: str) -> None:
    scheme: Final = "https" if start.startswith(":") else ""
    assert public_text(f"see {scheme}{start}{LOGIN}a.example.com now") == f"see {MARKER} now"


@pytest.mark.parametrize(
    "text",
    [
        "a // comment without an at sign",
        "Note: / is the root, ask me@example.com",
        f"C:{chr(92)}agents{chr(92)}card.json",
        "see https:/a.example.com/v1",
    ],
)
def test_text_without_a_sign_in_or_parameters_stays_readable(text: str) -> None:
    assert public_text(text) == text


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
        (("litellm_params", "api_key"), "k", MARKER),
        (("litellm_params", "api_key"), "", MARKER),
        (("litellm_params", "api_key"), None, None),
        (("litellm_params", "extra_body"), {}, {}),
        (("litellm_params", "model"), "", ""),
        (("litellm_params", "a_setting_nobody_has_listed"), "v", MARKER),
        (("static_headers", "X-Internal"), "v", MARKER),
        (("kill_switch", "url"), "https://a.example.com", MARKER),
    ],
)
def test_only_settings_listed_as_public_are_displayed(
    path: tuple[str, ...], value: str | None, display: object
) -> None:
    assert Leaf(path, value).display == display


@pytest.mark.parametrize("path", [("litellm_params", "api_base"), ("agent_card_params", "url")])
@pytest.mark.parametrize("value", ["user:pw@a.example.com/v1", "https://user:12 34@a.example.com/v1"])
def test_a_displayed_address_hides_a_sign_in_of_any_form(path: tuple[str, ...], value: str) -> None:
    assert Leaf(path, value).display == MARKER


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("model", {"api_key": "k"}),
        ("guardrails", [{"g": {"api_key": "k"}}]),
        ("guardrails", "one-guardrail"),
        ("timeout", "soon"),
        ("max_tokens", ["k"]),
        ("is_public", {"api_key": "k"}),
        ("databricks_oauth", "k"),
        ("databricks_oauth", ["k"]),
        ("databricks_oauth", {"scope": {"api_key": "k"}}),
    ],
)
def test_a_public_setting_of_an_unexpected_shape_is_hidden(name: str, value: object) -> None:
    found: Final = leaves(agent(litellm_params={name: value}))
    assert [leaf.display for path, leaf in found.items() if path[0] == "litellm_params"] == [MARKER]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("timeout", 30),
        ("timeout", "2.5"),
        ("stream", "False"),
        ("max_retries", 0),
        ("api_version", 1),
        ("guardrails", ("one", "two")),
    ],
)
def test_a_public_setting_of_its_own_shape_is_displayed(name: str, value: object) -> None:
    assert Leaf(("litellm_params", name), value).display == value


def test_lists_and_empty_objects_are_single_settings() -> None:
    found: Final = leaves(
        agent(litellm_params={"tags": ["a", "b"], "extra_body": {}, "databricks_oauth": {"scope": "s"}})
    )
    params: Final = {path[1:]: leaf.value for path, leaf in found.items() if path[0] == "litellm_params"}
    assert params == {("tags",): ("a", "b"), ("extra_body",): {}, ("databricks_oauth", "scope"): "s"}


def test_urls_are_cleaned_at_every_depth_of_a_value() -> None:
    skills: Final = agent(
        agent_card_params={"skills": [{"tags": ["https://a.example.com/x?token=t", 1, None, {}]}, "plain"]}
    )
    cleaned: Final = leaves(skills)[("agent_card_params", "skills")].display
    assert cleaned == ({"tags": (f"https://a.example.com/x?{MARKER}", 1, None, {})}, "plain")


def test_a_value_as_deep_as_a_snapshot_allows_is_cleaned() -> None:
    nested: object = "https://a.example.com/x?token=t"
    for _ in range(MAX_NESTING_DEPTH - 2):
        nested = {"n": nested}
    value: Final = (agent(agent_card_params={"skills": nested}).agent_card_params or {})["skills"]
    assert [text for text in strings(shown(value)) if "token" in text] == []


def test_a_dot_inside_a_name_does_not_read_as_a_path() -> None:
    assert name_of(("static_headers", "a.b")) != name_of(("static_headers", "a", "b"))
    assert name_of(("static_headers", "a\\", "b")) != name_of(("static_headers", "a.b"))
