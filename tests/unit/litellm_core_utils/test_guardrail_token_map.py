import json
from dataclasses import dataclass, field
from typing import Final

import pytest

from litellm.litellm_core_utils.guardrail_token_map import (
    MAX_TOKEN_MAP_ENTRIES,
    GuardrailTokenMaps,
    TokenMap,
    drop_token_maps,
    open_token_map_slot,
    park_token_map,
    parked_token_map,
    restored_text,
    restores_reply_locally,
    token_map_of,
    token_map_values,
)

EMAIL: Final = "jane.doe@example.com"


@dataclass
class _Request:
    guardrail_token_maps: GuardrailTokenMaps = field(default_factory=GuardrailTokenMaps)


def test_every_placeholder_is_replaced_by_its_value() -> None:
    token_map: Final = token_map_of({"<EMAIL_1>": EMAIL, "<NAME_1>": "Jane"})
    assert restored_text("<NAME_1> wrote from <EMAIL_1>, twice: <EMAIL_1>", token_map).text == (
        f"Jane wrote from {EMAIL}, twice: {EMAIL}"
    )


def test_the_longer_placeholder_wins_when_a_shorter_one_starts_it() -> None:
    token_map: Final = token_map_of({"PERSON_1": "Ann", "PERSON_10": "Bob"})
    assert restored_text("PERSON_10 met PERSON_1.", token_map).text == "Bob met Ann."


@pytest.mark.parametrize("value", ['say "hi"', "back\\slash", "two\nlines", "tab\there", "né", '{"nested": true}'])
def test_a_value_restored_into_json_is_read_back_unchanged(value: str) -> None:
    token_map: Final = token_map_of({"<V>": value})
    restored: Final = restored_text('{"field": "<V>", "<V>": 1}', token_map, as_json=True).text
    assert json.loads(restored) == {"field": value, value: 1}


def test_a_value_restored_into_plain_text_is_not_escaped() -> None:
    assert restored_text("He said <V>", token_map_of({"<V>": 'say "hi"'})).text == 'He said say "hi"'


def _streamed(text: str, token_map: TokenMap) -> tuple[str, ...]:
    """What a client has received after each character of ``text`` arrives, the unsettled ending held back."""
    rounds: Final = tuple(restored_text(text[:length], token_map) for length in range(1, len(text) + 1))
    return tuple(each.text[: len(each.text) - each.unsettled] for each in rounds)


@pytest.mark.parametrize(
    ("values", "text"),
    [
        ({"<EMAIL_k7f>": EMAIL}, "Your email is <EMAIL_k7f>."),
        ({"<EMAIL_k7f>": EMAIL}, "a < b and <EMAIL_ is not a placeholder, <EMAIL_k7f> is"),
        ({"PERSON_1": "Ann", "PERSON_10": "Bob"}, "PERSON_1 and PERSON_10 and PERSON_1"),
        ({"PERSON_1": "Ann", "PERSON_10": "Bob"}, "ends on PERSON_1"),
        ({"AB": "1", "ABCD": "2", "BC": "3"}, "xABC then ABCD then xBC"),
        ({"<A>": "1", ">X<": "2"}, "<A> then <A>X<A>"),
        ({"<A>": ""}, "an empty value <A> here"),
    ],
)
def test_a_stream_never_sends_text_that_a_later_chunk_takes_back(values: dict[str, str], text: str) -> None:
    token_map: Final = token_map_of(values)
    whole: Final = restored_text(text, token_map).text
    sent: Final = _streamed(text, token_map)
    assert all(later.startswith(earlier) for earlier, later in zip(sent, sent[1:], strict=False))
    assert all(whole.startswith(each) for each in sent)
    assert not any(placeholder in sent[-1] for placeholder in values)


def test_a_placeholder_cut_by_a_chunk_boundary_is_held_until_it_is_whole() -> None:
    token_map: Final = token_map_of({"<EMAIL_k7f>": EMAIL})
    cut: Final = restored_text("Your email is <EMAIL_", token_map)
    assert (cut.text[: len(cut.text) - cut.unsettled], cut.unsettled) == ("Your email is ", len("<EMAIL_"))
    assert restored_text("Your email is <EMAIL_k7f>", token_map) == (f"Your email is {EMAIL}", 0)


def test_a_finished_placeholder_that_could_still_grow_is_held_and_restored_if_the_stream_ends_there() -> None:
    token_map: Final = token_map_of({"PERSON_1": "Ann", "PERSON_10": "Bob"})
    assert restored_text("Ask PERSON_1", token_map) == ("Ask Ann", len("Ann"))


def test_printing_a_token_map_shows_neither_its_placeholders_nor_its_values() -> None:
    token_map: Final = token_map_of({"<EMAIL_1>": EMAIL})
    request: Final = _Request()
    open_token_map_slot(request, "pii")
    park_token_map(request, "pii", {"<EMAIL_1>": EMAIL})
    printed: Final = f"{token_map!r} {token_map} {request!r} {request.guardrail_token_maps}"
    assert EMAIL not in printed and "<EMAIL_1>" not in printed


def test_an_empty_map_changes_nothing() -> None:
    assert restored_text("<EMAIL_1> stays", token_map_of({})) == ("<EMAIL_1> stays", 0)


@pytest.mark.parametrize("returned", [None, {}, {"<EMAIL_1>": EMAIL}])
def test_a_well_formed_answer_is_accepted(returned: dict[str, str] | None) -> None:
    assert token_map_values(returned) == returned


@pytest.mark.parametrize(
    "returned",
    [
        {"<EMAIL_1>": 4111111111111111},
        {"<EMAIL_1>": None},
        {"": EMAIL},
        [["<EMAIL_1>", EMAIL]],
        EMAIL,
        {f"<V_{number}>": EMAIL for number in range(MAX_TOKEN_MAP_ENTRIES + 1)},
    ],
    ids=["number value", "null value", "empty placeholder", "list", "string", "too many"],
)
def test_a_malformed_answer_is_refused_without_repeating_what_it_held(returned: object) -> None:
    with pytest.raises(ValueError, match="token_map must map") as refused:
        token_map_values(returned)
    assert EMAIL not in str(refused.value)
    assert "4111111111111111" not in str(refused.value)
    assert "<EMAIL_1>" not in str(refused.value)
    assert refused.value.__cause__ is None
    assert refused.value.__suppress_context__


def test_a_token_map_is_refused_for_a_request_that_has_no_slot_for_it() -> None:
    request: Final = _Request()
    assert park_token_map(request, "pii", {"<EMAIL_1>": EMAIL}) is False
    assert park_token_map(object(), "pii", {"<EMAIL_1>": EMAIL}) is False
    assert parked_token_map(request, "pii") is None
    assert not restores_reply_locally(request)


def test_an_open_slot_alone_does_not_mark_the_reply_as_restored() -> None:
    request: Final = _Request()
    open_token_map_slot(request, "pii")
    assert parked_token_map(request, "pii") is None
    assert not restores_reply_locally(request)


def test_answers_for_one_request_add_up_and_an_empty_one_erases_nothing() -> None:
    request: Final = _Request()
    open_token_map_slot(request, "pii")
    assert park_token_map(request, "pii", {"<EMAIL_1>": EMAIL})
    assert park_token_map(request, "pii", {"<NAME_1>": "Jane"})
    assert park_token_map(request, "pii", {})
    open_token_map_slot(request, "pii")
    parked: Final = parked_token_map(request, "pii")
    assert parked is not None
    assert parked.values == {"<EMAIL_1>": EMAIL, "<NAME_1>": "Jane"}
    assert restores_reply_locally(request)


def test_each_guardrail_keeps_and_drops_its_own_map() -> None:
    request: Final = _Request()
    open_token_map_slot(request, "emails")
    open_token_map_slot(request, "names")
    park_token_map(request, "emails", {"<EMAIL_1>": EMAIL})
    park_token_map(request, "names", {"<NAME_1>": "Jane"})

    drop_token_maps(request, "emails")

    dropped: Final = parked_token_map(request, "emails")
    kept: Final = parked_token_map(request, "names")
    assert dropped is not None and dropped.values == {}
    assert kept is not None and kept.values == {"<NAME_1>": "Jane"}
    assert restores_reply_locally(request)


def test_dropping_every_map_keeps_no_value_and_leaves_the_request_marked_as_restored() -> None:
    request: Final = _Request()
    open_token_map_slot(request, "emails")
    open_token_map_slot(request, "unused")
    park_token_map(request, "emails", {"<EMAIL_1>": EMAIL})

    drop_token_maps(request)

    emails: Final = parked_token_map(request, "emails")
    assert emails is not None and emails.values == {}
    assert restored_text("<EMAIL_1>", emails) == ("<EMAIL_1>", 0)
    assert parked_token_map(request, "unused") is None
    assert restores_reply_locally(request)
