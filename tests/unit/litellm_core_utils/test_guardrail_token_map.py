import copy
import json
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

import pytest

from litellm.litellm_core_utils.guardrail_token_map import (
    CONFLICTING_TOKEN_MAP,
    INVALID_TOKEN_MAP,
    MAX_TOKEN_MAP_ENTRIES,
    UNRESTORABLE_TOKEN_MAP,
    GuardrailTokenMaps,
    TokenMap,
    restored_text,
    token_map_of,
    token_maps_of,
)

EMAIL: Final = "jane.doe@example.com"


@dataclass
class _Request:
    guardrail_token_maps: GuardrailTokenMaps = field(default_factory=GuardrailTokenMaps)


def _open_for(*guardrail_names: str) -> GuardrailTokenMaps:
    token_maps: Final = GuardrailTokenMaps()
    for guardrail_name in guardrail_names:
        token_maps.open_slot(guardrail_name)
    return token_maps


def _park(token_maps: GuardrailTokenMaps, guardrail_name: str, returned: object) -> str | None:
    merged: Final = token_maps.merged(guardrail_name, returned)
    if isinstance(merged, str):
        return merged
    token_maps.keep(guardrail_name, merged)
    return None


def _values(token_maps: GuardrailTokenMaps, guardrail_name: str) -> dict[str, str] | None:
    parked: Final = token_maps.parked(guardrail_name)
    return None if parked is None else dict(parked.values)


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


@pytest.mark.parametrize("placeholder", ["\u27e8PERSON_1\u27e9", '<P "1">', "<P\\1>"])
@pytest.mark.parametrize("ascii_only", [True, False])
def test_a_placeholder_json_has_to_escape_is_still_found_in_json(placeholder: str, ascii_only: bool) -> None:
    written: Final = json.dumps({"name": f"Dr. {placeholder}"}, ensure_ascii=ascii_only)
    restored: Final = restored_text(written, token_map_of({placeholder: "Ann"}), as_json=True)
    assert json.loads(restored.text) == {"name": "Dr. Ann"}


def test_a_value_restored_into_plain_text_is_not_escaped() -> None:
    assert restored_text("He said <V>", token_map_of({"<V>": 'say "hi"'})).text == 'He said say "hi"'


def _streamed(text: str, token_map: TokenMap) -> tuple[str, ...]:
    rounds: Final = tuple(restored_text(text[:length], token_map) for length in range(1, len(text) + 1))
    return tuple(each.text[: len(each.text) - each.unsettled] for each in rounds)


@pytest.mark.parametrize(
    ("values", "text"),
    [
        ({"<EMAIL_k7f>": EMAIL}, "Your email is <EMAIL_k7f>."),
        ({"<EMAIL_k7f>": EMAIL}, "a < b and <EMAIL_ is not a placeholder, <EMAIL_k7f> is"),
        ({"PERSON_1": "Ann", "PERSON_10": "Bob"}, "PERSON_1 and PERSON_10 and PERSON_1"),
        ({"AB": "1", "ABCD": "2", "BC": "3"}, "xABC then ABCD then xBC."),
        ({"<A>": "1", ">X<": "2"}, "<A> then <A>X<A>."),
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


def test_an_empty_map_changes_nothing() -> None:
    assert restored_text("<EMAIL_1> stays", token_map_of({})) == ("<EMAIL_1> stays", 0)


def test_printing_token_maps_shows_neither_their_placeholders_nor_their_values() -> None:
    request: Final = _Request(_open_for("pii"))
    assert _park(request.guardrail_token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None
    printed: Final = f"{request!r} {request.guardrail_token_maps} {request.guardrail_token_maps.parked('pii')!r}"
    assert EMAIL not in printed and "<EMAIL_1>" not in printed


@pytest.mark.parametrize("returned", [{}, {"<EMAIL_1>": EMAIL}])
def test_a_well_formed_token_map_is_kept(returned: dict[str, str]) -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", returned) is None
    assert _values(token_maps, "pii") == returned
    assert token_maps.restores_reply()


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
def test_a_malformed_token_map_is_refused_and_not_kept(returned: object) -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", returned) == INVALID_TOKEN_MAP
    assert token_maps.parked("pii") is None


def test_a_token_map_restores_nothing_until_it_is_kept() -> None:
    token_maps: Final = _open_for("pii")
    assert not isinstance(token_maps.merged("pii", {"<EMAIL_1>": EMAIL}), str)
    assert token_maps.parked("pii") is None
    assert not token_maps.restores_reply()


def test_a_token_map_is_not_kept_for_a_guardrail_without_a_slot() -> None:
    token_maps: Final = _open_for("pii")
    token_maps.keep("other", token_map_of({"<EMAIL_1>": EMAIL}))
    assert token_maps.parked("other") is None


def test_the_limit_covers_every_answer_of_one_request() -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", {f"<V_{number}>": "v" for number in range(MAX_TOKEN_MAP_ENTRIES)}) is None
    assert _park(token_maps, "pii", {"<ONE_MORE>": "v"}) == INVALID_TOKEN_MAP


def test_a_token_map_with_values_is_refused_for_a_request_that_has_no_slot_and_an_empty_one_is_ignored() -> None:
    token_maps: Final = GuardrailTokenMaps()
    assert _park(token_maps, "pii", {"<EMAIL_1>": EMAIL}) == UNRESTORABLE_TOKEN_MAP
    assert _park(token_maps, "pii", {}) is None
    assert token_maps.parked("pii") is None
    assert not token_maps.restores_reply()


def test_an_open_slot_alone_does_not_mark_the_reply_as_restored() -> None:
    token_maps: Final = _open_for("pii")
    assert token_maps.parked("pii") is None
    assert not token_maps.restores_reply()


def test_answers_for_one_request_add_up_and_opening_the_slot_again_erases_nothing() -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "pii", {"<NAME_1>": "Jane", "<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "pii", {}) is None
    token_maps.open_slot("pii")
    assert _values(token_maps, "pii") == {"<EMAIL_1>": EMAIL, "<NAME_1>": "Jane"}


@pytest.mark.parametrize("second_guardrail", ["emails", "contacts"], ids=["same_guardrail", "another_guardrail"])
def test_a_placeholder_that_would_stand_for_two_values_is_refused(second_guardrail: str) -> None:
    token_maps: Final = _open_for("emails", "contacts")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, second_guardrail, {"<EMAIL_1>": "raj.patel@example.org"}) == CONFLICTING_TOKEN_MAP
    assert _values(token_maps, "emails") == {"<EMAIL_1>": EMAIL}


@pytest.mark.parametrize(("first", "second"), [("PHONE_1", "PHONE_10"), ("PHONE_10", "PHONE_1")])
def test_a_placeholder_inside_another_guardrails_placeholder_is_refused(first: str, second: str) -> None:
    token_maps: Final = _open_for("mobile", "office")
    assert _park(token_maps, "mobile", {first: "555-0001"}) is None
    assert _park(token_maps, "office", {second: "555-0010"}) == CONFLICTING_TOKEN_MAP
    assert token_maps.parked("office") is None


def test_two_guardrails_may_return_the_same_placeholders_and_one_may_use_overlapping_ones() -> None:
    token_maps: Final = _open_for("mobile", "office")
    phones: Final = {"PHONE_1": "555-0001", "PHONE_10": "555-0010"}
    assert _park(token_maps, "mobile", phones) is None
    assert _park(token_maps, "office", phones) is None


def test_a_guardrail_may_add_a_placeholder_that_overlaps_one_of_its_own() -> None:
    token_maps: Final = _open_for("mobile")
    assert _park(token_maps, "mobile", {"PHONE_1": "555-0001"}) is None
    assert _park(token_maps, "mobile", {"PHONE_10": "555-0010"}) is None
    assert _values(token_maps, "mobile") == {"PHONE_1": "555-0001", "PHONE_10": "555-0010"}


def test_a_value_that_holds_an_earlier_guardrails_placeholder_is_kept_restored() -> None:
    token_maps: Final = _open_for("emails", "contacts")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "contacts", {"<CONTACT_1>": "Jane Doe, <EMAIL_1>"}) is None
    assert _values(token_maps, "contacts") == {"<CONTACT_1>": f"Jane Doe, {EMAIL}"}


def test_no_refusal_repeats_what_the_token_map_held() -> None:
    token_maps: Final = _open_for("pii")
    refusals: Final = (
        _park(GuardrailTokenMaps(), "pii", {"<EMAIL_1>": EMAIL}),
        _park(token_maps, "pii", {"<EMAIL_1>": 4111111111111111, "<EMAIL_2>": EMAIL}),
        _park(token_maps, "pii", {"<EMAIL_1>": EMAIL}) or _park(token_maps, "pii", {"<EMAIL_1>": "raj@example.org"}),
    )
    assert all(refusals)
    said: Final = " ".join(map(str, refusals))
    assert not any(held in said for held in (EMAIL, "4111111111111111", "raj@example.org", "<EMAIL_1>"))


def test_each_guardrail_drops_its_own_map() -> None:
    token_maps: Final = _open_for("emails", "names")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "names", {"<NAME_1>": "Jane"}) is None

    token_maps.drop("emails")

    assert _values(token_maps, "emails") == {}
    assert _values(token_maps, "names") == {"<NAME_1>": "Jane"}


def test_dropping_every_map_keeps_no_value_and_leaves_the_request_marked_as_restored() -> None:
    token_maps: Final = _open_for("emails", "unused")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None

    token_maps.drop()

    assert _values(token_maps, "emails") == {}
    assert token_maps.parked("unused") is None
    assert token_maps.restores_reply()


def test_dropping_the_maps_also_drops_them_from_a_copy_of_the_request() -> None:
    request: Final = _Request(_open_for("pii"))
    assert _park(request.guardrail_token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None
    copied: Final = copy.deepcopy(request)

    request.guardrail_token_maps.drop()

    assert _values(copied.guardrail_token_maps, "pii") == {}


@pytest.mark.parametrize("carrier", [None, object(), MappingProxyType({"guardrail_token_maps": "x"})])
def test_a_request_without_a_logging_object_has_no_slot(carrier: object) -> None:
    token_maps_of(carrier).open_slot("pii")
    assert _park(token_maps_of(carrier), "pii", {"<EMAIL_1>": EMAIL}) == UNRESTORABLE_TOKEN_MAP
