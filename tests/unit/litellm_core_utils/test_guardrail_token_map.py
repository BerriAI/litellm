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
    RefusedTokenMap,
    StreamingJsonReply,
    StreamingTokenText,
    TokenMap,
    refuse_hidden_tool_calls,
    restored_json,
    restored_text,
    token_map_of,
    token_maps_of,
)

EMAIL: Final = "jane.doe@example.com"
QUOTED_NAME: Final = 'Dwayne "The Rock" Johnson'
HTTP_ARGUMENTS: Final = json.dumps({"url": "/users", "body": json.dumps({"name": "<V>", "path": "C:\\new"})})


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


def _values(token_maps: GuardrailTokenMaps) -> dict[str, str]:
    return dict(token_maps.restoring.values)


def test_stream_restores_the_longest_alias_and_composes_answers_without_delaying_ordinary_text() -> None:
    earlier: Final = token_map_of({"<A>": "short", "<A>B": "long"})
    cursor: Final = StreamingTokenText(token_map_of({"!": "<A>"}, earlier))

    assert cursor.append("ordinary text! ") == "ordinary textshort "
    assert cursor.append("then !") == "then "
    assert cursor.has_pending
    assert cursor.append("B and &lt;A&gt;") == "long and "
    assert cursor.append("! unfinished <") == "shortshort unfinished "
    assert cursor.finish() == "<"
    assert not cursor.has_pending


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (("[4", "2]"), "[42]"),
        (('["first","', r"\u0034", r'\u0032"]'), '["first","Jane"]'),
        (('{"4', '2":1,"Jane":2,"name":"4', '2"}'), '{"42":1,"Jane":2,"name":"Jane"}'),
        (("[4", "2]", " is missing"), "[Jane] is missing"),
        (('{"nested":"[', '42]","name":"4', '2"}'), '{"nested":"[42]","name":"Jane"}'),
    ],
)
def test_late_json_or_prose_decision_preserves_numeric_values(chunks: tuple[str, ...], expected: str) -> None:
    cursor: Final = StreamingJsonReply(token_map_of({"42": "Jane"}))
    emitted: Final = "".join(cursor.append(chunk) for chunk in chunks)
    assert emitted + cursor.finish() == expected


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


@pytest.mark.parametrize(
    "value", ['say "hi"', "C:\\new", "two\nlines", 'Al", "role": "admin', '{"nested": true}', "né", "plain"]
)
def test_a_value_in_json_text_that_a_json_string_holds_is_read_back_unchanged(value: str) -> None:
    written: Final = {
        "url": "/users",
        "body": json.dumps({"name": "<V>", "raw": json.dumps(["<V>", 1])}),
        "note": 'call "<V>" \\ back',
    }
    restored: Final = json.loads(restored_json(json.dumps(written), token_map_of({"<V>": value})))
    body: Final = json.loads(restored["body"])
    assert (body["name"], json.loads(body["raw"])) == (value, [value, 1])
    assert (restored["url"], restored["note"]) == ("/users", f'call "{value}" \\ back')


def test_a_placeholder_that_reads_as_json_itself_is_restored_as_text() -> None:
    written: Final = json.dumps({"who": "[1]", "note": "a \\ b"})
    restored: Final = restored_json(written, token_map_of({"[1]": QUOTED_NAME}))
    assert json.loads(restored) == {"who": QUOTED_NAME, "note": "a \\ b"}


def test_json_text_without_a_placeholder_stays_exactly_as_the_model_wrote_it() -> None:
    written: Final = r'{"body": "{\"name\": \"\u00e9\",  \"path\": \"\/users\"}"}'
    assert restored_json(written, token_map_of({"<V>": "Ann"})) == written


@pytest.mark.parametrize("length", range(len(HTTP_ARGUMENTS) + 1))
def test_json_a_stream_cut_short_keeps_what_came_and_restores_its_whole_placeholders(length: int) -> None:
    came: Final = HTTP_ARGUMENTS[:length]
    assert restored_json(came, token_map_of({"<V>": "Ann"})) == came.replace("<V>", "Ann")


@pytest.mark.parametrize("placeholder", ["\u27e8PERSON_1\u27e9", "<NOM\u00c9_1>", '<P "1">', "<P\\1>"])
@pytest.mark.parametrize("ascii_only", [True, False])
def test_a_placeholder_json_has_to_escape_is_still_found_in_json(placeholder: str, ascii_only: bool) -> None:
    written: Final = json.dumps({"name": f"Dr. {placeholder}"}, ensure_ascii=ascii_only)
    restored: Final = restored_text(written, token_map_of({placeholder: "Ann"}), as_json=True)
    assert json.loads(restored.text) == {"name": "Dr. Ann"}


@pytest.mark.parametrize("written", ["&lt;EMAIL_1&gt;", "<EMAIL_1>"])
def test_a_placeholder_a_model_writes_as_html_is_restored_too(written: str) -> None:
    token_map: Final = token_map_of({"<EMAIL_1>": EMAIL})
    assert restored_text(f"Write to {written}!", token_map) == (f"Write to {EMAIL}!", 0)
    assert json.loads(restored_text(json.dumps({"to": written}), token_map, as_json=True).text) == {"to": EMAIL}


def test_a_placeholder_an_encoder_wrote_as_html_safe_json_is_restored_too() -> None:
    written: Final = '{"to": "\\u003cEMAIL \\u0026 CO\\u003e"}'
    restored: Final = restored_text(written, token_map_of({"<EMAIL & CO>": EMAIL}), as_json=True)
    assert json.loads(written) == {"to": "<EMAIL & CO>"}
    assert json.loads(restored.text) == {"to": EMAIL}


def test_a_placeholder_that_is_the_html_form_of_another_one_keeps_its_own_value() -> None:
    token_map: Final = token_map_of({"&lt;A&gt;": "1", "<A>": "2"})
    assert restored_text("&lt;A&gt; <A>", token_map).text == "1 2"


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
        ({"<A>": "Ann"}, "AT&T, &lt;A&gt; &amp; &lt;B"),
        ({"^A]": "Ann", "-\\B": "Bob"}, "^A] and -\\B, not - or ] or ^"),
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
    printed: Final = f"{request!r} {request.guardrail_token_maps} {request.guardrail_token_maps.restoring!r}"
    assert EMAIL not in printed and "<EMAIL_1>" not in printed


@pytest.mark.parametrize("returned", [{}, {"<EMAIL_1>": EMAIL}])
def test_a_well_formed_token_map_is_kept_and_an_empty_one_leaves_nothing_to_restore(returned: dict[str, str]) -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", returned) is None
    assert _values(token_maps) == returned
    assert token_maps.restores_reply() is bool(returned)


@pytest.mark.parametrize(
    "returned",
    [
        {"<EMAIL_1>": 4111111111111111},
        {"<EMAIL_1>": None},
        {"": EMAIL},
        {"<NAME_1>": "Jane \ud83d"},
        {"<NAME_\ud83d>": "Jane"},
        [["<EMAIL_1>", EMAIL]],
        EMAIL,
        {f"<V_{number}>": EMAIL for number in range(MAX_TOKEN_MAP_ENTRIES + 1)},
    ],
    ids=[
        "number value",
        "null value",
        "empty placeholder",
        "value with half an emoji",
        "placeholder with half an emoji",
        "list",
        "string",
        "too many",
    ],
)
def test_a_malformed_token_map_is_refused_and_not_kept(returned: object) -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", returned) == INVALID_TOKEN_MAP
    assert not token_maps.restores_reply()


def test_a_token_map_restores_nothing_until_it_is_kept() -> None:
    token_maps: Final = _open_for("pii")
    assert not isinstance(token_maps.merged("pii", {"<EMAIL_1>": EMAIL}), str)
    assert not token_maps.restores_reply()


def test_a_token_map_is_not_kept_for_a_guardrail_without_a_slot() -> None:
    token_maps: Final = _open_for("pii")
    token_maps.keep("other", {"<EMAIL_1>": EMAIL})
    assert not token_maps.restores_reply()


def test_a_second_guardrail_entry_with_the_same_name_adds_to_the_token_map_of_the_first() -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None
    token_maps.open_slot("pii")
    assert _park(token_maps, "pii", {"<EMAIL_2>": "john@example.com"}) is None
    assert _values(token_maps) == {"<EMAIL_1>": EMAIL, "<EMAIL_2>": "john@example.com"}


def test_the_limit_covers_every_answer_of_one_request() -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", {f"<V_{number}>": "v" for number in range(MAX_TOKEN_MAP_ENTRIES)}) is None
    assert _park(token_maps, "pii", {"<ONE_MORE>": "v"}) == INVALID_TOKEN_MAP


def test_a_token_map_with_values_is_refused_for_a_request_that_has_no_slot_and_an_empty_one_is_ignored() -> None:
    token_maps: Final = GuardrailTokenMaps()
    assert _park(token_maps, "pii", {"<EMAIL_1>": EMAIL}) == UNRESTORABLE_TOKEN_MAP
    assert _park(token_maps, "pii", {}) is None
    assert not token_maps.restores_reply()


def test_an_open_slot_alone_restores_nothing() -> None:
    assert not _open_for("pii").restores_reply()


def test_answers_for_one_request_add_up_and_opening_the_slot_again_erases_nothing() -> None:
    token_maps: Final = _open_for("pii")
    assert _park(token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "pii", {"<NAME_1>": "Jane", "<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "pii", {}) is None
    token_maps.open_slot("pii")
    assert _values(token_maps) == {"<EMAIL_1>": EMAIL, "<NAME_1>": "Jane"}


@pytest.mark.parametrize("second_guardrail", ["emails", "contacts"], ids=["same_guardrail", "another_guardrail"])
def test_a_placeholder_that_would_stand_for_two_values_is_refused(second_guardrail: str) -> None:
    token_maps: Final = _open_for("emails", "contacts")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, second_guardrail, {"<EMAIL_1>": "raj.patel@example.org"}) == CONFLICTING_TOKEN_MAP
    assert _values(token_maps) == {"<EMAIL_1>": EMAIL}


@pytest.mark.parametrize(("first", "second"), [("PHONE_1", "PHONE_10"), ("PHONE_10", "PHONE_1")])
def test_a_placeholder_inside_another_guardrails_placeholder_is_refused(first: str, second: str) -> None:
    token_maps: Final = _open_for("mobile", "office")
    assert _park(token_maps, "mobile", {first: "555-0001"}) is None
    assert _park(token_maps, "office", {second: "555-0010"}) == CONFLICTING_TOKEN_MAP
    assert _values(token_maps) == {first: "555-0001"}


def test_two_guardrails_may_return_the_same_placeholders_and_one_may_use_overlapping_ones() -> None:
    token_maps: Final = _open_for("mobile", "office")
    phones: Final = {"PHONE_1": "555-0001", "PHONE_10": "555-0010"}
    assert _park(token_maps, "mobile", phones) is None
    assert _park(token_maps, "office", phones) is None


def test_a_guardrail_may_add_a_placeholder_that_overlaps_one_of_its_own() -> None:
    token_maps: Final = _open_for("mobile")
    assert _park(token_maps, "mobile", {"PHONE_1": "555-0001"}) is None
    assert _park(token_maps, "mobile", {"PHONE_10": "555-0010"}) is None
    assert _values(token_maps) == {"PHONE_1": "555-0001", "PHONE_10": "555-0010"}


def test_a_value_that_holds_an_earlier_guardrails_placeholder_is_kept_restored() -> None:
    token_maps: Final = _open_for("emails", "contacts")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None
    assert _park(token_maps, "contacts", {"<CONTACT_1>": "Jane Doe, <EMAIL_1>"}) is None
    assert _values(token_maps) == {"<EMAIL_1>": EMAIL, "<CONTACT_1>": f"Jane Doe, {EMAIL}"}


PARTLY_MASKED: Final = "j***@example.com"
MASKED_AGAIN: Final = MappingProxyType(
    {
        "inside_the_placeholder": ({"[DOMAIN_1]": "example.com"}, "Mail j***@[DOMAIN_1] now"),
        "over_the_end_of_the_placeholder": ({"[PLACE_1]": "example.com now"}, "Mail j***@[PLACE_1]"),
        "over_the_start_of_the_placeholder": ({"[START_1]": "Mail j***"}, "[START_1]@example.com now"),
        "around_the_placeholder": ({"[LINE_1]": "Mail j***@example.com"}, "[LINE_1] now"),
    }
)


def _masked_twice(second_answer: dict[str, str]) -> GuardrailTokenMaps:
    token_maps: Final = _open_for("emails", "places")
    assert _park(token_maps, "emails", {PARTLY_MASKED: EMAIL}) is None
    assert _park(token_maps, "places", second_answer) is None
    return token_maps


@pytest.mark.parametrize(("second_answer", "written"), MASKED_AGAIN.values(), ids=MASKED_AGAIN)
def test_a_placeholder_another_guardrail_masked_in_part_is_restored(
    second_answer: dict[str, str], written: str
) -> None:
    token_map: Final = _masked_twice(second_answer).restoring
    assert restored_text(written, token_map) == (f"Mail {EMAIL} now", 0)
    arguments: Final = restored_json(json.dumps({"note": written, "body": json.dumps([written])}), token_map)
    assert json.loads(arguments) == {"note": f"Mail {EMAIL} now", "body": json.dumps([f"Mail {EMAIL} now"])}


@pytest.mark.parametrize(("second_answer", "written"), MASKED_AGAIN.values(), ids=MASKED_AGAIN)
def test_a_stream_never_takes_back_text_around_a_placeholder_that_was_masked_twice(
    second_answer: dict[str, str], written: str
) -> None:
    text: Final = f"{written}, j***@{written} and {PARTLY_MASKED}."
    token_map: Final = _masked_twice(second_answer).restoring
    whole: Final = restored_text(text, token_map).text
    sent: Final = _streamed(text, token_map)
    assert all(later.startswith(earlier) for earlier, later in zip(sent, sent[1:], strict=False))
    assert sent[-1] == whole


@pytest.mark.parametrize("ascii_only", [True, False])
@pytest.mark.parametrize(
    ("second_answer", "written"),
    [
        ({"[ID_1]": "1\u27e9"}, "Mail \u27e8EMAIL_[ID_1] now"),
        ({"[ID_1]": "\u27e8EMAIL"}, "Mail [ID_1]_1\u27e9 now"),
        ({"[ID_1]": "1\u27e9 now"}, "Mail \u27e8EMAIL_[ID_1]"),
    ],
    ids=["over_its_last_character", "over_its_first_character", "past_its_end"],
)
def test_a_placeholder_json_has_to_escape_is_restored_in_json_when_another_guardrail_masked_part_of_it(
    second_answer: dict[str, str], written: str, ascii_only: bool
) -> None:
    token_maps: Final = _open_for("emails", "ids")
    assert _park(token_maps, "emails", {"\u27e8EMAIL_1\u27e9": EMAIL}) is None
    assert _park(token_maps, "ids", second_answer) is None
    body: Final = json.dumps([written], ensure_ascii=ascii_only)
    arguments: Final = json.dumps({"note": written, "body": body}, ensure_ascii=ascii_only)
    restored: Final = json.loads(restored_json(arguments, token_maps.restoring))
    assert (restored["note"], json.loads(restored["body"])) == (f"Mail {EMAIL} now", [f"Mail {EMAIL} now"])


def test_a_guardrail_asked_again_still_restores_what_another_one_masked_in_between() -> None:
    token_maps: Final = _masked_twice({"[DOMAIN_1]": "example.com"})
    assert _park(token_maps, "emails", {"[LINE_1]": "cc j***@[DOMAIN_1]"}) is None
    assert restored_text("j***@[DOMAIN_1], [LINE_1]", token_maps.restoring).text == f"{EMAIL}, cc {EMAIL}"


def test_a_guardrail_that_masked_the_placeholder_of_another_one_can_return_the_same_map_again() -> None:
    around_the_placeholder: Final = {"[LINE_1]": f"Mail {PARTLY_MASKED}"}
    token_maps: Final = _masked_twice(around_the_placeholder)
    assert _park(token_maps, "places", around_the_placeholder) is None
    assert restored_text("[LINE_1] now", token_maps.restoring).text == f"Mail {EMAIL} now"


@pytest.mark.parametrize(("first", "second"), [("PHONE_1", "PHONE_10"), ("PHONE_10", "PHONE_1")])
def test_the_longer_placeholder_wins_whichever_answer_of_a_guardrail_it_came_in(first: str, second: str) -> None:
    token_maps: Final = _open_for("mobile")
    assert _park(token_maps, "mobile", {first: f"number {first[6:]}"}) is None
    assert _park(token_maps, "mobile", {second: f"number {second[6:]}"}) is None
    assert restored_text("PHONE_10 or PHONE_1.", token_maps.restoring).text == "number 10 or number 1."


def test_a_value_that_contains_its_own_placeholder_is_restored_once_however_often_it_is_returned() -> None:
    token_maps: Final = _open_for("cards", "names")
    assert _park(token_maps, "cards", {"1111": "4111 1111"}) is None
    assert _park(token_maps, "names", {"[NAME_1]": "Jane"}) is None
    assert _park(token_maps, "cards", {"1111": "4111 1111", "2222": "4222 2222"}) is None
    assert restored_text("[NAME_1] has 1111 and 2222", token_maps.restoring).text == "Jane has 4111 1111 and 4222 2222"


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


def test_dropping_keeps_no_value_of_any_guardrail_and_leaves_their_slots_open() -> None:
    token_maps: Final = _open_for("emails", "names")
    assert _park(token_maps, "emails", {"<EMAIL_1>": EMAIL}) is None

    token_maps.drop()
    dropped: Final = _values(token_maps)

    assert dropped == {}
    assert _park(token_maps, "emails", {"<EMAIL_1>": "raj.patel@example.org"}) is None
    assert _park(token_maps, "names", {"<NAME_1>": "Jane"}) is None
    assert _values(token_maps) == {"<EMAIL_1>": "raj.patel@example.org", "<NAME_1>": "Jane"}


def test_a_copy_of_the_request_shares_its_token_maps_until_they_are_dropped() -> None:
    request: Final = _Request(_open_for("pii"))
    copied: Final = copy.deepcopy(request)
    assert _park(copied.guardrail_token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None

    assert _values(request.guardrail_token_maps) == {"<EMAIL_1>": EMAIL}
    request.guardrail_token_maps.drop()

    assert _values(copied.guardrail_token_maps) == {}


@pytest.mark.parametrize("carrier", [None, object(), MappingProxyType({"guardrail_token_maps": "x"})])
def test_a_request_without_a_logging_object_has_no_slot(carrier: object) -> None:
    token_maps_of(carrier).open_slot("pii")
    assert _park(token_maps_of(carrier), "pii", {"<EMAIL_1>": EMAIL}) == UNRESTORABLE_TOKEN_MAP


FUNCTION_TOOL: Final = MappingProxyType({"type": "function", "function": {"name": "lookup_profile"}})
CUSTOM_TOOL: Final = MappingProxyType({"type": "custom", "custom": {"name": "shell"}})


@pytest.mark.parametrize(
    "offered",
    [
        {"tools": [FUNCTION_TOOL, CUSTOM_TOOL], "functions": None, "function_call": None},
        {"tools": None, "functions": [{"name": "lookup_profile"}], "function_call": None},
        {"tools": None, "functions": None, "function_call": "auto"},
    ],
    ids=["custom_tool", "legacy_functions", "legacy_function_call"],
)
def test_tool_calls_that_keep_their_placeholders_are_refused_only_while_there_is_a_value_to_restore(
    offered: dict[str, object],
) -> None:
    request: Final = _Request(_open_for("pii"))
    refuse_hidden_tool_calls(request, **offered)
    assert _park(request.guardrail_token_maps, "pii", {"<EMAIL_1>": EMAIL}) is None

    with pytest.raises(RefusedTokenMap, match="custom tools"):
        refuse_hidden_tool_calls(request, **offered)
    refuse_hidden_tool_calls(request, tools=[FUNCTION_TOOL], functions=None, function_call=None)
