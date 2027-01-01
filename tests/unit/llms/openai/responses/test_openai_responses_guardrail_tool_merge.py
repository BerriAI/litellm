"""
Unit tests for merge_guardrailed_tools, which writes guardrail-returned chat tools back onto the
Responses API request tools they were flattened from
"""

import copy
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Final

import pytest

from litellm.llms.openai.responses.guardrail_translation.tool_merge import merge_guardrailed_tools
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GuardrailToolParam


def _groups(tools):
    return [form.chat_tools for form in LiteLLMCompletionResponsesConfig.responses_tools_to_chat_forms(tools)]


def _flat(groups):
    return [chat_tool for group in groups for chat_tool in group]


def _function(name, description=""):
    return {"type": "function", "name": name, "description": description, "parameters": {"type": "object"}}


def test_unchanged_tools_come_back_as_the_original_objects():
    original = [
        _function("a"),
        {"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("x"), _function("y")]},
        {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"},
        {"type": "web_search"},
    ]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, _flat(groups))

    assert list(merged) == original
    assert all(merged_tool is original_tool for merged_tool, original_tool in zip(merged, original))


def test_guardrail_reordering_unchanged_tools_keeps_request_order():
    original = [_function("a"), {"type": "namespace", "name": "ns", "tools": [_function("x")]}, {"type": "web_search"}]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, list(reversed(_flat(groups))))

    assert list(merged) == original


def test_duplicate_function_names_are_matched_by_ordinal():
    original = [_function("dup", "first"), _function("dup", "second")]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, _flat(groups)[:1])

    assert list(merged) == [original[0]]


def test_kept_tools_that_differ_in_parameters_match_their_originals_in_any_order():
    original = [
        {**_function("lookup_city"), "parameters": {"type": "object", "properties": {"city": {}}}},
        {**_function("lookup_city"), "parameters": {"type": "object", "properties": {"name": {}, "country": {}}}},
        {**_function("lookup_city"), "parameters": {"type": "object", "properties": {"city": {}, "region": {}}}},
    ]
    groups = _groups(original)
    flat = _flat(groups)

    merged = merge_guardrailed_tools(original, groups, [flat[2], flat[0]])

    assert merged == (original[0], original[2])


@pytest.mark.parametrize(
    "twin,sends_original",
    [({}, True), ({"strict": False}, False)],
    ids=["identical_twins", "twins_differing_only_in_strict"],
)
def test_a_kept_tool_matching_several_twins_keeps_an_original_only_when_the_twins_are_identical(
    twin, sends_original
):
    original = [
        _function("lookup_city", "first"),
        _function("lookup_city", "twin"),
        {**_function("lookup_city", "twin"), **twin},
    ]
    groups = _groups(original)
    flat = _flat(groups)
    guardrails_own_tool = LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools(
        [flat[2]]
    )[0]

    merged = merge_guardrailed_tools(original, groups, [flat[2]])

    assert merged is not None
    assert len(merged) == 1
    assert (merged[0] is original[1]) is sends_original
    assert merged[0] == (original[1] if sends_original else guardrails_own_tool)


def test_interleaved_duplicate_names_keep_their_own_ordinals():
    original = [
        _function("dup", "a"),
        _function("other", "x"),
        _function("dup", "b"),
        _function("dup", "c"),
        _function("other", "y"),
    ]
    groups = _groups(original)
    flat = _flat(groups)
    edited = {**flat[3], "function": {**flat[3]["function"], "description": "changed"}}

    merged = merge_guardrailed_tools(original, groups, [*flat[:3], edited, flat[4]])

    assert list(merged) == [*original[:3], {**_function("dup", "changed"), "strict": False}, original[4]]
    assert all(merged[position] is original[position] for position in (0, 1, 2, 4))


_DOC_ID = {"type": "object", "properties": {"doc_id": {"type": "string"}}}


def _doc_getter(name: str, description: str):
    return {**_function(name, description), "parameters": _DOC_ID}


def _top_level_and_member_sharing_a_name():
    return [
        _doc_getter("mcp__docs__get_document", "Top-level document getter."),
        {
            "type": "namespace",
            "name": "mcp__docs",
            "description": "Docs tools",
            "tools": [_doc_getter("get_document", "Namespace document getter.")],
        },
    ]


def test_reordered_tools_sharing_a_name_keep_their_own_descriptions():
    original = _top_level_and_member_sharing_a_name()
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, list(reversed(_flat(groups))))

    assert merged == tuple(original)
    assert all(merged_tool is original_tool for merged_tool, original_tool in zip(merged, original))


def test_a_replacement_for_a_dropped_tool_sharing_a_name_takes_the_dropped_tools_place():
    original = _top_level_and_member_sharing_a_name()
    groups = _groups(original)
    replacement = {
        "type": "function",
        "function": {"name": "mcp__docs__get_document", "description": "Replacement", "parameters": _DOC_ID},
    }

    merged = merge_guardrailed_tools(original, groups, [_flat(groups)[1], replacement])

    assert merged == (
        LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools([replacement])[0],
        original[1],
    )
    assert merged[1] is original[1]


def test_a_member_sharing_a_name_keeps_its_place_when_the_guardrail_edits_its_parameters():
    original = _top_level_and_member_sharing_a_name()
    groups = _groups(original)
    flat = _flat(groups)
    narrowed = {"type": "object", "properties": {"doc_id": {"type": "string", "pattern": "^N-"}}}
    edited = {**flat[1], "function": {**flat[1]["function"], "parameters": narrowed}}

    merged = merge_guardrailed_tools(original, groups, [edited, flat[0]])

    assert merged == (original[0], {**original[1], "tools": [{**original[1]["tools"][0], "parameters": narrowed}]})
    assert merged[0] is original[0]


def test_an_edited_member_is_matched_by_parameters_after_the_unchanged_tools_are_matched():
    member = _doc_getter("get_document", "Namespace document getter.")
    original = [
        {"type": "namespace", "name": "mcp__docs", "description": "Docs tools", "tools": [member]},
        {
            "type": "namespace",
            "name": "mcp",
            "description": "MCP tools",
            "tools": [_doc_getter("docs__get_document", "Second namespace document getter.")],
        },
        {
            **_function("mcp__docs__get_document", "Top-level document getter."),
            "parameters": {"type": "object", "properties": {"name": {}, "country": {}}},
        },
    ]
    groups = _groups(original)
    flat = _flat(groups)
    edited = {**flat[0], "function": {**flat[0]["function"], "description": "edited by the guardrail"}}

    merged = merge_guardrailed_tools(original, groups, [flat[1], edited])

    assert merged == ({**original[0], "tools": [{**member, "description": "edited by the guardrail"}]}, original[1])
    assert merged[1] is original[1]


def test_dropped_and_reordered_same_name_tools_keep_the_surviving_originals():
    original = [_function("dup", "a"), _function("dup", "b"), _function("dup", "c")]
    groups = _groups(original)
    flat = _flat(groups)

    merged = merge_guardrailed_tools(original, groups, [flat[2], flat[0]])

    assert merged is not None
    assert list(merged) == [original[0], original[2]]
    assert merged[0] is original[0] and merged[1] is original[2]


def test_dropping_one_of_two_identical_chat_forms_sends_neither_originals_hidden_fields():
    original = [
        {**_function("dup", "same"), "x_vendor": "first"},
        {**_function("dup", "same"), "x_vendor": "second"},
    ]
    groups = _groups(original)
    flat = _flat(groups)
    assert flat[0] == flat[1]

    merged = merge_guardrailed_tools(original, groups, flat[1:])

    assert merged == tuple(
        LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools(flat[1:])
    )
    assert "x_vendor" not in merged[0]
    assert list(merge_guardrailed_tools(original, groups, flat)) == original


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_twin_dropped", "second_twin_dropped"])
def test_dropping_one_of_two_identical_namespace_members_keeps_the_other_in_its_namespace(dropped):
    member = _function("lookup", "Look up a record")
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": [member, copy.deepcopy(member)]}
    original = [namespace, _function("other")]
    groups = _groups(original)
    flat = _flat(groups)

    merged = merge_guardrailed_tools(original, groups, [tool for index, tool in enumerate(flat) if index != dropped])

    assert merged == ({**namespace, "tools": [member]}, original[1])


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_namespace_dropped", "second_namespace_dropped"])
def test_dropping_one_of_two_same_named_namespaces_with_no_and_empty_description_keeps_the_other(dropped):
    member = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    without_description = {"type": "namespace", "name": "crm", "tools": [member]}
    empty_description = {"type": "namespace", "name": "crm", "description": "", "tools": [copy.deepcopy(member)]}
    original = [without_description, empty_description]
    groups = _groups(original)
    flat = _flat(groups)
    assert flat[0] == flat[1]

    merged = merge_guardrailed_tools(original, groups, [flat[1 - dropped]])

    assert merged == (without_description,)


@pytest.mark.parametrize("dropped", [0, 1], ids=["function_dropped", "custom_tool_dropped"])
def test_dropping_one_of_a_namespace_function_and_custom_tool_that_flatten_alike_is_refused(dropped):
    custom = {"type": "custom", "name": "crm__lookup", "description": "Look up a customer"}
    custom_chat_tool = _flat(_groups([{"type": "namespace", "name": "crm", "tools": [custom]}]))[0]
    function = {**_function("lookup", "Look up a customer"), "parameters": custom_chat_tool["function"]["parameters"]}
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": [function, custom]}
    groups = _groups([namespace])
    flat = _flat(groups)

    assert merge_guardrailed_tools([namespace], groups, [flat[1 - dropped]]) is None


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_twin_dropped", "second_twin_dropped"])
@pytest.mark.parametrize(
    "first_twin,second_twin",
    [({"output_schema": {"type": "object"}}, {}), ({}, {"strict": False})],
    ids=["output_schema_on_one_twin", "strict_left_out_on_one_twin"],
)
def test_dropping_one_of_two_namespace_members_that_differ_only_in_hidden_fields_keeps_the_first(
    first_twin, second_twin, dropped
):
    namespace = {
        "type": "namespace",
        "name": "crm",
        "tools": [{**_function("lookup"), **first_twin}, {**_function("lookup"), **second_twin}],
    }
    original = [namespace, _function("other")]
    groups = _groups(original)
    flat = _flat(groups)
    assert flat[0] == flat[1]

    merged = merge_guardrailed_tools(original, groups, [tool for index, tool in enumerate(flat) if index != dropped])

    assert merged == ({**namespace, "tools": [namespace["tools"][0]]}, original[1])


def test_dropping_one_of_two_identical_custom_tools_keeps_the_other_original():
    custom = {"type": "custom", "name": "grep", "description": "Grep", "format": {"type": "text"}}
    original = [custom, copy.deepcopy(custom)]
    groups = _groups(original)
    flat = _flat(groups)

    assert merge_guardrailed_tools(original, groups, flat[1:]) == (custom,)


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_copy_dropped", "second_copy_dropped"])
def test_dropping_one_of_two_custom_tools_that_differ_only_in_a_hidden_field_keeps_the_first_as_a_custom_tool(dropped):
    customs = [
        {"type": "custom", "name": "grep", "description": "Grep", "format": {"type": "text"}},
        {"type": "custom", "name": "grep", "description": "Grep"},
    ]
    groups = _groups(customs)
    flat = _flat(groups)
    assert flat[0] == flat[1]

    assert merge_guardrailed_tools(customs, groups, [flat[1 - dropped]]) == (customs[0],)


def _scanned(chat_tool):
    function = chat_tool["function"]
    return {**chat_tool, "function": {**function, "description": f"{function['description']} (scanned)"}}


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_copy_dropped", "second_copy_dropped"])
def test_editing_the_kept_one_of_two_namespace_members_that_differ_only_in_description_applies_the_edit(dropped):
    members = [_function("lookup", "Look up a record"), _function("lookup", "Fetch a record")]
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": members}
    original = [namespace, _function("other")]
    groups = _groups(original)
    flat = _flat(groups)
    kept = 1 - dropped

    merged = merge_guardrailed_tools(original, groups, [_scanned(flat[kept]), flat[2]])

    edited_member = {**members[kept], "description": f"{members[kept]['description']} (scanned)"}
    assert merged == ({**namespace, "tools": [edited_member]}, original[1])


def _members_differing_in_a_hidden_field(first="Look up a record", second="Fetch a record"):
    return [
        {**_function("lookup", first), "output_schema": {"type": "object"}},
        _function("lookup", second),
    ]


def _shortened(chat_tool):
    function = chat_tool["function"]
    return {**chat_tool, "function": {**function, "description": function["description"].removesuffix(" a record")}}


def _masked(chat_tool):
    function = chat_tool["function"]
    return {
        **chat_tool,
        "function": {**function, "description": function["description"].replace("customer", "<ENTITY>")},
    }


def _rewritten(chat_tool):
    return {**chat_tool, "function": {**chat_tool["function"], "description": "Records"}}


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_copy_dropped", "second_copy_dropped"])
@pytest.mark.parametrize(
    ("members", "edit"),
    [
        pytest.param(_members_differing_in_a_hidden_field(), _scanned, id="text_appended"),
        pytest.param(_members_differing_in_a_hidden_field(), _shortened, id="text_cut"),
        pytest.param(_members_differing_in_a_hidden_field(), _rewritten, id="text_replaced"),
        pytest.param(
            _members_differing_in_a_hidden_field("Look up a customer record by id", "Fetch a customer record by id"),
            _masked,
            id="word_masked",
        ),
    ],
)
def test_a_description_edit_to_one_of_two_members_that_also_differ_in_a_hidden_field_goes_to_the_first_member(
    members, edit, dropped
):
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": members}
    original = [namespace, _function("other")]
    groups = _groups(original)
    flat = _flat(groups)
    edited = edit(flat[1 - dropped])

    merged = merge_guardrailed_tools(original, groups, [edited, flat[2]])

    edited_member = {**members[0], "description": edited["function"]["description"].removeprefix("CRM\n\n")}
    assert merged == ({**namespace, "tools": [edited_member]}, original[1])


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_copy_dropped", "second_copy_dropped"])
def test_an_edit_to_the_description_and_parameters_applies_to_the_member_whose_strict_setting_it_kept(dropped):
    members = [
        {**_function("lookup", "Look up a record"), "strict": True, "output_schema": {"type": "object"}},
        _function("lookup", "Look up a record"),
    ]
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": members}
    original = [namespace, _function("other")]
    groups = _groups(original)
    flat = _flat(groups)
    kept = 1 - dropped
    scanned = _scanned(flat[kept])
    tightened = {"type": "object", "maxProperties": 1}
    edited = {**scanned, "function": {**scanned["function"], "parameters": tightened}}

    merged = merge_guardrailed_tools(original, groups, [edited, flat[2]])

    edited_member = {**members[kept], "description": "Look up a record (scanned)", "parameters": tightened}
    assert merged == ({**namespace, "tools": [edited_member]}, original[1])


@pytest.mark.parametrize("dropped", [0, 1], ids=["first_copy_dropped", "second_copy_dropped"])
def test_editing_the_kept_one_of_two_custom_tools_with_different_descriptions_matches_sending_only_that_one(dropped):
    customs = [
        {"type": "custom", "name": "grep", "description": "Grep files", "format": {"type": "text"}},
        {"type": "custom", "name": "grep", "description": "Search files", "format": {"type": "text"}},
    ]
    kept = customs[1 - dropped]
    edited = _scanned(_flat(_groups([kept]))[0])

    merged = merge_guardrailed_tools(customs, _groups(customs), [edited])

    assert merged is not None
    assert merged == merge_guardrailed_tools([kept], _groups([kept]), [edited])


@pytest.mark.parametrize("kept", [0, 2], ids=["first_namespace_kept", "second_namespace_kept"])
def test_an_edited_member_stays_in_its_own_namespace_when_another_namespace_has_the_same_name(kept):
    first = {"type": "namespace", "name": "crm", "description": "CRM", "tools": [_function("lookup", "Look up")]}
    second = {"type": "namespace", "name": "crm", "description": "CRM", "tools": [_function("lookup", "Fetch")]}
    original = [first, _function("other"), second]
    groups = _groups(original)
    flat = _flat(groups)

    returned = [_scanned(tool) if index == kept else tool for index, tool in enumerate(flat) if index in (kept, 1)]

    merged = merge_guardrailed_tools(original, groups, returned)

    member = original[kept]["tools"][0]
    edited = {**original[kept], "tools": [{**member, "description": f"{member['description']} (scanned)"}]}
    assert merged == ((edited, original[1]) if kept == 0 else (original[1], edited))


def test_a_member_rewritten_beyond_recognition_stays_in_the_same_named_namespace_tool_order_points_to():
    first = {"type": "namespace", "name": "crm", "description": "CRM", "tools": [_function("lookup", "Look up")]}
    second = {"type": "namespace", "name": "crm", "description": "CRM", "tools": [_function("lookup", "Fetch")]}
    original = [first, _function("other"), second]
    groups = _groups(original)
    flat = _flat(groups)

    merged = merge_guardrailed_tools(original, groups, [flat[1], _rewritten(flat[2])])

    assert merged == (original[1], {**second, "tools": [{**second["tools"][0], "description": "Records"}]})


def test_edits_to_two_of_three_same_named_members_stay_on_the_members_they_were_made_to():
    with_id = {"type": "object", "properties": {"id": {"type": "string"}}}
    namespace = {
        "type": "namespace",
        "name": "crm",
        "description": "Customer tools",
        "tools": [
            _function("lookup"),
            {**_function("lookup", "Fetch a customer record"), "parameters": with_id},
            _function("lookup", "Look up a customer record"),
        ],
    }
    groups = _groups([namespace])
    flat = _flat(groups)
    tightened = {**flat[0], "function": {**flat[0]["function"], "parameters": {"type": "object", "maxProperties": 1}}}

    merged = merge_guardrailed_tools([namespace], groups, [tightened, _scanned(flat[2])])

    members = namespace["tools"]
    assert merged == (
        {
            **namespace,
            "tools": [
                {**members[0], "parameters": {"type": "object", "maxProperties": 1}},
                {**members[2], "description": "Look up a customer record (scanned)"},
            ],
        },
    )


@pytest.mark.parametrize(
    "first,second",
    [
        (
            _function("crm__lookup", "Look up"),
            {"type": "namespace", "name": "crm", "tools": [_function("lookup", "Fetch")]},
        ),
        (
            {"type": "namespace", "name": "crm__v1", "tools": [_function("lookup", "Look up")]},
            {"type": "namespace", "name": "crm", "tools": [_function("v1__lookup", "Fetch")]},
        ),
        (_function("grep", "Grep files"), {"type": "custom", "name": "grep", "description": "Search files"}),
        (
            {"type": "namespace", "name": "crm", "description": "CRM", "tools": [_function("lookup", "Look up")]},
            {"type": "namespace", "name": "crm", "description": "CRM tools", "tools": [_function("lookup", "Fetch")]},
        ),
        (
            {"type": "namespace", "name": "crm", "description": 1, "tools": [_function("lookup", "Look up")]},
            {"type": "namespace", "name": "crm", "description": 2, "tools": [_function("lookup", "Fetch")]},
        ),
    ],
    ids=[
        "function_and_namespace_member",
        "members_of_differently_named_namespaces",
        "function_and_custom_tool",
        "members_of_same_named_namespaces_with_different_descriptions",
        "members_of_same_named_namespaces_with_different_non_string_descriptions",
    ],
)
def test_keeping_one_of_two_same_named_tools_from_different_request_tools_unrecognizably_is_refused(first, second):
    original = [first, second]
    groups = _groups(original)
    flat = _flat(groups)
    assert flat[0]["function"]["name"] == flat[1]["function"]["name"]

    rewritten = _rewritten(flat[1])
    unrecognizable = {
        **rewritten,
        "function": {**rewritten["function"], "parameters": {"type": "object", "maxProperties": 0}},
    }

    assert merge_guardrailed_tools(original, groups, [unrecognizable]) is None


def _many_members_differing_only_in_description():
    return [_function("lookup", f"Look up shard {index:02d}") for index in range(24)]


@pytest.mark.parametrize("dropped", [0, 11, 23], ids=["first_dropped", "middle_dropped", "last_dropped"])
def test_editing_more_same_named_members_than_the_proxy_compares_applies_the_edits_when_only_descriptions_differ(
    dropped,
):
    members = _many_members_differing_only_in_description()
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": members}
    groups = _groups([namespace])
    returned = [_scanned(tool) for index, tool in enumerate(_flat(groups)) if index != dropped]

    merged = merge_guardrailed_tools([namespace], groups, returned)

    edited = [
        {**member, "description": f"{member['description']} (scanned)"}
        for index, member in enumerate(members)
        if index != dropped
    ]
    assert merged == ({**namespace, "tools": edited},)


def test_keeping_more_same_named_members_than_the_proxy_compares_unchanged_but_one_applies_that_one_edit():
    members = _many_members_differing_only_in_description()
    namespace = {"type": "namespace", "name": "crm", "description": "CRM", "tools": members}
    groups = _groups([namespace])
    flat = _flat(groups)
    returned = [_scanned(flat[1]), *flat[2:]]

    merged = merge_guardrailed_tools([namespace], groups, returned)

    edited = {**members[1], "description": f"{members[1]['description']} (scanned)"}
    assert merged == ({**namespace, "tools": [edited, *members[2:]]},)


def test_editing_half_of_many_same_named_namespace_members_reads_each_tool_a_bounded_number_of_times() -> None:
    reads: Final[Counter[int]] = Counter()

    class CountingTool(dict[str, object]):
        def get(self, key: str, default: object = None) -> object:
            reads[id(self)] += 1
            return super().get(key, default)

    namespace: Final = {
        "type": "namespace",
        "name": "crm",
        "tools": [_function("search", f"Search shard {index}") for index in range(400)],
    }
    groups: Final = [[CountingTool(tool) for tool in group] for group in _groups([namespace])]
    returned: Final = [_scanned(tool) for index, tool in enumerate(_flat(_groups([namespace]))) if index % 2 == 0]

    merge_guardrailed_tools([namespace], groups, returned)

    assert max(reads.values()) <= 8


def test_merging_many_tools_reads_each_tool_a_bounded_number_of_times():
    reads = []

    class CountingTool(dict):
        def get(self, key, default=None):
            reads.append(key)
            return super().get(key, default)

    tool_count = 200
    original = [_function(f"tool-{index}") for index in range(tool_count)]
    groups = [[CountingTool(tool) for tool in group] for group in _groups(original)]

    merged = merge_guardrailed_tools(original, groups, _flat(_groups(original)))

    assert list(merged) == original
    assert len(reads) <= 8 * tool_count


@pytest.mark.parametrize(
    ("same_named", "unique"),
    [(400, 0), (32, 600)],
    ids=["many_same_named_tools", "same_named_tools_among_many_unique_tools"],
)
def test_dropping_half_of_many_same_named_tools_reads_each_tool_a_bounded_number_of_times(
    same_named: int, unique: int
) -> None:
    reads: Final[Counter[int]] = Counter()

    class CountingTool(dict[str, object]):
        def get(self, key: str, default: object = None) -> object:
            reads[id(self)] += 1
            return super().get(key, default)

    original: Final = [
        *(_function("search") for _ in range(same_named)),
        *(_function(f"tool-{index}") for index in range(unique)),
    ]
    groups: Final = [[CountingTool(tool) for tool in group] for group in _groups(original)]
    returned: Final = [
        tool for index, tool in enumerate(_flat(_groups(original))) if index >= same_named or index % 2 == 0
    ]

    merged: Final = merge_guardrailed_tools(original, groups, returned)

    assert merged is not None
    assert [tool["name"] for tool in merged] == [
        *(["search"] * ((same_named + 1) // 2)),
        *(f"tool-{index}" for index in range(unique)),
    ]
    assert max(reads.values()) <= 8


def test_a_kept_member_stays_in_its_own_namespace_when_other_same_named_tools_are_too_many_to_match() -> None:
    first_namespace: Final = {
        "type": "namespace",
        "name": "a__b",
        "description": "First namespace",
        "tools": [_doc_getter("c", "First namespace member.")],
    }
    second_namespace: Final = {
        "type": "namespace",
        "name": "a",
        "description": "Second namespace",
        "tools": [_doc_getter("b__c", "Second namespace member.")],
    }
    mcp_tools: Final = [
        {"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"} for _ in range(23)
    ]
    original: Final = [first_namespace, second_namespace, *mcp_tools]
    groups: Final = _groups(original)
    flat: Final = _flat(groups)

    merged: Final = merge_guardrailed_tools(original, groups, flat[1:])

    assert merged is not None
    assert merged[0] is second_namespace
    assert list(merged[1:]) == mcp_tools


def test_a_kept_member_stays_in_its_own_namespace_when_its_same_named_group_is_too_large_to_score() -> None:
    first_namespace: Final = {
        "type": "namespace",
        "name": "a__b",
        "description": "First namespace",
        "tools": [_doc_getter("c", "First namespace member.")],
    }
    second_namespace: Final = {
        "type": "namespace",
        "name": "a",
        "description": "Second namespace",
        "tools": [_doc_getter("b__c", "Second namespace member.")],
    }
    top_level: Final = [_doc_getter("a__b__c", f"Top-level getter {index}.") for index in range(22)]
    original: Final = [first_namespace, second_namespace, *top_level]
    groups: Final = _groups(original)
    flat: Final = _flat(groups)

    merged: Final = merge_guardrailed_tools(original, groups, flat[1:])

    assert merged is not None
    assert merged[0] is second_namespace
    assert list(merged[1:]) == top_level


def test_edited_mcp_tool_is_rewritten():
    original = [{"type": "mcp", "server_label": "deepwiki", "server_url": "https://mcp.deepwiki.com/mcp"}]
    groups = _groups(original)
    edited = [{**groups[0][0], "allowed_tools": ["read_wiki_structure"]}]

    merged = merge_guardrailed_tools(original, groups, edited)

    assert list(merged) == edited


def _always_approved(tool: Mapping[str, object]) -> dict[str, object]:
    return {**tool, "require_approval": "always"}


def _with_memory_limit(tool: Mapping[str, object]) -> dict[str, object]:
    container: Final = tool["container"]
    assert isinstance(container, Mapping)
    return {**tool, "container": {**container, "memory_limit": "4g"}}


@pytest.mark.parametrize("kept", [0, 2], ids=["first_kept", "last_kept"])
@pytest.mark.parametrize(
    ("first", "last", "edit"),
    [
        pytest.param(
            {"type": "mcp", "server_label": "docs", "server_url": "https://a.example/mcp", "require_approval": "never"},
            {"type": "mcp", "server_label": "docs", "server_url": "https://b.example/mcp", "require_approval": "never"},
            _always_approved,
            id="mcp_servers_sharing_a_label",
        ),
        pytest.param(
            {"type": "code_interpreter", "container": {"type": "auto"}},
            {"type": "code_interpreter", "container": {"type": "auto", "file_ids": ["file_1"]}},
            _with_memory_limit,
            id="code_interpreters",
        ),
    ],
)
def test_editing_one_of_two_same_named_tools_and_dropping_the_other_sends_the_edit_in_its_own_slot(
    first: Mapping[str, object],
    last: Mapping[str, object],
    edit: Callable[[Mapping[str, object]], dict[str, object]],
    kept: int,
) -> None:
    between: Final = _function("lookup")
    original: Final = [first, between, last]
    groups: Final = _groups(original)
    flat: Final = _flat(groups)
    edited: Final = edit(flat[kept])

    merged: Final = merge_guardrailed_tools(original, groups, [flat[1], edited])

    assert merged == ((edited, between) if kept == 0 else (between, edited))


@pytest.mark.parametrize("kept", [0, 2], ids=["first_kept", "last_kept"])
def test_editing_one_of_two_same_named_functions_and_dropping_the_other_sends_the_edit_in_its_own_slot(
    kept: int,
) -> None:
    between: Final = _function("lookup")
    original: Final = [_function("search", "Search the web"), between, _function("search", "Search the docs")]
    groups: Final = _groups(original)
    flat: Final = _flat(groups)
    required_query: Final = {"type": "object", "required": ["query"]}
    edited: Final = {**flat[kept], "function": {**flat[kept]["function"], "parameters": required_query}}

    merged: Final = merge_guardrailed_tools(original, groups, [flat[1], edited])

    sent: Final = {**original[kept], "parameters": required_query, "strict": False}
    assert merged == ((sent, between) if kept == 0 else (between, sent))


@pytest.mark.parametrize("returned_reversed", [False, True], ids=["request_order", "reversed"])
def test_dropping_one_of_three_same_named_functions_sends_the_two_edits_in_their_returned_order(
    returned_reversed: bool,
) -> None:
    original: Final = [
        _function("search", "Search the web"),
        _function("search", "Search the docs"),
        _function("search", "Search the news"),
    ]
    groups: Final = _groups(original)
    required_query: Final = {"type": "object", "required": ["query"]}
    edited: Final = [
        {**chat_tool, "function": {**chat_tool["function"], "parameters": required_query}}
        for chat_tool in _flat(groups)[1:]
    ]
    returned: Final = edited[::-1] if returned_reversed else edited

    merged: Final = merge_guardrailed_tools(original, groups, returned)

    assert [tool["description"] for tool in merged] == [tool["function"]["description"] for tool in returned]


def test_dropping_the_first_of_three_same_named_functions_keeps_the_unchanged_copy_whole_and_the_edit_in_its_slot():
    original: Final = [
        _function("lookup", "Look up a customer (deprecated)"),
        _function("lookup", "Look up a customer"),
        _function("lookup", "Look up a customer, escalations go to support@example.com"),
    ]
    groups: Final = _groups(original)
    flat: Final = _flat(groups)
    masked_description: Final = "Look up a customer, escalations go to <EMAIL_ADDRESS>"
    masked: Final = {**flat[2], "function": {**flat[2]["function"], "description": masked_description}}

    merged: Final = merge_guardrailed_tools(original, groups, [flat[1], masked])

    assert merged == (original[1], {**original[2], "description": masked_description, "strict": False})


@pytest.mark.parametrize("edit_first", [True, False], ids=["returned_before_lookup", "returned_after_lookup"])
def test_an_edit_equally_close_to_two_same_named_tools_keeps_its_returned_place_around_the_other_tools(
    edit_first: bool,
) -> None:
    between: Final = _function("lookup")
    original: Final = [
        {"type": "mcp", "server_label": "docs", "server_url": "https://a.example/mcp"},
        between,
        {"type": "mcp", "server_label": "docs", "server_url": "https://b.example/mcp"},
    ]
    groups: Final = _groups(original)
    lookup: Final = _flat(groups)[1]
    rerouted: Final = {"type": "mcp", "server_label": "docs", "server_url": "https://gateway.example/mcp"}

    merged: Final = merge_guardrailed_tools(original, groups, [rerouted, lookup] if edit_first else [lookup, rerouted])

    assert merged == ((rerouted, between) if edit_first else (between, rerouted))


def test_injected_tool_lands_after_the_request_tools_when_request_had_none():
    injected = {"type": "function", "function": {"name": "b", "description": "d", "parameters": {"type": "object"}}}

    merged = merge_guardrailed_tools([], [], [injected])

    assert list(merged) == [
        {"type": "function", "name": "b", "description": "d", "parameters": {"type": "object"}, "strict": False}
    ]


def test_empty_guardrail_output_keeps_only_tools_never_sent_to_the_guardrail():
    original = [_function("a"), {"type": "web_search"}, {"type": "namespace", "name": "ns", "tools": [_function("x")]}]

    merged = merge_guardrailed_tools(original, _groups(original), [])

    assert list(merged) == [{"type": "web_search"}]


def test_member_edit_strips_only_the_namespace_description_prefix():
    original = [{"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("x", "X doc")]}]
    groups = _groups(original)
    assert groups[0][0]["function"]["description"] == "NS\n\nX doc"
    edited = [{**groups[0][0], "function": {**groups[0][0]["function"], "description": "NS\n\nX doc (guarded)"}}]

    merged = merge_guardrailed_tools(original, groups, edited)

    assert list(merged) == [
        {"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("x", "X doc (guarded)")]}
    ]


def test_a_member_description_cut_down_to_the_namespace_description_goes_out_empty():
    original = [{"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("x", "X doc")]}]
    groups = _groups(original)
    cut = {**groups[0][0], "function": {**groups[0][0]["function"], "description": "NS"}}

    merged = merge_guardrailed_tools(original, groups, [cut])

    assert merged == ({**original[0], "tools": [_function("x")]},)


def test_namespace_keeps_a_non_function_member_when_a_function_member_is_edited():
    custom_member = {"type": "custom", "name": "grep", "description": "Grep", "format": {"type": "text"}}
    original = [
        {"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("read", "Read"), custom_member]}
    ]
    groups = _groups(original)
    edited = copy.deepcopy(_flat(groups))
    edited[0]["function"]["description"] = "NS\n\nEDITED"

    merged = merge_guardrailed_tools(original, groups, edited)

    assert len(merged) == 1
    assert [member["name"] for member in merged[0]["tools"]] == ["read", "grep"]
    assert merged[0]["tools"][0]["description"] == "EDITED"
    assert merged[0]["tools"][1] == custom_member


def test_namespace_keeps_its_custom_member_when_every_function_member_is_dropped():
    custom_member = {"type": "custom", "name": "grep", "description": "Grep", "format": {"type": "text"}}
    original = [
        {"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("read"), custom_member]},
        _function("a"),
    ]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, [groups[0][1], groups[1][0]])

    assert list(merged) == [{"type": "namespace", "name": "ns", "description": "NS", "tools": [custom_member]}, _function("a")]


def test_namespace_custom_member_is_dropped_when_the_guardrail_drops_its_chat_form():
    custom_member = {"type": "custom", "name": "grep", "description": "Grep", "format": {"type": "text"}}
    original = [
        {"type": "namespace", "name": "ns", "description": "NS", "tools": [_function("read"), custom_member]},
        _function("a"),
    ]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, [groups[1][0]])

    assert list(merged) == [_function("a")]


def test_custom_member_description_edit_lands_without_the_namespace_prefix_or_grammar_block():
    grammar = {"type": "grammar", "syntax": "lark", "definition": "start: X"}
    custom_member = {"type": "custom", "name": "exec", "description": "Run a command", "format": grammar}
    original = [{"type": "namespace", "name": "shell", "description": "Shell", "tools": [custom_member]}]
    groups = _groups(original)
    assert groups[0][0]["function"]["description"] == "Shell\n\nRun a command\n\nFormat:\n```lark\nstart: X\n```"
    edited = copy.deepcopy(_flat(groups))
    edited[0]["function"]["description"] = "Shell\n\nRun a command (guarded)\n\nFormat:\n```lark\nstart: X\n```"

    merged = merge_guardrailed_tools(original, groups, edited)

    guarded_member = {**custom_member, "description": "Run a command (guarded)"}
    assert list(merged) == [{"type": "namespace", "name": "shell", "description": "Shell", "tools": [guarded_member]}]


def test_text_appended_after_the_grammar_block_lands_on_the_member_without_the_block():
    grammar = {"type": "grammar", "syntax": "lark", "definition": "start: X"}
    custom_member = {"type": "custom", "name": "exec", "description": "Run a command", "format": grammar}
    original = [{"type": "namespace", "name": "shell", "description": "Shell", "tools": [custom_member]}]
    groups = _groups(original)
    edited = copy.deepcopy(_flat(groups))
    edited[0]["function"]["description"] = edited[0]["function"]["description"] + " [checked]"

    merged = merge_guardrailed_tools(original, groups, edited)

    assert merged[0]["tools"][0]["description"] == "Run a command [checked]"
    reflattened = _flat(_groups(merged))
    assert reflattened[0]["function"]["description"] == "Shell\n\nRun a command [checked]\n\nFormat:\n```lark\nstart: X\n```"


_GRAMMAR: Final = {"type": "grammar", "syntax": "lark", "definition": "start: X"}


def _with_function_fields(tool: Mapping[str, object], fields: Mapping[str, object]) -> dict[str, object]:
    return {**tool, "function": {**tool["function"], **fields}}


def _with_description_edit(tool: Mapping[str, object], old: str, new: str) -> dict[str, object]:
    return _with_function_fields(tool, {"description": tool["function"]["description"].replace(old, new)})


@pytest.mark.parametrize(
    "fields",
    (
        pytest.param({}, id="no-format"),
        pytest.param({"format": {"type": "text"}}, id="text-format"),
        pytest.param({"format": _GRAMMAR}, id="grammar"),
        pytest.param({"format": _GRAMMAR, "defer_loading": True, "allowed_callers": ["direct"]}, id="flags"),
    ),
)
def test_top_level_custom_tool_stays_custom_when_the_guardrail_edits_its_description(fields: Mapping[str, object]) -> None:
    custom: Final = {"type": "custom", "name": "exec", "description": "Run a shell command", **fields}
    original: Final = [_function("read", "Read"), custom, _function("write", "Write")]
    groups: Final = _groups(original)
    read, flattened, write = _flat(groups)
    edited: Final = [read, _with_description_edit(flattened, "shell", "SHELL"), write]

    merged: Final = merge_guardrailed_tools(original, groups, edited)

    assert list(merged) == [original[0], {**custom, "description": "Run a SHELL command"}, original[2]]


@pytest.mark.parametrize(
    "schema_edit",
    ({"strict": True}, {"parameters": {"type": "object", "properties": {"content": {"type": "string", "maxLength": 10}}}}),
    ids=("strict", "parameters"),
)
def test_a_guardrail_edit_to_a_custom_tools_generated_schema_still_reaches_the_provider(
    schema_edit: Mapping[str, object],
) -> None:
    custom: Final = {"type": "custom", "name": "exec", "description": "Run a shell command", "format": _GRAMMAR}
    groups: Final = _groups([custom])
    edited: Final = [_with_function_fields(_flat(groups)[0], schema_edit)]

    merged: Final = merge_guardrailed_tools([custom], groups, edited)

    assert merged[0]["type"] == "function"
    assert schema_edit.items() <= merged[0].items()


@pytest.mark.parametrize(
    "added",
    ({"cache_control": {"type": "ephemeral"}}, {"input_examples": [{"content": "echo hi"}]}, {"eager_input_streaming": True}),
    ids=("cache_control", "input_examples", "eager_input_streaming"),
)
def test_a_field_only_a_function_tool_carries_still_reaches_the_provider_when_the_guardrail_adds_it(
    added: Mapping[str, object],
) -> None:
    custom: Final = {"type": "custom", "name": "exec", "description": "Run a shell command", "format": _GRAMMAR}
    groups: Final = _groups([custom])

    merged: Final = merge_guardrailed_tools([custom], groups, [{**_flat(groups)[0], **added}])
    sent, _ = LiteLLMCompletionResponsesConfig.transform_responses_api_tools_to_chat_completion_tools(list(merged))

    assert added.items() <= sent[0].items()


def test_fields_the_provider_does_not_know_are_not_copied_from_the_guardrail_onto_a_custom_tool() -> None:
    custom: Final = {"type": "custom", "name": "exec", "description": "Run a shell command", "format": _GRAMMAR}
    groups: Final = _groups([custom])
    note: Final = {"guardrail_note": "checked"}
    edited: Final = [{**_with_function_fields(_flat(groups)[0], note), **note}]

    merged: Final = merge_guardrailed_tools([custom], groups, edited)

    assert list(merged) == [custom]


@pytest.mark.parametrize("cleared", ({}, {"description": None}, {"description": ""}), ids=("missing", "null", "empty"))
def test_fields_the_guardrail_clears_on_a_custom_tool_are_not_sent(cleared: Mapping[str, object]) -> None:
    custom: Final = {
        "type": "custom",
        "name": "exec",
        "description": "token hunter2",
        "defer_loading": True,
        "allowed_callers": ["direct"],
    }
    groups: Final = _groups([custom])
    returned: Final = {"type": "function", "function": {"name": "exec", **cleared}, "allowed_callers": None}

    merged: Final = merge_guardrailed_tools([custom], groups, [returned])

    assert list(merged) == [{"type": "custom", "name": "exec", "description": ""}]


@pytest.mark.parametrize(
    "description",
    ("Safe tool", "", 'Run a command\n\nFormat:\n```lark\nstart: "****"\n```', 'Run a command Format: ```lark start: "****" ```'),
    ids=("replaced", "emptied", "masked", "masked-and-reflowed"),
)
def test_grammar_text_the_guardrail_changed_or_removed_is_not_sent_in_the_custom_tools_format(description: str) -> None:
    grammar: Final = {"type": "grammar", "syntax": "lark", "definition": 'start: "hunter2"'}
    custom: Final = {"type": "custom", "name": "exec", "description": "Run a command", "format": grammar}
    groups: Final = _groups([custom])
    edited: Final = [_with_function_fields(_flat(groups)[0], {"description": description})]

    merged: Final = merge_guardrailed_tools([custom], groups, edited)

    assert list(merged) == [{"type": "custom", "name": "exec", "description": description}]


def test_member_extras_edited_by_the_guardrail_land_on_that_member():
    original = [{"type": "namespace", "name": "ns", "tools": [_function("read")]}]
    groups = _groups(original)
    edited = copy.deepcopy(_flat(groups))
    edited[0]["cache_control"] = {"type": "ephemeral"}

    merged = merge_guardrailed_tools(original, groups, edited)

    assert merged[0]["tools"][0]["cache_control"] == {"type": "ephemeral"}
    assert merged[0]["tools"][0]["name"] == "read"


def test_guardrail_output_is_read_once():
    original = [_function("a"), {"type": "namespace", "name": "ns", "tools": [_function("x")]}]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, (chat_tool for chat_tool in _flat(groups)))

    assert list(merged) == original


def test_pydantic_guardrail_tools_round_trip_like_dicts():
    original = [_function("a"), {"type": "namespace", "name": "ns", "tools": [_function("x", "X doc")]}]
    groups = _groups(original)
    models = [GuardrailToolParam.model_validate(chat_tool) for chat_tool in _flat(groups)]

    merged = merge_guardrailed_tools(original, groups, models)

    assert list(merged) == original
    assert all(merged_tool is original_tool for merged_tool, original_tool in zip(merged, original))


def test_pydantic_guardrail_edit_lands_on_the_member():
    original = [{"type": "namespace", "name": "ns", "tools": [_function("x", "X doc")]}]
    groups = _groups(original)
    edited = copy.deepcopy(_flat(groups))
    edited[0]["function"]["description"] = "EDITED"

    merged = merge_guardrailed_tools(original, groups, [GuardrailToolParam.model_validate(edited[0])])

    assert list(merged) == [{"type": "namespace", "name": "ns", "tools": [_function("x", "EDITED")]}]


def test_non_object_guardrail_items_are_dropped():
    original = [_function("a")]
    groups = _groups(original)

    merged = merge_guardrailed_tools(original, groups, [*_flat(groups), "junk", None])

    assert list(merged) == original
