import copy
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    ChatAllowedToolsToolChoice,
    GatewayTool,
    GatewayTools,
    allowed_tools_tool_choice_in_auto_mode,
    allowed_tools_tool_choice_in_effect,
    HostedMcpCall,
    allowed_tools_tool_choice_with_builtin_as_function,
    allowed_tools_tool_choice_with_function,
    allowed_tools_tool_choice_with_gateway_tools_as_functions,
    drops_unsupported_allowed_tools_tool_choice,
    hosted_tool_choice_type,
    is_allowed_tools_tool_choice,
    chat_allowed_tools_tool_choice,
    parse_allowed_tools_tool_choice,
    raise_if_hosted_tool_choice_unsupported,
    raise_if_mcp_tool_choice_forces_a_gateway_server,
    refuse_tool_calls_the_choice_excludes,
    allowed_tools_tool_choice_without_function,
    tool_calls_the_choice_excludes,
    unenforced_allowed_tools_tool_choice,
    responses_allowed_tools_tool_choice,
)

_CHOICES_WITH_A_NAME_THAT_IS_NOT_A_STRING: Final = (
    {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": ["get_time"]}]},
    {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": {"first": "get_time"}}]},
    {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": 7}]},
    {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": ""}]},
    {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "mcp", "name": ["get_time"]}]}},
    {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "mcp", "name": 7}]}},
    {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": ["get_time"]}}]},
    },
    {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "function": {"name": 7}}]},
)

_WHOLE_DOCS_SERVER: Final = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "server_label": "docs"}]}

_CHAT_LAYOUT: Final[dict[str, object]] = {
    "type": "allowed_tools",
    "allowed_tools": {
        "mode": "auto",
        "tools": [
            {"type": "function", "function": {"name": "get_time"}},
            {"type": "custom", "custom": {"name": "apply_patch", "x-vendor": 1}, "x-trace": "a"},
            {"type": "mcp", "server_label": "docs", "server_url": "https://docs.example"},
            {"type": "function", "name": "already_flat"},
        ],
    },
}


def _parsed(tool_choice: Mapping[str, object]) -> ChatAllowedToolsToolChoice:
    parsed: Final = parse_allowed_tools_tool_choice(tool_choice)
    assert parsed is not None
    return parsed


def test_responses_layout_lifts_mode_and_tools_and_flattens_names_in_order():
    assert responses_allowed_tools_tool_choice(_parsed(_CHAT_LAYOUT)) == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [
            {"type": "function", "name": "get_time"},
            {"type": "custom", "name": "apply_patch", "x-vendor": 1, "x-trace": "a"},
            {"type": "mcp", "server_label": "docs", "server_url": "https://docs.example"},
            {"type": "function", "name": "already_flat"},
        ],
    }


def test_responses_layout_leaves_the_caller_dict_untouched():
    original: Final = copy.deepcopy(_CHAT_LAYOUT)
    flat: Final = responses_allowed_tools_tool_choice(_parsed(_CHAT_LAYOUT))
    assert flat is not None
    next(iter(flat["tools"]))["name"] = "mutated"
    assert _CHAT_LAYOUT == original


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function"},
        {"type": "function", "name": ""},
        {"type": "function", "function": {}},
        {"type": "function", "function": "get_time"},
        {"type": "custom", "custom": {"name": ""}},
        {"type": "function", "name": "get_time", "function": {"name": "get_weather"}},
        {"type": "function", "function": {"name": "get_time", "type": "custom"}},
    ],
)
def test_responses_layout_refuses_to_rewrite_a_malformed_or_conflicting_entry(tool: dict[str, object]):
    tool_choice: Final[dict[str, object]] = {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "required", "tools": [tool]},
    }
    assert responses_allowed_tools_tool_choice(_parsed(tool_choice)) is None


_RESPONSES_LAYOUT: Final[dict[str, object]] = {
    "type": "allowed_tools",
    "mode": "required",
    "tools": [
        {"type": "function", "name": "get_time"},
        {"type": "custom", "name": "apply_patch", "x-vendor": 1},
        {"type": "mcp", "server_label": "docs"},
        {"type": "function", "function": {"name": "already_nested"}},
    ],
}


def test_responses_layout_is_read_into_the_chat_layout():
    assert chat_allowed_tools_tool_choice(_parsed(_RESPONSES_LAYOUT)) == {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": "required",
            "tools": [
                {"type": "function", "function": {"name": "get_time"}},
                {"type": "custom", "x-vendor": 1, "custom": {"name": "apply_patch"}},
                {"type": "mcp", "server_label": "docs"},
                {"type": "function", "function": {"name": "already_nested"}},
            ],
        },
    }


def test_responses_layout_round_trips_back_to_what_the_caller_sent():
    flat_only: Final = {**_RESPONSES_LAYOUT, "tools": list(_RESPONSES_LAYOUT["tools"])[:3]}
    assert responses_allowed_tools_tool_choice(_parsed(flat_only)) == flat_only


@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": []}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "any", "tools": [{"type": "function"}]}},
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "function"}]}, "extra": 1},
        {"type": "allowed_tools", "mode": "auto", "tools": []},
        {"type": "allowed_tools", "mode": "none", "tools": [{"type": "function", "name": "get_time"}]},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function"}]},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "custom", "name": ""}]},
        {
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "get_time", "function": {"name": "get_weather"}}],
        },
        {
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "function", "name": "get_time"}],
            "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "name": "get_time"}]},
        },
        {"type": "function", "function": {"name": "get_time"}},
    ],
)
def test_parse_rejects_a_malformed_choice_in_either_layout(tool_choice: dict[str, object]):
    assert parse_allowed_tools_tool_choice(tool_choice) is None


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (_CHAT_LAYOUT, True),
        ({"type": "allowed_tools"}, True),
        ({"type": "function"}, False),
        ("auto", False),
        (None, False),
    ],
)
def test_is_allowed_tools_tool_choice(tool_choice: Mapping[str, object] | str | None, expected: bool):
    assert is_allowed_tools_tool_choice(tool_choice) is expected


_FLAT_CHOICE: Final = {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "get_time"}]}


@pytest.mark.parametrize(
    ("tool_choice", "custom_llm_provider"),
    [
        (_FLAT_CHOICE, "anthropic"),
        (_CHAT_LAYOUT, "hosted_vllm"),
        ({"type": "allowed_tools", "mode": "required", "tools": []}, "openai"),
        ({"type": "allowed_tools", "tools": [{"type": "function", "name": "get_time"}]}, "azure"),
    ],
)
def test_a_choice_nothing_would_enforce_counts_as_unenforced(tool_choice: object, custom_llm_provider: str):
    assert unenforced_allowed_tools_tool_choice(tool_choice, custom_llm_provider)


@pytest.mark.parametrize(
    ("tool_choice", "custom_llm_provider"),
    [
        (_FLAT_CHOICE, "openai"),
        (_CHAT_LAYOUT, "azure"),
        (_FLAT_CHOICE, "litellm_proxy"),
        ("required", "anthropic"),
        ({"type": "function", "function": {"name": "get_time"}}, "anthropic"),
        (None, "anthropic"),
    ],
)
def test_a_choice_the_provider_enforces_or_any_other_choice_counts_as_enforced(
    tool_choice: object, custom_llm_provider: str
):
    assert not unenforced_allowed_tools_tool_choice(tool_choice, custom_llm_provider)


@pytest.mark.parametrize(
    ("tool_choice", "tool_names"),
    [(_FLAT_CHOICE, ("get_time",)), (_CHAT_LAYOUT, ("get_time", "apply_patch"))],
)
def test_a_tool_call_the_choice_lists_passes(tool_choice: object, tool_names: tuple[str, ...]):
    assert refuse_tool_calls_the_choice_excludes(tool_choice, tool_names, "the-model") is None


@pytest.mark.parametrize(
    "tool_choice", [_FLAT_CHOICE, _CHAT_LAYOUT, {"type": "allowed_tools", "mode": "required", "tools": []}]
)
def test_a_tool_call_the_choice_does_not_list_is_refused(tool_choice: object):
    with pytest.raises(BadRequestError, match=r"The model called .*get_weather") as exc:
        refuse_tool_calls_the_choice_excludes(tool_choice, ("get_time", "get_weather"), "the-model")

    assert exc.value.status_code == 400


@pytest.mark.parametrize("tool_choice", ["required", None, {"type": "function", "function": {"name": "get_time"}}])
def test_any_other_choice_leaves_the_tool_calls_alone(tool_choice: object):
    assert refuse_tool_calls_the_choice_excludes(tool_choice, ("get_weather",), "the-model") is None


@pytest.mark.parametrize(
    ("api_version", "unenforced"),
    [
        ("2023-07-01-preview", True),
        ("2023-11-30", True),
        ("2023-12-01-preview", False),
        ("2025-04-01-preview", False),
        ("v1", False),
    ],
)
def test_azure_counts_as_enforcing_only_on_a_version_that_takes_tool_choice(api_version: str, unenforced: bool):
    assert unenforced_allowed_tools_tool_choice(_FLAT_CHOICE, "azure", api_version) is unenforced


def test_azure_reads_the_same_api_version_fallback_as_the_request(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "api_version", "2023-07-01-preview")

    assert unenforced_allowed_tools_tool_choice(_FLAT_CHOICE, "azure")


def test_drop_params_drops_a_choice_the_provider_cannot_take():
    assert drops_unsupported_allowed_tools_tool_choice(_FLAT_CHOICE, "anthropic", "the-model", True)


def test_a_choice_the_provider_cannot_take_answers_400_without_drop_params():
    with pytest.raises(BadRequestError, match="only supported for") as exc:
        drops_unsupported_allowed_tools_tool_choice(_FLAT_CHOICE, "anthropic", "the-model", False)

    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "required", "tools": []},
        {"type": "allowed_tools", "tools": [{"type": "function", "name": "get_time"}]},
        *_CHOICES_WITH_A_NAME_THAT_IS_NOT_A_STRING,
    ],
)
def test_a_malformed_choice_is_refused_without_drop_params_and_dropped_with_it(tool_choice: object):
    with pytest.raises(BadRequestError, match="Invalid tool choice") as exc:
        allowed_tools_tool_choice_in_effect(tool_choice, "the-model", False)

    assert exc.value.status_code == 400
    assert allowed_tools_tool_choice_in_effect(tool_choice, "the-model", True) is None


@pytest.mark.parametrize("tool_choice", _CHOICES_WITH_A_NAME_THAT_IS_NOT_A_STRING)
def test_a_name_that_is_not_a_string_lists_no_tool(tool_choice: object):
    assert tool_calls_the_choice_excludes(tool_choice, ("get_time",)) == ("get_time",)


@pytest.mark.parametrize("tool_choice", [_FLAT_CHOICE, _CHAT_LAYOUT, "required", None])
@pytest.mark.parametrize("drop_params", [True, False])
def test_a_valid_choice_or_any_other_choice_stays_in_effect(tool_choice: object, drop_params: bool):
    assert allowed_tools_tool_choice_in_effect(tool_choice, "the-model", drop_params) is tool_choice


@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "server_label": "docs", "name": None}]},
        {
            "type": "allowed_tools",
            "allowed_tools": {"mode": "auto", "tools": [{"type": "mcp", "server_label": "docs", "name": None}]},
        },
    ],
)
def test_an_mcp_entry_with_a_null_name_is_a_valid_choice(tool_choice: object):
    assert parse_allowed_tools_tool_choice(tool_choice) is not None
    assert allowed_tools_tool_choice_in_effect(tool_choice, "the-model", False) is tool_choice


_DOCS_SEARCH: Final = {
    "type": "allowed_tools",
    "mode": "auto",
    "tools": [{"type": "mcp", "server_label": "docs", "name": "search"}],
}


def _gateway_serving_search(*server_labels: str) -> GatewayTools:
    return GatewayTools(
        server_labels=frozenset({"docs", "other"}),
        tools={
            "docs_server-search": GatewayTool(
                names=frozenset({"docs_server-search", "search"}), server_labels=frozenset(server_labels)
            )
        },
    )


@pytest.mark.parametrize("name", ["search", "docs_server-search"])
def test_a_named_mcp_entry_allows_its_call_on_a_server_its_label_serves(name: str):
    tool_choice: Final = {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "mcp", "server_label": "docs", "name": name}],
    }

    assert (
        tool_calls_the_choice_excludes(tool_choice, ("docs_server-search",), _gateway_serving_search("docs", "other"))
        == ()
    )


def test_an_mcp_entry_without_a_name_allows_every_call_its_server_serves():
    assert (
        tool_calls_the_choice_excludes(_WHOLE_DOCS_SERVER, ("docs_server-search",), _gateway_serving_search("docs"))
        == ()
    )


@pytest.mark.parametrize(
    ("tool_choice", "server_labels"),
    [
        (_WHOLE_DOCS_SERVER, frozenset({"other"})),
        (_WHOLE_DOCS_SERVER, frozenset()),
        (
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "server_label": "docs", "name": "read"}]},
            frozenset({"docs"}),
        ),
        (_DOCS_SEARCH, frozenset({"other"})),
        (_DOCS_SEARCH, frozenset()),
    ],
)
def test_an_mcp_entry_allows_no_call_outside_its_server_or_its_name(
    tool_choice: object, server_labels: frozenset[str]
):
    assert tool_calls_the_choice_excludes(
        tool_choice, ("docs_server-search",), _gateway_serving_search(*server_labels)
    ) == ("docs_server-search",)


def _is_web_search(tool: Mapping[str, object]) -> bool:
    return tool.get("type") == "web_search"


@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "web_search"}, {"type": "function", "name": "get_time"}]},
        {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "auto",
                "tools": [{"type": "web_search"}, {"type": "function", "function": {"name": "get_time"}}],
            },
        },
    ],
)
def test_a_builtin_entry_allows_the_function_that_replaces_it_in_the_same_layout(tool_choice: dict[str, object]):
    rewritten: Final = allowed_tools_tool_choice_with_builtin_as_function(
        tool_choice, _is_web_search, "litellm_web_search"
    )

    assert tool_calls_the_choice_excludes(tool_choice, ("litellm_web_search", "get_time")) == ("litellm_web_search",)
    assert tool_calls_the_choice_excludes(rewritten, ("litellm_web_search", "get_time", "get_weather")) == (
        "get_weather",
    )
    assert isinstance(rewritten, dict) and rewritten.keys() == tool_choice.keys()


def test_a_function_or_mcp_entry_is_never_taken_for_a_builtin():
    tool_choice: Final = {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "function", "name": "web_search"}, {"type": "mcp", "server_label": "docs", "name": "web_search"}],
    }

    rewritten: Final = allowed_tools_tool_choice_with_builtin_as_function(
        tool_choice, lambda tool: tool.get("name") == "web_search", "litellm_web_search"
    )

    assert parse_allowed_tools_tool_choice(rewritten) == parse_allowed_tools_tool_choice(tool_choice)


@pytest.mark.parametrize(
    "tool_choice",
    [
        "auto",
        None,
        {"type": "allowed_tools", "mode": "auto", "tools": []},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "web_search", "name": []}]},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "web_search"}, {"type": "function", "name": 3}]},
        {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [{"type": "web_search", "name": {}}]}},
    ],
)
def test_any_other_or_malformed_choice_is_left_as_sent(tool_choice: object):
    assert allowed_tools_tool_choice_with_builtin_as_function(tool_choice, _is_web_search, "litellm_web_search") is tool_choice


_GATEWAY_WITH_TWO_SERVERS: Final = GatewayTools(
    server_labels=frozenset({"docs", "weather"}),
    tools={
        "docs_server-search": GatewayTool(
            names=frozenset({"docs_server-search", "search"}), server_labels=frozenset({"docs"})
        ),
        "docs_server-read": GatewayTool(names=frozenset({"docs_server-read", "read"}), server_labels=frozenset({"docs"})),
        "weather_server-forecast": GatewayTool(
            names=frozenset({"weather_server-forecast", "forecast"}), server_labels=frozenset({"weather"})
        ),
    },
)


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "mcp", "server_label": "docs"}, {"type": "function", "name": "get_time"}],
            },
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [
                    {"type": "function", "name": "get_time"},
                    {"type": "function", "name": "docs_server-search"},
                    {"type": "function", "name": "docs_server-read"},
                ],
            },
        ),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "mcp", "server_label": "weather", "name": "forecast"}],
                },
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "weather_server-forecast"}}],
                },
            },
        ),
    ],
)
def test_gateway_mcp_entries_become_the_functions_they_allow_in_the_callers_layout(
    tool_choice: dict[str, object], expected: dict[str, object]
):
    assert allowed_tools_tool_choice_with_gateway_tools_as_functions(tool_choice, _GATEWAY_WITH_TWO_SERVERS) == expected


def test_an_mcp_entry_of_a_label_the_gateway_does_not_serve_is_forwarded_as_sent():
    tool_choice: Final = {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "mcp", "server_label": "remote"}, {"type": "mcp", "server_label": "docs", "name": "read"}],
    }

    assert allowed_tools_tool_choice_with_gateway_tools_as_functions(tool_choice, _GATEWAY_WITH_TWO_SERVERS) == {
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "mcp", "server_label": "remote"}, {"type": "function", "name": "docs_server-read"}],
    }


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_gateway_entries_that_allow_no_converted_tool_send_none_instead_of_an_empty_list(mode: str):
    tool_choice: Final = {
        "type": "allowed_tools",
        "mode": mode,
        "tools": [{"type": "mcp", "server_label": "docs", "name": "delete"}],
    }

    assert allowed_tools_tool_choice_with_gateway_tools_as_functions(tool_choice, _GATEWAY_WITH_TWO_SERVERS) == "none"


@pytest.mark.parametrize("tool_choice", ["auto", None, _FLAT_CHOICE, {"type": "allowed_tools", "mode": "auto", "tools": []}])
def test_a_choice_without_gateway_entries_is_forwarded_as_sent(tool_choice: object):
    assert allowed_tools_tool_choice_with_gateway_tools_as_functions(tool_choice, _GATEWAY_WITH_TWO_SERVERS) is tool_choice


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "get_time"}]},
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "get_time"}, {"type": "function", "name": "retrieve"}],
            },
        ),
        (
            {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "mcp", "server_label": "x"}]}},
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "mcp", "server_label": "x"}, {"type": "function", "function": {"name": "retrieve"}}],
                },
            },
        ),
    ],
)
def test_an_added_function_joins_the_choice_in_the_callers_layout(
    tool_choice: dict[str, object], expected: dict[str, object]
):
    assert allowed_tools_tool_choice_with_function(tool_choice, "retrieve") == expected


@pytest.mark.parametrize(
    "tool_choice",
    [
        "auto",
        None,
        {"type": "function", "function": {"name": "get_time"}},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "retrieve"}]},
    ],
)
def test_a_choice_that_is_not_allowed_tools_or_already_lists_the_function_is_left_as_sent(tool_choice: object):
    assert allowed_tools_tool_choice_with_function(tool_choice, "retrieve") is tool_choice


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "get_time"}}]},
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "get_time"}}]},
            },
        ),
        (
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "get_time"}, {"type": "mcp", "server_label": "docs"}],
            },
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "get_time"}, {"type": "mcp", "server_label": "docs"}],
            },
        ),
        (_CHAT_LAYOUT, _CHAT_LAYOUT),
        ("required", "required"),
        (
            {"type": "function", "function": {"name": "get_time"}},
            {"type": "function", "function": {"name": "get_time"}},
        ),
    ],
)
def test_auto_mode_lifts_only_the_requirement_and_keeps_the_callers_layout_and_tools(
    tool_choice: object, expected: object
):
    assert allowed_tools_tool_choice_in_auto_mode(tool_choice) == expected


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        ({"type": "web_search"}, "web_search"),
        ({"type": "mcp", "server_label": "docs"}, "mcp"),
        ({"type": "function", "function": {"name": "get_time"}}, None),
        ({"type": "allowed_tools"}, None),
        ("required", None),
        (None, None),
    ],
)
def test_hosted_tool_choice_type(tool_choice: Mapping[str, object] | str | None, expected: str | None):
    assert hosted_tool_choice_type(tool_choice) == expected


_FORWARDED_MCP: Final = HostedMcpCall(handling="forwards", sent_servers=frozenset(), drops_unsupported_params=False)


@pytest.mark.parametrize("provider", ["openai", "azure", "litellm_proxy"])
def test_hosted_tool_choice_passes_where_the_responses_api_runs_the_tool(provider: str):
    assert (
        raise_if_hosted_tool_choice_unsupported(
            {"type": "web_search"}, custom_llm_provider=provider, model="m", mcp=_FORWARDED_MCP
        )
        is None
    )


@pytest.mark.parametrize("provider", ["anthropic", "bedrock", "gemini", "vertex_ai"])
def test_hosted_tool_choice_is_a_400_where_the_provider_cannot_run_it(provider: str):
    with pytest.raises(BadRequestError, match=r"tool_choice type 'file_search'.*only supported for") as exc:
        raise_if_hosted_tool_choice_unsupported(
            {"type": "file_search"},
            custom_llm_provider=provider,
            model="m",
            mcp=HostedMcpCall(handling="drops", sent_servers=frozenset({"docs"}), drops_unsupported_params=True),
        )
    assert exc.value.status_code == 400
    assert f"custom_llm_provider={provider}" in str(exc.value)
    assert exc.value.message.endswith(
        "drop_params does not drop it, since that would let the model answer without the tool the request required."
    )


_FORCED_DOCS: Final = {"type": "mcp", "server_label": "docs"}


@pytest.mark.parametrize(
    ("tool_choice", "route", "mcp", "cause"),
    [
        (
            _FORCED_DOCS,
            "gemini",
            HostedMcpCall(handling="drops", sent_servers=frozenset({"docs"}), drops_unsupported_params=False),
            "Set drop_params to true to drop this tool_choice together with the hosted MCP tool `docs`, or remove both.",
        ),
        (
            _FORCED_DOCS,
            "gemini",
            HostedMcpCall(handling="drops", sent_servers=frozenset({"wiki"}), drops_unsupported_params=True),
            "This request sends no hosted MCP tool with server_label `docs`. Send that tool or remove the tool_choice.",
        ),
        (
            {"type": "mcp"},
            "gemini",
            HostedMcpCall(handling="drops", sent_servers=frozenset({"docs"}), drops_unsupported_params=True),
            "This tool_choice names no server_label, so no hosted MCP tool drops with it. Remove the tool_choice.",
        ),
        (
            _FORCED_DOCS,
            "anthropic",
            HostedMcpCall(handling="runs", sent_servers=frozenset({"docs"}), drops_unsupported_params=True),
            "anthropic runs hosted MCP tools itself, but LiteLLM cannot force one there. "
            "Remove the tool_choice or set it to 'auto'.",
        ),
        (
            _FORCED_DOCS,
            "openrouter",
            HostedMcpCall(handling="forwards", sent_servers=frozenset({"docs"}), drops_unsupported_params=True),
            "LiteLLM cannot force a hosted MCP tool on openrouter. Remove the tool_choice or set it to 'auto'.",
        ),
    ],
    ids=["drop_params_off", "server_not_sent", "no_server_label", "provider_runs_mcp", "route_forwards_mcp"],
)
def test_the_mcp_tool_choice_400_names_only_the_cause_that_keeps_the_choice(
    tool_choice: Mapping[str, object], route: str, mcp: HostedMcpCall, cause: str
):
    with pytest.raises(BadRequestError) as exc:
        raise_if_hosted_tool_choice_unsupported(tool_choice, custom_llm_provider=route, model="m", mcp=mcp)
    assert exc.value.status_code == 400
    assert exc.value.message.split(f"got custom_llm_provider={route}. ", 1)[1] == cause


def test_an_mcp_tool_choice_passes_where_drop_params_drops_it_with_the_sent_tool_it_names():
    assert (
        raise_if_hosted_tool_choice_unsupported(
            _FORCED_DOCS,
            custom_llm_provider="gemini",
            model="m",
            mcp=HostedMcpCall(handling="drops", sent_servers=frozenset({"docs"}), drops_unsupported_params=True),
        )
        is None
    )


def test_an_mcp_tool_choice_naming_a_gateway_server_says_to_force_its_function_instead():
    gateway_tools: Final = ({"type": "mcp", "server_label": "docs", "server_url": "litellm_proxy/mcp/docs"},)

    with pytest.raises(BadRequestError) as exc:
        raise_if_mcp_tool_choice_forces_a_gateway_server(_FORCED_DOCS, gateway_tools, model="m")

    assert exc.value.status_code == 400
    assert exc.value.message.endswith(
        "tool_choice type 'mcp' cannot force `docs`, which runs on the LiteLLM MCP gateway. The gateway sends its "
        "tools to the model as functions, so force one by its function name or remove the tool_choice."
    )
    assert raise_if_mcp_tool_choice_forces_a_gateway_server(
        {"type": "mcp", "server_label": "wiki"}, gateway_tools, model="m"
    ) is None


def test_a_function_tool_choice_is_not_a_hosted_tool_anywhere():
    assert (
        raise_if_hosted_tool_choice_unsupported(
            {"type": "function", "function": {"name": "get_time"}},
            custom_llm_provider="anthropic",
            model="m",
            mcp=HostedMcpCall(handling="runs", sent_servers=frozenset(), drops_unsupported_params=False),
        )
        is None
    )


_RETRIEVE: Final = "server_retrieve"


@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [
        pytest.param(
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [
                        {"type": "function", "function": {"name": "issue_refund"}},
                        {"type": "function", "function": {"name": _RETRIEVE}},
                    ],
                },
            },
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "issue_refund"}}]},
            },
            id="chat_layout_required",
        ),
        pytest.param(
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "issue_refund"}, {"type": "function", "name": _RETRIEVE}],
            },
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "issue_refund"}]},
            id="responses_layout_required",
        ),
        pytest.param(
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "issue_refund"}, {"type": "function", "name": _RETRIEVE}],
            },
            {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "issue_refund"}]},
            id="responses_layout_auto",
        ),
        pytest.param(
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "custom", "name": _RETRIEVE}]},
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "custom", "name": _RETRIEVE}]},
            id="custom_tool_with_the_same_name_is_kept",
        ),
    ],
)
def test_allowed_tools_choice_drops_only_that_function(tool_choice: object, expected: object):
    assert allowed_tools_tool_choice_without_function(tool_choice, _RETRIEVE) == expected


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        "auto",
        {"type": "function", "function": {"name": _RETRIEVE}},
        None,
    ],
)
def test_choices_other_than_allowed_tools_keep_that_function(tool_choice: object):
    assert allowed_tools_tool_choice_without_function(copy.deepcopy(tool_choice), _RETRIEVE) == tool_choice
