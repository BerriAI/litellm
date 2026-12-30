import json
from pathlib import Path
from typing import Final

import pytest

from litellm.litellm_core_utils.token_counter import TurnFraming
from litellm.llms.bedrock.common_utils import get_bedrock_base_model
from litellm.proxy.common_utils.token_count_settings import (
    ProviderCountFailure,
    TokenCountModel,
    TokenCountSettings,
    count_source_fields,
    resolve_token_count_settings,
)
from litellm.types.utils import TokenCountResponse

_OPUS_US_EAST_1: Final = TokenCountModel(model="anthropic.claude-opus-5-5", region="us-east-1")
_DEFAULT: Final = {
    "token_count_framing": 97,
    "token_count_model": {"model": "anthropic.claude-opus-5-5", "region": "us-east-1"},
}
_COST_MAP: Final = Path(__file__).parents[4] / "model_prices_and_context_window.json"


def _in_us_west_2() -> str:
    return "us-west-2"


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1)),
        (
            {"token_count_framing": 5, "token_count_model": {"model": "custom-model", "region": "ap-southeast-4"}},
            TokenCountSettings(
                framing=5,
                count_model=TokenCountModel(model="custom-model", region="ap-southeast-4", configured=True),
            ),
        ),
        (
            {"token_count_model": {"model": "custom-model", "litellm_provider": "bedrock_mantle"}},
            TokenCountSettings(
                framing=97,
                count_model=TokenCountModel(
                    model="custom-model", region=None, litellm_provider="bedrock_mantle", configured=True
                ),
            ),
        ),
        (
            {"token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"}},
            TokenCountSettings(
                framing=97,
                count_model=TokenCountModel(
                    model="grok-4-1-fast-reasoning", region=None, litellm_provider="xai", configured=True
                ),
            ),
        ),
        (
            {"token_count_model": {"model": "custom-model"}},
            TokenCountSettings(
                framing=97, count_model=TokenCountModel(model="custom-model", region=None, configured=True)
            ),
        ),
        (
            {"token_count_model": {"model": "custom-model", "region": " "}},
            TokenCountSettings(
                framing=97, count_model=TokenCountModel(model="custom-model", region=None, configured=True)
            ),
        ),
        ({"token_count_framing": 0}, TokenCountSettings(framing=0, count_model=_OPUS_US_EAST_1)),
        (
            {"token_count_framing": None, "token_count_model": None},
            TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1),
        ),
        (
            {"token_count_framing": True, "token_count_model": "custom-model"},
            TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1),
        ),
        ({"token_count_framing": 78.0}, TokenCountSettings(framing=78, count_model=_OPUS_US_EAST_1)),
        ({"token_count_framing": 1.5}, TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1)),
        ({"token_count_framing": -1}, TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1)),
        ({"token_count_framing": "78"}, TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1)),
        ({"token_count_model": {}}, TokenCountSettings(framing=97, count_model=None)),
        ({"token_count_model": ""}, TokenCountSettings(framing=97, count_model=_OPUS_US_EAST_1)),
        (
            {"token_count_model": {"model": "  ", "region": "us-east-1"}},
            TokenCountSettings(framing=97, count_model=None),
        ),
    ],
)
def test_config_overrides_the_cost_map_default_key_by_key(
    configured: dict[str, object], expected: TokenCountSettings
) -> None:
    assert (
        resolve_token_count_settings(configured=configured, default=_DEFAULT, deployment_region=_in_us_west_2)
        == expected
    )


@pytest.mark.parametrize(
    ("deployment_region", "configured", "expected"),
    [
        ("us-west-2", {}, _OPUS_US_EAST_1),
        ("eu-central-1", {}, TokenCountModel(model="anthropic.claude-opus-5-5", region=None)),
        ("ca-central-1", {}, TokenCountModel(model="anthropic.claude-opus-5-5", region=None)),
        ("us-gov-west-1", {}, TokenCountModel(model="anthropic.claude-opus-5-5", region=None)),
        (
            "eu-central-1",
            {"token_count_model": {"model": "anthropic.claude-opus-5-5", "region": "us-east-1"}},
            TokenCountModel(model="anthropic.claude-opus-5-5", region="us-east-1", configured=True),
        ),
    ],
)
def test_shipped_count_region_never_takes_the_prompt_out_of_the_deployment_geography(
    deployment_region: str, configured: dict[str, object], expected: TokenCountModel
) -> None:
    settings: Final = resolve_token_count_settings(
        configured=configured, default=_DEFAULT, deployment_region=lambda: deployment_region
    )
    assert settings.count_model == expected


@pytest.mark.parametrize("prefix", ("", "bedrock/", "bedrock_mantle/"))
def test_shipped_global_count_model_keeps_its_region_for_a_deployment_in_any_geography(prefix: str) -> None:
    model: Final = f"{prefix}global.anthropic.claude-opus-5-5"
    settings: Final = resolve_token_count_settings(
        configured={},
        default={"token_count_model": {"model": model, "region": "us-east-1"}},
        deployment_region=lambda: "eu-west-1",
    )
    assert settings.count_model == TokenCountModel(model=model, region="us-east-1")


def test_shipped_australian_count_region_stays_with_an_australian_deployment() -> None:
    settings: Final = resolve_token_count_settings(
        configured={},
        default={"token_count_model": {"model": "au.anthropic.claude-opus-5-5", "region": "ap-southeast-4"}},
        deployment_region=lambda: "ap-southeast-2",
    )
    assert settings.count_model == TokenCountModel(model="au.anthropic.claude-opus-5-5", region="ap-southeast-4")


_ABSENT: Final = object()


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("token_count_tool_framing", "tool_framing"),
        ("token_count_responses_framing", "responses_framing"),
        ("token_count_responses_tool_framing", "responses_tool_framing"),
        ("token_count_host_rendered_tool_framing", "host_rendered_tool_framing"),
    ],
)
@pytest.mark.parametrize(
    ("configured", "default", "expected"),
    [
        (_ABSENT, 151, 151),
        (40, 151, 40),
        (0, 151, 0),
        (40.0, _ABSENT, 40),
        (-1, 151, 151),
        (True, 151, 151),
        ("40", _ABSENT, None),
    ],
)
def test_each_request_kind_framing_reads_its_value_like_framing(
    key: str, field: str, configured: object, default: object, expected: int | None
) -> None:
    settings: Final = resolve_token_count_settings(
        configured={} if configured is _ABSENT else {key: configured},
        default={} if default is _ABSENT else {key: default},
        deployment_region=_in_us_west_2,
    )
    assert getattr(settings, field) == expected


def _hidden_prompts(settings: TokenCountSettings, thinking: bool = False) -> tuple[int, int, int, int]:
    return (
        settings.hidden_prompt_tokens(carries_tools=False, responses_api=False, thinking=thinking),
        settings.hidden_prompt_tokens(carries_tools=True, responses_api=False, thinking=thinking),
        settings.hidden_prompt_tokens(carries_tools=False, responses_api=True, thinking=thinking),
        settings.hidden_prompt_tokens(carries_tools=True, responses_api=True, thinking=thinking),
    )


@pytest.mark.parametrize(
    ("default", "expected"),
    [
        ({}, (0, 0, 0, 0)),
        ({"token_count_framing": 23}, (23, 23, 23, 23)),
        ({"token_count_framing": 185, "token_count_tool_framing": 214}, (185, 214, 185, 214)),
        (
            {
                "token_count_framing": 149,
                "token_count_tool_framing": 300,
                "token_count_responses_framing": 145,
                "token_count_responses_tool_framing": 104,
            },
            (149, 300, 145, 104),
        ),
        ({"token_count_framing": 149, "token_count_tool_framing": 0}, (149, 0, 149, 0)),
        ({"token_count_framing": 149, "token_count_responses_tool_framing": 0}, (149, 149, 149, 0)),
        ({"token_count_framing": 149, "token_count_responses_framing": 145}, (149, 149, 145, 145)),
    ],
)
def test_hidden_prompt_is_the_most_specific_framing_set_for_the_request_api_and_tools(
    default: dict[str, object], expected: tuple[int, int, int, int]
) -> None:
    settings: Final = resolve_token_count_settings(configured={}, default=default, deployment_region=_in_us_west_2)
    assert _hidden_prompts(settings) == expected


_PER_API_COST_MAP: Final = {
    "token_count_framing": 149,
    "token_count_tool_framing": 300,
    "token_count_responses_framing": 145,
    "token_count_responses_tool_framing": 104,
}


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, (149, 300, 145, 104)),
        ({"token_count_framing": 500}, (500, 500, 500, 500)),
        ({"token_count_framing": 0}, (0, 0, 0, 0)),
        ({"token_count_non_thinking_framing": 500}, (500, 500, 500, 500)),
        ({"token_count_non_thinking_framing": 500, "token_count_tool_framing": 250}, (500, 250, 500, 250)),
        ({"token_count_thinking_framing": 500}, (149, 300, 145, 104)),
        ({"token_count_tool_framing": 250}, (149, 250, 145, 250)),
        ({"token_count_framing": 500, "token_count_tool_framing": 250}, (500, 250, 500, 250)),
        ({"token_count_responses_framing": 120}, (149, 300, 120, 120)),
        ({"token_count_tool_framing": 250, "token_count_responses_framing": 120}, (149, 250, 120, 120)),
        ({"token_count_responses_tool_framing": 90}, (149, 300, 145, 90)),
        ({"token_count_framing": -1}, (149, 300, 145, 104)),
    ],
)
def test_an_operator_framing_applies_to_every_request_kind_the_cost_map_splits_more_finely(
    configured: dict[str, object], expected: tuple[int, int, int, int]
) -> None:
    settings: Final = resolve_token_count_settings(
        configured=configured, default=_PER_API_COST_MAP, deployment_region=_in_us_west_2
    )
    assert _hidden_prompts(settings) == expected


_HOST_RENDERED_COST_MAP: Final = {**_PER_API_COST_MAP, "token_count_host_rendered_tool_framing": 90}


@pytest.mark.parametrize(
    ("carries_tools", "responses_api", "host_renders_tools", "expected"),
    [
        (True, False, True, 90),
        (True, True, True, 90),
        (False, False, True, 149),
        (False, True, True, 145),
        (True, False, False, 300),
        (True, True, False, 104),
    ],
)
def test_the_host_rendered_tool_framing_stands_in_only_for_tools_the_host_renders(
    carries_tools: bool, responses_api: bool, host_renders_tools: bool, expected: int
) -> None:
    settings: Final = resolve_token_count_settings(
        configured={}, default=_HOST_RENDERED_COST_MAP, deployment_region=_in_us_west_2
    )

    assert (
        settings.hidden_prompt_tokens(
            carries_tools=carries_tools,
            responses_api=responses_api,
            thinking=False,
            host_renders_tools=host_renders_tools,
        )
        == expected
    )


def test_a_row_without_the_host_rendered_tool_framing_keeps_its_tool_framing_when_the_host_renders_the_tools() -> None:
    settings: Final = resolve_token_count_settings(
        configured={}, default=_PER_API_COST_MAP, deployment_region=_in_us_west_2
    )

    assert settings.hidden_prompt_tokens(carries_tools=True, responses_api=False, thinking=False, host_renders_tools=True) == 300
    assert settings.hidden_prompt_tokens(carries_tools=True, responses_api=True, thinking=False, host_renders_tools=True) == 104


@pytest.mark.parametrize(
    ("configured", "default", "expected"),
    [
        (_ABSENT, 24, 24),
        (10, 24, 10),
        (0, 24, 0),
        (10.0, _ABSENT, 10),
        (-1, 24, 24),
        (True, 24, 24),
        ("10", _ABSENT, 0),
    ],
)
def test_the_thinking_total_reads_its_value_like_framing(configured: object, default: object, expected: int) -> None:
    settings: Final = resolve_token_count_settings(
        configured={} if configured is _ABSENT else {"token_count_thinking_framing": configured},
        default={} if default is _ABSENT else {"token_count_thinking_framing": default},
        deployment_region=_in_us_west_2,
    )
    assert settings.hidden_prompt_tokens(carries_tools=False, responses_api=False, thinking=True) == expected


@pytest.mark.parametrize(
    ("default", "without_thinking", "with_thinking"),
    [
        ({"token_count_thinking_framing": 24}, (0, 0, 0, 0), (24, 24, 24, 24)),
        ({"token_count_framing": 23, "token_count_thinking_framing": 23}, (0, 0, 0, 0), (23, 23, 23, 23)),
        (
            {
                "token_count_framing": 22,
                "token_count_non_thinking_framing": 23,
                "token_count_thinking_framing": 47,
            },
            (23, 23, 23, 23),
            (47, 47, 47, 47),
        ),
        ({"token_count_tool_framing": 93, "token_count_thinking_framing": 23}, (0, 93, 0, 93), (23, 116, 23, 116)),
        (
            {"token_count_framing": 149, "token_count_non_thinking_framing": 7},
            (149, 149, 149, 149),
            (149, 149, 149, 149),
        ),
    ],
)
def test_a_row_with_a_thinking_total_counts_the_total_for_the_thinking_state_in_place_of_its_flat_framing(
    default: dict[str, object],
    without_thinking: tuple[int, int, int, int],
    with_thinking: tuple[int, int, int, int],
) -> None:
    settings: Final = resolve_token_count_settings(configured={}, default=default, deployment_region=_in_us_west_2)
    assert (_hidden_prompts(settings), _hidden_prompts(settings, thinking=True)) == (without_thinking, with_thinking)


_THINKING_COST_MAP: Final = {
    "token_count_framing": 23,
    "token_count_thinking_framing": 23,
    "token_count_thinking_on_by_default": True,
}


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, (90, 90)),
        ({"token_count_host_rendered_tool_framing": 70}, (70, 70)),
        ({"token_count_framing": 500}, (500, 500)),
        ({"token_count_tool_framing": 250}, (250, 250)),
        ({"token_count_responses_framing": 120}, (300, 120)),
        ({"token_count_responses_tool_framing": 80}, (300, 80)),
    ],
)
def test_an_operator_framing_key_sets_aside_the_cost_map_host_rendered_tool_framing(
    configured: dict[str, object], expected: tuple[int, int]
) -> None:
    settings: Final = resolve_token_count_settings(
        configured=configured, default=_HOST_RENDERED_COST_MAP, deployment_region=_in_us_west_2
    )

    assert (
        settings.hidden_prompt_tokens(carries_tools=True, responses_api=False, thinking=False, host_renders_tools=True),
        settings.hidden_prompt_tokens(carries_tools=True, responses_api=True, thinking=False, host_renders_tools=True),
    ) == expected


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, ((0, 0, 0, 0), (23, 23, 23, 23))),
        ({"token_count_framing": 0}, ((0, 0, 0, 0), (0, 0, 0, 0))),
        ({"token_count_framing": 24}, ((24, 24, 24, 24), (24, 24, 24, 24))),
        ({"token_count_thinking_framing": 10}, ((0, 0, 0, 0), (10, 10, 10, 10))),
        (
            {"token_count_non_thinking_framing": 5, "token_count_thinking_framing": 30},
            ((5, 5, 5, 5), (30, 30, 30, 30)),
        ),
    ],
)
def test_an_operator_framing_replaces_the_cost_map_thinking_totals(
    configured: dict[str, object], expected: tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
) -> None:
    settings: Final = resolve_token_count_settings(
        configured=configured, default=_THINKING_COST_MAP, deployment_region=_in_us_west_2
    )
    assert (_hidden_prompts(settings), _hidden_prompts(settings, thinking=True)) == expected


@pytest.mark.parametrize(
    ("configured", "default", "expected"),
    [
        ({}, {"token_count_thinking_on_by_default": True}, True),
        ({}, {}, False),
        ({"token_count_thinking_on_by_default": False}, {"token_count_thinking_on_by_default": True}, False),
        ({"token_count_thinking_on_by_default": True}, {}, True),
        ({"token_count_thinking_on_by_default": "yes"}, {"token_count_thinking_on_by_default": True}, True),
        ({}, {"token_count_thinking_on_by_default": "yes"}, True),
        ({}, {"thinking_on_by_default": True}, False),
    ],
)
def test_whether_the_model_thinks_by_default_comes_from_the_deployment_before_the_cost_map(
    configured: dict[str, object], default: dict[str, object], expected: bool
) -> None:
    assert (
        resolve_token_count_settings(
            configured=configured,
            default={"token_count_thinking_framing": 23, **default},
            deployment_region=_in_us_west_2,
        ).thinks_by_default
        is expected
    )


_EVERY_THINKING_SWITCH: Final = frozenset(
    {
        "reasoning_effort",
        "thinking",
        "reasoning.effort",
        "reasoning.enabled",
        "chat_template_kwargs.thinking",
        "chat_template_kwargs.enable_thinking",
        "chat_template_args.thinking",
        "chat_template_args.enable_thinking",
    }
)


@pytest.mark.parametrize(
    ("configured", "default", "expected"),
    [
        ({}, {}, _EVERY_THINKING_SWITCH),
        ({}, {"token_count_thinking_switches": ["reasoning_effort"]}, frozenset({"reasoning_effort"})),
        ({}, {"token_count_thinking_switches": []}, frozenset()),
        (
            {"token_count_thinking_switches": ["thinking", "reasoning.effort"]},
            {"token_count_thinking_switches": ["reasoning_effort"]},
            frozenset({"thinking", "reasoning.effort"}),
        ),
        (
            {"token_count_thinking_switches": ["reasoning"]},
            {"token_count_thinking_switches": ["thinking"]},
            frozenset({"thinking"}),
        ),
        ({"token_count_thinking_switches": "thinking"}, {}, _EVERY_THINKING_SWITCH),
        ({}, {"token_count_thinking_switches": ["reasoning_effort", "bogus"]}, _EVERY_THINKING_SWITCH),
    ],
)
def test_the_request_fields_a_host_reads_for_thinking_come_from_the_deployment_before_the_cost_map(
    configured: dict[str, object], default: dict[str, object], expected: frozenset[str]
) -> None:
    assert (
        resolve_token_count_settings(
            configured=configured,
            default={"token_count_thinking_framing": 23, **default},
            deployment_region=_in_us_west_2,
        ).host_switches
        == expected
    )


def test_a_row_with_no_thinking_framing_reads_every_thinking_switch() -> None:
    assert (
        resolve_token_count_settings(
            configured={}, default={"token_count_thinking_switches": ["thinking"]}, deployment_region=_in_us_west_2
        ).host_switches
        == _EVERY_THINKING_SWITCH
    )


_RESPONSES_SWITCHES_KEY: Final = "token_count_responses_thinking_switches"
_REASONING_EFFORT_ONLY: Final = frozenset({"reasoning.effort"})


@pytest.mark.parametrize(
    ("configured", "default", "expected"),
    [
        ({}, {}, _REASONING_EFFORT_ONLY),
        (
            {},
            {_RESPONSES_SWITCHES_KEY: ["reasoning.effort", "reasoning.enabled"]},
            frozenset({"reasoning.effort", "reasoning.enabled"}),
        ),
        ({}, {_RESPONSES_SWITCHES_KEY: []}, frozenset()),
        (
            {_RESPONSES_SWITCHES_KEY: ["reasoning.enabled"]},
            {_RESPONSES_SWITCHES_KEY: ["reasoning.effort"]},
            frozenset({"reasoning.enabled"}),
        ),
        (
            {_RESPONSES_SWITCHES_KEY: ["enabled"]},
            {_RESPONSES_SWITCHES_KEY: ["reasoning.enabled"]},
            frozenset({"reasoning.enabled"}),
        ),
        ({_RESPONSES_SWITCHES_KEY: "reasoning.enabled"}, {}, _REASONING_EFFORT_ONLY),
        ({}, {_RESPONSES_SWITCHES_KEY: ["reasoning.enabled", "bogus"]}, _REASONING_EFFORT_ONLY),
        ({}, {"token_count_thinking_switches": ["reasoning.enabled"]}, _REASONING_EFFORT_ONLY),
    ],
)
def test_the_responses_thinking_switches_come_from_the_deployment_before_the_cost_map(
    configured: dict[str, object], default: dict[str, object], expected: frozenset[str]
) -> None:
    assert (
        resolve_token_count_settings(
            configured=configured,
            default={"token_count_thinking_framing": 23, **default},
            deployment_region=_in_us_west_2,
        ).responses_host_switches
        == expected
    )


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("false", False),
        ("true", True),
        (0, False),
        (1, True),
        ("maybe", True),
        (2, True),
        (None, True),
    ],
)
def test_whether_the_model_thinks_by_default_reads_the_deployment_value_like_a_lax_bool(
    configured: object, expected: bool
) -> None:
    assert (
        resolve_token_count_settings(
            configured={"token_count_thinking_on_by_default": configured},
            default={"token_count_thinking_framing": 23, "token_count_thinking_on_by_default": True},
            deployment_region=_in_us_west_2,
        ).thinks_by_default
        is expected
    )


_BASETEN_THINKING_ROW: Final = {"token_count_thinking_framing": 24, "token_count_thinking_on_by_default": True}


@pytest.mark.parametrize(
    ("configured", "default", "expected", "thinks_by_default"),
    [
        (
            {"token_count_non_thinking_framing": 10},
            _THINKING_COST_MAP,
            ((10, 10, 10, 10), (23, 23, 23, 23)),
            True,
        ),
        ({"token_count_non_thinking_framing": 5}, {}, ((5, 5, 5, 5), (5, 5, 5, 5)), False),
        (
            {"token_count_thinking_framing": 30},
            {"token_count_non_thinking_framing": 7, "token_count_thinking_framing": 47},
            ((7, 7, 7, 7), (30, 30, 30, 30)),
            False,
        ),
        ({"token_count_thinking_on_by_default": False}, _BASETEN_THINKING_ROW, ((0, 0, 0, 0), (24, 24, 24, 24)), False),
        ({"token_count_thinking_on_by_default": True}, {}, ((0, 0, 0, 0), (0, 0, 0, 0)), False),
        (
            {"token_count_thinking_framing": 30, "token_count_tool_framing": 50},
            _BASETEN_THINKING_ROW,
            ((0, 50, 0, 50), (30, 80, 30, 80)),
            True,
        ),
        ({"token_count_tool_framing": 50}, _BASETEN_THINKING_ROW, ((0, 50, 0, 50), (0, 50, 0, 50)), False),
        (
            {"token_count_framing": 10, "token_count_thinking_switches": ["reasoning_effort", "thinking"]},
            _BASETEN_THINKING_ROW,
            ((10, 10, 10, 10), (24, 24, 24, 24)),
            True,
        ),
        (
            {"token_count_tool_framing": 50, "token_count_responses_thinking_switches": ["reasoning.effort"]},
            _BASETEN_THINKING_ROW,
            ((0, 50, 0, 50), (24, 74, 24, 74)),
            True,
        ),
        (
            {"token_count_framing": 10, "token_count_thinking_switches": ["enable-thinking"]},
            _BASETEN_THINKING_ROW,
            ((10, 10, 10, 10), (10, 10, 10, 10)),
            False,
        ),
        ({"token_count_responses_framing": 40}, _BASETEN_THINKING_ROW, ((0, 0, 40, 40), (0, 0, 40, 40)), False),
        ({"token_count_thinking_framing": "30"}, _BASETEN_THINKING_ROW, ((0, 0, 0, 0), (24, 24, 24, 24)), True),
        (
            {"token_count_framing": 30, "token_count_thinking_framing": 50},
            _BASETEN_THINKING_ROW,
            ((30, 30, 30, 30), (50, 50, 50, 50)),
            True,
        ),
        (
            {"token_count_framing": 30, "token_count_non_thinking_framing": 12, "token_count_thinking_framing": 50},
            {},
            ((12, 12, 12, 12), (50, 50, 50, 50)),
            False,
        ),
        ({"token_count_thinking_framing": 30}, {"token_count_framing": 23}, ((23, 23, 23, 23), (30, 30, 30, 30)), False),
        (
            {"token_count_thinking_on_by_default": False},
            {"token_count_framing": 23, "token_count_thinking_framing": 23, "token_count_thinking_on_by_default": True},
            ((0, 0, 0, 0), (23, 23, 23, 23)),
            False,
        ),
    ],
)
def test_a_deployment_thinking_key_takes_the_rest_from_the_cost_map_and_an_older_key_alone_replaces_it(
    configured: dict[str, object],
    default: dict[str, object],
    expected: tuple[tuple[int, int, int, int], tuple[int, int, int, int]],
    thinks_by_default: bool,
) -> None:
    settings: Final = resolve_token_count_settings(
        configured=configured, default=default, deployment_region=_in_us_west_2
    )
    assert (_hidden_prompts(settings), _hidden_prompts(settings, thinking=True)) == expected
    assert settings.thinks_by_default is thinks_by_default


def test_a_thinking_total_below_the_non_thinking_one_never_takes_the_hidden_prompt_below_zero() -> None:
    settings: Final = resolve_token_count_settings(
        configured={
            "token_count_thinking_framing": 5,
            "token_count_non_thinking_framing": 20,
            "token_count_tool_framing": 2,
        },
        default={},
        deployment_region=_in_us_west_2,
    )
    assert (_hidden_prompts(settings), _hidden_prompts(settings, thinking=True)) == ((20, 2, 20, 2), (5, 0, 5, 0))


_TURN_FRAMED_COST_MAP: Final = {
    "token_count_framing": 161,
    "token_count_user_turn_framing": 3,
    "token_count_tool_call_framing": 22,
}


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, TurnFraming(user_turn=3, tool_call=22)),
        ({"token_count_user_turn_framing": 5}, TurnFraming(user_turn=5, tool_call=22)),
        ({"token_count_tool_call_framing": 0}, TurnFraming(user_turn=3, tool_call=0)),
        ({"token_count_framing": 500}, TurnFraming()),
        ({"token_count_framing": 500, "token_count_user_turn_framing": 7}, TurnFraming(user_turn=7)),
        ({"token_count_tool_framing": 250}, TurnFraming(user_turn=3, tool_call=22)),
        ({"token_count_user_turn_framing": -1, "token_count_tool_call_framing": "22"}, TurnFraming(3, 22)),
    ],
)
def test_an_operator_flat_framing_replaces_the_turn_framing_like_every_built_in_value(
    configured: dict[str, object], expected: TurnFraming
) -> None:
    settings: Final = resolve_token_count_settings(
        configured=configured, default=_TURN_FRAMED_COST_MAP, deployment_region=_in_us_west_2
    )
    assert settings.turn_framing == expected


def test_no_setting_anywhere_means_the_model_counts_itself_without_framing() -> None:
    assert resolve_token_count_settings(
        configured={}, default={}, deployment_region=_in_us_west_2
    ) == TokenCountSettings(framing=None, count_model=None)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("kimi_k3", "kimi_k3"), ("cl100k_base", None), (None, None), (True, None)],
)
def test_only_a_tokenizer_litellm_ships_is_taken_from_the_cost_map(value: object, expected: str | None) -> None:
    settings: Final = resolve_token_count_settings(
        configured={}, default={"token_count_tokenizer": value}, deployment_region=_in_us_west_2
    )
    assert settings.tokenizer == expected


def _counted(source: str | None, model_used: str = "us.anthropic.claude-opus-5-5") -> TokenCountResponse:
    return TokenCountResponse(
        total_tokens=7,
        request_model="sonnet",
        model_used=model_used,
        tokenizer_type="bedrock_api",
        count_source=source,
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (None, {}),
        ("provider", {"litellm_count_source": "provider"}),
        ("local_estimate", {"litellm_count_source": "local_estimate"}),
        (
            "token_count_model",
            {"litellm_count_source": "token_count_model", "litellm_count_model": "us.anthropic.claude-opus-5-5"},
        ),
    ],
)
def test_count_source_fields_name_the_counting_model_only_when_token_count_model_counted(
    source: str | None, expected: dict[str, str]
) -> None:
    assert count_source_fields(_counted(source)) == expected


def test_every_shipped_token_count_model_resolves_to_a_mapped_aws_model() -> None:
    cost_map: Final = json.loads(_COST_MAP.read_text())
    aws_models: Final = frozenset(
        get_bedrock_base_model(name)
        for name, entry in cost_map.items()
        if isinstance(entry, dict) and entry.get("litellm_provider") in ("bedrock", "bedrock_converse")
    )
    count_models: Final = {
        name: entry["token_count_model"]
        for name, entry in cost_map.items()
        if isinstance(entry, dict) and "token_count_model" in entry
    }
    assert count_models
    for name, count_model in count_models.items():
        model: Final = count_model["model"]
        assert get_bedrock_base_model(model) in aws_models
        assert cost_map[name]["litellm_provider"] in ("bedrock", "bedrock_converse", "bedrock_mantle")
        assert "region" not in count_model or count_model["region"].strip()


_UPSTREAM_404: Final = {
    "type": "error",
    "request_id": "req_upstream",
    "error": {"type": "not_found_error", "message": "The model 'anthropic.claude-opus-5-5' does not exist"},
}


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            json.dumps(_UPSTREAM_404),
            {
                **_UPSTREAM_404,
                "error": {
                    "type": "not_found_error",
                    "message": "The model 'anthropic.claude-opus-5-5' does not exist. Enable eu-west-1",
                },
            },
        ),
        (json.dumps({"message": "Too many tokens"}), "Too many tokens. Enable eu-west-1"),
        ("scripted 404", "scripted 404. Enable eu-west-1"),
        (
            "Credential should be scoped to a valid region. ",
            "Credential should be scoped to a valid region. Enable eu-west-1",
        ),
    ],
)
def test_hint_lands_in_the_upstream_error_message_and_keeps_its_envelope(message: str, expected: object) -> None:
    hinted: Final = ProviderCountFailure(status_code=404, message=message).with_hint("Enable eu-west-1")

    assert (json.loads(hinted.message) if isinstance(expected, dict) else hinted.message) == expected
    assert hinted.status_code == 404


def test_hint_stays_off_an_error_raised_before_any_provider_call() -> None:
    message: Final = "Invalid request for token counting: LiteLLM cannot count a tool of type 'mcp' for this model"
    failure: Final = ProviderCountFailure(status_code=400, message=message, rejected_before_provider_call=True)

    assert failure.with_hint("Enable eu-west-1").message == message
