from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy.common_utils.token_count_settings import (
    ALL_THINKING_SWITCHES,
    DEFAULT_RESPONSES_THINKING_SWITCHES,
)
from litellm.proxy.common_utils.token_count_thinking import ChatCount, CountedDeployment, ResponsesCount, thinks
from litellm.types.token_count import TokenCountThinkingSwitch


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, True),
        ({"reasoning_effort": "none"}, False),
        ({"thinking": {"type": "disabled"}}, False),
        ({"extra_body": {"reasoning": {"enabled": False}}}, False),
        ({"reasoning": {"effort": "none"}, "extra_body": {"reasoning": {"effort": "high"}}}, True),
    ],
)
def test_a_deployment_with_no_known_provider_reads_thinking_from_the_request_as_sent(
    params: Mapping[str, object], expected: bool
) -> None:
    deployment: Final = CountedDeployment(
        model="self-hosted-deepseek",
        custom_llm_provider=None,
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ChatCount(params=params), deployment) is expected


@pytest.mark.parametrize(
    ("deployment_params", "request_body", "host_switches", "expected"),
    [
        ({"extra_body": {"reasoning": {"effort": "none"}}}, {}, ALL_THINKING_SWITCHES, False),
        ({}, {"reasoning": {"effort": "none"}, "extra_body": {"reasoning": {"effort": "high"}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"reasoning_effort": "none"}, ALL_THINKING_SWITCHES, False),
        ({}, {"extra_body": {"chat_template_kwargs": {"thinking": False}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"extra_body": {"reasoning": {"enabled": False}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"chat_template_kwargs": {"thinking": False}}, ALL_THINKING_SWITCHES, True),
        ({"reasoning_effort": "none"}, {"reasoning": {"summary": "auto"}}, ALL_THINKING_SWITCHES, True),
        ({"reasoning_effort": "none"}, {}, ALL_THINKING_SWITCHES, False),
        ({}, {"reasoning": {"effort": "none"}}, frozenset(), False),
    ],
)
def test_a_native_responses_count_reads_thinking_from_the_body_the_host_receives(
    deployment_params: Mapping[str, object],
    request_body: Mapping[str, object],
    host_switches: frozenset[TokenCountThinkingSwitch],
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="deepseek-v4.1-flash",
        custom_llm_provider="openai",
        params=deployment_params,
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=host_switches,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected


@pytest.mark.parametrize(
    ("request_body", "declared_levels", "expected"),
    [
        ({"reasoning": {"effort": "none"}}, ["high"], True),
        ({"reasoning_effort": "none"}, ["high"], True),
        ({"reasoning": {"effort": "none", "summary": "auto"}}, ["high"], True),
        ({"reasoning": {"effort": "none"}}, ["none", "high"], False),
        ({"reasoning": {"effort": "none"}}, None, False),
        ({"reasoning_effort": {"effort": "none"}}, None, False),
        ({"reasoning_effort": {"effort": "none", "summary": "auto"}}, ["none", "high"], False),
        ({"reasoning_effort": {"effort": "none"}}, ["high"], True),
        ({"reasoning_effort": {"effort": "high"}}, None, True),
    ],
)
def test_a_native_responses_count_reads_the_reasoning_level_the_deployment_lets_through(
    request_body: Mapping[str, object],
    declared_levels: list[str] | None,
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="accounts/fireworks/models/deepseek-v4p1-flash-1017",
        custom_llm_provider="fireworks_ai",
        params={},
        model_info=None if declared_levels is None else {"reasoning_effort_levels": declared_levels},
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected


_REASONING_OBJECT_SWITCHES: Final[frozenset[TokenCountThinkingSwitch]] = frozenset(
    {"reasoning.effort", "reasoning.enabled"}
)


@pytest.mark.parametrize(
    ("request_body", "responses_host_switches", "expected"),
    [
        ({"reasoning": {"enabled": False}}, _REASONING_OBJECT_SWITCHES, False),
        ({"reasoning": {"enabled": False}}, DEFAULT_RESPONSES_THINKING_SWITCHES, True),
        ({"extra_body": {"reasoning": {"enabled": False}}}, _REASONING_OBJECT_SWITCHES, False),
        ({"reasoning": {"enabled": True}}, _REASONING_OBJECT_SWITCHES, True),
        ({"reasoning": {"effort": "none"}}, frozenset({"reasoning.enabled"}), True),
        ({"reasoning": {"effort": "none"}}, _REASONING_OBJECT_SWITCHES, False),
    ],
)
def test_a_native_responses_count_reads_only_the_fields_the_host_reads_on_its_responses_endpoint(
    request_body: Mapping[str, object],
    responses_host_switches: frozenset[TokenCountThinkingSwitch],
    expected: bool,
) -> None:
    deployment: Final = CountedDeployment(
        model="deepseek-v4.1-flash",
        custom_llm_provider="openai",
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=responses_host_switches,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected
