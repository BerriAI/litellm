from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy.common_utils.token_count_settings import ALL_THINKING_SWITCHES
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
        additional_drop_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
    )

    assert thinks(ChatCount(params=params), deployment) is expected


@pytest.mark.parametrize(
    ("deployment_params", "request_body", "host_switches", "expected"),
    [
        ({"extra_body": {"reasoning": {"effort": "none"}}}, {}, ALL_THINKING_SWITCHES, False),
        ({}, {"reasoning": {"effort": "none"}, "extra_body": {"reasoning": {"effort": "high"}}}, ALL_THINKING_SWITCHES, True),
        ({}, {"reasoning_effort": "none"}, ALL_THINKING_SWITCHES, False),
        ({}, {"extra_body": {"chat_template_kwargs": {"thinking": False}}}, ALL_THINKING_SWITCHES, False),
        ({}, {"extra_body": {"chat_template_kwargs": {"thinking": False}}}, frozenset({"reasoning_effort"}), True),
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
        additional_drop_params=(),
        thinks_by_default=True,
        host_switches=host_switches,
    )

    assert thinks(ResponsesCount(request=request_body, native=True), deployment) is expected
