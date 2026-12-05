from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy.common_utils.token_count_settings import ALL_THINKING_SWITCHES
from litellm.proxy.common_utils.token_count_thinking import ChatCount, CountedDeployment, thinks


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
