from unittest.mock import patch

import pytest

from litellm.llms.anthropic.common_utils import supports_anthropic_cache_control

_BEDROCK_PROFILE_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"


@pytest.mark.parametrize(
    ("model", "model_info", "live_supports", "expected"),
    [
        (
            _BEDROCK_PROFILE_ARN,
            {"base_model": "anthropic.claude-sonnet-5-5", "supports_prompt_caching": True},
            False,
            True,
        ),
        (
            _BEDROCK_PROFILE_ARN,
            {"base_model": "anthropic.claude-sonnet-5-5"},
            True,
            True,
        ),
        (
            _BEDROCK_PROFILE_ARN,
            {"base_model": "anthropic.claude-sonnet-5-5", "supports_prompt_caching": False},
            True,
            False,
        ),
        (
            _BEDROCK_PROFILE_ARN,
            {"base_model": "amazon.nova-pro-v1:0", "supports_prompt_caching": True},
            True,
            False,
        ),
        (
            _BEDROCK_PROFILE_ARN,
            {"supports_prompt_caching": True},
            True,
            False,
        ),
        (
            _BEDROCK_PROFILE_ARN,
            {"base_model": "   ", "supports_prompt_caching": True},
            True,
            False,
        ),
    ],
)
def test_supports_anthropic_cache_control_uses_base_model_for_bedrock_arn(
    model, model_info, live_supports, expected
):
    with (
        patch("litellm.utils.supports_prompt_caching", return_value=live_supports) as mock_supports,
        patch("litellm.utils.get_model_info", side_effect=Exception("unmapped")),
    ):
        result = supports_anthropic_cache_control(
            model=model,
            custom_llm_provider="bedrock",
            model_info=model_info,
        )
    assert result is expected
    if model_info.get("base_model") == "anthropic.claude-sonnet-5-5" and "supports_prompt_caching" not in model_info:
        mock_supports.assert_called_once_with(
            model="anthropic.claude-sonnet-5-5",
            custom_llm_provider="bedrock",
        )
