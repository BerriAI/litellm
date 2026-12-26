"""
Tests for litellm.llms.gigachat.utils
"""

import pytest

from litellm.llms.gigachat.utils import convert_usage, get_api_base
from litellm.types.utils import PromptTokensDetailsWrapper, Usage


@pytest.mark.parametrize(
    ("explicit_base", "env_base", "expected_base"),
    [
        (None, None, "https://api.giga.chat/v1"),
        (None, "https://env.example/v1/", "https://env.example/v1"),
        ("https://explicit.example/v1/", "https://env.example/v1", "https://explicit.example/v1"),
    ],
)
def test_get_api_base_precedence(
    monkeypatch: pytest.MonkeyPatch,
    explicit_base: str | None,
    env_base: str | None,
    expected_base: str,
) -> None:
    if env_base is None:
        monkeypatch.delenv("GIGACHAT_API_BASE", raising=False)
    else:
        monkeypatch.setenv("GIGACHAT_API_BASE", env_base)

    assert get_api_base(explicit_base) == expected_base, (
        "GigaChat REST migration, 2026-12-04: "
        "https://developers.sber.ru/docs/ru/gigachat/api/reference/rest/gigachat-api"
    )


class TestConvertUsage:
    def test_basic_usage_without_precached(self):
        """Test convert_usage with standard tokens, no precached prompt tokens."""
        result = convert_usage(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }
        )

        assert result == Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=None,
        )

    def test_usage_with_precached_prompt_tokens(self):
        """GigaChat's prompt_tokens and total_tokens exclude cached tokens (docs example:
        prompt_tokens=1, precached_prompt_tokens=37, total_tokens=5), so OpenAI-convention
        usage adds precached back in and surfaces it as cached_tokens."""
        result = convert_usage(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "precached_prompt_tokens": 3,
                "total_tokens": 15,
            }
        )

        assert result == Usage(
            prompt_tokens=13,
            completion_tokens=5,
            total_tokens=18,
            prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=3),
        )

    def test_zero_precached_prompt_tokens(self):
        """Test convert_usage with zero precached_prompt_tokens does not create details wrapper."""
        result = convert_usage(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "precached_prompt_tokens": 0,
                "total_tokens": 15,
            }
        )

        assert result == Usage(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_tokens_details=None,
        )

    def test_missing_optional_fields(self):
        """Test convert_usage with missing optional fields defaults to zero."""
        result = convert_usage(
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }
        )

        assert result.prompt_tokens == 10
        assert result.completion_tokens == 5
        assert result.total_tokens == 15
        assert result.prompt_tokens_details is None
