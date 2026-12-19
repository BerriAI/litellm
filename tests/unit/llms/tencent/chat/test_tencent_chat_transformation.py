import logging
from typing import Final
from unittest.mock import patch

import pytest

from litellm._logging import verbose_logger
from litellm.llms.tencent.chat.transformation import TencentChatConfig


def test_supported_openai_params_includes_thinking_and_reasoning_effort():
    config = TencentChatConfig()

    with patch(
        "litellm.llms.tencent.chat.transformation.supports_reasoning",
        return_value=True,
    ):
        params = config.get_supported_openai_params(model="tencent/deepseek-v4-pro")

    assert "thinking" in params
    assert "reasoning_effort" in params
    assert "stream" in params
    assert "temperature" in params


def test_supported_openai_params_excludes_thinking_without_reasoning_support():
    config = TencentChatConfig()

    with patch(
        "litellm.llms.tencent.chat.transformation.supports_reasoning",
        return_value=False,
    ):
        params = config.get_supported_openai_params(model="tencent/non-reasoning-model")

    assert "thinking" not in params
    assert "reasoning_effort" not in params
    assert "stream" in params


def test_map_openai_params_passes_thinking_dict_through():
    config = TencentChatConfig()
    with patch(
        "litellm.llms.tencent.chat.transformation.supports_reasoning",
        return_value=True,
    ):
        result = config.map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": 1024}},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

    assert "thinking" not in result
    assert result["extra_body"]["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_map_openai_params_converts_reasoning_effort_to_thinking():
    config = TencentChatConfig()
    with patch(
        "litellm.llms.tencent.chat.transformation.supports_reasoning",
        return_value=True,
    ):
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "medium"},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

    assert "thinking" not in result
    assert result["extra_body"]["thinking"] == {"type": "enabled"}


def test_map_openai_params_none_reasoning_effort_disables_thinking():
    config = TencentChatConfig()
    with patch(
        "litellm.llms.tencent.chat.transformation.supports_reasoning",
        return_value=True,
    ):
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "none"},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

    assert "thinking" not in result
    assert result["extra_body"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in result


def test_map_openai_params_thinking_priority_over_reasoning_effort():
    config = TencentChatConfig()
    with patch(
        "litellm.llms.tencent.chat.transformation.supports_reasoning",
        return_value=True,
    ):
        result = config.map_openai_params(
            non_default_params={
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "reasoning_effort": "high",
            },
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

    assert "thinking" not in result
    assert result["extra_body"]["thinking"] == {"type": "enabled", "budget_tokens": 2048}


def test_map_openai_params_extracts_thinking_and_effort_from_optional_params():
    config = TencentChatConfig()
    result = config.map_openai_params(
        non_default_params={},
        optional_params={"thinking": {"type": "enabled"}, "reasoning_effort": "medium"},
        model="tencent/deepseek-v4-pro",
        drop_params=False,
    )

    assert "thinking" not in result
    assert result["extra_body"]["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in result


def test_map_openai_params_overwrites_existing_extra_body():
    """The map layer assigns extra_body directly; get_optional_params merges it
    with user-supplied extra params downstream (utils.py provider overrides)."""
    config = TencentChatConfig()
    result = config.map_openai_params(
        non_default_params={},
        optional_params={
            "thinking": {"type": "enabled"},
            "extra_body": {"custom_flag": True},
        },
        model="tencent/deepseek-v4-pro",
        drop_params=False,
    )

    assert result["extra_body"] == {"thinking": {"type": "enabled"}}


def test_get_optional_params_merges_thinking_with_user_extra_body(local_model_cost_map):
    """End-to-end at the get_optional_params layer: a user-supplied extra_body
    and the mapped thinking payload must coexist in the final extra_body."""
    from litellm.utils import get_optional_params

    result = get_optional_params(
        model="tencent/deepseek-v4-pro",
        custom_llm_provider="tencent",
        messages=[{"role": "user", "content": "hi"}],
        thinking={"type": "enabled"},
        extra_body={"custom_flag": True},
    )

    assert result["extra_body"]["thinking"] == {"type": "enabled"}
    assert result["extra_body"]["custom_flag"] is True


def test_transform_request_never_passes_thinking_as_top_level_kwarg():
    """
    Regression test: tencent routes through the OpenAI SDK's
    chat.completions.create(**data), which raises TypeError on unknown kwargs.
    `thinking` must be nested inside extra_body, never top-level.
    """
    config = TencentChatConfig()
    optional_params = config.map_openai_params(
        non_default_params={"thinking": {"type": "enabled", "budget_tokens": 1024}},
        optional_params={},
        model="tencent/deepseek-v4-pro",
        drop_params=False,
    )

    data = config.transform_request(
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "thinking" not in data
    assert data["extra_body"]["thinking"] == {"type": "enabled", "budget_tokens": 1024}


class TestReasoningEffortLevelsForwarded:
    @pytest.mark.parametrize("effort", ["low", "high", "max"])
    def test_level_forwarded_verbatim_without_thinking_override(self, effort):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": effort},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

        assert result["reasoning_effort"] == effort
        assert "extra_body" not in result

    def test_level_survives_transform_request(self):
        config = TencentChatConfig()
        optional_params = config.map_openai_params(
            non_default_params={"reasoning_effort": "low"},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

        data = config.transform_request(
            model="deepseek-v4-pro",
            messages=[{"role": "user", "content": "hi"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )

        assert data["reasoning_effort"] == "low"

    def test_medium_keeps_legacy_thinking_conversion(self):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "medium"},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

        assert "reasoning_effort" not in result
        assert result["extra_body"]["thinking"] == {"type": "enabled"}

    def test_adaptive_only_model_keeps_coercion_for_levels(self, local_model_cost_map):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "low"},
            optional_params={},
            model="tencent/minimax-m3",
            drop_params=False,
        )

        assert "reasoning_effort" not in result
        assert result["extra_body"]["thinking"] == {"type": "adaptive"}


class TestAdaptiveThinkingCoercion:
    """
    Models flagged `supports_adaptive_thinking` in the cost map (e.g.
    tencent/minimax-m3) only accept thinking.type "adaptive"/"disabled" —
    "enabled" returns a 400 from TokenHub.
    Ref: https://www.tencentcloud.com/document/product/1300/82345
    """

    def test_reasoning_effort_maps_to_adaptive_for_adaptive_only_model(self, local_model_cost_map):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "medium"},
            optional_params={},
            model="tencent/minimax-m3",
            drop_params=False,
        )

        assert result["extra_body"]["thinking"] == {"type": "adaptive"}

    def test_explicit_enabled_thinking_coerced_to_adaptive(self, local_model_cost_map):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": 4096}},
            optional_params={},
            model="tencent/minimax-m3",
            drop_params=False,
        )

        assert result["extra_body"]["thinking"] == {"type": "adaptive", "budget_tokens": 4096}

    @pytest.mark.parametrize("budget, warned", (("high", 1), (4096, 0)), ids=("non-integer", "integer"))
    def test_enabled_thinking_on_adaptive_only_model_warns_only_when_the_budget_is_dropped(
        self, local_model_cost_map, budget: object, warned: int, caplog: pytest.LogCaptureFixture
    ):
        with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
            result: Final = TencentChatConfig().map_openai_params(
                non_default_params={"thinking": {"type": "enabled", "budget_tokens": budget}},
                optional_params={},
                model="tencent/minimax-m3",
                drop_params=False,
            )

        warnings: Final = tuple(
            r.getMessage()
            for r in caplog.records
            if r.levelno == logging.WARNING and f"Dropping thinking.budget_tokens={budget!r}" in r.getMessage()
        )
        assert result["extra_body"]["thinking"]["type"] == "adaptive"
        assert result["extra_body"]["thinking"].get("budget_tokens") == (None if warned else budget)
        assert len(warnings) == warned

    def test_disabled_thinking_kept_for_adaptive_only_model(self, local_model_cost_map):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"thinking": {"type": "disabled"}},
            optional_params={},
            model="tencent/minimax-m3",
            drop_params=False,
        )

        assert result["extra_body"]["thinking"] == {"type": "disabled"}

    def test_none_reasoning_effort_disables_thinking_for_adaptive_only_model(self, local_model_cost_map):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "none"},
            optional_params={},
            model="tencent/minimax-m3",
            drop_params=False,
        )

        assert result["extra_body"]["thinking"] == {"type": "disabled"}

    def test_non_adaptive_model_keeps_enabled(self, local_model_cost_map):
        config = TencentChatConfig()
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "medium"},
            optional_params={},
            model="tencent/deepseek-v4-pro",
            drop_params=False,
        )

        assert "reasoning_effort" not in result
        assert result["extra_body"]["thinking"] == {"type": "enabled"}

    def test_unmapped_model_keeps_enabled(self):
        """Models absent from the cost map never get coerced."""
        config = TencentChatConfig()
        assert config._is_adaptive_thinking_model("tencent/no-such-model") is False


def test_get_complete_url_default():
    config = TencentChatConfig()

    url = config.get_complete_url(
        api_base=None,
        api_key=None,
        model="tencent/deepseek-v4-pro",
        optional_params={},
        litellm_params={},
    )

    assert url == "https://tokenhub-intl.tencentcloudmaas.com/v1/chat/completions"


def test_get_complete_url_strips_trailing_slash():
    config = TencentChatConfig()

    url = config.get_complete_url(
        api_base="https://tokenhub-intl.tencentcloudmaas.com/v1/",
        api_key=None,
        model="tencent/deepseek-v4-pro",
        optional_params={},
        litellm_params={},
    )

    assert url == "https://tokenhub-intl.tencentcloudmaas.com/v1/chat/completions"


def test_get_complete_url_custom_base_preserves_v1():
    config = TencentChatConfig()

    url = config.get_complete_url(
        api_base="https://tokenhub.tencentcloudmaas.com/v1",
        api_key=None,
        model="tencent/deepseek-v4-pro",
        optional_params={},
        litellm_params={},
    )

    assert url == "https://tokenhub.tencentcloudmaas.com/v1/chat/completions"


def test_get_complete_url_adds_v1_to_custom_base():
    config = TencentChatConfig()

    url = config.get_complete_url(
        api_base="https://tokenhub.tencentcloudmaas.com",
        api_key=None,
        model="tencent/deepseek-v4-pro",
        optional_params={},
        litellm_params={},
    )

    assert url == "https://tokenhub.tencentcloudmaas.com/v1/chat/completions"


def test_get_complete_url_does_not_append_to_full_url():
    config = TencentChatConfig()

    url = config.get_complete_url(
        api_base="https://tokenhub.tencentcloudmaas.com/v1/chat/completions",
        api_key=None,
        model="tencent/deepseek-v4-pro",
        optional_params={},
        litellm_params={},
    )

    assert url == "https://tokenhub.tencentcloudmaas.com/v1/chat/completions"


def test_provider_info_falls_back_to_default_base():
    config = TencentChatConfig()

    with patch("litellm.llms.tencent.chat.transformation.get_secret_str", return_value=None):
        api_base, api_key = config._get_openai_compatible_provider_info(api_base=None, api_key="sk-arg")

    assert api_base == "https://tokenhub-intl.tencentcloudmaas.com/v1"
    assert api_key == "sk-arg"


def test_provider_info_reads_env_secrets():
    config = TencentChatConfig()

    secrets = {"TENCENT_API_BASE": "https://env.tencent/v1", "TENCENT_API_KEY": "sk-env"}
    with patch(
        "litellm.llms.tencent.chat.transformation.get_secret_str",
        side_effect=lambda key: secrets.get(key),
    ):
        api_base, api_key = config._get_openai_compatible_provider_info(api_base=None, api_key=None)

    assert api_base == "https://env.tencent/v1"
    assert api_key == "sk-env"
