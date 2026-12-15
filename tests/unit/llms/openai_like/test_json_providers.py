"""
Tests for JSON-based provider configuration system.
"""

import os
import sys
from collections.abc import Callable, Mapping
from typing import Final

try:
    import pytest
except ImportError:
    # pytest not available, will run as standalone script
    pytest = None

# Add workspace to path
workspace_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
sys.path.insert(0, workspace_path)


_SHIPPED_ROWS_THAT_DROP_TOOLS_WITHOUT_SAYING_SO: Final = frozenset(
    """
    aihubmix/agnes-2.5-flash aihubmix/agnes-2.5-pro aihubmix/ernie-5.1 aihubmix/gemma-4-26b-a4b-it
    aihubmix/gemma-4-31b-it aihubmix/glm-5v-turbo aihubmix/mai-thinking-1 aihubmix/mimo-v2-omni
    aihubmix/mimo-v2-pro aihubmix/step-3.7-flash empiriolabs/aplomb-1 empiriolabs/perplexity-advanced-deep-research
    empiriolabs/perplexity-deep-research empiriolabs/perplexity-pro-search empiriolabs/perplexity-sonar
    empiriolabs/perplexity-sonar-pro empiriolabs/perplexity-sonar-reasoning-pro gmi/MiniMaxAI/MiniMax-M2
    gmi/MiniMaxAI/MiniMax-M2.1 gmi/MiniMaxAI/MiniMax-M2.5 gmi/MiniMaxAI/MiniMax-M2.7 gmi/MiniMaxAI/MiniMax-M3
    gmi/MiniMaxAI/MiniMax-M3.1-Flash gmi/Qwen/Qwen3-235B-A22B-FP8 gmi/Qwen/Qwen3-235B-A22B-Instruct-2507-FP8
    gmi/Qwen/Qwen3-235B-A22B-Thinking-2507-FP8 gmi/Qwen/Qwen3-30B-A3B gmi/Qwen/Qwen3-32B-FP8
    gmi/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 gmi/Qwen/Qwen3-Next-80B-A3B-Instruct
    gmi/Qwen/Qwen3-Next-80B-A3B-Thinking gmi/Qwen/Qwen3-VL-235B-A22B-Instruct-FP8 gmi/Qwen/Qwen3.5-122B-A10B
    gmi/Qwen/Qwen3.5-27B gmi/Qwen/Qwen3.5-35B-A3B gmi/Qwen/Qwen3.5-397B-A17B gmi/Qwen/Qwen3.6-35B-A3B
    gmi/Qwen/Qwen3.6-Plus gmi/Qwen/Qwen3.6-Plus-2026-04-02 gmi/Qwen/Qwen3.7-Max gmi/Qwen/Qwen3.8-27B
    gmi/Qwen/Qwen3.8-Flash gmi/Qwen/Qwen3.8-Max gmi/Qwen/Qwen3.8-Max-0902 gmi/XiaomiMiMo/MiMo-V2.5
    gmi/XiaomiMiMo/MiMo-V2.5-Pro gmi/XiaomiMiMo/MiMo-V2.6-Flash gmi/XiaomiMiMo/MiMo-V2.6-Pro
    gmi/deepseek-ai/DeepSeek-Prover-V2-671B gmi/deepseek-ai/DeepSeek-R1 gmi/deepseek-ai/DeepSeek-R1-0528
    gmi/deepseek-ai/DeepSeek-R1-Distill-Llama-70B gmi/deepseek-ai/DeepSeek-R1-Distill-Llama-8B
    gmi/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B gmi/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
    gmi/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B gmi/deepseek-ai/DeepSeek-V3.1
    gmi/deepseek-ai/DeepSeek-V3.1-Terminus gmi/deepseek-ai/DeepSeek-V3.2-Exp gmi/deepseek-ai/DeepSeek-V3.2-Speciale
    gmi/deepseek-ai/DeepSeek-V4-Flash gmi/deepseek-ai/DeepSeek-V4-Flash-0731 gmi/deepseek-ai/DeepSeek-V4-Pro-0813
    gmi/deepseek-ai/DeepSeek-V4.1-Flash gmi/deepseek-ai/deepseek-v4-flash-vision-exp
    gmi/deepseek-ai/deepseek-v4.1-flash-1017 gmi/gmicloud/Ripple-65B-Preview
    gmi/google/gemini-3.1-flash-lite-preview gmi/google/gemini-3.1-pro-preview gmi/google/gemini-3.5-flash
    gmi/google/gemini-3.5-flash-lite gmi/google/gemini-3.6-flash gmi/google/gemini-3.7-flash
    gmi/google/gemini-3.8-flash gmi/google/gemini-4-argon gmi/google/gemini-4-carbon gmi/google/gemini-4-hydrogen
    gmi/google/gemma-4-26b-a4b-it gmi/google/gemma-4-31b-it gmi/meta-llama/Llama-3.3-70B-Instruct
    gmi/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 gmi/meta-llama/Llama-4-Scout-17B-16E-Instruct
    gmi/moonshotai/Kimi-K2-Instruct-0905 gmi/moonshotai/Kimi-K2-Thinking gmi/moonshotai/Kimi-K2.5
    gmi/moonshotai/Kimi-K2.6 gmi/moonshotai/kimi-k2.7-code gmi/moonshotai/kimi-k2.7-code-highspeed
    gmi/moonshotai/kimi-k3 gmi/moonshotai/kimi-k3.1-pro gmi/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
    gmi/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 gmi/nvidia/nemotron-3-ultra-550b-a55b gmi/openai/gpt-5.4
    gmi/openai/gpt-5.4-mini gmi/openai/gpt-5.4-nano gmi/openai/gpt-5.4-pro gmi/openai/gpt-5.5
    gmi/openai/gpt-5.6-luna gmi/openai/gpt-5.6-sol gmi/openai/gpt-5.6-terra gmi/openai/gpt-6-astra
    gmi/openai/gpt-6-luna gmi/openai/gpt-6-sol gmi/openai/gpt-6.1-sol gmi/openai/gpt-oss-120b
    gmi/openai/gpt-oss-20b gmi/stepfun-ai/Step-3.7-Flash gmi/stepfun-ai/Step-5-Preview gmi/tencent/HunyuanOCR
    gmi/tencent/hy3-preview gmi/x-ai/grok-4.5 gmi/xai/grok4.6 gmi/xai/grok4.7 gmi/zai-org/GLM-4.5-Air-FP8
    gmi/zai-org/GLM-4.5-FP8 gmi/zai-org/GLM-4.6 gmi/zai-org/GLM-4.7-FP8 gmi/zai-org/GLM-4.7-Flash
    gmi/zai-org/GLM-5-FP8 gmi/zai-org/GLM-5.1-FP8 gmi/zai-org/GLM-5.2-FP8 gmi/zai-org/GLM-5.3
    gmi/zai-org/GLM-5.3-Flash llamagate/llava-7b sarvam/sarvam-m zerogpu/LFM2.5-1.2B-Instruct
    zerogpu/LFM2.5-1.2B-Thinking zerogpu/llama-3.2-3b-instruct-fast
    """.split()
)


def _drops_tools_without_saying_so(key: str, row: "Mapping[str, object]") -> bool:
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider: Final = JSONProviderRegistry.get(str(row.get("litellm_provider")))
    if provider is None or row.get("mode") != "chat" or row.get("supports_function_calling") is not None:
        return False
    model: Final = key.removeprefix(f"{provider.slug}/")
    return "tools" not in create_config_class(provider)().get_supported_openai_params(model)


class TestJSONProviderLoader:
    """Test JSON provider loading and configuration"""

    def test_load_json_providers(self):
        """Test that JSON providers load correctly"""
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        # Verify publicai is loaded
        assert JSONProviderRegistry.exists("publicai")

        # Get publicai config
        publicai = JSONProviderRegistry.get("publicai")
        assert publicai is not None
        assert publicai.base_url == "https://api.publicai.co/v1"
        assert publicai.api_key_env == "PUBLICAI_API_KEY"
        assert publicai.api_base_env == "PUBLICAI_API_BASE"
        assert publicai.param_mappings.get("max_completion_tokens") == "max_tokens"

    def test_dynamic_config_generation(self):
        """Test dynamic config class creation"""
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("publicai")
        config_class = create_config_class(provider)
        config = config_class()

        # Test API info resolution
        api_base, api_key = config.get_openai_compatible_provider_info(None, None)
        assert api_base == "https://api.publicai.co/v1"

        # Test with custom base
        api_base, api_key = config.get_openai_compatible_provider_info("https://custom.api.com", "test-key")
        assert api_base == "https://custom.api.com"
        assert api_key == "test-key"

    def test_parameter_mapping(self):
        """Test parameter mapping works"""
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("publicai")
        config_class = create_config_class(provider)
        config = config_class()

        # Test parameter mapping
        optional_params = {}
        non_default_params = {"max_completion_tokens": 100, "temperature": 0.7}
        result = config.map_openai_params(non_default_params, optional_params, "gpt-4", False)

        # max_completion_tokens should be mapped to max_tokens
        assert "max_tokens" in result
        assert result["max_tokens"] == 100
        assert "max_completion_tokens" not in result

        # temperature should be passed through
        assert result["temperature"] == 0.7

    def test_supported_params(self):
        """Test that config returns supported params"""
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("publicai")
        config_class = create_config_class(provider)
        config = config_class()

        # Get supported params
        supported = config.get_supported_openai_params("gpt-4")

        # Should have standard OpenAI params
        assert isinstance(supported, list)
        assert len(supported) > 0

    def test_tool_params_excluded_when_function_calling_not_supported(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        """Test that tool-related params are excluded for models the model map marks as not
        supporting function calling. Regression test for https://github.com/BerriAI/litellm/issues/21125
        """
        import litellm
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        monkeypatch.setitem(
            litellm.model_cost,
            "publicai/some-model-without-fc",
            {"litellm_provider": "publicai", "mode": "chat", "supports_function_calling": False},
        )
        provider = JSONProviderRegistry.get("publicai")
        config_class = create_config_class(provider)
        config = config_class()

        supported = config.get_supported_openai_params("some-model-without-fc")

        tool_params = [
            "tools",
            "tool_choice",
            "function_call",
            "functions",
            "parallel_tool_calls",
        ]
        for param in tool_params:
            assert param not in supported, (
                f"'{param}' should not be in supported params when function calling is not supported"
            )

        # Non-tool params should still be present
        assert "temperature" in supported
        assert "max_tokens" in supported
        assert "stop" in supported

    def test_tool_params_included_when_function_calling_supported(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        """Test that tool-related params are included for models that support function calling."""
        import litellm
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        monkeypatch.setitem(
            litellm.model_cost,
            "publicai/some-model-with-fc",
            {"litellm_provider": "publicai", "mode": "chat", "supports_function_calling": True},
        )
        provider = JSONProviderRegistry.get("publicai")
        config_class = create_config_class(provider)
        config = config_class()

        supported = config.get_supported_openai_params("some-model-with-fc")

        assert "tools" in supported
        assert "tool_choice" in supported

    def test_tool_params_agree_with_supports_function_calling(self) -> None:
        """Regression test for https://github.com/BerriAI/litellm/issues/21125, covering a model the map marks as
        unsupported, one it marks as supported, and one it does not list"""
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry
        from litellm.utils import supports_function_calling

        config: Final = create_config_class(JSONProviderRegistry.get("publicai"))()
        models: Final = (
            "swiss-ai/apertus-8b-instruct",
            "allenai/Olmo-3-7B-Instruct",
            "utter-project/EuroLLM-22B-Instruct-2512",
        )

        verdicts: Final = {
            model: (
                supports_function_calling(model=model, custom_llm_provider="publicai"),
                "tools" in config.get_supported_openai_params(model),
            )
            for model in models
        }

        assert all(supported == forwarded for supported, forwarded in verdicts.values()), verdicts
        assert {supported for supported, _ in verdicts.values()} == {True, False}, verdicts

    def test_shipped_rows_that_drop_tools_set_supports_function_calling(self) -> None:
        """A shipped row that leaves supports_function_calling unset drops tools while a model with no row keeps them,
        so a new row has to say which it means"""
        from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

        shipped: Final = GetModelCostMap.loaded_model_cost_map()

        silent: Final = sorted(
            key
            for key, row in shipped.items()
            if _drops_tools_without_saying_so(key, row) and key not in _SHIPPED_ROWS_THAT_DROP_TOOLS_WITHOUT_SAYING_SO
        )

        assert silent == [], f"set supports_function_calling on these rows: {silent}"

    def test_provider_resolution(self):
        """Test that provider resolution finds JSON providers"""
        from litellm.litellm_core_utils.get_llm_provider_logic import (
            get_llm_provider,
        )

        model, provider, api_key, api_base = get_llm_provider(
            model="publicai/gpt-4",
            custom_llm_provider=None,
            api_base=None,
            api_key=None,
        )

        assert model == "gpt-4"
        assert provider == "publicai"
        assert api_base == "https://api.publicai.co/v1"

    def test_provider_config_manager(self):
        """Test that ProviderConfigManager returns JSON-based configs"""
        from litellm import LlmProviders
        from litellm.utils import ProviderConfigManager

        config = ProviderConfigManager.get_provider_chat_config(model="gpt-4", provider=LlmProviders.PUBLICAI)

        assert config is not None
        assert config.custom_llm_provider == "publicai"


class TestPinstripes:
    """Tests for Pinstripes JSON-configured provider"""

    def test_pinstripes_json_config_exists(self):
        """Test that pinstripes is configured in providers.json"""
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        assert JSONProviderRegistry.exists("pinstripes")

        pinstripes = JSONProviderRegistry.get("pinstripes")
        assert pinstripes is not None
        assert pinstripes.base_url == "https://pinstripes.io/v1"
        assert pinstripes.api_key_env == "PINSTRIPES_API_KEY"
        assert pinstripes.param_mappings.get("max_completion_tokens") == "max_tokens"

    def test_pinstripes_provider_resolution(self):
        """Test that provider resolution finds pinstripes and returns the default base URL"""
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

        model, provider, api_key, api_base = get_llm_provider(
            model="pinstripes/ps/glm-4.5-air",
            custom_llm_provider=None,
            api_base=None,
            api_key=None,
        )

        assert model == "ps/glm-4.5-air"
        assert provider == "pinstripes"
        assert api_base == "https://pinstripes.io/v1"

    def test_pinstripes_dynamic_config(self):
        """Test dynamic config class creation for pinstripes"""
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("pinstripes")
        config_class = create_config_class(provider)
        config = config_class()

        api_base, api_key = config.get_openai_compatible_provider_info(None, None)
        assert api_base == "https://pinstripes.io/v1"

        api_base, api_key = config.get_openai_compatible_provider_info("https://custom.pinstripes.io/v1", "test-key")
        assert api_base == "https://custom.pinstripes.io/v1"
        assert api_key == "test-key"

    def test_pinstripes_parameter_mapping(self):
        """Test that max_completion_tokens is mapped to max_tokens for pinstripes"""
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("pinstripes")
        config_class = create_config_class(provider)
        config = config_class()

        optional_params = {}
        non_default_params = {"max_completion_tokens": 100, "temperature": 0.7}
        result = config.map_openai_params(non_default_params, optional_params, "ps/glm-4.5-air", False)

        assert "max_tokens" in result
        assert result["max_tokens"] == 100
        assert "max_completion_tokens" not in result
        assert result["temperature"] == 0.7


class TestDarkbloom:
    def test_darkbloom_json_config_exists(self):
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        darkbloom = JSONProviderRegistry.get("darkbloom")
        assert darkbloom is not None
        assert darkbloom.base_url == "https://api.darkbloom.dev/v1"
        assert darkbloom.api_key_env == "DARKBLOOM_API_KEY"
        assert darkbloom.api_base_env == "DARKBLOOM_API_BASE"
        assert darkbloom.param_mappings.get("max_completion_tokens") == "max_tokens"

    def test_darkbloom_provider_resolution(self):
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

        model, provider, api_key, api_base = get_llm_provider(
            model="darkbloom/gemma-4-26b",
            custom_llm_provider=None,
            api_base=None,
            api_key=None,
        )

        assert model == "gemma-4-26b"
        assert provider == "darkbloom"
        assert api_key is None
        assert api_base == "https://api.darkbloom.dev/v1"

    def test_darkbloom_dynamic_config(self):
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("darkbloom")
        config_class = create_config_class(provider)
        config = config_class()

        api_base, api_key = config.get_openai_compatible_provider_info(None, None)
        assert api_base == "https://api.darkbloom.dev/v1"

        api_base, api_key = config.get_openai_compatible_provider_info("https://custom.darkbloom.dev/v1", "test-key")
        assert api_base == "https://custom.darkbloom.dev/v1"
        assert api_key == "test-key"

    def test_darkbloom_complete_url_appends_endpoint(self):
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("darkbloom")
        config_class = create_config_class(provider)
        config = config_class()

        url = config.get_complete_url(
            api_base="https://api.darkbloom.dev/v1",
            api_key="test-key",
            model="darkbloom/gemma-4-26b",
            optional_params={},
            litellm_params={},
            stream=True,
        )

        assert url == "https://api.darkbloom.dev/v1/chat/completions"

    def test_darkbloom_provider_config_manager(self):
        from litellm import LlmProviders
        from litellm.utils import ProviderConfigManager

        config = ProviderConfigManager.get_provider_chat_config(model="gemma-4-26b", provider=LlmProviders.DARKBLOOM)

        assert config is not None
        assert config.custom_llm_provider == "darkbloom"


def _complete(model: str) -> object:
    import litellm

    return litellm.completion(model=model, messages=[{"role": "user", "content": "hi"}])


def _transcribe(model: str) -> object:
    import litellm

    return litellm.transcription(model=model, file=("clip.wav", b"RIFF0000WAVE"))


def _speak(model: str) -> object:
    import litellm

    return litellm.speech(model=model, input="hi", voice="alloy")


def _generate_image(model: str) -> object:
    import litellm

    return litellm.image_generation(model=model, prompt="a red square")


def _moderate(model: str) -> object:
    import asyncio

    import litellm

    return asyncio.run(litellm.amoderation(model=model, input="hi"))


def _create_realtime_client_secret(model: str) -> object:
    import asyncio

    import litellm

    return asyncio.run(litellm.acreate_realtime_client_secret(model=model))


def _create_realtime_transcription_session(model: str) -> object:
    import asyncio

    import litellm

    return asyncio.run(litellm.acreate_realtime_transcription_session(model=model))


@pytest.mark.parametrize("provider", ("resetdata", "parasail"))
@pytest.mark.parametrize(
    "call",
    (
        _complete,
        _transcribe,
        _speak,
        _generate_image,
        _moderate,
        _create_realtime_client_secret,
        _create_realtime_transcription_session,
    ),
    ids=(
        "chat",
        "transcription",
        "speech",
        "image",
        "moderation",
        "realtime_client_secret",
        "realtime_transcription_session",
    ),
)
def test_json_provider_without_its_key_fails_before_sending_the_openai_key(
    monkeypatch: pytest.MonkeyPatch, provider: str, call: Callable[[str], object]
):
    import respx

    import litellm
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider_config: Final = JSONProviderRegistry.get(provider)
    assert provider_config is not None
    monkeypatch.delenv(provider_config.api_key_env, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route().respond(200, json={})
        with pytest.raises(litellm.AuthenticationError, match=provider_config.api_key_env):
            call(f"{provider}/some-model")

    assert route.call_count == 0


@pytest.mark.parametrize("provider", ("chutes", "nano-gpt"))
def test_json_text_completion_provider_without_its_key_fails_before_sending_the_openai_key(
    monkeypatch: pytest.MonkeyPatch, provider: str
):
    import respx

    import litellm
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider_config: Final = JSONProviderRegistry.get(provider)
    assert provider_config is not None
    assert provider in litellm.openai_text_completion_compatible_providers
    monkeypatch.delenv(provider_config.api_key_env, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route().respond(200, json={})
        with pytest.raises(litellm.AuthenticationError, match=provider_config.api_key_env):
            litellm.text_completion(model=f"{provider}/some-model", prompt="hi")

    assert route.call_count == 0


_HEADER_AUTH: Final = {"Authorization": "Bearer sk-header"}
_CHAT_COMPLETION: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "some-model",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}


def _complete_with_headers(**header_kwargs: dict[str, str]) -> object:
    import litellm

    return litellm.completion(model="parasail/some-model", messages=[{"role": "user", "content": "hi"}], **header_kwargs)


def _text_complete_with_headers(**header_kwargs: dict[str, str]) -> object:
    import litellm

    return litellm.text_completion(model="chutes/some-model", prompt="hi", **header_kwargs)


def _generate_image_with_headers(**header_kwargs: dict[str, str]) -> object:
    import litellm

    return litellm.image_generation(model="parasail/some-model", prompt="a red square", **header_kwargs)


def _create_realtime_client_secret_with_headers(**header_kwargs: dict[str, str]) -> object:
    import asyncio

    import litellm

    return asyncio.run(litellm.acreate_realtime_client_secret(model="parasail/some-model", **header_kwargs))


def _create_realtime_transcription_session_with_headers(**header_kwargs: dict[str, str]) -> object:
    import asyncio

    import litellm

    return asyncio.run(litellm.acreate_realtime_transcription_session(model="parasail/some-model", **header_kwargs))


@pytest.mark.parametrize(
    ("call", "header_param"),
    (
        (_complete_with_headers, "extra_headers"),
        (_complete_with_headers, "headers"),
        (_text_complete_with_headers, "extra_headers"),
        (_generate_image_with_headers, "headers"),
        (_create_realtime_client_secret_with_headers, "extra_headers"),
        (_create_realtime_transcription_session_with_headers, "extra_headers"),
    ),
    ids=(
        "chat-extra_headers",
        "chat-headers",
        "text_completion",
        "image",
        "realtime_client_secret",
        "realtime_transcription_session",
    ),
)
@pytest.mark.parametrize("header_name", ("Authorization", "authorization"))
def test_json_provider_without_its_key_sends_the_callers_authorization_header(
    monkeypatch: pytest.MonkeyPatch, call: Callable[..., object], header_param: str, header_name: str
):
    import respx

    import litellm

    monkeypatch.delenv("PARASAIL_API_KEY", raising=False)
    monkeypatch.delenv("CHUTES_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock() as upstream:
        route: Final = upstream.route().respond(200, json=_CHAT_COMPLETION)
        call(**{header_param: {header_name: "Bearer sk-header"}})

    assert route.call_count == 1
    assert route.calls.last.request.headers.get_list("authorization") == ["Bearer sk-header"]


def test_json_provider_chat_on_the_http_handler_sends_the_callers_authorization_header(
    monkeypatch: pytest.MonkeyPatch,
):
    import respx

    import litellm
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    monkeypatch.delenv("PARASAIL_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")
    monkeypatch.setenv("EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER", "true")

    with respx.mock() as upstream:
        route: Final = upstream.route().respond(200, json=_CHAT_COMPLETION)
        _complete_with_headers(extra_headers=_HEADER_AUTH, client=HTTPHandler())

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-header"


def _transcribe_with_headers(**header_kwargs: dict[str, str]) -> object:
    import litellm

    return litellm.transcription(model="parasail/some-model", file=("clip.wav", b"RIFF0000WAVE"), **header_kwargs)


def _speak_with_headers(**header_kwargs: dict[str, str]) -> object:
    import litellm

    return litellm.speech(model="parasail/some-model", input="hi", voice="alloy", **header_kwargs)


def _moderate_with_headers(**header_kwargs: dict[str, str]) -> object:
    import asyncio

    import litellm

    return asyncio.run(litellm.amoderation(model="parasail/some-model", input="hi", **header_kwargs))


@pytest.mark.parametrize(
    "call",
    (_transcribe_with_headers, _speak_with_headers, _moderate_with_headers),
    ids=("transcription", "speech", "moderation"),
)
def test_json_provider_header_the_route_never_forwards_does_not_replace_its_key(
    monkeypatch: pytest.MonkeyPatch, call: Callable[..., object]
):
    import respx

    import litellm

    monkeypatch.delenv("PARASAIL_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")

    with respx.mock(assert_all_called=False) as upstream:
        route: Final = upstream.route().respond(200, json={})
        with pytest.raises(litellm.AuthenticationError, match="PARASAIL_API_KEY"):
            call(extra_headers=_HEADER_AUTH, headers=_HEADER_AUTH)

    assert route.call_count == 0


def test_json_provider_moderation_sends_its_own_env_key(monkeypatch: pytest.MonkeyPatch):
    import asyncio

    import respx

    import litellm
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider_config: Final = JSONProviderRegistry.get("parasail")
    assert provider_config is not None
    monkeypatch.delenv(provider_config.api_base_env or "", raising=False)
    monkeypatch.setenv(provider_config.api_key_env, "sk-parasail-env")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock() as upstream:
        route: Final = upstream.post(f"{provider_config.base_url}/moderations").respond(
            200, json={"id": "modr_1", "model": "some-model", "results": [{"flagged": False}]}
        )
        asyncio.run(litellm.amoderation(model="parasail/some-model", input="hi"))

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-parasail-env"


def test_json_provider_realtime_call_without_its_key_sends_the_callers_ephemeral_key(
    monkeypatch: pytest.MonkeyPatch,
):
    import asyncio

    import respx

    import litellm
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    provider_config: Final = JSONProviderRegistry.get("parasail")
    assert provider_config is not None
    monkeypatch.delenv(provider_config.api_key_env, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-canary")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock() as upstream:
        route: Final = upstream.route().respond(201, text="v=0", headers={"Location": "/v1/realtime/calls/rtc_1"})
        asyncio.run(
            litellm.arealtime_calls(model="parasail/some-model", openai_ephemeral_key="ek_caller", sdp_body=b"v=0")
        )

    assert route.call_count == 1
    assert route.calls.last.request.headers["authorization"] == "Bearer ek_caller"
