"""
Tests for Sidehop provider configuration and integration.
"""

import litellm


class TestSidehopProviderConfig:
    def test_sidehop_in_provider_list(self):
        from litellm import LlmProviders

        assert hasattr(LlmProviders, "SIDEHOP")
        assert LlmProviders.SIDEHOP.value == "sidehop"
        assert "sidehop" in litellm.provider_list

    def test_sidehop_json_config_exists(self):
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        assert JSONProviderRegistry.exists("sidehop")

        sidehop = JSONProviderRegistry.get("sidehop")
        assert sidehop is not None
        assert sidehop.base_url == "https://api.sidehop.com/v1"
        assert sidehop.api_key_env == "SIDEHOP_API_KEY"
        assert sidehop.param_mappings.get("max_completion_tokens") == "max_tokens"

    def test_sidehop_in_openai_compatible_providers(self):
        from litellm.constants import openai_compatible_providers

        assert "sidehop" in openai_compatible_providers

    def test_sidehop_provider_resolution(self):
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

        model, provider, api_key, api_base = get_llm_provider(
            model="sidehop/glm-5.3",
            custom_llm_provider=None,
            api_base=None,
            api_key=None,
        )

        assert model == "glm-5.3"
        assert provider == "sidehop"
        assert api_base == "https://api.sidehop.com/v1"

    def test_sidehop_api_base_override(self):
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

        model, provider, api_key, api_base = get_llm_provider(
            model="sidehop/glm-5.3",
            custom_llm_provider=None,
            api_base="https://custom.sidehop.example/v1",
            api_key="sk-test",
        )

        assert provider == "sidehop"
        assert api_base == "https://custom.sidehop.example/v1"
        assert api_key == "sk-test"

    def test_sidehop_url_autodetection(self):
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

        model, provider, api_key, api_base = get_llm_provider(
            model="glm-5.3",
            custom_llm_provider=None,
            api_base="https://api.sidehop.com/v1",
            api_key=None,
        )
        assert provider == "sidehop"
        assert api_base == "https://api.sidehop.com/v1"

    def test_sidehop_max_completion_tokens_mapped(self):
        from litellm.llms.openai_like.dynamic_config import create_config_class
        from litellm.llms.openai_like.json_loader import JSONProviderRegistry

        provider = JSONProviderRegistry.get("sidehop")
        assert provider is not None
        config = create_config_class(provider)()

        optional_params = config.map_openai_params(
            non_default_params={"max_completion_tokens": 256},
            optional_params={},
            model="glm-5.3",
            drop_params=False,
        )
        assert optional_params["max_tokens"] == 256
        assert "max_completion_tokens" not in optional_params

    def test_sidehop_router_config(self):
        from litellm import Router

        router = Router(
            model_list=[
                {
                    "model_name": "sidehop-chat",
                    "litellm_params": {
                        "model": "sidehop/glm-5.3",
                        "api_key": "test-key",
                    },
                }
            ]
        )

        assert len(router.model_list) == 1
        assert router.model_list[0]["model_name"] == "sidehop-chat"


class TestSidehopModelMetadata:
    SIDEHOP_MODELS = (
        "sidehop/deepseek-v4.1-flash-1214",
        "sidehop/kimi-k3.1-pro",
        "sidehop/kimi-k3.2-flash",
        "sidehop/deepseek-v4.1-flash",
        "sidehop/deepseek-v4-pro-0813",
        "sidehop/deepseek-v4-pro",
        "sidehop/deepseek-v3.2",
        "sidehop/deepseek-v4-flash-0731",
        "sidehop/deepseek-v4-flash",
        "sidehop/deepseek-v4.1-flash-1017",
        "sidehop/kimi-k3",
        "sidehop/glm-5.4",
        "sidehop/glm-5.3",
        "sidehop/glm-5.3-flash",
        "sidehop/glm-5.2",
        "sidehop/minimax-m4",
        "sidehop/minimax-m3.1-flash",
        "sidehop/muse-ember-1.1",
        "sidehop/ergo-1.0",
        "sidehop/mistral-5-flash",
        "sidehop/muse-glimmer-1.5",
        "sidehop/gpt-oss-120b",
        "sidehop/gpt-oss-20b",
        "sidehop/qwen3.5-9b",
        "sidehop/qwen3-235b-a22b-2507",
        "sidehop/qwen4-35b-a3b",
        "sidehop/qwen3.8-27b",
        "sidehop/qwen3.8-flash",
        "sidehop/gemma-4-31b",
        "sidehop/gemma-4-26b-a4b",
        "sidehop/deepseek-v4.1-flash-1214-uncensored",
        "sidehop/glm-5.3-flash-uncensored",
        "sidehop/glm-5.3-uncensored",
        "sidehop/glm-5.4-uncensored",
        "sidehop/abliterated-large-flash-v2",
        "sidehop/abliterated-large-v2",
        "sidehop/abliterated-large-flash",
        "sidehop/deepseek-v4.1-flash-1017-uncensored",
        "sidehop/qwen3.6-plus-uncensored",
        "sidehop/qwen4-35b-a3b-uncensored",
        "sidehop/gemma-4-26b-a4b-uncensored",
        "sidehop/glm-4.7-flash-heretic",
        "sidehop/venice-uncensored-1.2",
        "sidehop/venice-uncensored-role-play",
        "sidehop/kimi-k3.1-pro-abliterated",
        "sidehop/arlen-1",
    )

    @staticmethod
    def _load(path_parts):
        import json
        from pathlib import Path

        json_path = Path(__file__).parents[4].joinpath(*path_parts)
        with open(json_path) as f:
            return json.load(f)

    def test_sidehop_models_synced_to_backup(self):
        model_cost = self._load(("model_prices_and_context_window.json",))
        backup = self._load(("litellm", "model_prices_and_context_window_backup.json"))
        for model in self.SIDEHOP_MODELS:
            assert model in backup, f"{model} missing from backup json"
            assert backup[model] == model_cost[model], f"{model} differs between root and backup json"


class TestSidehopDashboardRegistration:
    @staticmethod
    def _provider_create_fields():
        import json
        from pathlib import Path

        import litellm

        path = Path(litellm.__file__).parent / "proxy" / "public_endpoints" / "provider_create_fields.json"
        with open(path) as f:
            return json.load(f)

    def test_sidehop_is_selectable_in_the_add_model_form(self):
        entries = [e for e in self._provider_create_fields() if e["litellm_provider"] == "sidehop"]
        assert len(entries) == 1, "sidehop must appear exactly once in provider_create_fields.json"

        entry = entries[0]
        assert entry["provider"] == "SIDEHOP"
        assert entry["provider_display_name"] == "Sidehop"
        assert entry["default_model_placeholder"].startswith("sidehop/")

        fields = {f["key"]: f for f in entry["credential_fields"]}
        assert fields["api_key"]["required"] is True
        assert fields["api_key"]["field_type"] == "password"
        assert fields["api_base"]["required"] is False
