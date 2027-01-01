from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider


def test_aneyai_is_registered():
    config = JSONProviderRegistry.get("aneyai")
    assert config is not None
    assert config.base_url == "https://api.aneyai.com/api/v1"
    assert config.api_key_env == "ANEYAI_API_KEY"


def test_aneyai_model_prefix_routes_to_aneyai(monkeypatch):
    monkeypatch.setenv("ANEYAI_API_KEY", "test-key")
    monkeypatch.delenv("ANEYAI_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider("aneyai/deepseek/deepseek-chat")

    assert (model, provider) == ("deepseek/deepseek-chat", "aneyai")
    assert api_key == "test-key"
    assert api_base == "https://api.aneyai.com/api/v1"
