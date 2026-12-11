import json
from pathlib import Path

import pytest

import litellm

REPO_ROOT = Path(__file__).parents[2]
MAIN_PATH = REPO_ROOT / "model_prices_and_context_window.json"
BACKUP_PATH = REPO_ROOT / "litellm" / "model_prices_and_context_window_backup.json"

MODELS = (
    ("opencode_go/step-5", "step-5", "opencode_go"),
    ("zai/glm-5.4", "glm-5.4", "zai"),
    ("zai/glm-5-turbo", "glm-5-turbo", "zai"),
)


@pytest.fixture
def local_model_cost_map(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


@pytest.mark.parametrize("model_key,model,provider", MODELS)
def test_entry_present_in_both_cost_maps_and_supports_reasoning(model_key, model, provider, local_model_cost_map):
    main_cost = json.loads(MAIN_PATH.read_text())
    backup_cost = json.loads(BACKUP_PATH.read_text())

    assert model_key in main_cost, f"{model_key} missing from model_prices_and_context_window.json"
    assert backup_cost.get(model_key) == main_cost[model_key]
    assert main_cost[model_key]["supports_reasoning"] is True

    supported = litellm.get_supported_openai_params(model=model, custom_llm_provider=provider)
    assert supported is not None
    assert "reasoning_effort" in supported
