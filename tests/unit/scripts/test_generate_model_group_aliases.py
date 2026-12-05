from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from typing import Final, cast

import pytest
import yaml

SCRIPT: Final = Path(__file__).resolve().parents[3] / "litellm/scripts/generate_model_group_aliases.py"
migrate: Final = cast(Callable[[str], tuple[str, tuple[str, ...]]], run_path(str(SCRIPT))["migrate"])


def test_mixed_catalog_preserves_existing_config_and_only_adds_unambiguous_aliases():
    source: Final = """model_list:
  - &chat {model_name: chat, litellm_params: {model: azure/chat, api_key: os.environ/KEY}}
  - <<: *chat
    model_info: {id: second-region}
  - {model_name: legacy, litellm_params: {model: azure/legacy}}
  - {model_name: first, litellm_params: {model: azure/shared}}
  - {model_name: second, litellm_params: {model: azure/shared}}
  - {model_name: azure/collision, litellm_params: {model: azure/collision}}
  - {model_name: other, litellm_params: {model: azure/collision}}
  - {model_name: auto, litellm_params: {model: auto_router/complexity_router}}
  - {model_name: wildcard, litellm_params: {model: azure/*}}
router_settings:
  timeout: 30
  model_group_alias:
    # Operator override
    azure/legacy: {model: existing, hidden: true}
"""
    updated, notes = migrate(source)
    before: Final = yaml.safe_load(source)
    assert yaml.safe_load(updated) == {
        **before,
        "router_settings": {
            **before["router_settings"],
            "model_group_alias": {"azure/chat": "chat", "azure/legacy": {"model": "existing", "hidden": True}},
        },
    }
    assert "# Operator override" in updated
    assert "azure/shared" in "\n".join(notes)
    assert migrate(updated)[0] == updated


@pytest.mark.parametrize("settings", ["", "router_settings: {}\n", "router_settings: {model_group_alias: {}}\n"])
def test_creates_missing_alias_map_in_block_and_flow_yaml(settings: str):
    source: Final = settings + "model_list: [{model_name: chat, litellm_params: {model: azure/chat}}]\n"
    updated, _ = migrate(source)
    assert yaml.safe_load(updated)["router_settings"] == {"model_group_alias": {"azure/chat": "chat"}}


def test_shared_yaml_mapping_cannot_change_unrelated_settings():
    source: Final = """model_list: [{model_name: chat, litellm_params: {model: azure/chat}}]
other_aliases: &shared {}
router_settings: {model_group_alias: *shared}
"""
    with pytest.raises(ValueError, match="another YAML value"):
        migrate(source)


def test_a_provider_alias_cannot_route_to_another_provider_under_the_same_public_name():
    source: Final = """model_list:
  - {model_name: chat, litellm_params: {model: azure/east}}
  - {model_name: chat, litellm_params: {model: azure/west}}
"""
    updated, notes = migrate(source)
    assert updated == source
    assert len(notes) == 2
