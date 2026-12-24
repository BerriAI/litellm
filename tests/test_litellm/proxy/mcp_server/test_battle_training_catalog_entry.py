"""Unit tests for the Battle.Training MCP catalog entry."""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
REGISTRY_PATH = REPO_ROOT / "litellm" / "proxy" / "mcp_registry.json"
LOGO_DIR = REPO_ROOT / "litellm" / "ui" / "litellm-dashboard" / "public" / "assets" / "logos" / "mcp"


def test_battle_training_entry_present_and_valid() -> None:
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    servers = data["servers"]
    names = [s["name"] for s in servers]
    assert len(names) == len(set(names)), "Duplicate server names found in mcp_registry.json"

    entry = next((s for s in servers if s["name"] == "battle_training"), None)
    assert entry is not None, "battle_training entry missing from mcp_registry.json"
    assert entry["title"] == "Battle.Training"
    assert entry["category"] == "Developer Tools"
    assert entry["transport"] == "http"
    assert entry["url"] == "https://api.battle.training/mcp"
    assert entry["auth_type"] == "none"
    assert entry["env_vars"] == []
    assert entry["icon_url"] == "/ui/assets/logos/mcp/battle_training.svg"


def test_battle_training_logo_asset_exists() -> None:
    logo_file = LOGO_DIR / "battle_training.svg"
    assert logo_file.is_file(), f"Missing logo asset: {logo_file}"
    content = logo_file.read_text(encoding="utf-8")
    assert content.lstrip().startswith("<svg")
    assert "</svg>" in content
