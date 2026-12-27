from typing import Final

import pytest

import litellm


@pytest.fixture(autouse=True)
def local_model_cost_map(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


_PRICE_FIELDS: Final = ("input_cost_per_token", "output_cost_per_token", "scheduled_pricing")
_MODELS: Final = ("jev-1.13.0", "jev-1.14.0", "jev-1.16.0", "jev-latest", "jev-preview")


def test_typesafe_models_share_provider_metadata_and_free_output():
    entries: Final = [litellm.model_cost[f"typesafe/{model}"] for model in _MODELS]

    assert {entry["output_cost_per_token"] for entry in entries} == {0.0}
    assert {entry["litellm_provider"] for entry in entries} == {"typesafe"}
    assert {entry["max_input_tokens"] for entry in entries} == {entries[0]["max_input_tokens"]}


@pytest.mark.parametrize(
    ("alias", "target"),
    [
        # https://docs.typesafe.ai/models, read 2026-12-16
        ("jev-latest", "jev-1.14.0"),
        ("jev-preview", "jev-1.16.0"),
    ],
)
def test_typesafe_alias_is_priced_like_the_version_it_points_to(alias: str, target: str):
    alias_row: Final = litellm.model_cost[f"typesafe/{alias}"]
    target_row: Final = litellm.model_cost[f"typesafe/{target}"]

    assert {name: alias_row.get(name) for name in _PRICE_FIELDS} == {
        name: target_row.get(name) for name in _PRICE_FIELDS
    }
