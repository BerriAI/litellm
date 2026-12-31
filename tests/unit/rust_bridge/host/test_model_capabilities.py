import datetime
import gc
import weakref
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.fallback_generalizations import get_fallback_generalization_rules
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.model_cost_table import changed_in_place, publish
from litellm.rust_bridge.host.model_capabilities import anthropic_model_capabilities, model_cost_document

pytestmark = pytest.mark.usefixtures("local_model_cost_map")


def _flag_model(monkeypatch: pytest.MonkeyPatch, name: str, **flags: bool) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        name,
        {
            "litellm_provider": "anthropic",
            "mode": "chat",
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
            **flags,
        },
    )


def test_capabilities_come_from_the_model_map_under_the_callers_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    _flag_model(
        monkeypatch,
        "claude-test-adaptive",
        supports_reasoning=True,
        supports_adaptive_thinking=True,
        supports_output_config=True,
        supports_xhigh_reasoning_effort=True,
        supports_sampling_params=False,
        supports_mid_conversation_system=True,
    )

    capabilities: Final = anthropic_model_capabilities("anthropic/claude-test-adaptive", None)

    assert capabilities["supports_adaptive_thinking"]
    assert capabilities["supports_output_config"]
    assert capabilities["supports_mid_conversation_system"]
    assert not capabilities["supports_legacy_thinking"]
    assert not capabilities["supports_sampling_params"]
    assert capabilities["effort_tiers"] == {
        "minimal": False,
        "low": False,
        "medium": False,
        "high": False,
        "xhigh": True,
        "max": False,
    }


def test_unmapped_model_keeps_sampling_params_and_no_reasoning_features() -> None:
    capabilities: Final = anthropic_model_capabilities("anthropic/not-a-real-model", None)

    assert capabilities["supports_sampling_params"]
    assert not capabilities["supports_reasoning"]
    assert not capabilities["supports_adaptive_thinking"]
    assert not capabilities["supports_mid_conversation_system"]
    assert capabilities["effort_tiers"] == dict.fromkeys(("minimal", "low", "medium", "high", "xhigh", "max"), False)


@pytest.mark.parametrize(
    ("model", "flags", "known_without"),
    [
        pytest.param("claude-sonnet-5-6", None, True, id="cost-map-row-flagged-without-it"),
        pytest.param("claude-haiku-5-5", None, True, id="cost-map-reasoning-row-without-the-flag"),
        pytest.param("claude-sonnet-5-5", None, False, id="cost-map-row-with-it"),
        pytest.param(
            "team-sonnet-gateway",
            {"supports_reasoning": True},
            False,
            id="reasoning-row-only-a-deployment-registered",
        ),
        pytest.param("gateway-registered-alias", {}, False, id="row-without-reasoning"),
        pytest.param("my-claude-gateway-alias", None, False, id="unlisted"),
    ],
)
def test_only_a_cost_map_answer_projects_a_model_as_lacking_between_tools_thinking(
    monkeypatch: pytest.MonkeyPatch, model: str, flags: dict[str, bool] | None, known_without: bool
) -> None:
    if flags is not None:
        _flag_model(monkeypatch, model, thinking_always_on=True, **flags)

    capabilities: Final = anthropic_model_capabilities(model, "anthropic")

    assert capabilities["known_without_between_tools_thinking"] is known_without



@pytest.mark.parametrize(
    ("model", "provider", "known_without"),
    [
        pytest.param("claude-sonnet-5-99", "anthropic", True, id="claude-id-newer-than-the-map"),
        pytest.param("claude-sonnet-5-99", "vertex_ai", True, id="claude-id-newer-than-the-map-on-vertex"),
        pytest.param("claude-haiku-5-5", "vertex_ai", True, id="mapped-vertex-row"),
        pytest.param("us.anthropic.claude-haiku-5-5-20261001-v1:0", "bedrock", True, id="bedrock-profile-id"),
        pytest.param("anthropic/claude-sonnet-5-5", "perplexity_orchestrator", False, id="sonnet-5-5-on-another-host"),
        pytest.param("MiniMax-M3", "minimax", False, id="non-claude-reasoning-model"),
        pytest.param("claude-sonnet-55", "azure_ai", False, id="custom-name-with-a-two-digit-number"),
        pytest.param("claude-haiku-5-5", "opencode", True, id="opencode-row"),
    ],
)
def test_only_a_cost_map_answer_marks_a_model_as_lacking_between_tools_thinking_on_each_host(
    model: str, provider: str, known_without: bool
) -> None:
    capabilities: Final = anthropic_model_capabilities(model, provider)

    assert capabilities["known_without_between_tools_thinking"] is known_without

def test_capability_source_observes_runtime_registration_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "claude-test-runtime-registration"
    _flag_model(monkeypatch, model, supports_reasoning=True, supports_output_config=True)
    before: Final = anthropic_model_capabilities(model, "anthropic")

    _flag_model(monkeypatch, model, supports_reasoning=False, supports_output_config=False)
    after: Final = anthropic_model_capabilities(model, "anthropic")

    assert before["supports_reasoning"] is True
    assert before["supports_output_config"] is True
    assert after["supports_reasoning"] is False
    assert after["supports_output_config"] is False


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-sonnet-5", True),
        ("claude-haiku-4-5", False),
        ("claude-sonnet-5-5", True),
    ],
)
def test_default_thinking_capability_is_projected(model: str, expected: bool) -> None:
    capabilities: Final = anthropic_model_capabilities(model, "anthropic")
    assert capabilities["thinking_on_by_default"] is expected


@pytest.mark.parametrize("supports_reasoning", [False, True])
def test_known_non_reasoning_is_projected_from_a_registered_row(
    monkeypatch: pytest.MonkeyPatch, supports_reasoning: bool
) -> None:
    model: Final = "claude-test-known-non-reasoning"
    _flag_model(monkeypatch, model, supports_reasoning=supports_reasoning)

    assert anthropic_model_capabilities(model, "anthropic")["known_non_reasoning"] is not supports_reasoning


def test_a_catalog_row_without_reasoning_is_known_non_reasoning() -> None:
    model: Final = next(
        name
        for name, row in GetModelCostMap.loaded_model_cost_map().items()
        if row.get("litellm_provider") == "deepseek" and row.get("supports_reasoning") is not True
    )

    assert anthropic_model_capabilities(model, "deepseek")["known_non_reasoning"] is True


def test_an_unmapped_model_is_not_known_non_reasoning() -> None:
    assert anthropic_model_capabilities("anthropic/not-a-real-model", None)["known_non_reasoning"] is False


def test_capabilities_are_probed_once_per_model_map_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    model: Final = "claude-test-probe-count"
    _flag_model(monkeypatch, model, supports_reasoning=True)
    probes: list[str] = []
    probe: Final = AnthropicModelInfo._supports_model_capability

    def counted(name: str, key: str, provider: str) -> bool:
        probes.append(key)
        return probe(name, key, provider)

    monkeypatch.setattr(AnthropicModelInfo, "_supports_model_capability", staticmethod(counted))

    first: Final = anthropic_model_capabilities(model, "anthropic")
    probed: Final = len(probes)
    second: Final = anthropic_model_capabilities(model, "anthropic")

    assert probed > 0
    assert len(probes) == probed
    assert second == first


def test_a_cached_answer_is_a_fresh_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "claude-test-fresh-copy"
    _flag_model(monkeypatch, model, supports_xhigh_reasoning_effort=True)
    first: Final = anthropic_model_capabilities(model, "anthropic")
    tiers: Final = first["effort_tiers"]
    assert isinstance(tiers, dict)
    first["supports_reasoning"] = "changed"
    tiers["xhigh"] = "changed"

    second: Final = anthropic_model_capabilities(model, "anthropic")

    assert second["supports_reasoning"] is False
    assert second["effort_tiers"] == {
        **dict.fromkeys(("minimal", "low", "medium", "high", "max"), False),
        "xhigh": True,
    }


def test_register_model_is_observed_after_a_cached_answer() -> None:
    model: Final = "claude-test-registered-later"
    try:
        litellm.register_model({model: {"litellm_provider": "anthropic", "mode": "chat", "supports_reasoning": False}})
        before: Final = anthropic_model_capabilities(model, "anthropic")
        litellm.register_model({model: {"litellm_provider": "anthropic", "mode": "chat", "supports_reasoning": True}})
        after: Final = anthropic_model_capabilities(model, "anthropic")
    finally:
        litellm.model_cost.pop(model, None)

    assert before["supports_reasoning"] is False
    assert after["supports_reasoning"] is True


def test_the_cache_key_holds_the_entries_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.rust_bridge.host.model_capabilities import _fingerprint  # pyright: ignore[reportPrivateUsage]

    model: Final = "claude-test-held-entry"
    _flag_model(monkeypatch, model, supports_reasoning=True)
    entry: Final = litellm.model_cost[model]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the model map is an untyped dict of rows
    held: Final = _fingerprint(model, "anthropic", model, "anthropic")
    _flag_model(monkeypatch, model, supports_reasoning=True)
    same_content: Final = _fingerprint(model, "anthropic", model, "anthropic")

    assert any(h.value is entry for h in held[4])
    assert held != same_content


class _Collectable(dict[str, object]):
    pass


def test_a_reloaded_model_map_frees_the_maps_and_rows_it_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = "claude-test-reloaded-map"
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    tables: list[weakref.ref[_Collectable]] = []
    rows: list[weakref.ref[_Collectable]] = []
    answers: list[object] = []
    reasoning_per_reload: Final = (True, False, True, False)

    for supports_reasoning in reasoning_per_reload:
        row = _Collectable(litellm_provider="anthropic", mode="chat", supports_reasoning=supports_reasoning)
        table = _Collectable({model: row})
        tables.append(weakref.ref(table))
        rows.append(weakref.ref(row))
        publish(table)
        del table, row
        answers.append(anthropic_model_capabilities(model, "anthropic")["supports_reasoning"])

    _ = gc.collect()

    assert answers == list(reasoning_per_reload)
    assert [ref() is not None for ref in tables] == [False, False, False, True]
    assert [ref() is not None for ref in rows] == [False, False, False, True]


def test_model_cost_document_carries_the_live_rows_and_the_active_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    _flag_model(monkeypatch, "claude-test-document", supports_tool_search=True)
    changed_in_place()

    version, document = model_cost_document(None)

    assert document is not None
    assert document["claude-test-document"]["supports_tool_search"] is True
    assert document["fallback_generalizations"] == {"rules": list(get_fallback_generalization_rules())}
    assert model_cost_document(version) == (version, None)


def test_model_cost_document_carries_registered_rows_with_non_json_values(monkeypatch: pytest.MonkeyPatch) -> None:
    registered_at: Final = datetime.datetime(2026, 11, 15, tzinfo=datetime.timezone.utc)
    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock/invoke/claude-test-registered",
        {"litellm_provider": "bedrock", "mode": "chat", "supports_tool_search": True, "created_at": registered_at},
    )
    changed_in_place()

    _, document = model_cost_document(None)

    assert document is not None
    assert document["bedrock/invoke/claude-test-registered"] == {
        "litellm_provider": "bedrock",
        "mode": "chat",
        "supports_tool_search": True,
        "created_at": str(registered_at),
    }


def test_model_cost_document_moves_with_a_write(monkeypatch: pytest.MonkeyPatch) -> None:
    version, _ = model_cost_document(None)

    _flag_model(monkeypatch, "claude-test-document-write", supports_tool_search=True)
    changed_in_place()
    moved, document = model_cost_document(version)

    assert moved != version
    assert document is not None
    assert "claude-test-document-write" in document
