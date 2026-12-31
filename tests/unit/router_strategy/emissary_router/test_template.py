from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm._logging import verbose_router_logger
from litellm.router_api import ChangeSet, RoutingContext
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig
from litellm.router_strategy.emissary_router.template import RouterConfigTemplate
from litellm.types.router import Deployment

OPUS: Final = {
    "model_name": "claude-opus",
    "litellm_params": {
        "model": "anthropic/claude-opus-4-5",
        "api_key": "k",
        "input_cost_per_token": 2e-06,
        "output_cost_per_token": 1e-05,
    },
    "model_info": {"id": "opus-1"},
}
HAIKU: Final = {
    "model_name": "claude-haiku",
    "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "k"},
    "model_info": {"id": "haiku-1"},
}


def config(confidence: float | None = None) -> EmissaryRouterConfig:
    return EmissaryRouterConfig(
        router_model="router-1",
        models=(
            {"label": "opus", "model_group": "claude-opus"},
            {"label": "haiku", "model_group": "claude-haiku", "effort_routing": True},
        ),
        default="opus",
        confidence=confidence,
    )


def context(*entries: Mapping[str, object]) -> RoutingContext:
    return RoutingContext(litellm.Router(model_list=[dict(entry) for entry in entries]))


def targets(built: Mapping[str, object]) -> Mapping[str, Mapping[str, object]]:
    listed: Final = built["target_models"]
    assert isinstance(listed, list)
    return {t["name"]: t for t in listed}


def test_prices_from_custom_pricing_then_cost_map() -> None:
    ctx: Final = context(OPUS, HAIKU)
    found: Final = targets(RouterConfigTemplate("r", config(), ctx.registry).current())
    assert found["opus"]["input_per_mtok"] == pytest.approx(2.0)
    assert found["opus"]["output_per_mtok"] == pytest.approx(10.0)
    info: Final = litellm.get_model_info("anthropic/claude-haiku-4-5")
    assert found["haiku"]["input_per_mtok"] == pytest.approx(info["input_cost_per_token"] * 1e6)
    assert found["haiku"]["output_per_mtok"] == pytest.approx(info["output_cost_per_token"] * 1e6)
    assert "context_window" in found["haiku"]
    assert "supports_vision" in found["haiku"]
    assert found["haiku"]["effort_routing_enabled"] is True
    assert found["haiku"]["model_id"] == "claude-haiku"


def test_unknown_model_leaves_prices_out() -> None:
    unknown: Final = {
        "model_name": "claude-haiku",
        "litellm_params": {"model": "openai/not-a-real-model", "api_key": "k"},
        "model_info": {"id": "x"},
    }
    found: Final = targets(RouterConfigTemplate("r", config(), context(OPUS, unknown).registry).current())
    assert not {k for k in found["haiku"] if k.endswith("_per_mtok")}
    assert "context_window" not in found["haiku"]


def test_missing_group_is_disabled_but_default_stays_enabled(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger=verbose_router_logger.name):
        only_opus: Final = targets(RouterConfigTemplate("r", config(), context(OPUS).registry).current())
    assert only_opus["haiku"]["enabled"] is False
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    caplog.clear()
    with caplog.at_level("WARNING", logger=verbose_router_logger.name):
        only_haiku: Final = targets(RouterConfigTemplate("r", config(), context(HAIKU).registry).current())
    assert only_haiku["opus"]["enabled"] is True
    assert [r for r in caplog.records if r.levelname == "ERROR"]


def test_name_truncated_and_confidence_optional() -> None:
    registry: Final = context(OPUS, HAIKU).registry
    plain: Final = RouterConfigTemplate("n" * 120, config(), registry).current()
    assert len(str(plain["name"])) == 100
    assert "confidence" not in plain
    assert plain["router_model"] == "router-1"
    assert plain["default"] == "opus"
    assert plain["is_zdr"] is True
    assert RouterConfigTemplate("r", config(0.7), registry).current()["confidence"] == 0.7


def test_template_rebuilt_on_model_list_change() -> None:
    ctx: Final = context(OPUS)
    template: Final = RouterConfigTemplate("r", config(), ctx.registry)
    first: Final = template.current()
    assert targets(first)["haiku"]["enabled"] is False
    assert template.current() is first
    _ = ctx.apply(ChangeSet(upsert=[Deployment(**HAIKU)]))
    assert targets(template.current())["haiku"]["enabled"] is True
