from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from litellm._logging import verbose_router_logger
from litellm.router_strategy.emissary_router.config import EmissaryRouterConfig

if TYPE_CHECKING:
    from litellm.router_api import RouterRegistry

_PER_MTOK: Final = 1e6
_NAME_LIMIT: Final = 100


@dataclass(frozen=True, slots=True)
class GroupFacts:
    input_cost_per_token: float | None
    output_cost_per_token: float | None
    cache_read_input_token_cost: float | None
    cache_creation_input_token_cost: float | None
    max_input_tokens: int | None
    supports_vision: bool | None


def _number(info: Mapping[str, object], key: str) -> float | None:
    value: Final = info.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


class _Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    model: str | None = None


class _Info(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str | None = None


class _Stored(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    litellm_params: _Params = _Params()
    model_info: _Info = _Info()


def group_facts(registry: RouterRegistry, group: str) -> GroupFacts | None:
    deployments: Final = registry.deployments(group, source="named")
    first: Final = next(iter(deployments), None) if deployments else None
    if first is None:
        return None
    stored: Final = _Stored.model_validate(first)
    model: Final = stored.litellm_params.model
    deployment_id: Final = stored.model_info.id
    info: Final = registry.deployment_model_info(str(deployment_id or ""), model, cached=True) if model else None
    if info is None:
        return GroupFacts(None, None, None, None, None, None)
    max_input: Final = _number(info, "max_input_tokens")
    vision: Final = info.get("supports_vision")
    return GroupFacts(
        _number(info, "input_cost_per_token"),
        _number(info, "output_cost_per_token"),
        _number(info, "cache_read_input_token_cost"),
        _number(info, "cache_creation_input_token_cost"),
        int(max_input) if max_input is not None else None,
        vision if isinstance(vision, bool) else None,
    )


def _target(
    label: str, group: str, effort_routing: bool, enabled: bool, facts: GroupFacts | None
) -> Mapping[str, object]:
    prices: Final = (
        {
            "input_per_mtok": facts.input_cost_per_token,
            "output_per_mtok": facts.output_cost_per_token,
            "cache_read_per_mtok": facts.cache_read_input_token_cost,
            "cache_write_per_mtok": facts.cache_creation_input_token_cost,
        }
        if facts is not None
        else {}
    )
    known: Final = (
        {"context_window": facts.max_input_tokens, "supports_vision": facts.supports_vision}
        if facts is not None
        else {}
    )
    return {
        "name": label,
        "model_id": group,
        "enabled": enabled,
        "effort_routing_enabled": effort_routing,
        **{key: cost * _PER_MTOK for key, cost in prices.items() if cost is not None},
        **{key: value for key, value in known.items() if value is not None},
    }


def build_router_config(
    router_name: str, config: EmissaryRouterConfig, facts: Mapping[str, GroupFacts | None]
) -> Mapping[str, object]:
    return {
        "name": router_name[:_NAME_LIMIT],
        "router_model": config.router_model,
        "default": config.default,
        "is_zdr": config.is_zdr,
        "target_models": [
            _target(
                mapping.label,
                mapping.model_group,
                mapping.effort_routing,
                facts.get(mapping.model_group) is not None or mapping.label == config.default,
                facts.get(mapping.model_group),
            )
            for mapping in config.models
        ],
        **({"confidence": config.confidence} if config.confidence is not None else {}),
    }


class RouterConfigTemplate:
    """The inline ``router_config``, built on first use and rebuilt when the model list changes."""

    def __init__(self, router_name: str, config: EmissaryRouterConfig, registry: Callable[[], RouterRegistry]) -> None:
        self._router_name: Final = router_name
        self._config: Final = config
        self._registry: Final = registry
        self._version: int | None = None
        self._built: Mapping[str, object] = {}

    def current(self) -> Mapping[str, object]:
        registry: Final = self._registry()
        version: Final = registry.version
        if self._version != version:
            self._built = self._rebuild(registry)
            self._version = version
        return self._built

    def _rebuild(self, registry: RouterRegistry) -> Mapping[str, object]:
        facts: Final = {
            mapping.model_group: group_facts(registry, mapping.model_group) for mapping in self._config.models
        }
        for mapping in self._config.models:
            if facts[mapping.model_group] is not None:
                continue
            if mapping.label == self._config.default:
                verbose_router_logger.error(
                    "emissary router %s: default model group %s has no deployments",
                    self._router_name,
                    mapping.model_group,
                )
            else:
                verbose_router_logger.warning(
                    "emissary router %s: model group %s has no deployments; its target is disabled",
                    self._router_name,
                    mapping.model_group,
                )
        return build_router_config(self._router_name, self._config, facts)
