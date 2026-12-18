import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Final

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias, is_model_latest_alias
from litellm.router_api import RegistryReader, RouterRegistry


def _underlying_models(deployments: Iterable[Mapping[str, object]] | None) -> Iterator[tuple[str, str]]:
    for deployment in deployments or ():
        name, params = deployment.get("model_name"), as_str_mapping(deployment.get("litellm_params"))
        underlying = None if params is None else params.get("model")
        if isinstance(name, str) and isinstance(underlying, str):
            yield name, underlying


def _is_shared_deployment(deployment: Mapping[str, object]) -> bool:
    info: Final = as_str_mapping(deployment.get("model_info"))
    return info is None or not info.get("team_id")


def _sole_latest_alias_target(names: Iterable[str]) -> str | None:
    resolved: Final = frozenset(expand_model_latest_alias(name)[1:] for name in names)
    return next(iter(resolved))[0] if len(resolved) == 1 and () not in resolved else None


def _model_groups_serving_only(target: str, deployments: Iterable[Mapping[str, object]] | None) -> tuple[str, ...]:
    listed: Final = tuple(deployments or ())
    mixed: Final = frozenset(name for name, underlying in _underlying_models(listed) if underlying != target)
    return tuple(
        dict.fromkeys(
            name
            for name, underlying in _underlying_models(filter(_is_shared_deployment, listed))
            if underlying == target and name not in mixed
        )
    )


def _router_mapped_names(model: str, registry: RouterRegistry) -> tuple[str, ...] | None:
    alias: Final = registry.resolve(model, kind="alias")
    if alias is not None:
        return (alias,)
    group: Final = registry.routing_group(model)
    return None if group is None else tuple(group.models)


def _own_deployments(model: str, registry: RouterRegistry, team_id: str | None) -> Sequence[Mapping[str, object]]:
    served_by_team: Final = (
        team_id is not None and registry.resolve(model, kind="team_model", team_id=team_id) is not None
    )
    if not served_by_team and not registry.deployments(model, source="named"):
        return ()
    return registry.deployments(model, team_id=team_id) or ()


def _models_serving(name: str, registry: RouterRegistry) -> tuple[str, ...]:
    served: Final = tuple(
        underlying for _, underlying in _underlying_models(registry.deployments(name, source="named"))
    )
    return served or (name,)


def _without_provider(model: str) -> str:
    provider, separator, name = model.partition("/")
    return name if separator and provider in litellm.provider_list else model


def _versioned_name(model: str) -> str:
    return _without_provider(expand_model_latest_alias(model)[-1])


def latest_alias_counted_models(model: str, llm_router: RegistryReader | None, team_id: str | None) -> tuple[str, ...]:
    """
    The names per-model rate limits, budgets and batch token limits count a request for ``model`` from ``team_id``
    under: a latest alias and its versioned model, or only ``model`` when the operator serves the name with another
    model through the router's ``model_group_alias``, a routing group, or the deployments named after it, the
    caller's team model included
    """
    expanded: Final = expand_model_latest_alias(model)
    if llm_router is None or len(expanded) == 1:
        return expanded
    registry: Final = llm_router.registry()
    mapped: Final = _router_mapped_names(model, registry)
    served: Final = (
        tuple(underlying for _, underlying in _underlying_models(_own_deployments(model, registry, team_id)))
        if mapped is None
        else tuple(itertools.chain.from_iterable(_models_serving(name, registry) for name in mapped))
    )
    versioned: Final = _versioned_name(model)
    return expanded if all(_versioned_name(name) == versioned for name in served) else (model,)


def latest_alias_versioned_models(
    model: str, llm_router: RegistryReader, team_id: str | None = None
) -> tuple[str, ...]:
    """
    The models a request for ``model`` is served and counted as, in config order. A config model whose every
    deployment points at one latest alias becomes the config models that point only at the alias's versioned
    model, and stays itself when there are none. A latest alias that neither a config model nor the caller's team
    model is named after becomes its versioned name. A name the router's ``model_group_alias`` or a routing group
    maps stays itself, so the operator's mapping decides.
    """
    registry: Final = llm_router.registry()
    if _router_mapped_names(model, registry) is not None:
        return ()
    own: Final = _own_deployments(model, registry, team_id)
    if not own:
        return expand_model_latest_alias(model)[1:]
    target: Final = _sole_latest_alias_target(underlying for _, underlying in _underlying_models(own))
    if target is None:
        return ()
    return tuple(
        name
        for name in _model_groups_serving_only(target, registry.deployments())
        if name != model
        and all(
            underlying == target for _, underlying in _underlying_models(registry.deployments(name, team_id=team_id))
        )
    )


def alias_target_models(target: str, llm_router: RegistryReader | None, team_id: str | None) -> tuple[str, ...]:
    if llm_router is None or not is_model_latest_alias(target):
        return (target,)
    return latest_alias_versioned_models(target, llm_router, team_id) or (target,)


def latest_alias_config_models(llm_router: RegistryReader) -> Mapping[str, tuple[str, ...]]:
    """Each config model that is requested as a latest alias, with the config models that serve it instead"""
    names: Final = dict.fromkeys(name for name, _ in _underlying_models(llm_router.registry().deployments()))
    return {name: served for name in names if (served := latest_alias_versioned_models(name, llm_router))}
