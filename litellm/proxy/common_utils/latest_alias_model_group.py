from collections.abc import Iterable, Iterator, Mapping
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from litellm.router_api import RegistryReader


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


def latest_alias_versioned_models(
    model: str, llm_router: RegistryReader, team_id: str | None = None
) -> tuple[str, ...]:
    """
    The models a request for ``model`` is served and counted as, in config order. A config model whose every
    deployment points at one latest alias becomes the config models that point only at the alias's versioned
    model, and stays itself when there are none. A latest alias no config model is named after becomes its
    versioned name. A name the router's ``model_group_alias`` maps stays itself, so the operator's alias decides.
    """
    registry: Final = llm_router.registry()
    if registry.resolve(model, kind="alias") is not None:
        return ()
    if not registry.deployments(model, source="named"):
        return expand_model_latest_alias(model)[1:]
    target: Final = _sole_latest_alias_target(
        underlying for _, underlying in _underlying_models(registry.deployments(model, team_id=team_id))
    )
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


def latest_alias_config_models(llm_router: RegistryReader) -> Mapping[str, tuple[str, ...]]:
    """Each config model that is requested as a latest alias, with the config models that serve it instead"""
    names: Final = dict.fromkeys(name for name, _ in _underlying_models(llm_router.registry().deployments()))
    return {name: served for name in names if (served := latest_alias_versioned_models(name, llm_router))}
