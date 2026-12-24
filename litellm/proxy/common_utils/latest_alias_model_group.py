import functools
import itertools
import re
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.deployment_pricing import deployment_pricing_models, str_keyed
from litellm.litellm_core_utils.model_cost_table import ModelCostVersion, model_cost_version
from litellm.litellm_core_utils.model_latest_aliases import (
    DATED_SNAPSHOT_SUFFIX,
    expand_model_latest_alias,
    is_model_latest_alias,
)
from litellm.llms.bedrock.common_utils import get_bedrock_base_model
from litellm.router_api import RegistryReader, RouterRegistry
from litellm.utils import ModelInfoLookupMiss, catalog_with_runtime_registrations, lookup_catalog_model_info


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


def _served_by_team(model: str, registry: RouterRegistry, team_id: str | None) -> bool:
    return team_id is not None and registry.resolve(model, kind="team_model", team_id=team_id) is not None


def _named_by(model: str, registry: RouterRegistry, team_id: str | None) -> bool:
    return bool(registry.deployments(model, source="named")) or _served_by_team(model, registry, team_id)


def _own_deployments(model: str, registry: RouterRegistry, team_id: str | None) -> Sequence[Mapping[str, object]]:
    if not _named_by(model, registry, team_id):
        return ()
    return registry.deployments(model, team_id=team_id) or ()


@dataclass(frozen=True, slots=True)
class _ServingModel:
    names: tuple[str, ...]
    custom_llm_provider: str | None


def _serving_model(deployment: Mapping[str, object]) -> _ServingModel:
    provider: Final = str_keyed(deployment.get("litellm_params")).get("custom_llm_provider")
    return _ServingModel(deployment_pricing_models(deployment), provider if isinstance(provider, str) else None)


def _group_models_serving(name: str, registry: RouterRegistry, team_id: str | None) -> tuple[_ServingModel, ...]:
    deployments: Final = _own_deployments(name, registry, team_id)
    return tuple(map(_serving_model, deployments)) if deployments else (_ServingModel((name,), None),)


def _models_serving(name: str, registry: RouterRegistry, team_id: str | None) -> tuple[_ServingModel, ...]:
    group: Final = None if _own_deployments(name, registry, team_id) else registry.routing_group(name)
    if group is None:
        return _group_models_serving(name, registry, team_id)
    return tuple(
        itertools.chain.from_iterable(_group_models_serving(member, registry, team_id) for member in group.models)
    )


def _without_providers(model: str) -> str:
    segments: Final = model.split("/")
    first_model_segment: Final = next(
        (index for index, segment in enumerate(segments[:-1]) if segment not in litellm.provider_list),
        len(segments) - 1,
    )
    return "/".join(segments[first_model_segment:])


def _provider_of(model: str, custom_llm_provider: str | None) -> str | None:
    provider, separator, _ = model.partition("/")
    return provider if separator and provider in litellm.provider_list else custom_llm_provider


def _cost_map_model(model: str, provider: str | None) -> str | None:
    info: Final = lookup_catalog_model_info(expand_model_latest_alias(model)[-1], provider)
    if isinstance(info, ModelInfoLookupMiss) or info["key"] not in catalog_with_runtime_registrations():
        return None
    return get_bedrock_base_model(_without_providers(info["key"]))


_REGION_SEGMENTS: Final = frozenset({"us", "eu", "apac", "au", "jp", "ca", "in", "global", "us-gov"})


_VERSION_SEPARATOR: Final = re.compile(r"(?<=\d)[.p-](?=\d)")
_SNAPSHOT_DATE_SUFFIX: Final = re.compile(r"-(?:[0-9]{8}|[0-9]{6}|[0-9]{4})$")


def _model_segments(identity: str) -> tuple[str, ...]:
    segments: Final = tuple(
        segment
        for segment in identity.lower().split("/")
        if segment and not segment.startswith("@") and segment not in _REGION_SEGMENTS
    )
    if not segments:
        return ()
    undated: Final = (
        *segments[:-1],
        _SNAPSHOT_DATE_SUFFIX.sub("", DATED_SNAPSHOT_SUFFIX.sub("", segments[-1].split("@", 1)[0])),
    )
    return tuple(_VERSION_SEPARATOR.sub(".", segment) for segment in undated)


def _shared_tail(first: tuple[str, ...], second: tuple[str, ...]) -> int:
    shortest: Final = min(len(first), len(second))
    return next((n for n in range(shortest) if first[len(first) - 1 - n] != second[len(second) - 1 - n]), shortest)


_NAME_TOKEN_SEPARATOR: Final = re.compile(r"[-._]")


def _has_digit(text: str) -> bool:
    return any(character.isdigit() for character in text)


def _has_letter(text: str) -> bool:
    return any(character.isalpha() for character in text)


def _name_tokens(name: str) -> tuple[str, ...]:
    return tuple(token for token in _NAME_TOKEN_SEPARATOR.split(name) if token)


def _tails_name_one_model(first: tuple[str, ...], second: tuple[str, ...], first_count: int, second_count: int) -> bool:
    shared: Final = "".join(first[len(first) - first_count :])
    if shared != "".join(second[len(second) - second_count :]) or not _has_letter(shared):
        return False
    hosts: Final = "".join((*first[: len(first) - first_count], *second[: len(second) - second_count]))
    if _has_digit(hosts):
        return False
    whole: Final = first_count == len(first) or second_count == len(second)
    return max(first_count, second_count) >= 2 or (whole and _has_digit(shared))


def _same_model_name(first: str, second: str) -> bool:
    if first == second:
        return True
    first_tokens: Final = _name_tokens(first)
    second_tokens: Final = _name_tokens(second)
    return any(
        _tails_name_one_model(first_tokens, second_tokens, first_count, second_count)
        for first_count, second_count in itertools.product(
            range(1, len(first_tokens) + 1), range(1, len(second_tokens) + 1)
        )
    )


@dataclass(frozen=True, slots=True)
class _TargetModel:
    segments: tuple[str, ...]
    action_segments: int


def _names_the_model(identity: tuple[str, ...], target: _TargetModel) -> bool:
    actions: Final = target.action_segments
    if len(identity) <= actions or len(target.segments) <= actions:
        return False
    if identity[len(identity) - actions :] != target.segments[len(target.segments) - actions :]:
        return False
    served: Final = identity[-actions - 1]
    model: Final = target.segments[-actions - 1]
    return _same_model_name(served, model)


def _target_model(alias: tuple[str, ...], target: str) -> _TargetModel:
    segments: Final = _model_segments(target)
    return _TargetModel(segments, min(_shared_tail(alias, segments), max(len(segments) - 1, 0)))


def _serves_latest_alias_target(serving: _ServingModel, model: str) -> bool:
    providers: Final = tuple(_provider_of(name, serving.custom_llm_provider) for name in serving.names)
    identified: Final = frozenset(
        _model_segments(identity)
        for name, provider in zip(serving.names, providers, strict=True)
        if (identity := _cost_map_model(name, provider)) is not None
    )
    if not identified:
        return True
    target: Final = _cost_map_model(model, _provider_of(model, None))
    if target is None:
        return True
    target_model: Final = _target_model(_model_segments(_without_providers(model)), target)
    return any(_names_the_model(identity, target_model) for identity in identified)


def latest_alias_counted_models(model: str, llm_router: RegistryReader | None, team_id: str | None) -> tuple[str, ...]:
    """
    The names per-model rate limits, budgets and batch token limits count a request for ``model`` from ``team_id``
    under: a latest alias and its versioned model, or only ``model`` when the operator serves the name only with
    other models through the router's ``model_group_alias``, a routing group, or the deployments named after it, the
    caller's team model included. Limits are checked before the router picks a deployment, so a mapping with any
    deployment that serves the versioned model counts every call against it. A deployment serves the versioned
    model when the cost map cannot identify it, or when its ``base_model`` or model names the same model on any host
    (``_names_the_model``)
    """
    expanded: Final = expand_model_latest_alias(model)
    if llm_router is None or len(expanded) == 1:
        return expanded
    registry: Final = llm_router.registry()
    return _counted_models_at(
        model,
        weakref.ref(llm_router),
        team_id,
        _router_mapped_names(model, registry),
        registry.version,
        model_cost_version(apply_due_prices=False),
    )


@functools.lru_cache(maxsize=4096)
def _counted_models_at(
    model: str,
    llm_router: "weakref.ref[RegistryReader]",
    team_id: str | None,
    mapped: tuple[str, ...] | None,
    _registry_version: int,
    _cost_map: ModelCostVersion,
) -> tuple[str, ...]:
    expanded: Final = expand_model_latest_alias(model)
    reader: Final = llm_router()
    if reader is None:
        return expanded
    registry: Final = reader.registry()
    served: Final = (
        tuple(map(_serving_model, _own_deployments(model, registry, team_id)))
        if mapped is None
        else tuple(itertools.chain.from_iterable(_models_serving(name, registry, team_id) for name in mapped))
    )
    serves_target: Final = not served or any(_serves_latest_alias_target(serving, model) for serving in served)
    return expanded if serves_target else (model,)


def latest_alias_versioned_models(
    model: str, llm_router: RegistryReader, team_id: str | None = None
) -> tuple[str, ...]:
    """
    The models a request for ``model`` is served and counted as, in config order. A config model whose every
    deployment points at one latest alias becomes the config models that point only at the alias's versioned
    model, and stays itself when there are none or the caller's team has its own model of that name. A latest
    alias that neither a config model nor the caller's team model is named after becomes its versioned name. A
    name the router's ``model_group_alias`` or a routing group maps stays itself, so the operator's mapping decides.
    """
    registry: Final = llm_router.registry()
    if _router_mapped_names(model, registry) is not None:
        return ()
    own: Final = _own_deployments(model, registry, team_id)
    if not own:
        return expand_model_latest_alias(model)[1:]
    if not all(map(_is_shared_deployment, own)):
        return ()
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


def alias_target_model(target: str, llm_router: RegistryReader | None, team_id: str | None) -> str:
    """The model an alias to ``target`` is served as for a caller from ``team_id``: the versioned model of a latest
    alias no config model, team model of that team, ``model_group_alias`` or routing group answers to, else
    ``target`` itself"""
    if llm_router is None or not is_model_latest_alias(target):
        return target
    registry: Final = llm_router.registry()
    if _router_mapped_names(target, registry) is not None or _named_by(target, registry, team_id):
        return target
    return expand_model_latest_alias(target)[-1]


def latest_alias_config_models(llm_router: RegistryReader) -> Mapping[str, tuple[str, ...]]:
    """Each config model that is requested as a latest alias, with the config models that serve it instead"""
    names: Final = dict.fromkeys(name for name, _ in _underlying_models(llm_router.registry().deployments()))
    return {name: served for name in names if (served := latest_alias_versioned_models(name, llm_router))}
