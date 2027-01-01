# What is this?
## Common checks for /v1/models and `/model/info`
import asyncio
import contextvars
import copy
import functools
import itertools
import os
import re
from collections.abc import Callable, Collection, Container, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Final, TypeAlias, TypeVar, get_args

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import RUNTIME_MODEL_INFO_LOOKUP_MAX_WORKERS
from litellm.cost.shared.batch_rates import with_batch_rates
from litellm.litellm_core_utils.aws_partition import get_aws_partition, is_bedrock_arn
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_llm_provider_logic import (
    inferred_provider,
    resolve_model_and_provider_for_metadata,
)
from litellm.litellm_core_utils.litellm_logging import use_custom_pricing_for_model
from litellm.litellm_core_utils.llm_response_utils.get_api_base import configured_api_base, deployment_server
from litellm.litellm_core_utils.model_latest_aliases import is_model_latest_alias
from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter, PatternUtils
from litellm.llms.azure.chat.gpt_reasoning_transformation import AzureOpenAIGPT5Config
from litellm.llms.azure.chat.o_series_transformation import AZURE_O_SERIES_ROUTE
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.llms.base_llm.base_utils import BaseLLMModelInfo
from litellm.llms.bedrock.common_utils import (
    BEDROCK_MODEL_ID_SPECS,
    BEDROCK_ROUTING_PREFIXES,
    BedrockAgentRoute,
    BedrockRoute,
    get_all_bedrock_regions,
    get_bedrock_cross_region_inference_regions,
)
from litellm.llms.fireworks_ai.common_utils import FIREROUTER
from litellm.llms.ollama.common_utils import server_reported_model_info
from litellm.llms.vertex_ai.common_utils import (
    VertexAIModelRoute,
    get_vertex_ai_model_route,
    get_vertex_base_model_name,
    uses_vertex_gemini_api,
)
from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig
from litellm.proxy._types import SpecialModelNames, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list
from litellm.proxy.common_utils.model_listing_utils import (
    CallerAliases,
    TeamModelNameTranslator,
    alias_map,
    dispatched_model,
)
from litellm.repositories.object_permission_repository import ObjectPermissionRepository
from litellm.responses.main import RESPONSES_ROUTING_PREFIX, strip_responses_routing_prefix
from litellm.router import Router
from litellm.router_api import RouterRegistry, fallback_chain
from litellm.router_rust.surface.registry import cost_map_backend_model
from litellm.types.router import CredentialLiteLLMParams, Deployment, LiteLLM_Params
from litellm.types.utils import LlmProviders
from litellm.utils import (
    AZURE_MODEL_PLACEHOLDER,
    ProviderConfigManager,
    get_catalog_model_info,
    get_model_info_for_call,
    get_valid_models,
    looks_up_model_info_at_runtime,
    potential_model_names_in_lookup_order,
    provider_lists_served_model_ids,
    resolve_check_provider_endpoint,
)

LLM_PROVIDER_PREFIXES: Final = frozenset(llm_provider.value for llm_provider in LlmProviders)
_PROVIDERS_WITH_ROUTES_THE_CATALOG_LOOKUP_CANNOT_PARSE: Final = frozenset(
    provider.value
    for provider in (
        LlmProviders.HUGGINGFACE,
        LlmProviders.AWS_POLLY,
        LlmProviders.BLACK_FOREST_LABS,
        LlmProviders.MICROSOFT_365_COPILOT,
        LlmProviders.REDUCTO,
        LlmProviders.SCALEDOWN,
        LlmProviders.STABILITY,
        LlmProviders.TRANSCRIBE,
    )
)
_ROUTES_THE_CATALOG_LOOKUP_CANNOT_PARSE: Final = frozenset(
    (
        f"{LlmProviders.OPENAI.value}/chat_completions/",
        f"{LlmProviders.COHERE.value}/v1/",
        f"{LlmProviders.COHERE.value}/v2/",
        f"{LlmProviders.COHERE_CHAT.value}/v1/",
        f"{LlmProviders.COHERE_CHAT.value}/v2/",
        f"{LlmProviders.FIREWORKS_AI.value}/routers/",
        f"{LlmProviders.AZURE_AI.value}/model_router/",
        f"{LlmProviders.AZURE_AI.value}/model-router/",
    )
)
_ROUTE_PREFIXES_THE_CATALOG_LOOKUP_CANNOT_PARSE: Final = (
    f"{LlmProviders.FIREWORKS_AI.value}/{FIREROUTER}/",
    f"{LlmProviders.FIREWORKS_AI.value}/routers/{FIREROUTER}/",
    f"{LlmProviders.AZURE_AI.value}/speech/",
)
_FIREWORKS_ROUTER_ROUTES: Final = (
    f"{LlmProviders.FIREWORKS_AI.value}/routers/",
    f"{LlmProviders.FIREWORKS_AI.value}/{FIREROUTER}/",
)
_FIREWORKS_RESOURCE_PATH_PREFIX: Final = "accounts/"
_PROVIDER_BASE_URL_ENV_VAR_SUFFIXES: Final = ("_API_BASE", "_BASE_URL")
_PROVIDER_BASE_URL_ENV_VARS_NOT_NAMED_AFTER_THE_PROVIDER: Final = MappingProxyType(
    {
        LlmProviders.FRIENDLIAI.value: ("FRIENDLI_API_BASE",),
        LlmProviders.VOLCENGINE.value: ("ARK_API_BASE",),
        LlmProviders.DATABRICKS.value: ("DATABRICKS_HOST",),
        LlmProviders.DEEPSEEK.value: ("DEEPSEEK_ANTHROPIC_API_BASE",),
        LlmProviders.TENCENT.value: ("TENCENT_ANTHROPIC_API_BASE",),
        LlmProviders.MISTRAL.value: ("MISTRAL_AZURE_API_BASE",),
        LlmProviders.CHATGPT.value: ("OPENAI_CHATGPT_API_BASE",),
        LlmProviders.XAI.value: ("XAI_OAUTH_API_BASE",),
        LlmProviders.GRADIENT_AI.value: ("GRADIENT_AI_AGENT_ENDPOINT",),
        LlmProviders.DATAROBOT.value: ("DATAROBOT_ENDPOINT",),
        LlmProviders.BEDROCK.value: ("AWS_BEDROCK_RUNTIME_ENDPOINT",),
        LlmProviders.VERTEX_AI.value: ("VERTEXAI_API_BASE",),
    }
)
_PROVIDERS_CHECKED_AGAINST_THE_CATALOG_BEHIND_AN_API_BASE: Final = frozenset(
    provider.value
    for provider in (
        LlmProviders.TOGETHER_AI,
        LlmProviders.AZURE_AI,
        LlmProviders.WATSONX,
        LlmProviders.AZURE,
        LlmProviders.BEDROCK,
        LlmProviders.VERTEX_AI,
    )
)

_CREDENTIAL_LITELLM_PARAM_FIELDS = set(CredentialLiteLLMParams.model_fields)


_CREDENTIAL_LITELLM_PARAM_FIELDS = set(CredentialLiteLLMParams.model_fields)
_SHARED_CREDENTIAL_FIELDS: Final = ("api_key", "api_base")

_MODEL_LISTING_POOL: Final = ThreadPoolExecutor(thread_name_prefix="litellm-model-listing")

_MODEL_INFO_LOOKUP_POOL: Final = ThreadPoolExecutor(
    max_workers=RUNTIME_MODEL_INFO_LOOKUP_MAX_WORKERS, thread_name_prefix="litellm-model-info-lookup"
)

_PROVIDERS_LISTED_ONLY_THROUGH_A_DEPLOYMENT: Final = frozenset(
    {LlmProviders.OPENROUTER.value, LlmProviders.HOSTED_VLLM.value, LlmProviders.LITELLM_PROXY.value}
)

_Listed = TypeVar("_Listed")
_Row = TypeVar("_Row", bound=Mapping[str, object])


async def run_model_listing(listing: Callable[[], _Listed]) -> _Listed:
    context: Final = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(_MODEL_LISTING_POOL, context.run, listing)


async def run_model_info_lookup(lookup: Callable[[], _Listed]) -> _Listed:
    context: Final = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(_MODEL_INFO_LOOKUP_POOL, context.run, lookup)


def _check_wildcard_routing(model: str) -> bool:
    """
    Returns True if a model is a provider wildcard.

    eg:
    - anthropic/*
    - openai/*
    - *
    """
    if "*" in model:
        return True
    return False


def get_provider_models(provider: str, litellm_params: LiteLLM_Params | None = None) -> list[str] | None:
    """
    Returns the list of known models by provider
    """
    if provider == "*":
        return get_valid_models(litellm_params=litellm_params)

    if provider not in litellm.models_by_provider and _provider_model_info(provider) is None:
        return None
    return get_valid_models(
        check_provider_endpoint=True if provider == LlmProviders.LITELLM_PROXY.value else None,
        custom_llm_provider=provider,
        litellm_params=litellm_params,
    )


def _carries_shared_credentials(litellm_params: LiteLLM_Params) -> bool:
    values: Final = as_str_mapping(litellm_params.model_dump(exclude_none=True)) or {}
    return any(values.get(field) for field in _SHARED_CREDENTIAL_FIELDS)


def _catch_all_listing_provider(name_pattern: str, litellm_params: LiteLLM_Params) -> str | None:
    if not (_carries_shared_credentials(litellm_params) and resolve_check_provider_endpoint(None, litellm_params)):
        return "*"
    if litellm_params.custom_llm_provider == LlmProviders.CUSTOM_OPENAI.value and litellm_params.api_base:
        return LlmProviders.OPENAI.value
    if litellm_params.custom_llm_provider:
        return litellm_params.custom_llm_provider
    name_provider, has_provider_prefix, _ = name_pattern.partition("/")
    return name_provider if has_provider_prefix and name_provider in LLM_PROVIDER_PREFIXES else None


def _routes_by_model_name(litellm_params: LiteLLM_Params) -> bool:
    return litellm_params.model == "*" and not litellm_params.custom_llm_provider


def _inferred_route(model: str) -> tuple[str, str] | None:
    try:
        return resolve_model_and_provider_for_metadata(model)
    except Exception:  # noqa: BLE001  # get_llm_provider raises for an unknown name, which then has no route
        return None


def _id_routing_to(bare_model_id: str, provider: str) -> str:
    provider_model_id: Final = f"{provider}/{bare_model_id}"
    bare_route: Final = _inferred_route(bare_model_id)
    if bare_route is None or bare_route != _inferred_route(provider_model_id):
        return provider_model_id
    return bare_model_id if bare_route[1] == provider or catalog_entry(bare_model_id) else provider_model_id


def _ids_a_catch_all_routes_to(
    provider_models: Sequence[str], provider: str, litellm_params: LiteLLM_Params | None
) -> tuple[str, ...]:
    bare_model_ids: Final = tuple(model.removeprefix(f"{provider}/") for model in provider_models)
    if provider not in LLM_PROVIDER_PREFIXES or litellm_params is None or not _routes_by_model_name(litellm_params):
        return bare_model_ids
    served_model_ids: Final = provider_models if _lists_served_model_ids(provider, litellm_params) else bare_model_ids
    return tuple(_id_routing_to(model_id, provider) for model_id in served_model_ids)


def _listing_provider(name_pattern: str, name_provider: str, litellm_params: LiteLLM_Params | None) -> str | None:
    if litellm_params is None:
        return name_provider
    if litellm_params.model != "*":
        return litellm_params.model.split("/", 1)[0]
    return _catch_all_listing_provider(name_pattern, litellm_params)


def _lists_served_model_ids(provider: str, litellm_params: LiteLLM_Params | None) -> bool:
    return resolve_check_provider_endpoint(None, litellm_params) and provider_lists_served_model_ids(provider)


def _routable_served_ids(
    provider: str, litellm_params: LiteLLM_Params | None, provider_models: Sequence[str]
) -> Sequence[str]:
    if not _lists_served_model_ids(provider, litellm_params):
        return provider_models
    provider_id_prefix: Final = f"{provider}/"
    if litellm_params is not None and litellm_params.custom_llm_provider not in (None, "", provider):
        return tuple(
            served_model_id for served_model_id in provider_models if served_model_id.startswith(provider_id_prefix)
        )
    return tuple(f"{provider_id_prefix}{served_model_id}" for served_model_id in provider_models)


def _provider_model_info(provider: str) -> BaseLLMModelInfo | None:
    try:
        llm_provider: Final = LlmProviders(provider)
    except ValueError:
        return None
    return ProviderConfigManager.get_provider_model_info(model=None, provider=llm_provider)


def _get_models_from_access_groups(
    model_access_groups: dict[str, list[str]],
    all_models: list[str],
    include_model_access_groups: bool | None = False,
    proxy_model_list: Collection[str] | None = None,
) -> list[str]:
    # a grant naming both a deployed model and an access group means both at runtime
    # (_check_model_access_helper unions them), so listings must keep the literal too
    deployed_model_names: Final = (
        proxy_model_list if isinstance(proxy_model_list, AbstractSet) else frozenset(proxy_model_list or ())
    )
    kept_models: Final = [
        model
        for model in all_models
        if model not in model_access_groups or include_model_access_groups or model in deployed_model_names
    ]
    member_models: Final = [
        member for model in all_models if model in model_access_groups for member in model_access_groups[model]
    ]
    # a grant whose access groups have no visible member stays a restriction: an empty list would
    # read as no restriction in get_complete_model_list
    return kept_models + member_models or ([SpecialModelNames.no_default_models.value] if all_models else [])


async def get_mcp_server_ids(
    user_api_key_dict: UserAPIKeyAuth,
) -> list[str]:
    """
    Returns the list of MCP server ids for a given key by querying the object_permission table
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return []

    if user_api_key_dict.object_permission_id is None:
        return []

    # Make a direct SQL query to get just the mcp_servers
    try:
        result: Final = await ObjectPermissionRepository(prisma_client).table.find_unique(
            where={"object_permission_id": user_api_key_dict.object_permission_id},
        )
        if result and result.mcp_servers:
            return result.mcp_servers
        return []
    except Exception:
        return []


def get_key_models(
    user_api_key_dict: UserAPIKeyAuth,
    proxy_model_list: list[str],
    model_access_groups: dict[str, list[str]],
    include_model_access_groups: bool | None = False,
    only_model_access_groups: bool | None = False,
) -> list[str]:
    """
    Returns:
    - List of model name strings
    - Empty list if no models set
    - If model_access_groups is provided, only return models that are in the access groups
    - If include_model_access_groups is True, it includes the 'keys' of the model_access_groups
      in the response - {"beta-models": ["gpt-4", "claude-v1"]} -> returns 'beta-models'
    """
    all_models: list[str] = []
    if len(user_api_key_dict.models) > 0:
        all_models = list(user_api_key_dict.models)  # copy to avoid mutating cached objects
        if SpecialModelNames.all_team_models.value in all_models:
            all_models = list(user_api_key_dict.team_models)
            if SpecialModelNames.all_team_models.value in all_models:
                all_models = [model for model in all_models if model != SpecialModelNames.all_team_models.value]
                all_models.extend(proxy_model_list)
                if include_model_access_groups:
                    all_models.extend(model_access_groups.keys())
        if SpecialModelNames.all_proxy_models.value in all_models:
            all_models = list(proxy_model_list)  # copy to avoid mutating caller's list
            if include_model_access_groups:
                all_models.extend(model_access_groups.keys())

    all_models = _get_models_from_access_groups(
        model_access_groups=model_access_groups,
        all_models=all_models,
        include_model_access_groups=include_model_access_groups,
        proxy_model_list=proxy_model_list,
    )

    # deduplicate while preserving order
    all_models = list(dict.fromkeys(all_models))

    verbose_proxy_logger.debug("ALL KEY MODELS - %s", len(all_models))
    return all_models


_ACCESS_GROUPS: Final = TypeAdapter(list[object])
_DEPLOYMENTS_SCANNED_PER_NAMED_LOOKUP: Final = 16


def _deployments_named_any_of(registry: RouterRegistry, names: frozenset[str]) -> Iterable[object]:
    deployments: Final = registry.all()
    if len(names) * _DEPLOYMENTS_SCANNED_PER_NAMED_LOOKUP >= len(deployments):
        return deployments
    return itertools.chain.from_iterable(registry.deployments(name, source="named") or () for name in names)


@dataclass(frozen=True, slots=True)
class _OwnNameGroup:
    name: str
    group: str
    has_public_name: bool


def _own_name_groups(deployment: object, team_id: str, team_only_names: frozenset[str]) -> tuple[_OwnNameGroup, ...]:
    if not is_str_keyed_mapping(deployment):
        return ()
    name: Final = deployment.get("model_name")
    if not isinstance(name, str) or name not in team_only_names or _deployment_team_id(deployment) != team_id:
        return ()
    groups: Final = _model_info_field(deployment, "access_groups")
    if not isinstance(groups, list):
        return ()
    has_public_name: Final = bool(_model_info_field(deployment, "team_public_model_name"))
    return tuple(
        _OwnNameGroup(name, group, has_public_name)
        for group in _ACCESS_GROUPS.validate_python(groups)
        if isinstance(group, str)
    )


def _team_own_name_groups(
    deployments: Iterable[object], team_id: str | None, team_only_names: frozenset[str]
) -> frozenset[_OwnNameGroup]:
    if team_id is None or not team_only_names:
        return frozenset()
    return frozenset(
        itertools.chain.from_iterable(
            _own_name_groups(deployment, team_id, team_only_names) for deployment in deployments
        )
    )


def _alias_targets(registry: RouterRegistry, names: frozenset[str]) -> Mapping[str, str]:
    return MappingProxyType(
        {
            alias: target
            for alias in registry.aliases()
            if alias in names and (target := registry.resolve(alias, kind="alias")) is not None and "*" not in target
        }
    )


def _is_listed_alias(item: object) -> bool:
    return isinstance(item, str) or (is_str_keyed_mapping(item) and item.get("hidden") is not True)


def _public_name_alias_targets(registry: RouterRegistry, public_names: AbstractSet[str]) -> Mapping[str, str]:
    return MappingProxyType(
        {
            alias: target
            for alias, item in registry.aliases().items()
            if _is_listed_alias(item)
            and (target := registry.resolve(alias, kind="alias")) is not None
            and "*" not in target
            and target in public_names
        }
    )


def team_visible_model_access_groups(
    llm_router: Router, team_id: str | None
) -> dict[str, list[str]]:  # mutable-ok: get_team_models and get_complete_model_list take dict[str, list[str]]
    """
    Each model access group with the member names `team_id` may see: the models that belong to
    no team and that team's own models under their public names or, if absent, their configured names
    """
    registry: Final = llm_router.registry()
    shared_names: Final = frozenset(registry.names())
    own_team_names: Final = sorted(registry.names(kind="team_public", team_id=team_id)) if team_id is not None else []
    own_team_groups: Final = {name: registry.access_groups(model_name=name, team_id=team_id) for name in own_team_names}
    access_groups: Final = registry.access_groups()
    team_only_names: Final = frozenset(itertools.chain.from_iterable(access_groups.values())) - shared_names
    own_name_groups: Final = _team_own_name_groups(
        _deployments_named_any_of(registry, team_only_names), team_id, team_only_names
    )
    own_configured_names: Final = frozenset((own.name, own.group) for own in own_name_groups if not own.has_public_name)
    own_alias_target_groups: Final = frozenset((own.name, own.group) for own in own_name_groups)
    own_alias_targets: Final = _alias_targets(registry, team_only_names)
    own_public_name_aliases: Final = _public_name_alias_targets(registry, own_team_groups.keys())
    return {
        group: list(
            dict.fromkeys(
                (
                    *(
                        member
                        for member in members
                        if member in shared_names
                        or (member, group) in own_configured_names
                        or (own_alias_targets.get(member), group) in own_alias_target_groups
                    ),
                    *(name for name in own_team_names if group in own_team_groups[name]),
                    *(alias for alias, target in own_public_name_aliases.items() if group in own_team_groups[target]),
                )
            )
        )
        for group, members in access_groups.items()
    }


def get_team_models(
    team_models: list[str],
    proxy_model_list: list[str],
    model_access_groups: dict[str, list[str]],
    include_model_access_groups: bool | None = False,
    deployed_model_names: AbstractSet[str] | None = None,
) -> list[str]:
    """
    Returns:
    - List of model name strings
    - Empty list if no models set
    - If model_access_groups is provided, only return models that are in the access groups

    A caller resolving many teams against one ``proxy_model_list`` passes it as a set in
    ``deployed_model_names`` too, so each team does not rebuild it.
    """
    expands_to_proxy_models: Final = (
        SpecialModelNames.all_team_models.value in team_models
        or SpecialModelNames.all_proxy_models.value in team_models
    )
    expansion: Final = (
        (*proxy_model_list, *(model_access_groups if include_model_access_groups else ()))
        if expands_to_proxy_models
        else ()
    )
    named_models: Final = (model for model in team_models if model != SpecialModelNames.all_team_models.value)
    all_models: Final = _get_models_from_access_groups(
        model_access_groups=model_access_groups,
        all_models=list(dict.fromkeys((*named_models, *expansion))),
        include_model_access_groups=include_model_access_groups,
        proxy_model_list=deployed_model_names if deployed_model_names is not None else proxy_model_list,
    )

    verbose_proxy_logger.debug("ALL TEAM MODELS - %s", len(all_models))
    return list(dict.fromkeys(all_models))


def _resolve_router_alias(model: str, llm_router: Router | None) -> str:
    if "*" in model:
        return model
    resolved: Final = llm_router.registry().resolve(model) if llm_router is not None else None
    if resolved and resolved != model:
        return resolved
    return litellm.model_alias_map.get(model) or model


def _expand_wildcard_models(
    models: Sequence[str],
    *,
    return_wildcard_routes: bool | None,
    llm_router: Router | None,
    team_id: str | None,
    expand_wildcard_routes: bool,
) -> tuple[str, ...]:
    if not expand_wildcard_routes or not any("*" in model for model in models):
        return tuple(models)
    remaining: Final = list(models)
    expanded: Final = _get_wildcard_models(
        unique_models=remaining,
        return_wildcard_routes=return_wildcard_routes,
        llm_router=llm_router,
        team_id=team_id,
        expand_wildcard_routes=expand_wildcard_routes,
    )
    return tuple(dict.fromkeys((*remaining, *expanded)))


def _lists_only_under_a_known_provider(route: str) -> bool:
    provider, has_provider, _ = route.partition("*")[0].partition("/")
    return bool(has_provider) and provider in LLM_PROVIDER_PREFIXES


_REGEX_SYNTAX_BESIDES_ANY_CHARACTER: Final = frozenset("^$+?{}[]\\|()")


def _pattern_can_match_a_name_starting_with(name_start: str, pattern: str) -> bool:
    if not _REGEX_SYNTAX_BESIDES_ANY_CHARACTER.isdisjoint(pattern):
        return True
    return all(expected in (".", actual) for expected, actual in zip(pattern.partition("*")[0], name_start))


def _can_list_a_name_matching(route: str, patterns: Sequence[str]) -> bool:
    if not _lists_only_under_a_known_provider(route):
        return True
    route_start: Final = route.partition("*")[0]
    return any(_pattern_can_match_a_name_starting_with(route_start, pattern) for pattern in patterns)


def _route_deployment_ids(route: str, llm_router: Router | None, team_id: str | None) -> frozenset[object]:
    deployments: Final = llm_router.registry().deployments(route, team_id=team_id) if llm_router is not None else None
    return frozenset(_model_info_field(deployment, "id") for deployment in deployments or ())


def _team_route_lists_names_the_key_routes_miss(
    route: str, key_wildcard_patterns: Sequence[str], route_deployment_ids: Callable[[str], frozenset[object]]
) -> bool:
    if (
        "*" in key_wildcard_patterns
        or route in key_wildcard_patterns
        or not _can_list_a_name_matching(route, key_wildcard_patterns)
    ):
        return False
    deployment_ids: Final = route_deployment_ids(route)
    deployment_ids_key_routes_list: Final = frozenset[object]().union(
        *(route_deployment_ids(pattern) for pattern in key_wildcard_patterns)
    )
    return not deployment_ids or not deployment_ids <= deployment_ids_key_routes_list


_GRANTS_EVERY_MODEL: Final = frozenset(
    (SpecialModelNames.all_proxy_models.value, SpecialModelNames.all_team_models.value)
)


@dataclass(frozen=True, slots=True)
class AvailableModels:
    names: tuple[str, ...]
    team_alias_targets: Mapping[str, str] = field(default_factory=lambda: MappingProxyType[str, str]({}))

    def lookup_id_of(self, name: str, alias_lookup_id: Callable[[str], str]) -> str | None:
        return alias_lookup_id(name) if name in self.team_alias_targets else None

    def described_by_served_models(
        self, entries: Iterable[tuple[str, str]], alias_lookup_id: Callable[[str], str]
    ) -> tuple[tuple[str, str], ...]:
        return tuple((name, self.lookup_id_of(name, alias_lookup_id) or lookup_id) for name, lookup_id in entries)


@dataclass(frozen=True, slots=True)
class ModelListing:
    names: tuple[str, ...]
    team_aliases_by_target: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType[str, tuple[str, ...]]({})
    )

    def _listed_as(
        self, name: str, hidden_targets: Container[str], hidden_aliases: Container[str]
    ) -> tuple[tuple[str, str], ...]:
        aliases: Final = self.team_aliases_by_target.get(name)
        if aliases is None:
            return ((name, name),)
        if name in hidden_targets:
            return ()
        return tuple((alias, name) for alias in aliases if alias not in hidden_aliases)

    def with_team_aliases(
        self,
        names: Iterable[str],
        hidden_targets: Container[str] = frozenset[str](),
        hidden_aliases: Container[str] = frozenset[str](),
    ) -> AvailableModels:
        listed: Final = tuple(
            itertools.chain.from_iterable(self._listed_as(name, hidden_targets, hidden_aliases) for name in names)
        )
        own_names: Final = frozenset(name for name, target in listed if name == target)
        return AvailableModels(
            tuple(dict.fromkeys(name for name, _ in listed)),
            MappingProxyType({name: target for name, target in listed if name not in own_names}),
        )


_NO_ACCESS_GROUPS: Final[Mapping[str, Sequence[str]]] = MappingProxyType({})


def _intersect_key_and_team_models(
    key_models: Sequence[str],
    team_models: Sequence[str],
    proxy_model_list: Sequence[str],
    team_model_aliases: Mapping[str, object] | None = None,
    llm_router: Router | None = None,
    return_wildcard_routes: bool | None = False,
    team_id: str | None = None,
    expand_wildcard_routes: bool = True,
    model_access_groups: Mapping[str, Sequence[str]] | None = None,
) -> ModelListing:
    expand: Final = functools.partial(
        _expand_wildcard_models,
        return_wildcard_routes=return_wildcard_routes,
        llm_router=llm_router,
        team_id=team_id,
        expand_wildcard_routes=expand_wildcard_routes,
    )
    if "*" in team_models or not _GRANTS_EVERY_MODEL.isdisjoint(team_models):
        return ModelListing(expand(key_models))

    effective_key_models: Final = tuple(
        model for model in key_models if model != SpecialModelNames.no_default_models.value
    )
    effective_team_models: Final = tuple(
        model for model in team_models if model != SpecialModelNames.no_default_models.value
    )
    if not effective_key_models or not (effective_team_models or team_model_aliases):
        return ModelListing(())

    if not _GRANTS_EVERY_MODEL.isdisjoint(effective_key_models):
        return ModelListing(expand(effective_team_models))

    team_wildcard_patterns: Final = tuple(model for model in effective_team_models if "*" in model)
    key_wildcard_patterns: Final = tuple(model for model in effective_key_models if "*" in model)

    expanded_key_models: Final = expand(effective_key_models)
    route_deployment_ids: Final = functools.cache(
        functools.partial(_route_deployment_ids, llm_router=llm_router, team_id=team_id)
    )
    expanded_team_models: Final = (
        expand(
            tuple(
                model
                for model in effective_team_models
                if "*" not in model
                or _team_route_lists_names_the_key_routes_miss(model, key_wildcard_patterns, route_deployment_ids)
            )
            if expand_wildcard_routes
            else effective_team_models
        )
        if key_wildcard_patterns
        else effective_team_models
    )

    from litellm.proxy.proxy_server import general_settings_view

    internal_to_public: Final = (
        TeamModelNameTranslator.build_internal_to_public_map(llm_router, general_settings_view())
        if llm_router is not None and any(model.startswith("model_name_") for model in effective_team_models)
        else {}
    )
    team_public_names: Final = tuple(
        internal_to_public[model] for model in effective_team_models if model in internal_to_public
    )
    deployed_model_names: Final = frozenset(proxy_model_list)
    deleted_team_model_prefix: Final = f"model_name_{team_id}_"
    str_team_aliases: Final = (
        {
            alias: target
            for alias, target in team_model_aliases.items()
            if isinstance(target, str)
            and (
                llm_router is None
                or not target.startswith(deleted_team_model_prefix)
                or target in llm_router.registry().index("model_name")
            )
        }
        if team_model_aliases
        else None
    )
    base_team_model_set: Final = frozenset((*effective_team_models, *expanded_team_models, *team_public_names))
    team_alias_names: Final = tuple(str_team_aliases) if str_team_aliases else ()
    # An alias left pointing at a deleted team model rewrites nothing, so chat sends its name to the deployed model
    leftover_aliases_named_like_a_model: Final = tuple(
        alias
        for alias in team_model_aliases or ()
        if alias not in (str_team_aliases or ()) and alias in deployed_model_names
    )
    team_model_set: Final = frozenset(
        (
            *base_team_model_set,
            *(alias for alias in team_alias_names if effective_team_models or alias not in deployed_model_names),
            *leftover_aliases_named_like_a_model,
        )
    )

    def _owning_team_names(model: str) -> tuple[str, ...]:
        if llm_router is None or team_id is None or not model.startswith(f"model_name_{team_id}_"):
            return ()
        deployment: Final = llm_router.registry().deployments(model, source="first_in_group")
        if deployment is None or deployment.model_info.team_id != team_id:
            return ()
        public_name: Final = deployment.model_info.team_public_model_name
        legacy_aliases: Final = tuple(alias for alias, target in (str_team_aliases or {}).items() if target == model)
        return (*((public_name,) if public_name else ()), *legacy_aliases)

    def _allowed_by_team(model: str) -> bool:
        resolved: Final = _resolve_router_alias(model, llm_router)
        direct_candidates: Final = tuple(dict.fromkeys((model, resolved)))
        owning_names: Final = _owning_team_names(model)
        if any(candidate in team_model_set for candidate in direct_candidates) or any(
            name in base_team_model_set for name in owning_names
        ):
            return True
        return bool(team_wildcard_patterns) and any(
            model_matches_any_wildcard_pattern_in_list(model=candidate, allowed_model_list=team_wildcard_patterns)
            for candidate in (*direct_candidates, *owning_names)
        )

    def _key_access_group_reaches_team(model: str) -> bool:
        members: Final = () if model in deployed_model_names else (model_access_groups or {}).get(model, ())
        return any(_allowed_by_team(member) for member in members)

    expanded_key_model_set: Final = frozenset(expanded_key_models)

    def _allowed_by_key(model: str) -> bool:
        return model in expanded_key_model_set or (
            bool(key_wildcard_patterns)
            and model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=key_wildcard_patterns)
        )

    keep_wildcards: Final = bool(return_wildcard_routes)
    keep_unexpanded_wildcards: Final = keep_wildcards and not expand_wildcard_routes
    from_key: Final = tuple(
        model
        for model in expanded_key_models
        if ("*" not in model or keep_wildcards) and (_allowed_by_team(model) or _key_access_group_reaches_team(model))
    )
    team_router_aliases: Final = tuple(
        model
        for model in effective_team_models
        if (target := _resolve_router_alias(model, llm_router)) != model and _allowed_by_key(target)
    )
    from_team: Final = (
        tuple(
            model
            for model in (
                *expanded_team_models,
                *team_public_names,
                *team_alias_names,
                *leftover_aliases_named_like_a_model,
            )
            if ("*" not in model or keep_unexpanded_wildcards)
            and model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=key_wildcard_patterns)
        )
        if key_wildcard_patterns
        else ()
    )

    listed: Final = tuple(dict.fromkeys((*from_key, *from_team, *team_router_aliases)))
    listed_names: Final = frozenset(listed)
    team_aliases_of_dropped_key_models: Final = tuple(
        (alias, target)
        for alias, target in (str_team_aliases or {}).items()
        if alias not in listed_names and target not in listed_names and _allowed_by_key(target)
    )
    dropped_key_models: Final = tuple(dict.fromkeys(target for _, target in team_aliases_of_dropped_key_models))
    return ModelListing(
        (*listed, *dropped_key_models),
        MappingProxyType(
            {
                model: tuple(alias for alias, target in team_aliases_of_dropped_key_models if target == model)
                for model in dropped_key_models
            }
        ),
    )


def get_complete_model_listing(
    key_models: Sequence[str],
    team_models: Sequence[str],
    proxy_model_list: Sequence[str],
    user_model: str | None,
    infer_model_from_keys: bool | None,
    return_wildcard_routes: bool | None = False,
    llm_router: Router | None = None,
    model_access_groups: Mapping[str, Sequence[str]] = _NO_ACCESS_GROUPS,
    include_model_access_groups: bool | None = False,
    only_model_access_groups: bool | None = False,
    team_id: str | None = None,
    expand_wildcard_routes: bool = True,
    team_model_aliases: Mapping[str, object] | None = None,
) -> ModelListing:
    """Logic for returning complete model list for a given key + team pair"""

    """
    - If both key and team lists are non-empty -> intersect them (both are enforced at call time)
    - If key list is empty -> defer to team list
    - If team list is empty -> defer to proxy model list

    If list contains wildcard -> return known provider models
    """

    unique_models: Final[list[str]] = []

    def append_unique(models: Iterable[str]) -> None:
        for model in models:
            if model not in unique_models and model != SpecialModelNames.no_default_models.value:
                unique_models.append(model)

    intersection: Final = (
        _intersect_key_and_team_models(
            key_models=key_models,
            team_models=team_models,
            proxy_model_list=proxy_model_list,
            team_model_aliases=team_model_aliases,
            llm_router=llm_router,
            return_wildcard_routes=return_wildcard_routes,
            team_id=team_id,
            expand_wildcard_routes=expand_wildcard_routes,
            model_access_groups=model_access_groups,
        )
        if key_models and team_models
        else ModelListing(())
    )
    if key_models and team_models:
        append_unique(intersection.names)
    elif key_models:
        append_unique(key_models)
    elif team_models:
        append_unique(team_models)
    else:
        append_unique(proxy_model_list)
        if include_model_access_groups:
            append_unique(list(model_access_groups.keys()))  # TODO: keys order

        if user_model:
            append_unique([user_model])

        if infer_model_from_keys:
            valid_models: Final = get_valid_models()
            append_unique(valid_models)

    if only_model_access_groups:
        return ModelListing(
            tuple(
                model
                for model in unique_models
                if model in model_access_groups and model not in intersection.team_aliases_by_target
            )
        )

    if key_models and team_models and expand_wildcard_routes:
        return replace(intersection, names=tuple(unique_models))

    all_wildcard_models: Final = _get_wildcard_models(
        unique_models=unique_models,
        return_wildcard_routes=return_wildcard_routes,
        llm_router=llm_router,
        team_id=team_id,
        expand_wildcard_routes=expand_wildcard_routes,
    )

    return replace(intersection, names=tuple(dict.fromkeys(unique_models + all_wildcard_models)))


def get_complete_model_list(
    key_models: Sequence[str],
    team_models: Sequence[str],
    proxy_model_list: Sequence[str],
    user_model: str | None,
    infer_model_from_keys: bool | None,
    return_wildcard_routes: bool | None = False,
    llm_router: Router | None = None,
    model_access_groups: Mapping[str, Sequence[str]] = _NO_ACCESS_GROUPS,
    include_model_access_groups: bool | None = False,
    only_model_access_groups: bool | None = False,
    team_id: str | None = None,
    expand_wildcard_routes: bool = True,
    team_model_aliases: Mapping[str, object] | None = None,
) -> list[str]:
    listing: Final = get_complete_model_listing(
        key_models=key_models,
        team_models=team_models,
        proxy_model_list=proxy_model_list,
        user_model=user_model,
        infer_model_from_keys=infer_model_from_keys,
        return_wildcard_routes=return_wildcard_routes,
        llm_router=llm_router,
        model_access_groups=model_access_groups,
        include_model_access_groups=include_model_access_groups,
        only_model_access_groups=only_model_access_groups,
        team_id=team_id,
        expand_wildcard_routes=expand_wildcard_routes,
        team_model_aliases=team_model_aliases,
    )
    return list(listing.with_team_aliases(listing.names).names)


def _hydrate_litellm_credential_name(
    litellm_params: LiteLLM_Params | None,
) -> LiteLLM_Params | None:
    if litellm_params is None or litellm_params.litellm_credential_name is None:
        return litellm_params

    credential_values: Final = CredentialAccessor.get_credential_values(litellm_params.litellm_credential_name)
    if not credential_values:
        return litellm_params

    litellm_params = litellm_params.model_copy()
    for key, value in credential_values.items():
        if key in _CREDENTIAL_LITELLM_PARAM_FIELDS and getattr(litellm_params, key, None) is None:
            setattr(litellm_params, key, value)
    litellm_params.litellm_credential_name = None
    return litellm_params


def _is_routing_segment(
    segment: str, provider: str, name_segments: frozenset[str], provider_model_ids: tuple[str, ...]
) -> bool:
    return (
        "*" not in segment
        and segment != provider
        and segment not in name_segments
        and not any(model_id.startswith(f"{segment}/") for model_id in provider_model_ids)
    )


def _without_routing_segments(
    model_pattern: str, provider: str, name_pattern: str, provider_model_ids: tuple[str, ...]
) -> str:
    segments: Final = model_pattern.split("/")
    name_segments: Final = frozenset(name_pattern.split("/")[1:])
    routing_segments: Final = tuple(
        itertools.takewhile(
            lambda segment: _is_routing_segment(segment, provider, name_segments, provider_model_ids), segments[:-1]
        )
    )
    return "/".join(segments[len(routing_segments) :])


def _lists_name_fragments(name_pattern: str, deployment_pattern: str) -> bool:
    deployment_partial_word: Final = deployment_pattern.partition("*")[0].rpartition("/")[2]
    name_partial_word: Final = name_pattern.partition("*")[0].rpartition("/")[2]
    return deployment_partial_word[-1:].isalnum() and not name_partial_word


def _routes_back_to(
    listed_id: str,
    name_regex: re.Pattern[str],
    catalog_route: tuple[str, str],
    deployment_pattern: str,
    routes_to_model: Callable[[str, str], bool],
) -> bool:
    name_match: Final = name_regex.match(listed_id)
    catalog_pattern, catalog_id = catalog_route
    return (
        name_match is not None
        and PatternMatchRouter.set_deployment_model_name(
            matched_pattern=name_match, litellm_deployment_litellm_model=catalog_pattern
        )
        == catalog_id
        and routes_to_model(
            listed_id,
            PatternMatchRouter.set_deployment_model_name(
                matched_pattern=name_match, litellm_deployment_litellm_model=deployment_pattern
            ),
        )
    )


def _resolves_to_catalog_model(model: str, provider: str, provider_model_ids: frozenset[str]) -> bool:
    provider_id_prefix: Final = f"{provider}/"
    resolved_model: Final = (
        f"{provider_id_prefix}{strip_responses_routing_prefix(model.removeprefix(provider_id_prefix))}"
    )
    return any(
        name.removeprefix(provider_id_prefix) in provider_model_ids
        for name in potential_model_names_in_lookup_order(resolved_model, provider)
    )


def _provider_base_url_is_set_in_env(provider: str) -> bool:
    env_name: Final = provider.upper().replace("-", "_")
    env_prefixes: Final = frozenset((env_name, *env_name.split("_")))
    named_after_the_provider: Final = (
        f"{prefix}{suffix}" for prefix, suffix in itertools.product(env_prefixes, _PROVIDER_BASE_URL_ENV_VAR_SUFFIXES)
    )
    return any(
        os.environ.get(env_var)
        for env_var in itertools.chain(
            named_after_the_provider, _PROVIDER_BASE_URL_ENV_VARS_NOT_NAMED_AFTER_THE_PROVIDER.get(provider, ())
        )
    )


@dataclass(frozen=True, slots=True)
class _DeploymentEndpoint:
    serves_the_provider_catalog: bool
    is_the_providers_own: bool


def _deployment_api_base(provider: str, litellm_params: LiteLLM_Params) -> str | None:
    bedrock_runtime_endpoint: Final = (
        litellm_params.aws_bedrock_runtime_endpoint if provider == LlmProviders.BEDROCK.value else None
    )
    return configured_api_base(litellm_params) or bedrock_runtime_endpoint


def _deployment_endpoint(provider: str, litellm_params: LiteLLM_Params | None) -> _DeploymentEndpoint:
    deployment_api_base: Final = _deployment_api_base(provider, litellm_params) if litellm_params is not None else None
    is_the_providers_own: Final = not (
        deployment_api_base or litellm.api_base or _provider_base_url_is_set_in_env(provider)
    )
    return _DeploymentEndpoint(
        serves_the_provider_catalog=is_the_providers_own
        or provider in _PROVIDERS_CHECKED_AGAINST_THE_CATALOG_BEHIND_AN_API_BASE,
        is_the_providers_own=is_the_providers_own,
    )


def _bedrock_routing_segments() -> Iterable[str]:
    routes: Final[tuple[BedrockRoute, ...]] = get_args(BedrockRoute)
    agent_routes: Final[tuple[BedrockAgentRoute, ...]] = get_args(BedrockAgentRoute)
    return itertools.chain(
        frozenset(routes).difference(agent_routes),
        BEDROCK_MODEL_ID_SPECS,
        (prefix.removesuffix("/") for prefix in BEDROCK_ROUTING_PREFIXES),
        get_all_bedrock_regions(),
    )


def _azure_routing_segments() -> Iterable[str]:
    return (
        route.removesuffix("/")
        for route in (
            AZURE_O_SERIES_ROUTE,
            AzureOpenAIGPT5Config.GPT5_SERIES_ROUTE,
            RESPONSES_ROUTING_PREFIX,
        )
    )


_ROUTING_SEGMENTS_BY_PROVIDER: Final[Mapping[str, Callable[[], Iterable[str]]]] = MappingProxyType(
    {
        LlmProviders.BEDROCK.value: _bedrock_routing_segments,
        LlmProviders.AZURE.value: _azure_routing_segments,
    }
)


@functools.cache
def _known_routing_segments(provider: str) -> frozenset[str]:
    routing_segments: Final = _ROUTING_SEGMENTS_BY_PROVIDER.get(provider)
    return frozenset(routing_segments()) if routing_segments is not None else frozenset()


_VERTEX_ROUTES_A_CALL_STRIPS: Final = frozenset(
    (f"{VertexAIModelRoute.MODEL_GARDEN.value}/", f"{VertexAIModelRoute.PARTNER_MODELS.value}/")
)


def _call_strips_routing_prefix(provider: str, routing_prefix: str) -> bool:
    if provider == LlmProviders.VERTEX_AI.value:
        return (
            VertexGeminiConfig.is_model_gemini_spec_model(routing_prefix)
            or routing_prefix in _VERTEX_ROUTES_A_CALL_STRIPS
        )
    return frozenset(routing_prefix.removesuffix("/").split("/")) <= _known_routing_segments(provider)


def _catalog_lookup_parses_route(provider: str, routing_prefix: str) -> bool:
    route: Final = f"{provider}/{routing_prefix}"
    return (
        provider not in _PROVIDERS_WITH_ROUTES_THE_CATALOG_LOOKUP_CANNOT_PARSE
        and not _call_strips_routing_prefix(provider, routing_prefix)
        and route not in _ROUTES_THE_CATALOG_LOOKUP_CANNOT_PARSE
        and not route.startswith(_ROUTE_PREFIXES_THE_CATALOG_LOOKUP_CANNOT_PARSE)
    )


def _cross_region_profile_geo(model_id: str) -> str | None:
    geo: Final = model_id.partition(".")[0]
    return geo if geo in get_bedrock_cross_region_inference_regions() else None


def _partition_serving_geo(geo: str) -> str:
    return get_aws_partition(f"{geo}-").partition


def _names_a_cross_region_inference_profile_in(partition: str) -> Callable[[str], bool]:
    def names_one(model_id: str) -> bool:
        geo: Final = _cross_region_profile_geo(model_id)
        return geo is not None and _partition_serving_geo(geo) == partition

    return names_one


def _names_a_foundation_model(model_id: str) -> bool:
    return _cross_region_profile_geo(model_id) is None and "." in model_id and "/" not in model_id


def _bedrock_ids_an_arn_route_can_reach(routing_prefix: str, provider_model_ids: tuple[str, ...]) -> tuple[str, ...]:
    arn: Final = routing_prefix.removesuffix("/").rpartition("/")[2]
    if not is_bedrock_arn(arn):
        return provider_model_ids
    match arn.rpartition(":")[2]:
        case "inference-profile":
            return tuple(filter(_names_a_cross_region_inference_profile_in(arn.split(":")[1]), provider_model_ids))
        case "foundation-model":
            return tuple(filter(_names_a_foundation_model, provider_model_ids))
        case _:
            return ()


_GOOGLE_PUBLISHER: Final = "google"


def _names_a_model_the_gemini_route_serves(routing_prefix: str) -> Callable[[str], bool]:
    def names_one(model_id: str) -> bool:
        routed_model: Final = f"{routing_prefix}{model_id}"
        if get_vertex_ai_model_route(routed_model) is VertexAIModelRoute.MODEL_GARDEN:
            return get_vertex_base_model_name(routed_model) == model_id
        publisher, _, _ = model_id.rpartition("/")
        return publisher == _GOOGLE_PUBLISHER if publisher else uses_vertex_gemini_api(model_id)

    return names_one


_PROVIDERS_WHOSE_ROUTED_CALLS_SEND_A_LATEST_ALIAS_UNRESOLVED: Final = frozenset(
    (LlmProviders.BEDROCK.value, LlmProviders.VERTEX_AI.value)
)


def _ids_a_routed_call_resolves(
    provider: str, routing_prefix: str, provider_model_ids: tuple[str, ...], endpoint: _DeploymentEndpoint
) -> tuple[str, ...]:
    if (
        not strip_responses_routing_prefix(routing_prefix)
        or not endpoint.is_the_providers_own
        or provider not in _PROVIDERS_WHOSE_ROUTED_CALLS_SEND_A_LATEST_ALIAS_UNRESOLVED
    ):
        return provider_model_ids
    return tuple(model_id for model_id in provider_model_ids if not is_model_latest_alias(model_id, provider))


def _model_ids_a_route_can_reach(
    provider: str, routing_prefix: str, provider_model_ids: tuple[str, ...]
) -> tuple[str, ...]:
    if provider == LlmProviders.BEDROCK.value:
        return _bedrock_ids_an_arn_route_can_reach(routing_prefix, provider_model_ids)
    if provider == LlmProviders.VERTEX_AI.value and VertexGeminiConfig.is_model_gemini_spec_model(routing_prefix):
        return tuple(filter(_names_a_model_the_gemini_route_serves(routing_prefix), provider_model_ids))
    if not f"{provider}/{routing_prefix}".startswith(_FIREWORKS_ROUTER_ROUTES):
        return provider_model_ids
    return tuple(
        model_id for model_id in provider_model_ids if not model_id.startswith(_FIREWORKS_RESOURCE_PATH_PREFIX)
    )


def _routes_to_catalog_model(
    routes_to_model: Callable[[str, str], bool], provider: str, provider_model_ids: frozenset[str]
) -> Callable[[str, str], bool]:
    return lambda listed_id, model: (
        routes_to_model(listed_id, model) and _resolves_to_catalog_model(model, provider, provider_model_ids)
    )


def _ids_routing_to_catalog_models(
    name_pattern: str,
    deployment_pattern: str,
    provider: str,
    catalog_ids: Sequence[str],
    routes_to_model: Callable[[str, str], bool],
    endpoint: _DeploymentEndpoint,
) -> tuple[str, ...]:
    if name_pattern.count("*") > deployment_pattern.count("*"):
        return _catalog_ids_a_wider_name_matches(
            name_pattern, deployment_pattern, provider, catalog_ids, routes_to_model, endpoint
        )
    if name_pattern.count("*") != deployment_pattern.count("*") or _lists_name_fragments(
        name_pattern, deployment_pattern
    ):
        return ()
    provider_id_prefix: Final = f"{provider}/"
    provider_model_ids: Final = tuple(catalog_id.removeprefix(provider_id_prefix) for catalog_id in catalog_ids)
    deployment_model_pattern_without_provider: Final = deployment_pattern.removeprefix(provider_id_prefix)
    catalog_pattern: Final = _without_routing_segments(
        deployment_model_pattern_without_provider, provider, name_pattern, provider_model_ids
    )
    routing_prefix: Final = deployment_model_pattern_without_provider.removesuffix(catalog_pattern)
    reaches_catalog_model: Final = (
        _routes_to_catalog_model(routes_to_model, provider, frozenset(provider_model_ids))
        if routing_prefix
        and endpoint.serves_the_provider_catalog
        and _catalog_lookup_parses_route(provider, routing_prefix)
        else routes_to_model
    )
    deployment_model_pattern: Final = f"{provider_id_prefix}{catalog_pattern}"
    deployment_regex: Final = re.compile(PatternMatchRouter().pattern_to_regex(deployment_model_pattern))
    name_regex: Final = re.compile(PatternMatchRouter().pattern_to_regex(name_pattern))
    catalog_matches: Final = (
        deployment_regex.fullmatch(f"{provider_id_prefix}{model_id}")
        for model_id in _model_ids_a_route_can_reach(
            provider,
            routing_prefix,
            _ids_a_routed_call_resolves(provider, routing_prefix, provider_model_ids, endpoint),
        )
    )
    listed_ids: Final = (
        (
            PatternMatchRouter.set_deployment_model_name(
                matched_pattern=catalog_match, litellm_deployment_litellm_model=name_pattern
            ),
            catalog_match.string,
        )
        for catalog_match in catalog_matches
        if catalog_match is not None
    )
    return tuple(
        dict.fromkeys(
            listed_id
            for listed_id, catalog_id in listed_ids
            if listed_id
            and _routes_back_to(
                listed_id, name_regex, (deployment_model_pattern, catalog_id), deployment_pattern, reaches_catalog_model
            )
        )
    )


def _names_whole_models(name_pattern: str) -> bool:
    return name_pattern.count("*") == 1 and name_pattern.endswith("/*")


@dataclass(frozen=True, slots=True)
class _Rivals:
    direct: tuple[re.Pattern[str], ...]
    under_a_provider: tuple[re.Pattern[str], ...]


RivalPatterns: TypeAlias = Callable[[str], _Rivals | None]


def _rival_may_take(listed_id: str, rivals: _Rivals) -> bool:
    if any(rival.match(listed_id) for rival in rivals.direct):
        return True
    if not rivals.under_a_provider:
        return False
    provider_request: Final = f"{inferred_provider(listed_id)}/{listed_id}"
    return any(rival.match(provider_request) for rival in rivals.under_a_provider)


_AZURE_PLACEHOLDER_IDS: Final = frozenset(
    (AZURE_MODEL_PLACEHOLDER, f"{LlmProviders.AZURE.value}/{AZURE_MODEL_PLACEHOLDER}")
)


def _routes_through_alias(
    name_pattern: str,
    rivals: _Rivals | None,
    routes_to_model: Callable[[str, str], bool],
) -> Callable[[str], bool]:
    alias_regex: Final = _wildcard_name_regex(name_pattern)

    def routes_through(listed_id: str) -> bool:
        alias_match: Final = alias_regex.match(listed_id)
        if alias_match is None or alias_match.group(1) in _AZURE_PLACEHOLDER_IDS:
            return False
        no_rival_matches: Final = rivals is not None and not _rival_may_take(listed_id, rivals)
        return no_rival_matches or routes_to_model(listed_id, alias_match.group(1))

    return routes_through


def _reads_as_another_catalog_id(listed_id: str, catalog_id: str, name_scope: str, catalog: AbstractSet[str]) -> bool:
    read_as: Final = listed_id.removeprefix(name_scope)
    return read_as != catalog_id and read_as in catalog


def _ids_routing_through_catch_all(
    name_pattern: str, catalog_ids: Sequence[str], routes_through: Callable[[str], bool]
) -> tuple[str, ...]:
    if name_pattern.count("*") != 1:
        return ()
    name_scope: Final = "".join(name_pattern.partition("*")[0].rpartition("/")[:2])
    catalog: Final = frozenset(catalog_ids)
    named_ids: Final = ((name_pattern.replace("*", catalog_id), catalog_id) for catalog_id in catalog_ids)
    listed_ids: Final = (
        listed_id
        for listed_id, catalog_id in named_ids
        if not _reads_as_another_catalog_id(listed_id, catalog_id, name_scope, catalog) and routes_through(listed_id)
    )
    return tuple(dict.fromkeys(listed_ids))


def _catch_all_catalog(name_pattern: str, litellm_params: LiteLLM_Params | None) -> Sequence[str]:
    pinned_provider: Final = litellm_params.custom_llm_provider if litellm_params is not None else None
    listing_provider: Final = pinned_provider or (
        _catch_all_listing_provider(name_pattern, litellm_params) if litellm_params is not None else "*"
    )
    if listing_provider is None:
        return ()
    catalog_ids: Final = get_provider_models(provider=listing_provider, litellm_params=litellm_params) or ()
    if pinned_provider is None or not _lists_served_model_ids(pinned_provider, litellm_params):
        return catalog_ids
    provider_id_prefix: Final = f"{pinned_provider}/"
    return tuple(
        f"{provider_id_prefix}{served_model_id}" if served_model_id.startswith(provider_id_prefix) else served_model_id
        for served_model_id in catalog_ids
    )


def _pins_a_catch_all_to_a_live_listing(wildcard_model: str, litellm_params: LiteLLM_Params | None) -> bool:
    return (
        wildcard_model != "*"
        and litellm_params is not None
        and litellm_params.model == "*"
        and litellm_params.custom_llm_provider is not None
        and _lists_served_model_ids(litellm_params.custom_llm_provider, litellm_params)
    )


def _catalog_ids_a_wider_name_matches(
    name_pattern: str,
    deployment_pattern: str,
    provider: str,
    catalog_ids: Sequence[str],
    routes_to_model: Callable[[str, str], bool],
    endpoint: _DeploymentEndpoint,
) -> tuple[str, ...]:
    name_regex: Final = _wildcard_name_regex(name_pattern)
    return tuple(
        catalog_id
        for catalog_id in _ids_routing_to_catalog_models(
            deployment_pattern, deployment_pattern, provider, catalog_ids, routes_to_model, endpoint
        )
        if name_regex.fullmatch(catalog_id)
    )


def _model_info_field(deployment: Mapping[str, object], field: str) -> object:
    model_info: Final = deployment.get("model_info")
    return model_info.get(field) if is_str_keyed_mapping(model_info) else None


def _deployment_team_id(deployment: Mapping[str, object]) -> str | None:
    team_id: Final = _model_info_field(deployment, "team_id")
    return team_id if isinstance(team_id, str) else None


def _cached_wildcard_routing(llm_router: Router | None) -> Callable[[str, str | None], frozenset[str]] | None:
    if llm_router is None:
        return None
    registry: Final = llm_router.registry()

    def wildcard_routed_models(model: str, team_id: str | None) -> frozenset[str]:
        routed: Final[frozenset[str]] = registry.names(model, kind="wildcard", team_id=team_id)
        return routed

    return functools.cache(wildcard_routed_models)


def _deployed_by_name(llm_router: Router | None) -> Callable[[str, str | None], bool]:
    if llm_router is None:
        return lambda _model, _team_id: False
    registry: Final = llm_router.registry()
    deployed_names: Final = frozenset(registry.names(kind="group_set"))
    team_deployed_names: Final = frozenset(registry.index("team_model"))
    return lambda model, team_id: model in deployed_names or (team_id, model) in team_deployed_names


def _literal_start(regex: str) -> str:
    return regex.partition("(.*)")[0]


def _prefixes_overlap(first: str, second: str) -> bool:
    return first.startswith(second) or second.startswith(first)


def _may_match_directly(own_regex: str, regex: str) -> bool:
    return regex != own_regex and _prefixes_overlap(_literal_start(regex), _literal_start(own_regex))


_UNINFERRED_PROVIDER: Final = str(None)


def _may_name_a_provider(escaped_provider: str) -> bool:
    provider: Final = re.sub(r"\\(.)", r"\1", escaped_provider)
    return provider == _UNINFERRED_PROVIDER or inferred_provider(f"{provider}/{provider}") == provider


def _may_match_under_a_provider(own_regex: str, regex: str) -> bool:
    provider, has_provider, rest = _literal_start(regex).partition("/")
    if not has_provider:
        return True
    return _prefixes_overlap(rest, _literal_start(own_regex)) and _may_name_a_provider(provider)


def _can_take_ids_of(own_regex: str, regex: str) -> bool:
    return _may_match_directly(own_regex, regex) and PatternUtils.calculate_pattern_specificity(
        regex
    ) >= PatternUtils.calculate_pattern_specificity(own_regex)


def _compiled(regexes: Iterable[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(regex) for regex in regexes)


def _pattern_regexes(pattern_router: PatternMatchRouter | None) -> tuple[str, ...]:
    if pattern_router is None:
        return ()
    return tuple(pattern_router.patterns)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # untyped deployment lists


def _rival_patterns(llm_router: Router | None, team_id: str | None) -> RivalPatterns:
    if llm_router is None:
        return lambda _name_pattern: None
    registry: Final = llm_router.registry()
    router_regexes: Final = _pattern_regexes(registry.patterns())
    team_regexes: Final = _pattern_regexes(registry.patterns(team=True).get(team_id) if team_id is not None else None)

    def rivals(name_pattern: str) -> _Rivals | None:
        own_regex: Final = PatternMatchRouter().pattern_to_regex(name_pattern)
        if own_regex in team_regexes:
            return _Rivals(_compiled(regex for regex in team_regexes if _can_take_ids_of(own_regex, regex)), ())
        if own_regex not in router_regexes:
            return None
        return _Rivals(
            _compiled(regex for regex in router_regexes if _can_take_ids_of(own_regex, regex))
            + _compiled(regex for regex in team_regexes if _may_match_directly(own_regex, regex)),
            _compiled(regex for regex in team_regexes if _may_match_under_a_provider(own_regex, regex)),
        )

    return functools.cache(rivals)


def _routes_to_model(
    routed_models: Callable[[str, str | None], frozenset[str]] | None, team_id: str | None
) -> Callable[[str, str], bool]:
    return lambda listed_id, model: routed_models is None or model in routed_models(listed_id, team_id)


def _deployment_pattern_naming_listed_ids(wildcard_model: str, litellm_params: LiteLLM_Params | None) -> str | None:
    if litellm_params is None or "/" not in litellm_params.model or not _check_wildcard_routing(litellm_params.model):
        return None
    name_suffix: Final = wildcard_model.split("/", 1)[-1]
    deployment_suffix: Final = litellm_params.model.partition("/")[2]
    return litellm_params.model if name_suffix != "*" or deployment_suffix != "*" else None


def get_known_models_from_wildcard(
    wildcard_model: str,
    litellm_params: LiteLLM_Params | None = None,
    routes_to_model: Callable[[str, str], bool] = lambda _listed_id, _model: True,
    rival_patterns: RivalPatterns = lambda _name_pattern: None,
) -> list[str]:
    provider_id_prefix: Final = _custom_llm_provider_prefix(wildcard_model, litellm_params)
    if litellm_params is None or provider_id_prefix is None:
        return list(_known_models_from_wildcard(wildcard_model, litellm_params, routes_to_model, rival_patterns))
    return [
        listed_id.removeprefix(provider_id_prefix)
        for listed_id in _known_models_from_wildcard(
            wildcard_model,
            litellm_params.model_copy(update={"model": f"{provider_id_prefix}{litellm_params.model}"}),
            lambda listed_id, model: routes_to_model(
                listed_id.removeprefix(provider_id_prefix), model.removeprefix(provider_id_prefix)
            ),
            rival_patterns,
        )
    ]


def _custom_llm_provider_prefix(wildcard_model: str, litellm_params: LiteLLM_Params | None) -> str | None:
    if (
        litellm_params is None
        or not litellm_params.custom_llm_provider
        or "/" in wildcard_model
        or wildcard_model == "*"
        or _pins_a_catch_all_to_a_live_listing(wildcard_model, litellm_params)
        or "/" in litellm_params.model
        or not _check_wildcard_routing(litellm_params.model)
    ):
        return None
    return f"{litellm_params.custom_llm_provider}/"


def _without_azure_placeholder(catalog_ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(catalog_id for catalog_id in catalog_ids if catalog_id != AZURE_MODEL_PLACEHOLDER)


def _known_models_from_wildcard(
    wildcard_model: str,
    litellm_params: LiteLLM_Params | None,
    routes_to_model: Callable[[str, str], bool],
    rival_patterns: RivalPatterns,
) -> tuple[str, ...]:
    wildcard_model_to_expand: Final = (
        litellm_params.model
        if wildcard_model == "*"
        and litellm_params is not None
        and _check_wildcard_routing(litellm_params.model)
        and "/" in litellm_params.model
        else wildcard_model
    )
    deployment_pattern_naming_listed_ids: Final = (
        wildcard_model_to_expand
        if wildcard_model_to_expand != wildcard_model
        else _deployment_pattern_naming_listed_ids(wildcard_model, litellm_params)
    )
    wildcard_provider_prefix, has_provider_prefix, wildcard_suffix = wildcard_model_to_expand.partition("/")
    pins_a_catch_all: Final = _pins_a_catch_all_to_a_live_listing(wildcard_model, litellm_params)
    if not has_provider_prefix and deployment_pattern_naming_listed_ids is None and not pins_a_catch_all:
        return ()

    litellm_params = _hydrate_litellm_credential_name(litellm_params)

    provider: Final = _listing_provider(wildcard_model, wildcard_provider_prefix, litellm_params)
    if provider is None:
        return ()

    routes_through_catch_all: Final = (
        _routes_through_alias(wildcard_model, rival_patterns(wildcard_model), routes_to_model)
        if litellm_params is not None and litellm_params.model == "*"
        else None
    )
    listed_provider: Final = provider if routes_through_catch_all is None else "*"
    if routes_through_catch_all is not None and (pins_a_catch_all or not _names_whole_models(wildcard_model)):
        return _ids_routing_through_catch_all(
            wildcard_model, _catch_all_catalog(wildcard_model, litellm_params), routes_through_catch_all
        )

    provider_models: Final = get_provider_models(provider=provider, litellm_params=litellm_params)

    if provider_models is None:
        return ()
    wildcard_models = _routable_served_ids(listed_provider, litellm_params, provider_models)
    if deployment_pattern_naming_listed_ids is not None:
        return _ids_routing_to_catalog_models(
            name_pattern=wildcard_model,
            deployment_pattern=deployment_pattern_naming_listed_ids,
            provider=provider,
            catalog_ids=wildcard_models if has_provider_prefix else _without_azure_placeholder(wildcard_models),
            routes_to_model=routes_to_model,
            endpoint=_deployment_endpoint(provider, litellm_params),
        )
    if wildcard_suffix != "*":
        model_prefix: Final = wildcard_suffix.replace("*", "")
        provider_id_prefix: Final = f"{provider}/"
        filtered_wildcard_models: Final = [
            wc_model
            for wc_model in wildcard_models
            if wc_model.removeprefix(provider_id_prefix).startswith(model_prefix)
        ]
        if filtered_wildcard_models or _lists_served_model_ids(listed_provider, litellm_params):
            wildcard_models = filtered_wildcard_models
        else:
            # add model prefix to wildcard models
            wildcard_models = [
                f"{model_prefix}{model_id}"
                for model_id in _ids_a_catch_all_routes_to(wildcard_models, provider, litellm_params)
            ]

    listed_ids: Final = tuple(
        dict.fromkeys(
            _under_wildcard_prefix(model, wildcard_provider_prefix, listed_provider) for model in wildcard_models
        )
    )
    if routes_through_catch_all is None:
        return listed_ids
    return tuple(listed_id for listed_id in listed_ids if routes_through_catch_all(listed_id))


def _under_wildcard_prefix(model: str, wildcard_provider_prefix: str, listed_provider: str) -> str:
    if model.startswith(f"{wildcard_provider_prefix}/"):
        return model
    leading, sep, model_suffix = model.partition("/")
    leading_is_listed_providers_own_prefix: Final = (
        sep != ""
        and leading in LLM_PROVIDER_PREFIXES
        and (leading == listed_provider or listed_provider.startswith(f"{leading}_"))
    )
    return f"{wildcard_provider_prefix}/{model_suffix if leading_is_listed_providers_own_prefix else model}"


@functools.lru_cache(maxsize=256)
def _wildcard_name_regex(name_pattern: str) -> re.Pattern[str]:
    return re.compile(PatternMatchRouter().pattern_to_regex(name_pattern))


def _routed_deployment_model(name_pattern: str, listed_name: str, deployment_model: str) -> str:
    name_match: Final = _wildcard_name_regex(name_pattern).match(listed_name)
    if name_match is None:
        return listed_name
    return PatternMatchRouter.set_deployment_model_name(
        matched_pattern=name_match, litellm_deployment_litellm_model=deployment_model
    )


def _names_no_deployment_serves_by_name(
    deployment: Mapping[str, object], names: Sequence[str], deployed_by_name: Callable[[str, str | None], bool]
) -> tuple[str, ...]:
    team_id: Final = _deployment_team_id(deployment)
    return tuple(name for name in names if not deployed_by_name(name, team_id))


def _granted_names_of_listed_models(
    name_pattern: str,
    litellm_params: LiteLLM_Params | None,
    listed_names: Sequence[str],
    granted_names: Collection[str] | None,
    routes_to_model: Callable[[str, str], bool],
    rival_patterns: RivalPatterns,
) -> tuple[str, ...]:
    if not granted_names or litellm_params is None or not _routes_by_model_name(litellm_params):
        return ()
    name_prefix, _, name_suffix = name_pattern.partition("*")
    provider_id_prefix: Final = f"{name_pattern.partition('/')[0]}/"
    routes_through: Final = _routes_through_alias(name_pattern, rival_patterns(name_pattern), routes_to_model)

    def model_requested_by(name: str) -> str:
        return name.removeprefix(name_prefix).removesuffix(name_suffix)

    def other_spelling(listed_name: str) -> str:
        model: Final = model_requested_by(listed_name)
        if model.startswith(provider_id_prefix):
            return f"{name_prefix}{model.removeprefix(provider_id_prefix)}{name_suffix}"
        return f"{name_prefix}{provider_id_prefix}{model}{name_suffix}"

    def reaches_the_model_of(listed_name: str, granted_name: str) -> bool:
        listed_route: Final = _inferred_route(model_requested_by(listed_name))
        return listed_route == _inferred_route(model_requested_by(granted_name)) and routes_through(granted_name)

    spellings: Final = ((listed_name, other_spelling(listed_name)) for listed_name in listed_names)
    return tuple(
        spelling
        for listed_name, spelling in spellings
        if spelling in granted_names and reaches_the_model_of(listed_name, spelling)
    )


def _can_expand_to_an_allowed_name(wildcard_pattern: str, allowed_model_names: Collection[str] | None) -> bool:
    if allowed_model_names is None:
        return True
    pattern: Final = _wildcard_name_regex(wildcard_pattern)
    return any(pattern.match(name) for name in allowed_model_names)


def expand_wildcard_deployments_for_model_info(
    deployments: list[dict[str, object]],
    llm_router: Router | None = None,
    allowed_model_names: Collection[str] | None = None,
) -> list[dict[str, object]]:
    """Expand wildcard deployments into one row per known provider model.

    PR #30025 changed /model/info to read from llm_router.model_list (correct,
    so team-scoped rows are included). This function restores wildcard expansion
    on top of that: a wildcard deployment like model_name="*" / litellm_params.model="openai/*"
    becomes one entry per known openai model, matching /v1/models behaviour.
    """
    expanded: Final[list[dict[str, object]]] = []
    routed_models: Final = _cached_wildcard_routing(llm_router)
    rival_patterns_of_team: Final = functools.cache(functools.partial(_rival_patterns, llm_router))
    deployed_by_name: Final = _deployed_by_name(llm_router)
    for deployment in deployments:
        model_name = str(deployment.get("model_name") or "")
        raw_params = deployment.get("litellm_params")
        litellm_params_dict: dict[str, object] = raw_params if isinstance(raw_params, dict) else {}
        litellm_model = str(litellm_params_dict.get("model") or "")
        if not _check_wildcard_routing(model_name):
            expanded.append(deployment)
            continue
        if not _can_expand_to_an_allowed_name(model_name, allowed_model_names):
            continue

        try:
            litellm_params = LiteLLM_Params.model_validate(litellm_params_dict) if litellm_params_dict else None
        except Exception:
            expanded.append(deployment)
            continue
        routes_to_model = _routes_to_model(routed_models, _deployment_team_id(deployment))
        rival_patterns = rival_patterns_of_team(_deployment_team_id(deployment))
        expanded_names = get_known_models_from_wildcard(
            wildcard_model=model_name,
            litellm_params=litellm_params,
            routes_to_model=routes_to_model,
            rival_patterns=rival_patterns,
        )
        if not expanded_names:
            expanded.append(deployment)
            continue

        granted_names = _granted_names_of_listed_models(
            model_name, litellm_params, expanded_names, allowed_model_names, routes_to_model, rival_patterns
        )
        for name in _names_no_deployment_serves_by_name(
            deployment, (*expanded_names, *granted_names), deployed_by_name
        ):
            row = copy.deepcopy(deployment)
            row["model_name"] = name
            params = row.get("litellm_params")
            if isinstance(params, dict):
                params["model"] = _routed_deployment_model(model_name, name, litellm_model)
            expanded.append(row)

    return expanded


def _known_models_without_a_deployment(wildcard_model: str) -> Sequence[str]:
    if wildcard_model.partition("/")[0] in _PROVIDERS_LISTED_ONLY_THROUGH_A_DEPLOYMENT:
        return ()
    return get_known_models_from_wildcard(wildcard_model=wildcard_model, litellm_params=None)


def _litellm_model(deployment: Mapping[str, object]) -> object:
    litellm_params: Final = deployment.get("litellm_params")
    return litellm_params.get("model") if is_str_keyed_mapping(litellm_params) else None


def _router_deployment(registry: RouterRegistry, model_id: str) -> Mapping[str, object] | None:
    deployment: Final[object] = registry.deployment_dict(model_id)
    return deployment if is_str_keyed_mapping(deployment) else None


GLOBAL_ALIASES_ONLY: Final = CallerAliases(team=None, key=None)


@dataclass(frozen=True, slots=True)
class RoutedElsewhere:
    pass


ROUTED_ELSEWHERE: Final = RoutedElsewhere()


@dataclass(frozen=True, slots=True)
class OtherDeploymentsBill:
    model: str


def wildcard_row_priced_model(
    row: Mapping[str, object], llm_router: Router | None, caller_aliases: CallerAliases = GLOBAL_ALIASES_ONLY
) -> str | OtherDeploymentsBill | RoutedElsewhere | None:
    model_id: Final = _model_info_field(row, "id")
    listed_name: Final = row.get("model_name")
    if llm_router is None or not isinstance(model_id, str) or not isinstance(listed_name, str):
        return None
    registry: Final = llm_router.registry()
    source: Final = _router_deployment(registry, model_id)
    if source is None:
        return None
    source_pattern: Final = source.get("model_name")
    source_model: Final = _litellm_model(source)
    if not isinstance(source_pattern, str) or not isinstance(source_model, str) or _litellm_model(row) == source_model:
        return None
    return wildcard_deployment_priced_model(
        llm_router,
        WildcardDeployment(model_id, source_pattern, source_model, _deployment_team_id(row)),
        listed_name,
        caller_aliases,
    )


@dataclass(frozen=True, slots=True)
class WildcardDeployment:
    model_id: str
    model_name_pattern: str
    litellm_model: str
    team_id: str | None


def wildcard_deployment_priced_model(
    llm_router: Router, deployment: WildcardDeployment, listed_name: str, caller_aliases: CallerAliases
) -> str | OtherDeploymentsBill | RoutedElsewhere | None:
    served_name: Final = _served_name(llm_router, listed_name, caller_aliases)
    registry: Final = llm_router.registry()
    team_id: Final = deployment.team_id or caller_aliases.team_id
    routed_name: Final = routed_model_name(llm_router, served_name)
    candidates: Final = registry.names(served_name, kind="route_candidates", team_id=team_id)
    if deployment.model_id in candidates:
        return _routed_deployment_model(deployment.model_name_pattern, routed_name, deployment.litellm_model)
    if not candidates:
        return None
    return _model_other_deployments_bill(registry, routed_name, candidates, team_id)


def _model_other_deployments_bill(
    registry: RouterRegistry, routed_name: str, candidates: AbstractSet[str], team_id: str | None
) -> OtherDeploymentsBill | RoutedElsewhere:
    rows: Final = registry.deployments(routed_name, team_id=team_id) or ()
    billed: Final = frozenset(
        cost_map_backend_model(Deployment.model_validate(row))
        for row in rows
        if _model_info_field(row, "id") in candidates
    )
    if len(billed) != 1 or any(_declares_its_own_rate(registry, model_id) for model_id in candidates):
        return ROUTED_ELSEWHERE
    return OtherDeploymentsBill(next(iter(billed)))


def _declares_its_own_rate(registry: RouterRegistry, model_id: str) -> bool:
    deployment: Final = _router_deployment(registry, model_id)
    if deployment is None:
        return False
    sections: Final = (deployment.get("litellm_params"), deployment.get("model_info"))
    return any(is_str_keyed_mapping(section) and use_custom_pricing_for_model(dict(section)) for section in sections)


def wildcard_row_filled_model(
    llm_router: Router, name_pattern: str, litellm_model: str, listed_name: str, caller_aliases: CallerAliases
) -> str:
    served_name: Final = _served_name(llm_router, listed_name, caller_aliases)
    return _routed_deployment_model(name_pattern, routed_model_name(llm_router, served_name), litellm_model)


def _served_name(llm_router: Router, listed_name: str, caller_aliases: CallerAliases) -> str:
    return dispatched_model(listed_name, _without_deleted_team_targets(caller_aliases, llm_router.registry()))


def _without_deleted_team_targets(caller_aliases: CallerAliases, registry: RouterRegistry) -> CallerAliases:
    deleted_prefix: Final = f"model_name_{caller_aliases.team_id}_"
    live_names: Final = registry.index("model_name")
    return replace(
        caller_aliases,
        team={
            alias: target
            for alias, target in alias_map(caller_aliases.team).items()
            if not target.startswith(deleted_prefix) or target in live_names
        },
    )


def routed_model_name(llm_router: Router, listed_name: str) -> str:
    return llm_router.registry().resolve(listed_name, kind="alias") or listed_name


def catalog_entry(model: str, custom_llm_provider: str | None = None) -> Mapping[str, object]:
    try:
        return get_catalog_model_info(model, custom_llm_provider)
    except Exception:  # noqa: BLE001  # the lookup raises bare Exception for unmapped models
        return MappingProxyType({})


def model_info_cost_map_entry(model: str) -> Mapping[str, object]:
    provider, _, _ = model.partition("/")
    return catalog_entry(model) or catalog_entry(model.rsplit("/", 1)[-1], custom_llm_provider=provider)


_OLLAMA_PROVIDERS: Final = frozenset({LlmProviders.OLLAMA.value, LlmProviders.OLLAMA_CHAT.value})


def deployment_model_info(model: str, litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    """``get_model_info`` for a deployment, asking the server it is served from when the provider has to be asked."""
    if not looks_up_model_info_at_runtime(model, None):
        return litellm.get_model_info(model)
    server: Final = deployment_server(litellm_params)
    provider: Final = model.partition("/")[0]
    model_info: Final = with_batch_rates(get_model_info_for_call(model, provider, *server))
    if provider not in _OLLAMA_PROVIDERS:
        return model_info
    reported: Final = server_reported_model_info(model, server.api_base, server.api_key if server.api_base else None)
    return {**model_info, **{name: value for name, value in reported.items() if model_info.get(name) is None}}


def _server_lookup(row: Mapping[str, object]) -> tuple[str, ...]:
    """The model and server a ``/model/info`` row asks about, or nothing when the cost map alone describes it."""
    litellm_params: Final = as_str_mapping(row.get("litellm_params")) or {}
    provider: Final = litellm_params.get("custom_llm_provider")
    names: Final = (litellm_params.get("model"), (as_str_mapping(row.get("model_info")) or {}).get("base_model"))
    models: Final = tuple(name if isinstance(name, str) else "" for name in names)
    if not (
        any(looks_up_model_info_at_runtime(model, None) for model in models)
        or looks_up_model_info_at_runtime(None, provider if isinstance(provider, str) else None)
    ):
        return ()
    return (*models, *(part or "" for part in deployment_server(litellm_params)))


async def enrich_model_info_rows(
    rows: Sequence[_Row], enrich: Callable[[_Row], _Listed]
) -> list[_Listed]:  # mutable-ok: the /model/info handlers hand the list to filters that take a list
    """``enrich`` for every row, off the event loop since a row can wait on the server its deployment runs on.
    Rows that ask different servers or models run at once, and rows that ask the same thing share one lookup."""
    lookups: Final = tuple(map(_server_lookup, rows))
    groups: Final = tuple(
        (lookup, tuple(positions))
        for lookup, positions in itertools.groupby(
            sorted(range(len(rows)), key=lookups.__getitem__), lookups.__getitem__
        )
    )

    def enrich_group(positions: Sequence[int]) -> tuple[tuple[int, _Listed], ...]:
        return tuple((position, enrich(rows[position])) for position in positions)

    enriched: Final = await asyncio.gather(
        *(
            (run_model_info_lookup if lookup else run_model_listing)(functools.partial(enrich_group, positions))
            for lookup, positions in groups
        )
    )
    by_position: Final = dict(itertools.chain.from_iterable(enriched))
    return [by_position[position] for position in range(len(rows))]


def _get_wildcard_models(
    unique_models: list[str],
    return_wildcard_routes: bool | None = False,
    llm_router: Router | None = None,
    team_id: str | None = None,
    expand_wildcard_routes: bool = True,
) -> list[str]:
    models_to_remove: Final[set[str]] = set()
    routes_to_model: Final = _routes_to_model(_cached_wildcard_routing(llm_router), team_id)
    rival_patterns: Final = _rival_patterns(llm_router, team_id)
    all_wildcard_models: Final[list[str]] = []
    for model in unique_models:
        if _check_wildcard_routing(model=model):
            if return_wildcard_routes:
                all_wildcard_models.append(model)

            models_to_remove.add(model)
            if not expand_wildcard_routes:
                continue

            model_list = llm_router.registry().deployments(model, team_id=team_id) if llm_router else None
            if model_list:
                for router_model in model_list:
                    all_wildcard_models.extend(
                        get_known_models_from_wildcard(
                            wildcard_model=model,
                            litellm_params=LiteLLM_Params(**router_model["litellm_params"]),
                            routes_to_model=routes_to_model,
                            rival_patterns=rival_patterns,
                        )
                    )
            else:
                all_wildcard_models.extend(_known_models_without_a_deployment(model))

    for model in models_to_remove:
        unique_models.remove(model)

    return all_wildcard_models


_FALLBACK_SETTING_BY_TYPE: Final[Mapping[str, str]] = MappingProxyType(
    {
        "general": "fallbacks",
        "context_window": "context_window_fallbacks",
        "content_policy": "content_policy_fallbacks",
    }
)


def get_all_fallbacks(
    model: str,
    llm_router: Router | None = None,
    fallback_type: str = "general",
) -> list[str]:
    """
    Get all fallbacks for a given model from the router's fallback configuration.

    Args:
        model: The model name to get fallbacks for
        llm_router: The LiteLLM router instance
        fallback_type: Type of fallback ("general", "context_window", "content_policy")

    Returns:
        List of fallback model names. Empty list if no fallbacks found.
    """
    if llm_router is None:
        return []

    # Get the appropriate fallback list based on type
    setting_name: Final = _FALLBACK_SETTING_BY_TYPE.get(fallback_type)
    if setting_name is None:
        verbose_proxy_logger.warning("Unknown fallback_type: %s", fallback_type)
        return []
    settings: Final = llm_router.settings()
    # An unset setting reads as no fallbacks, as the router attribute's absence did.
    if not settings.is_set(setting_name):
        return []
    fallbacks_config: list = getattr(settings, setting_name)

    if not fallbacks_config:
        return []

    try:
        # Use existing function to get fallback model group
        fallback_model_group, _ = fallback_chain(fallbacks=fallbacks_config, model_group=model)

        if fallback_model_group is None:
            return []

        return fallback_model_group
    except Exception as e:
        verbose_proxy_logger.error("Error getting fallbacks for model %s: %s", model, e)
        return []
