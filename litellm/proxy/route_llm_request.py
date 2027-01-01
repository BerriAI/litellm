import asyncio
import functools
import hashlib
import json
import math
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate, chain, count, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Protocol, TypeAlias
from uuid import uuid4

import httpx
from fastapi import HTTPException, status
from pydantic import BeforeValidator, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import AIOHTTP_KEEPALIVE_TIMEOUT, ROUTE_CALL_TYPE_METADATA_KEY
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    callable_of,
    drops_unsupported_params,
    normalize_drop_params,
    require_attributes,
)
from litellm.litellm_core_utils.fallback_utils import without_global_fallbacks_around
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.routing_common_utils import is_proxy_admin_request, provider_for_generic_call
from litellm.litellm_core_utils.routing_metrics import invalid_routing_metrics
from litellm.litellm_core_utils.total_deadline import enforce_total_timeout_scope
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import model_name_holds_a_newline
from litellm.proxy.container_endpoints.ownership import require_container_owner_scope
from litellm.proxy.openai_files_endpoints.common_utils import (
    TeamProviderDeployment,
    carries_explicit_credentials,
    team_deployment_the_caller_may_use,
)
from litellm.router import router_arguments
from litellm.router_api import ChangeSet, router_init_args
from litellm.router_attempt import metadata_field
from litellm.router_config import build_router_config
from litellm.utils import extra_body_request_fields, extra_body_request_fields_error, get_deployment_order

# Client-supplied params that make the router or the call path fabricate a
# failure or a delay instead of calling the provider. The ``mock_testing_*``
# names are kept in sync with ``litellm.types.router.MockRouterTestingParams``
# by ``test_gated_mock_params_cover_mock_router_testing_params``. Hardcoding
# (rather than deriving via ``dataclasses.fields(MockRouterTestingParams)`` at
# import time) avoids a cyclic import: ``litellm.types.router`` imports
# back into proxy modules before this module finishes loading.
GATED_MOCK_PARAM_NAMES: Final[tuple[str, ...]] = (
    "mock_testing_fallbacks",
    "mock_testing_context_fallbacks",
    "mock_testing_content_policy_fallbacks",
    "mock_testing_rate_limit_error",
    "mock_timeout",
    "mock_delay",
)

MOCK_TESTING_CONFIG_KEY: Final = "dangerously_allow_mock_testing_request_params"

if TYPE_CHECKING:
    from litellm.router import Router as _Router

    LitellmRouter = _Router
else:
    LitellmRouter = Any


class _AsyncEndpoint(Protocol):
    __call__: Callable[..., Awaitable[object]]


class _BatchCompletionRouter(Protocol):
    abatch_completion: Callable[..., Awaitable[object]]


class _FastestResponseRouter(Protocol):
    abatch_completion_fastest_response: Callable[..., Awaitable[object]]


def _named_endpoint(owner: object, name: str) -> Callable[..., Awaitable[object]]:
    return _async_endpoint(attribute_or_none(require_attributes(owner, object, name), name))


def _async_endpoint(endpoint: object) -> Callable[..., Awaitable[object]]:
    return require_attributes(callable_of(endpoint), _AsyncEndpoint, "__call__")


_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])
_PER_REQUEST_ROUTER_SETTINGS: Final = (
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
    "num_retries",
    "timeout",
    "model_group_retry_policy",
    "routing_strategy",
    "enable_tag_filtering",
)
_ROUTER_ONLY_SETTINGS: Final = frozenset(
    ("fallbacks", "context_window_fallbacks", "content_policy_fallbacks", "model_group_retry_policy")
)


class UserConfigRouters:
    def __init__(self, max_size: int) -> None:
        self._max_size: Final = max_size
        self._routers: Final[OrderedDict[str, LitellmRouter]] = OrderedDict()  # mutable-ok: LRU evicts in place

    def get(self, config: Mapping[str, object], build: Callable[[], LitellmRouter]) -> LitellmRouter:
        key: Final = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
        cached: Final = self._routers.get(key)
        if cached is not None:
            self._routers.move_to_end(key)
            return cached
        router: Final = build()
        router.observe(request_scoped=True)
        self._routers[key] = router
        if len(self._routers) > self._max_size:
            self._routers.popitem(last=False)[1].retire()
        return router

    def clear(self) -> None:
        for router in self._routers.values():
            router.retire()
        self._routers.clear()


user_config_routers: Final = UserConfigRouters(max_size=32)


async def _route_user_config_request(
    data: dict, route_type: str, checked_config: Mapping[str, object] | None = None
) -> object:
    """Route a request using the user-provided router config."""
    sent_config: Final = data.pop("user_config")
    request: Final = JSON_OBJECT_ADAPTER.validate_python(data)
    router_config: Final = _router_init_config(sent_config if checked_config is None else checked_config)
    filtered_config: Final = _keeping_unbalanceable_deployments(
        _user_config_extra_body_checked(router_config, request)
        if route_type in _CHAT_PARAM_ROUTE_TYPES
        else router_config
    )
    logging_obj: Final = _request_logging_obj(request, route_type)
    cached_router: Final = user_config_routers.get(filtered_config, lambda: _request_router(filtered_config))
    cached_router.observe(logging_obj)
    return await _named_endpoint(cached_router, route_type)(**{**data, "litellm_logging_obj": logging_obj})


def _request_router(router_config: Mapping[str, object]) -> LitellmRouter:
    """Built with ``cache_responses`` a router installs a process-wide response cache when the proxy has none,
    so a request's router gets the flag after it is built, where it only opts into the proxy's own cache."""
    router: Final = litellm.Router.from_config(
        build_router_config(router_arguments(**_without_keys(router_config, ("cache_responses",))))
    )
    if not router_config.get("cache_responses"):
        return router
    if litellm.cache is None:
        verbose_proxy_logger.warning(
            "user_config cache_responses has no effect: this proxy has no response cache configured"
        )
    _ = router.apply(ChangeSet(assign={"cache_responses": True}))
    return router


_CHAT_PARAM_ROUTE_TYPES: Final = frozenset(
    {
        "acompletion",
        "atext_completion",
        "aresponses",
        "anthropic_messages",
    }
)
_REQUEST_PAYLOAD_KEYS: Final = frozenset(
    {"extra_body", "messages", "tools", "functions", "tool_choice", "response_format", "metadata", "mock_response"}
)
_ConfigPath: TypeAlias = tuple[str | int, ...]
_ConfigNode: TypeAlias = tuple[_ConfigPath, object]


@dataclass(frozen=True, slots=True)
class _UserConfigScope:
    custom_groups: frozenset[str]
    shared_drop_lists: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class _CallerExtraBody:
    path: _ConfigPath
    model: object
    fields: tuple[str, ...]
    undropped: tuple[str, ...]
    drops: bool


def _user_config_extra_body_checked(
    config: Mapping[str, object], request: Mapping[str, object]
) -> Mapping[str, object]:
    """``config`` without the request fields its extra_bodies set when drop_params or a drop list covers them, else a
    400 naming them, since the caller wrote every extra_body in a user_config the same as a request's own."""
    defaults: Final = as_str_mapping(config.get("default_litellm_params")) or {}
    scope: Final = _UserConfigScope(
        custom_groups=_custom_api_groups(config),
        shared_drop_lists=(
            *_drop_entries(request.get("additional_drop_params")),
            *_drop_entries(defaults.get("additional_drop_params")),
        ),
    )
    found: Final = tuple(
        each for node in _config_nodes(config) if (each := _caller_extra_body(node, scope)) is not None
    )
    if not found:
        return config
    drops_everywhere: Final = drops_unsupported_params(_drop_params_of(request)) or _drop_params_of(defaults) is True
    refused: Final = next((each for each in found if each.undropped and not (drops_everywhere or each.drops)), None)
    if refused is not None:
        raise UnsupportedParamsError(
            status_code=400,
            llm_provider="",
            model=str(refused.model or ""),
            message=extra_body_request_fields_error(refused.undropped),
        )
    verbose_proxy_logger.warning(
        "dropped user_config extra_body keys %s under drop_params or additional_drop_params, since litellm builds them",
        sorted(set(chain.from_iterable(each.fields for each in found))),
    )
    return functools.reduce(_without_caller_fields, found, config)


def _caller_extra_body(node: _ConfigNode, scope: _UserConfigScope) -> _CallerExtraBody | None:
    path, value = node
    params: Final = as_str_mapping(value)
    if params is None or "extra_body" not in params or not _holds_call_settings(path, params):
        return None
    custom_api: Final = _reaches_custom_api(params, scope.custom_groups)
    fields: Final = extra_body_request_fields(params["extra_body"], custom_api, None)
    undropped: Final = extra_body_request_fields(
        params["extra_body"],
        custom_api,
        (*_drop_entries(params.get("additional_drop_params")), *scope.shared_drop_lists),
    )
    drops: Final = _drop_params_of(params) is True
    return _CallerExtraBody(path, params.get("model"), fields, undropped, drops) if fields else None


def _drop_params_of(params: Mapping[str, object]) -> bool | None:
    return normalize_drop_params(params.get("drop_params"), best_effort=params.get("best_effort"))


def _holds_call_settings(path: _ConfigPath, params: Mapping[str, object]) -> bool:
    return "model" in params or (bool(path) and path[-1] in ("litellm_params", "default_litellm_params"))


def _custom_api_groups(config: Mapping[str, object]) -> frozenset[str]:
    deployments: Final = tuple(filter(None, map(as_str_mapping, as_object_list(config.get("model_list")) or ())))
    return frozenset(
        name
        for deployment in deployments
        if isinstance(name := deployment.get("model_name"), str)
        and _names_custom_api(as_str_mapping(deployment.get("litellm_params")) or {})
    )


def _names_custom_api(params: Mapping[str, object]) -> bool:
    model: Final = params.get("model")
    return params.get("custom_llm_provider") == "custom" or (isinstance(model, str) and model.startswith("custom/"))


def _reaches_custom_api(params: Mapping[str, object], custom_groups: frozenset[str]) -> bool:
    model: Final = params.get("model")
    return _names_custom_api(params) or (model in custom_groups if isinstance(model, str) else bool(custom_groups))


def _drop_entries(value: object) -> tuple[object, ...]:
    return tuple(as_object_list(value) or ())


def _config_nodes(config: Mapping[str, object]) -> Iterator[_ConfigNode]:
    root: Final[tuple[_ConfigNode, ...]] = (((), config),)
    return chain.from_iterable(takewhile(bool, accumulate(count(), _next_config_level, initial=root)))


def _next_config_level(level: tuple[_ConfigNode, ...], _depth: int) -> tuple[_ConfigNode, ...]:
    return tuple(chain.from_iterable(map(_config_children, level)))


def _config_children(node: _ConfigNode) -> tuple[_ConfigNode, ...]:
    path, value = node
    mapping: Final = as_str_mapping(value)
    if mapping is not None:
        skipped: Final[frozenset[str]] = _REQUEST_PAYLOAD_KEYS if _holds_call_settings(path, mapping) else frozenset()
        return tuple(((*path, key), child) for key, child in mapping.items() if key not in skipped)
    return tuple(((*path, index), child) for index, child in enumerate(as_object_list(value) or ()))


def _without_caller_fields(config: Mapping[str, object], found: _CallerExtraBody) -> Mapping[str, object]:
    params: Final = as_str_mapping(functools.reduce(_config_child, found.path, config)) or {}
    body: Final = as_str_mapping(params.get("extra_body")) or {}
    kept: Final = {key: value for key, value in body.items() if key not in found.fields}
    ancestors: Final = tuple(accumulate(found.path[:-1], _config_child, initial=config))
    rebuilt: Final = functools.reduce(
        _with_rebuilt_child, reversed(tuple(zip(ancestors, found.path))), {**params, "extra_body": kept}
    )
    return as_str_mapping(rebuilt) or config


def _config_child(node: object, segment: str | int) -> object:
    mapping: Final = as_str_mapping(node)
    if mapping is not None and isinstance(segment, str):
        return mapping[segment]
    items: Final = as_object_list(node)
    return items[segment] if items is not None and isinstance(segment, int) else None


def _with_rebuilt_child(child: object, step: tuple[object, str | int]) -> object:
    parent, segment = step
    mapping: Final = as_str_mapping(parent)
    if mapping is not None and isinstance(segment, str):
        return {**mapping, segment: child}
    items: Final = as_object_list(parent) or ()
    return [*items[:segment], child, *items[segment + 1 :]] if isinstance(segment, int) else parent


def _keeping_unbalanceable_deployments(router_config: Mapping[str, object]) -> Mapping[str, object]:
    """``router_config`` without the negative, infinite or NaN ``weight``, ``rpm`` or ``tpm`` values the
    router refuses, so the request is served instead of failing. A deployment holding one loses that value
    and is ordered after every other deployment of its model group, so it is picked only when none of them
    can take the request. A config that sets ``ignore_invalid_deployments`` itself is built as sent."""
    if router_config.get("ignore_invalid_deployments") is not None:
        return router_config
    deployments: Final = as_object_list(router_config.get("model_list")) or ()
    if not any(map(_has_unbalanceable_metric, deployments)):
        return router_config
    unbalanceable_groups: Final = [
        _model_group(deployment) for deployment in deployments if _has_unbalanceable_metric(deployment)
    ]
    verbose_proxy_logger.warning(
        "user_config model groups %s hold a deployment with a negative, infinite or NaN weight, rpm or tpm. "
        "It is served without that value, and only when no other deployment of its model group can take the "
        "request. Set it to 0 or more, or remove it.",
        sorted(set(map(str, unbalanceable_groups))),
    )
    peer_order: Final = 1 + max(
        (order for order in map(_deployment_order, deployments) if order is not None), default=0
    )
    return {
        **router_config,
        "ignore_invalid_deployments": True,
        "model_list": [
            _ordered(_without_unbalanceable_metrics(deployment), peer_order + 1)
            if _has_unbalanceable_metric(deployment)
            else _ordered(deployment, peer_order)
            if _model_group(deployment) in unbalanceable_groups and _deployment_order(deployment) is None
            else deployment
            for deployment in deployments
        ],
    }


def _deployment_order(deployment: object) -> int | None:
    stored: Final = as_str_mapping(deployment)
    return None if stored is None else get_deployment_order(stored)


def _ordered(deployment: object, order: int) -> object:
    stored: Final = as_str_mapping(deployment)
    if stored is None:
        return deployment
    return {**stored, "litellm_params": {**(as_str_mapping(stored.get("litellm_params")) or {}), "order": order}}


def _unbalanceable_metrics(params: Mapping[str, object]) -> tuple[str, ...]:
    return invalid_routing_metrics(params)


def _has_unbalanceable_metric(deployment: object) -> bool:
    stored: Final = as_str_mapping(deployment) or {}
    litellm_params: Final = as_str_mapping(stored.get("litellm_params")) or {}
    return bool(_unbalanceable_metrics(stored) or _unbalanceable_metrics(litellm_params))


def _model_group(deployment: object) -> object:
    return (as_str_mapping(deployment) or {}).get("model_name")


def _without_unbalanceable_metrics(deployment: object) -> object:
    stored: Final = as_str_mapping(deployment)
    if stored is None or not _has_unbalanceable_metric(stored):
        return deployment
    litellm_params: Final = as_str_mapping(stored.get("litellm_params")) or {}
    return {
        **_without_keys(stored, _unbalanceable_metrics(stored)),
        "litellm_params": _without_keys(litellm_params, _unbalanceable_metrics(litellm_params)),
    }


def _without_keys(params: Mapping[str, object], keys: tuple[str, ...]) -> Mapping[str, object]:
    return {key: value for key, value in params.items() if key not in keys}


def _router_init_config(router_config: Mapping[str, object]) -> Mapping[str, object]:
    # Filter router_config to only include valid Router.__init__ arguments
    # This prevents TypeError when invalid parameters are stored in the database
    valid_args: Final = router_init_args()
    return {k: v for k, v in router_config.items() if k in valid_args}


def _request_logging_obj(data: Mapping[str, object], route_type: str) -> LiteLLMLoggingObj:
    arrived_with: Final = data.get("litellm_logging_obj")
    if isinstance(arrived_with, LiteLLMLoggingObj):
        return arrived_with
    logging_obj, _ = litellm.utils.function_setup(
        original_function=route_type,
        rules_obj=litellm.utils.Rules(),
        start_time=datetime.now(),  # noqa: DTZ005  # Logging subtracts it from naive end times
        is_async_call=True,
        **{"litellm_call_id": str(uuid4()), **data},
    )
    return logging_obj


def _is_a2a_agent_model(model_name: object) -> bool:
    """Check if the model name is for an A2A agent (a2a/ prefix)."""
    return isinstance(model_name, str) and model_name.startswith("a2a/")


def _raise_if_model_fully_blocked(llm_router: LitellmRouter, model_name: object, team_id: str | None) -> None:
    if not isinstance(model_name, str) or not model_name:
        return
    if not isinstance(llm_router, litellm.Router):
        return
    deployments: Final = llm_router.registry().deployments(model_name=model_name, team_id=team_id) or []
    if llm_router.health().all_blocked(deployments):
        raise litellm.PermissionDeniedError(
            message="Model is blocked",
            model=model_name,
            llm_provider="",
            response=httpx.Response(
                status_code=403,
                request=httpx.Request(method="POST", url="https://github.com/BerriAI/litellm"),
            ),
        )


ROUTE_ENDPOINT_MAPPING: Final = {
    "acompletion": "/chat/completions",
    "atext_completion": "/completions",
    "aembedding": "/embeddings",
    "aimage_generation": "/image/generations",
    "aspeech": "/audio/speech",
    "atranscription": "/audio/transcriptions",
    "amoderation": "/moderations",
    "arerank": "/rerank",
    "aresponses": "/responses",
    "_aresponses_websocket": "/responses",
    "alist_input_items": "/responses/{response_id}/input_items",
    "aimage_edit": "/images/edits",
    "acancel_responses": "/responses/{response_id}/cancel",
    "acompact_responses": "/responses/compact",
    "aocr": "/ocr",
    "asearch": "/search",
    "adecisions": "/decisions",
    "asystemone": "/systemone",
    "aextraction": "/extraction",
    "avideo_generation": "/videos",
    "avideo_list": "/videos",
    "avideo_status": "/videos/{video_id}",
    "avideo_content": "/videos/{video_id}/content",
    "avideo_remix": "/videos/{video_id}/remix",
    "avideo_create_character": "/videos/characters",
    "avideo_get_character": "/videos/characters/{character_id}",
    "avideo_edit": "/videos/edits",
    "avideo_extension": "/videos/extensions",
    "acreate_realtime_client_secret": "/realtime/client_secrets",
    "arealtime_calls": "/realtime/calls",
    "acreate_realtime_transcription_session": "/realtime/transcription_sessions",
    "acreate_container": "/containers",
    "alist_containers": "/containers",
    "aretrieve_container": "/containers/{container_id}",
    "adelete_container": "/containers/{container_id}",
    # Auto-generated container file routes
    "aupload_container_file": "/containers/{container_id}/files",
    "alist_container_files": "/containers/{container_id}/files",
    "aretrieve_container_file": "/containers/{container_id}/files/{file_id}",
    "adelete_container_file": "/containers/{container_id}/files/{file_id}",
    "aretrieve_container_file_content": "/containers/{container_id}/files/{file_id}/content",
    "acreate_skill": "/skills",
    "alist_skills": "/skills",
    "aget_skill": "/skills/{skill_id}",
    "adelete_skill": "/skills/{skill_id}",
    "aingest": "/rag/ingest",
    # Google Interactions API routes
    "acreate_interaction": "/interactions",
    "aget_interaction": "/interactions/{interaction_id}",
    "adelete_interaction": "/interactions/{interaction_id}",
    "acancel_interaction": "/interactions/{interaction_id}/cancel",
    # Google Managed Agents API routes
    "acreate_agent": "/v1beta/agents",
    "alist_agents": "/v1beta/agents",
    "aget_agent": "/v1beta/agents/{name}",
    "adelete_agent": "/v1beta/agents/{name}",
    "alist_agent_versions": "/v1beta/agents/{name}/versions",
    # OpenAI Evals API routes
    "acreate_eval": "/evals",
    "alist_evals": "/evals",
    "aget_eval": "/evals/{eval_id}",
    "aupdate_eval": "/evals/{eval_id}",
    "adelete_eval": "/evals/{eval_id}",
    "acancel_eval": "/evals/{eval_id}/cancel",
    # OpenAI Evals Runs API routes
    "acreate_run": "/evals/{eval_id}/runs",
    "alist_runs": "/evals/{eval_id}/runs",
    "aget_run": "/evals/{eval_id}/runs/{run_id}",
    "acancel_run": "/evals/{eval_id}/runs/{run_id}/cancel",
    "adelete_run": "/evals/{eval_id}/runs/{run_id}",
    "acreate_batch": "/batches",
    "aretrieve_batch": "/batches",
}

GENERATE_CONTENT_SPEND_ENDPOINTS: Final = MappingProxyType(
    {
        "agenerate_content": "/models/{model}:generateContent",
        "agenerate_content_stream": "/models/{model}:streamGenerateContent",
    }
)
_SPEND_ENDPOINT_BY_CALL_TYPE: Final = MappingProxyType({**ROUTE_ENDPOINT_MAPPING, **GENERATE_CONTENT_SPEND_ENDPOINTS})


def spend_endpoint(call_type: str, metadata: Mapping[str, object]) -> str | None:
    route_call_type: Final = metadata.get(ROUTE_CALL_TYPE_METADATA_KEY)
    return _SPEND_ENDPOINT_BY_CALL_TYPE.get(route_call_type if isinstance(route_call_type, str) else call_type)


_AVAILABLE_MODELS_HINT: Final = "Call `/v1/models` to view available models for your key."


_LOCAL_STR_TUPLE_ADAPTER: Final[TypeAdapter[tuple[str, ...]]] = TypeAdapter(tuple[str, ...])
_LOCAL_STR_DICT_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _extract_str_keys(value: object) -> tuple[str, ...]:
    try:
        return tuple(_LOCAL_STR_DICT_ADAPTER.validate_python(value).keys())
    except ValidationError:
        pass
    try:
        return _LOCAL_STR_TUPLE_ADAPTER.validate_python(value)
    except ValidationError:
        return ()


def _unmatched_local_mode_model(
    *,
    requested_model: object,
    default_deployment: object,
    patterns: object,
) -> str | None:
    from litellm.proxy.local_mode import is_local_mode_enabled

    if not is_local_mode_enabled() or default_deployment is not None or not isinstance(requested_model, str):
        return None
    provider: Final = inferred_provider(requested_model)
    prefixed_model: Final = f"{provider}/{requested_model}" if provider else requested_model
    if any(
        re.match(pattern, requested_model) or re.match(pattern, prefixed_model)
        for pattern in _extract_str_keys(patterns)
    ):
        return None
    return requested_model


def _sorted_string_names(names: object) -> tuple[str, ...]:
    return tuple(sorted(_extract_str_keys(names)))


def _visible_local_model_names(
    names: object,
    user_api_key_dict: UserAPIKeyAuth | None,
) -> tuple[str, ...]:
    all_names: Final = _sorted_string_names(names)
    if user_api_key_dict is None:
        return all_names
    key_models: Final = _extract_str_keys(
        user_api_key_dict.models  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # legacy untyped UserAPIKeyAuth.models
    )
    if not key_models or "all-proxy-models" in key_models or "*" in key_models:
        return all_names
    allowed: Final = frozenset(key_models)
    return tuple(name for name in all_names if name in allowed)


class ProxyModelNotFoundError(HTTPException):
    def __init__(
        self,
        route: str,
        model_name: str,
        retryable_with_model_read_through: bool = True,
        available_models: Sequence[str] | None = None,
    ):
        from litellm.proxy.local_mode import (
            format_local_model_not_found_hint,
            is_local_mode_enabled,
        )

        self.retryable_with_model_read_through: Final = retryable_with_model_read_through
        use_local_hint: Final = available_models is not None and is_local_mode_enabled()
        spend_msg: Final = (
            format_local_model_not_found_hint(route, model_name, available_models)
            if use_local_hint and available_models is not None
            else f"{route}: Invalid model name passed in. {_AVAILABLE_MODELS_HINT}"
        )
        detail_msg: Final = (
            spend_msg
            if use_local_hint
            else f"{route}: Invalid model name passed in model={model_name}. {_AVAILABLE_MODELS_HINT}"
        )
        self.spend_log_error_message: Final = spend_msg
        detail: Final = {"error": detail_msg}
        super().__init__(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


REQUIRED_BODY_PARAMS_BY_ROUTE: Final[Mapping[str, tuple[str, ...]]] = {
    "acompletion": ("messages",),
    "aembedding": ("input",),
    "aresponses": ("input",),
    "acreate_batch": ("input_file_id", "endpoint", "completion_window"),
}

REQUIRED_PRESENT_BODY_PARAMS_BY_ROUTE: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "aspeech": ("input",),
        "amoderation": ("input",),
        "aimage_generation": ("prompt",),
        "asearch": ("query",),
        "atext_completion": ("prompt",),
        "atranscription": ("file",),
        "arerank": ("query", "documents"),
        "acompact_responses": ("input",),
        "anthropic_messages": ("messages", "max_tokens"),
        "agenerate_content": ("contents",),
        "aocr": ("document",),
        "avector_store_search": ("query",),
        "avector_store_file_create": ("file_id",),
        "avector_store_file_update": ("attributes",),
        "avideo_generation": ("prompt",),
        "avideo_remix": ("prompt",),
        "avideo_edit": ("prompt",),
        "avideo_extension": ("prompt", "seconds"),
        "avideo_create_character": ("name", "video"),
        "acreate_container": ("name",),
        "aupload_container_file": ("file",),
        "acreate_interaction": ("input",),
        "acreate_eval": ("data_source_config", "testing_criteria"),
        "acreate_run": ("data_source",),
    }
)

REQUIRED_ONE_OF_BODY_PARAMS_BY_ROUTE: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {"acreate_interaction": ("model", "agent"), "acreate_agent": ("id", "name")}
)

BODY_PARAM_ALTERNATIVES_BY_ROUTE: Final[Mapping[str, Mapping[str, tuple[str, ...]]]] = MappingProxyType(
    {
        "acreate_interaction": MappingProxyType({"input": ("continuation_token",)}),
        "avector_store_search": MappingProxyType({"query": ("query_image",)}),
    }
)

JSON_OBJECT_ADAPTER: Final[TypeAdapter[dict[str, object]]] = TypeAdapter(dict[str, object])
_OPTIONAL_JSON_OBJECT_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(
    Mapping[str, object] | None
)


def _none_unless_json_object(value: object) -> object:
    return value if isinstance(value, Mapping) else None


_JSON_OBJECT_OR_DROPPED_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(
    Annotated[Mapping[str, object] | None, BeforeValidator(_none_unless_json_object)]
)


class ProxyMissingRequiredParamError(ProxyException):
    def __init__(self, route: str, param: str):
        super().__init__(
            message=f"{route}: Missing required parameter: '{param}'.",
            type="invalid_request_error",
            param=param,
            code=status.HTTP_400_BAD_REQUEST,
        )


class ProxyMissingParamWithoutLoadedModelError(ProxyMissingRequiredParamError):
    pass


@dataclass(frozen=True, slots=True)
class BodyParamShape:
    accepted: tuple[type, ...]
    description: str
    null_allowed: bool = True


_ARRAY: Final = BodyParamShape(accepted=(list,), description="an array")
_REQUIRED_ARRAY: Final = BodyParamShape(accepted=(list,), description="an array", null_allowed=False)
# A single input item object is still accepted because the bridged providers wrap it into a one-item list.
_RESPONSES_INPUT: Final = BodyParamShape(accepted=(str, list, Mapping), description="a string or an array")

BODY_PARAM_SHAPES_BY_ROUTE: Final[Mapping[str, Mapping[str, BodyParamShape]]] = MappingProxyType(
    {
        "acompletion": MappingProxyType({"messages": _ARRAY}),
        "anthropic_messages": MappingProxyType({"messages": _REQUIRED_ARRAY}),
        "aresponses": MappingProxyType({"input": _RESPONSES_INPUT}),
    }
)


def _json_type_description(value: object) -> str:
    match value:
        case None:
            return "null"
        case bool():
            return "a boolean"
        case int():
            return "an integer"
        case float():
            return "a decimal"
        case str():
            return "a string"
        case list():
            return "an array"
        case Mapping():
            return "an object"
        case _:
            return type(value).__name__


class ProxyMistypedBodyParamError(ProxyException):
    def __init__(self, route: str, param: str, expected: str, received: object) -> None:
        super().__init__(
            message=(
                f"{route}: Invalid type for '{param}': expected {expected}, "
                f"but got {_json_type_description(received)} instead."
            ),
            type="invalid_request_error",
            param=param,
            code=status.HTTP_400_BAD_REQUEST,
        )


def _fits(value: object, shape: BodyParamShape) -> bool:
    return isinstance(value, shape.accepted) or (value is None and shape.null_allowed)


def raise_if_body_param_mistyped(route_type: str, data: Mapping[str, object]) -> None:
    mistyped: Final = next(
        (
            (param, shape)
            for param, shape in BODY_PARAM_SHAPES_BY_ROUTE.get(route_type, MappingProxyType({})).items()
            if param in data and not _fits(data[param], shape)
        ),
        None,
    )
    if mistyped is None:
        return
    param, shape = mistyped
    raise ProxyMistypedBodyParamError(
        route=ROUTE_ENDPOINT_MAPPING.get(route_type, route_type),
        param=param,
        expected=shape.description,
        received=data.get(param),
    )


class ProxyCommaSeparatedModelsStreamError(ProxyException):
    def __init__(self) -> None:
        super().__init__(
            message=(
                "Comma-separated models send the request to every listed model and cannot stream. "
                "To stream, send one model name. To spread traffic or fail over across models, put them behind "
                "one model group or fallbacks (https://docs.litellm.ai/docs/proxy/reliability). "
                "To race the listed models and stream the first answer, set fastest_response=true."
            ),
            type="invalid_request_error",
            param="stream",
            code=status.HTTP_400_BAD_REQUEST,
        )


@dataclass(frozen=True, slots=True)
class MissingBodyParam:
    name: str
    model_deployments_loaded: bool


def _find_missing_required_body_param(
    route_type: str,
    data: Mapping[str, object],
    llm_router: LitellmRouter | None,
) -> MissingBodyParam | None:
    one_of_params: Final = REQUIRED_ONE_OF_BODY_PARAMS_BY_ROUTE.get(route_type)
    if one_of_params is not None and all(data.get(param) is None for param in one_of_params):
        return MissingBodyParam(name=one_of_params[0], model_deployments_loaded=True)
    missing_merge_base_param: Final = next(
        (param for param in REQUIRED_BODY_PARAMS_BY_ROUTE.get(route_type, ()) if data.get(param) is None),
        None,
    )
    if missing_merge_base_param is not None:
        return MissingBodyParam(name=missing_merge_base_param, model_deployments_loaded=True)
    alternatives: Final = BODY_PARAM_ALTERNATIVES_BY_ROUTE.get(route_type, {})
    missing_present_params: Final = tuple(
        param
        for param in REQUIRED_PRESENT_BODY_PARAMS_BY_ROUTE.get(route_type, ())
        if param not in data and not any(alternative in data for alternative in alternatives.get(param, ()))
    )
    if not missing_present_params:
        return None
    candidate_litellm_params: Final = _candidate_deployment_litellm_params(data, llm_router)
    router_default_litellm_params: Final = _router_default_litellm_params(
        route_type, data, llm_router, model_listed=bool(candidate_litellm_params)
    )
    missing_param: Final = next(
        (
            param
            for param in missing_present_params
            if router_default_litellm_params.get(param) is None
            and (
                route_type in _ROUTE_TYPES_WITH_POSITIONAL_REQUIRED_PARAM
                or not any(deployment_params.get(param) is not None for deployment_params in candidate_litellm_params)
            )
        ),
        None,
    )
    if missing_param is None:
        return None
    return MissingBodyParam(name=missing_param, model_deployments_loaded=bool(candidate_litellm_params))


# The Router method takes the route's required param positionally, so it binds before
# any default or deployment param is merged in, and only the request body can supply it.
_ROUTE_TYPES_WITH_POSITIONAL_REQUIRED_PARAM: Final[frozenset[str]] = frozenset(
    {"aimage_generation", "aspeech", "atext_completion", "atranscription"}
)

_ROUTE_TYPES_WITHOUT_ROUTER_DEFAULTS_MERGE: Final[frozenset[str]] = (
    frozenset({"asearch", "acreate_agent", "acreate_eval", "acreate_run"}) | _ROUTE_TYPES_WITH_POSITIONAL_REQUIRED_PARAM
)

# The Router merges defaults on these only when `get_model_list` lists the model.
_ROUTE_TYPES_MERGING_ONLY_LISTED_MODELS: Final[frozenset[str]] = frozenset({"amoderation"})


def _router_default_litellm_params(
    route_type: str,
    data: Mapping[str, object],
    llm_router: LitellmRouter | None,
    *,
    model_listed: bool,
) -> Mapping[str, object]:
    # Mirror exactly the defaults the dispatching router will merge at dispatch time:
    # the listed route types either never pass through the router's merge or take the
    # param positionally, which binds before the merge; user_config requests dispatch on
    # their own throwaway Router; model-less direct dispatch never merges; and moderation
    # merges only for a model `get_model_list` lists.
    if route_type in _ROUTE_TYPES_WITHOUT_ROUTER_DEFAULTS_MERGE:
        return {}
    user_config: Final[Mapping[str, object] | None] = (
        data.get("user_config") if isinstance(data.get("user_config"), Mapping) else None
    )
    if user_config is not None:
        defaults: Final[Mapping[str, object] | None] = user_config.get("default_litellm_params")
        return defaults if isinstance(defaults, Mapping) else {}
    model_name: Final = data.get("model")
    if (
        not isinstance(model_name, str)
        or not model_name
        or (route_type in _ROUTE_TYPES_MERGING_ONLY_LISTED_MODELS and not model_listed)
    ):
        return {}
    router_settings: Final = llm_router.settings() if llm_router is not None else None
    router_defaults: Final[Mapping[str, object] | None] = (
        router_settings.default_litellm_params
        if router_settings is not None and router_settings.is_set("default_litellm_params")
        else None
    )
    return router_defaults if isinstance(router_defaults, Mapping) else {}


def _candidate_deployment_litellm_params(
    data: Mapping[str, object],
    llm_router: LitellmRouter | None,
) -> tuple[dict[str, object], ...]:
    model_name: Final = data.get("model")
    if llm_router is None or not isinstance(model_name, str):
        return ()
    deployments: Final = (
        llm_router.registry().deployments(
            model_name=model_name,
            team_id=get_team_id_from_data(dict(data)),
        )
        or ()
    )
    return tuple(
        params for deployment in deployments if (params := _validated_deployment_litellm_params(deployment)) is not None
    )


def _validated_deployment_litellm_params(deployment: Mapping[str, object]) -> dict[str, object] | None:
    try:
        return JSON_OBJECT_ADAPTER.validate_python(deployment.get("litellm_params"))
    except ValidationError:
        return None


def raise_if_a_model_name_holds_a_newline(route_type: str, data: Mapping[str, object]) -> None:
    model: Final = data.get("model")
    if not model_name_holds_a_newline(model):
        return
    raise ProxyModelNotFoundError(
        route=ROUTE_ENDPOINT_MAPPING.get(route_type, route_type),
        model_name=str(model),
        retryable_with_model_read_through=False,
    )


def raise_if_required_body_param_missing(
    route_type: str,
    data: Mapping[str, object],
    llm_router: LitellmRouter | None,
) -> None:
    missing_param: Final = _find_missing_required_body_param(route_type, data, llm_router)
    if missing_param is None:
        return
    error_class: Final = (
        ProxyMissingRequiredParamError
        if missing_param.model_deployments_loaded
        else ProxyMissingParamWithoutLoadedModelError
    )
    raise error_class(
        route=ROUTE_ENDPOINT_MAPPING.get(route_type, route_type),
        param=missing_param.name,
    )


def endpoint_unsupported_by_model(
    route_type: str,
    data: Mapping[str, object],
    llm_router: LitellmRouter | None,
    team_id: str | None,
) -> bool:
    model: Final = data.get("model")
    if not isinstance(model, str) or llm_router is None:
        return False
    metadata: Final = data.get("metadata")
    request_kwargs: Final[dict[str, object]] = {
        **data,
        "metadata": {
            **(metadata if isinstance(metadata, Mapping) else {}),
            "user_api_key_team_id": team_id,
        },
    }
    registry: Final = llm_router.registry()
    return bool(registry.deployments(model, source="routable", request=request_kwargs)) and not registry.deployments(
        model, source="routable", request=request_kwargs, call_type=route_type
    )


class MockTestingParamsDisabledError(HTTPException):
    def __init__(self, params: tuple[str, ...]):
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": (
                    f"Mock testing request params are disabled on this proxy: {', '.join(params)}. "
                    f"An admin can enable them by setting `general_settings.{MOCK_TESTING_CONFIG_KEY}: true` "
                    "in config.yaml. This setting cannot be changed from the Admin UI or the API."
                )
            },
        )


def raise_if_mock_testing_params_disallowed(data: Mapping[str, object], *, allowed: bool) -> None:
    """Reject client-supplied mock testing params unless an admin opted in.

    Rejecting (rather than silently dropping) keeps a request that asked for a
    synthetic failure from returning a normal success, which reads as a passing
    fallback test that never ran.
    """
    if allowed:
        return
    present: Final = tuple(name for name in GATED_MOCK_PARAM_NAMES if name in data)
    if present:
        raise MockTestingParamsDisabledError(params=present)


def mock_testing_params_allowed() -> bool:
    """Read the opt-in from the running proxy's ``general_settings``."""
    from litellm.proxy import proxy_server

    return proxy_server.general_settings.get(MOCK_TESTING_CONFIG_KEY, False) is True


def get_team_id_from_data(data: dict) -> str | None:
    """
    Get the team id from the data's metadata or litellm_metadata params.
    """
    if "metadata" in data and data["metadata"] is not None and "user_api_key_team_id" in data["metadata"]:
        return data["metadata"].get("user_api_key_team_id")
    elif (
        "litellm_metadata" in data
        and data["litellm_metadata"] is not None
        and "user_api_key_team_id" in data["litellm_metadata"]
    ):
        return data["litellm_metadata"].get("user_api_key_team_id")
    return None


_shared_session_lock: asyncio.Lock | None = None


def _get_shared_session_lock() -> asyncio.Lock:
    """Lazily create the shared session lock (must be called within a running event loop).

    WARNING: Do not reset _shared_session_lock to None while any coroutine may be
    executing the session-recovery path; doing so breaks the double-checked locking
    guarantee and can cause duplicate session creation.
    """
    global _shared_session_lock
    if _shared_session_lock is None:
        _shared_session_lock = asyncio.Lock()
    return _shared_session_lock


def _parse_keepalive_timeout(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed: Final[float] = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return parsed


def _resolve_keepalive_timeout_for_request(
    data: Mapping[str, object],
    llm_router: LitellmRouter | None,
) -> float | None:
    if llm_router is None:
        return None
    candidate_params: Final = _candidate_deployment_litellm_params(data, llm_router)
    if candidate_params:
        resolved: Final[tuple[float | None, ...]] = tuple(
            _parse_keepalive_timeout(params.get("keepalive_timeout")) for params in candidate_params
        )
        first: Final = resolved[0]
        if first is not None and all(value == first for value in resolved):
            return first
        if any(value is not None for value in resolved):
            return None
    router_settings: Final = getattr(llm_router, "router_settings", None)
    if router_settings is not None and hasattr(router_settings, "default_litellm_params"):
        default_params: Final = as_str_mapping(router_settings.default_litellm_params)
        if default_params is not None:
            return _parse_keepalive_timeout(default_params.get("keepalive_timeout"))
    return None


async def _get_or_create_shared_session_for_timeout(
    configured_timeout: float | None,
) -> object | None:
    from litellm._logging import verbose_proxy_logger
    from litellm.proxy import proxy_server

    default_timeout: Final[float] = float(AIOHTTP_KEEPALIVE_TIMEOUT)
    pooled_sessions: Final = proxy_server.shared_aiohttp_sessions

    def _current_session() -> object | None:
        if configured_timeout is None:
            return proxy_server.shared_aiohttp_session
        existing: Final = pooled_sessions.get(configured_timeout)
        if existing is None and configured_timeout == default_timeout:
            return proxy_server.shared_aiohttp_session
        return existing

    current: Final = _current_session()
    if current is not None and not getattr(current, "closed", True):
        if configured_timeout is None:
            verbose_proxy_logger.info("SESSION REUSE: Attached shared aiohttp session to request (ID: %s)", id(current))
        else:
            verbose_proxy_logger.info(
                "SESSION REUSE: Attached shared aiohttp session to request (ID: %s, keepalive_timeout=%s)",
                id(current),
                configured_timeout,
            )
        return current

    if configured_timeout is None and current is None:
        verbose_proxy_logger.info("SESSION REUSE: No shared session available for this request")
        return None

    async with _get_shared_session_lock():
        rechecked: Final = _current_session()
        if rechecked is not None and not getattr(rechecked, "closed", True):
            return rechecked

        if rechecked is not None:
            verbose_proxy_logger.warning(
                "SESSION REUSE: Shared aiohttp session is closed (ID: %s, keepalive_timeout=%s), recreating...",
                id(rechecked),
                configured_timeout,
            )
        elif configured_timeout is None:
            verbose_proxy_logger.warning("SESSION REUSE: Shared aiohttp session is None after re-check, recreating...")

        try:
            new_session: Final = (
                await proxy_server.initialize_shared_aiohttp_session()
                if configured_timeout is None
                else await proxy_server.initialize_shared_aiohttp_session(keepalive_timeout=configured_timeout)
            )
        except Exception:
            verbose_proxy_logger.exception("SESSION REUSE: Exception during shared session recreation")
            return None

        if new_session is None:
            verbose_proxy_logger.info(
                "SESSION REUSE: Failed to recreate shared session, continuing without session reuse"
            )
            return None

        target_key: Final[float] = default_timeout if configured_timeout is None else configured_timeout
        pooled_sessions[target_key] = new_session
        if target_key == default_timeout:
            proxy_server.shared_aiohttp_session = new_session
        return new_session


async def add_shared_session_to_data(
    data: dict[str, object],  # mutable-ok: proxy routing attaches shared_session onto request data in place
    llm_router: LitellmRouter | None = None,
) -> None:
    """
    Add shared aiohttp session for connection reuse (prevents cold starts).
    If the session was closed (e.g. due to network interruption or idle timeout),
    automatically recreates it so connection pooling is restored.
    Uses an asyncio.Lock to prevent race conditions where multiple concurrent
    requests could each create a new session, leaking intermediate ones.
    Silently continues without session reuse if import fails or session is unavailable.

    Args:
        data: Dictionary to add the shared session to
        llm_router: Optional router used to resolve deployment-level keepalive_timeout
    """
    try:
        configured_timeout: Final = _resolve_keepalive_timeout_for_request(data, llm_router)
        session: Final = await _get_or_create_shared_session_for_timeout(configured_timeout)
        if session is not None:
            data["shared_session"] = session  # rebind-ok: attaches shared_session onto request dict in place
    except Exception:
        # Continue without session reuse — this outer handler covers import failures
        # and other unexpected errors to avoid breaking the request path.
        # Inner recovery logic has its own specific exception handling.
        try:
            from litellm._logging import verbose_proxy_logger

            verbose_proxy_logger.debug(
                "SESSION REUSE: Unexpected error in session setup, continuing without reuse",
                exc_info=True,
            )
        except Exception:
            pass


RouteType = Literal[
    "acompletion",
    "atext_completion",
    "aembedding",
    "aimage_generation",
    "aspeech",
    "atranscription",
    "amoderation",
    "arerank",
    "aresponses",
    "aget_responses",
    "adelete_responses",
    "acancel_responses",
    "acompact_responses",
    "acreate_response_reply",
    "alist_input_items",
    "_arealtime",  # private function for realtime API
    "acreate_realtime_client_secret",
    "acreate_realtime_translation_client_secret",
    "arealtime_calls",
    "arealtime_translation_calls",
    "acreate_realtime_transcription_session",
    "_aresponses_websocket",  # private function for responses WebSocket mode
    "aimage_edit",
    "agenerate_content",
    "agenerate_content_stream",
    "allm_passthrough_route",
    "acreate_batch",
    "aretrieve_batch",
    "alist_batches",
    "afile_content",
    "afile_retrieve",
    "acreate_fine_tuning_job",
    "acancel_fine_tuning_job",
    "alist_fine_tuning_jobs",
    "aretrieve_fine_tuning_job",
    "avector_store_search",
    "avector_store_create",
    "avector_store_retrieve",
    "avector_store_list",
    "avector_store_update",
    "avector_store_delete",
    "avector_store_file_create",
    "avector_store_file_list",
    "avector_store_file_retrieve",
    "avector_store_file_content",
    "avector_store_file_update",
    "avector_store_file_delete",
    "aocr",
    "asearch",
    "adecisions",
    "asystemone",
    "aextraction",
    "avideo_generation",
    "avideo_list",
    "avideo_status",
    "avideo_content",
    "avideo_remix",
    "avideo_create_character",
    "avideo_get_character",
    "avideo_edit",
    "avideo_extension",
    "acreate_container",
    "alist_containers",
    "aretrieve_container",
    "adelete_container",
    "aupload_container_file",
    "alist_container_files",
    "aretrieve_container_file",
    "adelete_container_file",
    "aretrieve_container_file_content",
    "acreate_skill",
    "alist_skills",
    "aget_skill",
    "adelete_skill",
    "aingest",
    "anthropic_messages",
    "acreate_interaction",
    "aget_interaction",
    "adelete_interaction",
    "acancel_interaction",
    "acreate_agent",
    "alist_agents",
    "aget_agent",
    "adelete_agent",
    "alist_agent_versions",
    "asend_message",
    "call_mcp_tool",
    "acancel_batch",
    "afile_delete",
    "acreate_eval",
    "alist_evals",
    "aget_eval",
    "aupdate_eval",
    "adelete_eval",
    "acancel_eval",
    "acreate_run",
    "alist_runs",
    "aget_run",
    "acancel_run",
    "adelete_run",
]


_MODEL_LESS_VECTOR_STORE_FILE_ROUTES: Final[frozenset[str]] = frozenset(
    {
        "avector_store_file_create",
        "avector_store_file_list",
        "avector_store_file_retrieve",
        "avector_store_file_content",
        "avector_store_file_update",
        "avector_store_file_delete",
    }
)


@dataclass(frozen=True, slots=True)
class _ModelLessTeamFileCall:
    caller: UserAPIKeyAuth
    custom_llm_provider: str


def _model_less_team_vector_store_file_call(
    route_type: str,
    request: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth | None,
) -> _ModelLessTeamFileCall | None:
    custom_llm_provider: Final = request.get("custom_llm_provider")
    if (
        route_type not in _MODEL_LESS_VECTOR_STORE_FILE_ROUTES
        or user_api_key_dict is None
        or user_api_key_dict.team_id is None
        or request.get("model")
        or carries_explicit_credentials(request)
        or not isinstance(custom_llm_provider, str)
    ):
        return None
    return _ModelLessTeamFileCall(user_api_key_dict, custom_llm_provider)


async def _authorized_team_file_deployment(
    llm_router: LitellmRouter | None, call: _ModelLessTeamFileCall
) -> TeamProviderDeployment | None:
    return await team_deployment_the_caller_may_use(llm_router, call.caller, call.custom_llm_provider)


def _with_team_deployment_attribution(
    kwargs: Mapping[str, object],
    team_deployment: TeamProviderDeployment,
    llm_router: LitellmRouter | None,
    route_type: str,
) -> Mapping[str, object]:
    deployment: Final = None if llm_router is None else llm_router.registry().deployment(team_deployment.deployment_id)
    if deployment is None:
        return kwargs
    field: Final = metadata_field(route_type)
    return {
        **kwargs,
        field: {
            **(as_str_mapping(kwargs.get(field)) or {}),
            "model_group": team_deployment.public_model_name,
            "deployment": deployment.litellm_params.model,
            "model_info": deployment.model_info.model_dump(),
            "api_base": deployment.litellm_params.api_base,
            "deployment_model_name": deployment.model_name,
        },
    }


def per_request_router_settings(router_settings: Mapping[str, object]) -> Mapping[str, object]:
    return {key: router_settings[key] for key in _PER_REQUEST_ROUTER_SETTINGS if router_settings.get(key) is not None}


def router_settings_override_updates(data: Mapping[str, object]) -> Mapping[str, object]:
    drop_params: Final = litellm.drop_params is True or normalize_drop_params(data.get("drop_params")) is True
    router_settings_override_adapter: Final = (
        _JSON_OBJECT_OR_DROPPED_ADAPTER if drop_params else _OPTIONAL_JSON_OBJECT_ADAPTER
    )
    try:
        router_settings_override: Final = router_settings_override_adapter.validate_python(
            data.get("router_settings_override")
        )
    except ValidationError:
        raise ProxyException(
            message="router_settings_override must be a JSON object.",
            type="invalid_request_error",
            param="router_settings_override",
            code=status.HTTP_400_BAD_REQUEST,
        ) from None
    user_config: Final = _JSON_OBJECT_OR_DROPPED_ADAPTER.validate_python(data.get("user_config"))
    router_settings_from_override: Final = MappingProxyType(
        {
            key: value
            for key, value in per_request_router_settings(router_settings_override or {}).items()
            if key not in data and (user_config is None or key not in user_config)
        }
    )
    return router_settings_from_override


def _merge_router_settings_override(
    data: dict[str, object],  # mutable-ok: route_request mutates the shared request body in place
) -> frozenset[str]:
    data.pop("enable_tag_filtering", None)
    updates: Final = router_settings_override_updates(data)
    data.pop("router_settings_override", None)
    if "user_config" in data and data["user_config"] is None:
        data.pop("user_config")
    data.update(updates)
    return _ROUTER_ONLY_SETTINGS.intersection(updates)


async def route_request(
    data: dict[str, object],
    llm_router: LitellmRouter | None,
    user_model: str | None,
    route_type: RouteType,
    user_api_key_dict: UserAPIKeyAuth | None = None,
) -> Awaitable[object]:
    """
    Common helper to route the request
    """
    enforce_total_timeout_scope(data)  # pyright: ignore[reportUnknownArgumentType]  # route_request takes an untyped dict body
    router_only_settings_from_override: Final = _merge_router_settings_override(data)  # pyright: ignore[reportUnknownArgumentType]  # route_request takes an untyped dict body
    try:
        return await _route_request_single_attempt(
            data=data,
            llm_router=llm_router,
            user_model=user_model,
            route_type=route_type,
            router_only_settings_from_override=router_only_settings_from_override,
            user_api_key_dict=user_api_key_dict,
        )
    except (ProxyModelNotFoundError, ProxyMissingParamWithoutLoadedModelError) as e:
        requested_model: Final = data.get("model", "")
        if (
            (isinstance(e, ProxyModelNotFoundError) and not e.retryable_with_model_read_through)
            or not isinstance(requested_model, str)
            or not requested_model
        ):
            raise
        from litellm.proxy import proxy_server
        from litellm.proxy.common_utils.registry_read_through import (
            model_registry_read_through,
        )

        if not await model_registry_read_through.attempt(requested_model):
            raise
        return await _route_request_single_attempt(
            data=data,
            llm_router=proxy_server.llm_router,
            user_model=user_model,
            route_type=route_type,
            router_only_settings_from_override=router_only_settings_from_override,
            user_api_key_dict=user_api_key_dict,
        )


async def _route_request_single_attempt(
    data: dict,  # mutable-ok: request body is the proxy-wide mutable dict contract shared with route_request
    llm_router: LitellmRouter | None,
    user_model: str | None,
    route_type: RouteType,
    router_only_settings_from_override: frozenset[str],
    user_api_key_dict: UserAPIKeyAuth | None = None,
) -> Awaitable[object]:
    raise_if_a_model_name_holds_a_newline(route_type=route_type, data=data)  # pyright: ignore[reportUnknownArgumentType]  # route_request takes an untyped dict body
    raise_if_required_body_param_missing(route_type=route_type, data=data, llm_router=llm_router)
    if route_type == "acreate_container":
        require_container_owner_scope(user_api_key_dict)

    await add_shared_session_to_data(data, llm_router=llm_router)  # pyright: ignore[reportUnknownArgumentType]  # route_request takes an untyped dict body

    raise_if_mock_testing_params_disallowed(data, allowed=mock_testing_params_allowed())

    def direct_litellm_kwargs() -> Mapping[str, object]:
        return MappingProxyType(
            {
                key: value
                for key, value in JSON_OBJECT_ADAPTER.validate_python(data).items()
                if key not in router_only_settings_from_override
            }
        )

    def direct_litellm_endpoint() -> Callable[..., Awaitable[object]]:
        if route_type in ("adecisions", "asystemone"):
            from litellm.decisions.call import validate_router_connection

            request: Final = direct_litellm_kwargs()
            validate_router_connection(str(request.get("model")), provider_for_generic_call(request), request)
        return without_global_fallbacks_around(_named_endpoint(litellm, route_type))

    team_id: Final = get_team_id_from_data(data)
    router_model_names: Final = llm_router.registry().names(kind="group_set") if llm_router is not None else []
    is_proxy_admin_without_team: Final = team_id is None and is_proxy_admin_request(data)

    # Preprocess Google GenAI generate content requests
    if route_type in ["agenerate_content", "agenerate_content_stream"]:
        # Map generationConfig to config parameter for Google GenAI compatibility
        if "generationConfig" in data and "config" not in data:
            data["config"] = data.pop("generationConfig")
    request_fields: Final = _REQUEST_FIELDS.validate_python(data)
    if not is_blank_credential(request_fields.get("api_key")) or not is_blank_credential(
        request_fields.get("api_base")
    ):
        if llm_router is not None:
            return _named_endpoint(llm_router, route_type)(**data)
        else:
            return direct_litellm_endpoint()(**direct_litellm_kwargs())

    elif (
        route_type == "acompletion"
        and isinstance(comma_separated_models := data.get("model"), str)
        and "," in comma_separated_models
        and llm_router is not None
    ):
        # Handle batch completions with comma-separated models BEFORE user_config check
        # This ensures batch completion logic is applied even when user_config is set
        if data.get("fastest_response", False):
            fastest_router: Final = require_attributes(
                llm_router, _FastestResponseRouter, "abatch_completion_fastest_response"
            )
            return fastest_router.abatch_completion_fastest_response(**data)
        if data.get("stream") is True:
            raise ProxyCommaSeparatedModelsStreamError()
        data.pop("model")
        models: Final = [model.strip() for model in comma_separated_models.split(",")]
        batch_router: Final = require_attributes(llm_router, _BatchCompletionRouter, "abatch_completion")
        return batch_router.abatch_completion(models=models, **data)

    elif "user_config" in data:
        if route_type in ("adecisions", "asystemone"):
            from litellm.decisions.call import user_config_for_decisions

            request: Final = direct_litellm_kwargs()
            return _route_user_config_request(
                data, route_type, user_config_for_decisions(request.get("user_config"), request.get("model"))
            )
        return _route_user_config_request(data, route_type)

    elif llm_router is not None:
        _raise_if_model_fully_blocked(llm_router=llm_router, model_name=data.get("model"), team_id=team_id)
        # Evals API: always route to litellm directly (not through router)
        # But extract model credentials if a model is provided
        if route_type in [
            "acreate_eval",
            "alist_evals",
            "aget_eval",
            "aupdate_eval",
            "adelete_eval",
            "acancel_eval",
            "acreate_run",
            "alist_runs",
            "aget_run",
            "acancel_run",
            "adelete_run",
        ]:
            # If a model is provided, get its credentials from the router
            model: Final = data.get("model")
            if model and llm_router:
                try:
                    # Try to get deployment credentials for this model
                    deployment_creds = llm_router.registry().credentials(model)
                    if not deployment_creds:
                        # Try by model group name
                        deployment: Final = llm_router.registry().deployments(model, source="first_in_group")
                        if deployment and deployment.litellm_params and not llm_router.health().is_blocked(deployment):
                            deployment_creds = deployment.litellm_params.model_dump(exclude_none=True)

                    # If we found credentials, merge them into data (but don't override user-provided values)
                    if deployment_creds:
                        data.update(deployment_creds)
                except Exception:
                    # If we can't get deployment creds, continue without them
                    pass

            return direct_litellm_endpoint()(**direct_litellm_kwargs())
        # Skip model-based routing for container operations
        if route_type in [
            "acreate_container",
            "alist_containers",
            "aretrieve_container",
            "adelete_container",
            "aupload_container_file",
            "alist_container_files",
            "aretrieve_container_file",
            "adelete_container_file",
            "aretrieve_container_file_content",
        ]:
            return _named_endpoint(llm_router, route_type)(**data)
        # Interactions API: create with agent, get/delete/cancel don't need model routing
        if route_type in [
            "acreate_interaction",
            "aget_interaction",
            "adelete_interaction",
            "acancel_interaction",
        ]:
            return _named_endpoint(llm_router, route_type)(**data)
        # Managed Agents API: these don't need model routing
        if route_type in [
            "acreate_agent",
            "alist_agents",
            "aget_agent",
            "adelete_agent",
            "alist_agent_versions",
        ]:
            return _named_endpoint(llm_router, route_type)(**data)
        model_less_team_file_call: Final = _model_less_team_vector_store_file_call(
            route_type, JSON_OBJECT_ADAPTER.validate_python(data), user_api_key_dict
        )
        team_file_deployment: Final = (
            None
            if model_less_team_file_call is None
            else await _authorized_team_file_deployment(llm_router, model_less_team_file_call)
        )
        if team_file_deployment is not None:
            return direct_litellm_endpoint()(
                **_with_team_deployment_attribution(
                    {**direct_litellm_kwargs(), **team_file_deployment.credentials},
                    team_file_deployment,
                    llm_router,
                    route_type,
                )
            )
        if route_type in [
            "avideo_list",
            "avideo_status",
            "avideo_content",
            "avideo_remix",
            "avideo_create_character",
            "avideo_get_character",
            "avideo_edit",
            "avideo_extension",
            "avector_store_file_list",
            "avector_store_file_retrieve",
            "avector_store_file_content",
            "avector_store_file_delete",
            "acreate_skill",
            "alist_skills",
            "aget_skill",
            "adelete_skill",
            "aingest",
        ] and (data.get("model") is None or data.get("model") == ""):
            # These endpoints don't need a model, use custom_llm_provider directly
            return direct_litellm_endpoint()(**direct_litellm_kwargs())

        if "model" not in data:
            raise ProxyMissingRequiredParamError(
                route=ROUTE_ENDPOINT_MAPPING.get(route_type, route_type),
                param="model",
            )
        custom_llm_provider: Final[object] = (
            JSON_OBJECT_ADAPTER.validate_python(data).get("custom_llm_provider")
            if route_type
            in (
                "avector_store_search",
                "avector_store_retrieve",
                "avector_store_update",
                "avector_store_delete",
            )
            else None
        )
        team_model_provider: Final[str | None] = custom_llm_provider if isinstance(custom_llm_provider, str) else None
        team_model_name: Final = (
            llm_router.registry().resolve(
                data["model"], kind="team_model", team_id=team_id, custom_llm_provider=team_model_provider
            )
            if team_id is not None
            else None
        )
        if team_model_name is not None:
            data["model"] = team_model_name
            return _named_endpoint(llm_router, route_type)(**data)

        elif (
            is_proxy_admin_without_team
            and data["model"] not in router_model_names
            and data["model"] in llm_router.registry().names(kind="team_public")
        ) or (data["model"] is not None and llm_router.registry().resolve(data["model"], kind="recognized")):
            return _named_endpoint(llm_router, route_type)(**data)

        elif data["model"] not in router_model_names:
            # Check wildcards before checking deployment_names
            # Priority: 1. Exact model_name match, 2. Wildcard match, 3. deployment_names match
            if llm_router.settings().router_general_settings.pass_through_all_models:
                return direct_litellm_endpoint()(**direct_litellm_kwargs())
            elif (
                llm_router.settings().default_deployment is not None
                or len(llm_router.registry().patterns().patterns) > 0
            ):
                unmatched_local_model: Final = _unmatched_local_mode_model(
                    requested_model=data["model"],  # pyright: ignore[reportUnknownArgumentType]  # legacy untyped data dict
                    default_deployment=llm_router.settings().default_deployment,
                    patterns=llm_router.registry().patterns().patterns,  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # legacy untyped router patterns
                )
                if unmatched_local_model is not None:
                    if data["model"] in llm_router.registry().names(kind="deployment_names"):
                        return _named_endpoint(llm_router, route_type)(**data, specific_deployment=True)
                    local_route_name: Final = ROUTE_ENDPOINT_MAPPING.get(route_type, route_type)
                    available_names: Final = _visible_local_model_names(
                        router_model_names,  # pyright: ignore[reportUnknownArgumentType]  # legacy router_model_names union
                        user_api_key_dict,
                    )
                    raise ProxyModelNotFoundError(
                        route=local_route_name,
                        model_name=unmatched_local_model,
                        retryable_with_model_read_through=False,
                        available_models=available_names,
                    )
                return _named_endpoint(llm_router, route_type)(**data)
            elif data["model"] in llm_router.registry().names(kind="deployment_names"):
                # Only match deployment_names if no wildcard matched
                return _named_endpoint(llm_router, route_type)(**data, specific_deployment=True)
            elif route_type in [
                "amoderation",
                "aget_responses",
                "adelete_responses",
                "acancel_responses",
                "alist_input_items",
                "avector_store_create",
                "avector_store_search",
                "avector_store_retrieve",
                "avector_store_list",
                "avector_store_update",
                "avector_store_delete",
                "avector_store_file_create",
                "avector_store_file_list",
                "avector_store_file_retrieve",
                "avector_store_file_content",
                "avector_store_file_update",
                "avector_store_file_delete",
                "asearch",
                "acreate_container",
                "alist_containers",
                "aretrieve_container",
                "adelete_container",
                "aupload_container_file",
                "alist_container_files",
                "aretrieve_container_file",
                "adelete_container_file",
                "aretrieve_container_file_content",
            ]:
                # These endpoints can work with or without model parameter
                return _named_endpoint(llm_router, route_type)(**data)
            elif route_type in [
                "avideo_status",
                "avideo_content",
                "avideo_remix",
                "avideo_create_character",
                "avideo_get_character",
                "avideo_edit",
                "avideo_extension",
            ]:
                # Video endpoints: If model is provided (e.g., from decoded video_id or target_model_names),
                # try router first to allow for multi-deployment load balancing
                try:
                    return _named_endpoint(llm_router, route_type)(**data)
                except Exception:
                    # If router fails (e.g., model not found in router), fall back to direct call
                    return direct_litellm_endpoint()(**direct_litellm_kwargs())
            elif _is_a2a_agent_model(data.get("model", "")):
                from litellm.proxy.agent_endpoints.a2a_routing import (
                    route_a2a_agent_request,
                )

                result: Final = await route_a2a_agent_request(data, route_type, user_api_key_dict=user_api_key_dict)
                if result is not None:
                    return result
                # Fall through to raise exception below if result is None

    elif user_model is not None or route_type == "allm_passthrough_route":
        return direct_litellm_endpoint()(**direct_litellm_kwargs())

    # if no route found then it's a bad request
    from litellm.proxy.local_mode import is_local_mode_enabled

    route_name: Final = ROUTE_ENDPOINT_MAPPING.get(route_type, route_type)
    local_available_models: Final[tuple[str, ...] | None] = (
        _visible_local_model_names(
            router_model_names,  # pyright: ignore[reportUnknownArgumentType]  # legacy router_model_names union
            user_api_key_dict,
        )
        if llm_router is not None and is_local_mode_enabled()
        else None
    )
    raise ProxyModelNotFoundError(
        route=route_name,
        model_name=data.get("model", ""),
        available_models=local_available_models,
    )
