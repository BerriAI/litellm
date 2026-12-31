"""The caller facts the Rust core routes on, read from the request's auth metadata: whether the
caller is a proxy admin, the models its key and team allow and the other model lists it is held to
(each of which narrows an access-group-only caller to its groups' deployments) and, for a proxy
admin, the model the request names."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

from litellm.exceptions import PermissionDeniedError
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.routing_common_utils import (
    get_request_team_id,
    is_proxy_admin_request,
    request_user_api_key_auth,
)

if TYPE_CHECKING:
    from litellm.router_api import RouterRegistry

_NAMES: Final = TypeAdapter(tuple[object, ...])
MODEL_ACCESS_DENIED_TYPE: Final = "key_model_access_denied"


_MODEL_LIMITS_REFUSAL_MARK: Final = "litellm_model_limits_refusal"
STORED_RESOURCE_CALLS: Final = frozenset(
    {
        *("aget_responses", "acancel_responses", "adelete_responses", "alist_input_items"),
        *("aget_interaction", "acancel_interaction", "adelete_interaction"),
        *("aretrieve_container", "adelete_container", "alist_containers"),
        *("retrieve_container", "delete_container", "list_containers"),
        *("alist_container_files", "aretrieve_container_file", "aretrieve_container_file_content"),
        *("adelete_container_file", "aupload_container_file"),
        *("avideo_status", "avideo_content", "avideo_list", "avideo_get_character"),
        *("video_status", "video_content", "video_list"),
        *("acancel_batch", "afile_content", "afile_delete", "afile_list"),
        *("avector_store_retrieve", "avector_store_update", "avector_store_delete", "avector_store_list"),
        *("vector_store_retrieve", "vector_store_update", "vector_store_delete", "vector_store_list"),
        *("avector_store_file_create", "avector_store_file_list", "avector_store_file_retrieve"),
        *("avector_store_file_content", "avector_store_file_update", "avector_store_file_delete"),
        *("aretrieve_fine_tuning_job", "alist_fine_tuning_jobs", "acancel_fine_tuning_job"),
        *("aget_skill", "alist_skills", "adelete_skill"),
    }
)


_SCOPES: Final = TypeAdapter(tuple[tuple[str, ...], ...])


def _names(value: object) -> tuple[str, ...]:
    names: Final = _NAMES.validate_python(value) if isinstance(value, list | tuple | set | frozenset) else ()
    return tuple(str(name) for name in names)


def _admin_model(request: Mapping[str, object]) -> object:
    """The model ``filter_team_based_models`` compares team deployments against."""
    metadata: Final = as_str_mapping(request.get("metadata")) or {}
    litellm_metadata: Final = as_str_mapping(request.get("litellm_metadata")) or {}
    return request.get("model") or metadata.get("model_group") or litellm_metadata.get("model_group")


def _reaching(scope: tuple[str, ...], sent: str | None, rewritten: str | None) -> tuple[str, ...]:
    return (*scope, rewritten) if sent in scope and rewritten is not None and rewritten not in scope else scope


def _scope_models(auth: object, routed_model: object, request: Mapping[str, object]) -> tuple[tuple[str, ...], ...]:
    """The auth's scope lists, each naming the model name the client sent also naming what the request was rewritten
    to (a team alias, a key alias, ``model_alias_map``) when ``routed_model`` is the request's own model."""
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    if not isinstance(auth, UserAPIKeyAuth):
        return ()
    rewritten: Final = routed_model if isinstance(routed_model, str) and routed_model == request.get("model") else None
    reaching: Final = (_reaching(scope, auth.client_model, rewritten) for scope in auth.model_scopes)
    return tuple(sorted(frozenset(tuple(sorted(frozenset(scope))) for scope in reaching)))


def caller_fields(
    request: Mapping[str, object], routed_model: object, registry: RouterRegistry, hop_models: Iterable[str] = ()
) -> Mapping[str, object]:
    """``proxy_admin``, ``allowed_models``, ``key_models``, ``scope_models`` and ``admin_model`` for the Rust request
    document of a call for ``routed_model`` whose fallbacks may route to ``hop_models``."""
    auth: Final[object] = request_user_api_key_auth(request)
    if auth is None:
        return {}
    key: Final = sorted({*_names(getattr(auth, "models", None))})
    allowed: Final = sorted({*key, *_names(getattr(auth, "team_models", None))})
    listed_scopes: Final = _scope_models(auth, routed_model, request)
    scopes: Final = (
        wildcard_scope_grants((routed_model, *hop_models), listed_scopes, get_request_team_id(request), registry)
        or listed_scopes
    )
    admin: Final = is_proxy_admin_request(request)
    model: Final = _admin_model(request) if admin else None
    return {
        **({"allowed_models": allowed} if allowed else {}),
        **({"key_models": key} if key else {}),
        **({"scope_models": scopes} if scopes else {}),
        **({"proxy_admin": True} if admin else {}),
        **({"admin_model": model} if isinstance(model, str) else {}),
    }


def pinned_deployment_wildcard_grant(
    name: object, allowed_models: object, team_id: str | None, registry: RouterRegistry
) -> tuple[str, ...] | None:
    granted: Final = _names(allowed_models)
    if not isinstance(name, str) or not granted or name in granted or name in registry.index("model_name"):
        return None
    deployment: Final = registry.deployment(name)
    if deployment is None:
        return None
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    access_groups: Final = registry.access_groups(model_name=deployment.model_name, team_id=team_id)
    patterns: Final = tuple(model for model in granted if model not in access_groups)
    return (*granted, name) if model_matches_any_wildcard_pattern_in_list(deployment.model_name, patterns) else None


def _patterned(scope: tuple[str, ...]) -> bool:
    return any("*" in model for model in scope)


def _wildcard_reach(name: str, team_id: str | None, registry: RouterRegistry) -> tuple[str, frozenset[str]]:
    """The model name a wildcard pattern is matched against for ``name`` (a pinned deployment's model for a
    deployment id) and the access groups that model's deployments carry, which are never patterns."""
    deployment: Final = None if name in registry.index("model_name") else registry.deployment(name)
    model_name: Final = deployment.model_name if deployment is not None else name
    return model_name, frozenset(registry.access_groups(model_name=model_name, team_id=team_id))


def _reached_names(scope: tuple[str, ...], reaches: Mapping[str, tuple[str, frozenset[str]]]) -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    return tuple(
        name
        for name, (model_name, access_groups) in reaches.items()
        if name not in scope
        and model_matches_any_wildcard_pattern_in_list(
            model_name, tuple(model for model in scope if model not in access_groups)
        )
    )


def wildcard_scope_grants(
    names: tuple[object, ...], scope_models: object, team_id: str | None, registry: RouterRegistry
) -> tuple[tuple[str, ...], ...] | None:
    """Each scope whose wildcard pattern reaches a model the call may route to (the requested one, a fallback
    hop's, or a pinned deployment's model) grants every deployment of it, as auth grants it, so the name is added
    to it. None when no scope changes. Only a scope holding a pattern costs registry lookups, one per name."""
    scopes: Final = _SCOPES.validate_python(scope_models) if scope_models else ()
    if not any(map(_patterned, scopes)):
        return None
    named: Final = dict.fromkeys(name for name in names if isinstance(name, str))
    reaches: Final = MappingProxyType({name: _wildcard_reach(name, team_id, registry) for name in named})
    granted: Final = tuple(
        (*scope, *_reached_names(scope, reaches)) if _patterned(scope) else scope for scope in scopes
    )
    return granted if granted != scopes else None


def _router_weights_error(raw: object) -> BaseException:
    """The error ``validate_router_weights`` raises for weights the Rust core refused."""
    from pydantic import ValidationError

    from litellm.types.router_weights import validate_router_weights

    try:
        _ = validate_router_weights(raw)
    except ValidationError as error:
        return error
    return RuntimeError(f"router-core refused router weights the validator accepts: {raw!r}")


def selection_refusal(step: Mapping[str, object], model: str, request: Mapping[str, object]) -> BaseException | None:
    """The error for a pick the Rust core refused over who the caller is or what it asked for:
    a public name several teams share, model limits that allow none of the model's deployments,
    deployments reserved for other teams, invalid request router weights or a non-numeric
    deployment weight. None for any other failure."""
    import litellm.exceptions as litellm_exceptions

    kind: Final = step.get("error_kind")
    named: Final = str(step.get("error_model") or model)
    if kind == "multiple_teams":
        return litellm_exceptions.BadRequestError(
            message=(
                f"Model name '{named}' matches deployments from multiple teams. "
                "Specify the deployment ID directly to disambiguate."
            ),
            model=named,
            llm_provider="",
        )
    if kind == "multiple_model_groups":
        return litellm_exceptions.BadRequestError(
            message=(
                f"Model '{named}' matches deployments from multiple model groups. "
                "Request a configured model_name instead of the raw provider model string."
            ),
            model=named,
            llm_provider="",
        )
    if kind == "no_permitted_deployments":
        import httpx

        return litellm_exceptions.PermissionDeniedError(
            message=f"The model limits on this request allow none of the deployments of model '{named}'.",
            model=named,
            llm_provider="",
            response=httpx.Response(status_code=403, request=httpx.Request("POST", "https://litellm.invalid")),
            body={"type": MODEL_ACCESS_DENIED_TYPE, "param": "model", _MODEL_LIMITS_REFUSAL_MARK: True},
        )
    if kind == "reserved":
        return litellm_exceptions.BadRequestError(
            message=f"Deployment {named} is reserved for another team until {step.get('error_detail')}",
            model=named,
            llm_provider="",
        )
    if kind == "invalid_router_weights":
        return _router_weights_error(request.get("_router_weights"))
    if kind == "non_numeric_weight":
        return TypeError(f"Deployment {step.get('error_detail')} must be numeric")
    return None


def is_model_access_refusal(error: BaseException) -> bool:
    """The router's refusal of a pick the caller's model limits leave no deployment of the model for."""
    body: Final = as_str_mapping(error.body) if isinstance(error, PermissionDeniedError) else None
    return body is not None and body.get(_MODEL_LIMITS_REFUSAL_MARK) is True
