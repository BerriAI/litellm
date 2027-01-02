import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    TypeVar,
    cast,  # noqa: TID251  # fallback chain values can be model names or per-target overrides
)

from pydantic import TypeAdapter, ValidationError

if TYPE_CHECKING:
    from litellm.types.llms.openai import OpenAIFileObject

import litellm
from litellm._logging import verbose_logger, verbose_router_logger
from litellm.constants import ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS, ROUTER_FALLBACK_GROUP_LISTING_MAX_GROUPS
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider, inferred_provider
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.sensitive_data_masker import mask_sensitive_structure
from litellm.llms.sagemaker.common_utils import deployment_inference_component
from litellm.secret_managers.main import str_to_bool
from litellm.types.router import (
    CredentialLiteLLMParams,
    Deployment,
    FallbackSkipReason,
    LiteLLM_Params,
    SkippedFallbackTarget,
)
from litellm.types.utils import (
    AdminApiKeySecretReference,
    LlmProviders,
    ProviderSpecificModelInfo,
    admin_api_key_secret_reference,
)

_V = TypeVar("_V")

MID_STREAM_CONTINUATION_KWARG: Final = "_mid_stream_continuation"
ROUTER_ONLY_CALL_KWARGS: Final = frozenset({"silent_model", "include_fallback_errors", MID_STREAM_CONTINUATION_KWARG})
_DEPLOYMENT_ROWS_ADAPTER: Final[TypeAdapter[tuple[Mapping[str, object], ...]]] = TypeAdapter(
    tuple[Mapping[str, object], ...]
)
_DEPLOYMENT_IDS_ADAPTER: Final = TypeAdapter(tuple[str, ...])
_FALLBACK_ENTRIES_ADAPTER: Final[TypeAdapter[tuple[Mapping[str, object] | str, ...]]] = TypeAdapter(
    tuple[Mapping[str, object] | str, ...]
)


def with_admin_api_key_secret_reference(deployment: Deployment) -> Deployment:
    if deployment.model_info.get("team_id") is not None or isinstance(
        deployment.litellm_params.api_key, AdminApiKeySecretReference
    ):
        return deployment
    params: Final = admin_api_key_secret_reference(deployment.litellm_params.model_dump(exclude_none=True))
    if not isinstance(params.get("api_key"), AdminApiKeySecretReference):
        return deployment
    return deployment.model_copy(
        update={"litellm_params": deployment.litellm_params.model_copy(update={"api_key": params["api_key"]})}
    )


def without_router_only_kwargs(kwargs: Mapping[str, _V]) -> dict[str, _V]:
    return {key: value for key, value in kwargs.items() if key not in ROUTER_ONLY_CALL_KWARGS}


_ROUTER_OWNED_METADATA_KEYS: Final = frozenset({"caching_groups", "redis_namespace"})
_PRIVATE_SETTING_BY_FLAG: Final = MappingProxyType({"mask_input": True, "mask_output": True, "trace_public": False})
_JOINED_LIST_METADATA_KEYS: Final = frozenset({"tags", "guardrails"})


def metadata_defaults_under_request(
    defaults: Mapping[str, object], request_metadata: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        key: _default_under_request(key=key, default=default, requested=request_metadata.get(key))
        for key, default in defaults.items()
    }


def _default_under_request(key: str, default: object, requested: object) -> object:
    if key in _ROUTER_OWNED_METADATA_KEYS or callable(default):
        return default
    if _PRIVATE_SETTING_BY_FLAG.get(key) is _is_flag_on(default):
        return default
    if key in _JOINED_LIST_METADATA_KEYS:
        return _request_items_then_default_items(default=default, requested=requested)
    return _request_value_over_default(default=default, requested=requested)


def _is_flag_on(value: object) -> bool:
    parsed: Final = str_to_bool(value) if isinstance(value, str) else None
    return bool(value) if parsed is None else parsed


def _request_items_then_default_items(default: object, requested: object) -> object:
    default_items: Final = as_object_list(default)
    if default_items is None:
        return _request_value_over_default(default=default, requested=requested)
    default_names: Final = frozenset(chain.from_iterable(_entry_names(item) for item in default_items))
    request_items: Final = tuple(
        chain.from_iterable(_without_entries_named(item, default_names) for item in as_object_list(requested) or ())
    )
    return [*request_items, *(item for item in default_items if item not in request_items)]


def _entry_names(entry: object) -> frozenset[str]:
    mapping: Final = as_str_mapping(entry)
    if mapping is not None:
        return frozenset(mapping)
    return frozenset((entry,)) if isinstance(entry, str) else frozenset()


def _without_entries_named(entry: object, names: frozenset[str]) -> tuple[object, ...]:
    mapping: Final = as_str_mapping(entry)
    if mapping is None or names.isdisjoint(mapping):
        return (entry,)
    if names.issuperset(mapping):
        return ()
    return ({key: value for key, value in mapping.items() if key not in names},)


def _request_value_over_default(default: object, requested: object) -> object:
    if requested is None:
        return default
    default_mapping: Final = as_str_mapping(default)
    if default_mapping is None:
        return requested
    requested_mapping: Final = as_str_mapping(requested)
    if requested_mapping is None:
        return default
    return {**default_mapping, **requested_mapping}


def as_retry_skipped_deployment_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        return ()
    items: Final[tuple[object, ...]] = value
    return tuple(item for item in items if isinstance(item, str))


def as_excluded_deployment_ids(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    try:
        return _DEPLOYMENT_IDS_ADAPTER.validate_python(value)
    except ValidationError:
        return ()


def deployment_ids_failed_in_request(request_kwargs: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        (
            *as_excluded_deployment_ids(request_kwargs.get("_excluded_deployment_ids")),
            *as_retry_skipped_deployment_ids(request_kwargs.get("_retry_skipped_deployment_ids")),
        )
    )


def request_user_api_key_auth(request_kwargs: Mapping[str, object]) -> object:
    """The caller's auth object, from whichever metadata bucket this surface writes to."""
    metadata_value: Final = request_kwargs.get("metadata")
    litellm_metadata_value: Final = request_kwargs.get("litellm_metadata")
    metadata: Final[Mapping[object, object]] = metadata_value if isinstance(metadata_value, Mapping) else {}
    litellm_metadata: Final[Mapping[object, object]] = (
        litellm_metadata_value if isinstance(litellm_metadata_value, Mapping) else {}
    )
    return metadata.get("user_api_key_auth") or litellm_metadata.get("user_api_key_auth")


def is_proxy_admin_request(request_kwargs: Mapping[str, object] | None) -> bool:
    if request_kwargs is None:
        return False
    user_role: Final[object] = getattr(request_user_api_key_auth(request_kwargs), "user_role", None)
    return user_role == "proxy_admin"


_is_proxy_admin_request = is_proxy_admin_request


def team_may_use_deployment(owner_team_id: object, team_id: str | None) -> bool:
    """A deployment owned by a team (``model_info.team_id``) serves only that team; one with no owner serves every team."""
    return owner_team_id is None or owner_team_id == team_id


def get_request_team_id(request_kwargs: Mapping[str, object] | None) -> str | None:
    """The caller's team id, from whichever metadata bucket this surface writes to."""
    if request_kwargs is None:
        return None
    for bucket_name in ("metadata", "litellm_metadata"):
        bucket = request_kwargs.get(bucket_name)
        team_id = bucket.get("user_api_key_team_id") if isinstance(bucket, Mapping) else None
        if isinstance(team_id, str) and team_id:
            return team_id
    return None


def resolve_model_group_alias(model_group_alias: object, model: str) -> str | None:
    """
    Resolve ``model`` through a ``model_group_alias`` map.

    Handles both supported entry shapes, the plain string form
    ``{"alias": "target"}`` and the item form
    ``{"alias": {"model": "target", "hidden": true}}``, and tolerates malformed
    entries: the map can come from a key or team row rather than from validated
    config, so a bad value must not raise mid-request.

    Returns the target model group, or None when the map does not rewrite ``model``.
    """
    if not isinstance(model_group_alias, Mapping):
        return None
    entry: Final = model_group_alias.get(model)
    target: Final = entry.get("model") if isinstance(entry, Mapping) else entry
    if not isinstance(target, str) or not target:
        return None
    return target


def truncate_fallback_error_detail(detail: str) -> str:
    """
    Bound a fallback failure detail before it is logged or appended to an exception message.

    Each level of the fallback walk records the failure of the level below it, so an
    untruncated detail carries every nested failure with it and grows superlinearly with
    the number of attempted model groups. One deterministic pre-network failure walked
    through a small fallback graph is enough to turn that into hundreds of megabytes of
    output on the event-loop thread, which starves the process that produced it.
    """
    if len(detail) <= ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS:
        return detail
    dropped: Final = len(detail) - ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS
    return f"{detail[:ROUTER_FALLBACK_ERROR_DETAIL_MAX_CHARS]}... [truncated {dropped} characters]"


def compact_fallback_error_detail(detail: str) -> str:
    compacted: Final = " ".join(line.strip() for line in detail.splitlines() if line.strip())
    return truncate_fallback_error_detail(compacted)


def _configured_groups_text(configured: Sequence[str]) -> str:
    """Name a few configured model groups, never the whole config.

    This is one sentence of an error a caller reads; listing every group makes the message
    grow with the size of the router config instead of with the request.
    """
    if not configured:
        return " No fallbacks are configured."
    listed: Final = configured[:ROUTER_FALLBACK_GROUP_LISTING_MAX_GROUPS]
    remainder: Final = len(configured) - len(listed)
    return f" Fallbacks are configured for: {', '.join(listed)}" + (f" and {remainder} more." if remainder else ".")


ROUTER_OUTCOME_LEAD: Final = "\n\nLiteLLM: model group '"
FALLBACK_ALSO_FAILED: Final = " also failed: "


def extract_fallback_failure_detail(message: str) -> str | None:
    _, lead, outcome = message.partition(ROUTER_OUTCOME_LEAD)
    _, also_failed, detail = outcome.rpartition(FALLBACK_ALSO_FAILED)
    return detail if lead and also_failed else None


def carries_fallback_failure(message: str) -> bool:
    return extract_fallback_failure_detail(message) is not None


def format_no_fallback_group_message(lookup_groups: Sequence[str], fallbacks: Sequence[Mapping[str, object]]) -> str:
    """User-facing explanation appended when a request fails and no fallback chain matches its model group."""
    requested: Final = " -> ".join(lookup_groups)
    configured: Final = tuple(dict.fromkeys(key for entry in fallbacks for key in entry))
    configured_text: Final = _configured_groups_text(configured)
    return (
        f"{ROUTER_OUTCOME_LEAD}{requested}' failed with the error above and no fallback model group was found "
        f"for it, so the request was not retried on another model.{configured_text}"
        " Add a fallbacks entry for that model group (Router fallbacks or proxy router_settings.fallbacks)"
        " to retry on another model."
    )


def format_fallback_outcome_message(
    model_group: str | None,
    fallback_model_group: Sequence[object] | None,
    fallback_failure_detail: str,
    skipped: Sequence[SkippedFallbackTarget] = (),
) -> str:
    """User-facing explanation appended when the fallback orchestrator gives up and re-raises the primary error."""
    lead: Final = f"{ROUTER_OUTCOME_LEAD}{model_group}' failed with the error above."
    if not fallback_model_group:
        return f"{lead} No fallback was attempted."

    def fallback_target_model_group(target: object) -> str | None:
        if isinstance(target, str):
            return target
        if not isinstance(target, Mapping):
            return None
        model: Final = target.get("model")
        return model if isinstance(model, str) else None

    skipped_targets: Final = frozenset(target.target for target in skipped)
    attempted_targets: Final = tuple(
        target for target in fallback_model_group if fallback_target_model_group(target) not in skipped_targets
    )
    not_authorized_targets: Final = tuple(
        dict.fromkeys(target.target for target in skipped if target.reason is FallbackSkipReason.NOT_AUTHORIZED)
    )
    over_budget_targets: Final = tuple(
        dict.fromkeys(target.target for target in skipped if target.reason is FallbackSkipReason.OVER_BUDGET)
    )
    rate_limited_targets: Final = tuple(
        dict.fromkeys(target.target for target in skipped if target.reason is FallbackSkipReason.RATE_LIMITED)
    )
    mode_incompatible_targets: Final = tuple(
        dict.fromkeys(target.target for target in skipped if target.reason is FallbackSkipReason.MODE_INCOMPATIBLE)
    )
    attempted_text: Final = ", ".join(str(mask_sensitive_structure(target)) for target in attempted_targets)
    not_authorized_text: Final = ", ".join(str(mask_sensitive_structure(target)) for target in not_authorized_targets)
    over_budget_text: Final = ", ".join(str(mask_sensitive_structure(target)) for target in over_budget_targets)
    rate_limited_text: Final = ", ".join(str(mask_sensitive_structure(target)) for target in rate_limited_targets)
    mode_incompatible_text: Final = ", ".join(
        str(mask_sensitive_structure(target)) for target in mode_incompatible_targets
    )
    attempted_failure: Final = (
        (f"Fallback to {attempted_text}{FALLBACK_ALSO_FAILED}{fallback_failure_detail}",)
        if fallback_failure_detail and attempted_targets
        else ()
    )
    not_authorized_sentence: Final = (
        (
            f"Fallback to {not_authorized_text} was skipped because the caller is not authorized to call "
            f"{'it' if len(not_authorized_targets) == 1 else 'them'}.",
        )
        if not_authorized_targets
        else ()
    )
    over_budget_sentence: Final = (
        (
            f"Fallback to {over_budget_text} was skipped because the caller is over budget for "
            f"{'it' if len(over_budget_targets) == 1 else 'them'}.",
        )
        if over_budget_targets
        else ()
    )
    rate_limited_sentence: Final = (
        (
            f"Fallback to {rate_limited_text} was skipped because the caller is over its per-model rate limit for "
            f"{'it' if len(rate_limited_targets) == 1 else 'them'}.",
        )
        if rate_limited_targets
        else ()
    )
    mode_incompatible_sentence: Final = (
        (
            f"Fallback to {mode_incompatible_text} was skipped because "
            f"{'it' if len(mode_incompatible_targets) == 1 else 'they'} cannot serve this call type.",
        )
        if mode_incompatible_targets
        else ()
    )
    sentences: Final = (
        attempted_failure
        + not_authorized_sentence
        + over_budget_sentence
        + rate_limited_sentence
        + mode_incompatible_sentence
    )
    if sentences:
        return f"{lead} {' '.join(sentences)}"

    targets: Final = ", ".join(str(mask_sensitive_structure(target)) for target in fallback_model_group)
    return f"{lead} Fallback model group(s) configured: {targets}."


def _as_fallback_entries(fallbacks: object) -> tuple[Mapping[str, object] | str, ...] | None:
    try:
        return _FALLBACK_ENTRIES_ADAPTER.validate_python(fallbacks)
    except ValidationError:
        return None


def _check_stripped_model_group(model_group: str, fallback_key: str) -> bool:
    """
    Handles wildcard routing scenario

    where fallbacks set like:
    [{"gpt-3.5-turbo": ["claude-3-haiku"]}]

    but model_group is like:
    "openai/gpt-3.5-turbo"

    Returns:
    - True if the stripped model group == fallback_key
    """
    for provider in litellm.provider_list:
        _provider = provider.value if isinstance(provider, Enum) else provider
        if model_group.startswith(f"{_provider}/"):
            stripped_model_group = model_group.replace(f"{_provider}/", "")
            if stripped_model_group == fallback_key:
                return True
    return False


def _provider_prefixed_model_group(model_group: str, fallback_keys: Sequence[str]) -> str | None:
    if "/" in model_group or not any(key.endswith(f"/{model_group}") for key in fallback_keys):
        return None
    provider: Final = inferred_provider(model_group)
    return f"{provider}/{model_group}" if provider else None


def get_fallback_model_group_with_owner(
    fallbacks: Sequence[Mapping[str, list[str]] | str],  # mutable-ok: accepts the existing fallback configuration
    model_group: str,
) -> tuple[str | None, list[str] | None, int | None]:  # mutable-ok: retains the router's fallback list contract
    indexed: Final = tuple(enumerate(fallbacks))
    exact: Final = next(
        (
            (index, item)
            for index, item in indexed
            if isinstance(item, dict) and item and next(iter(item)) == model_group
        ),
        None,
    )
    preceding: Final = indexed[: exact[0]] if exact is not None else indexed
    generic_idx: Final = next(
        (index for index, item in reversed(preceding) if isinstance(item, dict) and next(iter(item), None) == "*"),
        None,
    )
    if exact is not None:
        return model_group, exact[1][model_group], generic_idx
    plain_target: Final = next((item for _, item in reversed(preceding) if isinstance(item, str)), None)
    if plain_target is not None:
        return plain_target, [plain_target], generic_idx
    fallback_keys: Final = tuple(next(iter(item)) for item in fallbacks if isinstance(item, dict) and item)
    prefixed_model_group: Final = _provider_prefixed_model_group(model_group, fallback_keys)
    matching: Final = next(
        (
            (next(iter(item)), item)
            for _, item in reversed(indexed)
            if isinstance(item, dict)
            and item
            and (
                next(iter(item)) == prefixed_model_group
                or _check_stripped_model_group(model_group=model_group, fallback_key=next(iter(item)))
            )
        ),
        None,
    )
    if matching is not None:
        key, entry = matching
        return key, entry[key], generic_idx
    if generic_idx is not None:
        generic: Final = fallbacks[generic_idx]
        if isinstance(generic, Mapping):
            return "*", generic["*"], generic_idx
    return None, None, None


def get_fallback_chain_for_lookup_groups(
    fallbacks: Sequence[Mapping[str, list[str]] | str],  # mutable-ok: mirrors the fallbacks config shape
    lookup_groups: tuple[str, ...],
) -> tuple[str, list[str]] | None:  # mutable-ok: mirrors get_fallback_model_group's contract
    """The chain a request follows, with the lookup group that owns it.

    The owner is "*" when the chain comes from the generic entry, which applies to every
    model group rather than to one of the lookup groups. A pre-routing hook makes the tier
    the first lookup group, so the owner is not always the group the caller requested.
    """
    results: Final = tuple(
        get_fallback_model_group_with_owner(fallbacks=fallbacks, model_group=group) for group in lookup_groups
    )
    specific: Final = next((entry for entry in results if entry[0] not in (None, "*")), None)
    resolved: Final = (
        specific if specific is not None else next((entry for entry in results if entry[1] is not None), None)
    )
    if resolved is None or resolved[0] is None or resolved[1] is None:
        return None
    return resolved[0], resolved[1]


def format_chain_for_lookup_groups(config_name: str, configured: object, lookup_groups: Sequence[str]) -> str:
    """Name only the chain a request would follow, never the whole fallback config.

    Every fallback hop appends its own hint, so dumping each configured group repeats the
    entire config per hop and pushes the actual failure out of the message.
    """
    if configured is None:
        return f"{config_name} is not set"
    entries: Final = _as_fallback_entries(configured)
    if entries is None or not lookup_groups:
        return f"{config_name}={mask_sensitive_structure(configured)}"
    resolved: Final = get_fallback_chain_for_lookup_groups(
        fallbacks=cast("Sequence[Mapping[str, list[str]] | str]", entries),  # cast-ok: only keys and values are read
        lookup_groups=tuple(lookup_groups),
    )
    if resolved is None:
        configured_groups: Final = frozenset(
            chain.from_iterable(entry for entry in entries if isinstance(entry, Mapping))
        )
        others: Final = len(configured_groups.difference(lookup_groups))
        searched: Final = " -> ".join(repr(group) for group in lookup_groups)
        return f"{config_name} has no chain for {searched}" + (
            f" ({others} other model groups are configured)" if others else ""
        )
    owner, fallback_chain = resolved
    return f"{config_name}: {owner!r} -> {mask_sensitive_structure(fallback_chain)}"


def format_content_policy_fallback_hint(
    model_group: str | None,
    content_policy_fallbacks: object,
    lookup_groups: Sequence[str],
) -> str:
    chain: Final = format_chain_for_lookup_groups("content_policy_fallbacks", content_policy_fallbacks, lookup_groups)
    return (
        f"model={model_group}. {chain}. "
        "To retry content-policy errors on another model, set content_policy_fallbacks for this model group - "
        "https://docs.litellm.ai/docs/routing#fallbacks"
    )


def format_context_window_fallback_hint(
    model_group: str | None,
    context_window_fallbacks: object,
    fallbacks: object,
    lookup_groups: Sequence[str],
) -> str:
    return (
        f"model={model_group}. "
        f"{format_chain_for_lookup_groups('context_window_fallbacks', context_window_fallbacks, lookup_groups)}. "
        f"{format_chain_for_lookup_groups('fallbacks', fallbacks, lookup_groups)}. "
        "To give context-window errors their own chain, set context_window_fallbacks - "
        "https://docs.litellm.ai/docs/routing#fallbacks"
    )


def format_content_policy_no_fallback_note(
    model_group: str,
    lookup_groups: tuple[str, ...],
    content_policy_fallbacks: object,
    fallbacks: object,
    nested_fallback_hop: bool,
) -> str:
    if nested_fallback_hop:
        return ""
    outcome: Final = format_fallback_outcome_message(model_group, None, "")
    if content_policy_fallbacks is not None:
        return outcome
    hint: Final = f"\n{format_content_policy_fallback_hint(model_group, content_policy_fallbacks, lookup_groups)}"
    fallback_entries: Final = _as_fallback_entries(fallbacks) if fallbacks is not None else None
    if fallback_entries is None or not lookup_groups:
        return hint + outcome
    mapping_entries: Final = tuple(entry for entry in fallback_entries if isinstance(entry, Mapping))
    if fallback_entries and not mapping_entries:
        return hint + outcome
    return hint + format_no_fallback_group_message(lookup_groups, mapping_entries)


def get_litellm_params_sensitive_credential_hash(litellm_params: Mapping[str, object]) -> str:
    """
    Hash of the credential params, used for mapping the file id to the right model
    """
    sensitive_params: Final = CredentialLiteLLMParams(**litellm_params)
    return hashlib.sha256(json.dumps(sensitive_params.model_dump()).encode()).hexdigest()


def add_model_file_id_mappings(
    healthy_deployments: list[dict] | dict, responses: list["OpenAIFileObject"]
) -> dict[str, str]:
    """
    Create a mapping of model id to file id
    {
        "model_id": "file_id",
        "model_id": "file_id",
    }

    `healthy_deployments` may be either a list of deployment dicts (multiple
    matched deployments) or a single deployment dict (when the router resolved
    a specific deployment, e.g. because the requested model matched a
    `model_info.id`). Both shapes must be handled by extracting
    `model_info.id` from each deployment.
    """
    model_file_id_mapping: Final[dict[str, str]] = {}
    deployments_list: Final[list[dict]] = (
        healthy_deployments if isinstance(healthy_deployments, list) else [healthy_deployments]
    )
    for deployment, response in zip(deployments_list, responses):
        model_id = deployment.get("model_info", {}).get("id")
        if model_id is not None:
            model_file_id_mapping[model_id] = response.id
    return model_file_id_mapping


def filter_team_based_models(
    healthy_deployments: list[dict] | dict,
    request_kwargs: dict | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    """
    If a model has a team_id

    Only use if request is from that team
    """
    if request_kwargs is None:
        return healthy_deployments

    metadata: Final = request_kwargs.get("metadata") or {}
    litellm_metadata: Final = request_kwargs.get("litellm_metadata") or {}
    request_team_id: Final = get_request_team_id(request_kwargs)
    if request_team_id is None and is_proxy_admin_request(request_kwargs) and isinstance(healthy_deployments, list):
        requested_model_value: Final = (
            request_kwargs.get("model") or metadata.get("model_group") or litellm_metadata.get("model_group")
        )
        requested_model: Final = requested_model_value if isinstance(requested_model_value, str) else None
        candidate_deployments: Final = tuple(
            (deployment.get("model_name"), deployment.get("model_info") or {}) for deployment in healthy_deployments
        )
        team_ids: Final = frozenset(
            team_id
            for _, model_info in candidate_deployments
            for team_id in [model_info.get("team_id")]
            if team_id is not None
        )
        matches_requested_model: Final = (
            isinstance(requested_model, str)
            and bool(candidate_deployments)
            and all(
                model_info.get("team_id") is not None
                and (model_name == requested_model or model_info.get("team_public_model_name") == requested_model)
                for model_name, model_info in candidate_deployments
            )
        )
        if matches_requested_model and len(team_ids) > 1:
            raise BadRequestError(
                message=(
                    f"Model name '{requested_model}' matches deployments from multiple teams. "
                    "Specify the deployment ID directly to disambiguate."
                ),
                model=requested_model,
                llm_provider="",
            )
        if matches_requested_model:
            return healthy_deployments

    ids_to_remove: Final[set[object]] = set()
    if isinstance(healthy_deployments, dict):
        # A deployment asked for by id is filtered like any other: another team's is not served.
        return [] if _owner_team(healthy_deployments) not in (None, request_team_id) else healthy_deployments  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]  # the legacy untyped deployment dict
    for deployment in healthy_deployments:
        _model_info = deployment.get("model_info") or {}
        model_team_id = _model_info.get("team_id")
        if model_team_id is None:
            continue
        if model_team_id != request_team_id:
            ids_to_remove.add(_model_info.get("id"))

    return [
        deployment
        for deployment in healthy_deployments
        if deployment.get("model_info", {}).get("id") not in ids_to_remove
    ]


def deployments_the_caller_may_use(
    deployments: Sequence[Mapping[str, object]], request_kwargs: Mapping[str, object] | None
) -> tuple[Mapping[str, object], ...]:
    try:
        return _DEPLOYMENT_ROWS_ADAPTER.validate_python(
            filter_team_based_models(
                [dict(deployment) for deployment in deployments],
                None if request_kwargs is None else dict(request_kwargs),
            )
        )
    except BadRequestError:
        return ()


_WEB_SEARCH_TOOL_KEYS: Final = frozenset({"googleSearch", "google_search"})


def _deployment_supports_web_search(deployment: dict) -> bool:
    """
    Check if a deployment supports web search.

    Priority:
    1. Check config-level override in model_info.supports_web_search
    2. Default to True (assume supported unless explicitly disabled)

    Note: Ideally we'd fall back to litellm.supports_web_search() but
    model_prices_and_context_window.json doesn't have supports_web_search
    tags on all models yet. TODO: backfill and add fallback.
    """
    model_info: Final = deployment.get("model_info", {})

    if "supports_web_search" in model_info:
        return model_info["supports_web_search"]

    return True


def is_web_search_request(request_kwargs: Mapping[str, object]) -> bool:
    """OpenAI ``web_search`` / ``web_search_preview``, Anthropic ``web_search_<version>``, Gemini
    ``googleSearch`` / ``google_search``."""
    tools: Final[object] = request_kwargs.get("tools")
    return isinstance(tools, (list, tuple)) and any(
        isinstance(tool, dict)
        and (
            any(key in tool for key in _WEB_SEARCH_TOOL_KEYS)
            or (
                isinstance(tool_type := tool.get("type"), str)
                and (tool_type == "web_search" or tool_type.startswith("web_search_"))
            )
        )
        for tool in tools
    )


def filter_web_search_deployments(
    healthy_deployments: list[dict] | dict,
    request_kwargs: Mapping[str, object] | None = None,
) -> list[dict[str, object]] | dict[str, object]:
    """
    If the request is websearch, filter out deployments that don't support web search
    """
    if request_kwargs is None:
        return healthy_deployments
    # When a specific deployment was already chosen, it's returned as a dict
    # rather than a list - nothing to filter, just pass through
    if isinstance(healthy_deployments, dict):
        return healthy_deployments

    if not is_web_search_request(request_kwargs):
        return healthy_deployments

    # Filter out deployments that don't support web search
    final_deployments: Final = [d for d in healthy_deployments if _deployment_supports_web_search(d)]
    if len(healthy_deployments) > 0 and len(final_deployments) == 0:
        verbose_logger.warning("No deployments support web search for request")
    return final_deployments


# Credential params that only one provider family reads, paired with the providers
# that read them. A deployment carrying them while resolving elsewhere is almost
# always a missing route prefix: `model: claude-sonnet-5` with `aws_region_name`
# set resolves to the first-party Anthropic API, silently ignores the AWS
# credentials, and 401s at request time.
_AWS_PROVIDERS: Final = frozenset(
    provider.value for provider in LlmProviders if provider.value.startswith(("bedrock", "sagemaker"))
)
_VERTEX_PROVIDERS: Final = frozenset(
    provider.value for provider in LlmProviders if provider.value.startswith("vertex_ai")
)
_GOOGLE_CREDENTIAL_PROVIDERS: Final = _VERTEX_PROVIDERS | {LlmProviders.ANTHROPIC_GOOGLE_CLOUD.value}

PROVIDER_SCOPED_CREDENTIAL_PARAMS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "aws_access_key_id": _AWS_PROVIDERS,
        "aws_profile_name": _AWS_PROVIDERS,
        "aws_region_name": _AWS_PROVIDERS,
        "aws_role_name": _AWS_PROVIDERS,
        "aws_secret_access_key": _AWS_PROVIDERS,
        "aws_session_name": _AWS_PROVIDERS,
        "aws_session_token": _AWS_PROVIDERS,
        "aws_web_identity_token": _AWS_PROVIDERS,
        "vertex_credentials": _GOOGLE_CREDENTIAL_PROVIDERS,
        "vertex_location": _VERTEX_PROVIDERS,
        "vertex_project": _GOOGLE_CREDENTIAL_PROVIDERS,
    }
)


def provider_for_generic_call(litellm_params: Mapping[str, object]) -> str | None:
    """
    The provider the router hands a deployment's generic SDK call, or None when it cannot be resolved.

    A model that carries its own provider prefix keeps that prefix even where get_llm_provider
    would resolve it to a sibling provider (azure_ai/<openai model> on an Azure OpenAI host
    resolves to azure): the SDK call still receives the prefixed model, and an explicit provider
    that contradicts the prefix makes get_llm_provider re-prefix it into a deployment name that
    does not exist upstream.
    """
    declared: Final = litellm_params.get("custom_llm_provider")
    if isinstance(declared, str) and declared:
        return declared
    model: Final = litellm_params.get("model")
    if not isinstance(model, str) or not model:
        return None
    prefix: Final = model.split("/", 1)[0]
    if "/" in model and prefix in litellm.provider_list:
        return prefix
    try:
        _, inferred, _, _ = get_llm_provider(model=model)
    except BadRequestError:
        return None
    return inferred


PROVIDER_SPECIFIC_CAPABILITY_FIELDS: Final = frozenset(ProviderSpecificModelInfo.__annotations__)


_LITELLM_PARAMS_ADAPTER: Final = TypeAdapter(Mapping[str, object])


def deployment_model_id_pin(deployment_litellm_params: Mapping[str, object]) -> object | None:
    clientside_params: Final = deployment_litellm_params.get("configurable_clientside_auth_params")
    if isinstance(clientside_params, list | tuple) and "model_id" in clientside_params:
        return None
    own_model_id: Final = deployment_litellm_params.get("model_id")
    if own_model_id is not None:
        return own_model_id
    return deployment_inference_component(deployment_litellm_params)


def is_model_capability_field(name: str) -> bool:
    return name in PROVIDER_SPECIFIC_CAPABILITY_FIELDS or (
        name.startswith("supports_") and name in GetModelCostMap.loaded_model_cost_map_fields()
    )


def without_model_capability_flags(deployment: Deployment) -> Deployment:
    flags: Final = frozenset(
        key for key in (deployment.litellm_params.model_extra or {}) if is_model_capability_field(key)
    )
    if not flags:
        return deployment
    declared_params: Final = _LITELLM_PARAMS_ADAPTER.validate_python(deployment.litellm_params.model_dump())
    served_params: Final = {key: value for key, value in declared_params.items() if key not in flags}
    return deployment.model_copy(update={"litellm_params": LiteLLM_Params.model_validate(served_params)})


def warn_on_ignored_model_capability_flags(model_name: str, litellm_params: Mapping[str, object]) -> str | None:
    flags: Final = sorted(
        key for key, value in litellm_params.items() if value is not None and is_model_capability_field(key)
    )
    if not flags:
        return None
    warning: Final = (
        f"Deployment '{model_name}' sets {flags} under litellm_params, where litellm ignores them and never "
        "sends them to the provider. Move them under model_info for litellm to use them."
    )
    verbose_router_logger.warning(warning)
    return warning


def warn_on_ignored_nested_model_info(model_name: str, litellm_params: Mapping[str, object]) -> str | None:
    nested: Final = as_str_mapping(litellm_params.get("model_info"))
    if not nested:
        return None
    warning: Final = (
        f"Deployment '{model_name}' sets model_info under litellm_params, where litellm ignores its {sorted(map(str, nested))}. "
        "Move model_info out of litellm_params, to the same level as model_name, for litellm to use it."
    )
    verbose_router_logger.warning(warning)
    return warning


_PROMPT_CACHE_TTL_FLAG: Final = "bedrock_supports_prompt_cache_ttl"
_ONE_HOUR_CACHE_WRITE_PRICE: Final = "cache_creation_input_token_cost_above_1hr"


@dataclass(frozen=True, slots=True)
class _BedrockPromptCacheTtlRoute:
    name: str
    custom_llm_provider: str
    model_info: Mapping[str, object]
    resolved_model: str
    base_model: str | None
    priced_models: tuple[str, ...]


def _bedrock_prompt_cache_ttl_route(deployment: Deployment) -> _BedrockPromptCacheTtlRoute | None:
    from litellm.llms.bedrock.common_utils import BEDROCK_PROMPT_CACHE_TTL_PROVIDERS, strip_bedrock_routing_prefix
    from litellm.llms.bedrock_mantle.common_utils import split_mantle_region_prefix

    litellm_params: Final = _LITELLM_PARAMS_ADAPTER.validate_python(
        deployment.litellm_params.model_dump(exclude_none=True)
    )
    custom_llm_provider: Final = provider_for_generic_call(litellm_params)
    if custom_llm_provider not in BEDROCK_PROMPT_CACHE_TTL_PROVIDERS:
        return None
    model: Final = deployment.litellm_params.model
    if "*" in model:
        return None
    model_info: Final = _LITELLM_PARAMS_ADAPTER.validate_python(deployment.model_info.model_dump(exclude_none=True))
    base_models: Final = tuple(
        base_model
        for base_model in (litellm_params.get("base_model"), model_info.get("base_model"))
        if isinstance(base_model, str) and base_model
    )
    on_mantle: Final = custom_llm_provider == LlmProviders.BEDROCK_MANTLE.value
    resolved_model: Final = (
        split_mantle_region_prefix(model.removeprefix(f"{custom_llm_provider}/"))[1]
        if on_mantle
        else strip_bedrock_routing_prefix(model)
    )
    mantle_rows: Final = (f"{custom_llm_provider}/{resolved_model}", resolved_model) if on_mantle else ()
    return _BedrockPromptCacheTtlRoute(
        name=deployment.model_info.team_public_model_name or deployment.model_name,
        custom_llm_provider=custom_llm_provider,
        model_info=model_info,
        resolved_model=resolved_model,
        base_model=next(iter(base_models), None),
        priced_models=(
            f"{custom_llm_provider}/{model.removeprefix(f'{custom_llm_provider}/')}",
            *mantle_rows,
            *map(strip_bedrock_routing_prefix, base_models),
        ),
    )


def _prices_one_hour_cache_write(deployment: Deployment) -> bool:
    return (
        deployment.model_info.get(_ONE_HOUR_CACHE_WRITE_PRICE) is not None
        or deployment.litellm_params.cache_creation_input_token_cost_above_1hr is not None
    )


def warn_on_unpriced_bedrock_prompt_cache_ttl(deployment: Deployment) -> str | None:
    from litellm.llms.bedrock.common_utils import bedrock_one_hour_cache_write_priced

    if deployment.model_info.get(_PROMPT_CACHE_TTL_FLAG) is not True or _prices_one_hour_cache_write(deployment):
        return None
    route: Final = _bedrock_prompt_cache_ttl_route(deployment)
    if route is None or bedrock_one_hour_cache_write_priced(route.priced_models):
        return None
    warning: Final = (
        f"Deployment '{route.name}' sets bedrock_supports_prompt_cache_ttl but has no 1-hour cache write price, so "
        "litellm estimates what its 1-hour cache writes cost. Set cache_creation_input_token_cost_above_1hr in its "
        "model_info to bill them at the 1-hour rate you pay."
    )
    verbose_router_logger.warning(warning)
    return warning


def warn_on_unflagged_bedrock_prompt_cache_ttl_price(deployment: Deployment) -> str | None:
    from litellm.llms.bedrock.common_utils import (
        bedrock_route_keeps_prompt_cache_ttl,
        declared_bedrock_prompt_cache_ttl,
    )

    if not _prices_one_hour_cache_write(deployment):
        return None
    route: Final = _bedrock_prompt_cache_ttl_route(deployment)
    if (
        route is None
        or declared_bedrock_prompt_cache_ttl(route.model_info) is not None
        or bedrock_route_keeps_prompt_cache_ttl(
            route.custom_llm_provider, route.resolved_model, route.base_model, route.model_info
        )
    ):
        return None
    warning: Final = (
        f"Deployment '{route.name}' prices 1-hour cache writes, but litellm will drop the caller's cache ttl on "
        "/v1/messages and Converse calls because its model is not known to accept one. Set "
        "bedrock_supports_prompt_cache_ttl: true in its model_info if the model takes a ttl."
    )
    verbose_router_logger.warning(warning)
    return warning


def warn_on_non_bool_bedrock_prompt_cache_ttl(deployment: Deployment) -> str | None:
    flag: Final = deployment.model_info.get(_PROMPT_CACHE_TTL_FLAG)
    if flag is None or isinstance(flag, bool):
        return None
    route: Final = _bedrock_prompt_cache_ttl_route(deployment)
    if route is None:
        return None
    warning: Final = (
        f"Deployment '{route.name}' sets bedrock_supports_prompt_cache_ttl to {flag!r} in its model_info, which "
        "litellm ignores. Set it to true or false."
    )
    verbose_router_logger.warning(warning)
    return warning


def warn_on_provider_credential_mismatch(model_name: str, litellm_params: Mapping[str, object]) -> str | None:
    """
    Warn when a deployment carries one provider's credentials but resolves to another.

    Returns the warning text (for tests), or None when the deployment is consistent
    or its provider cannot be resolved. Never raises: a deployment litellm cannot
    classify is left alone rather than blocking router startup.

    Only inline credential params are examined. A deployment that sources them
    through ``litellm_credential_name`` resolves them after registration, so it
    carries none of these keys here and is left alone rather than warned about
    on incomplete information.
    """
    model: Final = litellm_params.get("model")
    if not isinstance(model, str) or not model:
        return None
    scoped: Final = tuple(param for param in PROVIDER_SCOPED_CREDENTIAL_PARAMS if litellm_params.get(param) is not None)
    if not scoped:
        return None
    custom_llm_provider: Final = litellm_params.get("custom_llm_provider")
    try:
        _, resolved_provider, _, _ = get_llm_provider(
            model=model,
            custom_llm_provider=custom_llm_provider if isinstance(custom_llm_provider, str) else None,
        )
    except BadRequestError:
        return None
    mismatched: Final = sorted(
        param for param in scoped if resolved_provider not in PROVIDER_SCOPED_CREDENTIAL_PARAMS[param]
    )
    if not mismatched:
        return None
    expected: Final = sorted(
        {provider for param in mismatched for provider in PROVIDER_SCOPED_CREDENTIAL_PARAMS[param]}
    )
    family_prefix: Final = min(expected, key=lambda provider: (len(provider), provider))
    warning: Final = (
        f"Deployment '{model_name}' sets {mismatched} but 'model={model}' resolves to provider "
        f"'{resolved_provider}', which ignores them. Those params are read by {expected}, so this is "
        f"usually a missing route prefix (e.g. '{family_prefix}/{model}'); as written the request goes to "
        f"'{resolved_provider}' and will fail on that provider's credentials."
    )
    verbose_router_logger.warning(warning)
    return warning


def _owner_team(deployment: Mapping[str, object]) -> object:
    """The team a deployment belongs to (``model_info.team_id``), or None."""
    model_info: Final = as_str_mapping(deployment.get("model_info"))
    return model_info.get("team_id") if model_info is not None else None
