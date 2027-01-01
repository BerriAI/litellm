# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportMissingParameterType=false, reportAny=false, reportExplicitAny=false, reportMissingTypeArgument=false, reportAttributeAccessIssue=false, reportTypedDictNotRequiredAccess=false
# (ported from the Python router core as it is written there, over untyped litellm helpers)
"""
``HostModelInfo``: model info, group info, usage reads and response headers for the Rust core's
host registry.

router-core holds the rules: a deployment's model info (``get_router_model_info``,
``get_deployment_model_info``: ``router-core/src/model_info.rs``), a model group's info and the
configured-value reads (``_set_model_group_info``, ``get_model_listing_info``, the configured token
limits, mode, display name and service tiers: ``router-core/src/group_info.rs``); the usage
counters' keys are the ``router_usage`` store's. What lives in this process is answered here as a
query asks for it, at query time: the cost map (``get_model_info``, ``litellm.model_cost``),
provider resolution, the wildcard pattern routes, what the background refresh discovered, and a
group deployment's validated params, supported params, endpoints, fast mode and reasoning efforts,
and its model info as ``ModelGroupInfo`` validates each field.
``ModelGroupInfo`` is built here from the group's first deployment (its validation is the model's)
and takes what router-core's merge assigned.

Still the Python router core's rules here: the model group alias a group-info query resolves
first (the alias map is the registry's live Python objects), the cache of discovered limits, the
configured ``max_input_tokens`` read (a value echoed from the loaded cost map is skipped), and the
response headers.
"""

import builtins
import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from functools import cache, lru_cache, partial
from itertools import groupby
from operator import itemgetter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Union, cast  # noqa: TID251  # the core's own signatures, ported unchanged

from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import overload

import litellm
from litellm._logging import verbose_router_logger
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.cost.shared.model_resolution import (
    cost_map_entry_prices_anything,
    provider_base_model_key,
    raw_cost_map_entry,
    unpriced_bedrock_arn,
)
from litellm.cost.shared.rate_keys import without_cache_thresholds_the_entry_replaces
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    apply_quality_router_decision_headers,
    apply_remaining_usage_headers,
    apply_response_model_id,
    complexity_router_decision_headers,
    ensure_response_additional_headers,
    prepare_response_for_header_attachment,
)
from litellm.litellm_core_utils.batch_utils import deployment_supported_endpoints
from litellm.litellm_core_utils.core_helpers import as_str_mapping, coerce_token_limit, json_type_description, without
from litellm.litellm_core_utils.get_llm_provider_logic import declared_provider
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.litellm_core_utils.litellm_logging import resolve_vertex_location_for_cost
from litellm.litellm_core_utils.reasoning_effort_capability import (
    deployment_is_catalog_mapped,
    intersect_supported_reasoning_efforts,
    resolve_supported_reasoning_efforts,
)
from litellm.litellm_core_utils.routing_common_utils import team_may_use_deployment
from litellm.llms.anthropic.common_utils import AnthropicModelInfo
from litellm.redis.stores.router_usage import RouterUsage, UsageCounter
from litellm.router_python_host import python_host
from litellm.router_utils.model_group_pricing import deployment_pricing
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import build_io_token_rate_limit_headers
from litellm.router_utils.router_callbacks.track_deployment_metrics import find_deployment_metadata
from litellm.types.router import (
    Deployment,
    DeploymentModelListingInfo,
    DeploymentPricing,
    DeploymentTypedDict,
    DiscoveredDeploymentModelInfo,
    LiteLLM_Params,
    ModelGroupInfo,
    codex_priority_value,
)
from litellm.types.utils import COST_MAP_LOOKUP_KEY, ModelInfo, echoed_cost_map_fields
from litellm.types.utils import ModelInfo as ModelMapInfo
from litellm.utils import (
    catalog_with_runtime_registrations,
    derived_max_tokens,
    get_utc_datetime,
    is_generalized_model_info,
    numeric_limits,
)

if TYPE_CHECKING:
    from litellm.router_rust.surface.registry import GroupCounters
    from litellm.rust_bridge._rust import (
        RouterCall,
        RouterCoreHandle,
        _ModelInfoSteps,  # pyright: ignore[reportPrivateUsage]  # the stub's step shapes
    )

_MODEL_INFO_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_LITELLM_PARAMS_ADAPTER: Final = TypeAdapter(Mapping[str, object])

# The key router-core's merge reads as an opaque value (``router-core/src/model_info.rs``).
_OPAQUE_KEY: Final = "__litellm_python_value__"


class _Wire:
    """Values as router-core's model-info merge reads them: plain JSON, with what JSON cannot spell
    (a datetime, a tuple, a non-finite float) passed as an opaque token the merge moves between
    layers without reading, and restored to the same object on the way back."""

    def __init__(self) -> None:
        self._values: Final[list[object]] = []  # mutable-ok: the tokens of one query

    def to_wire(self, value: object) -> object:
        if value is None or isinstance(value, (bool, str)):
            return value
        if isinstance(value, int):
            return value if -(2**63) <= value < 2**64 else self._token(value)
        if isinstance(value, float):
            return value if math.isfinite(value) else self._token(value)
        if isinstance(value, list):
            return [self.to_wire(item) for item in value]
        if isinstance(value, dict) and all(isinstance(key, str) for key in value):
            return {str(key): self.to_wire(item) for key, item in value.items()}
        return self._token(value)

    def from_wire(self, value: object) -> object:
        if isinstance(value, dict):
            if len(value) == 1 and _OPAQUE_KEY in value:
                return self._values[int(value[_OPAQUE_KEY])]
            return {str(key): self.from_wire(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.from_wire(item) for item in value]
        return value

    def _token(self, value: object) -> Mapping[str, int]:
        self._values.append(value)
        return {_OPAQUE_KEY: len(self._values) - 1}


def _drive_model_info(
    call: "RouterCall[_ModelInfoSteps]", answer: Callable[[Mapping[str, object]], object]
) -> Mapping[str, object]:
    """Drive one model-info merge to its end, answering each lookup with ``answer``. A lookup that
    raises raises out of the query, as it raised in the Python router."""
    outcome: object = None  # rebind-ok: each lookup's answer
    while True:
        step = call.next(outcome)
        if step["kind"] == "done":
            return step
        if step["kind"] == "failed":
            if str(step.get("error_kind")) == "model_info":
                exception: object = getattr(builtins, str(step.get("error_exception")), ValueError)
                raise (exception if isinstance(exception, type) else ValueError)(step.get("error_detail"))
            raise RuntimeError(f"router-core ({step.get('error_kind')}): {step.get('error')}")
        outcome = answer(step)


def _without_unpriced_bedrock_base_model(entry: object) -> object:
    mapping: Final = as_str_mapping(entry)
    base_model: Final = mapping.get("base_model") if mapping is not None else None
    if mapping is None or not isinstance(base_model, str) or not unpriced_bedrock_arn(base_model):
        return entry
    return without(mapping, "base_model")


_FIELDS_ROUTER_CORE_SETS_IN_THE_SEED: Final = frozenset(
    {"supported_endpoints", "supported_reasoning_efforts", "supports_fast_mode", "supports_continuation"}
)
_NORMALIZED_FIELDS: Final = frozenset(ModelGroupInfo.model_fields) - _FIELDS_ROUTER_CORE_SETS_IN_THE_SEED


@cache
def _group_field_adapter(field: str) -> TypeAdapter[object]:
    return TypeAdapter(ModelGroupInfo.model_fields[field].annotation)


def _wire_form(value: object) -> object:
    return list(value) if isinstance(value, tuple) else value


def _finite(value: object) -> bool:
    return not isinstance(value, float) or math.isfinite(value)


def _reads_a_number(field: str) -> bool:
    if ModelGroupInfo.model_fields[field].annotation is bool:
        return False
    try:
        _group_field_adapter(field).validate_python(0)
    except ValidationError:
        return False
    return True


_NUMBER_FIELDS: Final = frozenset(field for field in ModelGroupInfo.model_fields if _reads_a_number(field))


def _finite_number_in_number_field(field: str, value: object) -> bool:
    return field in _NUMBER_FIELDS and isinstance(value, int | float) and _finite(value)


def _merges_as_given(field: str, value: object) -> bool:
    """Whether router-core merges ``value`` as given from any deployment but the group's first, which alone is
    validated as ``ModelGroupInfo``: it turns a flag on only for ``True``, and adds or compares any finite number."""
    return ModelGroupInfo.model_fields[field].annotation is bool or _finite_number_in_number_field(field, value)


def _already_readable(model_info: Mapping[str, object]) -> bool:
    """Whether every ``ModelGroupInfo`` field of ``model_info`` already holds the value its validation gives,
    checked in one validator call so a clean deployment costs no per-field work."""
    given: Final = {field: model_info[field] for field in _NORMALIZED_FIELDS if model_info.get(field) is not None}
    if not given:
        return True
    try:
        validated: Final = ModelGroupInfo.model_validate({"model_group": "", "providers": [], **given})
    except ValidationError:
        return False
    readable: Final = {field: _wire_form(getattr(validated, field)) for field in given}
    return readable == given and all(_finite(value) for value in readable.values())


@dataclasses.dataclass(frozen=True, slots=True)
class _Readable:
    value: object


def _as_group_field(field: str, value: object) -> _Readable | None:
    """``value`` as ``ModelGroupInfo`` validates ``field``, or ``None`` when it cannot or the number it gives is
    not finite, which JSON cannot carry. A boolean the validation accepts, and any value it leaves equal, is kept
    as given, so a value that was already valid reaches router-core as it does without this step."""
    try:
        validated: Final = _group_field_adapter(field).validate_python(value)
    except ValidationError:
        return None
    if not _finite(validated):
        return None
    readable: Final = _wire_form(validated)
    as_given: Final = readable == value or ModelGroupInfo.model_fields[field].annotation is bool
    return _Readable(value if as_given else readable)


@lru_cache(maxsize=4096)
def _warn_ignored_model_info(model_group: str, field: str, value_type: str, outcome: str) -> None:
    verbose_router_logger.warning(
        "A deployment of %s reads %s for model_info.%s from its model_info or its cost map row, which the model "
        "group cannot read, so it %s",
        "".join(character for character in model_group if character.isprintable()),
        value_type,
        field,
        outcome,
    )


def _configured_field(field: str, value: object) -> tuple[str, object] | None:
    if value is None or field not in _NORMALIZED_FIELDS or _merges_as_given(field, value):
        return field, value
    readable: Final = _as_group_field(field, value)
    return None if readable is None else (field, readable.value)


def _with_model_info_the_group_reads(deployment: Mapping[str, object]) -> Mapping[str, object]:
    """A stored deployment as router-core reads its usage limits and mode, with each ``ModelGroupInfo`` field of
    its ``model_info`` validated and one that does not validate left out, as if it were not set. A value
    router-core merges as given, like a decimal ``tpm`` it adds to the group's total, is kept."""
    configured: Final = as_str_mapping(deployment.get("model_info")) or {}
    if _already_readable(configured):
        return deployment
    readable: Final = (_configured_field(field, value) for field, value in configured.items())
    return {**deployment, "model_info": dict(entry for entry in readable if entry is not None)}


def _merged_field(
    model_group: str,
    field: str,
    value: object,
    unset: Callable[[str], tuple[_Readable | None, str]],
    seeds_group: bool,
) -> tuple[str, object] | None:
    if value is None or field not in _NORMALIZED_FIELDS:
        return field, value
    if not seeds_group and _merges_as_given(field, value):
        return field, value
    readable: Final = _as_group_field(field, value)
    if readable is not None:
        return field, readable.value
    if _finite_number_in_number_field(field, value):
        return None
    replacement, outcome = unset(field)
    _warn_ignored_model_info(
        model_group, field, json_type_description(value), "leaves it unset" if replacement is None else outcome
    )
    return None if replacement is None else (field, replacement.value)


def _configured_model_info(deployment: Mapping[str, object]) -> Mapping[str, object]:
    return _MODEL_INFO_ADAPTER.validate_python(deployment.get("model_info") or {})


def _configured_deployment_id(deployment: Mapping[str, object]) -> str | None:
    deployment_id: Final = _configured_model_info(deployment).get("id")
    return deployment_id if isinstance(deployment_id, str) else None


def _provider_base_model_row(deployment: Mapping[str, object]) -> Mapping[str, str]:
    base_model: Final = _configured_model_info(deployment).get("base_model")
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    key: Final = provider_base_model_key(base_model, params.get("model"), params.get("custom_llm_provider"))
    return {base_model: key} if isinstance(base_model, str) and key is not None else {}


def _declared_provider(deployment: Mapping[str, object]) -> str | None:
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    model: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    return declared_provider(model if isinstance(model, str) else None, provider if isinstance(provider, str) else None)


def _bare_model(deployment: Mapping[str, object], *, reads_params_base_model: bool) -> str | None:
    """The unprefixed cost map row a deployment reads: its `base_model`, else its model without the provider
    when the deployment declares no provider or that bare row is its provider's own"""
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    base_model: Final = _configured_model_info(deployment).get("base_model") or (
        params.get("base_model") if reads_params_base_model else None
    )
    if isinstance(base_model, str):
        return base_model
    model: Final = params.get("model")
    if not isinstance(model, str):
        return None
    bare: Final = model.partition("/")[2] or model
    provider: Final = _declared_provider(deployment)
    return bare if provider is None or (raw_cost_map_entry(bare) or {}).get("litellm_provider") == provider else None


def _provider_base_model_rows(
    deployments: Sequence[Mapping[str, object]], *, reads_params_base_model: bool
) -> tuple[Mapping[str, str], ...]:
    """Each deployment's provider row, dropped where another provider's deployment in the group names the
    same bare model: the group reports one answer for both, and only the bare row describes them both.
    Only the model listing reads a `base_model` set in `litellm_params`, so only it matches on one"""
    rows: Final = tuple(_provider_base_model_row(deployment) for deployment in deployments)
    if not any(rows):
        return rows
    providers: Final = [_declared_provider(deployment) for deployment in deployments]
    named: Final = sorted(
        (
            (model, provider)
            for model, provider in zip(
                (_bare_model(d, reads_params_base_model=reads_params_base_model) for d in deployments),
                providers,
                strict=True,
            )
            if model is not None
        ),
        key=itemgetter(0),
    )
    naming: Final = {
        model: frozenset(provider for _, provider in group) for model, group in groupby(named, key=itemgetter(0))
    }
    return tuple(
        {} if any(naming.get(model, frozenset()) - {provider} for model in row) else row
        for row, provider in zip(rows, providers, strict=True)
    )


def _priced_under_its_provider(
    deployment: Mapping[str, object], provider_row: Mapping[str, str]
) -> Mapping[str, object]:
    model_info: Final = numeric_limits(_configured_model_info(deployment))
    base_model: Final = {"base_model": provider_row[str(model_info["base_model"])]} if provider_row else {}
    return {**deployment, "model_info": {**model_info, **base_model}}


def _without_unreadable_mode(entry: object) -> object:
    mapping: Final = as_str_mapping(entry)
    return entry if mapping is None or not _has_unreadable_mode(mapping) else without(mapping, "mode")


def _without_cache_thresholds_the_entry_replaces(info: object, own_entry: object) -> object:
    merged: Final = as_str_mapping(info)
    entry: Final = as_str_mapping(own_entry)
    # The cost calculator bills from the backend model's row when the entry sets no token or per-unit rate it can
    # price a call with, so the long-context cache rates it will charge stay in the info a budget is checked against.
    if merged is None or entry is None or not cost_map_entry_prices_anything(entry):
        return info
    return without_cache_thresholds_the_entry_replaces(merged, entry)


def _with_unreadable_mode_unset(row: object) -> object:
    mapping: Final = as_str_mapping(row)
    return row if mapping is None or not _has_unreadable_mode(mapping) else {**mapping, "mode": None}


def _has_unreadable_mode(model_info: Mapping[str, object]) -> bool:
    mode: Final = model_info.get("mode")
    return mode is not None and not isinstance(mode, str)


def _widest_limit(model_infos: Sequence[Mapping[str, object]], field: str) -> int | None:
    limits: Final = tuple(
        limit
        for limit in (coerce_token_limit(model_info.get(field)) for model_info in model_infos)
        if limit is not None
    )
    return max(limits) if limits else None


def _endpoint_list(endpoints: object) -> tuple[str, ...] | None:
    if not isinstance(endpoints, (list, tuple)):
        return None
    return tuple(
        endpoint
        for endpoint in cast("Sequence[object]", endpoints)  # cast-ok: isinstance leaves the item type unknown
        if isinstance(endpoint, str)
    )


def _operator_max_input_tokens(deployment: Mapping[str, object]) -> int | None:
    """``_operator_max_input_tokens``: the deployment's own limit, skipping one a saved
    ``/model/info`` response copied from the cost map."""
    model_info: Final = _configured_model_info(deployment)
    catalog_key: Final = model_info.get(COST_MAP_LOOKUP_KEY)
    catalog_entry: Final = (
        GetModelCostMap.loaded_model_cost_map().get(catalog_key) if isinstance(catalog_key, str) else None
    )
    if catalog_entry is not None and "max_input_tokens" in echoed_cost_map_fields(model_info, catalog_entry):
        return None
    return coerce_token_limit(model_info.get("max_input_tokens"))


def _operator_codex_priority(deployment: Mapping[str, object]) -> int | None:
    return codex_priority_value(_configured_model_info(deployment).get("codex_priority"))


# The ModelGroupInfo fields router-core's group merge compares against, as the model validated them.
_GROUP_COMPARED_FIELDS: Final = frozenset(
    {
        "providers",
        "max_input_tokens",
        "max_output_tokens",
        "input_cost_per_token",
        "output_cost_per_token",
        "supports_fast_mode",
        "supported_endpoints",
        "supported_reasoning_efforts",
    }
)
# The ModelGroupInfo fields the Python router assigns tuples to.
_GROUP_TUPLE_FIELDS: Final = frozenset({"supported_endpoints", "supported_reasoning_efforts"})


def _group_field(field: str, value: object) -> object:
    """A merged group field as the Python router assigns it: a tuple field takes the list as a tuple."""
    if field in _GROUP_TUPLE_FIELDS and isinstance(value, list):
        return tuple(cast(list[object], value))  # cast-ok: the merge's list
    return value


@dataclasses.dataclass
class _GroupBuild:
    """One group-info merge as the host answers it: the deployments it reads, each one's validated
    params once its first lookup builds them, and the group built from the first deployment."""

    model_group: str
    model_list: "Sequence[dict[str, Any]]"  # mutable-ok: the stored entries, read only
    team_id: str | None
    provider_base_model_rows: Sequence[Mapping[str, str]]
    # Filled as the lookups arrive.
    params: dict[int, LiteLLM_Params] = dataclasses.field(default_factory=dict)  # mutable-ok: see above
    info: ModelGroupInfo | None = None
    pricing: tuple[DeploymentPricing, ...] = ()


def _usage_total(values: Sequence[object]) -> int | None:
    counts: Final = tuple(value for value in values if isinstance(value, int))
    return sum(counts) if counts else None


def _usage_totals(values: Sequence[object], tpm_count: int) -> tuple[int | None, int | None]:
    """The group's (tpm, rpm): each counter Redis or memory holds, summed; none held is ``None``."""
    return _usage_total(values[:tpm_count]), _usage_total(values[tpm_count:])


def _limits_io(info: ModelGroupInfo | None) -> bool:
    return info is not None and (info.itpm is not None or info.otpm is not None)


def _limits_usage(info: ModelGroupInfo | None) -> bool:
    return info is not None and (info.tpm is not None or info.rpm is not None)


def _remaining_usage(
    info: ModelGroupInfo | None,
    io_usage: tuple[int | None, int | None] | None,
    usage: tuple[int | None, int | None] | None,
) -> dict[str, int]:  # mutable-ok: the headers the caller adds to
    """The remaining-limit headers of a group. ITPM/OTPM groups emit input/output token headers, but they may
    also set tpm/rpm, so both sets are built: clients and prometheus gauges that read the standard headers
    still get data."""
    io_headers: Final = (
        {}
        if info is None or io_usage is None
        else build_io_token_rate_limit_headers(
            itpm_limit=info.itpm, otpm_limit=info.otpm, current_itpm=io_usage[0], current_otpm=io_usage[1]
        )
    )
    current_tpm, current_rpm = usage or (None, None)
    tpm_limit: Final = None if info is None else info.tpm
    rpm_limit: Final = None if info is None else info.rpm
    tpm_headers: Final = (
        {}
        if tpm_limit is None
        else {"x-ratelimit-remaining-tokens": tpm_limit - (current_tpm or 0), "x-ratelimit-limit-tokens": tpm_limit}
    )
    rpm_headers: Final = (
        {}
        if rpm_limit is None
        else {
            "x-ratelimit-remaining-requests": rpm_limit - (current_rpm or 0),
            "x-ratelimit-limit-requests": rpm_limit,
        }
    )
    return {**io_headers, **tpm_headers, **rpm_headers}


class HostModelInfo:
    """Mixed into ``HostRegistry``, which holds the model list, the indexes and the host."""

    _core_usage_store: RouterUsage
    _has_wildcard_catalog: bool
    _group_counters_cache: dict[str, "GroupCounters"]  # mutable-ok: by model group
    _deployment_catalog_keys: dict[tuple[str, str], str | None]  # mutable-ok: by deployment id and model

    def _live_handle(self) -> "RouterCoreHandle | None": ...  # the registry's: the handle ``RustCore`` set

    def _group_members(self, model_group: str) -> tuple[tuple[object, object], ...] | None: ...  # the registry's

    def _core_handle(self) -> "RouterCoreHandle":
        handle: Final = self._live_handle()
        if handle is None:
            raise RuntimeError("the host registry reads model info through its Rust core")
        return handle

    def _core_get_model_list_of_routed_group(
        self, model_group: str, team_id: str | None = None
    ) -> list:  # mutable-ok: a fresh list, as the core returns it
        if team_id is not None and self._team_deployments_named(team_id, model_group):
            return self._core_get_all_deployments(model_name=model_group, team_id=team_id)
        named: Final = [
            *self._core_get_all_deployments(model_name=model_group),
            *self._core_get_model_list_from_routing_groups(model_name=model_group),
        ]
        return named or self._get_wildcard_deployments(model_name=model_group)

    def _get_wildcard_deployments(
        self, model_name: str, team_id: str | None = None
    ) -> list[dict[str, object]]:  # mutable-ok: a fresh list
        """The deployments a wildcard pattern routes ``model_name`` to, renamed to it (the routing
        runs in router-core, through the registry's pattern router views)."""
        team_router: Final = self._core_team_pattern_routers.get(team_id) if team_id is not None else None
        matches: Final = [
            *self._core_pattern_router.get_deployments_by_pattern(model=model_name),
            *(team_router.get_deployments_by_pattern(model=model_name) if team_router is not None else ()),
        ]
        return [{**DeploymentTypedDict(**m), "model_name": model_name} for m in matches]  # pyright: ignore[reportCallIssue]  # a stored entry

    def _core_get_model_group_info(
        self, model_group: str, *, include_hidden: bool = False, team_id: str | None = None
    ) -> ModelGroupInfo | None:
        """
        For a given model group name, return the combined model info

        Returns:
        - ModelGroupInfo if able to construct a model group
        - None if error constructing model group info or hidden model group (unless include_hidden)
        """
        ## Check if model group alias
        if model_group in self._core_model_group_alias:
            item: Final = self._core_model_group_alias[model_group]
            if isinstance(item, str):
                _router_model_group = item  # rebind-ok: ported from the Python core unchanged
            elif isinstance(item, dict):
                if item["hidden"] is True and not include_hidden:
                    return None
                else:
                    _router_model_group = item["model"]  # rebind-ok: ported from the Python core unchanged
            else:
                return None

            return self._set_model_group_info(
                model_group=_router_model_group,
                user_facing_model_group_name=model_group,
                team_id=team_id,
            )

        ## Check if actual model
        return self._set_model_group_info(
            model_group=model_group, user_facing_model_group_name=model_group, team_id=team_id
        )

    def _set_model_group_info(
        self, model_group: str, user_facing_model_group_name: str, team_id: str | None = None
    ) -> ModelGroupInfo | None:
        """
        For a given model group name, return the combined model info

        Returns:
        - ModelGroupInfo if able to construct a model group
        - None if error constructing model group info

        router-core merges the group (``router-core/src/group_info.rs``); this picks its
        deployments, answers what needs this process (validated params, model info, provider,
        capabilities), builds ``ModelGroupInfo`` from the first deployment and sets what the merge
        assigned on it.
        """
        serves_team_deployments: Final = team_id is not None and bool(
            self._team_deployments_named(team_id, model_group)
        )
        model_list: Final = self._core_get_model_list_of_routed_group(model_group, team_id)
        description: Final[str | None] = next(
            (d for d in (_configured_model_info(m).get("description") for m in model_list) if isinstance(d, str)),
            None,
        )
        # The wildcard check is asked only for a deployment that is not the group's by name.
        pattern_routes: Final = (
            not serves_team_deployments
            and any("model_name" in m and m["model_name"] != model_group for m in model_list)
            and self._core_pattern_router.route(model_group) is not None
        )
        wire: Final = _Wire()
        group: Final = _GroupBuild(
            model_group=model_group,
            model_list=model_list,
            team_id=team_id,
            provider_base_model_rows=_provider_base_model_rows(model_list, reads_params_base_model=False),
        )
        call: Final = self._core_handle().model_group_info(
            {
                "model_group": model_group,
                "user_facing_model_group_name": user_facing_model_group_name,
                "serves_team_deployments": serves_team_deployments,
                "pattern_routes": pattern_routes,
                "description": description,
                "deployments": [wire.to_wire(_with_model_info_the_group_reads(model)) for model in model_list],
            }
        )
        done: Final = _drive_model_info(call, partial(self._answer_group_lookup, group=group, wire=wire))
        answer: Final = as_str_mapping(done["value"])
        if answer is None or group.info is None:
            return None
        for field, value in (as_str_mapping(answer["assignments"]) or {}).items():
            setattr(group.info, field, _group_field(field, wire.from_wire(value)))
        group.info.deployment_pricing = group.pricing
        return group.info

    def _answer_group_lookup(self, step: Mapping[str, object], group: "_GroupBuild", wire: "_Wire") -> object:
        """One lookup of a group-info merge: a deployment's facts, or the group's first entry."""
        match step["lookup"]:
            case "group_params":
                index: Final = int(str(step["index"]))
                litellm_params: Final = LiteLLM_Params(**group.model_list[index]["litellm_params"])
                group.params[index] = litellm_params  # rebind-ok: the merge's state, which each lookup advances
                return {
                    "model": litellm_params.model,
                    "configurable_clientside_auth_params": wire.to_wire(
                        litellm_params.configurable_clientside_auth_params
                    ),
                }
            case "group_deployment":
                return self._group_deployment(group, int(str(step["index"])), wire)
            case "group_capabilities":
                deployment: Final = group.model_list[int(str(step["index"]))]
                merged_info: Final[object] = wire.from_wire(step["model_info"])
                model_info: Final = cast(Mapping[str, object], merged_info)  # cast-ok: the merged model info
                litellm_model: Final = str(step["litellm_model"])
                llm_provider: Final = str(step["llm_provider"])
                efforts: Final = resolve_supported_reasoning_efforts(
                    model_info, deployment_is_mapped=step["mapped"] is True
                )
                pricing: Final = deployment_pricing(
                    llm_provider,
                    _configured_deployment_id(deployment),
                    group.params[int(str(step["index"]))].model,
                    self._priced_model_info(group, int(str(step["index"])), model_info),
                    resolve_vertex_location_for_cost(
                        llm_provider, deployment.get("litellm_params"), None, litellm_model
                    ),
                )
                if pricing is not None and pricing not in group.pricing:
                    group.pricing = (*group.pricing, pricing)  # rebind-ok: the merge's state
                return {
                    "supported_endpoints": wire.to_wire(
                        list(
                            deployment_supported_endpoints(
                                model_info.get("supported_endpoints"), deployment, llm_provider
                            )
                        )  # pyright: ignore[reportArgumentType]  # a stored entry, as the core passes it
                        if team_may_use_deployment(_configured_model_info(deployment).get("team_id"), group.team_id)  # pyright: ignore[reportArgumentType]  # the configured team id
                        else []
                    ),
                    "supports_fast_mode": AnthropicModelInfo.supports_fast_mode(litellm_model, llm_provider),
                    "reasoning_efforts": None if efforts is None else list(efforts),
                }
            case "group_seed":
                entry: Final[object] = wire.from_wire(step["info"])
                seed: Final = cast(dict[str, Any], entry)  # cast-ok: the first deployment's entry
                group.info = ModelGroupInfo(**seed)  # rebind-ok: the merge's state, built from the first deployment
                return group.info.model_dump(mode="json", include=set(_GROUP_COMPARED_FIELDS))
            case "reasoning_intersect":
                current: Final = cast("Sequence[str] | None", step["current"])  # cast-ok: plain JSON efforts
                resolved: Final = cast("Sequence[str] | None", step["resolved"])  # cast-ok: plain JSON efforts
                intersected: Final = intersect_supported_reasoning_efforts(current, resolved)
                return None if intersected is None else list(intersected)
            case _:
                return self._answer_model_info_lookup(step, wire)

    def _priced_model_info(
        self, group: "_GroupBuild", index: int, model_info: Mapping[str, object]
    ) -> Mapping[str, object]:
        """The model info a deployment's own prices are read from: in a group that mixes providers the limits
        come from the bare row, while each deployment is still billed under its provider's row"""
        deployment: Final = group.model_list[index]
        provider_row: Final = _provider_base_model_row(deployment)
        model_id: Final = _configured_deployment_id(deployment)
        if not provider_row or group.provider_base_model_rows[index] or model_id is None:
            return model_info
        try:
            priced: Final = self._core_get_deployment_model_info(
                model_id=model_id,
                model_name=group.params[index].model,
                provider_base_model_row=provider_row,
                ignore_unreadable_mode=True,
            )
        except Exception:  # noqa: BLE001  # the group still answers with the row it resolved
            return model_info
        return model_info if priced is None else priced

    def _group_deployment(self, group: "_GroupBuild", index: int, wire: "_Wire") -> Mapping[str, object]:
        """A group deployment's model info (None when it fails), whether the catalog maps it, and its
        provider; with no model info, the provider's supported params."""
        model: Final = group.model_list[index]
        litellm_params: Final = group.params[index]
        model_info_dict: Final = model.get("model_info", {})
        model_info: object
        try:
            model_id: Final = model_info_dict.get("id", None)
            model_info = (  # rebind-ok: one branch binds it
                self._core_get_deployment_model_info(
                    model_id=model_id,
                    model_name=litellm_params.model,
                    provider_base_model_row=group.provider_base_model_rows[index],
                    ignore_unreadable_mode=True,
                )
                if model_id is not None
                else None
            )
        except Exception:  # noqa: BLE001  # ported as the core writes it
            model_info = None  # rebind-ok: see above
        operator_info: Final = (
            without(model_info_dict, "mode") if _has_unreadable_mode(model_info_dict) else model_info_dict
        )
        deployment_is_mapped: Final = deployment_is_catalog_mapped(model_info, operator_info)  # pyright: ignore[reportArgumentType]  # the merged model info, or None
        litellm_model, llm_provider = self._model_group_llm_provider(litellm_params)
        merged_info: Final = as_str_mapping(model_info)
        answer: Final[dict[str, object]] = {  # mutable-ok: built here
            "model_info": wire.to_wire(
                None
                if merged_info is None
                else self._model_info_the_group_reads(
                    group.model_group, merged_info, litellm_model, llm_provider, seeds_group=group.info is None
                )
            ),
            "mapped": deployment_is_mapped,
            "litellm_model": litellm_model,
            "llm_provider": llm_provider,
        }
        if model_info is None:
            answer["supported_openai_params"] = wire.to_wire(
                self._host.invoke("get_supported_openai_params")(model=litellm_model, custom_llm_provider=llm_provider)
            )
        return answer

    def _model_info_the_group_reads(
        self,
        model_group: str,
        merged_info: Mapping[str, object],
        litellm_model: str,
        llm_provider: str,
        seeds_group: bool,
    ) -> Mapping[str, object]:
        """A deployment's merged model info with each ``ModelGroupInfo`` field validated. A value that does not
        validate, whether the deployment set it or it reached the deployment through a cost-map row it shares,
        reads as if the deployment had not set it: the loaded catalog's value, the provider's supported params for
        ``supported_openai_params``, or nothing. Only the group's first deployment seeds ``ModelGroupInfo``, so a
        later one keeps each value router-core merges as given, and the first leaves out a decimal ``tpm`` or
        ``rpm`` its own model_info adds to the group's total."""
        if _already_readable(merged_info):
            return merged_info
        catalog_key: Final = merged_info.get(COST_MAP_LOOKUP_KEY)
        catalog_row: Final = (
            GetModelCostMap.loaded_model_cost_map().get(catalog_key) if isinstance(catalog_key, str) else None
        )
        fallback: Final = partial(
            self._unset_group_field,
            catalog_row=catalog_row or {},
            litellm_model=litellm_model,
            llm_provider=llm_provider,
        )
        readable: Final = (
            _merged_field(model_group, field, value, fallback, seeds_group) for field, value in merged_info.items()
        )
        return dict(entry for entry in readable if entry is not None)

    def _unset_group_field(
        self, field: str, *, catalog_row: Mapping[str, object], litellm_model: str, llm_provider: str
    ) -> tuple[_Readable | None, str]:
        if field == "supported_openai_params":
            params: Final[object] = self._host.invoke("get_supported_openai_params")(
                model=litellm_model, custom_llm_provider=llm_provider
            )
            return None if params is None else _as_group_field(field, params), "uses the provider's supported params"
        catalog_value: Final = catalog_row.get(field)
        return None if catalog_value is None else _as_group_field(field, catalog_value), "uses the catalog's value"

    def _cached_get_model_group_info(self, model_group: str) -> ModelGroupInfo | None:
        """
        Cached version of get_model_group_info, uses @lru_cache wrapper

        This is a speed optimization, since set_response_headers makes a call to get_model_group_info on every request
        """
        return self._core_get_model_group_info(model_group)

    def _core_cached_model_group_info(self, model_group: str) -> ModelGroupInfo | None:
        return self._cached_get_model_group_info(model_group)

    @overload
    def _core_get_router_model_info(
        self,
        deployment: Union[dict, "Deployment"],  # mutable-ok: ported from the Python core unchanged
        received_model_name: str,
        id: None = None,
    ) -> ModelMapInfo:
        pass

    @overload
    def _core_get_router_model_info(self, deployment: None, received_model_name: str, id: str) -> ModelMapInfo:
        pass

    def _core_get_router_model_info(
        self,
        deployment: Union[dict, "Deployment"] | None,  # mutable-ok: ported from the Python core unchanged
        received_model_name: str,
        id: str | None = None,
    ) -> ModelMapInfo:
        """
        For a given model id, return the model info (max tokens, input cost, output cost, etc.).

        Augment litellm info with additional params set in `model_info`.

        For azure models, ignore the `model:`. Only set max tokens, cost values if base_model is set.
        For every other provider, a base_model naming the same model as `model:` can only widen its context window.

        router-core merges it (``router-core/src/model_info.rs``); this checks the deployment and
        answers the cost-map lookups the merge asks for while it runs.

        Returns
        - ModelInfo - If found -> typed dict with max tokens, input cost, etc.

        Raises:
        - ValueError -> If model is not mapped yet
        """
        if id is not None:
            _deployment: Final = self._core_get_deployment(model_id=id)
            if _deployment is not None:
                deployment = _deployment  # rebind-ok: ported from the Python core unchanged

        if deployment is None:
            raise ValueError("Deployment not found")

        model_info_base_model: Final = (deployment.get("model_info") or {}).get("base_model", None)
        params_base_model: Final = (
            (deployment.get("litellm_params") or {}).get("base_model", None) if model_info_base_model is None else None
        )

        ## GET PROVIDER - reuse LiteLLM_Params if already constructed
        litellm_params_data: Final = deployment.get("litellm_params")
        litellm_params: LiteLLM_Params
        if isinstance(litellm_params_data, LiteLLM_Params):
            litellm_params = litellm_params_data  # rebind-ok: ported from the Python core unchanged
        elif isinstance(litellm_params_data, dict) and "model" in litellm_params_data:
            litellm_params = LiteLLM_Params.model_validate(  # rebind-ok: ported from the Python core unchanged
                litellm_params_data
            )
        else:
            raise ValueError(
                f"Deployment missing valid litellm_params. "
                f"Got: {type(litellm_params_data).__name__}, "
                f"deployment_id: {(deployment.get('model_info') or {}).get('id', 'unknown')}"
            )

        wire: Final = _Wire()
        user_model_info: dict[str, object] = {}  # mutable-ok: filled when the merge asks for it  # rebind-ok: see above

        def read_user_model_info() -> object:
            nonlocal user_model_info
            raw_user_model_info: Final = deployment.get("model_info")
            user_model_info = dict(  # rebind-ok: see above
                _MODEL_INFO_ADAPTER.validate_python(
                    raw_user_model_info.model_dump(exclude_none=True)
                    if isinstance(raw_user_model_info, BaseModel)
                    else raw_user_model_info or {}
                )
            )
            return wire.to_wire(user_model_info)

        configured_model_info: Final = deployment.get("model_info") or {}
        routed_model: Final = (
            self._routed_wildcard_model(
                configured_model_info.get("id"), configured_model_info.get("team_id"), received_model_name
            )
            if "*" in litellm_params.model
            else litellm_params.model
        )

        def answer(step: Mapping[str, object]) -> object:
            if step["lookup"] == "provider":
                _model, custom_llm_provider, _, _ = self._host.invoke("get_llm_provider")(
                    model=litellm_params.model,
                    litellm_params=litellm_params,
                )
                return [_model, custom_llm_provider]
            if step["lookup"] == "user_model_info":
                return read_user_model_info()
            return self._answer_model_info_lookup(step, wire, routed_model)

        query: Final = {
            "deployment_id": wire.to_wire((deployment.get("model_info") or {}).get("id")),
            "model_info_base_model": wire.to_wire(model_info_base_model),
            "params_base_model": wire.to_wire(params_base_model),
            "params_model": litellm_params.model,
            "extra_base_model": wire.to_wire((litellm_params.model_extra or {}).get("base_model")),
            "received_model_name": received_model_name,
        }
        done: Final = _drive_model_info(self._core_handle().router_model_info(query), answer)
        merged: Final = wire.from_wire(done["info"])
        if not isinstance(merged, dict):
            return merged  # pyright: ignore[reportReturnType]  # the core returns get_model_info's answer as is
        # The deployment's own values are its objects, as the Python router merges them.
        for key in cast(list[str], done["user_keys"]):  # cast-ok: router-core's key list
            merged[key] = user_model_info[key]
        if merged.get("max_tokens") is None:
            merged["max_tokens"] = derived_max_tokens(merged)
        return merged  # pyright: ignore[reportReturnType]  # the merged map, as the core builds it

    def _core_get_deployment_model_info(
        self,
        model_id: str,
        model_name: str,
        *,
        provider_base_model_row: Mapping[str, str] = MappingProxyType({}),
        ignore_unreadable_mode: bool = False,
    ) -> ModelInfo | None:
        """
        For a given model id, return the model info

        1. Check if model_id is in model info
        2. If not, check if litellm model name is in model info
        3. If not, return None

        router-core merges it (``router-core/src/model_info.rs``); this answers its lookups.
        """
        wire: Final = _Wire()
        call: Final = self._core_handle().deployment_model_info(model_id, wire.to_wire(model_name))
        answer: Final = partial(
            self._answer_model_info_lookup,
            wire=wire,
            model=model_name,
            provider_base_model_row=provider_base_model_row,
            ignore_unreadable_mode=ignore_unreadable_mode,
        )
        done: Final = _drive_model_info(call, answer)
        own_entry: Final = (
            None if self._serves_a_model_pattern(model_id) else self._host.dynamic().model_cost.get(model_id)
        )
        return _without_cache_thresholds_the_entry_replaces(  # pyright: ignore[reportReturnType]  # the merged map, as the core builds it
            wire.from_wire(done["info"]), own_entry
        )

    def _serves_a_model_pattern(self, model_id: str) -> bool:
        entry: Final = as_str_mapping(self._core_get_model_info(model_id))
        params: Final = as_str_mapping(entry.get("litellm_params")) if entry is not None else None
        model: Final = params.get("model") if params is not None else None
        return isinstance(model, str) and "*" in model

    def _routed_wildcard_model(self, deployment_id: object, team_id: object, received_model_name: str) -> str | None:
        team_router: Final = self._core_team_pattern_routers.get(team_id) if isinstance(team_id, str) else None
        pattern_router: Final = team_router if team_router is not None else self._core_pattern_router
        return next(
            (
                routed_model
                for candidate, routed_model in pattern_router.get_routed_deployments(received_model_name)
                if _configured_deployment_id(candidate) == deployment_id
            ),
            None,
        )

    def _answer_model_info_lookup(
        self,
        step: Mapping[str, object],
        wire: "_Wire",
        model: str | None = None,
        *,
        provider_base_model_row: Mapping[str, str] = MappingProxyType({}),
        ignore_unreadable_mode: bool = False,
    ) -> object:
        """One cost-map lookup of a model-info merge, answered from this process."""
        match step["lookup"]:
            case "model_info":
                looked_up: Final = wire.from_wire(step["model"])
                return self._model_info_row(
                    provider_base_model_row.get(looked_up, looked_up) if isinstance(looked_up, str) else looked_up,
                    wire,
                    step,
                    ignore_unreadable_mode=ignore_unreadable_mode,
                )
            case "cost_entry":
                key: Final = str(step["key"])
                model_cost: Final = litellm.model_cost if step["process"] else self._host.dynamic().model_cost
                if key not in model_cost:
                    return None
                entry: Final = _without_unpriced_bedrock_base_model(model_cost[key])
                readable: Final = _without_unreadable_mode(entry) if ignore_unreadable_mode else entry
                return {"entry": wire.to_wire(readable)}
            case "pattern_models":
                return self._pattern_models(str(step["name"]), wire)
            case "discovered":
                return wire.to_wire(dict(self._core_get_discovered_model_info(wire.from_wire(step["id"]), model)))  # pyright: ignore[reportArgumentType]  # the deployment's id, as configured
            case other:
                raise ValueError(f"router-core asked an unknown model-info lookup {other!r}")

    def _model_info_row(
        self, model: object, wire: "_Wire", step: Mapping[str, object], *, ignore_unreadable_mode: bool = False
    ) -> object:
        """``get_model_info(model=...)`` as a lookup answers it: the row, ``{"failed": True}`` when a
        tolerated lookup raises, and for an exact lookup whether a generalization rule made it."""
        # The base model's own window is read through the process host, as the Python router reads it.
        host: Final = python_host if step["exact"] else self._host
        try:
            looked_up: Final = host.invoke("get_model_info")(model=model)
        except Exception:  # noqa: BLE001  # get_model_info raises ModelNotMappedError or a bare Exception for an unmapped model
            if step["tolerate"]:
                return {"failed": True}
            raise
        row: Final = _with_unreadable_mode_unset(looked_up) if ignore_unreadable_mode else looked_up
        if step["exact"]:
            return {"row": wire.to_wire(row), "generalized": is_generalized_model_info(looked_up)}
        return wire.to_wire(row)

    def _pattern_models(self, name: str, wire: "_Wire") -> object:
        """The ``{id, model}`` of each deployment a wildcard pattern routes ``name`` to."""
        potential_models: Final = self._core_pattern_router.route(name)
        if potential_models is None:
            return None
        routed: Final[list[object]] = []  # mutable-ok: built here
        for potential_model in potential_models:
            try:
                routed.append(
                    {
                        "id": wire.to_wire((potential_model.get("model_info") or {}).get("id")),
                        "model": wire.to_wire((potential_model.get("litellm_params") or {}).get("model")),
                    }
                )
            except Exception:  # noqa: BLE001  # ported as the core writes it
                verbose_router_logger.debug("model info lookup failed; ignored as the core ignores it")
        return routed

    def _core_get_discovered_model_info(self, model_id: str | None, model: str | None = None) -> Mapping[str, int]:
        from litellm.llms.openrouter.common_utils import openrouter_catalog_limits_for_model

        cached: Final[object] = self._discovered_model_info_cache.get_cache(model_id)
        if (
            model_id is not None
            and isinstance(cached, DiscoveredDeploymentModelInfo)
            and cached.deployment is self._core_get_model_info(model_id)
        ):
            configured: Final = _MODEL_INFO_ADAPTER.validate_python(cached.deployment["model_info"])
            limits: Final = (
                openrouter_catalog_limits_for_model(cached.limits_by_model, model)
                if model is not None and cached.limits_by_model
                else cached.limits
            )
            return MappingProxyType({key: value for key, value in limits.items() if configured.get(key) is None})
        return MappingProxyType({})

    def _core_get_model_listing_info(
        self, model_name: str, team_id: str | None = None
    ) -> DeploymentModelListingInfo | None:
        """
        Return what the concrete deployments behind model_name contribute to its
        /v1/models entry: the cost-map keys for their underlying models, plus the widest
        configured or discovered token limits. Resolved via O(1) index
        lookup.

        Returns None for unknown names and for wildcard-expanded names whose wildcard
        deployment holds no catalog row for them, where the listed name is the real model
        name and no deployment-specific information exists, and treats a malformed
        configured limit as absent rather than failing the listing.

        The whole group is read rather than just its first deployment, so a group that
        mixes models does not advertise a window that depends on config order; the widest
        one is reported, which is what get_model_group_info already shows the Admin UI.
        Keys are deduplicated, so the ordinary group of interchangeable deployments of one
        model still costs the caller a single cost-map lookup. Unlike get_model_group_info,
        this never deep copies a deployment, so it is safe to call per listed model on the
        /v1/models hot path.

        router-core combines the deployments (``router-core/src/group_info.rs``).
        """
        deployments: Final = self._core_deployments_named(model_name)
        if not deployments:
            return self._core_get_wildcard_listing_info(model_name, team_id)
        wire: Final = _Wire()
        call: Final = self._core_handle().model_listing_info(
            [
                wire.to_wire(_priced_under_its_provider(deployment, provider_row))
                for deployment, provider_row in zip(
                    deployments, _provider_base_model_rows(deployments, reads_params_base_model=True), strict=True
                )
            ]
        )
        done: Final = _drive_model_info(call, partial(self._answer_model_info_lookup, wire=wire))
        listing: Final = as_str_mapping(done["value"]) or {}
        return DeploymentModelListingInfo(
            cost_map_keys=tuple(cast(list[str], listing["cost_map_keys"])),  # cast-ok: router-core's key list
            max_input_tokens=cast("int | None", listing["max_input_tokens"]),  # cast-ok: router-core's limit
            max_output_tokens=cast("int | None", listing["max_output_tokens"]),  # cast-ok: router-core's limit
        )

    def _core_get_wildcard_listing_info(
        self, model_name: str, team_id: str | None
    ) -> DeploymentModelListingInfo | None:
        model_infos: Final = self._wildcard_catalog_model_infos(model_name, team_id)
        if not model_infos:
            return None
        return DeploymentModelListingInfo(
            cost_map_keys=(),
            max_input_tokens=_widest_limit(model_infos, "max_input_tokens"),
            max_output_tokens=_widest_limit(model_infos, "max_output_tokens"),
        )

    def _wildcard_catalog_model_infos(self, model_name: str, team_id: str | None) -> tuple[Mapping[str, object], ...]:
        if not self._has_wildcard_catalog:
            return ()
        team_router: Final = self._core_team_pattern_routers.get(team_id) if team_id is not None else None
        team_routed: Final = team_router.get_routed_deployments(model_name) if team_router is not None else ()
        routed: Final = team_routed or self._core_pattern_router.get_routed_deployments(model_name)
        visible: Final = (
            (configured, deployment, routed_model)
            for deployment, routed_model in routed
            if (configured := _configured_model_info(deployment)).get("team_id") in (None, team_id)
        )
        rows: Final = (
            (configured, self._core_get_discovered_model_info(_configured_deployment_id(deployment), routed_model))
            for configured, deployment, routed_model in visible
        )
        return tuple(MappingProxyType({**configured, **discovered}) for configured, discovered in rows if discovered)

    def _core_get_configured_token_limits(self, model_name: str) -> "tuple[int | None, int | None]":
        """
        Return (max_input_tokens, max_output_tokens) configured or discovered for a concrete
        deployment of model_name, via O(1) index lookup.

        Returns (None, None) for wildcard-expanded or unknown names, and treats a
        malformed configured value as absent rather than failing the caller.

        Deliberately reads one deployment rather than aggregating the group the way
        get_model_listing_info does: its caller truncates an embedding input to this
        value, so the widest window in a mixed group would be the wrong answer there.
        """
        deployment: Final = self._core_get_deployment_by_model_group_name(model_group_name=model_name)
        if deployment is None:
            return (None, None)
        wire: Final = _Wire()
        configured: Final = {
            key: wire.to_wire(value)
            for key, value in numeric_limits(deployment.model_info.model_dump(exclude_none=True)).items()
        }
        call: Final = self._core_handle().configured_token_limits(wire.to_wire(deployment.model_info.id), configured)
        done: Final = _drive_model_info(call, partial(self._answer_model_info_lookup, wire=wire))
        limits: Final = cast("list[int | None]", done["value"])  # cast-ok: router-core's two limits
        return (limits[0], limits[1])

    def _core_get_configured_mode(self, model_name: str) -> "str | None":
        """Return the mode explicitly configured for a concrete deployment."""
        deployment: Final = self._core_get_deployment_by_model_group_name(model_group_name=model_name)
        if deployment is None:
            return None
        return self._core_handle().configured_text(_Wire().to_wire(deployment.model_info.get("mode")))

    def _core_get_configured_display_name(self, model_name: str) -> "str | None":
        """
        Return the display_name explicitly configured in a concrete deployment's
        model_info for model_name, via O(1) index lookup.

        Returns None for wildcard-expanded or unknown names, and treats a
        non-string or empty configured value as absent rather than failing the
        listing. Like get_configured_token_limits, this never triggers pattern
        matching or deep copies, so it is safe to call per listed model on the
        /v1/models hot path.
        """
        deployment: Final = self._core_get_deployment_by_model_group_name(model_group_name=model_name)
        if deployment is None:
            return None
        return self._core_handle().configured_text(_Wire().to_wire(deployment.model_info.get("display_name")))

    def _core_get_configured_service_tiers(self, model_name: str, team_id: str | None = None) -> tuple[object, ...]:
        """
        Return the service_tiers value each deployment a request from team_id
        to model_name can route to (see _routable_deployments) configures in
        its model_info, unvalidated and in model_list order, None for a
        deployment that sets none; the caller validates the shape it expects
        and decides how the deployments combine.

        Returns an empty tuple for wildcard-expanded or unknown names.
        """
        wire: Final = _Wire()
        tiers: Final = self._core_handle().configured_service_tiers(
            [
                wire.to_wire(dict(_configured_model_info(deployment)))
                for deployment in self._routable_deployments(model_name, team_id)
            ]
        )
        return tuple(wire.from_wire(tier) for tier in tiers)

    def _core_get_pinned_reasoning_efforts(self, model_name: str, team_id: str | None = None) -> tuple[object, ...]:
        """
        Return the litellm_params.reasoning_effort each deployment a request
        from team_id to model_name can route to (see _routable_deployments)
        pins, unvalidated and in model_list order, None for a deployment that
        pins none; the caller decides how the deployments combine.

        Returns an empty tuple for wildcard-expanded or unknown names.
        """
        return tuple(
            _LITELLM_PARAMS_ADAPTER.validate_python(deployment["litellm_params"]).get("reasoning_effort")
            for deployment in self._routable_deployments(model_name, team_id)
        )

    def _core_get_configured_max_input_tokens(
        self, model_name: str, team_id: str | None = None
    ) -> tuple[int | None, ...]:
        """
        Return the max_input_tokens each deployment a request from team_id to
        model_name can route to (see _routable_deployments) sets in its own
        model_info, in model_list order, None for a deployment that sets none
        or a malformed one. Unlike get_model_listing_info, neither the cost map
        nor a discovered limit is read, so only an operator's own value counts,
        and a value a saved /model/info response copied from the cost map is
        skipped too.

        Returns an empty tuple for wildcard-expanded or unknown names.
        """
        return tuple(
            _operator_max_input_tokens(deployment) for deployment in self._routable_deployments(model_name, team_id)
        )

    def _core_get_configured_codex_priorities(
        self, model_name: str, team_id: str | None = None
    ) -> tuple[int | None, ...]:
        """
        Return the codex_priority each deployment a request from team_id to
        model_name can route to (see _routable_deployments) sets in its own
        model_info, in model_list order, None for a deployment that sets none
        or a value that is not an integer. A wildcard-expanded name with no
        deployment of its own, or a model_group_alias of one, takes the
        unpaused wildcard routes that serve it.

        Returns an empty tuple for unknown names.
        """
        named: Final = self._routable_deployments(model_name, team_id)
        deployments: Final = named or tuple(
            deployment
            for deployment in self._core_wildcard_route_deployments(
                self._core_routable_model_group(model_name), team_id
            )
            if _configured_model_info(deployment).get("blocked") is not True
        )
        return tuple(_operator_codex_priority(deployment) for deployment in deployments)

    def _core_get_routable_supported_endpoints(
        self, model_name: str, team_id: str | None = None
    ) -> tuple[tuple[str, ...] | None, ...]:
        """
        Return the supported_endpoints of each deployment a request from team_id to
        model_name can route to (see _routable_deployments), in model_list order: the
        list its own model_info declares, else the one the catalog holds for its
        underlying model, else None. A list another deployment of the same underlying
        model declared is never read.

        Returns an empty tuple for wildcard-expanded or unknown names.
        """
        return tuple(
            self._deployment_supported_endpoints(deployment)
            for deployment in self._routable_deployments(model_name, team_id)
        )

    def _deployment_supported_endpoints(self, deployment: Mapping[str, object]) -> tuple[str, ...] | None:
        model_info: Final = _configured_model_info(deployment)
        declared: Final = _endpoint_list(model_info.get("supported_endpoints"))
        if declared is not None:
            return declared
        catalog_key: Final = self._deployment_catalog_key(model_info.get("id"), deployment)
        catalog_entry: Final = None if catalog_key is None else catalog_with_runtime_registrations().get(catalog_key)
        return None if catalog_entry is None else _endpoint_list(catalog_entry.get("supported_endpoints"))

    def _deployment_catalog_key(self, deployment_id: object, deployment: Mapping[str, object]) -> str | None:
        model: Final = (as_str_mapping(deployment.get("litellm_params")) or {}).get("model")
        if not isinstance(deployment_id, str) or not isinstance(model, str):
            return None
        cache_key: Final = (deployment_id, model)
        if cache_key in self._deployment_catalog_keys:
            return self._deployment_catalog_keys[cache_key]
        resolved: Final = as_str_mapping(self._routable_deployment_model_info(deployment))
        found: Final = None if resolved is None else resolved.get(COST_MAP_LOOKUP_KEY)
        catalog_key: Final = found if isinstance(found, str) else None
        self._deployment_catalog_keys[cache_key] = catalog_key
        return catalog_key

    def _group_usage_counters(self, model_group: str) -> tuple[tuple[UsageCounter, ...], ...] | None:
        """This minute's tpm and rpm counters of every deployment in ``model_group`` (can be a wildcard route),
        under the model sent to ``litellm.completion()``, as the usage writes name them."""
        current_minute: Final = get_utc_datetime().strftime("%H-%M")  # use the same timezone regardless of system clock
        members: Final = self._group_members(model_group)
        if members is None:  # no matching deployments
            return None
        cached: Final = self._group_counters_cache.get(model_group)
        if cached is not None and cached[0] is members and cached[1] == current_minute:
            return cached[2]
        deployments: Final = tuple(pair for pair in members if pair[0] is not None and pair[1] is not None)
        counters: Final = tuple(
            tuple(
                UsageCounter("global_router", id, litellm_model, current_minute, kind)  # pyright: ignore[reportArgumentType]  # what the listing names, as the Python core passed it
                for id, litellm_model in deployments
            )
            for kind in ("tpm", "rpm")
        )
        if len(self._group_counters_cache) >= DEFAULT_MAX_LRU_CACHE_SIZE:
            self._group_counters_cache.clear()
        self._group_counters_cache[model_group] = (members, current_minute, counters)
        return counters

    async def _core_get_model_group_usage(self, model_group: str) -> tuple[int | None, int | None]:
        """Current (tpm, rpm) usage of ``model_group``."""
        counters: Final = self._group_usage_counters(model_group)
        if counters is None:
            return None, None
        tpm, rpm = counters
        return _usage_totals(await self._core_usage_store.get_many((*tpm, *rpm)), len(tpm))

    def _core_get_model_group_usage_sync(self, model_group: str) -> tuple[int | None, int | None]:
        """``_core_get_model_group_usage`` for a sync call, which has no event loop to await the store on."""
        counters: Final = self._group_usage_counters(model_group)
        if counters is None:
            return None, None
        tpm, rpm = counters
        return _usage_totals(self._core_usage_store.get_many_sync((*tpm, *rpm)), len(tpm))

    async def get_model_group_io_token_usage(self, model_group: str) -> tuple[int | None, int | None]:
        """
        Returns current ITPM/OTPM usage for a model group (sum across deployments).
        """
        current_minute: Final = get_utc_datetime().strftime("%H-%M")
        model_list: Final = self._core_get_model_list(model_name=model_group)
        if model_list is None:
            return None, None

        named: Final[tuple[tuple[object, object], ...]] = tuple(
            (model.get("model_info", {}).get("id"), model["litellm_params"].get("model")) for model in model_list
        )
        deployments: Final = tuple(
            (f"{model_id}", f"{litellm_model}")
            for model_id, litellm_model in named
            if model_id is not None and litellm_model is not None
        )
        itpm_counters: Final = tuple(
            UsageCounter("global_router", model_id, litellm_model, current_minute, "itpm")
            for model_id, litellm_model in deployments
        )
        otpm_counters: Final = tuple(
            UsageCounter("global_router", model_id, litellm_model, current_minute, "otpm")
            for model_id, litellm_model in deployments
        )
        combined_values: Final = await self._core_usage_store.get_many((*itpm_counters, *otpm_counters))

        itpm_values: Final = combined_values[: len(itpm_counters)]
        otpm_values: Final = combined_values[len(itpm_counters) :]

        total_itpm: int | None = None  # rebind-ok: ported from the Python core unchanged
        for value in itpm_values:
            if isinstance(value, int):
                total_itpm = (total_itpm or 0) + value

        total_otpm: int | None = None  # rebind-ok: ported from the Python core unchanged
        for value in otpm_values:
            if isinstance(value, int):
                total_otpm = (total_otpm or 0) + value

        return total_itpm, total_otpm

    async def _core_get_remaining_model_group_usage(
        self, model_group: str
    ) -> dict[str, int]:  # mutable-ok: ported from the Python core unchanged
        info: Final = self._cached_get_model_group_info(model_group)
        io_usage: Final = await self.get_model_group_io_token_usage(model_group) if _limits_io(info) else None
        usage: Final = await self._core_get_model_group_usage(model_group) if _limits_usage(info) else None
        return _remaining_usage(info, io_usage, usage)

    def _core_get_remaining_model_group_usage_sync(
        self, model_group: str, read_io_usage: Callable[[str], tuple[int | None, int | None]]
    ) -> dict[str, int]:  # mutable-ok: what the async read returns
        """``_core_get_remaining_model_group_usage`` for a sync call; ``read_io_usage`` reads the routing cache."""
        info: Final = self._cached_get_model_group_info(model_group)
        io_usage: Final = read_io_usage(model_group) if _limits_io(info) else None
        usage: Final = self._core_get_model_group_usage_sync(model_group) if _limits_usage(info) else None
        return _remaining_usage(info, io_usage, usage)

    async def set_response_headers(
        self,
        response: object,
        model_group: str | None = None,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: ported from the Python core unchanged
    ) -> Any:  # noqa: ANN401  # the core's signature, ported unchanged
        """
        Add the most accurate rate limit headers for a given model response.

        ## TODO: add model group rate limit headers
        # - if healthy_deployments > 1, return model group rate limit headers
        # - else return the model's rate limit headers
        """
        response = prepare_response_for_header_attachment(response)  # rebind-ok: ported from the Python core unchanged
        if response is None:
            return response

        additional_headers: Final = ensure_response_additional_headers(response)
        apply_response_model_id(
            response, find_deployment_metadata(request_kwargs) if request_kwargs is not None else None
        )
        additional_headers["x-litellm-model-group"] = model_group
        apply_quality_router_decision_headers(additional_headers, request_kwargs)
        additional_headers.update(complexity_router_decision_headers(request_kwargs))

        if model_group is not None:
            remaining_usage: Final = await self._core_get_remaining_model_group_usage(model_group)
            apply_remaining_usage_headers(additional_headers, remaining_usage)
        return response
