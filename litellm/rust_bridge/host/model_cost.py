"""The ``litellm.model_cost`` questions Rust asks while registering models and pricing calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from litellm.litellm_core_utils import fallback_generalizations, model_cost_table
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry


def entry(fields: Mapping[str, object], names: tuple[str, ...]) -> AliasedCostEntry:
    """The row object every name in ``names`` shares, the owner first."""
    return AliasedCostEntry(fields, names)


published: Final = model_cost_table.published
write: Final = model_cost_table.write


def generation() -> tuple[
    Mapping[str, object],
    tuple[int, int, int, int],
    tuple[Mapping[str, object], Mapping[str, object], Sequence[object]],
]:
    """The published table, what a pricing snapshot of it is keyed on (its ``ModelCostVersion`` and the version of the
    installed ``fallback_generalizations`` rules), then the cost discount and margin configs as they read now, which
    the snapshot compares by value, and the installed rules."""
    import litellm

    table: Final = model_cost_table.published()
    version: Final = model_cost_table.model_cost_version()
    installed: Final = as_object_list(fallback_generalizations.get_fallback_generalization_rules())  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # the rule registry keeps the raw untyped list
    rules: Final = installed if installed is not None else ()
    return (
        table,
        (version.table, version.size, version.writes, fallback_generalizations.fallback_generalizations_version()),
        (litellm.cost_discount_config, litellm.cost_margin_config, rules),
    )


def inputs() -> object:
    """The ``NativeModelCostMap`` behind ``litellm.model_cost``, whose snapshot a Rust route prices its call over."""
    from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs

    return model_cost_inputs


def known_names() -> tuple[frozenset[str], frozenset[str]]:
    """Every provider name, and the model names ``get_model_info`` renames before it looks one up."""
    import litellm
    from litellm.types.utils import LlmProvidersSet

    return frozenset(LlmProvidersSet), frozenset({**litellm.azure_llms, **litellm.azure_embedding_models})


def provider_cost_key(model: str, provider: str) -> str | None:
    """``provider``'s own ``litellm.model_cost`` key for ``model`` (``get_model_cost_key``), ``None`` for a provider
    without one."""
    from litellm.types.utils import LlmProviders, LlmProvidersSet
    from litellm.utils import ProviderConfigManager

    if provider not in LlmProvidersSet:
        return None
    model_info: Final = ProviderConfigManager.get_provider_model_info(model=model, provider=LlmProviders(provider))
    return model_info.get_model_cost_key(model) if model_info is not None else None


def capability_fields(name: str) -> Mapping[str, object] | None:
    """The ``model_info`` of every capability rule matching ``name``, later rules winning."""
    return fallback_generalizations.match_capability_generalizations(name)


def filling_fields(key: str, provider: str) -> Mapping[str, object] | None:
    """The capability rules flagged to fill ``provider``'s rows that match ``key``."""
    return fallback_generalizations.match_fill_missing_generalizations(key, provider)


def inferred_provider(model: str) -> tuple[str, str] | None:
    """The split model and provider ``get_llm_provider`` reads ``model`` as, ``None`` when it raises."""
    from litellm.utils import get_llm_provider

    try:
        split_model, provider, _, _ = get_llm_provider(model=model)
    except Exception:  # noqa: BLE001  # get_potential_model_names treats any failure as no provider
        return None
    return split_model, provider


def azure_model(model: str) -> str | None:
    """The model an Azure deployment name stands for."""
    import litellm

    return {**litellm.azure_llms, **litellm.azure_embedding_models}.get(model)


def vertex_models() -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """The Vertex Llama 3, Mistral and AI21 model names a bare Vertex name is read as."""
    import litellm

    return (
        frozenset(litellm.vertex_llama3_models),
        frozenset(litellm.vertex_mistral_models),
        frozenset(litellm.vertex_ai_ai21_models),
    )


def backend_model_info(model: str, provider: str | None) -> tuple[str, Mapping[str, object], bool] | None:
    """``get_model_info`` for the model a deployment inherits rates from: the key it found, its fields and whether a
    capability rule rather than a row answered, ``None`` when it raises."""
    from litellm.router_python_host import PythonHost
    from litellm.utils import is_generalized_model_info

    try:
        info: Final = PythonHost().invoke("get_model_info")(model=model, custom_llm_provider=provider)
    except Exception:  # noqa: BLE001  # get_model_info raises plain Exception for an unmapped model
        return None
    return str(info.get("key") or ""), dict(info), is_generalized_model_info(info)


def unpriced_bedrock_arn(model: str) -> bool:
    """Whether ``model`` is a Bedrock ARN the cost map does not price."""
    from litellm.cost_calculator import unpriced_bedrock_arn as unpriced

    return unpriced(model)


def contains_bedrock_arn(model: str) -> bool:
    from litellm.litellm_core_utils.aws_partition import contains_bedrock_arn as contains

    return contains(model)


def declared_prices(key: str) -> Mapping[str, object]:
    """The prices the ``litellm.model_cost`` row under ``key`` declares."""
    from litellm.cost_calculator import cost_map_key_declared_prices

    return cost_map_key_declared_prices(key)


def profile_pricing(profile_key: str, overrides: Mapping[str, object]) -> Mapping[str, object]:
    """The Bedrock inference profile's prices under ``profile_key`` with a deployment's own prices on top."""
    from litellm.cost_calculator import bedrock_profile_pricing

    return bedrock_profile_pricing(profile_key, overrides)


def attributes_ptu_cost(model_info: Mapping[str, object]) -> bool:
    """Whether a deployment with ``model_info`` accrues PTU flat cost in this process."""
    from litellm.litellm_core_utils.ptu_pricing import is_ptu_cost_attribution_enabled, ptu_terms

    return ptu_terms(model_info) is not None and is_ptu_cost_attribution_enabled()


def fields_replaced_by(value: Mapping[str, object]) -> tuple[str, ...]:
    """The base row fields a write of ``value`` supersedes without naming them."""
    from litellm.utils import base_fields_replaced_by

    return tuple(base_fields_replaced_by(value))


def merged(
    current: Mapping[str, object] | None, base: Mapping[str, object], registration: Mapping[str, object]
) -> AliasedCostEntry:
    """The row a registration writes over ``current``, the row now under its landing key."""
    from litellm.utils import model_cost_registration_write

    return model_cost_registration_write(current, base, registration)


def kept(previous: dict[str, object] | None, registration: Mapping[str, object]) -> dict[str, object]:
    """The registration ``register_model(persist_across_reloads=True)`` keeps for a key: ``registration`` merged
    into the one kept before it."""
    from litellm.utils import base_fields_replaced_by, update_dictionary

    replaced: Final = base_fields_replaced_by(registration)
    return {
        name: value
        for name, value in update_dictionary(dict(previous or {}), registration).items()
        if name not in replaced
    }
