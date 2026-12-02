"""The ``litellm.model_cost`` questions Rust asks while registering models and pricing calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

from litellm.litellm_core_utils import fallback_generalizations, model_cost_table
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry, Landing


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
    """The ``ModelCostMap`` behind ``litellm.model_cost``, whose snapshot a Rust route prices its call over."""
    from litellm.litellm_core_utils.get_model_cost_map import model_cost_inputs

    return model_cost_inputs


def known_names() -> tuple[frozenset[str], frozenset[str]]:
    """Every provider name, and the model names ``get_model_info`` renames before it looks one up."""
    import litellm
    from litellm.types.utils import LlmProvidersSet

    return frozenset(LlmProvidersSet), frozenset({**litellm.azure_llms, **litellm.azure_embedding_models})


def capability_fields(name: str) -> Mapping[str, object] | None:
    """The ``model_info`` of every capability rule matching ``name``, later rules winning."""
    return fallback_generalizations.match_capability_generalizations(name)


def filling_fields(key: str, provider: str) -> Mapping[str, object] | None:
    """The capability rules flagged to fill ``provider``'s rows that match ``key``."""
    return fallback_generalizations.match_fill_missing_generalizations(key, provider)


def inferred_provider(model: str) -> tuple[str, str] | None:
    """The split model and provider ``get_llm_provider`` reads ``model`` as, ``None`` when it raises."""
    from litellm.utils import inferred_lookup_provider

    return inferred_lookup_provider(model)


def renamed_model(model: str, provider: str | None) -> str:
    """The name ``get_model_info`` reads ``model`` as before it looks it up through ``provider``."""
    from litellm.utils import model_info_lookup_name

    return model_info_lookup_name(model, provider)


def resolve(
    rows: Mapping[str, Mapping[str, object]] | None,
    key: str,
    registration: Mapping[str, object],
    custom_llm_provider: str | None,
) -> Landing | None:
    """Where a ``register_model`` entry lands in ``rows`` and the row it starts from, ``None`` when ``rows`` is no
    longer the published table. ``rows`` of ``None`` is the published table."""
    import litellm
    from litellm.utils import registration_base

    if rows is not None and rows is not litellm.model_cost:
        return None
    return registration_base(key, registration, custom_llm_provider)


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
