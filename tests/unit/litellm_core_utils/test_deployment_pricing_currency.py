import functools
import json
import sys
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest

from litellm.litellm_core_utils.deployment_pricing_currency import (
    PRICING_SOURCE_KEY,
    DeploymentPricing,
    PricingCurrencyError,
    PricingEdit,
    detached_price_entry,
    edited_pricing,
    normalize_deployment_pricing,
    pricing_source,
)

EUR_AT_1_2: Final = {"pricing_currency": "EUR", "usd_per_currency_unit": "1.2"}


def _normalized(
    params: Mapping[str, object], info: Mapping[str, object] | None = None, *, derived_are_echoes: bool = False
) -> DeploymentPricing:
    result: Final = normalize_deployment_pricing(params, info or {}, derived_are_echoes=derived_are_echoes)
    assert isinstance(result, DeploymentPricing), result
    return result


def _refused(params: Mapping[str, object], info: Mapping[str, object] | None = None) -> PricingCurrencyError:
    result: Final = normalize_deployment_pricing(params, info or {})
    assert isinstance(result, PricingCurrencyError), result
    return result


def _as_stored(pricing: DeploymentPricing) -> tuple[dict[str, object], dict[str, object]]:
    return json.loads(json.dumps(dict(pricing.litellm_params))), json.loads(json.dumps(dict(pricing.model_info)))


def _edit(
    stored: tuple[dict[str, object], dict[str, object]],
    patch_params: Mapping[str, object],
    patch_info: Mapping[str, object] | None = None,
    *,
    cleared: frozenset[str] = frozenset(),
    opts_out: bool = False,
) -> PricingEdit | PricingCurrencyError | None:
    return edited_pricing(stored[0], stored[1], patch_params, patch_info or {}, cleared=cleared, opts_out=opts_out)


@pytest.mark.parametrize(
    ("field", "entered", "usd"),
    [
        ("input_cost_per_token", 1.8e-06, 2.16e-06),
        ("cache_read_input_token_cost", 1e-07, 1.2e-07),
        ("cache_creation_input_token_cost_above_1hr", 5e-06, 6e-06),
        ("input_cost_per_token_above_200k_tokens", 3e-06, 3.6e-06),
        ("output_cost_per_second", 0.5, 0.6),
        ("input_cost_per_character", "0.00001", 1.2e-05),
        (
            "search_context_cost_per_query",
            {"search_context_size_low": 0.01, "search_context_size_high": 0.02},
            {"search_context_size_low": 0.012, "search_context_size_high": 0.024},
        ),
        ("output_cost_per_video_clip", {"5s": {"720p": 0.5}}, {"5s": {"720p": 0.6}}),
        (
            "tiered_pricing",
            [{"range": [0, 128000], "input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}],
            [{"range": [0, 128000], "input_cost_per_token": 1.2e-06, "output_cost_per_token": 2.4e-06}],
        ),
    ],
)
def test_every_price_family_is_converted_once_at_the_administrator_rate(field, entered, usd):
    normalized: Final = _normalized({"model": "openai/on-prem", field: entered, **EUR_AT_1_2})

    assert json.loads(json.dumps(normalized.litellm_params[field])) == usd
    source: Final = pricing_source(normalized.model_info)
    assert source is not None
    assert (source.currency, source.usd_per_currency_unit) == ("EUR", "1.2")
    assert source.litellm_params == {field: entered}


def test_model_info_prices_convert_and_their_schedules_and_counts_stay_as_entered():
    normalized: Final = _normalized(
        {"model": "openai/on-prem", **EUR_AT_1_2},
        {
            "off_peak_pricing": {"hours_utc": "16:30-00:30", "input_cost_per_token": 1e-06},
            "cost_per_ptu_per_hour": 10,
            "ptu_count": 4,
            "regional_processing_uplift_multiplier_eu": 1.1,
            "output_vector_size": 1536,
        },
    )

    assert normalized.model_info["off_peak_pricing"] == {"hours_utc": "16:30-00:30", "input_cost_per_token": 1.2e-06}
    assert normalized.model_info["cost_per_ptu_per_hour"] == 12.0
    assert (normalized.model_info["ptu_count"], normalized.model_info["output_vector_size"]) == (4, 1536)
    assert normalized.model_info["regional_processing_uplift_multiplier_eu"] == 1.1


def test_custom_pricing_declared_in_model_info_is_served_from_litellm_params_in_usd():
    normalized: Final = _normalized({"model": "openai/on-prem"}, {"input_cost_per_token": 1.8e-06, **EUR_AT_1_2})

    assert normalized.litellm_params["input_cost_per_token"] == 2.16e-06
    assert "input_cost_per_token" not in normalized.model_info
    source: Final = pricing_source(normalized.model_info)
    assert source is not None and source.model_info == {"input_cost_per_token": 1.8e-06}


def test_huf_prices_land_on_the_same_usd_price_as_the_equivalent_usd_entry():
    huf: Final = _normalized(
        {
            "model": "openai/on-prem",
            "input_cost_per_token": 0.00072,
            "pricing_currency": "HUF",
            "usd_per_currency_unit": 0.003,
        }
    )
    usd: Final = _normalized({"model": "openai/on-prem", "input_cost_per_token": 2.16e-06, "pricing_currency": "USD"})

    assert huf.litellm_params["input_cost_per_token"] == usd.litellm_params["input_cost_per_token"] == 2.16e-06


def test_markers_never_reach_the_built_litellm_params():
    normalized: Final = _normalized(
        {"model": "openai/on-prem", "input_cost_per_token": 1e-06, **EUR_AT_1_2},
        {"pricing_currency": "EUR", "usd_per_currency_unit": "1.2"},
    )

    assert {"pricing_currency", "usd_per_currency_unit"}.isdisjoint(normalized.litellm_params)
    assert {"pricing_currency", "usd_per_currency_unit"}.isdisjoint(normalized.model_info)


def test_a_stored_normalized_deployment_reloads_unchanged_and_is_never_converted_twice():
    stored_params, stored_info = _as_stored(
        _normalized(
            {"model": "openai/on-prem", "output_cost_per_token": 4e-06, **EUR_AT_1_2},
            {"input_cost_per_token": 2e-06},
        )
    )
    mirrored_info: Final = {**stored_info, "input_cost_per_token": stored_params["input_cost_per_token"]}

    reloaded: Final = _normalized(stored_params, mirrored_info)

    assert reloaded.litellm_params is stored_params
    assert reloaded.model_info is mirrored_info
    assert stored_params["output_cost_per_token"] == 4.8e-06


def test_a_currency_record_that_no_longer_matches_its_usd_price_is_refused():
    stored_params, stored_info = _as_stored(
        _normalized({"model": "openai/on-prem", "input_cost_per_token": 2e-06, **EUR_AT_1_2})
    )

    error: Final = _refused({**stored_params, "input_cost_per_token": 2e-06}, stored_info)

    assert error.kind == "invalid_source"


def test_a_usd_price_outside_the_currency_record_keeps_the_record_valid():
    stored_params, stored_info = _as_stored(
        _normalized({"model": "openai/on-prem", "input_cost_per_token": 2e-06, **EUR_AT_1_2})
    )
    with_usd_price: Final = {**stored_params, "output_cost_per_token": 5e-06}

    assert _normalized(with_usd_price, stored_info).litellm_params is with_usd_price


def test_display_prices_in_an_api_model_info_are_not_taken_as_entered_prices():
    normalized: Final = _normalized(
        {"model": "openai/on-prem", "output_cost_per_token": 4e-06, **EUR_AT_1_2},
        {"input_cost_per_token": 9.9e-06, "off_peak_pricing": {"input_cost_per_token": 1e-06}},
        derived_are_echoes=True,
    )

    source: Final = pricing_source(normalized.model_info)
    assert source is not None
    assert set(source.litellm_params) == {"output_cost_per_token"}
    assert set(source.model_info) == {"off_peak_pricing"}
    assert "input_cost_per_token" not in normalized.litellm_params


@pytest.mark.parametrize(
    "rate",
    [
        0,
        -1,
        "abc",
        True,
        [1.2],
        {"rate": 1.2},
        "inf",
        "nan",
        "1e999999999",
        "1e-999999999",
        "9" * 100,
        "1e320",
        "1e-330",
    ],
)
def test_an_unusable_rate_is_refused_with_an_actionable_message(rate):
    error: Final = _refused(
        {
            "model": "openai/on-prem",
            "input_cost_per_token": 1e-06,
            "pricing_currency": "EUR",
            "usd_per_currency_unit": rate,
        }
    )

    assert error.kind == "invalid_rate"
    assert "usd_per_currency_unit" in error.message


@pytest.mark.parametrize(
    ("marker", "kind"),
    [
        ({"pricing_currency": "EUR"}, "invalid_rate"),
        ({"pricing_currency": "USD", "usd_per_currency_unit": 2}, "invalid_rate"),
        ({"pricing_currency": "GBP", "usd_per_currency_unit": 1.3}, "unsupported_currency"),
        ({"pricing_currency": "eur", "usd_per_currency_unit": 1.2}, "unsupported_currency"),
        ({"pricing_currency": ["EUR"], "usd_per_currency_unit": 1.2}, "unsupported_currency"),
        ({"pricing_currency": {"code": "EUR"}, "usd_per_currency_unit": 1.2}, "unsupported_currency"),
        ({"usd_per_currency_unit": 1.2}, "unsupported_currency"),
    ],
)
def test_an_incomplete_or_unknown_currency_is_refused(marker, kind):
    assert _refused({"model": "openai/on-prem", "input_cost_per_token": 1e-06, **marker}).kind == kind


@pytest.mark.parametrize(
    ("price", "kind"),
    [
        (-1, "invalid_price"),
        ("abc", "invalid_price"),
        (True, "invalid_price"),
        ([1e-06], "invalid_price"),
        ("1e999999999", "invalid_price"),
        ("1e-999999999", "invalid_price"),
    ],
)
def test_an_unusable_price_is_refused(price, kind):
    assert _refused({"model": "openai/on-prem", "input_cost_per_token": price, **EUR_AT_1_2}).kind == kind


@pytest.mark.parametrize(("price", "rate"), [(1e300, "1e100"), (1e-300, "1e-100")])
def test_a_price_whose_usd_value_a_float_cannot_hold_is_refused(price, rate):
    error: Final = _refused(
        {
            "model": "openai/on-prem",
            "input_cost_per_token": price,
            "pricing_currency": "EUR",
            "usd_per_currency_unit": rate,
        }
    )

    assert error.kind == "out_of_range"


def test_a_zero_price_stays_zero():
    assert _normalized({"model": "openai/on-prem", "input_cost_per_token": 0, **EUR_AT_1_2}).litellm_params[
        "input_cost_per_token"
    ] == 0.0


def test_sections_that_disagree_are_refused():
    assert _refused(
        {"model": "openai/on-prem", **EUR_AT_1_2}, {"pricing_currency": "HUF", "usd_per_currency_unit": 0.003}
    ).kind == "conflicting_currency"
    assert _refused(
        {"model": "openai/on-prem", "input_cost_per_token": 1e-06, **EUR_AT_1_2}, {"input_cost_per_token": 2e-06}
    ).kind == "conflicting_price"


def test_an_unknown_price_field_is_refused_only_on_a_deployment_that_declares_a_currency():
    unknown: Final = {"model": "openai/on-prem", "input_cost_per_widget": 1e-06}

    assert _refused({**unknown, **EUR_AT_1_2}).kind == "unsupported_field"
    assert _refused(
        {"model": "openai/on-prem", "tiered_pricing": [{"range": [0, 10], "widget_cost": 1.0}], **EUR_AT_1_2}
    ).kind == "unsupported_field"
    assert _normalized(unknown).litellm_params is unknown


def test_a_currency_without_prices_records_nothing():
    normalized: Final = _normalized({"model": "openai/on-prem", **EUR_AT_1_2})

    assert PRICING_SOURCE_KEY not in normalized.model_info
    assert "pricing_currency" not in normalized.litellm_params


def test_a_detached_price_entry_is_unaffected_by_later_changes_to_its_source():
    entry: Final = {
        "input_cost_per_token": 1e-06,
        "tiered_pricing": [{"range": [0, 10], "input_cost_per_token": 1e-06}],
    }
    detached: Final = detached_price_entry({**entry, PRICING_SOURCE_KEY: {"currency": "EUR"}})

    entry["tiered_pricing"][0]["input_cost_per_token"] = 9.0

    assert detached["tiered_pricing"] == [{"range": [0, 10], "input_cost_per_token": 1e-06}]
    assert PRICING_SOURCE_KEY not in detached


def test_a_detached_price_entry_copies_read_only_and_tuple_containers_into_json_shapes_and_keeps_other_values():
    opaque: Final = object()
    windows: Final = ({"hours_utc": (0, 6), "input_cost_per_token": 1e-06},)
    entry: Final = MappingProxyType({"off_peak_pricing": MappingProxyType({"windows": windows}), "opaque": opaque})

    detached: Final = detached_price_entry(entry)

    off_peak: Final = detached["off_peak_pricing"]
    assert isinstance(off_peak, dict)
    assert off_peak == {"windows": [{"hours_utc": [0, 6], "input_cost_per_token": 1e-06}]}
    assert detached["opaque"] is opaque


def test_a_price_table_shared_by_two_fields_is_copied_for_each_of_them():
    shared: Final = [{"range": [0, 10], "input_cost_per_token": 1e-06}]

    detached: Final = detached_price_entry({"tiered_pricing": shared, "mirror": {"tiered_pricing": shared}})
    shared[0]["input_cost_per_token"] = 9.0

    copied: Final = [{"range": [0, 10], "input_cost_per_token": 1e-06}]
    assert (detached["tiered_pricing"], detached["mirror"]) == (copied, {"tiered_pricing": copied})


def test_a_price_value_that_contains_itself_is_refused_instead_of_walked_forever():
    tiers: Final = list[object]([{"range": [0, 10], "input_cost_per_token": 1e-06}])
    tiers.append(tiers)

    with pytest.raises(ValueError, match="contains itself"):
        detached_price_entry({"tiered_pricing": tiers})


def _only_item(level: object, _: int) -> object:
    assert isinstance(level, list) and len(level) == 1
    return level[0]


def test_a_price_value_nested_deeper_than_the_interpreter_recursion_limit_is_still_copied():
    depth: Final = sys.getrecursionlimit() * 2
    nested: Final = functools.reduce(lambda inner, _: [inner], range(depth), 1e-06)

    detached: Final = detached_price_entry({"tiered_pricing": nested})

    assert detached["tiered_pricing"] is not nested
    assert functools.reduce(_only_item, range(depth), detached["tiered_pricing"]) == 1e-06


EUR_DEPLOYMENT: Final = {"model": "openai/on-prem", "input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06}


def _eur_stored() -> tuple[dict[str, object], dict[str, object]]:
    return _as_stored(_normalized({**EUR_DEPLOYMENT, **EUR_AT_1_2}))


def test_an_explicit_currency_edit_reads_prices_in_that_currency_even_when_they_equal_the_old_usd_price():
    edit: Final = _edit(_eur_stored(), {**EUR_AT_1_2, "input_cost_per_token": 2.4e-06})

    assert isinstance(edit, PricingEdit)
    assert edit.litellm_params == {"input_cost_per_token": 2.88e-06, "output_cost_per_token": 4.8e-06}
    assert edit.source is not None
    assert edit.source.litellm_params == {"input_cost_per_token": 2.4e-06, "output_cost_per_token": 4e-06}


def test_a_rate_only_edit_keeps_the_stored_currency_and_reconverts_every_entry():
    edit: Final = _edit(_eur_stored(), {"usd_per_currency_unit": "1.5"})

    assert isinstance(edit, PricingEdit)
    assert edit.litellm_params == {"input_cost_per_token": 3e-06, "output_cost_per_token": 6e-06}
    assert edit.source is not None
    assert (edit.source.currency, edit.source.usd_per_currency_unit) == ("EUR", "1.5")


def test_a_rate_without_a_currency_on_a_usd_deployment_is_refused():
    stored: Final = ({"input_cost_per_token": 2e-06}, {})

    edit: Final = _edit(stored, {"usd_per_currency_unit": "1.5"})

    assert isinstance(edit, PricingCurrencyError) and edit.kind == "unsupported_currency"


def test_a_read_response_sent_back_without_a_currency_changes_nothing():
    stored: Final = _eur_stored()

    assert _edit(stored, dict(stored[0]), dict(stored[1])) is None


def test_a_changed_price_without_a_currency_is_refused_instead_of_guessed():
    edit: Final = _edit(_eur_stored(), {"input_cost_per_token": 9e-06})

    assert isinstance(edit, PricingCurrencyError) and edit.kind == "currency_required"
    assert "input_cost_per_token" in edit.message and "pricing_currency" in edit.message


def test_clearing_a_price_without_a_currency_drops_only_its_entry():
    edit: Final = _edit(_eur_stored(), {}, cleared=frozenset({"output_cost_per_token"}))

    assert isinstance(edit, PricingEdit)
    assert edit.replaced == frozenset({"output_cost_per_token"})
    assert edit.source is not None and edit.source.litellm_params == {"input_cost_per_token": 2e-06}


def test_a_new_currency_needs_every_entered_price_again():
    missing: Final = _edit(
        _eur_stored(), {"pricing_currency": "HUF", "usd_per_currency_unit": "0.003", "input_cost_per_token": 0.00072}
    )
    resent: Final = _edit(
        _eur_stored(),
        {
            "pricing_currency": "HUF",
            "usd_per_currency_unit": "0.003",
            "input_cost_per_token": 0.00072,
            "output_cost_per_token": 0.0012,
        },
    )

    assert isinstance(missing, PricingCurrencyError) and missing.kind == "missing_prices"
    assert "output_cost_per_token" in missing.message
    assert isinstance(resent, PricingEdit)
    assert resent.litellm_params == {"input_cost_per_token": 2.16e-06, "output_cost_per_token": 3.6e-06}


def test_opting_out_drops_the_record_and_keeps_the_usd_prices():
    edit: Final = _edit(_eur_stored(), {}, opts_out=True)

    assert edit == PricingEdit(frozenset(), {}, {}, None)


def test_a_usd_deployment_opting_in_converts_only_the_prices_the_edit_enters():
    stored: Final = ({"input_cost_per_token": 2e-06, "output_cost_per_token": 4e-06}, {})

    edit: Final = _edit(stored, {**EUR_AT_1_2, "input_cost_per_token": 1e-06})

    assert isinstance(edit, PricingEdit)
    assert edit.replaced == frozenset({"input_cost_per_token"})
    assert edit.litellm_params == {"input_cost_per_token": 1.2e-06}


def test_a_usd_deployment_edited_without_a_currency_is_left_to_the_usd_merge():
    assert _edit(({"input_cost_per_token": 2e-06}, {}), {"input_cost_per_token": 3e-06}) is None


def test_a_usd_model_info_price_sent_back_beside_a_litellm_params_currency_is_not_converted_again():
    stored: Final = _as_stored(
        _normalized(
            {"model": "openai/on-prem", "input_cost_per_token": 2e-06, **EUR_AT_1_2},
            {"off_peak_pricing": {"hours_utc": "00:00-06:00", "input_cost_per_token": 1e-06}},
        )
    )

    edit: Final = _edit(
        stored,
        {**EUR_AT_1_2, "input_cost_per_token": 3e-06},
        {"off_peak_pricing": stored[1]["off_peak_pricing"]},
    )

    assert isinstance(edit, PricingEdit)
    assert edit.model_info == {"off_peak_pricing": {"hours_utc": "00:00-06:00", "input_cost_per_token": 1.2e-06}}
    assert edit.litellm_params == {"input_cost_per_token": 3.6e-06}


def test_a_zeroed_price_on_a_deployment_without_reserved_capacity_does_not_match_its_record():
    stored_params, stored_info = _eur_stored()

    error: Final = _refused({**stored_params, "input_cost_per_token": 0.0}, stored_info)

    assert error.kind == "invalid_source"


def test_naming_the_stored_currency_without_a_rate_keeps_the_stored_rate():
    edit: Final = _edit(_eur_stored(), {"pricing_currency": "EUR", "input_cost_per_token": 3e-06})

    assert isinstance(edit, PricingEdit)
    assert edit.litellm_params == {"input_cost_per_token": 3.6e-06, "output_cost_per_token": 4.8e-06}
    assert edit.source is not None and edit.source.usd_per_currency_unit == "1.2"


def test_a_model_info_price_changed_without_a_model_info_currency_is_refused_instead_of_guessed():
    stored: Final = _as_stored(
        _normalized(
            {"model": "openai/on-prem", "input_cost_per_token": 2e-06, **EUR_AT_1_2},
            {"cost_per_ptu_per_hour": 10},
        )
    )

    edit: Final = _edit(stored, {**EUR_AT_1_2, "input_cost_per_token": 3e-06}, {"cost_per_ptu_per_hour": 15})

    assert isinstance(edit, PricingCurrencyError) and edit.kind == "currency_required"
    assert "cost_per_ptu_per_hour" in edit.message


def test_a_model_info_price_sent_with_a_model_info_currency_is_read_in_that_currency():
    stored: Final = _as_stored(
        _normalized(
            {"model": "openai/on-prem", "input_cost_per_token": 2e-06, **EUR_AT_1_2},
            {"cost_per_ptu_per_hour": 10},
        )
    )

    edit: Final = _edit(stored, {}, {**EUR_AT_1_2, "cost_per_ptu_per_hour": 15})

    assert isinstance(edit, PricingEdit)
    assert edit.model_info == {"cost_per_ptu_per_hour": 18.0}
    assert edit.litellm_params == {"input_cost_per_token": 2.4e-06}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tiered_pricing", "not-a-list"),
        ("output_cost_per_video_clip", ["5s"]),
    ],
)
def test_a_price_table_of_the_wrong_shape_is_refused(field, value):
    assert _refused({"model": "openai/on-prem", field: value, **EUR_AT_1_2}).kind == "invalid_price"


def test_an_off_peak_block_that_is_not_an_object_is_refused():
    assert _refused({"model": "openai/on-prem", **EUR_AT_1_2}, {"off_peak_pricing": "16:30-00:30"}).kind == (
        "invalid_price"
    )


def test_an_unknown_currency_declared_in_model_info_is_refused():
    assert _refused({"model": "openai/on-prem"}, {"pricing_currency": "GBP"}).kind == "unsupported_currency"


def test_an_unknown_price_field_beside_a_model_info_currency_is_refused():
    assert _refused({"model": "openai/on-prem"}, {"input_cost_per_widget": 1e-06, **EUR_AT_1_2}).kind == (
        "unsupported_field"
    )


@pytest.mark.parametrize(
    "tampered",
    [{"currency": "GBP"}, {"usd_per_currency_unit": "0"}, {"revision": "0000000000000000"}],
    ids=["unreadable-record", "unusable-rate", "edited-record"],
)
def test_a_currency_record_that_cannot_be_trusted_is_refused(tampered):
    stored_params, stored_info = _eur_stored()

    record: Final = {**stored_info["pricing_source"], **tampered}

    error: Final = _refused(stored_params, {**stored_info, "pricing_source": record})

    assert error.kind == "invalid_source"


def test_a_rehashed_currency_record_whose_entered_prices_no_longer_convert_is_refused():
    from litellm.litellm_core_utils.deployment_pricing_currency import PricingCurrency, _Record, _revision

    stored_params, stored_info = _eur_stored()
    entered: Final = {"input_cost_per_token": 1e300}
    record: Final = {
        **stored_info["pricing_source"],
        "usd_per_currency_unit": "1e10",
        "litellm_params": entered,
        "model_info": {},
        "revision": _revision(PricingCurrency.EUR, "1e10", _Record(entered, {})),
    }

    error: Final = _refused(stored_params, {**stored_info, "pricing_source": record})

    assert error.kind == "invalid_source"


def test_clearing_a_price_on_a_record_with_an_unusable_rate_is_refused():
    stored_params, stored_info = _eur_stored()
    broken: Final = {**stored_info, "pricing_source": {**stored_info["pricing_source"], "usd_per_currency_unit": "abc"}}

    edit: Final = _edit((stored_params, broken), {}, cleared=frozenset({"output_cost_per_token"}))

    assert isinstance(edit, PricingCurrencyError) and edit.kind == "invalid_source"


@pytest.mark.parametrize(
    ("patch_params", "patch_info", "kind"),
    [
        ({**EUR_AT_1_2, "input_cost_per_widget": 1e-06}, {}, "unsupported_field"),
        ({}, {**EUR_AT_1_2, "output_cost_per_widget": 1e-06}, "unsupported_field"),
        ({**EUR_AT_1_2, "input_cost_per_token": -1}, {}, "invalid_price"),
        ({"input_cost_per_widget": 1e-06}, {}, "unsupported_field"),
        ({}, {"cost_per_ptu_per_hour": 15}, "currency_required"),
    ],
    ids=[
        "unknown-params-price",
        "unknown-model-info-price",
        "negative-price",
        "unknown-params-price-without-currency",
        "model-info-price-changed-without-currency",
    ],
)
def test_an_edit_with_an_unusable_price_is_refused(patch_params, patch_info, kind):
    edit: Final = _edit(_eur_stored(), patch_params, patch_info)

    assert isinstance(edit, PricingCurrencyError) and edit.kind == kind


@pytest.mark.parametrize(
    "rate",
    ["1e300", "1e-300", "1.2345678901234567890123456789012", "1200", "1.2"],
    ids=["huge", "tiny", "33-significant-digits", "whole", "ordinary"],
)
def test_a_stored_rate_is_the_accepted_rate_exactly_and_reloads(rate):
    from decimal import Decimal

    stored_params, stored_info = _as_stored(
        _normalized(
            {
                "model": "openai/on-prem",
                "input_cost_per_token": 1.8e-06,
                "output_cost_per_token": 3.6e-06,
                "pricing_currency": "EUR",
                "usd_per_currency_unit": rate,
            }
        )
    )

    stored_rate: Final = stored_info["pricing_source"]["usd_per_currency_unit"]
    assert Decimal(stored_rate) == Decimal(rate)
    assert len(stored_rate) <= 64
    assert _normalized(stored_params, stored_info).litellm_params is stored_params


def test_ordinary_rates_keep_their_plain_stored_form():
    from litellm.litellm_core_utils.deployment_pricing_currency import canonical_rate
    from decimal import Decimal

    stored: Final = [canonical_rate(Decimal(rate)) for rate in ("1.2", "0.003", "1200", "1.50")]

    assert stored == ["1.2", "0.003", "1200", "1.5"]


@pytest.mark.parametrize(
    "rate",
    [
        "1." + "7" * 56 + "E+300",
        "1" * 57 + "E-250",
        "0." + "0" * 30 + "1" * 32,
    ],
    ids=["long-mantissa-huge-exponent", "long-digits-tiny-exponent", "long-plain-fraction"],
)
def test_every_accepted_rate_is_stored_in_a_form_its_own_reader_accepts(rate):
    from decimal import Decimal

    from litellm.litellm_core_utils.deployment_pricing_currency import canonical_rate

    assert len(rate) <= 64
    stored: Final = canonical_rate(Decimal(rate))

    assert len(stored) <= 64
    assert Decimal(stored) == Decimal(rate)


def test_a_zero_price_at_an_extreme_rate_stays_zero_and_reloads():
    stored_params, stored_info = _as_stored(
        _normalized(
            {
                "model": "openai/on-prem",
                "input_cost_per_token": 0,
                "pricing_currency": "EUR",
                "usd_per_currency_unit": "1e300",
            }
        )
    )

    assert stored_params["input_cost_per_token"] == 0.0
    assert _normalized(stored_params, stored_info).litellm_params is stored_params


@pytest.mark.parametrize(("price", "rate"), [(1e10, "1e300"), (1e-30, "1e-300")], ids=["overflow", "underflow"])
def test_a_price_an_extreme_rate_cannot_represent_is_refused_before_anything_is_stored(price, rate):
    error: Final = _refused(
        {
            "model": "openai/on-prem",
            "input_cost_per_token": price,
            "pricing_currency": "EUR",
            "usd_per_currency_unit": rate,
        }
    )

    assert error.kind == "out_of_range"


@pytest.mark.parametrize("rate", ["5e-324", "1.7976931348623157e308"], ids=["smallest-subnormal", "largest-double"])
def test_a_zero_price_at_the_edge_of_the_double_range_is_stored_and_reloads(rate):
    from decimal import Decimal

    stored_params, stored_info = _as_stored(
        _normalized(
            {
                "model": "openai/on-prem",
                "input_cost_per_token": 0,
                "pricing_currency": "EUR",
                "usd_per_currency_unit": rate,
            }
        )
    )

    assert Decimal(stored_info["pricing_source"]["usd_per_currency_unit"]) == Decimal(rate)
    assert _normalized(stored_params, stored_info).litellm_params is stored_params


@pytest.mark.parametrize(
    "rate", ["1e-325", "1.8e308", "1e309"], ids=["below-subnormal", "rounds-to-infinity", "overflow"]
)
def test_a_rate_outside_the_double_range_is_refused(rate):
    error: Final = _refused(
        {
            "model": "openai/on-prem",
            "input_cost_per_token": 0,
            "pricing_currency": "EUR",
            "usd_per_currency_unit": rate,
        }
    )

    assert error.kind == "invalid_rate"
    assert "1.7976931348623157e308" in error.message


def test_an_off_peak_block_in_litellm_params_is_kept_as_sent_and_priced_only_from_model_info():
    ignored_block: Final = {"hours_utc": "00:00-00:00", "input_cost_per_token": 1e-08}
    normalized: Final = _normalized(
        {"model": "openai/on-prem", "input_cost_per_token": 2e-06, "off_peak_pricing": ignored_block, **EUR_AT_1_2},
        {"off_peak_pricing": {"hours_utc": "00:00-06:00", "input_cost_per_token": 1e-06}},
    )
    stored_params, stored_info = _as_stored(normalized)

    assert stored_params["off_peak_pricing"] == ignored_block
    assert stored_info["off_peak_pricing"] == {"hours_utc": "00:00-06:00", "input_cost_per_token": 1.2e-06}
    assert "off_peak_pricing" not in stored_info["pricing_source"]["litellm_params"]
    assert _normalized(stored_params, stored_info).model_info is stored_info


_IGNORED_PARAMS_OFF_PEAK: Final = {"hours_utc": "00:00-00:00", "input_cost_per_token": 1e-08}


def _stored_with_ignored_params_off_peak() -> tuple[dict[str, object], dict[str, object]]:
    return _as_stored(
        _normalized(
            {**EUR_DEPLOYMENT, "off_peak_pricing": _IGNORED_PARAMS_OFF_PEAK, **EUR_AT_1_2},
            {"off_peak_pricing": {"hours_utc": "00:00-06:00", "input_cost_per_token": 1e-06}},
        )
    )


def test_a_rate_only_edit_reconverts_the_model_info_off_peak_block_and_not_an_ignored_params_one():
    edit: Final = _edit(_stored_with_ignored_params_off_peak(), {"usd_per_currency_unit": "1.5"})

    assert isinstance(edit, PricingEdit) and edit.source is not None
    assert edit.model_info["off_peak_pricing"] == {"hours_utc": "00:00-06:00", "input_cost_per_token": 1.5e-06}
    assert "off_peak_pricing" not in edit.litellm_params
    assert "off_peak_pricing" not in edit.source.litellm_params


def test_sending_back_a_row_with_an_ignored_params_off_peak_block_without_a_currency_changes_nothing():
    stored: Final = _stored_with_ignored_params_off_peak()

    assert _edit(stored, dict(stored[0]), dict(stored[1])) is None
