from __future__ import annotations

from collections.abc import Mapping

import pytest
from pydantic import ValidationError

from litellm.integrations.focus.settings import (
    FocusBillingSettings,
    FocusExportSettings,
    parse_focus_export_settings,
)


def _parse(environ: Mapping[str, str] | None = None, block: object = None) -> FocusExportSettings:
    return parse_focus_export_settings(environ=environ or {}, block=block)


def test_nothing_set_keeps_the_default_daily_export() -> None:
    assert _parse() == FocusExportSettings(
        source="daily_spend", data_granularity="daily", provider_entity_names=False, billing=None
    )


def test_env_switches_are_read_case_and_space_insensitively() -> None:
    settings = _parse(
        {
            "FOCUS_SOURCE": " Spend_Logs ",
            "FOCUS_DATA_GRANULARITY": "HOURLY",
            "FOCUS_PROVIDER_ENTITY_NAMES": "True",
        }
    )

    assert (settings.source, settings.data_granularity, settings.provider_entity_names) == (
        "spend_logs",
        "hourly",
        True,
    )


def test_blank_env_values_are_ignored() -> None:
    assert _parse({"FOCUS_SOURCE": " ", "FOCUS_PROVIDER_ENTITY_NAMES": ""}) == FocusExportSettings()


def test_the_config_block_wins_over_the_env() -> None:
    settings = _parse(
        {"FOCUS_SOURCE": "spend_logs", "FOCUS_PROVIDER_ENTITY_NAMES": "true"},
        {"source": "daily_spend", "provider_entity_names": False},
    )

    assert (settings.source, settings.provider_entity_names) == ("daily_spend", False)


def test_env_fills_switches_the_block_leaves_out() -> None:
    settings = _parse({"FOCUS_SOURCE": "spend_logs"}, {"billing_account_id": "acct-1"})

    assert (settings.source, settings.billing is not None) == ("spend_logs", True)


@pytest.mark.parametrize(
    ("environ", "block"),
    (
        ({"FOCUS_SOURCE": "warehouse"}, None),
        ({"FOCUS_DATA_GRANULARITY": "weekly"}, None),
        ({"FOCUS_PROVIDER_ENTITY_NAMES": "sometimes"}, None),
        ({}, {"version": "1.5"}),
        ({}, {"billed_by": "nobody", "billing_account_id": "acct-1"}),
    ),
)
def test_unknown_values_and_keys_are_rejected(environ: Mapping[str, str], block: object) -> None:
    with pytest.raises(ValidationError):
        _parse(environ, block)


def test_hourly_granularity_needs_the_spend_logs_source() -> None:
    with pytest.raises(ValueError, match="FOCUS_SOURCE=spend_logs"):
        _parse({"FOCUS_DATA_GRANULARITY": "hourly"})


def test_billing_names_default_to_their_ids() -> None:
    settings = _parse(block={"billing_account_id": "acct-1", "sub_account_id": "sub-1"})

    assert settings.billing == FocusBillingSettings(
        billing_account_id="acct-1",
        billing_account_name="acct-1",
        billed_by="operator",
        sub_account_id="sub-1",
        sub_account_name="sub-1",
    )


def test_the_full_billing_block_is_carried_through() -> None:
    block = {
        "billing_account_id": "acct-1",
        "billing_account_name": "Example AI Platform",
        "sub_account_id": "sub-1",
        "sub_account_name": "Research",
        "billed_by": "vendor",
        "invoice_issuer_name": "Reseller Inc",
        "region_id": "us-east",
        "region_name": "US East",
    }

    assert _parse(block=block).billing == FocusBillingSettings(**block)


@pytest.mark.parametrize(
    ("block", "message"),
    (
        ({"billing_account_name": "Example AI Platform"}, "need billing_account_id"),
        ({"billed_by": "vendor"}, "need billing_account_id"),
        ({"billing_account_id": "acct-1", "region_id": "us-east"}, "set together"),
        ({"billing_account_id": "acct-1", "sub_account_name": "Research"}, "needs sub_account_id"),
    ),
)
def test_incomplete_billing_blocks_are_rejected(block: Mapping[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _parse(block=block)
