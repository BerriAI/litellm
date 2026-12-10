from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from decimal import Decimal

import polars as pl
import pytest

from litellm.integrations.focus.schema import FOCUS_NORMALIZED_SCHEMA
from litellm.integrations.focus.serializers import FocusCsvSerializer, FocusParquetSerializer
from litellm.integrations.focus.spend_logs_database import SPEND_LOG_BUCKET_SCHEMA
from litellm.integrations.focus.spend_logs_transformer import (
    FOCUS_SPEND_LOGS_SCHEMA,
    FocusSpendLogsTransformer,
    prices_cache_writes,
)


def _bucket(**overrides: object) -> dict[str, object]:
    return {
        "charge_period_start": "2026-05-25T00:00:00Z",
        "charge_period_end": "2026-05-26T00:00:00Z",
        "principal_id": "hermes",
        "principal_name": "Hermes Agent",
        "principal_email": "hermes@example.test",
        "credential_id": "33b20aab1a63380e19e8",
        "credential_name": "hermes-primary",
        "model": "openai/gpt-5.4-mini",
        "model_id": "deployment-1",
        "model_group": "gpt-5.4-mini",
        "custom_llm_provider": "openai",
        "team_id": "team-1",
        "team_alias": "Agents",
        "organization_id": "org-1",
        "organization_alias": "Research",
        "service_tier": "default",
        "request_tags": '["prod"]',
        "meter": "Input Tokens",
        "quantity": 4000,
        "list_cost": 0.003,
        "contracted_cost": 0.0027,
        "billed_cost": 0.00297,
    } | overrides


def _transform(*buckets: dict[str, object]) -> pl.DataFrame:
    return FocusSpendLogsTransformer().transform(pl.DataFrame(list(buckets), schema=SPEND_LOG_BUCKET_SCHEMA))


def _row(**overrides: object) -> dict[str, object]:
    return _transform(_bucket(**overrides)).row(0, named=True)


def _token_properties(row: dict[str, object]) -> dict[str, str]:
    details = json.loads(str(row["SkuPriceDetails"]))
    return {key: value for key, value in details.items() if key.startswith("Token")}


def test_token_bucket_maps_onto_every_focus_column() -> None:
    row = _row()

    assert {**row, "RequesterDetails": json.loads(row["RequesterDetails"]), "Tags": json.loads(row["Tags"])} == {
        "AvailabilityZone": None,
        "BilledCost": Decimal("0.00297"),
        "BillingAccountId": "33b20aab1a63380e19e8",
        "BillingAccountName": "hermes-primary",
        "BillingAccountType": "API Key",
        "BillingCurrency": "USD",
        "BillingPeriodEnd": datetime(2026, 6, 1, tzinfo=timezone.utc),
        "BillingPeriodStart": datetime(2026, 5, 1, tzinfo=timezone.utc),
        "ChargeCategory": "Usage",
        "ChargeClass": None,
        "ChargeDescription": "openai/gpt-5.4-mini Input Tokens",
        "ChargeFrequency": "Usage-Based",
        "ChargePeriodEnd": datetime(2026, 5, 26, tzinfo=timezone.utc),
        "ChargePeriodStart": datetime(2026, 5, 25, tzinfo=timezone.utc),
        "ConsumedQuantity": Decimal(4000),
        "ConsumedUnit": "Tokens",
        "ContractedCost": Decimal("0.0027"),
        "ContractedUnitPrice": Decimal("0.000000675"),
        "CredentialId": "33b20aab1a63380e19e8",
        "EffectiveCost": Decimal("0.00297"),
        "HostProviderName": "openai",
        "InvoiceId": None,
        "InvoiceIssuerName": "openai",
        "ListCost": Decimal("0.003"),
        "ListUnitPrice": Decimal("0.00000075"),
        "PricingCategory": "Standard",
        "PricingCurrency": "USD",
        "PricingCurrencyContractedUnitPrice": Decimal("0.000000675"),
        "PricingCurrencyEffectiveCost": Decimal("0.00297"),
        "PricingCurrencyListUnitPrice": Decimal("0.00000075"),
        "PricingQuantity": Decimal(4000),
        "PricingUnit": "Tokens",
        "PrincipalId": "hermes",
        "RegionId": None,
        "RegionName": None,
        "RequesterDetails": [
            {"key": "Principal", "value": {"Type": "User", "Name": "Hermes Agent", "Email": "hermes@example.test"}},
            {"key": "Credential", "value": {"Type": "API Key", "Name": "hermes-primary"}},
        ],
        "ResourceId": "deployment-1",
        "ResourceName": "gpt-5.4-mini",
        "ResourceType": "LiteLLM Deployment",
        "ServiceCategory": "AI and Machine Learning",
        "ServiceName": "gpt-5.4-mini",
        "ServiceProviderName": "openai",
        "ServiceSubcategory": "Generative AI",
        "SkuId": "openai/gpt-5.4-mini/input-tokens",
        "SkuMeter": "Input Tokens",
        "SkuPriceDetails": '{"ModelId":"gpt-5.4-mini","TokenDirection":"Input","x_ServiceTier":"default"}',
        "SkuPriceId": "openai/gpt-5.4-mini/input-tokens/default",
        "SubAccountId": "team-1",
        "SubAccountName": "Agents",
        "SubAccountType": "Team",
        "Tags": {
            "prod": True,
            "team_id": "team-1",
            "team_alias": "Agents",
            "organization_id": "org-1",
            "organization_alias": "Research",
            "user_id": "hermes",
            "user_email": "hermes@example.test",
            "api_key_alias": "hermes-primary",
            "model": "openai/gpt-5.4-mini",
            "model_group": "gpt-5.4-mini",
            "custom_llm_provider": "openai",
        },
    }


def test_columns_follow_the_daily_export_order_with_sku_meter_added() -> None:
    names = tuple(_transform(_bucket()).columns)

    assert tuple(name for name in names if name != "SkuMeter") == tuple(FOCUS_NORMALIZED_SCHEMA.names())
    assert names[names.index("SkuId") + 1] == "SkuMeter"


def test_empty_input_still_carries_the_full_schema() -> None:
    assert _transform().schema == FOCUS_SPEND_LOGS_SCHEMA


def test_sku_id_is_the_same_whether_or_not_the_model_carries_the_provider_prefix() -> None:
    prefixed = _row(model="hosted_vllm/spark", custom_llm_provider="hosted_vllm")
    bare = _row(model="spark", custom_llm_provider="hosted_vllm")

    assert prefixed["SkuId"] == bare["SkuId"] == "hosted_vllm/spark/input-tokens"


def test_model_id_is_the_same_whether_or_not_the_model_carries_the_provider_prefix() -> None:
    prefixed = _row(model="openai/gpt-4o")
    bare = _row(model="gpt-4o")

    assert json.loads(prefixed["SkuPriceDetails"]) == json.loads(bare["SkuPriceDetails"])
    assert json.loads(bare["SkuPriceDetails"])["ModelId"] == "gpt-4o"


def test_rows_without_a_deployment_have_no_resource() -> None:
    row = _row(model_id=None)

    assert (row["ResourceId"], row["ResourceName"], row["ResourceType"]) == (None, None, None)


def test_rows_without_a_key_or_team_leave_the_account_columns_empty() -> None:
    row = _row(credential_id=None, credential_name=None, team_id=None, team_alias=None)

    assert (
        row["BillingAccountId"],
        row["BillingAccountType"],
        row["SubAccountId"],
        row["SubAccountType"],
    ) == (None, None, None, None)


@pytest.mark.parametrize(
    ("overrides", "expected"),
    (
        (
            {"principal_name": None, "principal_email": None, "credential_name": None},
            [{"key": "Principal", "value": {"Type": "User"}}, {"key": "Credential", "value": {"Type": "API Key"}}],
        ),
        (
            {"principal_id": None, "credential_id": "litellm_proxy_master_key", "credential_name": None},
            [{"key": "Credential", "value": {"Type": "Master Key"}}],
        ),
        (
            {"principal_id": None, "credential_id": "litellm-internal-health-check"},
            [{"key": "Credential", "value": {"Type": "Service Account Key", "Name": "hermes-primary"}}],
        ),
        (
            {"credential_id": None},
            [{"key": "Principal", "value": {"Type": "User", "Name": "Hermes Agent", "Email": "hermes@example.test"}}],
        ),
    ),
)
def test_requester_details_only_carry_entries_for_known_identities(
    overrides: dict[str, object], expected: list[dict[str, object]]
) -> None:
    assert json.loads(_row(**overrides)["RequesterDetails"]) == expected


def test_requester_details_are_null_without_principal_or_credential() -> None:
    row = _row(principal_id=None, credential_id=None)

    assert (row["PrincipalId"], row["CredentialId"], row["RequesterDetails"]) == (None, None, None)


def test_the_longest_user_agent_tag_becomes_user_agent() -> None:
    tags = json.loads(
        _row(request_tags='["User-Agent: AsyncOpenAI", "User-Agent: AsyncOpenAI/Python 2.36.0", "prod"]')["Tags"]
    )

    assert (tags["user_agent"], tags["prod"], "User-Agent: AsyncOpenAI" in tags) == (
        "AsyncOpenAI/Python 2.36.0",
        True,
        False,
    )


def test_only_non_empty_string_request_tags_reach_the_tags() -> None:
    tags = json.loads(_row(request_tags='["prod", "", {"a": 1}, true, 7]')["Tags"])

    assert [key for key, value in tags.items() if value is True] == ["prod"]


def test_usage_keys_win_over_a_request_tag_with_the_same_name() -> None:
    assert json.loads(_row(request_tags='["team_id"]')["Tags"])["team_id"] == "team-1"


def test_other_usage_is_priced_per_request() -> None:
    row = _row(meter="Other Usage", quantity=2, list_cost=0.02, contracted_cost=0.02, billed_cost=0.02)

    assert (row["PricingUnit"], row["ConsumedUnit"], row["ListUnitPrice"], row["SkuId"]) == (
        "Requests",
        "Requests",
        Decimal("0.01"),
        "openai/gpt-5.4-mini/other-usage",
    )


def test_requests_meter_counts_requests_at_no_cost() -> None:
    row = _row(meter="Requests", quantity=3, list_cost=0.0, contracted_cost=0.0, billed_cost=0.0)

    assert (row["PricingUnit"], row["ConsumedQuantity"], row["ListCost"], row["ListUnitPrice"], row["SkuId"]) == (
        "Requests",
        Decimal(3),
        Decimal(0),
        Decimal(0),
        "openai/gpt-5.4-mini/requests",
    )


def test_unit_prices_are_null_when_no_quantity_was_recorded() -> None:
    row = _row(quantity=0)

    assert (row["ListUnitPrice"], row["ContractedUnitPrice"]) == (None, None)


def test_service_tier_reaches_the_sku_price() -> None:
    row = _row(service_tier="flex")

    assert (row["SkuPriceId"], json.loads(row["SkuPriceDetails"])["x_ServiceTier"]) == (
        "openai/gpt-5.4-mini/input-tokens/flex",
        "flex",
    )


@pytest.mark.parametrize(
    ("meter", "expected"),
    (
        ("Input Tokens", {"TokenDirection": "Input", "TokenCacheAction": "Uncached"}),
        ("Cached Input Tokens", {"TokenDirection": "Input", "TokenCacheAction": "Read"}),
        ("Cache Write Tokens", {"TokenDirection": "Input", "TokenCacheAction": "Write"}),
        ("Output Tokens", {"TokenDirection": "Output"}),
        ("Requests", {}),
        ("Other Usage", {}),
    ),
)
def test_sku_price_details_carry_only_the_token_properties_the_meter_allows(
    meter: str, expected: dict[str, str]
) -> None:
    frame = pl.DataFrame([_bucket(meter=meter)], schema=SPEND_LOG_BUCKET_SCHEMA)
    row = FocusSpendLogsTransformer(cache_writes_priced=lambda *_: True).transform(frame).row(0, named=True)

    assert _token_properties(row) == expected


def test_input_tokens_carry_no_cache_action_when_the_model_bills_cache_writes_as_input() -> None:
    frame = pl.DataFrame([_bucket(meter="Input Tokens")], schema=SPEND_LOG_BUCKET_SCHEMA)
    row = FocusSpendLogsTransformer(cache_writes_priced=lambda *_: False).transform(frame).row(0, named=True)

    assert _token_properties(row) == {"TokenDirection": "Input"}


@pytest.mark.parametrize(
    ("model", "provider", "priced"),
    (
        ("anthropic/claude-sonnet-4-5", "anthropic", True),
        ("azure/gpt-4o", "azure", False),
        ("deepseek-chat", "deepseek", False),
        ("unmapped-model", "openai", False),
        ("claude-sonnet-4-5", None, False),
    ),
)
def test_cache_write_pricing_comes_from_the_model_price_map(model: str, provider: str | None, priced: bool) -> None:
    assert prices_cache_writes(model, provider) is priced


def test_service_name_falls_back_to_the_model_without_a_model_group() -> None:
    assert (_row(model_group=None)["ServiceName"], _row(model_group=None, model=None)["ServiceName"]) == (
        "openai/gpt-5.4-mini",
        "unknown-model",
    )


def test_billing_period_rolls_over_the_year_end() -> None:
    row = _row(charge_period_start="2026-12-31T23:00:00Z", charge_period_end="2027-01-01T00:00:00Z")

    assert (row["BillingPeriodStart"], row["BillingPeriodEnd"]) == (
        datetime(2026, 12, 1, tzinfo=timezone.utc),
        datetime(2027, 1, 1, tzinfo=timezone.utc),
    )


def test_sub_micro_dollar_costs_keep_ten_decimal_places() -> None:
    assert _row(billed_cost=0.0000001234)["BilledCost"] == Decimal("0.0000001234")


def test_parquet_stores_charge_periods_as_utc_timestamps() -> None:
    payload = FocusParquetSerializer().serialize(_transform(_bucket()))

    assert pl.read_parquet(io.BytesIO(payload)).select("ChargePeriodStart", "ChargePeriodEnd").row(0) == (
        datetime(2026, 5, 25, tzinfo=timezone.utc),
        datetime(2026, 5, 26, tzinfo=timezone.utc),
    )


def test_csv_writes_charge_periods_as_iso_8601_utc() -> None:
    rows = pl.read_csv(io.BytesIO(FocusCsvSerializer().serialize(_transform(_bucket()))), infer_schema=False)

    assert rows.select("ChargePeriodStart", "ChargePeriodEnd").row(0) == (
        "2026-05-25T00:00:00Z",
        "2026-05-26T00:00:00Z",
    )
