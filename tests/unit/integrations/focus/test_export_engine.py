from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal
from types import MappingProxyType

import polars as pl

from litellm.integrations.focus.database import FocusLiteLLMDatabase
from litellm.integrations.focus.destinations import FocusTimeWindow
from litellm.integrations.focus.destinations.factory import FocusDestinationFactory
from litellm.integrations.focus.export_engine import FocusExportEngine
from litellm.integrations.focus.serializers import FocusParquetSerializer
from litellm.integrations.focus.overrides import FocusDeploymentOverrides
from litellm.integrations.focus.settings import FocusBillingSettings, FocusExportSettings
from litellm.integrations.focus.spend_logs_database import SPEND_LOG_BUCKET_SCHEMA
from litellm.integrations.focus.transformer import FocusTransformer


def _vantage_csv_engine() -> FocusExportEngine:
    return FocusExportEngine(
        provider="vantage",
        export_format="csv",
        prefix="exports",
        destination_config={"api_key": "test-key", "integration_token": "test-token"},
    )


def test_legacy_engine_properties_forward_to_public_storage():
    engine = _vantage_csv_engine()

    replacement_destination = FocusDestinationFactory.create(
        provider="vantage",
        prefix="replacement",
        config={"api_key": "test-key", "integration_token": "test-token"},
    )
    engine._destination = replacement_destination
    assert engine._destination is engine.destination is replacement_destination

    replacement_serializer = FocusParquetSerializer()
    engine._serializer = replacement_serializer
    assert engine._serializer is engine.serializer is replacement_serializer

    replacement_transformer = FocusTransformer()
    engine._transformer = replacement_transformer
    assert engine._transformer is engine.transformer is replacement_transformer

    replacement_database = FocusLiteLLMDatabase()
    engine._database = replacement_database
    assert engine._database is engine.database is replacement_database


def test_build_filename_uses_the_window_and_serializer_format():
    engine = _vantage_csv_engine()
    window = FocusTimeWindow(
        start_time=datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        end_time=datetime(2024, 1, 2, 4, 5, 6, tzinfo=timezone.utc),
        frequency="hourly",
    )

    assert engine.build_filename(window) == "usage_20240102T030405Z_20240102T040506Z.csv"


class _FixedUsage:
    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame

    async def get_usage_data(
        self, *, limit: int | None = None, start_time_utc: datetime | None = None, end_time_utc: datetime | None = None
    ) -> pl.DataFrame:
        return self.frame


class _RecordingDestination:
    def __init__(self) -> None:
        self.filenames: list[str] = []  # mutable-ok: records deliveries for assertions

    async def deliver(self, *, content: bytes, time_window: FocusTimeWindow, filename: str) -> None:
        self.filenames.append(filename)


HOUR = FocusTimeWindow(
    start_time=datetime(2026, 5, 25, 6, tzinfo=timezone.utc),
    end_time=datetime(2026, 5, 25, 7, tzinfo=timezone.utc),
    frequency="hourly",
)


async def test_upload_window_returns_the_rows_it_wrote() -> None:
    engine = _engine(FocusExportSettings(source="spend_logs", data_granularity="hourly"))
    destination = _RecordingDestination()
    engine.database = _FixedUsage(_spend_logs(SPEND_LOG_BUCKET, {**SPEND_LOG_BUCKET, "meter": "Output Tokens"}))
    engine.destination = destination

    assert await engine.upload_window(window=HOUR, limit=None) == 2
    assert destination.filenames == ["usage_20260525T060000Z_20260525T070000Z.csv"]


async def test_upload_window_writes_no_file_for_a_window_without_usage() -> None:
    engine = _engine(FocusExportSettings(source="spend_logs", data_granularity="hourly"))
    destination = _RecordingDestination()
    engine.database = _FixedUsage(_spend_logs())
    engine.destination = destination

    assert await engine.upload_window(window=HOUR, limit=None) == 0
    assert destination.filenames == []


def test_export_aggregates_compute_values_and_handle_missing_columns():
    frame = pl.DataFrame(
        {
            "spend": [1.5, 2.5, 1.0],
            "team_id": ["team-a", "team-a", "team-b"],
        }
    )

    assert FocusExportEngine.sum_column(frame, "spend") == 5.0
    assert FocusExportEngine.count_unique(frame, "team_id") == 2
    assert FocusExportEngine.sum_column(frame, "missing") == 0.0
    assert FocusExportEngine.count_unique(frame, "missing") == 0
    assert FocusExportEngine.sum_column(pl.DataFrame(), "spend") == 0.0
    assert FocusExportEngine.count_unique(pl.DataFrame(), "team_id") == 0


DAILY_ROWS = (
    {
        "date": "2026-05-25",
        "user_id": "u1",
        "api_key": "a" * 64,
        "api_key_alias": "my-key",
        "model": "gpt-4o",
        "model_group": "gpt-4o",
        "custom_llm_provider": "openai",
        "spend": 0.05,
        "api_requests": 3,
        "team_id": "team1",
        "team_alias": "Engineering",
        "user_email": "user@example.com",
    },
    {
        "date": "2026-05-25",
        "user_id": None,
        "api_key": "b" * 64,
        "api_key_alias": None,
        "model": "spark",
        "model_group": "spark",
        "custom_llm_provider": "hosted_vllm",
        "spend": 0.0,
        "api_requests": 9,
        "team_id": None,
        "team_alias": None,
        "user_email": None,
    },
)

SPEND_LOG_BUCKET = {
    "charge_period_start": "2026-05-25T00:00:00Z",
    "charge_period_end": "2026-05-26T00:00:00Z",
    "principal_id": "hermes",
    "principal_name": None,
    "principal_email": None,
    "credential_id": "33b20aab1a63380e19e8",
    "credential_name": "hermes-primary",
    "model": "openai/gpt-5.4-mini",
    "model_id": "deployment-1",
    "model_group": "gpt-5.4-mini",
    "custom_llm_provider": "openai",
    "team_id": "team-1",
    "team_alias": "Agents",
    "service_tier": "default",
    "request_tags": "[]",
    "meter": "Input Tokens",
    "quantity": 4000,
    "list_cost": 0.003,
    "contracted_cost": 0.0027,
    "billed_cost": 0.00297,
}

BILLING = FocusBillingSettings(billing_account_id="billing-1", billing_account_name="Example AI Platform")


def _engine(
    settings: FocusExportSettings,
    overrides: Mapping[str, FocusDeploymentOverrides] = MappingProxyType({}),
) -> FocusExportEngine:
    return FocusExportEngine(
        provider="vantage",
        export_format="csv",
        prefix="exports",
        destination_config={"api_key": "test-key", "integration_token": "test-token"},
        settings=settings,
        resolve_overrides=overrides.get,
    )


def _daily() -> pl.DataFrame:
    return pl.DataFrame(list(DAILY_ROWS), infer_schema_length=None)


def _spend_logs(*buckets: Mapping[str, object]) -> pl.DataFrame:
    return pl.DataFrame([dict(bucket) for bucket in buckets], schema=SPEND_LOG_BUCKET_SCHEMA)


def _columns(frame: pl.DataFrame, *names: str) -> list[tuple[object, ...]]:
    return frame.select(names).rows()


def test_default_settings_export_exactly_what_the_daily_transformer_produces() -> None:
    assert _engine(FocusExportSettings()).normalize(_daily()).equals(FocusTransformer().transform(_daily()))


def test_daily_billing_identity_replaces_the_billing_account_and_keeps_teams() -> None:
    base = FocusTransformer().transform(_daily())
    enriched = _engine(FocusExportSettings(billing=BILLING)).normalize(_daily())
    changed = ("BillingAccountId", "BillingAccountName", "BillingAccountType", "InvoiceIssuerName")

    assert _columns(enriched, *changed) == [
        ("billing-1", "Example AI Platform", "LiteLLM Billing Account", "Example AI Platform"),
        ("billing-1", "Example AI Platform", "LiteLLM Billing Account", "Example AI Platform"),
    ]
    assert enriched.drop(changed).equals(base.drop(changed))


def test_daily_sub_account_setting_replaces_the_team_mapping() -> None:
    billing = FocusBillingSettings(
        billing_account_id="billing-1",
        billing_account_name="Example AI Platform",
        sub_account_id="sub-1",
        sub_account_name="Research",
    )
    enriched = _engine(FocusExportSettings(billing=billing)).normalize(_daily())

    assert set(_columns(enriched, "SubAccountId", "SubAccountName", "SubAccountType")) == {
        ("sub-1", "Research", "LiteLLM Account")
    }


def test_daily_region_is_stamped_on_every_row() -> None:
    billing = FocusBillingSettings(
        billing_account_id="billing-1", billing_account_name="Example AI Platform", region_id="us", region_name="US"
    )

    assert set(
        _columns(_engine(FocusExportSettings(billing=billing)).normalize(_daily()), "RegionId", "RegionName")
    ) == {("us", "US")}


def test_vendor_billing_zeroes_operator_billed_costs_and_keeps_list_cost() -> None:
    base = FocusTransformer().transform(_daily())
    billing = FocusBillingSettings(
        billing_account_id="billing-1", billing_account_name="Example AI", billed_by="vendor"
    )
    enriched = _engine(FocusExportSettings(billing=billing)).normalize(_daily())

    assert _columns(enriched, "BilledCost", "EffectiveCost", "PricingCurrencyEffectiveCost") == [
        (Decimal(0), Decimal(0), Decimal(0)),
        (Decimal(0), Decimal(0), Decimal(0)),
    ]
    assert _columns(enriched, "ListCost", "InvoiceIssuerName") == _columns(base, "ListCost", "InvoiceIssuerName")
    assert enriched.schema == base.schema


def test_daily_provider_entity_names_name_providers_and_credit_self_hosted_to_the_operator() -> None:
    enriched = _engine(FocusExportSettings(provider_entity_names=True)).normalize(_daily())

    assert _columns(enriched, "ServiceProviderName", "HostProviderName", "ServiceName", "InvoiceIssuerName") == [
        ("OpenAI", "OpenAI", "OpenAI API", "OpenAI"),
        ("LiteLLM", "LiteLLM", "spark", "LiteLLM"),
    ]


def test_self_hosted_models_are_credited_to_the_billing_account_when_set() -> None:
    enriched = _engine(FocusExportSettings(provider_entity_names=True, billing=BILLING)).normalize(_daily())

    assert _columns(enriched, "ServiceProviderName", "InvoiceIssuerName")[1] == (
        "Example AI Platform",
        "Example AI Platform",
    )


def test_spend_logs_self_hosted_service_name_stays_the_model_group() -> None:
    bucket = {
        **SPEND_LOG_BUCKET,
        "model": "hosted_vllm/spark",
        "model_group": "spark",
        "custom_llm_provider": "hosted_vllm",
    }
    settings = FocusExportSettings(source="spend_logs", billing=BILLING, provider_entity_names=True)
    row = _engine(settings).normalize(_spend_logs(bucket)).row(0, named=True)

    assert (row["ServiceName"], row["ServiceProviderName"], row["HostProviderName"]) == (
        "spark",
        "Example AI Platform",
        "Example AI Platform",
    )


def test_unknown_providers_keep_their_slug_with_entity_names_on() -> None:
    frame = pl.DataFrame([{**DAILY_ROWS[0], "custom_llm_provider": "some_new_provider"}])
    enriched = _engine(FocusExportSettings(provider_entity_names=True)).normalize(frame)

    assert _columns(enriched, "ServiceProviderName", "HostProviderName", "ServiceName") == [
        ("some_new_provider", "some_new_provider", "some_new_provider")
    ]


def test_spend_logs_deployment_overrides_win_over_the_billing_block() -> None:
    overrides = {
        "deployment-1": FocusDeploymentOverrides(
            region_id="us", region_name="United States", billing_account_id="org-123", service_name="OpenAI Platform"
        )
    }
    settings = FocusExportSettings(source="spend_logs", billing=BILLING, provider_entity_names=True)
    row = _engine(settings, overrides).normalize(_spend_logs(SPEND_LOG_BUCKET)).row(0, named=True)

    assert (
        row["RegionId"],
        row["BillingAccountId"],
        row["BillingAccountName"],
        row["ServiceName"],
        row["ServiceProviderName"],
    ) == ("us", "org-123", "Example AI Platform", "OpenAI Platform", "OpenAI")


def test_spend_logs_billed_by_can_differ_per_deployment() -> None:
    overrides = {"vendor-billed": FocusDeploymentOverrides(billed_by="vendor")}
    settings = FocusExportSettings(source="spend_logs", billing=BILLING, provider_entity_names=True)
    frame = _spend_logs(
        {**SPEND_LOG_BUCKET, "model_id": "gateway-billed"}, {**SPEND_LOG_BUCKET, "model_id": "vendor-billed"}
    )

    assert _columns(_engine(settings, overrides).normalize(frame), "ResourceId", "BilledCost", "InvoiceIssuerName") == [
        ("gateway-billed", Decimal("0.00297"), "Example AI Platform"),
        ("vendor-billed", Decimal(0), "OpenAI"),
    ]


def test_spend_logs_overrides_apply_without_a_billing_block() -> None:
    overrides = {"deployment-1": FocusDeploymentOverrides(invoice_issuer_name="Reseller Inc")}
    row = (
        _engine(FocusExportSettings(source="spend_logs"), overrides)
        .normalize(_spend_logs(SPEND_LOG_BUCKET))
        .row(0, named=True)
    )

    assert (row["InvoiceIssuerName"], row["BillingAccountId"], row["SubAccountId"]) == (
        "Reseller Inc",
        "33b20aab1a63380e19e8",
        "team-1",
    )


def test_spend_logs_rows_without_a_provider_or_key_still_fill_the_required_columns() -> None:
    bucket = {**SPEND_LOG_BUCKET, "custom_llm_provider": None, "credential_id": None, "credential_name": None}
    row = _engine(FocusExportSettings(source="spend_logs")).normalize(_spend_logs(bucket)).row(0, named=True)

    assert (
        row["ServiceProviderName"],
        row["InvoiceIssuerName"],
        row["BillingAccountId"],
        row["BillingAccountType"],
    ) == ("unknown-provider", "unknown-provider", "unknown-billing-account", "Unknown")


def test_spend_logs_rows_without_a_provider_are_not_credited_to_the_operator() -> None:
    bucket = {**SPEND_LOG_BUCKET, "custom_llm_provider": None}
    settings = FocusExportSettings(source="spend_logs", provider_entity_names=True)
    row = _engine(settings).normalize(_spend_logs(bucket)).row(0, named=True)

    assert (row["ServiceProviderName"], row["HostProviderName"], row["InvoiceIssuerName"]) == (
        "unknown-provider",
        None,
        "unknown-provider",
    )


def test_spend_logs_rows_without_a_deployment_skip_the_override_lookup() -> None:
    def _fail(model_id: str) -> FocusDeploymentOverrides | None:
        raise AssertionError(f"looked up {model_id}")

    engine = FocusExportEngine(
        provider="vantage",
        export_format="csv",
        prefix="exports",
        destination_config={"api_key": "test-key", "integration_token": "test-token"},
        settings=FocusExportSettings(source="spend_logs", billing=BILLING),
        resolve_overrides=_fail,
    )

    assert (
        engine.normalize(_spend_logs({**SPEND_LOG_BUCKET, "model_id": None})).row(0, named=True)["BillingAccountId"]
        == "billing-1"
    )
