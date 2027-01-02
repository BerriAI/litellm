"""
Behavior tests for the opt-in spend_logs FOCUS source against a real Postgres. Bucketing, the per-SKU split of
token counts and costs, the empty-string-to-null mapping, the user join and the half-open window live in SQL,
so these tests are the ones that exercise them
"""

import json
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Final

import polars as pl
import pytest

from litellm.integrations.focus.export_engine import FocusExportEngine
from litellm.integrations.focus.overrides import FocusDeploymentOverrides
from litellm.integrations.focus.serializers import FocusCsvSerializer
from litellm.integrations.focus.settings import FocusBillingSettings, FocusExportSettings
from litellm.integrations.focus.spend_logs_database import FocusSpendLogsDatabase
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.proxy.utils import hash_token

pytestmark = pytest.mark.asyncio(loop_scope="session")

DAY: Final = datetime(2002, 6, 14, tzinfo=timezone.utc)
NEXT_DAY: Final = DAY + timedelta(days=1)
RUN: Final = uuid.uuid4().hex
TEAM: Final = f"team-{RUN}"
HERMES: Final = f"hermes-{RUN}"
HONCHO: Final = f"honcho-{RUN}"
CREDENTIAL_A: Final = hash_token(f"sk-hermes-a-{RUN}")
CREDENTIAL_B: Final = hash_token(f"sk-hermes-b-{RUN}")
HONCHO_CREDENTIAL: Final = hash_token(f"sk-honcho-{RUN}")
RAW_KEY: Final = f"sk-raw-{RUN}"
MODEL: Final = f"openai/gpt-5.4-mini-{RUN}"
CACHED_MODEL: Final = f"cached-model-{RUN}"
DISCOUNTED_MODEL: Final = f"discounted-model-{RUN}"
UNPRICED_MODEL: Final = f"unpriced-model-{RUN}"
TOOL_MODEL: Final = f"tool-model-{RUN}"
CACHE_WRITE_MODEL: Final = f"cache-write-model-{RUN}"
ANONYMOUS_MODEL: Final = f"anonymous-model-{RUN}"
FAILED_MODEL: Final = f"failed-model-{RUN}"
TAGGED_MODEL: Final = f"tagged-model-{RUN}"
SPLIT_MODEL: Final = f"split-model-{RUN}"
LOCAL_DEPLOYMENT: Final = f"local-{RUN}"
VENDOR_DEPLOYMENT: Final = f"vendor-{RUN}"
RAW_KEY_MODEL: Final = f"raw-key-model-{RUN}"
NO_ORIGINAL_COST_MODEL: Final = f"no-original-cost-model-{RUN}"
ZERO_QUANTITY_MODEL: Final = f"zero-quantity-model-{RUN}"
FREE_HEALTH_MODEL: Final = f"free-health-model-{RUN}"
PAID_HEALTH_MODEL: Final = f"paid-health-model-{RUN}"
LATE_MODEL: Final = f"late-model-{RUN}"
ORG_MODEL: Final = f"org-model-{RUN}"
ORGANIZATION: Final = f"org-{RUN}"
BUDGET: Final = f"budget-{RUN}"
HEALTH_CHECK_KEY: Final = "litellm-internal-health-check"
BILLING: Final = FocusBillingSettings(
    billed_by="operator",
    billing_account_id="billing-1",
    billing_account_name="Example AI Platform",
    sub_account_id="account-1",
    sub_account_name="Example Account",
)


def _metadata(
    *,
    input_cost: float,
    output_cost: float,
    cached_tokens: int = 0,
    cache_read_cost: float = 0.0,
    cache_creation_tokens: int = 0,
    cache_creation_cost: float = 0.0,
    tool_usage_cost: float = 0.0,
    discount_percent: float = 0.0,
    key_alias: str | None = None,
) -> dict[str, object]:
    return {
        "user_api_key_alias": key_alias,
        "usage_object": {
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "cache_creation_input_tokens": cache_creation_tokens,
        },
        "cost_breakdown": {
            "input_cost": input_cost,
            "output_cost": output_cost,
            "cache_read_cost": cache_read_cost,
            "cache_creation_cost": cache_creation_cost,
            "tool_usage_cost": tool_usage_cost,
            "original_cost": input_cost + output_cost + tool_usage_cost,
            "discount_percent": discount_percent,
            "service_tier": "default",
        },
    }


async def _spend_log(
    db,
    *,
    model: str,
    spend: float,
    prompt_tokens: int,
    completion_tokens: int,
    metadata: dict[str, object] | None,
    user: str = HERMES,
    api_key: str = CREDENTIAL_A,
    start: datetime = DAY,
    end: datetime | None = None,
    request_tags: tuple[str, ...] = (),
    model_id: str | None = None,
    organization_id: str | None = None,
) -> None:
    await db.db.execute_raw(
        'INSERT INTO "LiteLLM_SpendLogs" ("request_id", "call_type", "api_key", "startTime", "endTime", "user", '
        '"model", "custom_llm_provider", "team_id", "spend", "prompt_tokens", "completion_tokens", "metadata", '
        '"request_tags", "model_id", "model_group", "organization_id") '
        "VALUES ($1, 'acompletion', $2, $3::timestamp, $14::timestamp, $4, $5, 'openai', $6, $7, $8, $9, "
        "$10::jsonb, $11::jsonb, $12, $13, $15)",
        f"focus-{RUN}-{uuid.uuid4()}",
        api_key,
        start.replace(tzinfo=None),
        user,
        model,
        TEAM,
        spend,
        prompt_tokens,
        completion_tokens,
        json.dumps(metadata) if metadata is not None else "{}",
        json.dumps(list(request_tags)),
        model_id or f"{model}-deployment",
        f"{model}-group",
        (end or start).replace(tzinfo=None),
        organization_id,
    )


def _payload_for_raw_key() -> tuple[str, str]:
    payload: Final = get_logging_payload(
        kwargs={
            "model": RAW_KEY_MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "call_type": "acompletion",
            "litellm_params": {"metadata": {"user_api_key": RAW_KEY, "user_api_key_user_id": HERMES}},
        },
        response_obj=None,
        start_time=DAY,
        end_time=DAY,
    )
    return payload["user"], payload["api_key"]


def _plain(spend: float, **metadata: object) -> dict[str, object]:
    return _metadata(input_cost=spend * 0.25, output_cost=spend * 0.75, **metadata)


@pytest.fixture(scope="module", autouse=True)
async def seeded(db):
    await db.db.execute_raw(
        'INSERT INTO "LiteLLM_UserTable" ("user_id", "user_alias", "user_email") VALUES ($1, $2, $3)',
        HERMES,
        "Hermes Agent",
        "hermes@example.test",
    )
    await db.db.execute_raw(
        'INSERT INTO "LiteLLM_BudgetTable" ("budget_id", "created_by", "updated_by") VALUES ($1, $2, $2)',
        BUDGET,
        HERMES,
    )
    await db.db.execute_raw(
        'INSERT INTO "LiteLLM_OrganizationTable" ("organization_id", "organization_alias", "budget_id", '
        '"created_by", "updated_by") VALUES ($1, $2, $3, $4, $4)',
        ORGANIZATION,
        "Research",
        BUDGET,
        HERMES,
    )
    hermes_alias: Final = {"key_alias": "hermes-primary"}
    await _spend_log(
        db, model=MODEL, spend=0.4, prompt_tokens=10, completion_tokens=5, metadata=_plain(0.4, **hermes_alias)
    )
    await _spend_log(
        db,
        model=MODEL,
        spend=0.8,
        prompt_tokens=20,
        completion_tokens=10,
        metadata=_plain(0.8, **hermes_alias),
        start=DAY.replace(hour=23, minute=59),
    )
    await _spend_log(
        db,
        model=MODEL,
        spend=1.6,
        prompt_tokens=40,
        completion_tokens=20,
        metadata=_plain(1.6),
        api_key=CREDENTIAL_B,
        start=DAY.replace(hour=12),
    )
    await _spend_log(
        db,
        model=MODEL,
        spend=3.2,
        prompt_tokens=80,
        completion_tokens=40,
        metadata=_plain(3.2),
        user=HONCHO,
        api_key=HONCHO_CREDENTIAL,
    )
    await _spend_log(
        db, model=MODEL, spend=64.0, prompt_tokens=1, completion_tokens=1, metadata=_plain(64.0), start=NEXT_DAY
    )
    await _spend_log(
        db,
        model=MODEL,
        spend=128.0,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(128.0),
        start=DAY - timedelta(microseconds=1000),
    )
    await _spend_log(
        db,
        model=CACHED_MODEL,
        spend=0.0038,
        prompt_tokens=4049,
        completion_tokens=174,
        metadata=_metadata(input_cost=0.000618, output_cost=0.000783, cached_tokens=3584, cache_read_cost=0.0002688),
    )
    await _spend_log(
        db,
        model=DISCOUNTED_MODEL,
        spend=0.0099,
        prompt_tokens=100,
        completion_tokens=50,
        metadata=_metadata(input_cost=0.006, output_cost=0.004, discount_percent=0.1),
    )
    await _spend_log(db, model=UNPRICED_MODEL, spend=0.5, prompt_tokens=30, completion_tokens=3, metadata=None)
    await _spend_log(
        db,
        model=TOOL_MODEL,
        spend=0.03,
        prompt_tokens=10,
        completion_tokens=10,
        metadata=_metadata(input_cost=0.005, output_cost=0.015, tool_usage_cost=0.01),
    )
    await _spend_log(
        db,
        model=CACHE_WRITE_MODEL,
        spend=0.012,
        prompt_tokens=1200,
        completion_tokens=0,
        metadata=_metadata(input_cost=0.012, output_cost=0.0, cache_creation_tokens=1000, cache_creation_cost=0.01),
    )
    await _spend_log(
        db,
        model=ANONYMOUS_MODEL,
        spend=4.0,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(4.0),
        user="",
        api_key="",
    )
    await _spend_log(db, model=FAILED_MODEL, spend=0.0, prompt_tokens=0, completion_tokens=0, metadata=None)
    await _spend_log(
        db,
        model=TAGGED_MODEL,
        spend=0.1,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(0.1),
        request_tags=("a",),
    )
    await _spend_log(
        db,
        model=TAGGED_MODEL,
        spend=0.2,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(0.2),
        request_tags=("b",),
    )
    await _spend_log(
        db,
        model=SPLIT_MODEL,
        spend=1.0,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(1.0),
        model_id=LOCAL_DEPLOYMENT,
    )
    await _spend_log(
        db,
        model=SPLIT_MODEL,
        spend=2.0,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(2.0),
        model_id=VENDOR_DEPLOYMENT,
    )
    await _spend_log(
        db,
        model=NO_ORIGINAL_COST_MODEL,
        spend=0.2,
        prompt_tokens=1,
        completion_tokens=1,
        metadata={
            "user_api_key_alias": None,
            "usage_object": {},
            "cost_breakdown": {"input_cost": 0.05, "output_cost": 0.15, "total_cost": 0.2, "service_tier": "default"},
        },
    )
    await _spend_log(
        db,
        model=ZERO_QUANTITY_MODEL,
        spend=0.01,
        prompt_tokens=0,
        completion_tokens=0,
        metadata=_metadata(input_cost=0.01, output_cost=0.0),
    )
    payload_user, payload_api_key = _payload_for_raw_key()
    await _spend_log(
        db,
        model=RAW_KEY_MODEL,
        spend=0.32,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(0.32),
        user=payload_user,
        api_key=payload_api_key,
    )
    for health_key in (HEALTH_CHECK_KEY, hash_token(HEALTH_CHECK_KEY)):
        await _spend_log(
            db,
            model=FREE_HEALTH_MODEL,
            spend=0.0,
            prompt_tokens=8,
            completion_tokens=1,
            metadata=_metadata(input_cost=0.0, output_cost=0.0),
            api_key=health_key,
        )
    await _spend_log(
        db,
        model=PAID_HEALTH_MODEL,
        spend=0.04,
        prompt_tokens=8,
        completion_tokens=1,
        metadata=_plain(0.04),
        api_key=HEALTH_CHECK_KEY,
    )
    await _spend_log(
        db,
        model=LATE_MODEL,
        spend=0.08,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(0.08),
        start=DAY - timedelta(minutes=2),
        end=DAY + timedelta(minutes=7),
    )
    await _spend_log(
        db,
        model=LATE_MODEL,
        spend=256.0,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(256.0),
        start=NEXT_DAY - timedelta(minutes=2),
        end=NEXT_DAY + timedelta(minutes=7),
    )
    await _spend_log(
        db,
        model=ORG_MODEL,
        spend=0.16,
        prompt_tokens=1,
        completion_tokens=1,
        metadata=_plain(0.16),
        organization_id=ORGANIZATION,
    )
    yield
    await db.db.execute_raw('DELETE FROM "LiteLLM_SpendLogs" WHERE "request_id" LIKE $1', f"focus-{RUN}-%")
    await db.db.execute_raw('DELETE FROM "LiteLLM_OrganizationTable" WHERE "organization_id" = $1', ORGANIZATION)
    await db.db.execute_raw('DELETE FROM "LiteLLM_BudgetTable" WHERE "budget_id" = $1', BUDGET)
    await db.db.execute_raw('DELETE FROM "LiteLLM_UserTable" WHERE "user_id" = $1', HERMES)


def _model(model: str) -> pl.Expr:
    return pl.col("SkuId").str.starts_with(f"openai/{model.removeprefix('openai/')}/")


async def _export(
    db,
    *,
    granularity: str = "daily",
    overrides: Mapping[str, FocusDeploymentOverrides] = MappingProxyType({}),
) -> pl.DataFrame:
    engine: Final = FocusExportEngine(
        provider="vantage",
        export_format="csv",
        prefix="exports",
        destination_config={"api_key": "test-key", "integration_token": "test-token"},
        settings=FocusExportSettings(
            source="spend_logs", data_granularity=granularity, billing=BILLING, provider_entity_names=True
        ),
        resolve_overrides=overrides.get,
    )
    engine.database = FocusSpendLogsDatabase(
        granularity=granularity, resolve_db=lambda: db.db, spend_logs_disabled=lambda: False
    )
    frame: Final = await engine.preview(limit=None, start_time_utc=DAY, end_time_utc=NEXT_DAY)
    return frame.filter(pl.col("Tags").str.contains(TEAM))


def _by_meter(rows: pl.DataFrame, model: str) -> dict[str, tuple[Decimal, Decimal, Decimal, Decimal]]:
    return {
        row["SkuMeter"]: (row["PricingQuantity"], row["ListCost"], row["ContractedCost"], row["BilledCost"])
        for row in rows.filter(_model(model)).to_dicts()
    }


def _close(actual: tuple[Decimal, ...], expected: tuple[float, ...]) -> bool:
    return all(abs(float(a) - e) < 1e-9 for a, e in zip(actual, expected, strict=True))


async def test_each_principal_and_credential_gets_its_own_daily_rows(db):
    rows: Final = (await _export(db)).filter((_model(MODEL)) & (pl.col("SkuMeter") == "Output Tokens"))

    assert {
        (row["PrincipalId"], row["CredentialId"]): (int(row["PricingQuantity"]), float(row["BilledCost"]))
        for row in rows.to_dicts()
    } == {
        (HERMES, CREDENTIAL_A): (15, 0.9),
        (HERMES, CREDENTIAL_B): (20, 1.2),
        (HONCHO, HONCHO_CREDENTIAL): (40, 2.4),
    }


async def test_rows_carry_the_utc_day_and_month_as_charge_and_billing_periods(db):
    row: Final = (await _export(db)).filter(pl.col("CredentialId") == CREDENTIAL_A).row(0, named=True)

    assert (row["ChargePeriodStart"], row["ChargePeriodEnd"]) == (DAY, NEXT_DAY)
    assert (row["BillingPeriodStart"], row["BillingPeriodEnd"]) == (
        datetime(2002, 6, 1, tzinfo=timezone.utc),
        datetime(2002, 7, 1, tzinfo=timezone.utc),
    )


async def test_cached_input_is_split_from_uncached_input(db):
    meters: Final = _by_meter(await _export(db), CACHED_MODEL)

    assert set(meters) == {"Input Tokens", "Cached Input Tokens", "Output Tokens", "Requests"}
    assert _close(meters["Input Tokens"], (465, 0.0003492, 0.0003492, 0.0003492 * 0.0038 / 0.001401))
    assert _close(meters["Cached Input Tokens"], (3584, 0.0002688, 0.0002688, 0.0002688 * 0.0038 / 0.001401))
    assert _close(meters["Output Tokens"], (174, 0.000783, 0.000783, 0.000783 * 0.0038 / 0.001401))


async def test_cache_writes_are_their_own_sku(db):
    meters: Final = _by_meter(await _export(db), CACHE_WRITE_MODEL)

    assert _close(meters["Cache Write Tokens"][:2], (1000, 0.01))
    assert _close(meters["Input Tokens"][:2], (200, 0.002))


async def test_discount_lowers_contracted_cost_and_spend_is_split_by_list_cost(db):
    meters: Final = _by_meter(await _export(db), DISCOUNTED_MODEL)

    assert _close(meters["Input Tokens"], (100, 0.006, 0.0054, 0.00594))
    assert _close(meters["Output Tokens"], (50, 0.004, 0.0036, 0.00396))


async def test_tool_usage_cost_lands_in_other_usage(db):
    meters: Final = _by_meter(await _export(db), TOOL_MODEL)

    assert _close(meters["Other Usage"], (1, 0.01, 0.01, 0.01))


async def test_spend_without_a_cost_breakdown_lands_in_other_usage(db):
    meters: Final = _by_meter(await _export(db), UNPRICED_MODEL)

    assert _close(meters["Other Usage"], (1, 0.5, 0.5, 0.5))
    assert _close(meters["Input Tokens"], (30, 0, 0, 0))


async def test_billed_cost_reconciles_to_spend_for_every_model(db):
    rows: Final = await _export(db)

    assert (
        abs(
            float(rows["BilledCost"].sum())
            - (
                0.4
                + 0.8
                + 1.6
                + 3.2
                + 0.0038
                + 0.0099
                + 0.5
                + 0.03
                + 0.012
                + 4.0
                + 0.3
                + 0.32
                + 3.0
                + 0.2
                + 0.01
                + 0.04
                + 0.08
                + 0.16
            )
        )
        < 1e-9
    )


async def test_requests_without_usage_still_count_as_a_request(db):
    meters: Final = _by_meter(await _export(db), FAILED_MODEL)

    assert set(meters) == {"Requests"}
    assert _close(meters["Requests"], (1, 0, 0, 0))


async def test_every_request_in_the_window_is_counted_once(db):
    rows: Final = (await _export(db)).filter(pl.col("SkuMeter") == "Requests")

    assert int(rows["PricingQuantity"].sum()) == 21


async def test_a_request_counts_in_the_period_it_finished_in(db):
    daily: Final = _by_meter(await _export(db), LATE_MODEL)
    hourly: Final = (await _export(db, granularity="hourly")).filter(
        _model(LATE_MODEL) & (pl.col("SkuMeter") == "Requests")
    )

    assert _close(daily["Requests"], (1, 0, 0, 0))
    assert hourly.select("ChargePeriodStart", "ChargePeriodEnd").rows() == [(DAY, DAY.replace(hour=1))]


async def test_organization_reaches_the_tags(db):
    row: Final = (await _export(db)).filter(_model(ORG_MODEL)).row(0, named=True)

    assert {key: json.loads(row["Tags"]).get(key) for key in ("organization_id", "organization_alias")} == {
        "organization_id": ORGANIZATION,
        "organization_alias": "Research",
    }


async def test_token_meters_carry_the_focus_token_properties(db):
    rows: Final = (await _export(db)).filter(_model(CACHED_MODEL))

    assert {
        row["SkuMeter"]: {
            key: value for key, value in json.loads(row["SkuPriceDetails"]).items() if key.startswith("Token")
        }
        for row in rows.to_dicts()
    } == {
        "Input Tokens": {"TokenDirection": "Input"},
        "Cached Input Tokens": {"TokenDirection": "Input", "TokenCacheAction": "Read"},
        "Output Tokens": {"TokenDirection": "Output"},
        "Requests": {},
    }


async def test_free_health_checks_are_left_out_and_paid_ones_are_kept(db):
    rows: Final = await _export(db)

    assert rows.filter(_model(FREE_HEALTH_MODEL)).is_empty()
    assert _close(_by_meter(rows, PAID_HEALTH_MODEL)["Requests"], (1, 0, 0, 0))
    assert set(rows.filter(_model(PAID_HEALTH_MODEL))["CredentialId"]) == {HEALTH_CHECK_KEY}


async def test_principal_details_come_from_the_user_table(db):
    row: Final = (
        (await _export(db)).filter((pl.col("CredentialId") == CREDENTIAL_A) & (_model(MODEL))).row(0, named=True)
    )

    assert json.loads(row["RequesterDetails"]) == [
        {"key": "Principal", "value": {"Type": "User", "Name": "Hermes Agent", "Email": "hermes@example.test"}},
        {"key": "Credential", "value": {"Type": "API Key", "Name": "hermes-primary"}},
    ]


async def test_missing_principal_and_credential_export_as_null(db):
    rows: Final = (await _export(db)).filter(_model(ANONYMOUS_MODEL))

    assert set(rows.select("PrincipalId", "CredentialId", "RequesterDetails").rows()) == {(None, None, None)}


async def test_different_request_tags_are_separate_rows(db):
    rows: Final = (await _export(db)).filter((_model(TAGGED_MODEL)) & (pl.col("SkuMeter") == "Output Tokens"))

    assert sorted(
        (sorted(key for key, value in json.loads(row["Tags"]).items() if value is True), float(row["BilledCost"]))
        for row in rows.to_dicts()
    ) == [(["a"], 0.075), (["b"], 0.15)]


async def test_export_holds_the_hashed_credential_never_the_raw_key(db):
    rows: Final = await _export(db)
    csv: Final = FocusCsvSerializer().serialize(rows).decode()
    raw_key_rows: Final = rows.filter(_model(RAW_KEY_MODEL))

    assert RAW_KEY not in csv
    assert set(raw_key_rows.select("PrincipalId", "CredentialId").rows()) == {(HERMES, hash_token(RAW_KEY))}


async def test_each_deployment_of_a_model_is_its_own_resource(db):
    rows: Final = (await _export(db)).filter(_model(SPLIT_MODEL) & (pl.col("SkuMeter") == "Output Tokens"))

    assert sorted(rows.select("ResourceId", "ResourceName", pl.col("BilledCost").cast(pl.Float64)).rows()) == [
        (LOCAL_DEPLOYMENT, f"{SPLIT_MODEL}-group", 0.75),
        (VENDOR_DEPLOYMENT, f"{SPLIT_MODEL}-group", 1.5),
    ]


async def test_deployment_overrides_apply_to_that_deployment_only(db):
    overrides: Final = {
        LOCAL_DEPLOYMENT: FocusDeploymentOverrides(region_id="on-prem", region_name="Home Lab"),
        VENDOR_DEPLOYMENT: FocusDeploymentOverrides(billed_by="vendor"),
    }
    rows: Final = (await _export(db, overrides=overrides)).filter(
        _model(SPLIT_MODEL) & (pl.col("SkuMeter") == "Output Tokens")
    )

    assert sorted(
        rows.select("ResourceId", "RegionId", pl.col("BilledCost").cast(pl.Float64), "InvoiceIssuerName").rows()
    ) == [
        (LOCAL_DEPLOYMENT, "on-prem", 0.75, "Example AI Platform"),
        (VENDOR_DEPLOYMENT, None, 0.0, "OpenAI"),
    ]


async def test_hourly_granularity_splits_a_day_into_hour_buckets(db):
    rows: Final = (await _export(db, granularity="hourly")).filter(
        (pl.col("CredentialId") == CREDENTIAL_A) & _model(MODEL) & (pl.col("SkuMeter") == "Output Tokens")
    )

    assert rows.select("ChargePeriodStart", "ChargePeriodEnd", pl.col("BilledCost").cast(pl.Float64)).rows() == [
        (DAY, DAY.replace(hour=1), 0.3),
        (DAY.replace(hour=23), NEXT_DAY, 0.6),
    ]


async def test_breakdown_without_original_cost_still_splits_spend_by_list_cost(db):
    meters: Final = _by_meter(await _export(db), NO_ORIGINAL_COST_MODEL)

    assert set(meters) == {"Input Tokens", "Output Tokens", "Requests"}
    assert _close(meters["Input Tokens"], (1, 0.05, 0.05, 0.05))
    assert _close(meters["Output Tokens"], (1, 0.15, 0.15, 0.15))


async def test_cost_without_a_quantity_moves_to_other_usage(db):
    meters: Final = _by_meter(await _export(db), ZERO_QUANTITY_MODEL)

    assert set(meters) == {"Other Usage", "Requests"}
    assert _close(meters["Other Usage"], (1, 0.01, 0.01, 0.01))
