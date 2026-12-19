"""FOCUS 1.5 rows from LiteLLM_SpendLogs SKU buckets, for the opt-in ``spend_logs`` source.

Column names and identifier formats follow the default daily export (``transformer.py``). Values it can't carry
are calculated here: one row per SKU meter, unit prices, sub-micro-dollar costs, UTC timestamps and calendar-month
billing periods."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache, partial
from itertools import chain
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from litellm.constants import (
    LITELLM_PROXY_MASTER_KEY_ALIAS,
    LITTELM_CLI_SERVICE_ACCOUNT_NAME,
    LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME,
)
from litellm.exceptions import ModelNotMappedError
from litellm.utils import get_model_info_helper

from .schema import FOCUS_NORMALIZED_SCHEMA

_COST: Final = pl.Decimal(38, 10)
_UNIT_PRICE: Final = pl.Decimal(38, 18)
_UTC_TIMESTAMP: Final = pl.Datetime(time_unit="us", time_zone="UTC")

_SPEND_LOGS_DTYPES: Final = MappingProxyType(
    {
        **dict.fromkeys(
            (
                "BilledCost",
                "ConsumedQuantity",
                "ContractedCost",
                "EffectiveCost",
                "ListCost",
                "PricingCurrencyEffectiveCost",
                "PricingQuantity",
            ),
            _COST,
        ),
        **dict.fromkeys(
            (
                "ContractedUnitPrice",
                "ListUnitPrice",
                "PricingCurrencyContractedUnitPrice",
                "PricingCurrencyListUnitPrice",
            ),
            _UNIT_PRICE,
        ),
        **dict.fromkeys(
            ("BillingPeriodStart", "BillingPeriodEnd", "ChargePeriodStart", "ChargePeriodEnd"), _UTC_TIMESTAMP
        ),
    }
)


def _spend_logs_columns(name: str, dtype: pl.DataType) -> tuple[tuple[str, pl.DataType], ...]:
    column: Final = (name, _SPEND_LOGS_DTYPES.get(name, dtype))
    return (column, ("SkuMeter", pl.String())) if name == "SkuId" else (column,)


FOCUS_SPEND_LOGS_SCHEMA: Final = pl.Schema(
    tuple(chain.from_iterable(_spend_logs_columns(name, dtype) for name, dtype in FOCUS_NORMALIZED_SCHEMA.items()))
)

_METER_SLUGS: Final = MappingProxyType(
    {
        "Input Tokens": "input-tokens",
        "Cached Input Tokens": "cached-input-tokens",
        "Cache Write Tokens": "cache-write-tokens",
        "Output Tokens": "output-tokens",
        "Other Usage": "other-usage",
        "Requests": "requests",
    }
)

TokenDirection: TypeAlias = Literal["Input", "Output"]
TokenCacheAction: TypeAlias = Literal["Uncached", "Read", "Write"]
PricesCacheWrites: TypeAlias = Callable[[str, str | None], bool]

_UNKNOWN_PROVIDER: Final = "unknown-provider"
_UNKNOWN_MODEL: Final = "unknown-model"
_UNKNOWN_BILLING_ACCOUNT: Final = "unknown-billing-account"

_TOKEN_PROPERTIES: Final[Mapping[str, tuple[TokenDirection, TokenCacheAction | None]]] = MappingProxyType(
    {
        "Input Tokens": ("Input", "Uncached"),
        "Cached Input Tokens": ("Input", "Read"),
        "Cache Write Tokens": ("Input", "Write"),
        "Output Tokens": ("Output", None),
    }
)

_CREDENTIAL_TYPES: Final = MappingProxyType(
    {
        LITELLM_PROXY_MASTER_KEY_ALIAS: "Master Key",
        LITTELM_INTERNAL_HEALTH_SERVICE_ACCOUNT_NAME: "Service Account Key",
        LITTELM_CLI_SERVICE_ACCOUNT_NAME: "Service Account Key",
    }
)

_USAGE_TAG_COLUMNS: Final = MappingProxyType(
    {
        "team_id": "team_id",
        "team_alias": "team_alias",
        "organization_id": "organization_id",
        "organization_alias": "organization_alias",
        "user_id": "principal_id",
        "user_email": "principal_email",
        "api_key_alias": "credential_name",
        "model": "model",
        "model_group": "model_group",
        "custom_llm_provider": "custom_llm_provider",
    }
)
_USER_AGENT_TAG_PREFIX: Final = "User-Agent: "


class _RequesterValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: str = Field(serialization_alias="Type")
    name: str | None = Field(default=None, serialization_alias="Name")
    email: str | None = Field(default=None, serialization_alias="Email")


class _RequesterEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: Literal["Principal", "Credential"]
    value: _RequesterValue


class _SkuPriceDetails(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str | None = Field(serialization_alias="ModelId")
    token_direction: TokenDirection | None = Field(serialization_alias="TokenDirection")
    token_cache_action: TokenCacheAction | None = Field(serialization_alias="TokenCacheAction")
    service_tier: str = Field(serialization_alias="x_ServiceTier")


_REQUESTER_DETAILS_ADAPTER: Final = TypeAdapter(tuple[_RequesterEntry, ...])
_REQUEST_TAGS_ADAPTER: Final = TypeAdapter(tuple[JsonValue, ...])
_TAGS_ADAPTER: Final = TypeAdapter(dict[str, str | bool])


def _requester_details(row: Mapping[str, str | None]) -> str | None:
    principal_id: Final = row["principal_id"]
    credential_id: Final = row["credential_id"]
    principal: Final = (
        (
            _RequesterEntry(
                key="Principal",
                value=_RequesterValue(kind="User", name=row["principal_name"], email=row["principal_email"]),
            ),
        )
        if principal_id is not None
        else ()
    )
    credential: Final = (
        (
            _RequesterEntry(
                key="Credential",
                value=_RequesterValue(
                    kind=_CREDENTIAL_TYPES.get(credential_id, "API Key"), name=row["credential_name"]
                ),
            ),
        )
        if credential_id is not None
        else ()
    )
    entries: Final = principal + credential
    if not entries:
        return None
    return _REQUESTER_DETAILS_ADAPTER.dump_json(entries, by_alias=True, exclude_none=True).decode()


def prices_cache_writes(model: str, provider: str | None) -> bool:
    """Whether the model price map gives cache writes their own nonzero price. A provider that doesn't bills tokens
    placed into a cache on its ordinary input meter."""
    if provider is None:
        return False
    try:
        info: Final = get_model_info_helper(model, provider, catalog_only=True)
    except ModelNotMappedError:
        return False
    return (info.get("cache_creation_input_token_cost") or 0) > 0


def _sku_price_details(row: Mapping[str, str | None], *, cache_writes_priced: PricesCacheWrites) -> str:
    """The model, the FOCUS 1.5 token properties that apply to the meter, and the service tier. A property that
    does not apply is left out rather than written as null, as the specification requires. Output tokens carry no
    TokenCacheAction, and the request and other-usage meters carry neither property. Input tokens are "Uncached"
    only when the model prices cache writes apart, since otherwise the input meter also carries cache writes."""
    provider: Final = row["custom_llm_provider"]
    logged_model: Final = row["model"]
    model: Final = (
        logged_model if logged_model is None or provider is None else logged_model.removeprefix(f"{provider}/")
    )
    direction, cache_action = _TOKEN_PROPERTIES.get(row["meter"] or "", (None, None))
    mixes_cache_writes: Final = cache_action == "Uncached" and (
        model is None or not cache_writes_priced(model, provider)
    )
    details: Final = _SkuPriceDetails(
        model_id=model,
        token_direction=direction,
        token_cache_action=None if mixes_cache_writes else cache_action,
        service_tier=row["service_tier"] or "default",
    )
    return details.model_dump_json(by_alias=True, exclude_none=True)


def _tags(row: Mapping[str, str | None]) -> str:
    """Request tags as ``true`` keys, the longest User-Agent tag as ``user_agent``, then the usage keys the daily
    export writes, which win on a name clash."""
    request_tags: Final = tuple(
        tag for tag in _REQUEST_TAGS_ADAPTER.validate_json(row["request_tags"] or "[]") if isinstance(tag, str) and tag
    )
    user_agents: Final = tuple(
        tag.removeprefix(_USER_AGENT_TAG_PREFIX) for tag in request_tags if tag.startswith(_USER_AGENT_TAG_PREFIX)
    )
    labels: Final = tuple((tag, True) for tag in request_tags if not tag.startswith(_USER_AGENT_TAG_PREFIX))
    user_agent: Final = (("user_agent", max(user_agents, key=len)),) if user_agents else ()
    usage: Final = tuple(
        (key, value)
        for key, value in ((key, row[column]) for key, column in _USAGE_TAG_COLUMNS.items())
        if value is not None
    )
    tags: Final = MappingProxyType(dict((*sorted(labels), *user_agent, *usage)))
    return _TAGS_ADAPTER.dump_json(_TAGS_ADAPTER.validate_python(tags)).decode()


def _json_column(
    columns: tuple[str, ...], build: Callable[[Mapping[str, str | None]], str | None], alias: str
) -> pl.Expr:
    return pl.struct(columns).map_elements(build, return_dtype=pl.String, skip_nulls=False).alias(alias)


def _utc(column: pl.Expr) -> pl.Expr:
    return column.str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_unit="us", time_zone="UTC")


def _cost(column: pl.Expr) -> pl.Expr:
    return column.cast(_COST)  # cast-ok: polars dtype conversion


def _unit_price(cost: str) -> pl.Expr:
    price: Final = pl.when(pl.col("quantity") > 0).then(pl.col(cost) / pl.col("quantity"))
    return price.cast(_UNIT_PRICE)  # cast-ok: polars dtype conversion


def _null_string() -> pl.Expr:
    return pl.lit(None, dtype=pl.String)


class FocusSpendLogsTransformer:
    """Maps ``FocusSpendLogsDatabase`` buckets onto ``FOCUS_SPEND_LOGS_SCHEMA``. Account, provider and region
    columns default to the daily export's mapping; ``overlay_resolved_columns`` applies operator settings."""

    schema: Final = FOCUS_SPEND_LOGS_SCHEMA

    def __init__(self, *, cache_writes_priced: PricesCacheWrites = prices_cache_writes) -> None:
        self._cache_writes_priced: Final = cache_writes_priced

    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        if frame.is_empty():
            return pl.DataFrame(schema=self.schema)
        sku_price_details: Final = partial(_sku_price_details, cache_writes_priced=cache(self._cache_writes_priced))
        provider: Final = pl.col("custom_llm_provider")
        model: Final = pl.col("model")
        is_token_meter: Final = pl.col("meter").is_in(("Other Usage", "Requests")).not_()
        unit: Final = pl.when(is_token_meter).then(pl.lit("Tokens")).otherwise(pl.lit("Requests"))
        billed: Final = _cost(pl.col("billed_cost"))
        quantity: Final = _cost(pl.col("quantity"))
        tier: Final = pl.col("service_tier").fill_null("default")
        model_name: Final = model.str.strip_prefix(pl.concat_str(provider.fill_null(""), pl.lit("/")))
        sku_id: Final = pl.concat_str(
            provider.fill_null(_UNKNOWN_PROVIDER),
            model_name.fill_null(_UNKNOWN_MODEL),
            pl.col("meter").replace_strict(_METER_SLUGS, return_dtype=pl.String),
            separator="/",
        )
        charge_period_start: Final = _utc(pl.col("charge_period_start"))
        billing_period_start: Final = charge_period_start.dt.truncate("1mo")
        has_deployment: Final = pl.col("model_id").is_not_null()
        return (
            frame.select(  # cast-ok: polars dtype conversion to the declared schema
                billed.alias("BilledCost"),
                pl.col("credential_id").alias("BillingAccountId"),
                pl.col("credential_name").alias("BillingAccountName"),
                pl.when(pl.col("credential_id").is_not_null()).then(pl.lit("API Key")).alias("BillingAccountType"),
                pl.lit("USD").alias("BillingCurrency"),
                billing_period_start.alias("BillingPeriodStart"),
                billing_period_start.dt.offset_by("1mo").alias("BillingPeriodEnd"),
                pl.lit("Usage").alias("ChargeCategory"),
                _null_string().alias("ChargeClass"),
                pl.concat_str(model.fill_null(_UNKNOWN_MODEL), pl.col("meter"), separator=" ").alias(
                    "ChargeDescription"
                ),
                pl.lit("Usage-Based").alias("ChargeFrequency"),
                charge_period_start.alias("ChargePeriodStart"),
                _utc(pl.col("charge_period_end")).alias("ChargePeriodEnd"),
                quantity.alias("ConsumedQuantity"),
                unit.alias("ConsumedUnit"),
                _cost(pl.col("contracted_cost")).alias("ContractedCost"),
                _unit_price("contracted_cost").alias("ContractedUnitPrice"),
                pl.col("credential_id").alias("CredentialId"),
                billed.alias("EffectiveCost"),
                provider.alias("HostProviderName"),
                _null_string().alias("InvoiceId"),
                provider.alias("InvoiceIssuerName"),
                _cost(pl.col("list_cost")).alias("ListCost"),
                _unit_price("list_cost").alias("ListUnitPrice"),
                _null_string().alias("AvailabilityZone"),
                pl.lit("Standard").alias("PricingCategory"),
                pl.lit("USD").alias("PricingCurrency"),
                _unit_price("contracted_cost").alias("PricingCurrencyContractedUnitPrice"),
                billed.alias("PricingCurrencyEffectiveCost"),
                _unit_price("list_cost").alias("PricingCurrencyListUnitPrice"),
                quantity.alias("PricingQuantity"),
                unit.alias("PricingUnit"),
                pl.col("principal_id").alias("PrincipalId"),
                _null_string().alias("RegionId"),
                _null_string().alias("RegionName"),
                _json_column(
                    ("principal_id", "principal_name", "principal_email", "credential_id", "credential_name"),
                    _requester_details,
                    "RequesterDetails",
                ),
                pl.col("model_id").alias("ResourceId"),
                pl.when(has_deployment).then(pl.col("model_group")).alias("ResourceName"),
                pl.when(has_deployment).then(pl.lit("LiteLLM Deployment")).alias("ResourceType"),
                pl.lit("AI and Machine Learning").alias("ServiceCategory"),
                pl.lit("Generative AI").alias("ServiceSubcategory"),
                pl.coalesce(pl.col("model_group"), model, pl.lit(_UNKNOWN_MODEL)).alias("ServiceName"),
                provider.alias("ServiceProviderName"),
                sku_id.alias("SkuId"),
                pl.col("meter").alias("SkuMeter"),
                pl.concat_str(sku_id, tier, separator="/").alias("SkuPriceId"),
                _json_column(
                    ("model", "custom_llm_provider", "meter", "service_tier"), sku_price_details, "SkuPriceDetails"
                ),
                pl.col("team_id").alias("SubAccountId"),
                pl.col("team_alias").alias("SubAccountName"),
                pl.when(pl.col("team_id").is_not_null()).then(pl.lit("Team")).alias("SubAccountType"),
                _json_column(("request_tags", *_USAGE_TAG_COLUMNS.values()), _tags, "Tags"),
            )
            .select(self.schema.names())
            .cast(self.schema)
        )


def fill_required_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Fill the provider and billing account columns FOCUS never allows to be null, once operator settings have
    been applied, so a log row with no provider or key still exports a valid row."""
    provider: Final = pl.col("ServiceProviderName").fill_null(_UNKNOWN_PROVIDER)
    no_account: Final = pl.col("BillingAccountId").is_null()
    return frame.with_columns(
        provider.alias("ServiceProviderName"),
        pl.coalesce(pl.col("InvoiceIssuerName"), provider).alias("InvoiceIssuerName"),
        pl.col("BillingAccountId").fill_null(_UNKNOWN_BILLING_ACCOUNT),
        pl.when(no_account).then(pl.lit("Unknown")).otherwise(pl.col("BillingAccountType")).alias("BillingAccountType"),
    )


__all__ = (
    "FOCUS_SPEND_LOGS_SCHEMA",
    "FocusSpendLogsTransformer",
    "PricesCacheWrites",
    "fill_required_columns",
    "prices_cache_writes",
)
