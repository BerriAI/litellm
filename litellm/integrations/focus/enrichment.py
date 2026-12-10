"""Overlay operator-set column values (``ResolvedColumns``) onto a transformed FOCUS frame."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import astuple, fields
from types import MappingProxyType
from typing import Final, TypeAlias

import polars as pl

from .overrides import ResolvedColumns

ResolveRow: TypeAlias = Callable[[tuple[str | None, ...]], ResolvedColumns]

_PREFIX: Final = "__focus_resolved_"
_RESOLVED_FIELDS: Final = tuple(field.name for field in fields(ResolvedColumns))
_STRING_COLUMNS: Final = MappingProxyType(
    {
        "billing_account_id": "BillingAccountId",
        "billing_account_name": "BillingAccountName",
        "sub_account_id": "SubAccountId",
        "sub_account_name": "SubAccountName",
        "region_id": "RegionId",
        "region_name": "RegionName",
        "service_provider_name": "ServiceProviderName",
        "host_provider_name": "HostProviderName",
        "service_name": "ServiceName",
        "invoice_issuer_name": "InvoiceIssuerName",
    }
)
_ACCOUNT_TYPES: Final = MappingProxyType(
    {
        "BillingAccountType": ("billing_account_id", "LiteLLM Billing Account"),
        "SubAccountType": ("sub_account_id", "LiteLLM Account"),
    }
)
_OPERATOR_BILLED_COSTS: Final = ("BilledCost", "EffectiveCost", "PricingCurrencyEffectiveCost")


def _resolved(field: str) -> pl.Expr:
    return pl.col(f"{_PREFIX}{field}")


def _lookup(frame: pl.DataFrame, keys: tuple[str, ...], resolve: ResolveRow) -> pl.DataFrame:
    key_rows: Final = frame.select(keys).unique(maintain_order=True).rows()
    schema: Final = pl.Schema(
        (
            *((key, frame.schema[key]) for key in keys),
            *((f"{_PREFIX}{field}", pl.String) for field in _RESOLVED_FIELDS),
        )
    )
    return pl.DataFrame(
        tuple((*key_row, *astuple(resolve(key_row))) for key_row in key_rows), schema=schema, orient="row"
    )


def overlay_resolved_columns(frame: pl.DataFrame, *, keys: tuple[str, ...], resolve: ResolveRow) -> pl.DataFrame:
    """Replace each column the resolver sets for a row's ``keys``, keeping the transformer's value where it is
    ``None``. A ``vendor`` row bills nothing through the operator, so its billed and effective costs are zero."""
    if frame.is_empty():
        return frame
    joined: Final = frame.join(
        _lookup(frame, keys, resolve), on=keys, how="left", nulls_equal=True, maintain_order="left"
    )
    vendor_billed: Final = _resolved("billed_by") == "vendor"
    return joined.with_columns(
        *(pl.coalesce(_resolved(field), pl.col(column)).alias(column) for field, column in _STRING_COLUMNS.items()),
        *(
            pl.when(_resolved(field).is_not_null()).then(pl.lit(label)).otherwise(pl.col(column)).alias(column)
            for column, (field, label) in _ACCOUNT_TYPES.items()
        ),
        *(
            pl.when(vendor_billed).then(pl.lit(0, dtype=frame.schema[column])).otherwise(pl.col(column)).alias(column)
            for column in _OPERATOR_BILLED_COSTS
        ),
    ).select(frame.columns)


__all__ = ("ResolveRow", "overlay_resolved_columns")
