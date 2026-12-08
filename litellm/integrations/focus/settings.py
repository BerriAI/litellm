"""Opt-in FOCUS export settings, read from the environment and the ``callback_settings.focus`` config block."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, model_validator
from typing_extensions import Self

FocusSource: TypeAlias = Literal["daily_spend", "spend_logs"]
FocusDataGranularity: TypeAlias = Literal["daily", "hourly"]
BilledBy: TypeAlias = Literal["operator", "vendor"]

_ENV_VARS: Final = MappingProxyType(
    {
        "source": "FOCUS_SOURCE",
        "data_granularity": "FOCUS_DATA_GRANULARITY",
        "provider_entity_names": "FOCUS_PROVIDER_ENTITY_NAMES",
    }
)


class FocusCallbackSettings(BaseModel):
    """The ``callback_settings.focus`` block. The three switches can also come from ``_ENV_VARS``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: FocusSource | None = None
    data_granularity: FocusDataGranularity | None = None
    provider_entity_names: bool | None = None
    billing_account_id: str | None = None
    billing_account_name: str | None = None
    sub_account_id: str | None = None
    sub_account_name: str | None = None
    billed_by: BilledBy | None = None
    invoice_issuer_name: str | None = None
    region_id: str | None = None
    region_name: str | None = None

    @model_validator(mode="after")
    def _billing_keys_are_consistent(self) -> Self:
        if (self.region_id is None) != (self.region_name is None):
            raise ValueError("callback_settings.focus region_id and region_name must be set together")
        if self.sub_account_name is not None and self.sub_account_id is None:
            raise ValueError("callback_settings.focus sub_account_name needs sub_account_id")
        billing_keys: Final = (
            self.billing_account_name,
            self.sub_account_id,
            self.billed_by,
            self.invoice_issuer_name,
            self.region_id,
        )
        if self.billing_account_id is None and any(key is not None for key in billing_keys):
            raise ValueError("callback_settings.focus billing settings need billing_account_id")
        return self


@dataclass(frozen=True, slots=True)
class FocusBillingSettings:
    """Billing identity columns set by the operator, since LiteLLM usage data does not carry them."""

    billing_account_id: str
    billing_account_name: str
    billed_by: BilledBy = "operator"
    sub_account_id: str | None = None
    sub_account_name: str | None = None
    invoice_issuer_name: str | None = None
    region_id: str | None = None
    region_name: str | None = None


@dataclass(frozen=True, slots=True)
class FocusExportSettings:
    source: FocusSource = "daily_spend"
    data_granularity: FocusDataGranularity = "daily"
    provider_entity_names: bool = False
    billing: FocusBillingSettings | None = None


def _billing(block: FocusCallbackSettings) -> FocusBillingSettings | None:
    if block.billing_account_id is None:
        return None
    return FocusBillingSettings(
        billing_account_id=block.billing_account_id,
        billing_account_name=block.billing_account_name or block.billing_account_id,
        billed_by=block.billed_by or "operator",
        sub_account_id=block.sub_account_id,
        sub_account_name=block.sub_account_name or block.sub_account_id,
        invoice_issuer_name=block.invoice_issuer_name,
        region_id=block.region_id,
        region_name=block.region_name,
    )


def parse_focus_export_settings(*, environ: Mapping[str, str], block: object) -> FocusExportSettings:
    """Merge the env switches with the config block, where the block wins, and validate the combination."""
    from_env: Final = FocusCallbackSettings.model_validate(
        {key: environ[name].strip().lower() for key, name in _ENV_VARS.items() if environ.get(name, "").strip()}
    )
    from_block: Final = FocusCallbackSettings.model_validate(block if block is not None else {})
    merged: Final = from_env.model_copy(update=from_block.model_dump(exclude_none=True))
    source: Final = merged.source or "daily_spend"
    data_granularity: Final = merged.data_granularity or "daily"
    if data_granularity == "hourly" and source != "spend_logs":
        raise ValueError("FOCUS data_granularity 'hourly' needs source 'spend_logs' (FOCUS_SOURCE=spend_logs)")
    return FocusExportSettings(
        source=source,
        data_granularity=data_granularity,
        provider_entity_names=bool(merged.provider_entity_names),
        billing=_billing(merged),
    )


def proxy_focus_export_settings() -> FocusExportSettings:
    import litellm

    environ: Final = MappingProxyType(
        {
            "FOCUS_SOURCE": os.getenv("FOCUS_SOURCE", ""),
            "FOCUS_DATA_GRANULARITY": os.getenv("FOCUS_DATA_GRANULARITY", ""),
            "FOCUS_PROVIDER_ENTITY_NAMES": os.getenv("FOCUS_PROVIDER_ENTITY_NAMES", ""),
        }
    )
    return parse_focus_export_settings(environ=environ, block=litellm.callback_settings.get("focus"))


__all__ = (
    "BilledBy",
    "FocusBillingSettings",
    "FocusCallbackSettings",
    "FocusDataGranularity",
    "FocusExportSettings",
    "FocusSource",
    "parse_focus_export_settings",
    "proxy_focus_export_settings",
)
