"""Exact-charge checks for llm_translation tests that bill a real call: the call's /spend/logs row must carry
input and output costs and a persisted spend equal to a charge the test computes from the returned usage."""

from __future__ import annotations

import time
from collections.abc import Mapping
from math import isclose
from typing import Final

import pytest
from pydantic import BaseModel, RootModel

from e2e_http import Result, Success
from e2e_metadata import step
from models import CostMapEntry, SpendLogsParams, TokenCharge, Usage, default_token_charge
from proxy_client import Converged, ProxyClient, await_converged


class BilledCostBreakdown(BaseModel, frozen=True):
    input_cost: float | None = None
    output_cost: float | None = None
    service_tier: str | None = None


class ModelMapInformation(BaseModel, frozen=True):
    model_map_key: str | None = None


class BilledRowMetadata(BaseModel, frozen=True):
    cost_breakdown: BilledCostBreakdown | None = None
    model_map_information: ModelMapInformation | None = None


class BilledRow(BaseModel, frozen=True):
    request_id: str | None = None
    spend: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    metadata: BilledRowMetadata | None = None

    @property
    def model_map_key(self) -> str | None:
        information: Final = self.metadata.model_map_information if self.metadata else None
        return information.model_map_key if information else None


class _BilledRows(RootModel[list[BilledRow]], frozen=True):
    pass


def _same_cost(actual: float | None, expected: float) -> bool:
    return actual is not None and isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-12)


def _matching_row(read: Result[_BilledRows], request_id: str) -> BilledRow | None:
    rows: Final = read.data.root if isinstance(read, Success) else ()
    return next((row for row in rows if row.request_id == request_id and _has_breakdown(row)), None)


def _has_breakdown(row: BilledRow) -> bool:
    breakdown: Final = row.metadata.cost_breakdown if row.metadata else None
    return breakdown is not None and breakdown.input_cost is not None


@step("Wait for the cost breakdown of {request_id} in the key's /spend/logs")
def poll_billed_row(proxy: ProxyClient, key: str, request_id: str | None) -> BilledRow:
    """Poll /spend/logs until the call's row lands with a cost breakdown (rows flush ~60s behind the call via
    proxy_batch_write_at)."""
    assert request_id, "the response carried no id to find its bill by"
    outcome: Final = await_converged(
        lambda: _matching_row(
            proxy.transport.get(
                "/spend/logs",
                headers=proxy.transport.master,
                params=SpendLogsParams(api_key=key),
                response_type=_BilledRows,
            ),
            request_id,
        ),
        converged=lambda row: row is not None,
        timeout=proxy.poll_timeout,
        interval=proxy.poll_interval,
        now=time.monotonic,
        sleep=time.sleep,
    )
    row: Final = outcome.result if isinstance(outcome, Converged) else None
    if row is None:
        pytest.fail(f"no spend row with a cost breakdown landed for {request_id} before the deadline")
    return row


def assert_billed(row: BilledRow, usage: Usage, expected: TokenCharge) -> None:
    assert row.metadata and row.metadata.cost_breakdown, f"spend row {row.request_id} has no cost breakdown"
    breakdown: Final = row.metadata.cost_breakdown
    assert (row.prompt_tokens, row.completion_tokens) == (usage.prompt_tokens, usage.completion_tokens), (
        f"logged tokens ({row.prompt_tokens}, {row.completion_tokens}) disagree with the returned usage {usage}"
    )
    assert _same_cost(breakdown.input_cost, expected.input_cost), (
        f"input_cost {breakdown.input_cost} != expected {expected.input_cost} for usage {usage}"
    )
    assert _same_cost(breakdown.output_cost, expected.output_cost), (
        f"output_cost {breakdown.output_cost} != expected {expected.output_cost} for usage {usage}"
    )
    assert _same_cost(row.spend, expected.total), (
        f"persisted spend {row.spend} != expected {expected.total} ({expected}) for usage {usage}"
    )


def assert_billed_at_catalog_rate(
    row: BilledRow, usage: Usage | None, catalog: Mapping[str, CostMapEntry], catalog_key: str
) -> None:
    """The call billed at its standard-tier row of the pinned catalog. A provider that served it on another
    tier is a setup gap, not a misprice, since the standard row then does not apply."""
    assert usage is not None, "the response carried no usage to bill"
    assert row.metadata and row.metadata.cost_breakdown, f"spend row {row.request_id} has no cost breakdown"
    tier: Final = row.metadata.cost_breakdown.service_tier
    assert tier is None, f"the provider served the call on tier {tier!r}, so the standard rows do not apply"
    rates: Final = catalog.get(catalog_key)
    assert rates is not None, f"the loaded cost map has no {catalog_key} row"
    assert_billed(row, usage, default_token_charge(usage, rates))
