"""Exact-charge checks for llm_translation tests that bill a real call: the call's /spend/logs row must carry
input and output costs and a persisted spend equal to a charge the test computes from the returned usage."""

from __future__ import annotations

import time
from collections.abc import Callable
from math import isclose
from typing import Final

import pytest
from pydantic import BaseModel, RootModel

from e2e_http import Result, Success, unwrap
from e2e_metadata import step
from models import CostMapEntry, SpendLogsParams, TokenCharge, Usage, default_token_charge, served_snapshot_key
from proxy_client import (
    Converged,
    ObservedChat,
    ProxyClient,
    await_converged,
    loaded_rows,
    require_standard_tier,
    require_uncached_usage,
    selected_rates,
    stable_prices,
)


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


def assert_billed_at_default_rate(row: BilledRow, usage: Usage | None, rates: CostMapEntry) -> None:
    """The call billed at the standard-tier rates of its loaded row. Another tier or cached usage skip, because the
    loaded standard token rates are then not the whole price; missing usage or a missing breakdown fail."""
    uncached: Final = require_uncached_usage(usage)
    assert row.metadata and row.metadata.cost_breakdown, f"spend row {row.request_id} has no cost breakdown"
    require_standard_tier(row.metadata.cost_breakdown.service_tier)
    assert_billed(row, uncached, default_token_charge(uncached, rates))


def billed_family_key(row: BilledRow, deployment_model: str) -> str | None:
    """The loaded row a bill names for a deployment answered by a dated snapshot of its model. None when the bill
    names no row, which leaves the price unobservable; a bill naming another model's row fails."""
    if not row.model_map_key:
        return None
    key: Final = served_snapshot_key(row.model_map_key, deployment_model)
    assert key is not None, (
        f"the bill priced row {row.model_map_key!r}, not {deployment_model} or a dated snapshot of it"
    )
    return key


def assert_default_billed(proxy: ProxyClient, call: ObservedChat, select: Callable[[BilledRow], str | None]) -> None:
    """The call's bill matches its usage at the loaded row `select` names for it. The prices are resolved before
    the bill is polled, so a failed price read fails and an unobservable price skips without waiting on the bill."""
    response: Final = unwrap(call.response)
    rows: Final = loaded_rows(stable_prices(call.before, call.after))
    usage: Final = require_uncached_usage(response.usage)
    row: Final = poll_billed_row(proxy, call.key, response.id)
    assert_billed_at_default_rate(row, usage, selected_rates(rows, select(row)))
