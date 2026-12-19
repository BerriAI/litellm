from __future__ import annotations

from dataclasses import dataclass

from litellm.cost.shared.token_cost import BilledTokenRates


@dataclass(frozen=True, slots=True)
class Breakdown:
    """How one priced call's total splits up. ``service_tier``, ``data_residency``, and ``vertex_location`` are
    the ones the costs were priced on, already resolved. Percents are fractions, so 0.05 is 5%."""

    prompt_tokens_cost_usd_dollar: float | None
    completion_tokens_cost_usd_dollar: float | None
    cost_for_built_in_tools_cost_usd_dollar: float | None
    total_cost_usd_dollar: float
    additional_costs: dict[str, float] | None = None  # mutable-ok: the type set_cost_breakdown stores
    original_cost: float | None = None
    discount_percent: float | None = None
    discount_amount: float | None = None
    margin_percent: float | None = None
    margin_fixed_amount: float | None = None
    margin_total_amount: float | None = None
    cache_read_cost: float | None = None
    cache_creation_cost: float | None = None
    reasoning_cost: float | None = None
    service_tier: str | None = None
    data_residency: str | None = None
    vertex_location: str | None = None
    billed_token_rates: BilledTokenRates | None = None


@dataclass(slots=True)
class BreakdownRecorder:
    """Collects the breakdown of the call being priced. The last one recorded wins, as each candidate or tier that
    prices replaces the one before it."""

    latest: Breakdown | None = None

    def record(self, breakdown: Breakdown) -> None:
        self.latest = breakdown


def record_breakdown(recorder: BreakdownRecorder | None, breakdown: Breakdown) -> None:
    if recorder is not None:
        recorder.record(breakdown)
