from datetime import date
from typing import Final

import pytest

from litellm.proxy.spend_tracking.lens_endpoints import LensRow, Price, _TotalsRow, build_insights, optimizations

_PRICES: Final = {
    "big": Price(model="big", provider="acme", per_token=10.0, input=8.0, cache_read=0.8),
    "small": Price(model="small", provider="acme", per_token=1.0, input=0.8, cache_read=0.08),
}


def _price_of(model: str, provider: str | None) -> Price | None:
    return _PRICES.get(model)


def _row(tag: str, spend: float, model: str = "big", team: str = "t1", prompt: float = 0, cached: float = 0) -> LensRow:
    return LensRow(
        tag=tag,
        month="2026-12",
        model=model,
        custom_llm_provider="acme",
        team_id=team,
        team_alias=f"{team}-alias",
        spend=spend,
        prompt_tokens=prompt,
        cache_read_tokens=cached,
    )


def test_build_insights_splits_labeled_spend_by_task_and_team():
    rows: Final = (
        _row("lens:task:debugging", 3.0, team="t1"),
        _row("lens:task:feature", 1.0, team="t1"),
        _row("lens:task:feature", 2.0, team="t2"),
        _row("lens:difficulty:2", 6.0, team="t1"),
    )
    totals: Final = (_TotalsRow(month="2026-12", spend=10.0, tokens=1234),)

    insights: Final = build_insights(rows, totals, sessions=4, days=30)

    assert (insights.total_spend, insights.labeled_spend, insights.total_tokens, insights.sessions) == (
        10.0,
        6.0,
        1234,
        4,
    )
    assert {item.task: item.spend for item in insights.by_task} == {"debugging": 3.0, "feature": 3.0}
    assert {team.team_id: dict(team.by_task) for team in insights.by_team} == {
        "t1": {"debugging": 3.0, "feature": 1.0},
        "t2": {"feature": 2.0},
    }
    assert [team.spend for team in insights.by_team] == [4.0, 2.0]
    assert [(month.month, month.spend, month.merged_prs) for month in insights.by_month] == [("2026-12", 10.0, None)]


def test_routine_work_on_the_most_expensive_model_is_priced_against_the_cheaper_one():
    rows: Final = (
        _row("lens:difficulty:1", 100.0, model="big"),
        _row("lens:difficulty:2", 50.0, model="big"),
        _row("lens:difficulty:5", 900.0, model="big"),
        _row("lens:difficulty:1", 10.0, model="small"),
    )

    found: Final = optimizations(rows, days=15, price_of=_price_of, today=date(2026, 12, 22))

    routine: Final = [item for item in found if item.kind == "routine_on_expensive_model"]
    assert len(routine) == 1
    assert routine[0].monthly_savings == pytest.approx(150.0 * (1 - 1.0 / 10.0) * 2)
    assert "small" in routine[0].title


def test_savings_under_fifty_dollars_a_month_are_dropped():
    rows: Final = (_row("lens:difficulty:1", 20.0, model="big"), _row("lens:difficulty:1", 1.0, model="small"))

    assert optimizations(rows, days=30, price_of=_price_of, today=date(2026, 12, 22)) == ()


def test_only_teams_well_below_the_org_cache_share_are_flagged():
    rows: Final = (
        _row("lens:task:feature", 1.0, model="small", team="cached", prompt=1_000, cached=800),
        _row("lens:task:feature", 1.0, model="small", team="cold", prompt=1_000, cached=0),
        _row("lens:task:feature", 1.0, model="small", team="close", prompt=1_000, cached=300),
    )

    found: Final = optimizations(rows, days=30, price_of=_price_of, today=date(2026, 12, 22))

    org_share: Final = 1_100 / 3_000
    assert [(item.kind, item.title) for item in found] == [
        ("low_cache_hit_rate", "Raise prompt cache hits for cold-alias")
    ]
    assert found[0].monthly_savings == pytest.approx(round(org_share * 1_000 * (0.8 - 0.08), 2))
