from typing import Final

import pytest

from litellm.proxy.spend_tracking.lens_endpoints import LensRow, _TotalsRow, build_insights
from litellm.proxy.spend_tracking.lens_roi import PullRequestReport, PullRequestRow, build_report


def _merged(team: str | None, month: str, count: int) -> PullRequestRow:
    return PullRequestRow(team_id=team, merged_month=month, merged=count, opened=0)


def test_cost_divides_included_team_spend_by_the_prs_credited_to_those_teams():
    rows: Final = (
        _merged("eng", "2026-11", 2),
        _merged("eng", "2026-12", 3),
        _merged("data", "2026-12", 1),
        _merged(None, "2026-12", 4),
        PullRequestRow(team_id="support", merged_month=None, merged=0, opened=7),
    )

    report: Final = build_report(rows, included_spend=120.0)

    assert report.roi.model_dump() == {
        "github_connected": True,
        "prs_opened": 7,
        "merged_prs": 10,
        "matched_prs": 6,
        "included_spend": 120.0,
        "included_team_ids": ("data", "eng"),
        "cost_per_merged_pr": 20.0,
    }
    assert (dict(report.by_team), dict(report.by_month)) == ({"data": 1, "eng": 5}, {"2026-11": 2, "2026-12": 8})


@pytest.mark.parametrize(
    ("rows", "included_spend", "merged_prs"),
    [((), 0.0, 0), ((_merged(None, "2026-12", 3),), 0.0, 3), ((_merged("eng", "2026-12", 2),), 0.0, 2)],
    ids=["nothing_merged", "only_unattributed_prs", "team_with_no_gateway_spend"],
)
def test_cost_is_null_rather_than_free_when_there_is_nothing_to_divide(
    rows: tuple[PullRequestRow, ...], included_spend: float, merged_prs: int
):
    roi: Final = build_report(rows, included_spend).roi

    assert (roi.merged_prs, roi.cost_per_merged_pr) == (merged_prs, None)


def _insights(prs: PullRequestReport | None):
    rows: Final = tuple(
        LensRow(tag="lens:task:feature", month="2026-12", team_id=team, team_alias=team, spend=1.0)
        for team in ("eng", "support", None)
    )
    totals: Final = (_TotalsRow(month="2026-12", spend=3.0),)
    return (
        build_insights(rows, totals, sessions=0, days=30)
        if prs is None
        else build_insights(rows, totals, sessions=0, days=30, prs=prs)
    )


def test_connected_rows_say_zero_and_months_with_prs_but_no_spend_still_show():
    insights: Final = _insights(
        build_report((_merged("eng", "2026-11", 2), _merged(None, "2026-12", 1)), included_spend=5.0)
    )

    assert {team.team_id: team.merged_prs for team in insights.by_team} == {"eng": 2, "support": 0, None: 0}
    assert [(month.month, month.spend, month.merged_prs) for month in insights.by_month] == [
        ("2026-11", 0.0, 2),
        ("2026-12", 3.0, 1),
    ]


def test_without_github_every_merged_number_is_null():
    insights: Final = _insights(None)

    assert insights.roi.model_dump() == {
        "github_connected": False,
        "prs_opened": 0,
        "merged_prs": None,
        "matched_prs": None,
        "included_spend": None,
        "included_team_ids": None,
        "cost_per_merged_pr": None,
    }
    assert {team.merged_prs for team in insights.by_team} == {None}
    assert [month.merged_prs for month in insights.by_month] == [None]
