"""PR counts and cost per merged PR for Lens Spend Insights."""

from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from litellm.proxy.utils import PrismaClient, query_raw_within_statement_timeout

_MERGED: Final = "p.merged_at >= $1::date AND p.merged_at < $2::date + 1"
_OPENED: Final = "p.opened_at >= $1::date AND p.opened_at < $2::date + 1"

_PULL_REQUESTS_SQL: Final = f"""
SELECT p.team_id, CASE WHEN {_MERGED} THEN to_char(p.merged_at, 'YYYY-MM') END AS merged_month,
       COUNT(*) FILTER (WHERE {_MERGED}) AS merged, COUNT(*) FILTER (WHERE {_OPENED}) AS opened
FROM "LiteLLM_LensPullRequest" p
WHERE (({_MERGED}) OR ({_OPENED}))
  AND ($3::text IS NULL OR EXISTS (
    SELECT 1 FROM "LiteLLM_TeamTable" t WHERE t.team_id = p.team_id AND t.organization_id = $3))
GROUP BY 1, 2"""

_TEAM_SPEND_SQL: Final = """
SELECT COALESCE(SUM(d.spend), 0) AS spend
FROM "LiteLLM_DailyTeamSpend" d
WHERE d.team_id = ANY($3::text[]) AND d.date >= $1 AND d.date <= $2"""

_PEOPLE_SQL: Final = f"""
SELECT p.user_id, COUNT(*) AS merged
FROM "LiteLLM_LensPullRequest" p
WHERE p.team_id = $3 AND p.user_id IS NOT NULL AND {_MERGED}
GROUP BY 1"""

Read: TypeAlias = Callable[..., Awaitable[Sequence[Mapping[str, object]]]]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class PullRequestRow(_Frozen):
    team_id: str | None = None
    merged_month: str | None = None
    merged: int = 0
    opened: int = 0


class _SpendRow(_Frozen):
    spend: float


class _PersonRow(_Frozen):
    user_id: str
    merged: int


class LensRoi(_Frozen):
    github_connected: bool
    prs_opened: int
    merged_prs: int | None = Field(
        default=None, description="Every PR merged in the period. Null until GitHub is connected"
    )
    matched_prs: int | None = Field(default=None, description="Merged PRs credited to a team. Divides included_spend")
    included_spend: float | None = Field(default=None, description="Total spend of the teams in included_team_ids")
    included_team_ids: Sequence[str] | None = Field(default=None, description="Teams that merged a PR in the period")
    cost_per_merged_pr: float | None = Field(
        default=None, description="included_spend / matched_prs. Null when no team has both spend and a merged PR"
    )


@dataclass(frozen=True, slots=True)
class PullRequestReport:
    roi: LensRoi
    by_team: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    by_month: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def merged_by_team(self, team_id: str | None) -> int | None:
        return self.by_team.get(team_id or "", 0) if self.roi.github_connected else None

    def merged_in_month(self, month: str) -> int | None:
        return self.by_month.get(month, 0) if self.roi.github_connected else None


GITHUB_NOT_CONNECTED: Final = PullRequestReport(roi=LensRoi(github_connected=False, prs_opened=0))


async def github_connected() -> bool:
    """TODO(LIT-12266): read the stored GitHub connection. Until that lands no company has one."""
    return False


def _count_by(pairs: Iterable[tuple[str | None, int]]) -> Mapping[str, int]:
    counted: Final = tuple((key, count) for key, count in pairs if key and count)
    return MappingProxyType(
        {key: sum(count for other, count in counted if other == key) for key in sorted({key for key, _ in counted})}
    )


def merged_by_team(rows: Sequence[PullRequestRow]) -> Mapping[str, int]:
    return _count_by((row.team_id, row.merged) for row in rows)


def build_report(rows: Sequence[PullRequestRow], included_spend: float) -> PullRequestReport:
    by_team: Final = merged_by_team(rows)
    matched: Final = sum(by_team.values())
    return PullRequestReport(
        roi=LensRoi(
            github_connected=True,
            prs_opened=sum(row.opened for row in rows),
            merged_prs=sum(row.merged for row in rows),
            matched_prs=matched,
            included_spend=included_spend,
            included_team_ids=tuple(by_team),
            cost_per_merged_pr=included_spend / matched if matched and included_spend > 0 else None,
        ),
        by_team=by_team,
        by_month=_count_by((row.merged_month, row.merged) for row in rows),
    )


def _reader(prisma_client: PrismaClient, start: date, end: date) -> Read:
    async def read(sql: str, *params: object) -> Sequence[Mapping[str, object]]:
        return await query_raw_within_statement_timeout(
            prisma_client, sql, start.isoformat(), end.isoformat(), *params, what="Lens spend insights"
        )

    return read


async def load_report(
    prisma_client: PrismaClient, start: date, end: date, organization_id: str | None, github_connected: bool
) -> PullRequestReport:
    read: Final = _reader(prisma_client, start, end)
    rows: Final = TypeAdapter(tuple[PullRequestRow, ...]).validate_python(
        await read(_PULL_REQUESTS_SQL, organization_id)
    )
    if not github_connected:
        return PullRequestReport(roi=LensRoi(github_connected=False, prs_opened=sum(row.opened for row in rows)))
    teams: Final = tuple(merged_by_team(rows))
    if not teams:
        return build_report(rows, included_spend=0.0)
    spend: Final = TypeAdapter(tuple[_SpendRow, ...]).validate_python(await read(_TEAM_SPEND_SQL, teams))
    return build_report(rows, included_spend=spend[0].spend)


async def merged_by_person(
    prisma_client: PrismaClient, start: date, end: date, team_id: str, github_connected: bool
) -> Mapping[str, int] | None:
    if not github_connected:
        return None
    rows: Final = TypeAdapter(tuple[_PersonRow, ...]).validate_python(
        await _reader(prisma_client, start, end)(_PEOPLE_SQL, team_id)
    )
    return MappingProxyType({row.user_id: row.merged for row in rows})
