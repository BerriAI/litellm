import json
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime, time, timedelta, timezone
from typing import Final, Protocol

from pydantic import TypeAdapter

from litellm.repositories import rows as database_rows
from litellm.types.roi_calculator import ROIBranchAttribution, ROIBranchSpend, ROIPullRecord


class BranchSpendDatabase(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


async def read_branch_spend(
    database: BranchSpendDatabase, start: date, end: date, repos: tuple[str, ...], *, casefold_repo: bool = False
) -> tuple[ROIBranchSpend, ...]:
    if not repos:
        return ()

    result: Final = await database_rows.SpendLogRowsRepository(database).branch_spend(
        datetime.combine(start, time.min, timezone.utc).isoformat(),
        datetime.combine(end + timedelta(days=1), time.min, timezone.utc).isoformat(),
        json.dumps(repos),
        casefold_repo,
    )
    return TypeAdapter(tuple[ROIBranchSpend, ...]).validate_python(result)


def attribute_branches(
    pulls: tuple[ROIPullRecord, ...], spend: tuple[ROIBranchSpend, ...] | None
) -> Mapping[tuple[str, int], ROIBranchAttribution]:
    return attribute_branch_keys(
        tuple(
            (pull["repo"], pull["number"], pull.get("source_repo", ""), pull.get("source_branch", "")) for pull in pulls
        ),
        spend,
    )


def attribute_branch_keys(
    pulls: tuple[tuple[str, int, str, str], ...], spend: tuple[ROIBranchSpend, ...] | None
) -> Mapping[tuple[str, int], ROIBranchAttribution]:
    counts: Final = Counter((pull[2], pull[3]) for pull in pulls)
    costs: Final = {(row.repo, row.branch): row for row in spend or ()}

    def attribute(pull: tuple[str, int, str, str]) -> ROIBranchAttribution:
        repo: Final = pull[2]
        branch: Final = pull[3]
        cost: Final = costs.get((repo, branch))
        if spend is None:
            return ROIBranchAttribution(repo=repo, branch=branch, status="unavailable")
        if not repo or not branch or cost is None:
            return ROIBranchAttribution(repo=repo, branch=branch)
        if counts[(repo, branch)] != 1:
            return ROIBranchAttribution(repo=repo, branch=branch, status="ambiguous")
        return ROIBranchAttribution(
            repo=repo, branch=branch, spend=cost.spend, requests=cost.requests, status="matched"
        )

    return {(pull[0], pull[1]): attribute(pull) for pull in pulls}
