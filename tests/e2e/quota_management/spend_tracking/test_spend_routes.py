"""Breadth check: query every route on the spend read surface and show what it
returns.

Spend tracking sprawls across many routes (model-cost / key / user / team / org /
customer aggregation, tags, and activity reports). Most are served with
`include_in_schema=False`, so they do NOT appear in `/openapi.json` - discovery
from the schema alone misses ~70% of the surface. So we probe a curated, verified
list directly, plus any spend route the schema does list (to auto-catch new ones).

Each probe captures status AND body, so a failure shows the proxy's actual error
(a 500 traceback, a 404 meaning the route was removed) rather than a bare code.
Run with `-rA` (or `-s`) to print every route's response, not just failures.

Healthy == route exists (not 404) and handler did not crash (not 5xx). A 4xx
(missing params / auth nuance) still means the route is wired and ran. Cheap and
fast: no batch-write wait, no provider calls.
"""

from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Final

import pytest
from e2e_http import ProbeResult
from e2e_metadata import Domain, Route, Subject, meta
from models import DateRangeParams
from spend_e2e_client import SpendClient

pytestmark = pytest.mark.e2e

# Verified present and responsive on a live proxy. One per row of the spend
# surface: key / user / team / org / customer aggregation, model-cost, tags,
# activity. Most are include_in_schema=False, so keep this list exhaustive by
# hand; the schema test below only auto-catches the visible minority. Excluded
# by design: path-param routes (/spend/logs/ui/{request_id}), POST readers
# (/spend/calculate has its own test, /global/spend/end_users), mutating
# POSTs (/global/spend/reset, /global/spend/refresh), and /provider/budgets,
# which 500s whenever router_settings.provider_budget_config is absent, so it
# is only probeable on a proxy configured with provider budget routing.
SPEND_ROUTES = (
    "/spend/keys",
    "/spend/users",
    "/spend/tags",
    "/spend/logs",
    "/spend/logs/ui",
    "/spend/logs/v2",
    "/spend/logs/session/ui",
    "/global/spend",
    "/global/spend/keys",
    "/global/spend/teams",
    "/global/spend/models",
    "/global/spend/provider",
    "/global/spend/report",
    "/global/spend/tags",
    "/global/spend/logs",
    "/global/spend/all_tag_names",
    "/global/all_end_users",
    "/global/activity",
    "/global/activity/model",
    "/global/activity/exceptions",
    "/global/activity/exceptions/deployment",
    "/user/daily/activity",
    "/user/daily/activity/aggregated",
    "/team/daily/activity",
    "/organization/daily/activity",
    "/customer/daily/activity",
    "/end_user/daily/activity",
    "/tag/daily/activity",
    "/key/list",
    "/user/list",
    "/team/list",
    "/organization/list",
    "/customer/list",
)

_SPEND_PREFIXES = ("/spend", "/global/spend", "/global/activity")

_CAPTURE_RATE_ROUTE: Final = "/spend/capture_rate"

# Served from the MonthlyGlobalSpend / DailyTagSpend / Last30d* views, which the
# proxy creates in the background once the schema migrations have landed, so on a
# fresh database they can 500 for a while after the proxy starts serving.
_VIEW_BACKED_ROUTES: Final = frozenset(
    (
        "/global/spend",
        "/global/spend/keys",
        "/global/spend/models",
        "/global/spend/tags",
        "/global/spend/logs",
    )
)


def _date_range() -> DateRangeParams:
    # Satisfies date-required endpoints (report/activity/provider); ignored elsewhere.
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=1)
    return DateRangeParams(start_date=start.isoformat(), end_date=end.isoformat())


def _probe(client: SpendClient, route: str) -> ProbeResult:
    if route in _VIEW_BACKED_ROUTES:
        return client.probe_until_healthy(route, params=_date_range())
    return client.probe(route, params=_date_range())


_LIST_ROUTES: Final = MappingProxyType(
    {
        "/key/list": Route.KEY_MANAGEMENT,
        "/user/list": Route.USER_MANAGEMENT,
        "/team/list": Route.TEAM_MANAGEMENT,
        "/organization/list": Route.ORGANIZATION_MANAGEMENT,
        "/customer/list": Route.CUSTOMER_MANAGEMENT,
    }
)

_ROUTE_CASES: Final = tuple(
    pytest.param(
        path,
        marks=meta(Subject(domain=Domain.SPEND_BUDGETS, route=_LIST_ROUTES.get(path, Route.SPEND_REPORTING))),
    )
    for path in SPEND_ROUTES
)


@pytest.mark.parametrize("route", _ROUTE_CASES)
def test_spend_route_responsive(client: SpendClient, route: str) -> None:
    result = _probe(client, route)
    print(f"{route} -> {result.status_code}\n{result.body[:600]}")
    assert result.healthy, f"{route} -> {result.status_code}\n{result.body[:600]}"


@meta(
    Subject(
        domain=Domain.SPEND_BUDGETS,
        route=Route.SPEND_REPORTING,
    )
)
def test_schema_listed_spend_routes_are_responsive(client: SpendClient) -> None:
    """Probe any spend GET route the schema lists that isn't in SPEND_ROUTES."""
    schema = client.openapi()
    assert schema.paths, "/openapi.json had no paths"

    discovered = [
        path
        for path, spec in schema.paths.items()
        if "get" in spec.methods
        and "{" not in path
        and any(path.startswith(prefix) for prefix in _SPEND_PREFIXES)
    ]
    extras = [path for path in discovered if path not in (*SPEND_ROUTES, _CAPTURE_RATE_ROUTE)]

    params = _date_range()
    results = [(path, client.probe(path, params=params)) for path in extras]
    for path, result in results:
        print(f"{path} -> {result.status_code}")
    offenders = [
        f"{path} -> {result.status_code}\n{result.body[:600]}"
        for path, result in results
        if not result.healthy
    ]
    assert not offenders, "non-responsive schema spend routes:\n" + "\n".join(offenders)


@meta(
    Subject(
        domain=Domain.SPEND_BUDGETS,
        route=Route.SPEND_REPORTING,
    )
)
def test_capture_rate_reports_or_names_the_missing_billing_key_or_the_experimental_flag(client: SpendClient) -> None:
    result: Final = client.probe(_CAPTURE_RATE_ROUTE, params=_date_range())
    print(f"{_CAPTURE_RATE_ROUTE} -> {result.status_code}\n{result.body[:600]}")
    assert (
        result.status_code == 200
        or (result.status_code == 503 and "OPENAI_ADMIN_KEY is not set" in result.body)
        or (result.status_code == 404 and "LITELLM_ENABLE_EXPERIMENTAL_SPEND_RECONCILIATION=true" in result.body)
    ), f"{_CAPTURE_RATE_ROUTE} -> {result.status_code}\n{result.body[:600]}"
