"""Fail when a read path's database work grows with the size of the tables it reads.

Seeds the growing tables with 100,000 and then 1,000,000 rows of other traffic beside a fixed set of probe rows, then
calls each path in a fresh process through the proxy app against that database, as the proxy admin or as a team member
with a virtual key, and reads the work its statements did from pg_stat_statements and pg_stat_user_tables. Each path
asks for the probe rows only, so its rows read and shared buffers must stay within the growth budget between the two
sizes. A path that is over budget on main stays green only through its OVER_BUDGET entry, which names the open ticket
that fixes it and the most growth allowed until then. An entry whose path fits the budget fails so the fix deletes it.

Usage: python sql_work_budget.py            (needs DATABASE_URL pointing at a migrated, empty database)
       python sql_work_budget.py measure <anchor>    (one size, called by the run above)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import urlencode

if TYPE_CHECKING:
    import httpx

    from litellm.proxy.utils import PrismaClient, ProxyLogging

SIZES: Final = (100_000, 1_000_000)
ROW_GROWTH_BUDGET: Final = 64
BUFFER_GROWTH_BUDGET: Final = 256
WINDOW_DAYS: Final = 7
FILLER_DAYS: Final = 30
MARK: Final = "/* sql-work-budget */"
REPO_ROOT: Final = Path(__file__).resolve().parents[3]
RUST_QUERY: Final = "litellm/rust/crates/repositories/src/end_user/queries/find_restricted_end_user_ids.sql"
MEMBER_KEY_ENV: Final = "SQL_WORK_BUDGET_MEMBER_KEY"


@dataclass(frozen=True, slots=True)
class Allowance:
    ticket: str
    rows_read: int
    buffers: int


OVER_BUDGET: Final[Mapping[str, Allowance]] = MappingProxyType(
    {
        "GET /spend/logs/ui?group_by_session=true": Allowance("LIT-11536", ROW_GROWTH_BUDGET, 28_500),
        "GET /spend/logs/ui as a team member": Allowance("LIT-11536", 320_000, 20_500),
        "GET /spend/logs/ui?group_by_session=true as a team member": Allowance("LIT-11536", 305_000, 9_100),
    }
)

PROBE_SQL: Final = """
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
INSERT INTO "LiteLLM_TeamTable" (team_id, team_alias, members, members_with_roles, team_member_permissions)
VALUES ('team-probe', 'probe team', ARRAY['member-probe'], '[{"user_id": "member-probe", "role": "user"}]',
    ARRAY['/spend/logs']);
INSERT INTO "LiteLLM_UserTable" (user_id, user_email) VALUES ('user-probe', 'probe@example.com');
INSERT INTO "LiteLLM_UserTable" (user_id, user_email, user_role, teams)
VALUES ('member-probe', 'member@example.com', 'internal_user', ARRAY['team-probe']);
INSERT INTO "LiteLLM_TeamMembership" (user_id, team_id) VALUES ('member-probe', 'team-probe');
INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, team_id, user_id)
VALUES ('key-probe', 'probe key', 'team-probe', 'user-probe');
INSERT INTO "LiteLLM_VerificationToken" (token, key_alias, user_id) VALUES (:'member_token', 'member key', 'member-probe');
INSERT INTO "LiteLLM_EndUserTable" (user_id, blocked) VALUES ('end-user-probe', true);
INSERT INTO "LiteLLM_SpendLogs" (
    request_id, litellm_call_id, call_type, api_key, spend, total_tokens, prompt_tokens, completion_tokens,
    "startTime", "endTime", model, "user", team_id, end_user, session_id, status
)
SELECT 'req-probe-' || n, 'call-probe-' || n, 'acompletion',
    CASE WHEN n % 2 = 0 THEN 'key-probe' ELSE 'jwt-session-user-probe' END,
    0.002, 30, 20, 10, :'anchor'::timestamp - make_interval(mins => n * 7),
    :'anchor'::timestamp - make_interval(mins => n * 7) + interval '1 second',
    'gpt-4o', 'user-probe', 'team-probe', 'end-user-probe', 'session-probe-' || (n / 10), 'success'
FROM generate_series(0, 199) AS n;
INSERT INTO "LiteLLM_DailyTeamSpend" (
    id, team_id, date, api_key, model, custom_llm_provider, spend, prompt_tokens, completion_tokens,
    api_requests, successful_requests, updated_at
)
SELECT 'team-day-probe-' || day || '-' || key_index, 'team-probe', to_char(:'anchor'::date - day, 'YYYY-MM-DD'),
    CASE WHEN key_index = 0 THEN 'key-probe' ELSE 'jwt-session-user-probe' END, 'gpt-4o', 'openai', 0.2, 2000, 1000, 100, 100, now()
FROM generate_series(0, 6) AS day, generate_series(0, 1) AS key_index;
INSERT INTO "LiteLLM_DailyUserSpend" (
    id, user_id, date, api_key, model, custom_llm_provider, spend, prompt_tokens, completion_tokens,
    api_requests, successful_requests, updated_at
)
SELECT 'user-day-probe-' || day || '-' || model_index, 'user-probe', to_char(:'anchor'::date - day, 'YYYY-MM-DD'),
    'key-probe', 'model-probe-' || model_index, 'openai', 0.2, 2000, 1000, 100, 100, now()
FROM generate_series(0, 6) AS day, generate_series(0, 4) AS model_index;
INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, state, applied_at)
SELECT 'delivery-batch-' || n, 'req-probe-' || n, '{}'::jsonb, true, 'applied', now() AT TIME ZONE 'UTC'
FROM generate_series(0, 49) AS n;
INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, state, attempts, next_attempt_at)
SELECT 'delivery-retry-' || n, 'req-probe-' || n, '{}'::jsonb, false, 'pending', 1,
    (now() AT TIME ZONE 'UTC') + interval '1 day'
FROM generate_series(0, 19) AS n;
INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, state, attempts)
SELECT 'delivery-parked-' || n, 'req-probe-' || n, '{}'::jsonb, false, 'parked', 3
FROM generate_series(0, 9) AS n;
"""

FILLER_SQL: Final = """
INSERT INTO "LiteLLM_SpendLogs" (
    request_id, litellm_call_id, call_type, api_key, spend, total_tokens, prompt_tokens, completion_tokens,
    "startTime", "endTime", model, "user", team_id, end_user, session_id, status
)
SELECT 'req-' || n, 'call-' || n, 'acompletion', CASE WHEN n % 10 = 0 THEN 'jwt-session-user-' || (n % 2000) ELSE 'key-' || (n % 5000) END,
    0.001, 30, 20, 10, :'anchor'::timestamp - make_interval(mins => n % (:filler_days * 1440)),
    :'anchor'::timestamp - make_interval(mins => n % (:filler_days * 1440)) + interval '1 second',
    'gpt-4o', 'user-' || (n % 2000), 'team-' || (n % 200), 'end-user-' || (n % 50000), 'session-' || (n / 20),
    'success'
FROM generate_series(:first, :last) AS n;
INSERT INTO "LiteLLM_SpendLogDelivery" (delivery_id, request_id, accounting_payload, is_batch, state, applied_at)
SELECT 'delivery-' || n, 'req-' || n, '{}'::jsonb, false, 'applied',
    (now() AT TIME ZONE 'UTC') - make_interval(secs => n % 3600)
FROM generate_series(:first, :last) AS n;
INSERT INTO "LiteLLM_EndUserTable" (user_id) SELECT 'end-user-' || n FROM generate_series(:first, :last) AS n;
INSERT INTO "LiteLLM_DailyTeamSpend" (
    id, team_id, date, api_key, model, custom_llm_provider, spend, prompt_tokens, completion_tokens,
    api_requests, successful_requests, updated_at
)
SELECT 'team-day-' || n, 'team-' || (n % 200), to_char(:'anchor'::date - (n % :filler_days), 'YYYY-MM-DD'),
    CASE WHEN n % 10 = 0 THEN 'jwt-session-user-' || (n % 2000) ELSE 'key-' || (n % 5000) END, 'model-' || n, 'openai', 0.1, 200, 100, 10, 10, now()
FROM generate_series(:first, :last) AS n;
INSERT INTO "LiteLLM_DailyUserSpend" (
    id, user_id, date, api_key, model, custom_llm_provider, spend, prompt_tokens, completion_tokens,
    api_requests, successful_requests, updated_at
)
SELECT 'user-day-' || n, 'user-' || (n % 2000), to_char(:'anchor'::date - (n % :filler_days), 'YYYY-MM-DD'),
    'key-' || (n % 5000), 'model-' || n, 'openai', 0.1, 200, 100, 10, 10, now()
FROM generate_series(:first, :last) AS n;
VACUUM ANALYZE;
"""

TABLE_READS_SQL: Final = f"""{MARK}
SELECT COALESCE(json_object_agg(relname, seq_tup_read + COALESCE(idx_tup_fetch, 0)), '{{}}')
FROM pg_stat_user_tables WHERE relname LIKE 'LiteLLM\\_%'"""

OTHER_BACKENDS_SQL: Final = f"""{MARK}
SELECT count(*) FROM pg_stat_activity
WHERE datname = current_database() AND pid <> pg_backend_pid() AND backend_type = 'client backend'"""

STATEMENTS_SQL: Final = f"""{MARK}
SELECT COALESCE(json_agg(json_build_array(query, calls, rows, shared_blks_hit + shared_blks_read)), '[]')
FROM pg_stat_statements
WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database()) AND query NOT LIKE '%sql-work-budget%'"""


def database_url() -> str:
    url: Final = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL must point at a migrated, empty database")
    return url


def psql(sql: str, variables: Mapping[str, str] = MappingProxyType({})) -> str:
    completed: Final = subprocess.run(
        [
            "psql",
            "--no-psqlrc",
            "--set=ON_ERROR_STOP=1",
            "--quiet",
            "--tuples-only",
            "--no-align",
            f"--dbname={database_url()}",
            *(f"--set={name}={value}" for name, value in variables.items()),
        ],
        input=sql,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"psql failed:\n{completed.stderr}")
    return completed.stdout.strip()


@dataclass(frozen=True, slots=True)
class Statement:
    query: str
    calls: int
    rows: int
    buffers: int


@dataclass(frozen=True, slots=True)
class Work:
    rows_read: int
    buffers: int
    statements: tuple[Statement, ...]


def table_reads() -> Mapping[str, int]:
    return MappingProxyType({name: int(count) for name, count in json.loads(psql(TABLE_READS_SQL)).items()})


def wait_for_other_backends_to_exit() -> None:
    deadline: Final = time.monotonic() + 30
    while psql(OTHER_BACKENDS_SQL) != "0":
        if time.monotonic() > deadline:
            raise SystemExit("the proxy's database connections did not close within 30 seconds")
        time.sleep(0.1)


async def measured(run: Callable[[], Awaitable[None]], prisma_client: PrismaClient) -> Work:
    """A backend reports its table statistics up to ten seconds after it goes idle but always as it exits, so the
    proxy opens its Prisma and Rust pools before each path and closes them after it, and the reads are taken once
    their backends are gone."""
    from litellm.proxy.db.connection_budget import rust_connections
    from litellm.repositories.database import Database

    await prisma_client.connect()
    database: Final = await Database.open(
        prisma_client,
        database_url(),
        None,
        writer_connections=rust_connections(os.environ, rust_spend_log_writer=False).writer,
        reader_connections=0,
    )
    _ = psql(
        f"{MARK} SELECT pg_stat_statements_reset(0, (SELECT oid FROM pg_database WHERE datname = current_database()), 0)"
    )
    before: Final = table_reads()
    await run()
    await database.aclose()
    wait_for_other_backends_to_exit()
    after: Final = table_reads()
    statements: Final = tuple(
        Statement(query=" ".join(str(query).split()), calls=int(calls), rows=int(rows), buffers=int(buffers))
        for query, calls, rows, buffers in json.loads(psql(STATEMENTS_SQL))
    )
    return Work(
        rows_read=sum(after.get(name, 0) - before.get(name, 0) for name in after),
        buffers=sum(statement.buffers for statement in statements),
        statements=statements,
    )


@dataclass(frozen=True, slots=True)
class Window:
    anchor: datetime

    @property
    def first_day(self) -> str:
        return (self.anchor - timedelta(days=WINDOW_DAYS - 1)).date().isoformat()

    @property
    def last_day(self) -> str:
        return self.anchor.date().isoformat()


Caller = Literal["proxy admin", "team member"]


@dataclass(frozen=True, slots=True)
class Context:
    http: httpx.AsyncClient
    prisma_client: PrismaClient
    proxy_logging: ProxyLogging
    window: Window
    keys: Mapping[Caller, str]


Expectation = Callable[[object], bool]


@dataclass(frozen=True, slots=True)
class Route:
    path: str
    query: Callable[[Window], Mapping[str, str]]
    expect: Expectation
    caller: Caller = "proxy admin"

    async def run(self, context: Context) -> None:
        params: Final = urlencode(self.query(context.window))
        response: Final = await context.http.get(
            f"{self.path}?{params}" if params else self.path,
            headers={"Authorization": f"Bearer {context.keys[self.caller]}"},
        )
        if response.status_code != 200:
            raise SystemExit(
                f"GET {self.path} as the {self.caller} answered {response.status_code}: {response.text[:500]}"
            )
        body: Final[object] = response.json()
        if not self.expect(body):
            raise SystemExit(
                f"GET {self.path} as the {self.caller} did not return the probe rows: {response.text[:500]}"
            )


def _spend_log_window(window: Window) -> Mapping[str, str]:
    return {"start_date": f"{window.first_day} 00:00:00", "end_date": f"{window.last_day} 23:59:59"}


def _day_window(window: Window) -> Mapping[str, str]:
    return {"start_date": window.first_day, "end_date": window.last_day}


def _field(body: object, key: str) -> object:
    return body.get(key) if isinstance(body, dict) else None


def _has_rows(key: str, count: int) -> Expectation:
    def check(body: object) -> bool:
        rows: Final = _field(body, key)
        return isinstance(rows, list) and len(rows) == count

    return check


def _is_list_of(count: int) -> Expectation:
    return lambda body: isinstance(body, list) and len(body) == count


def _team_probe_page(count: int, total: int) -> Expectation:
    def check(body: object) -> bool:
        rows: Final = _field(body, "data")
        return (
            isinstance(rows, list)
            and len(rows) == count
            and all(_field(row, "team_id") == "team-probe" for row in rows)
            and _field(body, "total") == total
        )

    return check


def _found_request_payload(body: object) -> bool:
    return isinstance(body, dict) and "proxy_server_request" in body


def _team_probe_spend(body: object) -> bool:
    results: Final = _field(body, "results")
    return isinstance(results, list) and any(_field(row, "team_id") == "team-probe" for row in results)


def _user_probe_requests(body: object) -> bool:
    return _field(_field(body, "metadata"), "total_api_requests") == WINDOW_DAYS * 5 * 100


ROUTES: Final[Mapping[str, Route]] = MappingProxyType(
    {
        "GET /customer/list": Route("/customer/list", lambda _: {}, _is_list_of(50)),
        "GET /spend/logs/ui": Route("/spend/logs/ui", _spend_log_window, _has_rows("data", 50)),
        "GET /spend/logs/ui?group_by_session=true": Route(
            "/spend/logs/ui",
            lambda window: {**_spend_log_window(window), "group_by_session": "true"},
            _has_rows("data", 50),
        ),
        "GET /spend/logs/ui/{request_id}": Route(
            "/spend/logs/ui/req-probe-7", _spend_log_window, _found_request_payload
        ),
        "GET /spend/logs/ui/{request_id} by litellm_call_id": Route(
            "/spend/logs/ui/call-probe-7", _spend_log_window, _found_request_payload
        ),
        "GET /spend/logs/ui as a team member": Route(
            "/spend/logs/ui", _spend_log_window, _team_probe_page(50, 200), "team member"
        ),
        "GET /spend/logs/ui?group_by_session=true as a team member": Route(
            "/spend/logs/ui",
            lambda window: {**_spend_log_window(window), "group_by_session": "true"},
            _team_probe_page(40, 40),
            "team member",
        ),
        "GET /spend/logs/ui/{request_id} as a team member": Route(
            "/spend/logs/ui/req-probe-7", _spend_log_window, _found_request_payload, "team member"
        ),
        "GET /spend/logs/ui/{request_id} by litellm_call_id as a team member": Route(
            "/spend/logs/ui/call-probe-7", _spend_log_window, _found_request_payload, "team member"
        ),
        "GET /team/spend/by_user": Route(
            "/team/spend/by_user", lambda window: {**_day_window(window), "team_ids": "team-probe"}, _team_probe_spend
        ),
        "GET /user/daily/activity/aggregated": Route(
            "/user/daily/activity/aggregated",
            lambda window: {**_day_window(window), "user_id": "user-probe"},
            _user_probe_requests,
        ),
    }
)


async def _ledger_flush(context: Context) -> None:
    from litellm.accounting.worker import flush_accounting_deliveries
    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter

    await flush_accounting_deliveries(DBSpendUpdateWriter(), context.prisma_client, context.proxy_logging)


def _restricted_end_users() -> None:
    query: Final = (REPO_ROOT / RUST_QUERY).read_text(encoding="utf-8")
    returned: Final = psql(f"PREPARE workload AS\n{query}\n;\nEXECUTE workload(5001);")
    if returned.splitlines() != ["end-user-probe"]:
        raise SystemExit(f"{RUST_QUERY} returned {returned!r} instead of the one restricted probe end user")


async def _run_rust_query(_: Context) -> None:
    _restricted_end_users()


PATHS: Final[Mapping[str, Callable[[Context], Awaitable[None]]]] = MappingProxyType(
    {
        **{name: route.run for name, route in ROUTES.items()},
        "accounting ledger flush": _ledger_flush,
        f"rust {RUST_QUERY}": _run_rust_query,
    }
)


async def measure_paths(anchor: datetime) -> Mapping[str, Work]:
    import httpx

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.utils import PrismaClient, ProxyLogging

    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    prisma_client: Final = PrismaClient(database_url=database_url(), proxy_logging_obj=proxy_logging)
    master_key: Final = f"sk-{secrets.token_hex(16)}"
    proxy_server.prisma_client = prisma_client
    proxy_server.master_key = master_key
    proxy_server.proxy_logging_obj = proxy_logging
    keys: Final[Mapping[Caller, str]] = MappingProxyType(
        {"proxy admin": master_key, "team member": os.environ[MEMBER_KEY_ENV]}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://sql-work-budget", timeout=120
    ) as http:
        context: Final = Context(http, prisma_client, proxy_logging, Window(anchor), keys)
        return MappingProxyType(
            {name: await measured(lambda run=run: run(context), prisma_client) for name, run in PATHS.items()}
        )


def _work_to_json(work: Work) -> object:
    return {
        "rows_read": work.rows_read,
        "buffers": work.buffers,
        "statements": [[s.query, s.calls, s.rows, s.buffers] for s in work.statements],
    }


def _work_from_json(raw: Mapping[str, object]) -> Work:
    statements: Final = raw["statements"]
    assert isinstance(statements, list)
    return Work(
        rows_read=int(str(raw["rows_read"])),
        buffers=int(str(raw["buffers"])),
        statements=tuple(
            Statement(query=str(q), calls=int(c), rows=int(r), buffers=int(b)) for q, c, r, b in statements
        ),
    )


def measure_in_fresh_process(anchor: datetime, member_key: str) -> Mapping[str, Work]:
    completed: Final = subprocess.run(
        [sys.executable, __file__, "measure", anchor.isoformat()],
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", MEMBER_KEY_ENV: member_key},
    )
    if completed.returncode != 0:
        raise SystemExit(f"measuring the paths failed:\n{completed.stdout[-4000:]}\n{completed.stderr[-8000:]}")
    last_line: Final = completed.stdout.strip().splitlines()[-1]
    return MappingProxyType({name: _work_from_json(raw) for name, raw in json.loads(last_line).items()})


def seed(anchor: datetime, first: int, last: int) -> None:
    _ = psql(
        FILLER_SQL,
        {"anchor": anchor.isoformat(sep=" "), "first": str(first), "last": str(last), "filler_days": str(FILLER_DAYS)},
    )


def grew_within(small: Work, large: Work, rows_read: int, buffers: int) -> bool:
    return large.rows_read <= small.rows_read + rows_read and large.buffers <= small.buffers + buffers


def within_budget(small: Work, large: Work) -> bool:
    return grew_within(small, large, ROW_GROWTH_BUDGET, BUFFER_GROWTH_BUDGET)


def grown_statements(small: Work, large: Work) -> tuple[str, ...]:
    before: Final = {statement.query: statement.buffers for statement in small.statements}
    ranked: Final = sorted(large.statements, key=lambda s: s.buffers - before.get(s.query, 0), reverse=True)
    return tuple(
        f"    +{s.buffers - before.get(s.query, 0)} buffers: {s.query[:300]}"
        for s in ranked[:3]
        if s.buffers - before.get(s.query, 0) > BUFFER_GROWTH_BUDGET // 4
    )


def report(name: str, small: Work, large: Work, over_budget: Mapping[str, Allowance]) -> tuple[bool, str]:
    fits: Final = within_budget(small, large)
    allowance: Final = over_budget.get(name)
    sizes: Final = (
        f"{name}\n  {SIZES[0]:,}: rows read {small.rows_read:,}, shared buffers {small.buffers:,}\n"
        f"  {SIZES[1]:,}: rows read {large.rows_read:,}, shared buffers {large.buffers:,}"
    )
    if fits and allowance is None:
        return True, sizes
    if fits:
        return False, f"{sizes}\n  fits the budget now, so delete its OVER_BUDGET entry ({allowance.ticket})"
    grown: Final = "\n".join(grown_statements(small, large))
    if allowance is not None and grew_within(small, large, allowance.rows_read, allowance.buffers):
        return True, f"{sizes}\n  over budget, allowed until {allowance.ticket} is fixed\n{grown}"
    if allowance is not None:
        return False, (
            f"{sizes}\n  grew past its OVER_BUDGET allowance of {allowance.rows_read:,} rows read and "
            f"{allowance.buffers:,} shared buffers while {allowance.ticket} is open, so this change makes it worse\n"
            f"{grown}"
        )
    return False, (
        f"{sizes}\n  grew past the budget of {ROW_GROWTH_BUDGET} rows read and {BUFFER_GROWTH_BUDGET} shared buffers. "
        f"Bound the read with a LIMIT or an indexed filter, or add an index\n{grown}"
    )


def unknown_allowlist_entries(over_budget: Mapping[str, Allowance], measured: Iterable[str]) -> str | None:
    unknown: Final = sorted(set(over_budget) - set(measured))
    return f"OVER_BUDGET names paths this job does not measure: {', '.join(unknown)}" if unknown else None


def verdict(
    small: Mapping[str, Work], large: Mapping[str, Work], over_budget: Mapping[str, Allowance]
) -> tuple[bool, str]:
    results: Final = tuple(report(name, small[name], work, over_budget) for name, work in large.items())
    return all(passed for passed, _ in results), "\n".join(text for _, text in results)


def main(argv: list[str]) -> int:
    if argv[:1] == ["measure"]:
        work: Final = asyncio.run(measure_paths(datetime.fromisoformat(argv[1])))
        sys.stdout.write(json.dumps({name: _work_to_json(w) for name, w in work.items()}) + "\n")
        return 0
    unknown: Final = unknown_allowlist_entries(OVER_BUDGET, PATHS)
    if unknown is not None:
        sys.stdout.write(f"{unknown}\n")
        return 1
    anchor: Final = datetime.now(UTC).replace(tzinfo=None, minute=0, second=0, microsecond=0)
    member_key: Final = f"sk-{secrets.token_hex(16)}"
    _ = psql(
        PROBE_SQL,
        {"anchor": anchor.isoformat(sep=" "), "member_token": hashlib.sha256(member_key.encode()).hexdigest()},
    )
    seed(anchor, 1, SIZES[0])
    small: Final = measure_in_fresh_process(anchor, member_key)
    seed(anchor, SIZES[0] + 1, SIZES[1])
    large: Final = measure_in_fresh_process(anchor, member_key)
    passed, text = verdict(small, large, OVER_BUDGET)
    sys.stdout.write(f"{text}\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
