"""What the accounting ledger applied for a set of priced responses, read back two ways.

A request's detailed spend log and its LiteLLM_SpendLogDelivery row are inserted in one transaction
(SpendLogsRepository._insert_ledger, commit_ledger in the Rust spend log writer), and the delivery turns
`applied` in the same transaction that adds its spend to the key, user, team and daily tables
(AccountingDeliveryRepository.apply_pending). So one read-only snapshot that finds every delivery applied also
holds every total it changed, and a detailed log missing from that snapshot was never written. Deliveries are
pruned after a retention window, so they prove completion, never the permanent ledger. Cache invalidation runs
after that commit, so the management API is read separately and waited on for its own convergence. The
delivery's owners are read from `accounting_payload.metadata.accounting_entities`, the same fields
`litellm/accounting/projection.py` charges, so they hold even when no detailed log is kept.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import chain
from math import fsum, isclose
from types import MappingProxyType
from typing import Final, Literal

from e2e_metadata import step
from proxy_client import Converged, await_converged
from pydantic import BaseModel, ConfigDict, TypeAdapter
from spend_e2e_client import DailySpendPage, SpendClient


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True)


class Delivery(_Row):
    request_id: str
    state: Literal["pending", "applied", "parked"]
    spend: float | None
    api_key: str | None
    user: str | None
    team_id: str | None


class DetailedLog(_Row):
    request_id: str
    api_key: str
    user: str | None
    team_id: str | None
    spend: float
    prompt_tokens: int
    completion_tokens: int


class Daily(_Row):
    spend: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_requests: int = 0
    successful_requests: int = 0


class Totals(_Row):
    key: float
    user: float
    team: float
    user_daily: Daily
    team_daily: Daily
    control_key: float
    control_user: float
    control_user_daily: Daily
    unrelated_team: float
    unrelated_team_daily: Daily


class _EntitySpend(_Row):
    key_spend: float
    user_spend: float
    team_spend: float
    control_key_spend: float
    control_user_spend: float
    unrelated_team_spend: float


@dataclass(frozen=True, slots=True)
class LedgerDatabase:
    url: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Account:
    key: str = field(repr=False)
    token: str
    user_id: str


@dataclass(frozen=True, slots=True)
class Accounts:
    team_id: str
    owner: Account
    control: Account
    unrelated_team_id: str


@dataclass(frozen=True, slots=True)
class Charge:
    request_id: str
    prompt_tokens: int
    completion_tokens: int
    spend: float


@dataclass(frozen=True, slots=True)
class LedgerSnapshot:
    deliveries: tuple[Delivery, ...]
    logs: tuple[DetailedLog, ...]
    totals: Totals


_DELIVERY_ROWS: Final = TypeAdapter(tuple[Delivery, ...])
_LOG_ROWS: Final = TypeAdapter(tuple[DetailedLog, ...])
_SNAPSHOT: Final = "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY"
_STATEMENT_TIMEOUT: Final = "SET LOCAL statement_timeout = '5s'"
_DELIVERIES: Final = """SELECT request_id, state::text AS state, (accounting_payload->>'spend')::float8 AS spend,
    accounting_payload->'metadata'->'accounting_entities'->>'api_key' AS api_key,
    accounting_payload->'metadata'->'accounting_entities'->>'user' AS "user",
    accounting_payload->'metadata'->'accounting_entities'->>'team_id' AS team_id
FROM "LiteLLM_SpendLogDelivery" WHERE request_id = ANY(%(request_ids)s::text[])"""
_LOGS: Final = """SELECT request_id, api_key, "user", team_id, spend, prompt_tokens, completion_tokens
FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%(request_ids)s::text[]) OR api_key = %(token)s"""
_ENTITY_SPEND: Final = """SELECT
    COALESCE((SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = %(token)s), 0) AS key_spend,
    COALESCE((SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = %(user_id)s), 0) AS user_spend,
    COALESCE((SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = %(team_id)s), 0) AS team_spend,
    COALESCE((SELECT spend FROM "LiteLLM_VerificationToken" WHERE token = %(control_token)s), 0) AS control_key_spend,
    COALESCE((SELECT spend FROM "LiteLLM_UserTable" WHERE user_id = %(control_user_id)s), 0) AS control_user_spend,
    COALESCE((SELECT spend FROM "LiteLLM_TeamTable" WHERE team_id = %(unrelated_team_id)s), 0)
        AS unrelated_team_spend"""
_DAILY: Final = """SELECT COALESCE(SUM(spend), 0)::float8 AS spend,
    COALESCE(SUM(prompt_tokens), 0)::bigint AS prompt_tokens,
    COALESCE(SUM(completion_tokens), 0)::bigint AS completion_tokens,
    COALESCE(SUM(api_requests), 0)::bigint AS api_requests,
    COALESCE(SUM(successful_requests), 0)::bigint AS successful_requests
FROM {table} WHERE {column} = %s"""


def _same(actual: float | None, expected: float) -> bool:
    return actual is not None and isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)


def settled(deliveries: Sequence[Delivery], request_ids: frozenset[str]) -> bool:
    delivered: Final = frozenset(delivery.request_id for delivery in deliveries)
    return request_ids <= delivered and all(delivery.state != "pending" for delivery in deliveries)


def delivery_problems(
    deliveries: Sequence[Delivery], charges: Sequence[Charge], accounts: Accounts
) -> tuple[str, ...]:
    expected: Final = MappingProxyType({charge.request_id: charge.spend for charge in charges})
    counts: Final = tuple(
        (charge.request_id, sum(1 for delivery in deliveries if delivery.request_id == charge.request_id))
        for charge in charges
    )
    return (
        *(f"{request_id} has {count} accounting deliveries, not 1" for request_id, count in counts if count != 1),
        *(f"{d.request_id} delivery is {d.state}, not applied" for d in deliveries if d.state != "applied"),
        *(f"delivery {d.request_id} matches no response" for d in deliveries if d.request_id not in expected),
        *chain.from_iterable(_owner_problems(f"delivery {d.request_id}", d, accounts) for d in deliveries),
        *(
            f"{d.request_id} delivered {d.spend}, expected {expected[d.request_id]}"
            for d in deliveries
            if d.request_id in expected and not _same(d.spend, expected[d.request_id])
        ),
    )


def _owner_problems(label: str, row: Delivery | DetailedLog, accounts: Accounts) -> tuple[str, ...]:
    fields: Final = (
        ("api_key", row.api_key, accounts.owner.token),
        ("user", row.user, accounts.owner.user_id),
        ("team_id", row.team_id, accounts.team_id),
    )
    return tuple(f"{label} has {name} {got!r}, expected {want!r}" for name, got, want in fields if got != want)


def _log_row_problems(log: DetailedLog, charge: Charge | None, accounts: Accounts) -> tuple[str, ...]:
    if charge is None:
        return (f"detailed log {log.request_id} matches no response",)
    label: Final = f"detailed log {log.request_id}"
    tokens: Final = (
        ("prompt_tokens", log.prompt_tokens, charge.prompt_tokens),
        ("completion_tokens", log.completion_tokens, charge.completion_tokens),
    )
    mismatched: Final = (
        *_owner_problems(label, log, accounts),
        *(f"{label} has {name} {got!r}, expected {want!r}" for name, got, want in tokens if got != want),
    )
    if _same(log.spend, charge.spend):
        return mismatched
    return (*mismatched, f"detailed log {log.request_id} spend {log.spend}, expected {charge.spend}")


def log_problems(
    logs: Sequence[DetailedLog], charges: Sequence[Charge], accounts: Accounts, *, logging_enabled: bool
) -> tuple[str, ...]:
    if not logging_enabled:
        return tuple(f"detailed log {log.request_id} was written with detailed logging disabled" for log in logs)
    by_id: Final = MappingProxyType({charge.request_id: charge for charge in charges})
    counts: Final = tuple(
        (charge.request_id, sum(1 for log in logs if log.request_id == charge.request_id)) for charge in charges
    )
    return (
        *(f"{request_id} has {count} detailed logs, not 1" for request_id, count in counts if count != 1),
        *chain.from_iterable(
            _log_row_problems(log, by_id.get(log.request_id), accounts) for log in logs
        ),
    )


def _daily_delta(before: Daily, after: Daily) -> Daily:
    return Daily(
        spend=after.spend - before.spend,
        prompt_tokens=after.prompt_tokens - before.prompt_tokens,
        completion_tokens=after.completion_tokens - before.completion_tokens,
        api_requests=after.api_requests - before.api_requests,
        successful_requests=after.successful_requests - before.successful_requests,
    )


def _same_daily(actual: Daily, expected: Daily) -> bool:
    return _same(actual.spend, expected.spend) and actual.model_copy(update={"spend": expected.spend}) == expected


def totals_problems(before: Totals, after: Totals, charges: Sequence[Charge]) -> tuple[str, ...]:
    """The owner key, user and team each rose by exactly the summed charges, their daily rows by the summed usage,
    and neither the team's other member and key nor a team the owner also belongs to moved."""
    spend: Final = fsum(charge.spend for charge in charges)
    charged_daily: Final = Daily(
        spend=spend,
        prompt_tokens=sum(charge.prompt_tokens for charge in charges),
        completion_tokens=sum(charge.completion_tokens for charge in charges),
        api_requests=len(charges),
        successful_requests=len(charges),
    )
    balances: Final = (
        ("owner key", after.key - before.key, spend),
        ("owner user", after.user - before.user, spend),
        ("team", after.team - before.team, spend),
        ("control key", after.control_key - before.control_key, 0.0),
        ("control user", after.control_user - before.control_user, 0.0),
        ("unrelated team", after.unrelated_team - before.unrelated_team, 0.0),
    )
    dailies: Final = (
        ("owner user daily", _daily_delta(before.user_daily, after.user_daily), charged_daily),
        ("team daily", _daily_delta(before.team_daily, after.team_daily), charged_daily),
        ("control user daily", _daily_delta(before.control_user_daily, after.control_user_daily), Daily()),
        ("unrelated team daily", _daily_delta(before.unrelated_team_daily, after.unrelated_team_daily), Daily()),
    )
    return (
        *(f"{name} spend rose by {delta}, expected {want}" for name, delta, want in balances if not _same(delta, want)),
        *(f"{name} rose by {delta}, expected {want}" for name, delta, want in dailies if not _same_daily(delta, want)),
    )


def daily_totals(page: DailySpendPage) -> Daily:
    metrics: Final = tuple(row.metrics for row in page.results)
    return Daily(
        spend=fsum(day.spend for day in metrics),
        prompt_tokens=sum(day.prompt_tokens for day in metrics),
        completion_tokens=sum(day.completion_tokens for day in metrics),
        api_requests=sum(day.api_requests for day in metrics),
        successful_requests=sum(day.successful_requests for day in metrics),
    )


@step("Read the accounting deliveries, detailed logs and owner totals in one read-only database snapshot")
def read_ledger(database: LedgerDatabase, accounts: Accounts, request_ids: frozenset[str]) -> LedgerSnapshot:
    import psycopg
    from psycopg import sql
    from psycopg.rows import DictRow, dict_row

    ids: Final = MappingProxyType({"request_ids": sorted(request_ids), "token": accounts.owner.token})
    owners: Final = MappingProxyType(
        {
            "token": accounts.owner.token,
            "user_id": accounts.owner.user_id,
            "team_id": accounts.team_id,
            "control_token": accounts.control.token,
            "control_user_id": accounts.control.user_id,
            "unrelated_team_id": accounts.unrelated_team_id,
        }
    )
    with psycopg.Connection[DictRow].connect(database.url, row_factory=dict_row, connect_timeout=10) as connection:
        with connection.transaction():
            _ = connection.execute(_SNAPSHOT)
            _ = connection.execute(_STATEMENT_TIMEOUT)

            def daily(table: str, column: str, entity_id: str) -> Daily:
                query: Final = sql.SQL(_DAILY).format(table=sql.Identifier(table), column=sql.Identifier(column))
                return Daily.model_validate(connection.execute(query, (entity_id,)).fetchone())

            deliveries: Final = _DELIVERY_ROWS.validate_python(connection.execute(_DELIVERIES, ids).fetchall())
            logs: Final = _LOG_ROWS.validate_python(connection.execute(_LOGS, ids).fetchall())
            spend: Final = _EntitySpend.model_validate(connection.execute(_ENTITY_SPEND, owners).fetchone())
            totals: Final = Totals(
                key=spend.key_spend,
                user=spend.user_spend,
                team=spend.team_spend,
                user_daily=daily("LiteLLM_DailyUserSpend", "user_id", accounts.owner.user_id),
                team_daily=daily("LiteLLM_DailyTeamSpend", "team_id", accounts.team_id),
                control_key=spend.control_key_spend,
                control_user=spend.control_user_spend,
                control_user_daily=daily("LiteLLM_DailyUserSpend", "user_id", accounts.control.user_id),
                unrelated_team=spend.unrelated_team_spend,
                unrelated_team_daily=daily("LiteLLM_DailyTeamSpend", "team_id", accounts.unrelated_team_id),
            )
    return LedgerSnapshot(deliveries=deliveries, logs=logs, totals=totals)


@step("Wait until the database holds an applied accounting delivery for every response")
def await_applied(
    client: SpendClient, database: LedgerDatabase, accounts: Accounts, request_ids: frozenset[str]
) -> LedgerSnapshot:
    outcome: Final = await_converged(
        lambda: read_ledger(database, accounts, request_ids),
        converged=lambda snapshot: settled(snapshot.deliveries, request_ids),
        timeout=client.proxy.poll_timeout,
        interval=client.proxy.poll_interval,
        now=time.monotonic,
        sleep=time.sleep,
    )
    return outcome.result if isinstance(outcome, Converged) else outcome.last_result


@step("Read the owner and control totals from the management API")
def api_totals(client: SpendClient, accounts: Accounts) -> Totals:
    today: Final = datetime.now(timezone.utc).date()
    yesterday: Final = today - timedelta(days=1)

    def user_daily(user_id: str) -> Daily:
        return daily_totals(client.user_daily_spend(user_id, start=yesterday, end=today))

    def team_daily(team_id: str) -> Daily:
        return daily_totals(client.team_daily_spend(team_id, start=yesterday, end=today))

    return Totals(
        key=client.proxy.key_info(accounts.owner.key).spend or 0.0,
        user=client.user_spend(accounts.owner.user_id),
        team=client.team_spend(accounts.team_id),
        user_daily=user_daily(accounts.owner.user_id),
        team_daily=team_daily(accounts.team_id),
        control_key=client.proxy.key_info(accounts.control.key).spend or 0.0,
        control_user=client.user_spend(accounts.control.user_id),
        control_user_daily=user_daily(accounts.control.user_id),
        unrelated_team=client.team_spend(accounts.unrelated_team_id),
        unrelated_team_daily=team_daily(accounts.unrelated_team_id),
    )


@step("Wait until the management API reports the charged owner and control totals")
def await_api_totals(client: SpendClient, accounts: Accounts, before: Totals, charges: Sequence[Charge]) -> Totals:
    outcome: Final = await_converged(
        lambda: api_totals(client, accounts),
        converged=lambda totals: not totals_problems(before, totals, charges),
        timeout=client.proxy.poll_timeout,
        interval=client.proxy.poll_interval,
        now=time.monotonic,
        sleep=time.sleep,
    )
    return outcome.result if isinstance(outcome, Converged) else outcome.last_result
