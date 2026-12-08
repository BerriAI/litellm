"""Daily spend rolled up by the dimensions budget scopes match on, in ``LiteLLM_DailyScopeSpend``.

``LiteLLM_DailyTeamSpend`` keeps the unique key every released writer names in its ``ON CONFLICT``, so a
dimension a scope needs cannot be added there without breaking the pods still running the previous
release. This table arbitrates on ``id`` instead, a hash of the dimensions a row has a value for. A new
dimension is then a new column plus an entry in ``SCOPE_DIMENSIONS``: the unique index never changes,
and a row that leaves the new dimension empty hashes to the id an older writer gives it.
"""

from collections.abc import Mapping, Sequence
from hashlib import md5
from itertools import chain, groupby
from typing import Final, TypeAlias

SCOPE_SPEND_TABLE: Final = "LiteLLM_DailyScopeSpend"
SCOPE_DIMENSIONS: Final = ("date", "team_id", "user_id", "ai_tool")
SCOPE_COUNTERS: Final = ("prompt_tokens", "completion_tokens", "api_requests", "successful_requests", "failed_requests")
_METRICS: Final = ("spend", *SCOPE_COUNTERS)

ScopeKey: TypeAlias = tuple[str, ...]
ScopeRow: TypeAlias = tuple[ScopeKey, tuple[int | float, ...]]


def scope_row_id(key: ScopeKey) -> str:
    """The id every writer gives the row holding ``key``. The scope spend migration computes the same
    value in SQL for the rows it carries over, so neither side can change alone."""
    populated: Final = sorted((column, value) for column, value in zip(SCOPE_DIMENSIONS, key, strict=True) if value)
    return md5(
        "".join(
            f"|{column}:{len(value.encode('utf-8', 'surrogatepass'))}:{value}" for column, value in populated
        ).encode("utf-8", "surrogatepass"),
        usedforsecurity=False,
    ).hexdigest()


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _number(value: object) -> int | float:
    return value if isinstance(value, (int, float)) else 0


def _key(transaction: Mapping[str, object]) -> ScopeKey:
    return tuple(_text(transaction.get(column)) for column in SCOPE_DIMENSIONS)


def scope_rows(transactions: Sequence[Mapping[str, object]]) -> tuple[ScopeRow, ...]:
    """One row per scope key among the team's daily ``transactions``, in key order so concurrent writers
    lock rows in the same sequence. Spend charged to no team has no scope to count against."""
    charged: Final = sorted((t for t in transactions if t.get("team_id")), key=_key)
    return tuple(
        (key, tuple(sum(_number(t.get(metric)) for t in members) for metric in _METRICS))
        for key, members in ((key, tuple(group)) for key, group in groupby(charged, key=_key))
    )


def build_scope_upsert(rows: Sequence[ScopeRow]) -> tuple[str, tuple[str | int | float, ...]]:
    """The single statement adding ``rows`` to their scope totals, plus its positional arguments."""
    columns: Final = ("id", *SCOPE_DIMENSIONS, *_METRICS)
    casts: Final = (
        *("text" for _ in ("id", *SCOPE_DIMENSIONS)),
        "double precision",
        *("bigint" for _ in SCOPE_COUNTERS),
    )
    values: Final = ", ".join(
        "("
        + ", ".join(f"${row * len(columns) + offset + 1}::{cast}" for offset, cast in enumerate(casts))
        + ", (NOW() AT TIME ZONE 'UTC'))"
        for row in range(len(rows))
    )
    increments: Final = ", ".join(
        f'"{metric}" = "{SCOPE_SPEND_TABLE}"."{metric}" + EXCLUDED."{metric}"' for metric in _METRICS
    )
    quoted_columns: Final = ", ".join(f'"{column}"' for column in columns)
    sql: Final = (
        f'INSERT INTO "{SCOPE_SPEND_TABLE}" ({quoted_columns}, "updated_at")\n'
        f"VALUES {values}\n"
        f'ON CONFLICT ("id") DO UPDATE SET\n'
        f"  {increments},\n"
        f"  \"updated_at\" = (NOW() AT TIME ZONE 'UTC')"
    )
    return sql, tuple(
        chain.from_iterable(
            (scope_row_id(key), *key, float(metrics[0]), *(int(metric) for metric in metrics[1:]))
            for key, metrics in rows
        )
    )
