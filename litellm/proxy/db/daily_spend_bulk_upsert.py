"""One multi-row ``INSERT ... ON CONFLICT DO UPDATE`` per batch of daily spend rows.

Emitting a statement per aggregated key put every replica's flush on the database as
hundreds of separate statements against the same handful of hot rows, each holding its
row locks for the rest of the enclosing batch transaction. Folding a batch into a single
statement keeps the aggregation identical while collapsing both the statement count and
the window in which those locks are held.
"""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from json import dumps
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import TypeAdapter

DailySpendEntity: TypeAlias = Literal["user", "team", "org", "tag", "end_user", "agent", "customer_member"]

SqlValue = str | int | float | None

# A queued daily spend transaction, read by column name because the columns are data
# here rather than literals. The concrete TypedDicts in _types.py all satisfy this.
SpendRow = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class DailySpendTable:
    """The physical table behind one entity's daily rollup."""

    name: str
    entity_id_column: str
    carries_request_id: bool = False
    # The user is not part of the unique key, because pods of an older release name that key
    # in their upserts. A row records no user at all when several users share it, or when it
    # holds usage stored without a user, which may be somebody else's.
    carries_user_id: bool = False
    user_id_column: str = "user_id"
    # A row that holds usage of a release without the user column keeps its NULL user for good.
    keeps_older_rows_null: bool = False
    parent_id_columns: tuple[str, ...] = ()
    # The customer table arbitrates on a bounded hash of its identity (model group
    # included) stored in ``id``, so three long customer ids never exceed an index entry
    # and rows already written under that identity keep accumulating.
    hashed_identity: bool = False
    records_cache_cost: bool = False


DAILY_SPEND_TABLES: Final[Mapping[DailySpendEntity, DailySpendTable]] = MappingProxyType(
    {
        "customer_member": DailySpendTable(
            name="LiteLLM_DailyCustomerMemberSpend",
            entity_id_column="customer_member_id",
            parent_id_columns=("customer_team_id", "customer_org_id", "app_id", "app_group_id"),
            hashed_identity=True,
            records_cache_cost=True,
        ),
        "user": DailySpendTable(name="LiteLLM_DailyUserSpend", entity_id_column="user_id"),
        "team": DailySpendTable(
            name="LiteLLM_DailyTeamSpend",
            entity_id_column="team_id",
            carries_user_id=True,
            user_id_column="sole_user_id",
            keeps_older_rows_null=True,
        ),
        "org": DailySpendTable(
            name="LiteLLM_DailyOrganizationSpend",
            entity_id_column="organization_id",
        ),
        "end_user": DailySpendTable(name="LiteLLM_DailyEndUserSpend", entity_id_column="end_user_id"),
        "agent": DailySpendTable(name="LiteLLM_DailyAgentSpend", entity_id_column="agent_id"),
        "tag": DailySpendTable(
            name="LiteLLM_DailyTagSpend",
            entity_id_column="tag",
            carries_request_id=True,
            carries_user_id=True,
        ),
    }
)

_ENTITY_INPUT_KEYS: Final[Mapping[DailySpendEntity, str]] = MappingProxyType(
    {
        "customer_member": "customer_member_id",
        "user": "user",
        "team": "team_id",
        "org": "organization_id",
        "end_user": "end_user",
        "agent": "agent_id",
        "tag": "request_tags",
    }
)
_TAGS: Final = TypeAdapter(tuple[object, ...])


def daily_spend_entity_ids(payload: Mapping[str, object], entity: DailySpendEntity) -> tuple[str | None, ...]:
    if entity == "customer_member" and not (
        isinstance(payload.get("customer_org_id"), str)
        and payload.get("customer_org_id")
        and all(isinstance(payload.get(column), str) for column in ("customer_member_id", "customer_team_id"))
    ):
        return ()
    key: Final = _ENTITY_INPUT_KEYS[entity]
    if key not in payload:
        return ()
    value: Final = payload[key]
    if entity == "tag":
        if value is None:
            return ()
        tags: Final = _TAGS.validate_json(value) if isinstance(value, str) else _TAGS.validate_python(value)
        return tuple(dict.fromkeys(tag for tag in tags if isinstance(tag, str)))
    if value is None:
        return (None,) if entity == "user" else ()
    if not isinstance(value, str) or (entity == "end_user" and not value):
        return ()
    return (value,)


# The unique constraint's columns after the entity id, in constraint order. A NULL can
# never match itself in a unique index, so every one of these is normalized to '': the
# conflict target has to be NULL-free or the row is re-inserted on every single flush.
_KEY_COLUMNS: Final = ("date", "api_key", "model", "custom_llm_provider", "mcp_namespaced_tool_name", "endpoint")

_COUNTER_COLUMNS: Final = (
    "prompt_tokens",
    "completion_tokens",
    "api_requests",
    "successful_requests",
    "failed_requests",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "compression_saved_tokens",
    "total_response_time_ms",
    "timed_requests",
)
_SPEND_COLUMNS: Final = (
    "spend",
    "compression_savings_spend",
    "prompt_caching_savings_spend",
    "gateway_injected_caching_savings_spend",
    "autorouter_savings_spend",
    "guardrail_spend",
    "customer_margin_spend",
)
_USAGE_COLUMNS: Final = ("prompt_tokens", "completion_tokens", "api_requests", "spend")

_CASTS: Final[Mapping[str, str]] = MappingProxyType(
    {
        **{column: "bigint" for column in _COUNTER_COLUMNS},
        **{column: "double precision" for column in _SPEND_COLUMNS},
        "cache_cost": "double precision",
        "priced_cache_tokens": "bigint",
    }
)


def _quoted(columns: Sequence[str]) -> str:
    return ", ".join(f'"{column}"' for column in columns)


def _as_text(value: object) -> str:
    return "" if value is None else str(value)


def _as_int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) else 0


def _as_float(value: object) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def _identity_columns(table: DailySpendTable) -> tuple[str, ...]:
    return (
        table.entity_id_column,
        *table.parent_id_columns,
        *_KEY_COLUMNS,
        *(("model_group",) if table.hashed_identity else ()),
    )


def conflict_key(table: DailySpendTable, transaction: SpendRow) -> tuple[str, ...]:
    """The tuple the database arbitrates the upsert on, normalized free of NULLs."""
    return tuple(_as_text(transaction.get(column)) for column in _identity_columns(table))


def hashed_row_id(table: DailySpendTable, key: tuple[str, ...]) -> str:
    """The ``id`` of a hashed-identity row, identical for every writer of the same identity."""
    pairs: Final = sorted(
        (column, value)
        for column, value in zip(_identity_columns(table), key, strict=True)
        if column not in ("app_id", "app_group_id") or value
    )
    return sha256(dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()


def _recorded_user_id(row: SpendRow) -> str | None:
    user_id: Final = row.get("user_id")
    if user_id is not None:
        return _as_text(user_id)
    has_usage: Final = any(_as_float(row.get(column)) > 0 for column in _USAGE_COLUMNS)
    return "" if has_usage else None


def only_user_id(rows: Sequence[SpendRow]) -> str | None:
    """The one user behind the rows, '' when their usage is not all one user's, None when they hold no usage."""
    recorded: Final = frozenset(user_id for user_id in map(_recorded_user_id, rows) if user_id is not None)
    if not recorded:
        return None
    return next(iter(recorded)) if len(recorded) == 1 else ""


def _merge(table: DailySpendTable, group: Sequence[SpendRow]) -> SpendRow:
    if len(group) == 1:
        return group[0]
    return {
        **group[0],
        **{column: sum(_as_int(row.get(column)) for row in group) for column in _COUNTER_COLUMNS},
        **{column: sum(_as_float(row.get(column)) for row in group) for column in _SPEND_COLUMNS},
        **(
            {
                "cache_cost": sum(_as_float(row.get("cache_cost")) for row in group),
                "priced_cache_tokens": sum(_as_int(row.get("priced_cache_tokens")) for row in group),
            }
            if table.records_cache_cost
            else {}
        ),
        **({"user_id": only_user_id(group)} if table.carries_user_id else {}),
    }


def merge_by_conflict_key(
    table: DailySpendTable,
    transactions: Sequence[SpendRow],
) -> tuple[tuple[tuple[str, ...], SpendRow], ...]:
    """Batch entries keyed by the conflict tuple, in a deterministic order.

    The queue keys transactions by their raw field values, so two entries differing only
    in a NULL versus an empty member reach the writer separately while arbitrating to the
    same row. Postgres rejects a statement whose values touch one row twice, so they are
    summed here into the single row they were always destined to become. Ordering by the
    key keeps concurrent writers taking row locks in the same sequence.
    """
    ordered: Final = sorted(transactions, key=lambda transaction: conflict_key(table, transaction))
    return tuple(
        (key, _merge(table, tuple(group))) for key, group in groupby(ordered, key=lambda t: conflict_key(table, t))
    )


def _row_params(
    table: DailySpendTable,
    key: tuple[str, ...],
    transaction: SpendRow,
    *,
    names_user: bool,
) -> tuple[SqlValue, ...]:
    request_id: Final = transaction.get("request_id")
    model_group: Final = transaction.get("model_group")
    return (
        hashed_row_id(table, key) if table.hashed_identity else str(uuid.uuid4()),
        *key[: len(key) - 1 if table.hashed_identity else len(key)],
        _as_text(model_group) if table.hashed_identity or model_group is not None else None,
        *(_as_int(transaction.get(column)) for column in _COUNTER_COLUMNS),
        *(_as_float(transaction.get(column)) for column in _SPEND_COLUMNS),
        *(
            (_as_float(transaction.get("cache_cost")), _as_int(transaction.get("priced_cache_tokens")))
            if table.records_cache_cost
            else ()
        ),
        *((None if request_id is None else _as_text(request_id),) if table.carries_request_id else ()),
        *((only_user_id((transaction,)) if names_user else "",) if table.carries_user_id else ()),
    )


def _insert_columns(table: DailySpendTable) -> tuple[str, ...]:
    return (
        "id",
        table.entity_id_column,
        *table.parent_id_columns,
        *_KEY_COLUMNS,
        "model_group",
        *_COUNTER_COLUMNS,
        *_SPEND_COLUMNS,
        *(("cache_cost", "priced_cache_tokens") if table.records_cache_cost else ()),
        *(("request_id",) if table.carries_request_id else ()),
        *((table.user_id_column,) if table.carries_user_id else ()),
    )


def build_bulk_upsert(
    table: DailySpendTable,
    batch: Sequence[tuple[tuple[str, ...], SpendRow]],
    defaulted_key_columns: tuple[str, ...] = (),
) -> tuple[str, tuple[SqlValue, ...]]:
    """The single statement writing one merged batch, plus its positional arguments.

    ``defaulted_key_columns`` are columns of a wider unique key an older release still
    writes against. They are left to their column default on insert and only named in the
    conflict target, so the statement arbitrates on that key until its destructive migration runs.
    That migration adds the usage of the other rows of a key to one of them, so no row names a user before it."""
    columns: Final = _insert_columns(table)
    quoted_table: Final = f'"{table.name}"'
    rows: Final = ", ".join(
        "("
        + ", ".join(
            f"${row_index * len(columns) + offset + 1}::{_CASTS.get(column, 'text')}"
            for offset, column in enumerate(columns)
        )
        + ", (NOW() AT TIME ZONE 'UTC'))"
        for row_index in range(len(batch))
    )
    increments: Final = ", ".join(
        f'"{column}" = {quoted_table}."{column}" + EXCLUDED."{column}"' for column in columns if column in _CASTS
    )
    # request_id names one arbitrary contributing request, so an entry carrying none must
    # not blank out the one already recorded.
    request_id_update: Final = (
        f', "request_id" = COALESCE(EXCLUDED."request_id", {quoted_table}."request_id")'
        if table.carries_request_id
        else ""
    )
    stored_user: Final = f'{quoted_table}."{table.user_id_column}"'
    new_user: Final = f'EXCLUDED."{table.user_id_column}"'
    user_of_older_usage: Final = stored_user if table.keeps_older_rows_null else "''"
    stored_usage: Final = " OR ".join(f'{quoted_table}."{column}" > 0' for column in _USAGE_COLUMNS)
    user_id_update: Final = (
        f', "{table.user_id_column}" = CASE WHEN {new_user} IS NULL THEN {stored_user} '
        f"WHEN {stored_user} IS NULL AND ({stored_usage}) THEN {user_of_older_usage} "
        f"WHEN COALESCE({stored_user}, {new_user}) = {new_user} THEN {new_user} ELSE '' END"
        if table.carries_user_id
        else ""
    )
    conflict_columns: Final = ("id",) if table.hashed_identity else (*_identity_columns(table), *defaulted_key_columns)
    sql: Final = (
        f'INSERT INTO {quoted_table} ({_quoted(columns)}, "updated_at")\n'
        f"VALUES {rows}\n"
        f"ON CONFLICT ({_quoted(conflict_columns)}) DO UPDATE SET\n"
        f"  {increments}{request_id_update}{user_id_update},\n"
        f"  \"updated_at\" = (NOW() AT TIME ZONE 'UTC')"
    )
    names_user: Final = not defaulted_key_columns
    return sql, tuple(
        value for key, transaction in batch for value in _row_params(table, key, transaction, names_user=names_user)
    )
