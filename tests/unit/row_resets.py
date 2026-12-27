import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from itertools import groupby
from types import MappingProxyType
from typing import Final

_DOMAINS: Final = MappingProxyType(
    {
        "litellm_usertable": "user",
        "litellm_verificationtoken": "key_lookup",
        "litellm_teamtable": "team",
        "litellm_budgettable": "budget",
        "litellm_budgetwindowspend": "budget_window_spend",
        "litellm_teammembership": "team_membership",
        "litellm_organizationtable": "organization",
        "litellm_tagtable": "tag",
        "litellm_modelaccessgroupbudgettable": "model_access_group_budget",
        "litellm_projecttable": "project",
        "litellm_customerorganizationtable": "customer_organization",
        "litellm_endusertable": "end_user",
        "litellm_customermembertable": "customer_member",
        "litellm_customerteamtable": "customer_team",
    }
)
METHODS: Final = frozenset(
    (
        "advance_member_credit_window",
        "advance_reset_windows",
        "affected_members_page",
        "compare_window_limits",
        "current_window_limits",
        "customer_reset_page",
        "end_user_reset_page",
        "lock_reset_rows",
        "repair_member_spend",
        "reset_linked_spend",
        "reset_spend_page",
        "reset_window_spend",
        "roll_spend_windows",
        "rows_for_spend_reset",
        "window_limits_page",
    )
)


def _instant(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc) if value else None


def _clear(rows: object, where: Mapping[str, object], cap: float | None, window: str | None = None) -> None:
    def record(predicate: Mapping[str, object], spend: object) -> None:
        match: Final = {**where, **predicate}
        rows.update_many(
            where=match
            if window is None
            else {"AND": [match, {"OR": [{"spend_reset_window": None}, {"spend_reset_window": {"not": window}}]}]},
            data={"spend": spend, **({"spend_reset_window": window} if window is not None else {})},
        )

    if cap is None:
        record({}, 0)
    else:
        record({"spend": {"gt": 0, "lte": cap}}, 0)
        record({"spend": {"gt": cap}}, {"decrement": cap})


def _linked(table: str) -> Mapping[str, object]:
    if table == "litellm_teammembership":
        return {}
    return {"spend": {"gt": 0}, **({"budget_duration": None} if table == "litellm_verificationtoken" else {})}


def _customer(budgets: Sequence[str], now: datetime) -> Mapping[str, object]:
    return {
        "OR": [
            {
                "budget_id": {"in": list(budgets)},
                "spend": {"gt": 0},
                "OR": [
                    {"budget_override_id": None},
                    {"budget_override_expires_at": {"lte": now}},
                    {"budget_override": {"is": {"budget_duration": None}}},
                ],
            },
            {
                "budget_override_id": {"in": list(budgets)},
                "spend": {"gt": 0},
                "OR": [{"budget_override_expires_at": None}, {"budget_override_expires_at": {"gt": now}}],
            },
        ]
    }


async def answer(client: object, table: str, name: str, args: Sequence[object], writer: bool) -> object:
    from tests.unit.row_transactions import _SOURCE, _statement, _target

    domain: Final = _DOMAINS[table]
    db: Final = _target(client, "routed", writer) if name == "affected_members_page" else client.db
    if name in {"current_window_limits", "window_limits_page", "roll_spend_windows", "compare_window_limits"}:
        return await _statement(db, domain, name, args, name in {"roll_spend_windows", "compare_window_limits"})
    if name in {"repair_member_spend", "lock_reset_rows", "advance_member_credit_window"}:
        sql: Final = (_SOURCE / domain / "queries" / f"{name}.sql").read_text().strip()
        db.execute_raw(sql, *(args if name == "advance_member_credit_window" else (list(args[0]),)))
        return None
    rows: Final = getattr(db, table)
    key: Final = {
        "customer_team": "customer_team_id",
        "customer_member": "customer_member_id",
        "key_lookup": "token",
        "team": "team_id",
    }.get(domain, "user_id")
    if name == "rows_for_spend_reset":
        return await rows.find_many(where={"budget_id": {"in": list(args[0])}, **_linked(table)})
    if name == "affected_members_page":
        cursor, team, ids, take = args
        parents: Final = {"parent_team_ids": {"has_some": list(ids)}} if team else {"parent_org_id": {"in": list(ids)}}
        return await rows.find_many(
            where={**parents, **({key: {"gt": cursor}} if cursor is not None else {})}, order={key: "asc"}, take=take
        )
    if name == "end_user_reset_page":
        start, budgets, unlinked, spent, size = args
        linked: Final = {"budget_id": {"in": list(budgets)}}
        candidates: Final = {"OR": [linked, {"budget_id": None}]} if unlinked else linked
        return await rows.find_many(
            where={**candidates, **({"spend": {"gt": 0}} if spent else {}), key: {"gt": start}},
            order={key: "asc"},
            take=size,
        )
    if name == "customer_reset_page":
        return await rows.find_many(
            where={**_customer(args[0], args[1]), key: {"gt": args[2]}},
            include={"budget": True, "budget_override": True},
            order={key: "asc"},
            take=args[3],
        )
    page: Final = json.loads(args[0])
    if name == "reset_window_spend":
        for (cap, window), group in groupby(page, key=lambda r: (r["cap"], r["closed_window"])):
            _clear(rows, {key: {"in": [r["row_id"] for r in group]}, "spend": {"gt": 0}}, cap, window)
    elif name == "reset_linked_spend":
        for row in page:
            if row["cap"] is not None:
                _clear(rows, {"budget_id": row["budget_id"], **_linked(table)}, row["cap"])
        plain: Final = [r["budget_id"] for r in page if r["cap"] is None]
        if plain:
            _clear(rows, {"budget_id": {"in": plain}, **_linked(table)}, None)
    elif name == "advance_reset_windows":
        for row in page:
            rows.update_many(
                where={"budget_id": row["budget_id"]},
                data={"budget_reset_at": _instant(row["reset_at"]), "budget_reset_count": {"increment": 1}},
            )
    elif name == "reset_spend_page":
        for row in page:
            rows.update_many(
                where={
                    key: row["row_id"],
                    "budget_reset_at": _instant(row["expected_reset_at"]),
                    **({} if row["guarded"] else {"budget_duration": row["expected_duration"]}),
                },
                data={"spend": {"decrement": float(row["amount"])}, "budget_reset_at": _instant(row["reset_at"])},
            )
    else:
        raise AssertionError(name)
    return len(page)
