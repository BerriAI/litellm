from collections.abc import Sequence
from types import MappingProxyType
from typing import Final

_INSERT: Final = MappingProxyType(
    {"insert_key_if_new": "token", "insert_team_if_new": "team_id", "insert_request_if_new": "request_id"}
)
_UPSERT: Final = MappingProxyType(
    {"upsert_user": "user_id", "upsert_end_user": "user_id", "upsert_team": "team_id", "upsert_budget": "budget_id"}
)
METHODS: Final = frozenset(
    (
        *_INSERT,
        *_UPSERT,
        "matching_users",
        "first_matching_record",
        "matching_spend_logs",
        "due_for_reset",
        "expiring_budget_keys",
        "keys_by_spend",
        "change_with_permission",
        "change_key",
        "remove_owned_keys",
        "remove_selected_teams",
        "remove_team_keys",
        "record_health_check",
    )
)


async def answer(rows: object, name: str, args: Sequence[object]) -> object:
    if key := _INSERT.get(name) or _UPSERT.get(name):
        return await rows.upsert(
            where={key: args[0][key]},
            data={"create": dict(args[0]), "update": dict(args[1]) if len(args) > 1 else {}},
            **({"include": {"litellm_budget_table": True}} if name == "insert_key_if_new" else {}),
        )
    match name:
        case "first_matching_record":
            return await rows.find_first(where=args[0])
        case "matching_users" | "matching_spend_logs":
            return await rows.find_many(where=args[0])
        case "expiring_budget_keys":
            return await rows.find_many(
                where={
                    "OR": [{"expires": None}, {"expires": {"gt": args[0]}}],
                    "budget_reset_at": {"lt": args[1]},
                    "NOT": {"budget_duration": None},
                },
                take=args[2],
            )
        case "due_for_reset":
            return await rows.find_many(
                where={
                    "NOT": {"budget_duration": None},
                    "OR": [{"budget_reset_at": None}, {"budget_reset_at": {"lt": args[0]}}],
                },
                take=args[1],
            )
        case "keys_by_spend":
            return await rows.find_many(
                where={} if args[0] is None else {"token": {"in": list(args[0])}},
                order={"spend": "desc"},
                include={"litellm_budget_table": True},
            )
        case "change_with_permission" | "change_key":
            return await rows.update(
                where={"token": args[0]},
                data={**args[1], "token": args[0]},
                **({"include": {"object_permission": True}} if name == "change_with_permission" else {}),
            )
        case "remove_owned_keys":
            return await rows.delete_many(
                where={"token": {"in": list(args[0])}, **({"user_id": args[1]} if args[1] is not None else {})}
            )
        case "remove_selected_teams" | "remove_team_keys":
            return await rows.delete_many(where={"team_id": {"in": list(args[0])}})
        case "record_health_check":
            return await rows.create(data=args[0])
        case _:
            raise AssertionError(f"No client test double for {name}")
