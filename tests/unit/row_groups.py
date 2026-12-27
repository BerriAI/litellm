from collections.abc import Sequence
from types import MappingProxyType
from typing import Final

_FIELDS: Final = MappingProxyType(
    {
        "replace_agent_groups": "agent_id",
        "replace_team_groups": "team_id",
        "replace_key_groups": "token",
        "change_group": "access_group_id",
        "change_mapping": "id",
    }
)
METHODS: Final = frozenset(
    (
        *_FIELDS,
        "keys_due_for_rotation",
        "insert_container",
        "agents_in_group",
        "teams_for_groups",
        "insert_group",
        "keys_in_group",
        "delete_group",
        "create_mapping",
    )
)


async def answer(rows: object, name: str, args: Sequence[object]) -> object:
    if identifier := _FIELDS.get(name):
        return await rows.update(where={identifier: args[0]}, data=args[1])
    match name:
        case "keys_due_for_rotation":
            return await rows.find_many(
                where={"auto_rotate": True, "OR": [{"key_rotation_at": None}, {"key_rotation_at": {"lte": args[0]}}]}
            )
        case "insert_container" | "insert_group" | "create_mapping":
            return await rows.create(data=args[0])
        case "teams_for_groups":
            return await rows.find_many(
                where={"OR": ({"access_group_ids": {"hasSome": args[0]}}, {"team_id": {"in": args[1]}})}
            )
        case "agents_in_group" | "keys_in_group":
            return await rows.find_many(
                where={"access_group_ids": {"hasSome": (args[0],) if name == "agents_in_group" else [args[0]]}}
            )
        case "delete_group":
            return await rows.delete(where={"access_group_id": args[0]})
        case _:
            raise AssertionError(f"Unexpected membership query {name}")
