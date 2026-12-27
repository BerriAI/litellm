from collections.abc import Sequence
from typing import Final


async def answer_mcp(rows: object, name: str, args: Sequence[object]) -> object:
    match name:
        case "matching_identifiers":
            return await rows.find_many(
                where={"OR": [{key: {"in": args[0]}} for key in ("server_id", "alias", "server_name")]}
            )
        case "servers_for_groups":
            return await rows.find_many(where={"mcp_access_groups": {"hasSome": args[0]}})
        case "saved_servers":
            return await rows.find_many(
                where={"OR": [{"approval_status": None}, {"approval_status": {"not": args[0]}}]}
            )
        case "servers_by_status":
            return await rows.find_many(where={"approval_status": args[0]})
        case "servers_by_submitter":
            return await rows.find_many(where={"submitted_by": args[0], "approval_status": args[1]})
        case "recent_draft":
            return await rows.find_many(
                where={"server_id": args[0], "approval_status": args[1], "updated_at": {"gte": args[2]}}
            )
        case "runtime_servers":
            return await rows.find_many(
                where={"OR": [{"approval_status": None}, {"approval_status": {"in": ["active", "approved"]}}]}
            )
        case "identifier_conflict":
            draft, own, value = args
            return await rows.find_first(
                where={
                    "AND": [
                        {"OR": [{key: {"equals": value, "mode": "insensitive"}} for key in ("server_name", "alias")]},
                        {"OR": [{"approval_status": None}, {"approval_status": {"not": draft}}]},
                        *(({"NOT": [{"server_id": own}]},) if own is not None else ()),
                    ]
                }
            )
        case "create_server" | "create_toolset":
            return await rows.create(data=args[0])
        case "change_server" | "change_toolset":
            key: Final = "server_id" if name == "change_server" else "toolset_id"
            return await rows.update(where={key: args[0]}, data=args[1])
        case "change_matching_revision":
            return await rows.update_many(where={"server_id": args[0], "updated_at": args[2]}, data=args[1])
        case "remove_server":
            return await rows.delete(where={"server_id": args[0]})
        case "remove_server_rows":
            return await rows.delete_many(where={"server_id": args[0]})
        case "remove_env_vars":
            return await rows.delete_many(where={"user_id": args[0], "server_id": args[1]})
        case "merge_env_vars" | "rotate_env_vars":
            identity: Final = {"user_id": args[0], "server_id": args[1]}
            where: Final = {"user_id_server_id": identity}
            patch: Final = {"values_b64": args[2]}
            if name == "rotate_env_vars":
                return await rows.update(where=where, data=patch)
            return await rows.upsert(where=where, data={"create": {**identity, **patch}, "update": patch})
        case "toolsets_by_id":
            return await rows.find_many(where={} if args[0] is None else {"toolset_id": {"in": list(args[0])}})
        case _:
            raise AssertionError(f"No MCP test double for {name}")
