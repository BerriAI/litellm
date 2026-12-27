from collections.abc import Mapping, Sequence
from typing import Final


def _owner(values: Sequence[object]) -> Mapping[str, object]:
    unrestricted, creator, team = values
    if unrestricted:
        return {}
    if creator and team:
        return {"OR": [{"created_by": creator}, {"team_id": team}]}
    if team:
        return {"team_id": team}
    return {"created_by": creator}


async def passthrough(rows: object, table: str, name: str, args: Sequence[object]) -> object:
    owner: Final = _owner(args[:3])
    if name == "object_cursor":
        return await rows.find_first(where={**owner, "unified_object_id": args[3]})
    marker, when, identifier, ascending, take = args[3:]
    files: Final = table == "litellm_managedfiletable"
    key: Final = "unified_file_id" if files else "unified_object_id"
    provider: Final = (
        {"flat_model_file_ids": {"has": marker}}
        if files
        else {"model_object_id": {"startswith": marker}, "file_purpose": "batch"}
    )
    direction: Final = "asc" if ascending else "desc"
    op: Final = "gt" if ascending else "lt"
    boundary: Final = {"OR": [{"created_at": {op: when}}, {"AND": [{"created_at": when}, {key: {op: identifier}}]}]}
    where: Final = ({"AND": [owner, boundary]} if owner else boundary) if when else owner
    return await rows.find_many(
        where={**where, **provider}, order=[{"created_at": direction}, {key: direction}], take=take
    )


async def listing(rows: object, name: str, args: Sequence[object]) -> object:
    owner: Final = _owner(args[:3])
    batch: Final = name in ("batch_cursor", "visible_batch_page")
    key: Final = "unified_object_id" if batch else "unified_file_id"
    filters: Final = {"file_purpose": "batch", **owner} if batch else owner
    if name in ("file_cursor", "batch_cursor"):
        return await rows.find_first(where={**filters, key: args[3]})
    if name == "owned_provider_files":
        return await rows.find_many(where={**filters, "flat_model_file_ids": {"hasSome": args[3]}})
    cursor: Final = args[3] if batch else args[4]
    direction: Final = "asc" if not batch and args[5] else "desc"
    return await rows.find_many(
        where=filters,
        take=args[-1],
        order=[{"created_at": direction}, {key: direction}],
        **({"cursor": {key: cursor}, "skip": 1} if cursor else {}),
    )


async def poll(rows: object, name: str, args: Sequence[object]) -> object:
    legacy: Final = name.startswith("legacy_")
    method: Final = name.removeprefix("legacy_")
    if method == "polling_batches":
        statuses, prefix, through, since, after, record, take = args
        return await rows.find_many(
            where={
                "file_purpose": "batch",
                "status": {"not_in": list(statuses)},
                "created_at": {"lte": through, **({"gt": since} if since else {})},
                **({} if legacy else {"batch_processed": False}),
                **({"unified_object_id": {"startswith": prefix}} if prefix else {}),
                **(
                    {"OR": [{"created_at": {"gt": after}}, {"created_at": after, "id": {"gt": record}}]}
                    if after
                    else {}
                ),
            },
            take=take,
            order=[{"created_at": "asc"}, {"id": "asc"}],
        )
    snapshot: Final = {"id": args[0], **({"updated_at": args[1]} if legacy else {"batch_processed": False})}
    if method == "expire_unfinished_batch":
        return await rows.update_many(
            where={**snapshot, "status": {"not_in": list(args[-1])}}, data={"status": "stale_expired"}
        )
    if method == "retire_batch":
        return await rows.update_many(
            where=snapshot, data={"status": "stale_expired"} if legacy else {"batch_processed": True}
        )
    return await rows.update_many(
        where=snapshot,
        data={"status": args[-2], "file_object": args[-1], **({} if legacy else {"batch_processed": True})},
    )
