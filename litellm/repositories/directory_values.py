import json
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from typing import Final, Literal

from pydantic import BaseModel, TypeAdapter

Order = Mapping[str, object] | Sequence[Mapping[str, object]]
Directory = Literal["user", "team", "deleted_team"]
Term = tuple[str, str | tuple[str, ...]]
_GROUP: Final = TypeAdapter(dict[str, object])
_CHILDREN: Final = TypeAdapter(tuple[dict[str, object], ...])
_STRINGS: Final = TypeAdapter(tuple[str, ...])


def order_values(order: Order) -> list[str]:
    entries: Final = (order,) if isinstance(order, Mapping) else order
    return [_sort_key(entry) for entry in entries]


def _sort_key(entry: Mapping[str, object]) -> str:
    ((field, value),) = entry.items()
    match value:
        case "asc" | {"sort": "asc"}:
            return field
        case "desc" | {"sort": "desc"}:
            return f"-{field}"
        case _:
            raise ValueError(field)


def _term(directory: Directory, field: str, value: object) -> Term:
    match directory, field, value:
        case "user", "user_role", str(role):
            return "user_role.eq", role
        case "user", "teams", {"has": str(team)}:
            return "teams.has", team
        case "user", "organization_memberships", {"some": {"organization_id": {"in": ids}}}:
            return "organization_memberships.some", _STRINGS.validate_python(ids)
        case "deleted_team", "members", {"has": str(user)}:
            return "members.has", user
        case _:
            return _column_term(directory, field, value)


def _column_term(directory: Directory, field: str, value: object) -> Term:
    fields: Final = (
        ("user_id", "user_email", "user_alias", "sso_user_id")
        if directory == "user"
        else ("team_id", "team_alias", "organization_id")
    )
    if field not in fields:
        raise ValueError(field)
    match value:
        case str(text) if directory != "user":
            return f"{field}.eq", text
        case {"in": values} if directory != "user" or field in ("user_id", "sso_user_id"):
            return f"{field}.in", _STRINGS.validate_python(values)
        case {"contains": str(text), "mode": "insensitive"} if field != "sso_user_id":
            return f"{field}.contains", f"%{text}%"
        case {"startsWith": str(text)} if directory != "user":
            return f"{field}.startsWith", f"{text}%"
        case _:
            raise ValueError(field)


def _children(value: object, *, any_of: bool) -> tuple[dict[str, object], ...]:
    if isinstance(value, Mapping):
        group: Final = _GROUP.validate_python(value)
        return tuple({k: v} for k, v in group.items()) if any_of else (group,)
    return _CHILDREN.validate_python(value)


def _alternative(directory: Directory, entry: Mapping[str, object]) -> Term:
    ((field, value),) = entry.items()
    return _term(directory, field, value)


def _groups(criteria: Mapping[str, object], directory: Directory) -> Iterator[tuple[Term, ...]]:
    for field, value in criteria.items():
        if field == "AND":
            for child in _children(value, any_of=False):
                yield from _groups(child, directory)
        elif field == "OR":
            yield tuple(_alternative(directory, child) for child in _children(value, any_of=True))
        else:
            yield (_term(directory, field, value),)


def filter_json(criteria: Mapping[str, object], directory: Directory) -> str:
    return json.dumps(tuple(_groups(criteria, directory)), ensure_ascii=False, separators=(",", ":"))


class KeyListFilters(BaseModel, frozen=True):
    session_team: str
    user_id: str | None
    team_id: str | None
    organization_id: str | None
    key_alias: str | None
    key_hash: str | None
    exclude_team_id: str | None
    admin_team_ids: tuple[str, ...]
    member_team_ids: tuple[str, ...] | None
    include_created_by_keys: bool
    project_id: str | None
    access_group_id: str | None
    agent_id: str | None
    user_substring: bool
    alias_substring: bool
    expires_filter: str | None
    search: str | None
    status: str | None
    checked_at: datetime
