import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from litellm.integrations.lens.collection import CollectionSettings

_SCOPE_ORDER: Final = ("organization", "team", "user", "key")


@dataclass(frozen=True)
class StoredTeam:
    name: str
    organization_id: str | None = None
    lens_enabled: bool | None = None


@dataclass(frozen=True)
class StoredKey:
    name: str
    user_id: str | None = None
    team_id: str | None = None
    lens_enabled: bool | None = None


class CollectionStore:
    """Stands in for the gateway database: the settings row, the keys, teams, users, and organizations a setting can
    name, and who opted out or was excluded."""

    def __init__(
        self,
        settings: CollectionSettings | None = None,
        *,
        keys: Mapping[str, StoredKey] | None = None,
        teams: Mapping[str, StoredTeam] | None = None,
        users: Mapping[str, str] | None = None,
        organizations: Mapping[str, str] | None = None,
    ) -> None:
        self.settings: CollectionSettings = settings or CollectionSettings()
        self.keys: Final = dict(keys or {})
        self.teams: Final = dict(teams or {})
        self.users: Final = dict(users or {})
        self.organizations: Final = dict(organizations or {})
        self.opted_out: Final[set[str]] = set()
        self.excluded: Final[set[str]] = set()
        self.available = True
        self.reads = 0
        self.writer_db: Final = self

    def _described(self, scope: str, entity_id: str) -> dict[str, object]:
        key: Final = self.keys.get(entity_id) if scope == "key" else None
        team_id: Final = key.team_id if key is not None else entity_id if scope == "team" else None
        team: Final = self.teams.get(team_id) if team_id is not None else None
        names: Final = {
            "key": key.name if key is not None else None,
            "team": team.name if team is not None else None,
            "user": self.users.get(entity_id),
            "organization": self.organizations.get(entity_id),
        }
        users: Final = {"key": key.user_id if key is not None else None, "user": entity_id}
        return {
            "scope": scope,
            "id": entity_id,
            "name": names[scope],
            "found": names[scope] is not None,
            "user_id": users.get(scope),
            "excluded": users.get(scope) in self.excluded,
            "opted_out": users.get(scope) in self.opted_out,
            "organization_id": entity_id if scope == "organization" else team.organization_id if team else None,
            "key_rule": key.lens_enabled if key is not None else None,
            "team_rule": team.lens_enabled if team is not None else None,
        }

    def _every_setting(self, saved: str, limit: int, offset: int, kind: object) -> list[dict[str, object]]:
        named: Final = [(row["scope"], row["id"]) for row in json.loads(saved)]
        teams: Final = [("team", team_id) for team_id, team in self.teams.items() if team.lens_enabled is not None]
        keys: Final = [("key", token) for token, key in self.keys.items() if key.lens_enabled is not None]
        every: Final = [entry for entry in (*named, *teams, *keys) if kind is None or entry[0] == kind]
        rows: Final = [self._described(scope, entity_id) for scope, entity_id in every]
        rows.sort(key=lambda row: (_SCOPE_ORDER.index(str(row["scope"])), str(row["name"]), str(row["id"])))
        return rows[offset : offset + limit]

    def _change_rule(self, statement: str, name: str, *change: object) -> list[dict[str, object]]:
        rules: Final = dict(self.settings.rules)
        if "jsonb_set" not in statement:
            rules.pop(name, None)
        elif name in rules or len(rules) < int(str(change[1])):
            rules[name] = change[0] is True
        else:
            return []
        self.settings = self.settings.model_copy(update={"rules": rules})
        return [{"param_value": self.settings.model_dump(exclude_none=True)}]

    async def lens_privacy(self, user_id: str) -> str | None:
        """The Rust user repository's answer, for a gateway that serves this store as one."""
        if not self.available:
            raise OSError("database unavailable")
        privacy: Final = {"opted_out": user_id in self.opted_out, "excluded": user_id in self.excluded}
        return json.dumps(privacy) if user_id in self.users else None

    async def query_raw(self, query: str, *args: object) -> object:
        if not self.available:
            raise OSError("database unavailable")
        statement: Final = query.lstrip()
        if statement.startswith("INSERT"):
            change: Final = CollectionSettings.model_validate_json(str(args[1]))
            self.settings = self.settings.model_copy(update=change.model_dump(exclude_unset=True))
        elif statement.startswith("UPDATE"):
            return self._change_rule(statement, str(args[1]), *args[2:])
        elif "UNION ALL" in statement:
            return self._every_setting(str(args[0]), int(str(args[1])), int(str(args[2])), args[3])
        elif "jsonb_to_recordset" in statement:
            return [self._described(row["scope"], row["id"]) for row in json.loads(str(args[0]))]
        elif "team_id IS DISTINCT FROM $2" in statement:
            own: Final = sorted(token for token, key in self.keys.items() if key.user_id == args[0])
            return [self._described("key", token) for token in own][int(str(args[3])) :][: int(str(args[2]))]
        else:
            self.reads += 1
        return [{"param_value": self.settings.model_dump(exclude_none=True)}]
