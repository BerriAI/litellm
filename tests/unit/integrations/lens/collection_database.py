import json
from collections.abc import Mapping
from typing import Final

from litellm.integrations.lens.collection import CONFIG_NAME, CollectionMode, CollectionSettings


class CollectionDatabase:
    """Stands in for the gateway database: answers the collection queries and counts the policy reads."""

    def __init__(self, mode: CollectionMode | None, rules: Mapping[str, Mapping[str, object]]) -> None:
        self.mode: CollectionMode | None = mode
        self.message_content: bool | None = None
        self.rules: Final = rules
        self.available = True
        self.decision_reads = 0
        self.receipts: Final[list[Mapping[str, object]]] = []

    def settings(self) -> CollectionSettings:
        return CollectionSettings(mode=self.mode, message_content=self.message_content)

    async def query_raw(self, query: str, *args: object) -> object:
        if not self.available:
            raise OSError("database unavailable")
        if "jsonb_to_recordset" in query:
            self.decision_reads += 1
            return [
                {
                    "idx": subject["idx"],
                    "mode": self.mode,
                    "message_content": self.message_content,
                    "key_setting": None,
                    "user_setting": None,
                    "team_setting": None,
                    "org_setting": None,
                    "excluded": False,
                    "opted_out": False,
                    **self.rules.get(subject["user_id"] or "", {}),
                }
                for subject in json.loads(str(args[0]))
            ]
        if query.lstrip().startswith("INSERT") and args[0] == CONFIG_NAME:
            saved: Final = self.settings().model_copy(update=json.loads(str(args[1])))
            self.mode, self.message_content = saved.mode, saved.message_content
        elif query.lstrip().startswith("INSERT"):
            self.receipts.append(json.loads(str(args[1])))
            return []
        return [{"param_value": self.settings().model_dump(exclude_none=True)}]
