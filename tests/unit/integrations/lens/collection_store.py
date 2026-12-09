from typing import Final

from litellm.integrations.lens.collection import CollectionSettings


class CollectionStore:
    """Stands in for the gateway database's settings row: reads return it and merges update it."""

    def __init__(self, settings: CollectionSettings | None = None) -> None:
        self.settings: CollectionSettings = settings or CollectionSettings()
        self.available = True
        self.reads = 0

    async def query_raw(self, query: str, *args: object) -> object:
        if not self.available:
            raise OSError("database unavailable")
        if query.lstrip().startswith("INSERT"):
            change: Final = CollectionSettings.model_validate_json(str(args[1]))
            self.settings = self.settings.model_copy(update=change.model_dump(exclude_unset=True))
        else:
            self.reads += 1
        return [{"param_value": self.settings.model_dump(exclude_none=True)}]
