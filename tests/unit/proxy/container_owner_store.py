"""An in-memory container owner table, patched in where the container ownership module reads Prisma."""

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.container_endpoints import ownership


@dataclass(frozen=True, slots=True)
class ContainerRow:
    model_object_id: str
    unified_object_id: str
    file_purpose: str
    created_by: str


class InMemoryContainerTable:
    def __init__(self) -> None:
        self.rows: dict[str, ContainerRow] = {}
        self.lookups: list[str] = []

    async def find_unique(self, where: Mapping[str, str]) -> ContainerRow | None:
        return self.rows.get(where["model_object_id"])

    async def find_first(self, where: Mapping[str, str]) -> ContainerRow | None:
        self.lookups.append(where["model_object_id"])
        row: Final = self.rows.get(where["model_object_id"])
        return row if row is not None and row.file_purpose == where["file_purpose"] else None

    async def create(self, data: Mapping[str, str]) -> None:
        self.rows[data["model_object_id"]] = ContainerRow(
            model_object_id=data["model_object_id"],
            unified_object_id=data["unified_object_id"],
            file_purpose=data["file_purpose"],
            created_by=data["created_by"],
        )

    async def update(self, where: Mapping[str, str], data: Mapping[str, str]) -> None:
        key: Final = where["model_object_id"]
        self.rows[key] = dataclasses.replace(self.rows[key], unified_object_id=data["unified_object_id"])


@dataclass(frozen=True, slots=True)
class ContainerOwners:
    table: InMemoryContainerTable

    async def record(self, container_id: str, owner: UserAPIKeyAuth, custom_llm_provider: str = "openai") -> None:
        await ownership.record_container_owner(
            response={"id": container_id, "object": "container"},
            user_api_key_dict=owner,
            custom_llm_provider=custom_llm_provider,
        )


def _forget_cached_owners() -> None:
    for cache in (
        ownership._CONTAINER_OWNER_CACHE,
        ownership._CONTAINER_STORED_ID_CACHE,
        ownership._ALLOWED_CONTAINER_IDS_CACHE,
    ):
        cache.flush_cache()


@pytest.fixture
def container_owners(monkeypatch: pytest.MonkeyPatch) -> Iterator[ContainerOwners]:
    table: Final = InMemoryContainerTable()
    prisma_client: Final = SimpleNamespace(db=SimpleNamespace(litellm_managedobjecttable=table))

    async def get_prisma_client() -> SimpleNamespace:
        return prisma_client

    _forget_cached_owners()
    monkeypatch.setattr(ownership, "_get_prisma_client", get_prisma_client)
    yield ContainerOwners(table)
    _forget_cached_owners()
