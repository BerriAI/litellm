import json
from collections.abc import Mapping
from typing import Final

from litellm.models.service import PersonServices, StoredService
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustServiceRepository
from litellm.types.proxy.services import ServiceDefinition


def _services() -> RustServiceRepository:
    return rust_database.required_repository(RustServiceRepository)


def _row(service: ServiceDefinition) -> Mapping[str, str | bool]:
    settings: Final = service.model_dump(
        mode="json", by_alias=True, exclude={"name", "type", "source", "auth", "how_to_use", "enabled"}
    )
    return {
        "name": service.name,
        "type": service.type,
        "settings": json.dumps(settings),
        "source": service.source,
        "auth": json.dumps(service.model_dump(mode="json", by_alias=True, include={"auth"})["auth"]),
        "how_to_use": service.how_to_use,
        "enabled": service.enabled,
    }


class ServiceRepository:
    """The services proxy admins added over the API, kept by the Rust repository."""

    async def insert(self, service_id: str, service: ServiceDefinition, created_by: str | None) -> bool:
        """``False`` when the name is taken."""
        return await _services().insert(service_id, _row(service), created_by)

    async def update(self, service: ServiceDefinition, updated_by: str | None) -> bool:
        """``False`` when no stored service has this name."""
        return await _services().update(_row(service), updated_by)

    async def delete(self, name: str) -> bool:
        return await _services().delete(name)

    async def find(self, names: tuple[str, ...] | None = None) -> tuple[StoredService, ...]:
        """The stored services with these names, or every one."""
        rows: Final = await _services().find(names)
        return tuple(StoredService.model_validate_json(row) for row in rows)

    async def find_for_person(self, user_id: str) -> PersonServices:
        return PersonServices.model_validate_json(await _services().find_for_person(user_id))
