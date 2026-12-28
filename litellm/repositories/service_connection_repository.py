import uuid
from typing import Final

from litellm.models.service import StoredConnection
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustServiceConnectionRepository

SERVICE_CONNECTION_PROVIDER: Final = "agent_service"


def _connections() -> RustServiceConnectionRepository:
    return rust_database.required_repository(RustServiceConnectionRepository)


def _credential_name(service_id: str) -> str:
    return f"service:{service_id}"


class ServiceConnectionRepository:
    """The key each person gave LiteLLM for a service, by the service's id, so a new service never inherits one.
    Values are encrypted before they get here."""

    async def save(self, user_id: str, service_id: str, encrypted: str) -> None:
        await _connections().upsert(str(uuid.uuid4()), user_id, _credential_name(service_id), encrypted)

    async def delete(self, service_id: str, user_id: str | None) -> None:
        """Removes one person's key, or everyone's when ``user_id`` is ``None``."""
        await _connections().delete(_credential_name(service_id), user_id)

    async def find(self, user_id: str, service_ids: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
        """The service id and encrypted value of each connection this person has among ``service_ids``."""
        names: Final = {_credential_name(service_id): service_id for service_id in service_ids}
        rows: Final = await _connections().find(user_id, tuple(names))
        stored: Final = tuple(StoredConnection.model_validate_json(row) for row in rows)
        return tuple((names[row.credential_name], row.credential_b64) for row in stored)
