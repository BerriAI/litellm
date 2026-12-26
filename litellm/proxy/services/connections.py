"""The key each person connects for a service. It is stored encrypted, tied to the address and the place in the
request it was given for, and only ever read to be put on one of that person's own calls."""

import hashlib
import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final

from fastapi import Request
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.mcp_server.oauth_utils import get_request_base_url
from litellm.proxy.services.catalog import Service
from litellm.proxy.services.keys import sendable
from litellm.repositories.service_connection_repository import ServiceConnectionRepository
from litellm.types.proxy.services import SERVICES_ROUTE, HttpService, PostgresService, ServiceDefinition

LONGEST_KEY: Final = 8192


class _StoredKey(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: SecretStr
    given_for: str


def given_for(service: ServiceDefinition) -> str:
    """Changes with anything that decides where a key is sent, so a key is never sent where its owner didn't agree."""
    return hashlib.sha256(json.dumps(_where_keys_go(service), sort_keys=True).encode()).hexdigest()


def _where_keys_go(service: ServiceDefinition) -> Sequence[object]:
    match service:
        case HttpService(url=url, extra_hosts=hosts, auth=auth):
            return url, sorted(hosts), [place.model_dump(mode="json", by_alias=True, exclude={"ref"}) for place in auth]
        case PostgresService(host=host, database=database):
            return host, database


def connect_url(request: Request, name: str) -> str:
    return f"{get_request_base_url(request)}{SERVICES_ROUTE}/{name}/connect"


@dataclass(frozen=True, slots=True)
class PersonalKeys:
    repository: ServiceConnectionRepository

    async def connect(self, user_id: str, service: Service, key: str) -> bool:
        """``False`` when ``key`` can't be sent in a request."""
        if len(key) > LONGEST_KEY or not key or not sendable(key):
            return False
        stored: Final = json.dumps({"key": key, "given_for": given_for(service.definition)})
        await self.repository.save(user_id, service.service_id, encrypt_value_helper(stored))
        return True

    async def disconnect(self, user_id: str, service: Service) -> None:
        await self.repository.delete(service.service_id, user_id)

    async def disconnect_everyone(self, service_id: str) -> None:
        await self.repository.delete(service_id, None)

    async def connected(self, user_id: str | None, services: Collection[Service]) -> frozenset[str]:
        """The names of the personal services among ``services`` that this person has a usable key for."""
        personal: Final = {service.service_id: service for service in services if service.personal}
        if user_id is None or not personal:
            return frozenset()
        rows: Final = await self.repository.find(user_id, tuple(personal))
        return frozenset(
            personal[service_id].definition.name
            for service_id, encrypted in rows
            if _usable_key(encrypted, personal[service_id].definition) is not None
        )

    async def find(self, user_id: str, service: Service) -> str | None:
        rows: Final = await self.repository.find(user_id, (service.service_id,))
        return next((_usable_key(encrypted, service.definition) for _, encrypted in rows), None)


def _usable_key(encrypted: str, service: ServiceDefinition) -> str | None:
    plain: Final = decrypt_value_helper(
        encrypted, key="service_connection", exception_type="debug", return_original_value=False
    )
    if plain is None:
        return None
    try:
        stored: Final = _StoredKey.model_validate_json(plain)
    except ValidationError:
        return None
    return stored.key.get_secret_value() if stored.given_for == given_for(service) else None
