from typing import Annotated, Final, TypeAlias

from fastapi import Depends, HTTPException, status

from litellm.proxy.agent_sessions.caller import Admin, caller_kind
from litellm.proxy.agent_sessions.dependencies import Caller
from litellm.proxy.services.connections import PersonalKeys
from litellm.proxy.services.runtime import PERSONAL_KEYS, SERVICES
from litellm.repositories.service_repository import ServiceRepository


def _admin(caller: Caller) -> Admin:
    kind: Final = caller_kind(caller)
    if not isinstance(kind, Admin):
        raise HTTPException(status.HTTP_403_FORBIDDEN, {"error": "Only a proxy admin can manage services"})
    return kind


def _services() -> ServiceRepository:
    return SERVICES


def _personal_keys() -> PersonalKeys:
    return PERSONAL_KEYS


AdminOnly: TypeAlias = Annotated[Admin, Depends(_admin)]
Stored: TypeAlias = Annotated[ServiceRepository, Depends(_services)]
Keys: TypeAlias = Annotated[PersonalKeys, Depends(_personal_keys)]
