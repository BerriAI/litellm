from dataclasses import dataclass
from typing import NamedTuple

from typing_extensions import TypedDict


class LangsmithCredentialsObject(TypedDict):
    LANGSMITH_API_KEY: str | None
    LANGSMITH_PROJECT: str | None
    LANGSMITH_BASE_URL: str
    LANGSMITH_TENANT_ID: str | None


class LangsmithQueueObject(TypedDict):
    """
    Langsmith Queue Object - this is what gets stored in the internal system queue before flushing to Langsmith

    We need to store:
        - data[Dict] - data that should get logged on langsmith
        - credentials[LangsmithCredentialsObject] - credentials to use for logging to langsmith
    """

    data: dict
    credentials: LangsmithCredentialsObject


class CredentialsKey(NamedTuple):
    """Immutable key for grouping credentials"""

    api_key: str
    project: str
    base_url: str
    tenant_id: str | None


@dataclass
class BatchGroup:
    """Groups credentials with their associated queue objects"""

    credentials: LangsmithCredentialsObject
    queue_objects: list[LangsmithQueueObject]
