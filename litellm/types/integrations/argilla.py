from typing import Final

from typing_extensions import TypedDict


class ArgillaItem(TypedDict):
    fields: dict[str, object]


class ArgillaCredentialsObject(TypedDict):
    ARGILLA_API_KEY: str
    ARGILLA_DATASET_NAME: str
    ARGILLA_BASE_URL: str


SUPPORTED_PAYLOAD_FIELDS: Final = ["messages", "response"]
