"""
Helper util for handling databricks-specific cost calculation
- e.g.: handling 'dbrx-instruct-*'
"""

from types import MappingProxyType
from typing import Final

_LEGACY_ENDPOINT_NAMES: Final = MappingProxyType(
    {
        "dbrx-instruct": "databricks-dbrx-instruct",
        "meta-llama-3.1-70b-instruct": "databricks-meta-llama-3-1-70b-instruct",
        "meta-llama-3.1-405b-instruct": "databricks-meta-llama-3-1-405b-instruct",
        "mixtral-8x7b-instruct-v0.1": "databricks-mixtral-8x7b-instruct",
        "bge-large-en": "databricks-bge-large-en",
        "gte-large-en": "databricks-gte-large-en",
        "llama-2-70b-chat": "databricks-llama-2-70b-chat",
    }
)


def registry_key(model: str) -> str:
    name: Final = model.removeprefix("databricks/")
    return next(
        (key for prefix, key in _LEGACY_ENDPOINT_NAMES.items() if name.startswith(prefix)),
        name,
    )
