"""Turns a LiteLLM credential into what one scan needs. Only this module knows the credential's key names."""

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.llms.vertex_ai.credentials_source import VertexCredentialsJson, load_vertex_credentials_source
from litellm.models.credentials import CredentialItem

from .contracts import DiscoverySource
from .records import Unavailable

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout

Lookup: TypeAlias = Callable[[str], Awaitable[CredentialItem | None]]


# Well inside the 30 seconds that a scan's claim lasts.
_LOOKUP_SECONDS: Final = 5.0

# A read that stalls keeps its thread after its caller gives up, so key files get threads of their own.
_KEY_READS: Final = ThreadPoolExecutor(max_workers=2, thread_name_prefix="discovery-key")


# Each credential key with the variable the scan process reads it from.
_REQUIRED: Final = MappingProxyType(
    {
        "aws_agentcore": (
            ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
            ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
        ),
        "azure_foundry": (
            ("tenant_id", "AZURE_TENANT_ID"),
            ("client_id", "AZURE_CLIENT_ID"),
            ("client_secret", "AZURE_CLIENT_SECRET"),
        ),
        "vertex_ai": (("vertex_credentials", "GOOGLE_SERVICE_ACCOUNT_JSON"),),
    }
)


def _value(values: Mapping[str, object], key: str) -> str:
    stored: Final = values.get(key)
    # LiteLLM's Vertex calls also take the key as a JSON object.
    value: Final = json.dumps(stored) if key == "vertex_credentials" and isinstance(stored, dict) else stored
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError("Unknown credential")
    # LiteLLM reads an os.environ/ reference when it loads a credential. One still here could not be read.
    if value.startswith("os.environ/"):
        raise ValueError("Unknown credential")
    return value


def _service_account(value: str) -> str:
    """The key's JSON, from the JSON text or a file path, read the way LiteLLM's Vertex calls read it."""
    loaded: Final = load_vertex_credentials_source(value)
    if not isinstance(loaded, VertexCredentialsJson) or loaded.value.get("type") != "service_account":
        raise ValueError("Unknown credential")
    return json.dumps(dict(loaded.value))


async def environment(source: DiscoverySource, lookup: Lookup) -> Mapping[str, str]:
    """The variables the scan process needs for `source`, and nothing else.

    Raise ValueError when the source's credential cannot be used, and Unavailable when it cannot be read.
    """
    try:
        async with timeout(_LOOKUP_SECONDS):
            credential: Final = await lookup(source.credential_name)
    except Exception as error:  # noqa: BLE001  # the database client raises unrelated types; each means unreadable
        verbose_proxy_logger.warning("Discovery could not read a credential (%s)", type(error).__name__)
        # The database error may quote the row.
        raise Unavailable from None
    if credential is None:
        raise ValueError("Unknown credential")
    values: Final = credential.credential_values
    selected: Final = {variable: _value(values, key) for key, variable in _REQUIRED[source.provider]}
    if source.provider == "vertex_ai":
        try:
            # A key saved as a file path is read from disk, which can stall.
            async with timeout(_LOOKUP_SECONDS):
                loop: Final = asyncio.get_running_loop()
                return {
                    name: await loop.run_in_executor(_KEY_READS, _service_account, value)
                    for name, value in selected.items()
                }
        except asyncio.TimeoutError:
            raise Unavailable from None
    if source.provider == "aws_agentcore" and values.get("aws_session_token") not in (None, ""):
        return {**selected, "AWS_SESSION_TOKEN": _value(values, "aws_session_token")}
    return selected
