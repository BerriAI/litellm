"""Where the shared keys of services are read from: the proxy's own secret manager, or one with a name."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias

import httpx
from pydantic import TypeAdapter

from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.secret_managers.onepassword_connect import OnePasswordConnect
from litellm.types.llms.custom_http import httpxSpecialProvider
from litellm.types.secret_managers.named import NamedSecretManager

ReadSecret: TypeAlias = Callable[[str], Awaitable[str | None]]

_CONFIG: Final = TypeAdapter(tuple[NamedSecretManager, ...])


@dataclass(frozen=True, slots=True)
class KeySource:
    read: ReadSecret
    prefixes: Sequence[str]

    def allows(self, ref: str) -> bool:
        return any(prefix and ref.startswith(prefix) for prefix in self.prefixes)


def _client() -> httpx.AsyncClient:
    return get_async_httpx_client(httpxSpecialProvider.SecretManager).client


def parse_named_managers(raw: object) -> Mapping[str, KeySource]:
    """The ``secret_managers`` list of a config file. A mistake in it stops the proxy."""
    managers: Final = _CONFIG.validate_python(raw or ())
    named: Final = {
        manager.name: KeySource(
            OnePasswordConnect(manager.url, manager.token.get_secret_value(), _client).read_secret, manager.prefixes
        )
        for manager in managers
    }
    if len(named) != len(managers):
        raise ValueError("secret_managers in the config file: two of them have the same name")
    return MappingProxyType(named)
