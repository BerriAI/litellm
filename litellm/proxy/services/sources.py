"""Where the shared keys of services are read from: the proxy's own secret manager, or one with a name."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import ConfigDict, TypeAdapter

from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.secret_managers.factory import build_secret_manager
from litellm.secret_managers.main import async_read_fresh_secret
from litellm.types.secret_managers.main import KeyManagementSystem
from litellm.types.secret_managers.named import NamedSecretManager

ReadSecret: TypeAlias = Callable[[str], Awaitable[str | None]]

_CONFIG: Final = TypeAdapter(tuple[NamedSecretManager, ...], config=ConfigDict(hide_input_in_errors=True))


@dataclass(frozen=True, slots=True)
class KeySource:
    read: ReadSecret
    prefixes: Sequence[str]

    def allows(self, ref: str) -> bool:
        return any(prefix and ref.startswith(prefix) for prefix in self.prefixes)


def _key_source(manager: NamedSecretManager, config_file_path: str | None) -> KeySource:
    system: Final = manager.key_management_system
    settings: Final = manager.key_management_settings
    environment: Final = {name: value.get_secret_value() for name, value in manager.environment.items()}
    try:
        client: Final = build_secret_manager(system, settings, environment, config_file_path)
    except Exception as error:
        raise ValueError(f"secret_managers in the config file: {manager.name} can't be set up: {error}") from error
    kind: Final = KeyManagementSystem.CUSTOM if isinstance(client, CustomSecretManager) else system
    return KeySource(partial(async_read_fresh_secret, client, kind.value, settings), manager.prefixes)


def parse_named_managers(raw: object, config_file_path: str | None = None) -> Mapping[str, KeySource]:
    """The ``secret_managers`` list of a config file. A mistake in it stops the proxy."""
    managers: Final = _CONFIG.validate_python(raw or ())
    if len({manager.name for manager in managers}) != len(managers):
        raise ValueError("secret_managers in the config file: two of them have the same name")
    return MappingProxyType({manager.name: _key_source(manager, config_file_path) for manager in managers})
