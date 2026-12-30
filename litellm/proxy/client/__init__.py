import importlib
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .chat import ChatClient
    from .client import Client
    from .exceptions import StreamError, UnauthorizedError
    from .health import HealthManagementClient
    from .model_groups import ModelGroupsManagementClient
    from .models import ModelsManagementClient
    from .users import UsersManagementClient

__all__ = [
    "ChatClient",
    "Client",
    "HealthManagementClient",
    "ModelGroupsManagementClient",
    "ModelsManagementClient",
    "StreamError",
    "UnauthorizedError",
    "UsersManagementClient",
]

_SUBMODULE_OF: Final = MappingProxyType(
    {
        "ChatClient": "chat",
        "Client": "client",
        "HealthManagementClient": "health",
        "ModelGroupsManagementClient": "model_groups",
        "ModelsManagementClient": "models",
        "StreamError": "exceptions",
        "UnauthorizedError": "exceptions",
        "UsersManagementClient": "users",
    }
)
_SUBMODULES: Final = frozenset(
    (
        "chat",
        "client",
        "credentials",
        "exceptions",
        "health",
        "http_client",
        "keys",
        "model_groups",
        "models",
        "teams",
        "users",
    )
)
_LOADING_HELPERS: Final = frozenset(
    ("Final", "MappingProxyType", "TYPE_CHECKING", "importlib", "_LOADING_HELPERS", "_SUBMODULES", "_SUBMODULE_OF")
)


def __dir__() -> tuple[str, ...]:
    return tuple(sorted(frozenset((*globals(), *__all__, *_SUBMODULES)) - _LOADING_HELPERS))


if not TYPE_CHECKING:

    def __getattr__(name: str) -> object:
        if name in _SUBMODULES:
            return importlib.import_module(f".{name}", __name__)
        submodule: Final = _SUBMODULE_OF.get(name)
        if submodule is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        return getattr(importlib.import_module(f".{submodule}", __name__), name)
