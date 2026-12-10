import importlib
import sys
from itertools import chain
from types import ModuleType

from typing_extensions import override


class _PackageWithSubmodulesLoadedOnAccess(ModuleType):
    def __getattr__(self, name: str) -> ModuleType:
        if not name.isidentifier():
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
        try:
            return importlib.import_module(f"{self.__name__}.{name}")
        except ImportError as error:
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}") from error

    @override
    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        if isinstance(value, ModuleType) and value.__name__ == f"{self.__name__}.{name}":
            _ = load_submodules_on_attribute_access(value)


def _is_plain_package(module: ModuleType) -> bool:
    return type(module) is ModuleType and hasattr(module, "__path__")


def _plain_child_packages(package: ModuleType) -> tuple[ModuleType, ...]:
    return tuple(
        child
        for name in tuple(vars(package))
        if (child := sys.modules.get(f"{package.__name__}.{name}")) is not None and _is_plain_package(child)
    )


def load_submodules_on_attribute_access(module: ModuleType) -> ModuleType:
    pending = (module,) if _is_plain_package(module) else ()  # rebind-ok: each pass replaces it with the next level
    while pending:
        for package in pending:
            package.__class__ = _PackageWithSubmodulesLoadedOnAccess
        pending = tuple(chain.from_iterable(map(_plain_child_packages, pending)))
    return module
