import importlib
from types import ModuleType

from typing_extensions import override


class _PackageWithSubmodulesLoadedOnAccess(ModuleType):
    def __getattr__(self, name: str) -> ModuleType:
        try:
            return importlib.import_module(f"{self.__name__}.{name}")
        except ModuleNotFoundError as error:
            if error.name != f"{self.__name__}.{name}":
                raise
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}") from None

    @override
    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(
            name, load_submodules_on_attribute_access(value) if isinstance(value, ModuleType) else value
        )


def load_submodules_on_attribute_access(module: ModuleType) -> ModuleType:
    if type(module) is ModuleType and hasattr(module, "__path__"):
        module.__class__ = _PackageWithSubmodulesLoadedOnAccess  # rebind-ok: a loaded module changes class in place
    return module
