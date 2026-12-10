import importlib as _importlib
from types import ModuleType as _ModuleType

from . import *


def __getattr__(name: str) -> _ModuleType:
    try:
        return _importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__name__}.{name}":
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
