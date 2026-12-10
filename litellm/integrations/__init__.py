import importlib as _importlib
from types import ModuleType as _ModuleType
from typing import Final as _Final

from . import *


def __getattr__(name: str) -> _ModuleType:
    submodule_name: _Final = f"{__name__}.{name}"
    try:
        return _importlib.import_module(submodule_name)
    except ModuleNotFoundError as error:
        if error.name != submodule_name:
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
