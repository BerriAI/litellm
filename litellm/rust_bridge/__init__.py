"""LiteLLM Rust bridge package."""

import importlib

from litellm.rust_bridge.configuration import rust

__all__ = ["rust"]


def __getattr__(name: str) -> object:
    qualified = f"{__name__}.{name}"
    try:
        return importlib.import_module(qualified)
    except ModuleNotFoundError as error:
        if error.name != qualified:
            raise
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
