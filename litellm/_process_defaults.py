import os
import sys
import warnings
from collections.abc import Mapping
from typing import Final

import dotenv

PYTHON_310_REMOVAL_DATE: Final = "2027-02-01"
_shown_deprecation_messages: Final[set[str]] = set()  # mutable-ok: the CLI and SDK both apply defaults


def python_310_deprecation_message(python_version: tuple[int, int]) -> str | None:
    if python_version != (3, 10):
        return None
    return (
        "Python 3.10 reached end of life in October 2026. LiteLLM releases published after "
        f"{PYTHON_310_REMOVAL_DATE} will require Python 3.11 or newer. "
        "Upgrade Python to keep receiving LiteLLM updates: "
        "https://docs.litellm.ai/docs/troubleshoot/python_310_deprecation"
    )


DEV_ENV_HOT_RELOAD: Final = "LITELLM_DEV_ENV_HOT_RELOAD"
DEV_ENV_EXPORTED_NAMES: Final = "LITELLM_DEV_ENV_EXPORTED_NAMES"


def names_exported_over_dotenv(environ: Mapping[str, str]) -> tuple[str, ...]:
    file_values: Final = dotenv.dotenv_values(dotenv.find_dotenv())
    return tuple(
        sorted(name for name, value in file_values.items() if name in environ and environ[name] != (value or ""))
    )


def _dev_env_hot_reload_enabled() -> bool:
    """The proxy exports this flag when started with ``--reload``. A reloaded
    worker is a fresh process that inherits the reloader's environment, so an
    edited ``.env`` value stays masked by the stale inherited one unless we
    let the file win; overriding makes the edit take effect on reload."""
    return os.getenv(DEV_ENV_HOT_RELOAD) == "True"


def _load_dev_dotenv() -> None:
    if not _dev_env_hot_reload_enabled():
        dotenv.load_dotenv()
        return
    exported_names: Final = frozenset(os.getenv(DEV_ENV_EXPORTED_NAMES, "").split(","))
    exported: Final = {name: value for name, value in os.environ.items() if name in exported_names}
    dotenv.load_dotenv(override=True)
    os.environ.update(exported)


def apply_process_defaults() -> None:
    warnings.filterwarnings("ignore", message=".*conflict with protected namespace.*")
    # Suppress Pydantic 2.11+ deprecation warning about accessing model_fields on instances
    # This warning can accumulate during streaming and cause memory leaks
    warnings.filterwarnings("ignore", message=".*Accessing the.*attribute on the instance is deprecated.*")
    # ReadOnly on TypedDict fields is repo-wide static discipline (LIT012); pydantic warns it
    # cannot enforce it at runtime, which floods proxy boot once such a type is schema-walked
    warnings.filterwarnings("ignore", message=".*`ReadOnly` qualifier.*")
    if os.getenv("LITELLM_MODE", "DEV") == "DEV":
        _load_dev_dotenv()
    python_310_message: Final = python_310_deprecation_message(sys.version_info[:2])
    if python_310_message is not None and python_310_message not in _shown_deprecation_messages:
        _shown_deprecation_messages.add(python_310_message)
        warnings.warn(python_310_message, FutureWarning, stacklevel=3)
