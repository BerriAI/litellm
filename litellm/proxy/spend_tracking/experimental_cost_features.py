"""Switches for the cost features that ship before they are launched.

Spend reconciliation against provider bills stays in the build but is off until
``LITELLM_ENABLE_EXPERIMENTAL_SPEND_RECONCILIATION`` is true, and prompt cache alerts until
``LITELLM_ENABLE_EXPERIMENTAL_PROMPT_CACHE_ALERTS`` is true. The dashboard reads the same answers
from ``/get/ui_settings`` as ``enable_spend_reconciliation`` and ``enable_prompt_cache_alerts``.
"""

import os
from functools import lru_cache
from time import monotonic
from typing import Final

from litellm.secret_managers.main import get_secret_bool, secret_manager_would_be_consulted, str_to_bool

SPEND_RECONCILIATION_ENV_VAR: Final = "LITELLM_ENABLE_EXPERIMENTAL_SPEND_RECONCILIATION"
PROMPT_CACHE_ALERTS_ENV_VAR: Final = "LITELLM_ENABLE_EXPERIMENTAL_PROMPT_CACHE_ALERTS"
SECRET_MANAGER_FLAG_REFRESH_SECONDS: Final = 60


def _disabled_detail(env_var: str) -> str:
    return f"This feature is experimental and disabled. Set {env_var}=true to enable it."


SPEND_RECONCILIATION_DISABLED_DETAIL: Final = _disabled_detail(SPEND_RECONCILIATION_ENV_VAR)
PROMPT_CACHE_ALERTS_DISABLED_DETAIL: Final = _disabled_detail(PROMPT_CACHE_ALERTS_ENV_VAR)


def _flag_enabled(env_var: str) -> bool:
    """A hosted secret manager is asked at most once a minute, since async routes read these flags."""
    if secret_manager_would_be_consulted(env_var):
        return _enabled_in_secret_manager(env_var, int(monotonic() // SECRET_MANAGER_FLAG_REFRESH_SECONDS))
    return str_to_bool(os.environ.get(env_var)) is True


@lru_cache(maxsize=2)
def _enabled_in_secret_manager(env_var: str, _refresh_window: int) -> bool:
    return get_secret_bool(env_var, False) is True


def spend_reconciliation_flag_enabled() -> bool:
    return _flag_enabled(SPEND_RECONCILIATION_ENV_VAR)


def prompt_cache_alerts_flag_enabled() -> bool:
    return _flag_enabled(PROMPT_CACHE_ALERTS_ENV_VAR)
