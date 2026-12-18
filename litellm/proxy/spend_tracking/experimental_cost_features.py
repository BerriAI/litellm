"""One switch for the cost features that ship before they are launched.

Spend reconciliation against provider bills and prompt cache alerts stay in the build but are off until
``LITELLM_ENABLE_EXPERIMENTAL_COST_FEATURES`` is true. The dashboard reads the same answer from
``/get/ui_settings`` as ``enable_experimental_cost_features``.
"""

from typing import Final

from litellm.secret_managers.main import get_secret_bool

EXPERIMENTAL_COST_FEATURES_ENV_VAR: Final = "LITELLM_ENABLE_EXPERIMENTAL_COST_FEATURES"
EXPERIMENTAL_COST_FEATURES_DISABLED_DETAIL: Final = (
    f"This feature is experimental and disabled. Set {EXPERIMENTAL_COST_FEATURES_ENV_VAR}=true to enable it."
)


def experimental_cost_features_enabled() -> bool:
    return get_secret_bool(EXPERIMENTAL_COST_FEATURES_ENV_VAR, False) is True
