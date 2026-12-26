import os
from collections.abc import Mapping
from typing import Final, Literal

from litellm.integrations.custom_logger import CustomLogger

from . import *
from .autorouter_baseline_cache import AutoRouterBaselineCache
from .cache_control_check import (  # noqa: F401  # backwards-compatible package export
    PROXY_CacheControlCheck,
    _PROXY_CacheControlCheck,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)
from .litellm_skills import SkillsInjectionHook
from .max_budget_per_session_limiter import (  # noqa: F401  # backwards-compatible package export
    PROXY_MaxBudgetPerSessionHandler,
    _PROXY_MaxBudgetPerSessionHandler,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)
from .max_iterations_limiter import (  # noqa: F401  # backwards-compatible package export
    PROXY_MaxIterationsHandler,
    _PROXY_MaxIterationsHandler,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)
from .message_thread_ownership import MessageThreadOwnership
from .parallel_request_limiter import (  # noqa: F401  # backwards-compatible package export
    PROXY_MaxParallelRequestsHandler,
    _PROXY_MaxParallelRequestsHandler,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)
from .parallel_request_limiter_v3 import (  # noqa: F401  # backwards-compatible package export
    ParallelRequestLimiterHook,
    PROXY_MaxParallelRequestsHandler_v3,  # pyright: ignore[reportUnusedImport]  # backwards-compatible package export
    _PROXY_MaxParallelRequestsHandler_v3,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)
from .prompt_cache_prediction import PromptCacheObserver
from .responses_id_security import ResponsesIDSecurity
from .sensitive_data_routing import (  # noqa: F401  # backwards-compatible package export
    PROXY_SensitiveDataRoutingHandler,
    _PROXY_SensitiveDataRoutingHandler,  # pyright: ignore[reportPrivateUsage]  # backwards-compatible package export
)

# List of all available hooks that can be enabled.
# Defined before the enterprise import below so that any module re-imported
# transitively through `litellm.enterprise.enterprise_hooks` or
# `litellm_enterprise.proxy.hooks` can resolve `PROXY_HOOKS` and `get_proxy_hook`
# from this partially-initialized module without circling.
PROXY_HOOKS: Final[dict[str, type[CustomLogger]]] = {  # mutable-ok: shared with cycle importers, extended below
    "parallel_request_limiter": ParallelRequestLimiterHook,
    "cache_control_check": PROXY_CacheControlCheck,
    "responses_id_security": ResponsesIDSecurity,
    "message_thread_ownership": MessageThreadOwnership,
    "litellm_skills": SkillsInjectionHook,
    "max_iterations_limiter": PROXY_MaxIterationsHandler,
    "max_budget_per_session_limiter": PROXY_MaxBudgetPerSessionHandler,
    "sensitive_data_routing": PROXY_SensitiveDataRoutingHandler,
    "prompt_cache_prediction": PromptCacheObserver,
    "autorouter_baseline_cache": AutoRouterBaselineCache,
}

## FEATURE FLAG HOOKS ##
if os.getenv("LEGACY_MULTI_INSTANCE_RATE_LIMITING", "false").lower() == "true":
    PROXY_HOOKS["parallel_request_limiter"] = PROXY_MaxParallelRequestsHandler


def get_proxy_hook(
    hook_name: Literal["managed_files", "parallel_request_limiter", "cache_control_check"] | str,
):
    """
    Factory method to get a proxy hook instance by name
    """
    if hook_name not in PROXY_HOOKS:
        raise ValueError(f"Unknown hook: {hook_name}. Available hooks: {list(PROXY_HOOKS.keys())}")
    return PROXY_HOOKS[hook_name]


def _load_enterprise_proxy_hooks() -> Mapping[str, type[CustomLogger]]:
    """Load managed-files and managed-vector-store hooks, if they are installed.

    Docker images and git checkouts ship ``litellm/enterprise``, so
    ``litellm.enterprise.enterprise_hooks`` is the historical registry.
    The PyPI wheel excludes that directory even though ``litellm[proxy]``
    installs ``litellm_enterprise``, where the hook classes actually live.
    Fall back to those classes so Anthropic/Vertex batch pass-through cost
    tracking works on pip installs. An SDK install without
    ``litellm_enterprise`` keeps the empty mapping.
    """
    try:
        from litellm.enterprise.enterprise_hooks import ENTERPRISE_PROXY_HOOKS
    except ImportError:
        pass
    else:
        return ENTERPRISE_PROXY_HOOKS  # pyright: ignore[reportUnknownVariableType]  # litellm.enterprise is excluded from the type-check venv

    try:
        from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles
        from litellm_enterprise.proxy.hooks.managed_vector_stores import (
            PROXY_LiteLLMManagedVectorStores,
        )
    except ImportError:
        return {}
    return {
        "managed_files": PROXY_LiteLLMManagedFiles,  # pyright: ignore[reportUnknownVariableType]  # litellm_enterprise is absent from the type-check venv
        "managed_vector_stores": PROXY_LiteLLMManagedVectorStores,  # pyright: ignore[reportUnknownVariableType]  # litellm_enterprise is absent from the type-check venv
    }


### update PROXY_HOOKS with enterprise hooks when the package is installed ###

PROXY_HOOKS.update(_load_enterprise_proxy_hooks())
