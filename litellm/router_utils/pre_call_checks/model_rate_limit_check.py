"""Deprecated: router-core enforces ``enforce_model_rate_limits``."""

import warnings
from collections.abc import Callable
from datetime import datetime

from litellm.integrations.custom_logger import CustomLogger
from litellm.redis.stores.router_usage import RouterUsage
from litellm.utils import get_utc_datetime


class ModelRateLimitingCheck(CustomLogger):
    """Does nothing. List ``enforce_model_rate_limits`` in ``router_settings.optional_pre_call_checks``
    and router-core enforces tpm, rpm, tpd, rpd, itpm and otpm."""

    def __init__(self, usage: RouterUsage | None, clock: Callable[[], datetime] = get_utc_datetime) -> None:
        super().__init__()
        warnings.warn(
            "ModelRateLimitingCheck is deprecated and does nothing. router-core enforces the deployment rate limits "
            "when router_settings.optional_pre_call_checks lists enforce_model_rate_limits.",
            DeprecationWarning,
            stacklevel=2,
        )
