# What this does?
## Checks if key is allowed to use the cache controls passed in to the completion() call


from collections.abc import Mapping
from typing import Final

from fastapi import HTTPException

from litellm import verbose_logger
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.constants import SEMANTIC_CACHE_POLICY_KEY
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.semantic_cache import SemanticCachePolicy


class _PROXY_CacheControlCheck(CustomLogger):
    # Class variables or attributes
    def __init__(self):
        pass

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: Mapping[str, object],
        call_type: str,
    ) -> None:
        try:
            verbose_proxy_logger.debug("Inside Cache Control Check Pre-Call Hook")
            allowed_cache_controls: Final = user_api_key_dict.allowed_cache_controls

            if data.get("cache", None) is None:
                return

            cache_args: Final = data.get("cache", None)
            if isinstance(cache_args, dict):
                # Only None or an empty list means unrestricted; a non-list value is
                # a misconfiguration/invalid permission type and must fail closed.
                if allowed_cache_controls is not None and not isinstance(allowed_cache_controls, list):
                    verbose_logger.error(
                        "litellm.proxy.hooks.cache_control_check.py::async_pre_call_hook(): "
                        "Invalid allowed_cache_controls type: %s",
                        type(allowed_cache_controls).__name__,
                    )
                    raise HTTPException(
                        status_code=500,
                        detail={"error": "Cache control permission check failed."},
                    )
                for k, v in cache_args.items():
                    if k == SEMANTIC_CACHE_POLICY_KEY and isinstance(v, SemanticCachePolicy):
                        continue
                    if (
                        (allowed_cache_controls is not None)
                        and (isinstance(allowed_cache_controls, list))
                        and (
                            len(allowed_cache_controls) > 0
                        )  # assume empty list to be nullable - https://github.com/prisma/prisma/issues/847#issuecomment-546895663
                        and k not in allowed_cache_controls
                    ):
                        raise HTTPException(
                            status_code=403,
                            detail=f"Not allowed to set {k} as a cache control. Contact admin to change permissions.",
                        )
            else:  # invalid cache
                return

        except HTTPException as e:
            raise e
        except Exception as e:
            verbose_logger.exception(
                "litellm.proxy.hooks.cache_control_check.py::async_pre_call_hook(): Exception occured - %s", e
            )
            # Fail closed on unexpected errors so malformed cache payloads or internal
            # failures cannot silently bypass allowed_cache_controls restrictions.
            raise HTTPException(
                status_code=500,
                detail={"error": "Cache control permission check failed."},
            ) from e


PROXY_CacheControlCheck: Final = _PROXY_CacheControlCheck
