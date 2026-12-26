"""Logs a forwarded request that names a model outside its caller's model list. It never changes the request's outcome."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Final

from litellm._logging import verbose_proxy_logger
from litellm.constants import EMPTY_MAPPING
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.auth.requested_model import LoggedModel, SentModels, logged_models
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.types.proxy.auth.user_api_key_auth import is_own_jwt_session_key

_MAX_LOGGED_ROUTE_LENGTH: Final = 256
_RUNNING: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: asyncio keeps only weak references to tasks


def log_models_outside_list(
    route: str,
    body: object,
    caller: UserAPIKeyAuth,
    may_call: Callable[[str], Awaitable[bool]],
    sent_models: SentModels = logged_models,
) -> None:
    """Checks the models ``body`` names in a background task, so the request does not wait for it."""
    try:
        models: Final = sent_models(route, as_str_mapping(body) or EMPTY_MAPPING)
        if not models:
            return
        task: Final = asyncio.create_task(_log_models_outside_list(route, models, caller, may_call))
        _RUNNING.add(task)
        task.add_done_callback(_RUNNING.discard)
    except Exception as e:  # noqa: BLE001  # a log must never fail the request it describes
        _log_failure(e)


async def _log_models_outside_list(
    route: str, models: tuple[LoggedModel, ...], caller: UserAPIKeyAuth, may_call: Callable[[str], Awaitable[bool]]
) -> None:
    try:
        allowed: Final = tuple([await _is_listed(model, may_call) for model in models])
        outside: Final = tuple(model.name for model, is_allowed in zip(models, allowed, strict=True) if not is_allowed)
        if not outside:
            return
        verbose_proxy_logger.warning(
            "A pass-through request names a model outside the caller's model list; it was forwarded. "
            "route=%s models=%s key_alias=%s key_hash=%s team_id=%s",
            json.dumps(route[:_MAX_LOGGED_ROUTE_LENGTH]),
            json.dumps(outside),
            json.dumps(caller.key_alias),
            json.dumps(_logged_key(caller)),
            json.dumps(caller.team_id),
        )
    except Exception as e:  # noqa: BLE001  # a log must never fail the request it describes
        _log_failure(e)


async def _is_listed(model: LoggedModel, may_call: Callable[[str], Awaitable[bool]]) -> bool:
    """Operators list a provider's model with or without the provider's prefix."""
    return await may_call(model.name) or await may_call(f"{model.provider}/{model.name}")


def _logged_key(caller: UserAPIKeyAuth) -> str | None:
    """The spend logs' name for the caller where that is known to hold no credential, otherwise a hash of it."""
    key: Final = LiteLLMProxyRequestSetup.get_logged_api_key(caller)
    if key is None:
        return None
    holds_no_credential: Final = not caller.authenticated_by_custom_auth and (
        caller.via_virtual_key or caller.via_oauth2_introspection or is_own_jwt_session_key(key, caller.user_id)
    )
    return key if holds_no_credential else hash_token(key)


def _log_failure(error: Exception) -> None:
    verbose_proxy_logger.debug("Could not check a pass-through request's models: %s", type(error).__name__)
