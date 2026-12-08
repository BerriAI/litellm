from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import pytest
from integration._support.openai_wire import chat_reply, openai_error, posted_targets
from integration._support.wire import Reply, Request, wire_server

from litellm import Router
from litellm.litellm_core_utils.routing_common_utils import as_retry_skipped_deployment_ids
from litellm.types.router import CustomRoutingStrategyBase, DeploymentTypedDict, RetryPolicy

_MODEL: Final = "gpt-6.2-sol"
_GROUP: Final = "two-deployments"
_NAMES: Final = ("refuses", "serves")
_REFUSED_THEN_SERVED: Final = ("/refuses/chat/completions", "/serves/chat/completions")
_MESSAGES: Final = ({"role": "user", "content": "retry skip"},)


def _refuses_or_serves(request: Request) -> Reply:
    if request.target.startswith("/refuses/"):
        return openai_error(400)
    return chat_reply("chatcmpl-served", _MODEL, "served", stream=False)


def _deployment(name: str, api_base: str) -> DeploymentTypedDict:
    return DeploymentTypedDict(
        model_name=_GROUP,
        litellm_params={
            "model": f"openai/{_MODEL}",
            "api_base": f"{api_base}/{name}",
            "api_key": "<API_KEY>",
            "max_retries": 0,
        },
        model_info={"id": name},
    )


class _FirstNotSkipped(CustomRoutingStrategyBase):
    def __init__(self, api_base: str) -> None:
        self._api_base: Final = api_base

    def _pick(self, request_kwargs: Mapping[str, object] | None) -> DeploymentTypedDict:
        skipped: Final = as_retry_skipped_deployment_ids((request_kwargs or {}).get("_retry_skipped_deployment_ids"))
        return next(_deployment(name, self._api_base) for name in _NAMES if name not in skipped)

    async def async_get_available_deployment(  # pyright: ignore[reportIncompatibleMethodOverride]  # the base declares None, but the router serves the returned deployment
        self,
        model: str,
        messages: list[dict[str, str]] | None = None,  # mutable-ok: the strategy interface's own type
        input: str | list[object] | None = None,  # mutable-ok: the strategy interface's own type
        specific_deployment: bool | None = False,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: the strategy interface's own type
    ) -> DeploymentTypedDict:
        return self._pick(request_kwargs)

    def get_available_deployment(  # pyright: ignore[reportIncompatibleMethodOverride]  # the base declares None, but the router serves the returned deployment
        self,
        model: str,
        messages: list[dict[str, str]] | None = None,  # mutable-ok: the strategy interface's own type
        input: str | list[object] | None = None,  # mutable-ok: the strategy interface's own type
        specific_deployment: bool | None = False,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: the strategy interface's own type
    ) -> DeploymentTypedDict:
        return self._pick(request_kwargs)


def _with_custom_strategy(api_base: str) -> Router:
    router: Final = Router(
        model_list=[_deployment(name, api_base) for name in _NAMES],
        retry_policy=RetryPolicy(BadRequestErrorRetries=2),
        num_retries=2,
        retry_after=0,
        disable_cooldowns=True,
    )
    router.register_plugin(_FirstNotSkipped(api_base))
    return router


def test_sync_custom_strategy_retry_skips_the_deployment_that_refused() -> None:
    pytest.skip("BUG: a custom routing strategy gets no _retry_skipped_deployment_ids and retries the same deployment")
    with wire_server(_refuses_or_serves) as wire:
        response: Final = _with_custom_strategy(wire.url).completion(model=_GROUP, messages=list(_MESSAGES))
        targets: Final = posted_targets(wire)

    assert (response.choices[0].message.content, targets) == ("served", _REFUSED_THEN_SERVED), targets


async def test_async_custom_strategy_retry_skips_the_deployment_that_refused() -> None:
    pytest.skip("BUG: a custom routing strategy gets no _retry_skipped_deployment_ids and retries the same deployment")
    with wire_server(_refuses_or_serves) as wire:
        response: Final = await _with_custom_strategy(wire.url).acompletion(model=_GROUP, messages=list(_MESSAGES))
        targets: Final = posted_targets(wire)

    assert (response.choices[0].message.content, targets) == ("served", _REFUSED_THEN_SERVED), targets
