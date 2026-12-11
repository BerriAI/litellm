from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final

from integration._support.openai_wire import chat_reply, openai_error, posted_targets
from integration._support.wire import Reply, Request, Wire, wire_server

from litellm import Router
from litellm.litellm_core_utils.routing_common_utils import as_retry_skipped_deployment_ids
from litellm.types.router import CustomRoutingStrategyBase, DeploymentTypedDict, RetryPolicy

_MODEL: Final = "gpt-6.2-sol"
_GROUP: Final = "two-deployments"
_NAMES: Final = ("refuses", "serves")
_REFUSED_THEN_SERVED: Final = (("/refuses/chat/completions", frozenset()), ("/serves/chat/completions", frozenset()))
_MESSAGES: Final = ({"role": "user", "content": "retry skip"},)


def _refuses_or_serves(request: Request) -> Reply:
    if request.target.startswith("/refuses/"):
        return openai_error(400)
    return chat_reply("chatcmpl-served", _MODEL, "served", stream=False)


def _posted_with_private_keys(wire: Wire) -> tuple[tuple[str, frozenset[str]], ...]:
    return tuple(
        (request.target, frozenset(key for key in json.loads(request.body) if key.startswith("_")))
        for request in wire.drain()
        if request.method == "POST"
    )


def _deployment(name: str, api_base: str, order: int | None = None) -> DeploymentTypedDict:
    return DeploymentTypedDict(
        model_name=_GROUP,
        litellm_params={
            "model": f"openai/{_MODEL}",
            "api_base": f"{api_base}/{name}",
            "api_key": "<API_KEY>",
            "max_retries": 0,
            "order": order,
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
    with wire_server(_refuses_or_serves) as wire:
        response: Final = _with_custom_strategy(wire.url).completion(model=_GROUP, messages=list(_MESSAGES))
        posted: Final = _posted_with_private_keys(wire)

    assert (response.choices[0].message.content, posted) == ("served", _REFUSED_THEN_SERVED), posted


async def test_async_custom_strategy_retry_skips_the_deployment_that_refused() -> None:
    with wire_server(_refuses_or_serves) as wire:
        response: Final = await _with_custom_strategy(wire.url).acompletion(model=_GROUP, messages=list(_MESSAGES))
        posted: Final = _posted_with_private_keys(wire)

    assert (response.choices[0].message.content, posted) == ("served", _REFUSED_THEN_SERVED), posted


_ORDERS: Final = (("first", 1), ("second", 2))


def _first_fails(request: Request) -> Reply:
    if request.target.startswith("/first/"):
        return openai_error(500)
    return chat_reply("chatcmpl-second", _MODEL, "second", stream=False)


class _AtTargetOrder(CustomRoutingStrategyBase):
    def __init__(self, api_base: str) -> None:
        self._api_base: Final = api_base

    async def async_get_available_deployment(  # pyright: ignore[reportIncompatibleMethodOverride]  # the base declares None, but the router serves the returned deployment
        self,
        model: str,
        messages: list[dict[str, str]] | None = None,  # mutable-ok: the strategy interface's own type
        input: str | list[object] | None = None,  # mutable-ok: the strategy interface's own type
        specific_deployment: bool | None = False,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: the strategy interface's own type
    ) -> DeploymentTypedDict:
        target: Final = (request_kwargs or {}).get("_target_order", 1)
        return next(_deployment(name, self._api_base, order) for name, order in _ORDERS if order == target)


async def test_custom_strategy_reads_the_order_a_fallback_targets() -> None:
    with wire_server(_first_fails) as wire:
        router: Final = Router(
            model_list=[_deployment(name, wire.url, order) for name, order in _ORDERS],
            num_retries=0,
            disable_cooldowns=True,
        )
        router.register_plugin(_AtTargetOrder(wire.url))
        response: Final = await router.acompletion(model=_GROUP, messages=list(_MESSAGES))
        targets: Final = posted_targets(wire)

    assert (response.choices[0].message.content, targets) == (
        "second",
        ("/first/chat/completions", "/second/chat/completions"),
    ), targets
