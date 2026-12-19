"""
The ``callback_filters`` host step (``RustCallbackChecks._answer_callback_filters``,
litellm/router_rust/steps/callbacks.py): a pick reads the candidates' deployments back only when a
routing callback filters them, and the kept ids come back in order, once each.
"""

from collections.abc import Mapping
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from starlette.websockets import WebSocket

from litellm.integrations.custom_logger import CustomLogger
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_usage import RouterUsageStore
from litellm.router_rust.steps.callbacks import OptionalChecks, filtered_ids, filters_deployments
from litellm.router_utils.pre_call_checks.model_rate_limit_check import ModelRateLimitingCheck
from tests.unit.test_router.core.endpoints_helpers import EndpointHost, patch_direct_endpoints
from tests.unit.test_router.core.registry_helpers import MakeCore
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment

GROUP: Final = [deployment("g", "a"), deployment("g", "b"), deployment("g", "c")]


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> EndpointHost:
    endpoint_host: Final = EndpointHost()
    patch_direct_endpoints(monkeypatch, endpoint_host)
    return endpoint_host


_CLIENT_SOCKET: Final = WebSocket({"type": "websocket"}, AsyncMock(), AsyncMock())


class Narrow(CustomLogger):
    """Keeps the deployments other than ``dropped``."""

    def __init__(self, dropped: str) -> None:
        super().__init__()
        self.dropped = dropped

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: object,
        request_kwargs: object = None,
        parent_otel_span: object = None,
    ) -> list:
        return [d for d in healthy_deployments if d["model_info"]["id"] != self.dropped]


class Observer(CustomLogger):
    """A callback that does not override ``async_filter_deployments``."""


def _entry(deployment_id: object) -> Mapping[str, object]:
    return {"model_info": {"id": deployment_id}}


def test_filtered_ids_keep_the_filter_order_once_each_among_the_candidates() -> None:
    remaining: Final = [_entry("c"), _entry("x"), _entry("a"), _entry("c"), _entry(7), {"model_info": None}, "junk"]

    assert filtered_ids(remaining, ["a", "b", "c"]) == ["c", "a"]


def test_only_an_overriding_filter_counts_as_a_filter() -> None:
    assert filters_deployments(Narrow(dropped="a"))
    assert not filters_deployments(Observer())
    assert not filters_deployments(object())


@pytest.mark.asyncio
async def test_a_pick_without_filters_reads_no_deployment_back(
    make_core: MakeCore, host: ScriptedHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    host.lists["callbacks"].append(Observer())
    core: Final = make_core(model_list=list(GROUP))

    def refuse(_self: object, _ids: object) -> list[dict[str, object]]:  # mutable-ok: the patched signature
        raise AssertionError("no filter runs, so no deployment is read back")

    monkeypatch.setattr(type(core), "_records_of", refuse)

    picked: Final = {(await core.select("g"))["model_info"]["id"] for _ in range(30)}  # pyright: ignore[reportIndexIssue]

    assert picked == {"a", "b", "c"}


@pytest.mark.asyncio
async def test_a_pick_with_a_filter_reads_the_candidates_and_honours_it(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.lists["callbacks"].append(Narrow(dropped="b"))
    core: Final = make_core(model_list=list(GROUP))

    picked: Final = {(await core.select("g"))["model_info"]["id"] for _ in range(30)}  # pyright: ignore[reportIndexIssue]

    assert picked == {"a", "c"}


def _rate_limit_check() -> ModelRateLimitingCheck:
    return ModelRateLimitingCheck(usage=RouterUsageStore(connect(None).router_usage()))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_kwargs", "filters"),
    [
        ({"messages": []}, False),
        ({"first_message": "{}"}, False),
        ({"websocket": "x", "first_message": "{}"}, False),
        ({"websocket": _CLIENT_SOCKET}, False),
        ({"websocket": _CLIENT_SOCKET, "first_message": "{}"}, True),
        ({"websocket": _CLIENT_SOCKET, "first_message": "{}", "previous_response_id": "resp_1"}, False),
    ],
)
async def test_the_model_rate_limit_check_filters_only_a_new_socket_turn(
    make_core: MakeCore, host: ScriptedHost, request_kwargs: Mapping[str, object], filters: bool
) -> None:
    host.lists["callbacks"].append(_rate_limit_check())
    checks: Final[OptionalChecks] = make_core(model_list=list(GROUP)).__dict__["_checks"]  # pyright: ignore[reportAny]  # RustCore's own attribute

    assert checks.has_filters(request_kwargs) is filters


@pytest.mark.asyncio
async def test_a_plain_request_still_runs_a_filter_beside_the_model_rate_limit_check(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    host.lists["callbacks"].extend((_rate_limit_check(), Narrow(dropped="b")))
    core: Final = make_core(model_list=list(GROUP))

    picked: Final = {(await core.select("g", {"messages": []}))["model_info"]["id"] for _ in range(30)}  # pyright: ignore[reportIndexIssue]

    assert picked == {"a", "c"}


class Refuse(CustomLogger):
    """Refuses every group it filters, as a capacity limit would."""

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: object,
        request_kwargs: object = None,
        parent_otel_span: object = None,
    ) -> list:
        raise HTTPException(429, "capacity_limit", headers={"Retry-After": "7"})


@pytest.mark.asyncio
async def test_a_pass_through_raises_a_filter_refusal_instead_of_serving_the_group_name(
    make_core: MakeCore, host: EndpointHost
) -> None:
    host.lists["callbacks"].append(Refuse())
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0)

    with pytest.raises(HTTPException) as raised:
        await core.allm_passthrough_route(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # an endpoint
            model="g",
            method="POST",
            endpoint="chat/completions",
            json={"model": "g", "messages": [{"role": "user", "content": "test"}]},
            stream=False,
            request_query_params={},
            request_headers={},
        )

    assert raised.value.status_code == 429
    assert raised.value.headers == {"Retry-After": "7"}
    assert host.calls_to("allm_passthrough_route") == []


@pytest.mark.asyncio
async def test_a_pass_through_to_an_unknown_model_still_calls_the_handler(
    make_core: MakeCore, host: EndpointHost
) -> None:
    host.lists["callbacks"].append(Refuse())
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0)
    host.answer("nope", HTTPException(400, "no provider"))

    with pytest.raises(HTTPException) as raised:
        await core.allm_passthrough_route(  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # an endpoint
            model="nope", method="GET", endpoint="/models"
        )

    assert raised.value.status_code == 400
    assert [call.model for call in host.calls_to("allm_passthrough_route")] == ["nope"]
