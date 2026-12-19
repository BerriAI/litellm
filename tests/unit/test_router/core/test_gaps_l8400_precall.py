"""
Gaps in the routing-strategy pre-call checks and the Responses-websocket turn admission of ``PythonCore``
(router_python_core.py ``routing_strategy_pre_call_checks``, ``async_routing_strategy_pre_call_checks``,
``async_admit_deployment_turn``). A ``CustomLogger`` on the host's ``callbacks`` list (``litellm.callbacks``)
takes part in those checks through ``pre_call_check`` / ``async_pre_call_check``.
"""

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.router_core import RouterCore
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_usage import CounterIncrement, RouterUsageStore, UsageCounter
from litellm.router_utils.pre_call_checks.io_token_rate_limit_check import async_admit_io_token_turn
from tests.unit.test_router.core.endpoints_helpers import EndpointHost
from tests.unit.test_router.core.retries_health_helpers import MESSAGES, attempt, attempt_sync, cooled_down
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment, rate_limit

MakeCore = Callable[..., RouterCore]


class PreCallGate(CustomLogger):
    """Records the deployment ids its pre-call checks saw and raises ``error`` (when set) from them."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error
        self.seen: Final[list[tuple[str, str]]] = []

    async def async_pre_call_check(self, deployment: dict, parent_otel_span: object) -> dict | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.seen.append(("async", deployment["model_info"]["id"]))
        if self.error is not None:
            raise self.error
        return None

    def pre_call_check(self, deployment: dict) -> dict | None:
        self.seen.append(("sync", deployment["model_info"]["id"]))
        if self.error is not None:
            raise self.error
        return None


def gated(host: ScriptedHost, error: Exception | None = None) -> PreCallGate:
    gate: Final = PreCallGate(error)
    host.lists["callbacks"].append(gate)
    return gate


GROUP: Final = [deployment("g", "a"), deployment("g", "b")]


# --- async pre-call checks ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_rate_limit_from_a_pre_call_check_cools_the_deployment_down_and_is_raised(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    core: Final = make_core(model_list=GROUP, num_retries=0, cooldown_time=33)
    gate: Final = gated(host, rate_limit(message="gate says no"))

    error: Final = await attempt(core)

    assert isinstance(error, litellm.RateLimitError)
    assert str(error) == "litellm.RateLimitError: gate says no"
    assert host.calls == []
    ((kind, checked),) = gate.seen
    assert kind == "async"
    cooled: Final = cooled_down(core, ["a", "b"])
    assert list(cooled) == [checked]
    assert cooled[checked]["cooldown_time"] == 33


class RefusesOneDeployment(PreCallGate):
    def __init__(self, refused_id: str, error: Exception) -> None:
        super().__init__(error)
        self.refused_id: Final = refused_id

    async def async_pre_call_check(self, deployment: dict, parent_otel_span: object) -> dict | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.seen.append(("async", deployment["model_info"]["id"]))
        if deployment["model_info"]["id"] == self.refused_id and self.error is not None:
            raise self.error
        return None


async def _itpm_turn_refusal(used: int) -> litellm.RateLimitError:
    usage: Final = RouterUsageStore(connect(None).router_usage())
    usage.increment_local(
        CounterIncrement(UsageCounter("global_router", "t", "openai/gpt-5-mini", "12-34", "itpm"), used, 60)
    )
    limited: Final = {"litellm_params": {"model": "openai/gpt-5-mini", "itpm": 100}, "model_info": {"id": "t"}}
    with pytest.raises(litellm.RateLimitError) as refusal:
        await async_admit_io_token_turn(
            usage, limited, datetime(2026, 1, 1, 12, 34, tzinfo=timezone.utc), {"input": "ocean tides " * 100}
        )
    return refusal.value


@pytest.mark.asyncio
@pytest.mark.parametrize(("used", "cooled"), [(99, []), (100, ["a"])])
async def test_only_a_deployment_at_its_itpm_limit_cools_down_when_it_refuses_a_turn(
    make_core: MakeCore, host: ScriptedHost, used: int, cooled: list[str]
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a", order=1), deployment("g", "b", order=2)],
        num_retries=2,
        cooldown_time=33,
    )
    gate: Final = RefusesOneDeployment("a", await _itpm_turn_refusal(used))
    host.lists["callbacks"].append(gate)

    await attempt(core)

    assert gate.seen == [("async", "a"), ("async", "b")]
    assert host.deployments_called("acompletion") == ["b"]
    assert list(cooled_down(core, ["a", "b"])) == cooled


@pytest.mark.asyncio
async def test_any_other_error_from_a_pre_call_check_is_raised_without_a_cooldown(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    core: Final = make_core(model_list=GROUP, num_retries=0, cooldown_time=33)
    gate: Final = gated(host, ValueError("gate broke"))

    error: Final = await attempt(core)

    assert type(error) is ValueError
    assert str(error) == "gate broke"
    assert host.calls == []
    assert len(gate.seen) == 1
    assert cooled_down(core, ["a", "b"]) == {}


@pytest.mark.asyncio
async def test_a_passing_pre_call_check_sees_the_deployment_that_is_then_called(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    core: Final = make_core(model_list=GROUP, num_retries=0)
    gate: Final = gated(host)

    await attempt(core)

    assert gate.seen == [("async", host.deployments_called("acompletion")[0])]


def test_a_rate_limit_from_a_sync_pre_call_check_is_raised_without_a_cooldown(
    make_core: MakeCore, host: ScriptedHost
) -> None:
    """Oddity: the sync twin raises the gate's error but, unlike the async path, sets no cooldown."""
    core: Final = make_core(model_list=GROUP, num_retries=0, cooldown_time=33)
    gate: Final = gated(host, rate_limit(message="gate says no"))

    error: Final = attempt_sync(core)

    assert isinstance(error, litellm.RateLimitError)
    assert host.calls == []
    assert [kind for kind, _ in gate.seen] == ["sync"]
    assert cooled_down(core, ["a", "b"]) == {}


def _pool(make_core: MakeCore, **arguments: object) -> RouterCore:  # kwargs-ok: the router's constructor arguments
    """Routing group ``pool`` over two members of one deployment each. ``first`` takes every pick while it is not
    cooling down."""
    return make_core(
        model_list=[deployment("first", "first", weight=1), deployment("second", "second", weight=0)],
        routing_groups=[{"group_name": "pool", "models": ["first", "second"], "routing_strategy": "simple-shuffle"}],
        **arguments,
    )


REQUESTS: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "acompletion": {"messages": MESSAGES},
        "aresponses": {"input": "hi"},
        "aanthropic_messages": {"messages": MESSAGES, "max_tokens": 16},
        "aembedding": {"input": ["hi"]},
        "atext_completion": {"prompt": "hi"},
        "aimage_generation": {"prompt": "hi"},
        "aspeech": {"input": "hi", "voice": "alloy"},
        "atranscription": {"file": b"audio"},
        "aadapter_completion": {"adapter_id": "noop", "messages": MESSAGES},
        "avector_store_create": {"name": "store"},
        "acreate_file": {"file": b"data", "purpose": "assistants"},
        "acreate_batch": {"input_file_id": "f", "endpoint": "/v1/chat/completions", "completion_window": "24h"},
        "acancel_batch": {"batch_id": "b1"},
    }
)


def _request(endpoint: str, model: str) -> Mapping[str, object]:
    return {"model": model, **REQUESTS[endpoint]}


class TestRoutingGroupMemberRefusedBeforeItsCall:
    """A pre-call rate limit on a routing group member that has no sibling of its own cools it down when the request
    named the group, so selection moves to the group's other member. A member named directly, and a group of one
    deployment, have nothing to move to and keep the single-deployment exemption."""

    @pytest.fixture
    def host(self) -> EndpointHost:
        return EndpointHost()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", sorted(REQUESTS))
    async def test_the_refused_member_cools_down(self, make_core: MakeCore, host: EndpointHost, endpoint: str) -> None:
        """A file create checks the attempt's one pick, the same as the other endpoints, before it fans out."""
        core: Final = _pool(make_core, num_retries=0)
        _ = gated(host, rate_limit(message="past its limit"))

        with pytest.raises(litellm.RateLimitError, match="past its limit"):
            await core.call(endpoint, _request(endpoint, "pool"))

        assert list(cooled_down(core, ["first", "second"])) == ["first"]

    @pytest.mark.asyncio
    async def test_the_retry_is_served_by_the_other_member(self, make_core: MakeCore, host: EndpointHost) -> None:
        core: Final = _pool(make_core, num_retries=1)
        gate: Final = RefusesOneDeployment("first", rate_limit(message="past its limit"))
        host.lists["callbacks"].append(gate)

        response: Final = await attempt(core, "pool")

        assert not isinstance(response, Exception), response
        assert gate.seen == [("async", "first"), ("async", "second")]
        assert host.deployments_called("acompletion") == ["second"]
        assert list(cooled_down(core, ["first", "second"])) == ["first"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", sorted(REQUESTS))
    async def test_a_member_named_directly_keeps_the_exemption(
        self, make_core: MakeCore, host: EndpointHost, endpoint: str
    ) -> None:
        core: Final = _pool(make_core, num_retries=0)
        _ = gated(host, rate_limit(message="past its limit"))

        with pytest.raises(litellm.RateLimitError, match="past its limit"):
            await core.call(endpoint, _request(endpoint, "first"))

        assert cooled_down(core, ["first", "second"]) == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", sorted(REQUESTS))
    async def test_a_group_of_one_deployment_keeps_the_exemption(
        self, make_core: MakeCore, host: EndpointHost, endpoint: str
    ) -> None:
        core: Final = make_core(model_list=[deployment("solo", "solo")], num_retries=0)
        _ = gated(host, rate_limit(message="past its limit"))

        with pytest.raises(litellm.RateLimitError, match="past its limit"):
            await core.call(endpoint, _request(endpoint, "solo"))

        assert cooled_down(core, ["solo"]) == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("endpoint", sorted(REQUESTS))
    async def test_a_routing_group_of_one_deployment_listed_twice_keeps_the_exemption(
        self, make_core: MakeCore, host: EndpointHost, endpoint: str
    ) -> None:
        core: Final = make_core(
            model_list=[deployment("first", "first")],
            routing_groups=[{"group_name": "pool", "models": ["first", "first"], "routing_strategy": "simple-shuffle"}],
            num_retries=0,
        )
        _ = gated(host, rate_limit(message="past its limit"))

        with pytest.raises(litellm.RateLimitError, match="past its limit"):
            await core.call(endpoint, _request(endpoint, "pool"))

        assert cooled_down(core, ["first"]) == {}


# --- Responses websocket turn admission ----------------------------------------------------------


class TestResponsesWebsocketTurnAdmission:
    """The core hands the websocket handler a ``turn_admission`` callable that re-runs the deployment's
    admission (budget limiter, routing strategy, pre-call checks) before every later turn."""

    @pytest.fixture
    def host(self) -> EndpointHost:
        return EndpointHost()

    @staticmethod
    async def open_socket(
        core: RouterCore, host: EndpointHost, model: str = "g"
    ) -> Callable[[Mapping[str, object]], object]:
        await core.call("_aresponses_websocket", {"model": model})
        (call,) = host.calls_to("_aresponses_websocket")
        admission: Final = call.kwargs["turn_admission"]
        assert callable(admission)
        return admission

    @pytest.mark.asyncio
    async def test_simple_shuffle_admits_every_turn_and_runs_the_pre_call_checks(
        self, make_core: MakeCore, host: EndpointHost
    ) -> None:
        core: Final = make_core(model_list=[deployment("g", "a", rpm=1)])
        gate: Final = gated(host)
        admit: Final = await self.open_socket(core, host)

        admitted: Final = [dict(await admit({})) for _ in range(3)]  # pyright: ignore[reportGeneralTypeIssues]

        assert admitted == [{}, {}, {}]
        assert gate.seen == [("async", "a")] * 4  # the socket opening, then each turn

    @pytest.mark.asyncio
    async def test_a_rate_limit_from_a_pre_call_check_refuses_the_turn(
        self, make_core: MakeCore, host: EndpointHost
    ) -> None:
        core: Final = make_core(model_list=[deployment("g", "a")])
        gate: Final = gated(host)
        admit: Final = await self.open_socket(core, host)
        gate.error = rate_limit(message="turn refused")

        with pytest.raises(litellm.RateLimitError, match="turn refused"):
            await admit({})  # pyright: ignore[reportGeneralTypeIssues]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("opened_on", "cooled"), [("pool", ["first"]), ("first", [])], ids=["the-group", "the-member-by-name"]
    )
    async def test_a_refused_turn_cools_a_routing_group_member_only_when_the_socket_named_the_group(
        self, make_core: MakeCore, host: EndpointHost, opened_on: str, cooled: list[str]
    ) -> None:
        core: Final = _pool(make_core)
        gate: Final = gated(host)
        admit: Final = await self.open_socket(core, host, opened_on)
        gate.error = rate_limit(message="turn refused")

        with pytest.raises(litellm.RateLimitError, match="turn refused"):
            await admit({})  # pyright: ignore[reportGeneralTypeIssues]

        assert gate.seen == [("async", "first")] * 2
        assert list(cooled_down(core, ["first", "second"])) == cooled

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_list", "members"),
        [
            ([deployment("first", "first")], ["first", "first"]),
            (
                [
                    deployment("first", "first"),
                    deployment("batches", "batches", model="azure/batches", model_info={"mode": "batch"}),
                ],
                ["first", "batches"],
            ),
        ],
        ids=["one-deployment-listed-twice", "a-sibling-serving-only-batches"],
    )
    async def test_a_refused_turn_keeps_the_exemption_when_no_other_deployment_of_the_group_can_take_it(
        self, make_core: MakeCore, host: EndpointHost, model_list: list[dict[str, object]], members: list[str]
    ) -> None:
        core: Final = make_core(
            model_list=model_list,
            routing_groups=[{"group_name": "pool", "models": members, "routing_strategy": "simple-shuffle"}],
        )
        gate: Final = gated(host)
        admit: Final = await self.open_socket(core, host, "pool")
        gate.error = rate_limit(message="turn refused")

        with pytest.raises(litellm.RateLimitError, match="turn refused"):
            await admit({})  # pyright: ignore[reportGeneralTypeIssues]

        assert gate.seen == [("async", "first")] * 2
        assert cooled_down(core, ["first", "batches"]) == {}

    @pytest.mark.asyncio
    async def test_usage_based_routing_admits_turns_until_the_deployment_rpm_is_used_up(
        self, make_core: MakeCore, host: EndpointHost, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Opening the socket already counts two requests (its pre-call check and its success), so an
        rpm of 5 leaves room for three turns."""
        minute: Final = datetime(2026, 1, 1, 12, 0, 30, tzinfo=timezone.utc)
        monkeypatch.setattr("litellm.router_strategy.lowest_tpm_rpm_v2.get_utc_datetime", lambda: minute)
        core: Final = make_core(model_list=[deployment("g", "a", rpm=5)], routing_strategy="usage-based-routing-v2")
        admit: Final = await self.open_socket(core, host)

        admitted: Final = [dict(await admit({})) for _ in range(3)]  # pyright: ignore[reportGeneralTypeIssues]
        with pytest.raises(litellm.RateLimitError) as refused:
            await admit({})  # pyright: ignore[reportGeneralTypeIssues]

        assert admitted == [{}, {}, {}]
        assert str(refused.value).startswith(
            "litellm.RateLimitError: No deployments available for selected model. Passed model=g. Deployments="
        )
