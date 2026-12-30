import asyncio
import contextlib
import time
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.redis.stores.connection import connect
from litellm.redis.stores.router_cooldowns import CooldownCacheValue, RouterCooldownStore
from litellm.router_utils.cooldown_cache import PROBE_HOLD, CooldownCache, ProbeClaims, half_open_id


@pytest.mark.parametrize("message", ("Short error", "Rate limit " + "secret" * 100))
@pytest.mark.parametrize("ttl", (None, 5.5, 30.0))
def test_cooldown_masks_exception_and_preserves_status_timestamp_and_ttl(message: str, ttl: float | None) -> None:
    now: Final = time.time()
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0, clock=lambda: now)
    cache.add_deployment_to_cooldown("dep", Exception(message), 429, ttl)
    expected_ttl: Final = 60.0 if ttl is None else ttl
    expected_message: Final = message if len(message) <= 50 else message[:50] + "*" * (len(message) - 50)
    assert cache.get_active_cooldowns(["dep"], None) == [
        (
            "dep",
            {
                "exception_received": expected_message,
                "status_code": "429",
                "timestamp": now,
                "cooldown_time": expected_ttl,
            },
        )
    ]


@pytest.mark.asyncio
async def test_sync_and_async_router_cooldown_surfaces_share_active_state() -> None:
    now: Final = time.time()
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0, clock=lambda: now)
    cache.add_deployment_to_cooldown("dep", Exception("unavailable"), 503, 30.0)
    expected: Final = [
        ("dep", {"exception_received": "unavailable", "status_code": "503", "timestamp": now, "cooldown_time": 30.0})
    ]
    assert cache.get_active_cooldowns(["absent", "dep"], None) == expected
    assert await cache.async_get_active_cooldowns(["absent", "dep"], None) == expected
    assert cache.get_min_cooldown(["dep"], None) == 30.0
    assert cache.get_min_cooldown(["absent"], None) == 60.0


def test_cooling_a_deployment_again_keeps_it_out_past_the_first_deadline() -> None:
    store: Final = RouterCooldownStore(connect(None).router_cooldowns())
    cache: Final = CooldownCache(store, default_cooldown_time=60.0)
    cache.add_deployment_to_cooldown("dep", Exception("first"), 429, 0.2)
    cache.add_deployment_to_cooldown("dep", Exception("second"), 429, 60.0)

    time.sleep(0.4)

    assert [
        (model_id, value["exception_received"]) for model_id, value in cache.get_active_cooldowns(["dep"], None)
    ] == [("dep", "second")]


_COOLDOWN_SECONDS: Final = 60.0


def _probe_router(
    bad: str,
    *,
    bad_delay: float = 0.05,
    alone: bool = False,
    allowed_fails: int | None = None,
    cooldown_time: float = 5,
) -> Router:
    deployments: Final = (
        {
            "model_name": "g",
            "litellm_params": {"model": "openai/m", "mock_response": bad, "mock_delay": bad_delay, "weight": 999},
            "model_info": {"id": "bad"},
        },
        {
            "model_name": "g",
            "litellm_params": {"model": "openai/m", "mock_response": "good", "weight": 1},
            "model_info": {"id": "good"},
        },
    )
    return Router(
        model_list=list(deployments[:1] if alone else deployments),
        num_retries=0,
        cooldown_time=cooldown_time,
        allowed_fails=allowed_fails,
    )


def _end_cooldown_now(
    router: Router, cooldown_time: float = _COOLDOWN_SECONDS, probe_deadline: float = _COOLDOWN_SECONDS
) -> None:
    started: Final = time.time() - cooldown_time
    cache: Final = CooldownCache(
        router.health().cooldowns.cooldown_store, cooldown_time, clock=lambda: started, probe_deadline=probe_deadline
    )
    cache.add_deployment_to_cooldown("bad", Exception("rate limited"), 429, cooldown_time)


async def _served_by(router: Router) -> str:
    try:
        response: Final = await router.acompletion(model="g", messages=[{"role": "user", "content": "hi"}])
    except (litellm.RateLimitError, litellm.InternalServerError) as e:
        if "this is a mock" not in str(e):
            raise
        return "bad"
    return str(response.choices[0].message.content)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownArgumentType]  # a mocked ModelResponse


async def _burst(router: Router, size: int) -> list[str]:
    return list(await asyncio.gather(*(_served_by(router) for _ in range(size))))


@pytest.mark.asyncio
async def test_a_burst_after_a_cooldown_ends_reaches_the_deployment_once() -> None:
    router: Final = _probe_router("litellm.RateLimitError")
    _end_cooldown_now(router)

    served: Final = await _burst(router, 20)
    cooling: Final = await router.health().cooldowns.async_get_active_cooldowns(["bad"], None)

    assert served.count("bad") == 1
    assert [(model_id, value["status_code"]) for model_id, value in cooling] == [("bad", "429")]


@pytest.mark.asyncio
async def test_every_cooldown_the_router_sets_ends_in_one_probe() -> None:
    cooldown_time: Final = 0.3
    router: Final = _probe_router("litellm.RateLimitError", cooldown_time=cooldown_time)
    assert await _served_by(router) == "bad"

    per_readmission: Final[list[int]] = []  # mutable-ok: one count per readmission, in order
    for _ in range(2):
        await asyncio.sleep(cooldown_time + 0.1)
        per_readmission.append((await _burst(router, 20)).count("bad"))

    assert per_readmission == [1, 1]


@pytest.mark.asyncio
async def test_a_served_probe_restores_the_full_share() -> None:
    router: Final = _probe_router("bad")
    _end_cooldown_now(router)

    while_probing: Final = await _burst(router, 10)
    after_probe: Final = await _burst(router, 10)

    assert while_probing.count("bad") == 1
    assert after_probe.count("bad") >= 8


@pytest.mark.asyncio
async def test_a_failed_probe_the_router_does_not_cool_down_lets_the_next_request_probe() -> None:
    router: Final = _probe_router("litellm.InternalServerError", allowed_fails=1000)
    _end_cooldown_now(router)

    served: Final = [await _served_by(router) for _ in range(5)]

    assert served == ["bad"] * 5
    assert await router.health().cooldowns.async_get_active_cooldowns(["bad"], None) == []


@pytest.mark.asyncio
async def test_a_lone_half_open_deployment_takes_every_request() -> None:
    router: Final = _probe_router("bad", alone=True)
    _end_cooldown_now(router)

    assert await _burst(router, 5) == ["bad"] * 5


@pytest.mark.asyncio
async def test_a_half_open_deployment_takes_every_request_while_its_peer_cools_down() -> None:
    router: Final = _probe_router("bad")
    _end_cooldown_now(router)
    router.health().cooldowns.add_deployment_to_cooldown("good", Exception("rate limited"), 429, _COOLDOWN_SECONDS)

    assert await _burst(router, 5) == ["bad"] * 5


@pytest.mark.parametrize(
    ("bad", "good", "settings", "request_fields"),
    (
        pytest.param({}, {"model_info": {"id": "good", "blocked": True}}, {}, {}, id="paused"),
        pytest.param(
            {"tags": ["x"]},
            {"tags": ["y"]},
            {"enable_tag_filtering": True},
            {"metadata": {"tags": ["x"]}},
            id="other-tag",
        ),
        pytest.param(
            {},
            {"model_info": {"id": "good", "max_input_tokens": 5}},
            {"enable_pre_call_checks": True},
            {},
            id="prompt-too-long",
        ),
    ),
)
@pytest.mark.asyncio
async def test_a_request_only_the_probed_deployment_can_serve_is_not_refused(
    bad: dict[str, object], good: dict[str, object], settings: dict[str, bool], request_fields: dict[str, object]
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "g",
                "litellm_params": {"model": "openai/m", "mock_response": "bad", "mock_delay": 0.5, **bad},
                "model_info": {"id": "bad"},
            },
            {
                "model_name": "g",
                "litellm_params": {
                    "model": "openai/m-good",
                    "mock_response": "good",
                    **{key: value for key, value in good.items() if key != "model_info"},
                },
                "model_info": good.get("model_info", {"id": "good"}),
            },
        ],
        num_retries=0,
        **settings,
    )
    _end_cooldown_now(router)

    async def served() -> str:
        response: Final = await router.acompletion(
            model="g", messages=[{"role": "user", "content": "word " * 50}], **request_fields
        )
        return str(response.choices[0].message.content)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownArgumentType]  # a mocked ModelResponse

    assert await asyncio.gather(*(served() for _ in range(3))) == ["bad"] * 3


@pytest.mark.asyncio
async def test_a_first_choice_deployment_under_probe_gives_way_to_the_second_choice() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "g",
                "litellm_params": {"model": "openai/m", "mock_response": name, "mock_delay": 0.2, "order": order},
                "model_info": {"id": name},
            }
            for order, name in ((1, "bad"), (2, "good"))
        ],
        num_retries=0,
    )
    _end_cooldown_now(router)

    assert sorted(await _burst(router, 5)) == ["bad", "good", "good", "good", "good"]


@pytest.mark.parametrize(
    "second_choices", ((), (("later", "openai/m-small", "litellm.ContextWindowExceededError", 0.05, 1, 2),))
)
@pytest.mark.asyncio
async def test_a_prompt_the_peer_refuses_reaches_the_deployment_under_probe(
    second_choices: tuple[tuple[str, str, str, float, int, int], ...],
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "g",
                "litellm_params": {
                    "model": model,
                    "mock_response": reply,
                    "mock_delay": delay,
                    "weight": weight,
                    "order": order,
                },
                "model_info": {"id": name},
            }
            for name, model, reply, delay, weight, order in (
                ("bad", "openai/m", "bad", 1.0, 999, 1),
                ("good", "openai/m-small", "litellm.ContextWindowExceededError", 0.05, 1, 1),
                *second_choices,
            )
        ],
        num_retries=1,
        retry_after=0,
        enable_pre_call_checks=True,
    )
    _end_cooldown_now(router)

    assert await _burst(router, 3) == ["bad"] * 3


@pytest.mark.asyncio
async def test_a_cancelled_probe_hands_its_claim_back() -> None:
    router: Final = _probe_router("bad", bad_delay=0.5)
    _end_cooldown_now(router)
    probe: Final = asyncio.create_task(_served_by(router))
    await asyncio.sleep(0.05)

    during_probe: Final = await _served_by(router)
    _ = probe.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await probe

    assert during_probe == "good"
    assert await _served_by(router) == "bad"


@pytest.mark.asyncio
async def test_a_silent_probe_loses_its_claim_at_its_deadline() -> None:
    deadline: Final = 0.3
    router: Final = _probe_router("bad", bad_delay=1.0)
    _end_cooldown_now(router, deadline, probe_deadline=deadline)
    probe: Final = asyncio.create_task(_served_by(router))
    await asyncio.sleep(0.05)

    before_deadline: Final = await _served_by(router)
    await asyncio.sleep(deadline)
    after_deadline: Final = await _served_by(router)

    assert (before_deadline, after_deadline, await probe) == ("good", "bad", "bad")


def _window_opened_at(opened: float) -> CooldownCacheValue:
    return {"exception_received": "rate limited", "status_code": "429", "timestamp": opened, "cooldown_time": 120.0}


@pytest.mark.asyncio
async def test_two_workers_that_each_wrote_their_own_cooldown_claim_one_probe() -> None:
    shared: Final = RouterCooldownStore(connect(None).router_cooldowns())
    now: Final = time.time()
    windows: Final = (_window_opened_at(now - 1.0), _window_opened_at(now - 0.2))

    seen: Final = [
        await ProbeClaims(shared, lambda: now).gate(["bad", "good"], {half_open_id("bad"): window})
        for window in windows
    ]

    assert seen == [{}, {"bad": {**windows[1], "status_code": PROBE_HOLD}}]


@pytest.mark.asyncio
async def test_a_cooldown_that_ended_after_it_was_read_still_lets_only_one_probe_through() -> None:
    shared: Final = RouterCooldownStore(connect(None).router_cooldowns())
    now: Final = time.time()
    window: Final = _window_opened_at(now - 0.01)
    ended: Final[CooldownCacheValue] = {**window, "timestamp": now - 5.01, "cooldown_time": 5.0}

    seen: Final = [
        await ProbeClaims(shared, lambda: now).gate(["bad", "good"], {"bad": ended, half_open_id("bad"): window})
        for _ in range(2)
    ]

    assert seen == [{}, {"bad": {**window, "status_code": PROBE_HOLD}}]


class _DownRedis(RouterCooldownStore):
    async def async_claim_probe(self, model_id: str, ttl: float) -> int | None:
        raise ConnectionError("redis is down")


@pytest.mark.asyncio
async def test_a_probe_claim_that_errors_routes_as_if_no_cooldown_had_ended() -> None:
    now: Final = time.time()
    window: Final = _window_opened_at(now)

    seen: Final = await ProbeClaims(_DownRedis(connect(None).router_cooldowns()), lambda: now).gate(
        ["bad", "good"], {half_open_id("bad"): window}
    )

    assert seen == {}


class _LeaseRecorder(RouterCooldownStore):
    lease: float | None = None

    async def async_claim_probe(self, model_id: str, ttl: float) -> int | None:
        self.lease = ttl
        return await super().async_claim_probe(model_id, ttl)


@pytest.mark.asyncio
@pytest.mark.parametrize(("cooldown_time", "lease"), ((5.0, 60.0), (300.0, 300.0), (7 * 24 * 60 * 60.0, 600.0)))
async def test_a_probe_claims_lease_follows_the_cooldown_up_to_ten_minutes(cooldown_time: float, lease: float) -> None:
    store: Final = _LeaseRecorder(connect(None).router_cooldowns())
    now: Final = time.time()
    cache: Final = CooldownCache(store, cooldown_time, clock=lambda: now - cooldown_time)
    cache.add_deployment_to_cooldown("bad", RuntimeError("rate limited"), 429, cooldown_time)
    windows: Final = dict(cache.get_active_cooldowns([half_open_id("bad")], None))

    seen: Final = await ProbeClaims(store, lambda: now).gate(["bad", "good"], windows)

    assert (seen, store.lease) == ({}, lease)
