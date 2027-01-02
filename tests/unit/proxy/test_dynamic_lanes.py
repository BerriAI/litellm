import asyncio
from typing import Final
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Request

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.dynamic_lanes import LanePool, lane_routes


@pytest.mark.parametrize(
    "bad",
    [
        {"writer_fence": 1},
        {"backend": "local", "required_replicas": 1},
        {"backend": "local", "writer_fence": True},
        {"backend": "other"},
        {"required_replicas": True},
        {"required_replicas": -1},
        {"levels": {"premium": 0}},
        {"weights": {"team": "missing"}},
        {"default_weight": "unknown"},
        {"slots": True},
        {"slots": 0},
        {"slots": 257},
        {"models": []},
        {"models": ["a", "a"]},
        {"weights": {"x": False}},
        {"weights": {"x": 101}},
        {"group_by": "body"},
        {"wait_seconds": 0},
        {"max_waiting": 0},
        {"max_waiting_per_caller": 0},
        {"slot": 1},
    ],
)
def test_reject_invalid_pool(bad):
    with pytest.raises(ValueError, match=r"validation error|must be unique"):
        lane_routes([{"name": "shared", "models": ["a"], "slots": 4, **bad}])


def test_reject_conflicting_pools():
    pool: Final = {"name": "shared", "models": ["a", "b"], "slots": 2}
    for override in ({"models": ["c"]}, {"name": "other"}):
        with pytest.raises(ValueError, match="must be unique"):
            lane_routes([pool, {**pool, **override}])


def test_aliases_share_capacity_and_other_models_bypass():
    assert not lane_routes(None)
    routes: Final = lane_routes([{"name": "shared", "models": ["a", "b"], "slots": 4}])
    assert routes["a"] is routes["b"]
    assert "c" not in routes


@pytest.mark.parametrize(("group", "expected"), [("key", 2), ("user", 3), ("team", 4)])
def test_authenticated_group_and_weight(group, expected):
    pool: Final = LanePool(
        name="shared", models=["a"], slots=4, group_by=group, weights={"alias": 2, "owner": 3, "org": 4}
    )
    first: Final = UserAPIKeyAuth(api_key="first", key_alias="alias", user_id="owner", team_id="org")
    second: Final = UserAPIKeyAuth(api_key="second", key_alias="alias", user_id="owner", team_id="org")
    identity, weight = pool.caller(first)
    assert weight == expected
    assert (identity == pool.caller(second)[0]) == (group != "key")
    assert pool.caller(UserAPIKeyAuth())[1] == 1


def test_levels_allow_direct_overrides_and_a_default():
    pool: Final = LanePool(
        name="shared",
        models=["a"],
        slots=4,
        group_by="user",
        levels={"premium": 3, "standard": 2},
        default_weight="standard",
        weights={"vip": "premium", "custom": 7},
    )
    assert [pool.caller(UserAPIKeyAuth(user_id=user))[1] for user in ("vip", "custom", "other", None)] == [3, 7, 2, 2]


@pytest.mark.asyncio
async def test_local_aliases_limit_and_release_after_cancellation():
    routes: Final = lane_routes(
        [{"name": "a", "slots": 1, "models": ["first", "second"], "backend": "local", "max_waiting_per_caller": 1}]
    )
    auth: Final = UserAPIKeyAuth(user_id="user")
    req: Final = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.request"}))
    joined: Final = asyncio.Event()

    async def join():
        joined.set()
        async with routes["second"].local_admission(auth, req):
            return True

    async with routes["first"].local_admission(auth, req):
        pending: Final = asyncio.create_task(join())
        await joined.wait()
        with pytest.raises(HTTPException) as blocked:
            await join()
        assert blocked.value.status_code == 429
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
    assert await join()


@pytest.mark.asyncio
async def test_local_isolation_disconnect_and_failure_cleanup():
    pool: Final = LanePool(name="x", models=["a"], group_by="user", slots=1, backend="local")
    other: Final = LanePool(name="x", models=["a"], group_by="user", slots=1, backend="local")
    auth: Final = UserAPIKeyAuth(user_id="user")
    assert pool.caller(auth)[0] != other.caller(auth)[0]
    gone: Final = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.disconnect"}))
    req: Final = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.request"}))
    with pytest.raises(HTTPException) as blocked:
        async with pool.local_admission(auth, gone):
            pytest.fail("disconnected caller admitted")
    assert blocked.value.status_code == 499
    with pytest.raises(RuntimeError, match="failed"):
        async with pool.local_admission(auth, req):
            raise RuntimeError("failed")
    async with pool.local_admission(auth, req):
        assert "user" not in pool.model_dump()["weights"]


@pytest.mark.asyncio
async def test_local_continuous_backlog_rotates_weighted_shares():
    pool: Final = LanePool(name="a", models=["a"], slots=2, backend="local", group_by="user", weights={"first": 3})
    req: Final = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.request"}))
    arrivals: Final = asyncio.Queue()
    release: Final = asyncio.Queue()

    async def submit(user):
        async with pool.local_admission(UserAPIKeyAuth(user_id=user), req):
            arrivals.put_nowait(user)
            await release.get()

    owner: Final = UserAPIKeyAuth(user_id="owner")
    async with pool.local_admission(owner, req), pool.local_admission(owner, req):
        tasks: Final = [asyncio.create_task(submit(user)) for user in ["first"] * 9 + ["second"] * 3]
        await asyncio.sleep(0)

    users: Final = [await asyncio.wait_for(arrivals.get(), 5), await asyncio.wait_for(arrivals.get(), 5)]
    for _ in range(len(tasks) - 2):
        release.put_nowait(None)
        users.append(await asyncio.wait_for(arrivals.get(), 5))
    release.put_nowait(None)
    release.put_nowait(None)
    await asyncio.gather(*tasks)
    assert users[:8].count("first") == 6
    assert users.count("first") == 9


def test_redis_requires_explicit_selection(monkeypatch):
    config: Final = {"name": "shared", "models": ["a"], "slots": 2}
    monkeypatch.setenv("NUM_WORKERS", "1")
    assert lane_routes([config])["a"].backend == "local"
    monkeypatch.setenv("NUM_WORKERS", "2")
    with pytest.raises(ValueError, match="one worker"):
        lane_routes([config])
    assert lane_routes([{**config, "backend": "redis"}])["a"].backend == "redis"
    assert not lane_routes(None)


@pytest.mark.asyncio
async def test_default_ignores_existing_redis(monkeypatch):
    from contextlib import aclosing

    from litellm.proxy import dynamic_lanes, proxy_server

    routes: Final = lane_routes([{"name": "a", "models": ["a"], "slots": 1}])
    monkeypatch.setattr(proxy_server.proxy_config, "dynamic_lane_routes", routes)
    monkeypatch.setattr(proxy_server, "redis_usage_cache", object())
    req: Final = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.request"}))
    async with aclosing(dynamic_lanes.lane_scope()) as scope:
        await anext(scope)
        await dynamic_lanes.admit_chat(req, "a", UserAPIKeyAuth(), routes)
        assert routes["a"]._state.active.total() == 1
    assert not routes["a"]._state.active


@pytest.mark.asyncio
async def test_reload_preserves_busy_pool_and_requires_drain():
    config = {"name": "shared", "models": ["a", "b"], "slots": 2}
    routes = lane_routes([config])
    request = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.request"}))
    async with routes["a"].local_admission(UserAPIKeyAuth(), request):
        assert lane_routes([config], routes)["b"] is routes["a"]
        for changed in (None, [{**config, "slots": 1}], [{**config, "models": ["b"]}]):
            with pytest.raises(ValueError, match="Drain"):
                lane_routes(changed, routes)
    assert lane_routes([{**config, "slots": 1}], routes)["a"].slots == 1
    assert not lane_routes(None, routes)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_http_scope_holds_lane_through_response(monkeypatch, stream):
    from fastapi import Depends, FastAPI
    from fastapi.responses import StreamingResponse
    from httpx import ASGITransport, AsyncClient

    from litellm.proxy import dynamic_lanes, proxy_server

    routes = lane_routes([{"name": "shared", "models": ["a", "b"], "slots": 1}])
    monkeypatch.setattr(proxy_server.proxy_config, "dynamic_lane_routes", routes)
    app = FastAPI()
    active = routes["a"]._state.active

    @app.post("/chat", dependencies=[Depends(dynamic_lanes.lane_scope)])
    async def chat(request: Request):
        await dynamic_lanes.admit_chat(request, "b", UserAPIKeyAuth(), routes)
        assert active.total() == 1

        async def chunks():
            yield b"first"
            assert active.total() == 1
            yield b"last"

        return StreamingResponse(chunks()) if stream else {"ok": True}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/chat")
        assert response.status_code == 200
        assert response.content == (b"firstlast" if stream else b'{"ok":true}')
        assert not active


def test_all_chat_routes_install_lane_scope():
    from litellm.proxy import dynamic_lanes, proxy_server

    paths = {
        route.path
        for route in proxy_server.router.routes
        if getattr(route, "endpoint", None) is proxy_server.chat_completion
        and any(dep.dependency is dynamic_lanes.lane_scope for dep in route.dependencies)
    }
    assert paths == {
        "/v1/chat/completions",
        "/chat/completions",
        "/engines/{model:path}/chat/completions",
        "/openai/deployments/{model:path}/chat/completions",
    }


@pytest.mark.asyncio
async def test_cancel_active_response_releases_lane(monkeypatch):
    from litellm.proxy import dynamic_lanes, proxy_server

    routes = lane_routes([{"name": "shared", "models": ["a"], "slots": 1}])
    monkeypatch.setattr(proxy_server.proxy_config, "dynamic_lane_routes", routes)
    request = Request({"type": "http"}, receive=AsyncMock(return_value={"type": "http.request"}))
    started = asyncio.Event()

    async def serve():
        from contextlib import aclosing

        async with aclosing(dynamic_lanes.lane_scope()) as scope:
            await anext(scope)
            await dynamic_lanes.admit_chat(request, "a", UserAPIKeyAuth(), routes)
            started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(serve())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not routes["a"]._state.active
