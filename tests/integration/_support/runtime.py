import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Final

from fastapi import Response
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter

READINESS_BODY: Final = TypeAdapter(dict[str, object])


def configure_executor() -> None:
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=32, thread_name_prefix="integration-provider")
    )


async def worker_readiness() -> JSONResponse:
    from litellm.proxy.health_endpoints._health_endpoints import health_readiness

    response: Final = Response()
    body: Final = READINESS_BODY.validate_python(await health_readiness(response))
    return JSONResponse(
        content=body, status_code=response.status_code, headers={"x-integration-worker-pid": str(os.getpid())}
    )


async def worker_database() -> JSONResponse:
    """Whether this worker's Prisma client answers a query right now, without the readiness cache."""
    from litellm.proxy.proxy_server import prisma_client

    connected = False
    if prisma_client is not None:
        try:
            await prisma_client.health_check()
            connected = True
        except Exception:
            connected = False
    return JSONResponse(
        content={"db": "connected" if connected else "disconnected"},
        headers={"x-integration-worker-pid": str(os.getpid())},
    )


async def worker_deployment_ids(model_name: str) -> JSONResponse:
    from litellm.proxy.proxy_server import llm_router

    model_ids: Final = [] if llm_router is None else llm_router.get_model_ids(model_name=model_name)
    return JSONResponse(content={"model_ids": model_ids}, headers={"x-integration-worker-pid": str(os.getpid())})


async def worker_general_setting(name: str) -> JSONResponse:
    from litellm.proxy.proxy_server import proxy_config

    return JSONResponse(
        content={"value": proxy_config.settings.get(name)}, headers={"x-integration-worker-pid": str(os.getpid())}
    )


def configure_readiness() -> None:
    from litellm.proxy.proxy_server import app

    app.add_api_route("/health/integration-readiness", worker_readiness, include_in_schema=False)
    app.add_api_route("/health/integration-database", worker_database, include_in_schema=False)
    app.add_api_route("/health/integration-deployment-ids", worker_deployment_ids, include_in_schema=False)
    app.add_api_route("/health/integration-general-setting", worker_general_setting, include_in_schema=False)


async def worker_redis_recovery(sentinel: str) -> JSONResponse:
    import litellm
    from litellm.proxy.proxy_server import user_api_key_cache
    from litellm.redis.stores.auth_cache import AuthObject
    from litellm.rust_bridge._rust import RedisStoreError

    assert user_api_key_cache.has_redis
    assert litellm.cache is not None
    value: Final = await user_api_key_cache.async_get_cache(key=AuthObject.user(sentinel + ":input"))
    if value != sentinel:
        return JSONResponse(content={"native": False})
    try:
        await user_api_key_cache.store.set(AuthObject.user(sentinel + ":native"), value, 30)
    except RedisStoreError:
        return JSONResponse(content={"native": False})
    await litellm.cache.async_add_cache(result=value, cache_key=sentinel + ":response", ttl=30)
    return JSONResponse(content={"native": True})


def configure_redis_recovery() -> None:
    from litellm.proxy.proxy_server import app

    app.add_api_route("/health/integration-redis-recovery", worker_redis_recovery, include_in_schema=False)
