import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import AsyncExitStack
from itertools import chain
from typing import Final

import pytest
import pytest_asyncio
from integration._support.openai_wire import chat_reply
from integration._support.wire import Reply, Request, Wire, wire_server
from prometheus_client import REGISTRY

import litellm
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.router_api import RoutingContext
from litellm.router_utils.cooldown_cache import CooldownCacheValue
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback

FIRST_COOLDOWN_SECONDS: Final = 1.0
WRITTEN_AGAIN_AFTER_SECONDS: Final = 0.4
LATER_COOLDOWN_SECONDS: Final = 3.0


@pytest.fixture
def isolated_prometheus_registry() -> Iterator[None]:
    registered: Final = tuple(REGISTRY._collector_to_names)
    for collector in registered:
        REGISTRY.unregister(collector)
    yield
    for collector in tuple(REGISTRY._collector_to_names):
        REGISTRY.unregister(collector)
    for collector in registered:
        REGISTRY.register(collector)


@pytest.fixture
def proxy_server_imported() -> None:
    """Imports ``litellm.proxy.proxy_server`` before the test, as PrometheusLogger's first success otherwise imports
    it inside the logged callback, past the logging worker's per-callback time limit."""
    import litellm.proxy.proxy_server  # noqa: F401  # imported for its import cost only


@pytest.fixture
def upstream() -> Iterator[Wire]:
    def respond(request: Request) -> Reply:
        return chat_reply(f"chatcmpl-{uuid.uuid4()}", "gpt-5.4-mini", "served", stream=False)

    with wire_server(respond) as wire:
        yield wire


@pytest_asyncio.fixture(loop_scope="function")
async def cleanup() -> AsyncIterator[AsyncExitStack]:
    async with AsyncExitStack() as stack:
        yield stack


def deployment_states(model_id: str) -> dict[str, float]:
    families: Final = (family for family in REGISTRY.collect() if family.name == "litellm_deployment_state")
    return {
        sample.labels["litellm_model_name"]: sample.value
        for sample in chain.from_iterable(family.samples for family in families)
        if sample.labels["model_id"] == model_id
    }


async def request_line_written(model_id: str) -> dict[str, float]:
    """The deployment's lines once the logging worker wrote the request line of its last success."""
    for _ in range(500):
        await asyncio.sleep(0.01)
        await GLOBAL_LOGGING_WORKER.flush()
        if "gpt-5.4-mini" in deployment_states(model_id):
            break
    return deployment_states(model_id)


async def report_cooldown(router: litellm.Router, model_id: str, cooldown_time: float) -> None:
    """Stores the router cooldown and fires its event, as ``set_cooldown_deployments`` does"""
    RoutingContext(router).health().cooldowns.cooldown_store.put(
        model_id,
        CooldownCacheValue(
            exception_received="429", status_code="429", timestamp=time.time(), cooldown_time=cooldown_time
        ),
        cooldown_time,
    )
    await router_cooldown_event_callback(
        ctx=RoutingContext(router), deployment_id=model_id, exception_status=429, cooldown_time=cooldown_time
    )


@pytest.mark.usefixtures("isolated_prometheus_registry", "proxy_server_imported")
@pytest.mark.asyncio
async def test_a_cooldown_written_again_to_redis_with_a_later_end_holds_the_group_line_as_long_as_the_router_does(
    upstream: Wire, cleanup: AsyncExitStack, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id: Final = f"deployment-state-{uuid.uuid4()}"
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger()])
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "prod-chat",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_base": f"{upstream.url}/v1",
                    "api_key": "integration-key",
                    "max_retries": 0,
                },
                "model_info": {"id": model_id},
            }
        ],
        redis_host=os.environ["REDIS_HOST"],
        redis_port=int(os.environ["REDIS_PORT"]),
        cache_kwargs={"client_name": f"deployment-state-test-{uuid.uuid4()}"},
        num_retries=0,
    )
    cache: Final = router.health().store.redis_cache
    assert cache is not None
    cleanup.push_async_callback(cache.disconnect)
    cleanup.callback(router.retire)
    await report_cooldown(router, model_id, FIRST_COOLDOWN_SECONDS)
    await asyncio.sleep(WRITTEN_AGAIN_AFTER_SECONDS)
    await report_cooldown(router, model_id, LATER_COOLDOWN_SECONDS)

    await asyncio.sleep(FIRST_COOLDOWN_SECONDS + 0.1 - WRITTEN_AGAIN_AFTER_SECONDS)
    RoutingContext(router).health().cooldowns.cooldown_store.evict_local(model_id)
    with pytest.raises(litellm.RouterRateLimitError):
        await router.acompletion(model="prod-chat", messages=[{"role": "user", "content": "hi"}])
    await router.acompletion(model=model_id, messages=[{"role": "user", "content": "hi"}])

    assert await request_line_written(model_id) == {"gpt-5.4-mini": 0.0, "prod-chat": 2.0}
