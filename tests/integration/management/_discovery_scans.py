from typing import Final

from litellm.proxy.agent_discovery.contracts import Agent
from litellm.proxy.agent_discovery.database import Store
from litellm.proxy.agent_discovery.health import DiscoverySourceHealth
from litellm.proxy.agent_discovery.scans import Claim, claim, finish
from litellm.proxy.agent_discovery.sources import sync


async def require_claim(store: Store) -> Claim:
    work: Final = await claim(store)
    assert work is not None
    return work


async def scan(store: Store, source: DiscoverySourceHealth, agents: tuple[Agent, ...]) -> None:
    await sync(store, source.source_id)
    assert await finish(store, await require_claim(store), agents)
