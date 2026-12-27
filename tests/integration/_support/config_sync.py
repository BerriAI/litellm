from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from pydantic import TypeAdapter
from redis import Redis

from tests.integration._support.client import Gateway, eventually
from tests.integration._support.database import scratch_database
from tests.integration._support.process import owned_proxy
from tests.integration._support.redis_process import owned_redis

COORDINATION_CONFIG: Final = Path(__file__).resolve().parents[1] / "coordination_redis_proxy_config.yaml"
CONFIG_SYNC_CHANNEL: Final = "litellm_proxy.config_change"
SUBSCRIBER_COUNTS: Final = TypeAdapter(tuple[tuple[str, int], ...])
PERIODIC_RELOAD_SECONDS: Final = 3600


@contextmanager
def config_sync_peers(gateway: Gateway, directory: Path) -> Iterator[tuple[Gateway, Gateway]]:
    with scratch_database("integration_config_sync") as database, owned_redis(directory) as coordination:
        shared_stores: Final = {
            "DATABASE_URL": database,
            "REDIS_HOST": coordination.host,
            "REDIS_PORT": str(coordination.port),
            "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": str(PERIODIC_RELOAD_SECONDS),
        }
        with (
            owned_proxy(gateway, directory / "writer", shared_stores, config=COORDINATION_CONFIG) as writer,
            owned_proxy(gateway, directory / "peer", shared_stores, config=COORDINATION_CONFIG) as peer,
            Redis(host=coordination.host, port=coordination.port, socket_timeout=2) as redis,
        ):
            eventually(
                lambda: SUBSCRIBER_COUNTS.validate_python(redis.pubsub_numsub(CONFIG_SYNC_CHANNEL))[0][1],
                lambda count: count >= 2,
                seconds=30,
            )
            yield writer, peer
