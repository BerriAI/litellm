"""Send each proxy worker the same requests once before a test times anything, so the work a worker does only on its
first request of a kind, such as lazy imports and request translators, is not charged to the guardrail run it lands
in."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from typing import Final

import httpx2 as httpx
from integration._support.client import eventually
from integration._support.process import OwnedProxy
from pydantic import JsonValue


def warm_each_worker(owned: OwnedProxy, key: str, requests: Sequence[tuple[str, Mapping[str, JsonValue]]]) -> None:
    workers: Final = sorted(eventually(owned.worker_pids, lambda found: len(found) >= 2, seconds=60))
    for worker in workers:
        with ExitStack() as idle:
            for other in workers:
                if other != worker:
                    _ = idle.enter_context(owned.suspended(other))
            with httpx.Client(
                base_url=owned.gateway.client.base_url,
                timeout=60,
                trust_env=False,
                limits=httpx.Limits(max_keepalive_connections=0),
            ) as client:
                statuses: Final = tuple(
                    client.post(path, json=dict(body), headers={"Authorization": f"Bearer {key}"}).status_code
                    for path, body in requests
                )
        assert statuses == (200,) * len(requests), (worker, statuses)
