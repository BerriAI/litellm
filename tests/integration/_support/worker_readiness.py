from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from itertools import accumulate, islice
from types import MappingProxyType
from typing import Final

import httpx
from integration._support.client import JSON_OBJECT, Gateway, eventually, object_value
from pydantic import JsonValue

from litellm.constants import PROXY_CONFIG_RELOAD_INTERVAL_SECONDS


def _record_latest_readback(
    latest_by_worker: Mapping[int, bool],
    observation: tuple[int, bool],
) -> Mapping[int, bool]:
    worker_pid, ready = observation
    return MappingProxyType({**latest_by_worker, worker_pid: ready})


def wait_for_worker_readiness(
    gateway: Gateway,
    group: str,
    deployments: int,
    workers: int,
) -> None:
    def deployed(body: dict[str, JsonValue]) -> bool:
        entries: Final = body.get("data")
        assert isinstance(entries, list), body
        return sum(object_value(entry).get("model_name") == group for entry in entries) == deployments

    wait_for_worker_view(gateway, "/model/info", workers, deployed)


def wait_for_worker_view(
    gateway: Gateway, path: str, workers: int, ready: Callable[[dict[str, JsonValue]], bool]
) -> None:
    def observe(response: httpx.Response) -> bool:
        assert response.status_code == 200, response.text
        return ready(JSON_OBJECT.validate_json(response.content))

    wait_for_worker_response(gateway, workers, lambda client: client.get(path), observe)


def wait_for_worker_response(
    gateway: Gateway,
    workers: int,
    send: Callable[[httpx.Client], httpx.Response],
    ready: Callable[[httpx.Response], bool],
) -> None:
    seconds: Final = 30 if workers == 1 else PROXY_CONFIG_RELOAD_INTERVAL_SECONDS * 2 + 30
    headers: Final = {"Authorization": f"Bearer {gateway.key}"}

    def readbacks() -> Iterator[tuple[int, bool]]:
        while True:
            with httpx.Client(
                base_url=str(gateway.client.base_url),
                timeout=seconds,
                trust_env=False,
                verify=False,
                headers=headers,
            ) as client:
                debug_response: Final = client.get("/debug/memory/summary")
                response: Final = send(client)
            assert debug_response.status_code == 200, debug_response.text
            assert debug_response.extensions.get("network_stream") is not None
            assert debug_response.extensions.get("network_stream") is response.extensions.get("network_stream")
            debug_body: Final = JSON_OBJECT.validate_json(debug_response.content)
            worker_pid: Final = debug_body.get("worker_pid")
            assert isinstance(worker_pid, int), debug_body
            yield worker_pid, ready(response)

    initial: Final[Mapping[int, bool]] = MappingProxyType({})
    observations: Final = islice(accumulate(readbacks(), _record_latest_readback, initial=initial), 1, None)
    eventually(
        lambda: next(observations),
        lambda latest: len(latest) >= workers and all(latest.values()),
        seconds=seconds,
    )
