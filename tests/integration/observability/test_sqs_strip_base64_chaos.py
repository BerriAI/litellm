"""An SQS outage during a concurrent burst with `sqs_strip_base64_files` on: every request is answered,
every send to SQS is stripped, a second callback keeps every image, and once the queue is back it takes
each request once, the ones it refused included."""

import json
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, product
from typing import Final

import pytest
from _sqs_strip_support import ACCEPTED, ORDERS, SURFACES, Rig, attachments, image_request, sqs_rig
from integration._support.client import JsonValue, eventually

pytestmark: Final = pytest.mark.timeout(420)

PER_SURFACE: Final = 8


@pytest.fixture(scope="module", params=ORDERS)
def rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    with sqs_rig(
        tmp_path_factory.mktemp(f"sqs-strip-chaos-{request.param}"),
        request.param,
        {"sqs_strip_base64_files": True},
    ) as owned:
        yield owned


def _burst(rig: Rig, label: str) -> tuple[str, ...]:
    """Fire `PER_SURFACE` image requests at every surface at once, half of them streaming; returns their markers."""
    jobs: Final = tuple(
        (surface, f"{ACCEPTED}-{label}-{uuid.uuid4().hex}", index % 2 == 1)
        for surface, index in product(SURFACES, range(PER_SURFACE))
    )

    def call(job: tuple[str, str, bool]) -> int:
        surface, marker, stream = job
        return rig.send(surface, image_request(surface, marker, stream=stream)).status_code

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        statuses: Final = tuple(pool.map(call, jobs))
    assert statuses == (200,) * len(jobs), statuses
    return tuple(marker for _, marker, _ in jobs)


def _offers(rig: Rig, markers: tuple[str, ...]) -> list[int]:
    return [len(rig.queue_messages(marker)) for marker in markers]


def _accepted(rig: Rig, markers: tuple[str, ...]) -> list[int]:
    return [len(rig.accepted_messages(marker)) for marker in markers]


def _relays(rig: Rig, markers: tuple[str, ...]) -> list[int]:
    return [len(rig.handed(marker)) for marker in markers]


def _held_since(rig: Rig, settled: int, markers: tuple[str, ...]) -> list[dict[str, JsonValue]]:
    """Burst payloads the probe's workers still hold, read only at relays made after SQS was offered every one."""
    assert rig.send("chat", image_request("chat", ACCEPTED)).status_code == 200
    held: Final = chain.from_iterable(relay["held"] for relay in rig.relays()[settled:])
    return [payload for payload in held if any(map(json.dumps(payload).__contains__, markers))]


def test_sqs_outage_burst_keeps_every_image_for_the_other_callback(rig: Rig) -> None:
    rig.outage.down.set()
    try:
        refused: Final = _burst(rig, "outage")
        eventually(lambda: _offers(rig, refused), lambda counts: max(counts) >= 2, seconds=120)
        eventually(lambda: _relays(rig, refused), lambda counts: counts == [1] * len(refused), seconds=120)
        assert _accepted(rig, refused) == [0] * len(refused)
    finally:
        rig.outage.down.clear()

    delivered: Final = _burst(rig, "recovered")
    every: Final = refused + delivered
    eventually(lambda: _accepted(rig, every), lambda counts: counts == [1] * len(every), seconds=120)
    eventually(lambda: _relays(rig, delivered), lambda counts: counts == [1] * len(delivered), seconds=120)

    assert [attachments(rig.queue_messages(marker)) for marker in every] == [0] * len(every)
    assert [attachments(rig.handed(marker)[0]["current"]) for marker in every] == [1] * len(every)

    settled: Final = len(rig.relays())
    held: Final = eventually(lambda: _held_since(rig, settled, every), bool, seconds=120)
    assert [attachments(payload) for payload in held] == [1] * len(held)
    assert _accepted(rig, every) == [1] * len(every)
    assert _relays(rig, every) == [1] * len(every)
