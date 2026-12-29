"""With the prometheus callback on, every worker reports how late its event loop runs timers, as its own series."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import chain
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from prometheus_client.parser import text_string_to_metric_families
from prometheus_client.samples import Sample

from tests.integration._support.client import Gateway, eventually, gateway_from_environment, held
from tests.integration._support.process import OwnedProxy, OwnedState, WorkerHealthcheck, owned_proxy_process
from tests.integration._support.prometheus_series import series_cap_config

_LAG: Final = "litellm_event_loop_lag_seconds"
_SUSPENDED_SECONDS: Final = 4.0
_REPORTED_AS_LAGGING: Final = _SUSPENDED_SECONDS / 2


def _lag_samples(gateway: Gateway) -> tuple[Sample, ...]:
    """Scraped over a connection of its own, since a kept one can belong to a worker the test has suspended."""
    with httpx.Client(base_url=gateway.client.base_url, timeout=30, trust_env=False) as client:
        response: Final = client.get(
            "/metrics", headers={"Authorization": f"Bearer {gateway.key}"}, follow_redirects=True
        )
    assert response.status_code == 200, f"GET /metrics: {response.status_code} {response.text[:300]}"
    families: Final = tuple(family for family in text_string_to_metric_families(response.text) if family.name == _LAG)
    assert all(family.type == "gauge" for family in families), families
    return tuple(chain.from_iterable(family.samples for family in families))


def _lag_by_pid(gateway: Gateway) -> Mapping[int, float]:
    return {int(sample.labels["pid"]): sample.value for sample in _lag_samples(gateway)}


@pytest.fixture(scope="module")
def single_process(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("event-loop-lag-single")
    with (
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            directory,
            {},
            config=series_cap_config(directory, {}),
            remove_environment=("PROMETHEUS_MULTIPROC_DIR",),
            state=OwnedState.SHARED_WITH_WORKER,
        ) as owned,
    ):
        yield owned


@pytest.fixture(scope="module")
def two_workers(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("event-loop-lag-workers")
    samples: Final = directory / "prom"
    samples.mkdir()
    with (
        gateway_from_environment() as shared,
        owned_proxy_process(
            shared,
            directory,
            {"PROMETHEUS_MULTIPROC_DIR": str(samples)},
            config=series_cap_config(directory, {}),
            workers=2,
            healthcheck=WorkerHealthcheck.LENIENT,
            state=OwnedState.SHARED_WITH_WORKER,
        ) as owned,
    ):
        yield owned


def test_a_single_process_proxy_reports_one_unlabelled_lag_gauge(single_process: OwnedProxy) -> None:
    (sample,) = eventually(
        lambda: _lag_samples(single_process.gateway),
        lambda samples: len(samples) == 1 and 0 <= samples[0].value < _REPORTED_AS_LAGGING,
        seconds=60,
    )

    assert sample.labels == {}


def test_each_worker_reports_its_own_lag_series(two_workers: OwnedProxy) -> None:
    workers: Final = two_workers.worker_pids()
    assert len(workers) == 2

    lag: Final = eventually(
        lambda: _lag_by_pid(two_workers.gateway),
        lambda by_pid: by_pid.keys() == workers and max(by_pid.values()) < _REPORTED_AS_LAGGING,
        seconds=60,
    )

    assert min(lag.values()) >= 0, lag


def test_a_worker_that_could_not_run_its_loop_reports_the_lag_on_its_own_series(two_workers: OwnedProxy) -> None:
    stalled, serving = sorted(two_workers.worker_pids())

    def lag_after_a_stall() -> Mapping[int, float]:
        with two_workers.suspended(stalled):
            held(
                lambda: _lag_by_pid(two_workers.gateway),
                lambda by_pid: by_pid.get(stalled, _REPORTED_AS_LAGGING) < _REPORTED_AS_LAGGING,
                holding=_SUSPENDED_SECONDS,
                seconds=_SUSPENDED_SECONDS + 30,
            )
        return eventually(
            lambda: _lag_by_pid(two_workers.gateway),
            lambda by_pid: by_pid[stalled] >= _REPORTED_AS_LAGGING,
            seconds=1,
            return_last_on_timeout=True,
        )

    lag: Final = eventually(
        lag_after_a_stall,
        lambda by_pid: by_pid[stalled] >= _REPORTED_AS_LAGGING > by_pid[serving],
        seconds=120,
    )

    assert lag.keys() == {stalled, serving}
    recovered: Final = eventually(
        lambda: _lag_by_pid(two_workers.gateway), lambda by_pid: by_pid[stalled] < _REPORTED_AS_LAGGING, seconds=30
    )
    assert recovered.keys() == {stalled, serving}


def test_a_replaced_worker_takes_its_lag_series_with_it(two_workers: OwnedProxy) -> None:
    victim: Final = min(two_workers.worker_pids())

    replacement: Final = two_workers.kill_worker(victim)

    lag: Final = eventually(
        lambda: _lag_by_pid(two_workers.gateway),
        lambda by_pid: by_pid.keys() == two_workers.worker_pids(),
        seconds=60,
    )
    assert replacement in lag and victim not in lag, lag
