import functools
import http.server
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader

from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from litellm.integrations.otel.model.config import OpenTelemetryV2Config
from litellm.integrations.otel.plumbing import providers

EXPORTS_OBSERVED: Final = 3


@dataclass(frozen=True, slots=True)
class MetricsSink:
    url: str
    arrivals: "queue.Queue[tuple[str, float]]"


class _RecordingHandler(http.server.BaseHTTPRequestHandler):
    def __init__(self, *args: object, arrivals: "queue.Queue[tuple[str, float]]", **kwargs: object) -> None:
        self._arrivals: Final = arrivals
        super().__init__(*args, **kwargs)

    def do_POST(self) -> None:
        length: Final = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self._arrivals.put((self.path, time.monotonic()))
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()


@pytest.fixture
def metrics_sink(monkeypatch: pytest.MonkeyPatch) -> Iterator[MetricsSink]:
    for key in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "2")
    monkeypatch.setenv("OTEL_METRIC_EXPORT_INTERVAL", "1000")
    arrivals: queue.Queue[tuple[str, float]] = queue.Queue()
    server: Final = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(_RecordingHandler, arrivals=arrivals)
    )
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield MetricsSink(url=f"http://127.0.0.1:{server.server_port}", arrivals=arrivals)
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _v1_reader(url: str) -> MetricReader:
    return OpenTelemetry(config=OpenTelemetryConfig(exporter="otlp_http", endpoint=url))._get_metric_reader()


def _v2_reader(url: str) -> MetricReader:
    return providers.build_metric_reader(OpenTelemetryV2Config(exporter="otlp_http", endpoint=url))


@pytest.mark.parametrize("build_reader", [_v1_reader, _v2_reader], ids=["v1", "v2"])
def test_metrics_export_every_otel_metric_export_interval(
    metrics_sink: MetricsSink, build_reader: Callable[[str], MetricReader]
) -> None:
    provider: Final = MeterProvider(metric_readers=[build_reader(metrics_sink.url)])
    try:
        provider.get_meter("otel-metric-export-interval").create_counter("interval_export_test").add(1)
        arrivals: Final = tuple(metrics_sink.arrivals.get(timeout=3) for _ in range(EXPORTS_OBSERVED))
    finally:
        provider.shutdown()

    gaps: Final = tuple(later - earlier for (_, earlier), (_, later) in pairwise(arrivals))
    assert [path for path, _ in arrivals] == ["/v1/metrics"] * EXPORTS_OBSERVED
    assert all(0.5 < gap < 1.8 for gap in gaps), gaps
