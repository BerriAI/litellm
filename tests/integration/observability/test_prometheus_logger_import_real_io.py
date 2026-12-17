import subprocess
import sys
from typing import Final


def test_importing_the_prometheus_logger_does_not_import_prometheus_client() -> None:
    """``prometheus_client`` is not a dependency of the proxy, and it fixes its single or multi-process mode when
    first imported, which has to happen after the CLI exports ``PROMETHEUS_MULTIPROC_DIR``."""
    probe: Final = (
        "import sys; import litellm.integrations.prometheus; sys.exit(int('prometheus_client' in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-P", "-c", probe], check=False).returncode == 0


def test_a_worker_that_exits_without_stopping_the_pusher_still_sends_its_last_window() -> None:
    probe: Final = "\n".join(
        (
            "from opentelemetry.sdk.metrics.export import MetricExportResult",
            "from litellm.integrations.prometheus_helpers.otlp_push_metrics import (",
            "    OtlpMetricsPusher, PushedMetric, PushedSeriesStore)",
            "class Printing:",
            "    def export(self, metrics_data):",
            "        points = metrics_data.resource_metrics[0].scope_metrics[0].metrics[0].data.data_points",
            "        print('exported', points[0].value)",
            "        return MetricExportResult.SUCCESS",
            "    def shutdown(self): pass",
            "store = PushedSeriesStore()",
            "store.register(PushedMetric('requests', 'counter', 'requests', ()))",
            "OtlpMetricsPusher(store=store, exporter=Printing(), interval_seconds=3600).start()",
            "store.add('requests', (), 5.0)",
        )
    )
    exited: Final = subprocess.run([sys.executable, "-P", "-c", probe], check=False, capture_output=True, text=True)
    assert exited.stdout.strip() == "exported 5.0", exited.stderr
