"""OTel v2 span export counters in a fresh interpreter: what a process registers before any test has run."""

import os
from typing import Final

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_CONCURRENT_FIRST_CALLS: Final = """
import sys
import threading

from litellm.integrations.otel.plumbing.export_metrics import process_span_export_metrics

sys.setswitchinterval(1e-6)
callers = 16
together = threading.Barrier(callers)
outcomes = []


def first_call():
    together.wait()
    try:
        outcomes.append(process_span_export_metrics())
    except Exception as exc:
        outcomes.append(exc)


threads = [threading.Thread(target=first_call) for _ in range(callers)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(len(outcomes), len({id(outcome) for outcome in outcomes}), sum(isinstance(o, Exception) for o in outcomes))
"""


def test_threads_that_ask_for_the_process_recorder_at_the_same_first_moment_all_get_the_one_recorder():
    ran: Final = run_child_interpreter(_CONCURRENT_FIRST_CALLS, timeout=120)

    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.split() == ["16", "1", "0"]


_BUILD_AN_EXPORTING_PROVIDER: Final = """
import os

from prometheus_client import REGISTRY

from litellm.proxy.control_plane.common.tracing import build_provider
from litellm.proxy.control_plane.settings import ControlPlaneSettings

provider = build_provider(ControlPlaneSettings.model_validate({"LITELLM_MASTER_KEY": os.environ["MASTER_KEY"]}))
print(sorted(name for name in REGISTRY._names_to_collectors if name.startswith("litellm_otel")))
provider.shutdown()
"""


def test_a_control_plane_that_exports_traces_registers_no_otel_v2_span_export_counters() -> None:
    ran: Final = run_child_interpreter(
        _BUILD_AN_EXPORTING_PROVIDER,
        env={
            **os.environ,
            "MASTER_KEY": "<LITELLM_MASTER_KEY_OF_AT_LEAST_32_BYTES>",
            "OTEL_EXPORTER": "otlp_http",
            "OTEL_ENDPOINT": "http://127.0.0.1:9",
        },
        timeout=120,
    )

    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.strip() == "[]"
