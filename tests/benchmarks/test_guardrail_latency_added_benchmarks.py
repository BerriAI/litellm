import asyncio
from typing import Final

import pytest

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.guardrails.latency_added import CallBeside, GuardrailRun
from litellm.types.guardrails import GuardrailEventHooks

RECORDS: Final = 3000
SCAN: Final = CustomGuardrail(guardrail_name="per-text", event_hook=GuardrailEventHooks.during_call)


class _Clock:
    """Steps a fixed amount on every read, so the run's step times are the same on every machine."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        self.now += 0.001
        return self.now


async def _stamped_run_logging_a_record_per_vendor_call() -> list[dict[str, object]]:
    request: Final[dict[str, object]] = {}
    beside: Final = CallBeside()
    clock: Final = _Clock(4_000_000_000.0)

    async def scan_each_text() -> None:
        for _ in range(RECORDS):
            started = clock()
            await asyncio.sleep(0)
            ended = clock()
            SCAN.add_standard_logging_guardrail_information_to_request_data(
                guardrail_json_response={},
                request_data=request,
                guardrail_status="success",
                start_time=started,
                end_time=ended,
                duration=ended - started,
            )

    async def during_hook() -> None:
        await GuardrailRun(beside, clock).timed(scan_each_text())

    await beside.start_during(during_hook())
    beside.record_latency_added()
    metadata: Final = request["metadata"]
    assert isinstance(metadata, dict)
    return metadata["standard_logging_guardrail_information"]


@pytest.mark.benchmark
def test_stamping_a_during_run_that_logs_a_record_per_vendor_call() -> None:
    runs: Final = asyncio.run(_stamped_run_logging_a_record_per_vendor_call())
    assert len(runs) == RECORDS
    assert all(isinstance(run["latency_added"], float) for run in runs)
