import threading
from typing import Final

from litellm.integrations.custom_logger_v2.offpath import InProcessSink


def test_a_delivery_submitted_after_the_pool_stopped_runs_in_the_submitting_thread() -> None:
    delivered_in: Final[list[int]] = []

    async def delivery() -> None:
        delivered_in.append(threading.get_ident())

    sink: Final = InProcessSink()
    sink._loopless.shutdown(wait=True)

    sink.submit(delivery())

    assert delivered_in == [threading.get_ident()]
