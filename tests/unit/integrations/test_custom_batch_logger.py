import asyncio

import pytest

from litellm.integrations.custom_batch_logger import CustomBatchLogger


class _UnreachableDestinationLogger(CustomBatchLogger):
    async def async_send_batch(self, *args, **kwargs):
        raise ConnectionError("destination is down")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "queued, kept",
    [([1, 2, 3, 4, 5], [3, 4, 5]), ([1, 2], [1, 2])],
    ids=["over_the_cap", "under_the_cap"],
)
async def test_failed_flush_keeps_the_newest_max_queue_size_events(queued, kept):
    logger = _UnreachableDestinationLogger(flush_lock=asyncio.Lock(), max_queue_size=3)
    logger.log_queue = queued

    await logger.flush_queue()

    assert logger.log_queue == kept
