from collections.abc import Iterator
from datetime import datetime, timezone

import pytest
import time_machine


@pytest.fixture
def start_of_a_minute() -> Iterator[None]:
    with time_machine.travel(datetime(2026, 7, 15, 10, 17, tzinfo=timezone.utc), tick=True):
        yield
