from typing import Final

import pytest

from litellm.llms.soniox.realtime.passthrough import SonioxPassthroughSession


@pytest.mark.parametrize("frame", ["{}", '{"total_audio_proc_ms":0}', '{"total_audio_proc_ms":2500}'])
def test_soniox_session_prices_open_stream_time(frame: str) -> None:
    ticks: Final = iter((5.0, 7.0))
    session: Final = SonioxPassthroughSession(
        '{"model":"stt-rt-v5"}', "<Soniox API key>", 0.001, clock=lambda: next(ticks)
    )
    assert session.usage().response_cost == 0
    session.opened()
    session.received(frame)
    assert session.usage().response_cost == pytest.approx(0.002)
