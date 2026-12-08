from typing import Final

import pytest

from litellm.llms.soniox.realtime.passthrough import SonioxPassthroughSession


@pytest.mark.parametrize("frame", ["{}", '{"total_audio_proc_ms":0}', '{"total_audio_proc_ms":2500}'])
def test_soniox_session_prices_stream_time_when_transport_closes(frame: str) -> None:
    ticks: Final = iter((5.0, 7.0))
    session: Final = SonioxPassthroughSession(
        '{"model":"stt-rt-v5"}', "<Soniox API key>", 0.001, clock=lambda: next(ticks)
    )
    assert session.usage().response_cost == 0
    session.started()
    session.received(frame)
    assert session.usage().response_cost == pytest.approx(0.002)


@pytest.mark.parametrize(
    ("frame", "error"),
    [
        ('{"finished":true,"total_audio_proc_ms":2500}', None),
        ('{"error_code":503,"error_message":"Service unavailable"}', 503),
    ],
)
def test_soniox_session_stops_metering_on_a_terminal_frame(frame: str, error: int | None) -> None:
    ticks: Final = iter((5.0, 7.0, 10.0))
    session: Final = SonioxPassthroughSession(
        '{"model":"stt-rt-v5"}', "<Soniox API key>", 0.001, clock=lambda: next(ticks)
    )
    session.started()
    session.received(frame)
    session.received(frame)
    assert session.finished is (error is None)
    assert session.provider_error == error
    assert session.usage().response_cost == pytest.approx(0.002)


@pytest.mark.parametrize(
    "setup",
    (
        '{"model":"stt-rt-v5","context":{"terms":["example"]}}',
        '{"model":"stt-rt-v5","translation":{"type":"one_way","target_language":"es"}}',
    ),
)
def test_soniox_session_rejects_separately_billed_options(setup: str) -> None:
    with pytest.raises(ValueError, match="separately from stream time"):
        SonioxPassthroughSession(setup, "<Soniox API key>", 0.001)
