import pytest

from litellm.llms.soniox.realtime.passthrough import SonioxPassthroughSession


@pytest.mark.parametrize(
    ("duration_frame", "expected_cost"),
    [
        pytest.param("{}", 0.002, id="missing_duration"),
        pytest.param('{"total_audio_proc_ms":0}', 0.0, id="explicit_zero"),
        pytest.param('{"total_audio_proc_ms":2500}', 0.0025, id="provider_duration"),
    ],
)
def test_soniox_session_prices_the_reported_duration_or_elapsed_audio(
    duration_frame: str, expected_cost: float
) -> None:
    ticks = iter((5.0, 7.0))
    session = SonioxPassthroughSession('{"model":"stt-rt-v5"}', "<Soniox API key>", 0.001, clock=lambda: next(ticks))
    session.sent(b"audio")
    session.sent("")
    session.received(duration_frame)
    assert session.usage().response_cost == pytest.approx(expected_cost)
