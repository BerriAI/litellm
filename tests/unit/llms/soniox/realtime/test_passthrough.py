from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.llms.soniox.realtime.passthrough import (
    SONIOX_REALTIME_REGISTRY_KEY,
    SonioxPassthroughSession,
    soniox_passthrough_url,
    soniox_realtime_second_rate,
)


def test_soniox_session_omits_empty_string_context() -> None:
    session: Final = SonioxPassthroughSession('{"model":"stt-rt-v5","context":""}', "test-key", 0.001)
    assert session.initial_message.get_secret_value() == '{"model": "stt-rt-v5"}'


def test_soniox_session_requires_configuration_before_controls() -> None:
    with pytest.raises(ValueError, match="must be a transcription configuration"):
        SonioxPassthroughSession('{"type":"control","model":"stt-rt-v5"}', "wire-fixture", 0.001)


@pytest.mark.parametrize(
    "api_base",
    [
        "ws://speech.example.test/stream",
        "http://speech.example.test/stream",
        "wss:///",
        "wss://fixture-user@speech.example.test/stream",
        "wss://speech.example.test/stream#fragment",
    ],
)
def test_soniox_passthrough_rejects_invalid_upstreams(api_base: str) -> None:
    with pytest.raises(ValueError, match="TLS or loopback"):
        soniox_passthrough_url(api_base)


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        ("https://speech.example.test/stream", "wss://speech.example.test/stream"),
        ("http://127.0.0.1:5555/stream", "ws://127.0.0.1:5555/stream"),
        ("ws://[::1]:5555/stream", "ws://[::1]:5555/stream"),
        (
            "wss://fixture-user:fixture-password@speech.example.test/stream?mode=realtime",
            "wss://fixture-user:fixture-password@speech.example.test/stream?mode=realtime",
        ),
    ],
)
def test_soniox_passthrough_accepts_tls_and_local_test_upstreams(api_base: str, expected: str) -> None:
    assert soniox_passthrough_url(api_base) == expected


def test_soniox_stream_rate_prefers_deployment_then_registered_price() -> None:
    model: Final = "soniox/stt-rt-v6"
    catalog: Final = GetModelCostMap.loaded_model_cost_map()
    assert soniox_realtime_second_rate(model) == catalog[model]["input_cost_per_second"]
    litellm.register_model({model: {"input_cost_per_second": 0.0002, "supported_endpoints": ["/soniox"]}})
    litellm.register_model({model: {"input_cost_per_second": 0.0004}}, persist_across_reloads=False)

    assert soniox_realtime_second_rate(model) == 0.0002
    assert soniox_realtime_second_rate(model, 0.0003) == 0.0003
    assert (
        soniox_realtime_second_rate(SONIOX_REALTIME_REGISTRY_KEY)
        == catalog[SONIOX_REALTIME_REGISTRY_KEY]["input_cost_per_second"]
    )
    assert soniox_realtime_second_rate("soniox/stt-async-v5", 0.0003) is None


@pytest.mark.parametrize(
    ("frames", "billed_seconds"),
    [
        (("{}",), 2.0),
        (('{"total_audio_proc_ms":0}',), 2.0),
        (('{"total_audio_proc_ms":1500}',), 2.0),
        (('{"total_audio_proc_ms":true}', '{"total_audio_proc_ms":"6750"}'), 2.0),
        (('{"total_audio_proc_ms":6750}',), 6.75),
        (('{"total_audio_proc_ms":6750}', '{"total_audio_proc_ms":3000}'), 6.75),
    ],
)
def test_soniox_session_bills_the_longer_of_stream_time_and_processed_audio(
    frames: tuple[str, ...], billed_seconds: float
) -> None:
    ticks: Final = iter((5.0, 7.0))
    session: Final = SonioxPassthroughSession(
        '{"model":"stt-rt-v5"}', "<Soniox API key>", 0.001, clock=lambda: next(ticks)
    )
    assert session.usage().response_cost == 0
    session.started()
    for frame in frames:
        session.received(frame)
    session.stopped()
    session.stopped()
    assert session.usage().response_cost == pytest.approx(billed_seconds * 0.001)


@pytest.mark.parametrize(
    ("frame", "error"),
    [
        ('{"finished":true,"total_audio_proc_ms":1500}', None),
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
        '{"model":"stt-rt-v5","enable_agent_text_input":true}',
    ),
)
def test_soniox_session_rejects_separately_billed_options(setup: str) -> None:
    with pytest.raises(ValueError, match="separately from stream time"):
        SonioxPassthroughSession(setup, "<Soniox API key>", 0.001)


@pytest.mark.parametrize("disabled", ("false", "null"))
def test_soniox_session_accepts_disabled_agent_text_input(disabled: str) -> None:
    session: Final = SonioxPassthroughSession(
        f'{{"model":"stt-rt-v5","enable_agent_text_input":{disabled}}}', "<Soniox API key>", 0.001
    )
    assert f'"enable_agent_text_input": {disabled}' in session.initial_message.get_secret_value()


def test_soniox_session_rejects_stream_reconnect() -> None:
    with pytest.raises(ValueError, match="Soniox stream reconnect is unsupported"):
        SonioxPassthroughSession(
            '{"model":"stt-rt-v6","enable_reconnect":true}', "<Soniox API key>", 0.001, model="soniox/stt-rt-v6"
        )
