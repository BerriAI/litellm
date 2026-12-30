import asyncio
import base64
import json
import time
from typing import Final
from unittest.mock import MagicMock

import pytest

from litellm.llms.soniox.common_utils import SonioxException
from litellm.llms.soniox.realtime.transformation import (
    DEFAULT_SONIOX_REALTIME_URL,
    SESSION_STARTED_FRAME,
    SonioxEventTransformer,
    SonioxRealtimeBackend,
    SonioxProtocolError,
    SonioxRealtimeConfig,
    SonioxRealtimeOptions,
)
from litellm.types.llms.openai import OpenAIRealtimeEvents
from litellm.types.realtime import RealtimeInputAudioTranscriptionUsage, RealtimeResponseTransformInput
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

MODEL: Final = "stt-rt-v5"
EMPTY_TRANSFORM_INPUT: Final[RealtimeResponseTransformInput] = {
    "session_configuration_request": None,
    "current_output_item_id": None,
    "current_response_id": None,
    "current_delta_chunks": None,
    "current_item_chunks": None,
    "current_conversation_id": None,
    "current_delta_type": None,
}
PCM: Final = b"\x01\x02" * 160


def _event(event_type: str, **fields: object) -> str:
    return json.dumps({"type": event_type, **fields})


def _session_update(audio_input: dict[str, object]) -> str:
    return _event("session.update", session={"type": "transcription", "audio": {"input": audio_input}})


def _append() -> str:
    return _event("input_audio_buffer.append", audio=base64.b64encode(PCM).decode())


def _start_request(frames: tuple[str | bytes, ...]) -> dict[str, object]:
    assert isinstance(frames[0], str)
    return json.loads(frames[0])


def _response(tokens: list[dict[str, object]], total_audio_proc_ms: int | None = None) -> str:
    return json.dumps({"tokens": tokens, "total_audio_proc_ms": total_audio_proc_ms})


def _token(text: str, is_final: bool = True, **fields: object) -> dict[str, object]:
    return {"text": text, "is_final": is_final, **fields}


def _types(events: tuple[OpenAIRealtimeEvents, ...]) -> list[object]:
    return [event["type"] for event in events]


def test_session_update_starts_the_stream_with_client_audio_and_deployment_options():
    config = SonioxRealtimeConfig(
        options=SonioxRealtimeOptions(language_hints=("en", "fr"), enable_speaker_diarization=True)
    )

    frames = config.transform_realtime_request(
        _session_update(
            {
                "format": {"type": "audio/pcm", "rate": 16_000},
                "transcription": {"model": "client-chosen-model", "language": "fr"},
                "turn_detection": None,
            }
        ),
        MODEL,
    )

    assert _start_request(frames) == {
        "model": MODEL,
        "audio_format": "pcm_s16le",
        "sample_rate": 16_000,
        "num_channels": 1,
        "enable_endpoint_detection": False,
        "language_hints": ["fr", "en"],
        "enable_speaker_diarization": True,
    }


def test_an_empty_transcription_language_keeps_the_deployment_language_hints():
    config = SonioxRealtimeConfig(options=SonioxRealtimeOptions(language_hints=("fa",)))

    frames = config.transform_realtime_request(_session_update({"transcription": {"language": ""}}), MODEL)

    assert _start_request(frames)["language_hints"] == ["fa"]


def test_a_client_language_cannot_widen_strict_deployment_language_hints():
    config = SonioxRealtimeConfig(options=SonioxRealtimeOptions(language_hints=("fa",), language_hints_strict=True))

    frames = config.transform_realtime_request(_session_update({"transcription": {"language": "en"}}), MODEL)

    assert _start_request(frames)["language_hints"] == ["fa"]
    assert config.transform_realtime_request(_session_update({"transcription": {"language": "en"}}), MODEL) == ()


def test_session_transcription_settings_override_deployment_flags_and_prompt_adds_to_deployment_context():
    config: Final = SonioxRealtimeConfig(
        options=SonioxRealtimeOptions(enable_speaker_diarization=False, context={"terms": ["Gaza"], "text": "old"})
    )

    frames: Final = config.transform_realtime_request(
        _session_update(
            {
                "transcription": {
                    "prompt": "UN Security Council briefing",
                    "enable_speaker_diarization": True,
                    "enable_language_identification": True,
                }
            }
        ),
        MODEL,
    )

    start: Final = _start_request(frames)
    assert start["context"] == {"terms": ["Gaza"], "text": "old\n\nUN Security Council briefing"}
    assert start["enable_speaker_diarization"] is True
    assert start["enable_language_identification"] is True


def test_a_session_context_object_and_prompt_add_to_every_deployment_context_section_without_duplicates():
    config: Final = SonioxRealtimeConfig(
        options=SonioxRealtimeOptions(
            context={"terms": ["Gaza"], "translation_terms": [{"source": "Mr. Smith", "target": "Sr. Smith"}]}
        )
    )
    general: Final = [{"key": "domain", "value": "diplomacy"}]

    frames: Final = config.transform_realtime_request(
        _session_update(
            {
                "transcription": {
                    "prompt": "UN briefing",
                    "context": {"general": general, "terms": ["Gaza", "Rafah"], "text": "Security Council"},
                }
            }
        ),
        MODEL,
    )

    assert _start_request(frames)["context"] == {
        "terms": ["Gaza", "Rafah"],
        "translation_terms": [{"source": "Mr. Smith", "target": "Sr. Smith"}],
        "text": "UN briefing\n\nSecurity Council",
        "general": general,
    }


@pytest.mark.parametrize(
    ("deployment_context", "expected"),
    [
        (None, {"text": "UN briefing"}),
        ("operator text", {"text": "operator text\n\nUN briefing"}),
    ],
)
def test_a_plain_string_session_context_is_sent_as_context_text(
    deployment_context: str | None, expected: dict[str, str]
):
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context=deployment_context))

    frames: Final = config.transform_realtime_request(
        _session_update({"transcription": {"context": "UN briefing"}}), MODEL
    )

    assert _start_request(frames)["context"] == expected


@pytest.mark.parametrize(
    ("transcription", "malformed"),
    [
        ({"context": ["UN briefing"]}, "context"),
        ({"context": {"terms": "Rafah"}}, "context"),
        ({"context": {"term": ["Rafah"]}}, "context"),
        ({"enable_speaker_diarization": "yes"}, "enable_speaker_diarization"),
        ({"enable_language_identification": 1}, "enable_language_identification"),
    ],
)
def test_a_malformed_session_setting_is_left_out_the_rest_applies_and_the_client_is_told(
    transcription: dict[str, object], malformed: str
):
    config: Final = SonioxRealtimeConfig()

    frames: Final = config.transform_realtime_request(
        _session_update(
            {"format": {"type": "audio/pcm", "rate": 16_000}, "transcription": {"language": "es", **transcription}}
        ),
        MODEL,
    )

    start: Final = _start_request(frames)
    assert malformed not in start
    assert start["sample_rate"] == 16_000
    assert start["language_hints"] == ["es"]
    events: Final = _started_events(config)
    assert _types(tuple(events)) == ["session.created", "error"]
    assert malformed in events[1]["error"]["message"]


def test_a_null_context_section_counts_as_absent_and_the_rest_of_the_context_is_sent():
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context={"terms": ["Gaza"]}))
    context: Final = {"text": "UN briefing", "terms": None, "general": None}

    frames: Final = config.transform_realtime_request(_session_update({"transcription": {"context": context}}), MODEL)

    assert _start_request(frames)["context"] == {"text": "UN briefing", "terms": ["Gaza"]}
    assert "error" not in _types(tuple(_started_events(config)))


def test_drop_params_drops_only_the_malformed_session_transcription_setting_without_an_error():
    config: Final = SonioxRealtimeConfig(drop_params=True)

    frames: Final = config.transform_realtime_request(
        _session_update(
            {
                "format": {"type": "audio/pcm", "rate": 16000},
                "transcription": {"context": {"terms": "Rafah"}, "enable_speaker_diarization": True},
            }
        ),
        MODEL,
    )

    start: Final = _start_request(frames)
    assert "context" not in start
    assert start["enable_speaker_diarization"] is True
    assert start["sample_rate"] == 16000
    assert _types(tuple(_started_events(config))) == ["session.created"]


def test_drop_params_logs_a_malformed_setting_it_drops_from_a_later_session_update(caplog: pytest.LogCaptureFixture):
    config: Final = SonioxRealtimeConfig(drop_params=True)
    config.transform_realtime_request(_session_update({"transcription": {"enable_speaker_diarization": True}}), MODEL)

    with caplog.at_level("WARNING", logger="LiteLLM"):
        frames: Final = config.transform_realtime_request(
            _session_update({"transcription": {"enable_speaker_diarization": "no"}}), MODEL
        )

    assert frames == ()
    assert "left out enable_speaker_diarization" in caplog.text


def test_a_malformed_setting_in_a_later_session_update_answers_an_error():
    config: Final = SonioxRealtimeConfig()
    config.transform_realtime_request(_session_update({"transcription": {"enable_speaker_diarization": True}}), MODEL)

    with pytest.raises(SonioxProtocolError, match="left out enable_speaker_diarization"):
        config.transform_realtime_request(
            _session_update({"transcription": {"enable_speaker_diarization": "no"}}), MODEL
        )


def test_session_transcription_settings_cannot_change_once_the_stream_has_started():
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context={"terms": ["Gaza"], "text": "old"}))
    diarized: Final = _session_update({"transcription": {"enable_speaker_diarization": True, "prompt": "UN briefing"}})

    config.transform_realtime_request(diarized, MODEL)

    assert config.transform_realtime_request(diarized, MODEL) == ()
    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(
            _session_update({"transcription": {"enable_speaker_diarization": False}}), MODEL
        )
    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(_session_update({"transcription": {"prompt": "another briefing"}}), MODEL)


_TOO_LONG_FOR_SONIOX: Final = pytest.mark.parametrize(
    ("deployment_context", "prompt"),
    [
        (None, "p" * 60_000),
        (None, "中" * 3_000),
        (None, "\U0001f600" * 1_900),
        ({"terms": ["Gaza"], "text": "d" * 9_000}, "UN briefing"),
    ],
    ids=["prompt_alone", "dense_script_prompt", "emoji_prompt", "short_prompt_on_long_deployment_context"],
)


def _started_events(config: SonioxRealtimeConfig) -> list[OpenAIRealtimeEvents]:
    return config.transform_realtime_response(SESSION_STARTED_FRAME, MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT)[
        "response"
    ]


def _labelled_16k_update(prompt: str) -> str:
    return _session_update(
        {
            "format": {"type": "audio/pcm", "rate": 16_000},
            "transcription": {"prompt": prompt, "enable_speaker_diarization": True},
        }
    )


@_TOO_LONG_FOR_SONIOX
@pytest.mark.parametrize("drop_params", [False, True])
def test_a_session_context_too_long_for_soniox_is_left_out_with_a_warning_and_no_error_event(
    deployment_context: dict[str, object] | None, prompt: str, drop_params: bool, caplog: pytest.LogCaptureFixture
):
    config: Final = SonioxRealtimeConfig(
        options=SonioxRealtimeOptions(context=deployment_context), drop_params=drop_params
    )

    with caplog.at_level("WARNING", logger="LiteLLM"):
        start: Final = _start_request(config.transform_realtime_request(_labelled_16k_update(prompt), MODEL))

    assert start.get("context") == deployment_context
    assert start["enable_speaker_diarization"] is True
    assert start["sample_rate"] == 16_000
    assert _types(tuple(_started_events(config))) == ["session.created"]
    assert "left out the session's prompt and context" in caplog.text


@pytest.mark.parametrize(
    "context",
    [
        {"terms": [f"term{index:04d}" for index in range(700)]},
        {"general": [{"key": "domain", "value": f"topic {index:04d}"} for index in range(300)]},
        {"text": "中" * 2_600},
        {"text": "я" * 3_900},
    ],
    ids=["700_terms", "300_general_entries", "chinese_text_under_the_cap", "cyrillic_text_under_the_cap"],
)
def test_a_session_context_within_soniox_limit_is_sent_however_long_its_json(context: dict[str, object]):
    config: Final = SonioxRealtimeConfig()

    frames: Final = config.transform_realtime_request(_session_update({"transcription": {"context": context}}), MODEL)

    assert _start_request(frames)["context"] == context


@pytest.mark.parametrize(
    "context",
    [
        {"terms": [f"t{index:03d}" for index in range(1_600)]},
        {"general": [{"key": f"k{index % 10}", "value": f"v{index:04d}"} for index in range(1_000)]},
        {"general": [{"key": "k", "value": ""} for _ in range(2_600)]},
        {
            "general": [{"key": "k", "value": "v"} for _ in range(1_008)],
            "terms": [str(index) for index in range(1_009)],
        },
    ],
    ids=["1600_short_terms", "1000_short_general_entries", "2600_empty_general_values", "general_and_terms_mix"],
)
def test_a_session_context_of_many_short_items_counts_a_token_per_item(context: dict[str, object]):
    config: Final = SonioxRealtimeConfig()

    start: Final = _start_request(
        config.transform_realtime_request(_session_update({"transcription": {"context": context}}), MODEL)
    )

    assert "context" not in start


@pytest.mark.parametrize(("length", "sent"), [(7_966, True), (7_967, False)])
def test_a_prompt_is_sent_up_to_the_longest_one_the_size_estimate_allows(length: int, sent: bool):
    config: Final = SonioxRealtimeConfig()
    prompt: Final = "p" * length

    start: Final = _start_request(
        config.transform_realtime_request(_session_update({"transcription": {"prompt": prompt}}), MODEL)
    )

    assert start.get("context") == ({"text": prompt} if sent else None)


@pytest.mark.parametrize(("length", "sent"), [(7_962, True), (7_963, False)])
def test_a_general_entry_is_sent_up_to_the_longest_one_the_size_estimate_allows(length: int, sent: bool):
    config: Final = SonioxRealtimeConfig()
    context: Final = {"general": [{"key": "k", "value": "v" * length}]}

    start: Final = _start_request(
        config.transform_realtime_request(_session_update({"transcription": {"context": context}}), MODEL)
    )

    assert start.get("context") == (context if sent else None)


def test_a_session_general_entry_that_repeats_a_deployment_entry_is_sent_once():
    repeated: Final = {"key": "domain", "value": "diplomacy"}
    added: Final = {"key": "topic", "value": "water security"}
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context={"general": [repeated]}))
    update: Final = _session_update({"transcription": {"context": {"general": [repeated, added]}}})

    start: Final = _start_request(config.transform_realtime_request(update, MODEL))

    assert start["context"] == {"general": [repeated, added]}


def test_a_session_section_replaces_a_deployment_section_of_another_shape():
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context={"terms": "Gaza"}))
    update: Final = _session_update({"transcription": {"context": {"terms": ["Rafah"]}}})

    start: Final = _start_request(config.transform_realtime_request(update, MODEL))

    assert start["context"] == {"terms": ["Rafah"]}


def test_an_empty_prompt_adds_no_context():
    config: Final = SonioxRealtimeConfig()

    start: Final = _start_request(
        config.transform_realtime_request(_session_update({"transcription": {"prompt": ""}}), MODEL)
    )

    assert "context" not in start


@pytest.mark.parametrize("flag", ["enable_speaker_diarization", "enable_language_identification"])
def test_turning_a_label_flag_off_after_the_stream_started_is_rejected(flag: str):
    config: Final = SonioxRealtimeConfig()
    config.transform_realtime_request(_session_update({"transcription": {flag: True}}), MODEL)

    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(_session_update({"transcription": {flag: False}}), MODEL)


def test_session_terms_that_repeat_the_deployment_terms_are_merged_before_the_size_check():
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context={"terms": ["Gaza"]}))
    update: Final = _session_update({"transcription": {"context": {"terms": ["Gaza"] * 2_000 + ["Rafah"]}}})

    start: Final = _start_request(config.transform_realtime_request(update, MODEL))

    assert start["context"] == {"terms": ["Gaza", "Rafah"]}


def test_an_oversized_session_context_is_left_out_without_a_slow_merge_with_a_large_deployment_list():
    deployment_context: Final = {"terms": [f"deployment{index:05d}" for index in range(10_000)]}
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context=deployment_context))
    session_terms: Final = [f"t{index}" for index in range(400_000)]
    update: Final = _session_update({"transcription": {"context": {"terms": session_terms}}})

    started_at: Final = time.perf_counter()
    start: Final = _start_request(config.transform_realtime_request(update, MODEL))

    assert time.perf_counter() - started_at < 10
    assert start["context"] == deployment_context


def test_a_deployment_context_past_the_limit_is_still_sent_when_the_session_adds_none():
    deployment_context: Final = {"text": "d" * 20_000}
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context=deployment_context))

    frames: Final = config.transform_realtime_request(_session_update({"transcription": {"model": MODEL}}), MODEL)

    assert _start_request(frames)["context"] == deployment_context


def test_a_later_session_update_with_a_prompt_too_long_for_soniox_is_still_a_change():
    config: Final = SonioxRealtimeConfig()
    config.transform_realtime_request(_session_update({"transcription": {"prompt": "UN briefing"}}), MODEL)

    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(_session_update({"transcription": {"prompt": "p" * 60_000}}), MODEL)


def test_resending_a_prompt_that_was_left_out_for_its_size_is_not_a_change():
    config: Final = SonioxRealtimeConfig()
    too_long: Final = _session_update({"transcription": {"prompt": "p" * 60_000}})
    config.transform_realtime_request(too_long, MODEL)

    assert config.transform_realtime_request(too_long, MODEL) == ()


def test_a_later_session_update_leaves_the_settings_it_omits_unchanged():
    config: Final = SonioxRealtimeConfig(options=SonioxRealtimeOptions(context={"text": "deployment"}))
    config.transform_realtime_request(
        _session_update(
            {
                "transcription": {
                    "prompt": "UN briefing",
                    "context": {"terms": ["Rafah"], "text": "Security Council"},
                    "enable_speaker_diarization": True,
                }
            }
        ),
        MODEL,
    )

    assert config.transform_realtime_request(_session_update({"transcription": {"prompt": "UN briefing"}}), MODEL) == ()
    assert (
        config.transform_realtime_request(
            _session_update({"transcription": {"context": {"terms": ["Rafah"], "text": "Security Council"}}}), MODEL
        )
        == ()
    )
    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(_session_update({"transcription": {"prompt": None}}), MODEL)


def test_a_later_session_update_that_restates_an_unset_flag_as_false_is_not_a_change():
    config: Final = SonioxRealtimeConfig()

    config.transform_realtime_request(_session_update({"transcription": {"model": MODEL}}), MODEL)

    assert (
        config.transform_realtime_request(
            _session_update(
                {"transcription": {"enable_speaker_diarization": False, "enable_language_identification": False}}
            ),
            MODEL,
        )
        == ()
    )


def test_drop_params_drops_session_settings_changed_after_the_stream_started():
    config: Final = SonioxRealtimeConfig(drop_params=True)
    config.transform_realtime_request(_session_update({"transcription": {"model": MODEL}}), MODEL)

    later: Final = _session_update({"transcription": {"prompt": "UN briefing", "enable_speaker_diarization": True}})

    assert config.transform_realtime_request(later, MODEL) == ()


def test_a_soniox_native_config_frame_is_rejected_without_starting_the_stream():
    config = SonioxRealtimeConfig()

    with pytest.raises(SonioxProtocolError):
        config.transform_realtime_request(json.dumps({"model": "stt-rt-v5", "audio_format": "auto"}), MODEL)
    assert _start_request(config.transform_realtime_request(_append(), MODEL))["sample_rate"] == 24_000


def test_audio_before_session_update_starts_a_default_stream_once_and_rejects_a_later_change():
    config = SonioxRealtimeConfig()

    first = config.transform_realtime_request(_append(), MODEL)
    second = config.transform_realtime_request(_append(), MODEL)
    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(_session_update({"turn_detection": None}), MODEL)

    assert _start_request(first) == {
        "model": MODEL,
        "audio_format": "pcm_s16le",
        "sample_rate": 24_000,
        "num_channels": 1,
        "enable_endpoint_detection": True,
    }
    assert first[1:] == (PCM,)
    assert second == (PCM,)
    assert config.transform_realtime_request(_append(), MODEL) == (PCM,)


@pytest.mark.parametrize(
    ("event_type", "control_frame"),
    [("input_audio_buffer.commit", '{"type":"finalize"}'), ("input_audio_buffer.end", "")],
)
def test_buffer_control_events_map_to_soniox_control_frames(event_type: str, control_frame: str):
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)

    assert config.transform_realtime_request(_event(event_type), MODEL) == (control_frame,)


@pytest.mark.parametrize("event_type", ["response.create", "input_audio_buffer.clear"])
def test_events_with_nothing_to_send_upstream_are_dropped_without_starting_the_stream(event_type: str):
    config = SonioxRealtimeConfig()

    assert config.transform_realtime_request(_event(event_type), MODEL) == ()
    assert _start_request(config.transform_realtime_request(_append(), MODEL))["model"] == MODEL


def _events(config: SonioxRealtimeConfig, tokens: list[dict[str, object]]) -> tuple[OpenAIRealtimeEvents, ...]:
    return tuple(
        config.transform_realtime_response(_response(tokens), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT)["response"]
    )


def test_clear_discards_the_open_turn_and_everything_soniox_finalizes_for_it():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)
    _events(config, [_token("Hel")])

    assert config.transform_realtime_request(_event("input_audio_buffer.clear"), MODEL) == ('{"type":"finalize"}',)
    cleared = _events(config, [_token("lo"), _token("<end>"), _token("<fin>")])
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)
    kept = _events(config, [_token("Bye"), _token("<fin>")])

    assert cleared == ()
    assert kept[-1]["transcript"] == "Bye"


def test_clear_after_a_commit_keeps_the_committed_turn_and_drops_only_audio_sent_after_it():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)
    _events(config, [_token("One")])
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)
    config.transform_realtime_request(_event("input_audio_buffer.clear"), MODEL)

    committed = _events(config, [_token("<fin>")])
    cleared = _events(config, [_token(" two"), _token("<fin>")])
    later = _events(config, [_token("Three"), _token("<end>")])

    assert committed[-1]["transcript"] == "One"
    assert cleared == ()
    assert later[-1]["transcript"] == "Three"


@pytest.mark.parametrize(
    "audio_input",
    [
        {"format": {"type": "audio/pcmu"}},
        {"format": {"type": "audio/pcm", "rate": 24_000, "channels": 2}},
        {"format": {"type": "audio/pcm", "rate": 0}},
    ],
)
def test_unsupported_audio_formats_are_rejected_without_starting_the_stream(audio_input: dict[str, object]):
    config = SonioxRealtimeConfig()

    with pytest.raises(SonioxProtocolError):
        config.transform_realtime_request(_session_update(audio_input), MODEL)
    assert _start_request(config.transform_realtime_request(_append(), MODEL))["sample_rate"] == 24_000


@pytest.mark.parametrize(
    ("audio_input", "sample_rate"),
    [({"format": {"type": "audio/pcm"}}, 24_000), ({"input_audio_format": "pcm16"}, 24_000)],
)
def test_pcm16_without_a_rate_streams_at_the_openai_default_rate(audio_input: dict[str, object], sample_rate: int):
    config = SonioxRealtimeConfig()

    frames = config.transform_realtime_request(_session_update(audio_input), MODEL)

    assert _start_request(frames)["sample_rate"] == sample_rate


def test_validate_environment_sends_the_key_as_a_bearer_header(monkeypatch):
    monkeypatch.setenv("SONIOX_API_KEY", "env-key")
    config = SonioxRealtimeConfig()

    assert config.validate_environment({"x": "y"}, MODEL, "deployment-key") == {
        "x": "y",
        "Authorization": "Bearer deployment-key",
    }
    assert config.validate_environment({}, MODEL) == {"Authorization": "Bearer env-key"}


def test_validate_environment_rejects_a_missing_key(monkeypatch):
    monkeypatch.delenv("SONIOX_API_KEY", raising=False)

    with pytest.raises(ValueError, match="SONIOX_API_KEY"):
        SonioxRealtimeConfig().validate_environment({}, MODEL)


def test_get_complete_url_defaults_to_soniox_and_opens_a_websocket_for_http_bases():
    config = SonioxRealtimeConfig()

    assert config.get_complete_url(None, MODEL) == DEFAULT_SONIOX_REALTIME_URL
    assert config.get_complete_url("wss://proxy.example/ws", MODEL) == "wss://proxy.example/ws"
    assert config.get_complete_url("https://proxy.example/ws?region=eu", MODEL) == "wss://proxy.example/ws?region=eu"
    assert config.get_complete_url("http://localhost:8080/ws", MODEL) == "ws://localhost:8080/ws"
    with pytest.raises(ValueError, match="wss://"):
        config.get_complete_url("ftp://proxy.example/ws", MODEL)


def test_endpoint_detection_emits_one_openai_turn_billed_by_processed_audio():
    transformer = SonioxEventTransformer(drops_originals=False)

    provisional = transformer.transform(_response([_token("Hel", is_final=False)], total_audio_proc_ms=500))
    finals = transformer.transform(
        _response([_token("Hello"), _token(" world"), _token(" next", is_final=False)], total_audio_proc_ms=1500)
    )
    endpoint = transformer.transform(_response([_token("<end>")], total_audio_proc_ms=2000))

    assert _types(provisional) == ["input_audio_buffer.speech_started"]
    item_id = provisional[0]["item_id"]
    assert [(event["type"], event.get("delta")) for event in finals] == [
        ("conversation.item.input_audio_transcription.delta", "Hello"),
        ("conversation.item.input_audio_transcription.delta", " world"),
    ]
    assert _types(endpoint) == [
        "input_audio_buffer.speech_stopped",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert {event["item_id"] for event in (*finals, *endpoint)} == {item_id}
    assert all("speaker" not in event and "language" not in event for event in finals)
    assert endpoint[1]["transcript"] == "Hello world"
    assert "segments" not in endpoint[1]
    assert endpoint[1]["usage"] == {"type": "duration", "seconds": 2.0}
    assert transformer.take_unbilled_usage() is None


def test_manual_finalization_completes_the_turn_without_speech_stopped_and_starts_a_new_item():
    transformer = SonioxEventTransformer(drops_originals=False)

    first = transformer.transform(_response([_token("One"), _token("<fin>")]))
    second = transformer.transform(_response([_token("Two"), _token("<fin>")]))

    assert _types(first) == [
        "input_audio_buffer.speech_started",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert first[-1]["transcript"] == "One"
    assert "usage" not in first[-1]
    assert second[-1]["transcript"] == "Two"
    assert second[0]["item_id"] != first[0]["item_id"]


def test_a_commit_without_speech_answers_with_an_empty_turn_billed_for_the_silence():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)

    events = tuple(
        config.transform_realtime_response(
            _response([_token("<fin>")], total_audio_proc_ms=2000), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
        )["response"]
    )

    assert _types(events) == ["conversation.item.input_audio_transcription.completed"]
    assert events[0]["transcript"] == ""
    assert events[0]["usage"] == {"type": "duration", "seconds": 2.0}
    assert _events(config, [_token("Next"), _token("<end>")])[0]["item_id"] != events[0]["item_id"]


def test_a_commit_soniox_answers_after_its_endpoint_already_ended_the_turn_adds_no_second_turn():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)
    _events(config, [_token("Hello")])
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)

    events = _events(config, [_token("<end>"), _token("<fin>")])

    assert [event["transcript"] for event in events if "transcript" in event] == ["Hello"]


def test_a_server_vad_turn_answers_only_the_oldest_pending_commit():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)
    _events(config, [_token("Hello")])
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)
    config.transform_realtime_request(_append(), MODEL)
    config.transform_realtime_request(_event("input_audio_buffer.commit"), MODEL)

    events = _events(config, [_token("<end>"), _token("<fin>"), _token("<fin>")])

    assert [event["transcript"] for event in events if "transcript" in event] == ["Hello", ""]


def test_a_clear_without_speech_still_answers_nothing():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)
    config.transform_realtime_request(_event("input_audio_buffer.clear"), MODEL)

    assert _events(config, [_token("<fin>")]) == ()


def test_translation_sessions_transcribe_only_the_translated_tokens():
    transformer = SonioxEventTransformer(drops_originals=True)

    events = transformer.transform(
        _response(
            [
                _token("Hola", translation_status="original"),
                _token("Hello", translation_status="translation"),
                _token("<end>"),
            ]
        )
    )

    assert [event.get("delta") for event in events if "delta" in event] == ["Hello"]
    assert events[-1]["transcript"] == "Hello"


def test_translation_sessions_keep_speech_soniox_leaves_untranslated():
    transformer = SonioxEventTransformer(drops_originals=True)

    events = transformer.transform(
        _response(
            [_token("Hola", translation_status="none"), _token(" amigos", translation_status="none"), _token("<end>")]
        )
    )

    assert events[-1]["transcript"] == "Hola amigos"


def test_diarized_tokens_label_each_delta_and_split_the_completed_turn_into_speaker_segments():
    transformer = SonioxEventTransformer(drops_originals=False)

    events = transformer.transform(
        _response(
            [
                _token("Hi", speaker="1", language="en"),
                _token(" doctor", speaker="1", language="en"),
                _token(" Salam", speaker="2", language="fa"),
                _token(" Hi", speaker="1", language="en"),
                _token("<end>"),
            ]
        )
    )

    assert [(event["delta"], event["speaker"], event["language"]) for event in events if "delta" in event] == [
        ("Hi", "1", "en"),
        (" doctor", "1", "en"),
        (" Salam", "2", "fa"),
        (" Hi", "1", "en"),
    ]
    assert events[-1]["transcript"] == "Hi doctor Salam Hi"
    assert events[-1]["segments"] == (
        {"speaker": "1", "language": "en", "text": "Hi doctor"},
        {"speaker": "2", "language": "fa", "text": "Salam"},
        {"speaker": "1", "language": "en", "text": "Hi"},
    )


def test_translation_sessions_announce_speech_on_the_first_spoken_token_before_any_translation():
    transformer = SonioxEventTransformer(drops_originals=True)

    events = transformer.transform(_response([_token("Hol", is_final=False, translation_status="original")]))

    assert _types(events) == ["input_audio_buffer.speech_started"]


def test_provider_errors_surface_as_openai_error_events():
    transformer = SonioxEventTransformer(drops_originals=False)

    events = transformer.transform(json.dumps({"error_code": 401, "error_message": "Invalid API key."}))

    assert events == (
        {"type": "error", "error": {"type": "server_error", "message": "Soniox realtime error 401: Invalid API key."}},
    )


def test_malformed_provider_frames_are_rejected():
    with pytest.raises(SonioxProtocolError):
        SonioxEventTransformer(drops_originals=False).transform('{"tokens": "nope"}')


def test_audio_processed_after_the_last_turn_is_billed_on_session_close():
    config = SonioxRealtimeConfig()
    config.transform_realtime_response(
        _response([_token("Hi"), _token("<end>")], total_audio_proc_ms=1000), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
    )
    config.transform_realtime_response(
        _response([], total_audio_proc_ms=3500), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
    )

    assert config.unbilled_usage_on_session_close(MODEL) == {"type": "duration", "seconds": 2.5}
    assert config.unbilled_usage_on_session_close(MODEL) is None


def test_translation_option_switches_the_config_to_translated_transcripts():
    config = SonioxRealtimeConfig(
        options=SonioxRealtimeOptions(translation={"type": "one_way", "target_language": "en"})
    )

    result = config.transform_realtime_response(
        _response([_token("Hola", translation_status="original"), _token("Hello", translation_status="translation")]),
        MODEL,
        MagicMock(),
        EMPTY_TRANSFORM_INPUT,
    )

    assert [event.get("delta") for event in result["response"] if "delta" in event] == ["Hello"]


def test_stream_time_since_the_start_request_is_billed_on_close_because_soniox_charges_the_whole_stream():
    now = [100.0]
    config = SonioxRealtimeConfig(clock=lambda: now[0])
    config.wrap_backend(_RecordingBackend())
    now[0] = 110.0
    config.transform_realtime_request(_append(), MODEL)
    config.transform_realtime_response(
        _response([_token("Hi"), _token("<end>")], total_audio_proc_ms=5000), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
    )
    now[0] = 130.5

    assert config.unbilled_usage_on_session_close(MODEL) == {"type": "duration", "seconds": 15.5}
    assert config.unbilled_usage_on_session_close(MODEL) is None


def _refusal_after(processed_ms: int, error_code: int = 401) -> SonioxRealtimeConfig:
    now = [100.0]
    config = SonioxRealtimeConfig(clock=lambda: now[0])
    config.transform_realtime_request(_append(), MODEL)
    if processed_ms:
        config.transform_realtime_response(
            _response([_token("Hi")], total_audio_proc_ms=processed_ms), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
        )
    config.transform_realtime_response(
        json.dumps({"error_code": error_code, "error_message": "Soniox error.", "total_audio_proc_ms": processed_ms}),
        MODEL,
        MagicMock(),
        EMPTY_TRANSFORM_INPUT,
    )
    now[0] = 103.0
    return config


@pytest.mark.parametrize("error_code", [400, 401, 402, 403, 408, 429, 500, 503])
def test_an_error_before_any_audio_is_processed_is_a_refused_session_that_bills_nothing(error_code: int):
    config = _refusal_after(processed_ms=0, error_code=error_code)

    refusal = config.session_refusal()
    assert isinstance(refusal, SonioxException)
    assert refusal.status_code == error_code
    assert config.unbilled_usage_on_session_close(MODEL) is None


def test_an_error_after_audio_was_processed_keeps_the_session_a_billed_success():
    config = _refusal_after(processed_ms=1500)

    assert config.session_refusal() is None
    assert config.unbilled_usage_on_session_close(MODEL) == {"type": "duration", "seconds": 3.0}


def _usage_after_five_seconds(
    transcription: dict[str, object], options: SonioxRealtimeOptions | None = None, *, processed_ms: int = 4000
) -> tuple[RealtimeInputAudioTranscriptionUsage | None, RealtimeInputAudioTranscriptionUsage | None]:
    now = [100.0]
    config = SonioxRealtimeConfig(options=options, clock=lambda: now[0])
    config.transform_realtime_request(_session_update({"transcription": transcription}), MODEL)
    config.transform_realtime_response(
        _response([], total_audio_proc_ms=processed_ms), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
    )
    now[0] = 105.0
    return config.unbilled_usage_on_session_close(MODEL), config.unbilled_usage_on_session_close(MODEL)


SENTENCE: Final = "The quick brown fox jumps over the lazy dog near the river bank while engineers discuss invoices. "


# Text tokens in Soniox's usage log for each context on 2026-12-26, less the 5 it logs for a session without one
@pytest.mark.parametrize(
    ("context", "soniox_tokens"),
    [
        (SENTENCE, 49),
        (SENTENCE * 80, 2341),
        ("今日はとても良い天気ですね。会議は午後三時に始まります。" * 20, 580),
        ("Сегодня хорошая погода, встреча начнётся в три часа. " * 20, 481),
        ("THE QUICK BROWN FOX JUMPS OVER " * 10, 270),
        ("4155550123 " * 20, 220),
        ("😀🎉🚀" * 50, 620),
        ({"terms": [f"Term{index}" for index in range(100)]}, 511),
        ({"general": [{"key": "domain", "value": "Healthcare"}, {"key": "topic", "value": "Diabetes visit"}] * 10}, 215),
    ],
    ids=["short", "long", "japanese", "russian", "capitals", "digits", "emoji", "terms", "general"],
)
def test_a_client_context_is_billed_once_at_close_near_the_text_tokens_soniox_logs(
    context: str | dict[str, object], soniox_tokens: int
):
    usage, second_close = _usage_after_five_seconds({"context": context})

    assert usage is not None and usage["type"] == "duration"
    assert usage["seconds"] == 5.0
    assert usage["input_text_tokens"] == pytest.approx(soniox_tokens, rel=0.15)
    assert second_close is None


def test_a_session_closed_before_soniox_processes_any_audio_does_not_bill_its_context():
    usage, _ = _usage_after_five_seconds({"prompt": SENTENCE * 80}, processed_ms=0)

    assert usage == {"type": "duration", "seconds": 5.0}, "Soniox charges for context only once it processes audio"


def test_deployment_context_and_client_prompt_are_both_billed():
    deployment_only, _ = _usage_after_five_seconds({}, SonioxRealtimeOptions(context=SENTENCE))
    both, _ = _usage_after_five_seconds({"prompt": SENTENCE * 3}, SonioxRealtimeOptions(context=SENTENCE))

    assert deployment_only is not None and both is not None
    assert deployment_only["type"] == both["type"] == "duration"
    assert both["input_text_tokens"] > 2 * deployment_only["input_text_tokens"] > 0


def test_translation_terms_are_billed_only_when_the_session_translates():
    transcription: Final = {"context": {"translation_terms": [{"source": "Mr. Smith", "target": "Sr. Smith"}] * 20}}
    translation: Final = {"type": "one_way", "target_language": "es"}

    transcribed, _ = _usage_after_five_seconds(transcription)
    translated, _ = _usage_after_five_seconds(transcription, SonioxRealtimeOptions(translation=translation))

    assert transcribed == {"type": "duration", "seconds": 5.0}
    assert translated is not None and translated["type"] == "duration"
    assert translated["input_text_tokens"] > 100


@pytest.mark.parametrize("transcription", [{}, {"prompt": ""}, {"context": " \n"}, {"context": {"text": None}}])
def test_a_session_whose_context_carries_no_text_is_billed_by_time_alone(transcription: dict[str, object]):
    usage, _ = _usage_after_five_seconds(transcription)

    assert usage == {"type": "duration", "seconds": 5.0}


def test_a_refused_session_does_not_bill_its_context():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_session_update({"transcription": {"prompt": SENTENCE}}), MODEL)
    config.transform_realtime_response(
        json.dumps({"error_code": 401, "error_message": "Soniox error."}), MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT
    )

    assert config.unbilled_usage_on_session_close(MODEL) is None


def test_a_connection_that_never_started_a_stream_bills_nothing():
    now = [100.0]
    config = SonioxRealtimeConfig(clock=lambda: now[0])
    config.wrap_backend(_RecordingBackend())
    now[0] = 160.0

    assert config.unbilled_usage_on_session_close(MODEL) is None


def test_soniox_opts_out_of_deferred_setup_so_client_frames_reach_it_in_order():
    assert SonioxRealtimeConfig().requires_session_configuration()


def test_a_session_update_matching_the_started_stream_is_a_no_op():
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(_append(), MODEL)

    assert (
        config.transform_realtime_request(_session_update({"format": {"type": "audio/pcm", "rate": 24_000}}), MODEL)
        == ()
    )


def _stream_started_at_16khz_in_french_without_vad() -> SonioxRealtimeConfig:
    config = SonioxRealtimeConfig()
    config.transform_realtime_request(
        _session_update(
            {
                "format": {"type": "audio/pcm", "rate": 16_000},
                "transcription": {"language": "fr"},
                "turn_detection": None,
            }
        ),
        MODEL,
    )
    return config


@pytest.mark.parametrize(
    "follow_up",
    [
        {"transcription": {"language": "fr"}},
        {"format": {"type": "audio/pcm", "rate": 16_000}},
        {"format": {"type": "audio/pcm"}},
        {"turn_detection": None},
    ],
)
def test_a_partial_follow_up_update_that_restates_the_stream_is_a_no_op(follow_up: dict[str, object]):
    config = _stream_started_at_16khz_in_french_without_vad()

    assert config.transform_realtime_request(_session_update(follow_up), MODEL) == ()


def test_a_follow_up_update_with_an_unsupported_encoding_is_still_rejected():
    config = _stream_started_at_16khz_in_french_without_vad()

    with pytest.raises(SonioxProtocolError, match="requires pcm16"):
        config.transform_realtime_request(_session_update({"format": {"type": "audio/pcmu"}}), MODEL)


@pytest.mark.parametrize(
    "follow_up",
    [
        {"transcription": {"language": "de"}},
        {"format": {"type": "audio/pcm", "rate": 24_000}},
        {"turn_detection": {"type": "server_vad"}},
    ],
)
def test_a_partial_follow_up_update_that_changes_a_sent_setting_is_rejected(follow_up: dict[str, object]):
    config = _stream_started_at_16khz_in_french_without_vad()

    with pytest.raises(SonioxProtocolError, match="once the stream has started"):
        config.transform_realtime_request(_session_update(follow_up), MODEL)


def test_session_created_event_advertises_the_deployment_model_for_cost_tracking():
    config = SonioxRealtimeConfig(options=SonioxRealtimeOptions(language_hints=("de",)))

    event = config.transform_session_created_event(MODEL, "session_1")

    assert event["session"]["id"] == "session_1"
    assert event["session"]["audio"]["input"]["transcription"] == {"model": MODEL, "language": "de"}


def test_backend_session_start_is_announced_with_the_negotiated_session():
    config = SonioxRealtimeConfig()
    config.transform_session_created_event(MODEL, "session_1")
    config.transform_realtime_request(
        _session_update(
            {
                "format": {"type": "audio/pcm", "rate": 16_000},
                "transcription": {"language": "it"},
                "turn_detection": None,
            }
        ),
        MODEL,
    )

    result = config.transform_realtime_response(SESSION_STARTED_FRAME, MODEL, MagicMock(), EMPTY_TRANSFORM_INPUT)

    assert _types(tuple(result["response"])) == ["session.created"]
    assert result["response"][0]["session"]["id"] == "session_1"
    assert result["response"][0]["session"]["audio"]["input"] == {
        "format": {"type": "audio/pcm", "rate": 16_000},
        "transcription": {"model": MODEL, "language": "it"},
        "turn_detection": None,
    }


def test_provider_config_manager_passes_only_soniox_options_from_deployment_params():
    config = ProviderConfigManager.get_provider_realtime_config(
        MODEL,
        LlmProviders.SONIOX,
        litellm_params={
            "api_key": "secret",
            "model": "soniox/stt-rt-v5",
            "audio_format": "mulaw",
            "language_hints": ["pl"],
            "context": {"terms": ["LiteLLM"]},
            "max_endpoint_delay_ms": 800,
        },
    )

    assert isinstance(config, SonioxRealtimeConfig)
    assert _start_request(config.transform_realtime_request(_append(), MODEL)) == {
        "model": MODEL,
        "audio_format": "pcm_s16le",
        "sample_rate": 24_000,
        "num_channels": 1,
        "enable_endpoint_detection": True,
        "language_hints": ["pl"],
        "context": {"terms": ["LiteLLM"]},
        "max_endpoint_delay_ms": 800,
    }


SEMANTIC_VAD: Final = {"turn_detection": {"type": "semantic_vad", "eagerness": "high"}}


def _soniox_config(drop_params: bool) -> SonioxRealtimeConfig:
    config = ProviderConfigManager.get_provider_realtime_config(MODEL, LlmProviders.SONIOX, drop_params=drop_params)
    assert isinstance(config, SonioxRealtimeConfig)
    return config


def test_unsupported_turn_detection_is_rejected_without_drop_params():
    config = _soniox_config(drop_params=False)

    with pytest.raises(SonioxProtocolError, match="Set drop_params to use server_vad instead"):
        config.transform_realtime_request(_session_update(SEMANTIC_VAD), MODEL)


def test_unsupported_turn_detection_falls_back_to_endpoint_detection_with_drop_params():
    config = _soniox_config(drop_params=True)

    frames = config.transform_realtime_request(_session_update(SEMANTIC_VAD), MODEL)

    assert _start_request(frames)["enable_endpoint_detection"] is True
    assert config.transform_realtime_request(_session_update(SEMANTIC_VAD), MODEL) == ()


def test_a_follow_up_with_unsupported_turn_detection_is_rejected_without_drop_params():
    config = _soniox_config(drop_params=False)
    config.transform_realtime_request(_append(), MODEL)

    with pytest.raises(SonioxProtocolError, match="Set drop_params to use server_vad instead"):
        config.transform_realtime_request(_session_update(SEMANTIC_VAD), MODEL)


class _RecordingBackend:
    def __init__(self) -> None:
        self.sent: Final[list[str | bytes]] = []
        self.upstream: Final[asyncio.Queue[str | Exception]] = asyncio.Queue()
        self.entered = False
        self.exited = False
        self.closed = False

    async def __aenter__(self) -> "_RecordingBackend":
        self.entered = True
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        self.exited = True

    async def send(self, message: str | bytes) -> None:
        self.sent.append(message)

    async def recv(self, decode: bool | None = None) -> str | bytes:
        frame = await self.upstream.get()
        if isinstance(frame, Exception):
            raise frame
        return frame

    async def close(self) -> None:
        self.closed = True


class _BrokenBackend(_RecordingBackend):
    async def send(self, message: str | bytes) -> None:
        raise ConnectionError("upstream gone")


@pytest.mark.asyncio
async def test_keepalive_is_sent_only_while_the_client_is_idle_and_stops_after_end_of_stream():
    now = [0.0]
    ticks: asyncio.Queue[float] = asyncio.Queue()

    async def sleep(_: float) -> None:
        now[0] = await ticks.get()

    async def tick(at: float) -> None:
        await ticks.put(at)
        for _ in range(5):
            await asyncio.sleep(0)

    inner = _RecordingBackend()
    backend = SonioxRealtimeBackend(inner, keepalive_interval=5.0, clock=lambda: now[0], sleep=sleep)

    async with backend:
        await tick(5.0)
        assert inner.sent == ['{"type":"keepalive"}']
        now[0] = 7.0
        await backend.send(PCM)
        await tick(10.0)
        assert inner.sent == ['{"type":"keepalive"}', PCM]
        await backend.send("")
        await tick(30.0)
        assert inner.sent == ['{"type":"keepalive"}', PCM, ""]

    assert inner.entered and inner.exited


@pytest.mark.asyncio
async def test_backend_announces_the_session_once_the_start_request_is_sent_while_relaying_upstream_frames():
    inner = _RecordingBackend()
    backend = SonioxRealtimeBackend(inner)

    async with backend:
        pending = asyncio.create_task(backend.recv())
        await backend.send('{"type":"keepalive"}')
        await asyncio.sleep(0)
        assert not pending.done()
        await backend.send('{"model":"stt-rt-v5"}')
        assert await pending == SESSION_STARTED_FRAME
        await backend.send('{"model":"ignored-second-config"}')
        await inner.upstream.put('{"tokens":[]}')
        assert await backend.recv() == '{"tokens":[]}'


@pytest.mark.asyncio
async def test_backend_relays_upstream_frames_that_arrive_before_the_session_starts():
    inner = _RecordingBackend()

    async with SonioxRealtimeBackend(inner) as backend:
        await inner.upstream.put('{"error_code":401,"error_message":"Invalid API key."}')

        assert await backend.recv() == '{"error_code":401,"error_message":"Invalid API key."}'


@pytest.mark.asyncio
async def test_a_cancelled_read_loses_no_frames_and_upstream_errors_reach_the_reader():
    inner = _RecordingBackend()

    async with SonioxRealtimeBackend(inner) as backend:
        cancelled = asyncio.create_task(backend.recv())
        await asyncio.sleep(0)
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        await inner.upstream.put('{"tokens":[]}')
        await inner.upstream.put(ConnectionError("upstream closed"))

        assert await backend.recv() == '{"tokens":[]}'
        with pytest.raises(ConnectionError, match="upstream closed"):
            await backend.recv()


@pytest.mark.asyncio
async def test_closing_the_backend_cancels_pending_reads_and_closes_upstream():
    inner = _RecordingBackend()
    backend = SonioxRealtimeBackend(inner)
    await backend.__aenter__()
    pending = asyncio.create_task(backend.recv())
    await backend.send('{"model":"stt-rt-v5"}')
    assert await pending == SESSION_STARTED_FRAME

    await backend.close()
    await inner.upstream.put('{"tokens":[]}')
    await asyncio.sleep(0)

    assert inner.closed
    assert inner.upstream.qsize() == 1


@pytest.mark.asyncio
async def test_keepalive_stops_after_the_upstream_rejects_a_send():
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        await asyncio.sleep(0)

    async with SonioxRealtimeBackend(_BrokenBackend(), keepalive_interval=0.0, sleep=sleep):
        for _ in range(5):
            await asyncio.sleep(0)

    assert sleeps == [0.0]
