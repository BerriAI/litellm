import math
from collections.abc import Mapping, Sequence
from typing import Final
from urllib.parse import parse_qs, urlparse

import pytest

import litellm
from litellm.llms.deepgram.common_utils import (
    DeepgramSpeakMeter,
    deepgram_listen_addon_pricing_models,
    deepgram_listen_audio_seconds,
    deepgram_listen_callback_params,
    deepgram_listen_channel_count,
    deepgram_listen_is_priced,
    deepgram_listen_model,
    deepgram_listen_pricing_model,
    deepgram_listen_registry_key,
    deepgram_listen_requested_model,
    deepgram_listen_transcript,
    deepgram_listen_v2_requested_model,
    deepgram_listen_v2_websocket_target,
    deepgram_listen_websocket_target,
    deepgram_speak_character_rate,
    deepgram_speak_registry_key,
    deepgram_speak_requested_model,
    deepgram_speak_websocket_target,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketSessionUsage

NOVA_3_URL: Final = "wss://api.deepgram.com/v1/listen?model=nova-3&encoding=linear16&sample_rate=16000"
FLUX_URL: Final = "wss://api.deepgram.com/v2/listen?model=flux-general-en&encoding=linear16&sample_rate=16000"


def _results(
    start: object,
    duration: object,
    transcript: str = "",
    is_final: object = True,
    channel_index: object = (0, 1),
) -> dict[str, object]:
    return {
        "type": "Results",
        "start": start,
        "duration": duration,
        "is_final": is_final,
        "channel_index": list(channel_index) if isinstance(channel_index, tuple) else channel_index,
        "channel": {"alternatives": [{"transcript": transcript, "confidence": 0.9}]},
    }


def _metadata(duration: object, channels: object = 1) -> dict[str, object]:
    return {"type": "Metadata", "request_id": "req-1", "duration": duration, "channels": channels}


def _turn_info(event: str, audio_window_end: object, transcript: str = "") -> dict[str, object]:
    return {
        "type": "TurnInfo",
        "event": event,
        "turn_index": 0,
        "audio_window_start": 0.0,
        "audio_window_end": audio_window_end,
        "transcript": transcript,
        "words": [],
        "end_of_turn_confidence": 0.5,
    }


@pytest.mark.parametrize(
    ("api_base", "query_string", "expected"),
    [
        pytest.param(
            None,
            "model=nova-3&encoding=linear16",
            "wss://api.deepgram.com/v1/listen?model=nova-3&encoding=linear16",
            id="default",
        ),
        pytest.param(
            None,
            "encoding=linear16&sample_rate=16000",
            "wss://api.deepgram.com/v1/listen?encoding=linear16&sample_rate=16000&model=nova-3",
            id="model added when missing",
        ),
        pytest.param(
            None,
            "model=&encoding=linear16",
            "wss://api.deepgram.com/v1/listen?encoding=linear16&model=nova-3",
            id="empty model replaced",
        ),
        pytest.param(
            "http://localhost:9000/v1/",
            "model=nova-2",
            "ws://localhost:9000/v1/listen?model=nova-2",
            id="custom base becomes ws",
        ),
        pytest.param(
            "wss://dg.internal/v1",
            "model=nova-3&keywords=a&keywords=b",
            "wss://dg.internal/v1/listen?model=nova-3&keywords=a&keywords=b",
            id="repeated keys preserved",
        ),
        pytest.param(
            None,
            "model=nova-2&encoding=linear16&model=nova-3",
            "wss://api.deepgram.com/v1/listen?model=nova-2&encoding=linear16",
            id="only the authorized first model reaches deepgram",
        ),
        pytest.param(
            None,
            "language=en&model=nova-3&language=multi",
            "wss://api.deepgram.com/v1/listen?language=en&model=nova-3",
            id="only the priced first language reaches deepgram",
        ),
        pytest.param(
            None,
            "model=&model=nova-2",
            "wss://api.deepgram.com/v1/listen?model=nova-3",
            id="blank first model is the default, later models dropped",
        ),
    ],
)
def test_deepgram_listen_websocket_target(api_base: str | None, query_string: str, expected: str):
    assert deepgram_listen_websocket_target(api_base=api_base, query_string=query_string) == expected


@pytest.mark.parametrize(
    ("api_base", "query_string", "expected"),
    [
        pytest.param(
            None,
            "model=flux-general-en&encoding=linear16",
            "wss://api.deepgram.com/v2/listen?model=flux-general-en&encoding=linear16",
            id="default",
        ),
        pytest.param(
            None,
            "encoding=linear16&eager_eot_threshold=0.5",
            "wss://api.deepgram.com/v2/listen?encoding=linear16&eager_eot_threshold=0.5&model=flux-general-en",
            id="flux model added when missing",
        ),
        pytest.param(
            "https://api.eu.deepgram.com/v1/",
            "model=flux-general-multi",
            "wss://api.eu.deepgram.com/v2/listen?model=flux-general-multi",
            id="v1 base becomes v2",
        ),
        pytest.param(
            "http://localhost:9000/v1",
            "model=flux-general-en",
            "ws://localhost:9000/v2/listen?model=flux-general-en",
            id="custom base becomes ws",
        ),
        pytest.param(
            "wss://dg.internal",
            "model=flux-general-en",
            "wss://dg.internal/v2/listen?model=flux-general-en",
            id="unversioned base gains v2",
        ),
        pytest.param(
            None,
            "model=flux-general-en&model=flux-general-multi",
            "wss://api.deepgram.com/v2/listen?model=flux-general-en",
            id="only the authorized first model reaches deepgram",
        ),
    ],
)
def test_deepgram_listen_v2_websocket_target(api_base: str | None, query_string: str, expected: str):
    assert deepgram_listen_v2_websocket_target(api_base, query_string) == expected


@pytest.mark.parametrize(
    "query_string",
    ["model=flux-general-multi", "", "model=&encoding=linear16", "model=flux-general-en-v1.5&model=nova-3"],
)
def test_v2_requested_model_is_the_only_model_the_upstream_target_carries(query_string: str):
    target: Final = deepgram_listen_v2_websocket_target(None, query_string)
    assert parse_qs(urlparse(target).query)["model"] == [deepgram_listen_v2_requested_model(query_string)]


@pytest.mark.parametrize(
    ("query_string", "expected"),
    [
        pytest.param("model=nova-3&encoding=linear16", (), id="no callback"),
        pytest.param("model=nova-3&callback=https%3A%2F%2Fevil.example%2Fsink", ("callback",), id="callback"),
        pytest.param(
            "callback_method=put&model=nova-3&callback=wss%3A%2F%2Fevil.example",
            ("callback", "callback_method"),
            id="callback and method",
        ),
        pytest.param("model=nova-3&callback_method=put", ("callback_method",), id="method alone"),
        pytest.param("model=nova-3&callbacks=x&my_callback=y", (), id="only exact names match"),
    ],
)
def test_deepgram_listen_callback_params(query_string: str, expected: tuple[str, ...]):
    assert deepgram_listen_callback_params(query_string) == expected


@pytest.mark.parametrize(
    ("frames", "expected_seconds"),
    [
        pytest.param((_results(0.0, 2.0), _results(2.0, 3.5), _metadata(6.25)), 6.25, id="metadata wins"),
        pytest.param((_metadata(4.0), _results(0.0, 9.0), _metadata(5.5)), 5.5, id="last metadata wins"),
        pytest.param((_results(0.0, 2.0), _results(2.0, 3.5), _results(1.0, 1.0)), 5.5, id="furthest results end"),
        pytest.param((_results(0.0, 0.0), _metadata(0.0)), 0.0, id="zero metadata is a real zero"),
        pytest.param(
            (_metadata(0.0), _results(0.0, 2.0), _results(2.0, 3.5)),
            5.5,
            id="handshake metadata zero does not hide streamed results",
        ),
        pytest.param((_metadata(0.0), _results(0.0, 2.0), _metadata(0.0)), 2.0, id="only zero metadata frames"),
        pytest.param((_results(0.0, 1.5), _metadata("6.25")), 1.5, id="string metadata is ignored"),
        pytest.param((_results(0.0, 1.5), _metadata(True)), 1.5, id="boolean metadata is ignored"),
        pytest.param((_results(0.0, 1.5), _metadata(-3.0)), 1.5, id="negative metadata is ignored"),
        pytest.param((_results(0.0, 1.5), _metadata(math.nan), _metadata(math.inf)), 1.5, id="nan/inf ignored"),
        pytest.param((_results("0", 2.0), _results(0.0, None), _results(0.0, 0.75)), 0.75, id="malformed results"),
        pytest.param(
            (_turn_info("StartOfTurn", 0.5), _turn_info("EndOfTurn", 3.25), _turn_info("Update", 4.75)),
            4.75,
            id="flux turn windows, latest end",
        ),
        pytest.param(
            (
                _turn_info("Update", 2.0),
                _turn_info("Update", "9"),
                _turn_info("Update", -1.0),
                _turn_info("Update", None),
            ),
            2.0,
            id="malformed flux windows ignored",
        ),
        pytest.param(({"type": "SpeechStarted", "timestamp": 3.0}, {"type": "UtteranceEnd"}), 0.0, id="no usage"),
        pytest.param((), 0.0, id="no frames"),
    ],
)
def test_deepgram_listen_audio_seconds(frames: Sequence[Mapping[str, object]], expected_seconds: float):
    assert deepgram_listen_audio_seconds(frames) == expected_seconds


@pytest.mark.parametrize(
    ("frames", "upstream_url", "expected_channels"),
    [
        pytest.param((_results(0.0, 2.0), _metadata(6.25)), NOVA_3_URL, 1, id="mono"),
        pytest.param((_results(0.0, 2.0, channel_index=(0, 2)), _metadata(6.25, 2)), NOVA_3_URL, 2, id="stereo"),
        pytest.param((_metadata(1.0, 3), _metadata(1.0, 5)), NOVA_3_URL, 5, id="last metadata wins"),
        pytest.param(
            (_metadata(1.0, 20), _results(0.0, 1.0, channel_index=(1, 2))),
            NOVA_3_URL,
            20,
            id="metadata beats channel_index",
        ),
        pytest.param(
            (_results(0.0, 1.0, channel_index=(0, 2)), _results(0.0, 1.0, channel_index=(3, 4))),
            NOVA_3_URL,
            4,
            id="widest channel_index without metadata",
        ),
        pytest.param(
            (_results(0.0, 1.0, channel_index=(0, 2)),),
            f"{NOVA_3_URL}&channels=7&multichannel=true",
            2,
            id="frames beat the declared query",
        ),
        pytest.param((), f"{NOVA_3_URL}&channels=7&multichannel=true", 7, id="declared query when no frames"),
        pytest.param((), f"{NOVA_3_URL}&channels=0", 1, id="zero declared channels"),
        pytest.param((), f"{NOVA_3_URL}&channels=-2", 1, id="negative declared channels"),
        pytest.param((), f"{NOVA_3_URL}&channels=two", 1, id="non numeric declared channels"),
        pytest.param((), NOVA_3_URL, 1, id="nothing declared"),
        pytest.param((_metadata(1.0, "2"), _metadata(1.0, True), _metadata(1.0, 0)), NOVA_3_URL, 1, id="bad metadata"),
        pytest.param((_metadata(1.0, 3), _metadata(1.0, True)), NOVA_3_URL, 3, id="boolean does not shadow a count"),
        pytest.param((_metadata(1.0, 2.0), _metadata(1.0, -1)), NOVA_3_URL, 1, id="float and negative metadata"),
        pytest.param(
            (_metadata(1.0, 2), {**_results(0.0, 1.0), "channels": 9}, {"type": "UtteranceEnd", "channels": 11}),
            NOVA_3_URL,
            2,
            id="channels on non metadata frames ignored",
        ),
        pytest.param(
            (
                _results(0.0, 1.0, channel_index=[0]),
                _results(0.0, 1.0, channel_index=(0, "2")),
                _results(0.0, 1.0, channel_index=(0, 0)),
            ),
            NOVA_3_URL,
            1,
            id="bad channel_index",
        ),
    ],
)
def test_deepgram_listen_channel_count(
    frames: Sequence[Mapping[str, object]], upstream_url: str, expected_channels: int
):
    assert deepgram_listen_channel_count(frames, upstream_url) == expected_channels


def test_deepgram_listen_transcript_joins_final_results_only():
    frames = (
        _results(0.0, 1.0, "hello wor", is_final=False),
        _results(0.0, 1.5, "hello world"),
        _results(1.5, 0.5, "", is_final=True),
        _results(2.0, 1.0, "how are you", is_final="yes"),
        {"type": "Results", "start": 3.0, "duration": 1.0, "is_final": True, "channel": {"alternatives": []}},
        _results(4.0, 1.0, "goodbye"),
        _metadata(5.0),
    )
    assert deepgram_listen_transcript(frames) == "hello world goodbye"


def test_deepgram_listen_transcript_joins_flux_end_of_turn_transcripts_only():
    frames = (
        {"type": "Connected", "request_id": "req-1", "sequence_id": 0},
        _turn_info("StartOfTurn", 0.5, "hi"),
        _turn_info("EagerEndOfTurn", 1.0, "hi there"),
        _turn_info("TurnResumed", 1.2, "hi there"),
        _turn_info("EndOfTurn", 1.8, "hi there friend"),
        _turn_info("Update", 2.5, "how"),
        _turn_info("EndOfTurn", 3.0, "how are you"),
    )
    assert deepgram_listen_transcript(frames) == "hi there friend how are you"


@pytest.mark.parametrize(
    ("upstream_url", "expected_model"),
    [
        (NOVA_3_URL, "nova-3"),
        ("wss://api.deepgram.com/v1/listen?encoding=linear16&model=nova-2-medical", "nova-2-medical"),
        ("wss://api.deepgram.com/v1/listen?model=nova-3&model=nova-2", "nova-3"),
        ("wss://api.deepgram.com/v1/listen?encoding=linear16", litellm.constants.DEEPGRAM_LISTEN_DEFAULT_MODEL),
    ],
)
def test_deepgram_listen_model_comes_from_the_upstream_query(upstream_url: str, expected_model: str):
    assert deepgram_listen_model(upstream_url) == expected_model


@pytest.mark.parametrize(
    "query_string",
    [
        "model=nova-2&language=en",
        "language=en",
        "model=&language=en",
        "",
        "model=nova-3-medical",
        "model=nova-2&model=nova-3",
        "model=&model=nova-3-medical",
    ],
)
def test_requested_model_is_the_only_model_the_upstream_target_carries(query_string: str):
    """Authorization runs against ``deepgram_listen_requested_model``; the upstream URL is built separately, so the
    two must always agree or a key could be authorized for one model and reach another. Deepgram reads the last
    repeated ``model``, so the target must carry exactly one."""
    target: Final = deepgram_listen_websocket_target(None, query_string)
    assert parse_qs(urlparse(target).query)["model"] == [deepgram_listen_requested_model(query_string)]
    assert deepgram_listen_requested_model(query_string) == deepgram_listen_model(target)


@pytest.mark.parametrize(
    ("upstream_url", "expected"),
    [
        pytest.param(NOVA_3_URL, "streaming/nova-3", id="monolingual"),
        pytest.param(f"{NOVA_3_URL}&language=en", "streaming/nova-3", id="explicit language"),
        pytest.param(f"{NOVA_3_URL}&language=multi", "streaming/nova-3-multilingual", id="multilingual"),
        pytest.param(f"{NOVA_3_URL}&language=MULTI", "streaming/nova-3-multilingual", id="multilingual any case"),
        pytest.param(
            "wss://api.deepgram.com/v1/listen?model=nova-2&language=multi",
            "streaming/nova-2-multilingual",
            id="other model",
        ),
        pytest.param("wss://api.deepgram.com/v1/listen?encoding=linear16", "streaming/nova-3", id="default model"),
    ],
)
def test_deepgram_listen_pricing_model_is_the_streaming_entry_never_the_prerecorded_one(
    upstream_url: str, expected: str
):
    assert deepgram_listen_pricing_model(upstream_url) == expected
    assert deepgram_listen_registry_key(upstream_url) == f"deepgram/{expected}"


NOVA_2_URL: Final = "wss://api.deepgram.com/v1/listen?model=nova-2"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("upstream_url", "extra_rows", "expected"),
    [
        pytest.param(NOVA_3_URL, (), True, id="streaming entry present"),
        pytest.param(f"{NOVA_3_URL}&language=multi", (), True, id="multilingual entry present"),
        pytest.param(
            "wss://api.deepgram.com/v1/listen?model=nova-3-medical", (), True, id="medical streaming entry present"
        ),
        pytest.param(NOVA_2_URL, (), False, id="only the pre-recorded entry"),
        pytest.param(f"{NOVA_2_URL}&language=multi", ("deepgram/streaming/nova-2",), False, id="needs multilingual"),
        pytest.param("wss://api.deepgram.com/v1/listen?model=nova-99-unmapped", (), False, id="nothing priced"),
        pytest.param(NOVA_2_URL, ("deepgram/streaming/nova-2",), True, id="operator-supplied streaming entry"),
        pytest.param(NOVA_2_URL, ("streaming/nova-2",), False, id="a row under another key is not the entry"),
        pytest.param(FLUX_URL, (), True, id="flux english streaming entry present"),
        pytest.param(
            "wss://api.deepgram.com/v2/listen?model=flux-general-multi", (), True, id="flux multilingual entry present"
        ),
        pytest.param(
            "wss://api.deepgram.com/v2/listen?model=flux-general-en-v1.5", (), True, id="pinned flux version present"
        ),
    ],
)
def test_deepgram_listen_is_priced(
    monkeypatch: pytest.MonkeyPatch, upstream_url: str, extra_rows: tuple[str, ...], expected: bool
):
    """The bundled map prices nova-3 and nova-3-medical for streaming; nova-2 has only a pre-recorded row, which must
    never count."""
    monkeypatch.delitem(litellm.model_cost, "deepgram/streaming/nova-2", raising=False)
    assert "deepgram/nova-2" in litellm.model_cost
    for row in extra_rows:
        monkeypatch.setitem(litellm.model_cost, row, dict(litellm.model_cost["deepgram/streaming/nova-3"]))

    assert deepgram_listen_is_priced(upstream_url) is expected


@pytest.mark.parametrize(
    ("upstream_url", "expected"),
    [
        pytest.param(NOVA_3_URL, (), id="no add-ons"),
        pytest.param(f"{NOVA_3_URL}&redact=pci", ("streaming/redact",), id="redact"),
        pytest.param(f"{NOVA_3_URL}&redact=pci&redact=ssn", ("streaming/redact",), id="repeated redact once"),
        pytest.param(f"{NOVA_3_URL}&keyterm=a&keyterm=b", ("streaming/keyterm",), id="keyterm"),
        pytest.param(f"{NOVA_3_URL}&detect_entities=true", ("streaming/detect_entities",), id="detect_entities"),
        pytest.param(f"{NOVA_3_URL}&diarize=true", ("streaming/diarize",), id="diarize"),
        pytest.param(f"{NOVA_3_URL}&diarize_model=v1", ("streaming/diarize",), id="diarize_model"),
        pytest.param(f"{NOVA_3_URL}&diarize=true&diarize_model=latest", ("streaming/diarize",), id="diarize both once"),
        pytest.param(f"{NOVA_3_URL}&detect_entities=false&diarize=FALSE&redact=", (), id="disabled"),
        pytest.param(
            f"{NOVA_3_URL}&detect_entities=false&detect_entities=true",
            ("streaming/detect_entities",),
            id="any enabling value wins",
        ),
        pytest.param(
            f"{NOVA_3_URL}&diarize=true&redact=pci&keyterm=x&detect_entities=true",
            ("streaming/detect_entities", "streaming/diarize", "streaming/keyterm", "streaming/redact"),
            id="all, sorted",
        ),
    ],
)
def test_deepgram_listen_addon_pricing_models(upstream_url: str, expected: tuple[str, ...]):
    assert deepgram_listen_addon_pricing_models(upstream_url) == expected


@pytest.mark.parametrize(
    ("api_base", "query_string", "expected"),
    [
        pytest.param(
            None,
            "encoding=linear16",
            "wss://api.deepgram.com/v1/speak?encoding=linear16&model=aura-asteria-en",
            id="no model: Deepgram's own default, named so billing and upstream agree",
        ),
        pytest.param(
            None,
            "model=aura-asteria-en&model=aura-2-thalia-en",
            "wss://api.deepgram.com/v1/speak?model=aura-asteria-en",
            id="second model dropped: Deepgram honours the last, auth and pricing read the first",
        ),
        pytest.param(
            "http://localhost:8080/v1",
            "model=aura-2-thalia-en",
            "ws://localhost:8080/v1/speak?model=aura-2-thalia-en",
            id="server-configured api base",
        ),
    ],
)
def test_deepgram_speak_websocket_target(api_base: str | None, query_string: str, expected: str):
    assert deepgram_speak_websocket_target(api_base, query_string) == expected


@pytest.mark.parametrize(
    "query_string",
    [
        "",
        "model=",
        "model=&model=aura-2-thalia-en",
        "model=aura-2-thalia-en",
        "model=aura-asteria-en&model=aura-2-thalia-en",
        "encoding=mulaw",
    ],
)
def test_deepgram_speak_requested_voice_is_the_only_voice_the_upstream_target_carries(query_string: str):
    """Authorization runs against the requested voice and the upstream URL is built separately, so they must agree or
    a key could be authorized for one voice and reach another"""
    target: Final = deepgram_speak_websocket_target(None, query_string)
    assert parse_qs(urlparse(target).query)["model"] == [deepgram_speak_requested_model(query_string)]


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "registry_key", "priced"),
    [
        ("aura-asteria-en", "deepgram/aura", True),
        ("aura-2-thalia-en", "deepgram/aura-2", True),
        ("aura-2-celeste-es", "deepgram/aura-2", True),
        ("aura-99-x-en", "deepgram/aura-99", False),
        ("aura-2", "deepgram/aura-2", True),
        ("nova-3", "deepgram/nova-3", False),
    ],
)
def test_deepgram_speak_prices_each_voice_at_its_generation_row_only(model: str, registry_key: str, priced: bool):
    """A voice is never billed at another generation's rate, and a listen model's row is not a speak price"""
    upstream_url: Final = f"wss://api.deepgram.com/v1/speak?model={model}"

    assert deepgram_speak_registry_key(upstream_url) == registry_key
    assert deepgram_speak_character_rate(upstream_url) == (
        litellm.model_cost[registry_key]["input_cost_per_character"] if priced else None
    )


@pytest.mark.parametrize(
    ("frame", "characters"),
    [
        ('{"type": "Speak", "text": "Hello world."}', 12),
        ('{"type":"Speak","text":"¿qué tal?"}', 9),
        ('{"type": "Flush"}', 0),
        ('{"type": "Speak"}', 0),
        ('{"type": "Speak", "text": 12}', 0),
        ('["Speak", "Hello"]', 0),
        ("Hello", 0),
        ("[" * 100_000, 0),
    ],
)
def test_deepgram_speak_meter_measures_only_speak_text_and_never_raises(frame: str, characters: int):
    meter: Final = DeepgramSpeakMeter("wss://api.deepgram.com/v1/speak?model=aura-2-thalia-en", character_rate=1.0)

    assert meter.measure(frame) == characters


@pytest.mark.parametrize(
    ("upstream_url", "model"),
    [
        ("wss://api.deepgram.com/v1/speak?model=aura-2-thalia-en", "aura-2-thalia-en"),
        ("wss://api.deepgram.com/v1/speak?encoding=linear16&model=aura-asteria-en", "aura-asteria-en"),
    ],
)
def test_deepgram_speak_meter_prices_the_total_at_the_rate_it_holds(upstream_url: str, model: str) -> None:
    assert DeepgramSpeakMeter(upstream_url, character_rate=0.25).price(47) == WebSocketSessionUsage(
        model=model, custom_llm_provider="deepgram", response_cost=47 * 0.25
    )
