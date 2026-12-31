import base64
import json
import os
from datetime import datetime
from types import MappingProxyType
from typing import Final, Literal, cast

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.model_cost_table import AliasedCostEntry
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.vertex_ai.audio_transcription.gemini_transcribe_transformation import (
    VertexGeminiAudioTranscriptionConfig,
)
from litellm.llms.vertex_ai.audio_transcription.transformation import (
    VertexAIAudioTranscriptionConfig,
)
from litellm.llms.vertex_ai.common_utils import VertexAIError, vertex_ai_keeps_speaker_labels_with_custom_vocabulary
from litellm.types.llms.vertex_ai import VERTEX_CREDENTIALS_TYPES
from litellm.types.utils import LlmProviders, TranscriptionResponse, TranscriptionUsageTokensObject
from litellm.utils import ProviderConfigManager, get_optional_params_transcription

AUDIO_BYTES = b"fake-audio-bytes"
MALFORMED_DIARIZE_VALUES = ["maybe", "2", 2, 1.5, ["true"]]
TRANSCRIPT_TEXT = (
    "Four score and seven years ago our fathers brought forth on this continent, a new nation, "
    "conceived in Liberty, and dedicated to the proposition that all men are created equal. "
    "Now we are engaged in a great civil war, testing whether that nation, or any nation so "
    "conceived and so dedicated, can long endure."
)
GENERATE_CONTENT_RESPONSE = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {
                        "text": TRANSCRIPT_TEXT,
                        "audioTranscription": {"text": TRANSCRIPT_TEXT},
                    }
                ],
            },
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 440,
        "candidatesTokenCount": 62,
        "totalTokenCount": 502,
        "trafficType": "ON_DEMAND",
        "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 440}],
        "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 62}],
    },
    "modelVersion": "gemini-3.5-transcribe-preview",
    "createTime": "2026-08-29T07:25:27.591648Z",
    "responseId": "Z4mSaqCOJL-O4_UP0aSh4Aw",
}


@pytest.fixture
def config():
    return VertexGeminiAudioTranscriptionConfig()


class TestProviderRouting:
    @pytest.mark.parametrize(
        "model",
        [
            "gemini-3.5-transcribe-preview",
            "gemini-3.5-transcribe-live-preview",
            "vertex_ai/gemini-3.5-transcribe-preview",
        ],
    )
    def test_gemini_transcribe_models_use_generate_content_config(self, model):
        provider_config = ProviderConfigManager.get_provider_audio_transcription_config(
            model=model,
            provider=LlmProviders.VERTEX_AI,
        )
        assert isinstance(provider_config, VertexGeminiAudioTranscriptionConfig)

    @pytest.mark.parametrize("model", ["chirp_2", "chirp_3", "long-form", "gemini-2.5-flash"])
    def test_other_vertex_models_keep_speech_to_text_config(self, model):
        provider_config = ProviderConfigManager.get_provider_audio_transcription_config(
            model=model,
            provider=LlmProviders.VERTEX_AI,
        )
        assert isinstance(provider_config, VertexAIAudioTranscriptionConfig)
        assert not isinstance(provider_config, VertexGeminiAudioTranscriptionConfig)


class TestGetCompleteUrl:
    @pytest.fixture(autouse=True)
    def _clear_ambient_vertex_location(self, monkeypatch):
        monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
        monkeypatch.delenv("VERTEX_LOCATION", raising=False)

    def test_defaults_to_global_location(self, config):
        url = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="gemini-3.5-transcribe-preview",
            optional_params={},
            litellm_params={"vertex_project": "test-project"},
        )
        assert url == (
            "https://aiplatform.googleapis.com/v1/projects/test-project/locations/global"
            "/publishers/google/models/gemini-3.5-transcribe-preview:generateContent"
        )

    def test_explicit_location_is_honored(self, config):
        url = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="gemini-3.5-transcribe-preview",
            optional_params={},
            litellm_params={"vertex_project": "test-project", "vertex_location": "us-central1"},
        )
        assert url == (
            "https://us-central1-aiplatform.googleapis.com/v1/projects/test-project/locations/us-central1"
            "/publishers/google/models/gemini-3.5-transcribe-preview:generateContent"
        )

    def test_model_prefix_is_stripped(self, config):
        url = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="vertex_ai/gemini-3.5-transcribe-preview",
            optional_params={},
            litellm_params={"vertex_project": "test-project"},
        )
        assert "/models/gemini-3.5-transcribe-preview:generateContent" in url
        assert "vertex_ai/" not in url

    def test_api_base_override(self, config):
        url = config.get_complete_url(
            api_base="http://localhost:8080/",
            api_key=None,
            model="gemini-3.5-transcribe-preview",
            optional_params={},
            litellm_params={"vertex_project": "test-project"},
        )
        assert url == (
            "http://localhost:8080/v1/projects/test-project/locations/global"
            "/publishers/google/models/gemini-3.5-transcribe-preview:generateContent"
        )

    @pytest.mark.parametrize("malicious_location", ["attacker.example/", "evil.com#", "US", "us/../.."])
    def test_malicious_location_is_rejected(self, config, malicious_location):
        with pytest.raises(VertexAIError):
            config.get_complete_url(
                api_base=None,
                api_key=None,
                model="gemini-3.5-transcribe-preview",
                optional_params={},
                litellm_params={"vertex_project": "test-project", "vertex_location": malicious_location},
            )

    @pytest.mark.parametrize("malicious_project", ["proj/../../locations", "proj#frag", "proj?a=b", "proj space"])
    def test_malicious_project_is_rejected(self, config, malicious_project):
        with pytest.raises(VertexAIError):
            config.get_complete_url(
                api_base=None,
                api_key=None,
                model="gemini-3.5-transcribe-preview",
                optional_params={},
                litellm_params={"vertex_project": malicious_project},
            )


class TestTransformRequest:
    def test_request_body_shape(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={},
            litellm_params={},
        )
        assert request_data.files is None
        assert request_data.data == {
            "contents": (
                {
                    "role": "user",
                    "parts": (
                        {
                            "inlineData": {
                                "mimeType": "audio/wav",
                                "data": base64.b64encode(AUDIO_BYTES).decode("utf-8"),
                            }
                        },
                    ),
                },
            ),
            "generationConfig": {"audioTranscriptionConfig": {}},
        }

    @pytest.mark.parametrize(
        "language,expected_language_codes",
        [
            ("en", ("en-US",)),
            ("en-US", ("en-US",)),
            ("fr", ("fr-FR",)),
        ],
    )
    def test_language_param_maps_to_language_codes(self, config, language, expected_language_codes):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={"language": language},
            litellm_params={},
        )
        audio_config = request_data.data["generationConfig"]["audioTranscriptionConfig"]
        assert audio_config["languageCodes"] == expected_language_codes

    @pytest.mark.parametrize(
        "optional_params,expected_audio_config",
        [
            ({"timestamp_granularities": ["word"]}, {"wordTimestamp": True, "diarization": True}),
            (
                {"timestamp_granularities": ["word", "segment"], "language": "en"},
                {"languageCodes": ("en-US",), "wordTimestamp": True, "diarization": True},
            ),
            ({"timestamp_granularities": ["segment"]}, {}),
            ({"timestamp_granularities": None, "language": "en"}, {"languageCodes": ("en-US",)}),
            ({"timestamp_granularities": ["word"], "diarize": True}, {"wordTimestamp": True, "diarization": True}),
            ({"timestamp_granularities": ("word",), "diarize": True}, {"wordTimestamp": True, "diarization": True}),
            ({"timestamp_granularities": ("word",), "diarize": False}, {"wordTimestamp": True}),
            ({"timestamp_granularities": ["word"], "diarize": "TRUE"}, {"wordTimestamp": True, "diarization": True}),
            ({"timestamp_granularities": ["word"], "diarize": 1}, {"wordTimestamp": True, "diarization": True}),
            ({"timestamp_granularities": ["word"], "diarize": ""}, {"wordTimestamp": True, "diarization": True}),
            ({"timestamp_granularities": ["word"], "diarize": " "}, {"wordTimestamp": True, "diarization": True}),
            ({"response_format": "text", "timestamp_granularities": ["word"], "diarize": "1"}, {"wordTimestamp": True, "diarization": True}),
            ({"timestamp_granularities": ["word"], "diarize": False}, {"wordTimestamp": True}),
            ({"timestamp_granularities": ["word"], "diarize": "False"}, {"wordTimestamp": True}),
            ({"timestamp_granularities": ["word"], "diarize": "0"}, {"wordTimestamp": True}),
            ({"response_format": "text", "timestamp_granularities": ["word"], "diarize": "off"}, {"wordTimestamp": True}),
            (
                {"timestamp_granularities": ["word", "segment"], "language": "en", "diarize": "no"},
                {"languageCodes": ("en-US",), "wordTimestamp": True},
            ),
            ({"diarize": "false"}, {}),
            ({"timestamp_granularities": ["segment"], "language": "en", "diarize": "false"}, {"languageCodes": ("en-US",)}),
        ],
    )
    def test_word_timestamps_request_diarization_unless_diarize_is_off(
        self, config, optional_params, expected_audio_config
    ):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params=optional_params,
            litellm_params={},
        )
        assert request_data.data["generationConfig"]["audioTranscriptionConfig"] == expected_audio_config

    @pytest.mark.parametrize(
        "optional_params",
        [
            {"diarize": "TRUE"},
            {"response_format": "json", "diarize": True},
            {"response_format": "verbose_json", "diarize": True},
            {"timestamp_granularities": ["segment"], "diarize": "yes"},
        ],
    )
    def test_diarize_on_without_word_timestamps_answers_400_asking_for_word_timestamps(self, config, optional_params):
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            config.transform_audio_transcription_request(
                model="gemini-3.5-transcribe-preview",
                audio_file=AUDIO_BYTES,
                optional_params=optional_params,
                litellm_params={},
            )
        assert excinfo.value.status_code == 400
        assert "`diarize=true`" in str(excinfo.value)
        assert "`word`" in str(excinfo.value)

    def test_diarize_on_without_word_timestamps_is_dropped_with_request_drop_params(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={"response_format": "json", "language": "en", "diarize": True},
            litellm_params={"drop_params": True},
        )
        assert request_data.data["generationConfig"] == {"audioTranscriptionConfig": {"languageCodes": ("en-US",)}}

    @pytest.mark.parametrize("diarize", MALFORMED_DIARIZE_VALUES)
    def test_malformed_diarize_answers_400_naming_diarize(self, config, diarize):
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            config.transform_audio_transcription_request(
                model="gemini-3.5-transcribe-preview",
                audio_file=AUDIO_BYTES,
                optional_params={"timestamp_granularities": ["word"], "diarize": diarize},
                litellm_params={},
            )
        assert excinfo.value.status_code == 400
        assert "`diarize`" in str(excinfo.value)

    @pytest.mark.parametrize("diarize", MALFORMED_DIARIZE_VALUES)
    def test_malformed_diarize_is_ignored_with_request_drop_params(self, config, diarize):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={"timestamp_granularities": ["word"], "diarize": diarize},
            litellm_params={"drop_params": True},
        )
        assert request_data.data["generationConfig"] == {"audioTranscriptionConfig": {"wordTimestamp": True, "diarization": True}}

    def test_malformed_diarize_is_ignored_with_global_drop_params(self, config, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", True)
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={"diarize": "maybe"},
            litellm_params={},
        )
        assert request_data.data["generationConfig"] == {"audioTranscriptionConfig": {}}

    @pytest.mark.parametrize(
        ("filename", "expected_mime_type"),
        [
            ("speech.webm", "audio/webm"),
            ("speech.mp4", "audio/mp4"),
            ("speech.mpeg", "audio/mpeg"),
            ("speech.mov", "audio/quicktime"),
            ("speech.flv", "audio/x-flv"),
            ("speech.wmv", "audio/wmv"),
            ("speech.m4v", "audio/x-m4v"),
            ("speech.mpg", "audio/mpg"),
            ("speech.3gpp", "audio/3gpp"),
            ("speech.mpegps", "audio/mpegps"),
            ("speech.wav", "audio/wav"),
            ("speech.ogg", "audio/ogg"),
        ],
    )
    def test_audio_in_a_video_container_extension_is_sent_as_audio(
        self, config: VertexGeminiAudioTranscriptionConfig, filename: str, expected_mime_type: str
    ) -> None:
        request_data: Final = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=(filename, AUDIO_BYTES),
            optional_params={},
            litellm_params={},
        )

        assert request_data.data["contents"][0]["parts"][0]["inlineData"]["mimeType"] == expected_mime_type

    def test_body_round_trips_through_json(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={"language": "en"},
            litellm_params={},
        )
        round_tripped = json.loads(json.dumps(request_data.data))
        assert round_tripped["generationConfig"] == {"audioTranscriptionConfig": {"languageCodes": ["en-US"]}}
        assert round_tripped["contents"][0]["role"] == "user"


@pytest.mark.parametrize(
    "keywords,drop_params,expected_config",
    [
        (["Kubernetes", "LiteLLM"], None, {"customVocabulary": ("Kubernetes", "LiteLLM")}),
        (["Kubernetes", "LiteLLM"], True, {"customVocabulary": ("Kubernetes", "LiteLLM")}),
        ("Kubernetes", None, {"customVocabulary": ("Kubernetes",)}),
        (["Kubernetes", " "], None, {"customVocabulary": ("Kubernetes",)}),
        ([], None, {}),
    ],
)
def test_keywords_reach_vertex_as_custom_vocabulary(
    config: VertexGeminiAudioTranscriptionConfig,
    keywords: str | list[str],
    drop_params: bool | None,
    expected_config: dict[str, tuple[str, ...]],
) -> None:
    optional_params: Final = get_optional_params_transcription(
        model="gemini-transcribe-1",
        custom_llm_provider="vertex_ai",
        keywords=keywords,
        drop_params=drop_params,
    )
    request_data: Final = config.transform_audio_transcription_request(
        model="gemini-transcribe-1",
        audio_file=AUDIO_BYTES,
        optional_params=optional_params,
        litellm_params={},
    )
    assert request_data.data["generationConfig"] == {"audioTranscriptionConfig": expected_config}


def _mp3_lasting(seconds: float) -> bytes:
    """One 32 kbps mono MPEG-1 frame whose Info tag says the recording runs this long."""
    frame_count: Final = round(seconds * 44100 / 1152)
    frame: Final = b"\xff\xfb\x10\xc0" + bytes(17) + b"Info" + (1).to_bytes(4, "big") + frame_count.to_bytes(4, "big")
    return frame.ljust(104, b"\x00")


@pytest.mark.parametrize(
    ("audio_seconds", "expected_config"),
    [
        (20 * 60, {"customVocabulary": ("Kubernetes", "LiteLLM")}),
        pytest.param(
            30 * 60 + 2 * 1152 / 44100,
            {"customVocabulary": ("Kubernetes", "LiteLLM")},
            id="a 30 minute cut, which an encoder pads by two frames",
        ),
        (31 * 60, {}),
        (61 * 60, {}),
    ],
)
def test_hour_long_recordings_are_transcribed_without_a_vocabulary(
    config: VertexGeminiAudioTranscriptionConfig,
    audio_seconds: float,
    expected_config: dict[str, tuple[str, ...]],
) -> None:
    """Vertex leaves passages out of long recordings more often once a vocabulary is set."""
    request_data: Final = config.transform_audio_transcription_request(
        model="gemini-transcribe-1",
        audio_file=_mp3_lasting(audio_seconds),
        optional_params=get_optional_params_transcription(
            model="gemini-transcribe-1",
            custom_llm_provider="vertex_ai",
            keywords=["Kubernetes", "LiteLLM"],
        ),
        litellm_params={},
    )
    assert request_data.data["generationConfig"] == {"audioTranscriptionConfig": expected_config}


def test_registered_speaker_label_flag_wins_over_the_rows_config_object(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deployment that registers the flat flag off turns the vocabulary off for word timestamps."""
    row_key: Final = "vertex_ai/gemini-3.5-transcribe"
    flag: Final = "vertex_ai_supports_speaker_labels_with_custom_vocabulary"
    monkeypatch.setitem(
        litellm.model_cost,
        row_key,
        AliasedCostEntry(
            {
                **litellm.model_cost[row_key],
                "vertex_ai_provider_config": {"supports_speaker_labels_with_custom_vocabulary": True},
                flag: False,
            },
            (row_key,),
            frozenset({flag}),
        ),
    )

    assert vertex_ai_keeps_speaker_labels_with_custom_vocabulary("gemini-3.5-transcribe") is False


@pytest.mark.parametrize(
    "provider_config,expected_vocabulary",
    [
        ({"supports_speaker_labels_with_custom_vocabulary": True}, {"customVocabulary": ("Kubernetes",)}),
        ({"supports_speaker_labels_with_custom_vocabulary": False}, {}),
        ({}, {}),
    ],
    ids=["row_says_labels_survive", "row_says_labels_are_lost", "row_is_silent"],
)
def test_word_timestamps_keep_speaker_labels_when_keywords_are_sent(
    config: VertexGeminiAudioTranscriptionConfig,
    monkeypatch: pytest.MonkeyPatch,
    provider_config: dict[str, bool],
    expected_vocabulary: dict[str, tuple[str, ...]],
) -> None:
    """Vocabulary goes out with word timestamps only for a model whose cost map row says it keeps speaker labels."""
    model: Final = "gemini-3.5-transcribe"
    row_key: Final = f"vertex_ai/{model}"
    monkeypatch.setitem(
        litellm.model_cost, row_key, {**litellm.model_cost[row_key], "vertex_ai_provider_config": provider_config}
    )
    optional_params: Final = get_optional_params_transcription(
        model=model,
        custom_llm_provider="vertex_ai",
        language="en",
        keywords=["Kubernetes"],
        timestamp_granularities=["word"],
    )
    request_data: Final = config.transform_audio_transcription_request(
        model=model,
        audio_file=AUDIO_BYTES,
        optional_params=optional_params,
        litellm_params={},
    )
    assert request_data.data["generationConfig"] == {
        "audioTranscriptionConfig": {
            "languageCodes": ("en-US",),
            **expected_vocabulary,
            "wordTimestamp": True,
            "diarization": True,
        }
    }


@pytest.mark.parametrize(
    "provider_config",
    [
        {"supports_speaker_labels_with_custom_vocabulary": True},
        {"supports_speaker_labels_with_custom_vocabulary": False},
        {},
    ],
    ids=["row_says_labels_survive", "row_says_labels_are_lost", "row_is_silent"],
)
def test_word_timestamps_without_diarization_send_keywords_for_every_model(
    config: VertexGeminiAudioTranscriptionConfig,
    monkeypatch: pytest.MonkeyPatch,
    provider_config: dict[str, bool],
) -> None:
    """With diarize=false no speaker labels are asked for, so the vocabulary has none to lose."""
    model: Final = "gemini-3.5-transcribe"
    row_key: Final = f"vertex_ai/{model}"
    monkeypatch.setitem(
        litellm.model_cost, row_key, {**litellm.model_cost[row_key], "vertex_ai_provider_config": provider_config}
    )
    optional_params: Final = get_optional_params_transcription(
        model=model,
        custom_llm_provider="vertex_ai",
        language="en",
        keywords=["Kubernetes"],
        timestamp_granularities=["word"],
        diarize=False,
    )
    request_data: Final = config.transform_audio_transcription_request(
        model=model,
        audio_file=AUDIO_BYTES,
        optional_params=optional_params,
        litellm_params={},
    )
    assert request_data.data["generationConfig"] == {
        "audioTranscriptionConfig": {
            "languageCodes": ("en-US",),
            "customVocabulary": ("Kubernetes",),
            "wordTimestamp": True,
        }
    }


@pytest.mark.parametrize(
    "keywords,expected_config",
    [
        (["Kubernetes", 7], {"customVocabulary": ("Kubernetes",)}),
        ({"term": "Kubernetes"}, {}),
        (
            [f"term{number}" for number in range(1001)],
            {"customVocabulary": tuple(f"term{number}" for number in range(1000))},
        ),
        (["Kubernetes", "k" * 10_000, "Istio"], {"customVocabulary": ("Kubernetes",)}),
        ("k" * 400_000, {}),
    ],
    ids=["non_string_entry", "not_a_list", "more_than_vertex_takes", "terms_past_the_size_held", "one_oversized_term"],
)
def test_keywords_vertex_would_refuse_never_fail_the_call(
    config: VertexGeminiAudioTranscriptionConfig, keywords: object, expected_config: dict[str, tuple[str, ...]]
) -> None:
    """These requests returned a transcript before keywords were sent, so they still build a request Vertex takes."""
    optional_params: Final = get_optional_params_transcription(
        model="gemini-transcribe-1", custom_llm_provider="vertex_ai", keywords=keywords
    )
    request_data: Final = config.transform_audio_transcription_request(
        model="gemini-transcribe-1", audio_file=AUDIO_BYTES, optional_params=optional_params, litellm_params={}
    )
    assert request_data.data["generationConfig"] == {"audioTranscriptionConfig": expected_config}


class TestTransformResponse:
    def test_generate_content_response(self, config):
        raw_response = httpx.Response(status_code=200, json=GENERATE_CONTENT_RESPONSE)
        response = config.transform_audio_transcription_response(raw_response)
        assert response.text == TRANSCRIPT_TEXT
        assert response["task"] == "transcribe"
        assert isinstance(response.usage, TranscriptionUsageTokensObject)
        assert response.usage.input_tokens == 440
        assert response.usage.output_tokens == 62
        assert response.usage.total_tokens == 502
        assert response.usage.input_token_details.audio_tokens == 440
        assert response.usage.input_token_details.text_tokens == 0

    def test_word_timestamps_map_to_words_with_speaker_and_duration(self, config):
        raw_response = httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "text": "Hello there.",
                                    "audioTranscription": {
                                        "text": "Hello there.",
                                        "speakerLabel": "1",
                                        "words": [
                                            {"word": "Hello", "startOffset": "0.400s", "endOffset": "0.700s"},
                                            {"word": "there.", "startOffset": "0.700s", "endOffset": "1.100s"},
                                        ],
                                    },
                                },
                                {
                                    "text": "Hi.",
                                    "audioTranscription": {
                                        "text": "Hi.",
                                        "speakerLabel": "2",
                                        "words": [{"word": "Hi.", "startOffset": "2s", "endOffset": "2.350s"}],
                                    },
                                },
                            ],
                        }
                    }
                ],
            },
        )
        response = config.transform_audio_transcription_response(raw_response)
        assert response.text == "Hello there. Hi."
        assert response["words"] == [
            {"word": "Hello", "start": 0.4, "end": 0.7, "speaker": "1"},
            {"word": "there.", "start": 0.7, "end": 1.1, "speaker": "1"},
            {"word": "Hi.", "start": 2.0, "end": 2.35, "speaker": "2"},
        ]
        assert response["duration"] == 2.35

    def test_words_without_speaker_or_parseable_offsets_keep_only_known_fields(self, config):
        raw_response = httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "Hello there",
                                    "audioTranscription": {
                                        "words": [
                                            {"word": "Hello", "startOffset": "0.400s", "endOffset": "soon"},
                                            {"startOffset": "0.700s", "endOffset": "1.100s"},
                                            {"word": "there", "startOffset": "0.700s"},
                                        ]
                                    },
                                }
                            ]
                        }
                    }
                ],
            },
        )
        response = config.transform_audio_transcription_response(raw_response)
        assert response["words"] == [{"word": "Hello", "start": 0.4}, {"word": "there", "start": 0.7}]
        assert "duration" not in response.model_dump(exclude_none=True)

    def test_response_without_word_timestamps_has_no_words_or_duration(self, config):
        raw_response = httpx.Response(status_code=200, json=GENERATE_CONTENT_RESPONSE)
        dumped = config.transform_audio_transcription_response(raw_response).model_dump(exclude_none=True)
        assert "words" not in dumped
        assert "duration" not in dumped

    def test_multi_part_texts_are_joined(self, config):
        raw_response = httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "Hello world."}, {"text": "How are you?"}]}}
                ],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
            },
        )
        response = config.transform_audio_transcription_response(raw_response)
        assert response.text == "Hello world. How are you?"

    def test_empty_candidates_returns_empty_text(self, config):
        raw_response = httpx.Response(status_code=200, json={})
        response = config.transform_audio_transcription_response(raw_response)
        assert response.text == ""
        assert response.usage is None

    def test_non_json_body_raises(self, config):
        raw_response = httpx.Response(status_code=200, text="<html>not json</html>")
        with pytest.raises(VertexAIError, match="non-JSON"):
            config.transform_audio_transcription_response(raw_response)

    def test_non_json_error_omits_response_body(self, config):
        raw_response = httpx.Response(
            status_code=200, text='{"candidates": [{"content": {"parts": [{"text": "sensitive'
        )
        with pytest.raises(VertexAIError) as excinfo:
            config.transform_audio_transcription_response(raw_response)
        assert "sensitive" not in str(excinfo.value)

    def test_field_of_unexpected_type_omits_response_body(self, config):
        raw_response = httpx.Response(
            status_code=200, json={"candidates": [{"content": {"parts": "sensitive transcript"}}]}
        )
        with pytest.raises(ValidationError) as excinfo:
            config.transform_audio_transcription_response(raw_response)
        assert "sensitive" not in str(excinfo.value)


class TestValidateEnvironment:
    def test_sets_oauth_headers(self):
        class StubbedConfig(VertexGeminiAudioTranscriptionConfig):
            def _ensure_access_token(self, credentials, project_id, custom_llm_provider):
                return "fake-token", "resolved-project"

        headers = StubbedConfig().validate_environment(
            headers={},
            model="gemini-3.5-transcribe-preview",
            messages=[],
            optional_params={},
            litellm_params={"vertex_project": "resolved-project"},
        )
        assert headers["Authorization"] == "Bearer fake-token"
        assert headers["x-goog-user-project"] == "resolved-project"
        assert headers["Content-Type"] == "application/json"


class TestOptionalParams:
    def test_language_and_json_response_format_pass_through(self):
        optional_params = get_optional_params_transcription(
            model="gemini-3.5-transcribe-preview",
            custom_llm_provider="vertex_ai",
            language="fr-FR",
            response_format="json",
        )
        assert optional_params["language"] == "fr-FR"
        assert optional_params["response_format"] == "json"

    def test_word_timestamps_and_verbose_json_pass_through(self):
        optional_params = get_optional_params_transcription(
            model="gemini-3.5-transcribe-preview",
            custom_llm_provider="vertex_ai",
            response_format="verbose_json",
            timestamp_granularities=["word"],
        )
        assert optional_params["response_format"] == "verbose_json"
        assert optional_params["timestamp_granularities"] == ["word"]

    @pytest.mark.parametrize("response_format", ["srt", "vtt"])
    def test_unsupported_response_format_raises(self, response_format):
        with pytest.raises(litellm.utils.UnsupportedParamsError, match="response_format"):
            get_optional_params_transcription(
                model="gemini-3.5-transcribe-preview",
                custom_llm_provider="vertex_ai",
                response_format=response_format,
            )

    @pytest.mark.parametrize("response_format", ["srt", "vtt"])
    def test_unsupported_response_format_dropped_with_drop_params(self, response_format):
        optional_params = get_optional_params_transcription(
            model="gemini-3.5-transcribe-preview",
            custom_llm_provider="vertex_ai",
            language="fr-FR",
            response_format=response_format,
            drop_params=True,
        )
        assert "response_format" not in optional_params
        assert optional_params["language"] == "fr-FR"


class TestDiarizeThroughHandler:
    URL = (
        "https://aiplatform.googleapis.com/v1/projects/resolved-project/locations/global"
        "/publishers/google/models/gemini-3.5-transcribe-preview:generateContent"
    )

    @pytest.fixture(autouse=True)
    def _clear_ambient_vertex_location(self, monkeypatch):
        monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
        monkeypatch.delenv("VERTEX_LOCATION", raising=False)

    def _sent_body(self, **transcription_params):
        with respx.mock:
            route = respx.post(self.URL).mock(return_value=httpx.Response(200, json=GENERATE_CONTENT_RESPONSE))
            self._transcribe(**transcription_params)
        return json.loads(route.calls.last.request.content)

    def _transcribe(self, **transcription_params):
        logging_obj = Logging(
            model="gemini-3.5-transcribe-preview",
            messages=[],
            stream=False,
            call_type="transcription",
            start_time=datetime(2026, 1, 1),
            litellm_call_id="diarize",
            function_id="diarize",
        )
        logging_obj.update_environment_variables(
            model="gemini-3.5-transcribe-preview", user="", optional_params={}, litellm_params={}
        )
        BaseLLMHTTPHandler().audio_transcriptions(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params=get_optional_params_transcription(
                model="gemini-3.5-transcribe-preview", custom_llm_provider="vertex_ai", **transcription_params
            ),
            litellm_params={"vertex_project": "resolved-project"},
            model_response=TranscriptionResponse(),
            timeout=10,
            max_retries=0,
            logging_obj=logging_obj,
            api_key=None,
            api_base=None,
            custom_llm_provider="vertex_ai",
            client=HTTPHandler(),
            provider_config=_TokenStubbedConfig(),
        )

    @pytest.mark.parametrize("diarize", [False, "false"])
    def test_diarize_off_reaches_vertex_as_word_timestamps_without_diarization(self, diarize):
        body = self._sent_body(diarize=diarize, timestamp_granularities=["word"])
        assert set(body) == {"contents", "generationConfig"}
        assert body["generationConfig"] == {"audioTranscriptionConfig": {"wordTimestamp": True}}

    def test_word_timestamps_alone_reach_vertex_with_diarization(self):
        body = self._sent_body(timestamp_granularities=["word"])
        assert body["generationConfig"] == {"audioTranscriptionConfig": {"wordTimestamp": True, "diarization": True}}

    def test_diarize_on_a_json_reply_answers_400_before_calling_vertex(self):
        with respx.mock:
            route = respx.post(self.URL).mock(return_value=httpx.Response(200, json=GENERATE_CONTENT_RESPONSE))
            with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
                self._transcribe(diarize=True, response_format="json")
        assert excinfo.value.status_code == 400
        assert route.call_count == 0


class TestModelCostEntry:
    REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../.."))


_LABEL_FIELDS: Final = ("user_api_key_alias", "user_api_key_team_alias", "spend_logs_metadata")
_IDENTITY: Final = MappingProxyType({"user_api_key_alias": "chargeback-key", "user_api_key_team_alias": "ai-platform"})
_PROXY_METADATA: Final = MappingProxyType({**_IDENTITY, "spend_logs_metadata": {"cost-center": "cc-1"}})


def _transcription_request_body() -> dict[str, object]:
    data: Final = (
        VertexGeminiAudioTranscriptionConfig()
        .transform_audio_transcription_request(
            model="gemini-3.5-transcribe-preview",
            audio_file=AUDIO_BYTES,
            optional_params={"language": "en"},
            litellm_params={"metadata": dict(_PROXY_METADATA)},
        )
        .data
    )
    assert isinstance(data, dict)
    return data


def test_gemini_transcription_carries_identity_labels_only_while_the_setting_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)
    setting_off: Final = _transcription_request_body()
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)
    setting_on: Final = _transcription_request_body()

    assert "labels" not in setting_off
    assert {key: value for key, value in setting_on.items() if key != "labels"} == setting_off
    assert setting_on["labels"] == {**_IDENTITY, "cost-center": "cc-1"}
    assert list(cast(dict[str, str], setting_on["labels"])) == [*_IDENTITY, "cost-center"]


class _TokenStubbedConfig(VertexGeminiAudioTranscriptionConfig):
    def _ensure_access_token(
        self,
        credentials: VERTEX_CREDENTIALS_TYPES | None,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return "fake-token", "resolved-project"


def _transcription_headers(caller_headers: dict[str, str]) -> dict[str, str]:
    return _TokenStubbedConfig().validate_environment(
        headers=caller_headers,
        model="gemini-3.5-transcribe-preview",
        messages=[],
        optional_params={},
        litellm_params={"vertex_project": "resolved-project"},
    )


def test_gemini_transcription_drops_a_caller_labels_header_only_while_the_setting_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forged: Final = base64.b64encode(json.dumps({"user_api_key_team_alias": "forged"}).encode()).decode()
    caller_headers: Final = {"X-Vertex-AI-Labels": forged, "x-trace-id": "t-1"}
    monkeypatch.setattr(litellm, "vertex_request_label_fields", None)
    setting_off: Final = _transcription_headers(caller_headers)
    monkeypatch.setattr(litellm, "vertex_request_label_fields", _LABEL_FIELDS)
    setting_on: Final = _transcription_headers(caller_headers)

    assert setting_off["X-Vertex-AI-Labels"] == forged
    assert "X-Vertex-AI-Labels" not in setting_on
    assert setting_on["x-trace-id"] == "t-1"
