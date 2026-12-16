import base64
import json
import traceback
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.llms.gemini.audio_transcription.transformation import (
    GeminiAudioTranscriptionConfig,
)
from litellm.llms.gemini.common_utils import GeminiError
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

AUDIO_BYTES = b"RIFF....WAVEfmt fake-wav-bytes"
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
WORD_TIMESTAMP_MODE = {"type": "verbatim", "timestamp_granularities": ["word"]}
DIARIZED_WORD_TIMESTAMP_MODE = {**WORD_TIMESTAMP_MODE, "diarization_mode": "speaker"}
MALFORMED_DIARIZE_VALUES = ["maybe", "2", 2, 1.5, ["true"]]

COMPLETED_RESPONSE = {
    "id": "v1_abc123",
    "status": "completed",
    "usage": {
        "total_tokens": 200,
        "total_input_tokens": 200,
        "input_tokens_by_modality": [
            {"modality": "text", "tokens": 1},
            {"modality": "audio", "tokens": 199},
        ],
        "total_output_tokens": 0,
    },
    "steps": [
        {
            "type": "model_generation",
            "content": [
                {
                    "type": "text",
                    "text": "Hello world.",
                    "annotations": [
                        {
                            "type": "word_info",
                            "text": "Hello",
                            "speaker": "spk:0",
                            "start_offset": "0.100s",
                            "end_offset": "0.400s",
                        },
                        {
                            "type": "word_info",
                            "text": "world.",
                            "speaker": "spk:1",
                            "start_offset": "0.500s",
                            "end_offset": "0.900s",
                        },
                    ],
                }
            ],
        }
    ],
}


def make_response(payload):
    return httpx.Response(200, json=payload, request=httpx.Request("POST", "https://example.test"))


@pytest.fixture
def config():
    return GeminiAudioTranscriptionConfig()


def test_provider_config_manager_returns_gemini_config():
    provider_config = ProviderConfigManager.get_provider_audio_transcription_config(
        model="gemini-3.5-transcribe", provider=LlmProviders.GEMINI
    )
    assert isinstance(provider_config, GeminiAudioTranscriptionConfig)


class TestValidateEnvironment:
    def test_sets_api_key_and_revision_headers(self, config):
        headers = config.validate_environment(
            headers={},
            model="gemini-3.5-transcribe",
            messages=[],
            optional_params={},
            litellm_params={},
            api_key="test-key",
        )
        assert headers["x-goog-api-key"] == "test-key"
        assert headers["Api-Revision"] == "2026-05-20"
        assert headers["Content-Type"] == "application/json"

    def test_missing_api_key_raises(self, config, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(GeminiError) as excinfo:
            config.validate_environment(
                headers={},
                model="gemini-3.5-transcribe",
                messages=[],
                optional_params={},
                litellm_params={},
            )
        assert excinfo.value.status_code == 401


class TestGetCompleteUrl:
    def test_defaults_to_interactions_endpoint(self, config):
        url = config.get_complete_url(
            api_base=None,
            api_key=None,
            model="gemini-3.5-transcribe",
            optional_params={},
            litellm_params={},
        )
        assert url == "https://generativelanguage.googleapis.com/v1beta/interactions"

    def test_api_base_override(self, config):
        url = config.get_complete_url(
            api_base="http://localhost:8080",
            api_key=None,
            model="gemini-3.5-transcribe",
            optional_params={},
            litellm_params={},
        )
        assert url == "http://localhost:8080/v1beta/interactions"


class TestTransformRequest:
    def test_builds_json_interaction_request(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini/gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={},
            litellm_params={},
        )
        assert request_data.files is None
        assert json.loads(json.dumps(request_data.data)) == {
            "model": "gemini-3.5-transcribe",
            "input": [
                {
                    "type": "audio",
                    "data": base64.b64encode(AUDIO_BYTES).decode("utf-8"),
                    "mime_type": "audio/wav",
                }
            ],
        }

    def test_language_maps_to_bcp47_language_codes(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={"language": "en"},
            litellm_params={},
        )
        transcription_config = request_data.data["generation_config"]["transcription_config"]
        assert json.loads(json.dumps(transcription_config)) == {"language_codes": ["en-US"]}

    def test_word_timestamp_granularity_maps_to_verbatim_diarization_mode(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={"timestamp_granularities": ["word"]},
            litellm_params={},
        )
        transcription_config = request_data.data["generation_config"]["transcription_config"]
        assert json.loads(json.dumps(transcription_config)) == {"mode": DIARIZED_WORD_TIMESTAMP_MODE}

    @pytest.mark.parametrize("response_format", ["srt", "vtt"])
    def test_subtitle_response_format_requests_word_timestamps(self, config, response_format):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={"response_format": response_format},
            litellm_params={},
        )
        transcription_config = request_data.data["generation_config"]["transcription_config"]
        assert json.loads(json.dumps(transcription_config)) == {"mode": DIARIZED_WORD_TIMESTAMP_MODE}

    @pytest.mark.parametrize("response_format", ["json", "text", "verbose_json"])
    def test_non_subtitle_response_format_sends_no_mode(self, config, response_format):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={"response_format": response_format},
            litellm_params={},
        )
        assert "generation_config" not in request_data.data

    def test_non_string_response_format_sends_no_mode(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={"response_format": {"type": "json_object"}},
            litellm_params={},
        )
        assert "generation_config" not in request_data.data

    def test_segment_granularity_sends_no_mode(self, config):
        request_data = config.transform_audio_transcription_request(
            model="gemini-3.5-transcribe",
            audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
            optional_params={"timestamp_granularities": ["segment"]},
            litellm_params={},
        )
        assert "generation_config" not in request_data.data


NO_WORD_TIMESTAMP_PARAMS: Final = (
    {},
    {"response_format": "json"},
    {"response_format": "verbose_json"},
    {"response_format": "diarized_json"},
    {"timestamp_granularities": ["segment"]},
    {"language": "fr"},
)


class TestDiarize:
    def _request_body(self, config, optional_params, litellm_params=None):
        return json.loads(
            json.dumps(
                config.transform_audio_transcription_request(
                    model="gemini-3.5-transcribe",
                    audio_file=("sample.wav", AUDIO_BYTES, "audio/wav"),
                    optional_params=optional_params,
                    litellm_params=litellm_params or {},
                ).data
            )
        )

    @pytest.mark.parametrize("diarize", [False, "false", "FALSE", " False ", "0", "no", "off", 0])
    @pytest.mark.parametrize(
        "optional_params",
        [
            {"timestamp_granularities": ["word"]},
            {"timestamp_granularities": ("word",)},
            {"response_format": "verbose_json", "timestamp_granularities": ["word", "segment"]},
            {"response_format": "diarized_json", "timestamp_granularities": ["word"]},
            {"response_format": "text", "timestamp_granularities": ["word"]},
            {"response_format": "srt"},
            {"response_format": "vtt"},
        ],
    )
    def test_diarize_off_requests_word_timestamps_without_speaker_labels(self, config, diarize, optional_params):
        body = self._request_body(config, {**optional_params, "diarize": diarize})
        assert set(body) == {"model", "input", "generation_config"}
        assert body["generation_config"] == {"transcription_config": {"mode": WORD_TIMESTAMP_MODE}}

    def test_diarize_off_keeps_the_requested_language(self, config):
        body = self._request_body(config, {"language": "en", "timestamp_granularities": ["word"], "diarize": False})
        assert body["generation_config"] == {
            "transcription_config": {"language_codes": ["en-US"], "mode": WORD_TIMESTAMP_MODE}
        }

    @pytest.mark.parametrize("diarize", [True, "true", "TRUE", "1", "yes", "on", 1, None, "", " "])
    @pytest.mark.parametrize(
        "optional_params",
        [
            {"timestamp_granularities": ["word"]},
            {"timestamp_granularities": ("word", "segment")},
            {"response_format": "diarized_json", "timestamp_granularities": ["word"]},
            {"response_format": "text", "timestamp_granularities": ["word"]},
            {"response_format": "vtt"},
            {"language": "fr", "timestamp_granularities": ["word"]},
        ],
    )
    def test_diarize_on_or_unset_keeps_speaker_labels_on_word_timestamps(self, config, diarize, optional_params):
        body = self._request_body(config, {**optional_params, "diarize": diarize})
        assert body["generation_config"]["transcription_config"]["mode"] == DIARIZED_WORD_TIMESTAMP_MODE
        assert body == self._request_body(config, optional_params)

    @pytest.mark.parametrize("diarize", [False, "off"])
    @pytest.mark.parametrize("optional_params", NO_WORD_TIMESTAMP_PARAMS)
    def test_diarize_off_without_word_timestamps_sends_the_same_request_as_no_diarize(
        self, config, diarize, optional_params
    ):
        assert self._request_body(config, {**optional_params, "diarize": diarize}) == self._request_body(
            config, optional_params
        )

    @pytest.mark.parametrize("diarize", [True, "1", "yes"])
    @pytest.mark.parametrize("optional_params", NO_WORD_TIMESTAMP_PARAMS)
    def test_diarize_on_without_word_timestamps_answers_400_asking_for_word_timestamps(
        self, config, diarize, optional_params
    ):
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            self._request_body(config, {**optional_params, "diarize": diarize})
        assert excinfo.value.status_code == 400
        assert "`diarize=true`" in str(excinfo.value)
        assert "`word`" in str(excinfo.value)

    @pytest.mark.parametrize("optional_params", NO_WORD_TIMESTAMP_PARAMS)
    def test_diarize_on_without_word_timestamps_is_dropped_with_request_drop_params(self, config, optional_params):
        assert self._request_body(
            config, {**optional_params, "diarize": True}, litellm_params={"drop_params": True}
        ) == self._request_body(config, optional_params)

    def test_diarize_on_without_word_timestamps_is_dropped_with_global_drop_params(self, config, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", True)
        assert self._request_body(config, {"response_format": "json", "diarize": True}) == self._request_body(
            config, {"response_format": "json"}
        )

    @pytest.mark.parametrize("diarize", MALFORMED_DIARIZE_VALUES)
    def test_malformed_diarize_answers_400_naming_diarize(self, config, diarize):
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            self._request_body(config, {"timestamp_granularities": ["word"], "diarize": diarize})
        assert excinfo.value.status_code == 400
        assert "`diarize`" in str(excinfo.value)

    @pytest.mark.parametrize("diarize", MALFORMED_DIARIZE_VALUES)
    @pytest.mark.parametrize(
        "optional_params",
        [{"timestamp_granularities": ["word"]}, {"response_format": "diarized_json", "timestamp_granularities": ["word"]}],
    )
    def test_malformed_diarize_is_ignored_with_request_drop_params(self, config, diarize, optional_params):
        assert self._request_body(
            config, {**optional_params, "diarize": diarize}, litellm_params={"drop_params": True}
        ) == self._request_body(config, optional_params)

    def test_malformed_diarize_is_ignored_with_global_drop_params(self, config, monkeypatch):
        monkeypatch.setattr(litellm, "drop_params", True)
        body = self._request_body(config, {"timestamp_granularities": ["word"], "diarize": "maybe"})
        assert body["generation_config"] == {"transcription_config": {"mode": DIARIZED_WORD_TIMESTAMP_MODE}}


class TestDiarizeThroughTranscription:
    def _sent_body(self, **kwargs):
        with respx.mock:
            route = respx.post(INTERACTIONS_URL).mock(return_value=httpx.Response(200, json=COMPLETED_RESPONSE))
            litellm.transcription(
                model="gemini/gemini-3.5-transcribe",
                file=("call.wav", AUDIO_BYTES, "audio/wav"),
                api_key="test-gemini-key",
                **kwargs,
            )
        return json.loads(route.calls.last.request.content)

    @pytest.mark.parametrize("diarize", [False, "false"])
    def test_diarize_off_reaches_gemini_as_word_timestamps_without_speakers(self, diarize):
        body = self._sent_body(diarize=diarize, timestamp_granularities=["word"])
        assert set(body) == {"model", "input", "generation_config"}
        assert body["generation_config"] == {"transcription_config": {"mode": WORD_TIMESTAMP_MODE}}

    def test_word_timestamps_alone_reach_gemini_with_speaker_diarization(self):
        body = self._sent_body(timestamp_granularities=["word"])
        assert body["generation_config"] == {"transcription_config": {"mode": DIARIZED_WORD_TIMESTAMP_MODE}}

    def test_diarize_on_a_json_reply_answers_400_before_calling_gemini(self):
        with respx.mock:
            route = respx.post(INTERACTIONS_URL).mock(return_value=httpx.Response(200, json=COMPLETED_RESPONSE))
            with pytest.raises(litellm.BadRequestError) as excinfo:
                litellm.transcription(
                    model="gemini/gemini-3.5-transcribe",
                    file=("call.wav", AUDIO_BYTES, "audio/wav"),
                    api_key="test-gemini-key",
                    diarize=True,
                    response_format="json",
                )
        assert excinfo.value.status_code == 400
        assert "`diarize=true`" in str(excinfo.value)
        assert route.call_count == 0

    def test_diarize_on_a_json_reply_reaches_gemini_as_plain_transcription_with_request_drop_params(self):
        body = self._sent_body(diarize=True, response_format="json", drop_params=True)
        assert set(body) == {"model", "input"}

    def test_malformed_diarize_answers_400_before_calling_gemini(self):
        with respx.mock:
            route = respx.post(INTERACTIONS_URL).mock(return_value=httpx.Response(200, json=COMPLETED_RESPONSE))
            with pytest.raises(litellm.BadRequestError) as excinfo:
                litellm.transcription(
                    model="gemini/gemini-3.5-transcribe",
                    file=("call.wav", AUDIO_BYTES, "audio/wav"),
                    api_key="test-gemini-key",
                    diarize="maybe",
                )
        assert excinfo.value.status_code == 400
        assert "`diarize`" in str(excinfo.value)
        assert route.call_count == 0

    def test_malformed_diarize_is_ignored_with_request_drop_params(self):
        body = self._sent_body(diarize="maybe", drop_params=True)
        assert set(body) == {"model", "input"}


class TestTransformResponse:
    def test_completed_interaction_maps_to_transcription_response(self, config):
        response = config.transform_audio_transcription_response(make_response(COMPLETED_RESPONSE))
        assert response.text == "Hello world."
        assert response["task"] == "transcribe"
        assert response["words"] == [
            {"word": "Hello", "start": 0.1, "end": 0.4, "speaker": "spk:0"},
            {"word": "world.", "start": 0.5, "end": 0.9, "speaker": "spk:1"},
        ]
        assert response["duration"] == 0.9
        assert response.usage.input_tokens == 200
        assert response.usage.output_tokens == 0
        assert response.usage.total_tokens == 200
        assert response.usage.input_token_details.audio_tokens == 199
        assert response.usage.input_token_details.text_tokens == 1

    def test_non_completed_status_raises(self, config):
        with pytest.raises(GeminiError, match="did not complete"):
            config.transform_audio_transcription_response(
                make_response({**COMPLETED_RESPONSE, "status": "in_progress"})
            )

    def test_non_json_response_raises(self, config):
        raw = httpx.Response(200, text="<html>oops</html>", request=httpx.Request("POST", "https://example.test"))
        with pytest.raises(GeminiError, match="non-JSON"):
            config.transform_audio_transcription_response(raw)

    def test_non_completed_status_error_omits_response_body(self, config):
        payload = json.loads(json.dumps(COMPLETED_RESPONSE))
        payload["status"] = "incomplete"
        payload["steps"][0]["content"][0]["text"] = "sensitive transcript text"
        with pytest.raises(GeminiError) as excinfo:
            config.transform_audio_transcription_response(make_response(payload))
        assert "status=incomplete" in str(excinfo.value)
        assert "sensitive transcript text" not in str(excinfo.value)

    def test_non_json_error_omits_response_body(self, config):
        raw = httpx.Response(200, text="sensitive body", request=httpx.Request("POST", "https://example.test"))
        with pytest.raises(GeminiError) as excinfo:
            config.transform_audio_transcription_response(raw)
        assert "sensitive body" not in str(excinfo.value)

    def test_word_without_offsets_survives(self, config):
        payload = json.loads(json.dumps(COMPLETED_RESPONSE))
        payload["steps"][0]["content"][0]["annotations"] = [{"type": "word_info", "text": "Hello"}]
        response = config.transform_audio_transcription_response(make_response(payload))
        assert response["words"] == [{"word": "Hello"}]
        assert response.get("duration") is None



class TestNonCompletedInteractionThroughRouter:
    @pytest.fixture
    def router(self, monkeypatch):
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        return litellm.Router(
            model_list=[
                {
                    "model_name": "transcribe",
                    "litellm_params": {"model": "gemini/gemini-3.5-transcribe", "api_key": "test-gemini-key"},
                }
            ],
            num_retries=2,
        )

    def _interaction(self, status):
        payload = json.loads(json.dumps(COMPLETED_RESPONSE))
        payload["status"] = status
        payload["steps"][0]["content"][0]["text"] = "sensitive transcript text"
        return payload

    @pytest.mark.asyncio
    @respx.mock
    async def test_retry_recovers_an_incomplete_interaction(self, router):
        route = respx.post("https://generativelanguage.googleapis.com/v1beta/interactions").mock(
            side_effect=[
                httpx.Response(200, json=self._interaction("incomplete")),
                httpx.Response(200, json=COMPLETED_RESPONSE),
            ]
        )
        response = await router.atranscription(model="transcribe", file=("call.wav", AUDIO_BYTES, "audio/wav"))
        assert route.call_count == 2
        assert response.text == COMPLETED_RESPONSE["steps"][0]["content"][0]["text"]

    @pytest.mark.asyncio
    @respx.mock
    @pytest.mark.parametrize("status", ["incomplete", "failed", "cancelled", "in_progress", None])
    async def test_non_completed_interaction_retries_then_fails_without_transcript(self, router, status):
        route = respx.post("https://generativelanguage.googleapis.com/v1beta/interactions").mock(
            return_value=httpx.Response(200, json=self._interaction(status))
        )
        with pytest.raises(litellm.APIConnectionError) as excinfo:
            await router.atranscription(model="transcribe", file=("call.wav", AUDIO_BYTES, "audio/wav"))
        assert route.call_count == 3
        assert f"status={status}" in str(excinfo.value)
        assert "sensitive transcript text" not in str(excinfo.value)

    @pytest.mark.asyncio
    @respx.mock
    async def test_response_field_of_unexpected_type_keeps_transcript_out_of_the_error(self, router):
        payload = self._interaction("incomplete")
        payload["steps"][0]["content"] = "sensitive transcript text"
        respx.post("https://generativelanguage.googleapis.com/v1beta/interactions").mock(
            return_value=httpx.Response(200, json=payload)
        )
        with pytest.raises(litellm.APIConnectionError) as excinfo:
            await router.atranscription(model="transcribe", file=("call.wav", AUDIO_BYTES, "audio/wav"))
        assert "sensitive transcript text" not in "".join(traceback.format_exception(excinfo.value))


class TestSubtitleSynthesisThroughHandler:
    def _transform(self, config, response_format):
        from unittest.mock import Mock

        from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
        from litellm.types.utils import TranscriptionResponse

        return BaseLLMHTTPHandler()._transform_audio_transcription_response(
            provider_config=config,
            model="gemini-3.5-transcribe",
            response=make_response(COMPLETED_RESPONSE),
            model_response=TranscriptionResponse(),
            logging_obj=Mock(),
            optional_params={"response_format": response_format},
            api_key=None,
        )

    def test_supports_subtitle_synthesis(self, config):
        assert config.supports_subtitle_synthesis is True

    def test_srt_synthesizes_subtitle_document_and_drops_words(self, config):
        response = self._transform(config, "srt")
        assert response.text == (
            "1\n00:00:00,100 --> 00:00:00,400\nHello\n\n2\n00:00:00,500 --> 00:00:00,900\nworld.\n"
        )
        assert "words" not in response
        assert response["task"] == "transcribe"
        assert response["duration"] == 0.9
        assert response.usage.total_tokens == 200

    def test_vtt_synthesizes_subtitle_document_and_drops_words(self, config):
        response = self._transform(config, "vtt")
        assert response.text == (
            "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\nHello\n\n00:00:00.500 --> 00:00:00.900\nworld.\n"
        )
        assert "words" not in response
        assert response.usage.total_tokens == 200

    @pytest.mark.parametrize("response_format", ["json", "verbose_json"])
    def test_non_subtitle_formats_keep_plain_text_and_words(self, config, response_format):
        response = self._transform(config, response_format)
        assert response.text == "Hello world."
        assert response["words"] == [
            {"word": "Hello", "start": 0.1, "end": 0.4, "speaker": "spk:0"},
            {"word": "world.", "start": 0.5, "end": 0.9, "speaker": "spk:1"},
        ]


class TestCostRegression:
    @pytest.fixture
    def local_cost_map(self, monkeypatch):
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
