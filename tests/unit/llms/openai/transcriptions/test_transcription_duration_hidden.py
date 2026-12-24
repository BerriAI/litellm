"""
Tests that audio transcription duration is stored in _hidden_params
instead of the response body.

Adding duration to the response body tricks the OpenAI SDK's "best match
deserialization" into thinking a plain Transcription is a
TranscriptionVerbose/Diarized type.
"""


import pytest

import litellm
from litellm.cost.entry import completion_cost
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
    convert_to_model_response_object,
)
from litellm.types.utils import (
    TranscriptionResponse,
    TranscriptionUsageDurationObject,
)


class TestDiarizedJsonUsageParsing:
    """gpt-4o-transcribe / diarized_json returns a fractional `usage.seconds`."""

    def test_fractional_duration_seconds_does_not_raise(self):
        """
        A diarized_json response carries usage={"type": "duration", "seconds": <float>}.
        OpenAI specs `seconds` as a float, so a fractional value must parse cleanly
        instead of raising and getting retried until the upstream rate-limits.
        """
        response_object = {
            "text": "speaker_1: Olá",
            "task": "transcribe",
            "duration": 295.8,
            "segments": [
                {
                    "id": "seg_001",
                    "speaker": "speaker_1",
                    "start": 0.0,
                    "end": 1.0,
                    "text": "Olá",
                    "type": "transcript.text.segment",
                }
            ],
            "usage": {"type": "duration", "seconds": 295.8},
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )

        assert isinstance(result.usage, TranscriptionUsageDurationObject)
        assert result.usage.seconds == 295.8

    def test_usage_duration_object_accepts_float_seconds(self):
        assert TranscriptionUsageDurationObject(type="duration", seconds=295.8).seconds == 295.8


class TestTranscriptionDurationNotInResponseBody:
    """Duration calculated internally should be in _hidden_params, not in the response body."""

    def test_convert_dict_stores_internal_duration_in_hidden_params(self):
        """
        When the response dict contains _audio_transcription_duration (set by
        the handler for internally-calculated durations), it should be stored
        in _hidden_params and NOT appear in the response body.
        """
        response_object = {
            "text": "Hello world",
            "_audio_transcription_duration": 12.5,
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )

        assert result._hidden_params["audio_transcription_duration"] == 12.5
        assert not hasattr(result, "_audio_transcription_duration")

    def test_convert_dict_preserves_provider_duration(self):
        """
        When the provider returns duration naturally (e.g. verbose_json format),
        it should still appear in the response body as normal.
        """
        response_object = {
            "text": "Hello world",
            "language": "en",
            "duration": 42.7,
            "segments": [],
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )

        assert result.duration == 42.7

    def test_plain_json_response_has_no_duration(self):
        """
        A plain json transcription response (no verbose_json) should not have
        a duration attribute in the response body.
        """
        response_object = {
            "text": "Four score and seven years ago",
        }

        result = convert_to_model_response_object(
            response_object=response_object,
            model_response_object=TranscriptionResponse(),
            response_type="audio_transcription",
        )

        duration = getattr(result, "duration", None)
        assert duration is None


class TestCostCalculatorReadsDurationFromHiddenParams:
    """The cost calculator should read duration from _hidden_params via completion_cost()."""

    def test_completion_cost_prefers_provider_usage_duration_over_measured_duration(self, monkeypatch):
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
        response = TranscriptionResponse(
            text="test",
            usage={"type": "duration", "seconds": 60.0},
        )
        response._hidden_params = {
            "audio_transcription_duration": 17.5,
            "custom_llm_provider": "openai",
        }

        actual = completion_cost(
            completion_response=response,
            model="gpt-transcribe",
            call_type="atranscription",
        )

        assert actual == pytest.approx(60.0 * litellm.model_cost["gpt-transcribe"]["input_cost_per_second"])

    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("gpt-transcribe", "openai"),
            ("azure/gpt-transcribe", "azure"),
        ],
    )
    def test_gpt_transcribe_provider_usage_duration_costs_without_local_decode(
        self,
        monkeypatch,
        model: str,
        provider: str,
    ):
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
        monkeypatch.setitem(litellm.model_cost, model, {**litellm.model_cost[model], "input_cost_per_second": 0.0125})
        response = TranscriptionResponse(
            text="test",
            usage={"type": "duration", "seconds": 60.0},
        )
        response._hidden_params = {"custom_llm_provider": provider}

        actual = completion_cost(
            completion_response=response,
            model=model,
            call_type="atranscription",
            custom_llm_provider=provider,
        )

        assert actual == pytest.approx(60.0 * 0.0125)

    @pytest.mark.parametrize(
        ("hidden_duration", "response_duration", "billed_seconds"),
        [
            pytest.param(17.5, None, 17.5, id="hidden-params-duration"),
            pytest.param(None, 42.7, 42.7, id="falls-back-to-response-duration"),
            pytest.param(None, None, 0.0, id="defaults-to-zero-duration"),
        ],
    )
    def test_completion_cost_bills_the_duration_it_finds(
        self, monkeypatch, hidden_duration: float | None, response_duration: float | None, billed_seconds: float
    ):
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
        response = TranscriptionResponse(text="test")
        response._hidden_params = {
            "model": "whisper-1",
            "custom_llm_provider": "openai",
            **({"audio_transcription_duration": hidden_duration} if hidden_duration is not None else {}),
        }
        if response_duration is not None:
            response.duration = response_duration  # type: ignore

        actual = completion_cost(
            completion_response=response,
            model="whisper-1",
            call_type="atranscription",
        )

        assert actual == pytest.approx(billed_seconds * litellm.model_cost["whisper-1"]["output_cost_per_second"])
