"""
Unit tests for OpenAI Audio Transcription Guardrail Translation Handler
"""

import random
import re
from functools import reduce
from itertools import chain
from typing import Final, Literal

import pytest
from fastapi import HTTPException

from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms import get_guardrail_translation_mapping
from litellm.llms.openai.transcriptions.guardrail_translation.handler import (
    OpenAIAudioTranscriptionHandler,
)
from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
    ContentFilterGuardrail,
)
from litellm.types.guardrails import BlockedWord, ContentFilterAction
from litellm.types.utils import CallTypes, GenericGuardrailAPIInputs
from litellm.utils import TranscriptionResponse


class MockGuardrail(CustomGuardrail):
    """Mock guardrail for testing"""

    async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
        texts = inputs.get("texts", [])
        return {"texts": [f"{text} [GUARDRAILED]" for text in texts]}


class TestHandlerDiscovery:
    """Test that the handler is properly discovered"""

    def test_handler_discovered_for_transcription(self):
        """Test that transcription CallType is mapped to handler"""
        handler_class = get_guardrail_translation_mapping(CallTypes.transcription)
        assert handler_class == OpenAIAudioTranscriptionHandler

    def test_handler_discovered_for_atranscription(self):
        """Test that atranscription CallType is mapped to handler"""
        handler_class = get_guardrail_translation_mapping(CallTypes.atranscription)
        assert handler_class == OpenAIAudioTranscriptionHandler


class TestInputProcessing:
    """Test input processing functionality"""

    @pytest.mark.asyncio
    async def test_input_processing_is_noop(self):
        """Test that input processing returns data unchanged (audio files can't be guardrailed)"""
        handler = OpenAIAudioTranscriptionHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        data = {
            "model": "whisper-1",
            "file": "<audio file object>",
            "response_format": "json",
        }

        result = await handler.process_input_messages(data, guardrail)

        # Should return unchanged since audio files can't be text-guardrailed
        assert result == data
        assert result["model"] == "whisper-1"
        assert result["file"] == "<audio file object>"


class TestOutputProcessing:
    """Test output processing functionality"""

    @pytest.mark.asyncio
    async def test_process_simple_transcription(self):
        """Test processing a simple transcription response"""
        handler = OpenAIAudioTranscriptionHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        response = TranscriptionResponse(
            text="This is a test transcription",
        )

        result = await handler.process_output_response(response, guardrail)

        assert result.text == "This is a test transcription [GUARDRAILED]"

    @pytest.mark.asyncio
    async def test_process_transcription_with_metadata(self):
        """Test processing transcription with additional metadata"""
        handler = OpenAIAudioTranscriptionHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        response = TranscriptionResponse(
            text="Hello world",
        )
        # Add metadata
        response.duration = 3.5
        response.language = "en"

        result = await handler.process_output_response(response, guardrail)

        # Text should be guardrailed
        assert result.text == "Hello world [GUARDRAILED]"
        # Metadata should be preserved
        assert result.duration == 3.5
        assert result.language == "en"

    @pytest.mark.asyncio
    async def test_process_empty_text(self):
        """Test processing transcription with None text"""
        handler = OpenAIAudioTranscriptionHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        response = TranscriptionResponse(text=None)

        result = await handler.process_output_response(response, guardrail)

        # Should return unchanged when text is None
        assert result.text is None

    @pytest.mark.asyncio
    async def test_process_long_transcription(self):
        """Test processing a long transcription"""
        handler = OpenAIAudioTranscriptionHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        long_text = "This is a very long transcription. " * 100

        response = TranscriptionResponse(text=long_text)

        result = await handler.process_output_response(response, guardrail)

        assert result.text == f"{long_text} [GUARDRAILED]"
        assert long_text in result.text


class TestPIIMaskingScenario:
    """Test real-world scenario: PII masking in transcriptions"""

    @pytest.mark.asyncio
    async def test_pii_masking_in_transcription(self):
        """Test that PII can be masked from transcribed audio"""

        class PIIMaskingGuardrail(CustomGuardrail):
            """Mock PII masking guardrail"""

            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                # Simple mock: replace email-like patterns
                import re

                texts = inputs.get("texts", [])
                masked_texts = []
                for text in texts:
                    masked = re.sub(
                        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
                        "[EMAIL_REDACTED]",
                        text,
                    )
                    # Replace names (simple mock)
                    masked = masked.replace("John Doe", "[NAME_REDACTED]")
                    masked = masked.replace("555-1234", "[PHONE_REDACTED]")
                    masked_texts.append(masked)
                return {"texts": masked_texts}

        handler = OpenAIAudioTranscriptionHandler()
        guardrail = PIIMaskingGuardrail(guardrail_name="mask_pii")

        # Simulate transcription that contains PII
        response = TranscriptionResponse(
            text="My name is John Doe and you can reach me at john@example.com or call 555-1234"
        )

        result = await handler.process_output_response(response, guardrail)

        # Verify PII was masked
        assert "john@example.com" not in result.text
        assert "John Doe" not in result.text
        assert "555-1234" not in result.text
        assert "[EMAIL_REDACTED]" in result.text
        assert "[NAME_REDACTED]" in result.text
        assert "[PHONE_REDACTED]" in result.text

    @pytest.mark.asyncio
    async def test_meeting_transcription_pii_redaction(self):
        """Test PII redaction in a meeting transcription scenario"""

        class PIIMaskingGuardrail(CustomGuardrail):
            """Mock PII masking guardrail"""

            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                import re

                texts = inputs.get("texts", [])
                masked_texts = []
                for text in texts:
                    # Mask credit card numbers
                    masked = re.sub(r"\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}", "[CC_REDACTED]", text)
                    # Mask SSNs
                    masked = re.sub(r"\d{3}-\d{2}-\d{4}", "[SSN_REDACTED]", masked)
                    # Mask emails
                    masked = re.sub(
                        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
                        "[EMAIL_REDACTED]",
                        masked,
                    )
                    masked_texts.append(masked)
                return {"texts": masked_texts}

        handler = OpenAIAudioTranscriptionHandler()
        guardrail = PIIMaskingGuardrail(guardrail_name="mask_pii")

        # Simulate a meeting transcription with sensitive data
        meeting_text = (
            "During our call, the customer mentioned their card number is 4532-1234-5678-9010 "
            "and their SSN is 123-45-6789. You can email them at customer@company.com for follow-up."
        )

        response = TranscriptionResponse(text=meeting_text)
        result = await handler.process_output_response(response, guardrail)

        # Verify all PII was masked
        assert "4532-1234-5678-9010" not in result.text
        assert "123-45-6789" not in result.text
        assert "customer@company.com" not in result.text
        assert "[CC_REDACTED]" in result.text
        assert "[SSN_REDACTED]" in result.text
        assert "[EMAIL_REDACTED]" in result.text

    @pytest.mark.asyncio
    async def test_pii_is_masked_in_every_copy_of_the_transcript(self):
        class SSNMaskingGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                import re

                return {"texts": [re.sub(r"\d{3}-\d{2}-\d{4}", "[SSN]", text) for text in inputs.get("texts", [])]}

        response = TranscriptionResponse(
            text="my ssn is 123-45-6789",
            polished_text="My SSN is 123-45-6789.",
            segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": "my ssn is 123-45-6789"}],
            words=[
                {"word": "ssn", "start": 0.2, "end": 0.6},
                {"word": "123-45-6789", "start": 0.9, "end": 2.0},
            ],
        )

        result = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, SSNMaskingGuardrail(guardrail_name="mask_ssn")
        )

        assert "123-45-6789" not in result.model_dump_json()
        assert result.text == "my ssn is [SSN]"
        assert result.polished_text == "My SSN is [SSN]."
        assert result.segments == [{"id": 0, "start": 0.0, "end": 2.0, "text": "my ssn is [SSN]"}]
        assert result.words == [
            {"word": "ssn", "start": 0.2, "end": 0.6},
            {"word": "[SSN]", "start": 0.9, "end": 2.0},
        ]

    @pytest.mark.asyncio
    async def test_a_long_transcript_reaches_the_guardrail_as_one_text_per_copy(self):
        received: list[list[str]] = []

        class RecordingSSNGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                import re

                received.append(list(inputs.get("texts", [])))
                return {"texts": [re.sub(r"\d{3}-\d{2}-\d{4}", "[SSN]", text) for text in inputs.get("texts", [])]}

        spoken = ["word"] * 300 + ["123-45-6789"]
        response = TranscriptionResponse(text=" ".join(spoken))
        response["segments"] = [{"id": 0, "start": 0.0, "end": 301.0, "text": " ".join(spoken)}]
        response["words"] = [{"word": word, "start": float(i), "end": float(i + 1)} for i, word in enumerate(spoken)]

        result = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, RecordingSSNGuardrail(guardrail_name="mask_ssn")
        )

        assert [len(texts) for texts in received] == [3]
        assert "123-45-6789" not in result.model_dump_json()
        assert len(result.words) == len(spoken)
        assert result.words[-1] == {"word": "[SSN]", "start": 300.0, "end": 301.0}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("spoken", "masked_words"),
        [
            (["hi", "John", "Smith", "called"], ["hi", "[PERSON]", "", "called"]),
            (["John", "Smith", "John"], ["[PERSON]", "", "John"]),
            (
                ["John", "Smith", "met", "John", "Smith", "and", "John"],
                ["[PERSON]", "", "met", "[PERSON]", "", "and", "John"],
            ),
        ],
    )
    async def test_a_name_masked_across_words_puts_the_mask_in_the_first_of_those_words(
        self, spoken: list[str], masked_words: list[str]
    ):
        class NameMaskingGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                import re

                return {"texts": [re.sub(r"John\s+Smith", "[PERSON]", text) for text in inputs.get("texts", [])]}

        response = TranscriptionResponse(text=" ".join(spoken))
        response["words"] = [{"word": word, "start": float(i), "end": float(i + 1)} for i, word in enumerate(spoken)]

        result = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskingGuardrail(guardrail_name="mask_name")
        )

        assert "Smith" not in result.model_dump_json()
        assert result.words == [
            {"word": word, "start": float(i), "end": float(i + 1)} for i, word in enumerate(masked_words)
        ]

    @pytest.mark.asyncio
    async def test_a_blocked_phrase_spanning_words_is_masked_in_the_words_too(self):
        guardrail = ContentFilterGuardrail(
            guardrail_name="mask_name",
            blocked_words=[BlockedWord(keyword="Dana Smith", action=ContentFilterAction.MASK)],
        )
        spoken = ["Hi,", "this", "is", "Dana", "Smith", "calling"]
        response = TranscriptionResponse(text=" ".join(spoken))
        response["segments"] = [{"id": 0, "start": 0.0, "end": 6.0, "text": " ".join(spoken)}]
        response["words"] = [{"word": word, "start": float(i), "end": float(i + 1)} for i, word in enumerate(spoken)]

        result = await OpenAIAudioTranscriptionHandler().process_output_response(response, guardrail)

        assert "Smith" not in result.model_dump_json()
        assert [word["word"] for word in result.words] == ["Hi,", "this", "is", "[KEYWORD_REDACTED]", "", "calling"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("masked", "expected_texts"),
        [
            (None, ["first\nsecond", "third\nfourth"]),
            ("second", ["first\n[X]", "third\nfourth"]),
        ],
    )
    async def test_a_segment_with_a_line_break_keeps_its_own_text_and_timings(
        self, masked: str | None, expected_texts: list[str]
    ):
        class LineMaskingGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                texts = inputs.get("texts", [])
                if masked is None:
                    return {"texts": texts}
                return {"texts": [text.replace(masked, "[X]") for text in texts]}

        response = TranscriptionResponse(text="first second third fourth")
        response["segments"] = [
            {"id": 0, "start": 0.0, "end": 1.0, "text": "first\nsecond"},
            {"id": 1, "start": 1.0, "end": 2.0, "text": "third\nfourth"},
        ]

        result = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, LineMaskingGuardrail(guardrail_name="mask_line")
        )

        assert result.segments == [
            {"id": 0, "start": 0.0, "end": 1.0, "text": expected_texts[0]},
            {"id": 1, "start": 1.0, "end": 2.0, "text": expected_texts[1]},
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kept_text", [0, -1])
    async def test_a_guardrail_returning_one_text_leaves_no_unmasked_copy(self, kept_text: int):
        class SingleTextGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                scanned = inputs["texts"][kept_text]
                return {"texts": [scanned.replace("123-45-6789", "[SSN]")]}

        response = TranscriptionResponse(
            text="my ssn is 123-45-6789",
            polished_text="My SSN is 123-45-6789.",
            segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": "my ssn is 123-45-6789"}],
            words=[
                {"word": "ssn", "start": 0.2, "end": 0.6},
                {"word": "123-45-6789", "start": 0.9, "end": 2.0},
            ],
        )

        result = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, SingleTextGuardrail(guardrail_name="mask_ssn")
        )

        assert "123-45-6789" not in result.model_dump_json()
        assert "[SSN]" in result.text
        assert [(word["start"], word["end"]) for word in result.words] == [
            (0.2, 0.6),
            (0.9, 2.0),
        ]

    @staticmethod
    def _whisper_claim_response() -> TranscriptionResponse:
        spoken: Final = (
            "Hi this is Dana calling about my claim "
            "I spoke with your office last week about the delay "
            "Please call me back today"
        ).split()
        return TranscriptionResponse(
            text=(
                "Hi, this is Dana calling about my claim. "
                "I spoke with your office last week about the delay. "
                "Please call me back today."
            ),
            segments=[
                {"id": 0, "start": 0.0, "end": 2.4, "text": " Hi, this is Dana calling about my claim."},
                {"id": 1, "start": 2.4, "end": 5.6, "text": " I spoke with your office last week about the delay."},
                {"id": 2, "start": 5.6, "end": 7.7, "text": " Please call me back today."},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

    _MASKED_CLAIM_SEGMENTS = [
        " Hi, this is [PERSON] calling about my claim.",
        " I spoke with your office last week about the delay.",
        " Please call me back today.",
    ]

    @pytest.mark.asyncio
    async def test_a_guardrail_collapsing_whitespace_keeps_each_segment_its_own_text(self):
        class WhitespaceNormalizingNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [" ".join(text.replace("Dana", "[PERSON]").split()) for text in inputs["texts"]]}

        response: Final = self._whisper_claim_response()
        spoken: Final = [word["word"] for word in response.words]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, WhitespaceNormalizingNameMask(guardrail_name="ws_normalize")
        )

        assert [segment["text"] for segment in result.segments] == self._MASKED_CLAIM_SEGMENTS
        assert [word["word"] for word in result.words] == ["[PERSON]" if word == "Dana" else word for word in spoken]

    @pytest.mark.asyncio
    async def test_a_guardrail_collapsing_whitespace_keeps_its_mask_punctuation_on_unpunctuated_segments(self):
        class WhitespaceNormalizingInitialMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [" ".join(text.replace("Dana", "D.").split()) for text in inputs["texts"]]}

        segments: Final = ("please call Dana", "she is out")
        response: Final = TranscriptionResponse(
            text=" ".join(segments),
            segments=[
                {"id": index, "start": float(index), "end": index + 1.0, "text": text}
                for index, text in enumerate(segments)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, WhitespaceNormalizingInitialMask(guardrail_name="ws_initial")
        )

        assert [segment["text"] for segment in result.segments] == ["please call D.", "she is out"]

    @pytest.mark.asyncio
    async def test_a_guardrail_returning_only_the_masked_first_text_masks_every_segment_and_word(self):
        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("Dana", "[PERSON]")]}

        response: Final = self._whisper_claim_response()
        spoken: Final = [word["word"] for word in response.words]
        timings: Final = [(word["start"], word["end"]) for word in response.words]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_only")
        )

        assert "Dana" not in result.model_dump_json()
        assert [segment["text"] for segment in result.segments] == self._MASKED_CLAIM_SEGMENTS
        assert [word["word"] for word in result.words] == ["[PERSON]" if word == "Dana" else word for word in spoken]
        assert [(word["start"], word["end"]) for word in result.words] == timings

    @staticmethod
    def _first_text_only_name_mask() -> CustomGuardrail:
        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("Dana", "[PERSON]")]}

        return FirstTextOnlyNameMask(guardrail_name="first_text_only")

    @pytest.mark.asyncio
    async def test_words_only_a_copy_has_are_dropped_when_the_guardrail_returns_only_the_masked_first_text(self):
        spoken: Final = ["Hi", "this", "is", "Dana", "Whitfield"]
        response: Final = TranscriptionResponse(
            text="Hi, this is Dana.",
            segments=[{"id": 0, "start": 0.0, "end": 1.5, "text": " Hi, this is Dana Whitfield."}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )
        timings: Final = [(word["start"], word["end"]) for word in response.words]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._first_text_only_name_mask()
        )

        assert "Dana" not in result.model_dump_json()
        assert "Whitfield" not in result.model_dump_json()
        assert [word["word"] for word in result.words] == ["Hi", "this", "is", "[PERSON]", ""]
        assert [(word["start"], word["end"]) for word in result.words] == timings

    @pytest.mark.asyncio
    async def test_sub_word_tokens_spelling_a_text_word_keep_their_own_text_when_only_the_masked_first_text_returns(
        self,
    ):
        spoken: Final = ["Hi", "this", "is", "Dana", "about", "my", "cl", "aim"]
        response: Final = TranscriptionResponse(
            text="Hi, this is Dana about my claim.",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._first_text_only_name_mask()
        )

        assert [word["word"] for word in result.words] == ["[PERSON]" if word == "Dana" else word for word in spoken]

    @pytest.mark.asyncio
    async def test_words_split_at_inner_punctuation_keep_their_own_text_when_only_the_masked_first_text_returns(
        self,
    ):
        spoken: Final = ["Dana", "paid", "12", "000", "for", "the", "follow", "up", "at", "9", "30"]
        response: Final = TranscriptionResponse(
            text="Dana paid $12,000 for the follow-up at 9:30.",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._first_text_only_name_mask()
        )

        assert [word["word"] for word in result.words] == ["[PERSON]" if word == "Dana" else word for word in spoken]

    @pytest.mark.asyncio
    async def test_punctuated_words_keep_the_punctuation_after_a_masked_full_name(self):
        class FullNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [text.replace("Dana Whitfield", "[PERSON]") for text in inputs["texts"]]}

        spoken: Final = ["Hi,", "this", "is", "Dana", "Whitfield,", "and", "I", "called."]
        response: Final = TranscriptionResponse(
            text="Hi, this is Dana Whitfield, and I called.",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FullNameMask(guardrail_name="full_name")
        )

        assert [word["word"] for word in result.words] == ["Hi,", "this", "is", "[PERSON],", "", "and", "I", "called."]

    @pytest.mark.asyncio
    async def test_a_guardrail_keeping_line_breaks_keeps_each_segment_its_own_sentence(self):
        class NameAndAddressMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {
                    "texts": [
                        text.replace("Dana", "[PERSON NAME]").replace("Main Street", "[ADDRESS]")
                        for text in inputs["texts"]
                    ]
                }

        response: Final = TranscriptionResponse(
            text="Hi, this is Dana calling about my claim. Please send the papers to Main Street today.",
            segments=[
                {"id": 0, "start": 0.0, "end": 2.4, "text": " Hi, this is Dana calling about my claim."},
                {"id": 1, "start": 2.4, "end": 5.0, "text": " Please send the papers to Main Street today."},
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameAndAddressMask(guardrail_name="name_and_address")
        )

        assert [segment["text"] for segment in result.segments] == [
            " Hi, this is [PERSON NAME] calling about my claim.",
            " Please send the papers to [ADDRESS] today.",
        ]

    @pytest.mark.asyncio
    async def test_a_whole_extra_text_the_guardrail_returns_lands_in_no_word(self):
        class ApproveWithNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [*inputs["texts"], "Reviewed by policy."]}

        spoken: Final = ["thanks", "a", "lot", "and", "talk", "soon"]
        response: Final = TranscriptionResponse(
            text="Thanks a lot, and talk soon.",
            words=[{"word": word, "start": index * 0.4, "end": index * 0.4 + 0.4} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, ApproveWithNote(guardrail_name="approve_with_note")
        )

        assert result.text == "Thanks a lot, and talk soon."
        assert [word["word"] for word in result.words] == spoken

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    @pytest.mark.parametrize("note", ["Reviewed by policy.", ""])
    async def test_a_note_the_guardrail_adds_beside_every_masked_copy_lands_in_no_field(
        self, note: str, note_first: bool
    ):
        class NameMaskWithNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("Dana", "[PERSON]") for text in inputs["texts"]]
                return {"texts": [note, *masked] if note_first else [*masked, note]}

        spoken: Final = ["Hi", "this", "is", "Dana", "calling", "about", "my", "claim", "thanks"]
        response: Final = TranscriptionResponse(
            text="Hi, this is Dana calling about my claim. Thanks.",
            segments=[
                {"id": 0, "start": 0.0, "end": 2.4, "text": " Hi, this is Dana calling about my claim."},
                {"id": 1, "start": 2.4, "end": 3.0, "text": " Thanks."},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskWithNote(guardrail_name="name_mask_with_note")
        )

        assert result.text == "Hi, this is [PERSON] calling about my claim. Thanks."
        assert [segment["text"] for segment in result.segments] == [
            " Hi, this is [PERSON] calling about my claim.",
            " Thanks.",
        ]
        assert [word["word"] for word in result.words] == [word.replace("Dana", "[PERSON]") for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    async def test_a_note_made_of_words_the_transcript_also_says_lands_in_no_field(self, note_first: bool):
        note: Final = "The names in this meeting were masked by the team."

        class NameMaskWithCommonWordNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("Dana", "[PERSON]") for text in inputs["texts"]]
                return {"texts": [note, *masked] if note_first else [*masked, note]}

        first: Final = " Hi team, this is Dana with the notes from the meeting."
        second: Final = " The names in the budget were checked by finance. Thanks."
        spoken: Final = [word.strip(",.") for word in f"{first}{second}".split()]
        response: Final = TranscriptionResponse(
            text=f"{first}{second}".strip(),
            segments=[
                {"id": 0, "start": 0.0, "end": 3.0, "text": first},
                {"id": 1, "start": 3.0, "end": 6.0, "text": second},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskWithCommonWordNote(guardrail_name="name_mask_with_common_word_note")
        )

        assert result.text == f"{first}{second}".strip().replace("Dana", "[PERSON]")
        assert [segment["text"] for segment in result.segments] == [first.replace("Dana", "[PERSON]"), second]
        assert [word["word"] for word in result.words] == [word.replace("Dana", "[PERSON]") for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    async def test_a_note_sharing_most_words_of_a_short_clip_lands_in_no_field(self, note_first: bool):
        note: Final = "The names in this meeting were masked by the team."

        class NameMaskWithCommonWordNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("Dana Whitfield", "[PERSON]") for text in inputs["texts"]]
                return {"texts": [note, *masked] if note_first else [*masked, note]}

        spoken: Final = ["The", "team", "met", "Dana", "Whitfield", "in", "last", "meeting"]
        response: Final = TranscriptionResponse(
            text="The team met Dana Whitfield in last meeting.",
            segments=[{"id": 0, "start": 0.0, "end": 3.0, "text": " The team met Dana Whitfield in last meeting."}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskWithCommonWordNote(guardrail_name="name_mask_with_common_word_note")
        )

        assert result.text == "The team met [PERSON] in last meeting."
        assert [segment["text"] for segment in result.segments] == [" The team met [PERSON] in last meeting."]
        assert (
            " ".join(filter(None, (word["word"] for word in result.words))) == "The team met [PERSON] in last meeting"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("repeated", ["first", "last"])
    async def test_a_masked_copy_the_guardrail_returns_twice_lands_once_in_its_own_field(self, repeated: str):
        class NameMaskRepeatingOneCopy(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("Dana", "[PERSON]") for text in inputs["texts"]]
                return {"texts": [masked[0], *masked] if repeated == "first" else [*masked, masked[-1]]}

        first: Final = " Hi team, this is Dana with the budget."
        second: Final = " Any questions? Thanks."
        spoken: Final = [word.strip(",.?") for word in f"{first}{second}".split()]
        response: Final = TranscriptionResponse(
            text=f"{first}{second}".strip(),
            segments=[
                {"id": 0, "start": 0.0, "end": 3.0, "text": first},
                {"id": 1, "start": 3.0, "end": 5.0, "text": second},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskRepeatingOneCopy(guardrail_name="name_mask_repeating_one_copy")
        )

        assert result.text == f"{first}{second}".strip().replace("Dana", "[PERSON]")
        assert [segment["text"] for segment in result.segments] == [first.replace("Dana", "[PERSON]"), second]
        assert [word["word"] for word in result.words] == [word.replace("Dana", "[PERSON]") for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("masked_first", [True, False])
    @pytest.mark.parametrize("added_at", [None, "start", "between", "end"])
    @pytest.mark.parametrize("repeats_a_copy", [False, True])
    async def test_masked_copies_win_over_the_originals_the_guardrail_also_returns(
        self, masked_first: bool, added_at: str | None, repeats_a_copy: bool
    ):
        def mask(text: str) -> str:
            return text.replace("Dana", "[PERSON]").replace("555-0134", "[PHONE]")

        class NameMaskReturningOriginals(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [mask(text) for text in inputs["texts"]]
                returned: Final = [*masked, *inputs["texts"]] if masked_first else [*inputs["texts"], *masked]
                added: Final = masked[0] if repeats_a_copy else "Reviewed by policy."
                at: Final = {"start": 0, "between": len(masked), "end": len(returned)}
                return {
                    "texts": returned
                    if added_at is None
                    else [*returned[: at[added_at]], added, *returned[at[added_at] :]]
                }

        first: Final = " Hi team, this is Dana at 555-0134 with the budget."
        second: Final = " Any questions? Thanks."
        spoken: Final = [word.strip(",.?") for word in f"{first}{second}".split()]
        response: Final = TranscriptionResponse(
            text=f"{first}{second}".strip(),
            segments=[
                {"id": 0, "start": 0.0, "end": 3.0, "text": first},
                {"id": 1, "start": 3.0, "end": 5.0, "text": second},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskReturningOriginals(guardrail_name="name_mask_returning_originals")
        )

        assert result.text == mask(f"{first}{second}".strip())
        assert [segment["text"] for segment in result.segments] == [mask(first), second]
        assert [word["word"] for word in result.words] == [mask(word) for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("masked_first", [True, False])
    @pytest.mark.parametrize(
        "text, spoken",
        [
            ("Dana Whitfield.", ["Dana", "Whitfield"]),
            ("It's 555-0142.", ["It's", "555-0142"]),
            ("It's 555-0142", ["It's", "555-0142"]),
            ("The team met Dana Whitfield in last meeting.", None),
        ],
    )
    async def test_masked_copies_win_over_the_originals_on_a_clip_that_mostly_says_what_was_masked(
        self, masked_first: bool, text: str, spoken: list[str] | None
    ):
        def mask(sent: str) -> str:
            return sent.replace("Dana Whitfield", "[PERSON]").replace("555-0142", "[PHONE NUMBER]")

        class PIIMaskReturningOriginals(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [mask(sent) for sent in inputs["texts"]]
                return {"texts": [*masked, *inputs["texts"]] if masked_first else [*inputs["texts"], *masked]}

        segments: Final = [{"id": 0, "start": 0.0, "end": 2.0, "text": f" {text}"}]
        response: Final = (
            TranscriptionResponse(text=text, segments=segments)
            if spoken is None
            else TranscriptionResponse(
                text=text,
                segments=segments,
                words=[
                    {"word": word, "start": index * 0.5, "end": index * 0.5 + 0.5} for index, word in enumerate(spoken)
                ],
            )
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, PIIMaskReturningOriginals(guardrail_name="pii_mask_returning_originals")
        )

        assert result.text == mask(text)
        assert [segment["text"] for segment in result.segments] == [f" {mask(text)}"]
        assert "Dana" not in str(result.model_dump()) and "555" not in str(result.model_dump())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [True, False])
    @pytest.mark.parametrize("note", ["[flagged]", "Contains personal data.", "Flagged [PII] and sent for review."])
    @pytest.mark.parametrize(
        "text, segment",
        [
            ("Dana Whitfield.", " Dana Whitfield."),
            ("Dana Whitfield", " Dana Whitfield"),
            ("Dana Whitfield.", "Dana Whitfield."),
        ],
    )
    async def test_a_note_per_text_beside_the_unchanged_texts_changes_no_field(
        self, note_first: bool, note: str, text: str, segment: str
    ):
        class FlagEveryText(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                notes: Final = [note for _ in inputs["texts"]]
                return {"texts": [*notes, *inputs["texts"]] if note_first else [*inputs["texts"], *notes]}

        response: Final = TranscriptionResponse(
            text=text,
            segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": segment}],
            words=[{"word": "Dana", "start": 0.0, "end": 1.0}, {"word": "Whitfield", "start": 1.0, "end": 2.0}],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FlagEveryText(guardrail_name="flag_every_text")
        )

        assert result.text == text
        assert [entry["text"] for entry in result.segments] == [segment]
        assert [word["word"] for word in result.words] == ["Dana", "Whitfield"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, segment, spoken",
        [
            ("Dana Whitfield.", " Dana Whitfield.", ["Dana", "Whitfield"]),
            ("Dana Whitfield.", " Dana Whitfield.", ["Dana", "Whitfield."]),
            ("Dana Whitfield.", "Dana Whitfield.", ["Dana", "Whitfield"]),
            ("It's 555-0134.", " It's 555-0134.", ["It's", "555-0134"]),
            ("Dana Whitfield", "Dana Whitfield", ["Dana", "Whitfield."]),
        ],
    )
    async def test_a_repeated_first_copy_changes_no_field(self, text: str, segment: str, spoken: list[str]):
        class PIIMask(CustomGuardrail):
            def __init__(self, repeat_first: bool, guardrail_name: str) -> None:
                super().__init__(guardrail_name=guardrail_name)
                self.repeat_first = repeat_first

            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [
                    sent.replace("Dana Whitfield", "[PERSON]").replace("555-0134", "[PHONE NUMBER]")
                    for sent in inputs["texts"]
                ]
                return {"texts": [masked[0], *masked] if self.repeat_first else masked}

        def transcript() -> TranscriptionResponse:
            return TranscriptionResponse(
                text=text,
                segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": segment}],
                words=[
                    {"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)
                ],
            )

        handler: Final = OpenAIAudioTranscriptionHandler()
        once: Final = await handler.process_output_response(transcript(), PIIMask(False, guardrail_name="pii_mask"))
        repeated: Final = await handler.process_output_response(transcript(), PIIMask(True, guardrail_name="pii_mask"))

        assert "Dana" not in once.text and "555" not in once.text
        assert repeated.text == once.text
        assert [entry["text"] for entry in repeated.segments] == [entry["text"] for entry in once.segments]
        assert [word["word"] for word in repeated.words] == [word["word"] for word in once.words]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    async def test_a_bracketed_note_beside_every_masked_copy_lands_in_no_field(self, note_first: bool):
        note: Final = "[Reviewed by policy]"

        class NameMaskWithBracketedNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("Dana", "[PERSON]") for text in inputs["texts"]]
                return {"texts": [note, *masked] if note_first else [*masked, note]}

        spoken: Final = ["Hi", "this", "is", "Dana", "calling", "about", "my", "claim", "thanks"]
        response: Final = TranscriptionResponse(
            text="Hi, this is Dana calling about my claim. Thanks.",
            segments=[
                {"id": 0, "start": 0.0, "end": 2.4, "text": " Hi, this is Dana calling about my claim."},
                {"id": 1, "start": 2.4, "end": 3.0, "text": " Thanks."},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskWithBracketedNote(guardrail_name="name_mask_with_bracketed_note")
        )

        assert result.text == "Hi, this is [PERSON] calling about my claim. Thanks."
        assert [segment["text"] for segment in result.segments] == [
            " Hi, this is [PERSON] calling about my claim.",
            " Thanks.",
        ]
        assert [word["word"] for word in result.words] == [word.replace("Dana", "[PERSON]") for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    async def test_a_note_beside_copies_the_guardrail_rewords_around_a_mask_lands_in_no_field(self, note_first: bool):
        class RewordingNameMaskWithNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("It's Dana", "This is [NAME]") for text in inputs["texts"]]
                return {"texts": ["Reviewed by policy.", *masked] if note_first else [*masked, "Reviewed by policy."]}

        response: Final = TranscriptionResponse(
            text="It's Dana.",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " It's Dana."}],
            words=[{"word": "It's", "start": 0.0, "end": 0.5}, {"word": "Dana", "start": 0.5, "end": 1.0}],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, RewordingNameMaskWithNote(guardrail_name="rewording_name_mask_with_note")
        )

        assert result.text == "This is [NAME]."
        assert [segment["text"] for segment in result.segments] == [" This is [NAME]."]
        assert " ".join(filter(None, (word["word"] for word in result.words))) == "This is [NAME]"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    async def test_a_clip_that_only_says_a_name_keeps_the_masked_name_in_every_field_and_drops_the_note(
        self, note_first: bool
    ):
        class NameMaskWithNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = [text.replace("Dana Whitfield", "[PERSON]") for text in inputs["texts"]]
                return {"texts": ["Reviewed by policy.", *masked] if note_first else [*masked, "Reviewed by policy."]}

        response: Final = TranscriptionResponse(
            text="Dana Whitfield.",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " Dana Whitfield."}],
            words=[{"word": "Dana", "start": 0.0, "end": 0.5}, {"word": "Whitfield", "start": 0.5, "end": 1.0}],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskWithNote(guardrail_name="name_mask_with_note")
        )

        assert result.text == "[PERSON]."
        assert [segment["text"] for segment in result.segments] == [" [PERSON]."]
        assert [word["word"] for word in result.words] == ["[PERSON]", ""]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("masked_texts", ["every", "first", "last"])
    async def test_a_long_transcript_that_repeats_one_passage_is_masked_in_every_field(self, masked_texts: str):
        passage: Final = (
            " Thanks for calling. This is Dana Whitfield from the billing team, and I can help with your"
            " invoice today. Please hold while I pull up the account details for you."
        )
        repeats: Final = 8
        spoken: Final = [word.strip(",.") for word in passage.split()] * repeats

        class NameMaskOnSomeTexts(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                texts: Final = inputs["texts"]
                chosen: Final = {"every": texts, "first": texts[:1], "last": texts[-1:]}[masked_texts]
                return {"texts": [text.replace("Dana Whitfield", "[PERSON]") for text in chosen]}

        response: Final = TranscriptionResponse(
            text=(passage * repeats).strip(),
            segments=[
                {"id": index, "start": index * 9.0, "end": index * 9.0 + 9.0, "text": passage}
                for index in range(repeats)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskOnSomeTexts(guardrail_name="name_mask_on_some_texts")
        )

        masked_passage: Final = passage.replace("Dana Whitfield", "[PERSON]")
        assert result.text == (masked_passage * repeats).strip()
        assert [segment["text"] for segment in result.segments] == [masked_passage] * repeats
        assert [word["word"] for word in result.words] == [
            {"Dana": "[PERSON]", "Whitfield": ""}.get(word, word) for word in spoken
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "returned"),
        [
            ("Hi Dana.", lambda masked: [masked, "Reviewed by policy."]),
            ("Hi Dana.", lambda masked: ["Reviewed by policy.", masked]),
            (
                "Hi, this is Dana calling about my claim number four five six from last week. Thanks.",
                lambda masked: [masked.removesuffix(" Thanks."), "Thanks."],
            ),
        ],
    )
    async def test_text_keeps_the_whole_masked_transcript_and_no_note_when_the_guardrail_returns_more_texts(
        self, text: str, returned
    ):
        class NameMaskInMoreTexts(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": returned(inputs["texts"][0].replace("Dana", "[PERSON]"))}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(text=text), NameMaskInMoreTexts(guardrail_name="name_mask_in_more_texts")
        )

        assert result.text == text.replace("Dana", "[PERSON]")

    @pytest.mark.asyncio
    async def test_a_note_never_replaces_a_transcript_the_guardrail_masked_whole(self):
        class WholeMaskAfterNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": ["Reviewed by policy.", "[PERSON]."]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(text="Dana."), WholeMaskAfterNote(guardrail_name="whole_mask_after_note")
        )

        assert "[PERSON]" in result.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("note_first", [False, True])
    @pytest.mark.parametrize("note", ["[flagged]", "[flagged]."])
    @pytest.mark.parametrize("segment", [None, "Dana Whitfield."])
    async def test_one_bracketed_note_never_replaces_a_transcript_the_guardrail_left_alone(
        self, note_first: bool, note: str, segment: str | None
    ):
        class BracketedNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [note, *inputs["texts"]] if note_first else [*inputs["texts"], note]}

        response: Final = (
            TranscriptionResponse(text="Dana Whitfield.")
            if segment is None
            else TranscriptionResponse(
                text="Dana Whitfield.",
                segments=[{"id": "seg_0", "start": 0.0, "end": 2.0, "text": segment, "speaker": "A"}],
            )
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, BracketedNote(guardrail_name="bracketed_note")
        )

        assert result.text == "Dana Whitfield."
        assert [entry["text"] for entry in getattr(result, "segments", None) or []] == (
            [] if segment is None else [segment]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("spoken", "name", "mask", "note", "masked_segment", "masked_words"),
        [
            (["Call", "Dana", "Smith"], "Dana Smith", "[PERSON]", "", " Call [PERSON].", ["Call", "[PERSON]", ""]),
            (["Hi", "Dana"], "Dana", "[PERSON NAME]", "", " Hi [PERSON NAME].", ["Hi", "[PERSON NAME]"]),
            (
                ["Call", "Dana", "back"],
                "Dana",
                "[PERSON]",
                " (reviewed)",
                " Call [PERSON] back. (reviewed)",
                ["Call", "[PERSON]", "back (reviewed)"],
            ),
        ],
    )
    async def test_a_short_transcript_mostly_masked_by_a_one_text_guardrail_keeps_its_segments_and_words(
        self, spoken, name, mask, note, masked_segment, masked_words
    ):
        class FirstTextOnlyMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(name, mask) + note]}

        sentence: Final = " ".join(spoken) + "."
        response: Final = TranscriptionResponse(
            text=sentence,
            segments=[{"id": 0, "start": 0.0, "end": 1.2, "text": f" {sentence}"}],
            words=[{"word": word, "start": index * 0.4, "end": index * 0.4 + 0.4} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyMask(guardrail_name="first_text_short")
        )

        assert [segment["text"] for segment in result.segments] == [masked_segment]
        assert [word["word"] for word in result.words] == masked_words

    @pytest.mark.asyncio
    async def test_a_masked_punctuation_only_token_is_masked_in_every_copy_when_the_guardrail_returns_one_text(self):
        class FirstTextOnlySecretMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("@#$%", "****")]}

        spoken: Final = ["My", "password", "is", "@#$%", "today"]
        response: Final = TranscriptionResponse(
            text="My password is @#$% today.",
            segments=[{"id": 0, "start": 0.0, "end": 1.5, "text": " My password is @#$% today."}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySecretMask(guardrail_name="first_text_secret")
        )

        assert "@#$%" not in result.model_dump_json()
        assert [segment["text"] for segment in result.segments] == [" My password is **** today."]
        assert [word["word"] for word in result.words] == ["My", "password", "is", "****", "today"]

    @pytest.mark.asyncio
    async def test_a_one_text_reply_replacing_the_transcript_leaves_no_part_of_it_in_segments_or_words(self):
        refusal: Final = "Sorry, I can't help with that. The model response has a violation score of 0.91."

        class ReplaceWithRefusal(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [refusal]}

        response: Final = self._whisper_claim_response()

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, ReplaceWithRefusal(guardrail_name="passthrough_refusal")
        )

        assert result.text == refusal
        assert [segment["text"] for segment in result.segments] == ["", "", ""]
        assert {word["word"] for word in result.words} == {""}

    @pytest.mark.asyncio
    async def test_segments_keep_their_punctuation_when_the_guardrail_returns_only_the_masked_word_list(self):
        class LastTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1].replace("Dana", "[PERSON]")]}

        response: Final = self._whisper_claim_response()
        spoken: Final = [word["word"] for word in response.words]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, LastTextOnlyNameMask(guardrail_name="last_text_only")
        )

        assert "Dana" not in result.model_dump_json()
        assert result.text == "".join(self._MASKED_CLAIM_SEGMENTS).strip()
        assert [segment["text"] for segment in result.segments] == self._MASKED_CLAIM_SEGMENTS
        assert [word["word"] for word in result.words] == ["[PERSON]" if word == "Dana" else word for word in spoken]

    @pytest.mark.asyncio
    async def test_a_full_name_masked_only_in_the_word_list_keeps_the_sentence_end_in_text_and_segments(self):
        class LastTextOnlyFullNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [re.sub(r"\bDana(?: Whitfield)?\b", "[PERSON]", inputs["texts"][-1])]}

        masked_segments: Final = [
            " Hello, my name is [PERSON].",
            " I spoke with your office last week.",
            " Please call [PERSON] back today.",
        ]
        spoken: Final = (
            "Hello my name is Dana Whitfield I spoke with your office last week Please call Dana back today".split()
        )
        response: Final = TranscriptionResponse(
            text="Hello, my name is Dana Whitfield. I spoke with your office last week. Please call Dana back today.",
            segments=[
                {"id": 0, "start": 0.0, "end": 2.0, "text": " Hello, my name is Dana Whitfield."},
                {"id": 1, "start": 2.0, "end": 4.0, "text": " I spoke with your office last week."},
                {"id": 2, "start": 4.0, "end": 6.0, "text": " Please call Dana back today."},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, LastTextOnlyFullNameMask(guardrail_name="last_text_full_name")
        )

        assert result.text == "".join(masked_segments).strip()
        assert [segment["text"] for segment in result.segments] == masked_segments

    @pytest.mark.asyncio
    async def test_a_one_text_refusal_sharing_words_with_the_word_list_still_replaces_the_text(self):
        refusal: Final = "Sorry, blocked. Call back"

        class ReplaceWithRefusal(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [refusal]}

        spoken: Final = ("Please", "call", "me", "back", "now")
        response: Final = TranscriptionResponse(
            text="Please call me back now.",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " Please call me back now."}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, ReplaceWithRefusal(guardrail_name="passthrough_refusal")
        )

        assert result.text == refusal
        assert [segment["text"] for segment in result.segments] == [""]
        assert [word["word"] for word in result.words] == ["", "", "", "", ""]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, spoken, refusal",
        [
            (
                "This transcript was withheld.",
                ("This", "transcript", "was", "withheld"),
                "This transcript was withheld by policy.",
            ),
            ("Call me back.", ("Call", "me", "back"), "Policy blocked this, call back"),
            ("Call me back.", ("Call", "me", "back"), "Blocked: call me back"),
            ("Yes, no, no, maybe.", ("yes", "no", "no", "maybe"), "Note: yes no no Maybe"),
            ("Yes, no, no, maybe.", ("yes", "no", "no", "maybe"), "Yes no no maybe (flagged)"),
            ("No, no, no, no!", ("no", "no", "no", "no"), "Note: no no (flagged) no no."),
            ("One two, three four five.", ("one", "two", "three", "four", "five"), "Note: one two three four Five"),
        ],
    )
    async def test_a_one_text_refusal_closer_to_the_word_list_than_to_the_text_comes_back_as_the_text(
        self, text: str, spoken: tuple[str, ...], refusal: str
    ):
        class ReplaceWithRefusal(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [refusal]}

        response: Final = TranscriptionResponse(
            text=text,
            segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": f" {text}"}],
            words=[{"word": word, "start": index * 0.5, "end": index * 0.5 + 0.5} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, ReplaceWithRefusal(guardrail_name="passthrough_refusal")
        )

        assert result.text == refusal

    @pytest.mark.asyncio
    async def test_entries_emptied_by_a_mask_carry_no_stray_spaces_or_punctuation(self):
        class FirstTextOnlyFullNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("Dana Smith", "[PERSON]")]}

        spoken: Final = ["Hi", "this", "is", "Dana", "Smith", "then", "Dana", "Smith", "spoke", "with", "you"]
        response: Final = TranscriptionResponse(
            text="Hi this is Dana Smith. then Dana Smith spoke with you.",
            segments=[
                {"id": 0, "start": 0.0, "end": 1.5, "text": " Hi this is Dana Smith."},
                {"id": 1, "start": 1.5, "end": 3.0, "text": " then Dana Smith spoke with you."},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyFullNameMask(guardrail_name="full_name")
        )

        assert [segment["text"] for segment in result.segments] == [
            " Hi this is [PERSON].",
            " then [PERSON] spoke with you.",
        ]
        assert [word["word"] for word in result.words] == [
            "Hi",
            "this",
            "is",
            "[PERSON]",
            "",
            "then",
            "[PERSON]",
            "",
            "spoke",
            "with",
            "you",
        ]

    @pytest.mark.asyncio
    async def test_segments_a_whole_transcript_mask_empties_come_back_empty(self):
        class WholeTranscriptMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": ["[REDACTED TRANSCRIPT]" for _ in inputs["texts"]]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            self._whisper_claim_response(), WholeTranscriptMask(guardrail_name="whole_transcript")
        )

        assert [segment["text"] for segment in result.segments] == [" [REDACTED TRANSCRIPT]", "", ""]

    @staticmethod
    def _every_text_replaced_by(message: str) -> CustomGuardrail:
        class EveryTextReplaced(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [message for _ in inputs["texts"]]}

        return EveryTextReplaced(guardrail_name="every_text_replaced")

    @pytest.mark.asyncio
    async def test_a_chinese_refusal_sharing_the_last_words_comes_back_whole_in_the_first_word(self):
        refusal: Final = "抱歉，根据政策，这段录音不能显示，请稍后回电话。"
        spoken: Final = ("你好", "我是", "李", "明", "有", "事", "请", "稍后", "回", "电话。")
        response: Final = TranscriptionResponse(
            text="你好，我是李明，有事请稍后回电话。",
            segments=[{"id": 0, "start": 0.0, "end": 3.0, "text": "你好，我是李明，有事请稍后回电话。"}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._every_text_replaced_by(refusal)
        )

        assert [segment["text"] for segment in result.segments] == [refusal]
        assert [word["word"] for word in result.words] == [refusal, *("" for _ in spoken[1:])]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "spoken, masked, masked_words",
        [
            (
                ("hi", "Dana", "Whitfield", "555-0134"),
                "hi [PERSON NAME] [PHONE NUMBER]",
                ["hi", "[PERSON NAME] [PHONE NUMBER]", "", ""],
            ),
            (("Dana", "Whitfield"), "[FIRST_NAME] [LAST_NAME]", ["[FIRST_NAME]", "[LAST_NAME]"]),
        ],
    )
    async def test_a_short_clip_masked_almost_whole_keeps_its_masks_and_other_words_in_place(
        self, spoken: tuple[str, ...], masked: str, masked_words: list[str]
    ):
        response: Final = TranscriptionResponse(text=" ".join(spoken))
        response["words"] = [{"word": word, "start": float(i), "end": float(i + 1)} for i, word in enumerate(spoken)]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._every_text_replaced_by(masked)
        )

        assert [word["word"] for word in result.words] == masked_words

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "spoken, guardrailed, guardrailed_words",
        [
            (
                ("call", "Dana", "Whitfield", "back", "this", "afternoon"),
                "call [PERSON] back this afternoon (reviewed)",
                ["call", "[PERSON]", "", "back", "this", "afternoon (reviewed)"],
            ),
            (
                ("call", "Dana", "Whitfield", "back", "this", "afternoon"),
                "Reviewed: call [PERSON] back this afternoon",
                ["Reviewed: call", "[PERSON]", "", "back", "this", "afternoon"],
            ),
            (("call", "me", "back"), "call me back (reviewed)", ["call", "me", "back (reviewed)"]),
            (("call", "me", "back"), "Reviewed: call me back", ["Reviewed: call", "me", "back"]),
            (("hi",), "hi (reviewed)", ["hi (reviewed)"]),
            (("call", "me", "back"), "call me (beep) back", ["call", "me (beep)", "back"]),
            (("Dana", "called", "back"), "[PERSON] called back (reviewed)", ["[PERSON]", "called", "back (reviewed)"]),
            (
                ("no", "no", "no", "no"),
                "Note: no no (beep) no [REDACTED]",
                ["Note: no", "no (beep)", "no", "[REDACTED]"],
            ),
            (
                ("j", "r", "smith", "called"),
                "Note: content was reviewed. [PERSON] called",
                ["Note: content was reviewed. [PERSON]", "", "", "called"],
            ),
        ],
    )
    async def test_text_a_guardrail_adds_between_or_around_the_words_stays_on_the_nearest_word(
        self, spoken: tuple[str, ...], guardrailed: str, guardrailed_words: list[str]
    ):
        response: Final = TranscriptionResponse(text=" ".join(spoken))
        response["words"] = [{"word": word, "start": float(i), "end": float(i + 1)} for i, word in enumerate(spoken)]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._every_text_replaced_by(guardrailed)
        )

        assert [word["word"] for word in result.words] == guardrailed_words

    @pytest.mark.asyncio
    async def test_a_chinese_block_message_comes_back_whole_in_the_first_caption(self):
        block: Final = "抱歉，此内容已被屏蔽。"
        captions: Final = ("你好，我是李明。", "今天下午我会给张明打电话。", "请注意接听，谢谢。")
        response: Final = TranscriptionResponse(
            text="".join(captions),
            segments=[
                {"id": index, "start": index * 2.0, "end": index * 2.0 + 2.0, "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._every_text_replaced_by(block)
        )

        assert [segment["text"] for segment in result.segments] == [block, "", ""]

    @pytest.mark.asyncio
    async def test_a_guardrail_returning_only_the_first_text_unchanged_keeps_every_copy(
        self,
    ):
        class FirstTextGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": inputs["texts"][:1]}

        response: Final = TranscriptionResponse(
            text="hello there. how are you",
            polished_text="Hello there. How are you?",
            segments=[
                {"id": 0, "start": 0.0, "end": 1.0, "text": "hello there."},
                {"id": 1, "start": 1.0, "end": 2.0, "text": "how are you"},
            ],
            words=[
                {"word": "hello", "start": 0.0, "end": 0.4},
                {"word": "there", "start": 0.4, "end": 1.0},
                {"word": "how", "start": 1.0, "end": 1.3},
                {"word": "are", "start": 1.3, "end": 1.6},
                {"word": "you", "start": 1.6, "end": 2.0},
            ],
        )
        before: Final = response.model_dump_json()

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextGuardrail(guardrail_name="scan_first")
        )

        assert result.model_dump_json() == before

    @pytest.mark.asyncio
    async def test_a_mask_equal_to_another_copy_is_still_applied(self):
        class BlankEveryTextGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": ["" for _ in inputs["texts"]]}

        response: Final = TranscriptionResponse(
            text="call 555-1234",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": ""}],
            words=[
                {"word": "call", "start": 0.0, "end": 0.4},
                {"word": "555-1234", "start": 0.4, "end": 1.0},
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, BlankEveryTextGuardrail(guardrail_name="blank_all")
        )

        assert "555-1234" not in result.model_dump_json()

    @pytest.mark.asyncio
    async def test_a_guardrail_returning_no_texts_leaves_the_transcript_unchanged(self):
        class NoTextsGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {}

        response: Final = TranscriptionResponse(
            text="hello there",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": "hello there"}],
            words=[
                {"word": "hello", "start": 0.0, "end": 0.5},
                {"word": "there", "start": 0.5, "end": 1.0},
            ],
        )
        before: Final = response.model_dump_json()

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NoTextsGuardrail(guardrail_name="noop")
        )

        assert result.model_dump_json() == before

    @pytest.mark.asyncio
    async def test_an_empty_polished_text_stays_empty_when_the_guardrail_drops_empty_texts(self):
        class EmptyDroppingNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [text.replace("John Smith", "[PERSON]") for text in inputs["texts"] if text]}

        response: Final = TranscriptionResponse(
            text="Hi, this is John Smith. Talk soon.",
            polished_text="",
            segments=[
                {"id": 0, "start": 0.0, "end": 1.0, "text": " Hi, this is John Smith."},
                {"id": 1, "start": 1.0, "end": 2.0, "text": " Talk soon."},
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, EmptyDroppingNameMask(guardrail_name="drop_empty")
        )

        assert result.text == "Hi, this is [PERSON]. Talk soon."
        assert result.polished_text == ""
        assert [segment["text"] for segment in result.segments] == [" Hi, this is [PERSON].", " Talk soon."]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_drops_empty_texts_keeps_the_space_it_wrote_before_a_fullwidth_mark(self):
        def guarded(original: str) -> str:
            return original.replace("Dana", "").translate(str.maketrans(",.\n", "，。 "))

        class EmptyDroppingNameDeleteAndMarks(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [guarded(text) for text in inputs["texts"] if text]}

        captions: Final = (" The answer is, I think, Dana.", " Thanks.")
        response: Final = TranscriptionResponse(
            text="The answer is, I think, Dana. Thanks.",
            polished_text="",
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, EmptyDroppingNameDeleteAndMarks(guardrail_name="drop_empty_delete_and_marks")
        )

        assert result.text == guarded("The answer is, I think, Dana. Thanks.")
        assert result.polished_text == ""
        assert [segment["text"] for segment in result.segments] == [guarded(caption) for caption in captions]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply", ["", "."])
    async def test_a_blank_one_text_reply_leaves_no_transcript_word_beside_an_empty_polished_text(self, reply: str):
        class BlankReply(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [reply]}

        spoken: Final = "hi this is john smith talk soon"
        response: Final = TranscriptionResponse(
            text=spoken,
            polished_text="",
            segments=[
                {"id": 0, "start": 0.0, "end": 1.0, "text": " hi this is john smith"},
                {"id": 1, "start": 1.0, "end": 2.0, "text": " talk soon"},
            ],
            words=[
                {"word": word, "start": float(index), "end": float(index + 1)}
                for index, word in enumerate(spoken.split())
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, BlankReply(guardrail_name="blank")
        )

        fields: Final = (
            result.text,
            result.polished_text,
            *(segment["text"] for segment in result.segments),
            *(word["word"] for word in result.words),
        )
        assert not [field for field in fields if any(word in field for word in spoken.split())]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "replacement"), [("Dana", "D."), ("Dana Whitfield", "D."), ("Dana Whitfield", "")]
    )
    async def test_a_guardrail_returning_every_text_keeps_its_own_edits_in_segments_and_words(
        self, name: str, replacement: str
    ):
        class EveryTextNameEdit(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [text.replace(name, replacement) for text in inputs["texts"]]}

        segment: Final = " Hi, my name is Dana Whitfield and I am calling about my claim."
        spoken: Final = [
            "Hi",
            "my",
            "name",
            "is",
            "Dana",
            "Whitfield",
            "and",
            "I",
            "am",
            "calling",
            "about",
            "my",
            "claim",
        ]
        response: Final = TranscriptionResponse(
            text=segment.strip(),
            polished_text=segment.strip(),
            segments=[{"id": 0, "start": 0.0, "end": 4.0, "text": segment}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )
        name_words: Final = name.split()

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, EveryTextNameEdit(guardrail_name="every_text_edit")
        )

        assert result.polished_text == segment.strip().replace(name, replacement)
        assert [segment["text"] for segment in result.segments] == [segment.replace(name, replacement)]
        assert [word["word"] for word in result.words] == [
            replacement if word == name_words[0] else "" if word in name_words else word for word in spoken
        ]

    @pytest.mark.asyncio
    async def test_a_guardrail_deleting_names_side_by_side_leaves_what_remains_on_its_own_word(self):
        class EveryTextNameDelete(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [text.replace("Whitfield", "").replace("Dana", "") for text in inputs["texts"]]}

        spoken: Final = ["Call", "Whitfield", "Dana's", "line."]
        response: Final = TranscriptionResponse(
            text=" ".join(spoken),
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, EveryTextNameDelete(guardrail_name="every_text_delete")
        )

        assert [word["word"] for word in result.words] == ["Call", "", "'s", "line."]

    @pytest.mark.asyncio
    async def test_a_guardrail_adding_line_breaks_keeps_each_segment_its_own_sentences(self):
        class NameMaskOneSentencePerLine(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [text.replace("Dana", "[PERSON]").replace(". ", ".\n") for text in inputs["texts"]]}

        response: Final = TranscriptionResponse(
            text="Hi, I am Dana. I have a claim. Please call back.",
            segments=[
                {"id": 0, "start": 0.0, "end": 2.0, "text": " Hi, I am Dana. I have a claim."},
                {"id": 1, "start": 2.0, "end": 3.0, "text": " Please call back."},
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameMaskOneSentencePerLine(guardrail_name="name_mask_line_per_sentence")
        )

        assert [segment["text"] for segment in result.segments] == [
            " Hi, I am [PERSON]. I have a claim.",
            " Please call back.",
        ]

    @staticmethod
    def _claim_with_phone_response() -> TranscriptionResponse:
        spoken: Final = (
            "Hi this is Dana Whitfield calling about my insurance claim from last week "
            "You can reach me at 555-0100 any time this afternoon"
        ).split()
        return TranscriptionResponse(
            text=(
                "Hi, this is Dana Whitfield calling about my insurance claim from last week. "
                "You can reach me at 555-0100 any time this afternoon."
            ),
            segments=[
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 4.0,
                    "text": " Hi, this is Dana Whitfield calling about my insurance claim from last week.",
                },
                {"id": 1, "start": 4.0, "end": 7.0, "text": " You can reach me at 555-0100 any time this afternoon."},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

    @staticmethod
    def _name_and_phone_masked(text: str) -> str:
        return text.replace("Dana Whitfield", "[PERSON]").replace("555-0100", "[PHONE NUMBER]")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("collapse_whitespace", [False, True])
    async def test_masks_that_keep_the_word_count_still_mask_each_segment_in_place(self, collapse_whitespace: bool):
        masked: Final = self._name_and_phone_masked

        class NameAndPhoneMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                if collapse_whitespace:
                    return {"texts": [" ".join(masked(text).split()) for text in inputs["texts"]]}
                return {"texts": [masked(inputs["texts"][0])]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            self._claim_with_phone_response(), NameAndPhoneMask(guardrail_name="name_and_phone")
        )

        assert "Dana" not in result.model_dump_json()
        assert "555-0100" not in result.model_dump_json()
        assert [segment["text"] for segment in result.segments] == [
            " Hi, this is [PERSON] calling about my insurance claim from last week.",
            " You can reach me at [PHONE NUMBER] any time this afternoon.",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("every_text", [False, True])
    async def test_masks_that_keep_the_word_count_mask_each_word_in_place(self, every_text: bool):
        masked: Final = self._name_and_phone_masked

        class NameAndPhoneMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [masked(text) for text in inputs["texts"][: None if every_text else 1]]}

        response: Final = self._claim_with_phone_response()
        spoken: Final = [word["word"] for word in response.words]

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, NameAndPhoneMask(guardrail_name="name_and_phone")
        )

        assert [word["word"] for word in result.words] == [
            {"Dana": "[PERSON]", "Whitfield": "", "555-0100": "[PHONE NUMBER]"}.get(word, word) for word in spoken
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sentences",
        [
            (
                (
                    "你好,我是王晓明,我打电话是关于我的保险理赔",
                    ("你好", "我是", "王", "晓", "明", "我", "打电话", "是", "关于", "我的", "保险", "理赔"),
                ),
                ("上周我和你们办公室谈过延误的事", ("上周", "我", "和", "你们", "办公室", "谈过", "延误", "的", "事")),
                ("请今天下午给我回电话", ("请", "今天", "下午", "给我", "回", "电话")),
            ),
            (
                ("你好,我打电话是关于我的保险理赔", ("你好", "我", "打电话", "是", "关于", "我的", "保险", "理赔")),
                (
                    "上周王晓明和你们办公室谈过延误的事",
                    ("上周", "王", "晓", "明", "和", "你们", "办公室", "谈过", "延误", "的", "事"),
                ),
                ("请今天下午给我回电话", ("请", "今天", "下午", "给我", "回", "电话")),
            ),
        ],
    )
    async def test_words_finer_than_the_text_keep_the_unmasked_sentences_when_the_guardrail_returns_one_text(
        self, sentences: tuple[tuple[str, tuple[str, ...]], ...]
    ):
        class FirstTextOnlyChineseNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("王晓明", "[PERSON]")]}

        texts: Final = [text for text, _ in sentences]
        spoken: Final = [word for _, words in sentences for word in words]
        response: Final = TranscriptionResponse(
            text=" ".join(texts),
            segments=[
                {"id": index, "start": float(index), "end": index + 1.0, "text": text}
                for index, text in enumerate(texts)
            ],
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyChineseNameMask(guardrail_name="first_text_zh")
        )

        assert [segment["text"] for segment in result.segments] == [
            text.replace("王晓明", "[PERSON]") for text in texts
        ]
        assert [word["word"] for word in result.words] == [
            {"王": "[PERSON]", "晓": "", "明": ""}.get(word, word) for word in spoken
        ]

    @pytest.mark.asyncio
    async def test_a_masked_symbol_only_word_in_words_finer_than_the_text_is_not_left_readable(self):
        class FirstTextOnlySecretMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("@#$%", "****")]}

        spoken: Final = ["我的", "密码", "是@#$%", "谢谢", "你"]
        response: Final = TranscriptionResponse(
            text="我的密码是 @#$% 谢谢你",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySecretMask(guardrail_name="first_text_secret_zh")
        )

        assert "@#$%" not in result.model_dump_json()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "spoken", "old", "new", "expected"),
        [
            (
                "the code is safe @#$% now",
                ["the", "code", "is", "safe@#$%", "now"],
                "@#$%",
                "[SECRET]",
                ["the", "code", "is", "safe[SECRET]", "now"],
            ),
            (
                "the code is safe @#$% now",
                ["the", "code", "is", "safe", "@#$%now"],
                "@#$%",
                "[SECRET]",
                ["the", "code", "is", "safe", "[SECRET]now"],
            ),
            (
                "the code is safe now @#$%",
                ["the", "code", "is", "safe@#$%", "now"],
                "@#$%",
                "[SECRET]",
                ["the", "code", "is", "safe", "now"],
            ),
            (
                "the code is safe @#$% now",
                ["the", "code", "is", "safe@#", "$%now"],
                "@#$%",
                "[SECRET]",
                ["the", "code", "is", "safe", "now"],
            ),
            (
                "pick up bread ; then go",
                ["pick", "up", "bread;", "then", "go"],
                ";",
                ",",
                ["pick", "up", "bread,", "then", "go"],
            ),
            ("a ; b ; c", ["a;", "b;", "c"], "a ; b", "a , b", ["a,", "b;", "c"]),
            (
                "pick up bread; then go",
                ["pick", "up", "bread;", "then", "go"],
                ";",
                ",",
                ["pick", "up", "bread,", "then", "go"],
            ),
            ("wait@# then go", ["wait@#", "then", "go"], "@#", "*", ["wait*", "then", "go"]),
            (
                "call Dana @#$% now",
                ["call", "Dana@#$%", "now"],
                "Dana @#$%",
                "[PERSON] [SECRET]",
                ["call", "[PERSON][SECRET]", "now"],
            ),
            (
                "call @#$% Dana now",
                ["call", "@#$%Dana", "now"],
                "@#$% Dana",
                "[SECRET] [PERSON]",
                ["call", "[SECRET][PERSON]", "now"],
            ),
        ],
    )
    async def test_a_changed_symbol_glued_to_a_kept_word_carries_the_change_and_keeps_the_word(
        self, text: str, spoken: list[str], old: str, new: str, expected: list[str]
    ):
        class FirstTextOnlyReplace(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(old, new)]}

        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyReplace(guardrail_name="first_text_glued_symbol")
        )

        assert result.text == text.replace(old, new)
        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "captions", "old", "new", "expected"),
        [
            ("pick up bread ; then go", [" pick up bread; then go"], ";", ",", [" pick up bread, then go"]),
            ("pick up bread; then go", [" pick up bread; then go"], ";", ",", [" pick up bread, then go"]),
            (
                "Shopping list -milk-eggs -Dana: then go",
                [" Shopping list-milk-eggs-Dana:", " then go"],
                "Dana",
                "[PERSON]",
                [" Shopping list -milk-eggs -[PERSON]:", " then go"],
            ),
            (
                "Shopping list ,--milk--bread ; then go",
                [" Shopping list,--milk--bread; then", " go"],
                ";",
                ",",
                [" Shopping list ,--milk--bread, then", " go"],
            ),
        ],
    )
    async def test_a_rewrite_glued_into_a_segment_word_keeps_every_word_of_it(
        self, text: str, captions: list[str], old: str, new: str, expected: list[str]
    ):
        class FirstTextOnlyRewrite(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(old, new)]}

        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": index + 1.0, "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyRewrite(guardrail_name="first_text_glued_rewrite")
        )

        assert result.text == text.replace(old, new)
        assert [segment["text"] for segment in result.segments] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "spoken", "secret", "expected"),
        [
            (
                "My password is abc@#$% today",
                ("My", "password", "is", "abc", "@#$%", "today"),
                "abc@#$%",
                ["My", "password", "is", "[SECRET]", "", "today"],
            ),
            (
                "My password is @#$%abc today",
                ("My", "password", "is", "@#$%", "abc", "today"),
                "@#$%abc",
                ["My", "password", "is", "", "[SECRET]", "today"],
            ),
            (
                "我的密码是abc@#$% 谢谢你",
                ("我的", "密码", "是", "abc", "@#$%", "谢谢", "你"),
                "abc@#$%",
                ["我的", "密码", "是", "[SECRET]", "", "谢谢", "你"],
            ),
            (
                "我的密码是 @#$%abc谢谢你",
                ("我的", "密码", "是", "@#$%", "abc", "谢谢", "你"),
                "@#$%abc",
                ["我的", "密码", "是", "", "[SECRET]", "谢谢", "你"],
            ),
            ("Hello, Dana, bye", ("Hello", ",", "Dana", ",", "bye"), "Dana", ["Hello", ",", "[SECRET]", ",", "bye"]),
            (
                "รหัสผ่านคือabc@#$% ขอบคุณ",
                ("รหัส", "ผ่าน", "คือ", "abc", "@#$%", "ขอบคุณ"),
                "abc@#$%",
                ["รหัสผ่านคือ[SECRET]", "", "", "", "", "ขอบคุณ"],
            ),
            ("รหัสคือ @#$% ขอบคุณ", ("รหัส", "คือ@#$%", "ขอบคุณ"), "@#$%", ["รหัสคือ", "[SECRET]", "ขอบคุณ"]),
            ("key safe@#$% now", ("key", "safe@#", "$%", "now"), "@#$%", ["key", "safe[SECRET]", "", "now"]),
        ],
    )
    async def test_symbols_split_off_a_masked_word_stay_hidden_when_the_guardrail_returns_one_text(
        self, text: str, spoken: tuple[str, ...], secret: str, expected: list[str]
    ):
        class FirstTextOnlySecretMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(secret, "[SECRET]")]}

        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySecretMask(guardrail_name="first_text_secret")
        )

        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "spoken", "secret"),
        [
            ("密 你 是 ^^ ^^ 谢", ("密", "你", "是^^", "^^谢"), "^^"),
            ("code is & @#$% @#$% item", ("code", "is", "&@#$%", "@#$%item"), "@#$%"),
        ],
    )
    async def test_a_symbol_secret_glued_across_two_words_keeps_each_word_in_its_own_timing(
        self, text: str, spoken: tuple[str, ...], secret: str
    ):
        class FirstTextOnlySecretMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(secret, "[SECRET]")]}

        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySecretMask(guardrail_name="first_text_secret")
        )

        assert result.text == text.replace(secret, "[SECRET]")
        assert [re.sub(r"\W|SECRET", "", word["word"]) for word in result.words] == [
            re.sub(r"\W", "", word) for word in spoken
        ]
        assert not any(secret in word["word"] for word in result.words)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "spoken", "old", "new", "expected"),
        [
            (
                "The license is non-commercial, the code is open-source, done",
                ("The", "license", "is", "non", "commercial", "the", "code", "is", "open", "source", "done"),
                ",",
                ";",
                ["The", "license", "is", "non", "commercial", "the", "code", "is", "open", "source", "done"],
            ),
            (
                "The license is non-commercial, the code",
                ("The", "license", "is", "non-", "commercial,", "the", "code"),
                ",",
                ";",
                ["The", "license", "is", "non-", "commercial;", "the", "code"],
            ),
            (
                "call (non-commercial) now",
                ("call", "(non", "commercial)", "now"),
                "(non-commercial)",
                "[non-commercial]",
                ["call", "[non", "commercial]", "now"],
            ),
            (
                "it is well-known... ok",
                ("it", "is", "well", "known", "ok"),
                "...",
                "…",
                ["it", "is", "well", "known", "ok"],
            ),
            (
                "it is well-known... ok",
                ("it", "is", "well", "known...", "ok"),
                "...",
                "…",
                ["it", "is", "well", "known…", "ok"],
            ),
            (
                "it is well-known… ok",
                ("it", "is", "well", "known…", "ok"),
                "…",
                "...",
                ["it", "is", "well", "known...", "ok"],
            ),
            (
                "say 'non-stop' now",
                ("say", "'non", "stop'", "now"),
                "'",
                "’",
                ["say", "’non", "stop’", "now"],
            ),
            (
                "say ’non-stop’ now",
                ("say", "’non", "stop’", "now"),
                "’",
                "'",
                ["say", "'non", "stop'", "now"],
            ),
            (
                "call (non-commercial) now",
                ("call", "(non", "commercial)", "now"),
                "(non-commercial)",
                "（non-commercial）",
                ["call", "（non", "commercial）", "now"],
            ),
            (
                "text 你好-世界。 ok",
                ("text", "你好", "世界。", "ok"),
                "。",
                ".",
                ["text", "你好", "世界.", "ok"],
            ),
        ],
    )
    async def test_a_punctuation_change_on_a_word_spoken_in_parts_keeps_every_part(
        self, text: str, spoken: tuple[str, ...], old: str, new: str, expected: list[str]
    ):
        class FirstTextOnlyRepunctuation(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(old, new)]}

        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyRepunctuation(guardrail_name="first_text_repunctuation")
        )

        assert result.text == text.replace(old, new)
        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    async def test_a_full_stop_on_the_last_unpunctuated_word_keeps_the_guardrail_comma_off_other_words(self):
        class FirstTextOnlyMaskAndComma(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(";", ",").replace("王明", "[PERSON]")]}

        spoken: Final = ("你好", "我", "叫", "王明", "我的", "密", "码", "是", "12", "3", "谢谢。")
        response: Final = TranscriptionResponse(
            text="你好;我叫王明;我的密码是123;谢谢。",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyMaskAndComma(guardrail_name="first_text_mask_and_comma")
        )

        assert result.text == "你好,我叫[PERSON],我的密码是123,谢谢。"
        assert [word["word"] for word in result.words] == [
            "你好",
            "我",
            "叫",
            "[PERSON]",
            "我的",
            "密",
            "码",
            "是",
            "12",
            "3",
            "谢谢。",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "changes",
        [
            (("-", " "),),
            (("-", " "), (",", ";")),
            (("-", " "), ("free", "[X]")),
            (("-", " "), ('"', "'")),
        ],
    )
    async def test_respacing_hyphens_the_words_split_on_never_doubles_the_punctuation_in_text(
        self, changes: tuple[tuple[str, str], ...]
    ):
        class FirstTextOnlyReplacements(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [reduce(lambda text, change: text.replace(*change), changes, inputs["texts"][0])]}

        text: Final = (
            'This program is "free", non-commercially licensed, open source, and well-known so a self-employed '
            "person can run it, reuse it, and share it."
        )
        spoken: Final = re.sub(r"[^\w\s]", "", text.replace("-", " ")).split()
        reply: Final = reduce(lambda edited, change: edited.replace(*change), changes, text)
        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyReplacements(guardrail_name="first_text_replacements")
        )

        assert result.text == reply
        assert [word["word"] for word in result.words] == re.sub(r"[^\w\s\[\]]", "", reply).split()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("sentence", "name", "mask"),
        [
            ("Call John Smith, the self-employed guy.", r"John Smith", "[PERSON]"),
            ("Call (John Smith), the self-employed guy.", r"John Smith", "[PERSON]"),
            ("The self-employed guy is John Smith.", r"John Smith", "[PERSON]"),
            ("Call Maria Garcia, John Smith, and the self-employed guy.", r"Maria Garcia|John Smith", "[PERSON]"),
            ("Call John Smith, the self-employed guy.", r" John Smith", ""),
            ("Call (John Smith), the self-employed guy.", r"John ", ""),
            ("Ask ( Dana ) or call (John Smith), the self-employed guy.", r"John ", ""),
        ],
    )
    async def test_masking_a_two_word_name_never_doubles_the_marks_around_it(self, sentence: str, name: str, mask: str):
        def masked(text: str) -> str:
            return re.sub(r"(?<=\w)-(?=\w)", " ", re.sub(name, mask, text))

        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [masked(inputs["texts"][0])]}

        lead: Final = "we can all run it here with you and me today and then share it again later and"
        text: Final = f"{lead} {sentence}"
        spoken: Final = re.sub(r"[^\w\s]", "", text.replace("-", " ")).split()
        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": 0, "start": 0.0, "end": 4.0, "text": f" {lead}"},
                {"id": 1, "start": 4.0, "end": 8.0, "text": f" {sentence}"},
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_name_mask")
        )

        assert result.text.replace("-", " ") == masked(text)
        assert "".join(segment["text"] for segment in result.segments).strip().replace("-", " ") == masked(text)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("sentences", "names"),
        [
            (("Dana said the plan is fine,", "and Marcus agreed."), r"Dana|Marcus"),
            (("Ask ( Dana ) now,", "then (Marcus) later."), r"Dana|Marcus"),
            (("Dana keeps the backup [¥],", "and Marcus knows."), r"Dana|Marcus"),
        ],
    )
    async def test_a_mask_with_spaces_inside_its_brackets_keeps_them_in_every_copy(
        self, sentences: tuple[str, str], names: str
    ):
        def masked(text: str) -> str:
            return re.sub(names, "[ PERSON ]", text)

        class FirstTextOnlySpacedMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [masked(inputs["texts"][0])]}

        text: Final = " ".join(sentences)
        spoken: Final = re.sub(r"[^\w\s]", "", text).split()
        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": f" {sentence}"}
                for index, sentence in enumerate(sentences)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySpacedMask(guardrail_name="first_text_spaced_mask")
        )

        assert result.text == masked(text)
        assert "".join(segment["text"] for segment in result.segments).strip() == masked(text)
        assert [word["word"] for word in result.words].count("[ PERSON ]") == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("before", "name", "after", "stand_in"),
        [
            ("Send it to", ("Dana", "Whitfield"), "today", "redacted"),
            ("Call", ("Bob", "Lee"), "now", "someone"),
        ],
    )
    async def test_a_one_word_stand_in_for_a_two_word_name_stays_whole_in_one_word(
        self, before: str, name: tuple[str, str], after: str, stand_in: str
    ):
        class FirstTextOnlyStandIn(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(" ".join(name), stand_in)]}

        spoken: Final = (*before.split(), *name, after)
        response: Final = TranscriptionResponse(
            text=f"{' '.join(spoken)}.",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyStandIn(guardrail_name="first_text_stand_in")
        )

        assert [word["word"] for word in result.words] == [*before.split(), stand_in, "", after]

    @pytest.mark.asyncio
    async def test_a_marks_only_word_keeps_its_own_marks_when_a_guardrail_rewrites_the_one_inside_it(self):
        class FirstTextOnlyEllipsisRewrite(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [re.sub(r"Dana|Lee", "[PERSON]", inputs["texts"][0]).replace("…", "...")]}

        spoken: Final = ("so", "Lee", "~~", "!!…~", "~now", "call", "!!", "Dana")
        response: Final = TranscriptionResponse(
            text="so Lee ~~ !! … ~~ now call !! Dana",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyEllipsisRewrite(guardrail_name="first_text_ellipsis_rewrite")
        )

        assert result.text == "so [PERSON] ~~ !! ... ~~ now call !! [PERSON]"
        assert [word["word"] for word in result.words] == [
            re.sub(r"Dana|Lee", "[PERSON]", word).replace("…", "...") for word in spoken
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("secret", ["€£", "¥", "★", "→←", "©®", "§°±", "¶†"])
    async def test_a_masked_symbol_only_value_between_marks_reads_as_the_mask_in_words(self, secret: str):
        class FirstTextOnlySecretMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(secret, "[SECRET]")]}

        text: Final = f"the code is {secret}, the backup is ({secret}) and the old one was {secret}."
        spoken: Final = re.sub(r"[.,()]", "", text).split()
        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySecretMask(guardrail_name="first_text_symbol_secret")
        )

        assert result.text == text.replace(secret, "[SECRET]")
        assert [word["word"] for word in result.words] == ["[SECRET]" if word == secret else word for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("secret", ["€£", "¥", "§°±"])
    @pytest.mark.parametrize(
        "sentence",
        [
            "The door code is {secret}, and the self-employed guy knows it.",
            "The door code is ({secret}) and the self-employed guy knows it.",
            "The door code is {secret}! And the self-employed guy knows it.",
        ],
    )
    async def test_a_masked_symbol_only_value_keeps_one_copy_of_its_marks_when_hyphens_become_spaces(
        self, secret: str, sentence: str
    ):
        class FirstTextOnlySecretMaskAndHyphenSpacer(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [re.sub(r"(?<=\w)-(?=\w)", " ", inputs["texts"][0].replace(secret, "[SECRET]"))]}

        text: Final = sentence.format(secret=secret)
        spoken: Final = re.sub(r"[.,()!]", "", text.replace("-", " ")).split()
        response: Final = TranscriptionResponse(
            text=text,
            segments=[{"id": 0, "start": 0.0, "end": 9.0, "text": f" {text}"}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySecretMaskAndHyphenSpacer(guardrail_name="first_text_symbol_secret_hyphen_spacer")
        )

        masked: Final = text.replace(secret, "[SECRET]").replace("-", " ")
        assert result.text.replace("-", " ") == masked
        assert result.segments[0]["text"].strip().replace("-", " ") == masked

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mark", ["，", "、"])
    async def test_a_fullwidth_comma_reply_reads_once_in_every_copy_and_leaves_the_words_unpunctuated(self, mark: str):
        class FirstTextOnlyFullwidthCommas(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(",", mark)]}

        sentences: Final = (
            "You must do two things.",
            "One, keep the notice from Dana Whitfield.",
            "And two, share the source with Marcus Bell.",
            "That is, a, for you.",
        )
        text: Final = " ".join(sentences)
        spoken: Final = re.sub(r"[.,]", "", text).split()
        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": f" {sentence}"}
                for index, sentence in enumerate(sentences)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyFullwidthCommas(guardrail_name="first_text_fullwidth_commas")
        )

        reply: Final = text.replace(",", mark)
        assert result.text == reply
        assert "".join(segment["text"] for segment in result.segments).strip() == reply
        assert [word["word"] for word in result.words] == spoken

    @pytest.mark.asyncio
    async def test_a_segment_keeps_the_colon_after_marks_the_reply_made_fullwidth(self):
        class FirstTextOnlyFullwidthBangs(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("!", "！")]}

        response: Final = TranscriptionResponse(
            text="send me! !: bread",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": " send me!! : bread"}],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyFullwidthBangs(guardrail_name="first_text_fullwidth_bangs")
        )

        assert result.text == "send me！ ！: bread"
        assert re.sub(r"\s", "", result.segments[0]["text"]) == "sendme！！:bread"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("pattern", "mask", "marks", "text", "captions", "spoken", "expected"),
        [
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "That is, I, Dana, pick B. Plan 4 or 5 works.",
                (" That is, I, Dana, pick B.", " Plan 4 or 5 works."),
                ("That", "is", "I", "Dana", "pick", "B", "Plan", "4", "or", "5", "works"),
                ["That", "is", "I", "[PERSON]", "pick", "B", "Plan", "4", "or", "5", "works"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "That is, I, Dana, pick B. Plan 4 or 5 works.",
                (" That is, I, Dana, pick B.", " Plan 4 or 5 works."),
                ("That", "is,", "I,", "Dana,", "pick", "B.", "Plan", "4", "or", "5", "works."),
                ["That", "is，", "I，", "[PERSON]，", "pick", "B。", "Plan", "4", "or", "5", "works。"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "Then text 1, 2, or 3 to Dana Whitfield. A is fine.",
                (" Then text 1, 2, or 3 to Dana Whitfield.", " A is fine."),
                ("Then", "text", "1", "2", "or", "3", "to", "Dana", "Whitfield", "A", "is", "fine"),
                ["Then", "text", "1", "2", "or", "3", "to", "[PERSON]", "", "A", "is", "fine"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "That is, (a) for self use, or (b) for open use.",
                (" That is,", " (a)", " for self use,", " or (b)", " for open use."),
                ("That", "is,", "(a)", "for", "self", "use,", "or", "(b)", "for", "open", "use."),
                ["That", "is，", "（a）", "for", "self", "use，", "or", "（b）", "for", "open", "use。"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans("、，。", ",,."),
                "A、B、C三个方案，我选A。",
                ("A、B、C三个方案，我选A。",),
                ("A、", "B、", "C", "三", "个", "方", "案，", "我", "选", "A。"),
                ["A,", "B,", "C", "三", "个", "方", "案,", "我", "选", "A."],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans("", ""),
                "He said ( quietly) that Dana agreed.",
                (" He said ( quietly) that Dana agreed.",),
                ("He", "said", "quietly", "that", "Dana", "agreed"),
                ["He", "said", "quietly", "that", "[PERSON]", "agreed"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans("", ""),
                "If x < y and z> w then Dana wins.",
                (" If x < y and z> w then Dana wins.",),
                ("If", "x", "y", "and", "z", "w", "then", "Dana", "wins"),
                ["If", "x", "y", "and", "z", "w", "then", "[PERSON]", "wins"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "Meet [ the team] at noon, Dana Whitfield said.",
                (" Meet [ the team] at noon, Dana Whitfield said.",),
                ("Meet", "the", "team", "at", "noon", "Dana", "Whitfield", "said"),
                ["Meet", "the", "team", "at", "noon", "[PERSON]", "", "said"],
            ),
            (
                "John ",
                "",
                str.maketrans("", ""),
                "Meet [ the team] at noon, (John Smith) said.",
                (" Meet [ the team] at noon, (John Smith) said.",),
                ("Meet", "the", "team", "at", "noon", "John", "Smith", "said"),
                ["Meet", "the", "team", "at", "noon", "", "Smith", "said"],
            ),
            (
                "Dana Whitfield ",
                "#1",
                str.maketrans(",.()", "，。（）"),
                "Dana said the plan is fine, and Dana Whitfield agreed.",
                (" Dana said the plan is fine, and Dana Whitfield agreed.",),
                ("Dana", "said", "the", "plan", "is", "fine", "and", "Dana", "Whitfield", "agreed"),
                ["Dana", "said", "the", "plan", "is", "fine", "and", "#1agreed", "", ""],
            ),
            (
                "Dana Whitfield| today",
                "X",
                str.maketrans(",.()", "，。（）"),
                "Dana said the plan is fine, and Dana Whitfield agreed today.",
                (" Dana said the plan is fine, and Dana Whitfield agreed today.",),
                ("Dana", "said", "the", "plan", "is", "fine", "and", "Dana", "Whitfield", "agreed", "today"),
                ["Dana", "said", "the", "plan", "is", "fine", "and", "X agreedX", "", "", ""],
            ),
            (
                r"Dana|J\.R\. Smith",
                "PERSON",
                str.maketrans(",.()", "，。（）"),
                "Call J.R. Smith today, and then call Dana.",
                (" Call J.R. Smith today, and then call Dana.",),
                ("Call", "J", "R", "Smith", "today", "and", "then", "call", "Dana"),
                ["Call", "PERSON", "", "", "today", "and", "then", "call", "PERSON"],
            ),
            (
                r"Dana( Whitfield)?",
                "[ PERSON]",
                str.maketrans("", ""),
                "Options A, B, or C. Dana picked B.",
                (" Options A, B, or C.", " Dana picked B."),
                ("Options", "A", "B", "or", "C", "Dana", "picked", "B"),
                ["Options", "A", "B", "or", "C", "[ PERSON]", "picked", "B"],
            ),
            (
                r"Dana( Whitfield)?",
                "< PERSON>",
                str.maketrans("", ""),
                "Is that you, Dana? Yes! Dana said so.",
                (" Is that you, Dana?", " Yes!", " Dana said so."),
                ("Is", "that", "you", "Dana", "Yes", "Dana", "said", "so"),
                ["Is", "that", "you", "< PERSON>", "Yes", "< PERSON>", "said", "so"],
            ),
            (
                r"Dana( Whitfield)?",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "Dana said the plan is fine, and Dana Whitfield agreed.",
                (" Dana said the plan is fine, and Dana Whitfield agreed.",),
                ("Dana", "said", "the", "plan", "is", "fine", "and", "Dana", "Whitfield", "agreed"),
                ["[PERSON]", "said", "the", "plan", "is", "fine", "and", "[PERSON]", "", "agreed"],
            ),
            (
                r"Dana|J\.R\. Smith",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "Call J.R. Smith today, and then call Dana.",
                (" Call J.R. Smith today, and then call Dana.",),
                ("Call", "J", "R", "Smith", "today", "and", "then", "call", "Dana"),
                ["Call", "[PERSON]", "", "", "today", "and", "then", "call", "[PERSON]"],
            ),
            (
                "Dana",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "Then text 1, 2, or 3 to Dana Whitfield.",
                (" Then text 1, 2, or 3 to Dana Whitfield.",),
                ("Then", "text", "1", "2", "or", "3", "to", "Dana", "Whitfield"),
                ["Then", "text", "1", "2", "or", "3", "to", "[PERSON]", "Whitfield"],
            ),
            (
                "Dana",
                "[PERSON]",
                str.maketrans(",.()", "，。（）"),
                "Then text 1, 2, or 3 to Dana Whitfield.",
                (" Then text 1, 2, or 3 to Dana Whitfield.",),
                ("Then", "text", "1,", "2,", "or", "3", "to", "Dana", "Whitfield."),
                ["Then", "text", "1，", "2，", "or", "3", "to", "[PERSON]", "Whitfield。"],
            ),
            (
                "Dana",
                "",
                str.maketrans(",.()", "，。（）"),
                "The answer is, I think, Dana.",
                (" The answer is, I think, Dana.",),
                ("The", "answer", "is,", "I", "think,", "Dana."),
                ["The", "answer", "is，", "I", "think，", "。"],
            ),
            (
                "Dana Whitfield|Marcus Bell",
                "[PERSON]",
                str.maketrans(",.", "，。"),
                "Send the draft to the owner, Dana Whitfield, and to the reviewer, Marcus Bell, by Friday.",
                (
                    " Send the draft to the owner,",
                    " Dana Whitfield,",
                    " and to the reviewer,",
                    " Marcus Bell,",
                    " by Friday.",
                ),
                (
                    "Send",
                    "the",
                    "draft",
                    "to",
                    "the",
                    "owner,",
                    "Dana",
                    "Whitfield,",
                    "and",
                    "to",
                    "the",
                    "reviewer,",
                    "Marcus",
                    "Bell,",
                    "by",
                    "Friday.",
                ),
                [
                    "Send",
                    "the",
                    "draft",
                    "to",
                    "the",
                    "owner，",
                    "[PERSON]",
                    "，",
                    "and",
                    "to",
                    "the",
                    "reviewer，",
                    "[PERSON]",
                    "，",
                    "by",
                    "Friday。",
                ],
            ),
            (
                "Dana Whitfield|Marcus Bell",
                "[PERSON]，",
                str.maketrans(",.", "，。"),
                "Send the draft to the owner, Dana Whitfield, and to the reviewer, Marcus Bell, by Friday.",
                (
                    " Send the draft to the owner,",
                    " Dana Whitfield,",
                    " and to the reviewer,",
                    " Marcus Bell,",
                    " by Friday.",
                ),
                (
                    "Send",
                    "the",
                    "draft",
                    "to",
                    "the",
                    "owner,",
                    "Dana",
                    "Whitfield,",
                    "and",
                    "to",
                    "the",
                    "reviewer,",
                    "Marcus",
                    "Bell,",
                    "by",
                    "Friday.",
                ),
                [
                    "Send",
                    "the",
                    "draft",
                    "to",
                    "the",
                    "owner，",
                    "[PERSON]",
                    "，，",
                    "and",
                    "to",
                    "the",
                    "reviewer，",
                    "[PERSON]",
                    "，，",
                    "by",
                    "Friday。",
                ],
            ),
        ],
    )
    async def test_a_reply_that_changes_the_marks_keeps_each_word_and_caption_apart(
        self,
        pattern: str,
        mask: str,
        marks: dict[int, str],
        text: str,
        captions: tuple[str, ...],
        spoken: tuple[str, ...],
        expected: list[str],
    ):
        def guarded(original: str) -> str:
            return re.sub(pattern, mask, original).translate(marks)

        class FirstTextOnlyMarksAndNames(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [guarded(inputs["texts"][0])]}

        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyMarksAndNames(guardrail_name="first_text_marks_and_names")
        )

        assert result.text == guarded(text)
        assert [segment["text"] for segment in result.segments] == [guarded(caption) for caption in captions]
        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    async def test_words_with_their_own_fullwidth_marks_keep_them_when_the_reply_deletes_a_name(self):
        class FirstTextOnlyNameDelete(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [re.sub(r"Dana( Whitfield)?", "", inputs["texts"][0])]}

        spoken: Final = ("Hello，Dana", "Whitfield，how", "are", "you？Fine，Dana")
        response: Final = TranscriptionResponse(
            text="Hello，Dana Whitfield，how are you？Fine，Dana。",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameDelete(guardrail_name="first_text_name_delete")
        )

        assert [word["word"] for word in result.words] == ["Hello，", "，how", "are", "you？Fine，"]

    @pytest.mark.asyncio
    async def test_a_mark_rewritten_beside_a_name_keeps_the_placeholder_on_the_name_word(self):
        class FirstTextOnlyMarkAndNameRewrite(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(". Dana", "，[PERSON]")]}

        spoken: Final = ("好.", "Dana", "来", "了，", "我", "们", "走", "吧。")
        response: Final = TranscriptionResponse(
            text="好. Dana 来了，我们走吧。",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyMarkAndNameRewrite(guardrail_name="first_text_mark_and_name_rewrite")
        )

        assert [word["word"] for word in result.words] == ["好，", "[PERSON]", "来", "了，", "我", "们", "走", "吧。"]

    @pytest.mark.asyncio
    async def test_a_first_text_reply_that_drops_a_lone_dash_keeps_its_mask_in_text(self):
        class FirstTextOnlyDashlessNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("--", "").replace("Dana", "[PERSON]")]}

        spoken: Final = ("Send", "the", "notes", "to", "me", "--Dana")
        response: Final = TranscriptionResponse(
            text="Send the notes to me -- Dana",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyDashlessNameMask(guardrail_name="first_text_dashless_name_mask")
        )

        assert result.text == "Send the notes to me  [PERSON]"
        assert "Dana" not in " ".join(word["word"] for word in result.words)

    @pytest.mark.asyncio
    async def test_spaced_chinese_segments_keep_the_space_after_a_bracket_the_reply_made_ascii(self):
        class FirstTextOnlyAsciiBrackets(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("（", "(").replace("）", ")")]}

        segments: Final = ("王 小 明 （ 项 目 经 理 ） 说，", "预 算 没 问题。")
        response: Final = TranscriptionResponse(
            text="王小明（项目经理）说，预算没问题。",
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": f" {segment}"}
                for index, segment in enumerate(segments)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyAsciiBrackets(guardrail_name="first_text_ascii_brackets")
        )

        assert result.text == "王小明(项目经理)说，预算没问题。"
        assert [segment["text"] for segment in result.segments] == [
            " 王 小 明 ( 项 目 经 理 ) 说，",
            " 预 算 没 问题。",
        ]

    @pytest.mark.asyncio
    async def test_a_spaced_mask_in_unspaced_chinese_keeps_the_reply_as_the_text(self):
        class FirstTextOnlySpacedMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("王小明", "（ 项 目 ）")]}

        spoken: Final = (
            "王",
            "小",
            "明、",
            "李",
            "华",
            "和",
            "张",
            "伟",
            "今天",
            "开",
            "会",
            "；",
            "王",
            "小",
            "明",
            "（",
            "项",
            "目",
            "经",
            "理",
            "）",
            "说，",
            "预",
            "算、",
            "时间",
            "和",
            "人",
            "员",
            "都",
            "没",
            "问题。",
            "谢谢。",
        )
        response: Final = TranscriptionResponse(
            text="".join(spoken),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySpacedMask(guardrail_name="first_text_spaced_mask")
        )

        assert result.text == "".join(spoken).replace("王小明", "（ 项 目 ）")
        assert [word["word"] for word in result.words] == [
            "（项目）",
            "",
            "、",
            *spoken[3:12],
            "（项目）",
            "",
            "",
            *spoken[15:],
        ]

    @pytest.mark.asyncio
    async def test_a_caption_reply_that_spaces_a_fullwidth_mark_keeps_that_space_in_every_copy(self):
        def guarded(original: str) -> str:
            return original.replace("Dana", "").translate(str.maketrans(",.", "，。"))

        class LastTextOnlyNameDeleteAndMarks(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [guarded(inputs["texts"][-1])]}

        spoken: Final = "The answer is, I think, the blue folder that sits on the second shelf by the front door, Dana."
        response: Final = TranscriptionResponse(
            text=spoken,
            polished_text=spoken,
            segments=[{"id": 0, "start": 0.0, "end": 4.0, "text": f" {spoken}"}],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, LastTextOnlyNameDeleteAndMarks(guardrail_name="last_text_delete_and_marks")
        )

        assert result.text == guarded(spoken)
        assert result.polished_text == guarded(spoken)
        assert [segment["text"] for segment in result.segments] == [guarded(f" {spoken}")]

    @staticmethod
    def _only_reply(reply: str) -> CustomGuardrail:
        """Answers the transcript scan with `reply` alone and finds nothing in a copy scanned by itself"""
        replies: Final = iter((reply,))

        class OneTextReply(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [next(replies, inputs["texts"][0])]}

        return OneTextReply(guardrail_name="one_text_reply")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "captions", "reply", "masked_captions", "masked_words"),
        [
            (
                "Marcus said the plan is fine, and Dana Whitfield agreed.",
                (" Marcus said the plan is fine, and Dana Whitfield agreed.",),
                "（ PERSON） said the plan is fine and （ PERSON） agreed",
                (" （ PERSON） said the plan is fine and （ PERSON） agreed",),
                ("（ PERSON）", "said", "the", "plan", "is", "fine", "and", "（ PERSON）", "", "agreed"),
            ),
            (
                "Send the draft to the owner, Dana Whitfield, and to the reviewer, Marcus Bell, by Friday. "
                "Then copy the lead, Dana Whitfield, on the note, and call Marcus Bell at noon.",
                (
                    " Send the draft to the owner, Dana Whitfield, and to the reviewer, Marcus Bell, by Friday.",
                    " Then copy the lead, Dana Whitfield, on the note, and call Marcus Bell at noon.",
                ),
                "Send the draft to the owner （ PERSON） and to the reviewer （ PERSON） by Friday "
                "Then copy the lead （ PERSON） on the note and call （ PERSON） at noon",
                (
                    " Send the draft to the owner （ PERSON） and to the reviewer （ PERSON） by Friday",
                    " Then copy the lead （ PERSON） on the note and call （ PERSON） at noon",
                ),
                (
                    "Send",
                    "the",
                    "draft",
                    "to",
                    "the",
                    "owner",
                    "（ PERSON）",
                    "",
                    "and",
                    "to",
                    "the",
                    "reviewer",
                    "（ PERSON）",
                    "",
                    "by",
                    "Friday",
                    "Then",
                    "copy",
                    "the",
                    "lead",
                    "（ PERSON）",
                    "",
                    "on",
                    "the",
                    "note",
                    "and",
                    "call",
                    "（ PERSON）",
                    "",
                    "at",
                    "noon",
                ),
            ),
            (
                "Is that you, Dana? Yes. Marcus Bell said so.",
                (" Is that you, Dana?", " Yes.", " Marcus Bell said so."),
                "Is that you （ PERSON） Yes （ PERSON） said so",
                (" Is that you （ PERSON）", " Yes", " （ PERSON） said so"),
                ("Is", "that", "you", "（ PERSON）", "Yes", "（ PERSON）", "", "said", "so"),
            ),
        ],
    )
    async def test_a_one_text_reply_with_a_spaced_fullwidth_mask_keeps_it_whole_in_every_copy(
        self,
        text: str,
        captions: tuple[str, ...],
        reply: str,
        masked_captions: tuple[str, ...],
        masked_words: tuple[str, ...],
    ):
        spoken: Final = tuple(re.findall(r"\w+", text))
        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert result.text == reply
        assert tuple(segment["text"] for segment in result.segments) == masked_captions
        assert tuple(word["word"] for word in result.words) == masked_words

    @pytest.mark.asyncio
    async def test_diarized_text_rebuilt_from_masked_captions_keeps_the_space_inside_a_fullwidth_mask(self):
        captions: Final = (" The answer is,", " I think,", " Dana.")
        response: Final = TranscriptionResponse(
            text="The answer is, I think, Dana.",
            segments=[
                {"id": f"seg_{index}", "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(" The answer is,\n I think,\n （ PERSON）.")
        )

        assert result.text == "The answer is, I think, （ PERSON）."
        assert [segment["text"] for segment in result.segments] == [" The answer is,", " I think,", " （ PERSON）."]

    @pytest.mark.asyncio
    async def test_a_chinese_word_list_with_a_mark_only_word_keeps_the_comma_the_guardrail_changed(self):
        spoken: Final = ("王", "小", "明、", "李", "华", "今天", "开", "会", "；", "谢谢。")
        response: Final = TranscriptionResponse(
            text="".join(spoken),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("[PERSON],李华今天开会；谢谢。")
        )

        assert [word["word"] for word in result.words] == ["[PERSON]", "", ",", *spoken[3:]]

    @pytest.mark.asyncio
    async def test_a_spaced_chinese_mask_adds_no_space_after_the_bracket_in_unspaced_chinese_copies(self):
        spoken: Final = ("王", "小", "明", "说，", "预", "算", "没", "问题。")
        response: Final = TranscriptionResponse(
            text="王小明说，预算没问题。",
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(("王小明说，", "预算没问题。"))
            ],
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("（ 项 目 ）说，预算没问题。")
        )

        assert [segment["text"] for segment in result.segments] == ["（项目）说，", "预算没问题。"]
        assert result.words[0]["word"] == "（项目）"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("iphone", ["（iPhone）", "(iPhone)"])
    async def test_a_reply_that_also_keeps_a_fullwidth_bracket_tight_adds_no_space_to_the_tight_one(self, iphone: str):
        captions: Final = (f" Dana took the iPhone {iphone} home.", " Marcus agreed.")
        reply: Final = "（ PERSON） took the iPhone （iPhone） home. （ PERSON） agreed."
        response: Final = TranscriptionResponse(
            text="".join(captions).strip(),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert result.text == reply
        assert "（iPhone）" in result.segments[0]["text"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("captions", "reply", "masked_captions"),
        [
            (
                ("我见到了约翰。", "他说没问题。"),
                "我见到了[PERSON] 。他说没问题 。",
                ["我见到了[PERSON] 。", "他说没问题 。"],
            ),
            (("我见到了约翰", "他说没问题。"), "我见到了（ 人 名 ）他说没问题。", ["我见到了（人名）", "他说没问题。"]),
            (
                ("我见到了约翰。", "他说没问题。"),
                "我见到了[PERSON] 。他说没问题。",
                ["我见到了[PERSON]。", "他说没问题。"],
            ),
        ],
    )
    async def test_captions_copy_the_space_a_text_reply_puts_before_a_chinese_mark_only_when_it_always_does(
        self, captions: tuple[str, ...], reply: str, masked_captions: list[str]
    ):
        spoken: Final = ("我", "见", "到了", "约", "翰", "他", "说", "没", "问题。")
        response: Final = TranscriptionResponse(
            text="".join(captions),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert result.text == reply
        assert [segment["text"] for segment in result.segments] == masked_captions
        assert result.words[-1]["word"] == "问题。"

    @pytest.mark.asyncio
    async def test_a_space_a_text_reply_adds_after_a_chinese_full_stop_stays_in_the_text(self):
        captions: Final = ("我见到了约翰。", "他说没问题。")
        response: Final = TranscriptionResponse(
            text="".join(captions),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("我见到了[PERSON]。 他说没问题。")
        )

        assert result.text == "我见到了[PERSON]。 他说没问题。"
        assert [segment["text"] for segment in result.segments] == ["我见到了[PERSON]。", "他说没问题。"]

    @pytest.mark.asyncio
    async def test_a_text_reply_that_spaces_a_glued_caption_break_keeps_each_word_in_its_caption(self):
        captions: Final = ("We met Dana.", "Marcus agreed.")
        response: Final = TranscriptionResponse(
            text="".join(captions),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("We met [PERSON]. Marcus agreed.")
        )

        assert result.text == "We met [PERSON]. Marcus agreed."
        assert [segment["text"] for segment in result.segments] == ["We met [PERSON].", "Marcus agreed."]

    @pytest.mark.asyncio
    async def test_a_reply_to_the_caption_lines_keeps_the_provider_spacing_in_the_text(self):
        captions: Final = (" Dana called today.", " Marcus agreed.", " Lee left.")
        response: Final = TranscriptionResponse(
            text="Dana called today. Marcus agreed. Lee left.",
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(" [PERSON] called today.\n Marcus agreed.\n Lee left.")
        )

        assert result.text == "[PERSON] called today. Marcus agreed. Lee left."
        assert [segment["text"] for segment in result.segments] == [
            " [PERSON] called today.",
            " Marcus agreed.",
            " Lee left.",
        ]

    @pytest.mark.asyncio
    async def test_a_reply_spaced_like_the_captions_before_a_bracketed_tag_leaves_the_text_unindented(self):
        captions: Final = (" [Music] Thanks everyone, Dana called earlier today.", " Marcus left.")
        response: Final = TranscriptionResponse(
            text="[Music] Thanks everyone, Dana called earlier today. Marcus left.",
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(" [Music] Thanks everyone, [PERSON] called earlier today. Marcus left.")
        )

        assert result.text == "[Music] Thanks everyone, [PERSON] called earlier today. Marcus left."
        assert [segment["text"] for segment in result.segments] == [
            " [Music] Thanks everyone, [PERSON] called earlier today.",
            " Marcus left.",
        ]

    @pytest.mark.asyncio
    async def test_a_text_reply_with_a_note_before_lowercase_words_keeps_the_mask_on_its_own_word(self):
        response: Final = TranscriptionResponse(
            text="Call Dana.",
            words=[{"word": "call", "start": 0.0, "end": 0.3}, {"word": "dana", "start": 0.3, "end": 0.6}],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("Note: content was reviewed. Call [PERSON].")
        )

        assert result.text == "Note: content was reviewed. Call [PERSON]."
        assert [word["word"] for word in result.words] == ["Note: content was reviewed. Call", "[PERSON]"]

    @pytest.mark.asyncio
    async def test_a_guard_that_writes_a_chinese_full_stop_as_a_period_gets_no_second_full_stop(self):
        spoken: Final = ("我用", "iPhone", "给约翰打电话，他说", "OK")
        response: Final = TranscriptionResponse(
            text="我用 iPhone 给约翰打电话，他说 OK。",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("我用 iPhone 给[PERSON].打电话，他说 OK")
        )

        assert result.text == "我用 iPhone 给[PERSON].打电话，他说 OK"

    @pytest.mark.asyncio
    async def test_a_reply_that_capitalizes_every_word_keeps_the_mask_in_the_caption_that_says_the_name(self):
        captions: Final = (" Thank you all.", " Dana Whitfield is our first speaker.")
        spoken: Final = ("Thank", "you", "all", "Dana", "Whitfield", "is", "our", "first", "speaker")
        response: Final = TranscriptionResponse(
            text="Thank you all. Dana Whitfield is our first speaker.",
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("Thank You All [PERSON] Is Our First Speaker")
        )

        assert [segment["text"] for segment in result.segments] == [" Thank You All", " [PERSON] Is Our First Speaker"]
        assert [word["word"] for word in result.words] == [
            "Thank",
            "You",
            "All",
            "[PERSON]",
            "",
            "Is",
            "Our",
            "First",
            "Speaker",
        ]

    @pytest.mark.asyncio
    async def test_a_note_before_a_fullwidth_reply_keeps_each_mask_in_the_word_that_said_the_name(self):
        spoken: Final = ("Hello，John", "Smith，how", "are", "you？Fine，Dana")
        response: Final = TranscriptionResponse(
            text="Hello，John Smith，how are you？Fine，Dana。",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("Note: content was reviewed. Hello，[PERSON]，how are you？Fine，[PERSON]。")
        )

        assert [word["word"] for word in result.words] == [
            "Note: content was reviewed. Hello，[PERSON]",
            "，how",
            "are",
            "you？Fine，[PERSON]",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "captions", "reply"),
        [
            (
                "We met Dana Whitfield. Marcus Bell agreed.",
                (" We met Dana Whitfield.", " Marcus Bell agreed."),
                " We met [PERSON].\n [PERSON] agreed.",
            ),
            (
                "Dana Whitfield Dana Whitfield Marcus Bell Thank you both",
                (" Dana Whitfield", " Dana Whitfield", " Marcus Bell", " Thank you both"),
                " [PERSON]\n [PERSON]\n [PERSON]\n Thank you both",
            ),
        ],
    )
    async def test_a_reply_that_masks_a_name_on_each_side_of_a_caption_break_keeps_each_mask_in_its_caption(
        self, text: str, captions: tuple[str, ...], reply: str
    ):
        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert [segment["text"] for segment in result.segments] == reply.split("\n")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reply", "mask"),
        [
            ("We Met [Person] [Person] Agreed [Person] Agreed [Person] Left Early", "[Person]"),
            ("We Met [PERSON][PERSON] Agreed [PERSON] Agreed [PERSON] Left Early", "[PERSON]"),
        ],
    )
    async def test_a_one_line_reply_that_drops_the_stops_keeps_each_name_mask_in_its_caption(
        self, reply: str, mask: str
    ):
        captions: Final = (
            " We met Dana Whitfield.",
            " Marcus Bell agreed.",
            " Marcus Bell agreed.",
            " John Smith left early.",
        )
        response: Final = TranscriptionResponse(
            text="".join(captions).strip(),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert [segment["text"] for segment in result.segments] == [
            f" We Met {mask}",
            f" {mask} Agreed",
            f" {mask} Agreed",
            f" {mask} Left Early",
        ]

    @pytest.mark.asyncio
    async def test_two_names_masked_side_by_side_in_a_word_list_keep_a_mask_on_each_name(self):
        spoken: Final = (
            "the",
            "first",
            "speaker",
            "is",
            "dana",
            "whitfield",
            "marcus",
            "bell",
            "will",
            "follow",
            "her",
        )
        response: Final = TranscriptionResponse(
            text=" ".join(spoken),
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("the first speaker is [PERSON] [PERSON] will follow her")
        )

        assert [word["word"] for word in result.words] == [
            "the",
            "first",
            "speaker",
            "is",
            "[PERSON]",
            "",
            "[PERSON]",
            "",
            "will",
            "follow",
            "her",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "captions", "reply"),
        [
            (
                "The code is AB12CD34 and my pin is 4417. Tell Dana.",
                ("The code is AB12CD34 and my pin is 4417.", "Tell Dana."),
                "The code is AB12CD34 and my pin is 4417.\nTell [PERSON].",
            ),
            (
                "我昨天见到了约翰。他说项目没问题。王明也同意。",
                ("我昨天见到了约翰。", "他说项目没问题。", "王明也同意。"),
                "我昨天见到了[PERSON]。\n他说项目没问题。\n[PERSON]也同意。",
            ),
            (
                "我昨天见到了约翰。 他说项目没问题。 王明也同意。",
                ("我昨天见到了约翰。", "他说项目没问题。", "王明也同意。"),
                "我昨天见到了[PERSON]。\n他说项目没问题。\n[PERSON]也同意。",
            ),
        ],
    )
    async def test_a_text_reply_that_puts_each_sentence_on_its_own_line_keeps_those_lines_in_the_text(
        self, text: str, captions: tuple[str, ...], reply: str
    ):
        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert result.text == reply
        assert [segment["text"] for segment in result.segments] == reply.split("\n")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("captions", "spoken", "reply"),
        [
            (
                (" Send it to the owner, Dana Whitfield, by Friday.", " Then call the lead, at noon."),
                tuple("Send it to the owner Dana Whitfield by Friday Then call the lead at noon".split()),
                "Send it to the owner ， [PERSON] ， by Friday 。 Then call the lead ， at noon 。",
            ),
            (
                ("约翰说真的吗？！", "我说是的！"),
                ("约", "翰", "说", "真的", "吗？！", "我", "说", "是的！"),
                "[PERSON]说真的吗 ？！我说是的 ！",
            ),
        ],
    )
    async def test_a_text_reply_that_spaces_every_fullwidth_mark_gives_the_captions_the_same_spaces(
        self, captions: tuple[str, ...], spoken: tuple[str, ...], reply: str
    ):
        response: Final = TranscriptionResponse(
            text="".join(captions).strip(),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert result.text == reply
        assert "".join(segment["text"] for segment in result.segments).strip() == reply

    @pytest.mark.asyncio
    async def test_a_reply_to_the_word_list_adds_no_space_inside_a_bracket_the_provider_wrote_tight(self):
        spoken: Final = ("王", "小", "明", "说：", "第", "3", "组", "；", "（", "A", "组", "）", "都", "可以。")
        response: Final = TranscriptionResponse(
            text="王小明说：第3组；（A组）都可以。",
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(" ".join(("（ PERSON）", *spoken[3:])))
        )

        assert result.text == "（PERSON）说：第3组；（A组）都可以。"

    @pytest.mark.asyncio
    async def test_a_reply_to_the_word_list_keeps_the_provider_punctuation_when_the_mask_brings_its_own_brackets(self):
        spoken: Final = ("Ask", "or", "email", "Dana", "today")
        response: Final = TranscriptionResponse(
            text="Ask (or email) Dana today.",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply("Ask or email （已屏蔽） today")
        )

        assert result.text == "Ask (or email) （已屏蔽） today."
        assert [word["word"] for word in result.words] == ["Ask", "or", "email", "（已屏蔽）", "today"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reply",
        ["call （ PERSON） today and then call （ PERSON）", "Call （ PERSON） today and then call （ PERSON）"],
    )
    async def test_a_lowercase_word_list_masks_the_name_words_instead_of_the_word_before_them(self, reply: str):
        spoken: Final = ("call", "dana", "whitfield", "today", "and", "then", "call", "marcus")
        response: Final = TranscriptionResponse(
            text="Call dana whitfield today and then call marcus",
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert [word["word"] for word in result.words] == [
            "call",
            "（ PERSON）",
            "",
            "today",
            "and",
            "then",
            "call",
            "（ PERSON）",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "captions"),
        [
            ("[PERSON].", (" [PERSON].",)),
            ("Dana Dana Dana. John Smith said Dana again.", (" Dana Dana Dana.", " John Smith said Dana again.")),
        ],
    )
    async def test_a_last_text_guard_that_changes_nothing_leaves_the_transcript_as_it_was(
        self, text: str, captions: tuple[str, ...]
    ):
        class LastTextOnlyPassthrough(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1]]}

        response: Final = TranscriptionResponse(
            text=text,
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, LastTextOnlyPassthrough(guardrail_name="last_text_passthrough")
        )

        assert result.text == text
        assert [segment["text"] for segment in result.segments] == list(captions)

    @pytest.mark.asyncio
    async def test_a_caption_mask_in_chinese_with_latin_words_keeps_the_text_unspaced(self):
        class LastTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1].replace("约翰", "[PERSON]")]}

        spoken: Final = "我用iPhone给约翰打电话，他说OK。"
        response: Final = TranscriptionResponse(
            text=spoken, segments=[{"id": 0, "start": 0.0, "end": 2.0, "text": f" {spoken}"}]
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, LastTextOnlyNameMask(guardrail_name="last_text_name_mask")
        )

        assert result.text == spoken.replace("约翰", "[PERSON]")
        assert [segment["text"] for segment in result.segments] == [f" {spoken}".replace("约翰", "[PERSON]")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("sentences", "spoken", "name", "mask", "expected"),
        [
            (
                ("你好我是王晓明", "请回电话谢谢"),
                ("你好", "我是", "王晓明", "请", "回电话", "谢谢"),
                "王晓明",
                "[PERSON]",
                ["你好", "我是", "[PERSON]", "请", "回电话", "谢谢"],
            ),
            (
                ("もしもし田中です", "明日また電話します"),
                ("もしもし", "田中", "です", "明日", "また", "電話", "します"),
                "田中",
                "[PERSON]",
                ["もしもし", "[PERSON]", "です", "明日", "また", "電話", "します"],
            ),
            (
                ("我们收到你的申请了。", "王晓明会给你回电话。"),
                ("我们", "收到", "你的", "申请", "了。", "王晓明", "会", "给你", "回电话。"),
                "王晓明",
                "[PERSON]",
                ["我们", "收到", "你的", "申请", "了。", "[PERSON]", "会", "给你", "回电话。"],
            ),
            (
                ("お電話ありがとうございました。", "田中から折り返します。"),
                ("お電話", "ありがとう", "ございました。", "田中", "から", "折り返します。"),
                "田中",
                "[PERSON]",
                ["お電話", "ありがとう", "ございました。", "[PERSON]", "から", "折り返します。"],
            ),
            (
                ("你好我是王晓明", "请回电话谢谢"),
                ("你好", "我是", "王晓明", "请", "回电话", "谢谢"),
                "王晓明",
                "[人名]",
                ["你好", "我是", "[人名]", "请", "回电话", "谢谢"],
            ),
            (
                ("我们收到你的申请了.", "王晓明会给你回电话."),
                ("我们", "收到", "你的", "申请", "了.", "王晓明", "会", "给你", "回电话."),
                "王晓明",
                "[PERSON]",
                ["我们", "收到", "你的", "申请", "了.", "[PERSON]", "会", "给你", "回电话."],
            ),
            (
                ("你好,王晓明,我们收到了。", "请放心,王晓明会回电话。"),
                ("你好", "王", "晓", "明", "我们", "收到", "了。", "请", "放心", "王", "晓", "明", "会", "回电话。"),
                "王晓明",
                "[人名]",
                ["你好", "[人名]", "", "", "我们", "收到", "了。", "请", "放心", "[人名]", "", "", "会", "回电话。"],
            ),
            (
                ("你好王晓明我们收到了。", "请回电话。"),
                ("你好", "王", "晓", "明", "我们", "收到", "了。", "请", "回电话。"),
                "王晓明",
                "[某]",
                ["你好", "[某]", "", "", "我们", "收到", "了。", "请", "回电话。"],
            ),
            (
                ("我是李华。", "请回电话。"),
                ("我是", "李", "华。", "请", "回电话。"),
                "李华",
                "***",
                ["我是", "***", "。", "请", "回电话。"],
            ),
            (
                ('"王晓明"来了……', "请回电话给王晓明!"),
                ("王", "晓", "明", "来", "了", "请", "回", "电话", "给", "王", "晓", "明"),
                "王晓明",
                "[人名]",
                ["[人名]", "", "", "来", "了", "请", "回", "电话", "给", "[人名]", "", ""],
            ),
            (
                ("请找「王晓明的同事。", "谢谢。"),
                ("请找", "「王晓", "明的", "同事。", "谢谢。"),
                "王晓明",
                "",
                ["请找", "「", "的", "同事。", "谢谢。"],
            ),
        ],
    )
    async def test_unspaced_chinese_and_japanese_keep_the_unmasked_words_when_the_guardrail_returns_one_text(
        self, sentences: tuple[str, ...], spoken: tuple[str, ...], name: str, mask: str, expected: list[str]
    ):
        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(name, mask)]}

        response: Final = TranscriptionResponse(
            text="".join(sentences),
            segments=[
                {"id": index, "start": float(index), "end": index + 1.0, "text": text}
                for index, text in enumerate(sentences)
            ],
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_name")
        )

        assert [segment["text"] for segment in result.segments] == [text.replace(name, mask) for text in sentences]
        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    async def test_a_long_transcript_survives_a_one_text_guardrail_that_drops_every_space(self):
        spoken: Final = tuple("Dana" if index == 1990 else f"word{index % 7}" for index in range(2000))

        class FirstTextOnlySquash(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("Dana", "[PERSON]").replace(" ", "")]}

        response: Final = TranscriptionResponse(
            text=" ".join(spoken),
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlySquash(guardrail_name="first_text_squash")
        )

        assert result.text == "".join(spoken).replace("Dana", "[PERSON]")
        assert "Dana" not in result.model_dump_json()

    @pytest.mark.asyncio
    async def test_a_repeated_sentence_in_word_pieces_keeps_every_masked_name_when_the_guardrail_returns_one_text(self):
        sentence: Final = (
            "Maria",
            " agreed",
            " and",
            " noted",
            " that",
            " the",
            " travel",
            " policy",
            " still",
            " needs",
            " one",
            " more",
            " review",
            " before",
            " anyone",
            " signs",
            " off",
            " on",
            " it.",
        )
        spoken: Final = (*sentence, " John", "ny.", " Maria", *sentence[1:], " John", " thank", "s.")

        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("John", "[PERSON]")]}

        response: Final = TranscriptionResponse(
            text="".join(spoken),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_name")
        )

        assert result.text == "".join(spoken).replace("John", "[PERSON]")
        assert "".join(word["word"] for word in result.words) == result.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "spoken, name, expected_text, expected_words",
        [
            (
                ("In", " meet", "ing", " one", ",", " Jo", "hn", " Smith", " walked", " in", "."),
                "John Smith",
                "In meeting one, [PERSON] walked in.",
                ["In", " meet", "ing", " one", ",", " [PERSON]", "", "", " walked", " in", "."],
            ),
            (
                ("We", " met", " John", " (", "twice", ")", " today", "."),
                "John",
                "We met [PERSON] (twice) today.",
                ["We", " met", " [PERSON]", " (", "twice", ")", " today", "."],
            ),
        ],
    )
    async def test_a_punctuation_piece_beside_a_masked_name_in_word_pieces_stays_when_the_guardrail_returns_one_text(
        self, spoken: tuple[str, ...], name: str, expected_text: str, expected_words: list[str]
    ):
        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(name, "[PERSON]")]}

        response: Final = TranscriptionResponse(
            text="".join(spoken),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_name")
        )

        assert result.text == expected_text
        assert [word["word"] for word in result.words] == expected_words

    @pytest.mark.asyncio
    async def test_a_long_chinese_transcript_keeps_its_words_when_the_guardrail_returns_one_text(self):
        vocabulary: Final = ("你好", "我们", "保险", "理赔", "办公室", "今天", "下午", "电话", "请", "的")
        choices: Final = random.Random(0)
        spoken: Final = tuple(
            "王晓明" if index % 25 == 0 else "嗯" if index % 10 == 3 else choices.choice(vocabulary)
            for index in range(400)
        )

        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("王晓明", "[PERSON]")]}

        response: Final = TranscriptionResponse(
            text="".join(word for word in spoken if word != "嗯"),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_name")
        )

        assert [word["word"] for word in result.words] == [{"王晓明": "[PERSON]"}.get(word, word) for word in spoken]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("names_at", [(0,), (99,), (199,), (60, 140), (0, 99, 199), (50, 51, 150)])
    async def test_a_long_chinese_word_list_keeps_its_words_when_the_guardrail_drops_the_spaces_between_them(
        self, names_at: tuple[int, ...]
    ):
        choices: Final = random.Random(1)
        filler: Final = tuple(choices.choice("我们今天下午开会讨论项目进度请大家准时参加") for _ in range(199))
        cuts: Final = (0, *names_at, len(filler))
        stretches: Final = [filler[start:end] for start, end in zip(cuts, cuts[1:])]
        spoken: Final = (*chain.from_iterable((*stretch, "李", "培") for stretch in stretches[:-1]), *stretches[-1])

        class UnspacedNameMask(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                return {"texts": [text.replace(" ", "").replace("李培", "[人名]") for text in inputs["texts"]]}

        response: Final = TranscriptionResponse(
            text="".join(spoken),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, UnspacedNameMask(guardrail_name="unspaced_name")
        )

        assert [word["word"] for word in result.words] == [
            *chain.from_iterable((*stretch, "[人名]", "") for stretch in stretches[:-1]),
            *stretches[-1],
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("spoken", "person", "note", "expected"),
        [
            (("我", "们", "是", "Dana", "Whitfield"), "[PERSON]", "", ["我", "们", "是", "[PERSON]", ""]),
            (("我", "们", "好"), "[PERSON]", "（已审核）", ["我", "们", "好（已审核）"]),
            (("我", "们", "好"), "[PERSON]", " （已审核）", ["我", "们", "好（已审核）"]),
            (("我", "们", "好"), "[PERSON]", " ***", ["我", "们", "好***"]),
            (("李", "名", "好"), "[PERSON]", "", ["[人名]", "", "好"]),
            (
                ("我", "们", "李", "培", "今", "天", "李", "培", "开", "会"),
                "[PERSON]",
                "（已审核）",
                ["我", "们", "[人名]", "", "今", "天", "[人名]", "", "开", "会（已审核）"],
            ),
            (
                ("李", "培", "ok", "今", "天", "Dana", "ok", "来", "了", "李", "培"),
                "[PERSON NAME]",
                "",
                ["[人名]", "", "ok", "今", "天", "[PERSON NAME]", "ok", "来", "了", "[人名]", ""],
            ),
            (
                ("李", "名", "今", "天", "张", "名"),
                "[PERSON]",
                "",
                ["[人名]", "", "今", "天", "[人名]", ""],
            ),
            (
                ("我", "们", "人", "李", "今", "天", "人", "李"),
                "[PERSON]",
                "",
                ["我", "们", "[人名]", "", "今", "天", "[人名]", ""],
            ),
            (
                ("王", "五", "今", "天", "下", "午", "（", "赵", "六", "）", "来", "了", "张", "三"),
                "[PERSON]",
                "",
                ["***", "", "今", "天", "下", "午", "（", "某某", "", "）", "来", "了", "***", ""],
            ),
            (
                ("王", "五", "今", "天", "（", "李", "名", "）", "张", "三"),
                "[PERSON]",
                "",
                ["***", "", "今", "天", "（", "[人名]", "", "）", "***", ""],
            ),
        ],
    )
    async def test_a_chinese_word_list_the_guardrail_unspaces_keeps_each_returned_word_in_its_place(
        self, spoken: tuple[str, ...], person: str, note: str, expected: list[str]
    ):
        masks: Final = {
            "李培": "[人名]",
            "李名": "[人名]",
            "张名": "[人名]",
            "人李": "[人名]",
            "王五": "***",
            "张三": "***",
            "赵六": "某某",
        }

        def unspaced(text: str) -> str:
            return re.sub(r"(?<=[一-鿿（）]) (?=[一-鿿（）])", "", text)

        def masked(text: str) -> str:
            named: Final = re.sub(r"Dana(?: Whitfield)?", person, unspaced(text))
            return re.sub("|".join(masks), lambda match: masks[match.group()], named)

        class UnspacedNameMaskWithNote(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [masked(text) + note for text in inputs["texts"]]}

        response: Final = TranscriptionResponse(
            text=unspaced(" ".join(spoken)),
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, UnspacedNameMaskWithNote(guardrail_name="unspaced_name_note")
        )

        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "spoken", "masks", "expected"),
        [
            (
                "Hello, my name is Dana and I called.",
                ("Hel", "lo", ",", " my", " name", " is", " Da", "na", " and", " I", " called", "."),
                {"Dana": "[PERSON]"},
                ["Hel", "lo", ",", " my", " name", " is", " [PERSON]", "", " and", " I", " called", "."],
            ),
            (
                "Hello, my name is Dana and I called.",
                ("Hel", "lo", ",", " my", " name", " is", " Da", "na", " and", " I", " called", "."),
                {"Dana": "[PERSON NAME]"},
                ["Hel", "lo", ",", " my", " name", " is", " [PERSON NAME]", "", " and", " I", " called", "."],
            ),
            (
                "Hello Dana, thanks for calling.",
                ("Hel", "lo", " Da", "na", ",", " thanks", " for", " calling", "."),
                {"Dana": "[PERSON]"},
                ["Hel", "lo", " [PERSON],", "", "", " thanks", " for", " calling", "."],
            ),
            (
                "Call Dana back today.",
                ("Call", "Dana", "back", "today"),
                {"Dana": "???"},
                ["Call", "???", "back", "today"],
            ),
            (
                "Dana, Dana called back today.",
                ("Dana", "Dana", "called", "back", "today"),
                {"Dana": "???"},
                ["???", "???", "called", "back", "today"],
            ),
            (
                "Grab a pan for panda nachos. Call Dana today.",
                ("Grab", "a", "pan", "for", "pan", "Dana", "chos", "Call", "Dana", "today"),
                {"Dana": "[PERSON]"},
                ["Grab", "a", "pan", "for", "panda", "nachos", "", "Call", "[PERSON]", "today"],
            ),
            (
                "Ask danaher about it. Call Dana today.",
                ("Ask", "dana", "her", "about", "it", "Call", "Dana", "today"),
                {"Dana": "[PERSON]"},
                ["Ask", "danaher", "", "about", "it", "Call", "[PERSON]", "today"],
            ),
            (
                "Ask rosedana about it. Call Dana today.",
                ("Ask", "rose", "dana", "about", "it", "Call", "Dana", "today"),
                {"Dana": "[PERSON]"},
                ["Ask", "rosedana", "", "about", "it", "Call", "[PERSON]", "today"],
            ),
            (
                "Call Dana Whitfield today.",
                ("Call", "Dana-Whitfield", "today"),
                {"Dana": "[FIRST_NAME]", "Whitfield": "[LAST_NAME]"},
                ["Call", "[FIRST_NAME] [LAST_NAME]", "today"],
            ),
            (
                "I'm going to call Dana today.",
                ("I'm", "gonna", "call", "Dana", "today"),
                {"Dana": "[PERSON]"},
                ["I'm", "gonna", "call", "[PERSON]", "today"],
            ),
            ("We called Dana.", ("We", "called(Dana)", "Dana"), {"Dana": "[PERSON]"}, ["We", "", "[PERSON]"]),
            (
                "The code is @#$% and I'm going to hang up.",
                ("The", "code", "is", "@#$%", "and", "I'm", "gonna", "hang", "up"),
                {"@#$%": "[SECRET]"},
                ["The", "code", "is", "[SECRET]", "and", "I'm", "gonna", "hang", "up"],
            ),
        ],
    )
    async def test_words_keep_the_mask_and_hide_the_name_when_the_guardrail_returns_one_text(
        self, text: str, spoken: tuple[str, ...], masks: dict[str, str], expected: list[str]
    ):
        class FirstTextOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {
                    "texts": [reduce(lambda masked, name: masked.replace(*name), masks.items(), inputs["texts"][0])]
                }

        response: Final = TranscriptionResponse(
            text=text,
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyNameMask(guardrail_name="first_text_name")
        )

        assert [word["word"] for word in result.words] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "mask", "expected_text"),
        [
            (
                "约 翰 · 史 密 斯",
                "[人名]",
                "我的名字是[人名]。昨天我们在北京开会讨论了明年的预算和计划。谢谢大家今天来参加这个会议。",
            ),
            (
                "王 晓 明",
                "[人名]",
                "我的名字是约翰·史密斯。昨天我们在北京开会讨论了明年的预算和计划。谢谢大家今天来参加这个会议。",
            ),
        ],
    )
    async def test_chinese_text_keeps_its_spacing_when_the_word_list_returns_alone(
        self, name: str, mask: str, expected_text: str
    ):
        class WordListOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1].replace(name, mask)]}

        sentences: Final = (
            "我的名字是约翰·史密斯。",
            "昨天我们在北京开会讨论了明年的预算和计划。",
            "谢谢大家今天来参加这个会议。",
        )
        response: Final = TranscriptionResponse(
            text="".join(sentences),
            segments=[
                {"id": index, "start": float(index), "end": index + 1.0, "text": sentence}
                for index, sentence in enumerate(sentences)
            ],
            words=[
                {"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3}
                for index, word in enumerate(re.findall("[^。·]。?|·", "".join(sentences)))
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, WordListOnlyNameMask(guardrail_name="word_list_name")
        )

        assert result.text == expected_text
        assert "".join(segment["text"] for segment in result.segments) == expected_text

    @pytest.mark.asyncio
    async def test_a_hyphenated_word_holding_part_of_a_masked_name_stays_in_the_text_when_the_word_list_returns_alone(
        self,
    ):
        class WordListOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                return {"texts": [re.sub("(?i)john smith", "[PERSON]", inputs["texts"][-1])]}

        sentences: Final = (
            " Please call John Smith today.",
            " Send it to john.smith at example.com.",
            " The Smith-Jones account is overdue.",
        )
        spoken: Final = (
            "Please call John Smith today Send it to john smith at example com The Smith Jones account is overdue"
        )
        response: Final = TranscriptionResponse(
            text="".join(sentences).strip(),
            segments=[
                {"id": index, "start": float(index), "end": index + 1.0, "text": sentence}
                for index, sentence in enumerate(sentences)
            ],
            words=[
                {"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3}
                for index, word in enumerate(spoken.split())
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, WordListOnlyNameMask(guardrail_name="word_list_name")
        )

        assert result.text == (
            "Please call [PERSON] today. Send it to [PERSON] at example.com. The Smith-Jones account is overdue."
        )
        assert [segment["text"] for segment in result.segments] == [
            " Please call [PERSON] today.",
            " Send it to [PERSON] at example.com.",
            " The Smith-Jones account is overdue.",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("text", "polished", "masked_polished"),
        [
            (
                "Hello, my name is Dana Whitfield and I am calling about my claim.",
                "Hello, my name is Dana Whitfield, and I am calling about my claim.",
                "Hello, my name is [PERSON], and I am calling about my claim.",
            ),
            ("my name is Dana Whitfield", "My name is Dana Whitfield.", "My name is [PERSON]."),
            ("Hi this is Dana Whitfield.", "Hi, this is Dana Whitfield", "Hi, this is [PERSON]"),
            ("我是Dana Whitfield的朋友", "我是Dana Whitfield的朋友。", "我是[PERSON]的朋友。"),
        ],
    )
    async def test_a_polished_copy_carries_no_stray_spaces_or_punctuation_next_to_a_mask_when_one_text_returns(
        self, text: str, polished: str, masked_polished: str
    ):
        class FirstTextOnlyFullNameMask(CustomGuardrail):
            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                return {"texts": [inputs["texts"][0].replace("Dana Whitfield", "[PERSON]")]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(text=text, polished_text=polished),
            FirstTextOnlyFullNameMask(guardrail_name="first_text_full_name"),
        )

        assert result.polished_text == masked_polished

    @pytest.mark.asyncio
    async def test_a_name_masked_among_repeated_words_is_masked_in_place_when_the_guardrail_returns_one_text(self):
        spoken: Final = ["bye", "Dana", "bye", "bye", "Dana", "bye"]
        response: Final = TranscriptionResponse(
            text=" ".join(spoken),
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._first_text_only_name_mask()
        )

        assert [word["word"] for word in result.words] == ["bye", "[PERSON]", "bye", "bye", "[PERSON]", "bye"]

    @pytest.mark.asyncio
    async def test_a_name_masked_in_a_recording_played_several_times_is_masked_in_place_in_every_play(self):
        recording: Final = tuple(
            "dana" if index == 75 else "whitfield" if index == 76 else f"word{index}" for index in range(150)
        )
        spoken: Final = recording * 4

        class FullNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [text.replace("dana whitfield", "[PERSON]") for text in inputs["texts"]]}

        response: Final = TranscriptionResponse(
            text=" ".join(spoken),
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FullNameMask(guardrail_name="full_name")
        )

        assert [word["word"] for word in result.words] == [
            {"dana": "[PERSON]", "whitfield": ""}.get(word, word) for word in spoken
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("value", "mask", "text", "polished", "masked_polished"),
        [
            (
                "Al",
                "[PERSON]",
                "So Al said the total was final.",
                "Al said the overall total was final.",
                "[PERSON] said the overall total was final.",
            ),
            (
                "4",
                "[PIN]",
                "My pin is 4 and I will call at four PM tomorrow.",
                "My pin is 4. I'll call at 4pm tomorrow.",
                "My pin is [PIN]. I'll call at [PIN]pm tomorrow.",
            ),
            (
                "4",
                "[PIN]",
                "My pin is 4 and I will call at four PM tomorrow.",
                "My pin is #4. Call at 4pm.",
                "My pin is #[PIN]. Call at [PIN]pm.",
            ),
            (
                "Kim",
                "[PERSON]",
                "the call was from Kim today about the house",
                "The call was from Kim today about the Kims' house.",
                "The call was from [PERSON] today about the house.",
            ),
            (
                "민수",
                "[PERSON]",
                "제 이름은 민수 입니다 감사합니다",
                "제 이름은 민수 입니다. 민수씨, 감사합니다.",
                "제 이름은 [PERSON] 입니다. 감사합니다.",
            ),
        ],
    )
    async def test_a_short_masked_value_hides_only_the_polished_words_that_spell_it_when_one_text_returns(
        self, value: str, mask: str, text: str, polished: str, masked_polished: str
    ):
        class FirstTextOnlyValueMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace(value, mask)]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(text=text, polished_text=polished),
            FirstTextOnlyValueMask(guardrail_name="first_text_value"),
        )

        assert result.polished_text == masked_polished

    @pytest.mark.asyncio
    async def test_text_keeps_a_word_the_guardrail_kept_in_the_polished_copy_it_returned_alone(self):
        class PolishedOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1].replace("John Smith", "[PERSON]")]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(
                text="Hi, my name is John Smith. My email is john.smith at example.com. Thanks.",
                polished_text="Hi, my name is John Smith. My email is john.smith@example.com. Thanks.",
            ),
            PolishedOnlyNameMask(guardrail_name="polished_only_name"),
        )

        assert result.text == "Hi, my name is [PERSON]. My email is john.smith at example.com. Thanks."
        assert result.polished_text == "Hi, my name is [PERSON]. My email is john.smith@example.com. Thanks."

    @pytest.mark.asyncio
    @pytest.mark.parametrize("spoken_email", ["John Smith", "john smith", "John. Smith"])
    async def test_text_keeps_an_email_it_spells_like_the_masked_name_when_only_the_segments_return(
        self, spoken_email: str
    ):
        class SegmentsOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1].replace("John Smith", "[PERSON]")]}

        captions: Final = (" Hi,", " my name is John Smith.", " My email is john.smith at example.com.", " Thanks.")
        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(
                text=f"Hi, my name is John Smith. My email is {spoken_email} at example.com. Thanks.",
                segments=[
                    {"id": index, "start": float(index), "end": index + 1.0, "text": caption}
                    for index, caption in enumerate(captions)
                ],
            ),
            SegmentsOnlyNameMask(guardrail_name="segments_only_name"),
        )

        assert result.text == "Hi, my name is [PERSON]. My email is john.smith at example.com. Thanks."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "text", "polished"),
        [
            (
                "John Smith",
                "Hi, my name is John Smith. My email is john.smith at example.com, John. Thanks.",
                "Hi, my name is John Smith. My email is john.smith@example.com. Thanks.",
            ),
            ("Al", "Hi, I'm Al. It went Al fine.", "Hi, I'm Al. It went totally fine."),
        ],
    )
    async def test_text_hides_a_masked_name_it_says_where_the_returned_polished_copy_does_not(
        self, name: str, text: str, polished: str
    ):
        class PolishedOnlyNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][-1].replace(name, "[PERSON]")]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TranscriptionResponse(text=text, polished_text=polished),
            PolishedOnlyNameMask(guardrail_name="polished_only_name"),
        )

        assert name.split()[0].casefold() not in re.findall(r"[^\W_]+", result.text.casefold())
        assert result.polished_text == polished.replace(name, "[PERSON]")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("segment", "masked_segment"),
        [
            ("你好,我是Dana Whitfield,我想问一下进度。", "你好,我是[PERSON],我想问一下进度。"),
            (" 你好,我是 Dana Whitfield 的朋友。", " 你好,我是 [PERSON] 的朋友。"),
        ],
    )
    async def test_a_name_masked_inside_chinese_speech_keeps_the_segment_spacing_when_one_text_returns(
        self, segment: str, masked_segment: str
    ):
        class FirstTextOnlyFullNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [inputs["texts"][0].replace("Dana Whitfield", "[PERSON]")]}

        response: Final = TranscriptionResponse(
            text=segment.strip(), segments=[{"id": 0, "start": 0.0, "end": 3.0, "text": segment}]
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyFullNameMask(guardrail_name="first_text_full_name")
        )

        assert [entry["text"] for entry in result.segments] == [masked_segment]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("masks", "segments", "words", "masked_segments", "masked_words"),
        [
            (
                (("Dana Whitfield|Marcus", "REDACTED"),),
                (" We met Dana Whitfield.", " Marcus agreed.", " Thank you both."),
                ("We", "met", "Dana", "Whitfield", "Marcus", "agreed", "Thank", "you", "both"),
                [" We met REDACTED", " REDACTED agreed", " Thank you both"],
                ["We", "met", "REDACTED", "", "REDACTED", "agreed", "Thank", "you", "both"],
            ),
            (
                (("Dana Whitfield", "[PERSON]"), ("Paris", "[LOCATION]")),
                (" We met Dana Whitfield.", " Paris agreed.", " Thank you both."),
                ("We", "met", "Dana", "Whitfield", "Paris", "agreed", "Thank", "you", "both"),
                [" We met [PERSON]", " [LOCATION] agreed", " Thank you both"],
                ["We", "met", "[PERSON]", "", "[LOCATION]", "agreed", "Thank", "you", "both"],
            ),
            (
                (("Dana Whitfield", "[PERSON]"), ("Paris", "[LOCATION]")),
                (" We met Dana Whitfield.", " Paris was rainy."),
                ("We", "met", "Dana", "Whitfield", "Paris", "was", "rainy"),
                [" We met [PERSON]", " [LOCATION] was rainy"],
                ["We", "met", "[PERSON]", "", "[LOCATION]", "was", "rainy"],
            ),
            (
                (("玛丽亚|约翰", "[PERSON]"),),
                ("我见到了玛丽亚。", "约翰也同意。", "约翰也同意。", "谢谢大家!"),
                (
                    "我",
                    "见",
                    "到了",
                    "玛",
                    "丽",
                    "亚。",
                    "约",
                    "翰",
                    "也",
                    "同",
                    "意。",
                    "约",
                    "翰",
                    "也",
                    "同",
                    "意。",
                    "谢谢",
                    "大家",
                ),
                ["我见到了[PERSON]", "[PERSON]也同意", "[PERSON]也同意", "谢谢大家"],
                [
                    "我",
                    "见",
                    "到了",
                    "[PERSON]",
                    "",
                    "",
                    "[PERSON]",
                    "",
                    "也",
                    "同",
                    "意",
                    "[PERSON]",
                    "",
                    "也",
                    "同",
                    "意",
                    "谢谢",
                    "大家",
                ],
            ),
            (
                ((r"Dana J\. Smith|Marcus A Bell", "[PERSON]"),),
                (" We met Dana J. Smith", " Marcus A Bell agreed today"),
                ("We", "met", "Dana", "J", "Smith", "Marcus", "A", "Bell", "agreed", "today"),
                [" We met [PERSON]", " [PERSON] agreed today"],
                ["We", "met", "[PERSON]", "", "", "[PERSON]", "", "", "agreed", "today"],
            ),
            (
                (("Suite 5", "[LOCATION]"), ("Dana", "[PERSON]")),
                (" Send it to Suite 5.", " Dana will sign."),
                ("Send", "it", "to", "Suite", "5", "Dana", "will", "sign"),
                [" Send it to [LOCATION]", " [PERSON] will sign"],
                ["Send", "it", "to", "[LOCATION]", "", "[PERSON]", "will", "sign"],
            ),
            (
                (("Dana Whitfield|Marcus", "REDACTED"),),
                (" We met Dana Whitfield.", " Marcus, you were late.", " Thank you."),
                ("We", "met", "Dana", "Whitfield", "Marcus", "you", "were", "late", "Thank", "you"),
                [" We met REDACTED", " REDACTED, you were late", " Thank you"],
                ["We", "met", "REDACTED", "", "REDACTED", "you", "were", "late", "Thank", "you"],
            ),
            (
                ((r"Dana Whitfield\. Marcus", "[PERSON][PERSON]"),),
                (" We met Dana Whitfield.", " Marcus, you were late.", " Thank you."),
                ("We", "met", "Dana", "Whitfield", "Marcus", "you", "were", "late", "Thank", "you"),
                [" We met [PERSON]", " [PERSON], you were late", " Thank you"],
                ["We", "met", "[PERSON]", "", "[PERSON]", "you", "were", "late", "Thank", "you"],
            ),
            (
                (("Dana Whitfield|Marcus", "[PERSON]"), ("Paris", "****")),
                (" We met Dana Whitfield.", " Paris, Marcus said.", " Thank you."),
                ("We", "met", "Dana", "Whitfield", "Paris", "Marcus", "said", "Thank", "you"),
                [" We met [PERSON]", " ****, [PERSON] said", " Thank you"],
                ["We", "met", "[PERSON]", "", "****", "[PERSON]", "said", "Thank", "you"],
            ),
            (
                (("Dana Whitfield", "[PERSON]"), ("Paris", "[LOCATION]")),
                (" We met Dana Whitfield.", " Paris, sadly, was rainy."),
                ("We", "met", "Dana", "Whitfield", "Paris", "sadly", "was", "rainy"),
                [" We met [PERSON]", " [LOCATION], sadly, was rainy"],
                ["We", "met", "[PERSON]", "", "[LOCATION]", "sadly", "was", "rainy"],
            ),
            (
                (("田中|山田|ジョン", "[PERSON] [PERSON] [PERSON]"),),
                ("田中さんに会いました。", "山田さんも来ました。", "ジョンさんは帰りました。"),
                (
                    "田",
                    "中",
                    "さ",
                    "ん",
                    "に",
                    "会",
                    "い",
                    "ま",
                    "し",
                    "た。",
                    "山",
                    "田",
                    "さ",
                    "ん",
                    "も",
                    "来",
                    "ま",
                    "し",
                    "た。",
                    "ジ",
                    "ョ",
                    "ン",
                    "さ",
                    "ん",
                    "は",
                    "帰",
                    "り",
                    "ま",
                    "し",
                    "た。",
                ),
                [
                    "[PERSON] [PERSON][PERSON]さんに会いました",
                    "[PERSON] [PERSON][PERSON]さんも来ました",
                    "[PERSON][PERSON][PERSON]さんは帰りました",
                ],
                [
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "さ",
                    "ん",
                    "に",
                    "会",
                    "い",
                    "ま",
                    "し",
                    "た",
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "さ",
                    "ん",
                    "も",
                    "来",
                    "ま",
                    "し",
                    "た",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON]",
                    "さ",
                    "ん",
                    "は",
                    "帰",
                    "り",
                    "ま",
                    "し",
                    "た",
                ],
            ),
            (
                (("ジョン", "[PERSON] **** ****"),),
                ("ヤマダタロウさんに 会いました。", "ジョンも同意しました。", "ありがとう。"),
                (
                    "ヤ",
                    "マ",
                    "ダ",
                    "タ",
                    "ロ",
                    "ウ",
                    "さん",
                    "に",
                    "会",
                    "いました",
                    "ジ",
                    "ョ",
                    "ン",
                    "も",
                    "同",
                    "意",
                    "しました",
                    "ありがとう",
                ),
                ["ヤマダタロウさんに 会いました", "[PERSON]********も同意しました", "ありがとう"],
                [
                    "ヤ",
                    "マ",
                    "ダ",
                    "タ",
                    "ロ",
                    "ウ",
                    "さん",
                    "に",
                    "会",
                    "いました",
                    "[PERSON]",
                    "****",
                    "****",
                    "も",
                    "同",
                    "意",
                    "しました",
                    "ありがとう",
                ],
            ),
            (
                (("王小明|约翰", "[PERSON][PERSON][PERSON]"),),
                ("我见到了王小明。", "约翰也同意。", "谢谢大家!"),
                ("我", "见", "到了", "王", "小", "明", "约", "翰", "也", "同", "意", "谢谢", "大家"),
                ["我见到了[PERSON][PERSON][PERSON]", "[PERSON][PERSON][PERSON]也同意", "谢谢大家"],
                [
                    "我",
                    "见",
                    "到了",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON][PERSON]",
                    "[PERSON]",
                    "也",
                    "同",
                    "意",
                    "谢谢",
                    "大家",
                ],
            ),
            (
                (("约翰|玛丽亚|王晓明", "[PERSON] **** ****"), ("、", "")),
                ("我见到了约翰、玛丽亚。", "王晓明也同意。", "谢谢大家!"),
                (
                    "我",
                    "见",
                    "到了",
                    "约",
                    "翰、",
                    "玛",
                    "丽",
                    "亚。",
                    "王",
                    "晓",
                    "明",
                    "也",
                    "同",
                    "意。",
                    "谢谢",
                    "大家",
                ),
                ["我见到了[PERSON] ********[PERSON]********", "[PERSON]********也同意", "谢谢大家"],
                [
                    "我",
                    "见",
                    "到了",
                    "[PERSON] ****",
                    "****",
                    "[PERSON]",
                    "****",
                    "****",
                    "[PERSON]",
                    "****",
                    "****",
                    "也",
                    "同",
                    "意",
                    "谢谢",
                    "大家",
                ],
            ),
            (
                (("王晓明|约翰", "****[PERSON]"),),
                ("我见到了王晓明。", "约翰也同意。", "谢谢大家!"),
                ("我", "见", "到了", "王", "晓", "明", "约", "翰", "也", "同", "意", "谢谢", "大家"),
                ["我见到了****[PERSON]", "****[PERSON]也同意", "谢谢大家"],
                ["我", "见", "到了", "****", "[PERSON]", "", "****", "[PERSON]", "也", "同", "意", "谢谢", "大家"],
            ),
            (
                (("约翰·史密斯|王小明", "[PERSON][PERSON][PERSON][PERSON][PERSON]"),),
                ("我见到了约翰·史密斯。", "王小明也同意。", "谢谢大家!"),
                (
                    "我",
                    "见",
                    "到了",
                    "约",
                    "翰",
                    "·",
                    "史",
                    "密",
                    "斯",
                    "王",
                    "小",
                    "明",
                    "也",
                    "同",
                    "意",
                    "谢谢",
                    "大家",
                ),
                [
                    "我见到了[PERSON][PERSON][PERSON][PERSON][PERSON]",
                    "[PERSON][PERSON][PERSON][PERSON][PERSON]也同意",
                    "谢谢大家",
                ],
                [
                    "我",
                    "见",
                    "到了",
                    "[PERSON]",
                    "[PERSON]",
                    "",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON][PERSON]",
                    "[PERSON][PERSON]",
                    "[PERSON]",
                    "也",
                    "同",
                    "意",
                    "谢谢",
                    "大家",
                ],
            ),
            (
                ((r"Dana J\. Smith|Marcus", "****[PERSON]"),),
                (" We met Dana J. Smith.", " Marcus agreed.", " Thank you."),
                ("We", "met", "Dana", "J", "Smith", "Marcus", "agreed", "Thank", "you"),
                [" We met **** [PERSON]", " ****[PERSON] agreed", " Thank you"],
                ["We", "met", "****", "[PERSON]", "", "****[PERSON]", "agreed", "Thank", "you"],
            ),
            (
                (("New York City", "[LOCATION][LOCATION][LOCATION]"), ("Dana", "[PERSON]")),
                (" We met Dana.", " New York City was rainy."),
                ("We", "met", "Dana", "New", "York", "City", "was", "rainy"),
                [" We met [PERSON]", " [LOCATION] [LOCATION] [LOCATION] was rainy"],
                ["We", "met", "[PERSON]", "[LOCATION]", "[LOCATION]", "[LOCATION]", "was", "rainy"],
            ),
            (
                ((r"Dana|J\.|Smith|Marcus", "[PERSON] [PERSON]"),),
                (" We met Dana J. Smith.", " Marcus agreed.", " Thank you."),
                ("We", "met", "Dana", "J.", "Smith.", "Marcus", "agreed.", "Thank", "you."),
                [
                    " We met [PERSON] [PERSON] [PERSON] [PERSON] [PERSON] [PERSON]",
                    " [PERSON] [PERSON] agreed",
                    " Thank you",
                ],
                [
                    "We",
                    "met",
                    "[PERSON] [PERSON]",
                    "[PERSON] [PERSON]",
                    "[PERSON] [PERSON]",
                    "[PERSON] [PERSON]",
                    "agreed",
                    "Thank",
                    "you",
                ],
            ),
            (
                (("约翰|玛丽亚|王小明", "****[PERSON]"),),
                ("我见到了约翰玛丽亚。", "王小明也同意。", "谢谢大家!"),
                (
                    "我",
                    "见",
                    "到",
                    "了",
                    "约",
                    "翰",
                    "玛",
                    "丽",
                    "亚",
                    "王",
                    "小",
                    "明",
                    "也",
                    "同",
                    "意",
                    "谢",
                    "谢",
                    "大",
                    "家",
                ),
                ["我见到了****[PERSON]****[PERSON]", "****[PERSON]也同意", "谢谢大家"],
                [
                    "我",
                    "见",
                    "到",
                    "了",
                    "****",
                    "[PERSON]",
                    "****",
                    "",
                    "[PERSON]",
                    "****",
                    "[PERSON]",
                    "",
                    "也",
                    "同",
                    "意",
                    "谢",
                    "谢",
                    "大",
                    "家",
                ],
            ),
            (
                (("Smith-Jones", "[PERSON] [PERSON] [PERSON] [PERSON]"), ("Mary|Dana", "[PERSON] [PERSON]")),
                (" We met Mary Smith-Jones.", " Dana agreed.", " Thank you."),
                ("We", "met", "Mary", "Smith-Jones.", "Dana", "agreed.", "Thank", "you."),
                [
                    " We met [PERSON] [PERSON] [PERSON] [PERSON] [PERSON] [PERSON]",
                    " [PERSON] [PERSON] agreed",
                    " Thank you",
                ],
                [
                    "We",
                    "met",
                    "[PERSON] [PERSON] [PERSON]",
                    "[PERSON] [PERSON] [PERSON]",
                    "[PERSON] [PERSON]",
                    "agreed",
                    "Thank",
                    "you",
                ],
            ),
            (
                ((r"Dana J\. Smith|Marcus", "[PERSON][PERSON]"),),
                (" We met Dana J. Smith.", " Marcus agreed.", " Thank you."),
                ("We", "met", "Dana", "J.", "Smith.", "Marcus", "agreed.", "Thank", "you."),
                [" We met [PERSON] [PERSON]", " [PERSON][PERSON] agreed", " Thank you"],
                ["We", "met", "[PERSON]", "[PERSON]", "", "[PERSON][PERSON]", "agreed", "Thank", "you"],
            ),
            (
                (("Dana", "[PERSON] [PERSON]"), ("Marcus", "[PERSON]")),
                (" We met Dana.", " Marcus agreed.", " Thank you."),
                ("We", "met", "Dana.", "Marcus", "agreed.", "Thank", "you."),
                [" We met [PERSON] [PERSON]", " [PERSON] agreed", " Thank you"],
                ["We", "met", "[PERSON] [PERSON]", "[PERSON]", "agreed", "Thank", "you"],
            ),
            (
                (("[王小明李]", "[PERSON]"),),
                ("我见到了王小明。", "李也同意。", "谢谢大家!"),
                ("我", "见", "到了", "王", "小", "明", "李", "也", "同", "意", "谢谢", "大家"),
                ["我见到了[PERSON][PERSON][PERSON]", "[PERSON]也同意", "谢谢大家"],
                ["我", "见", "到了", "[PERSON]", "[PERSON]", "[PERSON]", "[PERSON]", "也", "同", "意", "谢谢", "大家"],
            ),
            (
                (("约翰|玛丽亚|王小明|田中", "[PERSON]s"),),
                ("我们见了约翰和玛丽亚。", "王小明说。", "好!", "田中さんも来ました。"),
                (
                    "我们",
                    "见了",
                    "约",
                    "翰",
                    "和",
                    "玛",
                    "丽",
                    "亚。",
                    "王",
                    "小",
                    "明",
                    "说。",
                    "好!",
                    "田",
                    "中",
                    "さ",
                    "ん",
                    "も",
                    "来",
                    "ま",
                    "し",
                    "た。",
                ),
                ["我们见了[PERSON]s和[PERSON]s", "[PERSON]s说", "好", "[PERSON]sさんも来ました"],
                [
                    "我们",
                    "见了",
                    "[PERSON]s",
                    "",
                    "和",
                    "[PERSON]s",
                    "",
                    "",
                    "[PERSON]s",
                    "",
                    "",
                    "说",
                    "好",
                    "[PERSON]s",
                    "",
                    "さ",
                    "ん",
                    "も",
                    "来",
                    "ま",
                    "し",
                    "た",
                ],
            ),
            (
                (("Marcus Bell", "[PERSON]"),),
                (' Dana said, "Marcus Bell is here."', " Thank you."),
                ("Dana", "said,", '"Marcus', "Bell", "is", 'here."', "Thank", "you"),
                [' Dana said, "[PERSON] is here"', " Thank you"],
                ["Dana", "said,", '"[PERSON]', "", "is", 'here"', "Thank", "you"],
            ),
            (
                (("Dana|John Smith", "no no no"),),
                (" Dana flew from Paris to Berlin.", " John Smith stayed in London."),
                ("Dana", "flew", "from", "Paris", "to", "Berlin", "John", "Smith", "stayed", "in", "London"),
                [" no no no flew from Paris to Berlin", " no no no stayed in London"],
                ["no no no", "flew", "from", "Paris", "to", "Berlin", "no no no", "", "stayed", "in", "London"],
            ),
            (
                (("Dana J\\. Smith|Marcus", "[PERSON]"),),
                (" We met Dana J. Smith.", " Marcus agreed.", " Thank you."),
                ("We", "met", "Dana", "J.", "Smith.", "Marcus", "agreed.", "Thank", "you."),
                [" We met [PERSON]", " [PERSON] agreed", " Thank you"],
                ["We", "met", "[PERSON]", "", "", "[PERSON]", "agreed", "Thank", "you"],
            ),
            (
                (("Dana Whitfield|John Smith", "[PERSON] [PERSON] [PERSON]"), ("Marcus", "[PERSON]")),
                (" We met Dana Whitfield.", " Marcus agreed.", " John Smith called.", " Thank you all."),
                (
                    "We",
                    "met",
                    "Dana",
                    "Whitfield",
                    "Marcus",
                    "agreed",
                    "John",
                    "Smith",
                    "called",
                    "Thank",
                    "you",
                    "all",
                ),
                [
                    " We met [PERSON] [PERSON] [PERSON]",
                    " [PERSON] agreed",
                    " [PERSON] [PERSON] [PERSON] called",
                    " Thank you all",
                ],
                [
                    "We",
                    "met",
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "[PERSON]",
                    "agreed",
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "called",
                    "Thank",
                    "you",
                    "all",
                ],
            ),
            (
                (("Dana Whitfield", "[PERSON] [PERSON] [PERSON]"), ("Paris", "[LOCATION]")),
                (" We met Dana Whitfield.", " Paris was rainy."),
                ("We", "met", "Dana", "Whitfield.", "Paris", "was", "rainy."),
                [" We met [PERSON] [PERSON] [PERSON]", " [LOCATION] was rainy"],
                ["We", "met", "[PERSON] [PERSON]", "[PERSON]", "[LOCATION]", "was", "rainy"],
            ),
            (
                (("约翰史密斯", " ".join(["[PERSON]"] * 10)), ("王小明", " ".join(["[PERSON]"] * 6))),
                ("我见到了约翰史密斯。", "王小明也同意。谢谢大家。"),
                (
                    "我",
                    "见",
                    "到",
                    "了",
                    "约",
                    "翰",
                    "史",
                    "密",
                    "斯。",
                    "王",
                    "小",
                    "明",
                    "也",
                    "同",
                    "意。",
                    "谢",
                    "谢",
                    "大",
                    "家。",
                ),
                [
                    "我见到了[PERSON] [PERSON][PERSON] [PERSON][PERSON] [PERSON][PERSON] [PERSON][PERSON] [PERSON]",
                    "[PERSON] [PERSON][PERSON] [PERSON][PERSON] [PERSON]也同意谢谢大家",
                ],
                ["我", "见", "到", "了", *["[PERSON] [PERSON]"] * 8, "也", "同", "意", "谢", "谢", "大", "家"],
            ),
        ],
    )
    async def test_each_mask_stays_with_its_own_name_when_one_text_returns_without_sentence_stops(
        self,
        masks: tuple[tuple[str, str], ...],
        segments: tuple[str, ...],
        words: tuple[str, ...],
        masked_segments: list[str],
        masked_words: list[str],
    ):
        class FirstTextOnlyUnpunctuatedNameMask(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                masked: Final = reduce(lambda text, mask: re.sub(*mask, text), masks, inputs["texts"][0])
                return {"texts": [re.sub(r" {2,}", " ", re.sub(r"[.!?。]", "", masked)).strip()]}

        response: Final = TranscriptionResponse(
            text=" ".join(segment.strip() for segment in segments),
            segments=[
                {"id": index, "start": index, "end": index + 1, "text": text} for index, text in enumerate(segments)
            ],
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(words)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyUnpunctuatedNameMask(guardrail_name="first_text_unpunctuated_name")
        )

        assert [entry["text"] for entry in result.segments] == masked_segments
        assert [word["word"] for word in result.words] == masked_words

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("captions", "spoken", "reply", "masked_words"),
        [
            (
                (" We met Dana Whitfield.", " Marcus agreed.", " John Smith called.", " Thank you all."),
                (
                    "We",
                    "met",
                    "Dana",
                    "Whitfield",
                    "Marcus",
                    "agreed",
                    "John",
                    "Smith",
                    "called",
                    "Thank",
                    "you",
                    "all",
                ),
                "We met [PERSON] [PERSON] [PERSON]. [PERSON] [PERSON] [PERSON] agreed. "
                "[PERSON] [PERSON] [PERSON] called. Thank you all.",
                (
                    "We",
                    "met",
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "[PERSON] [PERSON] [PERSON]",
                    "agreed",
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "called",
                    "Thank",
                    "you",
                    "all",
                ),
            ),
            (
                (" We met Dana Whitfield.", " Paris, Marcus said.", " Thank you."),
                ("We", "met", "Dana", "Whitfield", "Paris", "Marcus", "said", "Thank", "you"),
                "We met [PERSON] [PERSON] [PERSON]. [LOCATION] [LOCATION] [LOCATION], [PERSON] [PERSON] [PERSON] said. "
                "Thank you.",
                (
                    "We",
                    "met",
                    "[PERSON] [PERSON]",
                    "[PERSON]",
                    "[LOCATION] [LOCATION] [LOCATION]",
                    "[PERSON] [PERSON] [PERSON]",
                    "said",
                    "Thank",
                    "you",
                ),
            ),
            (
                (
                    " We met Dana at the office today.",
                    " Later Ann, Bob, Cy, Di came by to say hello to everyone there.",
                ),
                (
                    "We",
                    "met",
                    "Dana",
                    "at",
                    "the",
                    "office",
                    "today",
                    "Later",
                    "Ann",
                    "Bob",
                    "Cy",
                    "Di",
                    "came",
                    "by",
                    "to",
                    "say",
                    "hello",
                    "to",
                    "everyone",
                    "there",
                ),
                "We met [PERSON] [PERSON] at the office today. "
                "Later [PERSON], [PERSON], [PERSON], [PERSON] came by to say hello to everyone there.",
                (
                    "We",
                    "met",
                    "[PERSON] [PERSON]",
                    "at",
                    "the",
                    "office",
                    "today",
                    "Later",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON]",
                    "[PERSON]",
                    "came",
                    "by",
                    "to",
                    "say",
                    "hello",
                    "to",
                    "everyone",
                    "there",
                ),
            ),
            (
                (' We met "Dana Whitfield" today.', " Thank you."),
                ("We", "met", '"Dana', 'Whitfield"', "today.", "Thank", "you."),
                'We met "[PERSON] [PERSON] [PERSON]" today. Thank you.',
                ("We", "met", '"[PERSON] [PERSON]', '[PERSON]"', "today.", "Thank", "you."),
            ),
            (
                (" Use code @#$% &*! now.", " Thank you."),
                ("Use", "code", "@#$%", "&*!", "now.", "Thank", "you."),
                "Use code [SECRET] [SECRET] [SECRET] now. Thank you.",
                ("Use", "code", "[SECRET] [SECRET] [SECRET]", "", "now.", "Thank", "you."),
            ),
            (
                (" I read J.R. Tolkien.", " Dana loved it.", " Thank you."),
                ("I", "read", "J", "R", "Tolkien", "Dana", "loved", "it", "Thank", "you"),
                "I read [PERSON] **** **** [PERSON] loved it Thank you",
                ("I", "read", "[PERSON]", "****", "****", "[PERSON]", "loved", "it", "Thank", "you"),
            ),
            (
                (" I read J.R. Tolkien.", " Dana loved it.", " Thank you."),
                ("I", "read", "J", "R", "Tolkien", "Dana", "loved", "it", "Thank", "you"),
                "I read **** **** Tolkien. **** **** loved it. Thank you.",
                ("I", "read", "****", "****", "Tolkien", "**** ****", "loved", "it", "Thank", "you"),
            ),
            (
                (" I read J.R.R. Tolkien.", " Dana agreed.", " Thank you."),
                ("I", "read", "J", "R", "R", "Tolkien.", "Dana", "agreed.", "Thank", "you."),
                "I read **** **** **** **** Tolkien. **** **** agreed. Thank you.",
                ("I", "read", "**** ****", "****", "****", "Tolkien.", "**** ****", "agreed.", "Thank", "you."),
            ),
            (
                (" We met Dana Whitfield.", " Thank you all."),
                ("We", "met", "D", "ana", "Whit", "field.", "Thank", "you", "all."),
                "We met **** **** **** ****. Thank you all.",
                ("We", "met", "****", "****", "****", "****.", "Thank", "you", "all."),
            ),
            (
                (" We met Dana Whitfield.", " Thank you all."),
                ("We", "met", "D", "ana", "Whitfield.", "Thank", "you", "all."),
                "We met [PERSON] [PERSON] [PERSON]. Thank you all.",
                ("We", "met", "[PERSON]", "[PERSON]", "[PERSON].", "Thank", "you", "all."),
            ),
            (
                (" We met J.R. today.", " Thank you."),
                ("We", "met", "J.", "R.", "today.", "Thank", "you."),
                "We met [PERSON] [PERSON] [PERSON] today. Thank you.",
                ("We", "met", "[PERSON]", "[PERSON] [PERSON]", "today.", "Thank", "you."),
            ),
            (
                (" We met Whitfield.", " Thank you."),
                ("We", "met", "Whit", "fi", "eld.", "Thank", "you."),
                "We met [PERSON] [PERSON]. Thank you.",
                ("We", "met", "[PERSON]", "[PERSON]", ".", "Thank", "you."),
            ),
            (
                (" We met Dana-Smith today.", " Thank you."),
                ("We", "met", "Dana", "-", "Smith", "today.", "Thank", "you."),
                "We met [PERSON] [PERSON] today. Thank you.",
                ("We", "met", "[PERSON] [PERSON]", "", "", "today.", "Thank", "you."),
            ),
        ],
    )
    async def test_spaced_masks_for_each_name_stay_with_that_name_in_the_words(
        self, captions: tuple[str, ...], spoken: tuple[str, ...], reply: str, masked_words: tuple[str, ...]
    ):
        response: Final = TranscriptionResponse(
            text=" ".join(caption.strip() for caption in captions),
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert tuple(word["word"] for word in result.words) == masked_words

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "text, spoken, reply, symbol, names",
        [
            ("I read xyz today.", ("I", "read", "xyz", "today."), f"I read {'*' * 40}x today.", "*", ("xyz",)),
            (
                "约翰、玛丽亚、王小明都来了。他们都同意，他们都同意。谢谢大家。",
                tuple("约 翰、 玛 丽 亚、 王 小 明 都 来 了。 他 们 都 同 意， 他 们 都 同 意。 谢 谢 大 家。".split()),
                "**** ******** **** ******** **** ****都来了他们都同意他们都同意谢谢大家",
                "*",
                tuple("约翰玛丽亚王小明"),
            ),
            (
                "We met Dana Whitfield today.",
                ("We", "met", "Dana", "Whitfield", "today."),
                f"We met {'#' * 100}x today.",
                "#",
                ("Dana", "Whitfield"),
            ),
            (
                f"王小明说{'！' * 96}好。他们都同意。",
                tuple(f"王小明说{'！' * 96}好。他们都同意。"),
                f"[PERSON]说{'！' * 96}好。他们都同意。",
                "！",
                ("王小明",),
            ),
            (
                f"Dana said {'um ' * 100}ok.",
                ("Dana", "said", *("um" for _ in range(100)), "ok."),
                "[PERSON] said ok.",
                "[PERSON]",
                ("Dana",),
            ),
        ],
        ids=(
            "star run glued to a letter",
            "spaced star groups",
            "mark run in a reply word",
            "symbol run in the transcript",
            "long stretch the reply drops",
        ),
    )
    async def test_long_mask_and_symbol_runs_stay_in_the_words(
        self, text: str, spoken: tuple[str, ...], reply: str, symbol: str, names: tuple[str, ...]
    ):
        response: Final = TranscriptionResponse(
            text=text,
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": text}],
            words=[{"word": word, "start": index * 0.3, "end": index * 0.3 + 0.3} for index, word in enumerate(spoken)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        words: Final = "".join(word["word"] for word in result.words)
        assert words.count(symbol) == reply.count(symbol)
        assert not any(map(words.__contains__, names))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reply",
        [
            'We Met [PERSON] [LOCATION]," [PERSON] Said Thank You Well, Happy Part To You',
            'We Met [PERSON][LOCATION]," [PERSON] Said Thank You Well, Happy Part To You',
        ],
    )
    async def test_a_retitled_reply_keeps_the_last_name_mask_in_the_caption_that_said_it(self, reply: str):
        captions: Final = (
            " We met Dana Whitfield.",
            ' Paris," Marcus said.',
            " Thank you.",
            " Well,",
            " happy part to you.",
        )
        response: Final = TranscriptionResponse(
            text='We met Dana Whitfield. Paris," Marcus said. Thank you. Well, happy part to you.',
            segments=[
                {"id": index, "start": float(index), "end": float(index + 1), "text": caption}
                for index, caption in enumerate(captions)
            ],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, self._only_reply(reply)
        )

        assert [segment["text"].count("[PERSON]") for segment in result.segments] == [1, 1, 0, 0, 0]
        assert result.segments[1]["text"].endswith("[PERSON] Said")

    @pytest.mark.asyncio
    async def test_replacement_longer_than_its_name_stays_in_the_caption_that_said_the_name(self):
        class FirstTextOnlyTripleRedaction(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                redacted: Final = re.sub("王小明|田中", " REDACTED REDACTED REDACTED ", inputs["texts"][0])
                return {"texts": [re.sub(r" {2,}", " ", re.sub("。", "", redacted)).strip()]}

        segments: Final = ("王小明说,好。", "田中さんも来ました。")
        words: Final = ("王", "小", "明", "说,", "好。", "田", "中", "さ", "ん", "も", "来", "ま", "し", "た。")
        response: Final = TranscriptionResponse(
            text=" ".join(segments),
            segments=[
                {"id": index, "start": index, "end": index + 1, "text": text} for index, text in enumerate(segments)
            ],
            words=[{"word": word, "start": index * 0.2, "end": index * 0.2 + 0.2} for index, word in enumerate(words)],
        )

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            response, FirstTextOnlyTripleRedaction(guardrail_name="first_text_triple_redaction")
        )

        assert [entry["text"] for entry in result.segments] == [
            "REDACTEDREDACTEDREDACTED说,好",
            "REDACTED REDACTED REDACTEDさんも来ました",
        ]


class _PatternMask(CustomGuardrail):
    """Masks a name, a spelled-out phone number and digit groups, then returns only some of the texts"""

    def __init__(self, returns: Literal["first", "distinct"]):
        super().__init__(guardrail_name="pattern_mask")
        self.returns: Final = returns
        self.scans: tuple[tuple[str, ...], ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts: Final = tuple(inputs["texts"])
        self.scans = (*self.scans, texts)
        masked: Final = tuple(
            re.sub(
                r"\b\d{3}-\d{3}\b|\b\d{3}, \d{3}\b|\b\d{6}\b|\b\d{3} \d{3} \d{4}\b|one two three four five six",
                "[NUMBER]",
                re.sub(
                    "[Dd]ana",
                    "[PERSON]",
                    re.sub(r"\bcard\b", "[CARD]", re.sub(r"Kim(?=,)", "KIM", re.sub(r"Kim(?=\s)", "[PERSON]", text))),
                ),
            )
            for text in texts
        )
        return {"texts": list(masked[:1] if self.returns == "first" else dict.fromkeys(masked))}


class TestCopiesTheGuardrailReturnedNothingFor:
    """A guardrail that returns fewer texts than it got still decides what every copy may show"""

    @staticmethod
    def _response(text: str, polished: str | None, caption: str | None, spoken: str | None) -> TranscriptionResponse:
        response: Final = TranscriptionResponse(text=text)
        if polished is not None:
            response["polished_text"] = polished
        if caption is not None:
            response["segments"] = [{"id": 0, "start": 0.0, "end": 9.0, "text": caption}]
        if spoken is not None:
            response["words"] = [
                {"word": word, "start": float(index), "end": float(index + 1)}
                for index, word in enumerate(spoken.split())
            ]
        return response

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("returns", "text", "polished", "caption", "spoken", "expected", "scans"),
        [
            pytest.param(
                "distinct",
                "Hello Dana how are you today.",
                None,
                "Hello Dana how are you today. My code is 123-456 thanks",
                "Hello Dana how are you today. My code is 123-456 thanks",
                {
                    "text": "Hello [PERSON] how are you today.",
                    "segments": ["Hello [PERSON] how are you today. My code is [NUMBER] thanks"],
                    "words": "Hello [PERSON] how are you today. My code is [NUMBER] thanks".split(),
                },
                2,
                id="words_longer_than_text_when_equal_results_are_merged",
            ),
            pytest.param(
                "first",
                "it's one two three four five six that's my code",
                "My code is 123-456.",
                None,
                None,
                {"text": "it's [NUMBER] that's my code", "polished_text": "My code is [NUMBER]."},
                2,
                id="polished_copy_writes_the_masked_value_in_digits",
            ),
            pytest.param(
                "first",
                "this is dana my code is one twenty three four fifty six thanks",
                "This is Dana. My code is 123-456. Thanks.",
                None,
                None,
                {
                    "text": "this is [PERSON] my code is one twenty three four fifty six thanks",
                    "polished_text": "This is [PERSON]. My code is [NUMBER]. Thanks.",
                },
                2,
                id="value_the_first_scan_could_not_see",
            ),
            pytest.param(
                "first",
                "my code is 123 456 thanks",
                None,
                "my code is 123456 thanks",
                None,
                {"text": "my code is 123 456 thanks", "segments": ["my code is [NUMBER] thanks"]},
                2,
                id="copy_that_differs_only_in_spacing_inside_a_number",
            ),
            pytest.param(
                "first",
                "my code is 123 456 thanks",
                "My code is 123, 456. Thanks.",
                "my code is 123, 456 thanks",
                None,
                {
                    "text": "my code is 123 456 thanks",
                    "polished_text": "My code is [NUMBER]. Thanks.",
                    "segments": ["my code is [NUMBER] thanks"],
                },
                3,
                id="copy_that_adds_a_sentence_mark_inside_a_value",
            ),
            pytest.param(
                "first",
                "Hello, Dana. My code is 123-456.",
                None,
                " Hello, Dana. My code is 123-456.",
                "hello dana my code is 123-456",
                {
                    "text": "Hello, [PERSON]. My code is [NUMBER].",
                    "segments": [" Hello, [PERSON]. My code is [NUMBER]."],
                    "words": "hello [PERSON] my code is [NUMBER]".split(),
                },
                2,
                id="copy_that_only_drops_marks_keeps_its_carried_masks",
            ),
            pytest.param(
                "first",
                "My number is 415. 555. 1212. Thanks.",
                None,
                " My number is 415. 555. 1212. Thanks.",
                "My number is 415 555 1212 Thanks",
                {
                    "text": "My number is 415. 555. 1212. Thanks.",
                    "segments": [" My number is 415. 555. 1212. Thanks."],
                    "words": ["My", "number", "is", "[NUMBER]", "", "", "Thanks"],
                },
                2,
                id="value_that_only_matches_once_the_copy_drops_its_marks",
            ),
            pytest.param(
                "first",
                "My Card, is here.",
                None,
                None,
                "my card is here",
                {"text": "My Card, is here.", "words": ["my", "[CARD]", "is", "here"]},
                2,
                id="mask_label_that_spells_the_word_it_hides",
            ),
            pytest.param(
                "first",
                "Hello Kim, welcome back.",
                None,
                None,
                "Hello Kim welcome back",
                {"text": "Hello KIM, welcome back.", "words": ["Hello", "[PERSON]", "welcome", "back"]},
                2,
                id="carried_change_of_letter_case_is_not_a_mask",
            ),
            pytest.param(
                "first",
                "One two three four five six, then 415, 555.",
                None,
                None,
                "one two three four five six then 415 555",
                {
                    "text": "One two three four five six, then [NUMBER].",
                    "words": ["[NUMBER]", "", "", "", "", "", "then", "[NUMBER]", ""],
                },
                2,
                id="copy_whose_scan_and_carried_masks_each_hide_what_the_other_shows_hides_both",
            ),
        ],
    )
    async def test_every_copy_shows_only_what_the_guardrail_allows(
        self,
        returns: Literal["first", "distinct"],
        text: str,
        polished: str | None,
        caption: str | None,
        spoken: str | None,
        expected: dict[str, object],
        scans: int,
    ):
        guardrail: Final = _PatternMask(returns)

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            self._response(text, polished, caption, spoken), guardrail
        )

        shown: Final = {
            "text": result.text,
            "polished_text": result.get("polished_text"),
            "segments": [segment["text"] for segment in result.get("segments") or ()],
            "words": [word["word"] for word in result.get("words") or ()],
        }
        assert {field: value for field, value in shown.items() if value} == expected
        assert len(guardrail.scans) == scans

    async def test_quotes_a_guardrail_wraps_its_reply_in_do_not_count_as_a_mask(self):
        """The quoted word is no mask, so the word list shows what its own scan put in its place"""

        class _Quoted(_PatternMask):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                replied: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
                return {"texts": [f'"{text}"' for text in replied.get("texts") or ()]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            self._response("Card.", None, None, "card"),
            _Quoted("first"),
        )

        assert result.text == '"Card."'
        assert [word["word"] for word in result.get("words") or ()] == ['"[CARD]"']

    async def test_a_copy_whose_own_scan_fails_is_emptied_and_the_scanned_transcript_is_still_returned(self):
        class _FailsAfterFirstScan(_PatternMask):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                if self.scans:
                    self.scans = (*self.scans, tuple(inputs["texts"]))
                    raise RuntimeError("guardrail upstream 503")
                return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)

        guardrail: Final = _FailsAfterFirstScan("first")

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            self._response(
                "this is Dana my code is one two three four five six thanks",
                "This is Dana. My code is 123-456. Thanks.",
                "This is Dana, my code is 123-456, thanks",
                None,
            ),
            guardrail,
        )

        assert result.text == "this is [PERSON] my code is [NUMBER] thanks"
        assert result.get("polished_text") == ""
        assert [segment["text"] for segment in result.get("segments") or ()] == [""]
        assert len(guardrail.scans) == 3

    @pytest.mark.parametrize(
        "refusal",
        [
            GuardrailRaisedException(guardrail_name="pattern_mask", message="blocked"),
            HTTPException(status_code=400, detail="blocked"),
        ],
        ids=["guardrail_raised", "http_400"],
    )
    async def test_a_copy_the_guardrail_refuses_on_its_own_scan_still_blocks_the_transcript(self, refusal: Exception):
        class _RefusesAfterFirstScan(_PatternMask):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                if self.scans:
                    raise refusal
                return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)

        with pytest.raises(type(refusal)):
            await OpenAIAudioTranscriptionHandler().process_output_response(
                self._response("My code is 123. 456. Thanks.", None, None, "my code is 123 456 thanks"),
                _RefusesAfterFirstScan("first"),
            )

    @pytest.mark.parametrize(
        ("text", "spoken", "first_reply", "own_reply", "words"),
        [
            pytest.param(
                "Dana told secret code abcdef thanks",
                "dana told secret code abcdef thanks",
                "[PERSON] told secret code ***def thanks",
                "dana told [HIDDEN] code abc*** thanks",
                ["[PERSON]", "told", "[HIDDEN]", "code", "", "thanks"],
                id="word_each_scan_hides_a_different_part_of_is_emptied",
            ),
            pytest.param(
                "Dana Alice. Paris; 123456789 Alice 123456789 phone",
                "dana Alice. Paris; 123456789 Alice 123456789 phone",
                "Dana [PERSON]. Paris; 123456789 [PERSON] 123456789 phone",
                "dana Alice Paris  Alice  phone",
                ["dana", "", "", "", "[PERSON]", "", "phone"],
                id="word_the_first_scan_hid_is_not_shown_where_the_own_scan_moved_it",
            ),
        ],
    )
    async def test_a_copy_whose_scans_disagree_shows_no_word_either_scan_hid(
        self, text: str, spoken: str, first_reply: str, own_reply: str, words: list[str]
    ):
        class _Scripted(CustomGuardrail):
            def __init__(self) -> None:
                super().__init__(guardrail_name="scripted")
                self.replies: Final = iter((first_reply, own_reply))

            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                return {"texts": [next(self.replies)]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            TestCopiesTheGuardrailReturnedNothingFor._response(text, None, None, spoken), _Scripted()
        )

        assert result.text == first_reply
        assert [word["word"] for word in result.get("words") or ()] == words

    async def test_a_note_beside_the_reply_to_a_scan_of_one_copy_does_not_empty_that_copy(self):
        class _AddsNote(_PatternMask):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: LiteLLMLoggingObj | None = None,
            ) -> GenericGuardrailAPIInputs:
                replied: Final = await super().apply_guardrail(inputs, request_data, input_type, logging_obj)
                return {"texts": [*(replied.get("texts") or ()), "scan summary: 1 entity"]}

        result: Final = await OpenAIAudioTranscriptionHandler().process_output_response(
            self._response(
                "this is Dana my code is 123-456 thanks",
                "This is Dana. My code is 123-456. Thanks.",
                "This is Dana, my code is 123-456, thanks",
                None,
            ),
            _AddsNote("first"),
        )

        assert result.text == "this is [PERSON] my code is [NUMBER] thanks"
        assert [segment["text"] for segment in result.get("segments") or ()] == [
            "This is [PERSON], my code is [NUMBER], thanks"
        ]


class TestContentModerationScenario:
    """Test real-world scenario: Content moderation on transcriptions"""

    @pytest.mark.asyncio
    async def test_profanity_filtering(self):
        """Test filtering profanity from transcriptions"""

        class ProfanityFilterGuardrail(CustomGuardrail):
            """Mock profanity filter guardrail"""

            async def apply_guardrail(self, inputs: dict, request_data: dict, input_type: str, **kwargs) -> dict:
                # Simple mock: replace common profanity
                bad_words = ["badword1", "badword2", "inappropriate"]
                texts = inputs.get("texts", [])
                filtered_texts = []
                for text in texts:
                    filtered = text
                    for word in bad_words:
                        filtered = filtered.replace(word, "[FILTERED]")
                    filtered_texts.append(filtered)
                return {"texts": filtered_texts}

        handler = OpenAIAudioTranscriptionHandler()
        guardrail = ProfanityFilterGuardrail(guardrail_name="content_filter")

        response = TranscriptionResponse(text="This contains badword1 and inappropriate content with badword2")

        result = await handler.process_output_response(response, guardrail)

        # Verify profanity was filtered
        assert "badword1" not in result.text
        assert "badword2" not in result.text
        assert "inappropriate" not in result.text
        assert result.text.count("[FILTERED]") == 3


class TestMultilingualTranscription:
    """Test scenarios with different languages"""

    @pytest.mark.asyncio
    async def test_transcription_preserves_language_info(self):
        """Test that language metadata is preserved when applying guardrails"""
        handler = OpenAIAudioTranscriptionHandler()
        guardrail = MockGuardrail(guardrail_name="test")

        response = TranscriptionResponse(text="Bonjour le monde")
        response.language = "fr"

        result = await handler.process_output_response(response, guardrail)

        # Text should be guardrailed
        assert result.text == "Bonjour le monde [GUARDRAILED]"
        # Language metadata should be preserved
        assert result.language == "fr"
