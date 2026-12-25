import asyncio
import base64
import json
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from fastapi import Request, Response
from starlette.types import Message
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import vertex_proxy_route
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_ai_live_passthrough_logging_handler import (
    FORWARDED_LIVE_AUDIO_KWARG,
    SESSION_FIXED_MARGIN_BILLED_KWARG,
    LIVE_TRANSCRIPTION_AUDIO_SECONDS_KEY,
    LIVE_TRANSCRIPTION_UNAVAILABLE_REASON_KEY,
    LIVE_TRANSCRIPTION_USAGE_STATUS_KEY,
    NO_FORWARDED_LIVE_AUDIO,
    ForwardedLiveAudio,
    MeasuredLiveAudio,
    UnmeasurableLiveAudio,
    VertexAILivePassthroughLoggingHandler,
    live_audio_of_client_frame,
)
from litellm.proxy.pass_through_endpoints.success_handler import PassThroughEndpointLogging
from litellm.types.utils import (
    CostBreakdown,
    LlmProviders,
    ModelResponse,
    StandardLoggingPayload,
    Usage,
)


class _LiveTurn(TypedDict):
    prompt: ReadOnly[tuple[int, int]]
    candidates: ReadOnly[tuple[int, int]]
    candidate_audio_token_count_missing: NotRequired[ReadOnly[bool]]


class TestVertexAILivePassthroughLoggingHandler:
    """Test the Vertex AI Live Passthrough Logging Handler"""

    @pytest.fixture
    def handler(self):
        """Create a handler instance for testing"""
        return VertexAILivePassthroughLoggingHandler()

    @pytest.fixture
    def mock_logging_obj(self):
        """Create a mock logging object"""
        mock = MagicMock(spec=LiteLLMLoggingObj)
        mock.model_call_details = {}
        mock.response_cost_calculator.return_value = None
        return mock

    @pytest.fixture
    def sample_websocket_messages(self):
        """Sample WebSocket messages for testing"""
        return [
            {
                "type": "session.created",
                "session": {"id": "test-session-123"},
                "timestamp": "2024-01-01T00:00:00Z",
            },
            {
                "type": "response.create",
                "event_id": "event-123",
                "response": {"text": "Hello, how can I help you?"},
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 25,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 15}],
                },
            },
            {
                "type": "response.done",
                "event_id": "event-123",
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 13,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 5}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 8}],
                },
            },
        ]

    def test_llm_provider_name_property(self, handler):
        """Test that llm_provider_name returns the correct provider"""
        assert handler.llm_provider_name == LlmProviders.VERTEX_AI

    def test_get_provider_config(self, handler):
        """Test that get_provider_config returns a valid config"""
        config = handler.get_provider_config("gemini-1.5-pro")
        assert config is not None

        assert hasattr(config, "get_supported_openai_params")
        assert hasattr(config, "map_openai_params")

    def test_extract_usage_metadata_single_message(self, handler):
        """Test usage metadata extraction from a single message"""
        messages = [
            {
                "type": "response.create",
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 25,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 15}],
                },
            }
        ]

        result = handler._extract_usage_metadata_from_websocket_messages(messages)

        assert result is not None
        assert result["promptTokenCount"] == 10
        assert result["candidatesTokenCount"] == 15
        assert result["totalTokenCount"] == 25
        assert len(result["promptTokensDetails"]) == 1
        assert len(result["candidatesTokensDetails"]) == 1

    def test_extract_usage_metadata_multiple_messages(self, handler):
        """Test usage metadata aggregation from multiple messages"""
        messages = [
            {
                "type": "response.create",
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 15,
                    "totalTokenCount": 25,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 15}],
                },
            },
            {
                "type": "response.done",
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 8,
                    "totalTokenCount": 13,
                    "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 5}],
                    "candidatesTokensDetails": [{"modality": "TEXT", "tokenCount": 8}],
                },
            },
        ]

        result = handler._extract_usage_metadata_from_websocket_messages(messages)

        assert result is not None
        assert result["promptTokenCount"] == 15
        assert result["candidatesTokenCount"] == 23
        assert result["totalTokenCount"] == 38
        assert len(result["promptTokensDetails"]) == 1
        assert result["promptTokensDetails"][0]["tokenCount"] == 15
        assert len(result["candidatesTokensDetails"]) == 1
        assert result["candidatesTokensDetails"][0]["tokenCount"] == 23

    def test_extract_usage_metadata_no_usage(self, handler):
        """Test handling of messages without usage metadata"""
        messages = [
            {"type": "session.created", "session": {"id": "test"}},
            {"type": "response.create", "response": {"text": "Hello"}},
        ]

        result = handler._extract_usage_metadata_from_websocket_messages(messages)
        assert result is None

    def test_extract_usage_metadata_empty_list(self, handler):
        """Test handling of empty message list"""
        result = handler._extract_usage_metadata_from_websocket_messages([])
        assert result is None

    def test_extract_usage_metadata_mixed_modalities(self, handler):
        """Test usage metadata extraction with mixed modalities"""
        messages = [
            {
                "type": "response.create",
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 30,
                    "totalTokenCount": 50,
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 10},
                        {"modality": "AUDIO", "tokenCount": 10},
                    ],
                    "candidatesTokensDetails": [
                        {"modality": "TEXT", "tokenCount": 20},
                        {"modality": "AUDIO", "tokenCount": 10},
                    ],
                },
            }
        ]

        result = handler._extract_usage_metadata_from_websocket_messages(messages)

        assert result is not None
        assert result["promptTokenCount"] == 20
        assert result["candidatesTokenCount"] == 30
        assert len(result["promptTokensDetails"]) == 2
        assert len(result["candidatesTokensDetails"]) == 2

        text_prompt = next(d for d in result["promptTokensDetails"] if d["modality"] == "TEXT")
        audio_prompt = next(d for d in result["promptTokensDetails"] if d["modality"] == "AUDIO")
        assert text_prompt["tokenCount"] == 10
        assert audio_prompt["tokenCount"] == 10

    def test_usage_carries_every_modality(self, handler):
        """Regression: the Usage object reported only TEXT, so audio and image billed as nothing.

        prompt_tokens must be the full count and the details must name each modality,
        because the cost calculator prices audio and image from *_tokens_details.
        """
        usage_metadata = {
            "promptTokenCount": 1300,
            "candidatesTokenCount": 124,
            "totalTokenCount": 1424,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 13},
                {"modality": "AUDIO", "tokenCount": 127},
                {"modality": "IMAGE", "tokenCount": 1160},
            ],
            "candidatesTokensDetails": [
                {"modality": "TEXT", "tokenCount": 29},
                {"modality": "AUDIO", "tokenCount": 95},
            ],
        }

        usage = handler._create_usage_object_from_metadata(usage_metadata=usage_metadata, model="gemini-live-2.5-flash")

        assert usage.prompt_tokens == 1300, "the full prompt count must survive, not just its text share"
        assert usage.completion_tokens == 124
        assert usage.prompt_tokens_details.text_tokens == 13
        assert usage.prompt_tokens_details.audio_tokens == 127
        assert usage.prompt_tokens_details.image_tokens == 1160
        assert usage.completion_tokens_details.text_tokens == 29
        assert usage.completion_tokens_details.audio_tokens == 95

    def test_usage_sums_repeated_modality_entries(self, handler):
        """A modality can appear more than once across aggregated turns; sum, don't overwrite."""
        usage = handler._create_usage_object_from_metadata(
            usage_metadata={
                "promptTokenCount": 40,
                "candidatesTokenCount": 0,
                "promptTokensDetails": [
                    {"modality": "IMAGE", "tokenCount": 10},
                    {"modality": "IMAGE", "tokenCount": 25},
                    {"modality": "TEXT", "tokenCount": 5},
                ],
            },
            model="gemini-live-2.5-flash",
        )
        assert usage.prompt_tokens_details.image_tokens == 35
        assert usage.prompt_tokens_details.text_tokens == 5

    NATIVE_AUDIO_MODEL = "gemini-live-2.5-flash-preview-native-audio-09-2025"

    AUDIO_SESSION: tuple[_LiveTurn, ...] = (
        {"prompt": (14, 122), "candidates": (8, 20)},
        {"prompt": (21, 182), "candidates": (5, 50)},
        {"prompt": (24, 203), "candidates": (13, 27)},
        {"prompt": (24, 203), "candidates": (0, 3), "candidate_audio_token_count_missing": True},
    )

    @staticmethod
    def _live_messages(turns: Sequence[_LiveTurn]) -> list[dict[str, object]]:
        """Wrap (text, audio) prompt/candidate pairs as the server messages a Live session emits."""
        return [{"type": "session.created", "session": {"id": "s"}}] + [
            {
                "type": "response.done",
                "usageMetadata": {
                    "promptTokenCount": sum(turn["prompt"]),
                    "candidatesTokenCount": sum(turn["candidates"]),
                    "totalTokenCount": sum(turn["prompt"]) + sum(turn["candidates"]),
                    "promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": turn["prompt"][0]},
                        {"modality": "AUDIO", "tokenCount": turn["prompt"][1]},
                    ],
                    "candidatesTokensDetails": (
                        [{"modality": "AUDIO"}]
                        if turn.get("candidate_audio_token_count_missing")
                        else [
                            {"modality": "TEXT", "tokenCount": turn["candidates"][0]},
                            {"modality": "AUDIO", "tokenCount": turn["candidates"][1]},
                        ]
                    ),
                },
            }
            for turn in turns
        ]

    @staticmethod
    def _session_usage(
        handler: VertexAILivePassthroughLoggingHandler,
        mock_logging_obj: MagicMock,
        messages: list[dict[str, object]],
        model: str,
    ) -> Usage:
        result = handler.vertex_ai_live_passthrough_handler(
            websocket_messages=messages,
            logging_obj=mock_logging_obj,
            url_route="/vertex_ai/live",
            start_time=datetime(2025, 1, 1),
            end_time=datetime(2025, 1, 1),
            request_body={},
            model=model,
        )
        assert result["result"] is not None, "the handler must produce a usage-bearing response to bill"
        return result["result"].usage

    @classmethod
    def _session_cost(
        cls,
        handler: VertexAILivePassthroughLoggingHandler,
        mock_logging_obj: MagicMock,
        messages: list[dict[str, object]],
        model: str,
    ) -> float:
        from litellm.cost.entry import completion_cost
        from litellm.types.utils import ModelResponse

        usage = cls._session_usage(handler, mock_logging_obj, messages, model)
        return completion_cost(
            completion_response=ModelResponse(
                id="x", object="chat.completion", created=0, model=model, usage=usage, choices=[]
            ),
            model=f"vertex_ai/{model}",
            custom_llm_provider="vertex_ai",
            call_type="acompletion",
        )

    @classmethod
    def _expected_session_cost(cls, turns: Sequence[_LiveTurn]) -> float:
        from litellm.utils import get_model_info

        info = get_model_info(model=cls.NATIVE_AUDIO_MODEL, custom_llm_provider="vertex_ai")
        return (
            sum(turn["prompt"][0] for turn in turns) * info["input_cost_per_token"]
            + sum(turn["prompt"][1] for turn in turns) * info["input_cost_per_audio_token"]
            + sum(turn["candidates"][0] for turn in turns) * info["output_cost_per_token"]
            + sum(turn["candidates"][1] for turn in turns) * info["output_cost_per_audio_token"]
        )

    def test_every_turn_of_a_session_is_billed(self, handler, mock_logging_obj):
        """Google charges per turn for the whole context window, so every turn adds to the bill.

        Billing one snapshot instead gives away all the other turns: on this session the
        largest single turn is well under the session total, and its share of the audio is
        priced 6x the text rate, so the gap is money rather than rounding.
        """
        turns = self.AUDIO_SESSION[:3]
        cost = self._session_cost(handler, mock_logging_obj, self._live_messages(turns), self.NATIVE_AUDIO_MODEL)

        assert cost == pytest.approx(self._expected_session_cost(turns), rel=1e-9)
        widest_single_turn = max(self._expected_session_cost([turn]) for turn in turns)
        assert cost > widest_single_turn, "billing one snapshot drops every other turn of the session"

    def test_audio_named_without_a_token_count_bills_at_the_audio_rate(self, handler, mock_logging_obj):
        """Live can name the modality carrying the rest of a turn and omit its tokenCount.

        Reading the absent key as zero left those tokens inside candidatesTokenCount but outside
        the breakdown, so the calculator charged real speech at the text output rate. At this
        entry's rates the last turn's 3 audio tokens are $0.0000360 rather than $0.0000060.
        """
        turns = self.AUDIO_SESSION
        usage = self._session_usage(handler, mock_logging_obj, self._live_messages(turns), self.NATIVE_AUDIO_MODEL)

        assert usage.completion_tokens_details.audio_tokens == 100, "the unpriced entry takes the turn's residual"
        assert usage.completion_tokens_details.text_tokens == 26
        assert usage.completion_tokens == 126

        cost = self._session_cost(handler, mock_logging_obj, self._live_messages(turns), self.NATIVE_AUDIO_MODEL)
        assert cost == pytest.approx(self._expected_session_cost(turns), rel=1e-9)

    TOOL_USE_PER_TURN = (100, 250, 400)

    def _grounded_messages(self):
        """The three-turn session again, with each turn's own toolUsePromptTokenCount attached."""
        messages = self._live_messages(self.AUDIO_SESSION[:3])
        head, turns = messages[0], messages[1:]
        return [head] + [
            {**message, "usageMetadata": {**message["usageMetadata"], "toolUsePromptTokenCount": tool_use}}
            for message, tool_use in zip(turns, self.TOOL_USE_PER_TURN)
        ]

    def test_server_side_tool_use_prompt_tokens_are_summed_over_the_session(self, handler, mock_logging_obj):
        """toolUsePromptTokenCount rode the unknown-key pass-through, so it took the first turn only.

        Every other total beside it is summed across the session, and the first turn is the
        smallest number in the series, so a grounded session logged far fewer tool-use tokens
        than it used. This session's turns are deliberately distinct, so 750 can only come from
        summing: first-turn selection gives 100, last-turn or max gives 400.
        """
        grounded = self._grounded_messages()

        usage = self._session_usage(handler, mock_logging_obj, grounded, self.NATIVE_AUDIO_MODEL)
        assert usage.prompt_tokens_details.tool_use_tokens == sum(self.TOOL_USE_PER_TURN)

    @staticmethod
    def _grounding_frame(metadata: dict[str, object]) -> dict[str, object]:
        """One server frame carrying grounding metadata, the way Live reports it."""
        return {"type": "response.done", "serverContent": {"groundingMetadata": metadata}}

    def test_web_grounding_is_counted_so_it_can_be_billed(self, handler, mock_logging_obj):
        """Live reports grounding in the server frames and never in usageMetadata.

        Nothing read those frames, so web_search_requests stayed unset and the cost path's only
        trigger for the per-query grounding charge never fired. Google bills a grounded Live
        prompt on top of its tokens, so the whole fee was missing from the bill.
        """
        messages = [
            self._grounding_frame(
                {
                    "webSearchQueries": ["who won the 2026 world cup final"],
                    "groundingChunks": [{"web": {"uri": "https://example.com"}}],
                }
            ),
            *self._live_messages(self.AUDIO_SESSION[:1]),
        ]

        usage = self._session_usage(handler, mock_logging_obj, messages, self.NATIVE_AUDIO_MODEL)

        assert usage.prompt_tokens_details.web_search_requests == 1, "a grounded turn must report its query"
        assert getattr(usage.prompt_tokens_details, "google_maps_grounding_requests", None) is None

    def test_maps_grounding_is_counted_under_its_own_sku(self, handler, mock_logging_obj):
        """Maps grounding is a separate SKU from web search, so it needs its own counter.

        A maps-only turn carries grounding chunks but no webSearchQueries, so counting queries
        alone would report nothing and bill nothing.
        """
        messages = [
            self._grounding_frame({"groundingChunks": [{"maps": {"placeId": "abc123"}}]}),
            *self._live_messages(self.AUDIO_SESSION[:1]),
        ]

        usage = self._session_usage(handler, mock_logging_obj, messages, self.NATIVE_AUDIO_MODEL)

        assert usage.prompt_tokens_details.google_maps_grounding_requests == 1
        assert getattr(usage.prompt_tokens_details, "web_search_requests", None) is None

    def test_an_ungrounded_session_reports_no_grounding(self, handler, mock_logging_obj):
        """The counters must stay absent when no tool ran, or every session pays a grounding fee."""
        usage = self._session_usage(
            handler, mock_logging_obj, self._live_messages(self.AUDIO_SESSION[:1]), self.NATIVE_AUDIO_MODEL
        )

        assert getattr(usage.prompt_tokens_details, "web_search_requests", None) is None
        assert getattr(usage.prompt_tokens_details, "google_maps_grounding_requests", None) is None

    def test_grounding_adds_its_query_fee_to_the_session_bill(self, handler, mock_logging_obj):
        """The counter only matters if it reaches the bill, so assert against the cost, not the field.

        Same tokens either way: the difference between the two sessions is the grounding fee alone.
        """
        turns = self.AUDIO_SESSION[:1]
        plain = self._session_cost(handler, mock_logging_obj, self._live_messages(turns), self.NATIVE_AUDIO_MODEL)
        grounded = self._session_cost(
            handler,
            mock_logging_obj,
            [self._grounding_frame({"webSearchQueries": ["q"]}), *self._live_messages(turns)],
            self.NATIVE_AUDIO_MODEL,
        )

        assert grounded > plain, "a grounded session must cost more than the same tokens ungrounded"

    def _priced_logging_obj(self) -> LiteLLMLoggingObj:
        """A real logging object, since the session's price is handed to it turn by turn."""
        logging_obj = LiteLLMLoggingObj(
            model=self.NATIVE_AUDIO_MODEL,
            messages=[],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime(2025, 1, 1),
            litellm_call_id="live-session",
            function_id="live",
        )
        logging_obj.update_environment_variables(
            model=self.NATIVE_AUDIO_MODEL,
            user="u",
            optional_params={},
            litellm_params={},
            call_type="pass_through_endpoint",
        )
        logging_obj.model_call_details["custom_llm_provider"] = "vertex_ai"
        return logging_obj

    def _billed_session(
        self,
        handler: VertexAILivePassthroughLoggingHandler,
        messages: list[dict[str, object]],
        fixed_margin_billed: bool = False,
    ) -> tuple[float, CostBreakdown]:
        logging_obj = self._priced_logging_obj()
        result = handler.vertex_ai_live_passthrough_handler(
            websocket_messages=messages,
            logging_obj=logging_obj,
            url_route="/vertex_ai/live",
            start_time=datetime(2025, 1, 1),
            end_time=datetime(2025, 1, 1),
            request_body={},
            model=self.NATIVE_AUDIO_MODEL,
            custom_llm_provider="vertex_ai",
            **{SESSION_FIXED_MARGIN_BILLED_KWARG: fixed_margin_billed},
        )
        assert result["result"] is not None, "the handler must produce a usage-bearing response to bill"
        assert logging_obj.cost_breakdown is not None, "the session's price must reach the logging object"
        return result["result"]._hidden_params["response_cost"], logging_obj.cost_breakdown

    def test_each_grounded_turn_pays_its_own_query_fee(self, handler):
        """Google charges the grounding fee per grounded prompt, not per session.

        Summing the session into one usage collapsed two grounded turns into one query, so the
        second question was answered for free. The bill now grows by one fee per grounded turn.
        """
        head, turn = self._live_messages(self.AUDIO_SESSION[:1])
        grounding = self._grounding_frame({"webSearchQueries": ["q"]})

        plain_cost, _ = self._billed_session(handler, [head, turn, turn])
        one_cost, one_breakdown = self._billed_session(handler, [head, grounding, turn, turn])
        two_cost, two_breakdown = self._billed_session(handler, [head, grounding, turn, grounding, turn])

        fee = one_cost - plain_cost
        assert fee > 0, "a grounded turn must cost more than the same tokens ungrounded"
        assert two_cost - plain_cost == pytest.approx(2 * fee), "two grounded turns must pay the fee twice"
        assert two_breakdown["total_cost"] == pytest.approx(two_cost)
        assert two_breakdown["tool_usage_cost"] == pytest.approx(2 * one_breakdown["tool_usage_cost"])

    def test_a_query_repeated_across_turns_is_reported_once_per_turn(self, handler):
        """The reported query count must agree with the bill, which charges every grounded turn.

        The session usage collapsed duplicate query strings across turns while the price was
        per turn, so two turns asking the same question paid two fees yet reported one query.
        Duplicates within one turn still collapse, since that turn ran one search.
        """
        head, turn = self._live_messages(self.AUDIO_SESSION[:1])
        grounding = self._grounding_frame({"webSearchQueries": ["q"]})
        logging_obj = self._priced_logging_obj()

        result = handler.vertex_ai_live_passthrough_handler(
            websocket_messages=[head, grounding, turn, grounding, turn],
            logging_obj=logging_obj,
            url_route="/vertex_ai/live",
            start_time=datetime.now(),
            end_time=datetime.now(),
            request_body={},
            model=self.NATIVE_AUDIO_MODEL,
            custom_llm_provider="vertex_ai",
        )
        _, one_breakdown = self._billed_session(handler, [head, grounding, turn])
        repeated_within_turn = handler._session_usage(
            [head, self._grounding_frame({"webSearchQueries": ["q", "q"]}), turn], self.NATIVE_AUDIO_MODEL
        )

        assert result["result"].usage.prompt_tokens_details.web_search_requests == 2
        assert logging_obj.cost_breakdown["tool_usage_cost"] == pytest.approx(2 * one_breakdown["tool_usage_cost"])
        assert repeated_within_turn.prompt_tokens_details.web_search_requests == 1

    def test_the_fixed_cost_margin_is_charged_once_per_session(self, handler):
        """A fixed cost margin is a flat per-request fee, and a Live session is one spend row.

        Pricing each turn on its own applied the fixed margin per turn, so a two-turn session paid it
        twice. The session now carries the fixed margin once no matter how many turns it billed.
        """
        head, turn = self._live_messages(self.AUDIO_SESSION[:1])
        grounding = self._grounding_frame({"webSearchQueries": ["q"]})
        messages = [head, grounding, turn, grounding, turn]

        plain_cost, _ = self._billed_session(handler, messages)

        fixed_amount = 0.01
        with patch.object(litellm, "cost_margin_config", {"vertex_ai": {"fixed_amount": fixed_amount}}):
            margined_cost, breakdown = self._billed_session(handler, messages)

        assert margined_cost - plain_cost == pytest.approx(fixed_amount), (
            "a two-turn session must add the fixed margin once, not once per billed turn"
        )
        assert breakdown["margin_fixed_amount"] == pytest.approx(fixed_amount)
        assert breakdown["margin_total_amount"] == pytest.approx(fixed_amount)

    def test_a_session_billed_one_row_per_turn_still_pays_the_fixed_margin_once(self, handler):
        """Each Live turn now reaches spend on its own row as its usage arrives, so the session's rows have to add
        up to the bill its single row used to carry. The first row pays the flat fixed margin and the later rows
        of the same session do not.
        """
        head, turn = self._live_messages(self.AUDIO_SESSION[:1])
        grounding = self._grounding_frame({"webSearchQueries": ["q"]})

        fixed_amount = 0.01
        with patch.object(litellm, "cost_margin_config", {"vertex_ai": {"fixed_amount": fixed_amount}}):
            session_cost, _ = self._billed_session(handler, [head, grounding, turn, grounding, turn])
            first_cost, _ = self._billed_session(handler, [head, grounding, turn])
            later_cost, later_breakdown = self._billed_session(handler, [grounding, turn], fixed_margin_billed=True)
        plain_later_cost, _ = self._billed_session(handler, [grounding, turn], fixed_margin_billed=True)

        assert first_cost + later_cost == pytest.approx(session_cost)
        assert later_cost == pytest.approx(plain_later_cost)
        assert later_breakdown["margin_fixed_amount"] == 0.0
        assert later_breakdown["total_cost"] == pytest.approx(later_cost)

    def test_reporting_tool_use_tokens_does_not_move_the_bill(self, handler, mock_logging_obj):
        """Deliberate boundary: these tokens are reported here, and priced nowhere.

        generic_cost_per_token reads the input bill out of prompt_tokens_details, and falls
        back to prompt_tokens only when the details carry no text or a cache hit overlaps them,
        so adding tool-use tokens to prompt_tokens is worth nothing on an ordinary Live turn and
        over-charges against the cache-overlap correction when it is not. Pricing them belongs
        in the shared input-cost path, beside the modality terms that already read the details.
        """
        turns = self.AUDIO_SESSION[:3]
        plain_cost = self._session_cost(handler, mock_logging_obj, self._live_messages(turns), self.NATIVE_AUDIO_MODEL)
        grounded_cost = self._session_cost(
            handler, mock_logging_obj, self._grounded_messages(), self.NATIVE_AUDIO_MODEL
        )

        assert plain_cost == pytest.approx(self._expected_session_cost(turns), rel=1e-9)
        assert grounded_cost == pytest.approx(plain_cost, rel=1e-9), "reporting tool use must not move the bill"

    def test_a_malformed_details_entry_does_not_cost_the_whole_session(self, handler, mock_logging_obj):
        """A ``*TokensDetails`` value that is not a list of objects must not take the session down.

        The handler's only error path returns no result at all, so one odd frame used to throw
        while reading it and the whole session billed nothing. The good turns still bill.
        """
        turns = self.AUDIO_SESSION[:3]
        messages = self._live_messages(turns)
        mangled = [dict(message) for message in messages]
        mangled[1]["usageMetadata"] = {**mangled[1]["usageMetadata"], "promptTokensDetails": "TEXT"}

        usage = self._session_usage(handler, mock_logging_obj, mangled, self.NATIVE_AUDIO_MODEL)

        surviving = turns[1:]
        assert usage.prompt_tokens_details.audio_tokens == sum(turn["prompt"][1] for turn in surviving)
        assert usage.prompt_tokens_details.text_tokens == sum(turn["prompt"][0] for turn in surviving)
        assert usage.prompt_tokens == sum(sum(turn["prompt"]) for turn in turns), "the totals still cover every turn"

        direct = handler._create_usage_object_from_metadata(
            usage_metadata={
                "promptTokenCount": 40,
                "candidatesTokenCount": 12,
                "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 40}, "AUDIO"],
                "candidatesTokensDetails": {"modality": "TEXT", "tokenCount": 12},
            },
            model=self.NATIVE_AUDIO_MODEL,
        )
        assert direct.prompt_tokens_details.audio_tokens == 40, "the well-formed entry beside a bad one still counts"
        assert direct.completion_tokens == 12

    @pytest.mark.parametrize(
        "label,prompt_details,candidate_details",
        [
            ("text only", [("TEXT", 6)], [("TEXT", 2)]),
            ("audio in", [("TEXT", 13), ("AUDIO", 127)], [("TEXT", 18)]),
            ("image in", [("TEXT", 10), ("IMAGE", 258)], [("TEXT", 24)]),
            ("frames in", [("TEXT", 11), ("IMAGE", 1032)], [("TEXT", 26)]),
            ("audio both ways", [("TEXT", 13), ("AUDIO", 127)], [("TEXT", 29), ("AUDIO", 95)]),
        ],
    )
    def test_live_session_bills_each_modality_at_its_own_rate(self, handler, label, prompt_details, candidate_details):
        """Every payload here is a real Vertex Live session's usageMetadata.

        Before the fix these billed the text share only, from 1x (text) to 55x under.
        The expected amount is derived from the entry's own rates rather than hardcoded,
        so this stays correct as prices move, and it is asserted exactly, so dropping a
        modality and double-charging one both fail.
        """
        from litellm.cost.entry import completion_cost
        from litellm.types.utils import ModelResponse
        from litellm.utils import get_model_info

        model = self.NATIVE_AUDIO_MODEL
        info = get_model_info(model=model, custom_llm_provider="vertex_ai")

        text_in = info["input_cost_per_token"]
        audio_in = info.get("input_cost_per_audio_token") or text_in
        image_in = info.get("input_cost_per_image_token") or text_in
        text_out = info["output_cost_per_token"]
        audio_out = info.get("output_cost_per_audio_token") or text_out
        rate_in = {"TEXT": text_in, "AUDIO": audio_in, "IMAGE": image_in}
        rate_out = {"TEXT": text_out, "AUDIO": audio_out}

        expected = sum(c * rate_in[m] for m, c in prompt_details) + sum(c * rate_out[m] for m, c in candidate_details)

        usage = handler._create_usage_object_from_metadata(
            usage_metadata={
                "promptTokenCount": sum(c for _, c in prompt_details),
                "candidatesTokenCount": sum(c for _, c in candidate_details),
                "promptTokensDetails": [{"modality": m, "tokenCount": c} for m, c in prompt_details],
                "candidatesTokensDetails": [{"modality": m, "tokenCount": c} for m, c in candidate_details],
            },
            model=model,
        )

        cost = completion_cost(
            completion_response=ModelResponse(
                id="x", object="chat.completion", created=0, model=model, usage=usage, choices=[]
            ),
            model=f"vertex_ai/{model}",
            custom_llm_provider="vertex_ai",
            call_type="acompletion",
        )

        assert cost == pytest.approx(expected, rel=1e-9), label

        text_only = (
            sum(c for m, c in prompt_details if m == "TEXT") * text_in
            + sum(c for m, c in candidate_details if m == "TEXT") * text_out
        )
        if any(m != "TEXT" for m, _ in prompt_details + candidate_details) and audio_in != text_in:
            assert cost > text_only, f"{label}: non-text modalities must add cost"

    def test_vertex_ai_live_passthrough_handler_integration(
        self, handler, mock_logging_obj, sample_websocket_messages
    ):
        """Test the main passthrough handler method"""
        url_route = "/vertex_ai/live"
        start_time = datetime.now()
        end_time = datetime.now()
        request_body = {"messages": [{"role": "user", "content": "Hello"}]}

        result = handler.vertex_ai_live_passthrough_handler(
            websocket_messages=sample_websocket_messages,
            logging_obj=mock_logging_obj,
            url_route=url_route,
            start_time=start_time,
            end_time=end_time,
            request_body=request_body,
        )

        assert "result" in result
        assert "kwargs" in result

        # Check that the result contains expected fields
        result_data = result["result"]
        assert "model" in result_data
        assert "usage" in result_data
        assert "choices" in result_data

        # Check usage data
        usage = result_data["usage"]
        assert "prompt_tokens" in usage
        assert "completion_tokens" in usage
        assert "total_tokens" in usage

    def test_vertex_ai_live_passthrough_handler_no_usage(
        self, handler, mock_logging_obj
    ):
        """Test handler with messages that don't contain usage metadata"""
        messages = [
            {"type": "session.created", "session": {"id": "test"}},
            {"type": "response.create", "response": {"text": "Hello"}},
        ]

        url_route = "/vertex_ai/live"
        start_time = datetime.now()
        end_time = datetime.now()
        request_body = {"messages": [{"role": "user", "content": "Hello"}]}

        result = handler.vertex_ai_live_passthrough_handler(
            websocket_messages=messages,
            logging_obj=mock_logging_obj,
            url_route=url_route,
            start_time=start_time,
            end_time=end_time,
            request_body=request_body,
        )

        assert "result" in result
        assert "kwargs" in result

        # Should still return a valid result even without usage data
        result_data = result["result"]
        # When no usage metadata is found, result_data will be None
        assert result_data is None


class TestVertexAILivePassthroughIntegration:
    """Integration tests for Vertex AI Live passthrough functionality"""

    @pytest.fixture
    def mock_logging_obj(self):
        """Create a mock logging object"""
        mock = MagicMock(spec=LiteLLMLoggingObj)
        mock.model_call_details = {}
        mock.response_cost_calculator.return_value = None
        return mock

    def test_vertex_ai_live_route_detection(self):
        """Test that the route detection works correctly"""

        handler = PassThroughEndpointLogging()

        assert handler.is_vertex_ai_live_route("/vertex_ai/live") == True
        assert handler.is_vertex_ai_live_route("/vertex_ai/live/") == True
        assert handler.is_vertex_ai_live_route("/vertex_ai/live/stream") == True

        assert handler.is_vertex_ai_live_route("/vertex_ai") == False
        assert handler.is_vertex_ai_live_route("/vertex_ai/discovery") == False
        assert handler.is_vertex_ai_live_route("/openai/chat/completions") == False

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.vertex_ai_live_passthrough_logging_handler.VertexAILivePassthroughLoggingHandler"
    )
    @pytest.mark.asyncio
    async def test_success_handler_vertex_ai_live_integration(
        self, mock_handler_class, mock_logging_obj
    ):
        """Test the success handler integration with Vertex AI Live"""

        # Mock the handler
        mock_handler = MagicMock()
        mock_handler.vertex_ai_live_passthrough_handler.return_value = {
            "result": {"model": "gemini-1.5-pro", "usage": {"total_tokens": 100}},
            "kwargs": {"test": "value"},
        }
        mock_handler_class.return_value = mock_handler

        # Create success handler
        success_handler = PassThroughEndpointLogging()

        # Mock the route check
        success_handler.is_vertex_ai_live_route = MagicMock(return_value=True)

        # Test data
        response_body = [{"type": "response.create", "response": {"text": "Hello"}}]
        url_route = "/vertex_ai/live"
        start_time = datetime.now()
        end_time = datetime.now()
        request_body = {"messages": [{"role": "user", "content": "Hello"}]}

        # Call the method
        result = await success_handler.pass_through_async_success_handler(
            httpx_response=MagicMock(),
            response_body=response_body,
            logging_obj=mock_logging_obj,
            url_route=url_route,
            result="test",
            start_time=start_time,
            end_time=end_time,
            cache_hit=False,
            request_body=request_body,
            passthrough_logging_payload=MagicMock(),
        )

        # Verify the handler was called
        mock_handler.vertex_ai_live_passthrough_handler.assert_called_once()

        # The method returns None (it doesn't return anything), so just verify it completed without error
        assert result is None


class TestVertexAILivePassthroughErrorHandling:
    """Test error handling in Vertex AI Live passthrough"""

    @pytest.fixture
    def mock_logging_obj(self):
        """Create a mock logging object"""
        mock = MagicMock(spec=LiteLLMLoggingObj)
        mock.model_call_details = {}
        mock.response_cost_calculator.return_value = None
        return mock

    def test_invalid_websocket_messages_format(self):
        """Test handling of invalid WebSocket message formats"""
        handler = VertexAILivePassthroughLoggingHandler()

        invalid_messages = [
            {"type": "invalid", "data": "not a proper message"},
            "not a dict at all",
            None,
        ]

        result = handler._extract_usage_metadata_from_websocket_messages(invalid_messages)
        assert result is None

    def test_missing_usage_metadata(self):
        """Test handling of messages with missing usage metadata"""
        handler = VertexAILivePassthroughLoggingHandler()

        messages = [
            {"type": "response.create", "response": {"text": "Hello"}},
            {"type": "response.done", "response": {"text": "Done"}},
        ]

        result = handler._extract_usage_metadata_from_websocket_messages(messages)
        assert result is None

    def test_usage_without_modality_details(self):
        """Older payloads carry only the totals; fall back to them rather than reporting zero."""
        handler = VertexAILivePassthroughLoggingHandler()

        usage = handler._create_usage_object_from_metadata(
            usage_metadata={
                "promptTokenCount": 100,
                "candidatesTokenCount": 50,
                "totalTokenCount": 150,
            },
            model="unknown-model",
        )

        assert usage.prompt_tokens == 100
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 150
        assert usage.prompt_tokens_details.audio_tokens is None
        assert usage.prompt_tokens_details.image_tokens is None

    def test_handler_with_none_websocket_messages(self, mock_logging_obj):
        """Test handler with None websocket messages"""
        handler = VertexAILivePassthroughLoggingHandler()

        url_route = "/vertex_ai/live"
        start_time = datetime.now()
        end_time = datetime.now()
        request_body = {"messages": [{"role": "user", "content": "Hello"}]}

        # Should handle None gracefully
        result = handler.vertex_ai_live_passthrough_handler(
            websocket_messages=None,
            logging_obj=mock_logging_obj,
            url_route=url_route,
            start_time=start_time,
            end_time=end_time,
            request_body=request_body,
        )

        assert "result" in result
        assert "kwargs" in result


class _SuccessRecorder(CustomLogger):
    def __init__(self, api_base: str, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.api_base: Final = api_base
        self.loop: Final = loop
        self.logged: Final = asyncio.Event()
        self.payloads: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        payload: Final = cast(StandardLoggingPayload, kwargs["standard_logging_object"])
        self.payloads = (*self.payloads, payload)
        if payload["api_base"] == self.api_base:
            self.loop.call_soon_threadsafe(self.logged.set)


def _generate_content_endpoint(project: str) -> str:
    return f"v1/projects/{project}/locations/us-central1/publishers/google/models/gemini-2.0-flash:generateContent"


def _vertex_request(endpoint: str, body: bytes) -> Request:
    path: Final = f"/vertex_ai/{endpoint}"
    scope: Final = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"authorization", b"Bearer client-google-token")],
        "client": ("127.0.0.1", 51234),
        "server": ("proxy.local", 4000),
        "state": {},
    }

    async def receive() -> Message:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


@pytest.mark.asyncio
async def test_vertex_ai_generate_content_spendlog(
    respx_mock: respx.MockRouter, httpx_transport: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint: Final = _generate_content_endpoint(f"p-{uuid.uuid4().hex}")
    upstream_url: Final = f"https://us-central1-aiplatform.googleapis.com/{endpoint}"
    recorder: Final = _SuccessRecorder(upstream_url, asyncio.get_running_loop())
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [])
    contents: Final = [{"role": "user", "parts": [{"text": "hi"}]}]
    route: Final = respx_mock.post(upstream_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "hello vertex"}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 6, "totalTokenCount": 15},
            },
        )
    )

    response: Final = await vertex_proxy_route(
        endpoint=endpoint,
        request=_vertex_request(endpoint, json.dumps({"contents": contents}).encode()),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(api_key="hashed-token", user_role=LitellmUserRoles.PROXY_ADMIN),
    )
    assert isinstance(response, Response)
    assert response.status_code == 200
    call_id: Final = response.headers.get("x-litellm-call-id")
    assert call_id
    await asyncio.wait_for(recorder.logged.wait(), 30)
    assert route.call_count == 1
    outbound: Final = route.calls[0].request
    assert outbound.headers["authorization"] == "Bearer client-google-token"
    assert json.loads(outbound.content)["contents"] == contents
    matching: Final = tuple(payload for payload in recorder.payloads if payload["api_base"] == upstream_url)
    assert len(matching) == 1, recorder.payloads
    logged: Final = matching[0]
    assert logged["id"] == call_id
    assert logged["response_cost"] > 0
    assert "gemini" in logged["model"]
    assert logged["custom_llm_provider"] == "vertex_ai"
    assert logged["prompt_tokens"] == 9
    assert logged["completion_tokens"] == 6


def _pcm_blob(mime_type: str, byte_count: int) -> dict[str, str]:
    return {"mimeType": mime_type, "data": base64.b64encode(bytes(byte_count)).decode()}


def _audio_frame(*blobs: Mapping[str, str]) -> str:
    return json.dumps({"realtimeInput": {"mediaChunks": list(blobs)}})


@pytest.mark.parametrize(
    "frame, expected",
    [
        pytest.param(
            json.dumps({"realtimeInput": {"audio": _pcm_blob("audio/pcm;rate=16000", 32000)}}),
            MeasuredLiveAudio(seconds=1.0),
            id="audio-blob",
        ),
        pytest.param(
            json.dumps({"realtimeInput": {"audio": _pcm_blob("audio/pcm;rate=16000", 32000)}}).encode(),
            MeasuredLiveAudio(seconds=1.0),
            id="binary-json-frame",
        ),
        pytest.param(
            json.dumps(
                {
                    "realtime_input": {
                        "media_chunks": [
                            {"mime_type": "audio/pcm; rate=24000", "data": base64.b64encode(bytes(12000)).decode()}
                        ]
                    }
                }
            ),
            MeasuredLiveAudio(seconds=0.25),
            id="snake-case-fields",
        ),
        pytest.param(
            _audio_frame(_pcm_blob("image/jpeg", 9000), _pcm_blob("audio/pcm;rate=8000", 8000)),
            MeasuredLiveAudio(seconds=0.5),
            id="video-chunk-is-not-audio",
        ),
        pytest.param(
            json.dumps(
                {
                    "realtimeInput": {
                        "audio": {
                            "mimeType": "audio/pcm;rate=24000",
                            "data": base64.urlsafe_b64encode(b"\xfb\xff\xbf" * 16000).decode(),
                        }
                    }
                }
            ),
            MeasuredLiveAudio(seconds=1.0),
            id="url-safe-base64",
        ),
        pytest.param(_audio_frame(_pcm_blob("audio/pcm", 32000)), UnmeasurableLiveAudio(), id="no-declared-rate"),
        pytest.param(_audio_frame(_pcm_blob("audio/pcm;rate=0", 32000)), UnmeasurableLiveAudio(), id="zero-rate"),
        pytest.param(
            _audio_frame(_pcm_blob("audio/pcm;channels=16000", 32000)), UnmeasurableLiveAudio(), id="not-a-rate"
        ),
        pytest.param(_audio_frame(_pcm_blob("audio/opus", 32000)), UnmeasurableLiveAudio(), id="not-pcm"),
        pytest.param(
            _audio_frame({"mimeType": "audio/pcm;rate=16000", "data": "not base64!"}),
            UnmeasurableLiveAudio(),
            id="undecodable-data",
        ),
        pytest.param(
            _audio_frame(_pcm_blob("audio/pcm;rate=16000", 32000), _pcm_blob("audio/pcm", 32000)),
            UnmeasurableLiveAudio(),
            id="one-unmeasurable-chunk-taints-the-frame",
        ),
        pytest.param(
            json.dumps({"setup": {"model": "projects/p/locations/l/publishers/google/models/m"}}),
            NO_FORWARDED_LIVE_AUDIO,
            id="setup-frame",
        ),
        pytest.param("not json", NO_FORWARDED_LIVE_AUDIO, id="not-json"),
        pytest.param(
            json.dumps({"realtimeInput": {"mediaChunks": [None]}}),
            UnmeasurableLiveAudio(),
            id="malformed-media-chunk",
        ),
        pytest.param(
            _audio_frame(_pcm_blob("audio/pcm;rate=16000", 32001)),
            MeasuredLiveAudio(seconds=1.0),
            id="partial-sample-is-not-counted",
        ),
        pytest.param(
            _audio_frame({"mimeType": "audio/pcm;rate=16000", "data": "AAAA\u00e9AAA"}),
            UnmeasurableLiveAudio(),
            id="non-ascii-data",
        ),
        pytest.param(
            _audio_frame(_pcm_blob("audio/pcm;rate=" + "9" * 5000, 32000)),
            UnmeasurableLiveAudio(),
            id="rate-text-too-long",
        ),
        pytest.param(
            _audio_frame(_pcm_blob("audio/pcm;rate=96000", 32000)),
            MeasuredLiveAudio(seconds=1 / 6),
            id="declared-96khz-rate",
        ),
        pytest.param(
            json.dumps(
                {
                    "clientContent": {
                        "turns": [
                            {
                                "role": "user",
                                "parts": [{"text": "hi"}, {"inlineData": _pcm_blob("audio/pcm;rate=16000", 32000)}],
                            }
                        ]
                    }
                }
            ),
            MeasuredLiveAudio(seconds=1.0),
            id="client-content-inline-pcm",
        ),
        pytest.param(
            json.dumps({"client_content": {"turns": [{"parts": [{"inline_data": _pcm_blob("audio/mp3", 32000)}]}]}}),
            UnmeasurableLiveAudio(),
            id="client-content-inline-non-pcm-audio",
        ),
    ],
)
def test_live_audio_of_client_frame_reads_the_declared_pcm_duration(
    frame: str | bytes, expected: ForwardedLiveAudio
) -> None:
    assert live_audio_of_client_frame(frame) == expected


def test_audio_meter_marks_usage_unavailable_when_the_decoder_fails() -> None:
    frame: Final = _audio_frame(_pcm_blob("audio/pcm;rate=16000", 32000))
    with patch(f"{live_audio_of_client_frame.__module__}.loads_json_object", side_effect=RuntimeError):
        assert live_audio_of_client_frame(frame) == UnmeasurableLiveAudio()


_TRANSCRIPT_FRAME: Final[dict[str, object]] = {"serverContent": {"inputTranscription": {"text": "hello"}}}
_ZERO_USAGE_FRAME: Final[dict[str, object]] = {
    "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0}
}


def _register_live_model(monkeypatch: pytest.MonkeyPatch, row: Mapping[str, object]) -> str:
    model: Final = f"transcribe-live-test-{uuid.uuid4().hex}"
    monkeypatch.setitem(litellm.model_cost, f"vertex_ai/{model}", {"litellm_provider": "vertex_ai", **row})
    return model


_PER_SECOND_TRANSCRIPTION_ROW: Final[Mapping[str, object]] = {
    "mode": "audio_transcription",
    "input_cost_per_second": 0.25,
    "input_cost_per_audio_token": 1e-06,
    "output_cost_per_token": 1e-05,
}


_HANDSHAKE_BODY: Final = "switching to the live session"


async def _dispatched_session(
    model: str,
    frames: list[dict[str, object]],
    forwarded_audio: ForwardedLiveAudio | None,
    litellm_params: Mapping[str, object] | None = None,
) -> tuple[Mapping[str, object], ...]:
    dispatched: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects what the dispatch receives

    async def capture(**kwargs: object) -> None:
        dispatched.append(kwargs)

    handshake: Final = httpx.Response(
        101,
        content=_HANDSHAKE_BODY.encode(),
        request=httpx.Request("GET", "https://example.invalid/vertex_ai/live"),
    )
    start: Final = datetime(2026, 1, 1)
    await PassThroughEndpointLogging(log_dispatch=capture).pass_through_async_success_handler(
        httpx_response=handshake,
        response_body=frames,
        logging_obj=MagicMock(
            spec=LiteLLMLoggingObj,
            model_call_details={} if litellm_params is None else {"litellm_params": litellm_params},
            response_cost_calculator=MagicMock(return_value=None),
        ),
        url_route="/vertex_ai/live",
        result="",
        start_time=start,
        end_time=start,
        cache_hit=False,
        request_body={},
        passthrough_logging_payload={},
        custom_llm_provider="vertex_ai",
        model=model,
        **({} if forwarded_audio is None else {FORWARDED_LIVE_AUDIO_KWARG: forwarded_audio}),
    )
    return tuple(dispatched)


def _model_call_details(dispatched: Mapping[str, object]) -> Mapping[str, object]:
    return cast(LiteLLMLoggingObj, dispatched["logging_obj"]).model_call_details


def _spend_logs_metadata(dispatched: Mapping[str, object]) -> Mapping[str, object]:
    return _model_call_details(dispatched)["litellm_params"]["metadata"]["spend_logs_metadata"]


def _assert_baseline_generic_response(dispatched: Mapping[str, object]) -> None:
    record: Final = dispatched["standard_logging_response_object"]
    assert type(record) is dict
    assert record == {"response": _HANDSHAKE_BODY}


@pytest.mark.asyncio
async def test_live_transcription_without_provider_usage_bills_the_forwarded_audio_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = _register_live_model(monkeypatch, _PER_SECOND_TRANSCRIPTION_ROW)

    dispatched: Final = await _dispatched_session(model, [_TRANSCRIPT_FRAME], MeasuredLiveAudio(seconds=1.5))

    assert len(dispatched) == 1
    _assert_baseline_generic_response(dispatched[0])
    assert _model_call_details(dispatched[0])["response_cost"] == 1.5 * 0.25
    assert dispatched[0]["model"] == model
    assert FORWARDED_LIVE_AUDIO_KWARG not in dispatched[0]
    assert _spend_logs_metadata(dispatched[0]) == {
        LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: "forwarded_audio_duration",
        LIVE_TRANSCRIPTION_AUDIO_SECONDS_KEY: 1.5,
    }


@pytest.mark.asyncio
async def test_live_transcription_keeps_caller_spend_logs_metadata_over_its_own_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = _register_live_model(monkeypatch, _PER_SECOND_TRANSCRIPTION_ROW)
    caller_metadata: Final = {
        "user_api_key_alias": "caller-key",
        "spend_logs_metadata": {"cost_center": "research", LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: "caller-value"},
    }

    dispatched: Final = await _dispatched_session(
        model, [_TRANSCRIPT_FRAME], MeasuredLiveAudio(seconds=1.5), {"metadata": caller_metadata}
    )

    assert len(dispatched) == 1
    metadata: Final = _model_call_details(dispatched[0])["litellm_params"]["metadata"]
    assert metadata["user_api_key_alias"] == "caller-key"
    assert metadata["spend_logs_metadata"] == {
        "cost_center": "research",
        LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: "caller-value",
        LIVE_TRANSCRIPTION_AUDIO_SECONDS_KEY: 1.5,
    }


@pytest.mark.asyncio
async def test_live_transcription_provider_usage_wins_over_forwarded_audio_even_when_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = _register_live_model(monkeypatch, _PER_SECOND_TRANSCRIPTION_ROW)

    dispatched: Final = await _dispatched_session(
        model, [_TRANSCRIPT_FRAME, _ZERO_USAGE_FRAME], MeasuredLiveAudio(seconds=1.5)
    )

    assert len(dispatched) == 1
    record: Final = dispatched[0]["standard_logging_response_object"]
    assert isinstance(record, ModelResponse)
    assert record.usage.total_tokens == 0
    assert "litellm_params" not in _model_call_details(dispatched[0])
    assert "response_cost" not in _model_call_details(dispatched[0])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row, forwarded_audio, reason",
    [
        pytest.param(
            {"mode": "audio_transcription", "input_cost_per_audio_token": 1e-06},
            MeasuredLiveAudio(seconds=1.5),
            "no_per_second_price",
            id="no-per-second-price",
        ),
        pytest.param(_PER_SECOND_TRANSCRIPTION_ROW, UnmeasurableLiveAudio(), "unmeasurable_audio", id="unmeasurable"),
        pytest.param(_PER_SECOND_TRANSCRIPTION_ROW, NO_FORWARDED_LIVE_AUDIO, "no_forwarded_audio", id="no-audio"),
        pytest.param(_PER_SECOND_TRANSCRIPTION_ROW, None, "audio_not_metered", id="no-measurement"),
    ],
)
async def test_live_transcription_without_provider_usage_records_why_usage_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    row: Mapping[str, object],
    forwarded_audio: ForwardedLiveAudio | None,
    reason: str,
) -> None:
    model: Final = _register_live_model(monkeypatch, row)

    dispatched: Final = await _dispatched_session(model, [_TRANSCRIPT_FRAME], forwarded_audio)

    assert len(dispatched) == 1
    _assert_baseline_generic_response(dispatched[0])
    assert FORWARDED_LIVE_AUDIO_KWARG not in dispatched[0]
    assert "response_cost" not in _model_call_details(dispatched[0])
    assert _spend_logs_metadata(dispatched[0]) == {
        LIVE_TRANSCRIPTION_USAGE_STATUS_KEY: "unavailable",
        LIVE_TRANSCRIPTION_UNAVAILABLE_REASON_KEY: reason,
    }


@pytest.mark.asyncio
async def test_live_chat_session_without_provider_usage_is_logged_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = _register_live_model(
        monkeypatch, {"mode": "chat", "input_cost_per_second": 0.25, "output_cost_per_token": 1e-05}
    )

    dispatched: Final = await _dispatched_session(model, [_TRANSCRIPT_FRAME], MeasuredLiveAudio(seconds=1.5))

    assert len(dispatched) == 1
    _assert_baseline_generic_response(dispatched[0])
    assert "litellm_params" not in _model_call_details(dispatched[0])
    assert "response_cost" not in _model_call_details(dispatched[0])
