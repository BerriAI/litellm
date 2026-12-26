"""
Tests for litellm.litellm_core_utils.llm_response_utils.response_metadata

Covers the callback_duration_ms timing metric that flows from the Logging object
through _hidden_params to the x-litellm-callback-duration-ms response header.
"""

import asyncio
import datetime
import time
from collections.abc import Iterator
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
import litellm.litellm_core_utils.llm_response_utils.response_metadata as response_metadata_mod
import litellm.proxy.common_request_processing as common_request_processing_mod
from litellm.cost.shared.model_resolution import select_model_name_for_cost_calc
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.llm_response_utils.get_api_base import get_api_base
from litellm.litellm_core_utils.llm_response_utils.response_metadata import (
    ResponseMetadata,
    _union_duration_ms,
    response_timing_metrics,
    update_response_metadata,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.types.llms.openai import HttpxBinaryResponseContent, ResponsesAPIResponse
from litellm.types.utils import ModelResponse, Usage


class TestCallbackDurationMs:
    """Tests for the callback_duration_ms metric in ResponseMetadata."""

    def _make_logging_obj(self, callback_duration_ms=None, llm_api_duration_ms=None):
        """Build a minimal mock logging object."""
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        if llm_api_duration_ms is not None:
            logging_obj.model_call_details["llm_api_duration_ms"] = llm_api_duration_ms
        logging_obj.caching_details = None
        if callback_duration_ms is not None:
            logging_obj.callback_duration_ms = callback_duration_ms
        else:
            # Simulate a Logging object that has no callback_duration_ms
            del logging_obj.callback_duration_ms
        return logging_obj

    def test_callback_duration_ms_set_in_hidden_params(self):
        """When logging_obj has callback_duration_ms, it should appear in _hidden_params."""
        result = ModelResponse()
        logging_obj = self._make_logging_obj(callback_duration_ms=12.3456)

        metadata = ResponseMetadata(result)
        start = datetime.datetime(2025, 1, 1, 0, 0, 0)
        end = datetime.datetime(2025, 1, 1, 0, 0, 1)
        metadata.set_timing_metrics(start, end, logging_obj)
        metadata.apply()

        hidden = result._hidden_params
        assert hidden.get("callback_duration_ms") == 12.3456

    def test_callback_duration_ms_absent_when_not_on_logging_obj(self):
        """When logging_obj lacks callback_duration_ms, hidden_params should not have it."""
        result = ModelResponse()
        logging_obj = self._make_logging_obj(callback_duration_ms=None)

        metadata = ResponseMetadata(result)
        start = datetime.datetime(2025, 1, 1, 0, 0, 0)
        end = datetime.datetime(2025, 1, 1, 0, 0, 1)
        metadata.set_timing_metrics(start, end, logging_obj)
        metadata.apply()

        hidden = result._hidden_params
        assert hidden.get("callback_duration_ms") is None

    def test_update_response_metadata_includes_callback_duration(self):
        """End-to-end: update_response_metadata should propagate callback_duration_ms."""
        result = ModelResponse()
        logging_obj = self._make_logging_obj(callback_duration_ms=5.5, llm_api_duration_ms=800.0)
        logging_obj.response_cost_calculator = MagicMock(return_value=0.001)
        logging_obj.litellm_call_id = "test-call-id"

        start = datetime.datetime(2025, 1, 1, 0, 0, 0)
        end = datetime.datetime(2025, 1, 1, 0, 0, 1)

        update_response_metadata(
            result=result,
            logging_obj=logging_obj,
            model="gpt-4",
            kwargs={},
            start_time=start,
            end_time=end,
        )

        hidden = result._hidden_params
        assert hidden.get("callback_duration_ms") == 5.5
        # overhead should also be set
        assert hidden.get("litellm_overhead_time_ms") is not None


class TestDictResultsSkipMetadataUpdate:
    """Regression for /v1/messages cost-breakdown clobbering: AnthropicMessagesResponse
    is a TypedDict, so apply() can never attach _hidden_params to it and the whole
    metadata pass is discarded - except the cost recompute, whose only observable
    effect was overwriting the logging object's already-correct cost breakdown with a
    service-tier-less, reasoning-less recompute on the adapted response."""

    def test_update_response_metadata_skips_cost_recompute_for_dict_results(self):
        anthropic_response = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "hi"}],
            "usage": {"input_tokens": 7, "output_tokens": 320},
        }
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        logging_obj.caching_details = None
        logging_obj.litellm_call_id = "test-call-id"

        update_response_metadata(
            result=anthropic_response,
            logging_obj=logging_obj,
            model="vertex_ai/gemini-3.5-flash",
            kwargs={},
            start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
            end_time=datetime.datetime(2025, 1, 1, 0, 0, 1),
        )

        logging_obj.response_cost_calculator.assert_not_called()
        assert "_hidden_params" not in anthropic_response

    def test_update_response_metadata_keeps_timing_on_logging_obj_for_dict_results(self):
        """LIT-5466: the /v1/messages dict cannot carry _hidden_params, so its timing
        (the input to x-litellm-overhead-duration-ms and the SLP litellm_overhead_time_ms)
        lands on the logging object instead - still without recomputing cost."""
        anthropic_response = {"id": "msg_123", "type": "message", "role": "assistant", "content": []}
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"llm_api_duration_ms": 900.0}
        logging_obj.caching_details = None

        update_response_metadata(
            result=anthropic_response,
            logging_obj=logging_obj,
            model="openai/gpt-4o-mini",
            kwargs={},
            start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
            end_time=datetime.datetime(2025, 1, 1, 0, 0, 1),
        )

        logging_obj.set_response_timing_metrics.assert_called_once_with(
            {"_response_ms": 1000.0, "litellm_overhead_time_ms": 100.0}
        )
        logging_obj.response_cost_calculator.assert_not_called()
        assert "_hidden_params" not in anthropic_response

    def test_update_response_metadata_keeps_timing_for_stream_wrapper_without_hidden_params(self):
        """The /v1/messages bridge streams a bare async generator, which cannot hold
        _hidden_params either; when the provider duration is unknown only the total is kept."""

        async def sse_stream():
            yield b"event: message_start\n\n"

        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        logging_obj.caching_details = None

        async def drive():
            stream = sse_stream()
            try:
                update_response_metadata(
                    result=stream,
                    logging_obj=logging_obj,
                    model="openai/gpt-4o-mini",
                    kwargs={},
                    start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
                    end_time=datetime.datetime(2025, 1, 1, 0, 0, 0, 250000),
                )
            finally:
                await stream.aclose()

        asyncio.run(drive())

        logging_obj.set_response_timing_metrics.assert_called_once_with({"_response_ms": 250.0})
        logging_obj.response_cost_calculator.assert_not_called()

    def test_update_response_metadata_leaves_logging_obj_alone_for_objects_with_hidden_params(self):
        """ModelResponse keeps carrying its own timing; the logging-object carrier is not written."""
        result = ModelResponse()
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"llm_api_duration_ms": 900.0}
        logging_obj.caching_details = None
        logging_obj.response_cost_calculator = MagicMock(return_value=0.001)
        logging_obj.litellm_call_id = "test-call-id"

        update_response_metadata(
            result=result,
            logging_obj=logging_obj,
            model="gpt-4",
            kwargs={},
            start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
            end_time=datetime.datetime(2025, 1, 1, 0, 0, 1),
        )

        logging_obj.set_response_timing_metrics.assert_not_called()
        assert result._hidden_params["litellm_overhead_time_ms"] == 100.0

    def test_update_response_metadata_keeps_stream_wrapper_timing_on_logging_obj(self):
        """A stream wrapper carries _hidden_params, but the response assembled from its chunks does
        not inherit them, so the logging payload needs the stamped timing on the logging object."""
        result = ModelResponse()
        logging_obj = MagicMock()
        logging_obj.stream = True
        logging_obj.model_call_details = {"llm_api_duration_ms": 900.0}
        logging_obj.caching_details = None
        logging_obj.response_cost_calculator = MagicMock(return_value=0.001)
        logging_obj.litellm_call_id = "test-call-id"

        update_response_metadata(
            result=result,
            logging_obj=logging_obj,
            model="gpt-4",
            kwargs={},
            start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
            end_time=datetime.datetime(2025, 1, 1, 0, 0, 1),
        )

        logging_obj.set_response_timing_metrics.assert_called_once_with(
            {"_response_ms": 1000.0, "litellm_overhead_time_ms": 100.0}
        )
        assert result._hidden_params["litellm_overhead_time_ms"] == 100.0

    def test_update_response_metadata_keeps_the_handoff_overhead_when_a_stream_is_read_to_completion(self):
        """A Responses API stream stamps its overhead when the stream is handed back and calls again at
        stream end with include_overhead=False; that second call must not wipe the stamp."""
        result = ModelResponse()
        logging_obj = MagicMock()
        logging_obj.stream = True
        logging_obj.response_timing_metrics = {"_response_ms": 300.0, "litellm_overhead_time_ms": 100.0}
        logging_obj.model_call_details = {"llm_api_duration_ms": 200.0}
        logging_obj.caching_details = None
        logging_obj.response_cost_calculator = MagicMock(return_value=0.001)
        logging_obj.litellm_call_id = "test-call-id"

        update_response_metadata(
            result=result,
            logging_obj=logging_obj,
            model="gpt-4",
            kwargs={},
            start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
            end_time=datetime.datetime(2025, 1, 1, 0, 0, 10),
            include_overhead=False,
        )

        logging_obj.set_response_timing_metrics.assert_called_once_with(
            {"_response_ms": 10000.0, "litellm_overhead_time_ms": 100.0}
        )
        assert "litellm_overhead_time_ms" not in result._hidden_params

    def test_update_response_metadata_omits_overhead_for_completed_stream(self):
        """LIT-5466: the Responses streaming iterator finishes the whole stream before updating
        metadata, and the provider call it recorded stopped at the first byte."""
        result = ModelResponse()
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"llm_api_duration_ms": 200.0}
        logging_obj.caching_details = None
        logging_obj.response_cost_calculator = MagicMock(return_value=0.001)
        logging_obj.litellm_call_id = "test-call-id"

        update_response_metadata(
            result=result,
            logging_obj=logging_obj,
            model="gpt-4",
            kwargs={},
            start_time=datetime.datetime(2025, 1, 1, 0, 0, 0),
            end_time=datetime.datetime(2025, 1, 1, 0, 0, 1),
            include_overhead=False,
        )

        assert result._hidden_params["_response_ms"] == 1000.0
        assert "litellm_overhead_time_ms" not in result._hidden_params


class TestResponseTimingMetrics:
    """response_timing_metrics() is the single source of _response_ms / litellm_overhead_time_ms."""

    START = datetime.datetime(2025, 1, 1, 0, 0, 0)
    END = datetime.datetime(2025, 1, 1, 0, 0, 1)

    def _make_logging_obj(
        self,
        llm_api_duration_ms: float | None = None,
        llm_api_timing_windows: object = None,
        caching_details: dict[str, object] | None = None,
        received_at: datetime.datetime | str | None = None,
    ) -> MagicMock:
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        if llm_api_duration_ms is not None:
            logging_obj.model_call_details["llm_api_duration_ms"] = llm_api_duration_ms
        if received_at is not None or llm_api_timing_windows is not None:
            metadata = {}
            if received_at is not None:
                metadata["litellm_received_at"] = received_at
            if llm_api_timing_windows is not None:
                metadata["llm_api_timing_windows"] = llm_api_timing_windows
            logging_obj.model_call_details["litellm_params"] = {"metadata": metadata}
        logging_obj.caching_details = caching_details
        return logging_obj

    def test_overhead_is_total_minus_provider_call(self):
        logging_obj = self._make_logging_obj(llm_api_duration_ms=900.0)
        assert response_timing_metrics(self.START, self.END, logging_obj) == {
            "_response_ms": 1000.0,
            "litellm_overhead_time_ms": 100.0,
        }

    def test_window_starts_at_proxy_receive_when_stamped(self):
        received_at = self.START.astimezone(datetime.timezone.utc) - datetime.timedelta(seconds=3)
        logging_obj = self._make_logging_obj(llm_api_duration_ms=900.0, received_at=received_at)

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["_response_ms"] == pytest.approx(4000.0)
        assert result["litellm_overhead_time_ms"] == pytest.approx(3100.0)

    def test_receive_anchored_window_subtracts_all_provider_attempts(self):
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=300.0,
            llm_api_timing_windows=(
                (self.START.timestamp(), self.START.timestamp() + 0.3),
                (self.START.timestamp() + 0.4, self.START.timestamp() + 0.8),
            ),
            received_at=self.START,
        )

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["_response_ms"] == pytest.approx(1000.0)
        assert result["litellm_overhead_time_ms"] == pytest.approx(300.0)

    def test_sdk_window_subtracts_current_provider_attempt(self):
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=300.0,
            llm_api_timing_windows=((self.START.timestamp(), self.START.timestamp() + 0.3),),
        )

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["_response_ms"] == pytest.approx(1000.0)
        assert result["litellm_overhead_time_ms"] == pytest.approx(700.0)

    def test_receive_anchored_window_unions_nested_and_retry_windows(self):
        windows = (
            (self.START.timestamp(), self.START.timestamp() + 0.3),
            (self.START.timestamp(), self.START.timestamp() + 0.3),
            (self.START.timestamp() + 0.4, self.START.timestamp() + 0.7),
        )
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=300.0,
            llm_api_timing_windows=windows,
            received_at=self.START,
        )

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["litellm_overhead_time_ms"] == pytest.approx(400.0)
        assert _union_duration_ms(windows, self.START.timestamp(), self.END.timestamp()) == pytest.approx(600.0)

    def test_receive_anchored_window_ignores_seeded_windows_outside_window(self):
        windows = (
            (self.START.timestamp() - 10.0, self.START.timestamp() - 1.0),
            (self.END.timestamp() + 1.0, self.END.timestamp() + 2.0),
        )
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=300.0,
            llm_api_timing_windows=windows,
            received_at=self.START,
        )

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["litellm_overhead_time_ms"] == pytest.approx(700.0)

    def test_receive_anchored_window_falls_back_to_current_provider_attempt(self):
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=300.0,
            received_at=self.START,
        )

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["_response_ms"] == pytest.approx(1000.0)
        assert result["litellm_overhead_time_ms"] == pytest.approx(700.0)

    def test_cache_hit_window_starts_at_proxy_receive_when_stamped(self):
        received_at = self.START.astimezone(datetime.timezone.utc) - datetime.timedelta(seconds=3)
        logging_obj = self._make_logging_obj(
            caching_details={"cache_hit": True, "cache_duration_ms": 250.0},
            received_at=received_at,
        )

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["_response_ms"] == pytest.approx(4000.0)
        assert result["litellm_overhead_time_ms"] == pytest.approx(3750.0)

    def test_non_datetime_proxy_receive_falls_back_to_start_time(self):
        logging_obj = self._make_logging_obj(llm_api_duration_ms=900.0, received_at="bad")

        result = response_timing_metrics(self.START, self.END, logging_obj)

        assert result["_response_ms"] == pytest.approx(1000.0)
        assert result["litellm_overhead_time_ms"] == pytest.approx(100.0)

    def test_overhead_omitted_when_no_provider_or_cache_duration_recorded(self):
        logging_obj = self._make_logging_obj()
        assert response_timing_metrics(self.START, self.END, logging_obj) == {"_response_ms": 1000.0}

    def test_cache_hit_overhead_is_total_minus_cache_read(self):
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=900.0, caching_details={"cache_hit": True, "cache_duration_ms": 250.0}
        )
        assert response_timing_metrics(self.START, self.END, logging_obj) == {
            "_response_ms": 1000.0,
            "litellm_overhead_time_ms": 750.0,
        }

    def test_cache_miss_ignores_cache_duration(self):
        logging_obj = self._make_logging_obj(caching_details={"cache_hit": False, "cache_duration_ms": 250.0})
        assert response_timing_metrics(self.START, self.END, logging_obj) == {"_response_ms": 1000.0}

    def test_cache_hit_without_recorded_cache_duration_falls_back_to_provider_call(self):
        logging_obj = self._make_logging_obj(llm_api_duration_ms=900.0, caching_details={"cache_hit": True})
        assert response_timing_metrics(self.START, self.END, logging_obj) == {
            "_response_ms": 1000.0,
            "litellm_overhead_time_ms": 100.0,
        }

    def test_overhead_omitted_when_caller_measured_a_wider_window(self):
        """A stream read to completion times the provider call to first byte, so the rest of the
        stream is token generation, not LiteLLM overhead."""
        logging_obj = self._make_logging_obj(llm_api_duration_ms=200.0)
        assert response_timing_metrics(self.START, self.END, logging_obj, include_overhead=False) == {
            "_response_ms": 1000.0
        }


class TestCallbackDurationInCustomHeaders:
    """Test that callback_duration_ms flows into get_custom_headers."""

    def test_header_present_when_callback_duration_in_hidden_params(self):
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        hidden_params = {
            "_response_ms": 1000.0,
            "litellm_overhead_time_ms": 50.0,
            "callback_duration_ms": 7.25,
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            hidden_params=hidden_params,
        )

        assert "x-litellm-callback-duration-ms" in headers
        assert headers["x-litellm-callback-duration-ms"] == "7.25"

    def test_header_absent_when_no_callback_duration(self):
        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        hidden_params = {
            "_response_ms": 1000.0,
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            hidden_params=hidden_params,
        )

        # Should be excluded because value is "None" which is in exclude_values
        assert "x-litellm-callback-duration-ms" not in headers


@pytest.fixture(params=["UTC", "Asia/Kolkata", "America/Los_Angeles"])
def process_timezone(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield request.param
    monkeypatch.undo()
    time.tzset()


class TestDetailedTiming:
    """Tests for detailed per-phase timing headers behind LITELLM_DETAILED_TIMING."""

    def _make_logging_obj(
        self,
        llm_api_duration_ms=500.0,
        message_copy_duration_ms=2.5,
        api_call_start_time=None,
    ):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {
            "llm_api_duration_ms": llm_api_duration_ms,
        }
        if api_call_start_time is not None:
            logging_obj.model_call_details["api_call_start_time"] = api_call_start_time
        logging_obj.caching_details = None
        logging_obj.callback_duration_ms = 1.0
        logging_obj.message_copy_duration_ms = message_copy_duration_ms
        return logging_obj

    def test_detailed_timing_headers_present_when_enabled(self, monkeypatch):
        """When LITELLM_DETAILED_TIMING is true, detailed timing keys appear in hidden_params."""
        monkeypatch.setattr(response_metadata_mod, "LITELLM_DETAILED_TIMING", True)

        result = ModelResponse()
        start = datetime.datetime(2025, 1, 1, 0, 0, 0)
        api_call_start = datetime.datetime(2025, 1, 1, 0, 0, 0, 20000)  # +20ms
        end = datetime.datetime(2025, 1, 1, 0, 0, 0, 530000)  # +530ms total

        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=500.0,
            message_copy_duration_ms=2.5,
            api_call_start_time=api_call_start,
        )

        metadata = ResponseMetadata(result)
        metadata.set_timing_metrics(start, end, logging_obj)
        metadata.apply()

        hidden = result._hidden_params
        assert hidden.get("timing_llm_api_ms") == 500.0
        assert hidden.get("timing_message_copy_ms") == 2.5
        assert hidden.get("timing_pre_processing_ms") == 20.0
        assert hidden.get("timing_post_processing_ms") == 10.0  # 530 - 20 - 500

    @pytest.mark.skipif(not hasattr(time, "tzset"), reason="switching the process timezone needs time.tzset()")
    def test_detailed_timing_pre_processing_uses_receive_anchor(self, monkeypatch, process_timezone: str):
        monkeypatch.setattr(response_metadata_mod, "LITELLM_DETAILED_TIMING", True)

        result = ModelResponse()
        received_at = datetime.datetime(2025, 1, 1, tzinfo=datetime.timezone.utc)
        start = received_at + datetime.timedelta(milliseconds=200)
        api_call_start = start.astimezone().replace(tzinfo=None)
        end = start + datetime.timedelta(milliseconds=530)
        logging_obj = self._make_logging_obj(
            llm_api_duration_ms=500.0,
            api_call_start_time=api_call_start,
        )
        logging_obj.model_call_details["litellm_params"] = {"metadata": {"litellm_received_at": received_at}}

        metadata = ResponseMetadata(result)
        metadata.set_timing_metrics(start, end, logging_obj)
        metadata.apply()

        hidden = result._hidden_params
        assert hidden.get("timing_pre_processing_ms") == pytest.approx(200.0)
        assert hidden.get("timing_post_processing_ms") == pytest.approx(30.0)

    def test_detailed_timing_absent_when_disabled(self, monkeypatch):
        """When LITELLM_DETAILED_TIMING is false, no detailed timing keys."""
        monkeypatch.setattr(response_metadata_mod, "LITELLM_DETAILED_TIMING", False)

        result = ModelResponse()
        start = datetime.datetime(2025, 1, 1, 0, 0, 0)
        end = datetime.datetime(2025, 1, 1, 0, 0, 1)
        logging_obj = self._make_logging_obj()

        metadata = ResponseMetadata(result)
        metadata.set_timing_metrics(start, end, logging_obj)
        metadata.apply()

        hidden = result._hidden_params
        assert hidden.get("timing_llm_api_ms") is None
        assert hidden.get("timing_pre_processing_ms") is None

    def test_detailed_timing_headers_in_custom_headers(self, monkeypatch):
        """When LITELLM_DETAILED_TIMING is true, headers flow to get_custom_headers."""
        monkeypatch.setattr(common_request_processing_mod, "LITELLM_DETAILED_TIMING", True)

        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        hidden_params = {
            "_response_ms": 530.0,
            "timing_llm_api_ms": 500.0,
            "timing_pre_processing_ms": 20.0,
            "timing_post_processing_ms": 10.0,
            "timing_message_copy_ms": 2.5,
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            hidden_params=hidden_params,
        )

        assert headers["x-litellm-timing-llm-api-ms"] == "500.0"
        assert headers["x-litellm-timing-pre-processing-ms"] == "20.0"
        assert headers["x-litellm-timing-post-processing-ms"] == "10.0"
        assert headers["x-litellm-timing-message-copy-ms"] == "2.5"

    def test_detailed_timing_headers_absent_when_disabled(self, monkeypatch):
        """When LITELLM_DETAILED_TIMING is false, no timing headers emitted."""
        monkeypatch.setattr(common_request_processing_mod, "LITELLM_DETAILED_TIMING", False)

        user_api_key_dict = UserAPIKeyAuth(api_key="sk-test")
        hidden_params = {
            "_response_ms": 530.0,
            "timing_llm_api_ms": 500.0,
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            hidden_params=hidden_params,
        )

        assert "x-litellm-timing-llm-api-ms" not in headers
        assert "x-litellm-timing-pre-processing-ms" not in headers


class TestLoggingInitCallbackDuration:
    """Test that Logging.__init__ tracks deep copy time in callback_duration_ms."""

    def test_logging_init_sets_callback_duration_ms(self):
        obj = Logging(
            model="gpt-4",
            messages=[{"role": "user", "content": "hello " * 100}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.datetime.now(),
            litellm_call_id="test-123",
            function_id="func-123",
        )

        # callback_duration_ms should be set and non-negative
        assert hasattr(obj, "callback_duration_ms")
        assert obj.callback_duration_ms >= 0

    def test_logging_init_callback_duration_zero_for_none_messages(self):
        obj = Logging(
            model="gpt-4",
            messages=None,
            stream=False,
            call_type="acompletion",
            start_time=datetime.datetime.now(),
            litellm_call_id="test-456",
            function_id="func-456",
        )

        # Should still be set (deep copy of None is essentially a no-op)
        assert hasattr(obj, "callback_duration_ms")
        assert obj.callback_duration_ms >= 0


def test_update_response_metadata_prices_per_second_deployment_from_its_stamped_duration(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    deployment_id: Final = "per-second-deployment-response-metadata"
    litellm.register_model(
        model_cost={
            deployment_id: {
                "cost_per_second": 0.02,
                "litellm_provider": "openai",
                "mode": "chat",
            }
        }
    )
    start_time: Final = datetime.datetime(2026, 9, 21, 12, 0, 0)
    logging_obj: Final = Logging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=start_time,
        litellm_call_id="per-second-response-metadata",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model="gpt-5.4-nano",
        litellm_params={
            "cost_per_second": 0.02,
            "metadata": {"model_info": {"id": deployment_id}},
        },
        optional_params={},
        custom_llm_provider="openai",
    )
    logging_obj.model_call_details["end_time"] = start_time + datetime.timedelta(seconds=10)
    result: Final = ModelResponse(
        model="gpt-5.4-nano",
        usage=Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )

    update_response_metadata(
        result=result,
        logging_obj=logging_obj,
        model="gpt-5.4-nano",
        kwargs={"model_info": {"id": deployment_id}},
        start_time=start_time,
        end_time=start_time + datetime.timedelta(seconds=2),
    )

    assert result._response_ms == pytest.approx(2000)
    assert result._hidden_params["response_cost"] == pytest.approx(0.02 * 2)


def test_update_response_metadata_keeps_the_provider_model_after_the_proxy_rewrites_response_model():
    start_time: Final = datetime.datetime(2026, 9, 21, 12, 0, 0)
    logging_obj: Final = Logging(
        model="azure/ptu-deployment",
        messages=[{"role": "user", "content": "Hello"}],
        stream=False,
        call_type="completion",
        start_time=start_time,
        litellm_call_id="provider-model-response-metadata",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model="azure/ptu-deployment", litellm_params={}, optional_params={}, custom_llm_provider="azure"
    )
    result: Final = ModelResponse(
        model="gpt-5.4-nano-2026-03-17",
        usage=Usage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )

    update_response_metadata(
        result=result,
        logging_obj=logging_obj,
        model="azure/ptu-deployment",
        kwargs={},
        start_time=start_time,
        end_time=start_time + datetime.timedelta(seconds=2),
    )
    result.model = "model-group-alias"

    assert (
        select_model_name_for_cost_calc(model=None, completion_response=result, custom_llm_provider="azure")
        == "azure/gpt-5.4-nano-2026-03-17"
    )


def _stamped_responses_result(call_type: str) -> tuple[ResponsesAPIResponse, Logging]:
    start_time: Final = datetime.datetime(2026, 9, 21, 12, 0, 0)
    logging_obj: Final = Logging(
        model="gpt-6-luna",
        messages=[{"role": "user", "content": "Hello!"}],
        stream=False,
        call_type=call_type,
        start_time=start_time,
        litellm_call_id="non-streaming-responses-usage-cost",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model="gpt-6-luna", litellm_params={}, optional_params={}, custom_llm_provider="openai"
    )
    result: Final = ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        model="gpt-6-luna",
        object="response",
        output=[],
        usage={"input_tokens": 9, "output_tokens": 30, "total_tokens": 39},
    )
    update_response_metadata(
        result=result,
        logging_obj=logging_obj,
        model="gpt-6-luna",
        kwargs={},
        start_time=start_time,
        end_time=start_time + datetime.timedelta(seconds=2),
    )
    return result, logging_obj


@pytest.mark.parametrize("call_type", ["responses", "aresponses", "compact_responses", "acompact_responses"])
def test_update_response_metadata_writes_the_bill_to_non_streaming_responses_usage_cost(call_type: str):
    result, logging_obj = _stamped_responses_result(call_type)

    assert result.hidden_params["response_cost"] > 0
    assert result.usage.cost == result.hidden_params["response_cost"]
    assert logging_obj.response_cost_calculator(result=result) == pytest.approx(result.usage.cost)


@pytest.mark.parametrize("call_type", ["completion", "acompletion"])
def test_update_response_metadata_keeps_usage_cost_off_a_chat_completion_served_through_responses(call_type: str):
    result, _ = _stamped_responses_result(call_type)

    assert result.hidden_params["response_cost"] > 0
    assert result.usage.cost is None, result.usage


class _CannedChatClient(AsyncHTTPHandler):
    async def post(self, url: str, *args: object, **kwargs: object) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "us.openai.gpt-6.1-sol",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            request=httpx.Request("POST", url),
        )


@pytest.mark.parametrize(
    ("deployment_hosts", "expected_api_base"),
    [
        (
            {
                "api_base": "https://gateway.example.com/openai/v1/chat/completions",
                "aws_bedrock_runtime_endpoint": "https://runtime.example.com",
            },
            "https://runtime.example.com",
        ),
        (
            {"api_base": "https://gateway.example.com/openai/v1/chat/completions"},
            "https://gateway.example.com/openai/v1/chat/completions",
        ),
        ({"api_base": "https://gateway.example.com"}, "https://gateway.example.com"),
        ({"aws_bedrock_runtime_endpoint": "https://runtime.example.com"}, None),
        (
            {
                "api_base": "https://gateway.example.com",
                "aws_bedrock_runtime_endpoint": "https://svc:s3cret@runtime.example.com:8443",
            },
            "https://runtime.example.com:8443",
        ),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_reported_api_base_names_the_host_called(
    monkeypatch: pytest.MonkeyPatch, deployment_hosts: dict[str, str], expected_api_base: str | None
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    response: Final = await litellm.acompletion(
        model="bedrock/us.openai.gpt-6.1-sol",
        messages=[{"role": "user", "content": "hi"}],
        aws_region_name="us-east-1",
        aws_access_key_id="test-key-id",
        aws_secret_access_key="test-secret",
        client=_CannedChatClient(),
        **deployment_hosts,
    )

    assert response._hidden_params["api_base"] == expected_api_base


def _logged_call(
    model: str, call_type: str, deployment: dict[str, str], called_url: str | None, custom_llm_provider: str
) -> Logging:
    logging_obj: Final = Logging(
        model=model,
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=datetime.datetime(2026, 12, 15, 12, 0, 0),
        litellm_call_id="vertex-reported-api-base",
        function_id="f",
    )
    logging_obj.update_environment_variables(
        model=model, litellm_params=dict(deployment), optional_params={}, custom_llm_provider=custom_llm_provider
    )
    return logging_obj


def _reported_api_base_of(
    logging_obj: Logging, model: str, request: dict[str, object], cache_hit: bool = False
) -> object:
    result: Final = HttpxBinaryResponseContent(httpx.Response(200, content=b"audio"))
    update_response_metadata(
        result=result,
        logging_obj=logging_obj,
        model=model,
        kwargs=dict(request),
        start_time=datetime.datetime(2026, 12, 15, 12, 0, 0),
        end_time=datetime.datetime(2026, 12, 15, 12, 0, 1),
        cache_hit=cache_hit,
    )
    return result.hidden_params.get("api_base")


def _call_reported_api_base(
    model: str,
    call_type: str,
    deployment: dict[str, str],
    called_url: str | None,
    custom_llm_provider: str = "vertex_ai",
    cache_hit: bool = False,
) -> tuple[object, object]:
    logging_obj: Final = _logged_call(model, call_type, deployment, called_url, custom_llm_provider)
    if not cache_hit:
        logging_obj.pre_call(
            input=[], api_key="", additional_args={} if called_url is None else {"api_base": called_url}
        )
    reported: Final = _reported_api_base_of(logging_obj, model, dict(deployment), cache_hit)
    return reported, logging_obj.model_call_details["litellm_params"].get("api_base")


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "vertex_ai_beta"])
@pytest.mark.parametrize(
    ("model", "call_type", "deployment", "called_url"),
    [
        (
            "vertex_ai/chirp",
            "aspeech",
            {"vertex_project": "proj", "vertex_location": "eu"},
            "https://eu-texttospeech.googleapis.com/v1/text:synthesize",
        ),
        (
            "vertex_ai/chirp",
            "speech",
            {"vertex_project": "proj", "vertex_location": "global"},
            "https://texttospeech.googleapis.com/v1/text:synthesize",
        ),
        (
            "vertex_ai/chirp",
            "aspeech",
            {"vertex_project": "proj"},
            "https://texttospeech.googleapis.com/v1/text:synthesize",
        ),
        (
            "vertex_ai/gemini-3.8-flash",
            "acompletion",
            {"vertex_project": "proj", "vertex_location": "global"},
            "https://aiplatform.googleapis.com/v1/projects/proj/locations/global/publishers/google/models/"
            "gemini-3.8-flash:generateContent",
        ),
    ],
)
def test_vertex_reported_api_base_matches_the_logged_url_called(
    model: str, call_type: str, deployment: dict[str, str], called_url: str, custom_llm_provider: str
) -> None:
    reported, logged = _call_reported_api_base(model, call_type, deployment, called_url, custom_llm_provider)

    assert reported == logged == called_url


_MODEL_PATH_API_BASE: Final = (
    "https://psc.example.internal/v1/projects/proj/locations/us-central1/publishers/google/models/gemini-2.5-flash"
)


@pytest.mark.parametrize(
    ("model", "call_type", "api_base", "called_url"),
    [
        (
            "vertex_ai/chirp",
            "aspeech",
            "https://tts-gateway.example.com",
            "https://tts-gateway.example.com/v1/text:synthesize",
        ),
        ("vertex_ai/gemini-2.5-flash", "acompletion", _MODEL_PATH_API_BASE, f"{_MODEL_PATH_API_BASE}:generateContent"),
        ("vertex_ai/gemini-2.5-flash", "acompletion", f"{_MODEL_PATH_API_BASE}/", f"{_MODEL_PATH_API_BASE}:predict"),
    ],
)
def test_vertex_reported_api_base_keeps_the_deployment_api_base_the_call_went_to(
    model: str, call_type: str, api_base: str, called_url: str
) -> None:
    deployment: Final = {"vertex_project": "proj", "vertex_location": "us-central1", "api_base": api_base}

    reported, _ = _call_reported_api_base(model, call_type, deployment, called_url)

    assert reported == api_base


@pytest.mark.parametrize(
    "called_url",
    [
        f"{_MODEL_PATH_API_BASE}-lite:generateContent",
        _MODEL_PATH_API_BASE.replace("psc.example.internal", "psc.example.internal:8443") + ":generateContent",
        _MODEL_PATH_API_BASE.replace("https://", "http://") + ":generateContent",
        _MODEL_PATH_API_BASE.replace("psc.example.internal", "other.example.internal") + ":generateContent",
    ],
)
def test_vertex_reported_api_base_names_the_called_url_when_it_left_the_deployment_api_base(called_url: str) -> None:
    deployment: Final = {"vertex_project": "proj", "vertex_location": "us-central1", "api_base": _MODEL_PATH_API_BASE}

    reported, logged = _call_reported_api_base("vertex_ai/gemini-2.5-flash", "acompletion", deployment, called_url)

    assert reported == logged == called_url


def test_vertex_reported_api_base_drops_the_username_and_password_of_a_proxy_wide_api_base() -> None:
    userinfo: Final = ":".join(("gateway-user", "gateway-" + "secret"))
    called_path: Final = (
        "/v1/projects/proj/locations/us-central1/publishers/google/models/gemini-2.5-flash:generateContent"
    )
    called_url: Final = f"https://{userinfo}@vertex-gateway.example.com:8443{called_path}"
    deployment: Final = {"vertex_project": "proj", "vertex_location": "us-central1"}

    reported, logged = _call_reported_api_base("vertex_ai/gemini-2.5-flash", "acompletion", deployment, called_url)

    assert logged == called_url
    assert reported == f"https://vertex-gateway.example.com:8443{called_path}"


def test_vertex_reported_api_base_keeps_the_guess_when_the_call_logged_no_url() -> None:
    deployment: Final = {"vertex_project": "proj", "vertex_location": "us-central1"}

    reported, _ = _call_reported_api_base("vertex_ai/chat-bison", "acompletion", deployment, None)

    assert reported is not None
    assert reported == get_api_base(model="vertex_ai/chat-bison", optional_params=deployment)


def test_vertex_reported_api_base_keeps_the_guess_on_a_cache_hit_without_a_deployment_api_base() -> None:
    deployment: Final = {"vertex_project": "proj", "vertex_location": "us-central1"}

    reported, _ = _call_reported_api_base(
        "vertex_ai/gemini-3.8-flash", "acompletion", deployment, None, cache_hit=True
    )

    assert reported is not None
    assert reported == get_api_base(model="vertex_ai/gemini-3.8-flash", optional_params=deployment)


@pytest.mark.parametrize("base_key", ["api_base", "base_url"])
@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "vertex_ai_beta"])
def test_vertex_reported_api_base_keeps_the_deployment_api_base_on_a_cache_hit(
    custom_llm_provider: str, base_key: str
) -> None:
    deployment: Final = {
        "vertex_project": "proj",
        "vertex_location": "us-central1",
        base_key: "https://us-central1-aiplatform.googleapis.com",
    }

    reported, _ = _call_reported_api_base(
        "vertex_ai/gemini-2.5-flash-lite", "acompletion", deployment, None, custom_llm_provider, cache_hit=True
    )

    assert reported == "https://us-central1-aiplatform.googleapis.com"


_GLOBAL_FLASH_URL: Final = (
    "https://aiplatform.googleapis.com/v1/projects/proj/locations/global/publishers/google/models/"
    "gemini-3.8-flash:generateContent"
)


@pytest.mark.parametrize(
    ("model", "deployment", "racer_model", "racer_provider", "racer_url"),
    [
        ("openai/gpt-5.4-mini", {}, "vertex_ai/gemini-3.8-flash", "vertex_ai", _GLOBAL_FLASH_URL),
        (
            "vertex_ai/gemini-2.5-flash-lite",
            {"vertex_project": "proj", "vertex_location": "us-central1"},
            "vertex_ai/gemini-3.8-flash",
            "vertex_ai",
            _GLOBAL_FLASH_URL,
        ),
    ],
)
@pytest.mark.parametrize("fastest_response", [True, "true", 1])
def test_reported_api_base_of_a_fastest_response_racer_ignores_the_url_another_racer_logged(
    model: str,
    deployment: dict[str, str],
    racer_model: str,
    racer_provider: str,
    racer_url: str,
    fastest_response: object,
) -> None:
    shared_logging_obj: Final = _logged_call(racer_model, "acompletion", {}, racer_url, racer_provider)
    shared_logging_obj.pre_call(input=[], api_key="", additional_args={"api_base": racer_url})
    request: Final[dict[str, object]] = {**deployment, "fastest_response": fastest_response}

    reported: Final = _reported_api_base_of(shared_logging_obj, model, request)

    assert reported is not None
    assert reported == get_api_base(model=model, optional_params=request)


@pytest.mark.parametrize("fastest_response", [True, "true", 1])
def test_bedrock_reported_api_base_of_a_fastest_response_request_names_the_runtime_host_called(
    fastest_response: object,
) -> None:
    model: Final = "bedrock/us.openai.gpt-6.1-sol"
    deployment: Final = {
        "api_base": "https://gateway.example.com",
        "aws_bedrock_runtime_endpoint": "https://runtime.example.com",
    }
    logging_obj: Final = _logged_call(model, "acompletion", deployment, None, "bedrock")
    logging_obj.pre_call(
        input=[], api_key="", additional_args={"api_base": f"https://runtime.example.com/model/{model}/converse"}
    )

    reported: Final = _reported_api_base_of(logging_obj, model, {**deployment, "fastest_response": fastest_response})

    assert reported == "https://runtime.example.com"


def test_reported_api_base_of_a_provider_without_a_called_url_rule_stays_the_configured_one() -> None:
    reported, _ = _call_reported_api_base(
        "azure/gpt-6.1",
        "acompletion",
        {"api_base": "https://gateway.example.com/openai"},
        "https://eastus.api.cognitive.microsoft.com/openai/deployments/gpt-6.1/chat/completions",
        custom_llm_provider="azure",
    )

    assert reported == "https://gateway.example.com/openai"
