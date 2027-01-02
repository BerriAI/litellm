import asyncio
import json
import os
import threading
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2 as httpx
import pytest
import respx

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.langsmith import LangsmithLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.integrations.langsmith import LangsmithQueueObject

CALLER_RUN_ID: Final = "6f9619ff-8b86-4011-b42d-00c04fc964ff"
OTHER_RUN_ID: Final = "0b8a2a5e-2f0b-4c0e-9f43-5d6c1b7a9e21"


class OtherLibraryUuid:
    """A UUID from a library such as uuid_utils, which the LangSmith SDK uses and which is no uuid.UUID subclass."""

    hex: Final = CALLER_RUN_ID.replace("-", "")

    def __str__(self) -> str:
        return CALLER_RUN_ID


@pytest.fixture
def reset_redact_flag():
    """Reset redact_user_api_key_info between tests so global state doesn't leak."""
    original = litellm.redact_user_api_key_info
    yield
    litellm.redact_user_api_key_info = original


class TestLangsmithLoggerInit:
    """Sampling rate comes from the constructor when set, otherwise a float env var, otherwise 1.0."""

    @patch.dict(os.environ, {"LANGSMITH_SAMPLING_RATE": "1"}, clear=False)
    def test_langsmith_sampling_rate_parameter_respected_with_valid_env(self):
        """Test that langsmith_sampling_rate parameter is properly set when env var condition is met."""
        sampling_rate = 0.5
        logger = LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
            langsmith_sampling_rate=sampling_rate,
        )

        assert logger.sampling_rate == sampling_rate, (
            f"Expected sampling_rate to be {sampling_rate}, got {logger.sampling_rate}"
        )

    @patch.dict(os.environ, {}, clear=True)
    def test_langsmith_sampling_rate_parameter_respected_without_env(self):
        logger: Final = LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
            langsmith_sampling_rate=0.25,
        )

        assert logger.sampling_rate == 0.25

    @patch.dict(os.environ, {"LANGSMITH_SAMPLING_RATE": "1"}, clear=False)
    def test_langsmith_sampling_rate_zero_parameter_overrides_env(self):
        logger = LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
            langsmith_sampling_rate=0.0,
        )

        assert logger.sampling_rate == 0.0

    @patch.dict(os.environ, {"LANGSMITH_SAMPLING_RATE": "1"}, clear=False)
    def test_langsmith_sampling_rate_from_integer_env_var(self):
        """Test that sampling rate uses environment variable when parameter not provided and env var is integer."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger.sampling_rate == 1.0, f"Expected sampling_rate to be 1.0 from env var, got {logger.sampling_rate}"

    @pytest.mark.parametrize(
        ("env_value", "expected"),
        [("0.25", 0.25), (" 0.8 ", 0.8), ("0.0", 0.0), ("0", 0.0)],
    )
    def test_langsmith_sampling_rate_fractional_env_var_respected(self, monkeypatch, env_value, expected):
        monkeypatch.setenv("LANGSMITH_SAMPLING_RATE", env_value)

        logger: Final = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger.sampling_rate == expected

    @pytest.mark.asyncio
    async def test_langsmith_fractional_env_sampling_rate_skips_unsampled_requests(self, monkeypatch):
        monkeypatch.setenv("LANGSMITH_SAMPLING_RATE", "0.25")
        logger: Final = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        with patch("litellm.integrations.langsmith.random.random", side_effect=[0.9, 0.1]):
            for tag in ("unsampled", "sampled"):
                await logger.async_log_success_event(
                    {
                        "litellm_params": {"metadata": {}},
                        "standard_logging_object": {
                            "id": tag,
                            "response": {"choices": [{"message": {"content": "hi"}}]},
                            "metadata": {},
                            "startTime": 1.0,
                            "endTime": 2.0,
                            "request_tags": [tag],
                            "error_str": None,
                            "status": "success",
                        },
                    },
                    None,
                    None,
                    None,
                )

        assert [queued["data"]["tags"] for queued in logger.log_queue] == [["sampled"]]

    @pytest.mark.parametrize("env_value", ["-0.25", "1.5", "nan", "inf", "-inf"])
    def test_langsmith_sampling_rate_out_of_range_env_var_traces_every_request(self, monkeypatch, env_value):
        monkeypatch.setenv("LANGSMITH_SAMPLING_RATE", env_value)

        logger: Final = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger.sampling_rate == 1.0

    @patch.dict(os.environ, {}, clear=True)
    def test_langsmith_sampling_rate_default_value(self):
        """Test that sampling rate defaults to 1.0 when no parameter or env var provided."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger.sampling_rate == 1.0, f"Expected default sampling_rate to be 1.0, got {logger.sampling_rate}"

    @patch.dict(os.environ, {"LANGSMITH_SAMPLING_RATE": "invalid"}, clear=False)
    def test_langsmith_sampling_rate_invalid_env_var_defaults(self):
        """Test that invalid environment variable falls back to default value."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger.sampling_rate == 1.0, (
            f"Expected sampling_rate to default to 1.0 with invalid env var, got {logger.sampling_rate}"
        )

    @patch.dict(os.environ, {"LANGSMITH_SAMPLING_RATE": ""}, clear=False)
    def test_langsmith_sampling_rate_empty_env_var_defaults(self):
        """Test that empty environment variable falls back to default value."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger.sampling_rate == 1.0, (
            f"Expected sampling_rate to default to 1.0 with empty env var, got {logger.sampling_rate}"
        )

    def test_langsmith_sampling_rate_attribute_exists(self):
        """Test that the sampling_rate attribute is always set on the logger instance."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert hasattr(logger, "sampling_rate"), "LangsmithLogger should have sampling_rate attribute"
        assert isinstance(logger.sampling_rate, float), (
            f"sampling_rate should be a float, got {type(logger.sampling_rate)}"
        )
        assert logger.sampling_rate >= 0.0, f"sampling_rate should be non-negative, got {logger.sampling_rate}"

    @patch.object(LangsmithLogger, "_start_periodic_flush_task", return_value=None)
    def test_langsmith_init_skips_periodic_flush_without_running_loop(self, mock_start_periodic_flush_task):
        """Test that sync initialization leaves the periodic flush task unset."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")

        assert logger is not None
        mock_start_periodic_flush_task.assert_called_once()
        assert logger._flush_task is None

    @patch("asyncio.get_running_loop", side_effect=RuntimeError("no running event loop"))
    def test_start_periodic_flush_task_returns_none_without_running_loop(self, mock_get_running_loop):
        """Test that helper returns None when no running event loop exists."""
        with patch.object(LangsmithLogger, "_start_periodic_flush_task", return_value=None):
            logger = LangsmithLogger(
                langsmith_api_key="test-key",
                langsmith_project="test-project",
            )

        mock_get_running_loop.reset_mock()

        assert logger._start_periodic_flush_task() is None
        mock_get_running_loop.assert_called_once()

    @pytest.mark.asyncio
    async def test_langsmith_init_starts_periodic_flush_with_running_loop(self):
        """Test that init schedules periodic flush when a running loop exists."""
        logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project", flush_interval=0.01)
        batch_sent = asyncio.Event()
        logger.async_send_batch = AsyncMock(side_effect=batch_sent.set)
        logger.log_queue.append({"id": "run-id"})

        flush_task = logger._flush_task
        assert isinstance(flush_task, asyncio.Task)
        await asyncio.wait_for(batch_sent.wait(), timeout=5)
        flush_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await flush_task

    @pytest.mark.asyncio
    async def test_async_log_success_event_lazily_starts_periodic_flush(self):
        """Test that async logging lazily starts periodic flush after sync init."""
        with patch.object(LangsmithLogger, "_start_periodic_flush_task", return_value=None):
            logger = LangsmithLogger(
                langsmith_api_key="test-key",
                langsmith_project="test-project",
            )
        logger._get_sampling_rate_to_use_for_request = MagicMock(return_value=1.0)
        logger._get_credentials_to_use_for_request = MagicMock(return_value=logger.default_credentials)
        logger._prepare_log_data = MagicMock(return_value={"id": "run-id"})
        logger._start_periodic_flush_task = MagicMock(return_value=MagicMock())

        await logger.async_log_success_event({}, {}, None, None)

        logger._start_periodic_flush_task.assert_called_once()
        assert len(logger.log_queue) == 1

    @pytest.mark.asyncio
    async def test_async_log_failure_event_lazily_starts_periodic_flush(self):
        """Test that async failure logging lazily starts periodic flush after sync init."""
        with patch.object(LangsmithLogger, "_start_periodic_flush_task", return_value=None):
            logger = LangsmithLogger(
                langsmith_api_key="test-key",
                langsmith_project="test-project",
            )
        logger._get_sampling_rate_to_use_for_request = MagicMock(return_value=1.0)
        logger._get_credentials_to_use_for_request = MagicMock(return_value=logger.default_credentials)
        logger._prepare_log_data = MagicMock(return_value={"id": "run-id"})
        logger._start_periodic_flush_task = MagicMock(return_value=MagicMock())

        await logger.async_log_failure_event({}, {}, None, None)

        logger._start_periodic_flush_task.assert_called_once()
        assert len(logger.log_queue) == 1


class TestLangsmithBatchSerialization:
    async def _logger(self, transport_handler, tenant_id=None):
        logger = LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
            langsmith_base_url="https://api.smith.langchain.com",
            langsmith_tenant_id=tenant_id,
        )
        if logger._flush_task is not None:
            logger._flush_task.cancel()
        handler = AsyncHTTPHandler()
        await handler.client.aclose()
        handler.client = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
        logger.async_httpx_client = handler
        return logger

    @staticmethod
    def _capturing_transport(captured):
        async def handle(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, request=request, json={"ok": True})

        return handle

    def _queue(self, logger, extra):
        return [
            LangsmithQueueObject(
                data={"id": "run-1", "name": "LLMRun", "extra": extra},
                credentials=logger.default_credentials,
            )
        ]

    @pytest.mark.asyncio
    async def test_datetime_and_decimal_metadata_reach_langsmith_as_strings(self):
        captured: list[httpx.Request] = []  # mutable-ok: transport capture buffer
        logger = await self._logger(self._capturing_transport(captured))
        logger.log_queue = self._queue(
            logger,
            {
                "created_at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
                "spend": Decimal("0.0042"),
            },
        )

        await logger.async_send_batch()

        assert len(captured) == 1, "batch was dropped instead of being sent"
        body = json.loads(captured[0].content)
        assert body["post"][0]["extra"] == {
            "created_at": "2026-01-02 03:04:05+00:00",
            "spend": "0.0042",
        }
        await logger.async_httpx_client.client.aclose()

    @pytest.mark.asyncio
    async def test_nan_metadata_is_dropped_instead_of_shipping_invalid_json(self):
        captured: list[httpx.Request] = []  # mutable-ok: transport capture buffer
        logger = await self._logger(self._capturing_transport(captured))
        logger.log_queue = self._queue(logger, {"score": float("nan")})

        await logger.async_send_batch()

        assert captured == [], (
            "nan metadata must abort the batch: a bare NaN token is invalid JSON and LangSmith rejects it"
        )
        await logger.async_httpx_client.client.aclose()

    @pytest.mark.asyncio
    async def test_batch_declares_json_content_type(self):
        captured: list[httpx.Request] = []  # mutable-ok: transport capture buffer
        logger = await self._logger(self._capturing_transport(captured))
        logger.log_queue = self._queue(logger, {"model": "gpt-4.1-mini"})

        await logger.async_send_batch()

        assert captured[0].headers["content-type"] == "application/json", (
            "a content= body carries no implicit content type; LangSmith refuses it without this header"
        )
        assert captured[0].url.path.endswith("/api/v1/runs/batch")
        assert captured[0].headers["x-api-key"] == "test-key"
        assert "x-tenant-id" not in captured[0].headers
        await logger.async_httpx_client.client.aclose()

    @pytest.mark.asyncio
    async def test_tenant_id_is_forwarded_on_the_batch_request(self):
        captured: list[httpx.Request] = []  # mutable-ok: transport capture buffer
        logger = await self._logger(self._capturing_transport(captured), tenant_id="tenant-1")
        logger.log_queue = self._queue(logger, {"model": "gpt-4.1-mini"})

        await logger.async_send_batch()

        assert captured[0].headers["x-tenant-id"] == "tenant-1"
        await logger.async_httpx_client.client.aclose()

    @pytest.mark.asyncio
    async def test_langsmith_error_response_does_not_propagate(self):
        captured: list[httpx.Request] = []  # mutable-ok: transport capture buffer

        async def reject(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(422, request=request, text="bad run")

        logger = await self._logger(reject)
        logger.log_queue = self._queue(logger, {"model": "gpt-4.1-mini"})

        await logger.async_send_batch()

        assert len(captured) == 1, "the batch never left the process"
        await logger.async_httpx_client.client.aclose()


class TestLangsmithPrepareLogData:
    """Regression test for #24001: _prepare_log_data must inject
    usage_metadata into outputs so LangSmith's Cost column is populated."""

    @patch("asyncio.create_task")
    @patch.dict(os.environ, {"LANGSMITH_SAMPLING_RATE": "1"}, clear=False)
    def test_outputs_contain_usage_metadata(self, mock_create_task):
        logger = LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
        )

        payload = {
            "id": "test-id",
            "response": {"choices": [{"message": {"content": "hi"}}]},
            "metadata": {},
            "startTime": 1.0,
            "endTime": 2.0,
            "request_tags": [],
            "error_str": None,
            "status": "success",
            "response_cost": 0.0042,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        }

        kwargs = {
            "litellm_params": {"metadata": {}},
            "standard_logging_object": payload,
        }

        credentials = {
            "LANGSMITH_API_KEY": "test-key",
            "LANGSMITH_PROJECT": "test-project",
            "LANGSMITH_BASE_URL": "https://api.smith.langchain.com",
        }

        data = logger._prepare_log_data(
            kwargs=kwargs,
            response_obj=None,
            start_time=1.0,
            end_time=2.0,
            credentials=credentials,
        )

        assert "usage_metadata" in data["outputs"]
        um = data["outputs"]["usage_metadata"]
        assert um["total_cost"] == 0.0042
        assert um["input_tokens"] == 100
        assert um["output_tokens"] == 50
        assert um["total_tokens"] == 150


class TestLangsmithRedactUserApiKeyInfo:
    """Verify litellm.redact_user_api_key_info is honored for LangSmith."""

    def _logger(self):
        return LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
        )

    def _metadata_with_user_api_key_fields(self):
        return {
            "user_api_key_hash": "abc123",
            "user_api_key_alias": "engineer-key",
            "user_api_key_user_id": "default_user_id",
            "user_api_key_team_id": "team-uuid",
            "user_api_key_team_alias": "GNT",
            "user_api_key_request_route": "/chat/completions",
            "user_api_key_spend": 1.64,
            "model": "gpt-4",
            "requester_metadata": {
                "user_api_key_team_id": "team-uuid",
                "user_api_key_user_id": "default_user_id",
                "session_id": "sess-1",
            },
        }

    def test_redact_disabled_keeps_user_api_key_fields(self, reset_redact_flag):
        """Flag off: user_api_key_* fields are preserved (no behavior change)."""
        litellm.redact_user_api_key_info = False
        logger = self._logger()
        metadata = self._metadata_with_user_api_key_fields()

        extra = logger._build_extra_metadata(metadata)

        assert extra["user_api_key_hash"] == "abc123"
        assert extra["user_api_key_team_id"] == "team-uuid"
        assert extra["requester_metadata"]["user_api_key_user_id"] == "default_user_id"

    def test_redact_enabled_strips_top_level_user_api_key_fields(self, reset_redact_flag):
        """Flag on: top-level user_api_key_* keys removed; other keys preserved."""
        litellm.redact_user_api_key_info = True
        logger = self._logger()
        metadata = self._metadata_with_user_api_key_fields()

        extra = logger._build_extra_metadata(metadata)

        for key in (
            "user_api_key_hash",
            "user_api_key_alias",
            "user_api_key_user_id",
            "user_api_key_team_id",
            "user_api_key_team_alias",
            "user_api_key_request_route",
            "user_api_key_spend",
        ):
            assert key not in extra, f"{key} should be redacted at top level"
        assert extra["model"] == "gpt-4"

    def test_redact_enabled_strips_nested_requester_metadata(self, reset_redact_flag):
        """Flag on: nested requester_metadata.user_api_key_* removed; session_id still lifted."""
        litellm.redact_user_api_key_info = True
        logger = self._logger()
        metadata = self._metadata_with_user_api_key_fields()

        extra = logger._build_extra_metadata(metadata)

        nested = extra["requester_metadata"]
        assert "user_api_key_team_id" not in nested
        assert "user_api_key_user_id" not in nested
        assert nested["session_id"] == "sess-1"
        assert extra["session_id"] == "sess-1"

    def test_redact_enabled_strips_user_api_key_info_from_inputs(self, reset_redact_flag):
        """
        Regression (LIT-4306): `inputs` is the whole StandardLoggingPayload, so
        `redact_user_api_key_info` has to cover `inputs.metadata` the same way it
        covers `extra` - including the nested `requester_metadata` copy. Before
        the fix `extra` was redacted and `inputs` shipped every user_api_key_*
        field verbatim.
        """
        litellm.redact_user_api_key_info = True
        logger = self._logger()
        metadata = self._metadata_with_user_api_key_fields()
        metadata["user_api_key_auth_metadata"] = {"priority": "high"}
        payload = {
            "id": "run-1",
            "response": {"choices": []},
            "metadata": metadata,
            "startTime": 1.0,
            "endTime": 2.0,
            "request_tags": [],
            "error_str": None,
            "status": "success",
            "response_cost": 0.0,
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }
        credentials = {
            "LANGSMITH_API_KEY": "test-key",
            "LANGSMITH_PROJECT": "test-project",
            "LANGSMITH_BASE_URL": "https://api.smith.langchain.com",
        }

        data = logger._prepare_log_data(
            kwargs={"litellm_params": {"metadata": metadata}, "standard_logging_object": payload},
            response_obj=None,
            start_time=1.0,
            end_time=2.0,
            credentials=credentials,
        )

        inputs_metadata = data["inputs"]["metadata"]
        assert [k for k in inputs_metadata if k.startswith("user_api_key")] == []
        assert [k for k in inputs_metadata["requester_metadata"] if k.startswith("user_api_key")] == []
        # inputs and extra must agree - they go through the same redaction now
        assert [k for k in data["extra"] if k.startswith("user_api_key")] == []
        # non-identity payload is untouched
        assert inputs_metadata["model"] == "gpt-4"
        assert inputs_metadata["requester_metadata"]["session_id"] == "sess-1"
        assert data["inputs"]["total_tokens"] == 2
        # the shared standard_logging_object other loggers read is not mutated
        assert "user_api_key_hash" in payload["metadata"]
        assert "user_api_key_user_id" in payload["metadata"]["requester_metadata"]

    def test_redact_disabled_keeps_user_api_key_info_in_inputs(self, reset_redact_flag):
        """Flag off: the identity fields stay. The flag governs them, not this fix."""
        litellm.redact_user_api_key_info = False
        logger = self._logger()
        metadata = self._metadata_with_user_api_key_fields()
        payload = {
            "id": "run-1",
            "response": {"choices": []},
            "metadata": metadata,
            "startTime": 1.0,
            "endTime": 2.0,
            "request_tags": [],
            "error_str": None,
            "status": "success",
            "response_cost": 0.0,
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }

        data = logger._prepare_log_data(
            kwargs={"litellm_params": {"metadata": metadata}, "standard_logging_object": payload},
            response_obj=None,
            start_time=1.0,
            end_time=2.0,
            credentials={
                "LANGSMITH_API_KEY": "test-key",
                "LANGSMITH_PROJECT": "test-project",
                "LANGSMITH_BASE_URL": "https://api.smith.langchain.com",
            },
        )

        assert data["inputs"]["metadata"]["user_api_key_hash"] == "abc123"


class TestLangsmithRootRunIdConsistency:
    """Regression tests for LIT-5878 / #37269.

    A request that carries a session/trace header (e.g. x-claude-code-session-id)
    fans the header value out into litellm metadata as both trace_id and
    session_id. LangSmith then rejected the whole ingest batch twice over:
    a root run whose trace_id does not match the run id embedded in dotted_order
    (400), and a run-body session_id that does not reference an existing tracer
    session (404, or 422 for non-UUID values).
    """

    def _prepare(self, request_metadata):
        payload = {
            "id": "slp-1",
            "response": {"choices": []},
            "metadata": {},
            "startTime": 1.0,
            "endTime": 2.0,
            "request_tags": [],
            "error_str": None,
            "status": "success",
            "response_cost": 0.0,
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
        }
        logger = LangsmithLogger(
            langsmith_api_key="test-key",
            langsmith_project="test-project",
        )
        return logger._prepare_log_data(
            kwargs={
                "litellm_params": {"metadata": request_metadata},
                "standard_logging_object": payload,
            },
            response_obj=None,
            start_time=1.0,
            end_time=2.0,
            credentials={
                "LANGSMITH_API_KEY": "test-key",
                "LANGSMITH_PROJECT": "test-project",
                "LANGSMITH_BASE_URL": "https://api.smith.langchain.com",
            },
        )

    def test_header_derived_ids_yield_self_consistent_root_run(self):
        header_value = "ed29c3bb-44fa-4eec-9b7b-fecaa3e82d64"
        data = self._prepare({"trace_id": header_value, "session_id": header_value})

        assert data["trace_id"] == data["id"]
        assert data["trace_id"] != header_value
        assert data["dotted_order"].endswith(data["id"])
        assert len(data["dotted_order"]) == 22 + len(data["id"])
        assert "session_id" not in data

    def test_distinct_session_id_is_still_forwarded(self):
        data = self._prepare({"session_id": "11111111-2222-3333-4444-555555555555"})

        assert data["session_id"] == "11111111-2222-3333-4444-555555555555"

    def test_trace_id_only_root_run_is_overridden(self):
        data = self._prepare({"trace_id": "ed29c3bb-44fa-4eec-9b7b-fecaa3e82d64"})

        assert data["trace_id"] == data["id"]
        assert data["trace_id"] != "ed29c3bb-44fa-4eec-9b7b-fecaa3e82d64"
        assert data["dotted_order"].endswith(data["id"])

    def test_root_run_without_caller_ids_is_self_consistent(self):
        data = self._prepare({})

        assert data["trace_id"] == data["id"]
        assert data["dotted_order"].endswith(data["id"])

    def test_child_run_keeps_caller_trace_id(self):
        data = self._prepare(
            {
                "trace_id": "trace-1",
                "parent_run_id": "parent-1",
                "run_id": CALLER_RUN_ID,
            }
        )

        assert data["trace_id"] == "trace-1"
        assert data["id"] == CALLER_RUN_ID
        assert data["parent_run_id"] == "parent-1"

    def test_child_run_without_dotted_order_gets_one_running_from_its_trace_through_its_parent(self) -> None:
        """LangSmith answers 400 "dotted_order must contain at least two parts for child runs" to a child whose
        dotted_order is only its own segment, drops every other run in that batch with it, and accepts a chain minted
        from the trace, parent, and run ids (checked against api.smith.langchain.com on 2026-12-24)."""
        nested = self._prepare({"trace_id": "trace-1", "parent_run_id": "parent-1", "run_id": CALLER_RUN_ID})
        under_root = self._prepare({"trace_id": "trace-1", "parent_run_id": "trace-1", "run_id": OTHER_RUN_ID})

        assert [segment.split("Z", 1)[1] for segment in nested["dotted_order"].split(".")] == [
            "trace-1",
            "parent-1",
            CALLER_RUN_ID,
        ]
        assert [segment.split("Z", 1)[1] for segment in under_root["dotted_order"].split(".")] == [
            "trace-1",
            OTHER_RUN_ID,
        ]
        assert (under_root["trace_id"], under_root["parent_run_id"]) == ("trace-1", "trace-1")

    def test_child_run_with_caller_dotted_order_keeps_caller_parent_and_trace(self) -> None:
        dotted = f"20260820T000000000000Ztrace-1.20260820T000001000000Z{CALLER_RUN_ID}"
        data = self._prepare(
            {
                "trace_id": "trace-1",
                "parent_run_id": "trace-1",
                "run_id": CALLER_RUN_ID,
                "dotted_order": dotted,
            }
        )

        assert data["trace_id"] == "trace-1"
        assert data["id"] == CALLER_RUN_ID
        assert data["parent_run_id"] == "trace-1"
        assert data["dotted_order"] == dotted

    def test_run_with_a_parent_but_no_trace_posts_as_a_self_consistent_root(self) -> None:
        data = self._prepare({"parent_run_id": "parent-1", "run_id": CALLER_RUN_ID})

        assert "parent_run_id" not in data
        assert data["id"] == CALLER_RUN_ID
        assert data["trace_id"] == CALLER_RUN_ID
        assert data["dotted_order"].endswith(CALLER_RUN_ID)
        assert "." not in data["dotted_order"]

    @pytest.mark.parametrize(
        "run_ids",
        [
            {"run_id": "my-request-42"},
            {"run_id": 42},
            {"id": ["a"]},
            {"run_id": CALLER_RUN_ID + "-extra"},
            {"run_id": int("1" * 32)},
            {"id": "my-request-42", "run_id": "my-request-43"},
            {"run_id": " " + CALLER_RUN_ID.replace("-", "")[1:]},
            {"run_id": "+" + CALLER_RUN_ID.replace("-", "")[1:]},
            {"run_id": CALLER_RUN_ID.replace("-", "")[:4] + "_" + CALLER_RUN_ID.replace("-", "")[5:]},
            {"id": "", "run_id": CALLER_RUN_ID},
            {"id": None, "run_id": CALLER_RUN_ID},
        ],
        ids=[
            "not-a-uuid",
            "int",
            "list",
            "uuid-with-a-suffix",
            "32-digit-int",
            "malformed-id-and-run-id",
            "space-and-31-hex-digits",
            "plus-and-31-hex-digits",
            "underscore-in-31-hex-digits",
            "empty-id-beside-a-valid-run-id",
            "null-id-beside-a-valid-run-id",
        ],
    )
    def test_a_caller_run_id_langsmith_would_refuse_is_replaced_with_a_minted_root_run(
        self, run_ids: Mapping[str, object]
    ) -> None:
        """LangSmith answers 422 and stores no run of the batch when one run's id is not a UUID."""
        data: Final = self._prepare(run_ids)

        assert str(uuid.UUID(data["id"])) == data["id"]
        assert data["id"] != self._prepare(run_ids)["id"]
        assert data["trace_id"] == data["id"]
        assert data["dotted_order"].endswith(data["id"])

    @pytest.mark.parametrize(
        "run_ids, expected",
        [
            ({"run_id": CALLER_RUN_ID.upper()}, CALLER_RUN_ID),
            ({"run_id": CALLER_RUN_ID.replace("-", "")}, CALLER_RUN_ID.replace("-", "")),
            ({"run_id": "{" + CALLER_RUN_ID + "}"}, CALLER_RUN_ID),
            ({"run_id": "urn:uuid:" + CALLER_RUN_ID}, CALLER_RUN_ID),
            ({"run_id": uuid.UUID(CALLER_RUN_ID)}, CALLER_RUN_ID),
            ({"run_id": OtherLibraryUuid()}, CALLER_RUN_ID),
            ({"id": CALLER_RUN_ID, "run_id": OTHER_RUN_ID}, CALLER_RUN_ID),
            ({"id": "my-request-42", "run_id": CALLER_RUN_ID}, CALLER_RUN_ID),
        ],
        ids=[
            "uppercase",
            "undashed",
            "braced",
            "urn",
            "uuid-object",
            "other-library-uuid-object",
            "id-wins-over-run-id",
            "malformed-id-falls-back-to-run-id",
        ],
    )
    def test_a_caller_run_id_langsmith_takes_names_the_run(self, run_ids: Mapping[str, object], expected: str) -> None:
        data: Final = json.loads(json.dumps(self._prepare(run_ids), default=str))

        assert data["id"] == expected
        assert data["trace_id"] == expected
        assert data["dotted_order"].endswith(expected)

    @pytest.mark.parametrize("value", [42, ["not", "a", "string"]], ids=["int", "list"])
    @pytest.mark.parametrize("key, field", [("run_name", "name"), ("project_name", "session_name")])
    def test_a_caller_name_langsmith_would_refuse_falls_back_to_the_default(
        self, key: str, field: str, value: object
    ) -> None:
        assert self._prepare({key: value})[field] == self._prepare({})[field]

    def test_a_null_project_name_still_reaches_langsmith_as_null(self) -> None:
        """LangSmith stores a run whose session_name is null in its default project, but refuses a null name."""
        assert self._prepare({"project_name": None})["session_name"] is None

    def test_a_null_run_name_falls_back_to_the_default(self) -> None:
        assert self._prepare({"run_name": None})["name"] == self._prepare({})["name"]

    @pytest.mark.parametrize("key, field", [("run_name", "name"), ("project_name", "session_name")])
    def test_a_caller_name_reaches_the_run(self, key: str, field: str) -> None:
        assert self._prepare({key: "checkout-agent"})[field] == "checkout-agent"

    def test_caller_supplied_dotted_order_and_trace_id_are_untouched(self):
        dotted = "20260820T000000000000Ztrace-1.20260820T000001000000Zrun-1"
        data = self._prepare(
            {
                "trace_id": "trace-1",
                "run_id": "run-1",
                "dotted_order": dotted,
            }
        )

        assert data["trace_id"] == "trace-1"
        assert data["dotted_order"] == dotted


@pytest.mark.asyncio
async def test_events_appended_during_flush_are_not_dropped():
    logger = LangsmithLogger(langsmith_api_key="test-key", langsmith_project="test-project")
    try:
        sent_batches: Final[list[list[dict[str, str]]]] = []
        late_event: Final = LangsmithQueueObject(credentials=logger.default_credentials, data={"id": "late"})

        async def fake_post(url: str, content: str, headers: dict[str, str]) -> MagicMock:
            if not sent_batches:
                logger.log_queue.append(late_event)
            sent_batches.append(json.loads(content)["post"])
            response = MagicMock()
            response.status_code = 200
            response.raise_for_status = MagicMock()
            return response

        logger.async_httpx_client = MagicMock(post=AsyncMock(side_effect=fake_post))
        logger.log_queue = [
            LangsmithQueueObject(credentials=logger.default_credentials, data={"id": "a"}),
            LangsmithQueueObject(credentials=logger.default_credentials, data={"id": "b"}),
        ]

        await logger.flush_queue()

        assert [e["id"] for e in sent_batches[0]] == ["a", "b"]
        assert logger.log_queue == [late_event]

        await logger.flush_queue()

        assert [e["id"] for e in sent_batches[1]] == ["late"]
        assert logger.log_queue == []
    finally:
        if logger._flush_task is not None:
            logger._flush_task.cancel()
            await asyncio.gather(logger._flush_task, return_exceptions=True)


class TestLangsmithRequestCredentials:
    @pytest.fixture
    def logger(self, monkeypatch: pytest.MonkeyPatch) -> LangsmithLogger:
        for name in ("LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_BASE_URL", "LANGSMITH_TENANT_ID"):
            monkeypatch.delenv(name, raising=False)
        return LangsmithLogger(
            langsmith_api_key="ctor-key",
            langsmith_project="ctor-project",
            langsmith_base_url="https://ctor.example",
            langsmith_tenant_id="ctor-tenant",
        )

    def test_constructor_credentials_apply_when_the_request_sets_none(self, logger: LangsmithLogger) -> None:
        assert (
            logger._get_credentials_to_use_for_request(kwargs={"standard_callback_dynamic_params": {}})
            == logger.default_credentials
        )

    def test_a_request_field_overrides_only_that_constructor_field(self, logger: LangsmithLogger) -> None:
        credentials: Final = logger._get_credentials_to_use_for_request(
            kwargs={"standard_callback_dynamic_params": {"langsmith_project": "team-project"}}
        )

        assert credentials == {**logger.default_credentials, "LANGSMITH_PROJECT": "team-project"}

    def test_a_request_with_its_own_key_never_goes_to_the_constructor_host_or_tenant(
        self, logger: LangsmithLogger
    ) -> None:
        credentials: Final = logger._get_credentials_to_use_for_request(
            kwargs={"standard_callback_dynamic_params": {"langsmith_api_key": "team-key"}}
        )

        assert credentials["LANGSMITH_API_KEY"] == "team-key"
        assert credentials["LANGSMITH_BASE_URL"] == "https://api.smith.langchain.com"
        assert credentials.get("LANGSMITH_TENANT_ID") is None


@pytest.mark.parametrize("inside_running_loop", [False, True])
def test_sync_logging_sends_each_event_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, inside_running_loop: bool
) -> None:
    batches: Final[list[list[str]]] = []

    def record(request: httpx.Request) -> httpx.Response:
        batches.append([run["name"] for run in json.loads(request.content)["post"]])
        return httpx.Response(200, json={})

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=record)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.async_httpx_client = AsyncHTTPHandler()
    logger.batch_size = 2

    def log(name: str) -> None:
        logger.log_success_event(_sync_event(name), None, datetime.now(), datetime.now())

    async def log_all_inside_a_loop() -> None:
        for name in ("a", "b", "c", "d"):
            log(name)
            await asyncio.sleep(0)
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))

    if inside_running_loop:
        asyncio.run(log_all_inside_a_loop())
    else:
        for name in ("a", "b", "c", "d"):
            log(name)

    assert sorted(name for batch in batches for name in batch) == ["a", "b", "c", "d"]
    assert logger.log_queue == []


def _sync_event(name: str) -> dict[str, object]:
    return {
        "litellm_params": {"metadata": {"run_name": name}},
        "standard_logging_object": {
            "messages": [{"role": "user", "content": name}],
            "metadata": {},
            "response": {"content": name},
            "error_str": None,
            "startTime": 1.0,
            "endTime": 2.0,
            "request_tags": [],
        },
    }


@pytest.mark.parametrize(("configured", "at_exit"), [(None, 10.0), (3.0, 3.0), (60.0, 10.0)])
def test_sync_logging_sends_the_last_partial_batch_at_exit(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, configured: float | None, at_exit: float
) -> None:
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    if configured is not None:
        monkeypatch.setattr(litellm, "request_timeout", configured)
    sent: Final[list[str]] = []
    timeouts: Final[list[float]] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.extend(run["name"] for run in json.loads(request.content)["post"])
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, json={})

    exit_hooks: Final[list[Callable[[], None]]] = []
    monkeypatch.setattr("litellm.integrations.langsmith.atexit.register", exit_hooks.append)
    respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=record)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.batch_size = 2

    for name in ("a", "b", "c"):
        logger.log_success_event(_sync_event(name), None, None, None)
    assert sent == ["a", "b"]
    assert len(exit_hooks) == 1
    exit_hooks[0]()

    assert sent == ["a", "b", "c"]
    assert at_exit - 1 < timeouts[1] <= at_exit, "an unresponsive host must not keep a finished script open for minutes"
    assert logger.log_queue == []


def test_threads_logging_together_send_each_event_once(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    sent: Final[list[str]] = []

    def record(request: httpx.Request) -> httpx.Response:
        sent.extend(run["name"] for run in json.loads(request.content)["post"])
        return httpx.Response(200, json={})

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=record)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.async_httpx_client = AsyncHTTPHandler()
    logger.batch_size = 3
    names: Final = [f"run-{number}" for number in range(300)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda name: logger.log_success_event(_sync_event(name), None, None, None), names))
    logger._send_batch()

    assert sorted(sent) == sorted(names)
    assert logger.log_queue == []


def _sent_names(route: respx.Route) -> list[list[str]]:
    return [[run["name"] for run in json.loads(call.request.content)["post"]] for call in route.calls]


@pytest.mark.parametrize(
    ("first_answer", "second_upload"),
    [
        (httpx.Response(503), ["a", "b", "c", "d"]),
        (httpx.ConnectError("down"), ["a", "b", "c", "d"]),
        (httpx.Response(401), ["c", "d"]),
        (httpx.UnsupportedProtocol("no scheme"), ["c", "d"]),
    ],
    ids=["server error", "unreachable", "refused key", "url without a scheme"],
)
def test_sync_logging_keeps_runs_only_when_sending_them_again_could_help(
    respx_mock: respx.MockRouter, first_answer: httpx.Response | Exception, second_upload: list[str]
) -> None:
    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(
        side_effect=[first_answer, httpx.Response(202)]
    )
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.batch_size = 2
    logger._start_sync_flusher = MagicMock()

    for name in ("a", "b"):
        logger.log_success_event(_sync_event(name), None, None, None)
    logger.batch_size = len(logger.log_queue) + 2
    for name in ("c", "d"):
        logger.log_success_event(_sync_event(name), None, None, None)

    assert _sent_names(route) == [["a", "b"], second_upload]
    assert logger.log_queue == []


def test_sync_logging_sends_a_partial_batch_without_another_call(respx_mock: respx.MockRouter) -> None:
    arrived: Final = threading.Event()

    def record(request: httpx.Request) -> httpx.Response:
        if route.call_count:
            arrived.set()
            return httpx.Response(202)
        return httpx.Response(503)

    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=record)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.flush_interval = 0.05

    logger.log_success_event(_sync_event("a"), None, None, None)

    assert arrived.wait(timeout=10)
    assert _sent_names(route) == [["a"], ["a"]]


def test_exit_upload_shares_one_deadline_between_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    clock: Final = SimpleNamespace(now=100.0)
    monkeypatch.setattr("litellm.integrations.langsmith.time.monotonic", lambda: clock.now)

    def hang(request: httpx.Request) -> httpx.Response:
        clock.now += request.extensions["timeout"]["read"]
        raise httpx.ReadTimeout("silent")

    route: Final = respx_mock.post(url__regex=r".*/runs/batch").mock(side_effect=hang)
    logger: Final = LangsmithLogger(langsmith_api_key="key")
    logger._start_sync_flusher = MagicMock()
    for key in ("k1", "k2", "k3"):
        event = {**_sync_event(key), "standard_callback_dynamic_params": {"langsmith_api_key": key}}
        logger.log_success_event(event, None, None, None)

    logger._flush_at_exit()

    assert clock.now == 110.0
    assert route.call_count == 1


def test_a_forked_child_leaves_the_parents_runs_to_the_parent(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").respond(202)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger._start_sync_flusher = MagicMock()
    logger.log_success_event(_sync_event("parent"), None, None, None)

    monkeypatch.setattr("litellm.integrations.langsmith.os.getpid", lambda: -1)
    logger._flush_at_exit()
    assert route.call_count == 0
    logger.log_success_event(_sync_event("child"), None, None, None)
    logger._flush_at_exit()

    assert _sent_names(route) == [["child"]]


def test_runs_logged_during_a_slow_timed_upload_follow_it_on_the_same_thread(respx_mock: respx.MockRouter) -> None:
    uploading: Final = threading.Event()
    release: Final = threading.Event()
    second: Final = threading.Event()
    senders: Final[list[threading.Thread]] = []

    def record(request: httpx.Request) -> httpx.Response:
        senders.append(threading.current_thread())
        if json.loads(request.content)["post"][0]["name"] == "a":
            uploading.set()
            release.wait(timeout=10)
        else:
            second.set()
        return httpx.Response(202)

    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=record)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.flush_interval = 0.05

    logger.log_success_event(_sync_event("a"), None, None, None)
    assert uploading.wait(timeout=10)
    for name in ("b", "c", "d"):
        logger.log_success_event(_sync_event(name), None, None, None)
    release.set()

    assert second.wait(timeout=10)
    assert _sent_names(route) == [["a"], ["b", "c", "d"]]
    assert len(set(senders)) == 1


def test_exit_sends_the_queue_before_it_waits_for_a_stuck_timed_upload(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    uploading: Final = threading.Event()
    release: Final = threading.Event()

    def record(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["post"][0]["name"] == "stuck":
            uploading.set()
            release.wait(timeout=10)
        return httpx.Response(202)

    monkeypatch.setattr("litellm.integrations.langsmith.EXIT_FLUSH_TIMEOUT_SECONDS", 0.5)
    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=record)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.flush_interval = 0.05
    logger.log_success_event(_sync_event("stuck"), None, None, None)
    assert uploading.wait(timeout=10)
    logger.log_success_event(_sync_event("last"), None, None, None)

    logger._flush_at_exit()
    release.set()

    assert ["last"] in _sent_names(route)
    assert logger.log_queue == []


def test_a_run_logged_by_a_later_exit_hook_is_still_sent(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").respond(202)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.log_success_event(_sync_event("before"), None, None, None)

    logger._flush_at_exit()
    logger.log_success_event(_sync_event("after"), None, None, None)

    assert _sent_names(route) == [["before"], ["after"]]


def test_an_upload_cut_off_by_its_closing_loop_is_sent_by_the_next_one(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    started: Final[list[None]] = []

    async def hang_once(request: httpx.Request) -> httpx.Response:
        if not started:
            started.append(None)
            await asyncio.sleep(60)
        return httpx.Response(202)

    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(side_effect=hang_once)
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")

    async def log_and_leave(name: str) -> None:
        logger.flush_lock = asyncio.Lock()
        logger.async_httpx_client = AsyncHTTPHandler()
        logger.log_queue.append({"data": {"name": name}, "credentials": logger.default_credentials})
        upload: Final = asyncio.create_task(logger.flush_queue())
        await asyncio.wait((upload,), timeout=0.2)

    asyncio.run(log_and_leave("first"))
    assert [run["data"]["name"] for run in logger.log_queue] == ["first"]
    asyncio.run(log_and_leave("second"))

    assert _sent_names(route)[-1] == ["first", "second"]
    assert logger.log_queue == []


@pytest.mark.asyncio
@pytest.mark.parametrize("log_event", ["async_log_success_event", "async_log_failure_event"])
@pytest.mark.parametrize(
    ("timer_fires", "uploads"),
    [
        pytest.param(False, [["a", "b"], ["late"]], id="after_a_full_upload_the_late_run_is_sent_at_once"),
        pytest.param(True, [["a", "b"]], id="after_a_timer_upload_the_late_run_waits_for_the_next_batch"),
    ],
)
async def test_runs_logged_during_an_upload_follow_it_only_when_it_was_a_full_batch(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    log_event: str,
    timer_fires: bool,
    uploads: list[list[str]],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    first_upload_started: Final = asyncio.Event()
    first_upload_may_finish: Final = asyncio.Event()

    async def hold_the_first_upload(request: httpx.Request) -> httpx.Response:
        if not first_upload_started.is_set():
            first_upload_started.set()
            await first_upload_may_finish.wait()
        return httpx.Response(202)

    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(
        side_effect=hold_the_first_upload
    )
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.async_httpx_client = AsyncHTTPHandler()
    logger.batch_size = 4 if timer_fires else 2

    def log(name: str) -> asyncio.Task[None]:
        return asyncio.create_task(getattr(logger, log_event)(_sync_event(name), None, datetime.now(), datetime.now()))

    async def late_run_returns_before_the_upload_ends() -> None:
        first_upload: Final = [log("a"), log("b")]
        if timer_fires:
            first_upload.append(asyncio.create_task(logger.flush_queue()))
        await first_upload_started.wait()
        await log("late")
        first_upload_may_finish.set()
        await asyncio.gather(*first_upload)
        if logger._follow_up_flush is not None:
            await logger._follow_up_flush

    try:
        await asyncio.wait_for(late_run_returns_before_the_upload_ends(), timeout=5)

        assert _sent_names(route) == uploads
        assert [queued["data"]["name"] for queued in logger.log_queue] == ["late"][len(uploads) - 1 :]
    finally:
        first_upload_may_finish.set()
        if logger._flush_task is not None:
            logger._flush_task.cancel()
            await asyncio.gather(logger._flush_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_run_that_completes_a_batch_is_uploaded_when_a_follow_up_upload_sent_part_of_it_early(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    first_upload_started: Final = asyncio.Event()
    first_upload_may_finish: Final = asyncio.Event()

    async def hold_the_first_upload(request: httpx.Request) -> httpx.Response:
        if not first_upload_started.is_set():
            first_upload_started.set()
            await first_upload_may_finish.wait()
        return httpx.Response(202)

    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(
        side_effect=hold_the_first_upload
    )
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.async_httpx_client = AsyncHTTPHandler()
    logger.batch_size = 2

    def log(name: str) -> asyncio.Task[None]:
        return asyncio.create_task(
            logger.async_log_success_event(_sync_event(name), None, datetime.now(), datetime.now())
        )

    async def log_four_runs_with_the_third_during_the_first_upload() -> None:
        first_upload: Final = [log("a"), log("b")]
        await first_upload_started.wait()
        await log("third")
        first_upload_may_finish.set()
        await asyncio.gather(*first_upload)
        assert logger._follow_up_flush is not None, "the third run should start a follow-up upload"
        await logger._follow_up_flush
        await log("fourth")
        assert logger._batch_completing_flush is not None, "the fourth run should start the upload of its batch"
        await logger._batch_completing_flush

    try:
        await asyncio.wait_for(log_four_runs_with_the_third_during_the_first_upload(), timeout=5)

        assert _sent_names(route) == [["a", "b"], ["third"], ["fourth"]]
        assert logger.log_queue == [], "the fourth run completes the second batch of two, so nothing waits for the timer"
    finally:
        first_upload_may_finish.set()
        if logger._flush_task is not None:
            logger._flush_task.cancel()
            await asyncio.gather(logger._flush_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_run_that_completes_a_batch_sent_partly_early_returns_before_its_slow_upload_ends(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upload_started: Final = asyncio.Queue[list[str]]()
    held_uploads_may_finish: Final = (asyncio.Event(), asyncio.Event())

    async def hold_the_first_and_third_upload(request: httpx.Request) -> httpx.Response:
        names: Final = [run["name"] for run in json.loads(request.content)["post"]]
        upload_started.put_nowait(names)
        if names == ["a", "b"]:
            await held_uploads_may_finish[0].wait()
        if names == ["fourth"]:
            await held_uploads_may_finish[1].wait()
        return httpx.Response(202)

    route: Final = respx_mock.post("https://langsmith.example/api/v1/runs/batch").mock(
        side_effect=hold_the_first_and_third_upload
    )
    logger: Final = LangsmithLogger(langsmith_api_key="key", langsmith_base_url="https://langsmith.example")
    logger.async_httpx_client = AsyncHTTPHandler()
    logger.batch_size = 2

    logging_calls: Final[list[asyncio.Task[None]]] = []

    def log(name: str) -> asyncio.Task[None]:
        logging_calls.append(
            asyncio.create_task(logger.async_log_success_event(_sync_event(name), None, datetime.now(), datetime.now()))
        )
        return logging_calls[-1]

    async def fourth_run_returns_while_its_upload_is_held() -> None:
        first_upload: Final = [log("a"), log("b")]
        assert await upload_started.get() == ["a", "b"]
        await log("third")
        held_uploads_may_finish[0].set()
        await asyncio.gather(*first_upload)
        assert await upload_started.get() == ["third"]
        await log("fourth")
        assert await upload_started.get() == ["fourth"]
        assert not held_uploads_may_finish[1].is_set(), "the fourth run returned while LangSmith had not answered"

    try:
        await asyncio.wait_for(fourth_run_returns_while_its_upload_is_held(), timeout=5)
    finally:
        for may_finish in held_uploads_may_finish:
            may_finish.set()
        if logger._flush_task is not None:
            logger._flush_task.cancel()
        uploads: Final = (logger._flush_task, logger._follow_up_flush, logger._batch_completing_flush)
        await asyncio.gather(*logging_calls, *(task for task in uploads if task is not None), return_exceptions=True)

    assert _sent_names(route) == [["a", "b"], ["third"], ["fourth"]]
