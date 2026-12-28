"""
Tests for audit log callback dispatch.

Tests the flow: create_audit_log_for_update -> _dispatch_audit_log_to_callbacks -> CustomLogger.async_log_audit_log_event
"""

import asyncio
import json
import os
import queue
import sys
import threading
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import LiteLLM_AuditLogs, LitellmTableNames
from litellm.proxy.management_helpers import audit_logs as audit_logs_module
from litellm.proxy.management_helpers.audit_logs import (
    _audit_log_task_done_callback,
    _STDOUT_AUDIT_LOG_WRITER,
    _build_audit_log_payload,
    _dispatch_audit_log_to_callbacks,
    create_audit_log_for_update,
    drain_audit_tasks,
    is_audit_logging_enabled,
    reset_audit_log_callback_cache,
)
from litellm.types.utils import StandardAuditLogPayload
from tests.unit.integrations.s3_v2_rust_support import scripted_bucket


@pytest.fixture(autouse=True)
def reset_audit_log_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with no audit log callbacks registered."""
    monkeypatch.setattr(litellm, "audit_log_callbacks", [])


def _make_audit_log(
    action: str = "created",
    table_name: LitellmTableNames = LitellmTableNames.TEAM_TABLE_NAME,
) -> LiteLLM_AuditLogs:
    return LiteLLM_AuditLogs(
        id="test-audit-id",
        updated_at=datetime(2026, 3, 9, 12, 0, 0, tzinfo=timezone.utc),
        changed_by="user-123",
        changed_by_api_key="sk-abc",
        action=action,
        table_name=table_name,
        object_id="team-456",
        updated_values=json.dumps({"name": "new-team"}),
        before_value=json.dumps({"name": "old-team"}),
    )


@pytest.mark.parametrize(
    ("premium_user", "configured_value", "environment_value", "expected"),
    (
        (True, None, None, True),
        (True, False, None, False),
        (True, None, "false", False),
        (False, None, None, False),
        (False, True, None, True),
        (True, True, "false", True),
    ),
)
def test_is_audit_logging_enabled_precedence(
    monkeypatch: pytest.MonkeyPatch,
    premium_user: bool,
    configured_value: bool | None,
    environment_value: str | None,
    expected: bool,
):
    monkeypatch.setattr(litellm, "store_audit_logs", configured_value)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", premium_user)
    if environment_value is None:
        monkeypatch.delenv("LITELLM_STORE_AUDIT_LOGS", raising=False)
    else:
        monkeypatch.setenv("LITELLM_STORE_AUDIT_LOGS", environment_value)

    assert is_audit_logging_enabled() is expected


class TestBuildAuditLogPayload:
    def test_builds_correct_payload(self):
        audit_log = _make_audit_log()
        payload = _build_audit_log_payload(audit_log)

        assert payload["id"] == "test-audit-id"
        assert payload["updated_at"] == "2026-03-09T12:00:00+00:00"
        assert payload["changed_by"] == "user-123"
        assert payload["changed_by_api_key"] == "sk-abc"
        assert payload["action"] == "created"
        assert payload["table_name"] == "LiteLLM_TeamTable"
        assert payload["object_id"] == "team-456"
        assert payload["updated_values"] == json.dumps({"name": "new-team"})
        assert payload["before_value"] == json.dumps({"name": "old-team"})

    def test_handles_none_values(self):
        audit_log = LiteLLM_AuditLogs(
            id="test-id",
            updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            changed_by=None,
            changed_by_api_key=None,
            action="deleted",
            table_name=LitellmTableNames.KEY_TABLE_NAME,
            object_id="key-789",
            updated_values=None,
            before_value=None,
        )
        payload = _build_audit_log_payload(audit_log)

        assert payload["changed_by"] == ""
        assert payload["changed_by_api_key"] == ""
        assert payload["before_value"] is None
        assert payload["updated_values"] is None


class TestDispatchAuditLogToCallbacks:
    @pytest.mark.asyncio
    async def test_dispatches_to_custom_logger_instance(self, monkeypatch: pytest.MonkeyPatch):
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        audit_log = _make_audit_log()
        await _dispatch_audit_log_to_callbacks(audit_log)

        # Let asyncio.create_task run
        await asyncio.sleep(0.1)

        mock_logger.async_log_audit_log_event.assert_called_once()
        payload = mock_logger.async_log_audit_log_event.call_args[0][0]
        assert payload["id"] == "test-audit-id"
        assert payload["action"] == "created"

    @pytest.mark.asyncio
    async def test_no_dispatch_when_callbacks_empty(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(litellm, "audit_log_callbacks", [])
        audit_log = _make_audit_log()
        # Should return immediately without error
        await _dispatch_audit_log_to_callbacks(audit_log)

    @pytest.mark.asyncio
    async def test_resolves_string_callback(self, monkeypatch: pytest.MonkeyPatch):
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()

        monkeypatch.setattr(litellm, "audit_log_callbacks", ["s3_v2"])

        with patch(
            "litellm.proxy.management_helpers.audit_logs._resolve_audit_log_callback",
            return_value=mock_logger,
        ):
            audit_log = _make_audit_log()
            await _dispatch_audit_log_to_callbacks(audit_log)
            await asyncio.sleep(0.1)

            mock_logger.async_log_audit_log_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_nonblocking_on_callback_failure(self, monkeypatch: pytest.MonkeyPatch):
        """Callback errors should not propagate."""
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock(side_effect=RuntimeError("boom"))
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        audit_log = _make_audit_log()
        # Should not raise
        await _dispatch_audit_log_to_callbacks(audit_log)
        await asyncio.sleep(0.1)

    @pytest.mark.asyncio
    async def test_skips_unresolvable_string_callback(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(litellm, "audit_log_callbacks", ["nonexistent_callback"])

        with patch(
            "litellm.proxy.management_helpers.audit_logs._resolve_audit_log_callback",
            return_value=None,
        ):
            audit_log = _make_audit_log()
            # Should not raise
            await _dispatch_audit_log_to_callbacks(audit_log)


class TestCreateAuditLogForUpdateWithCallbacks:
    @pytest.mark.asyncio
    async def test_dispatches_to_callbacks_after_db_write(self, monkeypatch: pytest.MonkeyPatch):
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        with (
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.store_audit_logs", True),
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        ):
            mock_prisma.db.litellm_auditlog.create = AsyncMock()

            audit_log = _make_audit_log()
            await create_audit_log_for_update(audit_log)
            await asyncio.sleep(0.1)

            # DB write should happen
            mock_prisma.db.litellm_auditlog.create.assert_called_once()
            # Callback should also be called
            mock_logger.async_log_audit_log_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_dispatch_when_not_premium(self, monkeypatch: pytest.MonkeyPatch):
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        with (
            patch("litellm.proxy.proxy_server.premium_user", False),
            patch("litellm.store_audit_logs", True),
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        ):
            audit_log = _make_audit_log()
            await create_audit_log_for_update(audit_log)
            await asyncio.sleep(0.1)

            mock_logger.async_log_audit_log_event.assert_not_called()
            mock_prisma.db.litellm_auditlog.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_dispatch_when_store_audit_logs_false(self, monkeypatch: pytest.MonkeyPatch):
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        with patch("litellm.store_audit_logs", False):
            audit_log = _make_audit_log()
            await create_audit_log_for_update(audit_log)
            await asyncio.sleep(0.1)

            mock_logger.async_log_audit_log_event.assert_not_called()

    @pytest.mark.asyncio
    async def test_dispatches_even_when_prisma_client_is_none(self, monkeypatch: pytest.MonkeyPatch):
        """Callbacks should fire even if DB is unavailable."""
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        with (
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.store_audit_logs", True),
            patch("litellm.proxy.proxy_server.prisma_client", None),
        ):
            audit_log = _make_audit_log()
            await create_audit_log_for_update(audit_log)
            await asyncio.sleep(0.1)

            # Callback should still be called despite no DB
            mock_logger.async_log_audit_log_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_dispatches_even_when_db_write_fails(self, monkeypatch: pytest.MonkeyPatch):
        """Callbacks should fire even if the DB write raises."""
        mock_logger = MagicMock(spec=CustomLogger)
        mock_logger.async_log_audit_log_event = AsyncMock()
        monkeypatch.setattr(litellm, "audit_log_callbacks", [mock_logger])

        with (
            patch("litellm.proxy.proxy_server.premium_user", True),
            patch("litellm.store_audit_logs", True),
            patch("litellm.proxy.proxy_server.prisma_client") as mock_prisma,
        ):
            mock_prisma.db.litellm_auditlog.create = AsyncMock(side_effect=RuntimeError("DB connection lost"))

            audit_log = _make_audit_log()
            await create_audit_log_for_update(audit_log)
            await asyncio.sleep(0.1)

            # Callback should still be called despite DB failure
            mock_logger.async_log_audit_log_event.assert_called_once()


class TestAuditLogTaskDoneCallback:
    def test_logs_exception_from_failed_task(self):
        """Done callback should log task exceptions."""
        mock_task = MagicMock(spec=asyncio.Task)
        mock_task.exception.return_value = RuntimeError("callback failed")

        with patch("litellm.proxy.management_helpers.audit_logs.verbose_proxy_logger") as mock_logger:
            _audit_log_task_done_callback(mock_task)
            mock_logger.error.assert_called_once()
            assert "callback failed" in str(mock_logger.error.call_args)

    def test_no_log_on_success(self):
        """Done callback should not log when task succeeds."""
        mock_task = MagicMock(spec=asyncio.Task)
        mock_task.exception.return_value = None

        with patch("litellm.proxy.management_helpers.audit_logs.verbose_proxy_logger") as mock_logger:
            _audit_log_task_done_callback(mock_task)
            mock_logger.error.assert_not_called()

    def test_handles_cancelled_task(self):
        """Done callback should handle cancelled tasks gracefully."""
        mock_task = MagicMock(spec=asyncio.Task)
        mock_task.exception.side_effect = asyncio.CancelledError()

        with patch("litellm.proxy.management_helpers.audit_logs.verbose_proxy_logger") as mock_logger:
            _audit_log_task_done_callback(mock_task)
            mock_logger.error.assert_not_called()


class TestS3LoggerAuditLogEvent:
    @staticmethod
    def _logger(monkeypatch: pytest.MonkeyPatch, endpoint: str, s3_path: str | None):
        from litellm.integrations.s3_v2 import S3Logger

        monkeypatch.setattr(litellm, "s3_callback_params", None)
        return S3Logger(
            s3_bucket_name="audit-bucket",
            s3_region_name="us-east-1",
            s3_endpoint_url=endpoint,
            s3_aws_access_key_id="test-key",
            s3_aws_secret_access_key="test-secret",
            s3_path=s3_path,
            s3_batch_size=100,
        )

    @pytest.mark.asyncio
    async def test_queues_audit_log_with_correct_s3_key(self, monkeypatch: pytest.MonkeyPatch):
        with scripted_bucket() as bucket:
            logger = self._logger(monkeypatch, bucket.url, "my-prefix")

            audit_log = StandardAuditLogPayload(
                id="audit-123",
                updated_at="2026-03-09T12:00:00+00:00",
                changed_by="user-1",
                changed_by_api_key="sk-abc",
                action="created",
                table_name="LiteLLM_TeamTable",
                object_id="team-1",
                before_value=None,
                updated_values='{"name": "new"}',
            )

            await logger.async_log_audit_log_event(audit_log)

            queued = logger.sink.queued_keys()
            assert len(queued) == 1
            s3_object_key = queued[0]
            assert s3_object_key.startswith("my-prefix/audit_logs/")
            assert "audit-123" in s3_object_key
            assert s3_object_key.endswith(".json")

            await logger.flush_queue()

            put = bucket.puts()[0]
            assert put.path == f"/audit-bucket/{s3_object_key}"
            assert put.headers["content-disposition"] == 'inline; filename="audit-audit-123.json"'
            payload = json.loads(put.body)
            assert payload["id"] == "audit-123"
            assert payload["action"] == "created"

    @pytest.mark.asyncio
    async def test_s3_key_format_no_path(self, monkeypatch: pytest.MonkeyPatch):
        with scripted_bucket() as bucket:
            logger = self._logger(monkeypatch, bucket.url, None)

            audit_log = StandardAuditLogPayload(
                id="audit-456",
                updated_at="2026-03-09T12:00:00+00:00",
                changed_by="user-1",
                changed_by_api_key="sk-abc",
                action="deleted",
                table_name="LiteLLM_VerificationToken",
                object_id="key-1",
                before_value=None,
                updated_values=None,
            )

            await logger.async_log_audit_log_event(audit_log)

            queued = logger.sink.queued_keys()
            assert len(queued) == 1
            assert queued[0].startswith("audit_logs/")
            assert "audit-456" in queued[0]


class TestS3AuditCallbackParamsDecoupling:
    """`s3_audit_callback_params` should give the audit-log path its own
    S3Logger instance, distinct from the singleton serving normal logs."""

    @pytest.fixture(autouse=True)
    def _isolate_caches_and_globals(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.litellm_core_utils import litellm_logging as ll_logging
        from litellm.proxy.management_helpers import audit_logs as ll_audit_logs

        monkeypatch.setattr(litellm, "s3_callback_params", litellm.s3_callback_params)
        monkeypatch.setattr(litellm, "s3_audit_callback_params", getattr(litellm, "s3_audit_callback_params", None))
        ll_audit_logs._audit_log_callback_cache.clear()
        ll_logging._in_memory_loggers.clear()
        yield
        ll_audit_logs._audit_log_callback_cache.clear()
        ll_logging._in_memory_loggers.clear()

    def test_opt_in_constructs_separate_instance_with_audit_config(self, monkeypatch: pytest.MonkeyPatch):
        """Audit config set → audit resolver returns a fresh S3Logger pointing
        at the audit bucket, distinct from the normal-log singleton."""
        from litellm.integrations.s3_v2 import S3Logger
        from litellm.litellm_core_utils.litellm_logging import (
            _init_custom_logger_compatible_class,
        )
        from litellm.proxy.management_helpers.audit_logs import (
            _resolve_audit_log_callback,
        )

        monkeypatch.setattr(litellm, "s3_callback_params", {"s3_bucket_name": "normal-bucket"})
        monkeypatch.setattr(litellm, "s3_audit_callback_params", {"s3_bucket_name": "audit-bucket"})

        with patch("asyncio.create_task"):
            audit_instance = _resolve_audit_log_callback("s3_v2")
            normal_instance = _init_custom_logger_compatible_class(
                logging_integration="s3_v2",
                internal_usage_cache=None,
                llm_router=None,
            )

        assert isinstance(audit_instance, S3Logger)
        assert isinstance(normal_instance, S3Logger)
        assert id(audit_instance) != id(normal_instance)
        assert audit_instance.s3_bucket_name == "audit-bucket"
        assert normal_instance.s3_bucket_name == "normal-bucket"

    def test_opt_out_preserves_singleton_behavior(self, monkeypatch: pytest.MonkeyPatch):
        """No `s3_audit_callback_params` → audit and normal share the singleton
        (existing behavior, regression guard)."""
        from litellm.integrations.s3_v2 import S3Logger
        from litellm.litellm_core_utils.litellm_logging import (
            _init_custom_logger_compatible_class,
        )
        from litellm.proxy.management_helpers.audit_logs import (
            _resolve_audit_log_callback,
        )

        monkeypatch.setattr(litellm, "s3_callback_params", {"s3_bucket_name": "shared-bucket"})
        monkeypatch.setattr(litellm, "s3_audit_callback_params", None)

        with patch("asyncio.create_task"):
            normal_instance = _init_custom_logger_compatible_class(
                logging_integration="s3_v2",
                internal_usage_cache=None,
                llm_router=None,
            )
            audit_instance = _resolve_audit_log_callback("s3_v2")

        assert isinstance(audit_instance, S3Logger)
        assert id(audit_instance) == id(normal_instance)
        assert audit_instance.s3_bucket_name == "shared-bucket"

    def test_empty_dict_opts_in(self, monkeypatch: pytest.MonkeyPatch):
        """`s3_audit_callback_params = {}` is opt-in (truthy-by-presence) and
        produces a separate instance with no bucket configured (env/IAM-only)."""
        from litellm.integrations.s3_v2 import S3Logger
        from litellm.litellm_core_utils.litellm_logging import (
            _init_custom_logger_compatible_class,
        )
        from litellm.proxy.management_helpers.audit_logs import (
            _resolve_audit_log_callback,
        )

        monkeypatch.setattr(litellm, "s3_callback_params", {"s3_bucket_name": "normal-bucket"})
        monkeypatch.setattr(litellm, "s3_audit_callback_params", {})

        with patch("asyncio.create_task"):
            audit_instance = _resolve_audit_log_callback("s3_v2")
            normal_instance = _init_custom_logger_compatible_class(
                logging_integration="s3_v2",
                internal_usage_cache=None,
                llm_router=None,
            )

        assert id(audit_instance) != id(normal_instance)
        assert audit_instance.s3_bucket_name is None
        assert normal_instance.s3_bucket_name == "normal-bucket"

    def test_reset_audit_log_callback_cache_clears_audit_instance(self, monkeypatch: pytest.MonkeyPatch):
        """`reset_audit_log_callback_cache()` must drop the cached audit
        instance so a config reload picks up the new params."""
        from litellm.proxy.management_helpers.audit_logs import (
            _audit_log_callback_cache,
            _resolve_audit_log_callback,
            reset_audit_log_callback_cache,
        )

        monkeypatch.setattr(litellm, "s3_audit_callback_params", {"s3_bucket_name": "first"})
        with patch("asyncio.create_task"):
            first = _resolve_audit_log_callback("s3_v2")
            assert first is not None and "s3_v2" in _audit_log_callback_cache

            reset_audit_log_callback_cache()
            assert "s3_v2" not in _audit_log_callback_cache

            monkeypatch.setattr(litellm, "s3_audit_callback_params", {"s3_bucket_name": "second"})
            second = _resolve_audit_log_callback("s3_v2")
            assert second is not None
            assert id(second) != id(first)
            assert second.s3_bucket_name == "second"


class _FlushedStdout:
    def __init__(self) -> None:
        self._pending: list[str] = []
        self.flushed = ""

    def write(self, text: str) -> int:
        self._pending.append(text)
        return len(text)

    def flush(self) -> None:
        self.flushed += "".join(self._pending)
        self._pending.clear()


class _BrokenStdout:
    def write(self, text: str) -> int:
        raise OSError("stdout pipe closed")

    def flush(self) -> None:
        raise OSError("stdout pipe closed")


class _RecordingAuditLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.received: list[StandardAuditLogPayload] = []

    async def async_log_audit_log_event(self, audit_log: StandardAuditLogPayload) -> None:
        self.received.append(audit_log)


def _stdout_audit_log(audit_id: str, updated_values: str | None) -> LiteLLM_AuditLogs:
    return LiteLLM_AuditLogs(
        id=audit_id,
        updated_at=datetime(2026, 3, 9, 12, 0, 0, tzinfo=timezone.utc),
        changed_by="user-123",
        changed_by_api_key="hashed-token-1",
        action="updated",
        table_name=LitellmTableNames.KEY_TABLE_NAME,
        object_id="key-789",
        updated_values=updated_values,
        before_value=None,
    )


async def _send_audit_logs(
    monkeypatch: pytest.MonkeyPatch,
    stdout: object,
    callbacks: list[str | CustomLogger],
    audit_logs: list[LiteLLM_AuditLogs],
) -> None:
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(litellm, "audit_log_callbacks", callbacks)
    reset_audit_log_callback_cache()
    for audit_log in audit_logs:
        await _dispatch_audit_log_to_callbacks(audit_log)
    await drain_audit_tasks()
    await asyncio.to_thread(_STDOUT_AUDIT_LOG_WRITER.join)


@pytest.mark.asyncio
async def test_stdout_audit_callback_prints_each_event_as_one_flushed_json_line(
    monkeypatch: pytest.MonkeyPatch,
):
    stdout = _FlushedStdout()
    updated_values = json.dumps({"team_alias": "\u00e9quipe\nzwei"})

    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert stdout.flushed.endswith("\n") and stdout.flushed.count("\n") == 1
    assert json.loads(stdout.flushed) == {
        "id": "audit-1",
        "updated_at": "2026-03-09T12:00:00+00:00",
        "changed_by": "user-123",
        "changed_by_api_key": "hashed-token-1",
        "action": "updated",
        "table_name": "LiteLLM_VerificationToken",
        "object_id": "key-789",
        "before_value": None,
        "updated_values": updated_values,
    }


@pytest.mark.asyncio
async def test_stdout_audit_callback_prints_events_in_dispatch_order(monkeypatch: pytest.MonkeyPatch):
    second_write_started = threading.Event()
    second_write_overlapped_first: list[bool] = []

    class _SlowFirstWriteStdout(_FlushedStdout):
        writes = 0

        def write(self, text: str) -> int:
            self.writes += 1
            if self.writes == 1:
                second_write_overlapped_first.append(second_write_started.wait(timeout=0.5))
            if self.writes == 2:
                second_write_started.set()
            return super().write(text)

    stdout = _SlowFirstWriteStdout()
    audit_ids = [f"audit-{index}" for index in range(50)]

    await _send_audit_logs(
        monkeypatch, stdout, ["stdout"], [_stdout_audit_log(audit_id, None) for audit_id in audit_ids]
    )

    assert second_write_overlapped_first == [False]
    assert [json.loads(line)["id"] for line in stdout.flushed.splitlines()] == audit_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("stdout_kind", ("working", "broken"))
async def test_stdout_audit_callback_composes_with_another_sink(monkeypatch: pytest.MonkeyPatch, stdout_kind: str):
    stdout = _FlushedStdout() if stdout_kind == "working" else _BrokenStdout()
    sibling = _RecordingAuditLogger()

    await _send_audit_logs(monkeypatch, stdout, ["stdout", sibling], [_stdout_audit_log("audit-1", None)])

    assert [payload["id"] for payload in sibling.received] == ["audit-1"]
    if isinstance(stdout, _FlushedStdout):
        assert json.loads(stdout.flushed)["id"] == "audit-1"


@pytest.mark.asyncio
async def test_stdout_audit_callback_keeps_the_event_loop_running_while_stdout_is_stuck(
    monkeypatch: pytest.MonkeyPatch,
):
    entered = threading.Event()
    release = threading.Event()
    released_while_writing: list[bool] = []

    class _StuckStdout(_FlushedStdout):
        def write(self, text: str) -> int:
            entered.set()
            released_while_writing.append(release.wait(timeout=5))
            return super().write(text)

    stdout = _StuckStdout()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(litellm, "audit_log_callbacks", ["stdout"])
    reset_audit_log_callback_cache()

    await _dispatch_audit_log_to_callbacks(_stdout_audit_log("audit-1", None))
    assert await asyncio.to_thread(entered.wait, 5)
    release.set()
    await drain_audit_tasks()
    await asyncio.to_thread(_STDOUT_AUDIT_LOG_WRITER.join)

    assert released_while_writing == [True]
    assert json.loads(stdout.flushed)["id"] == "audit-1"


@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_passwords_in_audited_rows(monkeypatch: pytest.MonkeyPatch):
    stdout = _FlushedStdout()
    before_value = json.dumps(
        {
            "user_id": "user-1",
            "password": "scrypt$hash",
            "nested": [
                {
                    "db_password": "pw",
                    "client_secret": "cs",
                    "clientSecret": "cs2",
                    "passwordHash": "ph",
                    "costCenter_password": "cc",
                }
            ],
        }
    )

    updated_values = json.dumps({"user_email": "alice@example.com", "password": "scrypt$new-hash"})
    audit_log = _stdout_audit_log("audit-1", updated_values).model_copy(update={"before_value": before_value})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [audit_log])

    printed = json.loads(stdout.flushed)
    assert json.loads(printed["before_value"]) == {
        "user_id": "user-1",
        "password": "REDACTED",
        "nested": [
            {
                "db_password": "REDACTED",
                "client_secret": "REDACTED",
                "clientSecret": "REDACTED",
                "passwordHash": "REDACTED",
                "costCenter_password": "REDACTED",
            }
        ],
    }
    assert json.loads(printed["updated_values"]) == {"user_email": "alice@example.com", "password": "REDACTED"}


@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_passwords_inside_json_encoded_fields(monkeypatch: pytest.MonkeyPatch):
    stdout = _FlushedStdout()
    updated_values = json.dumps({"team_id": "team-1", "metadata": json.dumps({"password": "p2", "region": "eu"})})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    printed = json.loads(json.loads(stdout.flushed)["updated_values"])
    assert printed["team_id"] == "team-1"
    assert json.loads(printed["metadata"]) == {"password": "REDACTED", "region": "eu"}


@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_values_nested_past_the_depth_limit(monkeypatch: pytest.MonkeyPatch):
    stdout = _FlushedStdout()
    metadata = json.dumps({"password": "p-deep"})
    for _ in range(DEFAULT_MAX_RECURSE_DEPTH // 11 + 2):
        nested: object = metadata
        for _ in range(10):
            nested = [nested]
        metadata = json.dumps(nested)
    updated_values = json.dumps({"team_id": "team-1", "metadata": metadata})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert "p-deep" not in stdout.flushed, stdout.flushed[-300:]
    assert json.loads(json.loads(stdout.flushed)["updated_values"])["team_id"] == "team-1"


@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_json_metadata_encoded_twice(monkeypatch: pytest.MonkeyPatch):
    metadata = json.dumps(json.dumps({"db_password": "p-twice", "team": "a"}))
    updated_values = json.dumps({"team_id": "team-1", "metadata": metadata})
    audit_log = _stdout_audit_log("audit-1", updated_values)
    audit_log.before_value = json.dumps(json.dumps({"client_secret": "s-twice"}))
    stdout = _FlushedStdout()
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [audit_log])

    printed = json.loads(stdout.flushed)
    assert "twice" not in stdout.flushed, stdout.flushed
    assert json.loads(json.loads(json.loads(printed["updated_values"])["metadata"])) == {
        "db_password": "REDACTED",
        "team": "a",
    }
    assert json.loads(json.loads(printed["before_value"])) == {"client_secret": "REDACTED"}


@pytest.mark.asyncio
async def test_stdout_audit_callback_prints_malformed_quoted_strings_that_mention_a_sensitive_word_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    updated_values = json.dumps({"team_id": "team-1", "team_alias": '"Secret Santa team'})
    stdout = _FlushedStdout()
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert json.loads(stdout.flushed)["updated_values"] == updated_values


@pytest.mark.asyncio
async def test_stdout_audit_callback_prints_json_encoded_plain_strings_unchanged(monkeypatch: pytest.MonkeyPatch):
    updated_values = json.dumps({"team_id": "team-1", "alias": json.dumps("team one")})
    stdout = _FlushedStdout()
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert json.loads(stdout.flushed)["updated_values"] == updated_values


@pytest.mark.asyncio
async def test_stdout_audit_callback_prints_digit_only_strings_inside_json_metadata(monkeypatch: pytest.MonkeyPatch):
    stdout = _FlushedStdout()
    metadata = json.dumps({"note": "1" * 5000, "db_password": "p-digits"})
    updated_values = json.dumps({"team_id": "team-1", "metadata": metadata})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    printed = json.loads(json.loads(json.loads(stdout.flushed)["updated_values"])["metadata"])
    assert printed == {"note": "1" * 5000, "db_password": "REDACTED"}


@pytest.mark.parametrize(
    ("metadata", "printed_metadata"),
    [
        ('{"db_password": "p-malformed"} trailing', "REDACTED"),
        ("{client_secret: p-malformed", "REDACTED"),
        ("[draft] team for the eval project", "[draft] team for the eval project"),
    ],
    ids=["password_key_with_trailing_text", "secret_key_unquoted", "plain_text_in_brackets"],
)
@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_malformed_json_metadata_that_mentions_a_sensitive_key(
    monkeypatch: pytest.MonkeyPatch, metadata: str, printed_metadata: str
):
    stdout = _FlushedStdout()
    updated_values = json.dumps({"team_id": "team-1", "metadata": metadata})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert json.loads(json.loads(stdout.flushed)["updated_values"]) == {
        "team_id": "team-1",
        "metadata": printed_metadata,
    }


@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_a_value_too_deep_for_the_interpreter_when_the_depth_limit_is_raised(
    monkeypatch: pytest.MonkeyPatch,
):
    depth = sys.getrecursionlimit() * 3 // 2
    before_value = '{"a": ' * depth + '{"password": "p-too-deep"}' + "}" * depth
    monkeypatch.setattr(audit_logs_module, "DEFAULT_MAX_RECURSE_DEPTH", depth * 10)
    stdout = _FlushedStdout()
    audit_log = _stdout_audit_log("audit-1", json.dumps({"team_id": "team-1"}))
    audit_log.before_value = before_value
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [audit_log])

    printed = json.loads(stdout.flushed)
    assert (printed["before_value"], printed["updated_values"]) == ("REDACTED", json.dumps({"team_id": "team-1"}))


@pytest.fixture
def default_int_max_str_digits():
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(previous)


@pytest.mark.asyncio
async def test_stdout_audit_callback_redacts_json_metadata_with_an_int_too_long_to_decode(
    monkeypatch: pytest.MonkeyPatch, default_int_max_str_digits: None
):
    stdout = _FlushedStdout()
    metadata = '{"limit": ' + "1" * 5000 + ', "password": "p-undecodable"}'
    updated_values = json.dumps({"team_id": "team-1", "metadata": metadata})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert json.loads(json.loads(stdout.flushed)["updated_values"]) == {"team_id": "team-1", "metadata": "REDACTED"}


@pytest.mark.asyncio
async def test_stdout_audit_callback_prints_a_line_without_the_password_for_json_metadata_nested_too_deep_to_decode(
    monkeypatch: pytest.MonkeyPatch,
):
    stdout = _FlushedStdout()
    metadata = "[" * 100_000 + '{"password": "p-undecodable"}' + "]" * 100_000
    updated_values = json.dumps({"team_id": "team-1", "metadata": metadata})
    await _send_audit_logs(monkeypatch, stdout, ["stdout"], [_stdout_audit_log("audit-1", updated_values)])

    assert "p-undecodable" not in stdout.flushed, stdout.flushed[-300:]
    assert json.loads(json.loads(stdout.flushed)["updated_values"])["team_id"] == "team-1"


@pytest.mark.asyncio
async def test_stdout_audit_callback_drops_lines_once_the_queue_is_full(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    entered = threading.Event()
    release = threading.Event()

    class _StuckStdout(_FlushedStdout):
        def write(self, text: str) -> int:
            entered.set()
            _ = release.wait(timeout=5)
            return super().write(text)

    monkeypatch.setattr(audit_logs_module, "_STDOUT_AUDIT_LOG_QUEUE_SIZE", 1)
    writer = audit_logs_module._StdoutAuditLogWriter()
    monkeypatch.setattr(audit_logs_module, "_STDOUT_AUDIT_LOG_WRITER", writer)
    monkeypatch.setattr(sys, "stdout", _StuckStdout())
    logger = audit_logs_module._StdoutAuditLogger()

    await logger.async_log_audit_log_event(_build_audit_log_payload(_stdout_audit_log("audit-0", None)))
    assert await asyncio.to_thread(entered.wait, 5)
    for audit_id in ("audit-1", "audit-2"):
        await logger.async_log_audit_log_event(_build_audit_log_payload(_stdout_audit_log(audit_id, None)))
    release.set()
    await asyncio.to_thread(writer.join)
    for _ in range(500):
        if caplog.records:
            break
        await asyncio.sleep(0.01)

    assert [json.loads(line)["id"] for line in sys.stdout.flushed.splitlines()] == ["audit-0", "audit-1"]
    assert [r.getMessage() for r in caplog.records] == [
        "stdout audit log queue is full (1 lines), dropped 1 audit logs, latest audit-2"
    ]


@pytest.mark.asyncio
async def test_stdout_audit_callback_does_not_block_the_event_loop_on_the_drop_warning(monkeypatch: pytest.MonkeyPatch):
    entered = threading.Event()
    release = threading.Event()
    warned = threading.Event()
    warning_threads: list[threading.Thread] = []

    class _StuckStdout(_FlushedStdout):
        def write(self, text: str) -> int:
            entered.set()
            _ = release.wait(timeout=5)
            return super().write(text)

    def _stuck_warning(*_args: object) -> None:
        warning_threads.append(threading.current_thread())
        warned.set()
        _ = release.wait(timeout=5)

    monkeypatch.setattr(audit_logs_module, "_STDOUT_AUDIT_LOG_QUEUE_SIZE", 1)
    writer = audit_logs_module._StdoutAuditLogWriter()
    monkeypatch.setattr(audit_logs_module, "_STDOUT_AUDIT_LOG_WRITER", writer)
    monkeypatch.setattr(sys, "stdout", _StuckStdout())
    monkeypatch.setattr(audit_logs_module, "_log_from_writer_thread", _stuck_warning)
    logger = audit_logs_module._StdoutAuditLogger()
    try:
        await logger.async_log_audit_log_event(_build_audit_log_payload(_stdout_audit_log("audit-0", None)))
        assert await asyncio.to_thread(entered.wait, 5)
        await logger.async_log_audit_log_event(_build_audit_log_payload(_stdout_audit_log("audit-1", None)))
        await logger.async_log_audit_log_event(_build_audit_log_payload(_stdout_audit_log("audit-2", None)))
    finally:
        release.set()
    assert await asyncio.to_thread(warned.wait, 5)
    assert threading.current_thread() not in warning_threads, "the drop warning ran on the event loop"
    await asyncio.to_thread(writer.join)


@pytest.mark.asyncio
async def test_stdout_audit_writer_writes_a_whole_line_to_a_non_blocking_stdout_pipe(monkeypatch: pytest.MonkeyPatch):
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)

    class _PipeStdout:
        def fileno(self) -> int:
            return write_end

    line = json.dumps({"id": "audit-1", "note": "x" * 300_000}) + "\n"
    monkeypatch.setattr(sys, "stdout", _PipeStdout())
    writer = audit_logs_module._StdoutAuditLogWriter()
    reading = asyncio.ensure_future(asyncio.to_thread(lambda: b"".join(iter(lambda: os.read(read_end, 65536), b""))))
    try:
        writer.submit(line, "audit-1")
        await asyncio.wait_for(asyncio.to_thread(writer.join), 5)
    finally:
        os.close(write_end)
        received = await reading
        os.close(read_end)

    assert received.decode() == line


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "written_before_error"),
    ((BlockingIOError(11, "stdout would block"), "lo"), (TypeError("unexpected stdout failure"), "")),
)
async def test_stdout_audit_writer_logs_a_failed_write_and_starts_the_next_line_on_its_own(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception, written_before_error: str
):
    class _FailsOnceStdout(_FlushedStdout):
        failed = False
        writes: list[str] = []

        def write(self, text: str) -> int:
            if not self.failed:
                self.failed = True
                self.flushed += written_before_error
                raise error
            self.writes.append(text)
            return super().write(text)

    writer = audit_logs_module._StdoutAuditLogWriter()
    stdout = _FailsOnceStdout()
    monkeypatch.setattr(sys, "stdout", stdout)

    writer.submit("lost\n", "audit-1")
    writer.submit("kept\n", "audit-2")
    await asyncio.wait_for(asyncio.to_thread(writer.join), 5)

    assert stdout.flushed == f"{written_before_error}\nkept\n"
    assert stdout.writes == ["\n", "kept\n"], (
        "the separating newline must not push a 4096-byte line past one atomic pipe write"
    )
    assert [r.getMessage() for r in caplog.records] == ["Failed to write audit log to stdout"]
