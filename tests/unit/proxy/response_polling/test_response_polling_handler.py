"""
Unit tests for ResponsePollingHandler

Tests core functionality including:
1. Polling ID generation and detection
2. Initial state creation (queued status)
3. State updates with batched output
4. Status transitions (queued -> in_progress -> completed)
5. Response completion with reasoning, tools, tool_choice
6. Error handling and cancellation
7. Cache key generation

These tests ensure the polling handler correctly manages response state
following the OpenAI Response API format.
"""

import asyncio
import json
import logging
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Dict, Final, NoReturn, Optional
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from fastapi import HTTPException, Request
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import NoPermissionError, ResponseError

from litellm._logging import verbose_proxy_logger
from litellm.caching.base_cache import BaseCache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD
from litellm.exceptions import MalformedRequestFieldError, RateLimitError
from litellm.proxy.response_polling.polling_handler import ResponsePollingHandler
from litellm.responses.litellm_completion_transformation.missing_role import missing_message_role
from litellm.responses.litellm_completion_transformation.transformation import (
    _redacted_history_error,
    previous_response_not_found,
)
from litellm.utils import unloaded_credential_error

from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


def _unused_local_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _RedisStandIn(BaseCache):
    def __init__(self) -> None:
        super().__init__()
        self.stored: Dict[str, str] = {}
        self.ttls: Dict[str, Optional[int]] = {}

    @classmethod
    def holding(cls, state: Mapping[str, object], polling_id: str = "litellm_poll_test") -> "_RedisStandIn":
        cache: Final = cls()
        cache.stored[ResponsePollingHandler.get_cache_key(polling_id)] = json.dumps(json.dumps(state))
        return cache

    async def async_get_cache(self, key: str) -> object:
        raw: Final = self.stored.get(key)
        return None if raw is None else json.loads(raw)

    async def async_set_cache(self, key: str, value: object, ttl: Optional[int] = None) -> None:
        self.stored[key] = json.dumps(value)
        self.ttls[key] = ttl

    async def async_delete_cache(self, key: str) -> None:
        self.stored.pop(key, None)

    async def async_set_cache_pipeline(self, cache_list: Sequence[tuple[str, object]], **kwargs: object) -> NoReturn:
        raise NotImplementedError

    async def async_getrange(self, key: str, start: int, end: int) -> str:
        return self.stored.get(key, "")[start : end + 1]

    async def async_getrange_without_tripping_breaker(self, key: str, start: int, end: int) -> str:
        return await self.async_getrange(key, start, end)

    async def async_set_existing_returning_previous(self, key: str, value: str, ttl: Optional[int]) -> Optional[str]:
        previous: Final = self.stored.get(key)
        if previous is not None:
            self.stored[key] = value
            self.ttls[key] = ttl
        return previous

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        async def write_unless_cancelled(keys: Sequence[str], args: Sequence[object]) -> int:
            if keys[0] not in self.stored or self.stored[keys[0]].startswith(args[2]):
                return 0
            self.stored[keys[0]] = args[0]
            self.ttls[keys[0]] = int(args[1])
            return 1

        return write_unless_cancelled


class _ScriptRefusingRedisStandIn(_RedisStandIn):
    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        async def refused(keys: Sequence[str], args: Sequence[object]) -> NoReturn:
            raise NoPermissionError("this user has no permissions to run the 'evalsha' command")

        return refused


class _CancelledRightAfterTheStatusCheckRedisStandIn(_ScriptRefusingRedisStandIn):
    async def async_getrange(self, key: str, start: int, end: int) -> str:
        prefix: Final = await super().async_getrange(key, start, end)
        self.stored[key] = json.dumps(json.dumps(_CANCELLED_ELSEWHERE))
        return prefix


_CANCELLED_ELSEWHERE: Final = {"status": "cancelled", "id": "litellm_poll_test", "object": "response", "output": []}


class _PipelineRefusingRedisStandIn(_ScriptRefusingRedisStandIn):
    async def async_set_existing_returning_previous(self, key: str, value: str, ttl: Optional[int]) -> NoReturn:
        raise NoPermissionError(f"Command # 1 (GETSET {key} {value}) of pipeline caused error: NOPERM")


class _UnreachableRedisStandIn(_RedisStandIn):
    async def async_getrange(self, key: str, start: int, end: int) -> NoReturn:
        raise ConnectionError("redis is unreachable")

    def async_register_script(self, script: str) -> Callable[..., Awaitable[int]]:
        async def write_fails(keys: Sequence[str], args: Sequence[object]) -> NoReturn:
            raise ConnectionError("redis is unreachable")

        return write_fails


class TestResponsePollingHandler:
    """Test cases for ResponsePollingHandler"""

    # ==================== Polling ID Tests ====================

    def test_generate_polling_id_has_correct_prefix(self):
        """Test that generated polling IDs have the correct prefix"""
        polling_id = ResponsePollingHandler.generate_polling_id()

        assert polling_id.startswith("litellm_poll_")
        assert len(polling_id) > len("litellm_poll_")  # Has UUID after prefix

    def test_generate_polling_id_is_unique(self):
        """Test that each generated polling ID is unique"""
        ids = [ResponsePollingHandler.generate_polling_id() for _ in range(100)]

        assert len(ids) == len(set(ids))  # All unique

    def test_is_polling_id_returns_true_for_polling_ids(self):
        """Test that is_polling_id correctly identifies polling IDs"""
        polling_id = ResponsePollingHandler.generate_polling_id()

        assert ResponsePollingHandler.is_polling_id(polling_id) is True

    def test_is_polling_id_returns_false_for_provider_ids(self):
        """Test that is_polling_id returns False for provider response IDs"""
        # OpenAI format
        assert ResponsePollingHandler.is_polling_id("resp_abc123") is False
        # Anthropic format
        assert (
            ResponsePollingHandler.is_polling_id("msg_01XFDUDYJgAACzvnptvVoYEL")
            is False
        )
        # Generic UUID
        assert (
            ResponsePollingHandler.is_polling_id("550e8400-e29b-41d4-a716-446655440000")
            is False
        )

    def test_get_cache_key_format(self):
        """Test that cache keys have the correct format"""
        polling_id = "litellm_poll_abc123"
        cache_key = ResponsePollingHandler.get_cache_key(polling_id)

        assert cache_key == "litellm:polling:response:litellm_poll_abc123"

    # ==================== Initial State Tests ====================

    @pytest.mark.asyncio
    async def test_create_initial_state_returns_queued_status(self):
        """Test that create_initial_state returns response with queued status"""
        mock_redis = AsyncMock()
        handler = ResponsePollingHandler(redis_cache=mock_redis, ttl=3600)

        polling_id = "litellm_poll_test123"
        request_data = {
            "model": "gpt-4o",
            "input": "Hello",
            "metadata": {"test": "value"},
        }

        response = await handler.create_initial_state(
            polling_id=polling_id,
            request_data=request_data,
        )

        assert response.id == polling_id
        assert response.object == "response"
        assert response.status == "queued"
        assert response.output == []
        assert response.usage is None
        assert response.metadata == {"test": "value"}

    @pytest.mark.asyncio
    async def test_create_initial_state_stores_in_redis(self):
        """Test that create_initial_state stores state in Redis with correct TTL"""
        mock_redis = AsyncMock()
        handler = ResponsePollingHandler(redis_cache=mock_redis, ttl=7200)

        polling_id = "litellm_poll_test123"
        request_data = {"model": "gpt-4o", "input": "Hello"}

        await handler.create_initial_state(
            polling_id=polling_id,
            request_data=request_data,
        )

        # Verify Redis was called with correct parameters
        mock_redis.async_set_cache.assert_called_once()
        call_args = mock_redis.async_set_cache.call_args

        assert (
            call_args.kwargs["key"] == "litellm:polling:response:litellm_poll_test123"
        )
        assert call_args.kwargs["ttl"] == 7200

        # Verify the stored value is valid JSON
        stored_value = call_args.kwargs["value"]
        parsed = json.loads(stored_value)
        assert parsed["id"] == polling_id
        assert parsed["status"] == "queued"

    @pytest.mark.asyncio
    async def test_create_initial_state_sets_created_at_timestamp(self):
        """Test that create_initial_state sets a valid created_at timestamp"""
        mock_redis = AsyncMock()
        handler = ResponsePollingHandler(redis_cache=mock_redis)

        before_time = int(datetime.now(timezone.utc).timestamp())

        response = await handler.create_initial_state(
            polling_id="litellm_poll_test",
            request_data={},
        )

        after_time = int(datetime.now(timezone.utc).timestamp())

        assert before_time <= response.created_at <= after_time

    # ==================== State Update Tests ====================

    @pytest.mark.asyncio
    async def test_update_state_changes_status_to_in_progress(self):
        """Test that update_state can change status to in_progress"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "queued",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis, ttl=3600)

        await handler.update_state(
            polling_id="litellm_poll_test",
            status="in_progress",
        )

        stored = await handler.get_state("litellm_poll_test")

        assert stored["status"] == "in_progress"

    @pytest.mark.asyncio
    async def test_update_state_replaces_full_output_list(self):
        """Test that update_state replaces the full output list"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [{"id": "old_item", "type": "message"}],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis, ttl=3600)

        new_output = [
            {
                "id": "item_1",
                "type": "message",
                "content": [{"type": "text", "text": "Hello"}],
            },
            {
                "id": "item_2",
                "type": "message",
                "content": [{"type": "text", "text": "World"}],
            },
        ]

        await handler.update_state(
            polling_id="litellm_poll_test",
            output=new_output,
        )

        stored = await handler.get_state("litellm_poll_test")

        assert len(stored["output"]) == 2
        assert stored["output"][0]["id"] == "item_1"
        assert stored["output"][1]["id"] == "item_2"

    @pytest.mark.asyncio
    async def test_update_state_with_usage(self):
        """Test that update_state correctly stores usage data"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        usage_data = {"input_tokens": 10, "output_tokens": 50, "total_tokens": 60}

        await handler.update_state(
            polling_id="litellm_poll_test",
            status="completed",
            usage=usage_data,
        )

        stored = await handler.get_state("litellm_poll_test")

        assert stored["status"] == "completed"
        assert stored["usage"] == usage_data

    @pytest.mark.asyncio
    async def test_update_state_with_reasoning_tools_tool_choice(self):
        """Test that update_state stores reasoning, tools, and tool_choice from response.completed"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        reasoning_data = {"effort": "medium", "summary": "Step by step analysis"}
        tool_choice_data = {"type": "function", "function": {"name": "get_weather"}}
        tools_data = [
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
        ]

        await handler.update_state(
            polling_id="litellm_poll_test",
            status="completed",
            reasoning=reasoning_data,
            tool_choice=tool_choice_data,
            tools=tools_data,
        )

        stored = await handler.get_state("litellm_poll_test")

        assert stored["reasoning"] == reasoning_data
        assert stored["tool_choice"] == tool_choice_data
        assert stored["tools"] == tools_data

    @pytest.mark.asyncio
    async def test_update_state_with_all_responses_api_fields(self):
        """Test that update_state stores all ResponsesAPIResponse fields from response.completed"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        # All ResponsesAPIResponse fields that can be updated
        await handler.update_state(
            polling_id="litellm_poll_test",
            status="completed",
            usage={"input_tokens": 10, "output_tokens": 50, "total_tokens": 60},
            reasoning={"effort": "medium"},
            tool_choice={"type": "auto"},
            tools=[{"type": "function", "function": {"name": "test"}}],
            model="gpt-4o",
            instructions="You are a helpful assistant",
            temperature=0.7,
            top_p=0.9,
            max_output_tokens=1000,
            previous_response_id="resp_prev_123",
            text={"format": {"type": "text"}},
            truncation="auto",
            parallel_tool_calls=True,
            user="user_123",
            store=True,
            incomplete_details={"reason": "max_output_tokens"},
        )

        stored = await handler.get_state("litellm_poll_test")

        # Verify all fields are stored correctly
        assert stored["status"] == "completed"
        assert stored["usage"] == {
            "input_tokens": 10,
            "output_tokens": 50,
            "total_tokens": 60,
        }
        assert stored["reasoning"] == {"effort": "medium"}
        assert stored["tool_choice"] == {"type": "auto"}
        assert stored["tools"] == [{"type": "function", "function": {"name": "test"}}]
        assert stored["model"] == "gpt-4o"
        assert stored["instructions"] == "You are a helpful assistant"
        assert stored["temperature"] == 0.7
        assert stored["top_p"] == 0.9
        assert stored["max_output_tokens"] == 1000
        assert stored["previous_response_id"] == "resp_prev_123"
        assert stored["text"] == {"format": {"type": "text"}}
        assert stored["truncation"] == "auto"
        assert stored["parallel_tool_calls"] is True
        assert stored["user"] == "user_123"
        assert stored["store"] is True
        assert stored["incomplete_details"] == {"reason": "max_output_tokens"}

    @pytest.mark.asyncio
    async def test_update_state_preserves_existing_fields(self):
        """Test that update_state preserves fields not being updated"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [{"id": "item_1", "type": "message"}],
                "created_at": 1234567890,
                "model": "gpt-4o",
                "temperature": 0.5,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        # Only update status
        await handler.update_state(
            polling_id="litellm_poll_test",
            status="completed",
        )

        stored = await handler.get_state("litellm_poll_test")

        # Verify existing fields are preserved
        assert stored["status"] == "completed"
        assert stored["model"] == "gpt-4o"
        assert stored["temperature"] == 0.5
        assert stored["output"] == [{"id": "item_1", "type": "message"}]

    @pytest.mark.asyncio
    async def test_update_state_with_error_sets_failed_status(self):
        """Test that providing an error automatically sets status to failed"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        error_data = {
            "type": "internal_error",
            "message": "Something went wrong",
            "code": "server_error",
        }

        await handler.update_state(
            polling_id="litellm_poll_test",
            error=error_data,
        )

        stored = await handler.get_state("litellm_poll_test")

        assert stored["status"] == "failed"
        assert stored["error"] == error_data

    @pytest.mark.asyncio
    async def test_update_state_with_incomplete_details(self):
        """Test that update_state stores incomplete_details"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        incomplete_details = {"reason": "max_output_tokens"}

        await handler.update_state(
            polling_id="litellm_poll_test",
            status="incomplete",
            incomplete_details=incomplete_details,
        )

        stored = await handler.get_state("litellm_poll_test")

        assert stored["status"] == "incomplete"
        assert stored["incomplete_details"] == incomplete_details

    @pytest.mark.asyncio
    async def test_update_state_does_nothing_without_redis(self):
        """Test that update_state gracefully handles no Redis cache"""
        handler = ResponsePollingHandler(redis_cache=None)

        # Should not raise an exception
        await handler.update_state(
            polling_id="litellm_poll_test",
            status="in_progress",
        )

    @pytest.mark.asyncio
    async def test_update_state_handles_missing_cached_state(self):
        """Test that update_state handles case when cached state doesn't exist"""
        mock_redis = _RedisStandIn()

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        # Should not raise an exception
        await handler.update_state(
            polling_id="litellm_poll_test",
            status="in_progress",
        )

        assert mock_redis.stored == {}

    # ==================== Get State Tests ====================

    @pytest.mark.asyncio
    async def test_get_state_returns_cached_state(self):
        """Test that get_state returns the cached state"""
        mock_redis = AsyncMock()
        cached_state = {
            "id": "litellm_poll_test",
            "object": "response",
            "status": "in_progress",
            "output": [{"id": "item_1", "type": "message"}],
            "created_at": 1234567890,
            "usage": {"input_tokens": 10, "output_tokens": 20},
        }
        mock_redis.async_get_cache.return_value = json.dumps(cached_state)

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        result = await handler.get_state("litellm_poll_test")

        assert result == cached_state

    @pytest.mark.asyncio
    async def test_get_state_returns_none_for_missing_state(self):
        """Test that get_state returns None when state doesn't exist"""
        mock_redis = AsyncMock()
        mock_redis.async_get_cache.return_value = None

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        result = await handler.get_state("litellm_poll_nonexistent")

        assert result is None

    @pytest.mark.asyncio
    async def test_get_state_returns_none_without_redis(self):
        """Test that get_state returns None when Redis is not configured"""
        handler = ResponsePollingHandler(redis_cache=None)

        result = await handler.get_state("litellm_poll_test")

        assert result is None

    @pytest.mark.asyncio
    async def test_a_response_never_reads_as_stopped_without_redis(self) -> None:
        handler: Final = ResponsePollingHandler(redis_cache=None)

        assert await handler.is_cancelled_or_gone("litellm_poll_test") is False

    # ==================== Cancel Polling Tests ====================

    @pytest.mark.asyncio
    async def test_cancel_polling_updates_status_to_cancelled(self):
        """Test that cancel_polling sets status to cancelled"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        result = await handler.cancel_polling("litellm_poll_test")

        assert result is True

        stored = await handler.get_state("litellm_poll_test")
        assert stored["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_an_update_after_a_cancel_leaves_the_response_cancelled(self) -> None:
        mock_redis: Final = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [],
                "created_at": 1234567890,
            }
        )
        handler: Final = ResponsePollingHandler(redis_cache=mock_redis)

        await handler.cancel_polling("litellm_poll_test")
        await handler.update_state(
            polling_id="litellm_poll_test",
            status="completed",
            output=[{"id": "item_1", "type": "message"}],
        )

        assert await handler.get_state("litellm_poll_test") == {
            "id": "litellm_poll_test",
            "object": "response",
            "status": "cancelled",
            "output": [],
            "created_at": 1234567890,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("stop", "expected"),
        [
            (None, False),
            ("cancel", True),
            ("delete", True),
        ],
    )
    async def test_a_cancelled_or_deleted_response_reads_as_stopped(self, stop: str | None, expected: bool) -> None:
        handler: Final = ResponsePollingHandler(
            redis_cache=_RedisStandIn.holding(
                {"id": "litellm_poll_test", "object": "response", "output": [], "status": "in_progress"}
            )
        )
        await handler.update_state(polling_id="litellm_poll_test", output=[{"id": "item_1"}])

        if stop == "cancel":
            await handler.cancel_polling("litellm_poll_test")
        if stop == "delete":
            await handler.delete_polling("litellm_poll_test")

        assert await handler.is_cancelled_or_gone("litellm_poll_test") is expected
        assert await handler.is_cancelled_or_gone("litellm_poll_never_created") is True

    @pytest.mark.asyncio
    async def test_cancel_checks_through_a_redis_outage_do_not_block_the_next_state_write(self) -> None:
        server: Final = FakeServer()
        cache: Final = await asyncio.to_thread(RedisCache, host="127.0.0.1", port=_unused_local_port())
        handler: Final = ResponsePollingHandler(redis_cache=cache)
        cache_key: Final = handler.get_cache_key("litellm_poll_test")

        with patch.object(cache, "init_async_client", return_value=FakeRedis(server=server)):
            await cache.async_set_cache(
                cache_key, json.dumps({"status": "in_progress", "id": "litellm_poll_test", "output": []})
            )
            server.connected = False
            for _ in range(REDIS_CIRCUIT_BREAKER_FAILURE_THRESHOLD + 1):
                with pytest.raises(RedisConnectionError):
                    await handler.is_cancelled_or_gone("litellm_poll_test")
            server.connected = True

            await handler.update_state(polling_id="litellm_poll_test", status="completed", output=[{"id": "item_1"}])

            assert await handler.get_state("litellm_poll_test") == {
                "status": "completed",
                "id": "litellm_poll_test",
                "output": [{"id": "item_1"}],
            }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("redis_type", (_RedisStandIn, _ScriptRefusingRedisStandIn))
    async def test_a_cancel_sticks_whether_or_not_redis_runs_scripts(self, redis_type: type[_RedisStandIn]) -> None:
        redis_cache: Final = redis_type.holding(
            {"id": "litellm_poll_test", "object": "response", "status": "in_progress", "output": []}
        )
        handler: Final = ResponsePollingHandler(redis_cache=redis_cache, ttl=120)

        await handler.update_state(polling_id="litellm_poll_test", output=[{"id": "item_1"}])
        await handler.cancel_polling("litellm_poll_test")
        await handler.update_state(polling_id="litellm_poll_test", status="completed", output=[{"id": "item_2"}])

        assert await handler.get_state("litellm_poll_test") == {
            "id": "litellm_poll_test",
            "object": "response",
            "status": "cancelled",
            "output": [{"id": "item_1"}],
        }
        assert await handler.is_cancelled_or_gone("litellm_poll_test") is True
        assert redis_cache.ttls == {ResponsePollingHandler.get_cache_key("litellm_poll_test"): 120}

    @pytest.mark.asyncio
    async def test_a_cancel_landing_between_the_status_check_and_the_write_stays_cancelled_without_scripts(
        self,
    ) -> None:
        handler: Final = ResponsePollingHandler(
            redis_cache=_CancelledRightAfterTheStatusCheckRedisStandIn.holding(
                {"status": "in_progress", "id": "litellm_poll_test", "object": "response", "output": []}
            )
        )

        await handler.update_state(polling_id="litellm_poll_test", status="completed", output=[{"id": "item_1"}])

        assert await handler.get_state("litellm_poll_test") == _CANCELLED_ELSEWHERE
        assert await handler.is_cancelled_or_gone("litellm_poll_test") is True

    @pytest.mark.asyncio
    async def test_a_failed_state_write_keeps_the_stored_state_and_does_not_raise(self) -> None:
        state: Final = {
            "id": "litellm_poll_test",
            "object": "response",
            "status": "in_progress",
            "output": [],
            "created_at": 1234567890,
        }
        handler: Final = ResponsePollingHandler(redis_cache=_UnreachableRedisStandIn.holding(state))

        await handler.update_state(polling_id="litellm_poll_test", status="completed")

        assert await handler.get_state("litellm_poll_test") == state

    @pytest.mark.asyncio
    async def test_a_refused_state_write_logs_no_response_content(self, caplog: pytest.LogCaptureFixture) -> None:
        handler: Final = ResponsePollingHandler(
            redis_cache=_PipelineRefusingRedisStandIn.holding({"status": "in_progress"})
        )

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            await handler.update_state(
                polling_id="litellm_poll_test", instructions="private system prompt", status="in_progress"
            )

        messages: Final = [record.getMessage() for record in caplog.records]
        assert "Failed to write the polling state for litellm_poll_test: NoPermissionError" in messages
        assert not [message for message in messages if "private system prompt" in message]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("redis_cache", "logged"),
        (
            (
                _UnreachableRedisStandIn.holding({"status": "in_progress"}, polling_id="litellm_poll_a\nforged"),
                "Failed to write the polling state for litellm_poll_aforged: ConnectionError",
            ),
            (
                _RedisStandIn(),
                "No cached state found for polling_id: litellm_poll_aforged",
            ),
            (
                _RedisStandIn.holding({"status": "cancelled"}, polling_id="litellm_poll_a\nforged"),
                "Skipped the polling state write for litellm_poll_aforged: "
                "the response was cancelled or has expired",
            ),
        ),
    )
    async def test_a_polling_id_with_a_line_break_cannot_forge_a_state_write_log_line(
        self, redis_cache: _RedisStandIn, logged: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        handler: Final = ResponsePollingHandler(redis_cache=redis_cache)

        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            await handler.update_state(polling_id="litellm_poll_a\nforged", status="cancelled")

        messages: Final = [record.getMessage() for record in caplog.records]
        assert logged in messages
        assert not [message for message in messages if "\n" in message]

    @pytest.mark.asyncio
    async def test_a_queued_response_reads_back_after_an_update(self) -> None:
        handler: Final = ResponsePollingHandler(redis_cache=_RedisStandIn())

        queued: Final = await handler.create_initial_state(
            polling_id="litellm_poll_test", request_data={"model": "gpt-4o", "metadata": {"trace": "t-1"}}
        )
        await handler.update_state(polling_id="litellm_poll_test", status="in_progress", model="gpt-4o")

        assert await handler.get_state("litellm_poll_test") == {
            **queued.model_dump(),
            "status": "in_progress",
            "model": "gpt-4o",
        }

    # ==================== Delete Polling Tests ====================

    @pytest.mark.asyncio
    async def test_delete_polling_removes_from_cache(self):
        """Test that delete_polling removes the entry from Redis"""
        mock_redis = AsyncMock()
        mock_async_client = AsyncMock()
        mock_redis.redis_async_client = True  # hasattr check
        # init_async_client is a sync method that returns an async client
        mock_redis.init_async_client = Mock(return_value=mock_async_client)

        # Mock async_delete_cache to actually call init_async_client and delete
        async def mock_async_delete_cache(key):
            client = mock_redis.init_async_client()
            await client.delete(key)

        mock_redis.async_delete_cache = mock_async_delete_cache

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        result = await handler.delete_polling("litellm_poll_test")

        assert result is True
        mock_async_client.delete.assert_called_once_with(
            "litellm:polling:response:litellm_poll_test"
        )

    @pytest.mark.asyncio
    async def test_delete_polling_returns_false_without_redis(self):
        """Test that delete_polling returns False when Redis is not configured"""
        handler = ResponsePollingHandler(redis_cache=None)

        result = await handler.delete_polling("litellm_poll_test")

        assert result is False

    # ==================== TTL Tests ====================

    def test_default_ttl_is_one_hour(self):
        """Test that default TTL is 3600 seconds (1 hour)"""
        handler = ResponsePollingHandler(redis_cache=None)

        assert handler.ttl == 3600

    def test_custom_ttl_is_respected(self):
        """Test that custom TTL is stored correctly"""
        handler = ResponsePollingHandler(redis_cache=None, ttl=7200)

        assert handler.ttl == 7200

    @pytest.mark.asyncio
    async def test_update_state_uses_configured_ttl(self):
        """Test that update_state uses the configured TTL"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "queued",
                "output": [],
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis, ttl=1800)

        await handler.update_state(
            polling_id="litellm_poll_test",
            status="in_progress",
        )

        assert mock_redis.ttls == {ResponsePollingHandler.get_cache_key("litellm_poll_test"): 1800}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("configured_ttl", [None, "1h"])
    async def test_an_unusable_configured_ttl_still_writes_the_state_with_the_cache_default(
        self, configured_ttl: object
    ) -> None:
        cache: Final = _RedisStandIn.holding({"id": "litellm_poll_test", "status": "queued", "output": []})
        handler: Final = ResponsePollingHandler(redis_cache=cache, ttl=configured_ttl)

        await handler.update_state(polling_id="litellm_poll_test", status="in_progress")

        key: Final = ResponsePollingHandler.get_cache_key("litellm_poll_test")
        assert json.loads(json.loads(cache.stored[key]))["status"] == "in_progress"
        assert cache.ttls == {key: cache.default_ttl}


@pytest.mark.xdist_group("heavy_imports")
class TestBackgroundStreamingModule:
    """Test cases for background_streaming module imports and structure"""

    def test_background_streaming_task_can_be_imported(self):
        """Test that background_streaming_task can be imported from the module"""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        assert background_streaming_task is not None
        assert callable(background_streaming_task)

    def test_module_exports_from_init(self):
        """Test that the module exports are available from __init__"""
        from litellm.proxy.response_polling import (
            ResponsePollingHandler,
            background_streaming_task,
        )

        assert ResponsePollingHandler is not None
        assert background_streaming_task is not None

    def test_background_streaming_task_is_async(self):
        """Test that background_streaming_task is an async function"""
        import inspect
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        assert inspect.iscoroutinefunction(background_streaming_task)


class TestPollingConditionChecks:
    """
    Test cases for the conditions that determine whether polling should be enabled.
    Tests the should_use_polling_for_request function.
    """

    def test_polling_enabled_when_all_conditions_met(self):
        """Test polling is enabled when background=true, polling_via_cache="all", and redis is available"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="gpt-4o",
            llm_router=None,
        )

        assert result is True

    def test_polling_disabled_when_background_false(self):
        """Test polling is disabled when background=false"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=False,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="gpt-4o",
            llm_router=None,
        )

        assert result is False

    def test_polling_disabled_when_config_false(self):
        """Test polling is disabled when polling_via_cache is False"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=False,
            redis_cache=Mock(),
            model="gpt-4o",
            llm_router=None,
        )

        assert result is False

    def test_polling_disabled_when_redis_not_configured(self):
        """Test polling is disabled when Redis is not configured"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=None,
            model="gpt-4o",
            llm_router=None,
        )

        assert result is False

    def test_polling_enabled_with_provider_list_match(self):
        """Test polling is enabled when provider list matches"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai", "anthropic"],
            redis_cache=Mock(),
            model="openai/gpt-4o",
            llm_router=None,
        )

        assert result is True

    def test_polling_disabled_with_provider_list_no_match(self):
        """Test polling is disabled when provider not in list"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai"],
            redis_cache=Mock(),
            model="anthropic/claude-3",
            llm_router=None,
        )

        assert result is False

    def test_polling_with_router_lookup(self):
        """Test polling uses router to resolve model name to provider"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        # Create mock router
        mock_router = route_entry_points_to_stubs(Mock())
        mock_router.deployments_named.side_effect = {
            "gpt-5": ({"model_name": "gpt-5", "litellm_params": {"model": "openai/gpt-5"}},)
        }.get

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai"],
            redis_cache=Mock(),
            model="gpt-5",  # No slash, needs router lookup
            llm_router=mock_router,
        )

        assert result is True

    def test_polling_with_router_lookup_no_match(self):
        """Test polling returns False when router lookup finds non-matching provider"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        mock_router = route_entry_points_to_stubs(Mock())
        mock_router.deployments_named.side_effect = {
            "claude-3": (
                {
                    "model_name": "claude-3",
                    "litellm_params": {"model": "anthropic/claude-3-sonnet"},
                },
            )
        }.get

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai"],
            redis_cache=Mock(),
            model="claude-3",
            llm_router=mock_router,
        )

        assert result is False

    # ==================== Native Background Mode Tests ====================

    def test_polling_disabled_when_model_in_native_background_mode(self):
        """Test that polling is disabled when model is in native_background_mode list"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="o4-mini-deep-research",
            llm_router=None,
            native_background_mode=["o4-mini-deep-research", "o3-deep-research"],
        )

        assert result is False

    def test_polling_disabled_for_native_background_mode_with_provider_list(self):
        """Test that native_background_mode takes precedence even when provider matches"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai"],
            redis_cache=Mock(),
            model="openai/o4-mini-deep-research",
            llm_router=None,
            native_background_mode=["openai/o4-mini-deep-research"],
        )

        assert result is False

    def test_polling_enabled_when_model_not_in_native_background_mode(self):
        """Test that polling is enabled when model is not in native_background_mode list"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="gpt-4o",
            llm_router=None,
            native_background_mode=["o4-mini-deep-research"],
        )

        assert result is True

    def test_polling_enabled_when_native_background_mode_is_none(self):
        """Test that polling works normally when native_background_mode is None"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="gpt-4o",
            llm_router=None,
            native_background_mode=None,
        )

        assert result is True

    def test_polling_enabled_when_native_background_mode_is_empty_list(self):
        """Test that polling works normally when native_background_mode is empty list"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="gpt-4o",
            llm_router=None,
            native_background_mode=[],
        )

        assert result is True

    def test_native_background_mode_exact_match_required(self):
        """Test that native_background_mode uses exact model name matching"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        # "o4-mini" should not match "o4-mini-deep-research"
        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled="all",
            redis_cache=Mock(),
            model="o4-mini",
            llm_router=None,
            native_background_mode=["o4-mini-deep-research"],
        )

        assert result is True

    def test_native_background_mode_with_provider_prefix_in_request(self):
        """Test native_background_mode matching when request model has provider prefix"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        # Model in native_background_mode without provider prefix
        # Request comes in with provider prefix - should not match
        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai"],
            redis_cache=Mock(),
            model="openai/o4-mini-deep-research",
            llm_router=None,
            native_background_mode=["o4-mini-deep-research"],  # Without prefix
        )

        # Should return True because "openai/o4-mini-deep-research" != "o4-mini-deep-research"
        assert result is True

    def test_native_background_mode_with_router_lookup(self):
        """Test that native_background_mode works with router-resolved models"""
        from litellm.proxy.response_polling.polling_handler import (
            should_use_polling_for_request,
        )

        mock_router = route_entry_points_to_stubs(Mock())
        mock_router.deployments_named.side_effect = {
            "deep-research": (
                {
                    "model_name": "deep-research",
                    "litellm_params": {"model": "openai/o4-mini-deep-research"},
                },
            )
        }.get

        # Model alias "deep-research" is in native_background_mode
        result = should_use_polling_for_request(
            background_mode=True,
            polling_via_cache_enabled=["openai"],
            redis_cache=Mock(),
            model="deep-research",
            llm_router=mock_router,
            native_background_mode=["deep-research"],
        )

        assert result is False


def _make_sse_stream(events: list) -> Mock:
    """Create a mock StreamingResponse with body_iterator from a list of event dicts."""

    async def _body_iterator():
        for event in events:
            yield f"data: {json.dumps(event, ensure_ascii=False)}"
        yield "data: [DONE]"

    mock_response = Mock()
    mock_response.body_iterator = _body_iterator()
    return mock_response


def _make_background_streaming_kwargs(
    polling_id: str,
    polling_handler: ResponsePollingHandler,
) -> dict:
    """Build kwargs for background_streaming_task with all required mocks."""
    return dict(
        polling_id=polling_id,
        data={"model": "gpt-4o", "stream": False, "background": True},
        polling_handler=polling_handler,
        request=Request({"type": "http", "method": "POST", "path": "/v1/responses", "headers": []}),
        fastapi_response=Mock(),
        user_api_key_dict=Mock(),
        general_settings={},
        llm_router=None,
        proxy_config=Mock(),
        proxy_logging_obj=AsyncMock(),
        select_data_generator=Mock(),
        user_model=None,
        user_temperature=None,
        user_request_timeout=None,
        user_max_tokens=None,
        user_api_base=None,
        version=None,
    )


def _streaming_polling_handler(status: str = "in_progress") -> AsyncMock:
    handler: Final = AsyncMock(spec=ResponsePollingHandler)
    handler.get_state.return_value = {"status": status}
    handler.is_cancelled_or_gone.return_value = status == "cancelled"
    return handler


@pytest.mark.xdist_group("heavy_imports")
class TestBackgroundStreamingTerminalEvents:
    """
    Integration tests that exercise background_streaming_task with mocked
    streaming responses, verifying the final update_state call for each
    terminal event type.
    """

    @pytest.mark.asyncio
    async def test_response_failed_sets_failed_status_and_error(self):
        """Test that a response.failed stream event results in failed status with error"""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        error_payload = {
            "type": "server_error",
            "message": "The model encountered an error",
            "code": "model_error",
        }
        events = [
            {"type": "response.in_progress"},
            {
                "type": "response.failed",
                "response": {
                    "id": "resp_123",
                    "status": "failed",
                    "error": error_payload,
                    "model": "gpt-4o",
                    "output": [],
                },
            },
        ]
        mock_response = _make_sse_stream(events)
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_1", handler)

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        # Find the final update_state call (last one)
        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"] == error_payload

    @pytest.mark.asyncio
    async def test_named_event_failed_frame_sets_failed_status_and_error(self):
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        error_payload = {
            "code": "cyber_policy",
            "message": "Your request was flagged for possible cybersecurity risk and was not completed",
        }
        failed_event = {
            "type": "response.failed",
            "sequence_number": 5,
            "response": {"id": "resp_123", "status": "failed", "error": error_payload, "output": []},
        }

        async def _body_iterator():
            yield b'data: {"type": "response.in_progress"}\n\n'
            yield f"event: response.failed\ndata: {json.dumps(failed_event)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        mock_response = Mock()
        mock_response.body_iterator = _body_iterator()
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_named_event", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"] == error_payload

    @pytest.mark.asyncio
    async def test_a_late_failure_after_keepalive_pings_sets_failed_status_and_error(self):
        from litellm.proxy.common_request_processing import RESPONSES_LATE_SSE_FRAMING
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        late_frames: Final = RESPONSES_LATE_SSE_FRAMING.failure(HTTPException(status_code=429, detail="rate limited"))

        async def _body_iterator():
            yield b": ping\n\n"
            for frame in late_frames:
                yield frame.encode()

        mock_response: Final = Mock()
        mock_response.body_iterator = _body_iterator()
        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_late_failure", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"] == {"code": "rate_limit_exceeded", "message": "rate limited"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("data_type", "nested_error", "expected_error"),
        [
            (
                {"type": "error"},
                {"type": "guardrail_error", "code": "400", "message": "output blocked by policy"},
                {"code": "invalid_request_error", "message": "output blocked by policy"},
            ),
            ({"type": "error"}, "output blocked by policy", {"code": "server_error", "message": "output blocked by policy"}),
            (
                {},
                {"code": "400", "message": "output blocked by policy"},
                {"code": "invalid_request_error", "message": "output blocked by policy"},
            ),
            (
                {"type": "response.output_text.delta"},
                {"code": "400", "message": "output blocked by policy"},
                {"code": "invalid_request_error", "message": "output blocked by policy"},
            ),
        ],
        ids=["typed_object", "typed_string", "untyped_object", "delta_typed_object"],
    )
    async def test_a_nested_only_error_event_keeps_its_reason(
        self,
        data_type: Mapping[str, str],
        nested_error: Mapping[str, str] | str,
        expected_error: Mapping[str, str],
    ):
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        error_event: Final = {**data_type, "sequence_number": 9, "error": nested_error}

        async def _body_iterator():
            yield b'data: {"type": "response.in_progress"}\n\n'
            yield f"event: error\ndata: {json.dumps(error_event)}\n\n".encode()

        mock_response: Final = Mock()
        mock_response.body_iterator = _body_iterator()
        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_nested_error", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"] == expected_error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("chunks", "expected_status", "expected_error", "expected_usage"),
        [
            (
                (
                    'data: {"type": "response.output_text.delta", "delta": "hi"}\n\n'
                    'event: error\ndata: {"error": {"code": "400", "message": "output blocked by policy"}}\n\n',
                ),
                "failed",
                {"code": "invalid_request_error", "message": "output blocked by policy"},
                None,
            ),
            (
                (
                    'event: error\ndata: {"error": {"code": "400", "message": "output blocked by policy"}}\n\n',
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'data:{"type": "response.output_text.delta", "delta": "hi"}\n\n'
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'event: error\ndata: {"error": {"code": "' + "9" * 4400 + '", "message": "huge code"}}\n\n',
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'data: {"type": "response.output_item.done", "output_index": 0, "item": "hook-text"}\n\n',
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'event: error\ndata: {"error": {"code": "400", "message": "output blocked by policy"}}\n\n'
                    'event: response.completed\ndata: {"type": "response.completed", "response": {"status": "completed"}}\n\n',
                ),
                "completed",
                None,
                None,
            ),
            (
                (
                    'data: {"type": "response.output_text.delta", "delta": "hi"}\n\n',
                    'data: [DONE]\n\nevent: error\ndata: {"error": {"code": "400", "message": "output blocked by policy"}}\n\n',
                ),
                "completed",
                None,
                None,
            ),
            (('data: {"type": "response.failed", "response": "hook-text"}\n\n',), "failed", None, None),
            (('data: {"type": "response.failed", "response": null}\n\n',), "failed", None, None),
            (
                (
                    'event: error\ndata: {"error": {"code": "400", "message": "output blocked by policy"}}\n\n'
                    'event: response.incomplete\ndata: {"type": "response.incomplete", '
                    '"response": {"status": "incomplete", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "incomplete",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'event: error\ndata: {"error": {"code": "400", "message": "output blocked by policy"}}\n\n',
                    'data: {"type": "response.output_text.delta", "delta": "hi"}\n\n'
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'data: {"type": "response.output_text.delta", "delta": "hi"}\n\n'
                    'data: {"type": "hook.huge", "n": ' + "9" * 4400 + "}\n\n",
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'data: {"type": "response.output_text.delta", "delta": "hi"}\n\ndata: [DONE]\n\n',
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n'
                    'data: {"type": "response.failed", "response": {"status": "failed", '
                    '"error": {"code": "server_error", "message": "late"}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                ('data: event: response.incomplete\ndata: {"type": "response.incomplete", "response": {"status": "incomplete"}}\n\n',),
                "completed",
                None,
                None,
            ),
            (
                (
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 3}}}\n\n',
                    'data: {"type": "response.failed", "response": {"status": "failed", '
                    '"error": {"code": "server_error", "message": "late"}}}\n\n',
                ),
                "completed",
                None,
                {"input_tokens": 3},
            ),
            (
                (
                    'data: {"type": "response.failed", "response": {"status": "failed", '
                    '"error": {"code": "server_error", "message": "first"}, "usage": {"input_tokens": 3}}}\n\n',
                    'data: {"type": "response.completed", "response": {"status": "completed", "usage": {"input_tokens": 9}}}\n\n',
                ),
                "failed",
                {"code": "server_error", "message": "first"},
                {"input_tokens": 3},
            ),
        ],
        ids=[
            "error_frame_after_a_delta",
            "error_frame_then_completed",
            "unspaced_delta_then_completed",
            "error_code_past_the_int_digit_limit_then_completed",
            "output_item_done_with_a_string_item_then_completed",
            "error_frame_then_completed_in_one_chunk",
            "error_frame_after_done_in_one_chunk",
            "failed_event_whose_response_is_a_string",
            "failed_event_whose_response_is_null",
            "error_frame_and_incomplete_in_one_chunk",
            "error_frame_then_completed_behind_a_delta_in_one_chunk",
            "frame_past_the_int_digit_limit_behind_a_delta_then_completed",
            "done_behind_a_delta_in_one_chunk_then_completed",
            "completed_then_failed_in_one_chunk",
            "event_line_sent_as_a_data_line_of_one_event",
            "completed_then_failed_in_the_next_chunk",
            "failed_then_completed_in_the_next_chunk",
        ],
    )
    async def test_a_poll_stores_what_its_stream_ended_with(
        self,
        chunks: tuple[str, ...],
        expected_status: str,
        expected_error: Mapping[str, str] | None,
        expected_usage: Mapping[str, int] | None,
    ):
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        async def _body_iterator():
            yield b'data: {"type": "response.in_progress"}\n\n'
            for chunk in chunks:
                yield chunk.encode()

        mock_response: Final = Mock()
        mock_response.body_iterator = _body_iterator()
        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_stream_end", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == expected_status
        assert final_call.kwargs["error"] == expected_error
        assert final_call.kwargs["usage"] == expected_usage

    @pytest.mark.asyncio
    async def test_a_poll_stores_the_final_output_items_beside_one_that_is_not_an_object(self):
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        final_item: Final = {"id": "msg_1", "content": [{"type": "output_text", "text": "final"}]}
        draft_item: Final = {"id": "msg_1", "content": [{"type": "output_text", "text": ""}]}
        completed: Final = {"type": "response.completed", "response": {"status": "completed", "output": ["hook-text", final_item]}}

        async def _body_iterator():
            yield f"data: {json.dumps({'type': 'response.output_item.added', 'item': draft_item})}\n\n".encode()
            yield b'data: {"type": "response.output_text.delta", "item_id": "msg_1", "delta": "draft"}\n\n'
            yield f"data: {json.dumps(completed)}\n\n".encode()

        mock_response: Final = Mock()
        mock_response.body_iterator = _body_iterator()
        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_final_output", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        stored_outputs: Final = [call.kwargs["output"] for call in handler.update_state.call_args_list if "output" in call.kwargs]
        assert stored_outputs[-1] == [final_item]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status_code", "body", "expected_error"),
        [
            (
                404,
                json.dumps(
                    {"error": {"message": "model not found", "type": "invalid_request_error", "param": None, "code": "404"}}
                ),
                {"code": "not_found_error", "message": "model not found"},
            ),
            (429, "rate limited", {"code": "rate_limit_exceeded", "message": "Too Many Requests"}),
            (
                403,
                json.dumps({"error": {"type": "guardrail_scan_error", "code": 403}}),
                {"code": "permission_error", "message": "Forbidden"},
            ),
            (
                404,
                json.dumps({"error": {"message": "model not found", "type": "invalid_request_error", "param": None}}),
                {"code": "not_found_error", "message": "model not found"},
            ),
        ],
    )
    async def test_a_first_chunk_error_polls_failed_like_a_late_one(
        self, status_code: int, body: str, expected_error: Mapping[str, str]
    ):
        from fastapi import Response

        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        first_chunk_error: Final = Response(status_code=status_code, content=body)
        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_first_chunk_error", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=first_chunk_error
            )
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"] == expected_error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "refusal, code, reason",
        [
            pytest.param(
                previous_response_not_found(("resp_unknown",), "claude-sonnet-4-6", "anthropic"),
                "previous_response_not_found",
                "Previous response with id 'resp_unknown' not found.",
                id="unknown_id",
            ),
            pytest.param(
                _redacted_history_error(("resp_unknown",), "claude-sonnet-4-6", "anthropic"),
                "previous_response_not_found",
                "Previous response with id 'resp_unknown' cannot be replayed.",
                id="turns_stored_redacted",
            ),
            pytest.param(
                missing_message_role([{"content": "hello"}], "claude-sonnet-4-6", "anthropic"),
                "invalid_value",
                "Missing required parameter: 'input[0].role'.",
                id="message_without_role",
            ),
            pytest.param(
                unloaded_credential_error({"litellm_credential_name": "gone-cred", "model": "openai/gpt-5.4-mini"}),
                "invalid_request_error",
                "litellm.BadRequestError: No credential named 'gone-cred' is loaded",
                id="unloaded_credential",
            ),
        ],
    )
    async def test_a_request_refused_before_streaming_polls_failed_with_its_reason(
        self, refusal: Exception, code: str, reason: str
    ):
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_refused", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(side_effect=refusal)
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"]["code"] == code
        assert final_call.kwargs["error"]["message"].startswith(reason)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(
                RateLimitError(message="slow down", llm_provider="openai", model="gpt-5.4-mini"),
                id="rate_limited",
            ),
            pytest.param(
                MalformedRequestFieldError(
                    message="tools.0.parameters: Input should be a valid dictionary",
                    llm_provider="anthropic",
                    model="claude-sonnet-4-6",
                ),
                id="malformed_tool",
            ),
        ],
    )
    async def test_any_other_failure_before_streaming_keeps_its_background_error_shape(self, failure: Exception):
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_rate_limited", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(side_effect=failure)
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "failed"
        assert final_call.kwargs["error"] == {
            "type": "internal_error",
            "message": str(failure),
            "code": "background_streaming_error",
        }

    @pytest.mark.asyncio
    async def test_a_non_streamed_success_response_still_polls_completed(self):
        from fastapi.responses import JSONResponse

        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        handler: Final = AsyncMock(spec=ResponsePollingHandler)
        kwargs: Final = _make_background_streaming_kwargs("poll_non_streamed_success", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=JSONResponse(status_code=200, content={"id": "resp_123", "status": "completed"})
            )
            await background_streaming_task(**kwargs)

        final_call: Final = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "completed"
        assert final_call.kwargs["error"] is None

    @pytest.mark.asyncio
    async def test_response_incomplete_sets_incomplete_status_and_details(self):
        """Test that a response.incomplete stream event results in incomplete status"""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        error_payload = {
            "type": "incomplete_response",
            "message": "The model stopped before producing a complete response",
            "code": "max_output_tokens",
        }
        events = [
            {"type": "response.in_progress"},
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_123",
                    "status": "incomplete",
                    "error": error_payload,
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "usage": {"input_tokens": 10, "output_tokens": 4096},
                    "model": "gpt-4o",
                    "output": [{"id": "item_1", "type": "message"}],
                },
            },
        ]
        mock_response = _make_sse_stream(events)
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_2", handler)

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "incomplete"
        assert final_call.kwargs["error"] == error_payload
        assert final_call.kwargs["incomplete_details"] == {
            "reason": "max_output_tokens"
        }
        assert final_call.kwargs["usage"] == {"input_tokens": 10, "output_tokens": 4096}

    @pytest.mark.asyncio
    async def test_response_cancelled_sets_cancelled_status(self):
        """Test that a response.cancelled stream event results in cancelled status"""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        events = [
            {"type": "response.in_progress"},
            {
                "type": "response.cancelled",
                "response": {
                    "id": "resp_123",
                    "status": "cancelled",
                    "model": "gpt-4o",
                    "output": [],
                },
            },
        ]
        mock_response = _make_sse_stream(events)
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_3", handler)

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_response_completed_sets_completed_status(self):
        """Test that a response.completed stream event results in completed status"""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        events = [
            {"type": "response.in_progress"},
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "status": "completed",
                    "usage": {"input_tokens": 10, "output_tokens": 50},
                    "model": "gpt-4o",
                    "output": [{"id": "item_1", "type": "message"}],
                },
            },
        ]
        mock_response = _make_sse_stream(events)
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_4", handler)

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "completed"
        assert final_call.kwargs["usage"] == {"input_tokens": 10, "output_tokens": 50}

    @pytest.mark.asyncio
    async def test_response_completed_whose_json_holds_unicode_line_separators_keeps_its_output(self) -> None:
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        item: Final = {
            "id": "item_1",
            "type": "message",
            "content": [{"type": "output_text", "text": "Line\u2028one\u2029two"}],
        }
        events: Final = [
            {"type": "response.completed", "response": {"id": "resp_123", "status": "completed", "output": [item]}}
        ]
        handler: Final = _streaming_polling_handler()

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(return_value=_make_sse_stream(events))
            await background_streaming_task(**_make_background_streaming_kwargs("poll_u2028", handler))

        calls: Final = handler.update_state.call_args_list
        outputs: Final = [call.kwargs["output"] for call in calls if "output" in call.kwargs]
        assert outputs[-1] == [item]
        assert calls[-1].kwargs["status"] == "completed"

    @pytest.mark.asyncio
    async def test_fallback_status_derived_from_event_type_when_status_field_missing(
        self,
    ):
        """Test that when the response body lacks a status field, the fallback
        is derived from the event type, not hardcoded to 'completed'."""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        # response.incomplete event with NO status field in the response body
        events = [
            {"type": "response.in_progress"},
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_123",
                    # "status" deliberately omitted
                    "incomplete_details": {"reason": "max_output_tokens"},
                    "model": "gpt-4o",
                    "output": [],
                },
            },
        ]
        mock_response = _make_sse_stream(events)
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_5", handler)

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "incomplete"

    @pytest.mark.asyncio
    async def test_no_terminal_event_defaults_to_completed(self):
        """Test that when no terminal event is received, status defaults to completed"""
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        # Stream with only in_progress, no terminal event
        events = [
            {"type": "response.in_progress"},
        ]
        mock_response = _make_sse_stream(events)
        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_6", handler)

        with patch(
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(
                return_value=mock_response
            )
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "completed"

    @pytest.mark.asyncio
    async def test_polling_client_disconnect_does_not_cancel_upstream_call(self):
        """The polling client hangs up right after getting its polling id. The detached task
        must still stream the upstream response through the client-disconnect guards."""
        from litellm.proxy.common_request_processing import create_response
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )

        async def client_already_left():
            return {"type": "http.disconnect"}

        async def slow_upstream_stream():
            await asyncio.sleep(0.05)
            for event in (
                {"type": "response.in_progress"},
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_123",
                        "status": "completed",
                        "usage": {"input_tokens": 13, "output_tokens": 10},
                        "model": "gpt-4o",
                        "output": [{"id": "item_1", "type": "message"}],
                    },
                },
            ):
                yield f"data: {json.dumps(event)}\n\n"

        async def upstream_call_behind_disconnect_guard(**kwargs):
            return await create_response(
                slow_upstream_stream(), "text/event-stream", {}, request=kwargs["request"]
            )

        handler = _streaming_polling_handler()
        kwargs = _make_background_streaming_kwargs("poll_7", handler)
        kwargs["request"] = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/responses",
                "headers": [(b"x-litellm-call-id", b"call-123")],
                "query_string": b"",
            },
            client_already_left,
        )

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = upstream_call_behind_disconnect_guard
            await background_streaming_task(**kwargs)

        final_call = handler.update_state.call_args_list[-1]
        assert final_call.kwargs["status"] == "completed"
        assert final_call.kwargs["usage"] == {"input_tokens": 13, "output_tokens": 10}


class _CancelledAfterReads:
    def __init__(self, reads_before_cancel: int) -> None:
        self.reads = 0
        self.reads_before_cancel = reads_before_cancel

    async def is_cancelled_or_gone(self, polling_id: str) -> bool:
        self.reads += 1
        return self.reads > self.reads_before_cancel


class _UnreadableState:
    def __init__(self) -> None:
        self.reads = 0

    async def is_cancelled_or_gone(self, polling_id: str) -> bool:
        self.reads += 1
        raise ConnectionError("redis is unreachable")


async def _let_the_loop_run() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.xdist_group("heavy_imports")
class TestStreamUntilCancelled:
    @pytest.mark.asyncio
    async def test_a_cancelled_state_stops_the_stream(self) -> None:
        from litellm.proxy.response_polling.background_streaming import stream_until_cancelled

        state: Final = _CancelledAfterReads(reads_before_cancel=2)
        stopped: Final = asyncio.Event()

        async def endless_stream() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.set()
                raise

        await asyncio.wait_for(
            stream_until_cancelled("litellm_poll_test", endless_stream(), state, poll_seconds=0), timeout=5
        )

        assert stopped.is_set()
        assert state.reads == 3

    @pytest.mark.asyncio
    async def test_failing_state_reads_leave_the_stream_running_to_its_end(self) -> None:
        from litellm.proxy.response_polling.background_streaming import stream_until_cancelled

        state: Final = _UnreadableState()
        finished: Final = asyncio.Event()

        async def stream_outliving_three_reads() -> None:
            while state.reads < 3:
                await asyncio.sleep(0)
            finished.set()

        await asyncio.wait_for(
            stream_until_cancelled("litellm_poll_test", stream_outliving_three_reads(), state, poll_seconds=0),
            timeout=5,
        )

        assert finished.is_set()

    @pytest.mark.asyncio
    async def test_a_stream_that_finishes_first_leaves_no_watcher_reading(self) -> None:
        from litellm.proxy.response_polling.background_streaming import stream_until_cancelled

        state: Final = _CancelledAfterReads(reads_before_cancel=1_000_000)

        async def short_stream() -> None:
            await _let_the_loop_run()

        await asyncio.wait_for(
            stream_until_cancelled("litellm_poll_test", short_stream(), state, poll_seconds=0), timeout=5
        )
        reads_when_done: Final = state.reads
        await _let_the_loop_run()

        assert reads_when_done > 0
        assert state.reads == reads_when_done

    @pytest.mark.asyncio
    async def test_a_stream_error_reaches_the_caller(self) -> None:
        from litellm.proxy.response_polling.background_streaming import stream_until_cancelled

        async def broken_stream() -> None:
            raise ValueError("upstream broke")

        with pytest.raises(ValueError, match="upstream broke"):
            await stream_until_cancelled(
                "litellm_poll_test", broken_stream(), _CancelledAfterReads(1_000_000), poll_seconds=0
            )

    @pytest.mark.asyncio
    async def test_cancelling_the_caller_stops_both_the_stream_and_the_watcher(self) -> None:
        from litellm.proxy.response_polling.background_streaming import stream_until_cancelled

        state: Final = _CancelledAfterReads(reads_before_cancel=1_000_000)
        started: Final = asyncio.Event()
        stopped: Final = asyncio.Event()

        async def endless_stream() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.set()
                raise

        caller: Final = asyncio.create_task(
            stream_until_cancelled("litellm_poll_test", endless_stream(), state, poll_seconds=0)
        )
        await started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        reads_when_cancelled: Final = state.reads
        await _let_the_loop_run()

        assert stopped.is_set()
        assert state.reads == reads_when_cancelled

    @pytest.mark.asyncio
    async def test_a_cancelled_background_stream_writes_no_state_after_it_stops(self) -> None:
        from litellm.proxy.response_polling.background_streaming import background_streaming_task

        stopped: Final = asyncio.Event()

        async def endless_body() -> AsyncIterator[str]:
            yield f"data: {json.dumps({'type': 'response.in_progress'})}"
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.set()
                raise

        endless_response: Final = Mock()
        endless_response.body_iterator = endless_body()
        handler: Final = _streaming_polling_handler(status="cancelled")
        kwargs: Final = _make_background_streaming_kwargs("poll_cancelled", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(return_value=endless_response)
            await asyncio.wait_for(background_streaming_task(**kwargs), timeout=5)

        assert stopped.is_set()
        assert {call.kwargs.get("status") for call in handler.update_state.await_args_list} <= {None, "in_progress"}
        kwargs["proxy_logging_obj"].post_call_failure_hook.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_cancel_while_the_stream_waits_for_its_first_event_leaves_the_failure_report_to_the_stream(
        self,
    ) -> None:
        from litellm.proxy.response_polling.background_streaming import background_streaming_task

        stopped: Final = asyncio.Event()

        async def body_before_its_first_event() -> AsyncIterator[str]:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                stopped.set()
                raise
            yield "data: [DONE]"

        silent_response: Final = Mock()
        silent_response.body_iterator = body_before_its_first_event()
        handler: Final = _streaming_polling_handler(status="cancelled")
        kwargs: Final = _make_background_streaming_kwargs("poll_cancelled_before_first_event", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(return_value=silent_response)
            await asyncio.wait_for(background_streaming_task(**kwargs), timeout=5)

        assert stopped.is_set()
        kwargs["proxy_logging_obj"].post_call_failure_hook.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_cancel_before_the_upstream_answers_reports_one_client_disconnect(self) -> None:
        from fastapi import HTTPException

        from litellm.proxy.response_polling.background_streaming import background_streaming_task

        upstream_cancelled: Final = asyncio.Event()

        async def upstream_that_never_answers(**_: object) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                upstream_cancelled.set()
                raise

        handler: Final = _streaming_polling_handler(status="cancelled")
        kwargs: Final = _make_background_streaming_kwargs("poll_cancelled_before_upstream", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = upstream_that_never_answers
            await asyncio.wait_for(background_streaming_task(**kwargs), timeout=5)

        report: Final = kwargs["proxy_logging_obj"].post_call_failure_hook
        assert isinstance(report, AsyncMock)
        report.assert_awaited_once()
        assert report.await_args is not None
        reported: Final = report.await_args.kwargs
        assert upstream_cancelled.is_set()
        assert isinstance(reported["original_exception"], HTTPException)
        assert reported["original_exception"].status_code == 499
        assert reported["request_data"] is kwargs["data"]
        assert reported["user_api_key_dict"] is kwargs["user_api_key_dict"]
        assert reported["dispatched_call_type"] == "aresponses"

    @pytest.mark.asyncio
    async def test_a_cancel_whose_stream_teardown_already_billed_the_call_reports_no_second_disconnect(self) -> None:
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.response_polling.background_streaming import background_streaming_task

        logging_obj: Final = Logging(
            model="claude-haiku-5-5",
            messages=[],
            stream=True,
            call_type="aresponses",
            start_time=datetime.now(timezone.utc),
            litellm_call_id="bg-cancel-billed",
            function_id="bg-cancel-billed",
        )

        upstream_cancelled: Final = asyncio.Event()

        async def upstream_whose_teardown_bills_the_partial(**_: object) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                logging_obj.model_call_details["has_dispatched_final_stream_success"] = True
                upstream_cancelled.set()
                raise

        handler: Final = _streaming_polling_handler(status="cancelled")
        kwargs: Final = _make_background_streaming_kwargs("poll_cancelled_after_teardown_billed", handler)
        kwargs["data"]["litellm_logging_obj"] = logging_obj

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = upstream_whose_teardown_bills_the_partial
            await asyncio.wait_for(background_streaming_task(**kwargs), timeout=5)

        assert upstream_cancelled.is_set()
        kwargs["proxy_logging_obj"].post_call_failure_hook.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_cancel_during_a_blocked_state_write_closes_the_upstream_stream(self) -> None:
        from starlette.responses import StreamingResponse

        from litellm.proxy.response_polling.background_streaming import background_streaming_task

        closed: Final = asyncio.Event()

        async def body() -> AsyncIterator[str]:
            try:
                yield f"data: {json.dumps({'type': 'response.output_item.added', 'item': {'id': 'item_1'}})}"
                yield "data: [DONE]"
                yield f"data: {json.dumps({'type': 'response.in_progress'})}"
            finally:
                closed.set()

        async def output_writes_block(**fields: object) -> None:
            if "output" in fields:
                await asyncio.Event().wait()

        handler: Final = _streaming_polling_handler(status="cancelled")
        handler.update_state.side_effect = output_writes_block
        kwargs: Final = _make_background_streaming_kwargs("poll_cancelled_mid_write", handler)

        with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as MockProcessor:
            MockProcessor.return_value.base_process_llm_request = AsyncMock(return_value=StreamingResponse(body()))
            await asyncio.wait_for(background_streaming_task(**kwargs), timeout=5)

        assert closed.is_set()
        assert {call.kwargs.get("status") for call in handler.update_state.await_args_list} <= {None, "in_progress"}


_MESSAGE_ADDED: Final = {
    "type": "response.output_item.added",
    "item": {"id": "msg_1", "type": "message", "role": "assistant", "content": []},
}
_PART_ADDED: Final = {
    "type": "response.content_part.added",
    "item_id": "msg_1",
    "content_index": 0,
    "part": {"type": "output_text", "text": ""},
}
_DELTAS: Final = tuple(
    {"type": "response.output_text.delta", "item_id": "msg_1", "content_index": 0, "delta": delta}
    for delta in ("Hel", "lo")
)
_PART_DONE: Final = {
    "type": "response.content_part.done",
    "item_id": "msg_1",
    "content_index": 0,
    "part": {"type": "output_text", "text": "Hello!"},
}
_MESSAGE_DONE: Final = {
    "type": "response.output_item.done",
    "item": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Hello, world"}],
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "expected_content"),
    [
        ((_MESSAGE_ADDED, _PART_ADDED, *_DELTAS), [{"type": "output_text", "text": "Hello"}]),
        ((_MESSAGE_ADDED, _PART_ADDED, *_DELTAS, _PART_DONE), [{"type": "output_text", "text": "Hello!"}]),
        (
            (_MESSAGE_ADDED, _PART_ADDED, *_DELTAS, _PART_DONE, _MESSAGE_DONE),
            [{"type": "output_text", "text": "Hello, world"}],
        ),
    ],
)
async def test_a_background_stream_writes_the_message_its_events_build(
    events: tuple[Mapping[str, object], ...], expected_content: list[dict[str, str]]
) -> None:
    from litellm.proxy.response_polling.background_streaming import background_streaming_task

    async def body() -> AsyncIterator[str]:
        yield "data: {not json"
        for event in events:
            yield f"data: {json.dumps(event)}"
        yield "data: [DONE]"

    streamed: Final = Mock()
    streamed.body_iterator = body()
    handler: Final = _streaming_polling_handler()
    kwargs: Final = _make_background_streaming_kwargs("poll_message", handler)

    with patch(  # test-quality-ok: the processor is built inside the task, same idiom as the sibling tests
        "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
    ) as MockProcessor:
        MockProcessor.return_value.base_process_llm_request = AsyncMock(return_value=streamed)
        await background_streaming_task(**kwargs)

    writes: Final = handler.update_state.await_args_list
    written_outputs: Final = [call.kwargs["output"] for call in writes if "output" in call.kwargs]
    assert [list(item["content"]) for item in written_outputs[-1]] == [expected_content]
    assert handler.update_state.await_args_list[-1].kwargs["status"] == "completed"


class TestEdgeCases:
    """Test edge cases and error scenarios"""

    def test_polling_id_detection_edge_cases(self):
        """Test polling ID detection with edge cases"""
        # Empty string
        assert ResponsePollingHandler.is_polling_id("") is False

        # Just prefix without UUID
        assert ResponsePollingHandler.is_polling_id("litellm_poll_") is True

        # Similar but different prefix
        assert ResponsePollingHandler.is_polling_id("litellm_polling_abc") is False

        # Case sensitivity
        assert ResponsePollingHandler.is_polling_id("LITELLM_POLL_abc") is False

    @pytest.mark.asyncio
    async def test_create_initial_state_with_empty_metadata(self):
        """Test create_initial_state handles missing metadata gracefully"""
        mock_redis = AsyncMock()
        handler = ResponsePollingHandler(redis_cache=mock_redis)

        response = await handler.create_initial_state(
            polling_id="litellm_poll_test",
            request_data={"model": "gpt-4o"},  # No metadata field
        )

        assert response.metadata == {}

    @pytest.mark.asyncio
    async def test_update_state_with_none_output_clears_output(self):
        """Test that output=[] explicitly sets empty output"""
        mock_redis = _RedisStandIn.holding(
            {
                "id": "litellm_poll_test",
                "object": "response",
                "status": "in_progress",
                "output": [{"id": "item_1"}],  # Has existing output
                "created_at": 1234567890,
            }
        )

        handler = ResponsePollingHandler(redis_cache=mock_redis)

        await handler.update_state(
            polling_id="litellm_poll_test",
            output=[],  # Explicitly set empty
        )

        stored = await handler.get_state("litellm_poll_test")

        assert stored["output"] == []


@pytest.mark.parametrize(
    ("request_data", "expected_metadata"),
    [
        (
            {"model": "gpt-4o", "input": "Hello", "metadata": {"trace": "t-1", "tags": ["a", None], "attempt": 2}},
            {"trace": "t-1", "tags": ["a", None], "attempt": 2},
        ),
        ({"model": "gpt-4o", "metadata": {}}, {}),
        ({"model": "gpt-4o", "metadata": None}, None),
        ({"model": "gpt-4o"}, {}),
        ({"id": "resp_from_client", "status": "completed", "output": ["x"], "usage": {"total_tokens": 9}}, {}),
    ],
)
async def test_create_initial_state_carries_only_the_request_metadata_into_the_queued_response(
    request_data, expected_metadata
):
    handler = ResponsePollingHandler(redis_cache=None)

    response = await handler.create_initial_state(polling_id="litellm_poll_abc", request_data=request_data)

    assert repr(response.metadata) == repr(expected_metadata)
    assert type(response.created_at) is int
    assert response.model_dump(exclude={"created_at", "metadata"}, exclude_none=True) == {
        "id": "litellm_poll_abc",
        "object": "response",
        "status": "queued",
        "output": [],
    }
    assert response.model_fields_set == {"id", "object", "status", "created_at", "output", "metadata", "usage"}


@pytest.mark.parametrize("metadata", ["trace-1", ["trace", "t-1"], 7, True, b"trace"])
async def test_create_initial_state_rejects_request_metadata_that_is_not_an_object(metadata):
    handler = ResponsePollingHandler(redis_cache=None)

    with pytest.raises(ValidationError) as rejected:
        await handler.create_initial_state(polling_id="litellm_poll_abc", request_data={"metadata": metadata})

    assert rejected.value.title == "ResponsesAPIResponse"
    assert [(error["loc"], error["type"], repr(error["input"])) for error in rejected.value.errors()] == [
        (("metadata",), "dict_type", repr(metadata))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delta_type",
    [
        "response.output_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning.delta",
        None,
    ],
)
async def test_background_timings_survive_retrieval_after_completion(delta_type):
    from litellm.proxy.response_polling.background_streaming import background_streaming_task

    handler = ResponsePollingHandler(redis_cache=_RedisStandIn())
    await handler.create_initial_state("litellm_poll_timing", {"model": "gpt-4o"})
    clock = [100.0]

    async def stream():
        clock[0] = 101.0
        yield 'data: {"type":"response.output_text.delta","delta":""}\n\n'
        yield 'data: {"type":"response.mcp_call.in_progress"}\n\n'
        if delta_type:
            clock[0] = 102.0
            yield f"data: {json.dumps({'type': delta_type, 'delta': 'Hello'})}\n\n"
            partial = await handler.get_state("litellm_poll_timing")
            assert partial is not None
            assert partial["status"] == "in_progress"
            assert partial["litellm_response_timing"] == {"time_to_first_token_ms": 2000.0}
        clock[0] = 110.0
        yield 'data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n'
        clock[0] = 5000.0
        yield "data: [DONE]\n\n"

    from starlette.responses import StreamingResponse

    with (
        patch(
            "litellm.proxy.response_polling.background_streaming.perf_counter",
            create=True,
            side_effect=lambda: clock[0],
        ),
        patch(
            # test-quality-ok: processor is constructed inside the task; supply the upstream SSE boundary like sibling tests
            "litellm.proxy.response_polling.background_streaming.ProxyBaseLLMRequestProcessing"
        ) as processor,
    ):
        processor.return_value.base_process_llm_request = AsyncMock(return_value=StreamingResponse(stream()))
        await background_streaming_task(**_make_background_streaming_kwargs("litellm_poll_timing", handler))
        state = await handler.get_state("litellm_poll_timing")
        assert state is not None
        expected = {"total_latency_ms": 10000.0}
        if delta_type:
            expected["time_to_first_token_ms"] = 2000.0
        assert state["litellm_response_timing"] == expected
        clock[0] = 10000.0
        assert (await handler.get_state("litellm_poll_timing"))["litellm_response_timing"] == expected
