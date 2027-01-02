"""
Tests for ResponsesIDSecurity hook.

Tests the security hook that prevents user B from seeing response from user A.
"""

import datetime
import json
from collections.abc import Callable, Mapping
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from openai.types.responses import ResponseFunctionToolCall
from pydantic import TypeAdapter

from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.hooks.responses_id_security import (
    ResponsesIDSecurity,
    _streams_response_ids,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.base import BaseLiteLLMOpenAIResponseObject
from litellm.types.llms.openai import (
    GenericEvent,
    OutputItemAddedEvent,
    OutputItemDoneEvent,
    OutputTextDeltaEvent,
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.utils import (
    ADDRESSED_COMPARISON_RESPONSE_ID_FIELD,
    CallTypesLiteral,
    Choices,
    Message,
    ModelResponse,
    SpecialEnums,
    Usage,
)


@pytest.fixture
def responses_id_security():
    """Fixture that creates a ResponsesIDSecurity instance."""
    return ResponsesIDSecurity()


@pytest.fixture
def mock_user_api_key_dict():
    """Fixture that creates a mock UserAPIKeyAuth object."""
    mock_auth = MagicMock()
    mock_auth.user_id = "test-user-123"
    mock_auth.team_id = "test-team-123"
    mock_auth.token = "test-token"
    mock_auth.user_role = None
    return mock_auth


@pytest.fixture
def mock_cache():
    """Fixture that creates a mock DualCache object."""
    return MagicMock()


class TestIsEncryptedResponseId:
    """Test _is_encrypted_response_id function"""

    def test_is_encrypted_response_id_valid(self, responses_id_security):
        """Test that a properly encrypted response ID is identified correctly"""
        # Patch at the module level where it's imported
        import litellm.proxy.hooks.responses_id_security as responses_module

        with patch.object(responses_module, "decrypt_value_helper") as mock_decrypt:
            mock_decrypt.return_value = (
                f"{SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value}response_id:resp_123;user_id:user-456"
            )

            result = responses_id_security._is_encrypted_response_id("resp_encrypted_value")

            assert result is True
            mock_decrypt.assert_called_once()

    def test_is_encrypted_response_id_invalid(self, responses_id_security):
        """Test that an unencrypted response ID returns False"""
        # Patch at the module level where it's imported
        import litellm.proxy.hooks.responses_id_security as responses_module

        with patch.object(responses_module, "decrypt_value_helper") as mock_decrypt:
            mock_decrypt.return_value = None

            result = responses_id_security._is_encrypted_response_id("resp_plain_value")

            assert result is False


class TestDecryptResponseId:
    """Test _decrypt_response_id function"""

    def test_decrypt_response_id_valid(self, responses_id_security):
        """Test decrypting a valid encrypted response ID"""
        # Patch at the module level where it's imported
        import litellm.proxy.hooks.responses_id_security as responses_module

        with patch.object(responses_module, "decrypt_value_helper") as mock_decrypt:
            mock_decrypt.return_value = f"{SpecialEnums.LITELM_MANAGED_FILE_ID_PREFIX.value}response_id:resp_original_123;user_id:user-456;team_id:team-789"

            original_id, user_id, team_id = responses_id_security._decrypt_response_id("resp_encrypted_value")

            assert original_id == "resp_original_123"
            assert user_id == "user-456"
            assert team_id == "team-789"

    def test_decrypt_response_id_no_encryption(self, responses_id_security):
        """Test decrypting a non-encrypted response ID"""
        # Patch at the module level where it's imported
        import litellm.proxy.hooks.responses_id_security as responses_module

        with patch.object(responses_module, "decrypt_value_helper") as mock_decrypt:
            mock_decrypt.return_value = None

            original_id, user_id, team_id = responses_id_security._decrypt_response_id("resp_plain_value")

            assert original_id == "resp_plain_value"
            assert user_id is None
            assert team_id is None


class TestCheckUserAccessToResponseId:
    """Test check_user_access_to_response_id function"""

    def test_check_user_access_same_user(self, responses_id_security, mock_user_api_key_dict):
        """Test that same user has access to their response ID"""
        result = responses_id_security.check_user_access_to_response_id(
            response_id_user_id="test-user-123",
            response_id_team_id="test-team-123",
            user_api_key_dict=mock_user_api_key_dict,
        )

        assert result is True

    def test_check_user_access_different_user_raises_exception(self, responses_id_security, mock_user_api_key_dict):
        """Test that different user is denied access to response ID"""
        with patch("litellm.proxy.proxy_server.general_settings", {}):
            with pytest.raises(HTTPException) as exc_info:
                responses_id_security.check_user_access_to_response_id(
                    response_id_user_id="different-user-456",
                    response_id_team_id="test-team-123",
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 403
            assert "Forbidden" in exc_info.value.detail

    def test_check_user_access_different_team_raises_exception(self, responses_id_security, mock_user_api_key_dict):
        """Test that different team is denied access to response ID"""
        with patch("litellm.proxy.proxy_server.general_settings", {}):
            with pytest.raises(HTTPException) as exc_info:
                responses_id_security.check_user_access_to_response_id(
                    response_id_user_id=None,
                    response_id_team_id="different-team-456",
                    user_api_key_dict=mock_user_api_key_dict,
                )

            assert exc_info.value.status_code == 403
            assert "Forbidden" in exc_info.value.detail

    def test_check_user_access_team_a_to_team_b_without_user_id(self, responses_id_security):
        """Test that key from team A (without user_id) cannot access response from team B (without user_id)"""
        # Create a mock user from team A without user_id
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            with pytest.raises(HTTPException) as exc_info:
                responses_id_security.check_user_access_to_response_id(
                    response_id_user_id=None,
                    response_id_team_id="team-b",
                    user_api_key_dict=mock_auth_team_a,
                )

            assert exc_info.value.status_code == 403
            assert "team" in exc_info.value.detail.lower()

    def test_check_user_access_team_a_to_team_b_with_user_id(self, responses_id_security):
        """Test that key from team A (without user_id) cannot access response from team B (with user_id)"""
        # Create a mock user from team A without user_id
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        with patch("litellm.proxy.proxy_server.general_settings", {}):
            with pytest.raises(HTTPException) as exc_info:
                responses_id_security.check_user_access_to_response_id(
                    response_id_user_id="user-from-team-b",
                    response_id_team_id="team-b",
                    user_api_key_dict=mock_auth_team_a,
                )

            # Access should be denied with 403. Could fail on user_id or team_id check.
            assert exc_info.value.status_code == 403
            assert "forbidden" in exc_info.value.detail.lower()

    def test_check_user_access_same_team_without_user_id(self, responses_id_security):
        """Test that key from team A (without user_id) can access response from same team A (without user_id)"""
        # Create a mock user from team A without user_id
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        result = responses_id_security.check_user_access_to_response_id(
            response_id_user_id=None,
            response_id_team_id="team-a",
            user_api_key_dict=mock_auth_team_a,
        )

        assert result is True

    def test_check_user_access_admin_can_access_any_response(self, responses_id_security):
        """Test that proxy admin can access any response ID"""
        from litellm.proxy._types import LitellmUserRoles

        # Create a mock admin user
        mock_admin_auth = MagicMock()
        mock_admin_auth.user_id = "admin-user"
        mock_admin_auth.team_id = "admin-team"
        mock_admin_auth.user_role = LitellmUserRoles.PROXY_ADMIN.value

        # Admin should be able to access response from different team and different user
        result = responses_id_security.check_user_access_to_response_id(
            response_id_user_id="some-other-user",
            response_id_team_id="some-other-team",
            user_api_key_dict=mock_admin_auth,
        )

        assert result is True

    def test_check_user_access_security_disabled(self, responses_id_security, mock_user_api_key_dict):
        """Test that when security is disabled, any user can access any response"""
        with patch(
            "litellm.proxy.proxy_server.general_settings",
            {"disable_responses_id_security": True},
        ):
            # User from team A should be able to access response from team B when security is disabled
            result = responses_id_security.check_user_access_to_response_id(
                response_id_user_id="different-user",
                response_id_team_id="different-team",
                user_api_key_dict=mock_user_api_key_dict,
            )

            assert result is True


class TestAsyncPreCallHook:
    """Test async_pre_call_hook function"""

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_aresponses_with_previous_response_id(
        self, responses_id_security, mock_user_api_key_dict, mock_cache
    ):
        """Test pre-call hook decrypts previous_response_id for aresponses call"""
        data = {"previous_response_id": "resp_encrypted_value"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_123", "test-user-123", "test-team-123"),
            ):
                result = await responses_id_security.async_pre_call_hook(
                    user_api_key_dict=mock_user_api_key_dict,
                    cache=mock_cache,
                    data=data,
                    call_type="aresponses",
                )

                assert result["previous_response_id"] == "resp_original_123"

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_aget_responses(self, responses_id_security, mock_user_api_key_dict, mock_cache):
        """Test pre-call hook decrypts response_id for aget_responses call"""
        data = {"response_id": "resp_encrypted_456"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_456", "test-user-123", "test-team-123"),
            ):
                result = await responses_id_security.async_pre_call_hook(
                    user_api_key_dict=mock_user_api_key_dict,
                    cache=mock_cache,
                    data=data,
                    call_type="aget_responses",
                )

                assert result["response_id"] == "resp_original_456"

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_team_a_accessing_team_b_response(self, responses_id_security, mock_cache):
        """Test pre-call hook prevents team A from accessing team B response"""
        # Create a mock user from team A
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        data = {"response_id": "resp_encrypted_team_b"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_team_b", None, "team-b"),
            ):
                with patch("litellm.proxy.proxy_server.general_settings", {}):
                    with pytest.raises(HTTPException) as exc_info:
                        await responses_id_security.async_pre_call_hook(
                            user_api_key_dict=mock_auth_team_a,
                            cache=mock_cache,
                            data=data,
                            call_type="aget_responses",
                        )

                    assert exc_info.value.status_code == 403
                    assert "team" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_team_a_accessing_team_b_with_user(self, responses_id_security, mock_cache):
        """Test pre-call hook prevents team A (no user) from accessing team B response (with user)"""
        # Create a mock user from team A without user_id
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        data = {"response_id": "resp_encrypted_team_b_with_user"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_team_b", "user-from-team-b", "team-b"),
            ):
                with patch("litellm.proxy.proxy_server.general_settings", {}):
                    with pytest.raises(HTTPException) as exc_info:
                        await responses_id_security.async_pre_call_hook(
                            user_api_key_dict=mock_auth_team_a,
                            cache=mock_cache,
                            data=data,
                            call_type="aget_responses",
                        )

                    # Access should be denied with 403. Could fail on user_id or team_id check.
                    assert exc_info.value.status_code == 403
                    assert "forbidden" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_same_team_access(self, responses_id_security, mock_cache):
        """Test pre-call hook allows team A to access their own team's response"""
        # Create a mock user from team A
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        data = {"response_id": "resp_encrypted_team_a"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_team_a", None, "team-a"),
            ):
                result = await responses_id_security.async_pre_call_hook(
                    user_api_key_dict=mock_auth_team_a,
                    cache=mock_cache,
                    data=data,
                    call_type="aget_responses",
                )

                assert result["response_id"] == "resp_original_team_a"

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_adelete_responses_team_security(self, responses_id_security, mock_cache):
        """Test pre-call hook prevents team A from deleting team B's response"""
        # Create a mock user from team A
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        data = {"response_id": "resp_encrypted_team_b"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_team_b", None, "team-b"),
            ):
                with patch("litellm.proxy.proxy_server.general_settings", {}):
                    with pytest.raises(HTTPException) as exc_info:
                        await responses_id_security.async_pre_call_hook(
                            user_api_key_dict=mock_auth_team_a,
                            cache=mock_cache,
                            data=data,
                            call_type="adelete_responses",
                        )

                    assert exc_info.value.status_code == 403
                    assert "team" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_acancel_responses_team_security(self, responses_id_security, mock_cache):
        """Test pre-call hook prevents team A from canceling team B's response"""
        # Create a mock user from team A
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        data = {"response_id": "resp_encrypted_team_b"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_team_b", None, "team-b"),
            ):
                with patch("litellm.proxy.proxy_server.general_settings", {}):
                    with pytest.raises(HTTPException) as exc_info:
                        await responses_id_security.async_pre_call_hook(
                            user_api_key_dict=mock_auth_team_a,
                            cache=mock_cache,
                            data=data,
                            call_type="acancel_responses",
                        )

                    assert exc_info.value.status_code == 403
                    assert "team" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_alist_input_items_decrypts_response_id(
        self, responses_id_security, mock_user_api_key_dict, mock_cache
    ):
        data = {"response_id": "resp_encrypted_789"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_789", "test-user-123", "test-team-123"),
            ):
                result = await responses_id_security.async_pre_call_hook(
                    user_api_key_dict=mock_user_api_key_dict,
                    cache=mock_cache,
                    data=data,
                    call_type="alist_input_items",
                )

                assert result is not None
                assert result["response_id"] == "resp_original_789"

    @pytest.mark.asyncio
    async def test_async_pre_call_hook_alist_input_items_team_security(self, responses_id_security, mock_cache):
        mock_auth_team_a = MagicMock()
        mock_auth_team_a.user_id = None
        mock_auth_team_a.team_id = "team-a"
        mock_auth_team_a.user_role = None

        data = {"response_id": "resp_encrypted_team_b"}

        with patch.object(responses_id_security, "_is_encrypted_response_id", return_value=True):
            with patch.object(
                responses_id_security,
                "_decrypt_response_id",
                return_value=("resp_original_team_b", None, "team-b"),
            ):
                with patch("litellm.proxy.proxy_server.general_settings", {}):
                    with pytest.raises(HTTPException) as exc_info:
                        await responses_id_security.async_pre_call_hook(
                            user_api_key_dict=mock_auth_team_a,
                            cache=mock_cache,
                            data=data,
                            call_type="alist_input_items",
                        )

                    assert exc_info.value.status_code == 403
                    assert "team" in exc_info.value.detail.lower()


class TestStreamsResponseIds:
    """Test the route gate that decides whether a streamed response id is encrypted."""

    @pytest.mark.parametrize(
        "route",
        [
            "/v1/responses",
            "/responses",
            "/openai/v1/responses",
            "/v1/responses/resp_abc",
            "/responses/resp_abc",
            "/openai/v1/responses/resp_abc",
        ],
    )
    def test_create_and_retrieve_routes_match(self, route):
        assert _streams_response_ids(route) is True

    @pytest.mark.parametrize(
        "route",
        [
            None,
            "/chat/completions",
            "/openai/v1/chat/completions",
            "/v1/responses/",
            "/v1/responses/resp_abc/input_items",
            "/v1/responsesX",
            "/responsesX",
        ],
    )
    def test_other_routes_do_not_match(self, route):
        assert _streams_response_ids(route) is False


class TestAsyncPostCallStreamingIteratorHook:
    """Regression test for LIT-6167: streamed responses on /openai/v1/responses and
    /responses must have their ids security-encrypted, not just on the exact
    /v1/responses path. A streamed create emits ResponseCompletedEvent, whose
    client-visible id lives on event.response.id, so the test drives that production
    event shape (not a top-level id) and uses real encryption, asserting the id
    round-trips back to the raw provider id plus the caller's user/team, which is the
    access-control wrapper the aliases were leaking without."""

    @staticmethod
    async def _agen(chunks):
        for chunk in chunks:
            yield chunk

    @staticmethod
    def _completed_event(response_id):
        return ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=ResponsesAPIResponse(
                id=response_id,
                created_at=0,
                model="gpt-5.1",
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
            ),
        )

    async def _drain_streamed_id(self, responses_id_security, route, monkeypatch):
        monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt-key-abcdefghij")
        event = self._completed_event("resp_rawprovider123")

        mock_auth = MagicMock()
        mock_auth.user_id = "user-a"
        mock_auth.team_id = "team-a"
        mock_auth.request_route = route

        collected = [
            out
            async for out in responses_id_security.async_post_call_streaming_iterator_hook(
                user_api_key_dict=mock_auth,
                response=self._agen([event]),
                request_data={},
            )
        ]
        return collected[0].response.id

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route",
        [
            "/v1/responses",
            "/responses",
            "/openai/v1/responses",
            "/v1/responses/resp_rawprovider123",
            "/openai/v1/responses/resp_rawprovider123",
        ],
    )
    async def test_streamed_id_encrypted_on_all_responses_routes(self, responses_id_security, route, monkeypatch):
        streamed_id = await self._drain_streamed_id(responses_id_security, route, monkeypatch)

        assert streamed_id != "resp_rawprovider123"
        assert responses_id_security._is_encrypted_response_id(streamed_id)
        assert responses_id_security._decrypt_response_id(streamed_id) == (
            "resp_rawprovider123",
            "user-a",
            "team-a",
        )

    @pytest.mark.asyncio
    async def test_streamed_id_untouched_on_non_responses_route(self, responses_id_security, monkeypatch):
        streamed_id = await self._drain_streamed_id(responses_id_security, "/chat/completions", monkeypatch)

        assert streamed_id == "resp_rawprovider123"
        assert not responses_id_security._is_encrypted_response_id(streamed_id)


class TestStreamedGenericEventIdEncryption:
    """A background stream carries event types with no typed model, which arrive as
    GenericEvent holding a plain dict. Those used to skip encryption while their typed
    siblings were encrypted, so one stream advertised two ids and the unencrypted one
    skipped the ownership check. Asserts the property rather than one event type: every
    id a client can see is the same encrypted id, and the raw one appears in no frame."""

    RAW_ID = "resp_rawprovider123"

    @staticmethod
    async def _agen(chunks):
        for chunk in chunks:
            yield chunk

    @classmethod
    def _typed_event(cls, event_type):
        return {
            ResponsesAPIStreamEvents.RESPONSE_CREATED: ResponseCreatedEvent,
            ResponsesAPIStreamEvents.RESPONSE_COMPLETED: ResponseCompletedEvent,
        }[event_type](
            type=event_type,
            response=ResponsesAPIResponse(
                id=cls.RAW_ID,
                created_at=0,
                model="gpt-5.1",
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
            ),
        )

    @classmethod
    def _background_stream(cls):
        return [
            cls._typed_event(ResponsesAPIStreamEvents.RESPONSE_CREATED),
            GenericEvent(
                type="response.queued",
                response={"id": cls.RAW_ID, "status": "queued"},
            ),
            GenericEvent(type="keepalive"),
            GenericEvent(
                type="response.some_event_openai_adds_later",
                response={"id": cls.RAW_ID, "status": "in_progress"},
            ),
            cls._typed_event(ResponsesAPIStreamEvents.RESPONSE_COMPLETED),
        ]

    @staticmethod
    def _advertised_ids(events):
        nested = (getattr(event, "response", None) for event in events)
        return [
            payload["id"] if isinstance(payload, dict) else payload.id for payload in nested if payload is not None
        ] + [event.id for event in events if isinstance(getattr(event, "id", None), str)]

    async def _drain(self, responses_id_security, monkeypatch):
        monkeypatch.setenv("LITELLM_SALT_KEY", "sk-test-salt-key-abcdefghij")

        mock_auth = MagicMock()
        mock_auth.user_id = "user-a"
        mock_auth.team_id = "team-a"
        mock_auth.request_route = "/v1/responses"

        return [
            out
            async for out in responses_id_security.async_post_call_streaming_iterator_hook(
                user_api_key_dict=mock_auth,
                response=self._agen(self._background_stream()),
                request_data={},
            )
        ]

    @pytest.mark.asyncio
    async def test_every_event_advertises_the_same_encrypted_id(self, responses_id_security, monkeypatch):
        events = await self._drain(responses_id_security, monkeypatch)
        advertised = self._advertised_ids(events)

        assert len(advertised) == 4
        assert len(set(advertised)) == 1

        streamed_id = advertised[0]
        assert streamed_id != self.RAW_ID
        assert responses_id_security._is_encrypted_response_id(streamed_id)
        assert responses_id_security._decrypt_response_id(streamed_id) == (
            self.RAW_ID,
            "user-a",
            "team-a",
        )

    @pytest.mark.asyncio
    async def test_raw_provider_id_never_reaches_the_client(self, responses_id_security, monkeypatch):
        events = await self._drain(responses_id_security, monkeypatch)

        assert [self.RAW_ID in event.model_dump_json() for event in events] == [False] * len(events)

    @pytest.mark.asyncio
    async def test_sibling_fields_survive_the_rewrite(self, responses_id_security, monkeypatch):
        _, queued, keepalive, later, _ = await self._drain(responses_id_security, monkeypatch)

        assert queued.response["status"] == "queued"
        assert later.response["status"] == "in_progress"
        assert keepalive.type == "keepalive"
        assert getattr(keepalive, "response", None) is None


class TestAsyncPostCallSuccessHook:
    """Test async_post_call_success_hook function"""

    @pytest.mark.asyncio
    async def test_async_post_call_success_hook_encrypts_response(self, responses_id_security, mock_user_api_key_dict):
        """Test post-call hook encrypts ResponsesAPIResponse"""
        mock_response = ResponsesAPIResponse(id="resp_789", created_at=1234567890, output=[], status="completed")
        data = {}

        with patch.object(responses_id_security, "_encrypt_response_id", return_value=mock_response) as mock_encrypt:
            result = await responses_id_security.async_post_call_success_hook(
                data=data,
                user_api_key_dict=mock_user_api_key_dict,
                response=mock_response,
            )

            mock_encrypt.assert_called_once_with(mock_response, mock_user_api_key_dict, request_cache=None)
            assert result == mock_response

    @pytest.mark.asyncio
    async def test_async_post_call_success_hook_non_responses_api_response(
        self, responses_id_security, mock_user_api_key_dict
    ):
        """Test post-call hook passes through non-ResponsesAPIResponse objects"""
        mock_response = {"id": "some-other-response", "data": "test"}
        data = {}

        result = await responses_id_security.async_post_call_success_hook(
            data=data,
            user_api_key_dict=mock_user_api_key_dict,
            response=mock_response,
        )

        assert result == mock_response


_FABRICATED_PROVIDER_RESPONSE_ID = "resp_fabricatedprovideridaaaaaaaaaaaaaaaa"
_FABRICATED_UNMANAGED_ID = "resp_fabricatedunmanagedidbbbbbbbbbbbbbbbb"
_UNIT_TEST_SALT_KEY = "lit6837-unit-test-salt-key"
_ADDRESSED_ID_FIELD_BY_CALL_TYPE = {
    "aresponses": "previous_response_id",
    "acompact_responses": "previous_response_id",
    "aget_responses": "response_id",
    "adelete_responses": "response_id",
    "acancel_responses": "response_id",
    "alist_input_items": "response_id",
}


@pytest.fixture
def salt_key_env(monkeypatch):
    """Give the encrypt/decrypt helpers a real salt key so ids round-trip for real."""
    monkeypatch.setenv("LITELLM_SALT_KEY", _UNIT_TEST_SALT_KEY)
    return _UNIT_TEST_SALT_KEY


def _hook(
    general_settings: Mapping[str, object] | None = None, signing_key: str | None = _UNIT_TEST_SALT_KEY
) -> ResponsesIDSecurity:
    settings = general_settings if general_settings is not None else {}
    return ResponsesIDSecurity(
        general_settings_reader=lambda: settings,
        signing_key_reader=lambda: signing_key,
    )


def _auth(
    user_id: str = "owner-user", team_id: str = "owner-team", user_role: LitellmUserRoles | None = None
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(user_id=user_id, team_id=team_id, user_role=user_role)


def _issue_managed_id(
    hook: ResponsesIDSecurity, owner: UserAPIKeyAuth, provider_response_id: str = _FABRICATED_PROVIDER_RESPONSE_ID
) -> str:
    """Mint an id exactly the way the proxy hands one to a client on create."""
    issued = hook._encrypt_response_id(  # pyright: ignore[reportPrivateUsage]  # mints ids the way create does
        ResponsesAPIResponse(id=provider_response_id, created_at=1234567890, output=[], status="completed"),
        owner,
    )
    return ResponsesAPIResponse.model_validate(issued).id


def _comparison_options(data: object, nested: bool) -> Mapping[str, str]:
    request: Final = TypeAdapter(dict[str, object]).validate_python(data)
    container: Final = TypeAdapter(dict[str, object]).validate_python(request["extra_body"]) if nested else request
    return TypeAdapter(dict[str, str]).validate_python(container["prompt_cache_options"])


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize("stranger", ("user", "team"))
@pytest.mark.parametrize("allow_unmanaged", (False, True))
async def test_regression_comparison_id_reentry_keeps_ownership_after_owner_retry(
    salt_key_env: str, nested: bool, stranger: str, allow_unmanaged: bool
) -> None:
    hook: Final = _hook({"allow_unmanaged_response_ids": allow_unmanaged}, signing_key=salt_key_env)
    owner: Final = UserAPIKeyAuth(user_id="owner-user", team_id="owner-team")
    caller: Final = UserAPIKeyAuth(
        user_id="stranger-user" if stranger == "user" else owner.user_id,
        team_id="stranger-team" if stranger == "team" else owner.team_id,
    )
    cache: Final = DualCache()
    issued: Final = ResponsesAPIResponse.model_validate(
        await hook.async_post_call_success_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            data={},
            user_api_key_dict=owner,
            response=ResponsesAPIResponse(
                id=_FABRICATED_PROVIDER_RESPONSE_ID, created_at=1234567890, output=[], status="completed"
            ),
        )
    )
    assert issued.id != _FABRICATED_PROVIDER_RESPONSE_ID
    options: Final = {"comparison_response_id": issued.id}
    request: Final = {"extra_body": {"prompt_cache_options": options}} if nested else {"prompt_cache_options": options}
    first: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner, cache=cache, data=request, call_type="aresponses"
        )
    )
    retried: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner, cache=cache, data=request, call_type="aresponses"
        )
    )
    with pytest.raises(HTTPException) as refusal:
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=caller, cache=cache, data=request, call_type="aresponses"
        )
    assert refusal.value.status_code == 403
    assert f"not associated with the {stranger}" in refusal.value.detail
    assert _comparison_options(first, nested) == {"comparison_response_id": _FABRICATED_PROVIDER_RESPONSE_ID}
    assert _comparison_options(retried, nested) == {"comparison_response_id": _FABRICATED_PROVIDER_RESPONSE_ID}
    assert _comparison_options(request, nested) == {"comparison_response_id": issued.id}


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize("replacement", ("resp_vendor_raw", "resp_!!!not-base64", ""))
async def test_guard_comparison_id_replaced_after_owner_hook_reaches_provider_unchanged(
    salt_key_env: str, nested: bool, replacement: str
) -> None:
    hook: Final = ResponsesIDSecurity(
        general_settings_reader=lambda: {"allow_unmanaged_response_ids": True},
        signing_key_reader=lambda: salt_key_env,
    )
    owner: Final = UserAPIKeyAuth(user_id="owner-user", team_id="owner-team")
    cache: Final = DualCache()
    issued: Final = ResponsesAPIResponse.model_validate(
        await hook.async_post_call_success_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            data={},
            user_api_key_dict=owner,
            response=ResponsesAPIResponse(
                id=_FABRICATED_PROVIDER_RESPONSE_ID, created_at=1234567890, output=[], status="completed"
            ),
        )
    )
    first_options: Final = {"comparison_response_id": issued.id}
    first_request: Final = (
        {"extra_body": {"prompt_cache_options": first_options}} if nested else {"prompt_cache_options": first_options}
    )
    first: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner, cache=cache, data=first_request, call_type="aresponses"
        )
    )
    replaced_options: Final = {"comparison_response_id": replacement, "mode": "implicit"}
    replaced: Final = (
        {**first, "extra_body": {"prompt_cache_options": replaced_options}}
        if nested
        else {**first, "prompt_cache_options": replaced_options}
    )
    rerun: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner, cache=cache, data=replaced, call_type="aresponses"
        )
    )
    assert _comparison_options(rerun, nested) == replaced_options, rerun


def _comparison_request(comparison_response_id: str, nested: bool) -> dict[str, object]:
    options: Final = {"comparison_response_id": comparison_response_id, "mode": "implicit"}
    return {"extra_body": {"prompt_cache_options": options}} if nested else {"prompt_cache_options": options}


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize("replacement", ("resp_vendor_raw", "resp_!!!not-base64", ""))
async def test_comparison_id_replaced_after_owner_hook_is_rejected_by_default(
    salt_key_env: str, nested: bool, replacement: str
) -> None:
    hook: Final = _hook()
    owner: Final = _auth()
    first: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner,
            cache=DualCache(),
            data=_comparison_request(_issue_managed_id(hook, owner), nested),
            call_type="aresponses",
        )
    )
    replaced: Final = {**first, **_comparison_request(replacement, nested)}
    with pytest.raises(HTTPException) as refusal:
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner, cache=DualCache(), data=replaced, call_type="aresponses"
        )
    assert refusal.value.status_code == 403
    assert "allow_unmanaged_response_ids" in refusal.value.detail
    assert _comparison_options(replaced, nested)["comparison_response_id"] == replacement


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
async def test_raw_comparison_id_is_rejected_by_default(salt_key_env: str, nested: bool) -> None:
    request: Final = _comparison_request(_FABRICATED_UNMANAGED_ID, nested)
    with pytest.raises(HTTPException) as refusal:
        await _hook().async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=_auth(), cache=DualCache(), data=request, call_type="aresponses"
        )
    assert refusal.value.status_code == 403
    assert "allow_unmanaged_response_ids" in refusal.value.detail
    assert _comparison_options(request, nested)["comparison_response_id"] == _FABRICATED_UNMANAGED_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
@pytest.mark.parametrize(
    ("general_settings", "signing_key", "user_role"),
    [
        ({"allow_unmanaged_response_ids": True}, _UNIT_TEST_SALT_KEY, None),
        ({"disable_responses_id_security": True}, _UNIT_TEST_SALT_KEY, None),
        ({}, None, None),
        ({}, _UNIT_TEST_SALT_KEY, LitellmUserRoles.PROXY_ADMIN),
    ],
)
async def test_raw_comparison_id_follows_previous_response_id_escape_hatches(
    salt_key_env: str,
    nested: bool,
    general_settings: dict[str, bool],
    signing_key: str | None,
    user_role: LitellmUserRoles | None,
) -> None:
    hook: Final = _hook(general_settings=general_settings, signing_key=signing_key)
    result: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=_auth(user_role=user_role),
            cache=DualCache(),
            data=_comparison_request(_FABRICATED_UNMANAGED_ID, nested),
            call_type="aresponses",
        )
    )
    assert _comparison_options(result, nested) == {
        "comparison_response_id": _FABRICATED_UNMANAGED_ID,
        "mode": "implicit",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
async def test_retained_comparison_id_of_another_owner_cannot_authorize_its_raw_id(
    salt_key_env: str, nested: bool
) -> None:
    hook: Final = _hook()
    victim_id: Final = _issue_managed_id(hook, _auth())
    request: Final = {
        **_comparison_request(_FABRICATED_PROVIDER_RESPONSE_ID, nested),
        ADDRESSED_COMPARISON_RESPONSE_ID_FIELD: victim_id,
    }
    with pytest.raises(HTTPException) as refusal:
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=_auth(user_id="stranger-user", team_id="stranger-team"),
            cache=DualCache(),
            data=request,
            call_type="aresponses",
        )
    assert refusal.value.status_code == 403
    assert "not associated with the user" in refusal.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
async def test_retained_own_comparison_id_cannot_carry_a_different_raw_id(salt_key_env: str, nested: bool) -> None:
    hook: Final = _hook()
    stranger: Final = _auth(user_id="stranger-user", team_id="stranger-team")
    stranger_id: Final = _issue_managed_id(hook, stranger, provider_response_id="resp_strangerownprovideridcccccccc")
    request: Final = {
        **_comparison_request("resp_victimprovideriddddddddddddddddddddd", nested),
        ADDRESSED_COMPARISON_RESPONSE_ID_FIELD: stranger_id,
    }
    with pytest.raises(HTTPException) as refusal:
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=stranger, cache=DualCache(), data=request, call_type="aresponses"
        )
    assert refusal.value.status_code == 403
    assert "allow_unmanaged_response_ids" in refusal.value.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", (False, True))
async def test_newly_supplied_comparison_id_wins_over_the_retained_one(salt_key_env: str, nested: bool) -> None:
    hook: Final = _hook()
    owner: Final = _auth()
    stale_id: Final = _issue_managed_id(hook, owner, provider_response_id="resp_staleownerprovideridbbbbbbbbbb")
    fresh_id: Final = _issue_managed_id(hook, owner)
    result: Final = TypeAdapter(dict[str, object]).validate_python(
        await hook.async_pre_call_hook(  # pyright: ignore[reportUnknownMemberType]  # Legacy dict boundary
            user_api_key_dict=owner,
            cache=DualCache(),
            data={**_comparison_request(fresh_id, nested), ADDRESSED_COMPARISON_RESPONSE_ID_FIELD: stale_id},
            call_type="aresponses",
        )
    )
    assert _comparison_options(result, nested)["comparison_response_id"] == _FABRICATED_PROVIDER_RESPONSE_ID
    assert result[ADDRESSED_COMPARISON_RESPONSE_ID_FIELD] == fresh_id


class TestUnrecognizedResponseIdIsRejected:
    """An id this proxy never issued carries no owner, so it must not reach the provider."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_unmanaged_id_is_rejected_and_not_forwarded(self, mock_cache, salt_key_env, call_type):
        field = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        data = {field: _FABRICATED_UNMANAGED_ID}

        with pytest.raises(HTTPException) as exc_info:
            await _hook().async_pre_call_hook(
                user_api_key_dict=_auth(),
                cache=mock_cache,
                data=data,
                call_type=call_type,
            )

        assert exc_info.value.status_code == 403
        assert "allow_unmanaged_response_ids" in exc_info.value.detail
        assert data[field] == _FABRICATED_UNMANAGED_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_owner_gets_the_provider_id_on_every_route(self, mock_cache, salt_key_env, call_type):
        field = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        hook = _hook()
        owner = _auth()
        data = {field: _issue_managed_id(hook, owner)}

        result = await hook.async_pre_call_hook(
            user_api_key_dict=owner,
            cache=mock_cache,
            data=data,
            call_type=call_type,
        )

        assert result[field] == _FABRICATED_PROVIDER_RESPONSE_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    @pytest.mark.parametrize(
        ("caller_user_id", "caller_team_id", "detail"),
        [
            ("stranger-user", "owner-team", "not associated with the user"),
            ("owner-user", "stranger-team", "not associated with the team"),
        ],
    )
    async def test_other_user_or_team_is_rejected_on_every_route(
        self, mock_cache, salt_key_env, call_type, caller_user_id, caller_team_id, detail
    ):
        field = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        hook = _hook()
        issued_id = _issue_managed_id(hook, _auth())
        data = {field: issued_id}

        with pytest.raises(HTTPException) as exc_info:
            await hook.async_pre_call_hook(
                user_api_key_dict=_auth(user_id=caller_user_id, team_id=caller_team_id),
                cache=mock_cache,
                data=data,
                call_type=call_type,
            )

        assert exc_info.value.status_code == 403
        assert detail in exc_info.value.detail
        assert data[field] == issued_id

    @pytest.mark.asyncio
    async def test_owner_can_still_address_the_id_the_proxy_issued_it(self, mock_cache, salt_key_env):
        hook = _hook()
        owner = _auth()
        data = {"response_id": _issue_managed_id(hook, owner)}

        result = await hook.async_pre_call_hook(
            user_api_key_dict=owner,
            cache=mock_cache,
            data=data,
            call_type="aget_responses",
        )

        assert result["response_id"] == _FABRICATED_PROVIDER_RESPONSE_ID

    @pytest.mark.asyncio
    async def test_stranger_cannot_address_an_id_issued_to_someone_else(self, mock_cache, salt_key_env):
        hook = _hook()
        issued_id = _issue_managed_id(hook, _auth())
        data = {"response_id": issued_id}

        with pytest.raises(HTTPException) as exc_info:
            await hook.async_pre_call_hook(
                user_api_key_dict=_auth(user_id="stranger-user", team_id="stranger-team"),
                cache=mock_cache,
                data=data,
                call_type="aget_responses",
            )

        assert exc_info.value.status_code == 403
        assert data["response_id"] == issued_id

    @pytest.mark.asyncio
    async def test_unmanaged_previous_response_id_cannot_seed_a_new_response(self, mock_cache, salt_key_env):
        data = {"model": "gpt-fake", "previous_response_id": _FABRICATED_UNMANAGED_ID}

        with pytest.raises(HTTPException) as exc_info:
            await _hook().async_pre_call_hook(
                user_api_key_dict=_auth(),
                cache=mock_cache,
                data=data,
                call_type="aresponses",
            )

        assert exc_info.value.status_code == 403
        assert data["previous_response_id"] == _FABRICATED_UNMANAGED_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_key_with_empty_user_id_and_no_team_reads_its_own_id_on_every_route(
        self, mock_cache: MagicMock, salt_key_env: str, call_type: str
    ) -> None:
        field: Final = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        hook: Final = _hook()
        owner: Final = UserAPIKeyAuth(user_id="", token="empty-user-owner-token")

        result: Final = await hook.async_pre_call_hook(
            user_api_key_dict=owner,
            cache=mock_cache,
            data={field: _issue_managed_id(hook, owner)},
            call_type=call_type,
        )

        assert result[field] == _FABRICATED_PROVIDER_RESPONSE_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_another_key_with_empty_user_id_cannot_read_that_id(
        self, mock_cache: MagicMock, salt_key_env: str, call_type: str
    ) -> None:
        field: Final = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        hook: Final = _hook()
        issued_id: Final = _issue_managed_id(hook, UserAPIKeyAuth(user_id="", token="empty-user-owner-token"))
        data: Final = {field: issued_id}

        with pytest.raises(HTTPException) as exc_info:
            await hook.async_pre_call_hook(
                user_api_key_dict=UserAPIKeyAuth(user_id="", token="empty-user-stranger-token"),
                cache=mock_cache,
                data=data,
                call_type=call_type,
            )

        assert exc_info.value.status_code == 403
        assert "not associated with the user" in exc_info.value.detail
        assert data[field] == issued_id

    @pytest.mark.asyncio
    async def test_re_entering_the_hook_on_the_same_request_does_not_reject(self, mock_cache, salt_key_env):
        """The rate-limit fallback retry runs pre-call twice over one already-rewritten dict."""
        hook = _hook()
        owner = _auth()
        data = {"model": "gpt-fake", "previous_response_id": _issue_managed_id(hook, owner)}

        first = await hook.async_pre_call_hook(
            user_api_key_dict=owner, cache=mock_cache, data=data, call_type="aresponses"
        )
        second = await hook.async_pre_call_hook(
            user_api_key_dict=owner, cache=mock_cache, data=first, call_type="aresponses"
        )

        assert second["previous_response_id"] == _FABRICATED_PROVIDER_RESPONSE_ID


class TestUnmanagedResponseIdEscapeHatches:
    """Deployments that pass provider ids through on purpose must keep working."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "general_settings",
        [{"allow_unmanaged_response_ids": True}, {"disable_responses_id_security": True}],
    )
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_opted_in_settings_forward_the_id_untouched(
        self, mock_cache, salt_key_env, general_settings, call_type
    ):
        field = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        data = {field: _FABRICATED_UNMANAGED_ID}

        result = await _hook(general_settings=general_settings).async_pre_call_hook(
            user_api_key_dict=_auth(),
            cache=mock_cache,
            data=data,
            call_type=call_type,
        )

        assert result[field] == _FABRICATED_UNMANAGED_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_proxy_without_a_signing_key_forwards_the_id_untouched(self, mock_cache, monkeypatch, call_type):
        monkeypatch.delenv("LITELLM_SALT_KEY", raising=False)
        field = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        data = {field: _FABRICATED_UNMANAGED_ID}

        result = await _hook(signing_key=None).async_pre_call_hook(
            user_api_key_dict=_auth(),
            cache=mock_cache,
            data=data,
            call_type=call_type,
        )

        assert result[field] == _FABRICATED_UNMANAGED_ID

    @pytest.mark.asyncio
    async def test_proxy_admin_may_address_an_unmanaged_id(self, mock_cache, salt_key_env):
        from litellm.proxy._types import LitellmUserRoles

        data = {"response_id": _FABRICATED_UNMANAGED_ID}

        result = await _hook().async_pre_call_hook(
            user_api_key_dict=_auth(user_role=LitellmUserRoles.PROXY_ADMIN),
            cache=mock_cache,
            data=data,
            call_type="aget_responses",
        )

        assert result["response_id"] == _FABRICATED_UNMANAGED_ID


class TestClientSuppliedRetainedIdCannotBypassAuthorization:
    """The retained-id key travels in the request body, so it is re-authorized, never trusted."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", sorted(_ADDRESSED_ID_FIELD_BY_CALL_TYPE))
    async def test_forged_retained_id_is_still_authorized(self, mock_cache, salt_key_env, call_type):
        field = _ADDRESSED_ID_FIELD_BY_CALL_TYPE[call_type]
        data = {
            field: _FABRICATED_UNMANAGED_ID,
            "_litellm_addressed_response_id": _FABRICATED_UNMANAGED_ID,
        }

        with pytest.raises(HTTPException) as exc_info:
            await _hook().async_pre_call_hook(
                user_api_key_dict=_auth(),
                cache=mock_cache,
                data=data,
                call_type=call_type,
            )

        assert exc_info.value.status_code == 403
        assert data[field] == _FABRICATED_UNMANAGED_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("forged", [{"nested": "value"}, ["list"], 42, "", None])
    async def test_non_string_retained_id_falls_back_to_the_addressed_field(self, mock_cache, salt_key_env, forged):
        data = {"response_id": _FABRICATED_UNMANAGED_ID, "_litellm_addressed_response_id": forged}

        with pytest.raises(HTTPException) as exc_info:
            await _hook().async_pre_call_hook(
                user_api_key_dict=_auth(),
                cache=mock_cache,
                data=data,
                call_type="aget_responses",
            )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_stranger_forging_their_own_id_never_reaches_someone_elses_response(self, mock_cache, salt_key_env):
        hook = _hook()
        stranger = _auth(user_id="stranger-user", team_id="stranger-team")
        stranger_id = _issue_managed_id(hook, stranger, provider_response_id="resp_strangerownprovideridcccccccc")
        victim_provider_id = "resp_victimprovideriddddddddddddddddddddd"
        data = {"response_id": victim_provider_id, "_litellm_addressed_response_id": stranger_id}

        result = await hook.async_pre_call_hook(
            user_api_key_dict=stranger,
            cache=mock_cache,
            data=data,
            call_type="aget_responses",
        )

        assert result["response_id"] == "resp_strangerownprovideridcccccccc"
        assert result["response_id"] != victim_provider_id


def _admin():
    from litellm.proxy._types import LitellmUserRoles

    return _auth(user_id="admin-user", team_id="admin-team", user_role=LitellmUserRoles.PROXY_ADMIN)


def _provider_answer(response_id: str) -> ResponsesAPIResponse:
    return ResponsesAPIResponse(id=response_id, created_at=1234567890, output=[], status="completed")


class TestReadsAnswerWithTheIdTheClientHolds:
    """A follow-up looks its history up by the id the client holds, so a read must not hand out a new one."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", ["aget_responses", "acancel_responses"])
    @pytest.mark.parametrize(
        "issuer, reader",
        [
            (_auth(), _auth()),
            (_auth(team_id=None), _auth(team_id="another-team")),
            (_auth(user_id=None), _auth(user_id=None)),
            (_auth(user_id=None), _auth(user_id="teammate-user")),
            (_auth(), _admin()),
            (_auth(user_id=None), _auth(user_id=None, team_id="admin-team", user_role=_admin().user_role)),
        ],
        ids=[
            "same-key",
            "same-user-new-team",
            "same-team-no-user",
            "teammate-reading-a-team-key-id",
            "admin-user",
            "admin-without-user",
        ],
    )
    async def test_a_caller_with_access_gets_back_the_exact_id_they_sent(
        self, mock_cache, salt_key_env, call_type, issuer, reader
    ):
        hook = _hook()
        issued_id = _issue_managed_id(hook, issuer)
        data = await hook.async_pre_call_hook(
            user_api_key_dict=reader, cache=mock_cache, data={"response_id": issued_id}, call_type=call_type
        )

        result = await hook.async_post_call_success_hook(
            data=data, user_api_key_dict=reader, response=_provider_answer(data["response_id"])
        )

        assert result.id == issued_id

    @pytest.mark.asyncio
    async def test_a_follow_up_gets_an_id_for_its_own_response_never_the_previous_one(self, mock_cache, salt_key_env):
        hook = _hook()
        owner = _auth()
        previous_id = _issue_managed_id(hook, owner)
        data = await hook.async_pre_call_hook(
            user_api_key_dict=owner,
            cache=mock_cache,
            data={"model": "gpt-fake", "previous_response_id": previous_id},
            call_type="aresponses",
        )

        result = await hook.async_post_call_success_hook(
            data=data, user_api_key_dict=owner, response=_provider_answer("resp_followupprovideridzzzzzzzzzzzzzzz")
        )

        assert result.id != previous_id
        assert hook._decrypt_response_id(result.id) == (
            "resp_followupprovideridzzzzzzzzzzzzzzz",
            "owner-user",
            "owner-team",
        )

    @pytest.mark.asyncio
    async def test_an_admin_read_by_a_raw_provider_id_gets_a_managed_id_back(self, mock_cache, salt_key_env):
        hook = _hook()
        admin = _admin()
        data = await hook.async_pre_call_hook(
            user_api_key_dict=admin,
            cache=mock_cache,
            data={"response_id": _FABRICATED_UNMANAGED_ID},
            call_type="aget_responses",
        )

        result = await hook.async_post_call_success_hook(
            data=data, user_api_key_dict=admin, response=_provider_answer(_FABRICATED_UNMANAGED_ID)
        )

        assert hook._is_encrypted_response_id(result.id)
        assert hook._decrypt_response_id(result.id) == (_FABRICATED_UNMANAGED_ID, "admin-user", "admin-team")


_LOGGED_MANAGED_ID = "resp_managedidlitellmbuiltbeforethehookran"


def _streamed_response(response_id):
    return ResponsesAPIResponse(
        id=response_id,
        created_at=0,
        model="gpt-5.1",
        object="response",
        output=[],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
        usage=ResponseAPIUsage(input_tokens=3, output_tokens=2, total_tokens=5),
    )


def _upstream_frames():
    return (
        ResponseCreatedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_CREATED, response=_streamed_response(_LOGGED_MANAGED_ID)
        ),
        ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED, response=_streamed_response(_LOGGED_MANAGED_ID)
        ),
    )


def _native_logged_result():
    return ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED, response=_streamed_response(_LOGGED_MANAGED_ID)
    )


def _bridged_logged_result():
    return ModelResponse(
        id="chatcmpl-bridgedchatcompletionid",
        model="gpt-5.1",
        choices=[Choices(message=Message(role="assistant", content="hi"), finish_reason="stop", index=0)],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
    )


class _SpendRowRecorder(CustomLogger):
    def __init__(self):
        super().__init__()
        self.spend_row_ids = []
        self.standard_logging_ids = []
        self.callback_response_ids = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.spend_row_ids.append(get_logging_payload(kwargs, response_obj, start_time, end_time)["request_id"])
        self.callback_response_ids.append(response_obj.id)
        if "standard_logging_object" in kwargs:
            self.standard_logging_ids.append(kwargs["standard_logging_object"]["id"])


async def _stream_logged_mid_stream(
    hook: ResponsesIDSecurity,
    route: str,
    logged_result: ResponseCompletedEvent | ModelResponse,
    caller: UserAPIKeyAuth | None = None,
    request_data: Mapping[str, object] | None = None,
) -> tuple[str, _SpendRowRecorder]:
    streaming_caller = caller if caller is not None else _auth()
    recorder = _SpendRowRecorder()
    logging_obj = LiteLLMLoggingObj(
        model="gpt-5.1",
        messages=[],
        stream=True,
        call_type="aresponses",
        start_time=datetime.datetime.now(),
        litellm_call_id="streamed-responses-call",
        function_id="streamed-responses-fn",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.1", user="", optional_params={}, litellm_params={"api_base": ""}
    )
    upstream = _upstream_frames()

    async def frames():
        for frame in upstream:
            yield frame

    client_stream = hook.async_post_call_streaming_iterator_hook(
        user_api_key_dict=streaming_caller.model_copy(update={"request_route": route}),
        response=frames(),
        request_data={**(request_data or {}), "litellm_logging_obj": logging_obj},
    )
    first_frame = await anext(client_stream)
    now = datetime.datetime.now()
    await logging_obj.async_success_handler(result=logged_result, start_time=now, end_time=now, cache_hit=False)
    client_frames = [first_frame, *[frame async for frame in client_stream]]
    return client_frames[-1].response.id, recorder


class TestStreamedSpendRowCarriesTheIdTheClientSaw:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("logged_result", [_native_logged_result, _bridged_logged_result], ids=["native", "bridge"])
    @pytest.mark.parametrize("route", ["/v1/responses", "/responses", "/openai/v1/responses"])
    async def test_spend_row_and_callbacks_log_the_encrypted_id_of_the_terminal_frame(
        self, salt_key_env, route, logged_result
    ):
        hook = _hook()

        client_id, recorder = await _stream_logged_mid_stream(hook, route, logged_result())

        assert hook._decrypt_response_id(client_id) == (_LOGGED_MANAGED_ID, "owner-user", "owner-team")
        assert recorder.spend_row_ids == [client_id]
        assert recorder.standard_logging_ids == [client_id]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "hook, route",
        [
            (_hook(), "/chat/completions"),
            (_hook(general_settings={"disable_responses_id_security": True}), "/v1/responses"),
            (_hook(signing_key=None), "/v1/responses"),
        ],
        ids=["not-a-create-route", "security-disabled", "no-signing-key"],
    )
    async def test_stream_the_hook_leaves_alone_keeps_its_logged_id(self, salt_key_env, hook, route):
        client_id, recorder = await _stream_logged_mid_stream(hook, route, _native_logged_result())

        assert client_id == _LOGGED_MANAGED_ID
        assert recorder.spend_row_ids == [_LOGGED_MANAGED_ID]
        assert recorder.standard_logging_ids == [_LOGGED_MANAGED_ID]


class TestStreamedReadAnswersWithTheIdTheClientHolds:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("route_prefix", ["/v1/responses", "/responses", "/openai/v1/responses"])
    async def test_the_owner_sees_their_id_while_callbacks_log_one_of_the_reads_own(
        self, mock_cache, salt_key_env, route_prefix
    ):
        hook = _hook()
        owner = _auth()
        issued_id = _issue_managed_id(hook, owner, provider_response_id=_LOGGED_MANAGED_ID)
        data = await hook.async_pre_call_hook(
            user_api_key_dict=owner, cache=mock_cache, data={"response_id": issued_id}, call_type="aget_responses"
        )

        client_id, recorder = await _stream_logged_mid_stream(
            hook, f"{route_prefix}/{issued_id}", _native_logged_result(), caller=owner, request_data=data
        )

        assert client_id == issued_id
        assert recorder.spend_row_ids == recorder.standard_logging_ids
        assert len(recorder.standard_logging_ids) == 1
        assert recorder.standard_logging_ids[0] != issued_id
        assert hook._decrypt_response_id(recorder.standard_logging_ids[0]) == (
            _LOGGED_MANAGED_ID,
            "owner-user",
            "owner-team",
        )

    @pytest.mark.asyncio
    async def test_an_admin_streamed_read_of_someone_elses_response_sees_the_id_sent_and_logs_one_of_its_own(
        self, mock_cache, salt_key_env
    ):
        hook = _hook()
        admin = _admin()
        issued_id = _issue_managed_id(hook, _auth(), provider_response_id=_LOGGED_MANAGED_ID)
        data = await hook.async_pre_call_hook(
            user_api_key_dict=admin, cache=mock_cache, data={"response_id": issued_id}, call_type="aget_responses"
        )

        client_id, recorder = await _stream_logged_mid_stream(
            hook, f"/v1/responses/{issued_id}", _native_logged_result(), caller=admin, request_data=data
        )

        assert client_id == issued_id
        assert recorder.spend_row_ids == recorder.standard_logging_ids
        assert len(recorder.standard_logging_ids) == 1
        assert hook._decrypt_response_id(recorder.standard_logging_ids[0]) == (
            _LOGGED_MANAGED_ID,
            "admin-user",
            "admin-team",
        )

    @pytest.mark.asyncio
    async def test_a_frame_naming_the_held_response_under_another_wrapping_still_gets_the_id_sent(
        self, mock_cache, salt_key_env
    ):
        hook = _hook()
        owner = _auth()
        issued_id = _issue_managed_id(hook, owner, provider_response_id=_routed_response_id(_LOGGED_MANAGED_ID))
        data = await hook.async_pre_call_hook(
            user_api_key_dict=owner, cache=mock_cache, data={"response_id": issued_id}, call_type="aget_responses"
        )

        client_id, _ = await _stream_logged_mid_stream(
            hook, f"/v1/responses/{issued_id}", _native_logged_result(), caller=owner, request_data=data
        )

        assert client_id == issued_id


async def _read_logged_by_callbacks(
    hook: ResponsesIDSecurity,
    caller: UserAPIKeyAuth,
    issued_id: str,
    call_type: CallTypesLiteral,
    cache: DualCache,
    answer: Callable[[str], ResponsesAPIResponse | DeleteResponseResult] = _provider_answer,
) -> tuple[str, _SpendRowRecorder]:
    recorder = _SpendRowRecorder()
    now = datetime.datetime.now()
    logging_obj = LiteLLMLoggingObj(
        model="gpt-5.1",
        messages=[],
        stream=False,
        call_type=call_type,
        start_time=now,
        litellm_call_id=f"{call_type}-call",
        function_id=f"{call_type}-fn",
        dynamic_async_success_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="gpt-5.1", user="", optional_params={}, litellm_params={"api_base": ""}
    )
    data = await hook.async_pre_call_hook(
        user_api_key_dict=caller, cache=cache, data={"response_id": issued_id}, call_type=call_type
    )
    provider_answer = answer(data["response_id"])

    client_response = await hook.async_post_call_success_hook(
        data=data, user_api_key_dict=caller, response=provider_answer
    )
    await logging_obj.async_success_handler(result=provider_answer, start_time=now, end_time=now, cache_hit=False)
    return client_response.id, recorder


class TestEveryReadLogsAnIdOfItsOwn:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", ["aget_responses", "acancel_responses"])
    @pytest.mark.parametrize("reader", [_auth(), _admin()], ids=["owner", "admin"])
    async def test_callbacks_and_the_spend_row_log_a_new_id_per_read_never_the_one_the_client_holds(
        self, mock_cache, salt_key_env, call_type, reader
    ):
        hook = _hook()
        issued_id = _issue_managed_id(hook, _auth())

        reads = [await _read_logged_by_callbacks(hook, reader, issued_id, call_type, mock_cache) for _ in range(2)]

        assert [client_id for client_id, _ in reads] == [issued_id, issued_id]
        logged_ids = [id_ for _, recorder in reads for id_ in recorder.standard_logging_ids]
        assert [recorder.spend_row_ids for _, recorder in reads] == [[logged_id] for logged_id in logged_ids]
        assert len(set(logged_ids)) == 2
        assert issued_id not in logged_ids
        assert {hook._decrypt_response_id(logged_id) for logged_id in logged_ids} == {
            (_FABRICATED_PROVIDER_RESPONSE_ID, reader.user_id, reader.team_id)
        }


_RAW_UPSTREAM_RESPONSE_ID = "resp_06de59f3upstreamiddddddddddddddddd"


def _routed_response_id(upstream_response_id: str) -> str:
    return ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
        _provider_answer(upstream_response_id), "openai", {"model_info": {"id": "deployment-1"}}
    ).id


def _deletion_of(response_id: str) -> DeleteResponseResult:
    return DeleteResponseResult(
        id=ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(response_id),
        object="response.deleted",
        deleted=True,
    )


class TestDeleteAnswersWithTheIdTheClientHolds:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("reader", [_auth(), _admin()], ids=["owner", "admin"])
    @pytest.mark.parametrize(
        "stored_id",
        [_routed_response_id(_RAW_UPSTREAM_RESPONSE_ID), _RAW_UPSTREAM_RESPONSE_ID],
        ids=["routed-deployment", "plain-id"],
    )
    async def test_a_caller_with_access_gets_back_the_exact_id_they_sent(
        self, mock_cache, salt_key_env, reader, stored_id
    ):
        hook = _hook()
        issued_id = _issue_managed_id(hook, _auth(), provider_response_id=stored_id)
        data = await hook.async_pre_call_hook(
            user_api_key_dict=reader, cache=mock_cache, data={"response_id": issued_id}, call_type="adelete_responses"
        )

        result = await hook.async_post_call_success_hook(
            data=data, user_api_key_dict=reader, response=_deletion_of(data["response_id"])
        )

        assert (result.id, result.object, result.deleted) == (issued_id, "response.deleted", True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reader", [_auth(), _admin()], ids=["owner", "admin"])
    async def test_callbacks_and_the_spend_row_log_an_id_of_its_own_never_the_one_the_client_holds(
        self, mock_cache, salt_key_env, reader
    ):
        hook = _hook()
        issued_id = _issue_managed_id(
            hook, _auth(), provider_response_id=_routed_response_id(_RAW_UPSTREAM_RESPONSE_ID)
        )

        client_id, recorder = await _read_logged_by_callbacks(
            hook, reader, issued_id, "adelete_responses", mock_cache, answer=_deletion_of
        )

        assert client_id == issued_id
        assert recorder.spend_row_ids == recorder.callback_response_ids
        assert len(recorder.callback_response_ids) == 1
        assert recorder.callback_response_ids[0] != issued_id
        assert hook._decrypt_response_id(recorder.callback_response_ids[0]) == (
            _RAW_UPSTREAM_RESPONSE_ID,
            reader.user_id,
            reader.team_id,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "sent_id",
        [_routed_response_id(_RAW_UPSTREAM_RESPONSE_ID), _RAW_UPSTREAM_RESPONSE_ID],
        ids=["routed-deployment", "plain-id"],
    )
    async def test_an_admin_delete_by_a_raw_provider_id_gets_the_provider_id_back_and_logs_an_id_of_its_own(
        self, mock_cache, salt_key_env, sent_id
    ):
        hook = _hook()

        client_id, recorder = await _read_logged_by_callbacks(
            hook, _admin(), sent_id, "adelete_responses", mock_cache, answer=_deletion_of
        )

        assert client_id == _RAW_UPSTREAM_RESPONSE_ID
        assert [hook._decrypt_response_id(logged_id) for logged_id in recorder.callback_response_ids] == [
            (_RAW_UPSTREAM_RESPONSE_ID, "admin-user", "admin-team")
        ]


_RAW_MESSAGE_ITEM_ID: Final = "msg_fabricatedmessageitemaaaaaaaaaaaaaaaa"
_RAW_REASONING_ITEM_ID: Final = "rs_fabricatedreasoningitembbbbbbbbbbbbbbb"
_RAW_FUNCTION_CALL_ITEM_ID: Final = "fc_fabricatedfunctioncallitemccccccccccc"
_RAW_APPROVAL_REQUEST_ITEM_ID: Final = "mcpr_fabricatedapprovalrequestitemdddddd"
_RAW_ITEM_ID_WITHOUT_KIND: Final = "fabricateditemidwithoutakindeeeeeeeeeee"
_ASSISTANT_TEXT: Final = ({"type": "output_text", "text": "anything", "annotations": []},)


def _message_item(item_id: str) -> dict[str, object]:
    return {
        "type": "message",
        "id": item_id,
        "role": "assistant",
        "status": "completed",
        "content": list(_ASSISTANT_TEXT),
    }


def _answer_with_output(*items: object) -> ResponsesAPIResponse:
    return _provider_answer(_FABRICATED_PROVIDER_RESPONSE_ID).model_copy(update={"output": list(items)})


def _output_item_id(item: object) -> str:
    return item["id"] if isinstance(item, dict) else item.id


async def _issued_item_ids(hook: ResponsesIDSecurity, owner: UserAPIKeyAuth, *items: object) -> list[str]:
    result: Final = await hook.async_post_call_success_hook(
        data={}, user_api_key_dict=owner, response=_answer_with_output(*items)
    )
    return [_output_item_id(item) for item in result.output]


async def _issued_item_id(hook: ResponsesIDSecurity, owner: UserAPIKeyAuth, raw_item_id: str) -> str:
    (issued,) = await _issued_item_ids(hook, owner, _message_item(raw_item_id))
    return issued


async def _refusal(hook: ResponsesIDSecurity, caller: UserAPIKeyAuth, data: Mapping[str, object]) -> HTTPException:
    with pytest.raises(HTTPException) as exc_info:
        await _forwarded(hook, caller, data)
    return exc_info.value


async def _forwarded(
    hook: ResponsesIDSecurity,
    caller: UserAPIKeyAuth,
    data: Mapping[str, object],
    call_type: CallTypesLiteral = "aresponses",
) -> dict[str, object]:
    return await hook.async_pre_call_hook(
        user_api_key_dict=caller, cache=MagicMock(), data={"model": "gpt-fake", **data}, call_type=call_type
    )


def _item_reference(item_id: str) -> dict[str, object]:
    return {"type": "item_reference", "id": item_id}


def _approval_response(approval_request_id: str) -> dict[str, object]:
    return {"type": "mcp_approval_response", "approval_request_id": approval_request_id, "approve": True}


_INPUT_CALL_TYPES: Final = ("aresponses", "acompact_responses")
_ITEM_ID_CARRIERS: Final = {
    "item-reference": lambda item_id: _item_reference(item_id),
    "full-message": lambda item_id: _message_item(item_id),
}


class TestOutputItemIdsAreTiedToTheKeyThatReceivedThem:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "general_settings",
        [{"allow_unmanaged_response_ids": True}, {"disable_responses_id_security": True}],
        ids=["allow-unmanaged-response-ids", "disable-responses-id-security"],
    )
    async def test_a_proxy_that_accepts_unissued_item_ids_hands_out_raw_ones(
        self, salt_key_env: str, general_settings: dict[str, object]
    ) -> None:
        hook: Final = _hook(general_settings=general_settings)
        caller: Final = _auth().model_copy(update={"request_route": "/v1/responses"})

        issued: Final = await _issued_item_ids(hook, caller, _message_item(_RAW_MESSAGE_ITEM_ID))
        streamed: Final = _streamed_item_ids(await _drained(hook, caller, _item_stream()))
        page: Final = await _listed_page(hook, caller)

        assert issued == [_RAW_MESSAGE_ITEM_ID]
        assert set(streamed) == {_RAW_MESSAGE_ITEM_ID}
        assert page == _input_items_page()

    @pytest.mark.asyncio
    async def test_an_admin_gets_raw_item_ids_back_while_another_key_gets_managed_ones(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        item: Final = _message_item(_RAW_MESSAGE_ITEM_ID)

        (admin_id,) = await _issued_item_ids(hook, _admin(), item)
        (owner_id,) = await _issued_item_ids(hook, _auth(), item)
        forwarded: Final = await _forwarded(hook, _admin(), {"input": [_item_reference(admin_id)]})

        assert admin_id == _RAW_MESSAGE_ITEM_ID
        assert owner_id.startswith("msg_") and owner_id != _RAW_MESSAGE_ITEM_ID
        assert forwarded["input"] == [_item_reference(_RAW_MESSAGE_ITEM_ID)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("item", "raw_item_id", "visible_prefix"),
        [
            (_message_item(_RAW_MESSAGE_ITEM_ID), _RAW_MESSAGE_ITEM_ID, "msg_"),
            (
                BaseLiteLLMOpenAIResponseObject(type="reasoning", id=_RAW_REASONING_ITEM_ID, summary=[]),
                _RAW_REASONING_ITEM_ID,
                "rs_",
            ),
            (
                ResponseFunctionToolCall(
                    type="function_call",
                    id=_RAW_FUNCTION_CALL_ITEM_ID,
                    call_id="call_fabricatedclientcall",
                    name="lookup",
                    arguments="{}",
                    status="completed",
                ),
                _RAW_FUNCTION_CALL_ITEM_ID,
                "fc_",
            ),
            (_message_item(_RAW_ITEM_ID_WITHOUT_KIND), _RAW_ITEM_ID_WITHOUT_KIND, ""),
        ],
        ids=["dict-message", "litellm-reasoning", "openai-sdk-function-call", "id-without-kind"],
    )
    async def test_every_output_item_shape_gets_a_managed_id_that_keeps_its_kind_and_maps_back(
        self, salt_key_env: str, item: object, raw_item_id: str, visible_prefix: str
    ) -> None:
        hook: Final = _hook()
        owner: Final = _auth()

        (issued,) = await _issued_item_ids(hook, owner, item)
        forwarded: Final = await _forwarded(hook, owner, {"input": [_item_reference(issued)]})

        assert issued.startswith(visible_prefix)
        assert issued != raw_item_id
        assert forwarded["input"] == [_item_reference(raw_item_id)]

    @pytest.mark.asyncio
    async def test_the_same_item_gets_the_same_id_on_every_read_and_a_different_one_per_owner(
        self, salt_key_env: str
    ) -> None:
        hook: Final = _hook()
        route: Final = {"request_route": "/v1/responses"}

        created: Final = await _issued_item_id(hook, _auth(), _RAW_MESSAGE_ITEM_ID)
        fetched_again: Final = await _issued_item_id(_hook(), _auth(), _RAW_MESSAGE_ITEM_ID)
        streamed: Final = _streamed_item_ids(await _drained(hook, _auth().model_copy(update=route), _item_stream()))
        listed: Final = await _listed_page(hook, _auth())
        other_user: Final = await _issued_item_id(hook, _auth(user_id="stranger-user"), _RAW_MESSAGE_ITEM_ID)
        other_team: Final = await _issued_item_id(hook, _auth(team_id="stranger-team"), _RAW_MESSAGE_ITEM_ID)

        assert {created, fetched_again, *streamed, listed["first_id"]} == {created}
        assert len({created, other_user, other_team}) == 3

    @pytest.mark.asyncio
    async def test_the_raw_response_keeps_its_item_ids_for_callbacks(self, salt_key_env: str) -> None:
        provider_answer: Final = _answer_with_output(_message_item(_RAW_MESSAGE_ITEM_ID))

        result: Final = await _hook().async_post_call_success_hook(
            data={}, user_api_key_dict=_auth(), response=provider_answer
        )

        assert _output_item_id(result.output[0]) != _RAW_MESSAGE_ITEM_ID
        assert _output_item_id(provider_answer.output[0]) == _RAW_MESSAGE_ITEM_ID

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", _INPUT_CALL_TYPES)
    @pytest.mark.parametrize("carrier", sorted(_ITEM_ID_CARRIERS))
    async def test_the_owner_gets_the_raw_item_id_forwarded(
        self, salt_key_env: str, call_type: CallTypesLiteral, carrier: str
    ) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        issued: Final = await _issued_item_id(hook, owner, _RAW_MESSAGE_ITEM_ID)

        forwarded: Final = await _forwarded(hook, owner, {"input": [_ITEM_ID_CARRIERS[carrier](issued)]}, call_type)

        assert forwarded["input"] == [_ITEM_ID_CARRIERS[carrier](_RAW_MESSAGE_ITEM_ID)]

    @pytest.mark.asyncio
    async def test_the_owner_gets_the_raw_approval_request_id_forwarded(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        (issued,) = await _issued_item_ids(
            hook, owner, {"type": "mcp_approval_request", "id": _RAW_APPROVAL_REQUEST_ITEM_ID, "name": "lookup"}
        )

        forwarded: Final = await _forwarded(hook, owner, {"input": [_approval_response(issued)]})

        assert forwarded["input"] == [_approval_response(_RAW_APPROVAL_REQUEST_ITEM_ID)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", _INPUT_CALL_TYPES)
    @pytest.mark.parametrize("carrier", ["item-reference", "approval-request-id"])
    @pytest.mark.parametrize(
        ("caller_user_id", "caller_team_id"),
        [("stranger-user", "owner-team"), ("owner-user", "stranger-team")],
        ids=["another-user", "another-team"],
    )
    async def test_another_user_or_team_cannot_reference_the_item(
        self,
        salt_key_env: str,
        call_type: CallTypesLiteral,
        carrier: str,
        caller_user_id: str,
        caller_team_id: str,
    ) -> None:
        hook: Final = _hook()
        (issued,) = await _issued_item_ids(
            hook, _auth(), {"type": "mcp_approval_request", "id": _RAW_APPROVAL_REQUEST_ITEM_ID, "name": "lookup"}
        )
        reference: Final = _item_reference(issued) if carrier == "item-reference" else _approval_response(issued)

        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(
                hook, _auth(user_id=caller_user_id, team_id=caller_team_id), {"input": [reference]}, call_type
            )

        assert exc_info.value.status_code == 403
        assert "issued to a different user or team" in exc_info.value.detail

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", _INPUT_CALL_TYPES)
    async def test_another_users_item_id_on_an_item_that_carries_its_content_is_dropped(
        self, salt_key_env: str, call_type: CallTypesLiteral
    ) -> None:
        hook: Final = _hook()
        issued: Final = await _issued_item_id(hook, _auth(), _RAW_MESSAGE_ITEM_ID)

        forwarded: Final = await _forwarded(
            hook, _auth(user_id="stranger-user"), {"input": [_message_item(issued)]}, call_type
        )

        assert forwarded["input"] == [{name: value for name, value in _message_item(issued).items() if name != "id"}]

    @pytest.mark.asyncio
    async def test_an_item_issued_to_a_user_without_a_team_stays_theirs_in_any_team(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        issued: Final = await _issued_item_id(hook, _auth(team_id=""), _RAW_MESSAGE_ITEM_ID)

        forwarded: Final = await _forwarded(hook, _auth(team_id="later-team"), {"input": [_item_reference(issued)]})
        refusal: Final = await _refusal(
            hook, _auth(user_id="stranger-user", team_id=""), {"input": [_item_reference(issued)]}
        )

        assert forwarded["input"] == [_item_reference(_RAW_MESSAGE_ITEM_ID)]
        assert refusal.status_code == 403

    @pytest.mark.asyncio
    async def test_changing_the_binding_flag_does_not_widen_who_holds_the_item(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        issued: Final = await _issued_item_id(hook, _auth(), _RAW_MESSAGE_ITEM_ID)
        raw_id, _, suffix = issued.rpartition(".")
        widened: Final = tuple(f"{raw_id}.{flag}{suffix[1:]}" for flag in "12" if flag != suffix[0])

        refusals: Final = [
            await _refusal(hook, _auth(team_id="stranger-team"), {"input": [_item_reference(item_id)]})
            for item_id in widened
        ] + [await _refusal(hook, _auth(user_id="stranger-user"), {"input": [_item_reference(widened[-1])]})]

        assert [refusal.status_code for refusal in refusals] == [403] * len(refusals)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "forged",
        [
            f"{_RAW_MESSAGE_ITEM_ID}.3{'A' * 22}",
            f"{_RAW_MESSAGE_ITEM_ID}.1{'A' * 22}",
            f"{_RAW_MESSAGE_ITEM_ID}.1{'é' * 22}",
        ],
        ids=["both-bound", "owner-bound", "non-ascii-tag"],
    )
    async def test_a_forged_item_id_tag_is_refused(self, salt_key_env: str, forged: str) -> None:
        refusal: Final = await _refusal(_hook(), _auth(), {"input": [_item_reference(forged)]})

        assert refusal.status_code == 403

    @pytest.mark.asyncio
    async def test_an_item_id_tagged_under_another_signing_key_is_refused(self, salt_key_env: str) -> None:
        issued_elsewhere: Final = await _issued_item_id(
            _hook(signing_key=f"{_UNIT_TEST_SALT_KEY}-of-another-proxy"), _auth(), _RAW_MESSAGE_ITEM_ID
        )

        refusal: Final = await _refusal(_hook(), _auth(), {"input": [_item_reference(issued_elsewhere)]})

        assert refusal.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", _INPUT_CALL_TYPES)
    @pytest.mark.parametrize(
        "input_item",
        [
            _item_reference(_RAW_MESSAGE_ITEM_ID),
            {"id": _RAW_MESSAGE_ITEM_ID},
            _approval_response(_RAW_APPROVAL_REQUEST_ITEM_ID),
            _item_reference(f"{_RAW_MESSAGE_ITEM_ID}.0{'A' * 22}"),
            _item_reference(_RAW_ITEM_ID_WITHOUT_KIND),
        ],
        ids=["item-reference", "untyped-reference", "approval-request-id", "unknown-binding-flag", "id-without-kind"],
    )
    async def test_a_reference_to_an_item_this_proxy_never_issued_is_refused(
        self, salt_key_env: str, call_type: CallTypesLiteral, input_item: dict[str, object]
    ) -> None:
        data: Final = {"input": [input_item]}

        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(_hook(), _auth(), data, call_type)

        assert exc_info.value.status_code == 403
        assert "references an item id this proxy did not issue" in exc_info.value.detail
        assert "allow_unmanaged_response_ids" in exc_info.value.detail
        assert data["input"] == [input_item]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", _INPUT_CALL_TYPES)
    @pytest.mark.parametrize(
        "input_item",
        [
            _message_item(_RAW_MESSAGE_ITEM_ID),
            _message_item(_RAW_ITEM_ID_WITHOUT_KIND),
            {"type": "message", "id": "msg_0f3a7c2e-9b1d-4e5f-8a6b-1c2d3e4f5a6b", "role": "developer", "content": "x"},
            {"type": "reasoning", "id": _RAW_REASONING_ITEM_ID, "summary": [], "encrypted_content": "opaque"},
            {
                "type": "function_call",
                "id": _RAW_FUNCTION_CALL_ITEM_ID,
                "call_id": "call_fabricated",
                "name": "f",
                "arguments": "{}",
            },
            {"type": "mcp_approval_response", "id": "mcpa_fabricated", "approval_request_id": None, "approve": True},
        ],
        ids=["message", "id-without-kind", "client-made-id", "reasoning", "function-call", "approval-response-own-id"],
    )
    async def test_an_unissued_id_on_an_item_that_carries_its_content_is_dropped(
        self, salt_key_env: str, call_type: CallTypesLiteral, input_item: dict[str, object]
    ) -> None:
        data: Final = {"input": [input_item, {"role": "user", "content": "next"}]}

        forwarded: Final = await _forwarded(_hook(), _auth(), data, call_type)

        assert forwarded["input"] == [
            {name: value for name, value in input_item.items() if name != "id"},
            {"role": "user", "content": "next"},
        ]
        assert data["input"][0] == input_item

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("hook", "caller"),
        [
            (_hook(), _admin()),
            (_hook(general_settings={"allow_unmanaged_response_ids": True}), _auth()),
            (_hook(general_settings={"disable_responses_id_security": True}), _auth()),
            (_hook(signing_key=None), _auth()),
        ],
        ids=["proxy-admin", "allow-unmanaged-response-ids", "disable-responses-id-security", "no-signing-key"],
    )
    async def test_escape_hatches_forward_a_raw_item_id_untouched(
        self, salt_key_env: str, hook: ResponsesIDSecurity, caller: UserAPIKeyAuth
    ) -> None:
        sent: Final = [
            _item_reference(_RAW_MESSAGE_ITEM_ID),
            _message_item(_RAW_REASONING_ITEM_ID),
            _approval_response(_RAW_APPROVAL_REQUEST_ITEM_ID),
        ]

        forwarded: Final = await _forwarded(hook, caller, {"input": sent})

        assert [item is sent_item for item, sent_item in zip(forwarded["input"], sent, strict=True)] == [True] * 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("hook", "caller"),
        [
            (_hook(), _admin()),
            (_hook(general_settings={"disable_responses_id_security": True}), _auth(user_id="stranger-user")),
            (_hook(signing_key=None), _auth(user_id="stranger-user")),
        ],
        ids=["proxy-admin", "disable-responses-id-security", "no-signing-key"],
    )
    async def test_escape_hatches_forward_the_raw_id_behind_another_keys_issued_item_id(
        self, salt_key_env: str, hook: ResponsesIDSecurity, caller: UserAPIKeyAuth
    ) -> None:
        issued: Final = await _issued_item_id(_hook(), _auth(), _RAW_MESSAGE_ITEM_ID)

        forwarded: Final = await _forwarded(hook, caller, {"input": [_item_reference(issued)]})

        assert forwarded["input"] == [_item_reference(_RAW_MESSAGE_ITEM_ID)]

    @pytest.mark.asyncio
    async def test_items_without_an_item_id_and_call_ids_are_left_alone(self, salt_key_env: str) -> None:
        sent: Final = [
            {"role": "user", "content": "hello"},
            {"type": "function_call_output", "call_id": "call_fabricatedclientcall", "output": "42"},
            {"type": "message", "id": "", "role": "user", "content": "empty id"},
            "not an item",
        ]

        forwarded: Final = await _forwarded(_hook(), _auth(), {"input": sent, "previous_response_id": None})

        assert [item is sent_item for item, sent_item in zip(forwarded["input"], sent, strict=True)] == [True] * 4

    @pytest.mark.asyncio
    async def test_output_items_without_an_item_id_keep_their_shape(self, salt_key_env: str) -> None:
        output: Final = [
            BaseLiteLLMOpenAIResponseObject(type="reasoning", summary=[]),
            {"type": "web_search_call", "status": "completed"},
            "not an item",
        ]

        result: Final = await _hook().async_post_call_success_hook(
            data={}, user_api_key_dict=_auth(), response=_answer_with_output(*output)
        )

        assert [item is sent_item for item, sent_item in zip(result.output, output, strict=True)] == [True] * 3

    @pytest.mark.asyncio
    async def test_extra_body_input_is_held_to_the_same_rule(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        issued: Final = await _issued_item_id(hook, owner, _RAW_MESSAGE_ITEM_ID)

        forwarded: Final = await _forwarded(
            hook, owner, {"input": "hi", "extra_body": {"input": [_item_reference(issued)], "store": True}}
        )
        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(hook, owner, {"input": "hi", "extra_body": {"input": [_item_reference(_RAW_ITEM_ID)]}})

        assert forwarded["extra_body"] == {"input": [_item_reference(_RAW_MESSAGE_ITEM_ID)], "store": True}
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_response_ids_and_item_ids_never_stand_in_for_each_other(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        issued_item: Final = await _issued_item_id(hook, owner, _RAW_MESSAGE_ITEM_ID)
        issued_response: Final = _issue_managed_id(hook, owner)

        with pytest.raises(HTTPException) as item_as_response:
            await _forwarded(hook, owner, {"previous_response_id": f"resp_{issued_item.partition('_')[2]}"})
        with pytest.raises(HTTPException) as response_as_item:
            await _forwarded(hook, owner, {"input": [_item_reference(issued_response)]})

        assert (item_as_response.value.status_code, response_as_item.value.status_code) == (403, 403)
        assert "response id was not issued" in item_as_response.value.detail
        assert "references an item id this proxy did not issue" in response_as_item.value.detail

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "hook",
        [_hook(general_settings={"disable_responses_id_security": True}), _hook(signing_key=None)],
        ids=["disable-responses-id-security", "no-signing-key"],
    )
    async def test_output_item_ids_stay_raw_without_id_security(
        self, salt_key_env: str, hook: ResponsesIDSecurity
    ) -> None:
        issued: Final = await _issued_item_ids(hook, _auth(), _message_item(_RAW_MESSAGE_ITEM_ID))

        assert issued == [_RAW_MESSAGE_ITEM_ID]


_RAW_ITEM_ID: Final = "msg_fabricatedunissueditemffffffffffffffff"


def _completed_with_output(*items: object) -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
        response=_streamed_response(_FABRICATED_PROVIDER_RESPONSE_ID).model_copy(update={"output": list(items)}),
    )


def _item_stream() -> list[object]:
    return [
        ResponseCreatedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_CREATED,
            response=_streamed_response(_FABRICATED_PROVIDER_RESPONSE_ID),
        ),
        OutputItemAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            output_index=0,
            sequence_number=1,
            item=BaseLiteLLMOpenAIResponseObject(type="message", id=_RAW_MESSAGE_ITEM_ID, content=[]),
        ),
        OutputTextDeltaEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
            item_id=_RAW_MESSAGE_ITEM_ID,
            output_index=0,
            content_index=0,
            delta="anything",
        ),
        GenericEvent(
            type="response.some_item_event_openai_adds_later",
            item_id=_RAW_MESSAGE_ITEM_ID,
            item={"type": "message", "id": _RAW_MESSAGE_ITEM_ID},
        ),
        OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=0,
            item=BaseLiteLLMOpenAIResponseObject(**_message_item(_RAW_MESSAGE_ITEM_ID)),
        ),
        GenericEvent(type="response.queued", response={"id": _FABRICATED_PROVIDER_RESPONSE_ID, "output": []}),
        GenericEvent(
            type="response.some_event_openai_adds_later",
            response={"id": _FABRICATED_PROVIDER_RESPONSE_ID, "output": [_message_item(_RAW_MESSAGE_ITEM_ID)]},
        ),
        _completed_with_output(_message_item(_RAW_MESSAGE_ITEM_ID)),
    ]


async def _drained(hook: ResponsesIDSecurity, caller: UserAPIKeyAuth, chunks: list[object]) -> list[object]:
    async def stream():
        for chunk in chunks:
            yield chunk

    return [
        out
        async for out in hook.async_post_call_streaming_iterator_hook(
            user_api_key_dict=caller, response=stream(), request_data={}
        )
    ]


def _streamed_item_ids(events: list[object]) -> list[str]:
    _, added, delta, generic, done, _, later, completed = events
    return [
        added.item.id,
        delta.item_id,
        generic.item_id,
        generic.item["id"],
        done.item.id,
        later.response["output"][0]["id"],
        _output_item_id(completed.response.output[0]),
    ]


class TestStreamedItemIds:
    @pytest.mark.asyncio
    async def test_every_event_naming_an_item_carries_one_managed_id_that_maps_back(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        caller: Final = _auth().model_copy(update={"request_route": "/v1/responses"})

        streamed: Final = _streamed_item_ids(await _drained(hook, caller, _item_stream()))
        forwarded: Final = await _forwarded(hook, caller, {"input": [_item_reference(streamed[0])]})

        assert len(set(streamed)) == 1
        assert streamed[0] != _RAW_MESSAGE_ITEM_ID
        assert forwarded["input"] == [_item_reference(_RAW_MESSAGE_ITEM_ID)]

    @pytest.mark.asyncio
    async def test_a_stream_yielding_the_response_itself_manages_its_output(self, salt_key_env: str) -> None:
        caller: Final = _auth().model_copy(update={"request_route": "/v1/responses/resp_anything"})
        answer: Final = _streamed_response(_FABRICATED_PROVIDER_RESPONSE_ID).model_copy(
            update={"output": [_message_item(_RAW_MESSAGE_ITEM_ID)]}
        )

        (streamed,) = await _drained(_hook(), caller, [answer])

        assert _output_item_id(streamed.output[0]) != _RAW_MESSAGE_ITEM_ID
        assert _output_item_id(streamed.output[0]).startswith("msg_")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("hook", "route"),
        [
            (_hook(general_settings={"disable_responses_id_security": True}), "/v1/responses"),
            (_hook(signing_key=None), "/v1/responses"),
            (_hook(), "/chat/completions"),
        ],
        ids=["disable-responses-id-security", "no-signing-key", "not-a-responses-route"],
    )
    async def test_streams_without_id_security_keep_raw_item_ids(
        self, salt_key_env: str, hook: ResponsesIDSecurity, route: str
    ) -> None:
        caller: Final = _auth().model_copy(update={"request_route": route})

        streamed: Final = _streamed_item_ids(await _drained(hook, caller, _item_stream()))

        assert streamed == [_RAW_MESSAGE_ITEM_ID] * 7

    @pytest.mark.asyncio
    async def test_an_admin_stream_keeps_raw_item_ids_while_another_keys_stream_is_managed(
        self, salt_key_env: str
    ) -> None:
        hook: Final = _hook()
        route: Final = {"request_route": "/v1/responses"}

        admin_ids: Final = _streamed_item_ids(await _drained(hook, _admin().model_copy(update=route), _item_stream()))
        owner_ids: Final = _streamed_item_ids(await _drained(hook, _auth().model_copy(update=route), _item_stream()))

        assert admin_ids == [_RAW_MESSAGE_ITEM_ID] * 7
        assert len(set(owner_ids)) == 1 and owner_ids[0] != _RAW_MESSAGE_ITEM_ID

    @pytest.mark.asyncio
    async def test_chunks_that_are_not_response_events_pass_through_as_they_are(self, salt_key_env: str) -> None:
        caller: Final = _auth().model_copy(update={"request_route": "/v1/responses"})
        chunks: Final = ["data: keep-alive", {"item_id": _RAW_MESSAGE_ITEM_ID}]

        streamed: Final = await _drained(_hook(), caller, chunks)

        assert [chunk is sent for chunk, sent in zip(streamed, chunks, strict=True)] == [True, True]


class TestEncryptedContentAffinityItemIds:
    @pytest.mark.asyncio
    async def test_an_affinity_item_id_comes_back_to_the_router_as_it_was_issued(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        affinity_id: Final = ResponsesAPIRequestUtils.affinity_item_id(
            "reasoning", _RAW_REASONING_ITEM_ID, None, "deployment-1"
        )

        issued: Final = await _issued_item_id(hook, owner, affinity_id)
        forwarded: Final = await _forwarded(hook, owner, {"input": [_item_reference(issued)]})

        assert issued.startswith("encitem_")
        assert issued != affinity_id
        assert forwarded["input"] == [_item_reference(affinity_id)]
        assert ResponsesAPIRequestUtils.decode_encrypted_item_id(forwarded["input"][0]["id"]) == {
            "model_id": "deployment-1",
            "item_id": _RAW_REASONING_ITEM_ID,
        }

    @pytest.mark.asyncio
    async def test_a_client_built_affinity_item_id_is_refused(self, salt_key_env: str) -> None:
        client_built: Final = ResponsesAPIRequestUtils.affinity_item_id(
            "reasoning", _RAW_REASONING_ITEM_ID, None, "deployment-1"
        )

        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(_hook(), _auth(), {"input": [_item_reference(client_built)]})

        assert exc_info.value.status_code == 403


_INPUT_ITEMS_ROUTE: Final = "/v1/responses/{response_id}/input_items"


def _input_items_page() -> dict[str, object]:
    return {
        "object": "list",
        "data": [_message_item(_RAW_MESSAGE_ITEM_ID), _message_item(_RAW_REASONING_ITEM_ID)],
        "first_id": _RAW_MESSAGE_ITEM_ID,
        "last_id": _RAW_REASONING_ITEM_ID,
        "has_more": True,
    }


async def _listed_page(hook: ResponsesIDSecurity, caller: UserAPIKeyAuth) -> dict[str, object]:
    return await hook.async_post_call_success_hook(
        data={},
        user_api_key_dict=caller.model_copy(update={"request_route": _INPUT_ITEMS_ROUTE}),
        response=_input_items_page(),
    )


class TestInputItemsPages:
    @pytest.mark.asyncio
    async def test_listed_item_ids_and_cursors_come_back_managed_and_page_back_to_raw(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        page: Final = await _listed_page(hook, owner)

        next_page: Final = await _forwarded(
            hook,
            owner,
            {
                "response_id": _issue_managed_id(hook, owner),
                "after": page["last_id"],
                "extra_query": {"before": page["first_id"], "limit": 2},
            },
            "alist_input_items",
        )

        assert [item["id"] for item in page["data"]] == [page["first_id"], page["last_id"]]
        assert page["first_id"] != _RAW_MESSAGE_ITEM_ID
        assert (page["object"], page["has_more"]) == ("list", True)
        assert (next_page["after"], next_page["extra_query"]) == (
            _RAW_REASONING_ITEM_ID,
            {"before": _RAW_MESSAGE_ITEM_ID, "limit": 2},
        )

    @pytest.mark.asyncio
    async def test_another_key_cannot_page_with_a_managed_cursor(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        page: Final = await _listed_page(hook, _auth())
        stranger: Final = _auth(user_id="stranger-user")

        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(
                hook,
                stranger,
                {"response_id": _issue_managed_id(hook, stranger), "extra_query": {"after": page["last_id"]}},
                "alist_input_items",
            )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_a_raw_cursor_pages_untouched(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()

        next_page: Final = await _forwarded(
            hook,
            owner,
            {"response_id": _issue_managed_id(hook, owner), "after": _RAW_REASONING_ITEM_ID, "extra_query": {}},
            "alist_input_items",
        )

        assert (next_page["after"], next_page["extra_query"]) == (_RAW_REASONING_ITEM_ID, {})

    @pytest.mark.asyncio
    async def test_a_cursor_whose_tag_is_not_base64_pages_untouched(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        cursor: Final = f"{_RAW_REASONING_ITEM_ID}.1{'é' * 22}"

        next_page: Final = await _forwarded(
            hook, owner, {"response_id": _issue_managed_id(hook, owner), "after": cursor}, "alist_input_items"
        )

        assert next_page["after"] == cursor

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route",
        [
            "/v1/responses/resp_anything/input_items",
            "/responses/resp_anything/input_items",
            "/openai/v1/responses/resp_anything/input_items",
        ],
    )
    async def test_a_list_on_each_proxy_route_comes_back_managed(self, salt_key_env: str, route: str) -> None:
        page: Final = await _hook().async_post_call_success_hook(
            data={}, user_api_key_dict=_auth().model_copy(update={"request_route": route}), response=_input_items_page()
        )

        assert (page["first_id"] != _RAW_MESSAGE_ITEM_ID, page["last_id"] != _RAW_REASONING_ITEM_ID) == (True, True)

    @pytest.mark.asyncio
    async def test_an_admin_lists_raw_item_ids_and_cursors(self, salt_key_env: str) -> None:
        page: Final = await _listed_page(_hook(), _admin())

        assert page == _input_items_page()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "route", ["/v1/files", "/v1/responses", "/openai/responses/resp_anything/input_items", None]
    )
    async def test_a_list_on_another_route_is_left_alone(self, salt_key_env: str, route: str | None) -> None:
        page: Final = _input_items_page()

        result: Final = await _hook().async_post_call_success_hook(
            data={}, user_api_key_dict=_auth().model_copy(update={"request_route": route}), response=page
        )

        assert result is page


class TestExtraBodyPreviousResponseId:
    @pytest.mark.asyncio
    async def test_the_owner_continues_from_a_managed_id_sent_in_extra_body(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        issued: Final = _issue_managed_id(hook, owner)

        forwarded: Final = await _forwarded(
            hook, owner, {"input": "hi", "extra_body": {"previous_response_id": issued, "store": True}}
        )

        assert forwarded["extra_body"] == {"previous_response_id": _FABRICATED_PROVIDER_RESPONSE_ID, "store": True}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("caller", "detail"),
        [
            (_auth(user_id="other-user"), "not associated with the user"),
            (_auth(team_id="other-team"), "team"),
        ],
        ids=["another-user", "another-team"],
    )
    async def test_another_key_cannot_continue_from_a_managed_id_in_extra_body(
        self, salt_key_env: str, caller: UserAPIKeyAuth, detail: str
    ) -> None:
        hook: Final = _hook()
        issued: Final = _issue_managed_id(hook, _auth())

        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(hook, caller, {"input": "hi", "extra_body": {"previous_response_id": issued}})

        assert exc_info.value.status_code == 403
        assert detail in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_a_raw_id_in_extra_body_from_a_non_admin_key_is_refused(self, salt_key_env: str) -> None:
        with pytest.raises(HTTPException) as exc_info:
            await _forwarded(
                _hook(),
                _auth(),
                {"input": "hi", "extra_body": {"previous_response_id": _FABRICATED_PROVIDER_RESPONSE_ID}},
            )

        assert exc_info.value.status_code == 403
        assert "allow_unmanaged_response_ids" in exc_info.value.detail

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("hook", "caller"),
        [
            (_hook(), _admin()),
            (_hook(general_settings={"allow_unmanaged_response_ids": True}), _auth()),
        ],
        ids=["proxy-admin", "allow-unmanaged-response-ids"],
    )
    async def test_a_raw_id_in_extra_body_passes_where_raw_ids_are_allowed(
        self, salt_key_env: str, hook: ResponsesIDSecurity, caller: UserAPIKeyAuth
    ) -> None:
        sent: Final = {"previous_response_id": _FABRICATED_PROVIDER_RESPONSE_ID}

        forwarded: Final = await _forwarded(hook, caller, {"input": "hi", "extra_body": sent})

        assert forwarded["extra_body"] == sent


def _approval_request_item(item_id: str) -> dict[str, object]:
    return {
        "type": "mcp_approval_request",
        "id": item_id,
        "server_label": "fabricated",
        "name": "lookup",
        "arguments": "{}",
    }


def _mcp_call_item(item_id: str, approval_request_id: str | None) -> dict[str, object]:
    return {
        "type": "mcp_call",
        "id": item_id,
        "server_label": "fabricated",
        "name": "lookup",
        "arguments": "{}",
        "output": "42",
        "approval_request_id": approval_request_id,
    }


_RAW_MCP_CALL_ITEM_ID: Final = "mcp_fabricatedmcpcallitemffffffffffffffff"


class TestMcpCallApprovalRequestIds:
    @pytest.mark.asyncio
    async def test_an_mcp_call_names_its_approval_request_by_the_id_the_caller_holds(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()

        request_id, call_id = await _issued_item_ids(
            hook,
            owner,
            _approval_request_item(_RAW_APPROVAL_REQUEST_ITEM_ID),
            _mcp_call_item(_RAW_MCP_CALL_ITEM_ID, _RAW_APPROVAL_REQUEST_ITEM_ID),
        )
        answer: Final = await hook.async_post_call_success_hook(
            data={},
            user_api_key_dict=owner,
            response=_answer_with_output(
                _approval_request_item(_RAW_APPROVAL_REQUEST_ITEM_ID),
                _mcp_call_item(_RAW_MCP_CALL_ITEM_ID, _RAW_APPROVAL_REQUEST_ITEM_ID),
            ),
        )
        forwarded: Final = await _forwarded(hook, owner, {"input": list(answer.output)})

        assert answer.output[1]["approval_request_id"] == answer.output[0]["id"]
        assert answer.output[0]["id"] != _RAW_APPROVAL_REQUEST_ITEM_ID
        assert (request_id.startswith("mcpr_"), call_id.startswith("mcp_")) == (True, True)
        assert forwarded["input"] == [
            _approval_request_item(_RAW_APPROVAL_REQUEST_ITEM_ID),
            _mcp_call_item(_RAW_MCP_CALL_ITEM_ID, _RAW_APPROVAL_REQUEST_ITEM_ID),
        ]

    @pytest.mark.asyncio
    async def test_an_mcp_call_without_an_approval_request_keeps_it_empty(self, salt_key_env: str) -> None:
        answer: Final = await _hook().async_post_call_success_hook(
            data={},
            user_api_key_dict=_auth(),
            response=_answer_with_output(_mcp_call_item(_RAW_MCP_CALL_ITEM_ID, None)),
        )

        assert answer.output[0]["approval_request_id"] is None
        assert answer.output[0]["id"] != _RAW_MCP_CALL_ITEM_ID

    @pytest.mark.asyncio
    async def test_an_unissued_approval_request_id_on_a_replayed_mcp_call_is_dropped(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        (call_id,) = await _issued_item_ids(hook, owner, _mcp_call_item(_RAW_MCP_CALL_ITEM_ID, None))

        forwarded: Final = await _forwarded(
            hook, owner, {"input": [_mcp_call_item(call_id, _RAW_APPROVAL_REQUEST_ITEM_ID)]}
        )

        assert forwarded["input"] == [
            {
                name: value
                for name, value in _mcp_call_item(_RAW_MCP_CALL_ITEM_ID, None).items()
                if name != "approval_request_id"
            }
        ]

    @pytest.mark.asyncio
    async def test_another_keys_approval_request_id_on_an_approval_response_is_refused(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        (request_id,) = await _issued_item_ids(hook, _auth(), _approval_request_item(_RAW_APPROVAL_REQUEST_ITEM_ID))

        refusal: Final = await _refusal(
            hook, _auth(user_id="stranger-user"), {"input": [_approval_response(request_id)]}
        )

        assert refusal.status_code == 403
        assert "issued to a different user or team" in refusal.detail


class TestWebSocketTurnItemIds:
    @pytest.mark.asyncio
    async def test_a_held_item_id_reaches_the_provider_raw_and_an_untagged_one_is_left_alone(
        self, salt_key_env: str
    ) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        issued: Final = await _issued_item_id(hook, owner, _RAW_MESSAGE_ITEM_ID)
        turn: Final = {"model": "gpt-fake", "input": [_item_reference(issued), _message_item(_RAW_REASONING_ITEM_ID)]}

        held: Final = hook.held_input_item_ids(turn, owner)

        assert held == {
            "model": "gpt-fake",
            "input": [_item_reference(_RAW_MESSAGE_ITEM_ID), _message_item(_RAW_REASONING_ITEM_ID)],
        }

    @pytest.mark.asyncio
    async def test_another_keys_item_id_is_refused(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        issued: Final = await _issued_item_id(hook, _auth(), _RAW_MESSAGE_ITEM_ID)

        with pytest.raises(HTTPException) as exc_info:
            hook.held_input_item_ids({"input": [_item_reference(issued)]}, _auth(user_id="stranger-user"))

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_an_item_id_a_websocket_turn_returns_works_for_the_same_key_over_http(
        self, salt_key_env: str
    ) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        tag_frame: Final = hook.websocket_frame_item_id_tagger(owner)
        assert tag_frame is not None
        frame: Final = json.dumps({"type": "response.output_item.done", "item": _message_item(_RAW_MESSAGE_ITEM_ID)})

        returned_id: Final = json.loads(tag_frame(frame))["item"]["id"]
        forwarded: Final = await _forwarded(hook, owner, {"input": [_item_reference(returned_id)]})
        refusal: Final = await _refusal(
            hook, _auth(user_id="stranger-user", team_id="stranger-team"), {"input": [_item_reference(returned_id)]}
        )

        assert forwarded["input"] == [_item_reference(_RAW_MESSAGE_ITEM_ID)]
        assert refusal.status_code == 403

    @pytest.mark.asyncio
    async def test_every_websocket_event_names_an_item_by_the_id_http_hands_out(self, salt_key_env: str) -> None:
        hook: Final = _hook()
        owner: Final = _auth()
        tag_frame: Final = hook.websocket_frame_item_id_tagger(owner)
        assert tag_frame is not None
        issued: Final = await _issued_item_id(hook, owner, _RAW_MESSAGE_ITEM_ID)
        added: Final = {"type": "response.output_item.added", "item": _message_item(_RAW_MESSAGE_ITEM_ID)}
        delta: Final = {"type": "response.output_text.delta", "item_id": _RAW_MESSAGE_ITEM_ID, "delta": "hi"}
        completed: Final = {
            "type": "response.completed",
            "response": {"id": "resp_upstream", "output": [_message_item(_RAW_MESSAGE_ITEM_ID)]},
        }

        sent: Final = [json.loads(tag_frame(json.dumps(event))) for event in (added, delta, completed)]

        assert [sent[0]["item"]["id"], sent[1]["item_id"], sent[2]["response"]["output"][0]["id"]] == [issued] * 3
        assert (sent[1]["delta"], sent[2]["response"]["id"]) == ("hi", "resp_upstream")

    @pytest.mark.parametrize(
        "frame",
        [
            json.dumps({"type": "error", "status": 400, "error": {"message": "bad"}}),
            json.dumps({"type": "response.created", "response": {"id": "resp_upstream", "output": []}}),
            "not json",
        ],
        ids=["error", "no-output-yet", "not-json"],
    )
    def test_a_websocket_frame_naming_no_item_is_sent_unchanged(self, salt_key_env: str, frame: str) -> None:
        tag_frame: Final = _hook().websocket_frame_item_id_tagger(_auth())
        assert tag_frame is not None

        assert tag_frame(frame) == frame

    @pytest.mark.parametrize(
        ("general_settings", "caller"),
        [
            ({"allow_unmanaged_response_ids": True}, _auth()),
            ({"disable_responses_id_security": True}, _auth()),
            ({}, _admin()),
        ],
        ids=["allow-unmanaged-response-ids", "disable-responses-id-security", "admin"],
    )
    def test_a_caller_on_raw_ids_gets_raw_websocket_item_ids(
        self, salt_key_env: str, general_settings: Mapping[str, object], caller: UserAPIKeyAuth
    ) -> None:
        assert _hook(general_settings).websocket_frame_item_id_tagger(caller) is None
