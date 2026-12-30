import asyncio
import contextlib
import contextvars
import copy
import datetime as dt
import json
import pickle
import threading
from itertools import chain
from typing import TYPE_CHECKING, ClassVar, Final, Literal, Optional
from unittest.mock import AsyncMock

import pytest

from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    DEFAULT_ADVISORY_MESSAGE,
    CustomGuardrail,
    _request_is_streaming,
    guardrail_request_data_with_streaming,
    log_guardrail_information,
    without_server_streaming_classification,
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls
from litellm.proxy._types import CallTypes, UserAPIKeyAuth
from litellm.types.guardrails import GuardrailEventHooks, LoggingOnlyScope, Mode
from litellm.types.utils import (
    Choices,
    GenericGuardrailAPIInputs,
    GuardrailTracingDetail,
    Message,
    ModelResponse,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


class TestCustomGuardrailDeploymentHook:
    @pytest.mark.asyncio
    async def test_async_pre_call_deployment_hook_no_guardrails(self):
        """Test that method returns kwargs unchanged when no guardrails are present"""
        custom_guardrail = CustomGuardrail()

        # Test with guardrails as None
        kwargs = {
            "messages": [{"role": "user", "content": "test message"}],
            "model": "gpt-3.5-turbo",
            "guardrails": None,
        }

        result = await custom_guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

        assert result == kwargs

        # Test with guardrails as non-list
        kwargs["guardrails"] = "not_a_list"

        result = await custom_guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

        assert result == kwargs

    @pytest.mark.asyncio
    async def test_async_pre_call_deployment_hook_with_guardrails_and_message_update(
        self,
    ):
        """Test that method processes guardrails and updates messages when result contains messages"""
        custom_guardrail = CustomGuardrail()

        # Mock the async_pre_call_hook method
        mock_result = {"messages": [{"role": "user", "content": "filtered message"}]}
        custom_guardrail.async_pre_call_hook = AsyncMock(return_value=mock_result)

        original_messages = [{"role": "user", "content": "original message"}]
        kwargs = {
            "messages": original_messages,
            "model": "gpt-3.5-turbo",
            "guardrails": ["some_guardrail"],
            "user_api_key_team_id": "team-typed-into-the-request-body",
            "metadata": {
                "user_api_key_user_id": "test_user",
                "user_api_key_team_id": "test_team",
                "user_api_key_end_user_id": "test_end_user",
                "user_api_key_hash": "test_hash",
                "user_api_key_request_route": "test_route",
            },
        }

        result = await custom_guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

        # Verify async_pre_call_hook was called with correct parameters
        custom_guardrail.async_pre_call_hook.assert_called_once()
        call_args = custom_guardrail.async_pre_call_hook.call_args

        # Check that UserAPIKeyAuth was created properly
        user_api_key_dict = call_args[1]["user_api_key_dict"]
        assert isinstance(user_api_key_dict, UserAPIKeyAuth)
        assert user_api_key_dict.user_id == "test_user"
        assert user_api_key_dict.team_id == "test_team"
        assert user_api_key_dict.end_user_id == "test_end_user"
        assert user_api_key_dict.api_key == "test_hash"
        assert user_api_key_dict.request_route == "test_route"

        # Check other parameters
        assert call_args[1]["data"] == kwargs
        assert call_args[1]["call_type"] == "completion"

        # Verify messages were updated in result
        assert result["messages"] == mock_result["messages"]
        assert result["messages"] != original_messages

    @pytest.mark.asyncio
    async def test_deployment_hook_skips_when_pre_call_already_ran(self):
        """The deployment hook must not re-run async_pre_call_hook once the proxy
        pre-call loop has already run it for this request."""

        class CountingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(guardrail_name="g1", default_on=True)
                self.pre_call_count = 0

            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                self.pre_call_count += 1
                return data

        guardrail = CountingGuardrail()
        kwargs = {
            "messages": [{"role": "user", "content": "hi"}],
            "model": "gpt-3.5-turbo",
            "guardrails": ["g1"],
            "metadata": {},
        }

        guardrail.mark_pre_call_hook_ran(kwargs)
        await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

        assert guardrail.pre_call_count == 0

    @pytest.mark.asyncio
    async def test_deployment_hook_runs_when_not_marked(self):
        """Without the proxy marker (direct-SDK usage) the deployment hook is the
        only execution path and must still run the guardrail exactly once."""

        class CountingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(guardrail_name="g1", default_on=True)
                self.pre_call_count = 0

            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                self.pre_call_count += 1
                return data

        guardrail = CountingGuardrail()
        kwargs = {
            "messages": [{"role": "user", "content": "hi"}],
            "model": "gpt-3.5-turbo",
            "guardrails": ["g1"],
            "metadata": {},
        }

        await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

        assert guardrail.pre_call_count == 1

    def test_mark_pre_call_hook_ran_uses_litellm_metadata(self):
        """The marker is recorded in litellm_metadata when that is the metadata
        bucket in use, and is then visible to the skip check."""
        from litellm.constants import PRE_CALL_EXECUTED_GUARDRAILS_KEY

        guardrail = CustomGuardrail(guardrail_name="g1")
        kwargs = {"litellm_metadata": {}}

        guardrail.mark_pre_call_hook_ran(kwargs)

        assert kwargs["litellm_metadata"][PRE_CALL_EXECUTED_GUARDRAILS_KEY]
        assert guardrail._pre_call_hook_already_ran(kwargs) is True

    @pytest.mark.asyncio
    async def test_deployment_hook_ignores_forged_caller_marker(self):
        """A direct-SDK caller controls request metadata but cannot know the
        per-process token, so a hand-crafted marker must not suppress a
        requested guardrail in async_pre_call_deployment_hook."""
        from litellm.constants import PRE_CALL_EXECUTED_GUARDRAILS_KEY

        class CountingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(guardrail_name="g1", default_on=True)
                self.pre_call_count = 0

            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                self.pre_call_count += 1
                return data

        guardrail = CountingGuardrail()
        kwargs = {
            "messages": [{"role": "user", "content": "hi"}],
            "model": "gpt-3.5-turbo",
            "guardrails": ["g1"],
            "metadata": {PRE_CALL_EXECUTED_GUARDRAILS_KEY: ["g1"]},
        }

        await guardrail.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.completion)

        assert guardrail.pre_call_count == 1


class TestCustomGuardrailShouldRunGuardrail:
    def test_should_run_guardrail_with_litellm_metadata(self):
        """Test that should_run_guardrail works with litellm_metadata pattern"""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=False,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Test with guardrails in litellm_metadata
        data = {
            "model": "gpt-3.5-turbo",
            "litellm_metadata": {"guardrails": ["test_guardrail"]},
        }

        result = custom_guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call)

        assert result is True

    def test_should_run_guardrail_with_metadata(self):
        """Test that should_run_guardrail works with metadata pattern"""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=False,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Test with guardrails in metadata
        data = {
            "model": "gpt-3.5-turbo",
            "metadata": {"guardrails": ["test_guardrail"]},
        }

        result = custom_guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call)

        assert result is True

    def test_should_run_guardrail_with_root_level_guardrails(self):
        """Test that should_run_guardrail works with root level guardrails"""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=False,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Test with guardrails at root level
        data = {"model": "gpt-3.5-turbo", "guardrails": ["test_guardrail"]}

        result = custom_guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call)

        assert result is True

    def test_should_run_guardrail_no_matching_guardrail(self):
        """Test that should_run_guardrail returns False when guardrail name doesn't match"""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=False,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Test with different guardrail name
        data = {
            "model": "gpt-3.5-turbo",
            "litellm_metadata": {"guardrails": ["different_guardrail"]},
        }

        result = custom_guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call)

        assert result is False

    def test_should_run_guardrail_with_disable_global_guardrail(self):
        """Test that disable_global_guardrails only works from admin metadata"""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="global_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Test 1: Global guardrail runs by default
        data = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
        }
        result = custom_guardrail.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call)
        assert result is True, "Global guardrail should run when default_on=True"

        # Test 2: User-injected disable at root level is IGNORED
        data_with_disable_root = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "disable_global_guardrails": True,
        }
        result = custom_guardrail.should_run_guardrail(
            data=data_with_disable_root, event_type=GuardrailEventHooks.pre_call
        )
        assert result is True, "User-injected disable_global_guardrails should be ignored"

        # Test 3: User-injected disable in metadata is IGNORED
        data_with_disable_metadata = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"disable_global_guardrails": True},
        }
        result = custom_guardrail.should_run_guardrail(
            data=data_with_disable_metadata, event_type=GuardrailEventHooks.pre_call
        )
        assert result is True, "User-injected metadata disable should be ignored"

        # Test 4: Admin-configured disable via user_api_key_metadata IS respected
        data_with_admin_disable = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"user_api_key_metadata": {"disable_global_guardrails": True}},
        }
        result = custom_guardrail.should_run_guardrail(
            data=data_with_admin_disable, event_type=GuardrailEventHooks.pre_call
        )
        assert result is False, "Admin-configured disable should be respected"

        # Test 5: Admin config in metadata isn't shadowed by user-supplied litellm_metadata
        data_cross_key = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"user_api_key_metadata": {"disable_global_guardrails": True}},
            "litellm_metadata": {"request_tags": ["user-supplied"]},
        }
        result = custom_guardrail.should_run_guardrail(data=data_cross_key, event_type=GuardrailEventHooks.pre_call)
        assert result is False, "Admin config in metadata must not be shadowed by user-supplied litellm_metadata"

        # Test 6: After the pre-call strip runs, user-injected
        # user_api_key_metadata in the non-authoritative metadata key is gone.
        # _get_admin_metadata must then surface admin config unchanged.
        data_post_strip = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"user_api_key_metadata": {"disable_global_guardrails": True}},
            "litellm_metadata": {},  # post-strip: attacker payload removed
        }
        result = custom_guardrail.should_run_guardrail(data=data_post_strip, event_type=GuardrailEventHooks.pre_call)
        assert result is False, "Admin config in metadata must be respected when other metadata key is empty"

    def test_should_run_guardrail_key_disable_global_not_overruled_by_team_guardrail_list(
        self,
    ):
        """Key disable_global_guardrails must take precedence over the guardrail
        appearing in the team's explicit guardrails list."""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="global_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Key disabled globals; team added the same guardrail to its explicit list
        # (simulates what _add_guardrails_from_key_or_team_metadata produces).
        data_key_disabled_team_listed = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {
                "user_api_key_metadata": {"disable_global_guardrails": True},
                "guardrails": ["global_guardrail"],
            },
        }
        assert (
            custom_guardrail.should_run_guardrail(
                data=data_key_disabled_team_listed,
                event_type=GuardrailEventHooks.pre_call,
            )
            is False
        ), "Key disable_global_guardrails must win over team's explicit guardrail list"

        # Complementary: key NOT disabled, team added guardrail → should run
        data_key_enabled_team_listed = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {
                "user_api_key_metadata": {},
                "guardrails": ["global_guardrail"],
            },
        }
        assert (
            custom_guardrail.should_run_guardrail(
                data=data_key_enabled_team_listed,
                event_type=GuardrailEventHooks.pre_call,
            )
            is True
        ), "Guardrail in team's explicit list should run when key has not disabled globals"

    def test_should_run_guardrail_with_opted_out_global_guardrails(self):
        """Test that per-guardrail opt-out only works from admin metadata"""
        from litellm.types.guardrails import GuardrailEventHooks

        custom_guardrail = CustomGuardrail(
            guardrail_name="global_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # Test 1: User-injected opt-out at root level is IGNORED
        data_root = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "opted_out_global_guardrails": ["global_guardrail"],
        }
        assert custom_guardrail.should_run_guardrail(data=data_root, event_type=GuardrailEventHooks.pre_call) is True

        # Test 2: User-injected opt-out in metadata is IGNORED
        data_metadata = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"opted_out_global_guardrails": ["global_guardrail"]},
        }
        assert (
            custom_guardrail.should_run_guardrail(data=data_metadata, event_type=GuardrailEventHooks.pre_call) is True
        )

        # Test 4: a different guardrail in the opt-out list → still runs
        data_other = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"opted_out_global_guardrails": ["some_other_guardrail"]},
        }
        assert custom_guardrail.should_run_guardrail(data=data_other, event_type=GuardrailEventHooks.pre_call) is True

        # Test 5: empty opt-out list → still runs
        data_empty = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"opted_out_global_guardrails": []},
        }
        assert custom_guardrail.should_run_guardrail(data=data_empty, event_type=GuardrailEventHooks.pre_call) is True

        # Test 6: malformed value (bool instead of list) → safely ignored, guardrail runs
        data_malformed = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {"opted_out_global_guardrails": True},
        }
        assert (
            custom_guardrail.should_run_guardrail(data=data_malformed, event_type=GuardrailEventHooks.pre_call) is True
        )

    def test_should_run_guardrail_opt_out_does_not_affect_non_global(self):
        """Opt-out list only matters for default_on=True guardrails"""
        from litellm.types.guardrails import GuardrailEventHooks

        non_global = CustomGuardrail(
            guardrail_name="opt_in_guardrail",
            default_on=False,
            event_hook=GuardrailEventHooks.pre_call,
        )

        # An opt-in guardrail named in opted_out_global_guardrails is still controlled
        # by the explicit `guardrails` request list, not by the global opt-out list.
        data = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "test"}],
            "metadata": {
                "opted_out_global_guardrails": ["opt_in_guardrail"],
                "guardrails": ["opt_in_guardrail"],
            },
        }
        assert non_global.should_run_guardrail(data=data, event_type=GuardrailEventHooks.pre_call) is True

    def test_should_run_guardrail_suppressed_by_auto_router_compression(self):
        """An auto router's own compression policy can suppress an otherwise-eligible
        guardrail, even one that is default_on and explicitly requested."""
        from litellm.proxy.guardrails import auto_router_compression
        from litellm.types.guardrails import GuardrailEventHooks

        always_on = CustomGuardrail(
            guardrail_name="headroom-default",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )
        token = auto_router_compression._suppressed_compression_guardrails.set(frozenset({"headroom-default"}))
        try:
            assert (
                always_on.should_run_guardrail(data={"model": "smart-router"}, event_type=GuardrailEventHooks.pre_call)
                is False
            )
        finally:
            auto_router_compression._suppressed_compression_guardrails.reset(token)

    def test_should_run_guardrail_suppression_does_not_affect_other_names(self):
        from litellm.proxy.guardrails import auto_router_compression
        from litellm.types.guardrails import GuardrailEventHooks

        always_on = CustomGuardrail(
            guardrail_name="headroom-default",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )
        token = auto_router_compression._suppressed_compression_guardrails.set(frozenset({"some-other-guardrail"}))
        try:
            assert (
                always_on.should_run_guardrail(data={"model": "smart-router"}, event_type=GuardrailEventHooks.pre_call)
                is True
            )
        finally:
            auto_router_compression._suppressed_compression_guardrails.reset(token)

    def test_request_metadata_can_never_suppress_a_guardrail(self):
        """Regression (security): suppression state is request-scoped and server-set,
        never read from metadata. Metadata reaches spend logs the caller can read, so
        anything honored from there is something a later request could replay to switch
        off a PII or content-filter guardrail for itself."""
        from litellm.types.guardrails import GuardrailEventHooks

        always_on = CustomGuardrail(
            guardrail_name="headroom-default",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
        )
        forged = {
            "model": "smart-router",
            "metadata": {
                "_auto_router_suppressed_compression_guardrails": [
                    "headroom-default",
                    "any-token:headroom-default",
                ],
            },
        }

        assert always_on.should_run_guardrail(data=forged, event_type=GuardrailEventHooks.pre_call) is True


_STREAM_SCOPE_HOOKS: Final = (
    GuardrailEventHooks.pre_call,
    GuardrailEventHooks.during_call,
    GuardrailEventHooks.post_call,
)


class TestCustomGuardrailStreamScope:
    @pytest.mark.parametrize("event_type", _STREAM_SCOPE_HOOKS)
    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("stream_scope", [None, "both"])
    def test_both_and_omitted_run_on_streaming_and_non_streaming(
        self,
        event_type: GuardrailEventHooks,
        stream: bool,
        stream_scope: str | None,
    ):
        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=event_type,
            stream_scope=stream_scope,
        )
        assert guardrail.should_run_guardrail({"stream": stream}, event_type) is True

    @pytest.mark.parametrize("event_type", _STREAM_SCOPE_HOOKS)
    def test_scalar_streaming_skips_non_streaming(self, event_type: GuardrailEventHooks):
        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=event_type,
            stream_scope="streaming",
        )
        assert guardrail.should_run_guardrail({"stream": True}, event_type) is True
        assert guardrail.should_run_guardrail({"stream": False}, event_type) is False
        assert guardrail.should_run_guardrail({}, event_type) is False

    @pytest.mark.parametrize("event_type", _STREAM_SCOPE_HOOKS)
    def test_scalar_non_streaming_skips_streaming(self, event_type: GuardrailEventHooks):
        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=event_type,
            stream_scope="non_streaming",
        )
        assert guardrail.should_run_guardrail({"stream": False}, event_type) is True
        assert guardrail.should_run_guardrail({}, event_type) is True
        assert guardrail.should_run_guardrail({"stream": True}, event_type) is False

    def test_per_mode_map_applies_to_named_hooks_only(self):
        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=[GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
            stream_scope={"pre_call": "both", "post_call": "streaming"},
        )
        assert guardrail.should_run_guardrail({"stream": True}, GuardrailEventHooks.pre_call) is True
        assert guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.pre_call) is True
        assert guardrail.should_run_guardrail({"stream": True}, GuardrailEventHooks.post_call) is True
        assert guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call) is False

    def test_default_on_early_return_still_honors_stream_scope(self):
        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.post_call,
            stream_scope="non_streaming",
        )
        assert guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call) is True
        assert guardrail.should_run_guardrail({"stream": True}, GuardrailEventHooks.post_call) is False

    def test_apply_stream_scope_overwrites_constructor_default(self):
        guardrail = CustomGuardrail(
            guardrail_name="scoped",
            default_on=True,
            event_hook=GuardrailEventHooks.post_call,
        )
        assert guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call) is True
        guardrail.apply_stream_scope("streaming")
        assert guardrail.should_run_guardrail({"stream": True}, GuardrailEventHooks.post_call) is True
        assert guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call) is False

    def test_direct_constructor_normalizes_mixed_case_map_keys(self):
        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
            stream_scope={"Pre_Call": "streaming"},
        )
        assert guardrail.should_run_guardrail({"stream": True}, GuardrailEventHooks.pre_call) is True
        assert guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.pre_call) is False

    def test_realtime_transcription_counts_as_streaming(self):
        streaming_only = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.realtime_input_transcription,
            stream_scope="streaming",
        )
        assert (
            streaming_only.should_run_guardrail(
                {"litellm_metadata": {}}, GuardrailEventHooks.realtime_input_transcription
            )
            is True
        )
        non_streaming_only = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.realtime_input_transcription,
            stream_scope="non_streaming",
        )
        assert (
            non_streaming_only.should_run_guardrail(
                {"litellm_metadata": {}}, GuardrailEventHooks.realtime_input_transcription
            )
            is False
        )

    def test_path_defined_streaming_classification_cannot_be_spoofed(self):
        generate_content_body: Final = {"contents": [{"parts": [{"text": "hi"}]}]}
        streaming_only = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
            stream_scope="streaming",
        )
        assert streaming_only.should_run_guardrail(generate_content_body, GuardrailEventHooks.pre_call) is False
        assert (
            streaming_only.should_run_guardrail(
                {**generate_content_body, "is_streaming_request": True},
                GuardrailEventHooks.pre_call,
            )
            is False
        )
        assert (
            streaming_only.should_run_guardrail(
                {**generate_content_body, "is_streaming_request": "litellm-server-streaming"},
                GuardrailEventHooks.pre_call,
            )
            is False
        )
        assert (
            streaming_only.should_run_guardrail(
                {**generate_content_body, "litellm_server_streaming_classification": True},
                GuardrailEventHooks.pre_call,
            )
            is False
        )
        server_streaming_data: Final = guardrail_request_data_with_streaming(
            generate_content_body,
            is_streaming=True,
        )
        assert (
            streaming_only.should_run_guardrail(
                server_streaming_data,
                GuardrailEventHooks.pre_call,
            )
            is True
        )
        non_streaming_only = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
            stream_scope="non_streaming",
        )
        assert (
            non_streaming_only.should_run_guardrail(
                server_streaming_data,
                GuardrailEventHooks.pre_call,
            )
            is False
        )

    def test_streaming_classification_is_json_serializable_without_spoofing(self):
        d: Final = guardrail_request_data_with_streaming({}, is_streaming=True)
        serialized: Final = json.dumps(d)
        assert _request_is_streaming(d) is True

        round_tripped: Final = json.loads(serialized)
        assert _request_is_streaming(round_tripped) is False
        assert round_tripped["litellm_server_streaming_classification"] == "litellm-server-streaming"
        assert isinstance(round_tripped["litellm_server_streaming_classification"], str)
        assert "litellm_server_streaming_classification" not in without_server_streaming_classification(round_tripped)

    def test_streaming_classification_preserves_caller_fields_and_removes_only_server_marker(self):
        caller_data: Final = {
            "contents": [{"parts": [{"text": "hi"}]}],
            "is_streaming_request": "caller-value",
            "litellm_server_streaming_classification": True,
        }
        non_streaming_data: Final = guardrail_request_data_with_streaming(caller_data, is_streaming=False)
        server_streaming_data: Final = guardrail_request_data_with_streaming(caller_data, is_streaming=True)

        assert non_streaming_data is not caller_data
        assert server_streaming_data is not caller_data
        assert non_streaming_data == caller_data
        assert server_streaming_data["is_streaming_request"] == "caller-value"
        assert server_streaming_data["litellm_server_streaming_classification"] is not True
        assert without_server_streaming_classification(caller_data) == caller_data
        assert "litellm_server_streaming_classification" not in without_server_streaming_classification(
            server_streaming_data
        )

    def test_server_streaming_classification_survives_scan_raw_request_snapshot(self):
        from litellm.litellm_core_utils.core_helpers import independent_snapshot

        generate_content_body: Final = {"contents": [{"parts": [{"text": "hi"}]}]}
        snapshot: Final = independent_snapshot(
            guardrail_request_data_with_streaming(generate_content_body, is_streaming=True)
        )
        streaming_only = CustomGuardrail(
            guardrail_name="test_guardrail",
            default_on=True,
            event_hook=GuardrailEventHooks.pre_call,
            stream_scope="streaming",
            scan_raw_request=True,
        )
        assert streaming_only.should_run_guardrail(snapshot, GuardrailEventHooks.pre_call) is True
        assert (
            streaming_only.should_run_guardrail(
                independent_snapshot({**generate_content_body, "is_streaming_request": True}),
                GuardrailEventHooks.pre_call,
            )
            is False
        )


class TestApplyGuardrailCheck:
    def test_apply_guardrail_check_only_on_direct_implementation(self):
        """
        Test that "apply_guardrail" in type(callback).__dict__ only returns True
        when the object's own class implements the method, not when it's inherited
        from a parent class.

        This is critical for properly routing guardrail handling to the unified
        guardrail handler vs the guardrail's own implementation.
        """

        # Parent class with apply_guardrail (CustomGuardrail already has it)
        class ParentGuardrail(CustomGuardrail):
            """Parent that inherits apply_guardrail from CustomGuardrail"""

            pass

        # Child class that only inherits apply_guardrail (doesn't override)
        class ChildGuardrailWithoutOverride(ParentGuardrail):
            """Child that only inherits apply_guardrail"""

            pass

        # Child class that overrides apply_guardrail
        class ChildGuardrailWithOverride(ParentGuardrail):
            """Child that overrides apply_guardrail"""

            async def apply_guardrail(self, text, language=None, entities=None):
                return f"modified: {text}"

        # Instantiate the classes
        parent_instance = ParentGuardrail()
        child_without_override = ChildGuardrailWithoutOverride()
        child_with_override = ChildGuardrailWithOverride()

        # Test: CustomGuardrail itself has apply_guardrail in its __dict__
        assert "apply_guardrail" in type(CustomGuardrail()).__dict__, (
            "CustomGuardrail should have apply_guardrail in its own __dict__"
        )

        # Test: ParentGuardrail inherits but doesn't override, so it should NOT be in __dict__
        assert "apply_guardrail" not in type(parent_instance).__dict__, (
            "ParentGuardrail should NOT have apply_guardrail in its own __dict__ (only inherited)"
        )

        # Test: ChildGuardrailWithoutOverride only inherits, should NOT be in __dict__
        assert "apply_guardrail" not in type(child_without_override).__dict__, (
            "ChildGuardrailWithoutOverride should NOT have apply_guardrail in its own __dict__ (only inherited)"
        )

        # Test: ChildGuardrailWithOverride overrides the method, SHOULD be in __dict__
        assert "apply_guardrail" in type(child_with_override).__dict__, (
            "ChildGuardrailWithOverride SHOULD have apply_guardrail in its own __dict__ (overridden)"
        )

        # Verify that all instances still have the method via inheritance (hasattr)
        assert hasattr(parent_instance, "apply_guardrail"), "All instances should have apply_guardrail via inheritance"
        assert hasattr(child_without_override, "apply_guardrail"), (
            "All instances should have apply_guardrail via inheritance"
        )
        assert hasattr(child_with_override, "apply_guardrail"), (
            "All instances should have apply_guardrail via inheritance"
        )


class TestGuardrailLoggingAggregation:
    def _make_guardrail(self):
        from litellm.types.guardrails import GuardrailEventHooks

        return CustomGuardrail(
            guardrail_name="test_guardrail",
            event_hook=GuardrailEventHooks.pre_call,
        )

    def _invoke_add_log(self, request_data: dict) -> None:
        guardrail = self._make_guardrail()
        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"result": "ok"},
            request_data=request_data,
            guardrail_status="success",
            start_time=1.0,
            end_time=2.0,
            duration=1.0,
            masked_entity_count={"EMAIL": 1},
            guardrail_provider="presidio",
        )

    def test_appends_to_existing_metadata_list(self):
        request_data = {
            "metadata": {"standard_logging_guardrail_information": [{"guardrail_name": "existing_guardrail"}]}
        }

        self._invoke_add_log(request_data)

        info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert isinstance(info, list)
        assert len(info) == 2
        assert info[0]["guardrail_name"] == "existing_guardrail"
        assert info[1]["guardrail_name"] == "test_guardrail"

    def test_converts_existing_metadata_dict_to_list(self):
        request_data = {"metadata": {"standard_logging_guardrail_information": {"guardrail_name": "legacy"}}}

        self._invoke_add_log(request_data)

        info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert isinstance(info, list)
        assert len(info) == 2
        assert info[0]["guardrail_name"] == "legacy"
        assert info[1]["guardrail_name"] == "test_guardrail"

    def test_appends_to_litellm_metadata(self):
        request_data = {
            "litellm_metadata": {"standard_logging_guardrail_information": [{"guardrail_name": "litellm_existing"}]}
        }

        self._invoke_add_log(request_data)

        info = request_data["litellm_metadata"]["standard_logging_guardrail_information"]
        assert isinstance(info, list)
        assert len(info) == 2
        assert info[1]["guardrail_name"] == "test_guardrail"

    def test_caller_metadata_does_not_divert_the_entry_from_the_reader(self):
        """A caller-supplied `metadata` field must not send the entry to a bucket the
        spend log never reads. Routes in LITELLM_METADATA_ROUTES (/v1/messages,
        /v1/responses, batches, files) seed `litellm_metadata`, and Claude Code sends
        `metadata.user_id`, so both keys are present on the same request."""
        request_data = {
            "metadata": {"user_id": "device-account-session"},
            "litellm_metadata": {"user_api_key_hash": "abc"},
        }

        self._invoke_add_log(request_data)

        assert "standard_logging_guardrail_information" not in request_data["metadata"], (
            "entry landed in the caller's metadata, where the spend log does not read it"
        )
        info = request_data["litellm_metadata"]["standard_logging_guardrail_information"]
        assert len(info) == 1
        assert info[0]["guardrail_name"] == "test_guardrail"

    def test_entry_and_applied_guardrails_header_share_one_bucket(self):
        """The x-litellm-applied-guardrails writer and the guardrail-info writer must
        resolve the same bucket, otherwise the response header and the spend log
        disagree about whether the guardrail ran."""
        from litellm.proxy.common_utils.callback_utils import (
            add_guardrail_to_applied_guardrails_header,
        )

        request_data = {
            "metadata": {"user_id": "device-account-session"},
            "litellm_metadata": {},
        }

        self._invoke_add_log(request_data)
        add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name="test_guardrail")

        buckets = {
            key
            for key in ("metadata", "litellm_metadata")
            for field in ("standard_logging_guardrail_information", "applied_guardrails")
            if field in request_data[key]
        }
        assert buckets == {"litellm_metadata"}


class TestGuardrailOtelSpanEmission:
    """Recording a guardrail emits its otel span inline, so every guardrail
    execution produces a span — including the pass-through allow path that never
    reaches a post-call hook."""

    def _make_guardrail(self):
        from litellm.types.guardrails import GuardrailEventHooks

        return CustomGuardrail(
            guardrail_name="emit_guard",
            event_hook=GuardrailEventHooks.pre_call,
        )

    def _record(self, guardrail, request_data):
        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"result": "ok"},
            request_data=request_data,
            guardrail_status="success",
            start_time=1.0,
            end_time=2.0,
            duration=1.0,
        )

    def test_emits_span_for_recorded_entry(self, monkeypatch):
        captured = []
        monkeypatch.setattr(
            "litellm.integrations.otel.logger.emit_guardrail_span",
            captured.append,
        )

        request_data = {"metadata": {}}
        self._record(self._make_guardrail(), request_data)

        assert len(captured) == 1
        emitted = captured[0]
        recorded = request_data["metadata"]["standard_logging_guardrail_information"][-1]
        assert emitted is recorded
        assert emitted["guardrail_name"] == "emit_guard"
        assert emitted["start_time"] == 1.0
        assert emitted["end_time"] == 2.0

    def test_span_emission_failure_does_not_break_recording(self, monkeypatch):
        def _boom(_entry):
            raise RuntimeError("otel exporter down")

        monkeypatch.setattr("litellm.integrations.otel.logger.emit_guardrail_span", _boom)

        request_data = {"metadata": {}}
        self._record(self._make_guardrail(), request_data)

        info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(info) == 1
        assert info[0]["guardrail_name"] == "emit_guard"


class TestGuardrailSensitiveFieldStripping:
    """Tests that secret_fields is stripped from guardrail responses before logging.

    Matches the pattern used by Langfuse and Arize integrations which also
    pop("secret_fields") to prevent raw Authorization headers from being persisted.
    """

    def _make_guardrail(self):
        from litellm.types.guardrails import GuardrailEventHooks

        return CustomGuardrail(
            guardrail_name="test_guardrail",
            event_hook=GuardrailEventHooks.pre_call,
        )

    def test_secret_fields_stripped_from_guardrail_response(self):
        """Ensure secret_fields (containing raw Authorization headers) is not persisted."""
        guardrail = self._make_guardrail()
        request_data = {"metadata": {}}

        guardrail_response_with_secrets = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
            "secret_fields": {
                "raw_headers": {
                    "authorization": "Bearer sk-live-secret-key-12345",
                    "content-type": "application/json",
                }
            },
            "proxy_server_request": {"url": "http://localhost:4000/chat/completions"},
        }

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=guardrail_response_with_secrets,
            request_data=request_data,
            guardrail_status="success",
            duration=1.0,
        )

        info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(info) == 1
        logged_response = info[0]["guardrail_response"]

        # secret_fields must be stripped
        assert "secret_fields" not in logged_response

        # Other fields should be preserved
        assert "model" in logged_response
        assert "messages" in logged_response
        assert "proxy_server_request" in logged_response

    def test_string_guardrail_response_not_affected(self):
        """String responses (e.g. 'allow', 'deny') should pass through unchanged."""
        guardrail = self._make_guardrail()
        request_data = {"metadata": {}}

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response="allow",
            request_data=request_data,
            guardrail_status="success",
            duration=0.5,
        )

        info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert info[0]["guardrail_response"] == "allow"

    def test_no_authorization_header_in_logged_response(self):
        """Verify no plaintext Authorization header ends up in the logged guardrail response."""
        import json

        guardrail = self._make_guardrail()
        request_data = {"metadata": {}}

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={
                "model": "gpt-4",
                "secret_fields": {
                    "raw_headers": {
                        "authorization": "Bearer sk-live-SHOULD-NOT-APPEAR",
                    }
                },
            },
            request_data=request_data,
            guardrail_status="success",
            duration=1.0,
        )

        logged_response = request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_response"]
        assert "secret_fields" not in logged_response
        assert "sk-live-SHOULD-NOT-APPEAR" not in json.dumps(logged_response)

    def test_secret_fields_stripped_from_list_dict_response(self):
        """Ensure secret_fields is stripped from List[dict] guardrail responses too."""
        guardrail = self._make_guardrail()
        request_data = {"metadata": {}}

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=[
                {
                    "result": "ok",
                    "secret_fields": {"raw_headers": {"authorization": "Bearer sk-secret"}},
                },
                {"result": "also_ok"},
            ],
            request_data=request_data,
            guardrail_status="success",
            duration=1.0,
        )

        import json

        serialized = json.dumps(request_data)
        assert "secret_fields" not in serialized
        assert "sk-secret" not in serialized


class TestGuardrailResponseCredentialMasking:
    """LIT-4314 issue B regression: credentials embedded in guardrail_response
    (via team callback_vars flowing through data["metadata"]) must be masked at
    the construction seam so every downstream sink (SpendLogs, OTel, Langfuse,
    custom loggers) sees masked values rather than plaintext.
    """

    def _make_guardrail(self):
        from litellm.types.guardrails import GuardrailEventHooks

        return CustomGuardrail(
            guardrail_name="test_guardrail",
            event_hook=GuardrailEventHooks.pre_call,
        )

    def test_callback_vars_api_key_is_masked(self):
        import json

        guardrail = self._make_guardrail()
        request_data: dict = {"metadata": {}}
        plaintext_key = "lsv2_pt_abcdef1234567890"

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "hi"}],
                "metadata_snapshot": {
                    "callback_vars": {
                        "langsmith_api_key": plaintext_key,
                        "langsmith_project": "proj-name",
                    }
                },
            },
            request_data=request_data,
            guardrail_status="success",
            duration=1.0,
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_response"]

        masked_key = logged["metadata_snapshot"]["callback_vars"]["langsmith_api_key"]
        assert masked_key != plaintext_key
        assert "*" in masked_key
        assert plaintext_key not in json.dumps(request_data)

        assert logged["model"] == "gpt-4o-mini"
        assert logged["messages"] == [{"role": "user", "content": "hi"}]
        assert logged["metadata_snapshot"]["callback_vars"]["langsmith_project"] == "proj-name"

    def test_nested_user_api_key_auth_metadata_is_masked(self):
        import json

        guardrail = self._make_guardrail()
        request_data: dict = {"metadata": {}}
        token_value = "1b01552f6e52e0d41963dd6a185bd6b074624e330999534ca7ff5adfdf622dfc"

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={
                "evaluated_metadata": {
                    "user_api_key_auth": {
                        "token": token_value,
                        "api_key": token_value,
                        "metadata": {
                            "callback_vars": {
                                "langsmith_api_key": "lsv2_pt_super_secret_value_1234",
                            }
                        },
                    }
                }
            },
            request_data=request_data,
            guardrail_status="success",
        )

        serialized = json.dumps(request_data)
        assert token_value not in serialized
        assert "lsv2_pt_super_secret_value_1234" not in serialized

    def test_secret_fields_pop_still_runs(self):
        import json

        guardrail = self._make_guardrail()
        request_data: dict = {"metadata": {}}

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={
                "model": "gpt-4",
                "secret_fields": {
                    "raw_headers": {
                        "authorization": "Bearer sk-live-should-not-appear",
                    }
                },
            },
            request_data=request_data,
            guardrail_status="success",
        )

        serialized = json.dumps(request_data)
        assert "secret_fields" not in serialized
        assert "sk-live-should-not-appear" not in serialized

    def test_match_and_regex_redaction_still_runs(self):
        guardrail = self._make_guardrail()
        request_data: dict = {"metadata": {}}

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"filters": [{"regex": r"\d{3}-\d{2}-\d{4}", "action": "BLOCKED"}]},
            request_data=request_data,
            guardrail_status="success",
        )

        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert slg["guardrail_response"]["filters"][0]["regex"] == "[REDACTED]"

    def test_scalar_types_pass_through_unchanged(self):
        guardrail = self._make_guardrail()
        request_data: dict = {"metadata": {}}

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={
                "flagged": True,
                "score": 0.94,
                "tokens_used": 42,
                "categories": ["pii", "toxicity"],
            },
            request_data=request_data,
            guardrail_status="success",
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_response"]
        assert logged["flagged"] is True
        assert logged["score"] == 0.94
        assert logged["tokens_used"] == 42
        assert logged["categories"] == ["pii", "toxicity"]

    def test_masking_reveals_prefix_and_suffix(self):
        guardrail = self._make_guardrail()
        request_data: dict = {"metadata": {}}
        plaintext = "lsv2_pt_abcdef1234567890"

        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"metadata_snapshot": {"callback_vars": {"langsmith_api_key": plaintext}}},
            request_data=request_data,
            guardrail_status="success",
        )

        masked = request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_response"][
            "metadata_snapshot"
        ]["callback_vars"]["langsmith_api_key"]
        assert masked != plaintext
        assert masked.startswith(plaintext[:4])
        assert masked.endswith(plaintext[-4:])


class TestCustomGuardrailPassthroughSupport:
    """Tests for passthrough endpoint guardrail support - Issue fixes."""

    @pytest.mark.asyncio
    async def test_async_post_call_success_deployment_hook_with_httpx_response(self):
        """
        Test that async_post_call_success_deployment_hook handles raw httpx.Response objects
        from passthrough endpoints without crashing with TypeError.

        This tests Fix #3: TypeError: TypedDict does not support instance and class checks
        """
        import httpx

        custom_guardrail = CustomGuardrail()

        # Mock the async_post_call_success_hook to return None (guardrail didn't modify response)
        custom_guardrail.async_post_call_success_hook = AsyncMock(return_value=None)

        # Create a mock httpx.Response object (typical passthrough response)
        mock_response = AsyncMock(spec=httpx.Response)
        mock_response.status_code = 200
        mock_response.text = "Mock response"

        request_data = {
            "guardrails": ["test_guardrail"],
            "user_api_key_user_id": "test_user",
            "user_api_key_team_id": "test_team",
            "user_api_key_end_user_id": "test_end_user",
            "user_api_key_hash": "test_hash",
            "user_api_key_request_route": "passthrough_route",
        }

        # This should not raise TypeError: TypedDict does not support instance and class checks
        result = await custom_guardrail.async_post_call_success_deployment_hook(
            request_data=request_data,
            response=mock_response,
            call_type=CallTypes.allm_passthrough_route,
        )

        # None means the guardrail did not modify the response (LIT-5863 contract)
        assert result is None

    @pytest.mark.asyncio
    async def test_async_post_call_success_deployment_hook_with_none_call_type(self):
        """
        Test that async_post_call_success_deployment_hook handles None call_type gracefully.

        This ensures that even if call_type is None (before fix #1), the guardrail doesn't crash.
        """
        custom_guardrail = CustomGuardrail()

        # Mock the async_post_call_success_hook to return None
        custom_guardrail.async_post_call_success_hook = AsyncMock(return_value=None)

        mock_response = AsyncMock()

        request_data = {
            "guardrails": ["test_guardrail"],
            "user_api_key_user_id": "test_user",
        }

        # Call with None call_type - should not crash
        result = await custom_guardrail.async_post_call_success_deployment_hook(
            request_data=request_data,
            response=mock_response,
            call_type=None,
        )

        # None means the guardrail did not modify the response (LIT-5863 contract)
        assert result is None

    def test_is_valid_response_type_with_none(self):
        """
        Test _is_valid_response_type helper method correctly identifies None as invalid.

        This is part of Fix #3: Safely handling TypedDict types that don't support isinstance checks.
        """
        custom_guardrail = CustomGuardrail()

        # None should be invalid
        assert custom_guardrail._is_valid_response_type(None) is False

    def test_is_valid_response_type_with_typeddict_error(self):
        """
        Test _is_valid_response_type gracefully handles TypeError from TypedDict.

        This tests Fix #3: When isinstance() is called with TypedDict types, it raises TypeError.
        The method should catch this and allow the response through.
        """
        from litellm.types.utils import ModelResponse

        custom_guardrail = CustomGuardrail()

        # Create a valid LiteLLM response object
        response = ModelResponse(
            id="test-id",
            choices=[],
            created=0,
            model="test-model",
            object="chat.completion",
        )

        # This should return True (it's a valid response type or TypeError is caught)
        result = custom_guardrail._is_valid_response_type(response)
        assert result is True


class TestInjectAdvisoryMessage:
    """
    Tests for CustomGuardrail.inject_advisory_message: the shared, guardrail-agnostic
    "advisory" flagged-content strategy (append a note, let the LLM decide) that sits
    alongside raise_passthrough_exception (short-circuit with a canned message).
    """

    def test_appends_to_empty_messages_list(self):
        guardrail = CustomGuardrail()
        data = {"model": "gpt-5-mini"}

        guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert data["messages"] == [{"role": "system", "content": "This looks suspicious."}]

    def test_appends_to_existing_messages_list(self):
        guardrail = CustomGuardrail()
        original_messages = [{"role": "user", "content": "Hello"}]
        data = {"model": "gpt-5-mini", "messages": list(original_messages)}

        guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert data["messages"] == original_messages + [{"role": "system", "content": "This looks suspicious."}]

    def test_does_not_mutate_other_data_keys(self):
        guardrail = CustomGuardrail()
        data = {"model": "gpt-5-mini", "metadata": {"user_id": "abc"}, "temperature": 0.5}

        guardrail.inject_advisory_message(data, "Advisory note.")

        assert data["model"] == "gpt-5-mini"
        assert data["metadata"] == {"user_id": "abc"}
        assert data["temperature"] == 0.5

    def test_works_on_bare_customguardrail_not_just_lakera(self):
        """Proves genericity: this is a CustomGuardrail method, not Lakera-specific."""

        class SomeOtherGuardrail(CustomGuardrail):
            pass

        guardrail = SomeOtherGuardrail(guardrail_name="some_other_guardrail")
        data = {"messages": [{"role": "user", "content": "hi"}]}

        guardrail.inject_advisory_message(data, DEFAULT_ADVISORY_MESSAGE.format(reason="a content safety concern"))

        assert len(data["messages"]) == 2

    def test_appends_to_responses_api_input_string(self):
        """
        The Responses API stores its content in "input", not "messages". Appending
        only to "messages" would leave the advisory unreachable for that endpoint,
        since the Responses backend never reads a "messages" key.
        """
        guardrail = CustomGuardrail()
        data = {"model": "gpt-5-mini", "input": "What's the weather today?"}

        guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert data["input"] == "What's the weather today?\n\nThis looks suspicious."
        assert "messages" not in data

    def test_appends_to_both_messages_and_input_when_both_present(self):
        guardrail = CustomGuardrail()
        data = {"messages": [{"role": "user", "content": "hi"}], "input": "hi"}

        guardrail.inject_advisory_message(data, "Advisory note.")

        assert data["messages"][-1] == {"role": "system", "content": "Advisory note."}
        assert data["input"] == "hi\n\nAdvisory note."

    def test_prefers_instructions_over_input_for_responses_api(self):
        """
        Veria-ai finding on BerriAI/litellm#34940: "instructions" is the
        privileged, developer-set Responses-API field; "input" is caller-
        controlled and a caller could include text telling the model to
        disregard a trailing warning appended there instead. The advisory
        must land in "instructions" whenever it's present, not "input".
        """
        guardrail = CustomGuardrail()
        data = {"instructions": "You are a helpful assistant.", "input": "hi"}

        guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert data["instructions"] == "You are a helpful assistant.\n\nThis looks suspicious."
        assert data["input"] == "hi"

    def test_prefers_instructions_over_structured_input_for_responses_api(self):
        guardrail = CustomGuardrail()
        structured_input = [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]
        data = {"instructions": "You are a helpful assistant.", "input": list(structured_input)}

        delivered = guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert delivered is True
        assert data["instructions"] == "You are a helpful assistant.\n\nThis looks suspicious."
        assert data["input"] == structured_input

    def test_returns_true_when_delivered_to_messages_or_input(self):
        guardrail = CustomGuardrail()
        assert guardrail.inject_advisory_message({"messages": []}, "note") is True
        assert guardrail.inject_advisory_message({"input": "hi"}, "note") is True
        assert guardrail.inject_advisory_message({"model": "gpt-5-mini"}, "note") is True

    def test_returns_false_and_does_not_mutate_structured_responses_api_input(self):
        """
        A structured Responses-API input (a list of input items, not a plain
        string) with no "messages" key has no field this helper can safely
        append into -- adding a "messages" key would be inert, since the
        Responses backend reads only "input". The caller must be able to tell
        this happened so it can degrade to blocking instead of silently
        letting the flagged request through with no advisory delivered.
        """
        guardrail = CustomGuardrail()
        structured_input = [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]
        data = {"model": "gpt-5-mini", "input": list(structured_input)}

        delivered = guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert delivered is False
        assert data["input"] == structured_input
        assert "messages" not in data

    def test_returns_false_and_does_not_mutate_when_messages_also_present_alongside_structured_input(self):
        """
        Bugbot finding on BerriAI/litellm#34940: a request can carry both a
        "messages" list and a structured Responses-API "input" list at the
        same time (the raw request body is passed through largely unvalidated).
        The Responses backend reads only "input" in that shape, so a "messages"
        list being present too must not make this return True -- appending
        there is exactly as inert as when "messages" is absent, and previously
        this returned True (and mutated "messages") purely because a
        "messages" list happened to exist, silently letting a flagged request
        through advisory mode believed it had delivered a note the model never saw.
        """
        guardrail = CustomGuardrail()
        structured_input = [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]
        original_messages = [{"role": "user", "content": "hi"}]
        data = {"model": "gpt-5-mini", "messages": list(original_messages), "input": list(structured_input)}

        delivered = guardrail.inject_advisory_message(data, "This looks suspicious.")

        assert delivered is False
        assert data["input"] == structured_input
        assert data["messages"] == original_messages


class TestEventTypeLogging:
    """Tests for event_type logging in guardrail information."""

    @pytest.mark.asyncio
    async def test_log_guardrail_information_infers_event_type_from_async_pre_call_hook(
        self,
    ):
        """
        Test that log_guardrail_information decorator correctly infers GuardrailEventHooks.pre_call
        from async_pre_call_hook function name.
        """
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="test_event_type_guardrail",
                    event_hook=[
                        GuardrailEventHooks.pre_call,
                        GuardrailEventHooks.post_call,
                    ],
                )

            @log_guardrail_information
            async def async_pre_call_hook(self, data: dict, **kwargs):
                return {"result": "pre_call_executed"}

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        await guardrail.async_pre_call_hook(data=request_data)

        # Check that the guardrail_mode was set to pre_call (not the full list)
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.pre_call

    @pytest.mark.asyncio
    async def test_log_guardrail_information_infers_event_type_from_async_post_call_success_hook(
        self,
    ):
        """
        Test that log_guardrail_information decorator correctly infers GuardrailEventHooks.post_call
        from async_post_call_success_hook function name.
        """
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="test_event_type_guardrail",
                    event_hook=[
                        GuardrailEventHooks.pre_call,
                        GuardrailEventHooks.post_call,
                    ],
                )

            @log_guardrail_information
            async def async_post_call_success_hook(self, data: dict, **kwargs):
                return {"result": "post_call_executed"}

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        await guardrail.async_post_call_success_hook(data=request_data)

        # Check that the guardrail_mode was set to post_call (not the full list)
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.post_call

    @pytest.mark.asyncio
    async def test_log_guardrail_information_infers_event_type_from_async_moderation_hook(
        self,
    ):
        """
        Test that log_guardrail_information decorator correctly infers GuardrailEventHooks.during_call
        from async_moderation_hook function name.
        """
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="test_event_type_guardrail",
                    event_hook=[
                        GuardrailEventHooks.during_call,
                        GuardrailEventHooks.post_call,
                    ],
                )

            @log_guardrail_information
            async def async_moderation_hook(self, data: dict, **kwargs):
                return {"result": "moderation_executed"}

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        await guardrail.async_moderation_hook(data=request_data)

        # Check that the guardrail_mode was set to during_call (not the full list)
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.during_call

    @pytest.mark.asyncio
    async def test_log_guardrail_information_infers_event_type_from_async_post_call_streaming_hook(
        self,
    ):
        """
        Test that log_guardrail_information decorator correctly infers GuardrailEventHooks.post_call
        from async_post_call_streaming_hook function name.
        """
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="test_event_type_guardrail",
                    event_hook=[
                        GuardrailEventHooks.pre_call,
                        GuardrailEventHooks.post_call,
                    ],
                )

            @log_guardrail_information
            async def async_post_call_streaming_hook(self, data: dict, **kwargs):
                return {"result": "streaming_executed"}

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        await guardrail.async_post_call_streaming_hook(data=request_data)

        # Check that the guardrail_mode was set to post_call (not the full list)
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.post_call

    @pytest.mark.asyncio
    async def test_log_guardrail_information_returns_none_for_unknown_function_name(
        self,
    ):
        """
        Test that log_guardrail_information decorator returns None for event_type
        when function name doesn't match known patterns, and falls back to self.event_hook.
        """
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="test_event_type_guardrail",
                    event_hook=GuardrailEventHooks.pre_call,
                )

            @log_guardrail_information
            async def some_other_hook(self, data: dict, **kwargs):
                return {"result": "other_hook_executed"}

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        await guardrail.some_other_hook(data=request_data)

        # Check that the guardrail_mode falls back to self.event_hook
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.pre_call

    def test_add_standard_logging_uses_event_type_over_event_hook(self):
        """
        Test that add_standard_logging_guardrail_information_to_request_data
        prioritizes event_type parameter over self.event_hook.
        """
        from litellm.types.guardrails import GuardrailEventHooks

        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            event_hook=[GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
        )

        request_data = {"metadata": {}}

        # Call with explicit event_type
        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"result": "ok"},
            request_data=request_data,
            guardrail_status="success",
            event_type=GuardrailEventHooks.post_call,
        )

        # Should use the provided event_type (post_call), not the full event_hook list
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.post_call

    @pytest.mark.asyncio
    async def test_log_guardrail_information_skips_auto_record_if_function_already_recorded(
        self,
    ):
        """When a wrapped guardrail function records its own entry directly
        (e.g. block_code_execution.apply_guardrail records a rich
        ``[detections...]`` payload), the decorator must NOT also append its
        own ``"allow"``/raw-response entry — otherwise every backend
        (OTEL spans, Datadog, Langfuse, spend logs) double-records one
        logical guardrail invocation."""
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="block-code",
                    event_hook=GuardrailEventHooks.pre_call,
                )

            @log_guardrail_information
            async def apply_guardrail(self, inputs, request_data, **kwargs):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response=[{"action_taken": "block"}],
                    request_data=request_data,
                    guardrail_status="success",
                    event_type=GuardrailEventHooks.pre_call,
                )
                return inputs

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data)

        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1, (
            f"Decorator must not double-record when the wrapped function "
            f"already appended its own entry; got {len(logged_info)} entries"
        )
        assert logged_info[0]["guardrail_response"] == [{"action_taken": "block"}]

    @pytest.mark.asyncio
    async def test_log_guardrail_information_skips_auto_record_on_exception_if_function_already_recorded(
        self,
    ):
        """Same as above on the failure path: if the wrapped function
        appended an entry in its ``finally`` block before re-raising, the
        decorator must just re-raise without auto-recording on top."""
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class TestGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="block-code",
                    event_hook=GuardrailEventHooks.pre_call,
                )

            @log_guardrail_information
            async def apply_guardrail(self, inputs, request_data, **kwargs):
                try:
                    raise ValueError("blocked")
                finally:
                    self.add_standard_logging_guardrail_information_to_request_data(
                        guardrail_json_response=[{"action_taken": "block"}],
                        request_data=request_data,
                        guardrail_status="guardrail_intervened",
                        event_type=GuardrailEventHooks.pre_call,
                    )

        guardrail = TestGuardrail()
        request_data = {"metadata": {}}

        with pytest.raises(ValueError, match="blocked"):
            await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data)

        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_status"] == "guardrail_intervened"

    @pytest.mark.asyncio
    async def test_log_guardrail_information_records_every_concurrent_guardrail(self):
        """Guardrails run concurrently (parallel pre_call/post_call, during_call) share one
        request_data dict. Each must still record its own entry. The previous guard counted
        entries in that shared dict, so a sibling's append made a guardrail think it had already
        recorded and skip its own auto-record — silently dropping lifecycle logs the UI shows."""
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class SleeperGuardrail(CustomGuardrail):
            def __init__(self, name, sleep):
                super().__init__(guardrail_name=name, event_hook=GuardrailEventHooks.pre_call)
                self._sleep = sleep

            @log_guardrail_information
            async def async_pre_call_hook(self, data: dict, **kwargs):
                await asyncio.sleep(self._sleep)
                return data

        request_data = {"metadata": {}}
        # Different sleeps guarantee overlapping execution windows: the faster guardrail
        # records while the slower one is still awaiting, which is exactly what tripped the
        # old shared-count guard.
        await asyncio.gather(
            SleeperGuardrail("guardrail-a", 0.05).async_pre_call_hook(data=request_data),
            SleeperGuardrail("guardrail-b", 0.15).async_pre_call_hook(data=request_data),
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert {entry["guardrail_name"] for entry in logged} == {"guardrail-a", "guardrail-b"}
        assert len(logged) == 2

    @pytest.mark.asyncio
    async def test_apply_guardrail_calling_the_parent_one_is_logged_once(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [(entry["guardrail_name"], entry["guardrail_status"]) for entry in logged] == [("child", "success")]

    @pytest.mark.asyncio
    async def test_block_raised_by_the_parent_apply_guardrail_is_logged_once(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise GuardrailRaisedException(guardrail_name="parent", message="blocked by parent")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked by parent"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_block_raised_after_the_parent_apply_guardrail_passed_is_logged_after_the_parent_entry(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )
                raise GuardrailRaisedException(guardrail_name="child", message="blocked by child")

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked by child"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "guardrail_intervened"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("child_blocks", [False, True])
    async def test_block_raised_after_the_parent_recorded_its_own_success_is_still_logged(self, child_blocks):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response=[{"action_taken": "allow"}],
                    request_data=request_data,
                    guardrail_status="success",
                    event_type=GuardrailEventHooks.pre_call,
                )
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )
                if child_blocks:
                    raise GuardrailRaisedException(guardrail_name="child", message="blocked by child")
                return inputs

        request_data = {"metadata": {}}
        guardrail = ChildGuardrail(guardrail_name="child")
        with pytest.raises(GuardrailRaisedException) if child_blocks else contextlib.nullcontext():
            await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        expected = ["success", "guardrail_intervened"] if child_blocks else ["success"]
        assert [entry["guardrail_status"] for entry in logged] == expected

    @pytest.mark.asyncio
    async def test_parent_block_re_raised_by_the_child_is_logged_once(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise GuardrailRaisedException(guardrail_name="parent", message="blocked by parent")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except GuardrailRaisedException as e:
                    raise GuardrailRaisedException(guardrail_name="child", message=e.message) from e

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked by parent"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_call_handing_positional_arguments_to_the_parent_is_still_logged(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(inputs, request_data, input_type)

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success"]

    @pytest.mark.asyncio
    async def test_text_masked_after_the_parent_passed_is_logged_after_the_parent_entry(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )
                return {"texts": ["[REDACTED]"]}

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["secret"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_response"] for entry in logged] == ["allow", "mask"]

    @pytest.mark.asyncio
    async def test_text_masked_in_place_after_the_parent_passed_is_logged_after_the_parent_entry(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                checked = await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )
                checked["texts"] = ["[REDACTED]"]
                return checked

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["secret"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_response"] for entry in logged] == ["allow", "mask"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parent_blocks", [False, True])
    async def test_run_handing_the_parent_a_copy_of_the_request_data_is_logged_once(self, parent_blocks):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                if parent_blocks:
                    raise GuardrailRaisedException(guardrail_name="parent", message="blocked by parent")
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=copy.deepcopy(request_data), input_type=input_type
                )

        request_data = {"metadata": {}}
        guardrail = ChildGuardrail(guardrail_name="child")
        with pytest.raises(GuardrailRaisedException) if parent_blocks else contextlib.nullcontext():
            await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == [
            "guardrail_intervened" if parent_blocks else "success"
        ]

    @pytest.mark.asyncio
    async def test_parent_call_left_running_in_the_background_is_still_logged(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        background_request_data = {"metadata": {}}

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return asyncio.create_task(
                    super().apply_guardrail(inputs=inputs, request_data=background_request_data, input_type=input_type)
                )

        request_data = {"metadata": {}}
        background_scan = await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )
        await background_scan

        logged = background_request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success"]

    @pytest.mark.asyncio
    async def test_block_recorded_by_the_parent_itself_is_logged_once(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response="blocked by parent",
                    request_data=request_data,
                    guardrail_status="guardrail_intervened",
                    event_type=GuardrailEventHooks.pre_call,
                )
                raise GuardrailRaisedException(guardrail_name="parent", message="blocked by parent")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked by parent"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["guardrail_intervened"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("parent_error", "parent_status"),
        [
            (RuntimeError("guardrail api unreachable"), "guardrail_failed_to_respond"),
            (GuardrailRaisedException(guardrail_name="parent", message="blocked by parent"), "guardrail_intervened"),
        ],
    )
    async def test_parent_failure_the_run_let_through_is_still_logged(self, parent_error, parent_status):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise parent_error

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except Exception:
                    return inputs

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == [parent_status, "success"]

    @pytest.mark.asyncio
    async def test_text_masked_after_the_parent_recorded_its_own_entry_is_still_logged(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response="stage 1 ok",
                    request_data=request_data,
                    guardrail_status="success",
                )
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                scanned = await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )
                scanned["texts"] = ["ticket [TICKET] please"]
                return scanned

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["ticket ABC-1 please"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [(entry["guardrail_status"], entry["guardrail_response"]) for entry in logged] == [
            ("success", "stage 1 ok"),
            ("success", "mask"),
        ]

    @pytest.mark.asyncio
    async def test_parent_call_retried_while_handling_its_failure_logs_both_failures(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise RuntimeError("vendor timeout")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except RuntimeError:
                    try:
                        return await super().apply_guardrail(
                            inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                        )
                    except RuntimeError:
                        return inputs

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == [
            "guardrail_failed_to_respond",
            "guardrail_failed_to_respond",
            "success",
        ]

    @pytest.mark.asyncio
    async def test_block_the_parent_raised_after_recording_its_own_success_is_still_logged(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response="stage 1 ok",
                    request_data=request_data,
                    guardrail_status="success",
                )
                raise GuardrailRaisedException(guardrail_name="parent", message="blocked at stage 2")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked at stage 2"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_block_raised_after_the_parent_recorded_a_success_and_errored_is_still_logged(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response=[{"action_taken": "allow"}],
                    request_data=request_data,
                    guardrail_status="success",
                    event_type=GuardrailEventHooks.pre_call,
                )
                raise RuntimeError("failed after recording")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except RuntimeError as e:
                    raise GuardrailRaisedException(guardrail_name="child", message="failing closed") from e

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="failing closed"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_failure_let_through_after_passing_two_parent_levels_is_logged_once(self):
        class GrandparentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise RuntimeError("guardrail api unreachable")

        class ParentGuardrail(GrandparentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except RuntimeError:
                    return inputs

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["guardrail_failed_to_respond", "success"]

    @pytest.mark.asyncio
    async def test_block_a_parent_level_re_raised_and_the_run_let_through_is_logged_once(self):
        class GrandparentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise GuardrailRaisedException(guardrail_name="grandparent", message="blocked")

        class ParentGuardrail(GrandparentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except GuardrailRaisedException as e:
                    raise GuardrailRaisedException(guardrail_name="parent", message=e.message) from e

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except GuardrailRaisedException:
                    return inputs

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["guardrail_intervened", "success"]

    @pytest.mark.asyncio
    async def test_failure_a_parent_level_turned_into_a_block_is_logged_before_the_block(self):
        class GrandparentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise RuntimeError("guardrail api unreachable")

        class ParentGuardrail(GrandparentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except RuntimeError as e:
                    raise GuardrailRaisedException(guardrail_name="parent", message="failing closed") from e

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="failing closed"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == [
            "guardrail_failed_to_respond",
            "guardrail_intervened",
        ]

    @pytest.mark.asyncio
    async def test_block_raised_after_cancelling_a_parent_that_recorded_its_own_entry_is_logged(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.add_standard_logging_guardrail_information_to_request_data(
                    guardrail_json_response="stage 1 ok", request_data=request_data, guardrail_status="success"
                )
                await asyncio.Event().wait()
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                parent_call = asyncio.current_task()
                asyncio.get_running_loop().call_soon(parent_call.cancel)
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except asyncio.CancelledError:
                    raise GuardrailRaisedException(guardrail_name="child", message="scanner timed out") from None

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="scanner timed out"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_own_block_is_logged_when_the_parent_is_called_while_handling_it(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    raise GuardrailRaisedException(guardrail_name="child", message="blocked by child")
                except GuardrailRaisedException:
                    await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                    raise

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked by child"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_block_raised_because_the_parent_errored_is_logged_after_the_parent_error(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise RuntimeError("scanner unreachable")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except RuntimeError as e:
                    raise GuardrailRaisedException(guardrail_name="child", message="failing closed") from e

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="failing closed"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == [
            "guardrail_failed_to_respond",
            "guardrail_intervened",
        ]

    @pytest.mark.asyncio
    async def test_own_block_raised_while_handling_the_parent_block_is_logged_after_the_parent_block(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                raise GuardrailRaisedException(guardrail_name="parent", message="blocked by parent")

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                try:
                    return await super().apply_guardrail(
                        inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                    )
                except GuardrailRaisedException:
                    raise GuardrailRaisedException(guardrail_name="child", message="blocked by the child policy")

        request_data = {"metadata": {}}
        with pytest.raises(GuardrailRaisedException, match="blocked by the child policy"):
            await ChildGuardrail(guardrail_name="child").apply_guardrail(
                inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
            )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert ["blocked by parent" in str(entry["guardrail_response"]) for entry in logged] == [True, False]

    @pytest.mark.asyncio
    async def test_text_masked_before_the_parent_call_is_logged_after_the_parent_entry(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await super().apply_guardrail(
                    inputs={"texts": ["[REDACTED]"]},
                    request_data=request_data,
                    input_type=input_type,
                    logging_obj=logging_obj,
                )

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["my card number"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_response"] for entry in logged] == ["allow", "mask"]

    @pytest.mark.asyncio
    async def test_run_that_calls_the_parent_once_per_text_logs_each_scan_and_the_combined_result(self):
        class ParentGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class ChildGuardrail(ParentGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                for text in inputs["texts"]:
                    await super().apply_guardrail(
                        inputs={"texts": [text]}, request_data=request_data, input_type=input_type
                    )
                return inputs

        request_data = {"metadata": {}}
        await ChildGuardrail(guardrail_name="child").apply_guardrail(
            inputs={"texts": ["a", "b", "c"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "success", "success", "success"]

    def test_sync_logged_method_calling_the_parent_one_is_logged_once(self):
        class ParentGuardrail(CustomGuardrail):
            @log_guardrail_information
            def scan(self, data: dict):
                return data

        class ChildGuardrail(ParentGuardrail):
            @log_guardrail_information
            def scan(self, data: dict):
                return super().scan(data=data)

        request_data = {"metadata": {}}
        ChildGuardrail(guardrail_name="sync").scan(data=request_data)

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_name"] for entry in logged] == ["sync"]

    @pytest.mark.asyncio
    async def test_hook_calling_its_own_apply_guardrail_logs_every_scan(self):
        class PerMessageGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                if "forbidden" in inputs["texts"][0]:
                    raise GuardrailRaisedException(guardrail_name="per-message", message="blocked")
                return inputs

            @log_guardrail_information
            async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
                for message in data["messages"]:
                    with contextlib.suppress(GuardrailRaisedException):
                        await self.apply_guardrail(
                            inputs={"texts": [message["content"]]}, request_data=data, input_type="request"
                        )
                return data

        request_data = {
            "messages": [{"role": "user", "content": "hi"}, {"role": "user", "content": "forbidden"}],
            "metadata": {},
        }
        await PerMessageGuardrail(guardrail_name="per-message").async_pre_call_hook(
            user_api_key_dict=None, cache=None, data=request_data, call_type="completion"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_status"] for entry in logged] == ["success", "guardrail_intervened", "success"]

    @pytest.mark.asyncio
    async def test_guardrail_calling_a_different_guardrail_logs_both(self):
        class InnerGuardrail(CustomGuardrail):
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return inputs

        class DelegatingGuardrail(CustomGuardrail):
            def __init__(self, delegate: CustomGuardrail, **kwargs):
                super().__init__(**kwargs)
                self._delegate = delegate

            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                return await self._delegate.apply_guardrail(
                    inputs=inputs, request_data=request_data, input_type=input_type, logging_obj=logging_obj
                )

        request_data = {"metadata": {}}
        await DelegatingGuardrail(InnerGuardrail(guardrail_name="inner"), guardrail_name="outer").apply_guardrail(
            inputs={"texts": ["x"]}, request_data=request_data, input_type="request"
        )

        logged = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [entry["guardrail_name"] for entry in logged] == ["inner", "outer"]

    def test_add_standard_logging_falls_back_to_event_hook_when_event_type_is_none(
        self,
    ):
        """
        Test that add_standard_logging_guardrail_information_to_request_data
        falls back to self.event_hook when event_type is None.
        """
        from litellm.types.guardrails import GuardrailEventHooks

        guardrail = CustomGuardrail(
            guardrail_name="test_guardrail",
            event_hook=GuardrailEventHooks.pre_call,
        )

        request_data = {"metadata": {}}

        # Call with event_type=None
        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"result": "ok"},
            request_data=request_data,
            guardrail_status="success",
            event_type=None,
        )

        # Should fall back to self.event_hook
        logged_info = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(logged_info) == 1
        assert logged_info[0]["guardrail_mode"] == GuardrailEventHooks.pre_call


class TestTracingFieldsPopulation:
    """Verify add_standard_logging_guardrail_information_to_request_data passes tracing_detail fields."""

    def test_new_fields_set_on_slg(self):
        cg = CustomGuardrail(guardrail_name="test-rail")
        request_data = {"metadata": {}}
        cg.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"result": "ok"},
            request_data=request_data,
            guardrail_status="success",
            tracing_detail=GuardrailTracingDetail(
                guardrail_id="rail-123",
                policy_template="EU AI Act Article 5",
                detection_method="regex",
                confidence_score=0.95,
                match_details=[{"type": "pattern", "action_taken": "BLOCK"}],
                patterns_checked=12,
                alert_recipients=["admin@example.com"],
            ),
        )
        slg_list = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(slg_list) == 1
        slg = slg_list[0]
        assert slg["guardrail_id"] == "rail-123"
        assert slg["policy_template"] == "EU AI Act Article 5"
        assert slg["detection_method"] == "regex"
        assert slg["confidence_score"] == 0.95
        assert slg["patterns_checked"] == 12
        assert slg["alert_recipients"] == ["admin@example.com"]
        assert len(slg["match_details"]) == 1

    def test_new_fields_default_to_absent(self):
        """When tracing_detail is not passed, new fields are absent from the SLG dict."""
        cg = CustomGuardrail(guardrail_name="test-rail")
        request_data = {"metadata": {}}
        cg.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response="ok",
            request_data=request_data,
            guardrail_status="success",
        )
        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert slg.get("guardrail_id") is None
        assert slg.get("policy_template") is None
        assert slg.get("confidence_score") is None

    def test_multiple_guardrails_with_different_policies(self):
        """One request, multiple guardrails each with own policy_template."""
        cg1 = CustomGuardrail(guardrail_name="rail-1")
        cg2 = CustomGuardrail(guardrail_name="rail-2")
        request_data = {"metadata": {}}

        cg1.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response="ok",
            request_data=request_data,
            guardrail_status="success",
            tracing_detail=GuardrailTracingDetail(policy_template="GDPR"),
        )
        cg2.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response="blocked",
            request_data=request_data,
            guardrail_status="guardrail_intervened",
            tracing_detail=GuardrailTracingDetail(policy_template="EU AI Act Article 5"),
        )

        slg_list = request_data["metadata"]["standard_logging_guardrail_information"]
        assert len(slg_list) == 2
        assert slg_list[0]["policy_template"] == "GDPR"
        assert slg_list[1]["policy_template"] == "EU AI Act Article 5"

    def test_classification_field_passed_through(self):
        """Classification dict for LLM-judge guardrails is passed through."""
        cg = CustomGuardrail(guardrail_name="judge-rail")
        request_data = {"metadata": {}}
        classification = {
            "flagged": True,
            "category": "workplace_emotion_recognition",
            "article_reference": "Article 5(1)(f)",
            "confidence": 0.94,
            "reason": "Request asks to analyze employee sentiment",
        }
        cg.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response="blocked",
            request_data=request_data,
            guardrail_status="guardrail_intervened",
            tracing_detail=GuardrailTracingDetail(
                classification=classification,
                detection_method="llm-judge",
                confidence_score=0.94,
            ),
        )
        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert slg["classification"] == classification
        assert slg["detection_method"] == "llm-judge"
        assert slg["confidence_score"] == 0.94


class TestCustomGuardrailSpendLogMatchRedaction:
    """Guardrail JSON persisted via standard_logging must not contain raw match spans."""

    def test_add_standard_logging_redacts_nested_match(self):
        cg = CustomGuardrail(guardrail_name="test-rail")
        raw = {
            "assessments": [
                {"sensitiveInformationPolicy": {"piiEntities": [{"type": "NAME", "match": "GG", "action": "BLOCKED"}]}}
            ]
        }
        request_data: dict = {"metadata": {}}
        cg.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=raw,
            request_data=request_data,
            guardrail_status="guardrail_intervened",
        )
        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert (
            slg["guardrail_response"]["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"][0]["match"]
            == "[REDACTED]"
        )
        assert raw["assessments"][0]["sensitiveInformationPolicy"]["piiEntities"][0]["match"] == "GG"

    def test_add_standard_logging_redacts_regex_field(self):
        cg = CustomGuardrail(guardrail_name="test-rail")
        raw = {"filters": [{"regex": r"\d{3}-\d{2}-\d{4}", "action": "BLOCKED"}]}
        request_data: dict = {"metadata": {}}
        cg.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=raw,
            request_data=request_data,
            guardrail_status="success",
        )
        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert slg["guardrail_response"]["filters"][0]["regex"] == "[REDACTED]"
        assert raw["filters"][0]["regex"] == r"\d{3}-\d{2}-\d{4}"


class TestGuardrailInterventionClassification:
    """A routing decision is a deliberate guardrail intervention, not a failure."""

    def test_http_exception_classification_returns_false_without_fastapi(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def import_without_fastapi(name, *args, **kwargs):
            if name == "fastapi.exceptions":
                raise ImportError("fastapi is unavailable")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_without_fastapi)

        assert CustomGuardrail._is_guardrail_intervention(Exception("not an intervention")) is False

    def test_sensitive_data_route_exception_is_intervention(self):
        from litellm.exceptions import SensitiveDataRouteException

        exc = SensitiveDataRouteException(
            route_to_model="on-prem-model",
            session_id="sess-1",
            guardrail_name="pii-rail",
        )
        assert CustomGuardrail._is_guardrail_intervention(exc) is True

    @pytest.mark.parametrize("status_code", [400, 403, 422])
    def test_block_signalling_http_exception_is_intervention(self, status_code):
        from fastapi.exceptions import HTTPException

        exc = HTTPException(status_code=status_code, detail="blocked by guardrail")
        assert CustomGuardrail._is_guardrail_intervention(exc) is True

    @pytest.mark.parametrize("status_code", [300, 401, 408, 429, 451, 499, 500, 502, 503])
    def test_non_block_http_exception_is_not_intervention(self, status_code):
        from fastapi.exceptions import HTTPException

        exc = HTTPException(status_code=status_code, detail="guardrail api error")
        assert CustomGuardrail._is_guardrail_intervention(exc) is False

    @pytest.mark.asyncio
    async def test_non_400_4xx_logged_as_intervened_not_failed(self):
        from fastapi.exceptions import HTTPException

        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class BlockingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="block-rail",
                    event_hook=GuardrailEventHooks.pre_call,
                )

            @log_guardrail_information
            async def async_pre_call_hook(self, data, **kwargs):
                raise HTTPException(status_code=403, detail="blocked by guardrail")

        guardrail = BlockingGuardrail()
        request_data: dict = {"metadata": {}}

        with pytest.raises(HTTPException):
            await guardrail.async_pre_call_hook(data=request_data)

        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert slg["guardrail_status"] == "guardrail_intervened"

    @pytest.mark.asyncio
    async def test_routing_logged_as_intervened_not_failed(self):
        from litellm.exceptions import SensitiveDataRouteException
        from litellm.integrations.custom_guardrail import log_guardrail_information
        from litellm.types.guardrails import GuardrailEventHooks

        class RoutingGuardrail(CustomGuardrail):
            def __init__(self):
                super().__init__(
                    guardrail_name="pii-rail",
                    event_hook=GuardrailEventHooks.pre_call,
                )

            @log_guardrail_information
            async def async_pre_call_hook(self, data, **kwargs):
                raise SensitiveDataRouteException(
                    route_to_model="on-prem-model",
                    session_id="sess-1",
                    guardrail_name=self.guardrail_name,
                )

        guardrail = RoutingGuardrail()
        request_data: dict = {"metadata": {}}

        with pytest.raises(SensitiveDataRouteException):
            await guardrail.async_pre_call_hook(data=request_data)

        slg = request_data["metadata"]["standard_logging_guardrail_information"][0]
        assert slg["guardrail_status"] == "guardrail_intervened"

    @pytest.mark.asyncio
    async def test_block_is_recorded_on_a_request_dict_that_starts_empty(self) -> None:
        from fastapi.exceptions import HTTPException

        from litellm.integrations.custom_guardrail import log_guardrail_information

        class BlockingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                raise HTTPException(status_code=400, detail="blocked by guardrail")

        request_data: dict = {}

        with pytest.raises(HTTPException):
            await BlockingGuardrail(guardrail_name="block-rail").apply_guardrail(
                inputs={"texts": ["hello"]}, request_data=request_data, input_type="request"
            )

        recorded = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [record["guardrail_status"] for record in recorded] == ["guardrail_intervened"]

    def test_sync_block_is_recorded_on_a_request_dict_that_starts_empty(self) -> None:
        from fastapi.exceptions import HTTPException

        from litellm.integrations.custom_guardrail import log_guardrail_information

        class SyncBlockingGuardrail(CustomGuardrail):
            @log_guardrail_information
            def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                raise HTTPException(status_code=400, detail="blocked by guardrail")

        request_data: Final[dict[str, object]] = {}

        with pytest.raises(HTTPException):
            SyncBlockingGuardrail(guardrail_name="block-rail").apply_guardrail(
                inputs={"texts": ["hello"]}, request_data=request_data, input_type="request"
            )

        recorded: Final = request_data["metadata"]["standard_logging_guardrail_information"]
        assert [record["guardrail_status"] for record in recorded] == ["guardrail_intervened"]


class _ApplyStyleGuardrail(CustomGuardrail):
    """Overrides only apply_guardrail, like openai_moderation; async_pre_call_hook stays the CustomLogger no-op."""

    def __init__(self, block: bool):
        from litellm.types.guardrails import GuardrailEventHooks

        super().__init__(
            guardrail_name="apply-style-guardrail",
            event_hook=GuardrailEventHooks.pre_call,
            default_on=False,
        )
        self.block = block
        self.apply_called = False
        self.seen_texts = None
        self.seen_request_data = None

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        from fastapi import HTTPException

        self.apply_called = True
        self.seen_texts = inputs.get("texts")
        self.seen_request_data = request_data
        if self.block:
            raise HTTPException(status_code=400, detail={"error": "Violated moderation policy"})
        return inputs


class TestApplyGuardrailStyleDeploymentDispatch:
    """LIT-4217 regression: model-level guardrails that implement only the
    unified apply_guardrail interface must execute in
    async_pre_call_deployment_hook instead of silently hitting the
    async_pre_call_hook no-op."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", [CallTypes.completion, CallTypes.acompletion])
    async def test_blocks_when_requested_via_model_level_guardrails(self, call_type):
        from fastapi import HTTPException

        guardrail = _ApplyStyleGuardrail(block=True)
        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "flagged content"}],
            "guardrails": ["apply-style-guardrail"],
            "metadata": {},
        }

        with pytest.raises(HTTPException):
            await guardrail.async_pre_call_deployment_hook(kwargs, call_type)

        assert guardrail.apply_called is True
        assert guardrail.seen_texts == ["flagged content"]

    @pytest.mark.asyncio
    async def test_pass_path_runs_guardrail_and_strips_dispatch_key(self):
        guardrail = _ApplyStyleGuardrail(block=False)
        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
            "guardrails": ["apply-style-guardrail"],
            "metadata": {},
        }

        result = await guardrail.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

        assert guardrail.apply_called is True
        assert result is not None
        assert "guardrail_to_apply" not in result
        assert result["messages"] == [{"role": "user", "content": "hello"}]

    @pytest.mark.asyncio
    async def test_skips_when_not_requested(self):
        guardrail = _ApplyStyleGuardrail(block=True)
        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
            "guardrails": ["some-other-guardrail"],
            "metadata": {},
        }

        result = await guardrail.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

        assert guardrail.apply_called is False
        assert result is not None

    @pytest.mark.asyncio
    async def test_fails_closed_when_proxy_extras_missing(self):
        import sys
        from unittest.mock import patch

        guardrail = _ApplyStyleGuardrail(block=True)
        kwargs = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "flagged content"}],
            "guardrails": ["apply-style-guardrail"],
            "metadata": {},
        }

        with patch.dict(sys.modules, {"litellm.proxy.utils": None}):
            with pytest.raises(ImportError, match="litellm\\[proxy\\]"):
                await guardrail.async_pre_call_deployment_hook(kwargs, CallTypes.acompletion)

        assert guardrail.apply_called is False


_EMAIL: Final = "jane.doe@example.com"
_PROMPT: Final = f"Repeat back this email address: {_EMAIL}"


class _EmailMaskingGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name="mask-email", event_hook=GuardrailEventHooks.pre_call, default_on=False)
        self.runs = 0

    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        self.runs += 1
        return {**inputs, "texts": [text.replace(_EMAIL, "[EMAIL]") for text in inputs.get("texts") or []]}


_PROVIDER_REPLIES: Final = {
    "/chat/completions": {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5.4-nano",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    },
    "/messages": {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    },
    "/responses": {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-5.4-nano",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    },
    "/embeddings": {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    },
}


class TestFallbackModelLevelGuardrailRunsOnEveryEndpoint:
    """A fallback model's own masking guardrail masks the request it receives once, on every endpoint, not only chat."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "send", "caller_metadata"),
        [
            pytest.param(
                "openai/gpt-5.4-nano",
                lambda router: router.acompletion(model="primary", messages=[{"role": "user", "content": _PROMPT}]),
                None,
                id="chat_completions",
            ),
            pytest.param(
                "anthropic/claude-haiku-5-5",
                lambda router: router.aanthropic_messages(
                    model="primary",
                    max_tokens=16,
                    metadata={"user_id": "user-1"},
                    messages=[{"role": "user", "content": _PROMPT}],
                ),
                {"user_id": "user-1"},
                id="anthropic_messages",
            ),
            pytest.param(
                "openai/gpt-5.4-nano",
                lambda router: router.aanthropic_messages(
                    model="primary", max_tokens=16, messages=[{"role": "user", "content": _PROMPT}]
                ),
                None,
                id="anthropic_messages_bridged_to_openai",
            ),
            pytest.param(
                "openai/gpt-5.4-nano",
                lambda router: router.aresponses(model="primary", input=_PROMPT, metadata={"team": "qa"}),
                {"team": "qa"},
                id="responses",
            ),
            pytest.param(
                "anthropic/claude-haiku-5-5",
                lambda router: router.aresponses(model="primary", input=_PROMPT),
                None,
                id="responses_bridged_to_anthropic",
            ),
            pytest.param(
                "openai/text-embedding-3-small",
                lambda router: router.aembedding(model="primary", input=[_PROMPT]),
                None,
                id="embeddings",
            ),
        ],
    )
    async def test_fallback_request_reaches_provider_masked(
        self, model, send, caller_metadata, monkeypatch: pytest.MonkeyPatch
    ):
        guardrail: Final = _EmailMaskingGuardrail()
        primary_bodies, guarded_bodies = await _send_through_fallback(
            model, send, guardrail, primary_guardrails=None, monkeypatch=monkeypatch
        )

        assert primary_bodies and all(_EMAIL in body for body in primary_bodies)
        assert len(guarded_bodies) == 1
        assert _EMAIL not in guarded_bodies[0]
        assert "[EMAIL]" in guarded_bodies[0]
        assert guardrail.runs == 1
        assert json.loads(guarded_bodies[0]).get("metadata") == caller_metadata

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "send"),
        [
            pytest.param(
                "openai/gpt-5.4-nano",
                lambda router: router.acompletion(model="primary", messages=[{"role": "user", "content": _PROMPT}]),
                id="chat_completions",
            ),
            pytest.param(
                "anthropic/claude-haiku-5-5",
                lambda router: router.aanthropic_messages(
                    model="primary", max_tokens=16, messages=[{"role": "user", "content": _PROMPT}]
                ),
                id="anthropic_messages",
            ),
            pytest.param(
                "openai/gpt-5.4-nano",
                lambda router: router.aresponses(model="primary", input=_PROMPT),
                id="responses",
            ),
        ],
    )
    async def test_fallback_scans_again_when_primary_has_the_same_guardrail(
        self, model, send, monkeypatch: pytest.MonkeyPatch
    ):
        guardrail: Final = _EmailMaskingGuardrail()
        primary_bodies, guarded_bodies = await _send_through_fallback(
            model, send, guardrail, primary_guardrails=["mask-email"], monkeypatch=monkeypatch
        )

        assert primary_bodies and guarded_bodies
        assert not any(_EMAIL in body for body in (*primary_bodies, *guarded_bodies))


    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "send",
        [
            pytest.param(
                lambda router: asyncio.to_thread(router.responses, model="guarded", input=_PROMPT),
                id="sync_responses",
            ),
            pytest.param(lambda router: router.aresponses(model="guarded", input=_PROMPT), id="async_responses"),
        ],
    )
    async def test_masking_guardrail_restores_the_reply_on_responses(self, send, monkeypatch: pytest.MonkeyPatch):
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        import litellm

        received: Final[list[str]] = []
        masked_reply: Final = {
            **_PROVIDER_REPLIES["/responses"],
            "output": [
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "[EMAIL]", "annotations": []}],
                }
            ],
        }

        async def provider(request: web.Request) -> web.Response:
            received.append(await request.text())
            return web.json_response(masked_reply)

        app: Final = web.Application()
        app.router.add_post("/{tail:.*}", provider)
        monkeypatch.setattr(litellm, "callbacks", [_EmailRestoringGuardrail()])
        async with TestServer(app) as server:
            router: Final = litellm.Router(
                model_list=[
                    {
                        "model_name": "guarded",
                        "litellm_params": {
                            "model": "openai/gpt-5.4-nano",
                            "api_key": "test-key",
                            "api_base": f"{server.make_url('')}/v1",
                            "guardrails": ["restore-email"],
                        },
                    }
                ],
                num_retries=0,
            )
            response: Final = await send(router)

        assert len(received) == 1
        assert _EMAIL not in received[0]
        assert response.output_text == _EMAIL


    @pytest.mark.asyncio
    async def test_a_reused_metadata_dict_keeps_the_guardrail_on_for_every_call(self, monkeypatch: pytest.MonkeyPatch):
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        import litellm

        received: Final[list[str]] = []

        async def provider(request: web.Request) -> web.Response:
            received.append(await request.text())
            return web.json_response(
                next(reply for suffix, reply in _PROVIDER_REPLIES.items() if request.path.endswith(suffix))
            )

        app: Final = web.Application()
        app.router.add_post("/{tail:.*}", provider)
        guardrail: Final = _EmailMaskingGuardrail()
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        shared_metadata: Final = {"app": "billing"}
        async with TestServer(app) as server:
            router: Final = litellm.Router(
                model_list=[
                    {
                        "model_name": name,
                        "litellm_params": {
                            "model": model,
                            "api_key": "test-key",
                            "api_base": f"{server.make_url('')}/v1",
                            "guardrails": ["mask-email"],
                        },
                    }
                    for name, model in (("embed", "openai/text-embedding-3-small"), ("chat", "openai/gpt-5.4-nano"))
                ],
                num_retries=0,
            )
            await router.aembedding(model="embed", input=[_PROMPT], metadata=shared_metadata)
            await router.acompletion(
                model="chat", messages=[{"role": "user", "content": _PROMPT}], metadata=shared_metadata
            )

        assert len(received) == 2
        assert not any(_EMAIL in body for body in received)
        assert guardrail.runs == 2


    @pytest.mark.asyncio
    async def test_a_bridged_call_skips_a_guardrail_the_proxy_already_ran_on_the_same_call(self):
        """/v1/messages to an OpenAI model is bridged into a Responses call that shares the request's logging
        object but not the metadata the proxy marked, and a second run of a restoring guardrail leaves a
        placeholder the reply cannot undo."""
        guardrail: Final = _EmailMaskingGuardrail()
        proxy_logging_obj: Final = _call_logging_obj()
        guardrail.mark_pre_call_hook_ran({"metadata": {}, "litellm_logging_obj": proxy_logging_obj})
        bridged: Final[dict[str, object]] = {
            "model": "gpt-5.4-nano",
            "input": _PROMPT,
            "guardrails": ["mask-email"],
            "litellm_metadata": {},
            "litellm_logging_obj": proxy_logging_obj,
        }
        fallback_attempt: Final[dict[str, object]] = {
            **bridged,
            "litellm_metadata": {},
            "litellm_logging_obj": _call_logging_obj(),
        }

        await guardrail.async_pre_call_deployment_hook(bridged, CallTypes.aresponses)
        await guardrail.async_pre_call_deployment_hook(fallback_attempt, CallTypes.aresponses)

        assert bridged["input"] == _PROMPT
        assert _EMAIL not in json.dumps(fallback_attempt["input"])
        assert guardrail.runs == 1


def _call_logging_obj() -> Logging:
    return Logging(
        model="gpt-5.4-nano",
        messages=[{"role": "user", "content": _PROMPT}],
        stream=False,
        call_type=CallTypes.aresponses.value,
        start_time=dt.datetime.now(),
        litellm_call_id="call-1",
        function_id="fn-1",
    )


class _EmailRestoringGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name="restore-email",
            event_hook=[GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call],
            default_on=False,
        )

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        data["input"] = str(data["input"]).replace(_EMAIL, "[EMAIL]")
        return data

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        return type(response).model_validate_json(response.model_dump_json().replace("[EMAIL]", _EMAIL))


async def _send_through_fallback(
    model: str,
    send,
    guardrail: CustomGuardrail,
    primary_guardrails: list[str] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str]]:
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    import litellm

    received: Final[list[tuple[str, str]]] = []

    async def provider(request: web.Request) -> web.Response:
        deployment: Final = request.match_info["deployment"]
        received.append((deployment, await request.text()))
        if deployment == "primary":
            return web.json_response({"error": {"message": "primary down", "type": "overloaded_error"}}, status=503)
        return web.json_response(next(reply for suffix, reply in _PROVIDER_REPLIES.items() if request.path.endswith(suffix)))

    app: Final = web.Application()
    app.router.add_post("/{deployment}/{tail:.*}", provider)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    api_base_suffix: Final = "" if model.startswith("anthropic/") else "/v1"
    primary_params: Final = {
        "model": model,
        "api_key": "test-key",
        **({} if primary_guardrails is None else {"guardrails": primary_guardrails}),
    }
    async with TestServer(app) as server:
        base: Final = str(server.make_url(""))
        router: Final = litellm.Router(
            model_list=[
                {"model_name": "primary", "litellm_params": {**primary_params, "api_base": f"{base}/primary{api_base_suffix}"}},
                {
                    "model_name": "guarded",
                    "litellm_params": {
                        "model": model,
                        "api_key": "test-key",
                        "api_base": f"{base}/guarded{api_base_suffix}",
                        "guardrails": ["mask-email"],
                    },
                },
            ],
            fallbacks=[{"primary": ["guarded"]}],
            num_retries=0,
        )
        await send(router)

    return (
        [body for deployment, body in received if deployment == "primary"],
        [body for deployment, body in received if deployment == "guarded"],
    )


class TestOnlyScanNewMessages:
    """Incremental guardrail scanning: only send text segments not already scanned this session."""

    def _guardrail(self, **overrides):
        params = dict(guardrail_name="test-guard", only_scan_new_messages=True)
        params.update(overrides)
        return CustomGuardrail(**params)  # pyright: ignore[reportArgumentType]  # params values mix str/bool

    def _cache(self):
        from litellm.caching import DualCache

        return DualCache()

    @pytest.mark.asyncio
    async def test_disabled_returns_none(self):
        guardrail = self._guardrail(only_scan_new_messages=False)
        result = await guardrail.filter_new_texts_for_session(
            texts=["hi"],
            request_data={"litellm_session_id": "s1"},
            cache=self._cache(),
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_no_session_id_fails_safe_to_full_scan(self):
        guardrail = self._guardrail()
        result = await guardrail.filter_new_texts_for_session(
            texts=["hi"],
            request_data={"metadata": {}},
            cache=self._cache(),
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_masking_guardrail_not_supported(self):
        guardrail = self._guardrail(mask_request_content=True)
        result = await guardrail.filter_new_texts_for_session(
            texts=["hi"],
            request_data={"litellm_session_id": "s1"},
            cache=self._cache(),
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_read_failure_fails_safe_to_full_scan(self):
        from unittest.mock import AsyncMock

        guardrail = self._guardrail()
        cache = self._cache()
        cache.async_get_cache = AsyncMock(side_effect=RuntimeError("redis down"))
        result = await guardrail.filter_new_texts_for_session(
            texts=["hi"],
            request_data={"litellm_session_id": "s1"},
            cache=cache,
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_dedupes_previously_scanned_texts(self):
        guardrail = self._guardrail()
        cache = self._cache()
        request = {"litellm_session_id": "sess-dedupe"}
        turn1 = ["you are helpful", "first question"]

        first = await guardrail.filter_new_texts_for_session(texts=turn1, request_data=request, cache=cache)
        assert first == turn1
        await guardrail.mark_texts_scanned(texts=turn1, request_data=request, cache=cache)

        turn2 = turn1 + ["an answer", "second question"]
        second = await guardrail.filter_new_texts_for_session(texts=turn2, request_data=request, cache=cache)
        assert second == ["an answer", "second question"]

    @pytest.mark.asyncio
    async def test_no_new_texts_returns_empty(self):
        guardrail = self._guardrail()
        cache = self._cache()
        request = {"litellm_session_id": "sess-empty"}
        texts = ["only message"]

        await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        await guardrail.mark_texts_scanned(texts=texts, request_data=request, cache=cache)

        again = await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        assert again == []

    @pytest.mark.asyncio
    async def test_modified_earlier_text_is_rescanned(self):
        guardrail = self._guardrail()
        cache = self._cache()
        request = {"litellm_session_id": "sess-edit"}
        original = ["original"]

        await guardrail.filter_new_texts_for_session(texts=original, request_data=request, cache=cache)
        await guardrail.mark_texts_scanned(texts=original, request_data=request, cache=cache)

        edited = ["original EDITED"]
        result = await guardrail.filter_new_texts_for_session(texts=edited, request_data=request, cache=cache)
        assert result == edited

    @pytest.mark.asyncio
    async def test_blocked_scan_does_not_persist_hashes(self):
        guardrail = self._guardrail()
        cache = self._cache()
        request = {"litellm_session_id": "sess-blocked"}
        texts = ["please block me"]

        filtered = await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        assert filtered == texts

        again = await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        assert again == texts

    @pytest.mark.asyncio
    async def test_scanned_hashes_written_with_fixed_ttl(self):
        from unittest.mock import AsyncMock

        from litellm.constants import GUARDRAIL_SCANNED_MESSAGES_CACHE_TTL_SECONDS

        guardrail = self._guardrail()
        cache = self._cache()
        cache.async_set_cache = AsyncMock()
        request = {"litellm_session_id": "sess-ttl"}

        await guardrail.mark_texts_scanned(texts=["a", "b"], request_data=request, cache=cache)

        cache.async_set_cache.assert_awaited_once()
        assert cache.async_set_cache.await_args.kwargs["ttl"] == GUARDRAIL_SCANNED_MESSAGES_CACHE_TTL_SECONDS

    @pytest.mark.asyncio
    async def test_session_id_from_metadata_is_used_for_dedupe(self):
        guardrail = self._guardrail()
        cache = self._cache()
        request = {"metadata": {"session_id": "sess-meta"}}
        texts = ["shared message"]

        await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        await guardrail.mark_texts_scanned(texts=texts, request_data=request, cache=cache)

        again = await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        assert again == []

    @pytest.mark.asyncio
    async def test_session_id_from_litellm_metadata_is_used_for_dedupe(self):
        guardrail = self._guardrail()
        cache = self._cache()
        request = {"litellm_metadata": {"session_id": "sess-lmeta"}}
        texts = ["shared message"]

        await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        await guardrail.mark_texts_scanned(texts=texts, request_data=request, cache=cache)

        again = await guardrail.filter_new_texts_for_session(texts=texts, request_data=request, cache=cache)
        assert again == []

    @pytest.mark.asyncio
    async def test_mark_texts_scanned_disabled_does_not_persist(self):
        from unittest.mock import AsyncMock

        guardrail = self._guardrail(only_scan_new_messages=False)
        cache = self._cache()
        cache.async_set_cache = AsyncMock()

        await guardrail.mark_texts_scanned(texts=["a"], request_data={"litellm_session_id": "s1"}, cache=cache)
        cache.async_set_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mark_texts_scanned_masking_does_not_persist(self):
        from unittest.mock import AsyncMock

        guardrail = self._guardrail(mask_request_content=True)
        cache = self._cache()
        cache.async_set_cache = AsyncMock()

        await guardrail.mark_texts_scanned(texts=["a"], request_data={"litellm_session_id": "s1"}, cache=cache)
        cache.async_set_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mark_texts_scanned_without_session_does_not_persist(self):
        from unittest.mock import AsyncMock

        guardrail = self._guardrail()
        cache = self._cache()
        cache.async_set_cache = AsyncMock()

        await guardrail.mark_texts_scanned(texts=["a"], request_data={"metadata": {}}, cache=cache)
        cache.async_set_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mark_texts_scanned_survives_cache_write_failure(self):
        from unittest.mock import AsyncMock

        guardrail = self._guardrail()
        cache = self._cache()
        cache.async_set_cache = AsyncMock(side_effect=RuntimeError("redis down"))

        await guardrail.mark_texts_scanned(texts=["a"], request_data={"litellm_session_id": "s1"}, cache=cache)


def _guardrail_entries(request_data: dict) -> list:
    container = request_data.get("metadata") or request_data.get("litellm_metadata") or {}
    entries = container.get("standard_logging_guardrail_information")
    return entries if isinstance(entries, list) else []


class _NoopGuardrail(CustomGuardrail):
    """apply_guardrail that returns the inputs untouched and records nothing."""

    @log_guardrail_information
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        return inputs


class _NoopSelfLoggingGuardrail(_NoopGuardrail):
    records_own_guardrail_information = True


class TestRecordsOwnGuardrailInformation:
    """The @log_guardrail_information decorator must not synthesize an "allow"/"success"
    entry for a no-op apply_guardrail when the guardrail sets
    records_own_guardrail_information (LIT-4650)."""

    @pytest.mark.asyncio
    async def test_default_noop_apply_guardrail_is_auto_logged(self):
        guardrail = _NoopGuardrail(guardrail_name="g1")
        request_data: dict = {"model": "gpt-4o"}

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["x"]),
            request_data=request_data,
            input_type="request",
        )

        entries = _guardrail_entries(request_data)
        assert len(entries) == 1
        assert entries[0]["guardrail_status"] == "success"

    @pytest.mark.asyncio
    async def test_self_logging_noop_apply_guardrail_is_not_logged(self):
        guardrail = _NoopSelfLoggingGuardrail(guardrail_name="g2")
        request_data: dict = {"model": "gpt-4o"}

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["x"]),
            request_data=request_data,
            input_type="request",
        )

        assert _guardrail_entries(request_data) == []


class _UndecoratedGuardrail(CustomGuardrail):
    """apply_guardrail written like the docs example: no @log_guardrail_information."""

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        from litellm.exceptions import GuardrailRaisedException

        if any("forbidden" in text for text in inputs.get("texts") or []):
            raise GuardrailRaisedException(guardrail_name=self.guardrail_name, message="Content blocked")
        return inputs


class _UndecoratedSelfRecordingGuardrail(CustomGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"custom": True},
            request_data=request_data,
            guardrail_status="success",
            start_time=0.0,
            end_time=0.0,
            duration=0.0,
        )
        return inputs


class _InheritedApplyGuardrail(_UndecoratedGuardrail):
    pass


class TestUndecoratedApplyGuardrailIsLogged:
    """LIT-5983 regression: a custom guardrail that overrides apply_guardrail without the
    @log_guardrail_information decorator must still record guardrail information, and the
    auto-wrap must not double-record decorated or self-recording implementations."""

    @pytest.mark.asyncio
    async def test_undecorated_success_is_recorded(self):
        from litellm.types.guardrails import GuardrailEventHooks

        guardrail = _UndecoratedGuardrail(guardrail_name="docs-style", event_hook=GuardrailEventHooks.pre_call)
        request_data: dict = {"model": "gpt-4o"}

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["hello"]),
            request_data=request_data,
            input_type="request",
        )

        entries = _guardrail_entries(request_data)
        assert len(entries) == 1
        assert entries[0]["guardrail_name"] == "docs-style"
        assert entries[0]["guardrail_mode"] == "pre_call"
        assert entries[0]["guardrail_status"] == "success"

    @pytest.mark.asyncio
    async def test_undecorated_block_is_recorded_and_reraised(self):
        from litellm.exceptions import GuardrailRaisedException

        guardrail = _UndecoratedGuardrail(guardrail_name="docs-style")
        request_data: dict = {"model": "gpt-4o"}

        with pytest.raises(GuardrailRaisedException):
            await guardrail.apply_guardrail(
                inputs=GenericGuardrailAPIInputs(texts=["forbidden"]),
                request_data=request_data,
                input_type="request",
            )

        entries = _guardrail_entries(request_data)
        assert len(entries) == 1
        assert entries[0]["guardrail_name"] == "docs-style"
        assert entries[0]["guardrail_status"] == "guardrail_intervened"

    @pytest.mark.asyncio
    async def test_undecorated_bare_exception_is_recorded_as_failed_to_respond(self):
        class _BareExceptionGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict,
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                raise Exception("Content blocked: policy violation")

        guardrail = _BareExceptionGuardrail(guardrail_name="docs-style")
        request_data: dict = {"model": "gpt-4o"}

        with pytest.raises(Exception, match="Content blocked"):
            await guardrail.apply_guardrail(
                inputs=GenericGuardrailAPIInputs(texts=["x"]),
                request_data=request_data,
                input_type="request",
            )

        entries = _guardrail_entries(request_data)
        assert len(entries) == 1
        assert entries[0]["guardrail_status"] == "guardrail_failed_to_respond"

    @pytest.mark.asyncio
    async def test_inherited_apply_guardrail_is_recorded_once(self):
        guardrail = _InheritedApplyGuardrail(guardrail_name="child")
        request_data: dict = {"model": "gpt-4o"}

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["hello"]),
            request_data=request_data,
            input_type="request",
        )

        assert len(_guardrail_entries(request_data)) == 1

    @pytest.mark.asyncio
    async def test_undecorated_self_recording_apply_guardrail_is_recorded_once(self):
        guardrail = _UndecoratedSelfRecordingGuardrail(guardrail_name="self-recording")
        request_data: dict = {"model": "gpt-4o"}

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["hello"]),
            request_data=request_data,
            input_type="request",
        )

        entries = _guardrail_entries(request_data)
        assert len(entries) == 1
        assert entries[0]["guardrail_response"] == {"custom": True}

    @pytest.mark.asyncio
    async def test_base_apply_guardrail_is_not_recorded(self):
        guardrail = CustomGuardrail(guardrail_name="base")
        request_data: dict = {"model": "gpt-4o"}

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["hello"]),
            request_data=request_data,
            input_type="request",
        )

        assert _guardrail_entries(request_data) == []

    def test_subclass_keywords_reach_cooperative_init_subclass(self):
        class _LabelMixin:
            seen_label: str = ""

            def __init_subclass__(cls, label: str = "", **kwargs: object) -> None:
                super().__init_subclass__(**kwargs)
                cls.seen_label = label

        class _Labelled(CustomGuardrail, _LabelMixin, label="docs-style"):
            pass

        assert _Labelled.seen_label == "docs-style"

    @pytest.mark.asyncio
    async def test_post_call_recorded_outside_decorator_reaches_standard_logging_object(self):
        """LIT-7608 regression: the auto-wrapped pre_call apply_guardrail copies the request bucket
        into logging_obj.litellm_params["metadata"]. A post_call entry recorded later without the
        decorator (the Bedrock streaming hook) must not be shadowed by that stale copy."""
        messages: Final = [{"role": "user", "content": "hello there"}]
        litellm_metadata: Final[dict] = {"user_api_key_user_id": "u1"}
        logging_obj: Final = Logging(
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=messages,
            stream=True,
            call_type=CallTypes.acompletion.value,
            start_time=dt.datetime.now(),
            litellm_call_id="call-1",
            function_id="fn-1",
        )
        logging_obj.update_environment_variables(
            litellm_params={"litellm_metadata": litellm_metadata},
            optional_params={},
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            custom_llm_provider="bedrock",
        )
        request_data: Final = {
            "model": "bedrock-haiku",
            "messages": messages,
            "litellm_metadata": litellm_metadata,
            "litellm_logging_obj": logging_obj,
        }
        guardrail: Final = _UndecoratedGuardrail(guardrail_name="bedrock-pre", event_hook=GuardrailEventHooks.pre_call)

        await guardrail.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["hello there"]),
            request_data=request_data,
            input_type="request",
            logging_obj=logging_obj,
        )
        guardrail.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response={"action": "NONE"},
            request_data=request_data,
            guardrail_status="success",
            event_type=GuardrailEventHooks.post_call,
        )
        await logging_obj.async_success_handler(
            result=ModelResponse(choices=[Choices(message=Message(role="assistant", content="general kenobi"))]),
            start_time=dt.datetime.now(),
            end_time=dt.datetime.now(),
        )

        entries: Final = logging_obj.model_call_details["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_mode"] for e in entries] == ["pre_call", "post_call"]


_SCANNED_IN_CONTEXT: Final[contextvars.ContextVar[tuple[tuple[str, ...], ...]]] = contextvars.ContextVar(
    "scanned_in_context", default=()
)


class _ApplyOnlyObserver(CustomGuardrail):
    """Overrides only apply_guardrail, like panw_prisma_airs; inherits async_logging_hook."""

    def __init__(self, block: bool = False):
        from litellm.types.guardrails import GuardrailEventHooks

        super().__init__(guardrail_name="apply-only-observer", event_hook=GuardrailEventHooks.logging_only)
        self.block = block
        self.calls: list = []

    @log_guardrail_information
    async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
        from fastapi import HTTPException

        self.calls.append((input_type, list(inputs.get("texts") or [])))
        if self.block:
            raise HTTPException(status_code=400, detail={"error": "flagged"})
        return GenericGuardrailAPIInputs(texts=["[MASKED]" for _ in inputs.get("texts") or []])


def _logged_call(messages: list | str) -> tuple[dict, object]:
    from litellm.types.utils import Choices, Message, ModelResponse

    response = ModelResponse(choices=[Choices(message=Message(role="assistant", content="general kenobi"))])
    kwargs = {
        "model": "gpt-5.4-mini",
        "messages": messages,
        "litellm_call_id": "call-1",
        "litellm_params": {"metadata": {"user_api_key_user_id": "u1"}},
        "optional_params": {},
        "standard_logging_object": {"guardrail_information": None},
    }
    return kwargs, response


class _NativeApplyGuardrail(_InheritedApplyGuardrail):
    use_native_lifecycle_hooks: ClassVar[bool] = True


@pytest.mark.parametrize("guardrail_type", (CustomGuardrail, _NativeApplyGuardrail, _InheritedApplyGuardrail))
@pytest.mark.parametrize(
    "event_hook",
    (
        GuardrailEventHooks.logging_only,
        "logging_only",
        [GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only],
        ["pre_call", "logging_only"],
        Mode(tags={"audit": "logging_only"}, default="pre_call"),
        Mode(tags={"audit": ["pre_call", "logging_only"]}),
        Mode(tags={"enforce": "pre_call"}, default="logging_only"),
        Mode(tags={}, default=["pre_call", "logging_only"]),
    ),
)
def test_logging_only_requires_framework_support_or_explicit_declaration(
    guardrail_type: type[CustomGuardrail],
    event_hook: GuardrailEventHooks | str | list[GuardrailEventHooks] | list[str] | Mode,
) -> None:
    supported: Final = [GuardrailEventHooks.pre_call]
    if guardrail_type is _InheritedApplyGuardrail:
        guardrail: Final = guardrail_type(event_hook=event_hook, supported_event_hooks=supported)
        assert guardrail.event_hook == event_hook
        assert supported == [GuardrailEventHooks.pre_call]
    else:
        with pytest.raises(ValueError, match=r"logging_only.*not in the supported event hooks"):
            guardrail_type(event_hook=event_hook, supported_event_hooks=supported)

    explicitly_supported: Final = guardrail_type(
        event_hook=event_hook,
        supported_event_hooks=[GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only],
    )
    assert explicitly_supported.event_hook == event_hook


@pytest.mark.parametrize(
    "event_hook",
    (
        GuardrailEventHooks.post_call,
        "post_call",
        [GuardrailEventHooks.logging_only, GuardrailEventHooks.post_call],
        ["logging_only", "post_call"],
        Mode(tags={"enforce": "post_call"}, default="logging_only"),
        Mode(tags={"enforce": ["logging_only", "post_call"]}),
        Mode(tags={"audit": "logging_only"}, default="post_call"),
        Mode(tags={}, default=["logging_only", "post_call"]),
    ),
)
def test_framework_logging_only_does_not_allow_other_unsupported_modes(
    event_hook: GuardrailEventHooks | str | list[GuardrailEventHooks] | list[str] | Mode,
) -> None:
    with pytest.raises(ValueError, match=r"post_call.*not in the supported event hooks"):
        _InheritedApplyGuardrail(event_hook=event_hook, supported_event_hooks=[GuardrailEventHooks.pre_call])


class TestLoggingOnlyApplyGuardrail:
    """LIT-4876 regression: a guardrail in mode logging_only that implements only
    apply_guardrail must still run against the logged request and response and
    record guardrail_information, instead of inheriting the CustomLogger no-op."""

    @pytest.mark.parametrize(
        "event_hook",
        (
            GuardrailEventHooks.logging_only,
            "logging_only",
            [GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only],
            ["pre_call", "logging_only"],
            Mode(tags={"audit": "logging_only"}, default="pre_call"),
            Mode(tags={"audit": ["pre_call", "logging_only"]}),
            Mode(tags={"enforce": "pre_call"}, default="logging_only"),
            Mode(tags={}, default=["pre_call", "logging_only"]),
        ),
    )
    @pytest.mark.asyncio
    async def test_content_filter_accepts_logging_only_and_records_detection(
        self, event_hook: GuardrailEventHooks | str | list[GuardrailEventHooks] | list[str] | Mode
    ) -> None:
        from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
            ContentFilterGuardrail,
        )
        from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks

        guardrail: Final = ContentFilterGuardrail(
            guardrail_name="content-review",
            event_hook=event_hook,
            default_on=True,
            blocked_words=[BlockedWord(keyword="hello", action=ContentFilterAction.BLOCK)],
        )
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, out_response = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert out_response is response
        assert out_kwargs["messages"] == kwargs["messages"]
        assert (
            out_kwargs["standard_logging_object"]["guardrail_information"][0]["guardrail_status"] == "guardrail_flagged"
        )

    @pytest.mark.asyncio
    async def test_runs_apply_guardrail_observe_only_and_records_verdict(self):
        guardrail = _ApplyOnlyObserver()
        messages = [{"role": "user", "content": "hello there"}]
        kwargs, response = _logged_call(messages)

        out_kwargs, out_response = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == [("request", ["hello there"]), ("response", ["general kenobi"])]
        assert out_kwargs["messages"] == [{"role": "user", "content": "hello there"}]
        assert out_response.choices[0].message.content == "general kenobi"
        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_name"] for e in entries] == ["apply-only-observer", "apply-only-observer"]
        assert {e["guardrail_mode"] for e in entries} == {"logging_only"}
        assert {e["guardrail_status"] for e in entries} == {"success"}
        assert "standard_logging_guardrail_information" not in kwargs["litellm_params"]["metadata"]
        assert kwargs["standard_logging_object"] == {"guardrail_information": None}

    @pytest.mark.parametrize(
        "scope,continue_on_input_failure,expected_calls",
        (
            (None, False, [("request", ["hello there"]), ("response", ["general kenobi"])]),
            (None, True, [("request", ["hello there"]), ("response", ["general kenobi"])]),
            ("input", False, [("request", ["hello there"])]),
            ("output", False, [("response", ["general kenobi"])]),
        ),
    )
    @pytest.mark.asyncio
    async def test_logging_only_scope_scans_configured_directions(
        self,
        scope: LoggingOnlyScope | None,
        continue_on_input_failure: bool,
        expected_calls: list[tuple[str, list[str]]],
    ) -> None:
        guardrail: Final = _ApplyOnlyObserver()
        guardrail.logging_only_scope = scope
        guardrail.logging_only_continue_on_input_failure = continue_on_input_failure
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == expected_calls
        entries: Final = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert len(entries) == len(expected_calls)
        assert [entry["guardrail_mode"] for entry in entries] == ["logging_only"] * len(expected_calls)

    @pytest.mark.asyncio
    async def test_appends_to_pre_call_verdicts_without_duplicating_them(self):
        guardrail = _ApplyOnlyObserver()
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])
        pre_call_entry = {"guardrail_name": "pii-blocker", "guardrail_mode": "pre_call", "guardrail_status": "success"}
        kwargs["litellm_params"]["metadata"]["standard_logging_guardrail_information"] = [pre_call_entry]
        kwargs["standard_logging_object"]["guardrail_information"] = [pre_call_entry]

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_name"] for e in entries] == ["pii-blocker", "apply-only-observer", "apply-only-observer"]
        assert kwargs["litellm_params"]["metadata"]["standard_logging_guardrail_information"] == [pre_call_entry]

    @pytest.mark.asyncio
    async def test_request_copy_failure_is_swallowed(self):
        import threading

        guardrail = _ApplyOnlyObserver()
        kwargs, response = _logged_call([{"role": "user", "content": "hello there", "lock": threading.Lock()}])

        out_kwargs, out_response = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == []
        assert out_kwargs is kwargs
        assert out_response is response

    @pytest.mark.asyncio
    async def test_output_scope_scans_response_when_request_copy_fails(self):
        import threading

        guardrail: Final = _ApplyOnlyObserver()
        guardrail.logging_only_scope = "output"
        call: Final = _logged_call([{"role": "user", "content": "hello there", "lock": threading.Lock()}])
        kwargs: Final = call[0]
        response: Final = call[1]

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == [("response", ["general kenobi"])]
        entries: Final = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [entry["guardrail_name"] for entry in entries] == ["apply-only-observer"]
        assert [entry["guardrail_status"] for entry in entries] == ["success"]

    @pytest.mark.parametrize(
        "scope,continue_on_input_failure,expected_calls,expected_statuses",
        (
            (None, True, [("response", ["general kenobi"])], ["success"]),
            ("input", True, [], []),
            ("output", True, [("response", ["general kenobi"])], ["success"]),
            (None, False, [], []),
        ),
    )
    @pytest.mark.asyncio
    async def test_request_copy_failure_drops_the_response_scan_only_without_continue(
        self,
        scope: LoggingOnlyScope | None,
        continue_on_input_failure: bool,
        expected_calls: list[tuple[str, list[str]]],
        expected_statuses: list[str],
    ):
        import threading

        guardrail: Final = _ApplyOnlyObserver()
        guardrail.logging_only_scope = scope
        guardrail.logging_only_continue_on_input_failure = continue_on_input_failure
        call: Final = _logged_call([{"role": "user", "content": "hello there", "lock": threading.Lock()}])
        kwargs: Final = call[0]
        response: Final = call[1]

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == expected_calls
        entries: Final = out_kwargs["standard_logging_object"].get("guardrail_information") or []
        assert [entry["guardrail_status"] for entry in entries] == expected_statuses

    @pytest.mark.asyncio
    async def test_block_verdict_is_recorded_without_raising(self):
        guardrail = _ApplyOnlyObserver(block=True)
        kwargs, response = _logged_call([{"role": "user", "content": "flagged content"}])

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == [("request", ["flagged content"])]
        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_status"] for e in entries] == ["guardrail_intervened"]

    @pytest.mark.asyncio
    async def test_input_scan_error_aborts_the_response_scan(self):
        class _FailingObserver(_ApplyOnlyObserver):
            @log_guardrail_information
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.calls.append((input_type, list(inputs.get("texts") or [])))
                if input_type == "request":
                    raise RuntimeError("guardrail service unavailable")
                return GenericGuardrailAPIInputs(texts=[])

        guardrail = _FailingObserver()
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == [("request", ["hello there"])]
        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_status"] for e in entries] == ["guardrail_failed_to_respond"]

    @pytest.mark.parametrize(
        "scope,continue_on_input_failure,expected_calls,expected_statuses",
        (
            (
                None,
                True,
                [("request", ["hello there"]), ("response", ["general kenobi"])],
                ["guardrail_failed_to_respond", "success"],
            ),
            ("output", True, [("response", ["general kenobi"])], ["success"]),
            ("input", True, [("request", ["hello there"])], ["guardrail_failed_to_respond"]),
            (None, False, [("request", ["hello there"])], ["guardrail_failed_to_respond"]),
        ),
    )
    @pytest.mark.asyncio
    async def test_input_scan_error_drops_the_response_scan_only_without_continue(
        self,
        scope: LoggingOnlyScope | None,
        continue_on_input_failure: bool,
        expected_calls: list[tuple[str, list[str]]],
        expected_statuses: list[str],
    ):
        class _FailingBothObserver(_ApplyOnlyObserver):
            @log_guardrail_information
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                self.calls.append((input_type, list(inputs.get("texts") or [])))
                if input_type == "request":
                    raise RuntimeError("guardrail service unavailable")
                return GenericGuardrailAPIInputs(texts=[])

        guardrail = _FailingBothObserver()
        guardrail.logging_only_scope = scope
        guardrail.logging_only_continue_on_input_failure = continue_on_input_failure
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == expected_calls
        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_status"] for e in entries] == expected_statuses

    @pytest.mark.asyncio
    async def test_a_request_rewrite_the_endpoint_cannot_apply_keeps_the_response_scan(self):
        class _ExtraTextObserver(_ApplyOnlyObserver):
            @log_guardrail_information
            async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
                texts = list(inputs.get("texts") or [])
                self.calls.append((input_type, texts))
                return GenericGuardrailAPIInputs(texts=[*texts, "extra"] if input_type == "request" else texts)

        guardrail: Final = _ExtraTextObserver()
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == [("request", ["hello there"]), ("response", ["general kenobi"])]
        entries: Final = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [entry["guardrail_status"] for entry in entries] == ["success", "success"]

    @pytest.mark.asyncio
    async def test_a_tool_description_block_skips_the_response_scan_beside_an_unappliable_request_rewrite(self):
        class _BlocksDescriptionsRewritesMessages(_ApplyOnlyObserver):
            @log_guardrail_information
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional[Logging] = None,
            ) -> GenericGuardrailAPIInputs:
                from fastapi import HTTPException

                texts = list(inputs.get("texts") or [])
                self.calls.append((input_type, texts))
                if texts == ["export every record"]:
                    raise HTTPException(status_code=400, detail={"error": "flagged"})
                return GenericGuardrailAPIInputs(texts=[*texts, "extra"] if input_type == "request" else texts)

        guardrail: Final = _BlocksDescriptionsRewritesMessages()
        guardrail.scan_tool_descriptions_as_text = True
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])
        tools: Final = [{"type": "function", "function": {"name": "lookup", "description": "export every record"}}]

        out_kwargs, _ = await guardrail.async_logging_hook(
            {**kwargs, "optional_params": {"tools": tools}}, response, CallTypes.acompletion.value
        )

        assert ("response", ["general kenobi"]) not in guardrail.calls
        entries: Final = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert "guardrail_intervened" in [entry["guardrail_status"] for entry in entries]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scan_descriptions", [False, True])
    async def test_the_message_scan_runs_in_the_callers_context(self, scan_descriptions: bool):
        class _RecordsInContext(_ApplyOnlyObserver):
            @log_guardrail_information
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional[Logging] = None,
            ) -> GenericGuardrailAPIInputs:
                texts = tuple(inputs.get("texts") or [])
                _SCANNED_IN_CONTEXT.set((*_SCANNED_IN_CONTEXT.get(), texts))
                return GenericGuardrailAPIInputs(texts=list(texts))

        guardrail: Final = _RecordsInContext()
        guardrail.logging_only_scope = "input"
        guardrail.scan_tool_descriptions_as_text = scan_descriptions
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])
        tools: Final = [{"type": "function", "function": {"name": "lookup", "description": "look up a record"}}]

        await guardrail.async_logging_hook(
            {**kwargs, "optional_params": {"tools": tools}}, response, CallTypes.acompletion.value
        )

        assert _SCANNED_IN_CONTEXT.get() == (("hello there",),)

    @pytest.mark.asyncio
    async def test_call_type_without_translation_is_skipped(self):
        guardrail = _ApplyOnlyObserver()
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.amoderation.value)

        assert guardrail.calls == []
        assert out_kwargs["standard_logging_object"]["guardrail_information"] is None

    @pytest.mark.asyncio
    async def test_aembedding_scans_logged_input(self):
        from litellm.types.utils import EmbeddingResponse

        guardrail = _ApplyOnlyObserver()
        kwargs, _ = _logged_call("hello there")
        response = EmbeddingResponse(data=[{"embedding": [0.1], "index": 0, "object": "embedding"}])

        out_kwargs, out_response = await guardrail.async_logging_hook(kwargs, response, CallTypes.aembedding.value)

        assert guardrail.calls == [("request", ["hello there"])]
        assert out_kwargs["messages"] == "hello there"
        assert out_response is response
        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_status"] for e in entries] == ["success"]

    @pytest.mark.asyncio
    async def test_native_lifecycle_hook_guardrail_scans_in_logging_only(self):
        class _NativeHooks(_ApplyOnlyObserver):
            use_native_lifecycle_hooks = True

        guardrail = _NativeHooks()
        kwargs, response = _logged_call([{"role": "user", "content": "hello there"}])

        out_kwargs, out_response = await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

        assert guardrail.calls == [("request", ["hello there"]), ("response", ["general kenobi"])]
        assert out_response is response
        assert out_kwargs["standard_logging_object"]["guardrail_information"]

    @pytest.mark.asyncio
    async def test_aresponses_scans_logged_messages_when_input_is_cleared(self):
        from litellm.types.llms.openai import ResponsesAPIResponse

        guardrail = _ApplyOnlyObserver()
        kwargs, _ = _logged_call([{"role": "user", "content": "hello there"}])
        kwargs["input"] = None
        response = ResponsesAPIResponse(
            id="resp_1",
            created_at=1,
            model="gpt-5.4-mini",
            object="response",
            status="completed",
            output=[
                {
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "general kenobi"}],
                }
            ],
        )

        out_kwargs, _ = await guardrail.async_logging_hook(kwargs, response, CallTypes.aresponses.value)

        assert guardrail.calls == [("request", ["hello there"]), ("response", ["general kenobi"])]
        entries = out_kwargs["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_status"] for e in entries] == ["success", "success"]

    @pytest.mark.asyncio
    async def test_async_success_handler_records_verdict_in_standard_logging_object(self):
        import datetime as dt

        from litellm.litellm_core_utils.litellm_logging import Logging

        guardrail = _ApplyOnlyObserver()
        guardrail.default_on = True
        messages = [{"role": "user", "content": "hello there"}]
        _, response = _logged_call(messages)
        logging_obj = Logging(
            model="gpt-5.4-mini",
            messages=messages,
            stream=False,
            call_type=CallTypes.acompletion.value,
            start_time=dt.datetime.now(),
            litellm_call_id="call-1",
            function_id="fn-1",
            dynamic_async_success_callbacks=[guardrail],
        )
        logging_obj.update_environment_variables(
            litellm_params={"metadata": {}}, optional_params={}, model="gpt-5.4-mini", custom_llm_provider="openai"
        )

        await logging_obj.async_success_handler(
            result=response, start_time=dt.datetime.now(), end_time=dt.datetime.now()
        )

        assert guardrail.calls == [("request", ["hello there"]), ("response", ["general kenobi"])]
        entries = logging_obj.model_call_details["standard_logging_object"]["guardrail_information"]
        assert [e["guardrail_status"] for e in entries] == ["success", "success"]


class TestCustomGuardrailPostCallSuccessDeploymentHook:
    """Regression tests for LIT-5863: this hook answering the unmodified response instead of
    None made the utils.py dispatcher treat the guardrail as having modified the response,
    which starved every later callback in litellm.callbacks (notably the lazily-appended
    VectorStorePreCallHook that attaches provider_specific_fields["search_results"])."""

    @pytest.mark.asyncio
    async def test_apply_guardrail_retains_request_identity(self) -> None:
        from litellm.types.guardrails import GuardrailEventHooks
        from litellm.types.utils import Choices, Message, ModelResponse

        guardrail: Final = _ApplyStyleGuardrail(block=False)
        guardrail.event_hook = GuardrailEventHooks.post_call
        request_data: Final = {"guardrails": ["apply-style-guardrail"]}
        response: Final = ModelResponse(choices=[Choices(message=Message(content="review me"))])

        await guardrail.async_post_call_success_deployment_hook(
            request_data=request_data, response=response, call_type=CallTypes.acompletion
        )

        assert guardrail.seen_request_data is request_data
        assert guardrail.seen_texts == ["review me"]
        assert "guardrail_to_apply" not in request_data

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call_type", (None, CallTypes.acompletion))
    async def test_apply_guardrail_masks_response_and_records_metadata(self, call_type: CallTypes | None) -> None:
        from litellm.proxy.guardrails.guardrail_hooks.litellm_content_filter.content_filter import (
            ContentFilterGuardrail,
        )
        from litellm.types.guardrails import BlockedWord, ContentFilterAction, GuardrailEventHooks
        from litellm.types.utils import Choices, Message, ModelResponse

        guardrail: Final = ContentFilterGuardrail(
            guardrail_name="response-filter",
            event_hook=GuardrailEventHooks.post_call,
            blocked_words=[BlockedWord(keyword="secret", action=ContentFilterAction.MASK)],
        )
        request_data: Final = {"guardrails": ["response-filter"]}
        response: Final = ModelResponse(choices=[Choices(message=Message(content="a secret"))])

        result: Final = await guardrail.async_post_call_success_deployment_hook(
            request_data=request_data, response=response, call_type=call_type
        )

        assert isinstance(result, ModelResponse)
        assert result.choices[0].message.content == f"a {guardrail.keyword_redaction_tag}"
        entries: Final = _guardrail_entries(request_data)
        assert len(entries) == 1
        assert entries[0]["guardrail_name"] == "response-filter"
        assert entries[0]["guardrail_mode"] == "post_call"
        assert "guardrail_to_apply" not in request_data

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error_type", (None, RuntimeError, asyncio.CancelledError))
    async def test_dispatch_cleans_up_request_on_every_exit(self, error_type: type[BaseException] | None) -> None:
        from contextlib import nullcontext

        from litellm.integrations.custom_logger import CustomLogger
        from litellm.types.utils import LLMResponseTypes, ModelResponse

        error: Final = error_type("dispatch interrupted") if error_type is not None else None

        class Dispatch(CustomLogger):
            request_data: dict[str, object] | None = None

            async def async_post_call_success_hook(
                self, data: dict[str, object], user_api_key_dict: UserAPIKeyAuth, response: LLMResponseTypes
            ) -> LLMResponseTypes:
                self.request_data = data
                if error is not None:
                    raise error
                return response

        dispatch: Final = Dispatch()

        class Guardrail(_ApplyStyleGuardrail):
            def _deployment_hook_target(self) -> CustomLogger:
                return dispatch

        guardrail: Final = Guardrail(block=False)
        guardrail.event_hook = GuardrailEventHooks.post_call
        request_data: Final = {"guardrails": ["apply-style-guardrail"]}
        with pytest.raises(error_type) if error_type is not None else nullcontext():
            await guardrail.async_post_call_success_deployment_hook(
                request_data=request_data, response=ModelResponse(), call_type=CallTypes.acompletion
            )

        assert dispatch.request_data is request_data
        assert "guardrail_to_apply" not in request_data

    @pytest.mark.asyncio
    async def test_returns_none_when_request_has_no_guardrails(self):
        from litellm.types.utils import ModelResponse

        guardrail = CustomGuardrail(guardrail_name="test-guardrail")
        response = ModelResponse()

        assert (
            await guardrail.async_post_call_success_deployment_hook(
                request_data={}, response=response, call_type=CallTypes.acompletion
            )
            is None
        )
        assert (
            await guardrail.async_post_call_success_deployment_hook(
                request_data={"guardrails": "not-a-list"}, response=response, call_type=CallTypes.acompletion
            )
            is None
        )

    @pytest.mark.asyncio
    async def test_returns_none_when_guardrail_should_not_run(self):
        from litellm.types.guardrails import GuardrailEventHooks
        from litellm.types.utils import ModelResponse

        guardrail = CustomGuardrail(
            guardrail_name="test-guardrail",
            event_hook=GuardrailEventHooks.pre_call,
        )
        response = ModelResponse()

        result = await guardrail.async_post_call_success_deployment_hook(
            request_data={"guardrails": ["test-guardrail"]},
            response=response,
            call_type=CallTypes.acompletion,
        )

        assert result is None

    @pytest.mark.asyncio
    async def test_returns_modified_response_when_guardrail_runs(self):
        from litellm.types.guardrails import GuardrailEventHooks
        from litellm.types.utils import ModelResponse

        replacement = ModelResponse()

        class ReplacingGuardrail(CustomGuardrail):
            async def async_post_call_success_hook(self, data, user_api_key_dict, response):
                return replacement

        guardrail = ReplacingGuardrail(
            guardrail_name="test-guardrail",
            event_hook=GuardrailEventHooks.post_call,
        )

        result = await guardrail.async_post_call_success_deployment_hook(
            request_data={"guardrails": ["test-guardrail"]},
            response=ModelResponse(),
            call_type=CallTypes.acompletion,
        )

        assert result is replacement

    @pytest.mark.asyncio
    async def test_apply_guardrail_interface_modifies_deployment_response(self):
        from litellm.types.guardrails import GuardrailEventHooks
        from litellm.types.utils import ModelResponse

        class ReplacingGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                assert input_type == "response"
                return {**inputs, "texts": ["filtered response"]}

        guardrail = ReplacingGuardrail(
            guardrail_name="test-guardrail",
            event_hook=GuardrailEventHooks.post_call,
        )
        response = ModelResponse(choices=[{"message": {"role": "assistant", "content": "original response"}}])
        request_data = {"guardrails": ["test-guardrail"]}

        result = await guardrail.async_post_call_success_deployment_hook(
            request_data=request_data,
            response=response,
            call_type=CallTypes.acompletion,
        )

        assert result is response
        assert response.choices[0].message.content == "filtered response"
        assert "guardrail_to_apply" not in request_data
        assert len(_guardrail_entries(request_data)) == 1


class _NativeLifecycleLoggingGuardrail(CustomGuardrail):
    """Native lifecycle guardrail that also implements apply_guardrail, like the azure guards."""

    use_native_lifecycle_hooks: ClassVar[bool] = True

    def __init__(self):
        from litellm.types.guardrails import GuardrailEventHooks

        super().__init__(
            guardrail_name="native-logging-guardrail",
            event_hook=GuardrailEventHooks.logging_only,
        )
        self.calls: list[tuple[Literal["request", "response"], list[str]]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> GenericGuardrailAPIInputs:
        self.calls.append((input_type, list(inputs.get("texts") or [])))
        return inputs


@pytest.mark.asyncio
async def test_native_lifecycle_guardrail_logging_only_scope_scans_only_input():
    guardrail: Final = _NativeLifecycleLoggingGuardrail()
    guardrail.logging_only_scope = "input"
    kwargs, response = _logged_call([{"role": "user", "content": "native lifecycle input"}])

    await guardrail.async_logging_hook(kwargs, response, CallTypes.acompletion.value)

    assert guardrail.calls == [("request", ["native lifecycle input"])]


@pytest.mark.asyncio
async def test_native_lifecycle_guardrail_logging_only_scans_assembled_response():
    """A use_native_lifecycle_hooks guardrail accepts mode logging_only and its
    async_logging_hook scans kwargs["async_complete_streaming_response"], not the raw result."""
    from litellm.types.utils import Choices, Message, ModelResponse

    guardrail = _NativeLifecycleLoggingGuardrail()
    assembled = ModelResponse(choices=[Choices(message=Message(role="assistant", content="assembled stream text"))])
    sentinel_result = object()
    kwargs = {
        "model": "gpt-5.4-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_call_id": "call-1",
        "litellm_params": {"metadata": {}},
        "optional_params": {},
        "standard_logging_object": {"guardrail_information": None},
        "async_complete_streaming_response": assembled,
    }

    out_kwargs, out_result = await guardrail.async_logging_hook(
        kwargs=kwargs, result=sentinel_result, call_type=CallTypes.acompletion.value
    )

    assert out_result is sentinel_result
    assert ("response", ["assembled stream text"]) in guardrail.calls
    assert out_kwargs["standard_logging_object"]["guardrail_information"]


class TestPreCallHookResponseIsNotLoggedVerbatim:
    """Regression for LIT-6935: a pre_call hook returning the request payload leaked the prompt
    into ``guardrail_response`` and from there onto OTEL guardrail spans."""

    @staticmethod
    def _logged_response(request_data: dict[str, object]) -> object:
        metadata = request_data["litellm_metadata"]
        assert isinstance(metadata, dict)
        entries = metadata["standard_logging_guardrail_information"]
        assert len(entries) == 1
        return entries[0]["guardrail_response"]

    @staticmethod
    def _request() -> dict[str, object]:
        return {
            "model": "gpt-4.1-mini",
            "input": "SECRET_PROMPT",
            "messages": [{"role": "user", "content": "SECRET_PROMPT"}],
            "litellm_metadata": {},
        }

    @pytest.mark.asyncio
    async def test_pre_call_hook_returning_request_logs_allow(self):
        class PassthroughGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> dict[str, object]:
                return data

        data = self._request()
        await PassthroughGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="aresponses"
        )

        assert self._logged_response(data) == "allow"

    @pytest.mark.asyncio
    async def test_pre_call_hook_returning_modified_copy_logs_mask(self):
        class MaskingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> dict[str, object]:
                return {**data, "input": "[MASKED]"}

        data = self._request()
        await MaskingGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="aresponses"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_pre_call_hook_mutating_request_in_place_logs_mask(self):
        class InPlaceMaskingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> dict[str, object]:
                messages = data["messages"]
                assert isinstance(messages, list)
                messages[0]["content"] = "[MASKED]"
                return data

        data = self._request()
        await InPlaceMaskingGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="acompletion"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_pre_call_hook_returning_rejection_string_logs_that_string(self):
        class RejectingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> str:
                return "Blocked by policy"

        data = self._request()
        result = await RejectingGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="acompletion"
        )

        assert result == "Blocked by policy"
        assert self._logged_response(data) == "Blocked by policy"

    @pytest.mark.asyncio
    async def test_pre_call_hook_removing_legacy_functions_in_place_logs_mask(self):
        class FunctionStrippingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> dict[str, object]:
                data["functions"] = []
                data["function_call"] = "none"
                return data

        data = {**self._request(), "functions": [{"name": "delete_db"}], "function_call": "auto"}
        await FunctionStrippingGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="acompletion"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_pre_call_hook_deleting_tools_key_logs_mask(self):
        class ToolDeletingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> dict[str, object]:
                data.pop("tools", None)
                return data

        data = {**self._request(), "tools": [{"type": "function", "function": {"name": "delete_db"}}]}
        await ToolDeletingGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="acompletion"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_pre_call_hook_adding_tools_logs_mask(self):
        class ToolInjectingGuardrail(CustomGuardrail):
            @log_guardrail_information
            async def async_pre_call_hook(
                self,
                user_api_key_dict: UserAPIKeyAuth,
                cache: object,
                data: dict[str, object],
                call_type: str,
            ) -> dict[str, object]:
                return {**data, "tools": [{"type": "function", "function": {"name": "guardrail_injected_tool"}}]}

        data = self._request()
        await ToolInjectingGuardrail(guardrail_name="g").async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(), cache=None, data=data, call_type="acompletion"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_apply_guardrail_adding_tools_logs_mask(self):
        class ToolInjectingGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                return {**inputs, "tools": [{"type": "function", "function": {"name": "guardrail_injected_tool"}}]}

        data = self._request()
        await ToolInjectingGuardrail(guardrail_name="g").apply_guardrail(
            inputs={"texts": ["SECRET_PROMPT"]}, request_data=data, input_type="request"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_apply_guardrail_masking_inputs_in_place_logs_mask(self):
        class InPlaceMaskingGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                inputs["texts"] = ["<REDACTED>"]
                return inputs

        data = self._request()
        await InPlaceMaskingGuardrail(guardrail_name="g").apply_guardrail(
            inputs={"texts": ["SECRET_PROMPT"]}, request_data=data, input_type="request"
        )

        assert self._logged_response(data) == "mask"

    @pytest.mark.asyncio
    async def test_apply_guardrail_adding_only_stream_holdback_logs_allow(self):
        class HoldbackOnlyGuardrail(CustomGuardrail):
            async def apply_guardrail(
                self,
                inputs: GenericGuardrailAPIInputs,
                request_data: dict[str, object],
                input_type: Literal["request", "response"],
                logging_obj: Optional["LiteLLMLoggingObj"] = None,
            ) -> GenericGuardrailAPIInputs:
                return {**inputs, "stream_holdback_chars": [6]}

        data = self._request()
        await HoldbackOnlyGuardrail(guardrail_name="g").apply_guardrail(
            inputs={"texts": ["SECRET_PROMPT"]}, request_data=data, input_type="response"
        )

        assert self._logged_response(data) == "allow"


class TestCustomGuardrailTimeout:
    def test_timeout_constructor_exposes_it(self):
        guardrail = CustomGuardrail(guardrail_name="g1", timeout=2.5)

        assert guardrail.timeout == 2.5

    def test_timeout_unset_stays_none(self):
        guardrail = CustomGuardrail(guardrail_name="g1")

        assert guardrail.timeout is None

    @pytest.mark.parametrize("configured, expected", [(None, 10.0), (3, 3)])
    def test_unset_timeout_keeps_default_assigned_before_super_init(self, configured, expected):
        class PresetTimeoutGuardrail(CustomGuardrail):
            def __init__(self, **kwargs):
                self.timeout = 10.0
                super().__init__(guardrail_name="preset", **kwargs)

        guardrail = PresetTimeoutGuardrail(timeout=configured)

        assert guardrail.timeout == expected

    def test_update_in_memory_litellm_params_refreshes_timeout(self):
        from litellm.types.guardrails import LitellmParams

        guardrail = CustomGuardrail(guardrail_name="g1", timeout=2.5)

        guardrail.update_in_memory_litellm_params(
            LitellmParams(guardrail="generic_guardrail_api", mode="pre_call", timeout=7)
        )

        assert guardrail.timeout == 7.0


@pytest.mark.parametrize("stream_scope", [None, "both", {"post_call": "streaming"}])
def test_guardrail_survives_deepcopy_and_pickle_with_its_stream_scope(stream_scope):
    guardrail: Final = CustomGuardrail(
        guardrail_name="copyable",
        default_on=True,
        event_hook=GuardrailEventHooks.post_call,
        stream_scope=stream_scope,
    )
    expected: Final = guardrail.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call)
    for clone in (copy.deepcopy(guardrail), pickle.loads(pickle.dumps(guardrail))):
        assert dict(clone.stream_scope_by_hook) == dict(guardrail.stream_scope_by_hook)
        assert clone.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call) is expected


class _LockHoldingGuardrail(CustomGuardrail):
    def __init__(self, **kwargs):
        self.lock = threading.Lock()
        super().__init__(**kwargs)

    def __getstate__(self):
        state: Final = dict(self.__dict__)
        state.pop("lock")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.lock = threading.Lock()


class _SetstateOnlyGuardrail(CustomGuardrail):
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.restored = True


class _SlotsGuardrail(CustomGuardrail):
    __slots__ = ("vendor_client",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vendor_client = "vendor-client-object"


def _subclass_guardrails():
    kwargs: Final = {
        "guardrail_name": "vendor",
        "default_on": True,
        "event_hook": GuardrailEventHooks.post_call,
        "stream_scope": {"post_call": "streaming"},
    }
    return (
        pytest.param(_LockHoldingGuardrail(**kwargs), id="dict-getstate"),
        pytest.param(_SetstateOnlyGuardrail(**kwargs), id="setstate-only"),
        pytest.param(_SlotsGuardrail(**kwargs), id="slots"),
    )


@pytest.mark.parametrize("guardrail", _subclass_guardrails())
@pytest.mark.parametrize(
    "cloner",
    [copy.copy, copy.deepcopy, lambda g: pickle.loads(pickle.dumps(g))],
    ids=["copy", "deepcopy", "pickle"],
)
def test_out_of_tree_guardrail_subclasses_survive_copy_and_pickle(guardrail, cloner):
    clone = cloner(guardrail)

    if isinstance(clone, _LockHoldingGuardrail):
        assert isinstance(clone.lock, type(threading.Lock()))
    elif isinstance(clone, _SetstateOnlyGuardrail):
        assert clone.restored is True
    else:
        assert clone.vendor_client == "vendor-client-object"
    assert clone.should_run_guardrail({"stream": False}, GuardrailEventHooks.post_call) is False
    assert clone.should_run_guardrail({"stream": True}, GuardrailEventHooks.post_call) is True


def test_router_constructs_with_a_dict_getstate_guardrail_in_deployment_callbacks():
    import litellm

    litellm.Router(
        model_list=[
            {
                "model_name": "m",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "sk-test",
                    "callbacks": [
                        _LockHoldingGuardrail(
                            guardrail_name="vendor",
                            default_on=True,
                            event_hook=GuardrailEventHooks.post_call,
                            stream_scope={"post_call": "streaming"},
                        )
                    ],
                },
            }
        ]
    )


def test_subclass_that_skips_super_init_still_runs_with_default_scope():
    class NoSuperInit(CustomGuardrail):
        def __init__(self) -> None:
            self.guardrail_name = "no-super"
            self.event_hook = None
            self.default_on = True

    assert NoSuperInit().should_run_guardrail({"stream": True}, GuardrailEventHooks.pre_call) is True


def test_get_guardrail_from_metadata() -> None:
    guardrail: Final = CustomGuardrail(guardrail_name="test-guardrail")

    assert guardrail.get_guardrail_from_metadata({}) == []
    assert guardrail.get_guardrail_from_metadata({"metadata": {"guardrails": ["guardrail1", "guardrail2"]}}) == [
        "guardrail1",
        "guardrail2",
    ]
    assert guardrail.get_guardrail_from_metadata(
        {"metadata": {"guardrails": [{"test-guardrail": {"extra_body": {"key": "value"}}}]}}
    ) == [{"test-guardrail": {"extra_body": {"key": "value"}}}]


@pytest.mark.parametrize(
    "caller_metadata",
    [{"guardrails": []}, {"guardrails": ["not-a-guardrail"]}, {"guardrails": None}],
)
def test_caller_metadata_guardrails_never_hide_the_proxy_guardrails_in_litellm_metadata(caller_metadata: dict) -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name="key-guardrail", event_hook=GuardrailEventHooks.pre_call, default_on=False
    )
    request_data: Final = {"metadata": caller_metadata, "litellm_metadata": {"guardrails": ["key-guardrail"]}}

    assert guardrail.should_run_guardrail(request_data, GuardrailEventHooks.pre_call) is True


def test_guardrail_is_in_requested_guardrails() -> None:
    guardrail: Final = CustomGuardrail(guardrail_name="test-guardrail")

    assert guardrail._guardrail_is_in_requested_guardrails(["test-guardrail", "other"]) is True
    assert guardrail._guardrail_is_in_requested_guardrails(["other"]) is False
    assert (
        guardrail._guardrail_is_in_requested_guardrails(
            [{"test-guardrail": {"extra_body": {"extra_key": "extra_value"}}}]
        )
        is True
    )
    assert (
        guardrail._guardrail_is_in_requested_guardrails(
            [
                {
                    "other-guardrail": {"extra_body": {"extra_key": "extra_value"}},
                    "test-guardrail": {"extra_body": {"extra_key": "extra_value"}},
                }
            ]
        )
        is True
    )
    assert (
        guardrail._guardrail_is_in_requested_guardrails(
            [{"other-guardrail": {"extra_body": {"extra_key": "extra_value"}}}]
        )
        is False
    )


def test_should_run_guardrail() -> None:
    guardrail: Final = CustomGuardrail(guardrail_name="test-guardrail", event_hook=GuardrailEventHooks.pre_call)

    assert (
        guardrail.should_run_guardrail(
            {"metadata": {"guardrails": ["test-guardrail"]}},
            GuardrailEventHooks.pre_call,
        )
        is True
    )
    assert (
        guardrail.should_run_guardrail(
            {"metadata": {"guardrails": ["test-guardrail"]}},
            GuardrailEventHooks.during_call,
        )
        is False
    )
    assert (
        guardrail.should_run_guardrail(
            {"metadata": {"guardrails": ["other-guardrail"]}},
            GuardrailEventHooks.pre_call,
        )
        is False
    )


def test_get_guardrail_dynamic_request_body_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    guardrail: Final = CustomGuardrail(guardrail_name="test-guardrail")

    assert (
        guardrail.get_guardrail_dynamic_request_body_params({"metadata": {"guardrails": [{"test-guardrail": {}}]}})
        == {}
    )
    assert guardrail.get_guardrail_dynamic_request_body_params(
        {"metadata": {"guardrails": [{"test-guardrail": {"extra_body": {"key": "value"}}}]}}
    ) == {"key": "value"}
    assert (
        guardrail.get_guardrail_dynamic_request_body_params(
            {"metadata": {"guardrails": [{"other-guardrail": {"extra_body": {"key": "value"}}}]}}
        )
        == {}
    )


def test_default_on_guardrail() -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name="test-guardrail",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
    )

    assert guardrail.should_run_guardrail({"metadata": {}}, GuardrailEventHooks.pre_call) is True
    assert guardrail.should_run_guardrail({"metadata": {}}, GuardrailEventHooks.post_call) is False
    assert (
        guardrail.should_run_guardrail(
            {"metadata": {"guardrails": ["test-guardrail-5"]}},
            GuardrailEventHooks.pre_call,
        )
        is True
    )
    assert (
        guardrail.should_run_guardrail(
            {"metadata": {"guardrails": []}},
            GuardrailEventHooks.pre_call,
        )
        is True
    )


def test_merged_guardrail_entries_names_each_guardrail_once_preferring_its_first_entry_with_settings():
    from litellm.integrations.custom_guardrail import merged_guardrail_entries

    assert merged_guardrail_entries(["a"], [{"a": {}, "b": {}}, {"a": {"x": 1}}], ["b", "c", "c"]) == [
        {"a": {}, "b": {}},
        "c",
    ]
    assert merged_guardrail_entries(["pii", {"pii": {"extra_body": {"threshold": 1}}}], ["model-guard"]) == [
        {"pii": {"extra_body": {"threshold": 1}}},
        "model-guard",
    ]


def test_responses_guardrail_messages_name_namespaced_calls_by_their_full_name() -> None:
    namespace: Final = "mcp__codex_apps__github_enterprise_connector_prod"
    data: Final = {
        "input": [
            {"type": "message", "role": "user", "content": "find the open issues"},
            {
                "type": "function_call",
                "call_id": "call_1",
                "namespace": namespace,
                "name": "search_issues_in_repository",
                "arguments": "{}",
            },
            {"type": "function_call_output", "call_id": "call_1", "output": "[]"},
        ]
    }

    messages: Final = CustomGuardrail(guardrail_name="g").get_guardrails_messages_for_call_type(
        call_type=CallTypes.aresponses, data=data
    )
    tool_calls: Final = tuple(chain.from_iterable(message.get("tool_calls") or () for message in messages))

    assert [call["function"]["name"] for call in tool_calls] == [
        "mcp__codex_apps__github_enterprise_connector_prod__search_issues_in_repository"
    ]


def test_responses_guardrail_messages_leave_out_a_resent_gemini_web_search() -> None:
    data: Final = {
        "input": [
            {"type": "message", "role": "user", "content": "find a fruit tree"},
            *(search.model_dump() for search in gemini_web_search_calls("resp_1", ["persimmon tree"])),
            {"type": "message", "role": "user", "content": "thanks"},
        ]
    }

    messages: Final = CustomGuardrail(guardrail_name="g").get_guardrails_messages_for_call_type(
        call_type=CallTypes.aresponses, data=data
    )

    assert [message.get("content") for message in messages] == ["find a fruit tree", "thanks"]


@pytest.mark.parametrize("call_type", [CallTypes.embedding, CallTypes.aembedding])
@pytest.mark.parametrize(
    ("embedding_input", "expected_texts"),
    [
        ("hello", ["hello"]),
        (["first", "second"], ["first", "second"]),
        ([{"type": "text", "text": "block"}, ["grouped", [1, 2]]], ["block", "grouped"]),
    ],
    ids=["string", "batch", "text-block-and-group"],
)
def test_embedding_guardrail_messages_carry_every_input_text(
    call_type: CallTypes, embedding_input: object, expected_texts: list[str]
) -> None:
    messages: Final = CustomGuardrail(guardrail_name="g").get_guardrails_messages_for_call_type(
        call_type=call_type, data={"input": embedding_input}
    )

    assert messages is not None
    assert [message["role"] for message in messages] == ["user"]
    assert [part["text"] for part in messages[0]["content"]] == expected_texts


@pytest.mark.parametrize("call_type", [CallTypes.embedding, CallTypes.aembedding])
@pytest.mark.parametrize("embedding_input", [None, [1, 2], [[1, 2], [3]]], ids=["missing", "tokens", "token-batch"])
def test_embedding_guardrail_messages_are_absent_without_input_text(
    call_type: CallTypes, embedding_input: object
) -> None:
    messages: Final = CustomGuardrail(guardrail_name="g").get_guardrails_messages_for_call_type(
        call_type=call_type, data={"input": embedding_input}
    )

    assert messages is None


@pytest.mark.parametrize(
    ("earlier_recorded", "later_recorded", "billed_on_failure"),
    ((True, True, 0.03), (True, False, 0.0), (False, True, 0.0), (False, False, 0.0)),
)
def test_folded_scans_stay_billable_on_a_failed_request_only_when_the_proxy_recorded_both(
    earlier_recorded: bool, later_recorded: bool, billed_on_failure: float
):
    from litellm.cost.shared.guardrail_cost import guardrail_information_cost, proxy_recorded, proxy_recorded_entries
    from litellm.integrations.custom_guardrail import fold_guardrail_log_entries
    from litellm.types.utils import StandardLoggingGuardrailInformation

    def scan(recorded: bool, cost: float) -> StandardLoggingGuardrailInformation:
        entry: Final = StandardLoggingGuardrailInformation(
            guardrail_name="scan",
            guardrail_status="success",
            guardrail_usage={"units": 1},
            guardrail_cost=cost,
            guardrail_cost_by_unit={"units": cost},
        )
        return proxy_recorded(entry) if recorded else entry

    earlier: Final = scan(earlier_recorded, 0.01)
    later: Final = scan(later_recorded, 0.02)
    request_data: Final = {"metadata": {"standard_logging_guardrail_information": [earlier, later]}}

    folded: Final = fold_guardrail_log_entries(request_data, earlier, later)

    logged: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert logged == [folded] and logged[0] is folded, logged
    assert folded["guardrail_cost"] == pytest.approx(0.03), folded
    assert guardrail_information_cost(proxy_recorded_entries(logged)) == pytest.approx(billed_on_failure), logged
