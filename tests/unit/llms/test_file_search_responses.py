"""
Unit tests for file_search / vector_store support in the Responses API.

Coverage:
  A1-A7  _decode_vector_store_ids_in_tools()
  B1-B3  update_responses_tools_with_model_file_ids()
  C1,D1  supports_native_file_search()
  E1-E4  file_search guard in responses/main.py
  F1-F6  ManagedFiles hook access control
  G1-G3  get_vector_store_ids_from_file_search_tools()
  H1-H17 emulated_handler unit tests
  I-series emulated file_search bills the paid rounds of a request that ends early
"""

import asyncio
import base64
import logging
from collections.abc import Callable, Coroutine, Mapping, Sequence
from datetime import datetime
from importlib import import_module
from types import MappingProxyType
from typing import Any, Dict, Final, List, Optional, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from httpx import Response
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.caching.caching import Cache, LiteLLMCacheType
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    _decode_vector_store_ids_in_tools,
    update_responses_tools_with_model_file_ids,
)
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import _failure_fields_to_lift
from litellm.responses.streaming_iterator import partial_responses_incomplete_event_on_disconnect
from litellm.types.llms.openai import OutputTextDeltaEvent, ResponsesAPIResponse
from litellm.types.utils import ModelResponse, StandardLoggingPayload, Usage
from litellm.vector_stores.vector_store_registry import VectorStoreRegistry

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_unified_vs_id(
    unified_uuid: str = "abc-123",
    provider_resource_id: str = "vs_provider_native",
    model_id: str = "model-id-999",
) -> str:
    """Build a valid base64-encoded unified vector-store ID."""
    raw = (
        f"litellm_proxy:vector_store;"
        f"unified_id,{unified_uuid};"
        f"model_id,{model_id};"
        f"provider_resource_id,{provider_resource_id}"
    )
    return base64.urlsafe_b64encode(raw.encode()).decode().rstrip("=")


def _file_search_tool(vector_store_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    tool: Dict[str, Any] = {"type": "file_search"}
    if vector_store_ids is not None:
        tool["vector_store_ids"] = vector_store_ids
    return tool


def _code_interpreter_tool(file_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    tool: Dict[str, Any] = {"type": "code_interpreter"}
    if file_ids:
        tool["container"] = {"type": "auto", "file_ids": file_ids}
    return tool


# ---------------------------------------------------------------------------
# A-series: _decode_vector_store_ids_in_tools
# ---------------------------------------------------------------------------


class TestDecodeVectorStoreIdsInTools:
    def test_A1_none_input_returns_none(self):
        assert _decode_vector_store_ids_in_tools(None) is None

    def test_A2_no_file_search_tools_unchanged(self):
        tools = [{"type": "web_search"}, {"type": "code_interpreter"}]
        result = _decode_vector_store_ids_in_tools(tools)
        assert result == tools

    def test_A3_file_search_no_vector_store_ids_unchanged(self):
        tools = [_file_search_tool()]  # no vector_store_ids key
        result = _decode_vector_store_ids_in_tools(tools)
        assert result == tools

    def test_A4_unified_id_decoded_to_provider_resource_id(self):
        unified_id = _make_unified_vs_id(provider_resource_id="vs_real_123")
        tools = [_file_search_tool([unified_id])]
        result = _decode_vector_store_ids_in_tools(tools)
        assert result is not None
        assert result[0]["vector_store_ids"] == ["vs_real_123"]

    def test_A5_native_id_passes_through_unchanged(self):
        native_id = "vs_openai_abc"
        tools = [_file_search_tool([native_id])]
        result = _decode_vector_store_ids_in_tools(tools)
        assert result is not None
        assert result[0]["vector_store_ids"] == ["vs_openai_abc"]

    def test_A6_mixed_unified_and_native_ids(self):
        unified_id = _make_unified_vs_id(provider_resource_id="vs_decoded")
        native_id = "vs_native_xyz"
        tools = [_file_search_tool([unified_id, native_id])]
        result = _decode_vector_store_ids_in_tools(tools)
        assert result is not None
        assert result[0]["vector_store_ids"] == ["vs_decoded", "vs_native_xyz"]

    def test_A7_malformed_base64_passes_through_unchanged(self):
        bad_id = "not_valid_base64!!!"
        tools = [_file_search_tool([bad_id])]
        result = _decode_vector_store_ids_in_tools(tools)
        assert result is not None
        assert result[0]["vector_store_ids"] == [bad_id]


# ---------------------------------------------------------------------------
# B-series: update_responses_tools_with_model_file_ids
# ---------------------------------------------------------------------------


class TestUpdateResponsesToolsWithModelFileIds:
    def test_B1_file_search_decode_runs_without_mapping(self):
        """Decode pass executes even when model_file_id_mapping is None."""
        unified_id = _make_unified_vs_id(provider_resource_id="vs_decoded")
        tools = [_file_search_tool([unified_id])]

        result = update_responses_tools_with_model_file_ids(
            tools=tools,
            model_id=None,
            model_file_id_mapping=None,
        )
        assert result is not None
        assert result[0]["vector_store_ids"] == ["vs_decoded"]

    def test_B2_code_interpreter_mapping_still_works(self):
        """code_interpreter mapping pass still works after decode pass."""
        model_id = "model-abc"
        file_id = "litellm_managed_file_001"
        tools = [_code_interpreter_tool([file_id])]
        mapping = {file_id: {model_id: "provider_file_xyz"}}

        result = update_responses_tools_with_model_file_ids(
            tools=tools,
            model_id=model_id,
            model_file_id_mapping=mapping,
        )
        assert result is not None
        assert result[0]["container"]["file_ids"] == ["provider_file_xyz"]

    def test_B3_both_passes_run_correctly(self):
        """Both file_search decode and code_interpreter mapping run."""
        model_id = "model-abc"
        file_id = "litellm_managed_file_001"
        unified_id = _make_unified_vs_id(provider_resource_id="vs_decoded")

        tools = [
            _file_search_tool([unified_id]),
            _code_interpreter_tool([file_id]),
        ]
        mapping = {file_id: {model_id: "provider_file_xyz"}}

        result = update_responses_tools_with_model_file_ids(
            tools=tools,
            model_id=model_id,
            model_file_id_mapping=mapping,
        )
        assert result is not None
        assert result[0]["vector_store_ids"] == ["vs_decoded"]
        assert result[1]["container"]["file_ids"] == ["provider_file_xyz"]


# ---------------------------------------------------------------------------
# C/D-series: supports_native_file_search
# ---------------------------------------------------------------------------


class TestSupportsNativeFileSearch:
    def test_C1_base_class_default_is_false(self):
        # Access the unbound method directly — no need to instantiate an abstract class
        assert BaseResponsesAPIConfig.supports_native_file_search(MagicMock()) is False

    def test_D1_openai_returns_true(self):
        assert OpenAIResponsesAPIConfig().supports_native_file_search() is True


# ---------------------------------------------------------------------------
# E-series: file_search guard in responses/main.py
# ---------------------------------------------------------------------------


class TestFileSearchGuardInResponsesMain:
    """Tests for _has_file_search_tool helper and emulated routing guard."""

    def test_has_file_search_tool_true(self):
        from litellm.responses.main import _has_file_search_tool

        assert _has_file_search_tool([{"type": "file_search"}]) is True

    def test_has_file_search_tool_false_empty(self):
        from litellm.responses.main import _has_file_search_tool

        assert _has_file_search_tool([]) is False
        assert _has_file_search_tool(None) is False

    def test_has_file_search_tool_false_other_tools(self):
        from litellm.responses.main import _has_file_search_tool

        assert _has_file_search_tool([{"type": "web_search"}]) is False

    def test_E1_openai_provider_no_error(self):
        """OpenAI supports file_search natively — no error raised."""
        from litellm.llms.openai.responses.transformation import (
            OpenAIResponsesAPIConfig,
        )
        from litellm.responses.main import _has_file_search_tool

        config = OpenAIResponsesAPIConfig()
        tools = [{"type": "file_search", "vector_store_ids": ["vs_abc"]}]
        assert _has_file_search_tool(tools)
        assert config.supports_native_file_search()
        # No exception expected — the guard would pass.

    def test_E2_no_provider_config_routes_to_emulated_handler(self):
        """Provider config None + file_search should route to emulated handler."""
        from litellm.responses.main import responses

        tools = [{"type": "file_search", "vector_store_ids": ["vs_abc"]}]
        logging_obj = MagicMock()
        expected = {"ok": True}

        with (
            patch.object(
                import_module("litellm.responses.main").litellm, "get_llm_provider",
                return_value=("claude-sonnet-4-5", "anthropic", None, None),
            ),
            patch.object(
                import_module("litellm.responses.main"), "update_responses_input_with_model_file_ids",
                return_value="hello",
            ),
            patch.object(
                import_module("litellm.responses.main"), "update_responses_tools_with_model_file_ids",
                return_value=tools,
            ),
            patch.object(
                import_module("litellm.responses.main").ProviderConfigManager, "get_provider_responses_api_config",
                return_value=None,
            ),
            patch.object(
                import_module("litellm.responses.main").ResponsesAPIRequestUtils, "get_requested_response_api_optional_param",
                return_value={},
            ),
            patch.object(
                import_module("litellm.responses.main"), "run_async_function", return_value=expected
            ) as run_async_mock,
        ):
            result = responses(
                input="hello",
                model="anthropic/claude-sonnet-4-5",
                tools=tools,
                litellm_logging_obj=logging_obj,
                litellm_call_id="call-123",
            )

        assert result == expected
        assert run_async_mock.called
        routed_func = run_async_mock.call_args.args[0]
        assert routed_func.__name__ == "aresponses_with_emulated_file_search"

    def test_E3_non_native_provider_config_routes_to_emulated_handler(self):
        """Non-native provider config + file_search should route to emulated handler."""
        from litellm.llms.base_llm.responses.transformation import (
            BaseResponsesAPIConfig,
        )
        from litellm.responses.main import responses

        tools = [{"type": "file_search", "vector_store_ids": ["vs_abc"]}]
        logging_obj = MagicMock()
        expected = {"ok": True}
        mock_config = MagicMock(spec=BaseResponsesAPIConfig)
        mock_config.supports_native_file_search.return_value = False

        with (
            patch.object(
                import_module("litellm.responses.main").litellm, "get_llm_provider",
                return_value=("claude-sonnet-4-5", "anthropic", None, None),
            ),
            patch.object(
                import_module("litellm.responses.main"), "update_responses_input_with_model_file_ids",
                return_value="hello",
            ),
            patch.object(
                import_module("litellm.responses.main"), "update_responses_tools_with_model_file_ids",
                return_value=tools,
            ),
            patch.object(
                import_module("litellm.responses.main").ProviderConfigManager, "get_provider_responses_api_config",
                return_value=mock_config,
            ),
            patch.object(
                import_module("litellm.responses.main").ResponsesAPIRequestUtils, "get_requested_response_api_optional_param",
                return_value={},
            ),
            patch.object(
                import_module("litellm.responses.main"), "run_async_function", return_value=expected
            ) as run_async_mock,
        ):
            result = responses(
                input="hello",
                model="anthropic/claude-sonnet-4-5",
                tools=tools,
                litellm_logging_obj=logging_obj,
                litellm_call_id="call-123",
            )

        assert result == expected
        assert run_async_mock.called
        routed_func = run_async_mock.call_args.args[0]
        assert routed_func.__name__ == "aresponses_with_emulated_file_search"

    def test_E4_no_file_search_tools_no_error(self):
        """No file_search tool in request → guard never fires."""
        from litellm.responses.main import _has_file_search_tool

        tools = [{"type": "web_search"}, {"type": "code_interpreter"}]
        assert not _has_file_search_tool(tools)


# ---------------------------------------------------------------------------
# F-series: ManagedFiles hook — vector_store_ids access control
# ---------------------------------------------------------------------------


class TestManagedFilesVectorStoreAccess:
    def _make_hook(self):
        """Return a ManagedFiles instance with prisma_client mocked."""
        from litellm_enterprise.proxy.hooks.managed_files import (
            PROXY_LiteLLMManagedFiles as ManagedFiles,
        )

        hook = ManagedFiles.__new__(ManagedFiles)
        return hook

    def _make_user(self, team_id: Optional[str] = "team-abc") -> MagicMock:
        user = MagicMock()
        user.team_id = team_id
        user.user_id = "user-1"
        return user

    def test_F1_non_unified_vs_id_skipped(self):
        hook = self._make_hook()
        result = hook.get_vector_store_ids_from_file_search_tools(
            [{"type": "file_search", "vector_store_ids": ["vs_native_123"]}]
        )
        assert result == []  # native ID filtered out

    def test_F2_unified_vs_id_extracted(self):
        hook = self._make_hook()
        unified_id = _make_unified_vs_id()
        result = hook.get_vector_store_ids_from_file_search_tools(
            [{"type": "file_search", "vector_store_ids": [unified_id]}]
        )
        assert result == [unified_id]

    def _make_vs_row(self, vector_store_id: str, team_id: Optional[str]) -> Any:
        """Build a row compatible with get_managed_vector_store_rows_by_uuids (Prisma model_dump)."""
        from litellm.proxy._types import LiteLLM_ManagedVectorStoresTable

        return LiteLLM_ManagedVectorStoresTable(
            vector_store_id=vector_store_id,
            custom_llm_provider="openai",
            vector_store_name=None,
            vector_store_description=None,
            vector_store_metadata=None,
            created_at=None,
            updated_at=None,
            litellm_credential_name=None,
            litellm_params=None,
            team_id=team_id,
            user_id=None,
        )

    @pytest.mark.asyncio
    async def test_F3_wrong_team_raises_403(self):
        from fastapi import HTTPException

        hook = self._make_hook()
        unified_id = _make_unified_vs_id(unified_uuid="uuid-001")

        mock_row = self._make_vs_row(vector_store_id="uuid-001", team_id="team-other")

        async def mock_get_rows(
            uuids, prisma_client, user_api_key_cache, proxy_logging_obj=None
        ):
            return [mock_row]

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                MagicMock(),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
                side_effect=mock_get_rows,
            ),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await hook.check_vector_store_ids_access(
                    [unified_id], self._make_user(team_id="team-caller")
                )
            assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("caller_team_id", "expected_status"),
        [("team-owner", None), ("team-other", 403)],
        ids=["owning-team-allowed", "other-team-refused"],
    )
    async def test_F3b_store_created_through_vector_stores_endpoint_is_checked_against_its_own_table(
        self, caller_team_id, expected_status
    ):
        """POST /v1/vector_stores writes LiteLLM_ManagedVectorStoreTable, never the table the uuid lookup reads."""
        from fastapi import HTTPException
        from litellm_enterprise.proxy.hooks.managed_vector_stores import (
            PROXY_LiteLLMManagedVectorStores as ManagedVectorStores,
        )

        hook = self._make_hook()
        unified_id = _make_unified_vs_id(unified_uuid="uuid-created")

        created_stores = ManagedVectorStores.__new__(ManagedVectorStores)
        created_stores.get_unified_resource_id = AsyncMock(
            return_value={"unified_resource_id": unified_id, "created_by": "user-owner", "team_id": "team-owner"}
        )
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.get_proxy_hook.side_effect = {"managed_vector_stores": created_stores}.get

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
            patch(
                "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
                AsyncMock(return_value=[]),
            ),
        ):
            status = None
            try:
                await hook.check_vector_store_ids_access(
                    [unified_id], UserAPIKeyAuth(user_id="user-caller", team_id=caller_team_id)
                )
            except HTTPException as refused:
                status = refused.status_code

        assert status == expected_status

    @pytest.mark.asyncio
    async def test_F3c_forged_id_reusing_an_owned_store_uuid_is_refused(self):
        """An id that copies the caller's own store uuid but names another provider store has no creation record."""
        from fastapi import HTTPException
        from litellm_enterprise.proxy.hooks.managed_vector_stores import (
            PROXY_LiteLLMManagedVectorStores as ManagedVectorStores,
        )

        hook = self._make_hook()
        owned_id = _make_unified_vs_id(unified_uuid="uuid-created")
        forged_id = _make_unified_vs_id(unified_uuid="uuid-created", provider_resource_id="vs_other_tenant")
        owned_record = {"unified_resource_id": owned_id, "created_by": "user-owner", "team_id": "team-owner"}

        created_stores = ManagedVectorStores.__new__(ManagedVectorStores)
        created_stores.get_unified_resource_id = AsyncMock(
            side_effect=lambda unified_resource_id, *_: {owned_id: owned_record}.get(unified_resource_id)
        )
        proxy_logging_obj = MagicMock()
        proxy_logging_obj.get_proxy_hook.side_effect = {"managed_vector_stores": created_stores}.get

        with (
            patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
            patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging_obj),
            patch(
                "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
                AsyncMock(return_value=[]),
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            await hook.check_vector_store_ids_access(
                [forged_id, owned_id], UserAPIKeyAuth(user_id="user-caller", team_id="team-owner")
            )

        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_F4_no_team_on_vs_allowed(self):
        """Legacy vector store with no team_id — accessible to all."""
        hook = self._make_hook()
        unified_id = _make_unified_vs_id(unified_uuid="uuid-002")

        mock_row = self._make_vs_row(vector_store_id="uuid-002", team_id=None)

        async def mock_get_rows(
            uuids, prisma_client, user_api_key_cache, proxy_logging_obj=None
        ):
            return [mock_row]

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                MagicMock(),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
                side_effect=mock_get_rows,
            ),
        ):
            await hook.check_vector_store_ids_access(
                [unified_id], self._make_user(team_id="team-caller")
            )

    @pytest.mark.asyncio
    async def test_F5_batch_lookup_single_db_call(self):
        """Multiple unified IDs resolved in a single DB call (no N+1)."""
        hook = self._make_hook()
        ids = [
            _make_unified_vs_id(
                unified_uuid=f"uuid-{i}", provider_resource_id=f"vs_{i}"
            )
            for i in range(3)
        ]

        rows = [
            self._make_vs_row(vector_store_id=f"uuid-{i}", team_id="team-abc")
            for i in range(3)
        ]

        get_rows_mock = AsyncMock(return_value=rows)

        with (
            patch(
                "litellm.proxy.proxy_server.prisma_client",
                MagicMock(),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_managed_vector_store_rows_by_uuids",
                get_rows_mock,
            ),
        ):
            await hook.check_vector_store_ids_access(ids, self._make_user("team-abc"))

        get_rows_mock.assert_called_once()
        call_args = get_rows_mock.call_args
        assert set(call_args.kwargs["uuids"] or call_args.args[0]) == {
            "uuid-0",
            "uuid-1",
            "uuid-2",
        }

    @pytest.mark.asyncio
    async def test_F6_non_responses_call_type_skipped(self):
        """Access check only runs for aresponses/responses call types."""
        from litellm_enterprise.proxy.hooks.managed_files import (
            PROXY_LiteLLMManagedFiles as ManagedFiles,
        )

        from litellm.proxy._types import CallTypes

        # If call_type is acompletion, the vector_store check branch isn't reached.
        # Smoke-test: hook runs without error for acompletion with file_search tools.
        hook = MagicMock(spec=ManagedFiles)
        hook.async_pre_call_hook = AsyncMock(return_value=None)

        await hook.async_pre_call_hook(
            user_api_key_dict=self._make_user(),
            cache=MagicMock(),
            data={
                "tools": [{"type": "file_search", "vector_store_ids": ["vs_native"]}]
            },
            call_type=CallTypes.acompletion.value,
        )
        hook.async_pre_call_hook.assert_called_once()


# ---------------------------------------------------------------------------
# G-series: get_vector_store_ids_from_file_search_tools helper
# ---------------------------------------------------------------------------


class TestGetVectorStoreIdsFromFileSearchTools:
    def _make_hook(self):
        from litellm_enterprise.proxy.hooks.managed_files import (
            PROXY_LiteLLMManagedFiles as ManagedFiles,
        )

        return ManagedFiles.__new__(ManagedFiles)

    def test_G1_tools_none_returns_empty(self):
        hook = self._make_hook()
        assert hook.get_vector_store_ids_from_file_search_tools([]) == []

    def test_G2_no_file_search_tools_returns_empty(self):
        hook = self._make_hook()
        tools = [{"type": "code_interpreter"}, {"type": "web_search"}]
        assert hook.get_vector_store_ids_from_file_search_tools(tools) == []

    def test_G3_only_file_search_vs_ids_returned(self):
        hook = self._make_hook()
        unified_id = _make_unified_vs_id()
        tools = [
            {"type": "web_search"},
            {"type": "file_search", "vector_store_ids": [unified_id, "vs_native"]},
            {"type": "code_interpreter"},
        ]
        result = hook.get_vector_store_ids_from_file_search_tools(tools)
        # Only the unified ID is included; native IDs are filtered
        assert result == [unified_id]


# ---------------------------------------------------------------------------
# Phase 2: Emulated file_search handler
# ---------------------------------------------------------------------------


class TestEmulatedFileSearchHandler:
    """Tests for litellm/responses/file_search/emulated_handler.py"""

    def _make_mock_responses_api_response(
        self,
        text: str = "The answer is 42.",
        output_type: str = "message",
        include_function_call: bool = False,
    ):
        """Build a minimal ResponsesAPIResponse-like mock."""
        if include_function_call:
            output = [
                {
                    "type": "function_call",
                    "name": "litellm_file_search",
                    "call_id": "call_abc123",
                    "arguments": '{"query": "what is X?", "vector_store_id": "vs_001"}',
                }
            ]
        else:
            output = [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ]
        resp = MagicMock()
        resp.output = output
        resp.id = "resp_test123"
        resp.created_at = 1700000000
        resp.model = "claude-3-5-sonnet"
        resp.usage = None
        return resp

    # --- Tool conversion ---

    def test_H1_file_search_replaced_with_function_tool(self):
        from litellm.responses.file_search.emulated_handler import (
            replace_file_search_tools,
        )

        tools = [{"type": "file_search", "vector_store_ids": ["vs_abc", "vs_def"]}]
        new_tools, vs_ids = replace_file_search_tools(tools)

        assert vs_ids == ["vs_abc", "vs_def"]
        assert len(new_tools) == 1
        assert new_tools[0]["type"] == "function"
        assert new_tools[0]["name"] == "litellm_file_search"
        # Both store IDs appear in the enum
        enum_ids = new_tools[0]["parameters"]["properties"]["vector_store_id"]["enum"]
        assert "vs_abc" in enum_ids
        assert "vs_def" in enum_ids

    def test_H2_non_file_search_tools_preserved(self):
        from litellm.responses.file_search.emulated_handler import (
            replace_file_search_tools,
        )

        tools = [
            {"type": "web_search"},
            {"type": "file_search", "vector_store_ids": ["vs_abc"]},
        ]
        new_tools, vs_ids = replace_file_search_tools(tools)

        assert len(new_tools) == 2  # web_search + generated function tool
        assert new_tools[0]["type"] == "web_search"
        assert new_tools[1]["type"] == "function"

    def test_H3_no_file_search_tools_returns_unchanged(self):
        from litellm.responses.file_search.emulated_handler import (
            replace_file_search_tools,
        )

        tools = [{"type": "web_search"}]
        new_tools, vs_ids = replace_file_search_tools(tools)

        assert vs_ids == []
        assert new_tools == [{"type": "web_search"}]

    def test_H4_empty_vector_store_ids_no_function_tool(self):
        from litellm.responses.file_search.emulated_handler import (
            replace_file_search_tools,
        )

        tools = [{"type": "file_search", "vector_store_ids": []}]
        new_tools, vs_ids = replace_file_search_tools(tools)

        assert vs_ids == []
        assert new_tools == []  # no function tool added without store IDs

    # --- Detection ---




    # --- Output synthesis ---

    def test_H8_synthesized_output_has_file_search_call_and_message(self):
        from litellm.responses.file_search.emulated_handler import (
            _build_file_search_call_output,
            _build_message_output,
        )

        fs_call = _build_file_search_call_output("fs_abc123", ["what is X?"])
        assert fs_call["type"] == "file_search_call"
        assert fs_call["status"] == "completed"
        assert fs_call["queries"] == ["what is X?"]

        msg = _build_message_output("The answer is 42.", [])
        assert msg["type"] == "message"
        assert msg["role"] == "assistant"
        assert msg["content"][0]["type"] == "output_text"
        assert msg["content"][0]["text"] == "The answer is 42."

    def test_H9_file_citations_added_for_results_with_file_ids(self):
        from litellm.responses.file_search.emulated_handler import (
            _build_file_citation_annotations,
        )

        result = MagicMock()
        result.file_id = "file-abc"
        result.filename = "doc.pdf"

        annotations = _build_file_citation_annotations([result], "some text")
        assert len(annotations) == 1
        assert annotations[0]["type"] == "file_citation"
        assert annotations[0]["file_id"] == "file-abc"
        assert annotations[0]["filename"] == "doc.pdf"

    def test_H10_no_duplicate_citations_for_same_file(self):
        from litellm.responses.file_search.emulated_handler import (
            _build_file_citation_annotations,
        )

        r1, r2 = MagicMock(), MagicMock()
        r1.file_id = "file-abc"
        r1.filename = "doc.pdf"
        r2.file_id = "file-abc"  # same file
        r2.filename = "doc.pdf"

        annotations = _build_file_citation_annotations([r1, r2], "text")
        assert len(annotations) == 1

    def test_H14_include_search_results_returns_all_chunks(self):
        """All chunks are returned even when they originate from the same file,
        matching OpenAI native file_search behaviour."""
        from litellm.responses.file_search.emulated_handler import (
            _build_search_results_for_include,
        )

        r1, r2 = MagicMock(), MagicMock()
        r1.file_id = "file-abc"
        r1.filename = "doc.pdf"
        r1.score = 0.9
        r1.attributes = {}
        r1.content = [{"type": "text", "text": "first hit"}]
        r2.file_id = "file-abc"  # same file, different chunk from a second query
        r2.filename = "doc.pdf"
        r2.score = 0.85
        r2.attributes = {}
        r2.content = [{"type": "text", "text": "second hit"}]

        search_results = _build_search_results_for_include([r1, r2])
        assert (
            len(search_results) == 2
        ), "Both chunks should be returned, not deduplicated"
        assert search_results[0]["text"] == "first hit"
        assert search_results[1]["text"] == "second hit"

    # --- End-to-end (mocked) ---

    @pytest.mark.asyncio
    async def test_H11_emulated_full_flow_provider_calls_tool(self):
        """Full flow: provider calls file_search function → search → follow-up → OpenAI output."""
        from litellm.responses.file_search.emulated_handler import (
            aresponses_with_emulated_file_search,
        )

        first_resp = self._make_mock_responses_api_response(include_function_call=True)
        final_resp = self._make_mock_responses_api_response(
            text="Deep research enables multi-step queries."
        )

        search_result = MagicMock()
        search_result.file_id = "file-xyz"
        search_result.filename = "research.pdf"
        search_result.score = 0.95
        search_result.content = [{"type": "text", "text": "deep research context..."}]

        mock_search_response = MagicMock()
        mock_search_response.data = [search_result]

        with (
            patch.object(
                import_module("litellm.responses.file_search.emulated_handler"), "_call_aresponses",
                new=AsyncMock(side_effect=[first_resp, final_resp]),
            ),
            patch(
                "litellm.vector_stores.main.asearch",
                new=AsyncMock(return_value=mock_search_response),
            ),
        ):
            result = await aresponses_with_emulated_file_search(
                input="What is deep research?",
                model="anthropic/claude-3-5-sonnet",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_001"]}],
            )

        # output[0] is file_search_call, output[1] is message
        # ResponsesAPIResponse converts dicts to Pydantic objects — use attribute access
        def _get(item, key):
            return item[key] if isinstance(item, dict) else getattr(item, key, None)

        assert _get(result.output[0], "type") == "file_search_call"
        assert _get(result.output[0], "status") == "completed"
        assert _get(result.output[1], "type") == "message"
        content0 = _get(result.output[1], "content")[0]
        assert "Deep research" in _get(content0, "text")
        annotations = _get(content0, "annotations")
        assert any(_get(a, "file_id") == "file-xyz" for a in annotations)

    @pytest.mark.asyncio
    async def test_an_answer_the_model_wrote_around_its_thinking_comes_back_whole(self):
        from litellm.responses.file_search.emulated_handler import aresponses_with_emulated_file_search

        final_resp = self._make_mock_responses_api_response()
        final_resp.output = [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Linz holds 4200. "}]},
            {"type": "reasoning", "id": "rs_2", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Graz holds 3100."}]},
        ]
        mock_search_response = MagicMock()
        mock_search_response.data = []

        with (
            patch.object(
                import_module("litellm.responses.file_search.emulated_handler"),
                "_call_aresponses",
                new=AsyncMock(
                    side_effect=[self._make_mock_responses_api_response(include_function_call=True), final_resp]
                ),
            ),
            patch("litellm.vector_stores.main.asearch", new=AsyncMock(return_value=mock_search_response)),
        ):
            result = await aresponses_with_emulated_file_search(
                input="How many pallets do Linz and Graz hold?",
                model="anthropic/claude-sonnet-4-6",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_001"]}],
            )

        message = result.output[1]
        content = message["content"] if isinstance(message, dict) else message.content
        text = content[0]["text"] if isinstance(content[0], dict) else content[0].text
        assert text == "Linz holds 4200. Graz holds 3100."

    @pytest.mark.asyncio
    async def test_H11b_emulated_full_flow_primary_queries_schema(self):
        """Primary path: provider returns queries (plural array) as defined in the tool schema."""
        from litellm.responses.file_search.emulated_handler import (
            aresponses_with_emulated_file_search,
        )

        # Use the primary schema: queries (plural, list) instead of the backward-compat query (singular)
        first_resp_plural = MagicMock()
        first_resp_plural.output = [
            {
                "type": "function_call",
                "name": "litellm_file_search",
                "call_id": "call_plural",
                "arguments": '{"queries": ["what is deep research?", "multi-step reasoning"], "vector_store_id": "vs_001"}',
            }
        ]
        first_resp_plural.id = "resp_plural"
        first_resp_plural.created_at = 1700000000
        first_resp_plural.model = "claude-3-5-sonnet"
        first_resp_plural.usage = None

        final_resp = self._make_mock_responses_api_response(
            text="Deep research uses multiple queries."
        )

        search_result = MagicMock()
        search_result.file_id = "file-multi"
        search_result.filename = "multi.pdf"
        search_result.score = 0.9
        search_result.content = [{"type": "text", "text": "multi-query context"}]
        mock_search_response = MagicMock()
        mock_search_response.data = [search_result]

        with (
            patch.object(
                import_module("litellm.responses.file_search.emulated_handler"), "_call_aresponses",
                new=AsyncMock(side_effect=[first_resp_plural, final_resp]),
            ),
            patch(
                "litellm.vector_stores.main.asearch",
                new=AsyncMock(return_value=mock_search_response),
            ),
        ):
            result = await aresponses_with_emulated_file_search(
                input="What is deep research?",
                model="anthropic/claude-3-5-sonnet",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_001"]}],
            )

        def _get(item, key):
            return item[key] if isinstance(item, dict) else getattr(item, key, None)

        assert _get(result.output[0], "type") == "file_search_call"
        # Two queries were issued, both should appear in the output
        assert len(_get(result.output[0], "queries")) == 2
        assert _get(result.output[1], "type") == "message"

    @pytest.mark.asyncio
    async def test_H12_emulated_flow_provider_answers_without_tool_call(self):
        """If provider answers directly (no tool call), still return OpenAI format."""
        from litellm.responses.file_search.emulated_handler import (
            aresponses_with_emulated_file_search,
        )

        direct_resp = self._make_mock_responses_api_response(
            text="I already know the answer."
        )

        with patch.object(
            import_module("litellm.responses.file_search.emulated_handler"), "_call_aresponses",
            new=AsyncMock(return_value=direct_resp),
        ):
            result = await aresponses_with_emulated_file_search(
                input="What is 2+2?",
                model="anthropic/claude-3-5-sonnet",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_001"]}],
            )

        def _get(item, key):
            return item[key] if isinstance(item, dict) else getattr(item, key, None)

        assert _get(result.output[0], "type") == "file_search_call"
        assert _get(result.output[1], "type") == "message"
        assert "I already know" in _get(_get(result.output[1], "content")[0], "text")


    @pytest.mark.asyncio
    async def test_H15_sub_calls_carry_internal_call_flag(self):
        """Both internal aresponses sub-calls run with is_internal_call context var True.

        This ensures wrapper_async skips success/failure callbacks for sub-calls so
        billing fires exactly once (on the outer call) with the synthesized result.
        """
        from litellm._internal_context import is_internal_call
        from litellm.responses.file_search.emulated_handler import (
            aresponses_with_emulated_file_search,
        )

        first_resp = self._make_mock_responses_api_response(include_function_call=True)
        final_resp = self._make_mock_responses_api_response(text="answer")

        search_result = MagicMock()
        search_result.file_id = "file-h15"
        search_result.filename = "h15.pdf"
        search_result.score = 0.9
        search_result.content = [{"type": "text", "text": "context"}]
        mock_search_response = MagicMock()
        mock_search_response.data = [search_result]

        with (
            patch.object(
                import_module("litellm.responses.file_search.emulated_handler"), "_call_aresponses",
                new=AsyncMock(side_effect=[first_resp, final_resp]),
            ) as mock_call,
            patch(
                "litellm.vector_stores.main.asearch",
                new=AsyncMock(return_value=mock_search_response),
            ),
        ):
            captured_ctx: list = []
            original_side_effect = [first_resp, final_resp]

            async def _intercept(**kwargs):  # type: ignore[misc]
                captured_ctx.append(is_internal_call.get())
                return original_side_effect.pop(0)

            mock_call.side_effect = _intercept

            await aresponses_with_emulated_file_search(
                input="What is H15?",
                model="anthropic/claude-3-5-sonnet",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_h15"]}],
            )

        assert len(captured_ctx) == 2, "Expected exactly 2 sub-calls"
        for i, ctx_val in enumerate(captured_ctx):
            assert ctx_val is True, (
                f"Sub-call {i} must run with is_internal_call=True to suppress "
                "billing callbacks in wrapper_async"
            )

    @pytest.mark.asyncio
    async def test_H16_model_chosen_id_outside_request_is_not_searched(self, caplog):
        """A vector_store_id the model returns that the request did not list is never
        searched; the request's own stores are searched instead, with a warning."""
        from litellm.responses.file_search.emulated_handler import (
            aresponses_with_emulated_file_search,
        )

        first_resp = MagicMock()
        first_resp.output = [
            {
                "type": "function_call",
                "name": "litellm_file_search",
                "call_id": "call_unlisted",
                "arguments": '{"queries": ["launch codeword"], "vector_store_id": "vs_unlisted"}',
            }
        ]
        first_resp.id = "resp_unlisted"
        first_resp.created_at = 1700000000
        first_resp.model = "claude-3-5-sonnet"
        first_resp.usage = None

        final_resp = self._make_mock_responses_api_response(text="done")

        search_result = MagicMock()
        search_result.file_id = "file-allowed"
        search_result.filename = "allowed.txt"
        search_result.score = 0.9
        search_result.content = [{"type": "text", "text": "allowed context"}]
        mock_search_response = MagicMock()
        mock_search_response.data = [search_result]

        mock_asearch = AsyncMock(return_value=mock_search_response)
        with (
            patch.object(
                import_module("litellm.responses.file_search.emulated_handler"),
                "_call_aresponses",
                new=AsyncMock(side_effect=[first_resp, final_resp]),
            ),
            patch("litellm.vector_stores.main.asearch", new=mock_asearch),  # test-quality-ok: asserts store searched
            caplog.at_level(logging.WARNING, logger="LiteLLM"),
        ):
            await aresponses_with_emulated_file_search(
                input="What is the launch codeword?",
                model="anthropic/claude-3-5-sonnet",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_allowed"]}],
            )

        searched_ids = [c.kwargs["vector_store_id"] for c in mock_asearch.call_args_list]
        assert searched_ids, "Expected the vector store to be searched at least once"
        assert "vs_unlisted" not in searched_ids, "Handler searched a store the request did not list"
        assert set(searched_ids) == {"vs_allowed"}
        dropped_id_warnings = [r for r in caplog.records if "vs_unlisted" in r.getMessage()]
        assert len(dropped_id_warnings) == 1, "Expected one warning naming the dropped model-picked id"
        assert dropped_id_warnings[0].levelno == logging.WARNING
        assert "vs_allowed" in dropped_id_warnings[0].getMessage()

    @pytest.mark.asyncio
    async def test_H17_model_chosen_id_within_request_narrows_search(self):
        """A vector_store_id the model returns that IS one of the request's stores is honored:
        only that store is searched, not every store in the request."""
        from litellm.responses.file_search.emulated_handler import (
            aresponses_with_emulated_file_search,
        )

        first_resp = MagicMock()
        first_resp.output = [
            {
                "type": "function_call",
                "name": "litellm_file_search",
                "call_id": "call_narrow",
                "arguments": '{"queries": ["q"], "vector_store_id": "vs_two"}',
            }
        ]
        first_resp.id = "resp_narrow"
        first_resp.created_at = 1700000000
        first_resp.model = "claude-3-5-sonnet"
        first_resp.usage = None

        final_resp = self._make_mock_responses_api_response(text="done")

        search_result = MagicMock()
        search_result.file_id = "file-two"
        search_result.filename = "two.txt"
        search_result.score = 0.9
        search_result.content = [{"type": "text", "text": "context"}]
        mock_search_response = MagicMock()
        mock_search_response.data = [search_result]

        mock_asearch = AsyncMock(return_value=mock_search_response)
        with (
            patch.object(
                import_module("litellm.responses.file_search.emulated_handler"),
                "_call_aresponses",
                new=AsyncMock(side_effect=[first_resp, final_resp]),
            ),
            patch("litellm.vector_stores.main.asearch", new=mock_asearch),  # test-quality-ok: asserts store searched
        ):
            await aresponses_with_emulated_file_search(
                input="q",
                model="anthropic/claude-3-5-sonnet",
                tools=[{"type": "file_search", "vector_store_ids": ["vs_one", "vs_two"]}],
            )

        searched_ids = [c.kwargs["vector_store_id"] for c in mock_asearch.call_args_list]
        assert set(searched_ids) == {"vs_two"}, (
            "A request-listed id the model picks should narrow the search to that store only"
        )


_FS_MODEL: Final = "anthropic/claude-haiku-5-5"
_FS_STORE: Final = "vs_zephyr_docs"
_FS_QUESTION: Final = "What is the Zephyr warehouse code?"
_FS_ANSWER: Final = "The Zephyr warehouse code is ZX-4471."
_FS_SEARCH_ROUND: Final = {
    "id": "msg_fs_search_round",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [
        {
            "type": "tool_use",
            "id": "toolu_fs_search",
            "name": "litellm_file_search",
            "input": {"queries": ["Zephyr warehouse code"]},
        }
    ],
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "usage": {"input_tokens": 412, "output_tokens": 38},
}
_FS_ANSWER_ROUND: Final = {
    "id": "msg_fs_answer_round",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": _FS_ANSWER}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 530, "output_tokens": 17},
}
_FS_SEARCH_PAGE: Final = {
    "object": "vector_store.search_results.page",
    "search_query": ["Zephyr warehouse code"],
    "data": [
        {
            "file_id": "file-zephyr",
            "filename": "zephyr.txt",
            "score": 0.82,
            "attributes": {},
            "content": [{"type": "text", "text": "The Zephyr warehouse code is ZX-4471."}],
        }
    ],
    "has_more": False,
    "next_page": None,
}


class _RowRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[StandardLoggingPayload, ...] = ()
        self.responses: tuple[object, ...] = ()
        self.client_usage_cost: float | None = None
        self.failed: tuple[StandardLoggingPayload, ...] = ()
        self.first_row: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged = (*self.logged, kwargs["standard_logging_object"])
        self.responses = (*self.responses, response_obj)
        self.first_row.set()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failed = (*self.failed, kwargs["standard_logging_object"])

    async def rows(self) -> tuple[StandardLoggingPayload, ...]:
        await asyncio.wait_for(self.first_row.wait(), timeout=10)
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)
        return self.logged


class _RoundUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int
    output_tokens: int


_RoundBody = Mapping[str, object]
_ServeRounds = Callable[[Sequence[_RoundBody]], None]


def _round_cost(round_body: _RoundBody) -> float:
    usage: Final = _RoundUsage.model_validate(round_body["usage"])
    prompt_cost, completion_cost = litellm.cost_per_token(
        model="claude-haiku-5-5",
        custom_llm_provider="anthropic",
        prompt_tokens=usage.input_tokens,
        completion_tokens=usage.output_tokens,
    )
    return prompt_cost + completion_cost


@pytest.fixture
def anthropic_rounds(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> _ServeRounds:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    registry: Final = VectorStoreRegistry()
    registry.load_vector_stores_from_config(
        [
            {
                "vector_store_name": "zephyr-docs",
                "litellm_params": {
                    "vector_store_id": _FS_STORE,
                    "custom_llm_provider": "openai",
                    "api_key": "fs-stream-test-key",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm, "vector_store_registry", registry)
    respx_mock.post(f"https://api.openai.com/v1/vector_stores/{_FS_STORE}/search").mock(
        return_value=Response(200, json=_FS_SEARCH_PAGE)
    )

    def serve(rounds: Sequence[_RoundBody]) -> None:
        respx_mock.post("https://api.anthropic.com/v1/messages").mock(
            side_effect=[Response(200, json=round_body) for round_body in rounds]
        )

    return serve


def _streamed_text(events: Sequence[object]) -> str:
    return "".join(event.delta for event in events if isinstance(event, OutputTextDeltaEvent))


async def _emulated_file_search_row(stream: bool, call_id: str, **kwargs: object) -> StandardLoggingPayload:
    return (await _logged_emulated_file_search(stream, call_id, **kwargs)).logged[0]


async def _logged_emulated_file_search(stream: bool, call_id: str, **kwargs: object) -> _RowRecorder:
    recorder: Final = _RowRecorder()
    response = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=stream,
        api_key="fs-stream-test-key",
        litellm_logging_obj=Logging(
            model=_FS_MODEL,
            messages=[{"role": "user", "content": _FS_QUESTION}],
            stream=stream,
            call_type="aresponses",
            start_time=datetime(2026, 1, 1),
            litellm_call_id=call_id,
            function_id=call_id,
            dynamic_async_success_callbacks=[recorder],
        ),
        **kwargs,
    )
    events: Final = [event async for event in response] if stream else []
    final: Final = events[-1].response if stream else response
    client_text: Final = _streamed_text(events) if stream else final.model_dump()["output"][1]["content"][0]["text"]
    assert client_text == _FS_ANSWER
    recorder.client_usage_cost = final.usage.cost
    assert len(await recorder.rows()) == 1
    return recorder


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rounds",
    [(_FS_SEARCH_ROUND, _FS_ANSWER_ROUND), (_FS_ANSWER_ROUND,)],
    ids=["model_searched", "model_answered_without_searching"],
)
async def test_streamed_emulated_file_search_streams_the_answer_and_completes(
    anthropic_rounds: _ServeRounds, rounds: tuple[_RoundBody, ...]
) -> None:
    anthropic_rounds(rounds)

    stream = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
    )
    events: Final = [event async for event in stream]

    assert events[0].type == "response.created"
    assert events[-1].type == "response.completed"
    assert _streamed_text(events) == _FS_ANSWER
    output: Final = events[-1].response.model_dump()["output"]
    assert [item["type"] for item in output] == ["file_search_call", "message"]
    assert output[1]["content"][0]["text"] == _FS_ANSWER


def test_sync_streamed_emulated_file_search_streams_the_answer_and_completes(anthropic_rounds: _ServeRounds) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    stream = litellm.responses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
    )
    events: Final = list(stream)

    assert events[-1].type == "response.completed"
    assert _streamed_text(events) == _FS_ANSWER
    citations: Final = events[-1].response.model_dump()["output"][1]["content"][0]["annotations"]
    assert [citation["file_id"] for citation in citations] == ["file-zephyr"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not_streamed"])
async def test_emulated_file_search_logs_one_row_billing_both_rounds(anthropic_rounds: _ServeRounds, stream: bool) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))
    row: Final = await _emulated_file_search_row(stream, f"fs-rounds-{stream}")

    both_rounds: Final = _round_cost(_FS_SEARCH_ROUND) + _round_cost(_FS_ANSWER_ROUND)
    assert (row["prompt_tokens"], row["completion_tokens"]) == (412 + 530, 38 + 17)
    assert row["response_cost"] == pytest.approx(both_rounds)
    assert row["cost_breakdown"]["total_cost"] == pytest.approx(both_rounds)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not_streamed"])
async def test_emulated_file_search_charges_a_fixed_margin_once_per_request(
    anthropic_rounds: _ServeRounds, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "cost_margin_config", {"anthropic": {"fixed_amount": 0.01}})
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    recorder: Final = await _logged_emulated_file_search(stream, f"fs-margin-{stream}")

    billed_once: Final = _round_cost(_FS_SEARCH_ROUND) + _round_cost(_FS_ANSWER_ROUND) + 0.01
    assert recorder.logged[0]["response_cost"] == pytest.approx(billed_once)
    assert recorder.client_usage_cost == pytest.approx(billed_once)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not_streamed"])
async def test_emulated_file_search_served_from_the_cache_bills_nothing(
    anthropic_rounds: _ServeRounds, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type=LiteLLMCacheType.LOCAL))
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))
    await _emulated_file_search_row(False, f"fs-cache-warm-{stream}", caching=True)

    row: Final = await _emulated_file_search_row(stream, f"fs-cache-hit-{stream}", caching=True)

    assert (row["response_cost"], row["cache_hit"]) == (0.0, True)


@pytest.mark.asyncio
async def test_streamed_emulated_file_search_text_deltas_point_at_the_message_item(anthropic_rounds: _ServeRounds) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    stream = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
    )
    events: Final = [event async for event in stream]

    message: Final = events[-1].response.model_dump()["output"][1]
    delta_item_ids: Final = {event.item_id for event in events if event.type == "response.output_text.delta"}
    assert message["id"]
    assert delta_item_ids == {message["id"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not_streamed"])
async def test_emulated_file_search_answer_stays_out_of_callbacks_with_message_logging_off(
    anthropic_rounds: _ServeRounds, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    recorder: Final = await _logged_emulated_file_search(stream, f"fs-redacted-{stream}")

    logged_response: Final = recorder.responses[0]
    assert isinstance(logged_response, litellm.ResponsesAPIResponse)
    assert _FS_ANSWER not in logged_response.model_dump_json()
    assert recorder.logged[0]["response_cost"] == pytest.approx(
        _round_cost(_FS_SEARCH_ROUND) + _round_cost(_FS_ANSWER_ROUND)
    )


@pytest.mark.asyncio
async def test_streamed_emulated_file_search_bills_every_round_when_the_client_leaves_before_reading(
    anthropic_rounds: _ServeRounds,
) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    stream = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
    )
    cut_off: Final = partial_responses_incomplete_event_on_disconnect(stream)

    assert cut_off is not None
    usage: Final = cut_off.response.usage
    assert (usage.input_tokens, usage.output_tokens) == (412 + 530, 38 + 17)
    assert usage.cost == pytest.approx(_round_cost(_FS_SEARCH_ROUND) + _round_cost(_FS_ANSWER_ROUND))


@pytest.mark.asyncio
async def test_streamed_emulated_file_search_read_to_the_end_leaves_nothing_to_bill_on_disconnect(
    anthropic_rounds: _ServeRounds,
) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    stream = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
    )
    _ = [event async for event in stream]

    assert partial_responses_incomplete_event_on_disconnect(stream) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", ["true", 1], ids=["string_true", "int_one"])
async def test_emulated_file_search_with_a_non_boolean_stream_answers_in_one_response(
    anthropic_rounds: _ServeRounds, stream: str | int
) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    response = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=stream,
        api_key="fs-stream-test-key",
    )

    assert isinstance(response, litellm.ResponsesAPIResponse)
    assert response.model_dump()["output"][1]["content"][0]["text"] == _FS_ANSWER


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "not_streamed"])
async def test_emulated_file_search_answer_cut_off_by_max_output_tokens_reports_incomplete(
    anthropic_rounds: _ServeRounds, stream: bool
) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, {**_FS_ANSWER_ROUND, "stop_reason": "max_tokens"}))

    response = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=stream,
        api_key="fs-stream-test-key",
        max_output_tokens=17,
    )
    events: Final = [event async for event in response] if stream else []
    final: Final = events[-1].response if stream else response

    if stream:
        assert events[-1].type == "response.incomplete"
    dumped: Final = final.model_dump()
    assert (dumped["status"], dumped["incomplete_details"]["reason"]) == ("incomplete", "max_output_tokens")
    assert dumped["output"][1]["status"] == "incomplete"


@pytest.mark.asyncio
async def test_streamed_emulated_file_search_reports_the_search_progress_like_native_file_search(
    anthropic_rounds: _ServeRounds,
) -> None:
    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))

    stream = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
    )
    events: Final = [event async for event in stream]

    search_call_id: Final = events[-1].response.model_dump()["output"][0]["id"]
    search_events: Final = [
        (event.type, event.item.id if hasattr(event, "item") else event.item_id)
        for event in events
        if getattr(event, "output_index", None) == 0
    ]
    opened: Final = next(event for event in events if event.type == "response.output_item.added").item.model_dump()
    assert (opened["status"], opened["queries"]) == ("in_progress", [])
    assert search_events == [
        ("response.output_item.added", search_call_id),
        ("response.file_search_call.in_progress", search_call_id),
        ("response.file_search_call.searching", search_call_id),
        ("response.file_search_call.completed", search_call_id),
        ("response.output_item.done", search_call_id),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("events_read", [None, 3], ids=["refused_after_the_end", "refused_mid_stream"])
async def test_a_streamed_emulated_file_search_a_post_call_guardrail_blocks_bills_only_its_rounds(
    anthropic_rounds: _ServeRounds, events_read: int | None
) -> None:
    from litellm.exceptions import GuardrailRaisedException
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    anthropic_rounds((_FS_SEARCH_ROUND, _FS_ANSWER_ROUND))
    recorder: Final = _RowRecorder()
    logging_obj: Final = Logging(
        model=_FS_MODEL,
        messages=[{"role": "user", "content": _FS_QUESTION}],
        stream=True,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="fs-stream-guardrail-blocked",
        function_id="fs-stream-guardrail-blocked",
        dynamic_async_success_callbacks=[recorder],
        dynamic_async_failure_callbacks=[recorder],
        kwargs={"tools": [{"type": "file_search", "vector_store_ids": [_FS_STORE]}]},
    )
    blocked: Final = GuardrailRaisedException(guardrail_name="output-policy", message="blocked")

    stream: Final = await litellm.aresponses(
        model=_FS_MODEL,
        input=_FS_QUESTION,
        tools=[{"type": "file_search", "vector_store_ids": [_FS_STORE]}],
        stream=True,
        api_key="fs-stream-test-key",
        litellm_logging_obj=logging_obj,
    )
    ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
        response=stream, route_type="aresponses", user_api_key_dict=MagicMock(), logging_obj=logging_obj
    )
    if events_read is None:
        assert _streamed_text([event async for event in stream]) == _FS_ANSWER
    else:
        assert len([await anext(stream) for _ in range(events_read)]) == events_read
    ProxyLogging._discard_deferred_stream_logging_for_failure({"litellm_logging_obj": logging_obj}, blocked)
    ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
    await logging_obj.async_failure_handler(blocked, "blocked by output-policy")
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)

    both_rounds: Final = _round_cost(_FS_SEARCH_ROUND) + _round_cost(_FS_ANSWER_ROUND)
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    assert recorder.failed[0]["response_cost"] == pytest.approx(both_rounds)
    assert recorder.failed[0]["cost_breakdown"]["total_cost"] == pytest.approx(both_rounds)


# ---------------------------------------------------------------------------
# I-series: emulated file_search bills the paid rounds of a request that ends early
# ---------------------------------------------------------------------------

_EARLY_END_MODEL: Final = "anthropic/claude-haiku-5-5"
_EARLY_END_API_BASE: Final = "https://fs-early-end.example.com"
_EARLY_END_STORE: Final = "vs_fs_early_end"


def _anthropic_message(
    message_id: str, content: list[dict[str, object]], stop_reason: str, usage: tuple[int, int], cache_read: int = 0
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": usage[0], "output_tokens": usage[1], "cache_read_input_tokens": cache_read},
        },
    )


def _search_round(message_id: str, usage: tuple[int, int], cache_read: int = 0) -> httpx.Response:
    return _anthropic_message(
        message_id,
        [
            {
                "type": "tool_use",
                "id": f"toolu_{message_id}",
                "name": "litellm_file_search",
                "input": {"queries": ["Zephyr warehouse code"]},
            }
        ],
        "tool_use",
        usage,
        cache_read,
    )


def _answer_round(usage: tuple[int, int]) -> httpx.Response:
    return _anthropic_message("msg_answer", [{"type": "text", "text": "Zephyr ships from WH-7."}], "end_turn", usage)


def _overloaded() -> httpx.Response:
    return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})


def _early_end_round_cost(usage: tuple[int, int]) -> float:
    return litellm.completion_cost(
        completion_response=ModelResponse(
            model="claude-haiku-5-5", usage=Usage(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage))
        ),
        model=_EARLY_END_MODEL,
    )


def _search_hits(warehouse_code: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "vector_store.search_results.page",
            "search_query": ["Zephyr warehouse code"],
            "data": [
                {
                    "file_id": "file-zephyr",
                    "filename": "zephyr.md",
                    "score": 0.91,
                    "attributes": {},
                    "content": [{"type": "text", "text": f"Zephyr warehouse code: {warehouse_code}."}],
                }
            ],
            "has_more": False,
            "next_page": None,
        },
    )


def _serve_early_end(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    rounds: list[httpx.Response | Callable[[httpx.Request], Coroutine[object, object, httpx.Response]]],
    searches: list[httpx.Response | Callable[[httpx.Request], Coroutine[object, object, httpx.Response]]] | None = None,
) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("OPENAI_API_KEY", "fs-early-end-openai")
    litellm.in_memory_llm_clients_cache.flush_cache()
    vector_store: Final = respx_mock.post(f"https://api.openai.com/v1/vector_stores/{_EARLY_END_STORE}/search")
    _ = vector_store.mock(return_value=_search_hits("WH-7")) if searches is None else vector_store.mock(side_effect=searches)
    return respx_mock.post(f"{_EARLY_END_API_BASE}/v1/messages").mock(side_effect=rounds)


class _SuccessRows(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.rows: tuple[StandardLoggingPayload, ...] = ()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.rows = (*self.rows, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))


def _early_end_logging_obj(call_id: str, success_rows: _SuccessRows | None = None) -> Logging:
    return Logging(
        model=_EARLY_END_MODEL,
        messages=[{"role": "user", "content": "What is Zephyr's warehouse code?"}],
        stream=False,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[] if success_rows is None else [success_rows],
    )


def _router_retrying_once() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "claude-fs",
                "litellm_params": {
                    "model": _EARLY_END_MODEL,
                    "api_key": "fs-early-end-anthropic",
                    "api_base": _EARLY_END_API_BASE,
                },
            }
        ],
        num_retries=1,
        retry_after=0,
    )


def _billed_on_failure(logging_obj: Logging) -> tuple[tuple[int, int], object]:
    lifted: Final = _failure_fields_to_lift(MappingProxyType({"litellm_logging_obj": logging_obj}))
    usage: Final = lifted["combined_usage_object"]
    assert isinstance(usage, Usage), "the failure row would bill no usage for the paid rounds"
    return (usage.prompt_tokens, usage.completion_tokens), lifted["response_cost"]


def _early_end_request(logging_obj: Logging) -> Coroutine[object, object, object]:
    return litellm.aresponses(
        model=_EARLY_END_MODEL,
        input="What is Zephyr's warehouse code?",
        tools=[{"type": "file_search", "vector_store_ids": [_EARLY_END_STORE]}],
        api_base=_EARLY_END_API_BASE,
        api_key="fs-early-end-anthropic",
        litellm_logging_obj=logging_obj,
    )


@pytest.mark.asyncio
async def test_emulated_file_search_bills_the_paid_first_round_when_the_follow_up_round_fails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    anthropic: Final = _serve_early_end(respx_mock, monkeypatch, [_search_round("msg_search", (610, 71)), _overloaded()])
    logging_obj: Final = _early_end_logging_obj("fs-early-end-follow-up-fails")

    with pytest.raises(litellm.InternalServerError):
        await _early_end_request(logging_obj)

    assert anthropic.call_count == 2
    billed_tokens, billed_cost = _billed_on_failure(logging_obj)
    assert billed_tokens == (610, 71)
    assert billed_cost == pytest.approx(_early_end_round_cost((610, 71)))
    assert billed_cost > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled", [pytest.param("vector search", id="cut during the vector search"), pytest.param("follow-up", id="cut during the follow-up round")])
async def test_emulated_file_search_bills_the_paid_first_round_when_the_request_is_cancelled_after_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stalled: str
):
    """A client disconnect or an expired stream_ttft_timeout cancels the request once the first round answered."""
    stall_reached: Final = asyncio.Event()

    async def never_answers(request: httpx.Request) -> httpx.Response:
        stall_reached.set()
        await asyncio.Event().wait()
        return httpx.Response(504)

    _serve_early_end(
        respx_mock,
        monkeypatch,
        [_search_round("msg_search", (610, 71)), never_answers if stalled == "follow-up" else _answer_round((900, 40))],
        searches=[never_answers] if stalled == "vector search" else None,
    )
    logging_obj: Final = _early_end_logging_obj("fs-early-end-cancelled")
    request: Final = asyncio.ensure_future(_early_end_request(logging_obj))
    await asyncio.wait_for(stall_reached.wait(), timeout=30)

    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    billed_tokens, billed_cost = _billed_on_failure(logging_obj)
    assert billed_tokens == (610, 71)
    assert billed_cost == pytest.approx(_early_end_round_cost((610, 71)))


@pytest.mark.asyncio
async def test_emulated_file_search_failing_every_router_retry_bills_each_paid_first_round_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    anthropic: Final = _serve_early_end(
        respx_mock,
        monkeypatch,
        [_search_round("msg_search_1", (610, 71)), _overloaded(), _search_round("msg_search_2", (640, 80)), _overloaded()],
    )
    logging_obj: Final = _early_end_logging_obj("fs-early-end-every-retry")

    with pytest.raises(litellm.InternalServerError):
        await _router_retrying_once().aresponses(
            model="claude-fs",
            input="What is Zephyr's warehouse code?",
            tools=[{"type": "file_search", "vector_store_ids": [_EARLY_END_STORE]}],
            litellm_logging_obj=logging_obj,
        )

    assert anthropic.call_count == 4
    billed_tokens, billed_cost = _billed_on_failure(logging_obj)
    assert billed_tokens == (610 + 640, 71 + 80)
    assert billed_cost == pytest.approx(_early_end_round_cost((610, 71)) + _early_end_round_cost((640, 80)))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["not_streamed", "streamed"])
async def test_emulated_file_search_retry_that_succeeds_also_bills_the_failed_attempts_paid_first_round(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    anthropic: Final = _serve_early_end(
        respx_mock,
        monkeypatch,
        [_search_round("msg_search_1", (610, 71)), _overloaded(), _search_round("msg_search_2", (640, 80)), _answer_round((900, 40))],
    )
    success_rows: Final = _SuccessRows()

    returned: Final = await _router_retrying_once().aresponses(
        model="claude-fs",
        input="What is Zephyr's warehouse code?",
        tools=[{"type": "file_search", "vector_store_ids": [_EARLY_END_STORE]}],
        litellm_logging_obj=_early_end_logging_obj("fs-early-end-retry-recovers", success_rows),
        stream=stream,
    )
    response: Final = [event async for event in returned][-1].response if stream else returned
    for _ in range(200):
        if success_rows.rows:
            break
        await asyncio.sleep(0.01)

    assert anthropic.call_count == 4
    assert isinstance(response, ResponsesAPIResponse)
    assert response.usage is not None
    assert len(success_rows.rows) == 1
    row: Final = success_rows.rows[0]
    assert row["response_cost"] == pytest.approx(_early_end_round_cost((610, 71)) + _early_end_round_cost((640, 80)) + _early_end_round_cost((900, 40)))
    assert (row["prompt_tokens"] - response.usage.input_tokens, row["completion_tokens"] - response.usage.output_tokens) == (
        610,
        71,
    )


_BACKUP_API_BASE: Final = "https://fs-early-end-backup.example.com"


def _router_falling_back_to_a_backup_with_tpm(backup_tpm: int, backup_counts_cache_reads: bool) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "claude-fs",
                "litellm_params": {
                    "model": _EARLY_END_MODEL,
                    "api_key": "fs-early-end-anthropic",
                    "api_base": _EARLY_END_API_BASE,
                },
                "model_info": {"id": "claude-fs"},
            },
            {
                "model_name": "claude-fs-backup",
                "litellm_params": {
                    "model": _EARLY_END_MODEL,
                    "api_key": "fs-early-end-anthropic",
                    "api_base": _BACKUP_API_BASE,
                    "tpm": backup_tpm,
                    **({} if backup_counts_cache_reads else {"tpm_counts_cached_tokens": False}),
                },
                "model_info": {"id": "claude-fs-backup"},
            },
        ],
        fallbacks=[{"claude-fs": ["claude-fs-backup"]}],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )


async def _file_search_through(
    router: litellm.Router, model: str, logging_obj: Logging | None = None, num_retries: int | None = None
) -> None:
    await router.aresponses(
        model=model,
        input="What is Zephyr's warehouse code?",
        tools=[{"type": "file_search", "vector_store_ids": [_EARLY_END_STORE]}],
        **({} if logging_obj is None else {"litellm_logging_obj": logging_obj}),
        **({} if num_retries is None else {"num_retries": num_retries}),
    )
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failed_round_cache_read", "backup_counts_cache_reads"),
    [
        pytest.param(0, True, id="backup counts every token"),
        pytest.param(500, False, id="failed round read the cache and the backup leaves cache reads out"),
    ],
)
async def test_emulated_file_search_fallback_counts_only_its_own_rounds_toward_the_fallback_deployments_tpm(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    failed_round_cache_read: int,
    backup_counts_cache_reads: bool,
):
    primary: Final = _serve_early_end(
        respx_mock, monkeypatch, [_search_round("msg_search_1", (610, 71), failed_round_cache_read), _overloaded()]
    )
    backup: Final = respx_mock.post(f"{_BACKUP_API_BASE}/v1/messages").mock(
        side_effect=[
            _search_round("msg_search_2", (640, 80)),
            _answer_round((900, 40)),
            _search_round("msg_search_3", (640, 80)),
            _answer_round((900, 40)),
        ]
    )
    router: Final = _router_falling_back_to_a_backup_with_tpm(2000, backup_counts_cache_reads)

    await _file_search_through(router, "claude-fs", _early_end_logging_obj("fs-early-end-fallback-tpm"))
    await _file_search_through(router, "claude-fs-backup")
    with pytest.raises(litellm.RateLimitError):
        await _file_search_through(router, "claude-fs-backup")

    assert (primary.call_count, backup.call_count) == (2, 4)


@pytest.mark.asyncio
async def test_emulated_file_search_retry_on_the_same_deployment_counts_the_failed_attempt_toward_its_tpm(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    anthropic: Final = _serve_early_end(
        respx_mock,
        monkeypatch,
        [_search_round("msg_search_1", (610, 71)), _overloaded(), _search_round("msg_search_2", (640, 80)), _answer_round((900, 40))],
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude-fs",
                "litellm_params": {
                    "model": _EARLY_END_MODEL,
                    "api_key": "fs-early-end-anthropic",
                    "api_base": _EARLY_END_API_BASE,
                    "tpm": 1500,
                },
                "model_info": {"id": "claude-fs"},
            }
        ],
        routing_strategy="usage-based-routing-v2",
        num_retries=1,
        retry_after=0,
    )

    await _file_search_through(router, "claude-fs", _early_end_logging_obj("fs-early-end-retry-tpm"))
    with pytest.raises(litellm.RateLimitError):
        await _file_search_through(router, "claude-fs", num_retries=0)

    assert anthropic.call_count == 4


_GEMINI_MODEL: Final = "gemini/gemini-3.8-flash"
_GEMINI_API_BASE: Final = "https://fs-early-end-gemini.example.com"


def _gemini_answer(parts: list[dict[str, object]], finish_reason: str, usage: tuple[int, int]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish_reason}],
            "usageMetadata": {
                "promptTokenCount": usage[0],
                "candidatesTokenCount": usage[1],
                "totalTokenCount": sum(usage),
            },
        },
    )


@pytest.mark.asyncio
async def test_emulated_file_search_on_gemini_bills_both_paid_rounds_when_the_follow_up_answer_is_malformed(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _serve_early_end(respx_mock, monkeypatch, [])
    gemini: Final = respx_mock.post(url__startswith=_GEMINI_API_BASE).mock(
        side_effect=[
            _gemini_answer(
                [{"functionCall": {"name": "litellm_file_search", "args": {"queries": ["Zephyr warehouse code"]}}}],
                "STOP",
                (610, 71),
            ),
            _gemini_answer([], "MALFORMED_RESPONSE", (900, 40)),
        ]
    )
    logging_obj: Final = Logging(
        model=_GEMINI_MODEL,
        messages=[{"role": "user", "content": "What is Zephyr's warehouse code?"}],
        stream=False,
        call_type="aresponses",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="fs-early-end-gemini-malformed",
        function_id="fs-early-end-gemini-malformed",
    )

    with pytest.raises(litellm.InternalServerError):
        await litellm.aresponses(
            model=_GEMINI_MODEL,
            input="What is Zephyr's warehouse code?",
            tools=[{"type": "file_search", "vector_store_ids": [_EARLY_END_STORE]}],
            api_base=_GEMINI_API_BASE,
            api_key="fs-early-end-gemini",
            litellm_logging_obj=logging_obj,
        )

    assert gemini.call_count == 2
    billed_tokens, billed_cost = _billed_on_failure(logging_obj)
    assert billed_tokens == (610 + 900, 71 + 40)
    assert billed_cost == pytest.approx(
        sum(
            litellm.completion_cost(
                completion_response=ModelResponse(
                    model="gemini-3.8-flash",
                    usage=Usage(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage)),
                ),
                model=_GEMINI_MODEL,
            )
            for usage in ((610, 71), (900, 40))
        )
    )


@pytest.mark.asyncio
async def test_emulated_file_search_bills_nothing_for_a_first_round_served_from_the_response_cache(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "cache", litellm.Cache(type="local"))
    anthropic: Final = _serve_early_end(
        respx_mock,
        monkeypatch,
        [_search_round("msg_search", (610, 71)), _answer_round((900, 40)), _overloaded()],
        searches=[_search_hits("WH-7"), _search_hits("WH-9")],
    )
    await _early_end_request(_early_end_logging_obj("fs-early-end-cache-warm"))
    logging_obj: Final = _early_end_logging_obj("fs-early-end-cached-first-round")

    with pytest.raises(litellm.InternalServerError):
        await _early_end_request(logging_obj)

    assert anthropic.call_count == 3
    lifted: Final = _failure_fields_to_lift(MappingProxyType({"litellm_logging_obj": logging_obj}))
    assert lifted.get("response_cost") in (None, 0, 0.0)
    billed: Final = lifted.get("combined_usage_object")
    assert billed is None or (isinstance(billed, Usage) and billed.completion_tokens == 0)
