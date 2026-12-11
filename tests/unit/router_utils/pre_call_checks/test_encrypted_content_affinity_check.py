"""
Tests for encrypted_content_affinity pre-call check.

The mechanism works without any cache and supports two encoding strategies:

1. **Items with IDs**: IDs of reasoning, compaction and other `encrypted_content` output items are rewritten to
   `encitem_{base64("litellm:model_id:{model_id};item_id:{original_id}")}`.

2. **Items without IDs** (Codex): encrypted_content itself is wrapped with model_id metadata:
   `litellm_enc:{base64("model_id:{model_id}")};{original_encrypted_content}`.

- On routing: `EncryptedContentAffinityCheck` decodes from either item IDs or wrapped
  encrypted_content to extract `model_id` and pins the request to that deployment.
- Before forwarding: `_restore_encrypted_content_item_ids_in_input` decodes IDs and unwraps
  encrypted_content back to their original forms before sending to the upstream provider.
"""

import datetime
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_secret_manager import CustomSecretManager
from litellm.models.credentials import CredentialItem
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router_api import RoutingContext
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem


@pytest.fixture(autouse=True)
def isolate_litellm_router_state():
    saved = {
        name: getattr(litellm, name).copy()
        if isinstance(getattr(litellm, name, None), list)
        else getattr(litellm, name, None)
        for name in (
            "callbacks",
            "input_callback",
            "success_callback",
            "failure_callback",
            "_async_input_callback",
            "_async_success_callback",
            "_async_failure_callback",
            "model_fallbacks",
            "cache",
        )
        if hasattr(litellm, name)
    }
    yield
    for name, value in saved.items():
        setattr(litellm, name, value)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_mock_response(output_items, response_id="resp_mock-123"):
    """Build a ResponsesAPIResponse that ``async_response_api_handler`` would return."""
    return ResponsesAPIResponse(
        id=response_id,
        created_at=1741476542,
        status="completed",
        model="openai/gpt-5.1-codex",
        output=output_items,
        usage={"input_tokens": 5, "output_tokens": 10, "total_tokens": 15},
    )


def _get_item_id(item) -> str:
    """Extract item ID from either a Pydantic model or a dict."""
    if isinstance(item, dict):
        return item.get("id", "")
    return getattr(item, "id", "") or ""


def _extract_encoded_item_id(response) -> str:
    """Return the first ``encitem_``-prefixed item ID from the response output."""
    for item in response.output or []:
        item_id = _get_item_id(item)
        if item_id.startswith("encitem_"):
            return item_id
    return ""


# ---------------------------------------------------------------------------
# Unit tests for encoding / decoding utilities
# ---------------------------------------------------------------------------


class TestEncryptedItemIdCodec:
    def test_roundtrip(self):
        model_id = "deployment-1"
        original_item_id = "rs_abc123def456"
        encoded = ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, original_item_id)
        assert encoded.startswith("encitem_")
        decoded = ResponsesAPIRequestUtils.decode_encrypted_item_id(encoded)
        assert decoded is not None
        assert decoded["model_id"] == model_id
        assert decoded["item_id"] == original_item_id

    def test_decode_without_padding(self):
        """Decoding must succeed even if base64 padding (=) was stripped in transit."""
        model_id = "gpt-5.1-codex-openai-2"
        original_item_id = "rs_0efb96cb222403210069a01d5d52588196a9dc394ffdb89d00"
        encoded = ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, original_item_id)
        # Strip any trailing '=' to simulate what happens in transit
        stripped = encoded.rstrip("=")
        decoded = ResponsesAPIRequestUtils.decode_encrypted_item_id(stripped)
        assert decoded is not None
        assert decoded["model_id"] == model_id
        assert decoded["item_id"] == original_item_id

    def test_non_encoded_id_returns_none(self):
        assert ResponsesAPIRequestUtils.decode_encrypted_item_id("rs_abc123") is None
        assert ResponsesAPIRequestUtils.decode_encrypted_item_id("msg_abc") is None
        assert ResponsesAPIRequestUtils.decode_encrypted_item_id("") is None

    def test_semicolon_in_item_id(self):
        """item_id values containing ';' must survive the roundtrip."""
        model_id = "deployment-1"
        original_item_id = "rs_part1;part2;part3"
        encoded = ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, original_item_id)
        decoded = ResponsesAPIRequestUtils.decode_encrypted_item_id(encoded)
        assert decoded is not None
        assert decoded["item_id"] == original_item_id


@dataclass(frozen=True, slots=True)
class _ReadOnlyReasoningItem:
    id: str
    type: str
    encrypted_content: str


class TestUpdateEncryptedContentItemIds:
    def test_rewrites_encrypted_items_in_dict_response(self):
        model_id = "deployment-1"
        response = {
            "id": "resp_123",
            "output": [
                {"id": "msg_abc", "type": "message", "content": []},
                {"id": "rs_xyz", "type": "reasoning", "encrypted_content": "secret"},
            ],
        }
        result = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(response, model_id)
        # Plain message item untouched
        assert result["output"][0]["id"] == "msg_abc"
        # Reasoning item with encrypted_content gets encoded
        encoded_id = result["output"][1]["id"]
        assert encoded_id.startswith("encitem_")
        decoded = ResponsesAPIRequestUtils.decode_encrypted_item_id(encoded_id)
        assert decoded["model_id"] == model_id
        assert decoded["item_id"] == "rs_xyz"

    def test_no_op_when_model_id_is_none(self):
        response = {"output": [{"id": "rs_xyz", "type": "reasoning", "encrypted_content": "secret"}]}
        result = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(response, None)
        assert result["output"][0]["id"] == "rs_xyz"

    @pytest.mark.parametrize(
        "response",
        [
            {"id": "resp_failed", "status": "failed", "error": {"code": "server_error", "message": "boom"}},
            {
                "id": "resp_failed",
                "status": "failed",
                "error": {"code": "server_error", "message": "boom"},
                "output": None,
            },
        ],
        ids=["output-absent", "output-none"],
    )
    def test_passes_a_response_without_output_through_unchanged(self, response: dict[str, object]):
        expected: Final = {**response}
        result: Final = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(
            response, "deployment-1"
        )
        assert result == expected

    def test_leaves_read_only_output_items_as_returned(self):
        result: Final = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(
            {"id": "resp_123", "output": [_ReadOnlyReasoningItem("rs_xyz", "reasoning", "secret")]}, "deployment-1"
        )
        assert result["output"] == [_ReadOnlyReasoningItem("rs_xyz", "reasoning", "secret")]

    @pytest.mark.parametrize(
        "item, encoded",
        [
            ({"id": "rs_xyz", "type": "reasoning", "summary": []}, True),
            ({"id": "cmp_xyz", "type": "compaction", "encrypted_content": "secret"}, True),
            ({"id": "ws_xyz", "type": "web_search_call"}, False),
            ({"id": ResponsesAPIRequestUtils._build_encrypted_item_id("dep-0", "rs_xyz"), "type": "reasoning"}, False),
        ],
        ids=["reasoning-before-ciphertext", "compaction", "non-reasoning", "already-encoded"],
    )
    def test_encodes_reasoning_and_compaction_ids_by_type(self, item: dict[str, object], encoded: bool):
        result: Final = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(
            {"id": "resp_123", "output": [dict(item)]}, "deployment-1"
        )
        assert result["output"][0]["id"] == (
            ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-1", str(item["id"]))
            if encoded
            else item["id"]
        )


class TestEncryptedContentWrapping:
    def test_wrap_and_unwrap_encrypted_content(self):
        """Test wrapping encrypted_content with model_id metadata."""
        model_id = "deployment-1"
        original_content = "gAAAAABpnW_yEYmSNEyOG_original_encrypted_data"
        wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(original_content, model_id)
        assert wrapped.startswith("litellm_enc:")
        assert wrapped != original_content

        (
            unwrapped_model_id,
            unwrapped_content,
        ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(wrapped)
        assert unwrapped_model_id == model_id
        assert unwrapped_content == original_content

    def test_unwrap_plain_encrypted_content(self):
        """Unwrapping plain encrypted_content returns None for model_id."""
        plain_content = "gAAAAABpnW_yEYmSNEyOG_plain_content"
        (
            model_id,
            content,
        ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(plain_content)
        assert model_id is None
        assert content == plain_content

    def test_update_response_wraps_encrypted_content_without_id(self):
        """Items with encrypted_content but no ID get the content wrapped."""
        model_id = "deployment-1"
        response = {
            "id": "resp_123",
            "output": [
                {"type": "message", "content": []},
                {
                    "type": "reasoning",
                    "encrypted_content": "gAAAAABpnW_yEYmSNEyOG_secret",
                },
            ],
        }
        result = ResponsesAPIRequestUtils._update_encrypted_content_item_ids_in_response(response, model_id)
        assert result["output"][0].get("encrypted_content") is None
        wrapped = result["output"][1]["encrypted_content"]
        assert wrapped.startswith("litellm_enc:")

        (
            model_id_extracted,
            unwrapped,
        ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(wrapped)
        assert model_id_extracted == model_id
        assert unwrapped == "gAAAAABpnW_yEYmSNEyOG_secret"


class TestRestoreEncryptedContentItemIds:
    def test_restores_encoded_ids(self):
        model_id = "deployment-1"
        original_id = "rs_encrypted_item_456"
        encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id(model_id, original_id)

        request_input = [
            {"type": "message", "id": "msg_abc123", "role": "assistant"},
            {"type": "reasoning", "id": encoded_id, "encrypted_content": "secret"},
            {"type": "item_reference", "id": encoded_id},
        ]
        restored = ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(request_input)
        assert [item["id"] for item in restored] == ["msg_abc123", original_id, original_id]

    def test_unwraps_encrypted_content(self):
        """Test that wrapped encrypted_content is unwrapped before forwarding."""
        model_id = "deployment-1"
        original_content = "gAAAAABpnW_yEYmSNEyOG_original"
        wrapped_content = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(original_content, model_id)

        request_input = [
            {"type": "reasoning", "encrypted_content": wrapped_content},
        ]
        restored = ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(request_input)
        assert restored[0]["encrypted_content"] == original_content

    def test_no_op_for_plain_string_input(self):
        result = ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input("Hello world")
        assert result == "Hello world"

    def test_no_op_for_unencoded_ids(self):
        request_input = [{"type": "message", "id": "msg_plain"}]
        result = ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(request_input)
        assert result[0]["id"] == "msg_plain"


# ---------------------------------------------------------------------------
# Integration tests (router-level)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_encrypted_content_affinity_tracks_and_routes():
    """
    The first response rewrites encrypted-content item IDs to encoded form.
    The follow-up request with those encoded IDs is pinned to the same deployment.

    Mocks ``async_response_api_handler`` (the method that makes the HTTP call)
    so the test is deterministic regardless of the HTTP transport in use.
    The ``@client`` decorator and ``_update_responses_api_response_id_with_model_id``
    post-processing still run, so item-ID rewriting is exercised end-to-end.
    """
    mock_resp = _build_mock_response(
        output_items=[
            {
                "type": "message",
                "id": "msg_abc123",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
            },
            {
                "type": "reasoning",
                "id": "rs_encrypted_item_456",
                "status": "completed",
                "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
            },
        ],
    )

    router = litellm.Router(
        model_list=[
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-1",
                },
                "model_info": {"id": "deployment-1"},
            },
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-2",
                },
                "model_info": {"id": "deployment-2"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )

    selected_deployments = []

    def deterministic_choice(seq):
        if len(selected_deployments) == 0:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with (
        patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new_callable=AsyncMock,
            return_value=mock_resp,
        ),
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=deterministic_choice,
        ),
    ):
        # First request — goes to deployment-1 via deterministic_choice
        first_response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input="Hello, how are you?",
        )
        first_model_id = first_response._hidden_params["model_id"]
        selected_deployments.append(first_model_id)

        # The response must have rewritten the encrypted item's ID to encoded form
        encoded_item_id = _extract_encoded_item_id(first_response)
        assert encoded_item_id.startswith("encitem_"), (
            f"Expected output item ID to be rewritten to encitem_... but got {encoded_item_id!r}"
        )

        # Verify the encoded ID decodes back to the correct deployment + original ID
        decoded = ResponsesAPIRequestUtils.decode_encrypted_item_id(encoded_item_id)
        assert decoded is not None
        assert decoded["model_id"] == first_model_id
        assert decoded["item_id"] == "rs_encrypted_item_456"

        # Second request: use the encoded item IDs from the first response
        second_response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input=[
                {"type": "message", "id": "msg_abc123", "role": "assistant"},
                {
                    "type": "reasoning",
                    "id": encoded_item_id,
                    "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
                },
            ],
        )
        second_model_id = second_response._hidden_params["model_id"]

        assert second_model_id == first_model_id, (
            f"Expected affinity to route to {first_model_id}, but got {second_model_id}"
        )


@pytest.mark.asyncio
async def test_encrypted_content_affinity_no_effect_on_chat_completions():
    """
    Encrypted content affinity should not affect regular chat completions.
    """
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "test-key",
                    "mock_response": "Hello from chat completion!",
                },
                "model_info": {"id": "chat-deployment-1"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )

    response1 = await router.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello"}],
    )
    response2 = await router.acompletion(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": "Hello again"}],
    )
    assert response1.id is not None
    assert response2.id is not None


@pytest.mark.asyncio
async def test_encrypted_content_affinity_bypasses_rpm_limits():
    """
    When encrypted content affinity pins to a deployment, the request
    goes through even if normal routing would avoid it (usage-based-routing-v2).
    """
    mock_resp = _build_mock_response(
        output_items=[
            {
                "type": "reasoning",
                "id": "rs_encrypted_must_pin",
                "status": "completed",
                "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
            },
        ],
        response_id="resp_mock-rpm-test",
    )

    router = litellm.Router(
        model_list=[
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-1",
                },
                "model_info": {"id": "deployment-alpha"},
            },
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-2",
                },
                "model_info": {"id": "deployment-beta"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        routing_strategy="usage-based-routing-v2",
        num_retries=0,
    )

    selected_deployments = []

    def deterministic_choice(seq):
        if len(selected_deployments) == 0:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with (
        patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new_callable=AsyncMock,
            return_value=mock_resp,
        ),
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=deterministic_choice,
        ),
    ):
        first_response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input="Initial request",
        )
        first_model_id = first_response._hidden_params["model_id"]
        selected_deployments.append(first_model_id)

        # Extract encoded item ID from the first response output
        encoded_item_id = _extract_encoded_item_id(first_response)
        assert encoded_item_id.startswith("encitem_"), f"Expected encitem_... but got {encoded_item_id!r}"

        # Follow-up with the encoded item ID — should pin to same deployment
        second_response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input=[
                {
                    "type": "reasoning",
                    "id": encoded_item_id,
                    "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
                },
            ],
        )
        second_model_id = second_response._hidden_params["model_id"]

        assert second_model_id == first_model_id


@pytest.mark.asyncio
async def test_encrypted_content_affinity_no_match_normal_routing():
    """
    Input items with non-encoded IDs (no encitem_ prefix) fall through to
    normal load balancing.
    """
    mock_resp = _build_mock_response(
        output_items=[
            {
                "type": "message",
                "id": "msg_new",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Response"}],
            },
        ],
        response_id="resp_mock-no-match",
    )

    router = litellm.Router(
        model_list=[
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-1",
                },
                "model_info": {"id": "deployment-a"},
            },
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-2",
                },
                "model_info": {"id": "deployment-b"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )

    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new_callable=AsyncMock,
        return_value=mock_resp,
    ):
        # Non-encoded item ID — no affinity should kick in
        response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input=[
                {"type": "message", "id": "unknown_item_id_12345"},
            ],
        )
        assert response.id is not None


@pytest.mark.asyncio
async def test_encrypted_content_affinity_with_wrapped_content_no_id():
    """
    Test affinity routing when items have wrapped encrypted_content but no ID.
    This simulates Codex client behavior where IDs are omitted.
    """
    mock_resp = _build_mock_response(
        output_items=[
            {
                "type": "reasoning",
                "status": "completed",
                "encrypted_content": "gAAAAABpnW_yEYmSNEyOG_original_content",
            },
        ],
        response_id="resp_mock-wrapped-content",
    )

    router = litellm.Router(
        model_list=[
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-1",
                },
                "model_info": {"id": "deployment-1"},
            },
            {
                "model_name": "openai.gpt-5.1-codex",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_key": "mock-api-key-2",
                },
                "model_info": {"id": "deployment-2"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )

    selected_deployments = []

    def deterministic_choice(seq):
        if len(selected_deployments) == 0:
            return seq[0]
        return seq[1] if len(seq) > 1 else seq[0]

    with (
        patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new_callable=AsyncMock,
            return_value=mock_resp,
        ),
        patch(
            "litellm.router_strategy.simple_shuffle.random.choice",
            side_effect=deterministic_choice,
        ),
    ):
        # First request — goes to deployment-1
        first_response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input="Hello, how are you?",
        )
        first_model_id = first_response._hidden_params["model_id"]
        selected_deployments.append(first_model_id)

        # Extract wrapped encrypted_content from first response
        first_item = first_response.output[0]
        wrapped_content = (
            first_item.encrypted_content
            if hasattr(first_item, "encrypted_content")
            else first_item.get("encrypted_content")
        )
        assert wrapped_content.startswith("litellm_enc:"), f"Expected wrapped content but got {wrapped_content[:50]}..."

        # Verify we can extract model_id from wrapped content
        (
            extracted_model_id,
            _,
        ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(wrapped_content)
        assert extracted_model_id == first_model_id

        # Second request: use wrapped encrypted_content WITHOUT an ID (Codex behavior)
        second_response = await router.aresponses(
            model="openai.gpt-5.1-codex",
            input=[
                {
                    "type": "reasoning",
                    "encrypted_content": wrapped_content,
                },
            ],
        )
        second_model_id = second_response._hidden_params["model_id"]

        assert second_model_id == first_model_id, (
            f"Expected affinity to route to {first_model_id}, but got {second_model_id}"
        )


def test_encrypted_content_wrapping_preserves_original_content():
    """
    Test that wrapping and unwrapping encrypted_content preserves the original content.
    This is critical for streaming responses where content must round-trip correctly.
    """
    model_id = "test-deployment-1"
    original_encrypted_content = "gAAAAABpnW_yEYmSNEyOG_streaming_test_content_with_special_chars==+/"

    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(original_encrypted_content, model_id)

    assert wrapped.startswith("litellm_enc:")
    assert wrapped != original_encrypted_content

    (
        extracted_model_id,
        unwrapped_content,
    ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(wrapped)

    assert extracted_model_id == model_id
    assert unwrapped_content == original_encrypted_content


def test_encrypted_content_wrapping_with_multiple_semicolons():
    """
    Test that encrypted_content containing semicolons is handled correctly.
    """
    model_id = "deployment-with-semicolons"
    original_content = "gAAAAAB;some;content;with;semicolons"

    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(original_content, model_id)

    (
        extracted_model_id,
        unwrapped,
    ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(wrapped)

    assert extracted_model_id == model_id
    assert unwrapped == original_content


# ---------------------------------------------------------------------------
# Regression tests: affinity check must not break tag-based routing
# ---------------------------------------------------------------------------

from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
    EncryptedContentAffinityCheck,
)


@pytest.mark.asyncio
async def test_encrypted_content_affinity_does_not_create_litellm_metadata_for_chat():
    """
    For chat completions / embeddings, request_kwargs uses 'metadata' (not
    'litellm_metadata').  The affinity check must NOT create a spurious
    'litellm_metadata' key, because that would cause
    _get_metadata_variable_name_from_kwargs to return 'litellm_metadata'
    and tag-based routing would look for tags in the wrong dict.
    """
    check = EncryptedContentAffinityCheck()
    deployments = [
        {"model_info": {"id": "dep-1"}, "litellm_params": {"model": "gpt-4"}},
    ]
    request_kwargs = {"metadata": {"tags": ["prod"]}}

    result = await check.async_filter_deployments(
        model="gpt-4",
        healthy_deployments=deployments,
        messages=[{"role": "user", "content": "hi"}],
        request_kwargs=request_kwargs,
    )

    # Must not inject litellm_metadata
    assert "litellm_metadata" not in request_kwargs
    # Tags must be untouched
    assert request_kwargs["metadata"]["tags"] == ["prod"]
    # All deployments returned (no pinning)
    assert len(result) == 1


@pytest.mark.asyncio
async def test_item_reference_to_a_reasoning_item_returned_without_ciphertext_pins_its_deployment():
    returned: Final = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
        {"id": "resp_stored", "output": [{"type": "reasoning", "id": "rs_stored", "summary": []}]},
        "openai",
        {"model_info": {"id": "dep-2"}, "encrypted_content_affinity_enabled": True},
    )
    returned_output: Final = TypeAdapter(list[dict[str, object]]).validate_python(returned["output"])
    deployments: Final = [
        {"model_info": {"id": "dep-1"}, "litellm_params": {"model": "openai/gpt-5.1-codex"}},
        {"model_info": {"id": "dep-2"}, "litellm_params": {"model": "openai/gpt-5.1-codex"}},
    ]

    pinned: Final = await EncryptedContentAffinityCheck().async_filter_deployments(
        model="gpt-5.1-codex",
        healthy_deployments=deployments,
        messages=None,
        request_kwargs={
            "input": [{"type": "item_reference", "id": returned_output[0]["id"]}],
            "litellm_metadata": {},
        },
    )

    assert pinned == [deployments[1]]


@pytest.mark.asyncio
async def test_encrypted_content_affinity_preserves_litellm_metadata_for_responses():
    """
    For Responses API calls, litellm_metadata already exists.  The affinity
    check should set the flag there and preserve existing keys.
    """
    check = EncryptedContentAffinityCheck()
    deployments = [
        {"model_info": {"id": "dep-1"}, "litellm_params": {"model": "gpt-5.1-codex"}},
    ]
    request_kwargs = {
        "litellm_metadata": {"model_info": {"id": "dep-1"}},
    }

    await check.async_filter_deployments(
        model="gpt-5.1-codex",
        healthy_deployments=deployments,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert request_kwargs["litellm_metadata"]["encrypted_content_affinity_enabled"] is True
    assert request_kwargs["litellm_metadata"]["model_info"] == {"id": "dep-1"}


def test_encrypted_content_wrapping_empty_string():
    """
    Test that empty encrypted_content is handled gracefully.
    """
    model_id = "test-deployment"
    original_content = ""

    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(original_content, model_id)

    assert wrapped.startswith("litellm_enc:")

    (
        extracted_model_id,
        unwrapped,
    ) = ResponsesAPIRequestUtils.unwrap_encrypted_content_with_model_id(wrapped)

    assert extracted_model_id == model_id
    assert unwrapped == original_content


# ---------------------------------------------------------------------------
# LIT-2531: cross-model-group fallback via encryption boundary (api_base + api_key)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_affinity_falls_back_to_same_encryption_boundary_on_model_group_switch():
    """
    LIT-2531: Client starts a session on gpt-5.3-codex, follow-up switches to
    gpt-5.4 mid-chat (e.g. via Codex `model_migrations`). Affinity must pin to
    the gpt-5.4 deployment on the SAME Azure resource as the originating
    gpt-5.3-codex deployment -- otherwise Azure rejects the encrypted_content.
    """
    first_resp = _build_mock_response(
        output_items=[
            {
                "type": "reasoning",
                "id": "rs_encrypted_xyz",
                "status": "completed",
                "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
            },
        ],
        response_id="resp_first",
    )
    second_resp = _build_mock_response(
        output_items=[
            {
                "type": "message",
                "id": "msg_ok",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "answer"}],
            },
        ],
        response_id="resp_second",
    )

    ACCOUNT_A_BASE = "https://account-a.openai.azure.com/"
    ACCOUNT_A_KEY = "key-a"
    ACCOUNT_B_BASE = "https://account-b.openai.azure.com/"
    ACCOUNT_B_KEY = "key-b"

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.3-codex",
                "litellm_params": {
                    "model": "azure/gpt-5.3-codex",
                    "api_base": ACCOUNT_A_BASE,
                    "api_key": ACCOUNT_A_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.3-codex-account-a"},
            },
            {
                "model_name": "gpt-5.3-codex",
                "litellm_params": {
                    "model": "azure/gpt-5.3-codex",
                    "api_base": ACCOUNT_B_BASE,
                    "api_key": ACCOUNT_B_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.3-codex-account-b"},
            },
            {
                "model_name": "gpt-5.4",
                "litellm_params": {
                    "model": "azure/gpt-5.4",
                    "api_base": ACCOUNT_A_BASE,
                    "api_key": ACCOUNT_A_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.4-account-a"},
            },
            {
                "model_name": "gpt-5.4",
                "litellm_params": {
                    "model": "azure/gpt-5.4",
                    "api_base": ACCOUNT_B_BASE,
                    "api_key": ACCOUNT_B_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.4-account-b"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )

    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new_callable=AsyncMock,
        return_value=first_resp,
    ):
        r1 = await router.aresponses(model="gpt-5.3-codex", input="hi")

    origin_account = r1._hidden_params["model_id"].removeprefix("gpt-5.3-codex-")
    assert origin_account in ("account-a", "account-b")
    encoded_id = _extract_encoded_item_id(r1)
    assert encoded_id.startswith("encitem_")

    # Affinity narrows the candidate pool to the origin's account regardless of which one shuffle picks.
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new_callable=AsyncMock,
        return_value=second_resp,
    ):
        r2 = await router.aresponses(
            model="gpt-5.4",
            input=[
                {
                    "type": "reasoning",
                    "id": encoded_id,
                    "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
                },
            ],
        )

    assert r2._hidden_params["model_id"] == f"gpt-5.4-{origin_account}"


@pytest.mark.asyncio
async def test_affinity_falls_back_to_same_boundary_on_alias_switch():
    """
    LIT-2531 alias path: gpt-5.2-codex is a LiteLLM alias that points at the
    same underlying Azure model as gpt-5.3-codex. Different model_name groups
    in the router, so model_id-based pinning misses, but the encryption
    boundary (api_base + api_key) is identical -> follow-up must still pin.
    """
    first_resp = _build_mock_response(
        output_items=[
            {
                "type": "reasoning",
                "id": "rs_alias_xyz",
                "status": "completed",
                "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
            },
        ],
        response_id="resp_alias_first",
    )
    second_resp = _build_mock_response(
        output_items=[
            {
                "type": "message",
                "id": "msg_alias_ok",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            },
        ],
        response_id="resp_alias_second",
    )

    ACCOUNT_A_BASE = "https://account-a.openai.azure.com/"
    ACCOUNT_A_KEY = "key-a"
    ACCOUNT_B_BASE = "https://account-b.openai.azure.com/"
    ACCOUNT_B_KEY = "key-b"

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-5.3-codex",
                "litellm_params": {
                    "model": "azure/gpt-5.3-codex",
                    "api_base": ACCOUNT_A_BASE,
                    "api_key": ACCOUNT_A_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.3-codex-account-a"},
            },
            {
                "model_name": "gpt-5.3-codex",
                "litellm_params": {
                    "model": "azure/gpt-5.3-codex",
                    "api_base": ACCOUNT_B_BASE,
                    "api_key": ACCOUNT_B_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.3-codex-account-b"},
            },
            {
                "model_name": "gpt-5.2-codex",
                "litellm_params": {
                    "model": "azure/gpt-5.3-codex",
                    "api_base": ACCOUNT_A_BASE,
                    "api_key": ACCOUNT_A_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.2-codex-account-a"},
            },
            {
                "model_name": "gpt-5.2-codex",
                "litellm_params": {
                    "model": "azure/gpt-5.3-codex",
                    "api_base": ACCOUNT_B_BASE,
                    "api_key": ACCOUNT_B_KEY,
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "gpt-5.2-codex-account-b"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )

    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new_callable=AsyncMock,
        return_value=first_resp,
    ):
        r1 = await router.aresponses(model="gpt-5.3-codex", input="hi")

    origin_account = r1._hidden_params["model_id"].removeprefix("gpt-5.3-codex-")
    assert origin_account in ("account-a", "account-b")
    encoded_id = _extract_encoded_item_id(r1)
    assert encoded_id.startswith("encitem_")

    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new_callable=AsyncMock,
        return_value=second_resp,
    ):
        r2 = await router.aresponses(
            model="gpt-5.2-codex",
            input=[
                {
                    "type": "reasoning",
                    "id": encoded_id,
                    "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
                },
            ],
        )

    assert r2._hidden_params["model_id"] == f"gpt-5.2-codex-{origin_account}"


def test_boundary_fallback_no_router_ref_returns_empty():
    """
    Standalone use (no router wired in) -> the boundary lookup short-circuits
    to ``[]`` instead of crashing on ``None.registry()``.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    check = EncryptedContentAffinityCheck(ctx=None)
    healthy = [
        {
            "model_info": {"id": "dep-1"},
            "litellm_params": {"api_base": "https://x", "api_key": "k"},
        }
    ]
    matches, originating = check._find_deployments_on_same_encryption_boundary(
        healthy_deployments=healthy,
        model_id="dep-2",
    )
    assert matches == []
    assert originating is None


def test_boundary_fallback_originating_deployment_removed_returns_empty():
    """
    If the originating deployment has been removed from the router (e.g. via
    /model/delete), ``ctx.registry().deployment`` returns None and we return [] so
    the caller falls back to the full healthy_deployments list.
    """
    from unittest.mock import MagicMock

    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    mock_ctx = MagicMock()
    mock_ctx.registry.return_value.deployment.return_value = None

    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    healthy = [
        {
            "model_info": {"id": "dep-1"},
            "litellm_params": {"api_base": "https://x", "api_key": "k"},
        }
    ]
    matches, originating = check._find_deployments_on_same_encryption_boundary(
        healthy_deployments=healthy,
        model_id="dep-removed",
    )
    assert matches == []
    assert originating is None
    mock_ctx.registry().deployment.assert_called_once_with("dep-removed")


def test_boundary_key_accepts_pydantic_litellm_params_instance():
    """
    Regression: ``_encryption_boundary_key`` must accept any object exposing
    dict-style ``.get()`` (incl. ``LiteLLM_Params`` Pydantic instances) — not
    just plain dicts.

    A stricter ``isinstance(dict)`` guard would silently return ``None`` for a
    ``LiteLLM_Params`` value, drop the deployment from boundary matching, and
    fall back to the full pool — which is the exact ``invalid_encrypted_content``
    failure this check exists to prevent.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )
    from litellm.types.router import LiteLLM_Params

    pydantic_params = LiteLLM_Params(
        model="azure/gpt-5.3-codex",
        api_base="https://mateo-resource.openai.azure.com",
        api_key="fake-azure-resource-key-a",
    )
    plain_params = {
        "model": "azure/gpt-5.3-codex",
        "api_base": "https://mateo-resource.openai.azure.com",
        "api_key": "fake-azure-resource-key-a",
    }

    pydantic_key = EncryptedContentAffinityCheck._encryption_boundary_key(pydantic_params)
    plain_key = EncryptedContentAffinityCheck._encryption_boundary_key(plain_params)

    assert pydantic_key is not None
    assert pydantic_key == plain_key


def test_boundary_key_resolves_missing_values_from_named_credential():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    with patch.object(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="account-a",
                credential_values={
                    "api_base": "https://account-a.example.com",
                    "api_key": "credential-key-a",
                },
                credential_info={},
            )
        ],
    ):
        boundary = EncryptedContentAffinityCheck._encryption_boundary_key({"litellm_credential_name": "account-a"})

    assert boundary is not None
    assert boundary == EncryptedContentAffinityCheck._encryption_boundary_key(
        {"api_base": "https://account-a.example.com", "api_key": "credential-key-a"}
    )
    assert boundary != EncryptedContentAffinityCheck._encryption_boundary_key(
        {"api_base": "https://account-a.example.com", "api_key": "credential-key-b"}
    )


@pytest.mark.parametrize(
    "deployment_values",
    [
        pytest.param({"api_base": "https://deployment.example.com", "api_key": "deployment-key"}, id="set values"),
        pytest.param({"api_base": "", "api_key": ""}, id="empty values"),
    ],
)
@pytest.mark.usefixtures("no_process_wide_api_base")
def test_boundary_key_resolves_named_credential_values_the_way_the_request_does(
    monkeypatch: pytest.MonkeyPatch, deployment_values: dict[str, str]
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )
    from litellm.utils import with_named_credential

    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    deployment: Final = {"model": "openai/gpt-5.5", **deployment_values, "litellm_credential_name": "account-a"}
    with patch.object(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="account-a",
                credential_values={
                    "api_base": "https://credential.example.com",
                    "api_key": "credential-key-a",
                },
                credential_info={},
            )
        ],
    ):
        boundary: Final = EncryptedContentAffinityCheck._encryption_boundary_key(deployment)
        sent_params: Final = with_named_credential(deployment)

    assert boundary is not None
    assert boundary == EncryptedContentAffinityCheck._encryption_boundary_key(
        {key: value for key, value in sent_params.items() if key != "litellm_credential_name"}
    )


def test_boundary_fallback_matches_deployments_with_same_named_credential_values():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    with patch.object(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="account-a",
                credential_values={
                    "api_base": "https://account-a.example.com",
                    "api_key": "credential-key-a",
                },
                credential_info={},
            ),
            CredentialItem(
                credential_name="account-a-peer",
                credential_values={
                    "api_base": "https://account-a.example.com",
                    "api_key": "credential-key-a",
                },
                credential_info={},
            ),
            CredentialItem(
                credential_name="account-b",
                credential_values={
                    "api_base": "https://account-b.example.com",
                    "api_key": "credential-key-b",
                },
                credential_info={},
            ),
        ],
    ):
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-5.3-codex",
                    "litellm_params": {
                        "model": "azure/gpt-5.3-codex",
                        "litellm_credential_name": "account-a",
                    },
                    "model_info": {"id": "origin"},
                }
            ],
            num_retries=0,
        )
        check = EncryptedContentAffinityCheck(ctx=RoutingContext(router))
        healthy_deployments = [
            {
                "model_info": {"id": "peer-same-boundary"},
                "litellm_params": {
                    "model": "azure/gpt-5.4",
                    "litellm_credential_name": "account-a-peer",
                },
            },
            {
                "model_info": {"id": "peer-different-boundary"},
                "litellm_params": {
                    "model": "azure/gpt-5.4",
                    "litellm_credential_name": "account-b",
                },
            },
        ]

        matches, originating = check._find_deployments_on_same_encryption_boundary(
            healthy_deployments=healthy_deployments,
            model_id="origin",
        )

    assert originating is not None
    assert [deployment["model_info"]["id"] for deployment in matches] == ["peer-same-boundary"]


def test_boundary_key_rejects_non_dict_like_inputs():
    """
    Inputs that don't expose ``.get()`` (None, lists, strings, ints) -> None.
    Guards against accidentally treating a stray non-dict-like value as a
    valid boundary.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    for bad in (None, [], "not a dict", 42, object()):
        assert EncryptedContentAffinityCheck._encryption_boundary_key(bad) is None

    assert EncryptedContentAffinityCheck._encryption_boundary_key({"api_base": "", "api_key": "k"}) is None
    assert EncryptedContentAffinityCheck._encryption_boundary_key({"api_base": "https://x"}) is None


# ---------------------------------------------------------------------------
# Degraded dispatch when the originating deployment is unavailable and no boundary peer
# ---------------------------------------------------------------------------


def _make_originating_mock(api_base: str, api_key: str, model_name: str = "gpt-5.4"):
    from unittest.mock import MagicMock

    originating = MagicMock()
    originating.model_name = model_name
    originating.litellm_params.model_dump.return_value = {
        "api_base": api_base,
        "api_key": api_key,
    }
    return originating


def _make_router_mock_with_cooldown(
    originating,
    cooldown_entries: list[tuple] | None = None,
    routed_group_model_ids: list[str] | None = None,
):
    """
    Build a MagicMock routing context whose ``health().cooldowns.async_get_active_cooldowns``
    returns ``cooldown_entries`` (defaulting to ``[]`` — no active cooldown), and
    whose ``registry().names(model, kind="route_candidates")`` returns ``routed_group_model_ids``
    (the deployment ids the router resolves for the routed model; defaulting to ``[]``
    — origin absent from the routed group, i.e. a tier change).
    """
    from unittest.mock import AsyncMock, MagicMock

    mock_ctx = MagicMock()
    mock_ctx.registry.return_value.deployment.return_value = originating
    mock_ctx.health.return_value.cooldowns.async_get_active_cooldowns = AsyncMock(
        return_value=list(cooldown_entries or [])
    )
    mock_ctx.registry.return_value.names.return_value = frozenset(routed_group_model_ids or [])
    return mock_ctx


@pytest.mark.asyncio
async def test_affinity_strips_and_dispatches_when_origin_cooled_for_non_429():
    """
    Originating deployment is in the router config, in cooldown for a non-429
    cause (e.g. a 500), and no boundary peer is configured. The check must
    degrade: strip the encrypted reasoning and dispatch to the healthy pool
    rather than failing the request.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock("https://account-a.openai.azure.com/", "key-a")
    mock_ctx = _make_router_mock_with_cooldown(
        originating,
        cooldown_entries=[
            (
                "deployment-a-cooled",
                {
                    "exception_received": "boom",
                    "status_code": "500",
                    "timestamp": time.time(),
                    "cooldown_time": 60.0,
                },
            )
        ],
        routed_group_model_ids=["deployment-a-cooled", "deployment-b"],
    )

    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-a-cooled", "rs_test")
    healthy_only_b = [
        {
            "model_info": {"id": "deployment-b"},
            "model_name": "gpt-5.4",
            "litellm_params": {
                "api_base": "https://account-b.openai.azure.com/",
                "api_key": "key-b",
                "model": "azure/gpt-5.4",
            },
        }
    ]
    request_kwargs = {
        "input": [
            {
                "id": encoded_id,
                "type": "reasoning",
                "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                    "gAAAAA-blob", "deployment-a-cooled"
                ),
            }
        ],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=healthy_only_b,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is healthy_only_b
    assert not any(isinstance(item, dict) and item.get("encrypted_content") for item in request_kwargs["input"])


@pytest.mark.asyncio
async def test_affinity_strips_and_dispatches_when_origin_cooled_for_429():
    """
    Originating deployment is in cooldown specifically because of a 429 and no
    boundary peer is configured. The check degrades the same way: strip the
    encrypted reasoning and dispatch to the healthy pool rather than surfacing
    a rate-limit error to the caller.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock("https://account-a.openai.azure.com/", "key-a")
    cooldown_started = time.time() - 5.0
    mock_ctx = _make_router_mock_with_cooldown(
        originating,
        cooldown_entries=[
            (
                "deployment-a-cooled-429",
                {
                    "exception_received": "rate limited",
                    "status_code": "429",
                    "timestamp": cooldown_started,
                    "cooldown_time": 60.0,
                },
            )
        ],
        routed_group_model_ids=["deployment-a-cooled-429", "deployment-b"],
    )

    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-a-cooled-429", "rs_test")
    healthy_only_b = [
        {
            "model_info": {"id": "deployment-b"},
            "model_name": "gpt-5.4",
            "litellm_params": {
                "api_base": "https://account-b.openai.azure.com/",
                "api_key": "key-b",
                "model": "azure/gpt-5.4",
            },
        }
    ]
    request_kwargs = {
        "input": [{"id": encoded_id, "type": "reasoning"}],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=healthy_only_b,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is healthy_only_b


@pytest.mark.asyncio
async def test_affinity_strips_and_dispatches_when_origin_filtered_without_cooldown_entry():
    """
    Originating deployment is configured but absent from healthy_deployments
    with no active cooldown entry and no boundary peer. The check degrades:
    strip the encrypted reasoning and dispatch to the healthy pool.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock("https://account-a.openai.azure.com/", "key-a")
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["deployment-a-filtered", "deployment-b"]
    )

    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-a-filtered", "rs_test")
    healthy_only_b = [
        {
            "model_info": {"id": "deployment-b"},
            "model_name": "gpt-5.4",
            "litellm_params": {
                "api_base": "https://account-b.openai.azure.com/",
                "api_key": "key-b",
                "model": "azure/gpt-5.4",
            },
        }
    ]
    request_kwargs = {
        "input": [{"id": encoded_id, "type": "reasoning"}],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=healthy_only_b,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is healthy_only_b


@pytest.mark.asyncio
async def test_affinity_serves_sibling_when_candidate_origin_has_no_boundary_peer():
    """
    Regression for the multi-region group where every deployment has a distinct
    api_base: the origin is still a routed-group candidate but absent from
    healthy_deployments, and no (api_base, api_key) peer exists. The turn must
    degrade on a sibling with its encrypted reasoning stripped, not fail.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock("https://region-a.example.com/v1", "shared-key")
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["region-a", "region-b", "region-c"]
    )
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "region-a")
    siblings = [
        {
            "model_info": {"id": "region-b"},
            "model_name": "gpt-5.4",
            "litellm_params": {"api_base": "https://region-b.example.com/v1", "api_key": "shared-key"},
        },
        {
            "model_info": {"id": "region-c"},
            "model_name": "gpt-5.4",
            "litellm_params": {"api_base": "https://region-c.example.com/v1", "api_key": "shared-key"},
        },
    ]
    request_kwargs = {
        "litellm_metadata": {},
        "input": [
            {"role": "user", "content": "why is the sky blue?"},
            {
                "type": "reasoning",
                "id": ResponsesAPIRequestUtils._build_encrypted_item_id("region-a", "rs_test"),
                "encrypted_content": wrapped,
                "summary": [{"type": "summary_text", "text": "scattering"}],
            },
            {"role": "user", "content": "and sunsets?"},
        ],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=siblings,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is siblings
    assert request_kwargs["input"][1] == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "scattering"}],
    }


@pytest.mark.asyncio
async def test_affinity_strips_and_dispatches_when_origin_is_unknown_or_removed():
    """
    A removed deployment, or a forged/unknown affinity marker, resolves to no
    originating deployment. It is handled like a cross-group origin: the encrypted
    reasoning is stripped and the request dispatches with its readable history,
    rather than returning a distinguishable error. That uniform handling denies an
    authenticated caller a deployment-id existence oracle, an existing cross-group id
    and a nonexistent id both strip and proceed, so responses cannot be told apart.
    The membership lookup is skipped entirely when the origin is unknown.
    """
    from unittest.mock import MagicMock

    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    mock_ctx = MagicMock()
    mock_ctx.registry.return_value.deployment.return_value = None

    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-removed")
    routed_pool = [
        {
            "model_info": {"id": "deployment-b"},
            "model_name": "gpt-5.4",
            "litellm_params": {
                "api_base": "https://account-b.openai.azure.com/",
                "api_key": "key-b",
                "model": "azure/gpt-5.4",
            },
        }
    ]
    request_kwargs = {
        "litellm_metadata": {},
        "input": [
            {"role": "user", "content": "why is the sky blue?"},
            {
                "type": "reasoning",
                "encrypted_content": wrapped,
                "summary": [{"type": "summary_text", "text": "scattering"}],
            },
            {"role": "user", "content": "and sunsets?"},
        ],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=routed_pool,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is routed_pool
    assert not any(isinstance(item, dict) and item.get("encrypted_content") for item in request_kwargs["input"])
    mock_ctx.registry().names.assert_not_called()


@pytest.mark.asyncio
async def test_affinity_does_not_raise_when_boundary_peer_available():
    """
    Even when the originating deployment is filtered out, if a peer on the
    same (api_base, api_key) is in healthy_deployments, the boundary-match
    path must succeed silently — no exception.
    """
    from unittest.mock import MagicMock

    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = MagicMock()
    originating.litellm_params.model_dump.return_value = {
        "api_base": "https://account-a.openai.azure.com/",
        "api_key": "key-a",
    }
    mock_ctx = MagicMock()
    mock_ctx.registry.return_value.deployment.return_value = originating

    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-a", "rs_test")
    peer = {
        "model_info": {"id": "deployment-a-peer"},
        "litellm_params": {
            "api_base": "https://account-a.openai.azure.com/",
            "api_key": "key-a",
            "model": "azure/gpt-5.4",
        },
    }
    request_kwargs = {
        "input": [{"id": encoded_id, "type": "reasoning"}],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=[peer],
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result == [peer]
    assert request_kwargs.get("_encrypted_content_affinity_pinned") is True


@pytest.mark.asyncio
async def test_model_group_affinity_config_enables_encrypted_content_affinity():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    model_group = "openai.gpt-5.1-codex"
    target_deployment = {
        "model_name": model_group,
        "litellm_params": {"model": "openai/gpt-5.1-codex"},
        "model_info": {"id": "deployment-b"},
    }
    healthy_deployments = [
        {
            "model_name": model_group,
            "litellm_params": {"model": "openai/gpt-5.1-codex"},
            "model_info": {"id": "deployment-a"},
        },
        target_deployment,
    ]
    encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-b", "rs_test")
    request_kwargs = {
        "input": [{"type": "reasoning", "id": encoded_id}],
        "litellm_metadata": {},
    }
    check = EncryptedContentAffinityCheck(
        enable_global_affinity=False,
        model_group_affinity_config={
            model_group: ["encrypted_content_affinity"],
        },
    )

    filtered = await check.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert filtered == [target_deployment]
    assert request_kwargs["litellm_metadata"]["encrypted_content_affinity_enabled"]
    assert request_kwargs.get("_encrypted_content_affinity_pinned") is True


@pytest.mark.asyncio
async def test_model_group_affinity_config_does_not_disable_global_encrypted_content_affinity():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    model_group = "openai.gpt-5.1-codex"
    target_deployment = {
        "model_name": model_group,
        "litellm_params": {"model": "openai/gpt-5.1-codex"},
        "model_info": {"id": "deployment-b"},
    }
    healthy_deployments = [
        {
            "model_name": model_group,
            "litellm_params": {"model": "openai/gpt-5.1-codex"},
            "model_info": {"id": "deployment-a"},
        },
        target_deployment,
    ]
    encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-b", "rs_test")
    request_kwargs = {
        "input": [{"type": "reasoning", "id": encoded_id}],
        "litellm_metadata": {},
    }
    check = EncryptedContentAffinityCheck(
        enable_global_affinity=True,
        model_group_affinity_config={
            model_group: ["deployment_affinity"],
        },
    )

    filtered = await check.async_filter_deployments(
        model=model_group,
        healthy_deployments=healthy_deployments,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert filtered == [target_deployment]
    assert request_kwargs["litellm_metadata"]["encrypted_content_affinity_enabled"]
    assert request_kwargs.get("_encrypted_content_affinity_pinned") is True


@pytest.mark.asyncio
async def test_model_group_encrypted_content_affinity_overrides_global_deployment_affinity():
    from litellm.router_utils.pre_call_checks.deployment_affinity_check import (
        DeploymentAffinityCheck,
    )
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    model_group = "openai.gpt-5.1-codex"
    user_api_key_hash = "test-user-key"
    deployment_a = {
        "model_name": model_group,
        "litellm_params": {
            "model": "openai/gpt-5.1-codex",
            "api_key": "mock-api-key-a",
        },
        "model_info": {"id": "deployment-a"},
    }
    deployment_b = {
        "model_name": model_group,
        "litellm_params": {
            "model": "openai/gpt-5.1-codex",
            "api_key": "mock-api-key-b",
        },
        "model_info": {"id": "deployment-b"},
    }
    router = litellm.Router(
        model_list=[deployment_a, deployment_b],
        optional_pre_call_checks=["deployment_affinity"],
        model_group_affinity_config={
            model_group: ["encrypted_content_affinity"],
        },
        num_retries=0,
    )

    try:
        callbacks = router.optional_callbacks or []
        deployment_callback = next(cb for cb in callbacks if isinstance(cb, DeploymentAffinityCheck))
        encrypted_content_callback = next(cb for cb in callbacks if isinstance(cb, EncryptedContentAffinityCheck))
        assert callbacks.index(encrypted_content_callback) < callbacks.index(deployment_callback)
        assert encrypted_content_callback.enable_global_affinity is False

        cache_key = DeploymentAffinityCheck.get_affinity_cache_key(
            model_group=model_group,
            user_key=user_api_key_hash,
        )
        await deployment_callback.pins.set(cache_key, {"model_id": "deployment-a"}, 60)
        encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-b", "rs_test")
        request_kwargs = {
            "input": [
                {
                    "type": "reasoning",
                    "id": encoded_id,
                    "encrypted_content": "gAAAAABpnW_yEYmSNEyOG...",
                }
            ],
            "metadata": {"user_api_key_hash": user_api_key_hash},
            "litellm_metadata": {},
        }

        after_deployment_affinity = await deployment_callback.async_filter_deployments(
            model=model_group,
            healthy_deployments=[deployment_a, deployment_b],
            messages=None,
            request_kwargs=request_kwargs,
        )
        assert after_deployment_affinity == [deployment_a, deployment_b]

        after_encrypted_content_affinity = await encrypted_content_callback.async_filter_deployments(
            model=model_group,
            healthy_deployments=after_deployment_affinity,
            messages=None,
            request_kwargs=request_kwargs,
        )

        assert after_encrypted_content_affinity == [deployment_b]
        assert request_kwargs.get("_encrypted_content_affinity_pinned") is True
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turn_settings", ["", "litellm_turn_settings:eyJ2IjoxfQ;"], ids=["plain-signature", "signature-with-turn-settings"]
)
async def test_encrypted_content_affinity_pins_anthropic_messages_replayed_through_the_bridge(turn_settings: str):
    """
    Claude Code behind /v1/messages replays the encrypted reasoning the bridge packed
    into a thinking block's signature (or a redacted block's data). The pin has to be
    read from those blocks because the bridge builds the Responses `input` only after
    the router has picked a deployment.
    """
    check = EncryptedContentAffinityCheck()
    deployments = [
        {"model_info": {"id": "openai-org-a"}, "litellm_params": {"model": "openai/gpt-5.1"}},
        {"model_info": {"id": "openai-org-b"}, "litellm_params": {"model": "openai/gpt-5.1"}},
    ]
    request_kwargs = {"model": "gpt-5.1"}

    pinned = await check.async_filter_deployments(
        model="gpt-5.1",
        healthy_deployments=deployments,
        messages=_bridge_replayed_anthropic_messages(minted_by="openai-org-b", turn_settings=turn_settings),
        request_kwargs=request_kwargs,
    )

    assert [d["model_info"]["id"] for d in pinned] == ["openai-org-b"]
    assert request_kwargs["_encrypted_content_affinity_pinned"] is True


def _bridge_replayed_anthropic_messages(minted_by: str, turn_settings: str = "") -> list:
    wrapped = turn_settings + ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA_turn_one", minted_by)
    return [
        {"role": "user", "content": "Solve the zebra puzzle"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Anthropic minted this one", "signature": "ErcCCpIBCBEYAipA"},
                {"type": "redacted_thinking", "data": f"litellm_encrypted_reasoning:{wrapped}"},
                {
                    "type": "thinking",
                    "thinking": "The bridge packed this one",
                    "signature": f"litellm_encrypted_reasoning:{wrapped}",
                },
                {"type": "text", "text": "The zebra owner lives in the green house."},
            ],
        },
        {"role": "user", "content": "And who drinks water?"},
    ]


@pytest.mark.asyncio
async def test_encrypted_content_affinity_strips_bridge_reasoning_from_messages_routed_to_another_group():
    """
    The /v1/messages twin of the tier-change case: the routed group holds no deployment
    of the org that minted the reasoning, so the bridge-tagged blocks are dropped whole
    and the request dispatches to the routed pool. No unsigned thinking block may be left
    behind: Anthropic and Bedrock reject a thinking block with a missing signature the
    same way they reject a foreign one.
    """
    originating = _make_originating_mock(None, "key-a", model_name="gpt-reasoning-tier")
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["openai-org-b"]
    )
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    routed_pool = [{"model_info": {"id": "openai-org-b"}, "litellm_params": {"model": "openai/gpt-5-nano"}}]
    messages = _bridge_replayed_anthropic_messages(minted_by="openai-org-a")
    assistant_content = messages[1]["content"]
    request_kwargs = {"model": "gpt-5.1"}

    result = await check.async_filter_deployments(
        model="gpt-simple-tier",
        healthy_deployments=routed_pool,
        messages=messages,
        request_kwargs=request_kwargs,
    )

    assert result is routed_pool
    assert "_encrypted_content_affinity_pinned" not in request_kwargs
    assert messages[1]["content"] is assistant_content
    assert assistant_content == [
        {"type": "thinking", "thinking": "Anthropic minted this one", "signature": "ErcCCpIBCBEYAipA"},
        {"type": "text", "text": "The zebra owner lives in the green house."},
    ]
    assert all(block["signature"] for block in assistant_content if block["type"] == "thinking")


class TestStripEncryptedReasoningFromInput:
    def test_keeps_summary_and_drops_encrypted_content_and_id(self):
        wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-a")
        encoded_id = ResponsesAPIRequestUtils._build_encrypted_item_id("deployment-a", "rs_1")
        request_input = [
            {"role": "user", "content": "first turn"},
            {
                "type": "reasoning",
                "id": encoded_id,
                "encrypted_content": wrapped,
                "summary": [{"type": "summary_text", "text": "thought about it"}],
            },
            {"type": "reasoning", "id": encoded_id, "encrypted_content": wrapped},
            {"type": "reasoning", "encrypted_content": wrapped, "summary": []},
            {"type": "message", "id": "msg_1", "role": "assistant", "content": "hi"},
            {"role": "user", "content": "second turn"},
        ]
        ResponsesAPIRequestUtils.strip_encrypted_reasoning_from_input(request_input)
        assert request_input == [
            {"role": "user", "content": "first turn"},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "thought about it"}],
            },
            {"type": "message", "id": "msg_1", "role": "assistant", "content": "hi"},
            {"role": "user", "content": "second turn"},
        ]

    def test_keeps_string_form_summary_when_stripping(self):
        wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-a")
        request_input = [
            {"type": "reasoning", "encrypted_content": wrapped, "summary": "plain string thought"},
            {
                "type": "reasoning",
                "encrypted_content": wrapped,
                "content": [{"type": "output_text", "text": "in content"}],
            },
            {"type": "reasoning", "encrypted_content": wrapped, "summary": "", "content": []},
        ]
        ResponsesAPIRequestUtils.strip_encrypted_reasoning_from_input(request_input)
        assert request_input == [
            {"type": "reasoning", "summary": "plain string thought"},
            {"type": "reasoning", "content": [{"type": "output_text", "text": "in content"}]},
        ]

    def test_leaves_input_untouched_when_no_encrypted_reasoning(self):
        request_input = [
            {"role": "user", "content": "first turn"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "no blob here"}]},
            {"role": "user", "content": "second turn"},
        ]
        before = [dict(item) for item in request_input]
        ResponsesAPIRequestUtils.strip_encrypted_reasoning_from_input(request_input)
        assert request_input == before

    def test_strips_only_items_selected_by_predicate(self):
        wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-a")
        request_input = [
            {"type": "reasoning", "id": "keep", "encrypted_content": wrapped, "summary": "keep"},
            {"type": "reasoning", "id": "strip", "encrypted_content": wrapped, "summary": "strip"},
        ]

        ResponsesAPIRequestUtils.strip_encrypted_reasoning_from_input(
            request_input, should_strip=lambda item: item.get("id") == "strip"
        )

        assert request_input == [
            {"type": "reasoning", "id": "keep", "encrypted_content": wrapped, "summary": "keep"},
            {"type": "reasoning", "summary": "strip"},
        ]


@pytest.mark.asyncio
async def test_real_router_selection_keeps_origin_reasoning_and_strips_foreign_origin():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-openai",
                "litellm_params": {
                    "model": "openai/gpt-5.1-codex",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "key-openai",
                },
                "model_info": {"id": "dep-openai"},
            },
            {
                "model_name": "gpt-azure",
                "litellm_params": {
                    "model": "azure/gpt-5.1-codex",
                    "api_base": "https://res-b.openai.azure.com/",
                    "api_key": "key-azure",
                    "api_version": "2025-04-01-preview",
                },
                "model_info": {"id": "dep-azure"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    openai_item_id = ResponsesAPIRequestUtils._build_encrypted_item_id("dep-openai", "rs-openai")
    azure_item_id = ResponsesAPIRequestUtils._build_encrypted_item_id("dep-azure", "rs-azure")
    openai_wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-openai", "dep-openai")
    azure_wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-azure", "dep-azure")
    request_input = [
        {"type": "message", "role": "user", "content": "first question"},
        {
            "type": "reasoning",
            "id": openai_item_id,
            "encrypted_content": openai_wrapped,
            "summary": [{"type": "summary_text", "text": "openai summary"}],
        },
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "first answer"}]},
        {"type": "message", "role": "user", "content": "second question"},
        {
            "type": "reasoning",
            "id": azure_item_id,
            "encrypted_content": azure_wrapped,
            "summary": [{"type": "summary_text", "text": "azure summary"}],
        },
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "second answer"}]},
        {"type": "message", "role": "user", "content": "third question"},
    ]

    request_kwargs = {"input": request_input, "store": False}
    try:
        deployment = await router.async_get_available_deployment(
            model="gpt-openai", request_kwargs=request_kwargs, input=request_kwargs["input"]
        )

        assert deployment["model_info"]["id"] == "dep-openai"
        assert deployment["litellm_params"]["model"] == "openai/gpt-5.1-codex"
        assert deployment["litellm_params"]["api_base"] == "https://api.openai.com/v1"
        assert request_kwargs["input"] == [
            {"type": "message", "role": "user", "content": "first question"},
            {
                "type": "reasoning",
                "id": openai_item_id,
                "encrypted_content": openai_wrapped,
                "summary": [{"type": "summary_text", "text": "openai summary"}],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "first answer"}]},
            {"type": "message", "role": "user", "content": "second question"},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "azure summary"}],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "second answer"}]},
            {"type": "message", "role": "user", "content": "third question"},
        ]
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_affinity_pin_yields_to_the_fallback_hops_target_order_and_strips_the_origins_reasoning():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "openai/gpt-6-astra",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "key-openai",
                    "order": 1,
                },
                "model_info": {"id": "dep-openai"},
            },
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "bedrock_mantle/openai.gpt-6-astra",
                    "api_base": "https://bedrock-mantle.us-east-1.api.aws",
                    "api_key": "key-mantle",
                    "order": 2,
                },
                "model_info": {"id": "dep-mantle"},
            },
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    openai_wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-openai", "dep-openai")

    def history() -> list:
        return [
            {"type": "message", "role": "user", "content": "first question"},
            {
                "type": "reasoning",
                "encrypted_content": openai_wrapped,
                "summary": [{"type": "summary_text", "text": "openai summary"}],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "first answer"}]},
            {"type": "message", "role": "user", "content": "second question"},
        ]

    try:
        first_attempt = {"input": history(), "store": False}
        pinned = await router.async_get_available_deployment(
            model="gpt-6-astra", request_kwargs=first_attempt, input=first_attempt["input"]
        )
        assert pinned["model_info"]["id"] == "dep-openai"
        assert first_attempt["input"] == history()

        hop = {"input": history(), "store": False, "_target_order": 2, "fallback_depth": 1}
        hop_deployment = await router.async_get_available_deployment(
            model="gpt-6-astra", request_kwargs=hop, input=hop["input"]
        )
        assert hop_deployment["model_info"]["id"] == "dep-mantle"
        assert hop["input"] == [
            {"type": "message", "role": "user", "content": "first question"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "openai summary"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "first answer"}]},
            {"type": "message", "role": "user", "content": "second question"},
        ]
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_affinity_keeps_mixed_origins_on_the_same_encryption_boundary():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    shared_api_base = "https://account-a.openai.azure.com/"
    shared_api_key = "shared-key"
    origin_d2 = _make_originating_mock(shared_api_base, shared_api_key)
    mock_ctx = _make_router_mock_with_cooldown(origin_d2, cooldown_entries=[], routed_group_model_ids=["d1", "d2"])
    deployment_d1 = {
        "model_info": {"id": "d1"},
        "litellm_params": {"api_base": shared_api_base, "api_key": shared_api_key},
    }
    deployment_d2 = {
        "model_info": {"id": "d2"},
        "litellm_params": {"api_base": shared_api_base, "api_key": shared_api_key},
    }
    d2_item = {
        "type": "reasoning",
        "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-d2", "d2"),
        "summary": [{"type": "summary_text", "text": "second origin"}],
    }
    request_kwargs = {
        "input": [
            {
                "type": "reasoning",
                "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-d1", "d1"),
                "summary": [{"type": "summary_text", "text": "first origin"}],
            },
            d2_item.copy(),
        ]
    }
    mock_ctx.registry.return_value.deployment.side_effect = lambda model_id: origin_d2 if model_id == "d2" else None
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=[deployment_d1, deployment_d2],
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result == [deployment_d1]
    assert request_kwargs["input"][1] == d2_item


@pytest.mark.asyncio
async def test_boundary_pin_strips_reasoning_from_a_different_origin():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    origin_a = _make_originating_mock("https://account-a.openai.azure.com/", "key-a")
    origin_b = _make_originating_mock("https://account-b.openai.azure.com/", "key-b")
    mock_ctx = _make_router_mock_with_cooldown(origin_a, cooldown_entries=[], routed_group_model_ids=["peer-a"])
    mock_ctx.registry.return_value.deployment.side_effect = lambda model_id: {
        "origin-a": origin_a,
        "origin-b": origin_b,
    }.get(model_id)
    peer_a = {
        "model_info": {"id": "peer-a"},
        "litellm_params": {"api_base": "https://account-a.openai.azure.com/", "api_key": "key-a"},
    }
    request_kwargs = {
        "input": [
            {
                "type": "reasoning",
                "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                    "blob-origin-a", "origin-a"
                ),
                "summary": [{"type": "summary_text", "text": "origin A summary"}],
            },
            {
                "type": "reasoning",
                "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                    "blob-origin-b", "origin-b"
                ),
                "summary": [{"type": "summary_text", "text": "origin B summary"}],
            },
        ]
    }
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=[peer_a],
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result == [peer_a]
    assert request_kwargs["input"] == [
        {
            "type": "reasoning",
            "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                "blob-origin-a", "origin-a"
            ),
            "summary": [{"type": "summary_text", "text": "origin A summary"}],
        },
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "origin B summary"}]},
    ]


@pytest.mark.asyncio
async def test_affinity_keeps_only_anthropic_reasoning_from_the_pinned_origin():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    origin_a = _make_originating_mock("https://account-a.openai.azure.com/", "key-a")
    origin_b = _make_originating_mock("https://account-b.openai.azure.com/", "key-b")
    mock_ctx = _make_router_mock_with_cooldown(origin_b, cooldown_entries=[], routed_group_model_ids=["origin-a"])
    mock_ctx.registry.return_value.deployment.side_effect = lambda model_id: {
        "origin-a": origin_a,
        "origin-b": origin_b,
    }.get(model_id)
    deployment_a = {
        "model_info": {"id": "origin-a"},
        "litellm_params": {"api_base": "https://account-a.openai.azure.com/", "api_key": "key-a"},
    }
    deployment_b = {
        "model_info": {"id": "origin-b"},
        "litellm_params": {"api_base": "https://account-b.openai.azure.com/", "api_key": "key-b"},
    }
    messages = _bridge_replayed_anthropic_messages(minted_by="origin-a")
    foreign_messages = _bridge_replayed_anthropic_messages(minted_by="origin-b")
    assistant_content = messages[1]["content"]
    assistant_content.insert(3, foreign_messages[1]["content"][1])
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=[deployment_a, deployment_b],
        messages=messages,
        request_kwargs={"model": "gpt-5.4"},
    )

    assert result == [deployment_a]
    assert messages[1]["content"] is assistant_content
    assert assistant_content == [
        {"type": "thinking", "thinking": "Anthropic minted this one", "signature": "ErcCCpIBCBEYAipA"},
        {
            "type": "redacted_thinking",
            "data": (
                "litellm_encrypted_reasoning:"
                f"{ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id('gAAAAA_turn_one', 'origin-a')}"
            ),
        },
        {
            "type": "thinking",
            "thinking": "The bridge packed this one",
            "signature": (
                "litellm_encrypted_reasoning:"
                f"{ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id('gAAAAA_turn_one', 'origin-a')}"
            ),
        },
        {"type": "text", "text": "The zebra owner lives in the green house."},
    ]


@pytest.mark.asyncio
async def test_affinity_strips_unknown_origins_but_leaves_unmarked_encrypted_content():
    from unittest.mock import MagicMock

    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    mock_ctx = MagicMock()
    mock_ctx.registry.return_value.deployment.return_value = None
    deployment_a = {
        "model_info": {"id": "origin-a"},
        "litellm_params": {"api_base": "https://account-a.openai.azure.com/", "api_key": "key-a"},
    }
    openai_item = {
        "type": "reasoning",
        "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-a", "origin-a"),
        "summary": [{"type": "summary_text", "text": "origin A"}],
    }
    request_kwargs = {
        "input": [
            openai_item.copy(),
            {
                "type": "reasoning",
                "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                    "blob-removed", "origin-removed"
                ),
                "summary": [{"type": "summary_text", "text": "removed origin"}],
            },
            {
                "type": "reasoning",
                "encrypted_content": "raw-encrypted-content",
                "summary": [{"type": "summary_text", "text": "unmarked content"}],
            },
        ]
    }
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)

    result = await check.async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=[deployment_a],
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result == [deployment_a]
    assert request_kwargs["input"] == [
        openai_item,
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "removed origin"}]},
        {
            "type": "reasoning",
            "encrypted_content": "raw-encrypted-content",
            "summary": [{"type": "summary_text", "text": "unmarked content"}],
        },
    ]


def _router_without_the_origin():
    return litellm.Router(
        model_list=[
            {
                "model_name": "gpt-6-astra",
                "litellm_params": {
                    "model": "openai/gpt-6-astra",
                    "api_base": "https://api.openai.com/v1",
                    "api_key": "openai-key",
                },
                "model_info": {"id": "target-order-2"},
            }
        ],
        num_retries=0,
    )


@pytest.mark.parametrize(
    "ctx", [None, RoutingContext(_router_without_the_origin())], ids=["no router", "origin removed"]
)
@pytest.mark.parametrize(
    "unmarked_origin", ["origin-removed", None], ids=["failed deployment named", "failed deployment unknown"]
)
def test_hop_strip_drops_unmarked_reasoning_whose_origin_cannot_be_resolved(ctx, unmarked_origin):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    request_input = [
        {"type": "message", "role": "user", "content": "What is 17*23?"},
        {
            "type": "reasoning",
            "id": "rs_unmarked",
            "encrypted_content": "gAAAAA-minted-by-a-removed-deployment",
            "summary": [{"type": "summary_text", "text": "multiply 17 by 23"}],
        },
    ]
    target = {
        "model_info": {"id": "target-order-2"},
        "litellm_params": {"api_base": "https://api.openai.com/v1", "api_key": "openai-key"},
    }

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx, request_input, None, (target,), unmarked_origin=unmarked_origin
    )

    assert request_input == [
        {"type": "message", "role": "user", "content": "What is 17*23?"},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "multiply 17 by 23"}]},
    ]


def _cross_group_request_kwargs():
    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-a")
    return {
        "litellm_metadata": {},
        "input": [
            {"role": "user", "content": "ZEBRA: why is the sky blue?"},
            {
                "type": "reasoning",
                "encrypted_content": wrapped,
                "summary": [{"type": "summary_text", "text": "scattering"}],
            },
            {"type": "message", "role": "assistant", "content": "Rayleigh scattering."},
            {"role": "user", "content": "KIWI: and sunsets?"},
        ],
    }


@pytest.mark.asyncio
async def test_affinity_strips_encrypted_reasoning_when_routed_to_another_model_group():
    """
    An auto-router tier change (or a model switch with no boundary peer): the
    routed pool holds no deployment of the origin's model group. The origin is
    healthy, so a 503 would be wrong; the follow-up dispatches to the routed
    pool with the origin's encrypted reasoning stripped and its summary kept.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock(None, "key-a", model_name="gpt-reasoning-tier")
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["deployment-b"]
    )
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    routed_pool = [
        {
            "model_info": {"id": "deployment-b"},
            "model_name": "gpt-simple-tier",
            "litellm_params": {
                "api_base": "https://gateway.example/v1",
                "api_key": "key-b",
                "model": "openai/gpt-5-nano",
            },
        }
    ]
    request_kwargs = _cross_group_request_kwargs()
    original_input = request_kwargs["input"]

    result = await check.async_filter_deployments(
        model="gpt-simple-tier",
        healthy_deployments=routed_pool,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is routed_pool
    assert "_encrypted_content_affinity_pinned" not in request_kwargs
    assert request_kwargs["litellm_metadata"]["encrypted_content_affinity_enabled"] is True
    assert request_kwargs["input"] is original_input
    assert [item.get("type") or item["role"] for item in original_input] == [
        "user",
        "reasoning",
        "message",
        "user",
    ]
    assert original_input[1] == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "scattering"}],
    }
    assert not any(isinstance(item, dict) and item.get("encrypted_content") for item in original_input)


@pytest.mark.asyncio
async def test_affinity_degrades_within_the_origins_own_group():
    """
    The routed group IS the origin's group (a same-group cooldown), and the
    healthy sibling sits on a different encryption boundary, so it cannot
    decrypt the replayed reasoning. The check still degrades instead of
    failing: the encrypted reasoning is stripped and the request dispatches
    to the sibling.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock(
        "https://account-a.openai.azure.com/", "key-a", model_name="gpt-reasoning-tier"
    )
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["deployment-a", "deployment-a2"]
    )
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    sibling_pool = [
        {
            "model_info": {"id": "deployment-a2"},
            "model_name": "gpt-reasoning-tier",
            "litellm_params": {
                "api_base": "https://account-a2.openai.azure.com/",
                "api_key": "key-a2",
                "model": "azure/gpt-5.4",
            },
        }
    ]
    request_kwargs = _cross_group_request_kwargs()

    result = await check.async_filter_deployments(
        model="gpt-reasoning-tier",
        healthy_deployments=sibling_pool,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is sibling_pool
    assert not request_kwargs["input"][1].get("encrypted_content")


@pytest.mark.asyncio
async def test_affinity_strips_when_group_is_spelled_differently_but_same_by_id():
    """
    The origin's configured group is spelled ``openai/gpt-5.4-mini`` while the
    routed group is the canonical ``gpt-5.4-mini``: same group, different
    spelling, with the origin a member but currently unavailable. There is no
    boundary peer, so the check degrades: strip the encrypted reasoning and
    dispatch to the sibling pool.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock(None, "key-a", model_name="openai/gpt-5.4-mini")
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["deployment-mini-a", "deployment-mini-b"]
    )
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-mini-a")
    sibling_pool = [
        {
            "model_info": {"id": "deployment-mini-b"},
            "model_name": "gpt-5.4-mini",
            "litellm_params": {
                "api_base": "https://gateway.example/v1",
                "api_key": "key-b",
                "model": "openai/gpt-5.4-mini",
            },
        }
    ]
    request_kwargs = {
        "litellm_metadata": {},
        "input": [
            {"role": "user", "content": "why is the sky blue?"},
            {
                "type": "reasoning",
                "encrypted_content": wrapped,
                "summary": [{"type": "summary_text", "text": "scattering"}],
            },
            {"role": "user", "content": "and sunsets?"},
        ],
    }

    result = await check.async_filter_deployments(
        model="gpt-5.4-mini",
        healthy_deployments=sibling_pool,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is sibling_pool
    assert not request_kwargs["input"][1].get("encrypted_content")


@pytest.mark.asyncio
async def test_affinity_strips_for_team_and_pattern_routes():
    """
    Team-public or pattern routes resolve the same routed group as the origin's,
    so an unavailable origin there also degrades rather than failing: the
    encrypted reasoning is stripped and the request dispatches to the sibling.
    """
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    originating = _make_originating_mock(None, "key-a", model_name="model_name_teamA_uuid")
    mock_ctx = _make_router_mock_with_cooldown(
        originating, cooldown_entries=[], routed_group_model_ids=["deployment-team-a", "deployment-team-b"]
    )
    check = EncryptedContentAffinityCheck(ctx=mock_ctx)
    wrapped = ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", "deployment-team-a")
    sibling_pool = [
        {
            "model_info": {"id": "deployment-team-b"},
            "model_name": "team-public-model",
            "litellm_params": {
                "api_base": "https://gateway.example/v1",
                "api_key": "key-b",
                "model": "openai/gpt-5.4-mini",
            },
        }
    ]
    request_kwargs = {
        "litellm_metadata": {"user_api_key_team_id": "teamA"},
        "input": [
            {"role": "user", "content": "why is the sky blue?"},
            {
                "type": "reasoning",
                "encrypted_content": wrapped,
                "summary": [{"type": "summary_text", "text": "scattering"}],
            },
            {"role": "user", "content": "and sunsets?"},
        ],
    }

    result = await check.async_filter_deployments(
        model="team-public-model",
        healthy_deployments=sibling_pool,
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result is sibling_pool
    assert not request_kwargs["input"][1].get("encrypted_content")


def _region_deployment(region: str) -> dict[str, object]:
    return {
        "model_name": "gpt-5.4",
        "litellm_params": {
            "model": "openai/gpt-5.4",
            "api_base": f"https://{region}.example.com/v1",
            "api_key": f"key-{region}",
        },
        "model_info": {"id": region},
    }


def _reasoning_input_minted_by(origin: str) -> list[dict[str, object]]:
    return [
        {
            "type": "reasoning",
            "id": ResponsesAPIRequestUtils._build_encrypted_item_id(origin, "rs_test"),
            "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("gAAAAA-blob", origin),
            "summary": [{"type": "summary_text", "text": "scattering"}],
        },
        {"role": "user", "content": "and sunsets?"},
    ]


def _previous_response_id_from(origin: str) -> str:
    return ResponsesAPIRequestUtils._build_responses_api_response_id("openai", origin, "resp_test")


_ORIGIN_FAILED_THIS_REQUEST: Final = pytest.mark.parametrize(
    "failed_in_request",
    [{"_excluded_deployment_ids": ["region-a"]}, {"_retry_skipped_deployment_ids": ("region-a",)}],
)


@pytest.mark.asyncio
@_ORIGIN_FAILED_THIS_REQUEST
@pytest.mark.parametrize("continuing", [{}, {"previous_response_id": _previous_response_id_from("region-b")}])
async def test_affinity_strips_and_dispatches_when_origin_already_failed_this_request(
    failed_in_request: dict[str, object], continuing: dict[str, object]
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    router: Final = litellm.Router(model_list=[_region_deployment("region-a"), _region_deployment("region-b")])
    group: Final = router.model_list
    reasoning_input: Final = _reasoning_input_minted_by("region-a")

    result: Final = await EncryptedContentAffinityCheck(ctx=RoutingContext(router)).async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=group,
        messages=None,
        request_kwargs={"litellm_metadata": {}, "input": reasoning_input, **failed_in_request, **continuing},
    )

    assert [deployment["model_info"]["id"] for deployment in result] == ["region-b"]
    assert reasoning_input[0] == {"type": "reasoning", "summary": [{"type": "summary_text", "text": "scattering"}]}


@pytest.mark.asyncio
@_ORIGIN_FAILED_THIS_REQUEST
async def test_affinity_keeps_origin_and_reasoning_when_previous_response_id_binds_the_failed_origin(
    failed_in_request: dict[str, object],
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    pool: Final = (_region_deployment("region-a"), _region_deployment("region-b"))
    reasoning_input: Final = _reasoning_input_minted_by("region-a")
    original_reasoning: Final = dict(reasoning_input[0])

    assert await EncryptedContentAffinityCheck(
        ctx=RoutingContext(litellm.Router(model_list=list(pool)))
    ).async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=list(pool),
        messages=None,
        request_kwargs={
            "litellm_metadata": {},
            "input": reasoning_input,
            "previous_response_id": _previous_response_id_from("region-a"),
            **failed_in_request,
        },
    ) == [pool[0]]
    assert reasoning_input[0] == original_reasoning


@pytest.mark.asyncio
@pytest.mark.parametrize("regions", [("region-a",), ("region-a", "region-b")])
async def test_affinity_keeps_reasoning_when_every_deployment_already_refused_the_request(regions: tuple[str, ...]):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    router: Final = litellm.Router(model_list=[_region_deployment(region) for region in regions])
    reasoning_input: Final = _reasoning_input_minted_by("region-a")
    original_reasoning: Final = dict(reasoning_input[0])

    result: Final = await EncryptedContentAffinityCheck(ctx=RoutingContext(router)).async_filter_deployments(
        model="gpt-5.4",
        healthy_deployments=router.model_list,
        messages=None,
        request_kwargs={"litellm_metadata": {}, "input": reasoning_input, "_retry_skipped_deployment_ids": regions},
    )

    assert [deployment["model_info"]["id"] for deployment in result] == ["region-a"]
    assert reasoning_input[0] == original_reasoning


@pytest.mark.asyncio
async def test_retry_leaves_the_pinned_origin_after_a_server_error():
    def deployment(region: str, mock_response: object) -> dict[str, object]:
        base: Final = _region_deployment(region)
        return {**base, "litellm_params": {**base["litellm_params"], "mock_response": mock_response}}

    router: Final = litellm.Router(
        model_list=[
            deployment("region-a", Exception("upstream 500")),
            deployment("region-b", "ok"),
            deployment("region-c", "ok"),
        ],
        disable_cooldowns=True,
        num_retries=3,
        retry_after=0,
        optional_pre_call_checks=["encrypted_content_affinity"],
    )
    try:
        response: Final = await router.aresponses(
            model="gpt-5.4", input=_reasoning_input_minted_by("region-a"), litellm_metadata={}
        )
        assert response._hidden_params["model_id"] in {"region-b", "region-c"}
    finally:
        router.discard()


def _default_endpoint_deployment(model_id: str, litellm_params: Mapping[str, object]) -> dict[str, object]:
    return {"model_name": "gpt-5.5", "litellm_params": dict(litellm_params), "model_info": {"id": model_id}}


def _deployment_of(ctx: RoutingContext, model_id: str) -> dict[str, object]:
    deployment: Final = ctx.registry().deployment(model_id)
    assert deployment is not None
    return deployment.model_dump(exclude_none=True)


SUMMARY_ONLY_REASONING: Final = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "scattering"}]}
UNMARKED_REASONING: Final = {**SUMMARY_ONLY_REASONING, "id": "rs_test", "encrypted_content": "gAAAAA-blob"}
OPENAI_SHARED_KEY: Final = {"model": "openai/gpt-5.5", "api_key": "shared-key"}


@pytest.fixture
def no_process_wide_api_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "api_base", None)
    monkeypatch.delenv("AZURE_API_BASE", raising=False)


@pytest.mark.usefixtures("no_process_wide_api_base")
@pytest.mark.parametrize("marked", [True, False], ids=["marked origin", "unmarked origin"])
@pytest.mark.parametrize(
    "origin_params, target_params, target_can_decrypt",
    [
        pytest.param(OPENAI_SHARED_KEY, OPENAI_SHARED_KEY, True, id="same key on the provider default endpoint"),
        pytest.param(
            {"model": "gpt-5.5", "custom_llm_provider": "openai", "api_key": "shared-key"},
            OPENAI_SHARED_KEY,
            True,
            id="provider named apart from the model",
        ),
        pytest.param(OPENAI_SHARED_KEY, {**OPENAI_SHARED_KEY, "api_key": "other-key"}, False, id="different key"),
        pytest.param(
            OPENAI_SHARED_KEY,
            {**OPENAI_SHARED_KEY, "model": "openai/gpt-5.5-mini"},
            False,
            id="same key on the default endpoint for another model",
        ),
        pytest.param(
            {"model": "bedrock_mantle/us-west-2/openai.gpt-6-astra", "api_key": "shared-key"},
            {"model": "bedrock_mantle/us-west-2/openai.gpt-6-astra", "api_key": "shared-key"},
            False,
            id="same key on Bedrock Mantle, which serves several vendors",
        ),
        pytest.param(
            {"model": "openrouter/openai/gpt-6.1-sol", "api_key": "shared-key"},
            {"model": "openrouter/anthropic/claude-haiku-5.5", "api_key": "shared-key"},
            False,
            id="same key on an aggregator that serves several vendors",
        ),
        pytest.param(
            {"model": "anthropic/claude-opus-5-5", "api_key": "shared-key"},
            {"model": "anthropic/claude-opus-5-5", "api_key": "shared-key"},
            False,
            id="provider without a Responses URL builder",
        ),
        pytest.param(
            {"model": "azure/gpt-5.5", "api_key": "shared-key"},
            {"model": "azure/gpt-5.5", "api_key": "shared-key"},
            False,
            id="provider whose builder needs an api_base",
        ),
        pytest.param(
            {"model": "github_copilot/gpt-5.5", "api_key": "shared-key"},
            {"model": "github_copilot/gpt-5.5", "api_key": "shared-key"},
            False,
            id="same key on a provider that authenticates with its own token",
        ),
        pytest.param(
            {"model": "groq/llama-4-scout"},
            {"model": "groq/llama-4-scout"},
            False,
            id="provider with no default key",
        ),
        pytest.param(
            {"model": "vertex_ai/gemini-3-pro"},
            {"model": "vertex_ai/gemini-3-pro"},
            False,
            id="provider whose default key is a credentials file",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "api_base": "https://openai-proxy.example.com/v1"},
            OPENAI_SHARED_KEY,
            False,
            id="explicit api_base beside the default endpoint",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "extra_headers": {"OpenAI-Organization": "org-a"}},
            {**OPENAI_SHARED_KEY, "extra_headers": {"openai-organization": "org-b"}},
            False,
            id="same key sent to different OpenAI organizations",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "extra_headers": {"OpenAI-Project": "proj-a"}},
            OPENAI_SHARED_KEY,
            False,
            id="same key with an OpenAI project beside one without",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "extra_headers": {"Cookie": "session=account-a"}},
            {**OPENAI_SHARED_KEY, "extra_headers": {"cookie": "session=account-b"}},
            False,
            id="same key signed in to different accounts by cookie",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "headers": {"api-key": "account-a"}},
            {**OPENAI_SHARED_KEY, "headers": {"api-key": "account-b"}},
            False,
            id="explicit key beside different api-key headers",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "organization": "org-a"},
            {**OPENAI_SHARED_KEY, "organization": "org-b"},
            True,
            id="organization param the Responses request never sends",
        ),
        pytest.param(
            {**OPENAI_SHARED_KEY, "extra_headers": {"x-team": "a", "OpenAI-Organization": "org-a"}},
            {**OPENAI_SHARED_KEY, "extra_headers": {"x-team": "b", "OpenAI-Organization": "org-a"}},
            True,
            id="same OpenAI organization beside unrelated headers",
        ),
        pytest.param(
            {
                **OPENAI_SHARED_KEY,
                "headers": {"OpenAI-Organization": "org-a"},
                "extra_headers": {"openai-organization": "org-b"},
            },
            {**OPENAI_SHARED_KEY, "extra_headers": {"OpenAI-Organization": "org-b"}},
            True,
            id="extra headers override the organization the headers set",
        ),
    ],
)
def test_hop_strip_keeps_reasoning_between_same_key_deployments_on_the_default_endpoint(
    origin_params: dict[str, object], target_params: dict[str, object], target_can_decrypt: bool, marked: bool
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", origin_params),
            _default_endpoint_deployment("target", target_params),
        ]
    )
    ctx: Final = RoutingContext(router)
    reasoning: Final = _reasoning_input_minted_by("origin")[0] if marked else dict(UNMARKED_REASONING)
    original_reasoning: Final = dict(reasoning)
    request_input: Final = [reasoning, {"role": "user", "content": "and sunsets?"}]

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx,
        request_input,
        None,
        (_deployment_of(ctx, "target"),),
        unmarked_origin=None if marked else "origin",
    )

    assert request_input[0] == (original_reasoning if target_can_decrypt else SUMMARY_ONLY_REASONING)


@pytest.mark.usefixtures("no_process_wide_api_base")
@pytest.mark.parametrize(
    "target_api_key, target_can_decrypt",
    [
        pytest.param(None, True, id="both on the environment key"),
        pytest.param("env-key", True, id="explicit key equal to the environment key"),
        pytest.param("other-key", False, id="explicit key other than the environment key"),
    ],
)
def test_hop_strip_resolves_a_missing_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, target_api_key: str | None, target_can_decrypt: bool
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    target_params: Final = {"model": "openai/gpt-5.5", **({"api_key": target_api_key} if target_api_key else {})}
    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", {"model": "openai/gpt-5.5"}),
            _default_endpoint_deployment("target", target_params),
        ]
    )
    ctx: Final = RoutingContext(router)
    reasoning: Final = _reasoning_input_minted_by("origin")[0]
    original_reasoning: Final = dict(reasoning)
    request_input: Final = [reasoning, {"role": "user", "content": "and sunsets?"}]

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx, request_input, None, (_deployment_of(ctx, "target"),), unmarked_origin=None
    )

    assert request_input[0] == (original_reasoning if target_can_decrypt else SUMMARY_ONLY_REASONING)


def test_hop_strip_leaves_input_items_that_are_not_objects_as_sent():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    request_input: Final = ["and sunsets?", *_reasoning_input_minted_by("origin")]

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        None, request_input, None, (), unmarked_origin=None
    )

    assert request_input == ["and sunsets?", SUMMARY_ONLY_REASONING, {"role": "user", "content": "and sunsets?"}]


GATEWAY_BASE: Final = {"model": "openai/gpt-5.5", "api_base": "https://gateway.example.com/v1"}


@pytest.mark.parametrize(
    "origin_params, target_params, target_can_decrypt",
    [
        pytest.param(
            {**GATEWAY_BASE, "extra_headers": {"Authorization": "Bearer sk-account-a"}},
            {**GATEWAY_BASE, "extra_headers": {"Authorization": "Bearer sk-account-b"}},
            False,
            id="environment key replaced by different Authorization headers",
        ),
        pytest.param(
            {**GATEWAY_BASE, "api_key": "shared-key", "extra_headers": {"x-idempotency-key": "a"}},
            {**GATEWAY_BASE, "api_key": "shared-key", "extra_headers": {"x-idempotency-key": "b"}},
            True,
            id="explicit pair beside different tag headers",
        ),
        pytest.param(
            {**GATEWAY_BASE, "extra_headers": {"Authorization": "Bearer sk-account-a"}},
            {**GATEWAY_BASE, "extra_headers": {"authorization": "Bearer sk-account-a"}},
            True,
            id="same Authorization header on both",
        ),
    ],
)
def test_hop_strip_keeps_accounts_that_sign_in_through_headers_apart(
    monkeypatch: pytest.MonkeyPatch,
    origin_params: dict[str, object],
    target_params: dict[str, object],
    target_can_decrypt: bool,
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", origin_params),
            _default_endpoint_deployment("target", target_params),
        ]
    )
    ctx: Final = RoutingContext(router)
    reasoning: Final = _reasoning_input_minted_by("origin")[0]
    original_reasoning: Final = dict(reasoning)
    request_input: Final = [reasoning, {"role": "user", "content": "and sunsets?"}]

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx, request_input, None, (_deployment_of(ctx, "target"),), unmarked_origin=None
    )

    assert request_input[0] == (original_reasoning if target_can_decrypt else SUMMARY_ONLY_REASONING)


@pytest.mark.parametrize(
    "environment_key, target_model, target_can_decrypt",
    [
        pytest.param("shared-key", GATEWAY_BASE["model"], True, id="environment key equal to the explicit key"),
        pytest.param("other-key", GATEWAY_BASE["model"], False, id="environment key other than the explicit key"),
        pytest.param("shared-key", "openai/gpt-5.5-mini", False, id="equal keys serving another model"),
    ],
)
def test_hop_strip_matches_an_explicit_key_and_the_environment_key_on_one_api_base(
    monkeypatch: pytest.MonkeyPatch, environment_key: str, target_model: str, target_can_decrypt: bool
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", None)
    monkeypatch.setenv("OPENAI_API_KEY", environment_key)
    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", {**GATEWAY_BASE, "api_key": "shared-key"}),
            _default_endpoint_deployment("target", {**GATEWAY_BASE, "model": target_model}),
        ]
    )
    ctx: Final = RoutingContext(router)
    reasoning: Final = _reasoning_input_minted_by("origin")[0]
    original_reasoning: Final = dict(reasoning)
    request_input: Final = [reasoning, {"role": "user", "content": "and sunsets?"}]

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx, request_input, None, (_deployment_of(ctx, "target"),), unmarked_origin=None
    )

    assert request_input[0] == (original_reasoning if target_can_decrypt else SUMMARY_ONLY_REASONING)


class _SecretReadCounter(CustomSecretManager):
    def __init__(self) -> None:
        super().__init__(secret_manager_name="read-counter")
        self.reads: int = 0

    async def async_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None, timeout: object = None
    ) -> str | None:
        self.reads += 1
        return None

    def sync_read_secret(
        self, secret_name: str, optional_params: Mapping[str, object] | None = None, timeout: object = None
    ) -> str | None:
        self.reads += 1
        return None


@pytest.mark.parametrize(
    "deployment_params, reasoning_minted_by",
    [
        pytest.param(OPENAI_SHARED_KEY, None, id="no reasoning in the input"),
        pytest.param(OPENAI_SHARED_KEY, "target", id="reasoning the hop's target minted"),
        pytest.param(
            {"model": "groq/llama-4-scout"}, "origin", id="reasoning from a provider with no default boundary"
        ),
        pytest.param({**GATEWAY_BASE, "api_key": "shared-key"}, "origin", id="reasoning between explicit pairs"),
    ],
)
def test_hop_strip_reads_no_secrets_when_no_default_boundary_needs_resolving(
    monkeypatch: pytest.MonkeyPatch, deployment_params: dict[str, object], reasoning_minted_by: str | None
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", deployment_params),
            _default_endpoint_deployment("target", deployment_params),
        ]
    )
    ctx: Final = RoutingContext(router)
    secret_reads: Final = _SecretReadCounter()
    monkeypatch.setattr(litellm, "secret_manager_client", secret_reads)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    request_input: Final = (
        _reasoning_input_minted_by(reasoning_minted_by)
        if reasoning_minted_by
        else [{"role": "user", "content": "and sunsets?"}]
    )

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx, request_input, None, (_deployment_of(ctx, "target"),), unmarked_origin="origin"
    )

    assert secret_reads.reads == 0


@pytest.mark.parametrize(
    "unreadable_params",
    [
        pytest.param(
            {"model": "openai/gpt-5.5", "litellm_credential_name": "mistyped"},
            id="named credential with a value of the wrong type",
        ),
        pytest.param(
            {**GATEWAY_BASE, "api_key": "shared-key", "extra_headers": {1: "one"}},
            id="extra header whose name is not a string",
        ),
    ],
)
def test_hop_strip_keeps_reasoning_a_target_can_decrypt_beside_a_target_with_unreadable_params(
    monkeypatch: pytest.MonkeyPatch, unreadable_params: dict[str, object]
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="mistyped",
                credential_values={"api_key": "shared-key", "api_version": datetime.date(2024, 10, 21)},
                credential_info={},
            )
        ],
    )
    shared_pair: Final = {**GATEWAY_BASE, "api_key": "shared-key"}
    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", shared_pair),
            _default_endpoint_deployment("unreadable", unreadable_params),
            _default_endpoint_deployment("target", shared_pair),
        ]
    )
    ctx: Final = RoutingContext(router)
    reasoning: Final = _reasoning_input_minted_by("origin")[0]
    original_reasoning: Final = dict(reasoning)
    request_input: Final = [reasoning, {"role": "user", "content": "and sunsets?"}]

    EncryptedContentAffinityCheck.strip_reasoning_the_targets_cannot_decrypt(
        ctx,
        request_input,
        None,
        (_deployment_of(ctx, "unreadable"), _deployment_of(ctx, "target")),
        unmarked_origin=None,
    )

    assert request_input[0] == original_reasoning


def test_boundary_key_puts_pydantic_and_plain_params_on_one_default_endpoint_boundary():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )
    from litellm.types.router import LiteLLM_Params

    pydantic_key: Final = EncryptedContentAffinityCheck._encryption_boundary_key(LiteLLM_Params(**OPENAI_SHARED_KEY))
    plain_key: Final = EncryptedContentAffinityCheck._encryption_boundary_key(dict(OPENAI_SHARED_KEY))

    assert pydantic_key is not None
    assert plain_key is not None
    assert pydantic_key.is_shared_with(plain_key)
    assert plain_key.is_shared_with(pydantic_key)


def test_boundary_key_has_no_default_endpoint_for_a_model_no_provider_claims():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    unmapped: Final = {"model": "unmapped-model-name", "api_key": "shared-key"}

    assert EncryptedContentAffinityCheck._encryption_boundary_key(unmapped) is None


def test_boundary_key_has_no_default_key_for_a_custom_provider(monkeypatch: pytest.MonkeyPatch):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    monkeypatch.setattr(litellm, "provider_list", [*litellm.provider_list, "qa-custom"])
    monkeypatch.setattr(litellm, "_custom_providers", ["qa-custom"])

    assert EncryptedContentAffinityCheck._encryption_boundary_key({"model": "qa-custom/some-model"}) is None


@pytest.mark.asyncio
async def test_affinity_pins_to_the_same_key_peer_on_the_default_endpoint_when_the_origin_cannot_serve():
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", OPENAI_SHARED_KEY),
            _default_endpoint_deployment("peer", OPENAI_SHARED_KEY),
            _default_endpoint_deployment("other-org", {**OPENAI_SHARED_KEY, "api_key": "other-key"}),
        ]
    )
    ctx: Final = RoutingContext(router)
    peer: Final = _deployment_of(ctx, "peer")
    reasoning_input: Final = _reasoning_input_minted_by("origin")
    original_reasoning: Final = dict(reasoning_input[0])

    result: Final[list[dict[str, object]]] = await EncryptedContentAffinityCheck(ctx=ctx).async_filter_deployments(
        model="gpt-5.5",
        healthy_deployments=[peer, _deployment_of(ctx, "other-org")],
        messages=None,
        request_kwargs={"litellm_metadata": {}, "input": reasoning_input},
    )

    assert result == [peer]
    assert reasoning_input[0] == original_reasoning


class _HandAdvancedClock:
    def __init__(self) -> None:
        self.now: float = 0.0

    def __call__(self) -> float:
        return self.now


def _count_secret_reads(monkeypatch: pytest.MonkeyPatch) -> _SecretReadCounter:
    secret_reads: Final = _SecretReadCounter()
    monkeypatch.setattr(litellm, "secret_manager_client", secret_reads)
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.CUSTOM)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))
    return secret_reads


async def _pin_a_turn_minted_by_the_origin(
    affinity: object, healthy_deployments: list[dict[str, object]]
) -> tuple[list[dict[str, object]], Mapping[str, object]]:
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    assert isinstance(affinity, EncryptedContentAffinityCheck)
    reasoning_input: Final = _reasoning_input_minted_by("origin")
    result: Final[list[dict[str, object]]] = await affinity.async_filter_deployments(
        model="gpt-5.5",
        healthy_deployments=list(healthy_deployments),
        messages=None,
        request_kwargs={"litellm_metadata": {}, "input": reasoning_input},
    )
    return result, reasoning_input[0]


@pytest.mark.asyncio
async def test_repeated_pins_to_a_default_endpoint_peer_ask_the_secret_manager_once_a_minute(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment("origin", OPENAI_SHARED_KEY),
            _default_endpoint_deployment("peer", OPENAI_SHARED_KEY),
            _default_endpoint_deployment("other-org", {**OPENAI_SHARED_KEY, "api_key": "other-key"}),
        ]
    )
    ctx: Final = RoutingContext(router)
    peer: Final = _deployment_of(ctx, "peer")
    healthy_deployments: Final = [peer, _deployment_of(ctx, "other-org")]
    secret_reads: Final = _count_secret_reads(monkeypatch)
    EncryptedContentAffinityCheck._encryption_boundary_in_refresh_window.cache_clear()
    clock: Final = _HandAdvancedClock()
    affinity: Final = EncryptedContentAffinityCheck(ctx=ctx, clock=clock)

    first_pin, first_reasoning = await _pin_a_turn_minted_by_the_origin(affinity, healthy_deployments)
    reads_for_the_first_pin: Final = secret_reads.reads
    clock.now = 59.0
    second_pin, second_reasoning = await _pin_a_turn_minted_by_the_origin(affinity, healthy_deployments)
    reads_within_the_minute: Final = secret_reads.reads
    clock.now = 60.0
    third_pin, third_reasoning = await _pin_a_turn_minted_by_the_origin(affinity, healthy_deployments)

    assert first_pin == second_pin == third_pin == [peer]
    assert first_reasoning == second_reasoning == third_reasoning == _reasoning_input_minted_by("origin")[0]
    assert reads_for_the_first_pin > 0
    assert reads_within_the_minute == reads_for_the_first_pin
    assert secret_reads.reads > reads_within_the_minute


@pytest.mark.asyncio
async def test_a_changed_named_credential_moves_the_pin_within_the_secret_manager_refresh_minute(
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
        EncryptedContentAffinityCheck,
    )

    def origin_credential(api_key: str) -> list[CredentialItem]:
        return [
            CredentialItem(credential_name="origin-account", credential_values={"api_key": api_key}, credential_info={})
        ]

    monkeypatch.setattr(litellm, "credential_list", origin_credential("shared-key"))
    router: Final = litellm.Router(
        model_list=[
            _default_endpoint_deployment(
                "origin", {"model": "openai/gpt-5.5", "litellm_credential_name": "origin-account"}
            ),
            _default_endpoint_deployment("peer", OPENAI_SHARED_KEY),
            _default_endpoint_deployment("other-org", {**OPENAI_SHARED_KEY, "api_key": "other-key"}),
        ]
    )
    ctx: Final = RoutingContext(router)
    peer: Final = _deployment_of(ctx, "peer")
    other_org: Final = _deployment_of(ctx, "other-org")
    _count_secret_reads(monkeypatch)
    EncryptedContentAffinityCheck._encryption_boundary_in_refresh_window.cache_clear()
    affinity: Final = EncryptedContentAffinityCheck(ctx=ctx, clock=_HandAdvancedClock())

    pin_before_the_change, _ = await _pin_a_turn_minted_by_the_origin(affinity, [peer, other_org])
    monkeypatch.setattr(litellm, "credential_list", origin_credential("other-key"))
    pin_after_the_change, reasoning_after_the_change = await _pin_a_turn_minted_by_the_origin(
        affinity, [peer, other_org]
    )

    assert pin_before_the_change == [peer]
    assert pin_after_the_change == [other_org]
    assert reasoning_after_the_change == _reasoning_input_minted_by("origin")[0]


# ---------------------------------------------------------------------------
# Operator-declared encryption boundary (model_info.encrypted_content_boundary)
# ---------------------------------------------------------------------------


def _regional_deployment(model_name: str, region: str, boundary: str | None) -> dict:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": "openai/gpt-5.6",
            "api_base": f"https://{region}.example.invalid/v1",
            "api_key": "sk-one-org",
        },
        "model_info": {"id": region} | ({} if boundary is None else {"encrypted_content_boundary": boundary}),
    }


async def _forwarded_reasoning_after_model_switch(origin_boundary: str | None, peer_boundary: str | None) -> tuple:
    router: Final = litellm.Router(
        model_list=[
            _regional_deployment("reasoning-a", "region-1", origin_boundary),
            _regional_deployment("reasoning-b", "region-2", peer_boundary),
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    handler: Final = AsyncMock(return_value=_build_mock_response(output_items=[], response_id="resp_second"))
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new=handler,
    ):
        response: Final = await router.aresponses(
            model="reasoning-b",
            input=[
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-region-1", "region-1"
                    ),
                },
                {"role": "user", "content": "follow-up"},
            ],
            litellm_metadata={},
        )
    forwarded_reasoning: Final = handler.await_args.kwargs["input"][0]
    return response._hidden_params["model_id"], forwarded_reasoning.get("encrypted_content")


@pytest.mark.asyncio
async def test_declared_boundary_keeps_reasoning_across_endpoints_with_different_api_bases():
    assert await _forwarded_reasoning_after_model_switch("org-1", "org-1") == ("region-2", "blob-from-region-1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin_boundary", "peer_boundary"),
    [(None, None), ("org-1", "org-2"), ("org-1", None), (None, "org-1")],
    ids=["undeclared", "different-boundaries", "only-origin-declared", "only-peer-declared"],
)
async def test_reasoning_is_stripped_unless_both_deployments_declare_the_same_boundary(origin_boundary, peer_boundary):
    assert await _forwarded_reasoning_after_model_switch(origin_boundary, peer_boundary) == ("region-2", None)


def test_declared_boundary_overrides_a_shared_api_base_and_key():
    origin: Final = _make_originating_mock("https://region-1.example.invalid/v1", "sk-one-org")
    origin.model_info = litellm.types.router.ModelInfo(id="region-1", encrypted_content_boundary="org-1")
    check: Final = EncryptedContentAffinityCheck(ctx=_make_router_mock_with_cooldown(origin))
    other_org: Final = {
        "model_info": {"id": "region-1-org-2", "encrypted_content_boundary": "org-2"},
        "litellm_params": {"api_base": "https://region-1.example.invalid/v1", "api_key": "sk-one-org"},
    }

    matches, _ = check._find_deployments_on_same_encryption_boundary([other_org], "region-1")

    assert matches == []


@pytest.mark.asyncio
async def test_boundary_pin_only_selects_deployments_that_declare_the_origins_boundary():
    origin: Final = _make_originating_mock("https://region-1.example.invalid/v1", "sk-one-org")
    origin.model_info = litellm.types.router.ModelInfo(id="region-1", encrypted_content_boundary="org-1")
    check: Final = EncryptedContentAffinityCheck(ctx=_make_router_mock_with_cooldown(origin))
    peer: Final = _regional_deployment("reasoning-b", "region-2", "org-1")
    stranger: Final = _regional_deployment("reasoning-b", "region-3", "org-2")
    request_kwargs: Final = {
        "input": [
            {
                "type": "reasoning",
                "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                    "blob-from-region-1", "region-1"
                ),
            }
        ]
    }

    result: Final = await check.async_filter_deployments(
        model="reasoning-b",
        healthy_deployments=[stranger, peer],
        messages=None,
        request_kwargs=request_kwargs,
    )

    assert result == [peer]
    assert request_kwargs["input"][0]["encrypted_content"] == (
        ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id("blob-from-region-1", "region-1")
    )


def test_a_boundary_declared_on_one_side_keeps_the_shared_api_base_and_key_match():
    origin: Final = _make_originating_mock("https://region-1.example.invalid/v1", "sk-one-org")
    origin.model_info = litellm.types.router.ModelInfo(id="region-1", encrypted_content_boundary="org-1")
    check: Final = EncryptedContentAffinityCheck(ctx=_make_router_mock_with_cooldown(origin))
    undeclared_twin: Final = {
        "model_info": {"id": "region-1-twin"},
        "litellm_params": {"api_base": "https://region-1.example.invalid/v1", "api_key": "sk-one-org"},
    }

    matches, _ = check._find_deployments_on_same_encryption_boundary([undeclared_twin], "region-1")

    assert matches == [undeclared_twin]


def test_declared_boundary_matches_deployments_whose_credentials_cannot_be_resolved():
    origin: Final = _make_originating_mock("https://region-1.example.invalid/v1", "")
    origin.litellm_params.model_dump.return_value = {"api_base": "https://region-1.example.invalid/v1"}
    origin.model_info = litellm.types.router.ModelInfo(id="region-1", encrypted_content_boundary="org-1")
    check: Final = EncryptedContentAffinityCheck(ctx=_make_router_mock_with_cooldown(origin))
    peer: Final = {
        "model_info": {"id": "region-2", "encrypted_content_boundary": "org-1"},
        "litellm_params": {"api_base": "https://region-2.example.invalid/v1"},
    }

    matches, _ = check._find_deployments_on_same_encryption_boundary([peer], "region-1")

    assert matches == [peer]


async def _forwarded_reasoning_after_order_fallback(boundary: str | None) -> tuple:
    primary: Final = _regional_deployment("reasoning", "region-1", boundary)
    backup: Final = _regional_deployment("reasoning", "region-3", boundary)
    router: Final = litellm.Router(
        model_list=[
            primary | {"litellm_params": primary["litellm_params"] | {"order": 1}},
            backup | {"litellm_params": backup["litellm_params"] | {"order": 2}},
        ],
        optional_pre_call_checks=["encrypted_content_affinity"],
        disable_cooldowns=True,
        num_retries=0,
    )

    async def upstream(*, litellm_params, **_kwargs):
        if "region-1" in litellm_params.api_base:
            raise litellm.InternalServerError("upstream 500", llm_provider="openai", model="gpt-5.6")
        return _build_mock_response(output_items=[], response_id="resp_second")

    handler: Final = AsyncMock(side_effect=upstream)
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new=handler,
    ):
        response: Final = await router.aresponses(
            model="reasoning",
            input=[
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-region-1", "region-1"
                    ),
                },
                {"role": "user", "content": "follow-up"},
            ],
            litellm_metadata={},
        )
    forwarded_reasoning: Final = handler.await_args.kwargs["input"][0]
    return response._hidden_params["model_id"], forwarded_reasoning.get("encrypted_content")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("boundary", "expected_reasoning"),
    [("org-1", "blob-from-region-1"), (None, None)],
    ids=["declared", "undeclared"],
)
async def test_order_fallback_keeps_reasoning_only_on_a_declared_boundary_peer(boundary, expected_reasoning):
    assert await _forwarded_reasoning_after_order_fallback(boundary) == ("region-3", expected_reasoning)


def _tagged_deployment(
    vendor: str, boundary: str | None = None, tags: tuple[str, ...] = ("default",)
) -> dict[str, object]:
    return {
        "model_name": "tagged-group",
        "litellm_params": {
            "model": "openai/gpt-5.6",
            "api_base": f"https://{vendor}.example.invalid/v1",
            "api_key": f"sk-{vendor}",
            "tags": [*tags, f"vendor:{vendor}"],
        },
        "model_info": {"id": vendor} | ({} if boundary is None else {"encrypted_content_boundary": boundary}),
    }


async def _tagged_followup(
    tags: list[str] | None, peer_boundary: str | None = None, origin_tags: tuple[str, ...] = ("default",)
) -> tuple[str, object]:
    router: Final = litellm.Router(
        model_list=[_tagged_deployment("a", "org-a", origin_tags), _tagged_deployment("b", peer_boundary)],
        enable_tag_filtering=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    handler: Final = AsyncMock(return_value=_build_mock_response(output_items=[], response_id="resp_tagged"))
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new=handler,
    ):
        response: Final = await router.aresponses(
            model="tagged-group",
            input=[
                {"role": "user", "content": "first question"},
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "thought about it"}],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-a", "a"
                    ),
                },
                {"role": "user", "content": "follow-up"},
            ],
            litellm_metadata={} if tags is None else {"tags": tags},
        )
    return response._hidden_params["model_id"], handler.await_args.kwargs["input"][1]


@pytest.mark.asyncio
@pytest.mark.parametrize("tags", [None, ["vendor:a"]], ids=["untagged", "tag-matches-pin"])
async def test_tagged_followup_stays_on_the_deployment_that_minted_its_reasoning(tags: list[str] | None) -> None:
    served_by, reasoning = await _tagged_followup(tags)

    assert served_by == "a"
    assert reasoning["encrypted_content"] == "blob-from-a"


@pytest.mark.asyncio
async def test_untagged_followup_stays_pinned_when_only_another_deployment_is_tagged_default() -> None:
    served_by, reasoning = await _tagged_followup(None, origin_tags=())

    assert served_by == "a"
    assert reasoning["encrypted_content"] == "blob-from-a"


@pytest.mark.asyncio
async def test_routing_tag_that_excludes_the_pin_routes_to_the_tagged_deployment_without_its_reasoning() -> None:
    served_by, reasoning = await _tagged_followup(["vendor:b"])

    assert served_by == "b"
    assert "encrypted_content" not in reasoning
    assert reasoning["summary"] == [{"type": "summary_text", "text": "thought about it"}]


@pytest.mark.asyncio
async def test_routing_tag_that_picks_an_encryption_boundary_peer_keeps_the_reasoning() -> None:
    served_by, reasoning = await _tagged_followup(["vendor:b"], peer_boundary="org-a")

    assert served_by == "b"
    assert reasoning["encrypted_content"] == "blob-from-a"


@pytest.mark.asyncio
async def test_routing_tag_left_to_fail_open_keeps_the_pin_when_only_a_cooled_deployment_opts_in() -> None:
    router: Final = litellm.Router(
        model_list=[
            _tagged_deployment("a"),
            _tagged_deployment("opted-in") | {"model_info": {"id": "opted-in", "allow_fail_open": True}},
        ],
        enable_tag_filtering=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    router.cooldown_cache.add_deployment_to_cooldown(
        model_id="opted-in", original_exception=RuntimeError("unavailable"), exception_status=500, cooldown_time=3600
    )
    handler: Final = AsyncMock(return_value=_build_mock_response(output_items=[], response_id="resp_fail_open"))
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new=handler,
    ):
        response: Final = await router.aresponses(
            model="tagged-group",
            input=[
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-a", "a"
                    ),
                },
                {"role": "user", "content": "follow-up"},
            ],
            litellm_metadata={"tags": ["!default"], "inherited_tags": []},
        )

    assert response._hidden_params["model_id"] == "a"
    assert handler.await_args.kwargs["input"][0]["encrypted_content"] == "blob-from-a"


@pytest.mark.asyncio
async def test_routing_tag_strips_reasoning_only_a_rejected_boundary_peer_could_decrypt() -> None:
    shares_only_a_credentials: Final = _tagged_deployment("a", tags=()) | {
        "model_name": "other-group",
        "model_info": {"id": "c"},
    }
    router: Final = litellm.Router(
        model_list=[_tagged_deployment("a", "org-a"), _tagged_deployment("b", "org-a"), shares_only_a_credentials],
        enable_tag_filtering=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    handler: Final = AsyncMock(return_value=_build_mock_response(output_items=[], response_id="resp_peer"))
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new=handler,
    ):
        response: Final = await router.aresponses(
            model="tagged-group",
            input=[
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "from a"}],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-a", "a"
                    ),
                },
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "from c"}],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-c", "c"
                    ),
                },
                {"role": "user", "content": "follow-up"},
            ],
            litellm_metadata={"tags": ["vendor:b"]},
        )
    forwarded: Final = handler.await_args.kwargs["input"]

    assert response._hidden_params["model_id"] == "b"
    assert [item.get("encrypted_content") for item in forwarded[:2]] == ["blob-from-a", None]


def _boundary_peer(name: str, tags: list[str], model_info: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_name": "tagged-group",
        "litellm_params": {
            "model": "openai/gpt-5.6",
            "api_base": f"https://{name}.example.invalid/v1",
            "api_key": f"sk-{name}",
            "tags": tags,
        },
        "model_info": {"id": name, "encrypted_content_boundary": "org-a", **model_info},
    }


@pytest.mark.asyncio
async def test_routing_tags_that_fail_open_onto_a_boundary_peer_are_served_by_it() -> None:
    router: Final = litellm.Router(
        model_list=[
            _boundary_peer("a", ["z"], {}) | {"model_name": "other-group"},
            _boundary_peer("default-peer", ["default", "x"], {"allow_fail_open": True}),
            _boundary_peer("y-peer", ["y"], {}),
        ],
        enable_tag_filtering=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    handler: Final = AsyncMock(return_value=_build_mock_response(output_items=[], response_id="resp_fail_open"))
    with patch(
        "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
        new=handler,
    ):
        response: Final = await router.aresponses(
            model="tagged-group",
            input=[
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(
                        "blob-from-a", "a"
                    ),
                },
                {"role": "user", "content": "follow-up"},
            ],
            litellm_metadata={"tags": ["&x", "&y"], "inherited_tags": []},
        )

    assert response._hidden_params["model_id"] == "default-peer"
    assert handler.await_args.kwargs["input"][0]["encrypted_content"] == "blob-from-a"


def _fallback_group_deployment(
    model_name: str, deployment_id: str, model: str = "openai/gpt-5.6", *, weight: int | None = None
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": model,
            "api_base": f"https://{deployment_id}.example.invalid/v1",
            "api_key": f"key-{deployment_id}",
            **({"weight": weight} if weight is not None else {}),
        },
        "model_info": {"id": deployment_id},
    }


def _wrapped_reasoning_item(
    origin: str,
    *,
    raw_id: str,
    blob: str,
    summary_text: str,
    status: str = "completed",
) -> dict[str, object]:
    return {
        "type": "reasoning",
        "id": ResponsesAPIRequestUtils._build_encrypted_item_id(origin, raw_id),
        "summary": [{"type": "summary_text", "text": summary_text}],
        "encrypted_content": ResponsesAPIRequestUtils.wrap_encrypted_content_with_model_id(blob, origin),
        "status": status,
    }


@pytest.mark.asyncio
async def test_cross_group_fallback_preserves_fallback_deployments_own_reasoning() -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a"),
            _fallback_group_deployment("m-b", "dep-b"),
        ],
        fallbacks=[{"m": ["m-b"]}],
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    seen: Final[list[tuple[str, list[dict[str, object]]]]] = []  # mutable-ok: records per-attempt wire payloads

    async def upstream(*, litellm_params, input, **_kwargs):
        seen.append((str(litellm_params.api_base), [dict(item) for item in input] if isinstance(input, list) else []))
        if "dep-a" in str(litellm_params.api_base):
            raise litellm.InternalServerError("upstream A unavailable", llm_provider="openai", model="gpt-5.6")
        return _build_mock_response(
            output_items=[
                {
                    "id": "rs_b1",
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "thinking on B"}],
                    "encrypted_content": "rsn_blob_b1",
                    "status": "completed",
                },
                {
                    "id": "msg_b1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok from B", "annotations": []}],
                },
            ],
            response_id="resp_b1",
        )

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            turn1: Final = await router.aresponses(
                model="m",
                store=False,
                include=["reasoning.encrypted_content"],
                input="hi",
                litellm_metadata={},
            )
            turn1_output: Final = turn1.model_dump(exclude_none=True, mode="json")["output"]
            seen.clear()

            turn2_input: Final[list[dict[str, object]]] = [
                {"type": "message", "role": "user", "content": "hi"},
                *turn1_output,
                {"type": "message", "role": "user", "content": "follow-up"},
            ]
            caller_snapshot: Final = [dict(item) for item in turn2_input]

            turn2: Final = await router.aresponses(
                model="m",
                store=False,
                include=["reasoning.encrypted_content"],
                input=turn2_input,
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert turn2._hidden_params["model_id"] == "dep-b"
    assert len(seen) == 2
    assert "dep-a" in seen[0][0]
    assert seen[0][1][1] == {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking on B"}]}
    assert "dep-b" in seen[1][0]
    assert seen[1][1][1] == {
        "id": "rs_b1",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "thinking on B"}],
        "encrypted_content": "rsn_blob_b1",
        "status": "completed",
    }
    assert turn2_input == caller_snapshot


@pytest.mark.asyncio
async def test_cross_group_fallback_pins_to_origin_in_multi_deployment_fallback_group() -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a"),
            _fallback_group_deployment("m-b", "dep-b1", weight=1),
            _fallback_group_deployment("m-b", "dep-b2", weight=0),
        ],
        fallbacks=[{"m": ["m-b"]}],
        routing_strategy="simple-shuffle",
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    seen: Final[list[tuple[str, list[dict[str, object]]]]] = []  # mutable-ok: records per-attempt wire payloads

    async def upstream(*, litellm_params, input, **_kwargs):
        seen.append((str(litellm_params.api_base), [dict(item) for item in input] if isinstance(input, list) else []))
        if "dep-a" in str(litellm_params.api_base):
            raise litellm.InternalServerError("upstream A unavailable", llm_provider="openai", model="gpt-5.6")
        return _build_mock_response(output_items=[], response_id="resp_b2")

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            response: Final = await router.aresponses(
                model="m",
                store=False,
                input=[
                    _wrapped_reasoning_item("dep-b2", raw_id="rs_b2", blob="rsn_blob_b2", summary_text="from b2"),
                    {"type": "message", "role": "user", "content": "follow-up"},
                ],
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert response._hidden_params["model_id"] == "dep-b2"
    assert [base for base, _ in seen] == ["https://dep-a.example.invalid/v1", "https://dep-b2.example.invalid/v1"]
    assert seen[1][1][0] == {
        "type": "reasoning",
        "id": "rs_b2",
        "summary": [{"type": "summary_text", "text": "from b2"}],
        "encrypted_content": "rsn_blob_b2",
        "status": "completed",
    }


@pytest.mark.asyncio
async def test_cross_group_fallback_preserves_fallback_reasoning_in_mixed_origin_history() -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a"),
            _fallback_group_deployment("m-b", "dep-b"),
        ],
        fallbacks=[{"m": ["m-b"]}],
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    seen: Final[list[tuple[str, list[dict[str, object]]]]] = []  # mutable-ok: records per-attempt wire payloads

    async def upstream(*, litellm_params, input, **_kwargs):
        seen.append((str(litellm_params.api_base), [dict(item) for item in input] if isinstance(input, list) else []))
        if "dep-a" in str(litellm_params.api_base):
            raise litellm.InternalServerError("upstream A unavailable", llm_provider="openai", model="gpt-5.6")
        return _build_mock_response(output_items=[], response_id="resp_b3")

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            response: Final = await router.aresponses(
                model="m",
                store=False,
                input=[
                    _wrapped_reasoning_item("dep-a", raw_id="rs_a1", blob="gAAAA_blob_a1", summary_text="turn 1 on A"),
                    _wrapped_reasoning_item("dep-b", raw_id="rs_b2", blob="rsn_blob_b2", summary_text="turn 2 on B"),
                    {"type": "message", "role": "user", "content": "turn 3"},
                ],
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert response._hidden_params["model_id"] == "dep-b"
    assert len(seen) == 2
    assert "dep-a" in seen[0][0]
    assert seen[0][1][0]["encrypted_content"] == "gAAAA_blob_a1"
    assert seen[0][1][1] == {"type": "reasoning", "summary": [{"type": "summary_text", "text": "turn 2 on B"}]}
    assert "dep-b" in seen[1][0]
    assert seen[1][1][0] == {"type": "reasoning", "summary": [{"type": "summary_text", "text": "turn 1 on A"}]}
    assert seen[1][1][1] == {
        "id": "rs_b2",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "turn 2 on B"}],
        "encrypted_content": "rsn_blob_b2",
        "status": "completed",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("minted_by", "expected_b_blob", "expected_c_blob"),
    [
        ("dep-c", None, "rsn_blob_origin"),
        ("dep-b", "rsn_blob_origin", None),
    ],
    ids=["origin-is-second-fallback", "origin-is-first-fallback"],
)
async def test_multi_hop_fallback_isolates_reasoning_per_hop(
    minted_by: str,
    expected_b_blob: str | None,
    expected_c_blob: str | None,
) -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a"),
            _fallback_group_deployment("m-b", "dep-b"),
            _fallback_group_deployment("m-c", "dep-c"),
        ],
        fallbacks=[{"m": ["m-b", "m-c"]}],
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    seen: Final[list[tuple[str, list[dict[str, object]]]]] = []  # mutable-ok: records per-attempt wire payloads

    async def upstream(*, litellm_params, input, **_kwargs):
        base: Final = str(litellm_params.api_base)
        seen.append((base, [dict(item) for item in input] if isinstance(input, list) else []))
        if "dep-a" in base or "dep-b" in base:
            raise litellm.InternalServerError("upstream unavailable", llm_provider="openai", model="gpt-5.6")
        return _build_mock_response(output_items=[], response_id="resp_c")

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            response: Final = await router.aresponses(
                model="m",
                store=False,
                input=[
                    _wrapped_reasoning_item(
                        minted_by, raw_id="rs_origin", blob="rsn_blob_origin", summary_text="prior thought"
                    ),
                    {"type": "message", "role": "user", "content": "next turn"},
                ],
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert response._hidden_params["model_id"] == "dep-c"
    assert len(seen) == 3
    assert seen[0][1][0].get("encrypted_content") is None
    assert seen[1][1][0].get("encrypted_content") == expected_b_blob
    assert seen[2][1][0].get("encrypted_content") == expected_c_blob


@pytest.mark.asyncio
async def test_primary_recovery_strips_fallback_deployments_reasoning() -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a"),
            _fallback_group_deployment("m-b", "dep-b"),
        ],
        fallbacks=[{"m": ["m-b"]}],
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    handler: Final = AsyncMock(return_value=_build_mock_response(output_items=[], response_id="resp_a_recovered"))

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=handler,
        ):
            response: Final = await router.aresponses(
                model="m",
                store=False,
                input=[
                    _wrapped_reasoning_item("dep-b", raw_id="rs_b1", blob="rsn_blob_b1", summary_text="from B"),
                    {"type": "message", "role": "user", "content": "primary is back"},
                ],
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert response._hidden_params["model_id"] == "dep-a"
    assert handler.await_count == 1
    assert handler.await_args.kwargs["input"][0] == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "from B"}],
    }


@pytest.mark.asyncio
async def test_per_group_affinity_on_primary_preserves_fallback_reasoning() -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a"),
            _fallback_group_deployment("m-b", "dep-b"),
        ],
        fallbacks=[{"m": ["m-b"]}],
        enable_pre_call_checks=True,
        model_group_affinity_config={"m": ["encrypted_content_affinity"]},
        num_retries=0,
    )
    seen: Final[list[tuple[str, list[dict[str, object]]]]] = []  # mutable-ok: records per-attempt wire payloads

    async def upstream(*, litellm_params, input, **_kwargs):
        seen.append((str(litellm_params.api_base), [dict(item) for item in input] if isinstance(input, list) else []))
        if "dep-a" in str(litellm_params.api_base):
            raise litellm.InternalServerError("upstream A unavailable", llm_provider="openai", model="gpt-5.6")
        return _build_mock_response(output_items=[], response_id="resp_b_per_group")

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            response: Final = await router.aresponses(
                model="m",
                store=False,
                input=[
                    _wrapped_reasoning_item("dep-b", raw_id="rs_b1", blob="rsn_blob_b1", summary_text="from B"),
                    {"type": "message", "role": "user", "content": "follow-up"},
                ],
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert response._hidden_params["model_id"] == "dep-b"
    assert len(seen) == 2
    assert seen[0][1][0].get("encrypted_content") is None
    assert seen[1][1][0]["encrypted_content"] == "rsn_blob_b1"
    assert seen[1][1][0]["id"] == "rs_b1"


@pytest.mark.asyncio
async def test_cross_group_fallback_preserves_anthropic_messages_reasoning_for_fallback_origin() -> None:
    router: Final = litellm.Router(
        model_list=[
            _fallback_group_deployment("m", "dep-a", model="openai/gpt-5-codex"),
            _fallback_group_deployment("m-b", "dep-b", model="openai/gpt-5-codex"),
        ],
        fallbacks=[{"m": ["m-b"]}],
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    seen: Final[list[tuple[str, list[dict[str, object]]]]] = []  # mutable-ok: records per-attempt wire payloads

    async def upstream(*, litellm_params, input, **_kwargs):
        seen.append((str(litellm_params.api_base), [dict(item) for item in input] if isinstance(input, list) else []))
        if "dep-a" in str(litellm_params.api_base):
            raise litellm.InternalServerError("upstream A unavailable", llm_provider="openai", model="gpt-5-codex")
        return _build_mock_response(
            output_items=[
                {
                    "id": "msg_b1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok from B", "annotations": []}],
                }
            ],
            response_id="resp_msg_b1",
        )

    messages: Final = _bridge_replayed_anthropic_messages(minted_by="dep-b")
    caller_assistant_content: Final = list(messages[1]["content"])

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            await router.aanthropic_messages(
                model="m",
                max_tokens=64,
                messages=messages,
                litellm_metadata={},
            )
    finally:
        router.retire()

    assert len(seen) == 2
    assert "dep-a" in seen[0][0]
    assert not any(item.get("encrypted_content") for item in seen[0][1])
    assert "dep-b" in seen[1][0]
    b_encrypted: Final = [item.get("encrypted_content") for item in seen[1][1] if item.get("encrypted_content")]
    assert b_encrypted == ["gAAAAA_turn_one", "gAAAAA_turn_one"]
    assert messages[1]["content"] == caller_assistant_content


@pytest.mark.asyncio
@pytest.mark.parametrize("target_mode", ["direct-origin", "boundary-peer"])
async def test_secondary_origin_pin_does_not_attribute_unmarked_reasoning_to_selected_deployment(
    target_mode: str,
) -> None:
    target_deployment: Final = (
        _fallback_group_deployment("m-b", "dep-b")
        if target_mode == "direct-origin"
        else {
            "model_name": "m-b",
            "litellm_params": {
                "model": "openai/gpt-5.6",
                "api_base": "https://dep-b.example.invalid/v1",
                "api_key": "key-dep-b",
            },
            "model_info": {"id": "dep-b-peer"},
        }
    )
    model_list: Final = [
        _fallback_group_deployment("m", "dep-a"),
        *(
            [_fallback_group_deployment("m-b-origin", "dep-b"), target_deployment]
            if target_mode == "boundary-peer"
            else [target_deployment]
        ),
    ]
    router: Final = litellm.Router(
        model_list=model_list,
        enable_pre_call_checks=True,
        optional_pre_call_checks=["encrypted_content_affinity"],
        num_retries=0,
    )
    seen: Final[list[list[dict[str, object]]]] = []  # mutable-ok: records wire payloads

    async def upstream(*, input, **_kwargs):
        seen.append([dict(item) for item in input] if isinstance(input, list) else [])
        return _build_mock_response(output_items=[], response_id="resp_b_clean")

    try:
        with patch(
            "litellm.llms.custom_httpx.llm_http_handler.BaseLLMHTTPHandler.async_response_api_handler",
            new=AsyncMock(side_effect=upstream),
        ):
            response: Final = await router.aresponses(
                model="m-b",
                store=False,
                input=[
                    _wrapped_reasoning_item("dep-a", raw_id="rs_a1", blob="gAAAA_marked_a", summary_text="marked A"),
                    {
                        "type": "reasoning",
                        "id": "rs_a_unmarked",
                        "summary": [{"type": "summary_text", "text": "unmarked A"}],
                        "encrypted_content": "gAAAA_unmarked_a",
                        "status": "completed",
                    },
                    _wrapped_reasoning_item("dep-b", raw_id="rs_b1", blob="rsn_marked_b", summary_text="marked B"),
                    {"type": "message", "role": "user", "content": "next turn"},
                ],
                litellm_metadata={},
            )
    finally:
        router.retire()

    expected_id: Final = "dep-b" if target_mode == "direct-origin" else "dep-b-peer"
    assert response._hidden_params["model_id"] == expected_id
    assert len(seen) == 1
    assert seen[0][:3] == [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "marked A"}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "unmarked A"}]},
        {
            "id": "rs_b1",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "marked B"}],
            "encrypted_content": "rsn_marked_b",
            "status": "completed",
        },
    ]
