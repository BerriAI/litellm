"""
Tests for Vertex AI partner models count_tokens location resolution.

Ref: https://github.com/BerriAI/litellm/issues/23872
"""

import uuid
from typing import Final, Literal

import pytest
from pydantic import JsonValue

from litellm.litellm_core_utils.prompt_templates.reasoning_utils import MISTRAL_THINKING_SIGNATURE
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation import (
    VertexAIPartnerModelsAnthropicMessagesConfig,
)
from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens import handler as count_tokens_handler
from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import (
    VertexAIPartnerModelsTokenCounter,
    count_tokens_request_body,
)
from litellm.types.router import GenericLiteLLMParams


@pytest.fixture
def counter():
    return VertexAIPartnerModelsTokenCounter()


class TestCountTokensLocationResolution:
    """Verify that vertex_count_tokens_location is respected in handle_count_tokens_request."""

    def _build_litellm_params(
        self,
        vertex_location=None,
        vertex_count_tokens_location=None,
    ):
        params = {}
        if vertex_location is not None:
            params["vertex_location"] = vertex_location
        if vertex_count_tokens_location is not None:
            params["vertex_count_tokens_location"] = vertex_count_tokens_location
        return params

    @pytest.mark.asyncio
    async def test_count_tokens_location_overrides_vertex_location(
        self, counter, monkeypatch
    ):
        """vertex_count_tokens_location should take precedence over vertex_location."""
        captured = {}

        async def fake_ensure_access_token(
            self, credentials, project_id, custom_llm_provider
        ):
            return "fake-token", "fake-project"

        def fake_build_endpoint(
            self, model, project_id, vertex_location, api_base=None
        ):
            captured["vertex_location"] = vertex_location
            return "https://fake-endpoint"

        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_ensure_access_token_async",
            fake_ensure_access_token,
        )
        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_build_count_tokens_endpoint",
            fake_build_endpoint,
        )

        # Mock the HTTP call to avoid real network requests
        class FakeResponse:
            status_code = 200

            def json(self):
                return {"input_tokens": 10}

            def raise_for_status(self):
                pass

        class FakeClient:
            async def post(self, url, headers=None, json=None, **kwargs):
                return FakeResponse()

        import litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler as handler_mod

        monkeypatch.setattr(
            handler_mod, "get_async_httpx_client", lambda **kwargs: FakeClient()
        )

        litellm_params = self._build_litellm_params(
            vertex_location="us-east5",
            vertex_count_tokens_location="europe-west1",
        )

        await counter.handle_count_tokens_request(
            model="claude-sonnet-4-6",
            request_data={"messages": [{"role": "user", "content": "hi"}]},
            litellm_params=litellm_params,
        )

        assert captured["vertex_location"] == "europe-west1"

    @pytest.mark.asyncio
    async def test_claude_without_count_tokens_location_defaults_to_us_east5(
        self, counter, monkeypatch
    ):
        """Claude models without any location should default to us-east5."""
        monkeypatch.delenv("VERTEXAI_LOCATION", raising=False)
        monkeypatch.delenv("VERTEX_LOCATION", raising=False)
        captured = {}

        async def fake_ensure_access_token(
            self, credentials, project_id, custom_llm_provider
        ):
            return "fake-token", "fake-project"

        def fake_build_endpoint(
            self, model, project_id, vertex_location, api_base=None
        ):
            captured["vertex_location"] = vertex_location
            return "https://fake-endpoint"

        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_ensure_access_token_async",
            fake_ensure_access_token,
        )
        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_build_count_tokens_endpoint",
            fake_build_endpoint,
        )

        class FakeResponse:
            status_code = 200

            def json(self):
                return {"input_tokens": 10}

            def raise_for_status(self):
                pass

        class FakeClient:
            async def post(self, url, headers=None, json=None, **kwargs):
                return FakeResponse()

        import litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler as handler_mod

        monkeypatch.setattr(
            handler_mod, "get_async_httpx_client", lambda **kwargs: FakeClient()
        )

        litellm_params = self._build_litellm_params()  # no location at all

        await counter.handle_count_tokens_request(
            model="claude-sonnet-4-6",
            request_data={"messages": [{"role": "user", "content": "hi"}]},
            litellm_params=litellm_params,
        )

        assert captured["vertex_location"] == "us-east5"

    @pytest.mark.asyncio
    async def test_claude_with_vertex_location_uses_it(self, counter, monkeypatch):
        """Claude models with vertex_location but no count_tokens_location should use vertex_location."""
        captured = {}

        async def fake_ensure_access_token(
            self, credentials, project_id, custom_llm_provider
        ):
            return "fake-token", "fake-project"

        def fake_build_endpoint(
            self, model, project_id, vertex_location, api_base=None
        ):
            captured["vertex_location"] = vertex_location
            return "https://fake-endpoint"

        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_ensure_access_token_async",
            fake_ensure_access_token,
        )
        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_build_count_tokens_endpoint",
            fake_build_endpoint,
        )

        class FakeResponse:
            status_code = 200

            def json(self):
                return {"input_tokens": 10}

            def raise_for_status(self):
                pass

        class FakeClient:
            async def post(self, url, headers=None, json=None, **kwargs):
                return FakeResponse()

        import litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler as handler_mod

        monkeypatch.setattr(
            handler_mod, "get_async_httpx_client", lambda **kwargs: FakeClient()
        )

        litellm_params = self._build_litellm_params(vertex_location="asia-southeast1")

        await counter.handle_count_tokens_request(
            model="claude-sonnet-4-6",
            request_data={"messages": [{"role": "user", "content": "hi"}]},
            litellm_params=litellm_params,
        )

        assert captured["vertex_location"] == "asia-southeast1"


class TestCountTokensVersionSuffixStripping:
    """Verify that version suffixes (@default, @20251001, etc.) are stripped
    from model names before sending to the Vertex AI count-tokens endpoint.

    The Vertex AI count-tokens API rejects versioned model names with:
    "claude-sonnet-4-6@default is not supported for token counting"
    while "claude-sonnet-4-6" (without suffix) works correctly.
    """

    def test_strip_version_suffix_at_default(self):
        counter = VertexAIPartnerModelsTokenCounter()
        assert (
            counter._strip_version_suffix("claude-sonnet-4-6@default")
            == "claude-sonnet-4-6"
        )

    def test_strip_version_suffix_at_date(self):
        counter = VertexAIPartnerModelsTokenCounter()
        assert (
            counter._strip_version_suffix("claude-haiku-4-5@20251001")
            == "claude-haiku-4-5"
        )

    def test_strip_version_suffix_no_suffix(self):
        counter = VertexAIPartnerModelsTokenCounter()
        assert counter._strip_version_suffix("claude-sonnet-4-6") == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    async def test_handle_count_tokens_strips_version_from_request_data(
        self, monkeypatch
    ):
        """The model name in request_data sent to the API must have @suffix stripped."""
        counter = VertexAIPartnerModelsTokenCounter()
        captured_json = {}

        async def fake_ensure_access_token(
            self, credentials, project_id, custom_llm_provider
        ):
            return "fake-token", "fake-project"

        def fake_build_endpoint(
            self, model, project_id, vertex_location, api_base=None
        ):
            return "https://fake-endpoint"

        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_ensure_access_token_async",
            fake_ensure_access_token,
        )
        monkeypatch.setattr(
            VertexAIPartnerModelsTokenCounter,
            "_build_count_tokens_endpoint",
            fake_build_endpoint,
        )

        class FakeResponse:
            status_code = 200

            def json(self):
                return {"input_tokens": 10}

        class FakeClient:
            async def post(self, url, headers=None, json=None, **kwargs):
                captured_json.update(json or {})
                return FakeResponse()

        import litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler as handler_mod

        monkeypatch.setattr(
            handler_mod, "get_async_httpx_client", lambda **kwargs: FakeClient()
        )

        await counter.handle_count_tokens_request(
            model="claude-sonnet-4-6@default",
            request_data={
                "model": "claude-sonnet-4-6@default",
                "messages": [{"role": "user", "content": "hi"}],
            },
            litellm_params={"vertex_location": "us-east5"},
        )

        # The model name sent to the API must NOT have the @default suffix
        assert captured_json["model"] == "claude-sonnet-4-6"


@pytest.mark.parametrize("drop_params", [True, False])
def test_count_tokens_counts_tools_the_way_vertex_messages_sends_them(drop_params):
    schema: Final = {"type": "object", "properties": {}}
    eager_tool: Final = {"name": "write", "input_schema": schema, "custom": {"eager_input_streaming": True}}
    request_data: Final = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "read", "input_schema": schema, "custom": {"defer_loading": True}}, eager_tool],
    }

    body: Final = count_tokens_request_body(request_data, "claude-sonnet-4-6", drop_params)

    assert body["messages"] == request_data["messages"]
    assert body["tools"] == [
        {"name": "read", "input_schema": schema, "defer_loading": True},
        {"name": "write", "input_schema": schema} if drop_params else eager_tool,
    ]


def _thought_history(signature: str) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": "Pick a number."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "EqQBCkYIAxgCIkA_anthropic_signed"},
                {"type": "text", "text": "Seven."},
            ],
        },
        {"role": "user", "content": "Double it."},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Gemini reasoning", "signature": signature},
                {"type": "text", "text": "Fourteen."},
            ],
        },
        {"role": "user", "content": "Halve it."},
    ]


_THOUGHT_SIGNATURES: Final = (
    pytest.param("", id="unsigned"),
    pytest.param("c5" * 32, id="minimax-hex-digest"),
    pytest.param(str(uuid.uuid5(uuid.NAMESPACE_DNS, "deepseek.com")), id="deepseek-uuid"),
    pytest.param(MISTRAL_THINKING_SIGNATURE, id="mistral-placeholder"),
)


GEMINI_THOUGHT_HISTORY: Final = _thought_history("")


@pytest.mark.parametrize("signature", _THOUGHT_SIGNATURES)
def test_count_tokens_counts_the_thinking_history_vertex_messages_sends(signature: str):
    model: Final = "claude-sonnet-5-5"
    history: Final = _thought_history(signature)
    sent: Final = VertexAIPartnerModelsAnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=history,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    body: Final = count_tokens_request_body({"model": model, "messages": history}, model, False)

    assert body["messages"] == sent["messages"]
    assert body["messages"][3]["content"] == [{"type": "text", "text": "Fourteen."}]


class _OfflineTokenCounter(VertexAIPartnerModelsTokenCounter):
    async def _ensure_access_token_async(
        self,
        credentials: object,
        project_id: str | None,
        custom_llm_provider: Literal["vertex_ai", "vertex_ai_beta", "gemini"],
    ) -> tuple[str, str]:
        return "fake-token", "fake-project"


class _CountResponse:
    status_code: Final = 200
    text: Final = ""

    def json(self) -> dict[str, int]:
        return {"input_tokens": 10}


@pytest.mark.asyncio
async def test_count_tokens_posts_the_thinking_history_vertex_messages_sends(monkeypatch):
    model: Final = "claude-sonnet-5-5"
    posted: Final[list[object]] = []

    class _RecordingClient:
        async def post(self, url: str, json: object = None, **kwargs: object) -> _CountResponse:
            posted.append(json)
            return _CountResponse()

    monkeypatch.setattr(count_tokens_handler, "get_async_httpx_client", lambda **kwargs: _RecordingClient())
    sent: Final = VertexAIPartnerModelsAnthropicMessagesConfig().transform_anthropic_messages_request(
        model=model,
        messages=GEMINI_THOUGHT_HISTORY,
        anthropic_messages_optional_request_params={"max_tokens": 1024},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    await _OfflineTokenCounter().handle_count_tokens_request(
        model=model,
        request_data={"model": model, "messages": GEMINI_THOUGHT_HISTORY},
        litellm_params={"vertex_location": "us-east5"},
    )

    assert [body["messages"] for body in posted if isinstance(body, dict)] == [sent["messages"]]


@pytest.mark.parametrize("signature", _THOUGHT_SIGNATURES)
def test_count_tokens_keeps_every_thought_as_it_came_for_a_model_that_is_not_claude(signature: str):
    model: Final = "meta/llama-4-maverick-17b-128e-instruct-maas"
    history: Final = _thought_history(signature)

    body: Final = count_tokens_request_body({"model": model, "messages": history}, model, False)

    assert body["messages"] == history


def test_count_tokens_sends_a_message_that_is_not_an_object_as_it_came():
    model: Final = "claude-sonnet-5-5"
    messages: Final = ["hi", *GEMINI_THOUGHT_HISTORY]

    body: Final = count_tokens_request_body({"model": model, "messages": messages}, model, False)

    assert body["messages"] == messages


GEMINI_TOOL_TURN: Final = [
    {"role": "user", "content": "What is the weather in Oslo?"},
    {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "get_weather",
                "input": {"city": "Oslo"},
                "provider_specific_fields": {"signature": "gemini-thought-signature"},
            }
        ],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C"}]},
]
GEMINI_TOOL_TURN_AS_SENT: Final = [
    {"role": "user", "content": "What is the weather in Oslo?"},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Oslo"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C"}]},
]


def test_count_tokens_drops_the_provider_specific_fields_litellm_puts_on_a_returned_block():
    model: Final = "claude-sonnet-5-5"

    body: Final = count_tokens_request_body({"model": model, "messages": GEMINI_TOOL_TURN}, model, False)

    assert body["messages"] == GEMINI_TOOL_TURN_AS_SENT
