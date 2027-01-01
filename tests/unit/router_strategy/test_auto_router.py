import asyncio
import json
from typing import Any, Dict, Final, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


from litellm.exceptions import Timeout as LiteLLMTimeout
from litellm.router_api import RoutingContext
from litellm.router_strategy.auto_router.auto_router import AutoRouter

pytestmark_skip_beta = pytest.mark.skip(reason="Skipping auto router tests - beta feature")


class TestExtractTextFromMessages:
    """Tests for AutoRouter._extract_text_from_messages (no semantic_router dependency)."""

    def test_should_extract_content_from_simple_user_message(self):
        messages = [{"role": "user", "content": "Hello world"}]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == "Hello world"

    def test_should_extract_last_user_message_from_tool_call_conversation(self):
        messages = [
            {"role": "user", "content": "What's the weather in NYC?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"location": "NYC"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "content": "72°F and sunny",
            },
            {"role": "user", "content": "Now tell me about London"},
        ]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == "Now tell me about London"

    def test_should_find_user_message_when_last_message_is_assistant_with_tool_calls(
        self,
    ):
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
        ]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == "What's the weather?"

    def test_should_find_user_message_when_last_message_is_tool_response(self):
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "content": "72°F and sunny",
            },
        ]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == "What's the weather?"

    def test_should_handle_multimodal_content_list(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/img.png"},
                    },
                ],
            }
        ]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == "What's in this image?"

    def test_should_handle_multimodal_content_with_multiple_text_blocks(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "First part"},
                    {"type": "text", "text": "Second part"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/img.png"},
                    },
                ],
            }
        ]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == "First part Second part"

    def test_should_return_empty_string_when_user_content_is_none(self):
        messages = [{"role": "user", "content": None}]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == ""

    def test_should_return_empty_string_when_no_user_messages(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
        ]
        result = AutoRouter._extract_text_from_messages(messages)
        assert result == ""

    def test_should_return_empty_string_for_empty_messages_list(self):
        result = AutoRouter._extract_text_from_messages([])
        assert result == ""

    def test_should_skip_trailing_tool_result_user_turn_and_extract_prior_human_ask(self):
        messages = [
            {"role": "user", "content": "fix this python stack trace"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "app.py"}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "Traceback..."}],
            },
        ]
        assert AutoRouter._extract_text_from_messages(messages) == "fix this python stack trace"

    def test_should_strip_system_reminder_blocks_and_keep_human_ask(self):
        messages = [
            {
                "role": "user",
                "content": "<system-reminder>project instructions</system-reminder>\nfix this python stack trace",
            }
        ]
        assert AutoRouter._extract_text_from_messages(messages) == "fix this python stack trace"

    def test_should_skip_reminder_only_last_user_turn_and_walk_back_to_human_ask(self):
        messages = [
            {"role": "user", "content": "fix this python stack trace"},
            {"role": "assistant", "content": "Checking."},
            {"role": "user", "content": "<system-reminder>You are in plan mode.</system-reminder>"},
        ]
        assert AutoRouter._extract_text_from_messages(messages) == "fix this python stack trace"

    def test_should_return_empty_string_when_all_user_turns_are_tool_results_or_reminders(self):
        messages = [
            {"role": "user", "content": "<system-reminder>context only</system-reminder>"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}]},
        ]
        assert AutoRouter._extract_text_from_messages(messages) == ""


@pytest.fixture
def mock_router_instance():
    """Create a mock LiteLLM Router instance."""
    router = MagicMock()
    router.acompletion = AsyncMock()
    return router


@pytest.fixture
def mock_semantic_router():
    """Create a mock SemanticRouter instance."""
    mock_router = MagicMock()
    mock_route = MagicMock()
    mock_route.name = "test-route"
    mock_router.routes = [mock_route]
    return mock_router


@pytest.fixture
def mock_route_choice():
    """Create a mock RouteChoice instance."""
    mock_choice = MagicMock()
    mock_choice.name = "test-model"
    return mock_choice


@pytestmark_skip_beta
class TestAutoRouter:
    """Test class for AutoRouter methods."""

    @patch("semantic_router.routers.SemanticRouter")
    def test_init(self, mock_semantic_router_class, mock_router_instance):
        """Test that AutoRouter initializes correctly with all required parameters."""
        # Arrange
        mock_semantic_router_class.from_json.return_value = mock_semantic_router_class

        model_name = "test-auto-router"
        router_config_path = "test/path/router.json"
        default_model = "gpt-4o-mini"
        embedding_model = "text-embedding-model"

        # Act
        auto_router = AutoRouter(
            model_name=model_name,
            auto_router_config_path=router_config_path,
            default_model=default_model,
            embedding_model=embedding_model,
            ctx=RoutingContext(mock_router_instance),
        )

        # Assert
        assert auto_router.auto_router_config_path == router_config_path
        assert auto_router.auto_sync_value == AutoRouter.DEFAULT_AUTO_SYNC_VALUE
        assert auto_router.default_model == default_model
        assert auto_router.embedding_model == embedding_model
        assert auto_router.ctx.belongs_to(mock_router_instance)
        assert auto_router.routelayer is None
        mock_semantic_router_class.from_json.assert_called_once_with(router_config_path)

    @pytest.mark.asyncio
    @patch("semantic_router.routers.SemanticRouter")
    @patch("litellm.router_strategy.auto_router.litellm_encoder.LiteLLMRouterEncoder")
    async def test_async_pre_routing_hook_with_route_choice(
        self,
        mock_encoder_class,
        mock_semantic_router_class,
        mock_router_instance,
        mock_route_choice,
    ):
        """Test async_pre_routing_hook returns correct model when route is found."""
        # Arrange
        mock_loaded_router = MagicMock()
        mock_loaded_router.routes = ["route1", "route2"]
        mock_semantic_router_class.from_json.return_value = mock_loaded_router

        mock_routelayer = MagicMock()
        mock_routelayer.return_value = mock_route_choice
        mock_semantic_router_class.return_value = mock_routelayer

        auto_router = AutoRouter(
            model_name="test-auto-router",
            auto_router_config_path="test/path/router.json",
            default_model="gpt-4o-mini",
            embedding_model="text-embedding-model",
            ctx=RoutingContext(mock_router_instance),
        )

        messages = [{"role": "user", "content": "test message"}]

        # Act
        result = await auto_router.async_pre_routing_hook(model="test-model", request_kwargs={}, messages=messages)

        # Assert
        assert result is not None
        assert result.model == "test-model"  # Should use the route choice name
        assert result.messages == messages
        mock_routelayer.assert_called_once_with(text="test message")

    @pytest.mark.asyncio
    @patch("semantic_router.routers.SemanticRouter")
    @patch("litellm.router_strategy.auto_router.litellm_encoder.LiteLLMRouterEncoder")
    async def test_async_pre_routing_hook_with_list_route_choice(
        self,
        mock_encoder_class,
        mock_semantic_router_class,
        mock_router_instance,
        mock_route_choice,
    ):
        """Test async_pre_routing_hook handles list of RouteChoice objects correctly."""
        # Arrange
        mock_loaded_router = MagicMock()
        mock_loaded_router.routes = ["route1", "route2"]
        mock_semantic_router_class.from_json.return_value = mock_loaded_router

        mock_routelayer = MagicMock()
        mock_routelayer.return_value = [mock_route_choice]  # Return list
        mock_semantic_router_class.return_value = mock_routelayer

        auto_router = AutoRouter(
            model_name="test-auto-router",
            auto_router_config_path="test/path/router.json",
            default_model="gpt-4o-mini",
            embedding_model="text-embedding-model",
            ctx=RoutingContext(mock_router_instance),
        )

        messages = [{"role": "user", "content": "test message"}]

        # Act
        result = await auto_router.async_pre_routing_hook(model="test-model", request_kwargs={}, messages=messages)

        # Assert
        assert result is not None
        assert result.model == "test-model"
        assert result.messages == messages

    @pytest.mark.asyncio
    async def test_async_pre_routing_hook_no_messages(self, mock_router_instance):
        """Test async_pre_routing_hook returns None when no messages provided."""
        # Arrange
        with patch("semantic_router.routers.SemanticRouter"):
            auto_router = AutoRouter(
                model_name="test-auto-router",
                auto_router_config_path="test/path/router.json",
                default_model="gpt-4o-mini",
                embedding_model="text-embedding-model",
                ctx=RoutingContext(mock_router_instance),
            )

        # Act
        result = await auto_router.async_pre_routing_hook(model="test-model", request_kwargs={}, messages=None)

        # Assert
        assert result is None


semantic_router = pytest.importorskip("semantic_router", reason="auto-router needs the semantic-router extra")

# SemanticRouter(auto_sync="local") calls the encoder's sync embedding path twice per build:
# once to probe the encoder's output dimension, once to embed ROUTER_CONFIG's one route's
# utterances.
_EMBEDDING_CALLS_PER_ROUTELAYER_BUILD: Final = 2

ROUTER_CONFIG: Final = json.dumps(
    {
        "routes": [
            {
                "name": "code-model",
                "description": "coding asks",
                "utterances": ["fix this stack trace", "refactor this function"],
                "score_threshold": 0.5,
            }
        ]
    }
)


class FixedRouteLayer:
    """Route layer that returns whatever the test tells it to for the query vector it is handed."""

    def __init__(self, route_choice: Any) -> None:
        self.route_choice = route_choice

    async def acall(self, vector: Any) -> Any:
        if isinstance(self.route_choice, BaseException):
            raise self.route_choice
        return self.route_choice


def _embedding_response(input: List[str]) -> Any:
    import litellm

    return litellm.EmbeddingResponse(
        data=[{"embedding": [0.1, 0.2], "index": i, "object": "embedding"} for i in range(len(input))]
    )


class StubEmbeddingRouter:
    """Stands in for the LiteLLM Router, recording the text and kwargs each query embedding was made with."""

    def __init__(self) -> None:
        self.seen_text: str | None = None
        self.aembedding_kwargs: Dict[str, Any] | None = None

    def embedding(self, input: List[str], model: str, **kwargs: Any) -> Any:
        return _embedding_response(input)

    async def aembedding(self, input: List[str], model: str, **kwargs: Any) -> Any:
        self.seen_text = input[0]
        self.aembedding_kwargs = kwargs
        return _embedding_response(input)


class FailingEmbeddingRouter(StubEmbeddingRouter):
    """Router whose query embedding fails, as it does when the prompt exceeds the encoder's window."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error or ValueError(
            "litellm.InternalServerError: input is too large to process. increase the physical batch size"
        )

    async def aembedding(self, input: List[str], model: str, **kwargs: Any) -> Any:
        raise self.error


def _auto_router(routelayer: Any, router: Any = None, **kwargs: Any) -> AutoRouter:
    auto_router: Final = AutoRouter(
        model_name="my-auto-router",
        auto_router_config=ROUTER_CONFIG,
        default_model="fallback-model",
        embedding_model="text-embedding-3-small",
        ctx=RoutingContext(router or StubEmbeddingRouter()),
        **kwargs,
    )
    auto_router.routelayer = routelayer
    return auto_router


@pytest.mark.parametrize("routes", [{}, ""])
def test_should_load_no_routes_from_an_empty_non_list_routes_value(routes: object) -> None:
    auto_router: Final = AutoRouter(
        model_name="my-auto-router",
        auto_router_config=json.dumps({"routes": routes}),
        default_model="fallback-model",
        embedding_model="text-embedding-3-small",
        ctx=RoutingContext(StubEmbeddingRouter()),
    )

    assert auto_router.loaded_routes == []


class TestAutoRouterAlwaysResolvesARoutableModel:
    """The hook returns the alias's default model instead of failing or leaking the alias downstream."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("request_model", ["my-auto-router", "public-router-alias"])
    async def test_should_fall_back_to_default_model_when_the_embedding_call_fails(self, request_model: str) -> None:
        auto_router: Final = _auto_router(FixedRouteLayer(None), router=FailingEmbeddingRouter())

        result: Final = await auto_router.async_pre_routing_hook(
            model=request_model,
            request_kwargs={},
            messages=[{"role": "user", "content": "a" * 100_000}],
        )

        assert result is not None
        assert result.model == "fallback-model"
        assert result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "fallback-model",
            "cause": "semantic_error",
            "classifier_model": auto_router.embedding_model,
            "classifier_failure_reason": "classifier_error",
            "classifier_error_type": "ValueError",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("request_model", ["my-auto-router", "public-router-alias"])
    async def test_should_fall_back_to_default_model_when_no_route_matches(self, request_model: str) -> None:
        auto_router: Final = _auto_router(FixedRouteLayer(None))

        result: Final = await auto_router.async_pre_routing_hook(
            model=request_model,
            request_kwargs={},
            messages=[{"role": "user", "content": "nothing like any route"}],
        )

        assert result is not None
        # Leaving "my-auto-router" here fails downstream with "Unmapped LLM provider".
        assert result.model == "fallback-model"
        assert result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "fallback-model",
            "cause": "semantic_no_match",
            "classifier_model": auto_router.embedding_model,
        }

    @pytest.mark.asyncio
    async def test_should_fall_back_to_default_model_when_the_route_layer_returns_an_empty_list(self):
        auto_router: Final = _auto_router(FixedRouteLayer([]))

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": "nothing like any route"}],
        )

        assert result is not None
        assert result.model == "fallback-model"

    @pytest.mark.asyncio
    async def test_should_route_to_the_first_choice_when_the_route_layer_returns_a_populated_list(self):
        from semantic_router.schema import RouteChoice

        auto_router: Final = _auto_router(
            FixedRouteLayer([RouteChoice(name="code-model"), RouteChoice(name="chat-model")])
        )

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert result is not None
        assert result.model == "code-model"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("request_model", ["my-auto-router", "public-router-alias"])
    async def test_should_still_route_to_the_matched_route_when_one_matches(self, request_model: str) -> None:
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model=request_model,
            request_kwargs={},
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert result is not None
        assert result.model == "code-model"
        assert router.seen_text == "fix this stack trace"
        assert result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "code-model",
            "cause": "semantic_match",
            "classifier_model": auto_router.embedding_model,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        (
            TimeoutError("private request content"),
            asyncio.TimeoutError("private request content"),
            LiteLLMTimeout(message="private request content", model="embedding", llm_provider="openai"),
        ),
    )
    @pytest.mark.parametrize("wrapped", [False, True])
    async def test_should_record_timeout_without_exception_message(self, error: Exception, wrapped: bool) -> None:
        auto_router: Final = _auto_router(
            FixedRouteLayer(None if wrapped else error),
            router=FailingEmbeddingRouter(error) if wrapped else StubEmbeddingRouter(),
        )
        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router", request_kwargs={}, messages=[{"role": "user", "content": "route this"}]
        )
        assert result is not None and result.model == "fallback-model"
        assert result.routing_decision is not None
        assert result.routing_decision["cause"] == "semantic_error"
        assert result.routing_decision["classifier_failure_reason"] == "timeout"
        assert result.routing_decision["classifier_error_type"] == type(error).__name__
        assert "private request content" not in str(result.routing_decision)

    @pytest.mark.asyncio
    async def test_should_propagate_cancellation_during_matching(self) -> None:
        auto_router: Final = _auto_router(FixedRouteLayer(asyncio.CancelledError()))
        with pytest.raises(asyncio.CancelledError):
            await auto_router.async_pre_routing_hook(
                model="my-auto-router", request_kwargs={}, messages=[{"role": "user", "content": "route this"}]
            )


class TestAutoRouterEmbeddingInputCap:
    """The cap and truncation mode configured on the deployment are what the encoder enforces."""

    def test_should_default_the_cap_and_truncation_to_the_shared_constants(self):
        from litellm.constants import DEFAULT_AUTO_ROUTER_INPUT_TRUNCATION, DEFAULT_AUTO_ROUTER_MAX_INPUT_CHARS

        auto_router: Final = _auto_router(FixedRouteLayer(None))
        assert auto_router.max_input_chars == DEFAULT_AUTO_ROUTER_MAX_INPUT_CHARS
        assert auto_router.input_truncation == DEFAULT_AUTO_ROUTER_INPUT_TRUNCATION

    @pytest.mark.asyncio
    async def test_should_build_its_encoder_with_the_configured_cap_and_truncation(self):
        auto_router: Final = _auto_router(
            None, router=StubEmbeddingRouter(), max_input_chars=777, input_truncation="tail"
        )

        await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert auto_router.routelayer is not None
        assert auto_router.routelayer.encoder is auto_router.encoder
        assert auto_router.encoder.max_input_chars == 777
        assert auto_router.encoder.input_truncation == "tail"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("truncation", "expected_embedded"),
        [
            (None, "prefix logs; " * 2 + "prefix"),
            ("head", "prefix logs; " * 2 + "prefix"),
            ("tail", "fix this stack trace tail prompt"),
        ],
    )
    async def test_should_forward_truncated_slice_according_to_input_truncation(
        self, truncation: object, expected_embedded: str
    ) -> None:
        from semantic_router.schema import RouteChoice

        from litellm.types.litellm_params import AutoRouterInputTruncation

        router: Final = StubEmbeddingRouter()
        prompt: Final = ("prefix logs; " * 20) + "fix this stack trace tail prompt"
        selected: Final[AutoRouterInputTruncation | None] = truncation if truncation in ("head", "tail") else None
        auto_router: Final = (
            _auto_router(
                FixedRouteLayer(RouteChoice(name="code-model")),
                router=router,
                max_input_chars=32,
                input_truncation=selected,
            )
            if selected is not None
            else _auto_router(
                FixedRouteLayer(RouteChoice(name="code-model")),
                router=router,
                max_input_chars=32,
            )
        )

        await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": prompt}],
        )

        assert router.seen_text == expected_embedded

    def test_should_reject_invalid_input_truncation(self) -> None:
        with pytest.raises(ValueError, match="Unsupported auto_router_input_truncation"):
            _auto_router(FixedRouteLayer(None), input_truncation="middle")


class TestAutoRouterRoutesResponsesApiInput:
    """Responses API requests carry the prompt in `input`, not `messages`, and still have to reach the route layer."""

    @pytest.mark.asyncio
    async def test_should_route_a_string_input_when_messages_is_none(self):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={
                "input": "fix this stack trace",
                "litellm_metadata": {"user_api_key_request_route": "/v1/responses"},
            },
            messages=None,
        )

        assert result is not None
        assert result.model == "code-model"
        assert result.messages is None
        assert router.seen_text == "fix this stack trace"

    @pytest.mark.asyncio
    async def test_should_route_a_list_input_with_instructions_when_messages_is_none(self):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={
                "instructions": "You are a coding agent.",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "fix this stack trace"}],
                    }
                ],
                "litellm_metadata": {"user_api_key_request_route": "/v1/responses"},
            },
            messages=None,
        )

        assert result is not None
        assert result.model == "code-model"
        assert router.seen_text is not None
        assert "fix this stack trace" in router.seen_text

    @pytest.mark.asyncio
    async def test_should_skip_routing_when_neither_messages_nor_input_is_present(self):
        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(None), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={"litellm_metadata": {"user_api_key_request_route": "/v1/responses"}},
            messages=None,
        )

        assert result is None
        assert router.seen_text is None

    @pytest.mark.asyncio
    async def test_should_keep_routing_an_empty_messages_list_to_the_default_model(self):
        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(None), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={"messages": [], "litellm_metadata": {"user_api_key_request_route": "/v1/chat/completions"}},
            messages=[],
        )

        assert result is not None
        assert result.model == "fallback-model"
        assert router.seen_text is None
        assert result.routing_decision is not None
        assert result.routing_decision["cause"] == "semantic_no_match"


class TestAutoRouterSkipsHarnessNoiseInAgentTraffic:
    """Semantic auto-router embeds the newest real human ask and falls back without embedding when none exists."""

    @pytest.mark.asyncio
    async def test_should_route_on_prior_human_ask_when_last_user_turn_is_tool_result_only(self):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[
                {"role": "user", "content": "debug this python stack trace"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.py"}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "file body"}],
                },
            ],
        )

        assert result is not None
        assert result.model == "code-model"
        assert router.seen_text == "debug this python stack trace"

    @pytest.mark.asyncio
    async def test_should_strip_system_reminder_blocks_before_embedding(self):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[
                {
                    "role": "user",
                    "content": "<system-reminder>\nAGENTS.md\n</system-reminder>\ndebug this python stack trace",
                }
            ],
        )

        assert result is not None
        assert result.model == "code-model"
        assert router.seen_text == "debug this python stack trace"

    @pytest.mark.asyncio
    async def test_should_use_codex_markers_for_codex_user_agent(self):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={"litellm_metadata": {"user_agent": "codex_cli_rs/0.50.0"}},
            messages=[
                {"role": "user", "content": "debug this python stack trace"},
                {
                    "role": "user",
                    "content": "<environment_context>\ncwd: /work\n</environment_context>",
                },
            ],
        )

        assert result is not None
        assert result.model == "code-model"
        assert router.seen_text == "debug this python stack trace"

    @pytest.mark.asyncio
    async def test_should_fall_back_to_default_model_without_embedding_when_no_human_ask_exists(self):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[
                {"role": "user", "content": "<system-reminder>only harness context</system-reminder>"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}]},
            ],
        )

        assert result is not None
        assert result.model == "fallback-model"
        assert router.seen_text is None
        assert result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "fallback-model",
            "cause": "semantic_no_match",
            "classifier_model": auto_router.embedding_model,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "media_part",
        [
            {"type": "image_url", "image_url": {"url": "https://example.com/diagram.png"}},
            {"type": "audio_url", "audio_url": {"url": "https://example.com/clip.mp3"}},
            {"type": "video_url", "video_url": {"url": "https://example.com/demo.mp4"}},
        ],
        ids=["image_url", "audio_url", "video_url"],
    )
    async def test_should_fall_back_to_default_model_on_media_only_followup_instead_of_reusing_prior_text(
        self, media_part: dict[str, object]
    ):
        from semantic_router.schema import RouteChoice

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(FixedRouteLayer(RouteChoice(name="code-model")), router=router)

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[
                {"role": "user", "content": "Write a sorting algorithm"},
                {"role": "assistant", "content": "Here is a quicksort implementation."},
                {"role": "user", "content": [media_part]},
            ],
        )

        assert result is not None
        assert result.model == "fallback-model"
        assert router.seen_text is None
        assert result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "fallback-model",
            "cause": "semantic_no_match",
            "classifier_model": auto_router.embedding_model,
        }


class TestAutoRouterAttributesItsEmbeddingSpend:
    """The query embedding is billed to the key that sent the request, like any other call it made."""

    @pytest.mark.asyncio
    async def test_should_forward_the_callers_identity_to_the_query_embedding_minus_reservation_and_record_ids(self):
        from litellm.constants import INTERNAL_CALL_ORIGIN_METADATA_KEY

        router: Final = StubEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=router)
        request_kwargs: Final = {
            "metadata": {
                "user_api_key": "hashed-key",
                "user_api_key_team_id": "team-1",
                "user_api_key_budget_reservation": {"reservation_id": "r-1"},
                "trace_id": "trace-1",
                "generation_id": "gen-1",
                "run_id": "run-1",
            },
            "litellm_session_id": "session-1",
        }

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs=request_kwargs,
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert result is not None
        assert router.seen_text == "fix this stack trace"
        assert router.aembedding_kwargs is not None
        forwarded: Final = router.aembedding_kwargs["metadata"]
        assert forwarded["user_api_key"] == "hashed-key"
        assert forwarded["user_api_key_team_id"] == "team-1"
        assert forwarded[INTERNAL_CALL_ORIGIN_METADATA_KEY] == "autorouter_classifier"
        assert "user_api_key_budget_reservation" not in forwarded
        assert forwarded["trace_id"] == "trace-1"
        assert "generation_id" not in forwarded
        assert "run_id" not in forwarded
        assert router.aembedding_kwargs["litellm_session_id"] == "session-1"
        assert router.aembedding_kwargs["proxy_server_request"] == {
            "body": {"model": "text-embedding-3-small", "input": ["fix this stack trace"]}
        }


class ThreadTrackingEmbeddingRouter(StubEmbeddingRouter):
    """Records which OS thread and how many times `embedding()` was called during a build."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding_call_threads: list[int] = []

    def embedding(self, input: list[str], model: str, **kwargs: Any) -> Any:
        import threading

        self.embedding_call_threads.append(threading.get_ident())
        return super().embedding(input, model, **kwargs)


class TestAutoRouterColdStartDoesNotBlockTheEventLoop:
    """The first request through a fresh alias builds the route layer off the event loop thread,
    and concurrent first requests build it exactly once."""

    @pytest.mark.asyncio
    async def test_should_build_the_routelayer_on_a_worker_thread_not_the_event_loop_thread(self):
        import threading

        embedding_router: Final = ThreadTrackingEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=embedding_router)
        event_loop_thread: Final = threading.get_ident()

        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert result is not None
        assert len(embedding_router.embedding_call_threads) == _EMBEDDING_CALLS_PER_ROUTELAYER_BUILD
        assert set(embedding_router.embedding_call_threads) == {embedding_router.embedding_call_threads[0]}
        assert embedding_router.embedding_call_threads[0] != event_loop_thread

    @pytest.mark.asyncio
    async def test_should_build_the_routelayer_exactly_once_under_concurrent_cold_start_requests(self):
        embedding_router: Final = ThreadTrackingEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=embedding_router)

        results: Final = await asyncio.gather(
            *(
                auto_router.async_pre_routing_hook(
                    model="my-auto-router",
                    request_kwargs={},
                    messages=[{"role": "user", "content": "fix this stack trace"}],
                )
                for _ in range(10)
            )
        )

        assert all(result is not None for result in results)
        assert len(embedding_router.embedding_call_threads) == _EMBEDDING_CALLS_PER_ROUTELAYER_BUILD

    @pytest.mark.asyncio
    async def test_should_not_duplicate_the_build_when_a_caller_is_cancelled_mid_build(self):
        """A caller arriving while the first is cancelled mid-build must reuse it, not duplicate it."""
        import threading

        class BlockingEmbeddingRouter(ThreadTrackingEmbeddingRouter):
            def __init__(self) -> None:
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()

            def embedding(self, input: list[str], model: str, **kwargs: Any) -> Any:
                self.started.set()
                self.release.wait(timeout=5)
                return super().embedding(input, model, **kwargs)

        embedding_router: Final = BlockingEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=embedding_router)

        first_call: Final = asyncio.ensure_future(
            auto_router.async_pre_routing_hook(
                model="my-auto-router",
                request_kwargs={},
                messages=[{"role": "user", "content": "fix this stack trace"}],
            )
        )
        while not embedding_router.started.is_set():
            await asyncio.sleep(0.01)

        first_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_call

        second_call: Final = asyncio.ensure_future(
            auto_router.async_pre_routing_hook(
                model="my-auto-router",
                request_kwargs={},
                messages=[{"role": "user", "content": "fix this stack trace"}],
            )
        )
        await asyncio.sleep(0.01)  # let the second call observe the still-running build
        embedding_router.release.set()
        result: Final = await second_call

        assert result is not None
        assert len(embedding_router.embedding_call_threads) == _EMBEDDING_CALLS_PER_ROUTELAYER_BUILD

    @pytest.mark.asyncio
    async def test_should_clear_a_failed_build_even_with_no_caller_left_to_observe_it(self):
        """A build failing after its only caller was cancelled must still clear, not stay cached."""
        import threading

        class FailsOnFirstAttemptEmbeddingRouter(ThreadTrackingEmbeddingRouter):
            def __init__(self) -> None:
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()
                self.attempts = 0

            def embedding(self, input: list[str], model: str, **kwargs: Any) -> Any:
                self.attempts += 1
                attempt = self.attempts
                self.started.set()
                self.release.wait(timeout=5)
                if attempt == 1:
                    raise ValueError("boom")
                return super().embedding(input, model, **kwargs)

        embedding_router: Final = FailsOnFirstAttemptEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=embedding_router)

        first_call: Final = asyncio.ensure_future(
            auto_router.async_pre_routing_hook(
                model="my-auto-router",
                request_kwargs={},
                messages=[{"role": "user", "content": "fix this stack trace"}],
            )
        )
        while not embedding_router.started.is_set():
            await asyncio.sleep(0.01)
        first_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_call

        # Nobody awaits the build now. Let the first attempt fail on its own.
        embedding_router.release.set()
        build_task = auto_router._routelayer_build_task
        assert build_task is not None
        while not build_task.done():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.01)  # let the done-callback (scheduled via call_soon) run

        assert auto_router._routelayer_build_task is None

        embedding_router.started.clear()
        embedding_router.release.clear()
        result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert result is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("error", "expected_reason"),
        [
            (RuntimeError("private route utterance echoed in 503"), "classifier_error"),
            (
                LiteLLMTimeout(message="private route utterance timed out", model="embedding", llm_provider="openai"),
                "timeout",
            ),
        ],
    )
    async def test_should_fall_back_to_default_model_when_cold_start_build_fails_and_recover(
        self, error: Exception, expected_reason: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A cold-start route layer build failure must fall back to default_model and recover on the next call."""
        from collections.abc import Sequence

        class RecoveringEmbeddingRouter(StubEmbeddingRouter):
            def __init__(self, build_error: Exception) -> None:
                super().__init__()
                self.build_error: Final = build_error
                self.fail_build = True

            def embedding(self, input: Sequence[str], model: str) -> object:
                if self.fail_build:
                    raise self.build_error
                return super().embedding(list(input), model)

        embedding_router: Final = RecoveringEmbeddingRouter(error)
        auto_router: Final = _auto_router(None, router=embedding_router)

        with caplog.at_level("WARNING", logger="LiteLLM Router"):
            failed_result: Final = await auto_router.async_pre_routing_hook(
                model="my-auto-router",
                request_kwargs={},
                messages=[{"role": "user", "content": "fix this stack trace"}],
            )

        assert failed_result is not None
        assert failed_result.model == "fallback-model"
        assert failed_result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "fallback-model",
            "cause": "semantic_error",
            "classifier_model": auto_router.embedding_model,
            "classifier_failure_reason": expected_reason,
            "classifier_error_type": type(error).__name__,
        }
        assert "private route utterance" not in caplog.text
        assert type(error).__name__ in caplog.text
        assert auto_router.routelayer is None

        embedding_router.fail_build = False
        recovered_result: Final = await auto_router.async_pre_routing_hook(
            model="my-auto-router",
            request_kwargs={},
            messages=[{"role": "user", "content": "fix this stack trace"}],
        )

        assert recovered_result is not None
        assert recovered_result.model == "code-model"
        assert recovered_result.routing_decision == {
            "router_model_name": "my-auto-router",
            "router_type": "semantic",
            "routed_model": "code-model",
            "cause": "semantic_match",
            "classifier_model": auto_router.embedding_model,
        }
        assert auto_router.routelayer is not None

    @pytest.mark.asyncio
    async def test_should_replace_a_finished_failed_build_task_before_its_cleanup_callback_runs(self) -> None:
        """Callers arriving before the failed task's done-callback runs must start and share one replacement build."""
        import threading
        from collections.abc import Sequence

        class BlockingSuccessEmbeddingRouter(ThreadTrackingEmbeddingRouter):
            def __init__(self) -> None:
                super().__init__()
                self.started: Final = threading.Event()
                self.release: Final = threading.Event()

            def embedding(self, input: Sequence[str], model: str) -> object:
                self.started.set()
                assert self.release.wait(timeout=5), "replacement build was not released"
                return super().embedding(list(input), model)

        async def _already_failed() -> object:
            raise RuntimeError("stale build failure")

        stale_failed_task: Final = asyncio.ensure_future(_already_failed())
        with pytest.raises(RuntimeError, match="stale build failure"):
            await stale_failed_task

        embedding_router: Final = BlockingSuccessEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=embedding_router)
        auto_router._routelayer_build_task = stale_failed_task

        first_retry: Final = asyncio.ensure_future(
            auto_router.async_pre_routing_hook(
                model="my-auto-router",
                request_kwargs={},
                messages=[{"role": "user", "content": "fix this stack trace"}],
            )
        )
        second_retry: Final = asyncio.ensure_future(
            auto_router.async_pre_routing_hook(
                model="my-auto-router",
                request_kwargs={},
                messages=[{"role": "user", "content": "fix this stack trace"}],
            )
        )
        try:
            assert await asyncio.to_thread(embedding_router.started.wait, 5), "replacement build did not start"
            replacement_task: Final = auto_router._routelayer_build_task
            assert replacement_task is not None and replacement_task is not stale_failed_task
            # Delayed cleanup callback from the failed task must not clear the replacement build.
            auto_router._clear_build_task_on_failure(stale_failed_task)
            assert auto_router._routelayer_build_task is replacement_task
        finally:
            embedding_router.release.set()

        results: Final = await asyncio.gather(first_retry, second_retry)

        assert len(embedding_router.embedding_call_threads) == _EMBEDDING_CALLS_PER_ROUTELAYER_BUILD
        assert all(result is not None and result.model == "code-model" for result in results)
        assert all(
            result is not None
            and result.routing_decision is not None
            and result.routing_decision["cause"] == "semantic_match"
            for result in results
        )

    @pytest.mark.asyncio
    async def test_should_fall_back_for_concurrent_cold_start_burst_when_build_fails(self) -> None:
        """Concurrent cold-start callers share one failing build and all fall back to default_model."""
        import threading
        from collections.abc import Sequence

        class FailingBlockingEmbeddingRouter(StubEmbeddingRouter):
            def __init__(self) -> None:
                super().__init__()
                self.started: Final = threading.Event()
                self.release: Final = threading.Event()
                self.attempts = 0

            def embedding(self, input: Sequence[str], model: str) -> object:
                self.attempts += 1
                self.started.set()
                assert self.release.wait(timeout=5), "failing build was not released"
                raise RuntimeError("embedding backend 503")

        embedding_router: Final = FailingBlockingEmbeddingRouter()
        auto_router: Final = _auto_router(None, router=embedding_router)

        tasks: Final = tuple(
            asyncio.ensure_future(
                auto_router.async_pre_routing_hook(
                    model="my-auto-router",
                    request_kwargs={},
                    messages=[{"role": "user", "content": "fix this stack trace"}],
                )
            )
            for _ in range(5)
        )
        try:
            assert await asyncio.to_thread(embedding_router.started.wait, 5), "cold-start build did not start"
            await asyncio.sleep(0)
        finally:
            embedding_router.release.set()

        results: Final = await asyncio.gather(*tasks)

        assert embedding_router.attempts == 1
        assert all(result is not None and result.model == "fallback-model" for result in results)
        assert all(
            result is not None
            and result.routing_decision
            == {
                "router_model_name": "my-auto-router",
                "router_type": "semantic",
                "routed_model": "fallback-model",
                "cause": "semantic_error",
                "classifier_model": auto_router.embedding_model,
                "classifier_failure_reason": "classifier_error",
                "classifier_error_type": "RuntimeError",
            }
            for result in results
        )
