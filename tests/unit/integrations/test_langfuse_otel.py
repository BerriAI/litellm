import asyncio
import base64
import contextvars
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, SpanLimits, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Span

import litellm
from litellm.integrations._types.open_inference import SpanAttributes
from litellm.constants import (
    FAILED_PROMPT_TOKEN_ESTIMATE_KEY,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    REDACTED_BY_LITELLM,
)
from litellm.integrations.langfuse.langfuse_otel import LangfuseOtelLogger
from litellm.integrations.langfuse.trace_id import resolve_trace_id
from litellm.integrations.langfuse.langfuse_otel_attributes import LangfuseLLMObsOTELAttributes
from litellm.integrations.opentelemetry import LITELLM_PROXY_REQUEST_SPAN_NAME, OpenTelemetry, OpenTelemetryConfig
from litellm.integrations.otel.model.destination import OtelDestination
from litellm.integrations.otel.plumbing.context import set_request_destinations
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.rerank import RerankResponse
from litellm.types.utils import Choices, Message, ModelResponse, StandardCallbackDynamicParams

CHAT_MESSAGE_DICTS: Final = ({"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi back"})
CHAT_MESSAGE_OBJECTS: Final = tuple(
    Message(role=message["role"], content=message["content"]) for message in CHAT_MESSAGE_DICTS
)
NOT_JSON_ENCODABLE: Final = object()
NON_UTF8_BYTES: Final = b"\x80"
GENERATION_USAGE_AND_PARAM_KEYS: Final = (
    SpanAttributes.LLM_TOKEN_COUNT_PROMPT,
    SpanAttributes.LLM_TOKEN_COUNT_COMPLETION,
    SpanAttributes.LLM_TOKEN_COUNT_TOTAL,
    SpanAttributes.LLM_INVOCATION_PARAMETERS,
)


class TestLangfuseOtelIntegration:
    def test_get_langfuse_otel_config_with_required_env_vars(self):
        """Test that config is created correctly with required environment variables."""
        # Clean environment of any Langfuse-related variables
        env_vars_to_clean = [
            "LANGFUSE_HOST",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "OTEL_EXPORTER_OTLP_HEADERS",
        ]
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
            },
            clear=False,
        ):
            # Remove any existing Langfuse variables
            for var in env_vars_to_clean:
                if var in os.environ:
                    del os.environ[var]

            config = LangfuseOtelLogger.get_langfuse_otel_config()

            assert isinstance(config, OpenTelemetryConfig)
            assert config.exporter == "otlp_http"
            assert "Authorization=Basic" in config.headers
            # Note: We no longer set os.environ explicitly to avoid leakage
            # assert os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") == "https://us.cloud.langfuse.com/api/public/otel"
            # assert "Authorization=Basic" in os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", "")

    def test_get_langfuse_otel_config_missing_keys(self):
        """Test that ValueError is raised when required keys are missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(
                ValueError,
                match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set",
            ):
                LangfuseOtelLogger.get_langfuse_otel_config()

    def test_get_langfuse_otel_config_with_eu_host(self):
        """Test config with EU host."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "https://cloud.langfuse.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            # Endpoint assertion removed as side effect is gone
            assert isinstance(config, OpenTelemetryConfig)

    def test_get_langfuse_otel_config_with_custom_host(self):
        """Test config with custom host."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "https://my-langfuse.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            # Endpoint assertion removed as side effect is gone
            assert isinstance(config, OpenTelemetryConfig)

    def test_get_langfuse_otel_config_with_host_no_protocol(self):
        """Test config with custom host without protocol."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "my-langfuse.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            # Endpoint assertion removed as side effect is gone
            assert isinstance(config, OpenTelemetryConfig)

    def test_set_langfuse_otel_attributes(self):
        """Test that set_langfuse_otel_attributes calls the Arize utils function."""
        from litellm.integrations.langfuse.langfuse_otel_attributes import (
            LangfuseLLMObsOTELAttributes,
        )

        mock_span = MagicMock()
        mock_kwargs = {"test": "kwargs"}
        mock_response = {"test": "response"}

        with patch("litellm.integrations.arize._utils.set_attributes") as mock_set_attributes:
            LangfuseOtelLogger.set_langfuse_otel_attributes(mock_span, mock_kwargs, mock_response)

            mock_set_attributes.assert_called_once_with(
                mock_span, mock_kwargs, mock_response, LangfuseLLMObsOTELAttributes
            )
            mock_span.set_attribute.assert_any_call("langfuse.observation.type", "generation")

    @pytest.mark.parametrize(
        ("messages", "expected_input"),
        [
            (CHAT_MESSAGE_DICTS, list(CHAT_MESSAGE_DICTS)),
            (CHAT_MESSAGE_OBJECTS, [message.model_dump() for message in CHAT_MESSAGE_OBJECTS]),
            (
                (Message(role="user", content="hello", trace_handle=NOT_JSON_ENCODABLE),),
                [{**CHAT_MESSAGE_OBJECTS[0].model_dump(), "trace_handle": str(NOT_JSON_ENCODABLE)}],
            ),
            (
                (Message(role="user", content="hello", audio_bytes=NON_UTF8_BYTES),),
                [{**CHAT_MESSAGE_OBJECTS[0].model_dump(), "audio_bytes": str(NON_UTF8_BYTES)}],
            ),
        ],
        ids=[
            "dict_messages",
            "litellm_message_objects",
            "litellm_message_with_value_json_cannot_encode",
            "litellm_message_with_non_utf8_bytes",
        ],
    )
    def test_generation_keeps_input_model_params_and_token_usage(
        self, messages: Sequence[object], expected_input: Sequence[object]
    ) -> None:
        span: Final = TracerProvider().get_tracer("langfuse-otel-tests").start_span("litellm_request")
        response: Final = ModelResponse(
            model="gpt-4o",
            choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}],
            usage={"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
        )

        LangfuseOtelLogger.set_langfuse_otel_attributes(
            span,
            {"messages": messages, "standard_logging_object": {"model_parameters": {"temperature": 0.2}}},
            response,
        )

        attributes: Final = span.attributes or {}
        assert json.loads(str(attributes["langfuse.observation.input"])) == expected_input
        assert {key: attributes.get(key) for key in GENERATION_USAGE_AND_PARAM_KEYS} == {
            SpanAttributes.LLM_TOKEN_COUNT_PROMPT: 7,
            SpanAttributes.LLM_TOKEN_COUNT_COMPLETION: 3,
            SpanAttributes.LLM_TOKEN_COUNT_TOTAL: 10,
            SpanAttributes.LLM_INVOCATION_PARAMETERS: json.dumps({"temperature": 0.2}),
        }

    def test_set_langfuse_environment_attribute(self):
        """Test that Langfuse environment is set correctly when environment variable is present."""
        mock_span = MagicMock()
        mock_kwargs = {"test": "kwargs"}
        test_env = "staging"

        with patch.dict(os.environ, {"LANGFUSE_TRACING_ENVIRONMENT": test_env}):
            with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
                LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, mock_kwargs, {})

                # safe_set_attribute(span, key, value) → positional args
                mock_safe_set_attribute.assert_any_call(mock_span, "langfuse.environment", test_env)

    def test_set_langfuse_environment_attribute_prefers_dynamic_param(self):
        """Per-key/team langfuse_environment beats the deployment env var."""

        class _RecordingSpan:
            def __init__(self):
                self.attributes = {}

            def set_attribute(self, key, value):
                self.attributes[key] = value

        span = _RecordingSpan()
        mock_kwargs = {"standard_callback_dynamic_params": {"langfuse_environment": "team-a-env"}}

        with patch.dict(os.environ, {"LANGFUSE_TRACING_ENVIRONMENT": "deployment-wide"}):
            LangfuseOtelLogger._set_langfuse_specific_attributes(span, mock_kwargs, {})

        assert span.attributes["langfuse.environment"] == "team-a-env"

    @pytest.mark.parametrize(
        "completion_start_time",
        [
            datetime(2026, 10, 9, 12, 0, 0, 250000, tzinfo=timezone.utc),
            datetime(2026, 10, 9, 12, 0, 0, 250000),
        ],
        ids=["aware", "naive_local_time"],
    )
    def test_set_langfuse_specific_attributes_completion_start_time(self, completion_start_time: datetime):
        """The first-token time goes out the way the Langfuse SDK sends it: a JSON string, with an explicit offset."""
        span: Final = TracerProvider().get_tracer(__name__).start_span("litellm_request")

        LangfuseOtelLogger._set_langfuse_specific_attributes(span, {"completion_start_time": completion_start_time}, {})

        sent: Final = datetime.fromisoformat(json.loads(span.attributes["langfuse.observation.completion_start_time"]))
        assert sent.tzinfo is not None
        assert sent.timestamp() == completion_start_time.timestamp()

    def test_set_langfuse_specific_attributes_without_completion_start_time(self):
        span: Final = TracerProvider().get_tracer(__name__).start_span("litellm_request")

        LangfuseOtelLogger._set_langfuse_specific_attributes(span, {}, {})

        assert "langfuse.observation.completion_start_time" not in span.attributes

    def test_extract_langfuse_metadata_basic(self):
        """Ensure metadata is correctly pulled from litellm_params."""
        metadata_in = {"generation_name": "my-gen", "custom": "data"}
        kwargs = {"litellm_params": {"metadata": metadata_in}}
        extracted = LangfuseOtelLogger._extract_langfuse_metadata(kwargs)
        assert extracted == metadata_in

    def test_extract_langfuse_metadata_with_header_enrichment(self, monkeypatch):
        """_extract_langfuse_metadata should call LangFuseLogger.add_metadata_from_header when available."""
        import sys
        import types

        # Build a stub module + class on-the-fly
        stub_module = types.ModuleType("litellm.integrations.langfuse.langfuse")

        class StubLFLogger:
            @staticmethod
            def add_metadata_from_header(litellm_params, metadata):
                # Echo back existing metadata plus a marker
                return {**metadata, "enriched": True}

        stub_module.LangFuseLogger = StubLFLogger  # type: ignore

        # Register stub in sys.modules so import inside method succeeds.
        # Use monkeypatch so the real module is restored after the test runs,
        # preventing sys.modules corruption that would break patch() targets in
        # later tests (the patch would hit the stub while the real module's
        # globals remain unpatched).
        monkeypatch.setitem(sys.modules, "litellm.integrations.langfuse.langfuse", stub_module)  # type: ignore

        kwargs = {"litellm_params": {"metadata": {"foo": "bar"}}}
        extracted = LangfuseOtelLogger._extract_langfuse_metadata(kwargs)
        assert extracted.get("foo") == "bar"
        assert extracted.get("enriched") is True

    def test_set_langfuse_specific_attributes_metadata(self):
        """Verify every supported metadata key maps to the correct OTEL attribute and complex types are JSON-serialised."""
        # Build a sample metadata payload covering all mappings
        metadata = {
            "generation_name": "gen-name",
            "generation_id": "gen-id",
            "parent_observation_id": "parent-id",
            "version": "v1",
            "mask_input": True,
            "mask_output": False,
            "trace_user_id": "user-123",
            "session_id": "sess-456",
            "tags": ["tagA", "tagB"],
            "trace_name": "trace-name",
            "trace_id": "trace-id",
            "trace_metadata": {"k": "v"},
            "trace_version": "t-ver",
            "trace_release": "rel-1",
            "existing_trace_id": "existing-id",
            "update_trace_keys": ["key1", "key2"],
            "debug_langfuse": True,
        }
        kwargs = {"litellm_params": {"metadata": metadata}}

        # Capture calls to safe_set_attribute
        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(MagicMock(), kwargs, None)

            # Build expected calls manually for clarity
            from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

            expected = {
                LangfuseSpanAttributes.GENERATION_NAME.value: "gen-name",
                LangfuseSpanAttributes.GENERATION_ID.value: "gen-id",
                LangfuseSpanAttributes.PARENT_OBSERVATION_ID.value: "parent-id",
                LangfuseSpanAttributes.VERSION.value: "t-ver",
                LangfuseSpanAttributes.MASK_INPUT.value: True,
                LangfuseSpanAttributes.MASK_OUTPUT.value: False,
                LangfuseSpanAttributes.TRACE_USER_ID.value: "user-123",
                LangfuseSpanAttributes.SESSION_ID.value: "sess-456",
                # Lists / dicts should be JSON strings
                LangfuseSpanAttributes.TAGS.value: json.dumps(["tagA", "tagB"]),
                LangfuseSpanAttributes.TRACE_NAME.value: "trace-name",
                LangfuseSpanAttributes.TRACE_ID.value: "traceid",  # stripped dashes
                LangfuseSpanAttributes.TRACE_METADATA.value: json.dumps({"k": "v"}),
                LangfuseSpanAttributes.RELEASE.value: "rel-1",
                LangfuseSpanAttributes.EXISTING_TRACE_ID.value: "existing-id",
                LangfuseSpanAttributes.UPDATE_TRACE_KEYS.value: json.dumps(["key1", "key2"]),
                LangfuseSpanAttributes.DEBUG_LANGFUSE.value: True,
            }

            # Flatten the actual calls into {key: value}
            actual = {
                call.args[1]: call.args[2]  # (span, key, value)
                for call in mock_safe_set_attribute.call_args_list
            }

            assert actual == expected, "Mismatch between expected and actual OTEL attribute mapping."

    @pytest.mark.parametrize(
        "metadata, expected_version",
        [
            (
                {"version": "v-observation", "trace_version": "v-trace"},
                "v-trace",
            ),
            ({"trace_version": "v-trace"}, "v-trace"),
            ({"version": "v-observation"}, "v-observation"),
            ({"version": "v-observation", "trace_version": ""}, ""),
            ({}, None),
        ],
        ids=[
            "trace-version-wins-as-documented",
            "trace-only",
            "observation-version-is-the-fallback",
            "empty-trace-version-is-not-absent",
            "neither-key-emits-nothing",
        ],
    )
    def test_version_emitted_on_langfuse_v4_key(self, metadata, expected_version):
        kwargs = {"litellm_params": {"metadata": {"trace_release": "rel-9", **metadata}}}

        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(MagicMock(), kwargs, None)

        emitted = {call.args[1]: call.args[2] for call in mock_safe_set_attribute.call_args_list}

        if expected_version is None:
            assert "langfuse.version" not in emitted
        else:
            assert emitted["langfuse.version"] == expected_version
        assert emitted["langfuse.release"] == "rel-9"
        for retired_key in (
            "langfuse.generation.version",
            "langfuse.trace.version",
            "langfuse.trace.release",
        ):
            assert retired_key not in emitted

    def test_set_langfuse_specific_attributes_with_content(self):
        """Test that _set_langfuse_specific_attributes correctly sets observation.output with regular content response."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes
        from litellm.types.utils import Choices, ModelResponse

        # Create response with content
        response_obj = ModelResponse(
            id="chatcmpl-test",
            model="gpt-4o",
            choices=[
                Choices(
                    finish_reason="stop",
                    message={
                        "role": "assistant",
                        "content": "The weather in Tokyo is sunny.",
                    },
                )
            ],
        )

        kwargs = {
            "messages": [{"role": "user", "content": "What's the weather in Tokyo?"}],
        }

        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(MagicMock(), kwargs, response_obj)

            expect_output = {
                LangfuseSpanAttributes.OBSERVATION_INPUT.value: [
                    {"role": "user", "content": "What's the weather in Tokyo?"}
                ],
                LangfuseSpanAttributes.OBSERVATION_OUTPUT.value: {
                    "role": "assistant",
                    "content": "The weather in Tokyo is sunny.",
                },
            }

            # Flatten the actual calls into {key: value}
            actual = {
                call.args[1]: json.loads(call.args[2])
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] in expect_output
            }

            assert actual == expect_output, "Mismatch in observation input/output OTEL attributes."

    def test_set_langfuse_specific_attributes_with_tool_calls(self):
        """Test that _set_langfuse_specific_attributes correctly sets observation.output with tool calls in Langfuse format."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes
        from litellm.types.utils import (
            ChatCompletionMessageToolCall,
            Choices,
            Function,
            ModelResponse,
        )

        # Create response with tool calls
        response_obj = ModelResponse(
            id="chatcmpl-test",
            model="gpt-4o",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            ChatCompletionMessageToolCall(
                                function=Function(arguments='{"location":"Tokyo"}', name="get_weather"),
                                id="call_123",
                                type="function",
                            )
                        ],
                    },
                )
            ],
        )

        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(MagicMock(), {}, response_obj)

            expected = {
                LangfuseSpanAttributes.OBSERVATION_OUTPUT.value: [
                    {
                        "id": "chatcmpl-test",
                        "name": "get_weather",
                        "arguments": {"location": "Tokyo"},
                        "call_id": "call_123",
                        "type": "function_call",
                    }
                ]
            }

            # Flatten the actual calls into {key: value}
            actual = {
                call.args[1]: json.loads(call.args[2])
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] in expected
            }
            assert actual == expected, "Mismatch in observation output OTEL attribute for tool calls."

    def test_construct_dynamic_otel_headers_with_langfuse_keys(self):
        """Test that construct_dynamic_otel_headers creates proper auth headers when langfuse keys are provided."""
        from litellm.types.utils import StandardCallbackDynamicParams

        # Create dynamic params with langfuse keys
        dynamic_params = StandardCallbackDynamicParams(
            langfuse_public_key="test_public_key", langfuse_secret_key="test_secret_key"
        )

        logger = LangfuseOtelLogger()
        result = logger.construct_dynamic_otel_headers(dynamic_params)

        # Should return a dict with otlp_auth_headers
        assert result is not None
        assert "Authorization" in result

        # The auth header should contain the basic auth format
        auth_header = result["Authorization"]
        assert auth_header.startswith("Basic ")

        # Verify the header format by decoding
        import base64

        # Extract the base64 part from "Authorization=Basic <base64>"
        base64_part = auth_header.replace("Basic ", "")
        decoded = base64.b64decode(base64_part).decode()

        assert decoded == "test_public_key:test_secret_key"

    def test_construct_dynamic_otel_headers_empty_params(self):
        """Test that construct_dynamic_otel_headers returns empty dict when no langfuse keys are provided."""
        from litellm.types.utils import StandardCallbackDynamicParams

        # Create dynamic params without langfuse keys
        dynamic_params = StandardCallbackDynamicParams()

        logger = LangfuseOtelLogger()
        result = logger.construct_dynamic_otel_headers(dynamic_params)

        # Should return an empty dict
        assert result == {}

    def test_get_langfuse_otel_config_with_otel_host_priority(self):
        """LANGFUSE_OTEL_HOST should take priority over LANGFUSE_HOST."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "https://should-not-be-used.com",
                "LANGFUSE_OTEL_HOST": "https://otel-host.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            assert isinstance(config, OpenTelemetryConfig)
            # Endpoint assertion removed as side effect is gone


def _auth_headers_exported_by(tracer: trace.Tracer, provider: TracerProvider):
    import requests_mock

    with requests_mock.Mocker() as collector:
        collector.post(requests_mock.ANY, status_code=200)
        tracer.start_span("litellm_request").end()
        assert provider.force_flush()
    return [
        (
            request.url,
            {name: request.headers[name] for name in ("Authorization", "x-langfuse-ingestion-version")},
        )
        for request in collector.request_history
    ]


class TestLangfuseOtelKeyDynamicConfig:
    """Key/team-scoped Langfuse credentials must define the full export target
    (OTLP endpoint + auth), not just auth headers on the init-time exporter."""

    CLEAN_ENV_VARS = [
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_OTEL_HOST",
        "OTEL_EXPORTER",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_HEADERS",
        "OTEL_EXPORTER_OTLP_HEADERS",
    ]

    def _clean_env(self):
        cleaned = {k: v for k, v in os.environ.items() if k not in self.CLEAN_ENV_VARS}
        return patch.dict(os.environ, cleaned, clear=True)

    def _dynamic_params(self, **overrides):
        from litellm.types.utils import StandardCallbackDynamicParams

        params = {
            "langfuse_public_key": "key_public",
            "langfuse_secret_key": "key_secret",
            "langfuse_host": "https://langfuse.example.com",
        }
        params.update(overrides)
        return StandardCallbackDynamicParams(**{k: v for k, v in params.items() if v is not None})

    def test_construct_dynamic_otel_config_with_key_credentials(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            config = logger.construct_dynamic_otel_config(self._dynamic_params())

        assert config is not None
        assert config.exporter == "otlp_http"
        assert config.endpoint == "https://langfuse.example.com/api/public/otel"

        import base64

        expected_auth = base64.b64encode(b"key_public:key_secret").decode()
        assert config.headers == f"Authorization=Basic {expected_auth},x-langfuse-ingestion-version=4"

    def test_construct_dynamic_otel_config_host_without_protocol(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            config = logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_host="langfuse.example.com"))

        assert config is not None
        assert config.endpoint == "https://langfuse.example.com/api/public/otel"

    def test_construct_dynamic_otel_config_defaults_to_us_cloud(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            config = logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_host=None))

        assert config is not None
        assert config.endpoint == "https://us.cloud.langfuse.com/api/public/otel"

    def test_construct_dynamic_otel_config_falls_back_to_env_host(self):
        with self._clean_env():
            with patch.dict(os.environ, {"LANGFUSE_HOST": "https://env-host.example.com"}):
                logger = LangfuseOtelLogger()
                config = logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_host=None))

        assert config is not None
        assert config.endpoint == "https://env-host.example.com/api/public/otel"

    def test_construct_dynamic_otel_config_requires_both_keys(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()

            assert logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_secret_key=None)) is None
            assert logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_public_key=None)) is None

    def test_key_dynamic_params_create_otlp_exporter_without_global_env(self):
        """Without global LANGFUSE_* env vars, a request carrying key-scoped Langfuse
        credentials must get a tracer exporting via OTLP HTTP to that key's host."""
        with self._clean_env():
            logger = LangfuseOtelLogger()
            assert logger.OTEL_EXPORTER == "console"

            tracer = logger.get_tracer_to_use_for_request({"standard_callback_dynamic_params": self._dynamic_params()})

        assert tracer is not logger.tracer
        assert len(logger._tracer_provider_cache) == 1

        provider = next(iter(logger._tracer_provider_cache.values())).provider
        expected_auth = base64.b64encode(b"key_public:key_secret").decode()
        assert _auth_headers_exported_by(tracer, provider) == [
            (
                "https://langfuse.example.com/api/public/otel/v1/traces",
                {"Authorization": f"Basic {expected_auth}", "x-langfuse-ingestion-version": "4"},
            )
        ]

    @pytest.mark.parametrize(
        ("otel_v2", "allowed_hosts", "exports_to_key_host"),
        [
            ("true", [], False),
            ("true", ["langfuse.example.com"], True),
            ("true", ["[bad", "langfuse.example.com"], True),
            ("false", [], True),
        ],
        ids=["v2-refused", "v2-allowlisted", "v2-allowlisted-beside-unparseable-entry", "v1-unchecked"],
    )
    def test_key_langfuse_host_refused_by_otel_v2_gets_no_exporter_or_credentials(
        self, monkeypatch: pytest.MonkeyPatch, otel_v2: str, allowed_hosts: list[str], exports_to_key_host: bool
    ) -> None:
        import base64

        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        params: Final = self._dynamic_params()
        monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", allowed_hosts)
        with self._clean_env(), patch.dict(os.environ, {"LITELLM_OTEL_V2": otel_v2}):
            is_otel_v2_enabled.cache_clear()
            try:
                logger: Final = LangfuseOtelLogger()
                config: Final = logger.construct_dynamic_otel_config(params)
                headers: Final = logger.construct_dynamic_otel_headers(params)
            finally:
                is_otel_v2_enabled.cache_clear()

        expected_auth: Final = base64.b64encode(b"key_public:key_secret").decode()
        assert (config.endpoint if config else None) == (
            "https://langfuse.example.com/api/public/otel" if exports_to_key_host else None
        )
        assert headers == (
            {"Authorization": f"Basic {expected_auth}", "x-langfuse-ingestion-version": "4"}
            if exports_to_key_host
            else {}
        )

    @pytest.mark.parametrize(
        ("otel_v2", "langfuse_host", "expected_endpoint"),
        [
            ("true", "https://[invalid", None),
            ("true", "http://[::1", None),
            ("invalid", None, "https://us.cloud.langfuse.com/api/public/otel"),
            ("invalid", "https://langfuse.example.com", "https://langfuse.example.com/api/public/otel"),
        ],
        ids=["v2-unparseable-host", "v2-unclosed-ipv6-host", "invalid-flag-no-host", "invalid-flag-key-host"],
    )
    def test_unparseable_otel_v2_inputs_do_not_raise(
        self, monkeypatch: pytest.MonkeyPatch, otel_v2: str, langfuse_host: str | None, expected_endpoint: str | None
    ) -> None:
        import base64

        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        params: Final = self._dynamic_params(langfuse_host=langfuse_host)
        monkeypatch.setattr(litellm, "provider_url_destination_allowed_hosts", [])
        with self._clean_env(), patch.dict(os.environ, {"LITELLM_OTEL_V2": otel_v2}):
            is_otel_v2_enabled.cache_clear()
            try:
                logger: Final = LangfuseOtelLogger()
                config: Final = logger.construct_dynamic_otel_config(params)
                headers: Final = logger.construct_dynamic_otel_headers(params)
            finally:
                is_otel_v2_enabled.cache_clear()

        expected_auth: Final = base64.b64encode(b"key_public:key_secret").decode()
        assert (config.endpoint if config else None) == expected_endpoint
        assert headers == (
            {"Authorization": f"Basic {expected_auth}", "x-langfuse-ingestion-version": "4"}
            if expected_endpoint
            else {}
        )

    def test_key_dynamic_params_reuse_cached_provider(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            kwargs = {"standard_callback_dynamic_params": self._dynamic_params()}
            logger.get_tracer_to_use_for_request(kwargs)
            logger.get_tracer_to_use_for_request(kwargs)

        assert len(logger._tracer_provider_cache) == 1

    def test_no_dynamic_params_keeps_default_tracer(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            tracer = logger.get_tracer_to_use_for_request({})

        assert tracer is logger.tracer
        assert logger._tracer_provider_cache == {}

    def test_key_credentials_never_passed_to_debug_logger(self):
        """The span-processor debug logs must receive a redacted header value, so the
        key-scoped Langfuse secret never enters a log record regardless of downstream
        handler configuration, while the exporter still gets the real header."""
        from litellm.integrations import opentelemetry as otel_module

        secret = base64.b64encode(b"key_public:key_secret").decode()

        recorded_arguments = []

        def _spy(message, *args, **kwargs):
            recorded_arguments.append(" ".join(str(part) for part in (message, *args)))

        with self._clean_env():
            logger = LangfuseOtelLogger()
            with patch.object(otel_module.verbose_logger, "debug", side_effect=_spy):
                tracer = logger.get_tracer_to_use_for_request(
                    {"standard_callback_dynamic_params": self._dynamic_params()}
                )

        logged = "\n".join(recorded_arguments)
        assert "initializing span processor" in logged
        assert secret not in logged
        assert f"Basic {secret}" not in logged

        provider = next(iter(logger._tracer_provider_cache.values())).provider
        assert _auth_headers_exported_by(tracer, provider) == [
            (
                "https://langfuse.example.com/api/public/otel/v1/traces",
                {"Authorization": f"Basic {secret}", "x-langfuse-ingestion-version": "4"},
            )
        ]


class TestLangfuseOtelResponsesAPI:
    """Test suite for Langfuse OTEL integration with ResponsesAPI"""

    def test_langfuse_otel_with_responses_api(self):
        """Test that Langfuse OTEL logger works with ResponsesAPI responses and logs metadata."""
        # Create a mock ResponsesAPIResponse
        mock_response = ResponsesAPIResponse(
            id="response-123",
            created_at=1234567890,
            output=[
                {
                    "type": "message",
                    "content": [{"type": "text", "text": "Hello from responses API"}],
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
        )

        # Create kwargs with metadata that should be logged
        test_metadata = {
            "user_id": "test123",
            "session_id": "abc456",
            "custom_field": "test_value",
            "generation_name": "responses_test_generation",
            "trace_name": "responses_api_trace",
        }

        kwargs = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "gpt-4o",
            "optional_params": {},
            "litellm_params": {"metadata": test_metadata},
        }

        mock_span = MagicMock()

        from litellm.integrations.langfuse.langfuse_otel_attributes import (
            LangfuseLLMObsOTELAttributes,
        )

        with patch("litellm.integrations.arize._utils.set_attributes") as mock_set_attributes:
            with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
                logger = LangfuseOtelLogger()
                logger.set_langfuse_otel_attributes(mock_span, kwargs, mock_response)

                # Verify that set_attributes was called for general attributes
                mock_set_attributes.assert_called_once_with(
                    mock_span, kwargs, mock_response, LangfuseLLMObsOTELAttributes
                )

                # Verify that Langfuse-specific attributes were set
                mock_safe_set_attribute.assert_any_call(
                    mock_span, "langfuse.generation.name", "responses_test_generation"
                )
                mock_safe_set_attribute.assert_any_call(mock_span, "langfuse.trace.name", "responses_api_trace")

    def test_responses_api_metadata_extraction(self):
        """Test that metadata is correctly extracted from ResponsesAPI kwargs."""
        # Clean up any existing module mocks
        import sys

        if "litellm.integrations.langfuse.langfuse" in sys.modules:
            sys.modules["litellm.integrations.langfuse.langfuse"]

        test_metadata = {
            "user_id": "responses_user_123",
            "session_id": "responses_session_456",
            "custom_metadata": {"key": "value"},
            "generation_name": "responses_generation",
            "trace_id": "custom_trace_id",
        }

        kwargs = {
            "call_type": "responses",
            "model": "gpt-4o",
            "litellm_params": {"metadata": test_metadata},
        }

        extracted_metadata = LangfuseOtelLogger._extract_langfuse_metadata(kwargs)

        # Verify all expected metadata was extracted (may have additional fields from header enrichment)
        for key, value in test_metadata.items():
            assert extracted_metadata[key] == value

        assert extracted_metadata["user_id"] == "responses_user_123"
        assert extracted_metadata["generation_name"] == "responses_generation"
        assert extracted_metadata["trace_id"] == "custom_trace_id"

    def test_responses_api_langfuse_specific_attributes(self):
        """Test that ResponsesAPI metadata maps correctly to Langfuse OTEL attributes."""
        metadata = {
            "generation_name": "responses_gen",
            "generation_id": "resp_gen_123",
            "trace_name": "responses_trace",
            "trace_user_id": "resp_user_456",
            "session_id": "resp_session_789",
            "tags": ["responses", "api", "test"],
            "trace_metadata": {"source": "responses_api", "version": "1.0"},
        }

        kwargs = {"call_type": "responses", "litellm_params": {"metadata": metadata}}

        mock_span = MagicMock()

        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, kwargs, {})

            # Verify specific attributes were set
            from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

            expected_calls = [
                (
                    mock_span,
                    LangfuseSpanAttributes.GENERATION_NAME.value,
                    "responses_gen",
                ),
                (mock_span, LangfuseSpanAttributes.GENERATION_ID.value, "resp_gen_123"),
                (mock_span, LangfuseSpanAttributes.TRACE_NAME.value, "responses_trace"),
                (
                    mock_span,
                    LangfuseSpanAttributes.TRACE_USER_ID.value,
                    "resp_user_456",
                ),
                (
                    mock_span,
                    LangfuseSpanAttributes.SESSION_ID.value,
                    "resp_session_789",
                ),
                (
                    mock_span,
                    LangfuseSpanAttributes.TAGS.value,
                    json.dumps(["responses", "api", "test"]),
                ),
                (
                    mock_span,
                    LangfuseSpanAttributes.TRACE_METADATA.value,
                    json.dumps({"source": "responses_api", "version": "1.0"}),
                ),
            ]

            for expected_call in expected_calls:
                mock_safe_set_attribute.assert_any_call(*expected_call)

    def test_responses_api_with_output(self):
        """Test Langfuse OTEL logger with Responses API output (reasoning + message)."""
        from openai.types.responses import (
            ResponseReasoningItem,
            ResponseOutputMessage,
            ResponseOutputText,
        )
        from openai.types.responses.response_reasoning_item import Summary
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        # Create Responses API response with reasoning and message
        response_obj = ResponsesAPIResponse(
            id="response-456",
            created_at=1625247600,
            output=[
                ResponseReasoningItem(
                    id="reasoning-001",
                    type="reasoning",
                    summary=[
                        Summary(
                            text="Let me analyze this problem step by step...",
                            type="summary_text",
                        ),
                        Summary(
                            text="Now checking the forecast data.",
                            type="summary_text",
                        ),
                    ],
                ),
                ResponseOutputMessage(
                    id="msg-001",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(
                            annotations=[],
                            text="The weather in San Francisco is sunny, 20°C.",
                            type="output_text",
                        )
                    ],
                ),
            ],
        )

        kwargs = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "What's the weather in San Francisco?"}],
            "model": "gpt-4o",
            "optional_params": {},
        }

        mock_span = MagicMock()

        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, kwargs, response_obj)

            # Verify observation output was set
            output_calls = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
            ]

            assert len(output_calls) > 0, "observation.output should be set"
            output_json = output_calls[0].args[2]
            output_data = json.loads(output_json)

            # Verify output contains reasoning and message
            assert isinstance(output_data, list)
            assert len(output_data) == 3

            assert output_data[0]["role"] == "reasoning_summary"
            assert output_data[0]["content"] == "Let me analyze this problem step by step..."
            assert output_data[1]["role"] == "reasoning_summary"
            assert output_data[1]["content"] == "Now checking the forecast data."

            # Verify message
            assert output_data[2]["role"] == "assistant"
            assert output_data[2]["content"] == "The weather in San Francisco is sunny, 20°C."

            trace_output_calls: Final = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.TRACE_OUTPUT.value
            ]
            assert len(trace_output_calls) > 0, "trace.output should be set"
            assert trace_output_calls[0].args[2] == output_json

    def test_responses_api_with_function_calls(self):
        """Test Langfuse OTEL logger with Responses API function_call output."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes
        from openai.types.responses import ResponseFunctionToolCall

        # Create Responses API response with function call
        response_obj = ResponsesAPIResponse(
            id="response-789",
            created_at=1625247700,
            output=[
                ResponseFunctionToolCall(
                    id="fc-123",
                    type="function_call",
                    name="get_weather",
                    call_id="call-abc",
                    arguments='{"location": "San Francisco", "unit": "celsius"}',
                    status="completed",
                )
            ],
        )

        kwargs = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "What's the weather in San Francisco?"}],
            "model": "gpt-4o",
            "optional_params": {},
        }

        mock_span = MagicMock()

        with patch("litellm.integrations.arize._utils.safe_set_attribute") as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, kwargs, response_obj)

            # Verify observation output was set
            output_calls = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
            ]

            assert len(output_calls) > 0, "observation.output should be set"
            output_json = output_calls[0].args[2]
            output_data = json.loads(output_json)

            # Verify output contains function call
            assert isinstance(output_data, list)
            assert len(output_data) == 1

            # Verify function call details
            assert output_data[0]["type"] == "function_call"
            assert output_data[0]["id"] == "fc-123"
            assert output_data[0]["name"] == "get_weather"
            assert output_data[0]["call_id"] == "call-abc"
            assert output_data[0]["arguments"]["location"] == "San Francisco"
            assert output_data[0]["arguments"]["unit"] == "celsius"

    @pytest.mark.parametrize(
        ("namespace", "arguments", "expected_arguments", "expected_namespace"),
        [
            ("diagnostics", '{"value": "hello"}', {"value": "hello"}, {"namespace": "diagnostics"}),
            ("", '{"value": "hello"}', {"value": "hello"}, {"namespace": ""}),
            (None, '{"value": "hello"}', {"value": "hello"}, {}),
            ("diagnostics", REDACTED_BY_LITELLM, {}, {}),
        ],
    )
    def test_responses_api_function_call_keeps_its_namespace(
        self,
        namespace: str | None,
        arguments: str,
        expected_arguments: dict[str, str],
        expected_namespace: dict[str, str],
    ) -> None:
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        response_obj: Final = ResponsesAPIResponse(
            id="response-789",
            created_at=1625247700,
            output=[
                ResponseFunctionToolCall(
                    id="fc-123",
                    type="function_call",
                    name="echo",
                    namespace=namespace,
                    call_id="call-abc",
                    arguments=arguments,
                    status="completed",
                )
            ],
        )
        kwargs: Final = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "Call diagnostics.echo"}],
            "model": "gpt-4o",
            "optional_params": {},
        }
        span: Final = TracerProvider().get_tracer(__name__).start_span("litellm_request")

        LangfuseOtelLogger._set_langfuse_specific_attributes(span, kwargs, response_obj)

        assert isinstance(span, ReadableSpan)
        output: Final = (span.attributes or {})[LangfuseSpanAttributes.OBSERVATION_OUTPUT.value]
        assert isinstance(output, str)
        assert json.loads(output) == [
            {
                "id": "fc-123",
                "name": "echo",
                "call_id": "call-abc",
                "type": "function_call",
                "arguments": expected_arguments,
                **expected_namespace,
            }
        ]

    def test_responses_api_function_call_with_redacted_arguments(self):
        """Sentinel arguments (invalid JSON) must not kill the whole observation output."""
        from openai.types.responses import ResponseFunctionToolCall

        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        response_obj = ResponsesAPIResponse(
            id="response-redacted",
            created_at=1625247700,
            output=[
                ResponseFunctionToolCall(
                    id="fc-redacted",
                    type="function_call",
                    name="get_weather",
                    call_id="call-redacted",
                    arguments="redacted-by-litellm",
                    status="completed",
                )
            ],
        )

        kwargs = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "model": "gpt-4o",
            "optional_params": {},
        }

        mock_span = MagicMock()

        with (
            patch(  # test-quality-ok: the span attribute sink is the observable boundary; sibling tests in this class stub the same seam
                "litellm.integrations.arize._utils.safe_set_attribute"
            ) as mock_safe_set_attribute
        ):
            LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, kwargs, response_obj)

            output_calls = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
            ]

            assert len(output_calls) > 0, "observation.output should still be set"
            output_data = json.loads(output_calls[0].args[2])
            assert output_data[0]["name"] == "get_weather"
            assert output_data[0]["arguments"] == {}


_TRACER: Final = TracerProvider().get_tracer("langfuse-otel-tests")
TRACE_FIELD_KEYS: Final = (
    "langfuse.trace.name",
    "langfuse.trace.input",
    "langfuse.trace.output",
    "langfuse.trace.tags",
)
CALLER: Final = trace.SpanContext(
    trace_id=0x4BF92F3577B34DA6A3CE929D0E0E4736,
    span_id=0x00F067AA0BA902B7,
    is_remote=True,
    trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
)
CHAT_KWARGS: Final = {
    "call_type": "acompletion",
    "messages": [{"role": "user", "content": "weather?"}],
}


def _chat_response(content: str) -> ModelResponse:
    return ModelResponse(
        id="chatcmpl-derived",
        model="gpt-4o",
        choices=[Choices(finish_reason="stop", message={"role": "assistant", "content": content})],
    )


def _stamped(span: Span, kwargs: Mapping[str, object], response_obj: object = None) -> Mapping[str, object]:
    LangfuseOtelLogger._set_langfuse_specific_attributes(span, kwargs, response_obj)
    span.end()
    return dict(getattr(span, "attributes", None) or {})


def _emitted(kwargs: Mapping[str, object], response_obj: object = None) -> Mapping[str, object]:
    return _stamped(_TRACER.start_span("litellm_request"), kwargs, response_obj)


def _trace_fields(attributes: Mapping[str, object]) -> Mapping[str, object]:
    return {key: attributes[key] for key in TRACE_FIELD_KEYS if key in attributes}


class _PresetCache:
    @staticmethod
    def get_preset_cache_key_from_kwargs(**kwargs: object) -> str:  # kwargs-ok: mirrors Cache's signature
        return "preset-abc"


class TestDerivedTraceFields:
    def test_chat_call_derives_trace_name_input_and_output(self) -> None:
        attributes: Final = _emitted({**CHAT_KWARGS, "litellm_params": {"metadata": {}}}, _chat_response("Sunny."))

        assert attributes["langfuse.trace.name"] == "litellm-acompletion"
        assert attributes["langfuse.trace.input"] == attributes["langfuse.observation.input"]
        assert attributes["langfuse.trace.output"] == attributes["langfuse.observation.output"]
        assert json.loads(str(attributes["langfuse.trace.input"])) == [{"role": "user", "content": "weather?"}]
        assert json.loads(str(attributes["langfuse.trace.output"])) == {"role": "assistant", "content": "Sunny."}

    def test_missing_call_type_defaults_to_completion(self) -> None:
        attributes: Final = _emitted(
            {"messages": [{"role": "user", "content": "hi"}], "litellm_params": {"metadata": {}}}
        )

        assert attributes["langfuse.trace.name"] == "litellm-completion"

    def test_caller_trace_name_wins_and_is_the_only_name(self) -> None:
        attributes: Final = _emitted(
            {"call_type": "acompletion", "litellm_params": {"metadata": {"trace_name": "caller-trace"}}}
        )

        assert attributes["langfuse.trace.name"] == "caller-trace"

    def test_existing_trace_id_keeps_caller_tags_and_leaves_derived_trace_fields_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "langfuse_default_tags", ["cache_hit"])
        attributes: Final = _emitted(
            {
                **CHAT_KWARGS,
                "cache_hit": True,
                "litellm_params": {"metadata": {"existing_trace_id": "abc123", "tags": ["experiment"]}},
                "standard_logging_object": {"request_tags": ["injected"]},
            },
            _chat_response("hi"),
        )

        assert _trace_fields(attributes) == {"langfuse.trace.tags": json.dumps(["experiment"])}
        assert attributes["langfuse.trace.existing_id"] == "abc123"
        assert "langfuse.observation.input" in attributes
        assert "langfuse.observation.output" in attributes

    @pytest.mark.parametrize(
        ("mask_flags", "masked_trace_keys"),
        [
            ({"mask_input": True}, frozenset({"langfuse.trace.input"})),
            ({"mask_output": True}, frozenset({"langfuse.trace.output"})),
            ({"mask_input": True, "mask_output": True}, frozenset({"langfuse.trace.input", "langfuse.trace.output"})),
            (
                {"mask_input": "true", "mask_output": "TRUE"},
                frozenset({"langfuse.trace.input", "langfuse.trace.output"}),
            ),
            ({"mask_input": "false", "mask_output": "False"}, frozenset()),
            ({"mask_input": False, "mask_output": None}, frozenset()),
        ],
    )
    def test_mask_flags_redact_the_derived_trace_io(
        self, mask_flags: Mapping[str, object], masked_trace_keys: frozenset[str]
    ) -> None:
        attributes: Final = _emitted(
            {
                "call_type": "acompletion",
                "messages": [{"role": "user", "content": "secret question"}],
                "litellm_params": {"metadata": mask_flags},
            },
            _chat_response("secret answer"),
        )
        observation_of: Final = {
            "langfuse.trace.input": attributes["langfuse.observation.input"],
            "langfuse.trace.output": attributes["langfuse.observation.output"],
        }

        assert {key: attributes.get(key) for key in observation_of} == {
            key: REDACTED_BY_LITELLM if key in masked_trace_keys else observation
            for key, observation in observation_of.items()
        }

    def test_responses_api_output_mirrors_observation_output_items(self) -> None:
        response_obj: Final = ResponsesAPIResponse(
            id="response-derived",
            created_at=1625247700,
            output=[
                ResponseFunctionToolCall(
                    id="fc-1",
                    type="function_call",
                    name="get_weather",
                    call_id="call-1",
                    arguments='{"city":"sf"}',
                    status="completed",
                )
            ],
        )
        attributes: Final = _emitted({"call_type": "aresponses", "litellm_params": {"metadata": {}}}, response_obj)

        assert attributes["langfuse.trace.name"] == "litellm-aresponses"
        assert attributes["langfuse.trace.output"] == attributes["langfuse.observation.output"]
        assert json.loads(str(attributes["langfuse.trace.output"])) == [
            {
                "id": "fc-1",
                "name": "get_weather",
                "call_id": "call-1",
                "type": "function_call",
                "arguments": {"city": "sf"},
            }
        ]

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            pytest.param(
                [
                    {"type": "output_text", "text": "Part one. ", "annotations": []},
                    {"type": "output_text", "text": "Part two.", "annotations": []},
                ],
                {"role": "assistant", "content": "Part one. Part two."},
                id="every_output_text_part_is_joined",
            ),
            pytest.param(
                [{"type": "refusal", "refusal": "I can't help with that."}],
                {"role": "assistant", "content": "", "refusal": "I can't help with that."},
                id="refusal_only_message_keeps_its_refusal",
            ),
            pytest.param(
                [
                    {"type": "output_text", "text": "Partial answer. ", "annotations": []},
                    {"type": "refusal", "refusal": "I can't continue."},
                ],
                {"role": "assistant", "content": "Partial answer. ", "refusal": "I can't continue."},
                id="refusal_after_text_keeps_both",
            ),
            pytest.param([], {"role": "assistant", "content": ""}, id="empty_content_logs_an_empty_message"),
        ],
    )
    def test_responses_api_message_output_keeps_every_content_part(
        self, content: list[dict[str, object]], expected: dict[str, str]
    ) -> None:
        response_obj: Final = ResponsesAPIResponse(
            id="response-parts",
            created_at=1625247700,
            output=[{"type": "message", "id": "msg-1", "status": "completed", "role": "assistant", "content": content}],
        )
        attributes: Final = _emitted({"call_type": "aresponses", "litellm_params": {"metadata": {}}}, response_obj)

        assert json.loads(str(attributes["langfuse.observation.output"])) == [expected]

    def test_tags_merge_caller_request_and_default_tags_in_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(litellm, "langfuse_default_tags", ["cache_hit", "user_api_key_alias"])
        attributes: Final = _emitted(
            {
                "call_type": "acompletion",
                "cache_hit": True,
                "litellm_params": {"metadata": {"tags": ["a", "b"], "user_api_key_alias": "k1"}},
                "standard_logging_object": {"request_tags": ["b", "c"]},
            }
        )

        assert json.loads(str(attributes["langfuse.trace.tags"])) == [
            "a",
            "b",
            "c",
            "cache_hit:True",
            "user_api_key_alias:k1",
        ]

    def test_default_tags_leave_out_key_and_team_identity_when_redaction_is_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "langfuse_default_tags", ["user_api_key_alias", "team_alias", "environment"])
        monkeypatch.setattr(litellm, "redact_user_api_key_info", True)
        metadata: Final = {"user_api_key_alias": "k1", "team_alias": "team-a", "environment": "prod"}
        attributes: Final = _emitted({"call_type": "acompletion", "litellm_params": {"metadata": metadata}})

        assert json.loads(str(attributes["langfuse.trace.tags"])) == ["environment:prod"]

    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            ({}, ["cache_key:preset-abc"]),
            ({"hidden_params": {"cache_key": "explicit-key"}}, ["cache_key:explicit-key"]),
        ],
        ids=["falls_back_to_the_preset_cache_key", "prefers_hidden_params_over_the_preset"],
    )
    def test_cache_key_default_tag(
        self, monkeypatch: pytest.MonkeyPatch, metadata: Mapping[str, object], expected: Sequence[str]
    ) -> None:
        monkeypatch.setattr(litellm, "langfuse_default_tags", ["cache_key"])
        monkeypatch.setattr(litellm, "cache", _PresetCache())
        attributes: Final = _emitted({"call_type": "acompletion", "litellm_params": {"metadata": metadata}})

        assert json.loads(str(attributes["langfuse.trace.tags"])) == expected

    @pytest.mark.parametrize(
        ("caller_tags", "expected"),
        [
            ("single", ["single", "req"]),
            ("h1, h2", ["h1", "h2", "req"]),
            ("h1,, h2,", ["h1", "h2", "req"]),
            ('["j1", "j2"]', ["j1", "j2", "req"]),
            (["x", 1], ["x", "1", "req"]),
            ("", ["req"]),
        ],
    )
    def test_caller_tags_are_read_the_way_langfuse_reads_a_raw_tags_value(
        self, caller_tags: object, expected: Sequence[str]
    ) -> None:
        attributes: Final = _emitted(
            {
                "call_type": "acompletion",
                "litellm_params": {"metadata": {"tags": caller_tags}},
                "standard_logging_object": {"request_tags": ["req"]},
            }
        )

        assert json.loads(str(attributes["langfuse.trace.tags"])) == expected

    def test_no_tags_anywhere_leaves_trace_tags_unset(self) -> None:
        attributes: Final = _emitted({"call_type": "acompletion", "litellm_params": {"metadata": {}}})

        assert "langfuse.trace.tags" not in attributes

    def test_empty_string_role_is_omitted_from_output(self) -> None:
        response_obj: Final = {"id": "chatcmpl-norole", "choices": [{"message": {"role": "", "content": "hi"}}]}
        attributes: Final = _emitted({"call_type": "acompletion", "litellm_params": {"metadata": {}}}, response_obj)

        assert json.loads(str(attributes["langfuse.observation.output"])) == {"content": "hi"}

    def test_server_tool_calls_lead_the_observation_output(self) -> None:
        response_obj: Final = ModelResponse(
            id="chatcmpl-server",
            choices=[
                Choices(
                    index=0,
                    finish_reason="tool_calls",
                    message=litellm.Message(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                            }
                        ],
                        provider_specific_fields={
                            "server_tool_calls": [
                                {
                                    "id": "srvtoolu_01",
                                    "type": "function",
                                    "function": {"name": "web_search", "arguments": '{"query": "persimmon"}'},
                                }
                            ]
                        },
                    ),
                )
            ],
        )
        attributes: Final = _emitted({"call_type": "acompletion", "litellm_params": {"metadata": {}}}, response_obj)

        assert json.loads(str(attributes["langfuse.observation.output"])) == [
            {
                "id": "chatcmpl-server",
                "name": "web_search",
                "call_id": "srvtoolu_01",
                "type": "function_call",
                "arguments": {"query": "persimmon"},
            },
            {
                "id": "chatcmpl-server",
                "name": "get_weather",
                "call_id": "call_1",
                "type": "function_call",
                "arguments": {"city": "SF"},
            },
        ]

    def test_no_messages_leaves_trace_input_unset_but_emits_output(self) -> None:
        attributes: Final = _emitted(
            {"call_type": "acompletion", "litellm_params": {"metadata": {}}}, _chat_response("hi")
        )

        assert "langfuse.trace.input" not in attributes
        assert "langfuse.observation.input" not in attributes
        assert attributes["langfuse.trace.output"] == attributes["langfuse.observation.output"]

    def test_rerank_call_carries_its_ranked_results_as_observation_and_trace_output(self) -> None:
        results: Final = [
            {"index": 2, "relevance_score": 0.91, "document": {"text": "Paris is the capital of France"}},
            {"index": 0, "relevance_score": 0.12},
        ]

        attributes: Final = _emitted(
            {"call_type": "arerank", "messages": "capital of France?", "litellm_params": {"metadata": {}}},
            RerankResponse(id="rerank-derived", results=results),
        )

        assert json.loads(str(attributes["langfuse.observation.output"])) == results
        assert attributes["langfuse.trace.output"] == attributes["langfuse.observation.output"]

    @pytest.mark.parametrize(
        ("call_type", "response_obj"),
        [
            ("acompletion", _chat_response("東京は晴れです")),
            (
                "acompletion",
                ModelResponse(
                    id="chatcmpl-tool",
                    model="gpt-4o",
                    choices=[
                        Choices(
                            finish_reason="tool_calls",
                            message={
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city": "東京は晴れです"}'},
                                    }
                                ],
                            },
                        )
                    ],
                ),
            ),
            (
                "arerank",
                RerankResponse(
                    id="rerank-1",
                    results=[{"index": 0, "relevance_score": 0.9, "document": {"text": "東京は晴れです"}}],
                ),
            ),
            (
                "aresponses",
                ResponsesAPIResponse(
                    id="resp-1",
                    created_at=1625247600,
                    output=[
                        ResponseOutputMessage(
                            id="msg-1",
                            type="message",
                            role="assistant",
                            status="completed",
                            content=[ResponseOutputText(annotations=[], text="東京は晴れです", type="output_text")],
                        )
                    ],
                ),
            ),
        ],
        ids=["chat_content", "chat_tool_call", "rerank_results", "responses_output"],
    )
    def test_non_ascii_input_and_output_reach_the_span_as_readable_text(
        self, call_type: str, response_obj: object
    ) -> None:
        attributes: Final = _emitted(
            {
                "call_type": call_type,
                "messages": [{"role": "user", "content": "Какая погода в Токио?"}],
                "litellm_params": {"metadata": {}},
            },
            response_obj,
        )

        assert "Какая погода в Токио?" in str(attributes["langfuse.observation.input"])
        assert "Какая погода в Токио?" in str(attributes["langfuse.trace.input"])
        assert "東京は晴れです" in str(attributes["langfuse.observation.output"])
        assert "東京は晴れです" in str(attributes["langfuse.trace.output"])

    def test_a_lone_surrogate_in_the_reply_still_yields_an_output_that_encodes_as_utf8(self) -> None:
        attributes: Final = _emitted(CHAT_KWARGS, _chat_response("half an emoji \ud83d 東京"))

        output: Final = str(attributes["langfuse.observation.output"])
        assert output.encode("utf-8").decode("utf-8") == output
        assert json.loads(output) == {"role": "assistant", "content": "half an emoji \ud83d 東京"}
        assert "東京" in output


_PRICE_LOOKUP_FAILED: Final = {
    "error_str": "This model isn't mapped yet. model=openai/unpriced-model",
    "traceback_str": "",
}


class TestGenAiUsageCost:
    @pytest.mark.parametrize(
        ("cost_fields", "expected_cost"),
        [
            pytest.param({"response_cost": 0.0012345}, 0.0012345, id="priced"),
            pytest.param({"response_cost": 0.0}, 0.0, id="free-model"),
            pytest.param(
                {"response_cost": 0.0, "response_cost_failure_debug_info": _PRICE_LOOKUP_FAILED},
                None,
                id="unpriced",
            ),
            pytest.param(
                {"response_cost": 0.0, "response_cost_failure_debug_info": _PRICE_LOOKUP_FAILED, "cache_hit": True},
                0.0,
                id="unpriced-cache-hit",
            ),
            pytest.param({"response_cost": "not-a-number"}, None, id="malformed-cost"),
        ],
    )
    def test_gen_ai_usage_cost_is_emitted_only_when_the_price_is_known(
        self, cost_fields: Mapping[str, object], expected_cost: float | None
    ) -> None:
        attributes: Final = _emitted(
            {
                **CHAT_KWARGS,
                "litellm_params": {"metadata": {}},
                "standard_logging_object": cost_fields,
            },
            _chat_response("ok"),
        )

        assert attributes.get("gen_ai.usage.cost") == expected_cost


def _proxy_span(parent: Context | None = None) -> Span:
    return _TRACER.start_span(LITELLM_PROXY_REQUEST_SPAN_NAME, context=parent)


def _child_of(parent: Span) -> Span:
    return _TRACER.start_span("litellm_request", context=trace.set_span_in_context(parent))


def _carrying(parent: Span, key: str = "metadata") -> Mapping[str, object]:
    return {**CHAT_KWARGS, "litellm_params": {key: {"litellm_parent_otel_span": parent}}}


class TestDerivedTraceFieldsOnlyOnTracesLitellmStarts:
    def test_a_span_under_an_inbound_traceparent_joins_the_caller_trace(self) -> None:
        span: Final = _TRACER.start_span(
            "litellm_request", context=trace.set_span_in_context(trace.NonRecordingSpan(CALLER))
        )

        attributes: Final = _stamped(span, {**CHAT_KWARGS, "litellm_params": {"metadata": {}}}, _chat_response("ok"))

        assert _trace_fields(attributes) == {}
        assert "langfuse.observation.input" in attributes and "langfuse.observation.output" in attributes

    def test_the_active_app_span_litellm_writes_onto_keeps_its_trace_fields(self) -> None:
        with _TRACER.start_as_current_span("checkout") as app_span:
            app_span.set_attribute("langfuse.trace.name", "checkout")

            attributes: Final = _stamped(
                app_span, {**CHAT_KWARGS, "litellm_params": {"metadata": {}}}, _chat_response("ok")
            )

        assert _trace_fields(attributes) == {"langfuse.trace.name": "checkout"}

    def test_a_litellm_root_span_derives_while_an_app_span_is_current(self) -> None:
        with _TRACER.start_as_current_span("checkout"):
            span: Final = _TRACER.start_span("litellm_request", context=Context())

            attributes: Final = _stamped(
                span, {**CHAT_KWARGS, "litellm_params": {"metadata": {}}}, _chat_response("ok")
            )

        assert attributes["langfuse.trace.name"] == "litellm-acompletion"

    def test_a_span_under_a_caller_provided_parent_span_joins_the_caller_trace(self) -> None:
        caller_span: Final = _TRACER.start_span("caller-root")

        attributes: Final = _stamped(_child_of(caller_span), _carrying(caller_span), _chat_response("ok"))

        assert _trace_fields(attributes) == {}

    @pytest.mark.parametrize("key", ["metadata", "litellm_metadata"])
    def test_a_span_under_litellms_own_unparented_proxy_span_derives(self, key: str) -> None:
        proxy_span: Final = _proxy_span()

        attributes: Final = _stamped(_child_of(proxy_span), _carrying(proxy_span, key), _chat_response("ok"))

        assert attributes["langfuse.trace.name"] == "litellm-acompletion"
        assert attributes["langfuse.trace.input"] == attributes["langfuse.observation.input"]
        assert attributes["langfuse.trace.output"] == attributes["langfuse.observation.output"]

    def test_a_span_under_a_proxy_span_with_an_inbound_traceparent_joins_the_caller_trace(self) -> None:
        proxy_span: Final = _proxy_span(trace.set_span_in_context(trace.NonRecordingSpan(CALLER)))

        attributes: Final = _stamped(_child_of(proxy_span), _carrying(proxy_span), _chat_response("ok"))

        assert _trace_fields(attributes) == {}

    def test_a_span_whose_parent_is_not_the_carried_proxy_span_joins_that_parent_trace(self) -> None:
        other_parent: Final = _TRACER.start_span("caller-root")

        attributes: Final = _stamped(_child_of(other_parent), _carrying(_proxy_span()), _chat_response("ok"))

        assert _trace_fields(attributes) == {}

    def test_an_inbound_traceparent_still_carries_the_caller_trace_name_and_tags(self) -> None:
        span: Final = _TRACER.start_span(
            "litellm_request", context=trace.set_span_in_context(trace.NonRecordingSpan(CALLER))
        )

        attributes: Final = _stamped(
            span,
            {**CHAT_KWARGS, "litellm_params": {"metadata": {"trace_name": "caller-trace", "tags": ["caller"]}}},
            _chat_response("ok"),
        )

        assert _trace_fields(attributes) == {
            "langfuse.trace.name": "caller-trace",
            "langfuse.trace.tags": json.dumps(["caller"]),
        }


ERROR_KEYS: Final = (
    "error.code",
    "http.response.status_code",
    "error.type",
    "error.message",
    "error.llm_provider",
    "error.stack_trace",
)
SPAN_ATTRIBUTE_LIMIT: Final = 128
_LIMITED_TRACER: Final = TracerProvider(span_limits=SpanLimits(max_span_attributes=SPAN_ATTRIBUTE_LIMIT)).get_tracer(
    "langfuse-otel-limit-tests"
)


@dataclass(frozen=True, slots=True)
class ExportedSpan:
    keys: frozenset[str]
    dropped: int


def _exported_full_span(filler: int, *, joins_caller: bool, failed: bool) -> ExportedSpan:
    span: Final = _LIMITED_TRACER.start_span(
        "litellm_request",
        context=trace.set_span_in_context(trace.NonRecordingSpan(CALLER)) if joins_caller else Context(),
    )
    span.set_attributes({f"main.{index}": index for index in range(filler)})
    LangfuseOtelLogger._set_langfuse_specific_attributes(
        span, {**CHAT_KWARGS, "litellm_params": {"metadata": {}}}, _chat_response("ok")
    )
    span.set_attributes(dict.fromkeys(ERROR_KEYS, "scripted failure") if failed else {})
    span.end()
    return ExportedSpan(frozenset(getattr(span, "attributes", None) or {}), getattr(span, "dropped_attributes", 0))


def _failed_tool_span(
    tools: int, usage: Mapping[str, object], *, joins_caller: bool, recovered: bool = False
) -> ReadableSpan:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider(span_limits=SpanLimits(max_span_attributes=SPAN_ATTRIBUTE_LIMIT))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    logger: Final = LangfuseOtelLogger(
        config=OpenTelemetryConfig(exporter="console", skip_set_global=True),
        tracer_provider=provider,
        callback_name="langfuse_otel",
    )
    at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    kwargs: Final = {
        **CHAT_KWARGS,
        **usage,
        "model": "test-model",
        "litellm_params": {
            "metadata": {"trace_id": "a" * 32},
            "proxy_server_request": {
                "headers": {"traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-01"} if joins_caller else {}
            },
        },
        "optional_params": {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": f"lookup_{index}",
                        "description": f"Looks up record {index}",
                        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
                    },
                }
                for index in range(tools)
            ]
        },
        "standard_logging_object": {
            "metadata": {"requester": "test"},
            "error_information": {
                "error_code": "500",
                "error_class": "InternalServerError",
                "error_message": "scripted failure",
                "llm_provider": "openai",
                "traceback": "scripted traceback",
            },
        },
    }
    response: Final = (
        ModelResponse(usage={"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9}) if recovered else None
    )
    try:
        logger.log_failure_event(  # pyright: ignore[reportUnknownMemberType]  # legacy hook is untyped
            kwargs, response, at, at
        )
        (span,) = exporter.get_finished_spans()
        return span
    finally:
        provider.shutdown()


class TestDerivedTraceFieldsAtTheSpanAttributeLimit:
    @pytest.mark.parametrize("failed", [False, True])
    @pytest.mark.parametrize("filler", range(SPAN_ATTRIBUTE_LIMIT - 30, SPAN_ATTRIBUTE_LIMIT + 1))
    def test_trace_fields_never_evict_or_drop_another_attribute(self, filler: int, failed: bool) -> None:
        derived: Final = _exported_full_span(filler, joins_caller=False, failed=failed)
        without_trace_fields: Final = _exported_full_span(filler, joins_caller=True, failed=failed)

        assert without_trace_fields.keys <= derived.keys
        assert derived.dropped == without_trace_fields.dropped

    @pytest.mark.parametrize("tools", range(30, 41))
    @pytest.mark.parametrize(
        ("usage", "recovered"),
        (
            ({}, False),
            ({}, True),
            ({FAILED_PROMPT_TOKEN_ESTIMATE_KEY: None}, False),
            ({FAILED_PROMPT_TOKEN_ESTIMATE_KEY: 7}, False),
        ),
        ids=("no-usage-marker", "recovered-usage", "unknown-usage", "estimated-usage"),
    )
    def test_failed_trace_fields_preserve_existing_attributes(
        self, tools: int, usage: Mapping[str, object], recovered: bool
    ) -> None:
        derived: Final = _failed_tool_span(tools, usage, joins_caller=False, recovered=recovered)
        joined: Final = _failed_tool_span(tools, usage, joins_caller=True, recovered=recovered)

        assert set(joined.attributes or {}) <= set(derived.attributes or {})
        assert derived.dropped_attributes == joined.dropped_attributes
        assert (derived.attributes or {}).get("litellm.usage.provider_status") == (
            "unknown" if FAILED_PROMPT_TOKEN_ESTIMATE_KEY in usage else None
        )
        assert (derived.attributes or {}).get("litellm.usage.estimated_input_tokens") == usage.get(
            FAILED_PROMPT_TOKEN_ESTIMATE_KEY
        )
        if recovered:
            assert (derived.attributes or {})["llm.token_count.prompt"] == 5
            assert (derived.attributes or {})["llm.token_count.completion"] == 4

    def test_a_span_with_room_to_spare_carries_every_trace_field(self) -> None:
        derived: Final = _exported_full_span(SPAN_ATTRIBUTE_LIMIT - 30, joins_caller=False, failed=False)

        assert {"langfuse.trace.name", "langfuse.trace.input", "langfuse.trace.output"} <= derived.keys


LANGFUSE_ENV_ONLY: Final = {
    key: value for key, value in os.environ.items() if not key.startswith(("LANGFUSE_", "OTEL_"))
}


def _decoded_basic_auth(header: str) -> str:
    assert header.startswith("Basic ")
    return base64.b64decode(header.removeprefix("Basic ")).decode()


def test_langfuse_otel_env_config_headers_carry_v4_ingestion_and_basic_auth() -> None:
    with patch.dict(
        os.environ,
        {**LANGFUSE_ENV_ONLY, "LANGFUSE_PUBLIC_KEY": "pk-lf-123", "LANGFUSE_SECRET_KEY": "sk-lf-123"},
        clear=True,
    ):
        logger: Final = LangfuseOtelLogger()
    headers: Final = OpenTelemetry._get_headers_dictionary(logger.config.headers)
    assert headers["x-langfuse-ingestion-version"] == "4"
    assert _decoded_basic_auth(headers["Authorization"]) == "pk-lf-123:sk-lf-123"


def test_langfuse_otel_dynamic_headers_carry_v4_ingestion_and_basic_auth() -> None:
    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        logger: Final = LangfuseOtelLogger()
    headers: Final = logger.construct_dynamic_otel_headers(
        StandardCallbackDynamicParams(langfuse_public_key="pk-lf-dynamic", langfuse_secret_key="sk-lf-dynamic")
    )
    assert headers is not None
    assert headers["x-langfuse-ingestion-version"] == "4"
    assert _decoded_basic_auth(headers["Authorization"]) == "pk-lf-dynamic:sk-lf-dynamic"


def test_langfuse_otel_does_not_start_proxy_request_span() -> None:
    langfuse_provider: Final = TracerProvider()
    generic_provider: Final = TracerProvider()
    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        langfuse_logger: Final = LangfuseOtelLogger(tracer_provider=langfuse_provider)
        generic_logger: Final = OpenTelemetry(
            config=OpenTelemetryConfig(exporter="console", skip_set_global=True), tracer_provider=generic_provider
        )
    started_at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    request_headers: Final = {"Authorization": "Bearer test"}
    try:
        assert (
            langfuse_logger.create_litellm_proxy_request_started_span(start_time=started_at, headers=request_headers)
            is None
        )
        assert (
            generic_logger.create_litellm_proxy_request_started_span(start_time=started_at, headers=request_headers)
            is not None
        )
    finally:
        langfuse_provider.shutdown()
        generic_provider.shutdown()


_HOOK_CALL: Final[Mapping[str, object]] = MappingProxyType({})


def _spans_the_legacy_logger_exports(
    destinations: tuple[OtelDestination, ...], call: Mapping[str, object] = _HOOK_CALL
) -> tuple[str, ...]:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        logger: Final = LangfuseOtelLogger(tracer_provider=provider)
    at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    kwargs: Final[dict[str, object]] = {**CHAT_KWARGS, **call, "litellm_params": {"metadata": {}}}
    server_span: Final = provider.get_tracer("proxy").start_span("POST /v1/chat/completions")

    async def log() -> None:
        set_request_destinations(destinations)
        logger.log_success_event(dict(kwargs), _chat_response("ok"), at, at)  # pyright: ignore[reportUnknownMemberType]  # the v1 logger hooks are untyped
        await logger.async_log_failure_event({**kwargs, "exception": ValueError("boom")}, None, at, at)  # pyright: ignore[reportUnknownMemberType]  # the v1 logger hooks are untyped
        await logger.async_post_call_failure_hook({}, ValueError("boom"), UserAPIKeyAuth(parent_otel_span=server_span))

    try:
        contextvars.copy_context().run(asyncio.run, log())
        return tuple(span.name for span in exporter.get_finished_spans())
    finally:
        provider.shutdown()


_LANGFUSE_DESTINATION: Final = OtelDestination(
    endpoint="http://tenant.local/api/public/otel",
    headers={"Authorization": "Basic dGVuYW50"},
    callback_name="langfuse_otel",
)


_PROVIDER_CALL: Final[Mapping[str, object]] = MappingProxyType(
    {"standard_logging_object": {"id": "c1"}, "api_call_start_time": datetime(2026, 1, 1, tzinfo=timezone.utc)}
)


@pytest.mark.parametrize("call", [_HOOK_CALL, _PROVIDER_CALL], ids=["hook", "provider-call"])
def test_a_request_with_a_langfuse_destination_exports_nothing_through_the_legacy_logger(
    call: Mapping[str, object],
) -> None:
    assert _spans_the_legacy_logger_exports((_LANGFUSE_DESTINATION,), call) == ()


def test_a_call_rejected_before_any_provider_still_exports_through_the_legacy_logger() -> None:
    rejected: Final = {"standard_logging_object": {"id": "c1"}, LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True}

    assert _spans_the_legacy_logger_exports((_LANGFUSE_DESTINATION,), rejected) == (
        "litellm_request",
        "raw_gen_ai_request",
        "litellm_request",
    )


def test_a_request_without_a_langfuse_destination_still_exports_through_the_legacy_logger() -> None:
    logged: Final = (
        "litellm_request",
        "raw_gen_ai_request",
        "litellm_request",
        "Failed Proxy Server Request",
        "POST /v1/chat/completions",
    )

    assert _spans_the_legacy_logger_exports(()) == logged
    assert _spans_the_legacy_logger_exports((_LANGFUSE_DESTINATION.model_copy(update={"callback_name": "arize"}),)) == (
        logged
    )


OBSERVATION_MESSAGES: Final = [{"role": "user", "content": "weather in SF?"}]
OBSERVATION_TOOLS: Final = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
OBSERVATION_FUNCTIONS: Final = [{"name": "get_time", "parameters": {}}]


@pytest.mark.parametrize(
    ("request_kwargs", "expected_input"),
    [
        (
            {
                "messages": OBSERVATION_MESSAGES,
                "optional_params": {"tools": OBSERVATION_TOOLS, "functions": OBSERVATION_FUNCTIONS, "top_p": 0.5},
            },
            {"messages": OBSERVATION_MESSAGES, "functions": OBSERVATION_FUNCTIONS, "tools": OBSERVATION_TOOLS},
        ),
        ({"messages": OBSERVATION_MESSAGES}, {"messages": OBSERVATION_MESSAGES}),
    ],
)
def test_observation_input_carries_the_request_functions_and_tools(
    request_kwargs: Mapping[str, object], expected_input: Mapping[str, object]
) -> None:
    span: Final = _TRACER.start_span("litellm_request")

    LangfuseLLMObsOTELAttributes.set_messages(span, request_kwargs)

    assert json.loads(str(span.attributes["langfuse.observation.input"])) == expected_input


class _FillsEverySpan(SpanProcessor):
    def __init__(self, attributes: int) -> None:
        self.attributes: Final = {f"filler.{index}": index for index in range(attributes)}

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        span.set_attributes(self.attributes)


def _exported_calls(
    *calls: Mapping[str, object], limits: SpanLimits | None = None, fillers: int = 0
) -> tuple[ReadableSpan, ...]:
    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider(span_limits=limits)
    provider.add_span_processor(_FillsEverySpan(fillers))
    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        logger: Final = LangfuseOtelLogger(config=OpenTelemetryConfig(exporter=exporter), tracer_provider=provider)
    provider.add_span_processor(logger._get_span_processor())
    at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def log() -> None:
        for litellm_params in calls:
            own_copy: Final = {
                key: dict(value) if isinstance(value, dict) else value for key, value in litellm_params.items()
            }
            logger.log_success_event({**CHAT_KWARGS, "litellm_params": own_copy}, _chat_response("ok"), at, at)  # pyright: ignore[reportUnknownMemberType]  # the v1 logger hooks are untyped

    try:
        contextvars.copy_context().run(log)
        return tuple(span for span in exporter.get_finished_spans() if span.name == "litellm_request")
    finally:
        provider.shutdown()


def _trace_ids_of_calls(*calls: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(trace.format_trace_id(span.context.trace_id) for span in _exported_calls(*calls))


_NAMED_TRACE: Final = "0af7651916cd43dd8448eb211c80319c"
_NAMED_TRACE_AS_UUID: Final = "0AF76519-16CD-43DD-8448-EB211C80319C"


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"metadata": {"trace_id": _NAMED_TRACE}}, {"metadata": {"trace_id": _NAMED_TRACE}}),
        ({"metadata": {"trace_id": _NAMED_TRACE_AS_UUID}}, {"metadata": {"trace_id": _NAMED_TRACE}}),
        ({"litellm_metadata": {"trace_id": _NAMED_TRACE_AS_UUID}}, {"metadata": {"trace_id": _NAMED_TRACE}}),
        ({"metadata": {"existing_trace_id": _NAMED_TRACE}}, {"litellm_metadata": {"trace_id": _NAMED_TRACE}}),
        (
            {"metadata": {}, "proxy_server_request": {"headers": {"langfuse_trace_id": _NAMED_TRACE}}},
            {"metadata": {"trace_id": _NAMED_TRACE}},
        ),
    ],
    ids=["metadata-32-hex", "metadata-uuid", "litellm_metadata-uuid", "existing_trace_id", "langfuse_trace_id-header"],
)
def test_calls_naming_one_trace_id_share_that_otel_trace(
    first: Mapping[str, object], second: Mapping[str, object]
) -> None:
    assert _trace_ids_of_calls(first, second) == (_NAMED_TRACE, _NAMED_TRACE)


@pytest.mark.parametrize(("field", "exported_as_a_root"), [("trace_id", True), ("existing_trace_id", False)])
def test_a_call_naming_a_trace_is_exported_as_its_root_unless_it_joins_an_existing_one(
    field: str, exported_as_a_root: bool
) -> None:
    (span,) = _exported_calls({"metadata": {field: _NAMED_TRACE}})

    assert trace.format_trace_id(span.context.trace_id) == _NAMED_TRACE
    assert (span.parent is None) is exported_as_a_root


def test_a_call_exported_as_its_named_trace_root_keeps_its_dropped_attribute_count() -> None:
    limits: Final = SpanLimits(max_span_attributes=4)
    (root,) = _exported_calls({"metadata": {"trace_id": _NAMED_TRACE}}, limits=limits, fillers=6)
    (joined,) = _exported_calls({"metadata": {"existing_trace_id": _NAMED_TRACE}}, limits=limits, fillers=6)

    assert (root.parent is None, joined.parent is None) == (True, False)
    assert (len(root.attributes or {}), len(joined.attributes or {})) == (4, 4)
    assert (root.dropped_attributes, joined.dropped_attributes) == (2, 2), (root.attributes, joined.attributes)


def test_calls_naming_one_trace_share_it_under_the_request_span_another_otel_logger_started() -> None:
    def call() -> Mapping[str, object]:
        return {"metadata": {"trace_id": _NAMED_TRACE, "litellm_parent_otel_span": _proxy_span()}}

    assert _trace_ids_of_calls(call(), call()) == (_NAMED_TRACE, _NAMED_TRACE)


def test_a_call_in_a_named_trace_links_to_the_request_span_another_otel_logger_keeps_it_under() -> None:
    request_span: Final = _proxy_span()

    (linked,) = _exported_calls({"metadata": {"trace_id": _NAMED_TRACE, "litellm_parent_otel_span": request_span}})
    (unlinked,) = _exported_calls({"metadata": {"trace_id": _NAMED_TRACE}})

    assert [link.context for link in linked.links] == [request_span.get_span_context()]
    assert tuple(unlinked.links) == ()


def test_calls_naming_one_trace_id_that_is_not_hex_share_the_trace_the_langfuse_callback_hashes_it_to() -> None:
    named: Final = {"metadata": {"trace_id": "order-1234"}}

    assert _trace_ids_of_calls(named, named) == (resolve_trace_id("order-1234"),) * 2


def test_calls_naming_different_trace_ids_stay_in_separate_traces() -> None:
    other: Final = "1" * 32

    assert _trace_ids_of_calls({"metadata": {"trace_id": _NAMED_TRACE}}, {"metadata": {"trace_id": other}}) == (
        _NAMED_TRACE,
        other,
    )


def test_calls_naming_no_trace_id_each_start_their_own_trace() -> None:
    first, second = _trace_ids_of_calls({"metadata": {"session_id": "s"}}, {"metadata": {"session_id": "s"}})

    assert first != second and _NAMED_TRACE not in (first, second)


def test_a_trace_id_the_proxy_copied_from_the_session_header_does_not_merge_the_session_into_one_trace() -> None:
    session: Final = "session-" + "a" * 12
    call: Final = {
        "metadata": {"trace_id": session, "session_id": session},
        "proxy_server_request": {"headers": {"x-litellm-session-id": session}},
    }

    first, second = _trace_ids_of_calls(call, call)

    assert first != second


def test_an_inbound_traceparent_wins_over_a_named_trace_id() -> None:
    caller_trace: Final = trace.format_trace_id(CALLER.trace_id)
    call: Final = {
        "metadata": {"trace_id": _NAMED_TRACE},
        "proxy_server_request": {"headers": {"traceparent": f"00-{caller_trace}-{CALLER.span_id:016x}-01"}},
    }

    assert _trace_ids_of_calls(call) == (caller_trace,)


def test_an_explicit_parent_span_wins_over_a_named_trace_id() -> None:
    parent: Final = _TRACER.start_span("app")
    call: Final = {"metadata": {"trace_id": _NAMED_TRACE, "litellm_parent_otel_span": parent}}

    assert _trace_ids_of_calls(call) == (trace.format_trace_id(parent.get_span_context().trace_id),)


def test_a_call_in_a_named_trace_derives_trace_input_and_output_unless_it_only_continues_an_existing_trace() -> None:
    def derived(field: str) -> tuple[str, ...]:
        logger: Final = LangfuseOtelLogger(tracer_provider=TracerProvider())
        kwargs: Final = {**CHAT_KWARGS, "litellm_params": {"metadata": {field: _NAMED_TRACE}}}
        parent, _ = logger._get_span_context(kwargs)  # pyright: ignore[reportUnknownMemberType]  # the v1 logger hooks are untyped
        span: Final = _TRACER.start_span("litellm_request", context=parent)
        return tuple(sorted(_trace_fields(_stamped(span, kwargs, _chat_response("ok")))))

    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        assert (derived("trace_id"), derived("existing_trace_id")) == (
            ("langfuse.trace.input", "langfuse.trace.name", "langfuse.trace.output"),
            (),
        )


def test_calls_are_logged_and_grouped_without_the_langfuse_sdk_installed() -> None:
    named: Final = {"metadata": {"trace_id": "order-1234"}}
    not_installed: Final = {name: None for name in sys.modules if name == "langfuse" or name.startswith("langfuse.")}
    with patch.dict(
        sys.modules, {**not_installed, "langfuse": None, "litellm.integrations.langfuse.langfuse_sdk": None}
    ):
        assert _trace_ids_of_calls(named, named) == (resolve_trace_id("order-1234"),) * 2
        assert len(set(_trace_ids_of_calls({}, {}))) == 2


_CHART_QUESTION: Final = {"type": "text", "text": "What does this chart show?"}
_CHART_IMAGE: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
_CHART_TOOL_NOTE: Final = {"type": "text", "text": "Rendered the chart."}
_CHART_TOOL_IMAGE: Final = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}
_MESSAGES_WITH_ATTACHMENTS: Final = [
    {
        "role": "user",
        "content": [
            _CHART_QUESTION,
            _CHART_IMAGE,
            {"type": "tool_result", "tool_use_id": "toolu_chart", "content": [_CHART_TOOL_NOTE, _CHART_TOOL_IMAGE]},
        ],
    }
]
_MESSAGES_WITHOUT_ATTACHMENTS: Final = [
    {
        "role": "user",
        "content": [
            _CHART_QUESTION,
            {"type": "tool_result", "tool_use_id": "toolu_chart", "content": [_CHART_TOOL_NOTE]},
        ],
    }
]
_STRIP_SETTING_CASES: Final = pytest.mark.parametrize(
    ("strip", "exported_messages"),
    [(True, _MESSAGES_WITHOUT_ATTACHMENTS), (False, _MESSAGES_WITH_ATTACHMENTS)],
    ids=["strip_on", "strip_off"],
)


@_STRIP_SETTING_CASES
def test_observation_and_trace_input_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_messages: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)

    attributes: Final = _emitted(
        {"call_type": "acompletion", "messages": _MESSAGES_WITH_ATTACHMENTS, "litellm_params": {"metadata": {}}}
    )

    assert {
        key: json.loads(str(attributes[key])) for key in ("langfuse.observation.input", "langfuse.trace.input")
    } == {"langfuse.observation.input": exported_messages, "langfuse.trace.input": exported_messages}


@_STRIP_SETTING_CASES
def test_observation_input_messages_drop_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, exported_messages: list[dict[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    span: Final = _TRACER.start_span("litellm_request")

    LangfuseLLMObsOTELAttributes.set_messages(span, {"messages": _MESSAGES_WITH_ATTACHMENTS})

    assert json.loads(str(span.attributes["langfuse.observation.input"])) == {"messages": exported_messages}


_SYSTEMONE_ANSWERS: Final = {"is_allowed": {"type": "noul", "noul": 0.91}}
_SYSTEMONE_DECISION: Final = DecisionsResponse.model_validate(
    {"answers": _SYSTEMONE_ANSWERS, "usage": {"input_tokens": 12, "output_tokens": 0}}
)
_OPENAI_ANSWERS: Final = [{"type": "predicate", "name": "is_allowed", "probability": 0.91}]
_OPENAI_DECISION: Final = OpenAIDecisionResponse.model_validate(
    {
        "model": "decision-model",
        "answers": _OPENAI_ANSWERS,
        "usage": {"input_tokens": 12, "output_tokens": 0, "total_tokens": 12},
    }
)


@pytest.mark.parametrize(
    ("response", "answers"),
    [(_SYSTEMONE_DECISION, _SYSTEMONE_ANSWERS), (_OPENAI_DECISION, _OPENAI_ANSWERS)],
    ids=["systemone_format", "openai_format"],
)
@pytest.mark.parametrize(
    ("capture_message_content", "answers_are_exported"),
    [("span_only", True), ("span_and_event", True), ("event_only", False), ("no_content", False)],
)
def test_a_decisions_response_exports_its_token_counts_and_its_answers_only_when_span_content_is_captured(
    response: DecisionsResponse | OpenAIDecisionResponse,
    answers: object,
    capture_message_content: str,
    answers_are_exported: bool,
) -> None:
    provider: Final = TracerProvider()
    logger: Final = LangfuseOtelLogger(
        config=OpenTelemetryConfig(skip_set_global=True, capture_message_content=capture_message_content),
        callback_name="langfuse_otel",
        tracer_provider=provider,
    )
    span: Final = provider.get_tracer(__name__).start_span("litellm_request")

    logger.set_attributes(span, {"call_type": "adecisions", "standard_logging_object": {"metadata": {}}}, response)

    attributes: Final = dict(getattr(span, "attributes", None) or {})
    output: Final = attributes.get("langfuse.observation.output")
    assert (
        json.loads(output) if isinstance(output, str) else output,
        attributes.get(SpanAttributes.LLM_TOKEN_COUNT_PROMPT),
        attributes.get(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION),
        attributes.get(SpanAttributes.LLM_TOKEN_COUNT_TOTAL),
    ) == (answers if answers_are_exported else None, 12, 0, 12)
