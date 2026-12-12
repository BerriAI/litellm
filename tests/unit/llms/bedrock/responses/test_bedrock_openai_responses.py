"""Native OpenAI Responses API on the bedrock-runtime endpoint.

Without this config the bedrock provider has no Responses config, so /v1/responses
falls back to the Chat Completions bridge and rides Converse.
"""

import json
import logging
from collections.abc import Mapping
from importlib.resources import files
from typing import Final, Literal
from unittest.mock import patch

import httpx
import pytest
import respx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

import litellm
from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils import model_cost_table
from litellm.llms.bedrock.common_utils import bedrock_supports_openai_responses
from litellm.llms.bedrock.responses.transformation import (
    BedrockOpenAIResponsesConfig,
    _without_disabled_reasoning_effort,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.responses.file_search.emulated_handler import should_use_emulated_file_search
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

MODEL = "global.openai.gpt-5.6-sol"
API_BASES_BEHIND_A_RUNTIME_ENDPOINT: Final = (
    None,
    "https://signing-host.example.com",
    "https://signing-host.example.com/openai/v1/chat/completions",
)


def _cfg():
    return BedrockOpenAIResponsesConfig()


class TestCompleteURL:
    @pytest.fixture(autouse=True)
    def no_env_runtime_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)

    def test_default_host_and_path(self):
        url = _cfg().get_complete_url(None, {"aws_region_name": "us-east-1"})
        assert url == "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses"

    def test_region_is_honoured(self):
        url = _cfg().get_complete_url(None, {"aws_region_name": "eu-west-1"})
        assert url == "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1/responses"

    @pytest.mark.parametrize(
        "api_base",
        [
            "https://proxy.example.com",
            "https://proxy.example.com/",
            "https://proxy.example.com/openai/v1",
            "https://proxy.example.com/openai/v1/responses",
            "https://proxy.example.com/v1",
            "https://proxy.example.com/v1/responses",
            "https://proxy.example.com/responses",
            "https://proxy.example.com/openai/v1/chat/completions",
            "https://proxy.example.com/v1/chat/completions",
            "https://proxy.example.com/chat/completions/",
        ],
    )
    def test_custom_host_is_preserved_and_path_never_doubles(self, api_base):
        url = _cfg().get_complete_url(api_base, {"aws_region_name": "us-east-1"})
        assert url == "https://proxy.example.com/openai/v1/responses"

    @pytest.mark.parametrize("api_base", API_BASES_BEHIND_A_RUNTIME_ENDPOINT)
    def test_runtime_endpoint_param_wins_over_api_base_like_converse(self, api_base: str | None) -> None:
        url: Final = _cfg().get_complete_url(
            api_base, {"aws_region_name": "us-east-1", "aws_bedrock_runtime_endpoint": "https://vpce.example.com"}
        )
        assert url == "https://vpce.example.com/openai/v1/responses"

    def test_env_runtime_endpoint_is_used_without_api_base(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", "https://env-egress.example.com/")
        url: Final = _cfg().get_complete_url(None, {"aws_region_name": "us-east-1"})
        assert url == "https://env-egress.example.com/openai/v1/responses"

    @pytest.mark.parametrize(
        "api_base", ["https://signing-host.example.com", "https://signing-host.example.com/openai/v1/chat/completions"]
    )
    def test_api_base_wins_over_env_runtime_endpoint(self, monkeypatch: pytest.MonkeyPatch, api_base: str) -> None:
        monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", "https://env-egress.example.com/")
        url: Final = _cfg().get_complete_url(api_base, {"aws_region_name": "us-east-1"})
        assert url == "https://signing-host.example.com/openai/v1/responses"

    def test_empty_runtime_endpoint_counts_as_unset(self) -> None:
        url: Final = _cfg().get_complete_url(
            "https://signing-host.example.com", {"aws_region_name": "us-east-1", "aws_bedrock_runtime_endpoint": ""}
        )
        assert url == "https://signing-host.example.com/openai/v1/responses"


class TestAuth:
    def test_bearer_token_is_used_when_present(self):
        headers = _cfg().validate_environment({}, MODEL, GenericLiteLLMParams(api_key="sk-bedrock"))
        assert headers["Authorization"] == "Bearer sk-bedrock"

    def test_no_authorization_header_without_a_token(self, monkeypatch):
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        headers = _cfg().validate_environment({}, MODEL, GenericLiteLLMParams())
        assert "Authorization" not in headers

    def test_sigv4_is_skipped_when_a_bearer_token_is_present(self):
        """Bedrock API keys are Bearer; signing on top would be wrong."""
        headers, body = _cfg().sign_request(
            headers={"Authorization": "Bearer sk-bedrock"},
            optional_params={},
            request_data={},
            api_base="https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses",
            api_key="sk-bedrock",
        )
        assert headers["Authorization"] == "Bearer sk-bedrock"
        assert body is None


class TestProviderIdentity:
    def test_reports_the_bedrock_provider(self):
        """Cost tracking and callbacks key off this, so it must stay `bedrock` rather
        than becoming a separate provider."""
        assert _cfg().custom_llm_provider == LlmProviders.BEDROCK


class TestSigV4Fallback:
    def test_signs_with_sigv4_when_no_bearer_token_is_present(self, monkeypatch):
        """No Bedrock API key means SigV4 over the standard credential chain. Static
        credentials are set in the environment so signing stays a local computation."""
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAIOSFODNN7EXAMPLE")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
        monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
        headers, body = _cfg().sign_request(
            headers={"content-type": "application/json"},
            optional_params={"aws_region_name": "us-east-1"},
            request_data={"model": MODEL, "input": "hi"},
            api_base="https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses",
            api_key=None,
        )
        assert "Authorization" in headers
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "Credential=AKIAIOSFODNN7EXAMPLE" in headers["Authorization"]


class TestStoredResponseSigning:
    def test_a_stored_response_call_signs_for_its_aws_host_region_over_aws_region_name(self, monkeypatch):
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        headers = _cfg().sign_stored_response_request(
            "GET",
            "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses/resp_1",
            {},
            GenericLiteLLMParams(
                aws_region_name="us-west-2",
                aws_access_key_id="<AWS_ACCESS_KEY_ID>",
                aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
            ),
        )

        assert "/us-east-1/bedrock/aws4_request" in str(headers["Authorization"])


class TestErrorClass:
    """Bedrock's request id must survive; the OpenAI base builds a blank response."""

    def test_amzn_request_id_is_preserved(self):
        error = _cfg().get_error_class(
            error_message="boom",
            status_code=500,
            headers={"x-amzn-RequestId": "req-500"},
        )
        assert error.status_code == 500
        assert error.response.headers["x-amzn-requestid"] == "req-500"


class TestPriceMapGate:
    def test_absent_model_has_no_signal(self):
        assert bedrock_supports_openai_responses(MODEL, {}) is False

    def test_none_model_is_false(self):
        assert bedrock_supports_openai_responses(None, {}) is False

    def test_signal_on_the_bare_key(self):
        cost = {MODEL: {"supported_endpoints": ["/v1/responses"]}}
        assert bedrock_supports_openai_responses(MODEL, cost) is True

    def test_signal_on_the_bedrock_prefixed_key(self):
        cost = {f"bedrock/{MODEL}": {"supported_endpoints": ["/v1/responses"]}}
        assert bedrock_supports_openai_responses(MODEL, cost) is True

    def test_other_endpoints_do_not_count(self):
        cost = {MODEL: {"supported_endpoints": ["/v1/messages"]}}
        assert bedrock_supports_openai_responses(MODEL, cost) is False


class TestForModelGate:
    """The capability decision lives on the adapter, not in the shared dispatch."""

    def test_returns_a_config_for_a_signalled_model(self):
        with patch.object(  # test-quality-ok: the gate reads the global cost map by design; no injection point exists
            litellm, "model_cost", {MODEL: {"supported_endpoints": ["/v1/responses"]}}
        ):
            assert isinstance(BedrockOpenAIResponsesConfig.for_model(MODEL), BedrockOpenAIResponsesConfig)

    def test_returns_none_for_an_unsignalled_model(self):
        with patch.object(  # test-quality-ok: the gate reads the global cost map by design; no injection point exists
            litellm, "model_cost", {}
        ):
            assert BedrockOpenAIResponsesConfig.for_model(MODEL) is None

    def test_returns_none_for_no_model(self):
        with patch.object(  # test-quality-ok: the gate reads the global cost map by design; no injection point exists
            litellm, "model_cost", {}
        ):
            assert BedrockOpenAIResponsesConfig.for_model(None) is None

    def test_chat_completions_route_keeps_the_native_responses_surface(self):
        with patch.object(  # test-quality-ok: the gate reads the global cost map by design; no injection point exists
            litellm, "model_cost", {MODEL: {"supported_endpoints": ["/v1/responses"]}}
        ):
            cfg = BedrockOpenAIResponsesConfig.for_model(f"chat_completions/{MODEL}")
        assert isinstance(cfg, BedrockOpenAIResponsesConfig)
        body = cfg.transform_responses_api_request(
            model=f"chat_completions/{MODEL}",
            input="hi",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["model"] == MODEL

    def test_converse_route_keeps_the_chat_completions_bridge(self):
        with patch.object(  # test-quality-ok: the gate reads the global cost map by design; no injection point exists
            litellm, "model_cost", {MODEL: {"supported_endpoints": ["/v1/responses"]}}
        ):
            assert BedrockOpenAIResponsesConfig.for_model(f"converse/{MODEL}") is None


class TestProviderResolution:
    """model_cost is patched explicitly: it is populated at import time from a GitHub
    fetch unless LITELLM_LOCAL_MODEL_COST_MAP is set, and conftest's monkeypatch of
    that variable lands after import — so these must not read the global."""

    def test_signalled_model_resolves_to_the_bedrock_responses_config(self):
        with patch.object(  # test-quality-ok: resolution reads the global cost map by design; no HTTP boundary or injection point exists
            litellm, "model_cost", {MODEL: {"supported_endpoints": ["/v1/responses"]}}
        ):
            cfg = ProviderConfigManager.get_provider_responses_api_config(model=MODEL, provider=LlmProviders.BEDROCK)
        assert isinstance(cfg, BedrockOpenAIResponsesConfig)

    def test_unsignalled_model_keeps_the_existing_bridge(self):
        """Claude on Bedrock has no OpenAI surface; it must keep falling through to
        the chat-completions bridge exactly as before."""
        with patch.object(litellm, "model_cost", {}):  # test-quality-ok: resolution reads the global cost map by design
            cfg = ProviderConfigManager.get_provider_responses_api_config(
                model="anthropic.claude-3-haiku-20240307-v1:0", provider=LlmProviders.BEDROCK
            )
        assert cfg is None

    @pytest.mark.parametrize(
        ("family", "variants"),
        [("gpt-5.6", ("sol", "terra", "luna")), ("gpt-6", ("astra", "sol", "luna"))],
    )
    def test_the_shipped_price_map_signals_the_openai_families(self, family: str, variants: tuple[str, ...]):
        """Reads the bundled backup directly rather than the network-fetched global."""
        shipped = json.loads(
            files("litellm").joinpath("model_prices_and_context_window_backup.json").read_text(encoding="utf-8")
        )
        for prefix in ("us", "global"):
            for variant in variants:
                model = f"{prefix}.openai.{family}-{variant}"
                assert bedrock_supports_openai_responses(model, shipped) is True, model


class TestUnsupportedToolDrop:
    """bedrock-runtime accepts hosted web_search; other unsupported built-ins like file_search are dropped."""

    _WEB_SEARCH_TOOL = {"type": "web_search", "external_web_access": False}
    _FILE_SEARCH_TOOL = {"type": "file_search", "vector_store_ids": ["vs_1"]}
    _SHELL_TOOL = {"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {}}}
    _NAMESPACE_TOOL = {
        "type": "namespace",
        "name": "multi_agent_v1",
        "tools": [{"type": "function", "name": "spawn_agent"}],
    }

    def _outbound_tools(self, tools: list[dict]) -> object:
        params = _cfg().map_openai_params(response_api_optional_params={"tools": tools}, model=MODEL, drop_params=False)
        body = _cfg().transform_responses_api_request(
            model=MODEL,
            input="count the lines",
            response_api_optional_request_params=params,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        return body.get("tools")

    def test_codex_default_tools_reach_the_endpoint_with_web_search(self, caplog):
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            outbound = self._outbound_tools(
                [self._SHELL_TOOL, self._WEB_SEARCH_TOOL, self._NAMESPACE_TOOL, self._FILE_SEARCH_TOOL]
            )
        assert outbound == [self._SHELL_TOOL, self._WEB_SEARCH_TOOL, self._NAMESPACE_TOOL]
        dropped = [r.getMessage() for r in caplog.records if "dropping unsupported tool type" in r.getMessage()]
        assert len(dropped) == 1
        assert "dropping unsupported tool type(s) ['file_search']" in dropped[0]

    def test_web_search_survives_with_its_options(self, caplog):
        tool = {"type": "web_search", "external_web_access": False, "search_context_size": "low"}
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            outbound = self._outbound_tools([tool])
        assert outbound == [tool]
        assert not [r for r in caplog.records if "dropping unsupported tool type" in r.getMessage()]

    def test_only_unsupported_tools_means_no_tools_key(self):
        assert self._outbound_tools([self._FILE_SEARCH_TOOL, {"type": "web_search_preview"}]) is None

    def test_supported_tools_are_not_logged_as_dropped(self, caplog):
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            outbound = self._outbound_tools([self._SHELL_TOOL, {"type": "custom", "name": "exec"}])
        assert outbound == [self._SHELL_TOOL, {"type": "custom", "name": "exec"}]
        assert not [r for r in caplog.records if "dropping unsupported tool type" in r.getMessage()]

    @pytest.mark.parametrize(
        "model",
        [
            "bedrock/us.openai.gpt-5.6-sol",
            "bedrock/global.openai.gpt-5.6-sol",
            "bedrock/us.openai.gpt-5.6-terra",
            "bedrock/global.openai.gpt-5.6-terra",
            "bedrock/us-gov.openai.gpt-5.6-terra",
        ],
    )
    def test_cost_map_advertises_web_search_support(self, model: str, local_model_cost_map: None):
        assert litellm.supports_web_search(model=model) is True


class TestFileSearchEmulation:
    """bedrock-runtime runs no server-side tools, so a file_search tool must take the emulated path."""

    def test_file_search_tool_is_routed_to_emulation(self):
        tools = [{"type": "file_search", "vector_store_ids": ["vs_1"]}]
        assert should_use_emulated_file_search(tools, _cfg()) is True

    def test_plain_function_tools_skip_emulation(self):
        tools = [{"type": "function", "name": "shell", "parameters": {"type": "object", "properties": {}}}]
        assert should_use_emulated_file_search(tools, _cfg()) is False


class TestCodexHistoryNormalization:
    def test_history_items_the_endpoint_rejects_are_rewritten(self):
        body = _cfg().transform_responses_api_request(
            model=MODEL,
            input=[
                {"type": "agent_message", "content": [{"type": "output_text", "text": "prior"}]},
                {"type": "context_compaction", "encrypted_content": "abc"},
                {"type": "local_shell_call", "call_id": "c1", "action": {"command": ["ls"]}},
                {"role": "user", "content": "carry on"},
            ],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert [i.get("type") or i.get("role") for i in body["input"]] == [
            "message",
            "compaction",
            "function_call",
            "user",
        ]

    def test_agent_message_with_encrypted_content_reaches_the_endpoint_intact(self):
        """Only the endpoint can decrypt the block for the recipient model; as assistant text it is gibberish."""
        agent_message = {
            "type": "agent_message",
            "author": "/root/reviewer",
            "recipient": "/root",
            "content": [
                {"type": "input_text", "text": "Worker message:\n"},
                {"type": "encrypted_content", "encrypted_content": "gAAAAABpZ3ciphertext=="},
            ],
        }
        cfg = BedrockOpenAIResponsesConfig.for_model(MODEL)
        assert cfg is not None
        body = cfg.transform_responses_api_request(
            model=MODEL,
            input=[json.loads(json.dumps(agent_message)), {"role": "user", "content": "carry on"}],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"] == [agent_message, {"role": "user", "content": "carry on"}]

    def test_a_first_turn_request_is_untouched(self):
        """The rejected types are history items, so turn one exercises none of this."""
        original = [{"role": "user", "content": "first turn"}]
        body = _cfg().transform_responses_api_request(
            model=MODEL,
            input=list(original),
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"] == original


class TestBackgroundDrop:
    """The Converse bridge answered `background` requests synchronously; bedrock-runtime 400s the parameter."""

    def test_background_is_dropped_with_a_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            params = _cfg().map_openai_params(
                response_api_optional_params={"background": True, "max_output_tokens": 64},
                model=MODEL,
                drop_params=False,
            )
        assert params == {"max_output_tokens": 64}
        dropped = [r.getMessage() for r in caplog.records if "dropping unsupported parameter" in r.getMessage()]
        assert len(dropped) == 1 and "background" in dropped[0]

    def test_without_background_nothing_is_dropped_or_logged(self, caplog):
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            params = _cfg().map_openai_params(
                response_api_optional_params={"max_output_tokens": 64}, model=MODEL, drop_params=False
            )
        assert params == {"max_output_tokens": 64}
        assert not [r for r in caplog.records if "dropping unsupported parameter" in r.getMessage()]


class TestDisabledReasoningEffort:
    @pytest.mark.parametrize("model", ["us.openai.gpt-5.6-luna", MODEL])
    def test_effort_level_disabled_in_model_map_is_rejected(self, model, local_model_cost_map):
        with pytest.raises(litellm.UnsupportedParamsError, match="minimal"):
            _cfg().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "minimal"}}, model=model, drop_params=False
            )

    @pytest.mark.parametrize("model", ["us.openai.gpt-5.6-luna", MODEL])
    def test_effort_level_disabled_in_model_map_is_dropped_with_a_warning(
        self, model: str, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            params: Final = _cfg().map_openai_params(
                response_api_optional_params={
                    "reasoning": {"effort": "minimal", "summary": "auto"},
                    "max_output_tokens": 64,
                },
                model=model,
                drop_params=True,
            )
        assert params == {"reasoning": {"summary": "auto"}, "max_output_tokens": 64}
        dropped: Final = [
            r.getMessage() for r in caplog.records if "Dropping reasoning.effort='minimal'" in r.getMessage()
        ]
        assert len(dropped) == 1 and model in dropped[0]
        assert "model_info" not in dropped[0]

    def test_bedrock_disabled_effort_drop_warns_on_its_own(
        self, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            params: Final = _without_disabled_reasoning_effort(
                {"reasoning": {"effort": "minimal"}, "max_output_tokens": 64}, MODEL, True
            )
        assert params == {"max_output_tokens": 64}
        dropped: Final = [
            r.getMessage() for r in caplog.records if "Dropping reasoning.effort='minimal'" in r.getMessage()
        ]
        assert len(dropped) == 1 and MODEL in dropped[0]

    def test_effort_only_reasoning_is_removed_when_dropped(self, local_model_cost_map):
        params = _cfg().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "minimal"}}, model=MODEL, drop_params=True
        )
        assert params == {}

    def test_supported_effort_level_is_forwarded(self, local_model_cost_map):
        params = _cfg().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "low"}}, model=MODEL, drop_params=False
        )
        assert params == {"reasoning": {"effort": "low"}}


def _never_fetch(url: str) -> str:
    raise AssertionError(f"unexpected sync fetch of {url}")


async def _never_fetch_async(url: str) -> str:
    raise AssertionError(f"unexpected async fetch of {url}")


class TestRemoteImageInlining:
    """The Converse bridge downloaded http(s) image URLs; bedrock-runtime accepts only data: and s3://."""

    _REMOTE = "https://example.com/grapes.png"
    _DATA_URI = "data:image/png;base64,QUJD"
    _INLINED = "data:image/png;base64,ZmV0Y2hlZA=="

    def _input(self, remote: str) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "What is this?"},
                    {"type": "input_image", "image_url": remote, "detail": "auto"},
                    {"type": "input_image", "image_url": remote},
                    {"type": "input_image", "image_url": self._DATA_URI},
                    {"type": "input_image", "image_url": "s3://bucket/grapes.png"},
                    {"type": "input_image", "file_id": "file-1"},
                ],
            },
            {"role": "assistant", "content": "plain string content"},
        ]

    def test_sync_transform_fetches_each_remote_url_once_and_inlines_it(self):
        fetched: list[str] = []

        def fetch(url: str) -> str:
            fetched.append(url)
            return self._INLINED

        body = BedrockOpenAIResponsesConfig(
            fetch_image=fetch, async_fetch_image=_never_fetch_async
        ).transform_responses_api_request(
            model=MODEL,
            input=self._input(self._REMOTE),
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"] == self._input(self._INLINED)
        assert fetched == [self._REMOTE]

    def test_tool_output_lists_are_inlined_and_string_outputs_are_untouched(self):
        fetched: list[str] = []

        def fetch(url: str) -> str:
            fetched.append(url)
            return self._INLINED

        def tool_turn(remote: str) -> list[dict]:
            return [
                {"type": "function_call", "call_id": "call_1", "name": "fetch_chart", "arguments": "{}"},
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": [
                        {"type": "input_text", "text": "the chart"},
                        {"type": "input_image", "image_url": remote},
                    ],
                },
                {"type": "function_call_output", "call_id": "call_2", "output": "https://example.com/plain-text.png"},
                {"role": "user", "content": [{"type": "input_image", "image_url": remote}]},
            ]

        body = BedrockOpenAIResponsesConfig(
            fetch_image=fetch, async_fetch_image=_never_fetch_async
        ).transform_responses_api_request(
            model=MODEL,
            input=tool_turn(self._REMOTE),
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"] == tool_turn(self._INLINED)
        assert fetched == [self._REMOTE]

    def test_computer_screenshot_outputs_are_inlined(self):
        fetched: list[str] = []

        def fetch(url: str) -> str:
            fetched.append(url)
            return self._INLINED

        def computer_turn(remote: str) -> list[dict]:
            return [
                {"type": "computer_call", "call_id": "call_1", "id": "cu_1", "actions": [{"type": "screenshot"}]},
                {
                    "type": "computer_call_output",
                    "call_id": "call_1",
                    "output": {"type": "computer_screenshot", "image_url": remote},
                },
                {
                    "type": "computer_call_output",
                    "call_id": "call_2",
                    "output": {"type": "computer_screenshot", "file_id": "file-1"},
                },
                {
                    "type": "computer_call_output",
                    "call_id": "call_3",
                    "output": {"type": "computer_screenshot", "image_url": self._DATA_URI},
                },
            ]

        body = BedrockOpenAIResponsesConfig(
            fetch_image=fetch, async_fetch_image=_never_fetch_async
        ).transform_responses_api_request(
            model=MODEL,
            input=computer_turn(self._REMOTE),
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"] == computer_turn(self._INLINED)
        assert fetched == [self._REMOTE]

    @pytest.mark.asyncio
    async def test_async_transform_fetches_with_the_async_fetcher(self):
        fetched: list[str] = []

        async def fetch(url: str) -> str:
            fetched.append(url)
            return self._INLINED

        body = await BedrockOpenAIResponsesConfig(
            fetch_image=_never_fetch, async_fetch_image=fetch
        ).async_transform_responses_api_request(
            model=MODEL,
            input=self._input(self._REMOTE),
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["input"] == self._input(self._INLINED)
        assert fetched == [self._REMOTE]

    @pytest.mark.asyncio
    async def test_inputs_without_remote_images_never_fetch(self):
        cfg = BedrockOpenAIResponsesConfig(fetch_image=_never_fetch, async_fetch_image=_never_fetch_async)
        local_only = self._input(self._DATA_URI)
        sync_body = cfg.transform_responses_api_request(
            model=MODEL,
            input=local_only,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        async_body = await cfg.async_transform_responses_api_request(
            model=MODEL,
            input="a plain string prompt",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert sync_body["input"] == local_only
        assert async_body["input"] == "a plain string prompt"

    @pytest.mark.asyncio
    async def test_inlining_runs_before_codex_history_normalization(self):
        async def fetch(url: str) -> str:
            return self._INLINED

        body = await BedrockOpenAIResponsesConfig(
            fetch_image=_never_fetch, async_fetch_image=fetch
        ).async_transform_responses_api_request(
            model=MODEL,
            input=[
                {"type": "agent_message", "content": [{"type": "output_text", "text": "prior"}]},
                {"role": "user", "content": [{"type": "input_image", "image_url": self._REMOTE}]},
            ],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert [i.get("type") or i.get("role") for i in body["input"]] == ["message", "user"]
        assert body["input"][1]["content"] == [{"type": "input_image", "image_url": self._INLINED}]


_NO_SAMPLING_MODEL: Final = "us.example.no-sampling-model"
_NO_SAMPLING_SHAPES: Final = (
    pytest.param(_NO_SAMPLING_MODEL, _NO_SAMPLING_MODEL, id="row-for-the-same-profile"),
    pytest.param("global.example.no-sampling-model", _NO_SAMPLING_MODEL, id="row-for-another-region-profile"),
    pytest.param(_NO_SAMPLING_MODEL, f"chat_completions/{_NO_SAMPLING_MODEL}", id="chat-completions-route"),
)


def _converse_row(flags: Mapping[str, bool]) -> dict[str, object]:
    return {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
        **flags,
    }


@pytest.mark.parametrize(("row_key", "model"), _NO_SAMPLING_SHAPES)
def test_sampling_flagged_row_drops_temperature_and_top_p_and_keeps_the_rest(
    row_key: str, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(model_cost_table.published(), row_key, _converse_row({"supports_sampling_params": False}))
    params: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 0.2, "top_p": 0.5, "max_output_tokens": 64},
        model=model,
        drop_params=True,
    )
    assert params == {"max_output_tokens": 64}


@pytest.mark.parametrize("param", ["temperature", "top_p"])
def test_sampling_flagged_row_refuses_each_sampling_param_without_drop_params(
    param: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        model_cost_table.published(), _NO_SAMPLING_MODEL, _converse_row({"supports_sampling_params": False})
    )
    with pytest.raises(litellm.UnsupportedParamsError, match=f"doesn't support {param}") as refused:
        _cfg().map_openai_params(
            response_api_optional_params={"temperature": 0.5} if param == "temperature" else {"top_p": 0.5},
            model=_NO_SAMPLING_MODEL,
            drop_params=False,
        )

    assert "'none'" not in str(refused.value)


_ROUTED_NO_SAMPLING_MODEL: Final = f"bedrock/{_NO_SAMPLING_MODEL}"


def _flagged_row_allowing_effort_none(monkeypatch: pytest.MonkeyPatch, allows_none: bool) -> None:
    monkeypatch.setitem(
        model_cost_table.published(),
        _NO_SAMPLING_MODEL,
        _converse_row({"supports_sampling_params": False, "supports_none_reasoning_effort": allows_none}),
    )


def test_sampling_flagged_row_keeps_sampling_at_an_effort_none_it_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    _flagged_row_allowing_effort_none(monkeypatch, allows_none=True)
    request: Final[ResponsesAPIOptionalRequestParams] = {
        "temperature": 0.2,
        "top_p": 0.5,
        "reasoning": {"effort": "none"},
    }

    params: Final = _cfg().map_openai_params(
        response_api_optional_params=request, model=_ROUTED_NO_SAMPLING_MODEL, drop_params=False
    )

    assert params == request


def test_sampling_flagged_row_keeps_sampling_at_effort_none_behind_the_chat_completions_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _flagged_row_allowing_effort_none(monkeypatch, allows_none=True)
    monkeypatch.setattr(litellm, "bedrock_converse_models", {*litellm.bedrock_converse_models, _NO_SAMPLING_MODEL})
    request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "reasoning": {"effort": "none"}}

    params: Final = _cfg().map_openai_params(
        response_api_optional_params=request, model=f"chat_completions/{_NO_SAMPLING_MODEL}", drop_params=False
    )

    assert params == request


@pytest.mark.parametrize(
    ("default_effort", "kept"),
    [("none", {"temperature": 0.2}), (None, {})],
    ids=["row-defaults-to-effort-none", "row-declares-no-default"],
)
def test_sampling_flagged_row_without_a_requested_effort_follows_the_row_default(
    default_effort: str | None, kept: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    default: Final = {} if default_effort is None else {"default_reasoning_effort": default_effort}
    monkeypatch.setitem(
        model_cost_table.published(),
        _NO_SAMPLING_MODEL,
        {
            **_converse_row({"supports_sampling_params": False, "supports_none_reasoning_effort": True}),
            **default,
        },
    )

    params: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 0.2}, model=_ROUTED_NO_SAMPLING_MODEL, drop_params=True
    )

    assert params == kept


@pytest.mark.parametrize(
    ("effort", "allows_none", "dropped_to"),
    [("low", True, {"reasoning": {"effort": "low"}}), ("none", False, {})],
    ids=["other-effort", "effort-none-the-row-does-not-allow"],
)
def test_sampling_flagged_row_drops_or_refuses_temperature_unless_effort_none_is_allowed(
    effort: Literal["low", "none"], allows_none: bool, dropped_to: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    _flagged_row_allowing_effort_none(monkeypatch, allows_none=allows_none)
    request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "reasoning": {"effort": effort}}
    with pytest.raises(litellm.UnsupportedParamsError, match="doesn't support temperature"):
        _cfg().map_openai_params(
            response_api_optional_params=request, model=_ROUTED_NO_SAMPLING_MODEL, drop_params=False
        )

    params: Final = _cfg().map_openai_params(
        response_api_optional_params=request, model=_ROUTED_NO_SAMPLING_MODEL, drop_params=True
    )

    assert params == dropped_to


@pytest.mark.parametrize("flags", [{}, {"supports_sampling_params": True}], ids=["no-flag", "flag-true"])
def test_row_that_does_not_refuse_sampling_forwards_both_params(
    flags: Mapping[str, bool], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(model_cost_table.published(), _NO_SAMPLING_MODEL, _converse_row(flags))
    params: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 0.2, "top_p": 0.5},
        model=_NO_SAMPLING_MODEL,
        drop_params=False,
    )
    assert params == {"temperature": 0.2, "top_p": 0.5}


_STORED_RESPONSE_ID: Final = "resp_stored"
_STORED_RESPONSE_URL: Final = (
    f"https://bedrock-runtime.eu-west-3.amazonaws.com/openai/v1/responses/{_STORED_RESPONSE_ID}"
)
_STORED_RESPONSE_CREDENTIALS: Final = Credentials("stored-response-access-id", "stored-response-signing-value")
_STORED_RESPONSE_OPERATIONS: Final = (
    ("get_responses", "GET", _STORED_RESPONSE_URL, b""),
    ("delete_responses", "DELETE", _STORED_RESPONSE_URL, b""),
    ("cancel_responses", "POST", f"{_STORED_RESPONSE_URL}/cancel", b"{}"),
)


def _stored_response_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={"id": _STORED_RESPONSE_ID, "object": "response", "created_at": 1, "deleted": True, "output": []},
        request=request,
    )


def _sigv4_signature_of(request: httpx.Request) -> str:
    authorization: Final = request.headers["authorization"]
    signed_header_names: Final = authorization.split("SignedHeaders=")[1].split(",")[0].split(";")
    replayed: Final = AWSRequest(
        method=request.method,
        url=str(request.url),
        data=request.content,
        headers={name: request.headers[name] for name in signed_header_names},
    )
    replayed.context["timestamp"] = request.headers["x-amz-date"]
    signer: Final = SigV4Auth(_STORED_RESPONSE_CREDENTIALS, "bedrock", "eu-west-3")
    return signer.signature(signer.string_to_sign(replayed, signer.canonical_request(replayed)), replayed)


class TestStoredResponseLifecycle:
    @pytest.fixture(autouse=True)
    def no_ambient_bedrock_auth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)

    @staticmethod
    async def _dispatched_request(
        operation: str, is_async: bool, api_key: str | None, **operation_kwargs: object
    ) -> httpx.Request:
        seen: Final[list[httpx.Request]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return _stored_response_reply(request)

        transport: Final = httpx.MockTransport(reply)
        call_kwargs: Final = {
            "response_id": _STORED_RESPONSE_ID,
            "custom_llm_provider": "bedrock",
            "aws_region_name": "eu-west-3",
            "aws_access_key_id": _STORED_RESPONSE_CREDENTIALS.access_key,
            "aws_secret_access_key": _STORED_RESPONSE_CREDENTIALS.secret_key,
            "api_key": api_key,
            **operation_kwargs,
        }
        if is_async:
            await getattr(litellm, f"a{operation}")(
                client=AsyncHTTPHandler(client=httpx.AsyncClient(transport=transport)), **call_kwargs
            )
        else:
            getattr(litellm, operation)(client=HTTPHandler(client=httpx.Client(transport=transport)), **call_kwargs)
        (request,) = seen
        return request

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize(("operation", "method", "url", "body"), _STORED_RESPONSE_OPERATIONS)
    async def test_sigv4_request_reaches_bedrock_runtime_with_a_valid_signature(
        self, operation: str, method: str, url: str, body: bytes, is_async: bool
    ):
        request: Final = await self._dispatched_request(operation, is_async, api_key=None)

        assert (request.method, str(request.url), request.content) == (method, url, body)
        assert request.headers["authorization"].endswith(f"Signature={_sigv4_signature_of(request)}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize(("operation", "method", "url", "body"), _STORED_RESPONSE_OPERATIONS)
    async def test_bearer_request_reaches_bedrock_runtime_unsigned(
        self, operation: str, method: str, url: str, body: bytes, is_async: bool
    ):
        api_key: Final = "bedrock-api-key-for-stored-responses"

        request: Final = await self._dispatched_request(operation, is_async, api_key=api_key)

        assert (request.method, str(request.url), request.content) == (method, url, body)
        assert request.headers["authorization"] == " ".join(("Bearer", api_key))
        assert "x-amz-date" not in request.headers

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_sigv4_signature_covers_the_retrieval_query_string(self, is_async: bool):
        request: Final = await self._dispatched_request(
            "get_responses", is_async, api_key=None, extra_query={"include": "reasoning.encrypted_content"}
        )

        assert str(request.url) == f"{_STORED_RESPONSE_URL}?include=reasoning.encrypted_content"
        assert request.headers["authorization"].endswith(f"Signature={_sigv4_signature_of(request)}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["us.openai.gpt-5.4", "bedrock/us.openai.gpt-5.4"])
    @pytest.mark.parametrize(("operation", "method", "url", "body"), _STORED_RESPONSE_OPERATIONS)
    async def test_request_for_a_routed_deployment_model_reaches_bedrock_runtime(
        self, operation: str, method: str, url: str, body: bytes, model: str
    ):
        request: Final = await self._dispatched_request(operation, is_async=False, api_key=None, model=model)

        assert (request.method, str(request.url), request.content) == (method, url, body)
        assert request.headers["authorization"].endswith(f"Signature={_sigv4_signature_of(request)}")


_GPT_5_NO_SAMPLING_MODEL: Final = "us.openai.gpt-5.99-example"


def test_sampling_flagged_gpt_5_row_keeps_the_gpt_5_sampling_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        model_cost_table.published(), _GPT_5_NO_SAMPLING_MODEL, _converse_row({"supports_sampling_params": False})
    )
    with pytest.raises(litellm.UnsupportedParamsError, match="top_p"):
        _cfg().map_openai_params(
            response_api_optional_params={"top_p": 1}, model=_GPT_5_NO_SAMPLING_MODEL, drop_params=False
        )

    params: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 1, "max_output_tokens": 64},
        model=_GPT_5_NO_SAMPLING_MODEL,
        drop_params=False,
    )

    assert params == {"temperature": 1, "max_output_tokens": 64}


@pytest.mark.parametrize(
    "model",
    ["us.openai.gpt-daybreak-blue-99-example", "chat_completions/us.openai.gpt-daybreak-blue-99-example"],
    ids=["converse-route", "chat-completions-route"],
)
def test_daybreak_name_without_a_row_follows_the_gpt_5_sampling_rule(model: str) -> None:
    dropped: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 0.0, "top_p": 0.9, "max_output_tokens": 64},
        model=model,
        drop_params=True,
    )
    kept: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 1}, model=model, drop_params=False
    )

    assert (dropped, kept) == ({"max_output_tokens": 64}, {"temperature": 1})


@pytest.mark.parametrize(
    ("declared", "expected"),
    [
        ({}, {"max_output_tokens": 64}),
        ({"supports_sampling_params": True}, {"temperature": 0.2, "max_output_tokens": 64}),
    ],
    ids=["row-silent-on-sampling", "row-allows-sampling"],
)
def test_daybreak_row_follows_the_gpt_5_sampling_rule_unless_it_declares_sampling(
    declared: Mapping[str, bool], expected: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(model_cost_table.published(), "us.openai.gpt-daybreak-blue-99-example", _converse_row(declared))

    params: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 0.2, "max_output_tokens": 64},
        model="us.openai.gpt-daybreak-blue-99-example",
        drop_params=True,
    )

    assert params == expected


@pytest.mark.parametrize(
    "model",
    [
        "us.openai.gpt-daybreak-blue-5.6-sol",
        "global.openai.gpt-daybreak-blue-6-sol",
        "us.openai.gpt-daybreak-blue-99-example",
        "chat_completions/us.openai.gpt-daybreak-blue-99-example",
    ],
    ids=["us-row", "global-row", "unlisted-name", "unlisted-name-behind-the-chat-completions-route"],
)
def test_daybreak_keeps_temperature_at_an_explicit_effort_none(model: str) -> None:
    request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "reasoning": {"effort": "none"}}

    params: Final = _cfg().map_openai_params(response_api_optional_params=request, model=model, drop_params=False)

    assert params == {"temperature": 0.2, "reasoning": {"effort": "none"}}


def test_daybreak_row_refusing_effort_none_drops_sampling_at_effort_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        model_cost_table.published(),
        "us.openai.gpt-daybreak-blue-99-example",
        _converse_row({"supports_none_reasoning_effort": False}),
    )
    request: Final[ResponsesAPIOptionalRequestParams] = {
        "temperature": 0.2,
        "top_p": 0.5,
        "reasoning": {"effort": "none"},
    }

    params: Final = _cfg().map_openai_params(
        response_api_optional_params=request, model="us.openai.gpt-daybreak-blue-99-example", drop_params=True
    )

    assert params == {}


def test_gpt_name_behind_the_chat_completions_route_keeps_sampling_at_an_effort_none_its_row_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        model_cost_table.published(),
        "us.openai.gpt-6.99-example",
        _converse_row({"supports_reasoning": True, "supports_none_reasoning_effort": True}),
    )
    monkeypatch.setattr(
        litellm, "bedrock_converse_models", {*litellm.bedrock_converse_models, "us.openai.gpt-6.99-example"}
    )
    request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "reasoning": {"effort": "none"}}

    params: Final = _cfg().map_openai_params(
        response_api_optional_params=request, model="chat_completions/us.openai.gpt-6.99-example", drop_params=False
    )

    assert params == request


def _bedrock_gpt_row_beside_an_openai_row_allowing_effort_none(
    monkeypatch: pytest.MonkeyPatch, bedrock_flags: Mapping[str, bool]
) -> None:
    monkeypatch.setitem(
        model_cost_table.published(),
        "gpt-6.98-example",
        {"litellm_provider": "openai", "mode": "responses", "supports_none_reasoning_effort": True},
    )
    monkeypatch.setitem(
        model_cost_table.published(),
        "us.openai.gpt-6.98-example",
        _converse_row({"supports_reasoning": True, **bedrock_flags}),
    )
    monkeypatch.setattr(
        litellm, "bedrock_converse_models", {*litellm.bedrock_converse_models, "us.openai.gpt-6.98-example"}
    )
    monkeypatch.setattr(
        litellm, "open_ai_chat_completion_models", {*litellm.open_ai_chat_completion_models, "gpt-6.98-example"}
    )


@pytest.mark.parametrize(
    "model",
    ["us.openai.gpt-6.98-example", "chat_completions/us.openai.gpt-6.98-example"],
    ids=["converse-route", "chat-completions-route"],
)
def test_gpt_row_silent_on_effort_none_keeps_sampling_when_the_openai_model_allows_it(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bedrock_gpt_row_beside_an_openai_row_allowing_effort_none(monkeypatch, {})
    request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "reasoning": {"effort": "none"}}

    params: Final = _cfg().map_openai_params(response_api_optional_params=request, model=model, drop_params=False)

    assert params == request


def test_gpt_row_refusing_effort_none_wins_over_the_openai_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _bedrock_gpt_row_beside_an_openai_row_allowing_effort_none(monkeypatch, {"supports_none_reasoning_effort": False})

    params: Final = _cfg().map_openai_params(
        response_api_optional_params={"temperature": 0.2, "reasoning": {"effort": "none"}},
        model="chat_completions/us.openai.gpt-6.98-example",
        drop_params=True,
    )

    assert "temperature" not in params


@pytest.fixture
def bedrock_responses_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/responses").respond(
        json={
            "id": "resp_test",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "output": [{"type": "function_call", "name": "lookup_color", "call_id": "call_test", "arguments": "{}"}],
        }
    )


@pytest.mark.parametrize(
    ("drop", "extra_choice_fields"),
    [(None, {}), (None, {"name": "lookup_size"}), ("tool_choice", {}), ("tool_choice.tool.name", {})],
)
def test_chat_named_tool_choice_selects_a_declared_responses_function(
    bedrock_responses_route: respx.Route, drop: str | None, extra_choice_fields: dict[str, str]
) -> None:
    name: Final = "lookup_color"
    litellm.completion(
        model=f"bedrock/{MODEL}",
        model_info={"mode": "responses"},
        aws_region_name="us-east-1",
        api_key="synthetic-bedrock-token",
        messages=[{"role": "user", "content": "Look up blue."}],
        tools=[{"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}],
        tool_choice={"type": "function", "function": {"name": name}, **extra_choice_fields},
        additional_drop_params=[drop] if drop else [],
    )
    request: Final = json.loads(bedrock_responses_route.calls.last.request.content)
    assert name in [tool["name"] for tool in request["tools"]]
    if drop is None:
        assert request["tool_choice"] == {"type": "function", "name": name}
    elif drop == "tool_choice":
        assert "tool_choice" not in request
    else:
        assert name not in json.dumps(request.get("tool_choice"))


@pytest.mark.parametrize("name", ["lookup_color", RESPONSE_FORMAT_TOOL_NAME])
def test_dropped_choice_leaves_schema_tool_selection_intact(bedrock_responses_route: respx.Route, name: str) -> None:
    for choice in (None, {"type": "function", "function": {"name": name}}):
        litellm.completion(
            model=f"bedrock/{MODEL}",
            model_info={"mode": "responses"},
            aws_region_name="us-east-1",
            api_key="synthetic-bedrock-token",
            messages=[{"role": "user", "content": "Return a color."}],
            tools=[{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}],
            tool_choice=choice,
            additional_drop_params=["tool_choice"],
            response_format={"type": "json_schema", "json_schema": {"name": "shade", "schema": {"type": "object"}}},
        )
    omitted, explicitly_dropped = (json.loads(call.request.content) for call in bedrock_responses_route.calls)
    assert explicitly_dropped["tool_choice"] == omitted["tool_choice"]
