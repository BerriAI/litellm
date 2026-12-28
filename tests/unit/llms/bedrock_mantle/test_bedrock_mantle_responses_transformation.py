"""
Unit tests for Amazon Bedrock Mantle Responses API configuration.

Mantle serves Responses on two paths: gpt frontier models on
`/openai/v1/responses` and other Responses-capable models (e.g. gpt-oss) on the
standard `/v1/responses`. These tests lock the per-model path selection in the
gate, the URL construction for both paths, and the shared Bearer auth.
"""

import copy
import logging
from collections.abc import Mapping
from typing import Final, Literal

import httpx
import pytest
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from botocore.exceptions import (
    ConnectTimeoutError,
    PartialCredentialsError,
    ProfileNotFound,
)

import litellm
from litellm.litellm_core_utils import model_cost_table
from litellm.llms.bedrock_mantle.responses.transformation import (
    BedrockMantleResponsesAPIConfig,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

LOOKALIKE_MANTLE_HOSTS = (
    "https://bedrock-mantle.us-east-1.api.aws.internal.example.com",
    "https://bedrock-mantle.us-gov-west-1.api.aws-int.example.com",
    "https://bedrock-mantle.us-east-1.api.aws:8443",
)


class TestBedrockMantleResponsesURL:
    def test_url_uses_region_from_env(self, monkeypatch):
        monkeypatch.setenv("BEDROCK_MANTLE_REGION", "us-east-2")
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

    def test_url_normalizes_v1_suffix(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-2.api.aws/v1",
            litellm_params={},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"
        assert "/v1/openai/v1/responses" not in url
        url_trailing = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-2.api.aws/v1/",
            litellm_params={},
        )
        assert url_trailing == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

    def test_url_does_not_double_openai_v1(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1",
            litellm_params={},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

    def test_url_full_endpoint_base_not_doubled(self, monkeypatch):
        # AWS model card tells users to set OPENAI_BASE_URL to the full endpoint.
        # If copied into api_base, it must not be doubled.
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            litellm_params={},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"
        assert url.count("/responses") == 1

    def test_url_region_fallback_to_aws_region(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.setenv("AWS_REGION", "us-west-2")
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://bedrock-mantle.us-west-2.api.aws/openai/v1/responses"

    def test_url_region_from_aws_region_name_litellm_params(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.setenv("AWS_REGION", "us-west-2")
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base=None,
            litellm_params={"aws_region_name": "us-east-2"},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

    def test_url_aws_region_name_overrides_env_region(self, monkeypatch):
        monkeypatch.setenv("BEDROCK_MANTLE_REGION", "us-west-2")
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base=None,
            litellm_params={"aws_region_name": "us-east-2"},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

    def test_url_rejects_malicious_aws_region_name(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        with pytest.raises(ValueError, match="api\\.aws\\.attacker\\.example/'\\. Region names must contain only"):
            cfg.get_complete_url(
                api_base=None,
                litellm_params={"aws_region_name": "us-east-1.api.aws.attacker.example/"},
            )

    def test_url_region_default_us_east_1(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://bedrock-mantle.us-east-1.api.aws/openai/v1/responses"

    def test_standard_path_uses_region_from_env(self, monkeypatch):
        monkeypatch.setenv("BEDROCK_MANTLE_REGION", "us-east-2")
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        url = cfg.get_complete_url(api_base=None, litellm_params={})
        assert url == "https://bedrock-mantle.us-east-2.api.aws/v1/responses"
        assert "/openai/v1/responses" not in url

    def test_standard_path_normalizes_v1_base(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        url = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-2.api.aws/v1",
            litellm_params={},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/v1/responses"
        assert url.count("/responses") == 1
        assert "/v1/v1/responses" not in url

    def test_standard_path_full_endpoint_base_not_doubled(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        url = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-2.api.aws/v1/responses",
            litellm_params={},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/v1/responses"
        assert url.count("/responses") == 1

    def test_url_aws_region_name_overrides_stale_api_base(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base="https://bedrock-mantle.us-east-1.api.aws/v1",
            litellm_params={"aws_region_name": "us-east-2"},
        )
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"


class TestBedrockMantleGetLlmProviderRegion:
    def test_get_llm_provider_uses_supplemental_litellm_params(self, monkeypatch, local_cost_map):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
        from litellm.types.router import GenericLiteLLMParams

        _, provider, _, api_base = get_llm_provider(
            model="bedrock_mantle/openai.gpt-5.5",
            api_key="test-key",
            litellm_params=GenericLiteLLMParams(aws_region_name="us-east-2"),
        )
        assert provider == "bedrock_mantle"
        # gpt-5.x carries use_openai_responses_path, so its whole surface (incl.
        # the resolved chat base) is on the /openai/v1 base per the AWS card.
        assert api_base == "https://bedrock-mantle.us-east-2.api.aws/openai/v1"

    def test_get_llm_provider_uses_aws_region_from_litellm_params(self, monkeypatch, local_cost_map):
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
        from litellm.types.router import GenericLiteLLMParams

        params = GenericLiteLLMParams(
            custom_llm_provider="bedrock_mantle",
            aws_region_name="us-east-2",
        )
        _, provider, _, api_base = get_llm_provider(
            model="bedrock_mantle/openai.gpt-5.5",
            litellm_params=params,
        )
        assert provider == "bedrock_mantle"
        assert api_base == "https://bedrock-mantle.us-east-2.api.aws/openai/v1"


class TestBedrockMantleResponsesAuth:
    def test_config_api_key_takes_priority(self, monkeypatch):
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "env-key")
        cfg = BedrockMantleResponsesAPIConfig()
        headers = cfg.validate_environment(
            headers={},
            model="openai.gpt-5.5",
            litellm_params=GenericLiteLLMParams(api_key="config-key"),
        )
        assert headers["Authorization"] == "Bearer config-key"

    def test_env_key_fallback(self, monkeypatch):
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "env-key")
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        headers = cfg.validate_environment(headers={}, model="openai.gpt-5.5", litellm_params=GenericLiteLLMParams())
        assert headers["Authorization"] == "Bearer env-key"

    def test_bedrock_bearer_token_fallback(self, monkeypatch):
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bearer-key")
        cfg = BedrockMantleResponsesAPIConfig()
        headers = cfg.validate_environment(headers={}, model="openai.gpt-5.5", litellm_params=GenericLiteLLMParams())
        assert headers["Authorization"] == "Bearer bearer-key"

    def test_missing_bearer_does_not_raise_in_validate_environment(self, monkeypatch):
        # SigV4 may still apply, so validate_environment must defer instead of raising.
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        headers = cfg.validate_environment(headers={}, model="openai.gpt-5.5", litellm_params=GenericLiteLLMParams())
        assert "Authorization" not in headers

    def test_project_id_sets_openai_project_header(self):
        cfg = BedrockMantleResponsesAPIConfig()
        headers = cfg.validate_environment(
            headers={},
            model="openai.gpt-5.5",
            litellm_params=GenericLiteLLMParams(api_key="fake-key", aws_bedrock_project_id="proj_abc123def456"),
        )
        assert headers["OpenAI-Project"] == "proj_abc123def456"

    def test_no_project_id_no_openai_project_header(self):
        cfg = BedrockMantleResponsesAPIConfig()
        headers = cfg.validate_environment(
            headers={},
            model="openai.gpt-5.5",
            litellm_params=GenericLiteLLMParams(api_key="fake-key"),
        )
        assert "OpenAI-Project" not in headers

    def test_custom_llm_provider(self):
        cfg = BedrockMantleResponsesAPIConfig()
        assert cfg.custom_llm_provider == LlmProviders.BEDROCK_MANTLE

    def test_native_websocket_disabled(self):
        # Mantle Responses has no realtime/websocket transport, so the config
        # must opt out; otherwise realtime routing would try a socket Mantle
        # does not serve.
        cfg = BedrockMantleResponsesAPIConfig()
        assert cfg.supports_native_websocket() is False


    def test_standard_path_still_uses_bearer_auth(self, monkeypatch):
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "env-key")
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        headers = cfg.validate_environment(
            headers={},
            model="openai.gpt-oss-120b",
            litellm_params=GenericLiteLLMParams(),
        )
        assert headers["Authorization"] == "Bearer env-key"

    def test_standard_path_opts_out_of_native_features(self):
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        assert cfg.supports_native_file_search() is False
        assert cfg.supports_native_websocket() is False


class TestBedrockMantleResponsesRequestBody:
    def test_standard_path_outbound_body_carries_bare_model(self):
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        body = cfg.transform_responses_api_request(
            model="openai.gpt-oss-120b",
            input="hello",
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["model"] == "openai.gpt-oss-120b"
        assert "input" in body


class TestBedrockMantleResponsesTools:
    def test_map_openai_params_drops_unsupported_tools(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={
                "tools": [
                    {"type": "file_search", "vector_store_ids": ["vs_123"]},
                    {"type": "function", "name": "exec_command"},
                ]
            },
            model="openai.gpt-5.5",
            drop_params=False,
        )
        assert params["tools"] == [{"type": "function", "name": "exec_command"}]

    def test_map_openai_params_removes_tools_when_all_unsupported(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"tools": [{"type": "file_search", "vector_store_ids": ["vs_123"]}]},
            model="openai.gpt-5.5",
            drop_params=False,
        )
        assert "tools" not in params

    def test_dropped_tools_are_logged_at_warning_level(self):
        from unittest.mock import patch

        cfg = BedrockMantleResponsesAPIConfig()
        with patch("litellm.llms.bedrock_mantle.responses.transformation.verbose_logger.warning") as mock_warning:
            cfg.map_openai_params(
                response_api_optional_params={"tools": [{"type": "file_search", "vector_store_ids": ["vs_123"]}]},
                model="openai.gpt-5.5",
                drop_params=False,
            )
        assert mock_warning.call_count == 1
        assert "file_search" in str(mock_warning.call_args)


def _schema_with_gemma_4_refused_keywords() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "answers": {"type": "object", "propertyNames": {"type": "string"}},
            "uniqueItems": {"type": "array", "uniqueItems": True, "items": {"type": "string"}},
        },
    }


_SCHEMA_GEMMA_4_ACCEPTS: Final = {
    "type": "object",
    "properties": {
        "answers": {"type": "object"},
        "uniqueItems": {"type": "array", "items": {"type": "string"}},
    },
}


class TestBedrockMantleResponsesGemma4SchemaKeywords:
    """Mantle's gemma-4 models answered 400 "The task request was rejected by the target" on
    /openai/v1/responses to a tool or text.format schema carrying propertyNames or uniqueItems."""

    def _transform(self, model: str, params: dict[str, object], input: object = "hello") -> dict:
        return BedrockMantleResponsesAPIConfig().transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params=params,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

    def _params(self) -> dict[str, object]:
        return {
            "tools": [
                {"type": "function", "name": "ask", "parameters": _schema_with_gemma_4_refused_keywords()},
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "tools": [
                        {"type": "function", "name": "spawn", "parameters": _schema_with_gemma_4_refused_keywords()}
                    ],
                },
            ],
            "text": {
                "format": {"type": "json_schema", "name": "reply", "schema": _schema_with_gemma_4_refused_keywords()}
            },
        }

    @pytest.mark.parametrize("model", ["google.gemma-4-31b", "us-west-2/google.gemma-4-26b-a4b"])
    def test_gemma_4_tools_namespace_tools_and_text_format_lose_the_refused_keywords(self, model: str) -> None:
        body: Final = self._transform(model, self._params())

        assert body["tools"][0]["parameters"] == _SCHEMA_GEMMA_4_ACCEPTS
        assert body["tools"][1]["tools"][0]["parameters"] == _SCHEMA_GEMMA_4_ACCEPTS
        assert body["text"]["format"]["schema"] == _SCHEMA_GEMMA_4_ACCEPTS
        assert body["text"]["format"]["name"] == "reply"

    @pytest.mark.parametrize(
        "schema, warnings", [(_schema_with_gemma_4_refused_keywords(), 1), (_SCHEMA_GEMMA_4_ACCEPTS, 0)]
    )
    def test_gemma_4_warns_once_only_when_a_schema_keyword_was_dropped(
        self, schema: dict[str, object], warnings: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            self._transform(
                "google.gemma-4-31b", {"tools": [{"type": "function", "name": "ask", "parameters": schema}]}
            )

        assert [
            record.levelno for record in caplog.records if "rejects some JSON schema keywords" in record.getMessage()
        ] == [logging.WARNING] * warnings

    def test_gemma_4_tools_hoisted_from_codex_additional_tools_lose_the_refused_keywords(self) -> None:
        body: Final = self._transform(
            "google.gemma-4-31b",
            {},
            input=[
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [
                        {"type": "function", "name": "ask", "parameters": _schema_with_gemma_4_refused_keywords()}
                    ],
                },
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            ],
        )

        assert body["tools"][0]["parameters"] == _SCHEMA_GEMMA_4_ACCEPTS

    @pytest.mark.parametrize("model", ["openai.gpt-oss-120b", "google.gemma-3-27b-it"])
    def test_other_mantle_models_keep_every_keyword(self, model: str) -> None:
        body: Final = self._transform(model, self._params())

        assert body["tools"][0]["parameters"] == _schema_with_gemma_4_refused_keywords()
        assert body["tools"][1]["tools"][0]["parameters"] == _schema_with_gemma_4_refused_keywords()
        assert body["text"]["format"]["schema"] == _schema_with_gemma_4_refused_keywords()

    def test_deployment_model_info_with_full_schema_support_keeps_every_keyword_on_gemma_4(self) -> None:
        body: Final = BedrockMantleResponsesAPIConfig().transform_responses_api_request(
            model="google.gemma-4-31b",
            input="hello",
            response_api_optional_request_params=self._params(),
            litellm_params=GenericLiteLLMParams(model_info={"supports_all_json_schema_keywords": True}),
            headers={},
        )

        assert body["tools"][0]["parameters"] == _schema_with_gemma_4_refused_keywords()
        assert body["text"]["format"]["schema"] == _schema_with_gemma_4_refused_keywords()

    @pytest.mark.parametrize("model, drops", [("google.gemma-4-31b", True), ("openai.gpt-oss-120b", False)])
    def test_schemas_sent_through_extra_body_follow_the_same_rule(self, model: str, drops: bool) -> None:
        merged: Final = BedrockMantleResponsesAPIConfig().transform_extra_body(
            extra_body=self._params(), request={}, model=model, litellm_params=GenericLiteLLMParams()
        )

        expected: Final = _SCHEMA_GEMMA_4_ACCEPTS if drops else _schema_with_gemma_4_refused_keywords()
        assert merged["tools"][0]["parameters"] == expected
        assert merged["tools"][1]["tools"][0]["parameters"] == expected
        assert merged["text"]["format"]["schema"] == expected


class TestBedrockMantleSamplingParams:
    """Mantle serves OpenAI's gpt-5 models under their OpenAI sampling rule: top_p and a
    non-default temperature are accepted only when reasoning.effort resolves to none, so
    the `openai.` catalogue name (region-prefixed on GovCloud) must answer from the OpenAI
    model's map entry instead of dropping both params on every request."""

    @pytest.mark.parametrize(
        "model, effort, survives",
        [
            ("openai.gpt-5.4", None, True),
            ("openai.gpt-5.5", None, False),
            ("openai.gpt-5.6-luna", None, False),
            ("openai.gpt-5.6-luna", "none", True),
            ("openai.gpt-5.6-luna", "low", False),
            ("us-gov-west-1/openai.gpt-5.4", None, True),
            ("us-gov-west-1/openai.gpt-5.6-luna", None, False),
        ],
    )
    def test_top_p_and_temperature_follow_the_resolved_effort(self, local_cost_map, model, effort, survives):
        params = {"top_p": 0.9, "temperature": 0.2}
        if effort is not None:
            params["reasoning"] = {"effort": effort}
        mapped = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params=params,
            model=model,
            drop_params=True,
        )
        assert ("top_p" in mapped) is survives
        assert ("temperature" in mapped) is survives

    def test_top_p_without_drop_params_raises_only_while_reasoning_is_active(self, local_cost_map):
        with pytest.raises(litellm.UnsupportedParamsError):
            BedrockMantleResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"top_p": 0.9},
                model="openai.gpt-5.6-luna",
                drop_params=False,
            )

        mapped = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"top_p": 0.9},
            model="openai.gpt-5.4",
            drop_params=False,
        )
        assert mapped["top_p"] == 0.9

    @pytest.mark.parametrize(
        ("model", "row_key"),
        [
            ("openai.sampling-test-model", "bedrock_mantle/openai.sampling-test-model"),
            ("us-east-2/openai.sampling-test-model", "bedrock_mantle/openai.sampling-test-model"),
            ("us-east-2/openai.sampling-test-model", "bedrock_mantle/us-east-2/openai.sampling-test-model"),
        ],
        ids=["bare-row", "region-prefix-reads-the-bare-row", "regional-row"],
    )
    @pytest.mark.parametrize("effort", ["medium", "none"])
    def test_a_row_without_sampling_support_refuses_or_drops_both_params(
        self,
        local_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        row_key: str,
        effort: Literal["medium", "none"],
    ) -> None:
        row: Final = {"litellm_provider": "bedrock_mantle", "mode": "responses", "supports_sampling_params": False}
        monkeypatch.setitem(model_cost_table.published(), row_key, row)
        request: Final[ResponsesAPIOptionalRequestParams] = {
            "temperature": 0.2,
            "top_p": 0.9,
            "reasoning": {"effort": effort},
        }
        with pytest.raises(litellm.UnsupportedParamsError, match="doesn't support temperature"):
            BedrockMantleResponsesAPIConfig().map_openai_params(
                response_api_optional_params=request, model=model, drop_params=False
            )

        mapped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params=request, model=model, drop_params=True
        )

        assert mapped == {"reasoning": {"effort": effort}}, mapped

    @pytest.mark.parametrize(
        "model",
        ["openai.gpt-daybreak-blue-6-sol", "openai.gpt-daybreak-blue-99-example"],
        ids=["listed-daybreak-row", "unlisted-daybreak-name"],
    )
    def test_daybreak_follows_the_gpt_5_sampling_rule(self, local_cost_map: None, model: str) -> None:
        with pytest.raises(litellm.UnsupportedParamsError, match="top_p"):
            BedrockMantleResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"top_p": 1}, model=model, drop_params=False
            )

        dropped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.0, "top_p": 0.9, "stream": True},
            model=model,
            drop_params=True,
        )
        kept: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 1}, model=model, drop_params=False
        )

        assert (dropped, kept) == ({"stream": True}, {"temperature": 1})

    @pytest.mark.parametrize(
        "model",
        ["openai.gpt-daybreak-blue-5.6-sol", "openai.gpt-daybreak-blue-6-luna", "openai.gpt-daybreak-blue-99-example"],
        ids=["5.6-sol", "6-luna", "unlisted-name"],
    )
    def test_daybreak_keeps_temperature_at_an_explicit_effort_none(
        self, local_cost_map: None, model: str
    ) -> None:
        request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "reasoning": {"effort": "none"}}

        mapped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params=request, model=model, drop_params=False
        )

        assert mapped == {"temperature": 0.2, "reasoning": {"effort": "none"}}

    @pytest.mark.parametrize(
        "row_key",
        [
            "bedrock_mantle/openai.gpt-daybreak-blue-99-example",
            "bedrock_mantle/us-east-2/openai.gpt-daybreak-blue-99-example",
        ],
        ids=["bare-row", "regional-row"],
    )
    def test_daybreak_row_refusing_effort_none_drops_sampling_at_effort_none(
        self, local_cost_map: None, monkeypatch: pytest.MonkeyPatch, row_key: str
    ) -> None:
        monkeypatch.setitem(
            model_cost_table.published(),
            row_key,
            {"litellm_provider": "bedrock_mantle", "mode": "responses", "supports_none_reasoning_effort": False},
        )

        mapped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.2, "top_p": 0.5, "reasoning": {"effort": "none"}},
            model="us-east-2/openai.gpt-daybreak-blue-99-example",
            drop_params=True,
        )

        assert not {"temperature", "top_p"} & mapped.keys(), mapped

    @pytest.mark.parametrize(
        "row_key",
        ["bedrock_mantle/openai.sampling-test-model", "bedrock_mantle/us-east-2/openai.sampling-test-model"],
        ids=["bare-row", "regional-row"],
    )
    def test_a_row_without_the_flag_forwards_both_params(
        self, local_cost_map: None, monkeypatch: pytest.MonkeyPatch, row_key: str
    ) -> None:
        monkeypatch.setitem(
            model_cost_table.published(), row_key, {"litellm_provider": "bedrock_mantle", "mode": "responses"}
        )
        request: Final[ResponsesAPIOptionalRequestParams] = {"temperature": 0.2, "top_p": 0.9}

        mapped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params=request, model="us-east-2/openai.sampling-test-model", drop_params=False
        )

        assert mapped == request, mapped

    @pytest.mark.parametrize(
        ("mantle_allows_none", "bare_allows_none", "kept"),
        [
            (True, False, {"temperature": 0.2, "reasoning": {"effort": "none"}}),
            (False, True, {"reasoning": {"effort": "none"}}),
        ],
        ids=["mantle-row-allows-effort-none", "only-the-bare-name-row-allows-it"],
    )
    def test_effort_none_keeps_sampling_only_when_the_mantle_row_allows_it(
        self,
        local_cost_map: None,
        monkeypatch: pytest.MonkeyPatch,
        mantle_allows_none: bool,
        bare_allows_none: bool,
        kept: Mapping[str, object],
    ) -> None:
        rows: Final = model_cost_table.published()
        monkeypatch.setitem(
            rows,
            "bedrock_mantle/openai.sampling-test-model",
            {
                "litellm_provider": "bedrock_mantle",
                "mode": "responses",
                "supports_sampling_params": False,
                "supports_none_reasoning_effort": mantle_allows_none,
            },
        )
        monkeypatch.setitem(
            rows,
            "sampling-test-model",
            {"litellm_provider": "openai", "mode": "responses", "supports_none_reasoning_effort": bare_allows_none},
        )
        monkeypatch.setattr(
            litellm, "open_ai_chat_completion_models", {*litellm.open_ai_chat_completion_models, "sampling-test-model"}
        )

        mapped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.2, "reasoning": {"effort": "none"}},
            model="openai.sampling-test-model",
            drop_params=True,
        )

        assert mapped == kept, mapped

    def test_a_gpt_name_follows_its_mantle_row_that_refuses_effort_none(
        self, local_cost_map: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows: Final = model_cost_table.published()
        monkeypatch.setitem(
            rows,
            "bedrock_mantle/openai.gpt-5.6-sol",
            {
                "litellm_provider": "bedrock_mantle",
                "mode": "responses",
                "supports_sampling_params": False,
                "supports_none_reasoning_effort": False,
            },
        )
        monkeypatch.setitem(rows, "gpt-5.6-sol", {**rows["gpt-5.6-sol"], "supports_none_reasoning_effort": True})

        mapped: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"temperature": 0.2, "reasoning": {"effort": "none"}},
            model="openai.gpt-5.6-sol",
            drop_params=True,
        )

        assert "temperature" not in mapped, mapped


class TestBedrockMantleResponsesWebSearch:
    """Web Search on Amazon Bedrock is a server-side built-in tool that Mantle runs
    itself when the caller passes {"type": "web_search"} on the Responses path, so
    the config must forward the tool and its options untouched instead of filtering
    it out and returning an ungrounded answer."""

    _WEB_SEARCH_TOOL = {"type": "web_search", "external_web_access": False}

    def test_web_search_survives_map_openai_params_with_its_options(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"tools": [self._WEB_SEARCH_TOOL]},
            model="openai.gpt-5.6-sol",
            drop_params=False,
        )
        assert params["tools"] == [self._WEB_SEARCH_TOOL]

    def test_web_search_reaches_outbound_body_alongside_function_tools(self):
        cfg = BedrockMantleResponsesAPIConfig()
        function_tool = {"type": "function", "name": "exec_command"}
        params = cfg.map_openai_params(
            response_api_optional_params={"tools": [self._WEB_SEARCH_TOOL, function_tool]},
            model="openai.gpt-5.6-sol",
            drop_params=False,
        )
        body = cfg.transform_responses_api_request(
            model="openai.gpt-5.6-sol",
            input="What did AWS announce today?",
            response_api_optional_request_params=params,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["tools"] == [self._WEB_SEARCH_TOOL, function_tool]

    def test_web_search_is_not_logged_as_dropped(self, caplog):
        cfg = BedrockMantleResponsesAPIConfig()

        def drop_warnings() -> list[str]:
            return [r.getMessage() for r in caplog.records if "dropping unsupported tool type" in r.getMessage()]

        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            cfg.map_openai_params(
                response_api_optional_params={"tools": [{"type": "file_search"}]},
                model="openai.gpt-5.6-sol",
                drop_params=False,
            )
            assert len(drop_warnings()) == 1
            caplog.clear()
            cfg.map_openai_params(
                response_api_optional_params={"tools": [self._WEB_SEARCH_TOOL]},
                model="openai.gpt-5.6-sol",
                drop_params=False,
            )
        assert drop_warnings() == []

    def test_hoisted_web_search_tool_survives(self):
        cfg = BedrockMantleResponsesAPIConfig()
        body = cfg.transform_responses_api_request(
            model="openai.gpt-5.6-sol",
            input=[
                {"type": "additional_tools", "role": "developer", "tools": [self._WEB_SEARCH_TOOL]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            ],
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert body["tools"] == [self._WEB_SEARCH_TOOL]


def _codex_exec_tool():
    return {
        "type": "custom",
        "name": "exec",
        "description": "Run JavaScript code to orchestrate/compose tool calls",
        "format": {
            "type": "grammar",
            "syntax": "lark",
            "definition": "start: SOURCE\nSOURCE: /[\\s\\S]+/",
        },
    }


def _codex_wait_tool():
    return {
        "type": "function",
        "name": "wait",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {"cell_id": {"type": "string"}},
            "required": ["cell_id"],
            "additionalProperties": False,
        },
    }


class TestBedrockMantleServiceTier:
    @pytest.mark.parametrize("tier", ["priority", "flex"])
    def test_unsupported_service_tier_dropped_when_drop_params_true(self, tier):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"service_tier": tier},
            model="openai.gpt-5.5",
            drop_params=True,
        )
        assert "service_tier" not in params

    @pytest.mark.parametrize("tier", ["priority", "flex"])
    def test_unsupported_service_tier_raises_when_drop_params_false(self, tier):
        cfg = BedrockMantleResponsesAPIConfig()
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            cfg.map_openai_params(
                response_api_optional_params={"service_tier": tier},
                model="openai.gpt-5.5",
                drop_params=False,
            )
        assert tier in str(excinfo.value)
        assert "drop_params" in str(excinfo.value)

    @pytest.mark.parametrize("drop_params", [True, False])
    @pytest.mark.parametrize("tier", ["auto", "default"])
    def test_supported_service_tier_kept(self, tier, drop_params):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"service_tier": tier},
            model="openai.gpt-5.5",
            drop_params=drop_params,
        )
        assert params["service_tier"] == tier

    def test_absent_service_tier_untouched(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"stream": True},
            model="openai.gpt-5.5",
            drop_params=False,
        )
        assert "service_tier" not in params
        assert params["stream"] is True

    def test_drop_logged_at_warning_level(self):
        from unittest.mock import patch

        cfg = BedrockMantleResponsesAPIConfig()
        with patch("litellm.llms.bedrock_mantle.responses.transformation.verbose_logger.warning") as mock_warning:
            cfg.map_openai_params(
                response_api_optional_params={"service_tier": "priority"},
                model="openai.gpt-5.5",
                drop_params=True,
            )
        assert mock_warning.call_count == 1
        assert "priority" in str(mock_warning.call_args)


class TestBedrockMantleRefusedEffort:
    def test_dropping_a_refused_effort_does_not_suggest_declaring_levels_mantle_ignores(
        self, local_cost_map: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        refused: Final = next(
            level
            for level in ("none", "minimal", "low")
            if litellm.model_cost["gpt-6.1-sol"].get(f"supports_{level}_reasoning_effort") is False
        )
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            params: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
                response_api_optional_params={"reasoning": {"effort": refused}},
                model="openai.gpt-6.1-sol",
                drop_params=True,
            )

        assert "reasoning" not in params
        drop_warnings: Final = [
            record.getMessage()
            for record in caplog.records
            if f"Dropping reasoning.effort={refused!r}" in record.getMessage()
        ]
        assert len(drop_warnings) == 1
        assert "model_info" not in drop_warnings[0]

    @pytest.mark.parametrize("level", ["none", "minimal"])
    @pytest.mark.parametrize("model", ["openai.gpt-6.2-cyber", "bedrock_mantle/openai.gpt-6.2-cyber"])
    def test_level_the_mantle_row_turns_off_is_refused_when_the_bare_row_is_silent(
        self, local_cost_map: None, model: str, level: str
    ) -> None:
        flag: Final = f"supports_{level}_reasoning_effort"
        assert litellm.model_cost["bedrock_mantle/openai.gpt-6.2-cyber"][flag] is False
        assert flag not in litellm.model_cost["gpt-6.2-cyber"]
        cfg: Final = BedrockMantleResponsesAPIConfig()

        dropped: Final = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"effort": level, "summary": "auto"}},
            model=model,
            drop_params=True,
        )
        assert dropped["reasoning"] == {"summary": "auto"}

        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            cfg.map_openai_params(
                response_api_optional_params={"reasoning": {"effort": level}},
                model=model,
                drop_params=False,
            )
        assert excinfo.value.status_code == 400

    @pytest.mark.parametrize("level", ["low", "xhigh", "max"])
    def test_level_the_mantle_row_allows_is_still_forwarded(self, local_cost_map: None, level: str) -> None:
        params: Final = BedrockMantleResponsesAPIConfig().map_openai_params(
            response_api_optional_params={"reasoning": {"effort": level}},
            model="openai.gpt-6.2-cyber",
            drop_params=False,
        )
        assert params["reasoning"] == {"effort": level}


class TestBedrockMantleReasoningSummary:
    @pytest.mark.parametrize("summary", ["concise", "detailed"])
    def test_unsupported_reasoning_summary_dropped_when_drop_params_true(self, summary):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium", "summary": summary}},
            model="openai.gpt-5.6-sol",
            drop_params=True,
        )
        assert params["reasoning"] == {"effort": "medium"}

    def test_reasoning_summary_only_field_drops_reasoning(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"summary": "detailed"}},
            model="openai.gpt-5.6-sol",
            drop_params=True,
        )
        assert "reasoning" not in params

    @pytest.mark.parametrize("summary", ["concise", "detailed"])
    def test_unsupported_reasoning_summary_raises_when_drop_params_false(self, summary):
        cfg = BedrockMantleResponsesAPIConfig()
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            cfg.map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium", "summary": summary}},
                model="openai.gpt-5.6-sol",
                drop_params=False,
            )
        assert summary in str(excinfo.value)
        assert "reasoning.summary" in str(excinfo.value)
        assert "drop_params" in str(excinfo.value)

    def test_unhashable_reasoning_summary_raises_unsupported_params_error(self):
        cfg = BedrockMantleResponsesAPIConfig()
        with pytest.raises(litellm.UnsupportedParamsError) as excinfo:
            cfg.map_openai_params(
                response_api_optional_params={"reasoning": {"summary": ["detailed"]}},
                model="openai.gpt-5.6-sol",
                drop_params=False,
            )
        assert "reasoning.summary" in str(excinfo.value)

    @pytest.mark.parametrize("drop_params", [True, False])
    def test_supported_reasoning_summary_kept(self, drop_params):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium", "summary": "auto"}},
            model="openai.gpt-5.6-sol",
            drop_params=drop_params,
        )
        assert params["reasoning"] == {"effort": "medium", "summary": "auto"}

    def test_auto_summary_on_still_drops_a_client_detailed_summary(self, monkeypatch):
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium", "summary": "detailed"}},
            model="openai.gpt-5.6-sol",
            drop_params=True,
        )
        assert params["reasoning"] == {"effort": "medium"}

    def test_auto_summary_on_still_rejects_a_client_detailed_summary_without_drop_params(self, monkeypatch):
        monkeypatch.setenv("LITELLM_REASONING_AUTO_SUMMARY", "true")
        cfg = BedrockMantleResponsesAPIConfig()
        with pytest.raises(litellm.UnsupportedParamsError):
            cfg.map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium", "summary": "detailed"}},
                model="openai.gpt-5.6-sol",
                drop_params=False,
            )

    @pytest.mark.parametrize("use_openai_path, expected", [(True, "auto"), (False, "detailed")])
    def test_auto_reasoning_summary_is_a_level_the_path_accepts(self, use_openai_path, expected):
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=use_openai_path)
        summary = cfg.auto_reasoning_summary()
        assert summary == expected
        params = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium", "summary": summary}},
            model="openai.gpt-5.6-sol" if use_openai_path else "openai.gpt-oss-120b",
            drop_params=False,
        )
        assert params["reasoning"] == {"effort": "medium", "summary": summary}

    def test_reasoning_summary_kept_on_standard_path(self):
        cfg = BedrockMantleResponsesAPIConfig(use_openai_path=False)
        params = cfg.map_openai_params(
            response_api_optional_params={"reasoning": {"effort": "medium", "summary": "detailed"}},
            model="openai.gpt-oss-120b",
            drop_params=False,
        )
        assert params["reasoning"] == {"effort": "medium", "summary": "detailed"}

    def test_absent_reasoning_untouched(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={"stream": True},
            model="openai.gpt-5.6-sol",
            drop_params=False,
        )
        assert params == {"stream": True}

    def test_drop_logged_at_warning_level(self, caplog):
        cfg = BedrockMantleResponsesAPIConfig()
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            cfg.map_openai_params(
                response_api_optional_params={"reasoning": {"effort": "medium", "summary": "detailed"}},
                model="openai.gpt-5.6-sol",
                drop_params=True,
            )
        warnings = [
            record for record in caplog.records if "dropping unsupported reasoning.summary" in record.getMessage()
        ]
        assert len(warnings) == 1
        assert "detailed" in warnings[0].getMessage()


class TestBedrockMantleCodexRequestEndToEnd:
    def test_codex_priority_tier_request_becomes_mantle_acceptable(self):
        cfg = BedrockMantleResponsesAPIConfig()
        params = cfg.map_openai_params(
            response_api_optional_params={
                "service_tier": "priority",
                "stream": True,
                "store": False,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "tools": [_codex_exec_tool(), _codex_wait_tool()],
            },
            model="openai.gpt-5.5",
            drop_params=True,
        )
        body = cfg.transform_responses_api_request(
            model="openai.gpt-5.5",
            input=[
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hi"}],
                }
            ],
            response_api_optional_request_params=params,
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )
        assert "service_tier" not in body
        assert [tool["name"] for tool in body["tools"]] == ["exec", "wait"]
        assert body["stream"] is True
        assert body["tool_choice"] == "auto"


class TestBedrockMantleCodexAdditionalTools:
    """Codex CLI's "responses lite" wire mode ships tool definitions inside
    `input` as {"type": "additional_tools", "role": "developer", "tools": [...]}
    items instead of the top-level `tools` param. api.openai.com accepts that
    item; Mantle 400s the whole request with "Invalid 'input': value did not
    match any expected variant" but accepts the same tools at the top level
    (verified against bedrock-mantle.us-east-2.api.aws with openai.gpt-5.6-sol),
    so the config must hoist them."""

    _USER_MESSAGE = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Say hi in one word."}],
    }
    _DEVELOPER_MESSAGE = {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "You are Codex."}],
    }
    _CODEX_TOOLS = [
        {"type": "custom", "name": "exec", "format": {"type": "grammar", "syntax": "lark", "definition": "start: X"}},
        {"type": "function", "name": "wait", "parameters": {"type": "object"}},
        {"type": "namespace", "name": "collaboration", "tools": [{"type": "function", "name": "spawn_agent"}]},
    ]

    def _transform(self, input, params=None):
        cfg = BedrockMantleResponsesAPIConfig()
        return cfg.transform_responses_api_request(
            model="openai.gpt-5.6-sol",
            input=input,
            response_api_optional_request_params=params if params is not None else {},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

    def test_additional_tools_item_hoisted_to_top_level_tools(self):
        body = self._transform(
            input=[
                {"type": "additional_tools", "role": "developer", "tools": self._CODEX_TOOLS},
                self._DEVELOPER_MESSAGE,
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [self._DEVELOPER_MESSAGE, self._USER_MESSAGE]
        assert body["tools"] == self._CODEX_TOOLS

    def test_hoisted_tools_append_after_existing_tools(self):
        existing_tool = {"type": "function", "name": "preexisting"}
        body = self._transform(
            input=[
                {"type": "additional_tools", "role": "developer", "tools": self._CODEX_TOOLS},
                self._USER_MESSAGE,
            ],
            params={"tools": [existing_tool]},
        )
        assert body["tools"] == [existing_tool, *self._CODEX_TOOLS]

    def test_unsupported_hoisted_tool_types_are_dropped(self):
        body = self._transform(
            input=[
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [
                        {"type": "file_search", "vector_store_ids": ["vs_123"]},
                        {"type": "function", "name": "wait"},
                    ],
                },
                self._USER_MESSAGE,
            ]
        )
        assert body["tools"] == [{"type": "function", "name": "wait"}]

    def test_item_stripped_even_when_no_hoisted_tool_survives(self):
        body = self._transform(
            input=[
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [{"type": "file_search", "vector_store_ids": ["vs_123"]}],
                },
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [self._USER_MESSAGE]
        assert "tools" not in body

    def test_multiple_additional_tools_items_merge_in_order(self):
        first = {"type": "function", "name": "first"}
        second = {"type": "function", "name": "second"}
        body = self._transform(
            input=[
                {"type": "additional_tools", "role": "developer", "tools": [first]},
                self._USER_MESSAGE,
                {"type": "additional_tools", "role": "developer", "tools": [second]},
            ]
        )
        assert body["input"] == [self._USER_MESSAGE]
        assert body["tools"] == [first, second]

    def test_string_input_passes_through(self):
        body = self._transform(input="hello")
        assert body["input"] == "hello"
        assert "tools" not in body

    def test_input_without_additional_tools_is_unchanged(self):
        codex_agentic_items = [
            self._USER_MESSAGE,
            {"type": "reasoning", "summary": [], "encrypted_content": "gAAAA=="},
            {"type": "function_call", "name": "wait", "arguments": "{}", "call_id": "call_1"},
            {"type": "function_call_output", "call_id": "call_1", "output": "done"},
        ]
        body = self._transform(input=list(codex_agentic_items))
        assert body["input"] == codex_agentic_items
        assert "tools" not in body

    def test_input_without_additional_tools_sanitizes_tools_on_the_caller_params_object(self):
        params = {"tools": [{"type": "function", "name": "wait", "parameters": '{"type": "object"}'}]}
        body = self._transform(input=[self._USER_MESSAGE], params=params)
        assert body["tools"][0]["parameters"] == {"type": "object"}
        assert params["tools"][0]["parameters"] == {"type": "object"}

    def test_malformed_additional_tools_item_without_tools_list_is_stripped(self):
        body = self._transform(
            input=[
                {"type": "additional_tools", "role": "developer"},
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [self._USER_MESSAGE]
        assert "tools" not in body

    def test_hoist_is_logged_at_debug_level(self):
        from unittest.mock import patch

        with patch("litellm.llms.bedrock_mantle.responses.transformation.verbose_logger.debug") as mock_debug:
            self._transform(
                input=[
                    {"type": "additional_tools", "role": "developer", "tools": self._CODEX_TOOLS},
                    self._USER_MESSAGE,
                ]
            )
        assert mock_debug.call_count == 1
        assert "additional_tools" in str(mock_debug.call_args)


class TestBedrockMantleCodexInputItemNormalization:
    """Mantle 400s ("Invalid 'input': value did not match any expected variant")
    on the Codex history item types agent_message, context_compaction, and
    local_shell_call (verified against bedrock-mantle.us-east-1.api.aws with
    openai.gpt-5.6-sol), so the config must rewrite them into supported
    equivalents. agent_message is what every Codex multi-agent v2 session sends.
    One carrying an encrypted_content block is ciphertext only Mantle can decrypt,
    so it is forwarded intact. Mantle also rejects assistant messages with
    input_text content, so the plaintext rewrite must use output_text."""

    _USER_MESSAGE = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Continue."}],
    }

    def _transform(self, input, model="openai.gpt-5.6-sol"):
        cfg = ProviderConfigManager.get_provider_responses_api_config(LlmProviders.BEDROCK_MANTLE, model)
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        return cfg.transform_responses_api_request(
            model=model,
            input=input,
            response_api_optional_request_params={},
            litellm_params=GenericLiteLLMParams(),
            headers={},
        )

    def test_plaintext_agent_message_becomes_assistant_output_text_message(self):
        body = self._transform(
            input=[
                self._USER_MESSAGE,
                {
                    "type": "agent_message",
                    "id": "amsg_1",
                    "author": "/root/arithmetic",
                    "recipient": "/root",
                    "content": [{"type": "input_text", "text": "Message Type: FINAL_ANSWER\nPayload:\n2+2 is 4."}],
                },
            ]
        )
        assert body["input"] == [
            self._USER_MESSAGE,
            {
                "type": "message",
                "role": "assistant",
                "content": ({"type": "output_text", "text": "Message Type: FINAL_ANSWER\nPayload:\n2+2 is 4."},),
            },
        ]

    def test_agent_message_with_encrypted_content_reaches_mantle_intact_and_unlogged(self, caplog):
        """Only Mantle can decrypt the block for the recipient model; as assistant text it is gibberish."""
        agent_message = {
            "type": "agent_message",
            "author": "/root/reviewer",
            "recipient": "/root",
            "content": [
                {"type": "input_text", "text": "Worker message:\n"},
                {"type": "encrypted_content", "encrypted_content": "gAAAAABpZ3ciphertext=="},
            ],
        }
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            body = self._transform(input=[copy.deepcopy(agent_message), self._USER_MESSAGE])
        assert body["input"] == [agent_message, self._USER_MESSAGE]
        assert not [record for record in caplog.records if "rewrote Codex input item" in record.getMessage()]

    @pytest.mark.parametrize("model", ["openai.gpt-oss-120b", "google.gemma-4-31b", "xai.grok-4.3"])
    def test_models_that_never_lock_worker_messages_keep_the_text_rewrite(self, model):
        """Codex puts plain text in the locked slot for these models, which Mantle rejects unless rewritten."""
        body = self._transform(
            input=[
                {
                    "type": "agent_message",
                    "author": "/root",
                    "recipient": "/root/codeword",
                    "content": [
                        {"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\n"},
                        {"type": "encrypted_content", "encrypted_content": "Reply with ZEPHYR-1."},
                    ],
                },
                self._USER_MESSAGE,
            ],
            model=model,
        )
        assert body["input"] == [
            {
                "type": "message",
                "role": "assistant",
                "content": ({"type": "output_text", "text": "Message Type: NEW_TASK\nPayload:\nReply with ZEPHYR-1."},),
            },
            self._USER_MESSAGE,
        ]

    def test_agent_message_without_any_text_is_dropped(self):
        body = self._transform(
            input=[
                {"type": "agent_message", "author": "/root", "recipient": "/root/a", "content": []},
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [self._USER_MESSAGE]

    def test_context_compaction_becomes_compaction_with_same_ciphertext(self):
        body = self._transform(
            input=[
                {"type": "context_compaction", "id": "cc_1", "encrypted_content": "smry_abc123"},
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [
            {"type": "compaction", "encrypted_content": "smry_abc123"},
            self._USER_MESSAGE,
        ]

    def test_context_compaction_without_ciphertext_is_dropped(self):
        body = self._transform(
            input=[
                {"type": "context_compaction", "id": "cc_1"},
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [self._USER_MESSAGE]

    def test_local_shell_call_becomes_function_call_keeping_call_id_pairing(self):
        body = self._transform(
            input=[
                {
                    "type": "local_shell_call",
                    "id": "lsh_1",
                    "call_id": "call_1",
                    "status": "completed",
                    "action": {"type": "exec", "command": ["echo", "hi"]},
                },
                {"type": "function_call_output", "call_id": "call_1", "output": "hi\n"},
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "local_shell",
                "arguments": '{"type": "exec", "command": ["echo", "hi"]}',
            },
            {"type": "function_call_output", "call_id": "call_1", "output": "hi\n"},
            self._USER_MESSAGE,
        ]

    def test_local_shell_call_without_call_id_is_dropped(self):
        body = self._transform(
            input=[
                {"type": "local_shell_call", "status": "completed", "action": {"type": "exec", "command": ["ls"]}},
                self._USER_MESSAGE,
            ]
        )
        assert body["input"] == [self._USER_MESSAGE]

    def test_mantle_supported_item_types_pass_through_untouched(self):
        supported_items = [
            self._USER_MESSAGE,
            {"type": "compaction", "encrypted_content": "smry_abc123"},
            {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "call_2"},
            {"type": "function_call_output", "call_id": "call_2", "output": "ok"},
            {"type": "tool_search_call", "call_id": "call_3", "execution": "server", "arguments": {"query": "x"}},
            {
                "type": "tool_search_output",
                "call_id": "call_3",
                "status": "completed",
                "execution": "server",
                "tools": [],
            },
            {"type": "compaction_trigger"},
        ]
        body = self._transform(input=copy.deepcopy(supported_items))
        assert body["input"] == supported_items

    def test_string_input_passes_through(self):
        body = self._transform(input="Say hi.")
        assert body["input"] == "Say hi."

    def test_rewrite_is_logged_as_warning_naming_the_types(self, caplog):
        with caplog.at_level(logging.WARNING, logger="LiteLLM"):
            body = self._transform(
                input=[
                    {
                        "type": "agent_message",
                        "author": "a",
                        "recipient": "b",
                        "content": [{"type": "input_text", "text": "hi"}],
                    },
                    self._USER_MESSAGE,
                ]
            )
        assert body["input"][0]["role"] == "assistant"
        rewrite_warnings = [
            record.getMessage()
            for record in caplog.records
            if record.levelno == logging.WARNING and "rewrote Codex input item type" in record.getMessage()
        ]
        assert rewrite_warnings == [
            "Bedrock Mantle Responses API: rewrote Codex input item type(s) ['agent_message'] that Mantle rejects."
        ]


class TestBedrockMantleResponsesRegistry:
    def test_registry_returns_config_for_gpt_5_5(self, local_cost_map):
        # gpt-5.x advertises /v1/responses in supported_endpoints (capability)
        # and use_openai_responses_path (wire path), so it gets the native config
        # on the /openai/v1/responses path. local_cost_map loads the entry.
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="openai.gpt-5.5",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is True

    def test_registry_returns_config_for_gpt_5_4_enum(self, local_cost_map):
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider=LlmProviders.BEDROCK_MANTLE,
            model="openai.gpt-5.4",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is True

    @pytest.mark.parametrize(
        "model",
        ["openai.gpt-5.6-sol", "openai.gpt-5.6-terra", "openai.gpt-5.6-luna"],
    )
    def test_registry_returns_config_for_gpt_5_6_family(self, local_cost_map, model):
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model=model,
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is True

    def test_registry_returns_native_config_for_gpt_oss(self, local_cost_map):
        # Core regression: gpt-oss-120b supports the native Responses API (AWS
        # model card), so it must get a BedrockMantleResponsesAPIConfig on the
        # STANDARD /v1/responses path -- NOT fall through to None / chat-completions
        # emulation. Driven by /v1/responses in its price-map supported_endpoints.
        # Fails on the old gate, which had no responses entry for gpt-oss.
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="openai.gpt-oss-120b",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is False

    def test_registry_returns_native_config_for_gpt_oss_20b(self, local_cost_map):
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="openai.gpt-oss-20b",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is False

    def test_registry_returns_none_for_gpt_oss_safeguard(self, local_cost_map):
        # Key discriminator: gpt-oss-safeguard shares the "gpt-oss" substring with
        # gpt-oss-120b but does NOT support Responses (AWS card), so it must return
        # None. Proves the gate is per-model (supported_endpoints) and not a naive
        # gpt-oss substring match. local_cost_map loads the chat-only entry.
        from litellm.utils import ProviderConfigManager

        for model in ("openai.gpt-oss-safeguard-120b", "openai.gpt-oss-safeguard-20b"):
            cfg = ProviderConfigManager.get_provider_responses_api_config(
                provider="bedrock_mantle",
                model=model,
            )
            assert cfg is None, model

    @pytest.mark.parametrize(
        "model",
        ["google.gemma-4-31b", "google.gemma-4-26b-a4b", "google.gemma-4-e2b"],
    )
    def test_registry_returns_native_config_for_gemma_4(self, local_cost_map, model):
        # All three gemma-4 models support Responses (AWS cards) on the /openai/v1
        # base, so each must get the native config with the openai path.
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model=model,
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is True

    def test_registry_returns_native_config_for_xai_grok(self, local_cost_map):
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="xai.grok-4.3",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        # grok-4.3 is a third-party frontier model on Bedrock Mantle, served on the
        # /openai/v1 base (like gpt-5.x / gemma-4), not the standard /v1 path used by
        # open-weights models such as gpt-oss. The standard /v1 base returns
        # "Berm is not enabled for this account", so the price-map entry carries
        # use_openai_responses_path=true.
        assert cfg.use_openai_path is True

    def test_unmapped_frontier_model_falls_through_to_none(self, restore_model_cost):
        # The gate is data-driven, not name-based: an unseen model not yet in the
        # price map (e.g. a future gpt-6) has no capability signal, so it falls
        # through to None (chat-completions emulation) rather than being routed
        # natively by a model-name guess. Onboarding it is a JSON / register_model
        # change, never a code change (see the register_model tests below).
        from litellm.utils import ProviderConfigManager

        litellm.model_cost.pop("bedrock_mantle/openai.gpt-6", None)
        litellm.get_model_info.cache_clear()
        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="openai.gpt-6",
        )
        assert cfg is None

    def test_price_map_flag_routes_non_gpt_name_to_openai_path(self, restore_model_cost):
        # Data-driven onboarding: a frontier model whose name does NOT match the
        # openai.gpt- convention can still be routed to /openai/v1/responses by
        # declaring use_openai_responses_path in its price-map entry, with no code
        # change. The string fallback alone could never catch this name.
        from litellm.utils import ProviderConfigManager, register_model

        register_model(
            {
                "bedrock_mantle/somelab.frontier-x": {
                    "litellm_provider": "bedrock_mantle",
                    "mode": "responses",
                    "use_openai_responses_path": True,
                }
            }
        )
        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="somelab.frontier-x",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is True

    @pytest.mark.parametrize(
        "model",
        [
            "nvidia.nemotron-nano-9b-v2",
            "mistral.ministral-3-3b-instruct",
            "google.gemma-3-27b-it",
            "zai.glm-4.6",
        ],
    )
    def test_registry_returns_none_for_non_openai_models(self, model):
        # Regression for the chat-only families on Mantle. These models 400 on
        # /openai/v1/responses and are served on /v1/chat/completions, so the
        # registry must NOT hand them the Responses config; they fall through to
        # None and keep the chat-completions emulation.
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model=model,
        )
        assert cfg is None

    def test_registry_returns_none_when_model_is_none(self):
        # By-id operations (delete/get/cancel) call with model=None; keep returning
        # None so those paths are unchanged.
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model=None,
        )
        assert cfg is None

    def test_declared_responses_non_openai_routes_to_standard_path(self, restore_model_cost):
        # New feature: a non-OpenAI model declared mode=responses (e.g. via a
        # user's proxy model_info block) must route to the STANDARD /v1/responses
        # path, not the frontier /openai/v1/responses path. Fails before the
        # path-aware gate exists (old gate returned None for non-gpt models).
        from litellm.utils import ProviderConfigManager, register_model

        register_model(
            {
                "bedrock_mantle/somelab.future-model": {
                    "litellm_provider": "bedrock_mantle",
                    "mode": "responses",
                }
            }
        )
        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="somelab.future-model",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is False

    def test_gpt_oss_opt_in_routes_to_standard_path(self, restore_model_cost):
        # When a user opts gpt-oss into native Responses via model_info mode,
        # it must take the STANDARD /v1/responses path (gpt-oss Responses is on
        # /v1/responses, NOT the frontier /openai/v1/responses path).
        from litellm.utils import ProviderConfigManager, register_model

        register_model(
            {
                "bedrock_mantle/openai.gpt-oss-120b": {
                    "litellm_provider": "bedrock_mantle",
                    "mode": "responses",
                }
            }
        )
        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="openai.gpt-oss-120b",
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        assert cfg.use_openai_path is False

    def test_unmapped_model_degrades_to_none_without_crashing(self, restore_model_cost):
        # A model absent from model_cost has no capability signal, so the gate
        # returns None (chat-completions emulation) rather than crashing.
        from litellm.utils import ProviderConfigManager

        litellm.model_cost.pop("bedrock_mantle/somelab.unmapped-model", None)
        litellm.get_model_info.cache_clear()
        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model="somelab.unmapped-model",
        )
        assert cfg is None

    def test_register_model_restore_undoes_existing_key_overwrite(self):
        # Self-contained guard for the deepcopy requirement of restore_model_cost.
        # register_model overwrites an existing key by mutating its nested dict in
        # place, so the snapshot must be a deepcopy: a shallow dict() copy would
        # share that nested dict and leave mode=responses after restore, making
        # the final assertion fail. The in-place clear+update mirrors the fixture.
        # gpt-oss-safeguard is the right vehicle here: it is chat-only, so without
        # the registered mode=responses it resolves to None, isolating the effect
        # of the register/restore from the model's own (lack of) capability.
        from litellm.utils import ProviderConfigManager, register_model

        snapshot = copy.deepcopy(litellm.model_cost)
        litellm.get_model_info.cache_clear()
        try:
            register_model(
                {
                    "bedrock_mantle/openai.gpt-oss-safeguard-120b": {
                        "litellm_provider": "bedrock_mantle",
                        "mode": "responses",
                    }
                }
            )
            during = ProviderConfigManager.get_provider_responses_api_config(
                provider="bedrock_mantle", model="openai.gpt-oss-safeguard-120b"
            )
            assert isinstance(during, BedrockMantleResponsesAPIConfig)
        finally:
            litellm.model_cost.clear()
            litellm.model_cost.update(snapshot)
            litellm.get_model_info.cache_clear()
        after = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle", model="openai.gpt-oss-safeguard-120b"
        )
        assert after is None


class TestMantleBaseSegment:
    """The wire-path helper is data-driven from the price-map
    use_openai_responses_path flag (NOT a model-name match): flagged models are on
    the /openai/v1 base, everything else on /v1. An unmapped model defaults to /v1.
    """

    @pytest.mark.parametrize(
        "model,model_cost,expected",
        [
            (
                "openai.gpt-5.5",
                {"bedrock_mantle/openai.gpt-5.5": {"use_openai_responses_path": True}},
                "openai/v1",
            ),
            (
                "google.gemma-4-31b",
                {"bedrock_mantle/google.gemma-4-31b": {"use_openai_responses_path": True}},
                "openai/v1",
            ),
            (
                "openai.gpt-oss-120b",
                {"bedrock_mantle/openai.gpt-oss-120b": {}},
                "v1",
            ),
            ("openai.gpt-oss-120b", {}, "v1"),
            (None, {}, "v1"),
        ],
    )
    def test_base_segment(self, model, model_cost, expected):
        from litellm.llms.bedrock_mantle.common_utils import mantle_base_segment

        assert mantle_base_segment(model, model_cost) == expected


class TestMantleSupportsResponses:
    """The capability helper is data-driven (supported_endpoints / mode), with no
    model-name match: per-model, so gpt-oss-120b is supported but the safeguard
    variant is not despite the shared substring."""


class TestBedrockMantlePerModelResponsesURL:
    """End-to-end: the registry-selected config must build the correct wire URL
    per model. gpt-oss on /v1/responses, gpt-5.x and gemma-4 on
    /openai/v1/responses."""

    def _url_for(self, model, region="us-east-2"):
        from litellm.utils import ProviderConfigManager

        cfg = ProviderConfigManager.get_provider_responses_api_config(
            provider="bedrock_mantle",
            model=model,
        )
        assert isinstance(cfg, BedrockMantleResponsesAPIConfig)
        return cfg.get_complete_url(api_base=None, litellm_params={"aws_region_name": region})

    def test_gpt_oss_uses_standard_responses_path(self, local_cost_map):
        url = self._url_for("openai.gpt-oss-120b")
        assert url == "https://bedrock-mantle.us-east-2.api.aws/v1/responses"
        assert "/openai/v1/responses" not in url

    def test_gpt_5_5_uses_openai_responses_path(self, local_cost_map):
        url = self._url_for("openai.gpt-5.5")
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

    @pytest.mark.parametrize(
        "model",
        ["google.gemma-4-31b", "google.gemma-4-26b-a4b", "google.gemma-4-e2b"],
    )
    def test_gemma_4_uses_openai_responses_path(self, local_cost_map, model):
        url = self._url_for(model)
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"


class TestBedrockMantleEndpointHonoring:
    def test_plain_chat_call_to_gpt_oss_is_not_bridged(self, local_cost_map):
        # Adding native Responses support to gpt-oss must NOT reroute its plain
        # chat-completions traffic. responses_api_bridge_check keys off mode, and
        # gpt-oss stays mode=chat, so a completion() call is not flipped to the
        # Responses API. Guards the dual-capability contract.
        from litellm.main import responses_api_bridge_check

        model_info, resolved_model = responses_api_bridge_check(
            model="openai.gpt-oss-120b",
            custom_llm_provider="bedrock_mantle",
        )
        assert model_info.get("mode") != "responses"
        assert resolved_model == "openai.gpt-oss-120b"


@pytest.fixture
def restore_model_cost():
    """Snapshot litellm.model_cost so register_model edits don't leak across tests.

    register_model mutates the global litellm.model_cost, and get_model_info is
    lru_cached, so without restore + cache_clear a registered model would bleed
    into sibling tests in the same process.

    Two subtleties make this fixture non-obvious:

    1. The snapshot must be a deepcopy. register_model overwrites an existing key
       via `litellm.model_cost.setdefault(key, {}).update(...)`, mutating the
       nested dict in place; a shallow copy would share those nested dicts and
       could not capture the pre-mutation values of an existing entry.
    2. The restore must be in place (clear + update the SAME dict object), not a
       reassignment. The conftest autouse `isolate_litellm_state` fixture
       snapshots `litellm.model_cost` by reference and restores that reference on
       its teardown, which runs after this one. Reassigning `litellm.model_cost`
       to a fresh dict here is undone when conftest reinstalls its (in-place
       mutated) reference, so the registered mode would leak and poison
       TestBedrockMantleResponsesPricing. Mutating the original object in place
       restores the contents conftest's reference points at.
    """
    original_model_cost = copy.deepcopy(litellm.model_cost)
    litellm.get_model_info.cache_clear()
    try:
        yield
    finally:
        litellm.model_cost.clear()
        litellm.model_cost.update(original_model_cost)
        litellm.get_model_info.cache_clear()


@pytest.fixture
def local_cost_map(monkeypatch):
    """Force the bundled backup cost map and re-derive the provider model sets.

    ``litellm.model_cost`` is populated once at import time (here, from the
    network-fetched ``main`` copy, which lags this branch). ``add_known_models``
    only re-buckets whatever is already in ``model_cost``, so the cost map must
    first be reloaded from the local backup before the new keys appear.
    """
    original_model_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    litellm.get_model_info.cache_clear()
    litellm.add_known_models()
    try:
        yield
    finally:
        litellm.model_cost = original_model_cost
        litellm.get_model_info.cache_clear()


class TestBedrockMantleResponsesSigV4:
    def test_bearer_short_circuits_without_credentials(self, monkeypatch):
        from unittest.mock import MagicMock

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(side_effect=AssertionError("get_credentials must not run for bearer auth"))
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        headers, signed_body = cfg.sign_request(
            headers={},
            optional_params={},
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key="bearer-from-config",
        )
        assert headers["Authorization"] == "Bearer bearer-from-config"
        assert signed_body == b'{"input": "hi"}'
        signer.get_credentials.assert_not_called()

    def test_bearer_resolved_from_mantle_env_key(self, monkeypatch):
        from unittest.mock import MagicMock

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "env-bearer")

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(side_effect=AssertionError("get_credentials must not run for bearer auth"))
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        headers, _ = cfg.sign_request(
            headers={},
            optional_params={},
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key=None,
        )
        assert headers["Authorization"] == "Bearer env-bearer"

    def test_bearer_arg_takes_priority_over_mantle_env_key(self, monkeypatch):
        # The passed api_key (e.g. litellm_params.api_key) must win over the env
        # bearer; a reordered precedence chain would silently use the wrong token.
        from unittest.mock import MagicMock

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "env-bearer")

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(side_effect=AssertionError("get_credentials must not run for bearer auth"))
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        headers, _ = cfg.sign_request(
            headers={},
            optional_params={},
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key="arg-bearer",
        )
        assert headers["Authorization"] == "Bearer arg-bearer"
        signer.get_credentials.assert_not_called()

    def test_access_key_produces_sigv4_headers(self, monkeypatch):
        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        cfg = BedrockMantleResponsesAPIConfig(aws_signer=BaseAWSLLM())
        headers, signed_body = cfg.sign_request(
            headers={},
            optional_params={
                "aws_access_key_id": "AKIAEXAMPLE",
                "aws_secret_access_key": "c2VjcmV0LXRlc3Qtc2VjcmV0LXRlc3Qtc2VjcmV0",
                "aws_session_token": "session-token-test",
                "aws_region_name": "us-east-2",
            },
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key=None,
        )
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "Credential=AKIAEXAMPLE/" in headers["Authorization"]
        assert "/us-east-2/bedrock/aws4_request" in headers["Authorization"]
        assert "X-Amz-Date" in headers
        assert headers["X-Amz-Security-Token"] == "session-token-test"
        assert signed_body == b'{"input": "hi"}'

    def test_assume_role_path_produces_sigv4_headers(self, monkeypatch):
        from unittest.mock import MagicMock

        from botocore.credentials import Credentials

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(
            return_value=Credentials(
                access_key="ASIAEXAMPLE",
                secret_key="YXNzdW1lZC1yb2xlLXNlY3JldC1hc3N1bWVk",
                token="assumed-session-token",
            )
        )
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        headers, _ = cfg.sign_request(
            headers={},
            optional_params={
                "aws_role_name": "arn:aws:iam::000000000000:role/test-role",
                "aws_session_name": "litellm-test",
                "aws_region_name": "us-east-2",
            },
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key=None,
        )
        signer.get_credentials.assert_called_once()
        call = signer.get_credentials.call_args.kwargs
        assert call["aws_role_name"] == "arn:aws:iam::000000000000:role/test-role"
        assert call["aws_session_name"] == "litellm-test"
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "/us-east-2/bedrock/aws4_request" in headers["Authorization"]

    def test_signed_body_matches_final_data_after_normalize(self, monkeypatch):
        """Core regression: the signed bytes must equal the bytes actually sent.

        Sign the *final* data dict and assert the returned signed_body decodes to
        exactly that dict, so a later change to the data would break the SigV4 hash.
        """
        import json

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        final_data = {"model": "openai.gpt-5.5", "input": "hi", "max_output_tokens": 16}
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=BaseAWSLLM())
        _, signed_body = cfg.sign_request(
            headers={},
            optional_params={
                "aws_access_key_id": "AKIAEXAMPLE",
                "aws_secret_access_key": "c2VjcmV0LXRlc3Qtc2VjcmV0LXRlc3Qtc2VjcmV0",
                "aws_region_name": "us-east-2",
            },
            request_data=final_data,
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key=None,
        )
        assert signed_body is not None
        assert json.loads(signed_body) == final_data

    def test_region_comes_from_optional_params(self, monkeypatch):
        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_NAME", raising=False)

        cfg = BedrockMantleResponsesAPIConfig(aws_signer=BaseAWSLLM())
        headers, _ = cfg.sign_request(
            headers={},
            optional_params={
                "aws_access_key_id": "AKIAEXAMPLE",
                "aws_secret_access_key": "c2VjcmV0LXRlc3Qtc2VjcmV0LXRlc3Qtc2VjcmV0",
                "aws_region_name": "eu-west-1",
            },
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.eu-west-1.api.aws/openai/v1/responses",
            api_key=None,
        )
        assert "/eu-west-1/bedrock/aws4_request" in headers["Authorization"]

    def test_url_region_and_sigv4_region_agree_from_litellm_params(self, monkeypatch):
        """Adversarial-review regression: a caller-supplied aws_region_name (no region
        env set) must shape BOTH the URL host and the SigV4 credential scope, or the
        request is signed for one region and sent to another -> 401.
        """
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_NAME", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        params = {
            "aws_region_name": "ap-southeast-2",
            "aws_access_key_id": "AKIAEXAMPLE",
            "aws_secret_access_key": "c2VjcmV0LXRlc3Qtc2VjcmV0LXRlc3Qtc2VjcmV0",
        }
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=BaseAWSLLM())
        url = cfg.get_complete_url(api_base=None, litellm_params=params)
        assert url == "https://bedrock-mantle.ap-southeast-2.api.aws/openai/v1/responses"

        headers, _ = cfg.sign_request(
            headers={},
            optional_params=params,
            request_data={"input": "hi"},
            api_base=url,
            api_key=None,
        )
        assert "/ap-southeast-2/bedrock/aws4_request" in headers["Authorization"]

    def test_injected_default_region_base_does_not_override_aws_region_name(self, monkeypatch):
        """2nd-round adversarial regression: responses/main.py auto-injects
        litellm_params.api_base = https://bedrock-mantle.<DEFAULT>.api.aws/v1 (default
        region, ignoring aws_region_name). The config must still pin BOTH the URL host
        and the SigV4 scope to aws_region_name, or the IAM deployment 401s. A naive
        'resolve region only when api_base is None' fix would fail this test.
        """
        monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION_NAME", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        injected_base = "https://bedrock-mantle.us-east-1.api.aws/v1"  # default region
        params = {
            "aws_region_name": "us-east-2",  # what the caller actually wants
            "api_base": injected_base,
            "aws_access_key_id": "AKIAEXAMPLE",
            "aws_secret_access_key": "c2VjcmV0LXRlc3Qtc2VjcmV0LXRlc3Qtc2VjcmV0",
        }
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=BaseAWSLLM())
        url = cfg.get_complete_url(api_base=injected_base, litellm_params=params)
        assert url == "https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses"

        headers, _ = cfg.sign_request(
            headers={},
            optional_params=params,
            request_data={"input": "hi"},
            api_base=url,
            api_key=None,
        )
        assert "/us-east-2/bedrock/aws4_request" in headers["Authorization"]
        assert "us-east-1" not in headers["Authorization"]

    def test_custom_proxy_host_is_preserved(self, monkeypatch):
        """A genuinely custom (non-Mantle) api_base host must be preserved, not rewritten
        to a bedrock-mantle host. Only standard Mantle hosts are region-pinned.
        """
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base="https://mantle-proxy.internal.example/openai/v1",
            litellm_params={"aws_region_name": "us-east-2"},
        )
        assert url == "https://mantle-proxy.internal.example/openai/v1/responses"

    @pytest.mark.parametrize("lookalike_host", LOOKALIKE_MANTLE_HOSTS)
    def test_lookalike_mantle_host_from_api_base_is_preserved(self, monkeypatch, lookalike_host):
        monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(
            api_base=f"{lookalike_host}/openai/v1",
            litellm_params={"aws_region_name": "us-east-2"},
        )
        assert url == f"{lookalike_host}/openai/v1/responses"

    @pytest.mark.parametrize("lookalike_host", LOOKALIKE_MANTLE_HOSTS)
    def test_lookalike_mantle_host_from_env_is_preserved(self, monkeypatch, lookalike_host):
        monkeypatch.setenv("BEDROCK_MANTLE_API_BASE", lookalike_host)
        cfg = BedrockMantleResponsesAPIConfig()
        url = cfg.get_complete_url(api_base=None, litellm_params={})
        assert url == f"{lookalike_host}/openai/v1/responses"

    def test_caller_authorization_does_not_override_sigv4(self, monkeypatch):
        """Adversarial-review regression: a caller-supplied Authorization header (e.g.
        from extra_headers, surviving the relaxed validate_environment) must not clobber
        the SigV4 Authorization that _sign_request would otherwise restore.
        """
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        cfg = BedrockMantleResponsesAPIConfig(aws_signer=BaseAWSLLM())
        headers, _ = cfg.sign_request(
            headers={"Authorization": "Bearer stale-caller-token"},
            optional_params={
                "aws_access_key_id": "AKIAEXAMPLE",
                "aws_secret_access_key": "c2VjcmV0LXRlc3Qtc2VjcmV0LXRlc3Qtc2VjcmV0",
                "aws_region_name": "us-east-2",
            },
            request_data={"input": "hi"},
            api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
            api_key=None,
        )
        assert headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "Bearer stale-caller-token" not in headers["Authorization"]

    def test_no_bearer_and_no_credentials_raises_both_paths(self, monkeypatch):
        from unittest.mock import MagicMock

        from botocore.exceptions import NoCredentialsError

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(side_effect=NoCredentialsError())
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        with pytest.raises(ValueError, match="Bedrock Mantle auth failed: no Bearer token and no usable") as exc:
            cfg.sign_request(
                headers={},
                optional_params={"aws_region_name": "us-east-2"},
                request_data={"input": "hi"},
                api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
                api_key=None,
            )
        msg = str(exc.value)
        assert "Bearer" in msg
        assert "SigV4" in msg or "IAM" in msg

    @pytest.mark.parametrize(
        "cred_error",
        [
            PartialCredentialsError(provider="env", cred_var="aws_secret_access_key"),
            ProfileNotFound(profile="missing-profile"),
        ],
    )
    def test_partial_credentials_raises_both_paths(self, monkeypatch, cred_error):
        from unittest.mock import MagicMock

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(side_effect=cred_error)
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        with pytest.raises(ValueError, match="Bedrock Mantle auth failed: no Bearer token and no usable") as exc:
            cfg.sign_request(
                headers={},
                optional_params={"aws_region_name": "us-east-2"},
                request_data={"input": "hi"},
                api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
                api_key=None,
            )
        msg = str(exc.value)
        assert "Bearer" in msg
        assert "SigV4" in msg or "IAM" in msg

    def test_sts_transport_error_is_not_masked_as_credentials(self, monkeypatch):
        # An AssumeRole / web-identity flow hits STS over the network, so a transient
        # connection error must surface as itself, not be rewritten into the
        # "no usable AWS credentials" message that would send the user to fix the
        # wrong thing.
        from unittest.mock import MagicMock

        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        monkeypatch.delenv("BEDROCK_MANTLE_API_KEY", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

        signer = BaseAWSLLM()
        signer.get_credentials = MagicMock(
            side_effect=ConnectTimeoutError(endpoint_url="https://sts.us-east-2.amazonaws.com")
        )
        cfg = BedrockMantleResponsesAPIConfig(aws_signer=signer)

        with pytest.raises(ConnectTimeoutError):
            cfg.sign_request(
                headers={},
                optional_params={
                    "aws_role_name": "arn:aws:iam::000000000000:role/test-role",
                    "aws_region_name": "us-east-2",
                },
                request_data={"input": "hi"},
                api_base="https://bedrock-mantle.us-east-2.api.aws/openai/v1/responses",
                api_key=None,
            )


class TestBedrockMantleResponsesPricing:
    @pytest.mark.parametrize(
        "model",
        ["openai.gpt-5.6-sol", "openai.gpt-5.6-terra", "openai.gpt-5.6-luna"],
    )
    def test_mantle_matches_in_region_converse_pricing(self, local_cost_map, model):
        """bedrock-mantle serves these models In-Region only, and the AWS model
        cards price In-Region and Geo CRIS identically -- so every cost field on
        the mantle key must equal the `us.` converse key. A price change applied
        to one namespace but not the other shows up here.
        """
        mantle = litellm.model_cost[f"bedrock_mantle/{model}"]
        converse = litellm.model_cost[f"us.{model}"]

        cost_fields = [k for k in converse if "cost" in k and k != "search_context_cost_per_query"]
        assert cost_fields, "expected cost fields on the converse entry"
        for field in cost_fields:
            assert mantle.get(field) == pytest.approx(converse[field]), (
                f"{model}: {field} is {mantle.get(field)} on bedrock_mantle "
                f"but {converse[field]} on us. (bedrock_converse)"
            )

    def test_models_registered(self, local_cost_map):
        assert "bedrock_mantle/openai.gpt-5.5" in litellm.bedrock_mantle_models
        assert "bedrock_mantle/openai.gpt-5.4" in litellm.bedrock_mantle_models


def _mantle_marked_part(
    litellm_params: GenericLiteLLMParams, marker: object, model: str = "openai.gpt-6.1-sol"
) -> object:
    body: Final = BedrockMantleResponsesAPIConfig().transform_responses_api_request(
        model=model,
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Stable prefix", "prompt_cache_breakpoint": marker}],
            }
        ],
        response_api_optional_request_params={},
        litellm_params=litellm_params,
        headers={},
    )
    return body["input"][0]["content"][0]


@pytest.mark.parametrize(
    "marker, wire_part",
    [
        (
            {"mode": "explicit", "ttl": "30m"},
            {"type": "input_text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}},
        ),
        ({"mode": "implicit"}, {"type": "input_text", "text": "Stable prefix"}),
    ],
    ids=("ttl-dropped", "implicit-dropped"),
)
def test_mantle_drop_params_cuts_a_responses_breakpoint_down_to_its_mode(
    monkeypatch: pytest.MonkeyPatch, marker: dict[str, str], wire_part: dict[str, object]
) -> None:
    """Bedrock Mantle Responses answered 400 for a 30m breakpoint ttl and 200 for a bare explicit mode on 2026-10-29."""
    monkeypatch.setattr(litellm, "drop_params", False)
    assert _mantle_marked_part(GenericLiteLLMParams(drop_params=True), marker) == wire_part
    assert _mantle_marked_part(GenericLiteLLMParams(), marker) == {
        "type": "input_text",
        "text": "Stable prefix",
        "prompt_cache_breakpoint": marker,
    }


@pytest.mark.parametrize(
    "marker, wire_part",
    [
        ({"mode": "explicit", "ttl": "1h"}, {"type": "input_text", "text": "Stable prefix"}),
        ({"mode": "explicit", "ttl": "30m"}, {"type": "input_text", "text": "Stable prefix"}),
        (
            {"mode": "explicit"},
            {"type": "input_text", "text": "Stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}},
        ),
    ],
    ids=("1h-dropped", "30m-dropped", "explicit-kept"),
)
def test_mantle_drop_params_sends_an_unlisted_model_only_a_bare_explicit_breakpoint(
    monkeypatch: pytest.MonkeyPatch, marker: dict[str, str], wire_part: dict[str, object]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    assert (
        _mantle_marked_part(GenericLiteLLMParams(drop_params=True), marker, model="openai.not-in-the-cost-map")
        == wire_part
    )


_STORED_RESPONSE_ID: Final = "resp_stored"
_STORED_RESPONSE_CREDENTIALS: Final = Credentials("stored-response-access-id", "stored-response-signing-value")
_STORED_RESPONSE_OPERATIONS: Final = (
    ("get_responses", "GET", "", b""),
    ("delete_responses", "DELETE", "", b""),
    ("cancel_responses", "POST", "/cancel", b"{}"),
)
_STORED_RESPONSE_MODEL_ROUTES: Final = (
    ("openai.gpt-5.4", "https://bedrock-mantle.eu-west-3.api.aws/openai/v1/responses"),
    ("openai.gpt-oss-120b", "https://bedrock-mantle.eu-west-3.api.aws/v1/responses"),
    ("bedrock_mantle/openai.gpt-5.4", "https://bedrock-mantle.eu-west-3.api.aws/openai/v1/responses"),
)


def _stored_response_sigv4_signature_of(request: httpx.Request) -> str:
    signed_header_names: Final = request.headers["authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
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
    def no_ambient_mantle_auth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("BEDROCK_MANTLE_API_KEY", "AWS_BEARER_TOKEN_BEDROCK", "BEDROCK_MANTLE_API_BASE"):
            monkeypatch.delenv(name, raising=False)

    @staticmethod
    async def _dispatched_request(operation: str, model: str, is_async: bool, api_key: str | None) -> httpx.Request:
        seen: Final[list[httpx.Request]] = []

        def reply(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(
                200,
                json={"id": _STORED_RESPONSE_ID, "object": "response", "created_at": 1, "deleted": True, "output": []},
                request=request,
            )

        transport: Final = httpx.MockTransport(reply)
        call_kwargs: Final = {
            "response_id": _STORED_RESPONSE_ID,
            "custom_llm_provider": "bedrock_mantle",
            "model": model,
            "aws_region_name": "eu-west-3",
            "aws_access_key_id": _STORED_RESPONSE_CREDENTIALS.access_key,
            "aws_secret_access_key": _STORED_RESPONSE_CREDENTIALS.secret_key,
            "api_key": api_key,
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
    @pytest.mark.parametrize(("model", "responses_url"), _STORED_RESPONSE_MODEL_ROUTES)
    @pytest.mark.parametrize(("operation", "method", "suffix", "body"), _STORED_RESPONSE_OPERATIONS)
    async def test_sigv4_request_reaches_the_models_mantle_route_with_a_valid_signature(
        self, operation: str, method: str, suffix: str, body: bytes, model: str, responses_url: str, is_async: bool
    ):
        request: Final = await self._dispatched_request(operation, model, is_async, api_key=None)

        assert (request.method, str(request.url), request.content) == (
            method,
            f"{responses_url}/{_STORED_RESPONSE_ID}{suffix}",
            body,
        )
        assert request.headers["authorization"].endswith(f"Signature={_stored_response_sigv4_signature_of(request)}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize(("operation", "method", "suffix", "body"), _STORED_RESPONSE_OPERATIONS)
    async def test_bearer_request_reaches_mantle_unsigned(
        self, operation: str, method: str, suffix: str, body: bytes, is_async: bool
    ):
        api_key: Final = "mantle-api-key-for-stored-responses"
        model, responses_url = _STORED_RESPONSE_MODEL_ROUTES[0]

        request: Final = await self._dispatched_request(operation, model, is_async, api_key=api_key)

        assert (request.method, str(request.url), request.content) == (
            method,
            f"{responses_url}/{_STORED_RESPONSE_ID}{suffix}",
            body,
        )
        assert request.headers["authorization"] == " ".join(("Bearer", api_key))
        assert "x-amz-date" not in request.headers
