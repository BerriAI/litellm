from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

if TYPE_CHECKING:
    from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig


class TestSAPTransformationIntegration:
    """Integration tests for SAP transformation."""

    @pytest.fixture
    def mock_config(self):
        from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig

        config = GenAIHubOrchestrationConfig()
        config.token_creator = lambda: "Bearer TEST_TOKEN"
        config._base_url = "https://api.test-sap.com"
        config._resource_group = "test-group"

        return config

    def test_parameter_classification_in_transform_request(self, mock_config):
        """Test parameter classification within the actual transform_request method."""

        model = "gpt-4o"
        messages = [{"role": "user", "content": "Hello"}]

        optional_params = {
            "temperature": 0.7,
            "max_tokens": 100,
            "deployment_url": "https://custom.sap.com/deployment/123",
            "model_version": "v1.5",
            "tools": [{"type": "function", "function": {"name": "calculator"}}],
            "frequency_penalty": 0.1,
        }

        result = mock_config.transform_request(model, messages, optional_params, {}, {})

        model_params = result["config"]["modules"]["prompt_templating"]["model"][
            "params"
        ]

        assert "temperature" in model_params
        assert "frequency_penalty" in model_params
        assert "deployment_url" not in model_params
        assert "model_version" not in model_params
        assert "tools" not in model_params

        model_version = result["config"]["modules"]["prompt_templating"]["model"][
            "version"
        ]
        assert model_version == "v1.5"

        prompt = result["config"]["modules"]["prompt_templating"]["prompt"]
        if "tools" in prompt:
            assert isinstance(prompt["tools"], list)
            for tool in prompt["tools"]:
                assert (
                    tool["function"]["parameters"]["type"] == "object"
                ), "SAP API requires parameters.type == 'object'"
                assert "properties" in tool["function"]["parameters"]

    def test_transform_request_parameter_handling_robustness(self, mock_config):
        """Test transform_request method handles various parameter combinations correctly."""

        model = "gpt-4o"
        messages = [{"role": "user", "content": "Hello"}]

        test_cases = [
            # Case 1: Basic parameters only
            {
                "params": {"temperature": 0.7, "max_tokens": 100},
                "expected_in_model": {"temperature", "max_tokens"},
                "expected_excluded": set(),
            },
            # Case 2: Parameters with auth/infrastructure components
            {
                "params": {
                    "temperature": 0.8,
                    "deployment_url": "https://api.sap.com/deployments/test",
                    "max_tokens": 150,
                },
                "expected_in_model": {"temperature", "max_tokens"},
                "expected_excluded": {"deployment_url"},
            },
            # Case 3: Parameters with framework components
            {
                "params": {
                    "temperature": 0.6,
                    "model_version": "v2.0",
                    "tools": [{"function": {"name": "test"}}],
                    "frequency_penalty": 0.1,
                },
                "expected_in_model": {"temperature", "frequency_penalty"},
                "expected_excluded": {"model_version", "tools"},
            },
        ]

        for i, test_case in enumerate(test_cases):
            filtered_params = {
                k: v
                for k, v in test_case["params"].items()
                if k not in {"tools", "model_version", "deployment_url"}
            }

            for expected_param in test_case["expected_in_model"]:
                assert (
                    expected_param in filtered_params
                ), f"Case {i + 1}: {expected_param} should be in model params"

            for excluded_param in test_case["expected_excluded"]:
                assert (
                    excluded_param not in filtered_params
                ), f"Case {i + 1}: {excluded_param} should be excluded from model params"

            result = mock_config.transform_request(
                model, messages, test_case["params"], {}, {}
            )
            if result and "config" in result:
                model_params = result["config"]["modules"]["prompt_templating"][
                    "model"
                ]["params"]

                for excluded_param in test_case["expected_excluded"]:
                    assert (
                        excluded_param not in model_params
                    ), f"Case {i + 1}: {excluded_param} should not be in actual model params"

    def test_config_transform_with_response_format_json_object(self, mock_config):
        expected_dict = {
            "config": {
                "modules": {
                    "prompt_templating": {
                        "prompt": {
                            "template": [
                                {
                                    "role": "user",
                                    "content": "First man on the moon, answer in json",
                                }
                            ],
                            "response_format": {"type": "json_object"},
                        },
                        "model": {"name": "gpt-4o", "params": {}, "version": "latest"},
                    }
                },
            }
        }
        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": "First man on the moon, answer in json"}
            ],
            optional_params={
                "response_format": {"type": "json_object"},
                "deployment_url": "shouldn't be in results",
            },
            litellm_params={},
            headers={},
        )
        assert config == expected_dict

    def test_config_transform_with_response_format_json_schema(self, mock_config):

        expected_response_format = {
            "type": "json_schema",
            "json_schema": {
                "description": "Schema for person information",
                "name": "person_info",
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "The person's full name",
                        },
                        "age": {
                            "type": "integer",
                            "description": "The person's age in years",
                        },
                        "occupation": {
                            "type": "string",
                            "description": "The person's job title",
                        },
                    },
                    "required": ["name", "age", "occupation"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        }

        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": "First man on the moon, answer in json"}
            ],
            optional_params={
                "response_format": expected_response_format,
                "deployment_url": "shouldn't be in results",
            },
            litellm_params={},
            headers={},
        )
        assert (
            config["config"]["modules"]["prompt_templating"]["prompt"][
                "response_format"
            ]
            == expected_response_format
        )
        assert (
            len(config["config"]["modules"]["prompt_templating"]["model"]["params"])
            == 0
        )

    def test_config_transform_with_stream(self, mock_config):
        expected_dict = {
            "config": {
                "modules": {
                    "prompt_templating": {
                        "prompt": {
                            "template": [
                                {"role": "user", "content": "Hello, how are you?"}
                            ]
                        },
                        "model": {
                            "name": "anthropic--claude-4-sonnet",
                            "params": {},
                            "version": "latest",
                        },
                    }
                },
                "stream": {"chunk_size": 10},
            }
        }
        config = mock_config.transform_request(
            model="anthropic--claude-4-sonnet",
            messages=[{"content": "Hello, how are you?", "role": "user"}],
            optional_params={
                "stream": True,
                "stream_options": {"chunk_size": 10},
                "model_version": "latest",
                "deployment_url": "shouldn't be in results",
            },
            litellm_params={},
            headers={},
        )

        assert config == expected_dict

    def test_sap_placeholder_defaults(self, mock_config):
        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello. Answer {{ ?user_query }}"}],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "placeholder_defaults": {"user_query": "default value"},
            },
            litellm_params={},
            headers={},
        )

        assert config["config"]["modules"]["prompt_templating"]["prompt"][
            "defaults"
        ] == {"user_query": "default value"}
        assert config["config"]["modules"]["prompt_templating"]["model"]["params"] == {}

    def test_sap_placeholder_values(self, mock_config):
        placeholder_values = {"user_query": "Some text"}
        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello. Answer {{ ?user_query }}"}],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "placeholder_values": placeholder_values,
            },
            litellm_params={},
            headers={},
        )

        assert config["placeholder_values"] == placeholder_values
        assert config["config"]["modules"]["prompt_templating"]["model"]["params"] == {}

    def test_sap_grounding(self, mock_config):
        grounding_config = {
            "type": "document_grounding_service",
            "config": {
                "filters": [
                    {
                        "id": "s3-docs",
                        "data_repository_type": "vector",
                        "search_config": {"max_chunk_count": 2},
                        "data_repositories": ["123456890-test"],
                    }
                ],
                "placeholders": {
                    "input": ["user_query"],
                    "output": "grounding_response",
                },
                "metadata_params": [
                    "source",
                    "webUrl",
                    "title",
                    "mimeType",
                    "fileSuffix",
                ],
            },
        }
        placeholder_values = {"user_query": "Some text"}
        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": "Hello. Answer {{ ?user_query }} using context: {{ ?grounding_response }}",
                }
            ],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "grounding": grounding_config,
                "placeholder_values": placeholder_values,
            },
            litellm_params={},
            headers={},
        )
        assert config["placeholder_values"] == placeholder_values
        modules = config["config"]["modules"]
        assert modules["grounding"]["type"] == "document_grounding_service"
        assert (
            modules["grounding"]["config"]["placeholders"]["output"]
            == "grounding_response"
        )
        assert (
            modules["grounding"]["config"]["filters"][0]["data_repository_type"]
            == "vector"
        )
        assert modules["prompt_templating"]["model"]["params"] == {}

    def test_grounding_search_config_rejects_both_count_fields(self, mock_config):
        with pytest.raises(ValidationError):
            mock_config.transform_request(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                optional_params={
                    "grounding": {
                        "type": "document_grounding_service",
                        "config": {
                            "filters": [
                                {
                                    "data_repository_type": "vector",
                                    "search_config": {
                                        "max_chunk_count": 2,
                                        "max_document_count": 5,
                                    },
                                }
                            ],
                            "placeholders": {"input": ["q"], "output": "r"},
                        },
                    }
                },
                litellm_params={},
                headers={},
            )

    def test_sap_filtering(self, mock_config):
        filtering_config_azure = {
            "input": {
                "filters": [
                    {
                        "type": "azure_content_safety",
                        "config": {
                            "hate": 0,
                            "sexual": 0,
                            "violence": 0,
                            "self_harm": 0,
                        },
                    }
                ]
            },
            "output": {
                "filters": [
                    {
                        "type": "azure_content_safety",
                        "config": {
                            "hate": 0,
                            "sexual": 0,
                            "violence": 0,
                            "self_harm": 0,
                        },
                    }
                ]
            },
        }
        filtering_config_llama = {
            "input": {
                "filters": [
                    {
                        "type": "llama_guard_3_8b",
                        "config": {"hate": True, "elections": True},
                    }
                ]
            },
            "output": {
                "filters": [
                    {
                        "type": "llama_guard_3_8b",
                        "config": {"hate": True, "elections": True},
                    }
                ]
            },
        }
        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello."}],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "filtering": filtering_config_azure,
            },
            litellm_params={},
            headers={},
        )
        assert config["config"]["modules"]["filtering"] == filtering_config_azure
        assert config["config"]["modules"]["prompt_templating"]["model"]["params"] == {}

        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello."}],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "filtering": filtering_config_llama,
            },
            litellm_params={},
            headers={},
        )
        assert config["config"]["modules"]["filtering"] == filtering_config_llama
        assert config["config"]["modules"]["prompt_templating"]["model"]["params"] == {}

    def test_filtering_config_requires_at_least_one_property(self, mock_config):
        with pytest.raises(ValidationError) as exc_info:
            mock_config.transform_request(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                optional_params={"filtering": {}},
                litellm_params={},
                headers={},
            )

        assert (
            "For using SAP Filtering Module you must provide at least one property"
            in str(exc_info.value)
        )

    def test_sap_masking(self, mock_config):
        masking_config = {
            "providers": [
                {
                    "type": "sap_data_privacy_integration",
                    "method": "anonymization",
                    "entities": [
                        {"type": "profile-address"},
                        {"type": "profile-email"},
                        {"type": "profile-phone"},
                        {"type": "profile-person"},
                        {"type": "profile-location"},
                    ],
                }
            ]
        }

        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello."}],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "masking": masking_config,
            },
            litellm_params={},
            headers={},
        )
        assert config["config"]["modules"]["masking"] == masking_config
        assert config["config"]["modules"]["prompt_templating"]["model"]["params"] == {}

    def test_masking_config_requires_exactly_one_provider_list(self, mock_config):
        masking_config = {
            "providers": [
                {
                    "type": "sap_data_privacy_integration",
                    "method": "anonymization",
                    "entities": [
                        {"type": "profile-address"},
                        {"type": "profile-email"},
                        {"type": "profile-phone"},
                        {"type": "profile-person"},
                        {"type": "profile-location"},
                    ],
                }
            ],
            "masking_providers": [
                {
                    "type": "sap_data_privacy_integration",
                    "method": "anonymization",
                    "entities": [{"type": "profile-address"}],
                }
            ],
        }
        with pytest.raises(ValidationError) as exc_info:
            mock_config.transform_request(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                optional_params={"masking": masking_config},
                litellm_params={},
                headers={},
            )

        assert "must set exactly one of: 'providers' or 'masking_providers'" in str(
            exc_info.value
        )

    def test_masking_providers_deprecated_emits_warning(self, mock_config):
        masking_config = {
            "masking_providers": [
                {
                    "type": "sap_data_privacy_integration",
                    "method": "anonymization",
                    "entities": [{"type": "profile-address"}],
                }
            ]
        }
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mock_config.transform_request(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hi"}],
                optional_params={"masking": masking_config},
                litellm_params={},
                headers={},
            )
        assert any(
            issubclass(warning.category, DeprecationWarning)
            and "masking_providers" in str(warning.message)
            for warning in w
        ), "Expected DeprecationWarning for 'masking_providers'"

    def test_sap_translation(self, mock_config):
        translation_config = {
            "input": {
                "type": "sap_document_translation",
                "config": {"source_language": "en-US", "target_language": "de-DE"},
            },
            "output": {
                "type": "sap_document_translation",
                "config": {"source_language": "de-DE", "target_language": "fr-FR"},
            },
        }

        config = mock_config.transform_request(
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello."}],
            optional_params={
                "deployment_url": "shouldn't be in results",
                "translation": translation_config,
            },
            litellm_params={},
            headers={},
        )
        assert config["config"]["modules"]["translation"] == translation_config
        assert config["config"]["modules"]["prompt_templating"]["model"]["params"] == {}

    def test_translation_config_requires_at_least_one_property(self, mock_config):
        with pytest.raises(ValidationError) as exc_info:
            mock_config.transform_request(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                optional_params={"translation": {}},
                litellm_params={},
                headers={},
            )

        assert (
            "TranslationModuleConfig requires at least one of 'input' or 'output'"
            in str(exc_info.value)
        )

    def test_sap_multiple_modules(self, mock_config):
        translation_config = {
            "input": {
                "type": "sap_document_translation",
                "config": {"source_language": "en-US", "target_language": "de-DE"},
            },
            "output": {
                "type": "sap_document_translation",
                "config": {"source_language": "de-DE", "target_language": "fr-FR"},
            },
        }
        for model in ["sap/gpt-5", "gpt-5"]:
            config = mock_config.transform_request(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello."}],
                optional_params={
                    "deployment_url": "shouldn't be in results",
                    "fallback_sap_modules": [
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": "Hello world!"}],
                            "translation": translation_config,
                        }
                    ],
                },
                litellm_params={},
                headers={},
            )
            assert "translation" not in config["config"]["modules"][0]
            translation = config["config"]["modules"][1]["translation"]
            assert translation["input"]["config"]["source_language"] == "en-US"
            assert translation["input"]["config"]["target_language"] == "de-DE"
            assert translation["output"]["config"]["target_language"] == "fr-FR"

            assert (
                config["config"]["modules"][1]["prompt_templating"]["model"]["name"]
                == "gpt-5"
            )
            assert (
                config["config"]["modules"][0]["prompt_templating"]["model"]["name"]
                == "gpt-4o"
            )
            assert (
                config["config"]["modules"][0]["prompt_templating"]["model"]["params"]
                == {}
            )
            assert (
                config["config"]["modules"][1]["prompt_templating"]["prompt"][
                    "template"
                ][0]["content"]
                == "Hello world!"
            )
            assert (
                config["config"]["modules"][0]["prompt_templating"]["prompt"][
                    "template"
                ][0]["content"]
                == "Hello."
            )
            assert (
                config["config"]["modules"][1]["translation"]["input"]["type"]
                == "sap_document_translation"
            )


class TestDeploymentUrlResolution:
    """get_complete_url must skip discovery when an override is given, and
    deployment_url must fail gracefully, not with a bare IndexError, when
    discovery finds nothing."""

    @pytest.fixture
    def mock_config(self) -> GenAIHubOrchestrationConfig:
        from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig

        config: Final = GenAIHubOrchestrationConfig()
        config.token_creator = lambda: "Bearer TEST_TOKEN"
        config._base_url = "https://api.test-sap.com"
        config._resource_group = "test-group"

        return config

    @staticmethod
    def _mock_client(*names: str) -> MagicMock:
        resources: Final[tuple[Mapping[str, str], ...]] = tuple(
            {
                "scenarioId": "orchestration",
                "configurationId": f"cfg-{n}",
                "deploymentUrl": f"https://deploy-{n}.sap.com",
                "createdAt": f"2024-01-{i + 1:02d}T00:00:00Z",
            }
            for i, n in enumerate(names)
        )
        configs: Final[Mapping[str, Mapping[str, str]]] = {
            f"cfg-{n}": {"executableId": "orchestration", "name": n} for n in names
        }

        def fake_get(url: str, headers: Mapping[str, str] | None = None) -> MagicMock:
            resp: Final = MagicMock()
            if "/lm/deployments" in url:
                resp.json.return_value = {"resources": resources}
            else:
                cfg_id: Final = url.split("/")[-1]
                resp.json.return_value = configs.get(cfg_id, {})
            return resp

        client: Final = MagicMock()
        client.get.side_effect = fake_get
        return client

    def test_optional_param_skips_discovery(
        self, mock_config: GenAIHubOrchestrationConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        explicit: Final[str] = "https://custom.sap.com/deployments/abc"
        mock_client: Final = MagicMock()
        monkeypatch.setattr("litellm.module_level_client", mock_client)

        url: Final = mock_config.get_complete_url(None, None, "gpt-4o", {"deployment_url": explicit}, {})

        assert url == f"{explicit}/v2/completion"
        assert not mock_client.get.called

    def test_optional_param_strips_trailing_slash(
        self, mock_config: GenAIHubOrchestrationConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("litellm.module_level_client", MagicMock())

        url: Final = mock_config.get_complete_url(
            None, None, "gpt-4o", {"deployment_url": "https://custom.sap.com/deployments/abc/"}, {}
        )

        assert url == "https://custom.sap.com/deployments/abc/v2/completion"

    def test_env_var_skips_discovery(
        self, mock_config: GenAIHubOrchestrationConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_url: Final[str] = "https://env.sap.com/deployments/env"
        mock_client: Final = MagicMock()
        monkeypatch.setattr("litellm.module_level_client", mock_client)
        monkeypatch.setenv("AICORE_ORCHESTRATION_DEPLOYMENT_URL", env_url)

        url: Final = mock_config.get_complete_url(None, None, "gpt-4o", {}, {})

        assert url == f"{env_url}/v2/completion"
        assert not mock_client.get.called

    def test_no_deployments_raises_orchestration_error(
        self, mock_config: GenAIHubOrchestrationConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.llms.sap.chat.handler import GenAIHubOrchestrationError

        monkeypatch.setattr("litellm.module_level_client", self._mock_client())
        monkeypatch.setenv("AICORE_ORCHESTRATION_DEPLOYMENT_URL", "")

        with pytest.raises(GenAIHubOrchestrationError, match="No orchestration deployment found"):
            mock_config.get_complete_url(None, None, "gpt-4o", {}, {})

    def test_discovery_picks_newest_of_multiple_and_warns(
        self,
        mock_config: GenAIHubOrchestrationConfig,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setattr("litellm.module_level_client", self._mock_client("older", "newer"))
        monkeypatch.setenv("AICORE_ORCHESTRATION_DEPLOYMENT_URL", "")

        with caplog.at_level("WARNING"):
            url: Final = mock_config.get_complete_url(None, None, "gpt-4o", {}, {})

        assert url == "https://deploy-newer.sap.com/v2/completion"
        assert any(
            "2 orchestration deployments found" in record.getMessage()
            and "deploy-older.sap.com" in record.getMessage()
            for record in caplog.records
        )


class TestCacheControl:
    """Unit tests for cache_control preservation on message content parts."""

    def _transform(self, model: str, messages: list) -> dict:
        from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig

        cfg = GenAIHubOrchestrationConfig()
        return cfg.transform_request(
            model=model,
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )

    def _template(self, body: dict) -> list:
        return body["config"]["modules"]["prompt_templating"]["prompt"]["template"]

    def test_cache_control_preserved_on_text_content(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Hello",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        content = template[0]["content"]
        assert isinstance(content, list)
        assert content[0].get("cache_control") == {"type": "ephemeral"}

    def test_plain_text_content_unaffected(self):
        messages = [{"role": "user", "content": "Hello"}]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        assert template[0]["content"] == "Hello"

    def test_cache_control_preserved_on_multiple_parts(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part A", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Part B"},
                ],
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        content = self._template(body)[0]["content"]
        assert content[0].get("cache_control") == {"type": "ephemeral"}
        assert "cache_control" not in content[1]

    def test_cache_control_preserved_on_system_message(self):
        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a helpful assistant.",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "user", "content": "Hello"},
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        system_content = template[0]["content"]
        assert isinstance(system_content, list)
        assert system_content[0].get("cache_control") == {"type": "ephemeral"}

    def test_system_message_without_cache_control_stays_string(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        assert isinstance(template[0]["content"], str)

    def test_cache_control_preserved_on_tool_definition(self):
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
            "cache_control": {"type": "ephemeral"},
        }
        messages = [{"role": "user", "content": "Hi"}]
        from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig

        cfg = GenAIHubOrchestrationConfig()
        body = cfg.transform_request(
            model="anthropic--claude-3-5-sonnet",
            messages=messages,
            optional_params={"tools": [tool]},
            litellm_params={},
            headers={},
        )
        tools = body["config"]["modules"]["prompt_templating"]["prompt"]["tools"]
        assert tools[0].get("cache_control") == {"type": "ephemeral"}

    def test_tool_without_cache_control_omits_field(self):
        tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        messages = [{"role": "user", "content": "Hi"}]
        from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig

        cfg = GenAIHubOrchestrationConfig()
        body = cfg.transform_request(
            model="anthropic--claude-3-5-sonnet",
            messages=messages,
            optional_params={"tools": [tool]},
            litellm_params={},
            headers={},
        )
        tools = body["config"]["modules"]["prompt_templating"]["prompt"]["tools"]
        assert "cache_control" not in tools[0]

    def test_message_level_cache_control_folded_onto_string_content(self):
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant.",
                "cache_control": {"type": "ephemeral"},
            },
            {"role": "user", "content": "Hello"},
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        system_content = template[0]["content"]
        assert isinstance(system_content, list), "string content should have been promoted to a list"
        assert system_content[0]["text"] == "You are a helpful assistant."
        assert system_content[0].get("cache_control") == {"type": "ephemeral"}

    def test_null_cache_control_on_content_block_is_omitted(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello", "cache_control": None},
                ],
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        content = self._template(body)[0]["content"]
        assert isinstance(content, list)
        assert "cache_control" not in content[0]

    def test_message_level_cache_control_folded_on_user_message(self):
        messages = [
            {
                "role": "user",
                "content": "What is the weather today?",
                "cache_control": {"type": "ephemeral"},
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        content = self._template(body)[0]["content"]
        assert isinstance(content, list), "string content should have been promoted to a list"
        assert content[0]["text"] == "What is the weather today?"
        assert content[0].get("cache_control") == {"type": "ephemeral"}

    def test_cache_control_ttl_omitted_when_absent(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}},
                ],
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        cc = self._template(body)[0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral"}
        assert "ttl" not in cc

    def test_cache_control_ttl_preserved_when_set(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral", "ttl": "5m"}},
                ],
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        cc = self._template(body)[0]["content"][0]["cache_control"]
        assert cc == {"type": "ephemeral", "ttl": "5m"}

    def test_message_level_cache_control_folded_on_assistant_message(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Hello! How can I help?",
                "cache_control": {"type": "ephemeral"},
            },
            {"role": "user", "content": "Continue"},
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        assistant_content = template[1]["content"]
        assert isinstance(assistant_content, list), "string content should have been promoted to a list"
        assert assistant_content[0]["text"] == "Hello! How can I help?"
        assert assistant_content[0].get("cache_control") == {"type": "ephemeral"}

    def test_message_level_cache_control_folded_on_tool_message(self):
        messages = [
            {"role": "user", "content": "What is the weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "Sunny, 22C",
                "cache_control": {"type": "ephemeral"},
            },
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        template = self._template(body)
        tool_content = template[2]["content"]
        assert isinstance(tool_content, list), "string content should have been promoted to a list"
        assert tool_content[0]["text"] == "Sunny, 22C"
        assert tool_content[0].get("cache_control") == {"type": "ephemeral"}

    def test_message_level_cache_control_folded_onto_last_list_element(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part A"},
                    {"type": "text", "text": "Part B"},
                ],
                "cache_control": {"type": "ephemeral"},
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        content = self._template(body)[0]["content"]
        assert "cache_control" not in content[0]
        assert content[1].get("cache_control") == {"type": "ephemeral"}

    def test_pdf_file_part_reaches_sap_as_an_image_url_data_url(self) -> None:
        pdf_data_url: Final = "data:application/pdf;base64,JVBERi0xLjQK"
        messages: Final = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize this."},
                    {"type": "file", "file": {"filename": "report.pdf", "file_data": pdf_data_url}},
                ],
            }
        ]
        body: Final = self._transform("anthropic--claude-3-5-sonnet", messages)
        content: Final = self._template(body)[0]["content"]
        assert content[1]["type"] == "image_url"
        assert content[1]["image_url"]["url"] == pdf_data_url

    def test_message_level_cache_control_folded_onto_trailing_image_block(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc="}},
                ],
                "cache_control": {"type": "ephemeral"},
            }
        ]
        body = self._transform("anthropic--claude-3-5-sonnet", messages)
        content = self._template(body)[0]["content"]
        assert "cache_control" not in content[0]
        assert content[1].get("cache_control") == {"type": "ephemeral"}


class TestNormalizeReasoningContent:
    """Unit tests for normalize_reasoning_blocks."""

    from litellm.llms.sap.chat.reasoning import normalize_reasoning_blocks

    _normalize_reasoning_blocks = staticmethod(normalize_reasoning_blocks)

    def test_list_reasoning_content_mapped_to_thinking_blocks(self):
        """List-shaped reasoning_content is converted to thinking_blocks."""
        raw: Final = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "Latin.",
                    "reasoning_content": [
                        {"content": "Romans spoke Latin.", "signature": "sig1"},
                        {"content": "That is well known.", "signature": "sig2"},
                    ],
                }
            }]
        }
        out: Final = self._normalize_reasoning_blocks(raw, "message")
        msg: Final = out["choices"][0]["message"]
        assert msg["thinking_blocks"] == [
            {"type": "thinking", "thinking": "Romans spoke Latin.", "signature": "sig1"},
            {"type": "thinking", "thinking": "That is well known.", "signature": "sig2"},
        ]
        assert msg["reasoning_content"] == "Romans spoke Latin.\nThat is well known."

    def test_no_reasoning_content_unchanged(self):
        """A message without reasoning_content is not modified."""
        raw: Final = {"choices": [{"message": {"role": "assistant", "content": "Hi."}}]}
        out: Final = self._normalize_reasoning_blocks(raw, "message")
        assert out == raw

    def test_empty_list_reasoning_content_sets_none(self):
        """An empty list produces None for reasoning_content and empty thinking_blocks."""
        raw: Final = {"choices": [{"message": {"reasoning_content": []}}]}
        out: Final = self._normalize_reasoning_blocks(raw, "message")
        msg: Final = out["choices"][0]["message"]
        assert msg["thinking_blocks"] == []
        assert msg["reasoning_content"] is None

    def test_multiple_choices_all_normalized(self):
        """All choices in the response are normalized."""
        raw: Final = {
            "choices": [
                {"message": {"reasoning_content": [{"content": "thought A", "signature": None}]}},
                {"message": {"reasoning_content": [{"content": "thought B", "signature": "s"}]}},
            ]
        }
        out: Final = self._normalize_reasoning_blocks(raw, "message")
        assert out["choices"][0]["message"]["reasoning_content"] == "thought A"
        assert out["choices"][1]["message"]["reasoning_content"] == "thought B"


    def test_null_content_block_keeps_its_signature(self):
        raw: Final = {
            "choices": [
                {
                    "message": {
                        "reasoning_content": [
                            {"content": None, "signature": "s"},
                            {"signature": "t"},
                            {"content": None, "signature": None},
                        ],
                    }
                }
            ]
        }
        out: Final = self._normalize_reasoning_blocks(raw, "message")
        result: Final = out["choices"][0]["message"]
        assert result["thinking_blocks"] == [
            {"type": "thinking", "thinking": "", "signature": "s"},
            {"type": "thinking", "thinking": "", "signature": "t"},
        ]
        assert result["reasoning_content"] is None

    def test_transform_response_normalizes_list_reasoning_content(self):
        """Production path: transform_response must produce a ModelResponse
        with thinking_blocks populated when the raw payload carries a
        list-shaped reasoning_content.
        """
        import json
        from unittest.mock import MagicMock

        from litellm.llms.sap.chat.transformation import GenAIHubOrchestrationConfig
        from litellm.types.utils import ModelResponse

        config: Final = GenAIHubOrchestrationConfig()

        final_result: Final = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gemini-test",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "The answer is 42.",
                    "reasoning_content": [
                        {"content": "Let me think.", "signature": "sig1"},
                        {"content": "Yes, 42.", "signature": "sig2"},
                    ],
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

        raw_response: Final = MagicMock()
        raw_response.text = json.dumps({"final_result": final_result})
        raw_response.json.return_value = {"final_result": final_result}

        response: Final = config.transform_response(
            model="gemini-test",
            raw_response=raw_response,
            model_response=ModelResponse(id="chatcmpl-test", model="gemini-test"),
            logging_obj=MagicMock(),
            api_key="test",
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

        choice: Final = response.choices[0]
        assert hasattr(choice.message, "thinking_blocks"), "thinking_blocks missing from message"
        assert choice.message.thinking_blocks == [
            {"type": "thinking", "thinking": "Let me think.", "signature": "sig1"},
            {"type": "thinking", "thinking": "Yes, 42.", "signature": "sig2"},
        ]
        assert choice.message.reasoning_content == "Let me think.\nYes, 42."


class TestNormalizeChoice:
    """Unit tests for normalize_choice (message and delta shapes)."""

    from litellm.llms.sap.chat.reasoning import _normalize_choice as normalize_choice
    from litellm.llms.sap.chat.reasoning import normalize_reasoning_blocks

    _normalize_choice = staticmethod(normalize_choice)
    _normalize_reasoning_blocks = staticmethod(normalize_reasoning_blocks)

    def test_message_list_reasoning_content_normalized(self):
        choice: Final = {
            "index": 0,
            "message": {"role": "assistant", "content": "hi", "reasoning_content": [{"content": "thought", "signature": "s1"}]},
            "finish_reason": "stop",
        }
        result: Final = self._normalize_choice(choice, "message")
        msg: Final = result["message"]
        assert msg["reasoning_content"] == "thought"
        assert msg["thinking_blocks"] == [{"type": "thinking", "thinking": "thought", "signature": "s1"}]

    def test_delta_list_reasoning_content_normalized(self):
        choice: Final = {
            "index": 0,
            "delta": {"role": "assistant", "reasoning_content": [{"content": "delta thought", "signature": None}]},
            "finish_reason": None,
        }
        result: Final = self._normalize_choice(choice, "delta")
        delta: Final = result["delta"]
        assert delta["reasoning_content"] == "delta thought"
        assert delta["thinking_blocks"][0]["thinking"] == "delta thought"

    def test_no_reasoning_content_unchanged(self):
        choice: Final = {"index": 0, "delta": {"content": "hello"}}
        assert self._normalize_choice(choice, "delta") == choice

    def test_normalize_reasoning_blocks_covers_delta_path(self):
        raw: Final = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "choices": [
                {"index": 0, "delta": {"reasoning_content": [{"content": "stream thought", "signature": "sig"}]}, "finish_reason": None}
            ],
        }
        result: Final = self._normalize_reasoning_blocks(raw, "delta")
        delta: Final = result["choices"][0]["delta"]
        assert delta["reasoning_content"] == "stream thought"
        assert delta["thinking_blocks"][0]["type"] == "thinking"


class TestMessagesToSapTemplateReasoningContent:
    """_messages_to_sap_template must forward reasoning_content on assistant turns."""

    def test_assistant_message_with_reasoning_content_is_preserved(self):
        from litellm.llms.sap.chat.transformation import _messages_to_sap_template

        messages: Final = [
            {"role": "user", "content": "What is 22?"},
            {
                "role": "assistant",
                "content": "4",
                "reasoning_content": [
                    {"content": "Simple arithmetic.", "signature": "sig1"}
                ],
            },
            {"role": "user", "content": "Are you sure?"},
        ]
        result: Final = _messages_to_sap_template(messages)
        assistant_msg: Final = result[1]
        assert assistant_msg["reasoning_content"] == (
            {"content": "Simple arithmetic.", "signature": "sig1"},
        )

    def test_litellm_normalized_assistant_message_round_trips_signature(self):
        """After a non-streaming SAP call, the ModelResponse has reasoning_content: str
        and thinking_blocks: list (LiteLLM native format). Replaying it as a history
        message must not raise and must preserve the signature.
        """
        from litellm.llms.sap.chat.transformation import _messages_to_sap_template

        signature: Final = "EtwHCkABGAIqQKNbQn0Uz=="
        messages: Final = [
            {"role": "user", "content": "Translate it."},
            {
                "role": "assistant",
                "content": "The text is Lorem Ipsum.",
                "reasoning_content": "Lorem ipsum is pseudo-Latin...",
                "thinking_blocks": [
                    {"type": "thinking", "thinking": "Lorem ipsum is pseudo-Latin...", "signature": signature}
                ],
            },
            {"role": "user", "content": "Summarise it."},
        ]

        result: Final = _messages_to_sap_template(messages)
        assistant: Final = next(m for m in result if m.get("role") == "assistant")

        reasoning: Final = assistant.get("reasoning_content")
        assert isinstance(reasoning, (list, tuple))
        assert any(block.get("signature") == signature for block in reasoning)

    def test_streamed_thought_signature_survives_assembly_and_replay(self):
        import time

        import litellm
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.llms.sap.chat.handler import SAPStreamIterator
        from litellm.llms.sap.chat.transformation import _messages_to_sap_template

        signature: Final = "EtwHCkABGAIqQKNbQn0Uz=="
        finish_chunk: Final = {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gemini-3.5-flash",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        lines: Final = [
            _stream_event(
                "final_result",
                {"role": "assistant", "reasoning_content": [{"content": "Lorem ipsum ", "signature": None}]},
            ),
            _stream_event(
                "final_result", {"reasoning_content": [{"content": "is pseudo-Latin.", "signature": signature}]}
            ),
            _stream_event("final_result", {"content": "The text is Lorem Ipsum."}),
            "data: " + json.dumps({"request_id": "r1", "final_result": finish_chunk}),
            "data: [DONE]",
        ]
        logging_obj: Final = Logging(
            model="gemini-3.5-flash",
            messages=[{"role": "user", "content": "Translate it."}],
            stream=True,
            call_type="completion",
            start_time=time.time(),
            litellm_call_id="call-1",
            function_id="function-1",
        )
        chunks: Final = list(
            CustomStreamWrapper(
                completion_stream=SAPStreamIterator(response=iter(lines)),
                model="gemini-3.5-flash",
                custom_llm_provider="sap",
                logging_obj=logging_obj,
            )
        )
        assembled: Final = litellm.stream_chunk_builder(chunks).choices[0].message.model_dump(exclude_none=True)

        template: Final = _messages_to_sap_template(
            [
                {"role": "user", "content": "Translate it."},
                assembled,
                {"role": "user", "content": "Summarize it."},
            ]
        )

        assert template[1] == {
            "role": "assistant",
            "content": "The text is Lorem Ipsum.",
            "reasoning_content": ({"content": "Lorem ipsum is pseudo-Latin.", "signature": signature},),
        }


class TestAssistantMessageReasoningCoercion:
    """SAPAssistantMessage.model_validator coerces LiteLLM-native reasoning formats."""

    from litellm.llms.sap.chat.models import SAPAssistantMessage
    from litellm.llms.sap.chat.transformation import validate_dict

    _validate = staticmethod(validate_dict)
    _model = SAPAssistantMessage

    def test_thinking_blocks_rebuilt_into_sap_reasoning_content(self):
        result: Final = self._validate({
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": [{"type": "thinking", "thinking": "step one", "signature": "sig1"}],
            "reasoning_content": "step one",
        }, self._model)
        assert result["reasoning_content"] == ({"content": "step one", "signature": "sig1"},)
        assert "thinking_blocks" not in result

    def test_string_reasoning_content_is_dropped(self):
        result: Final = self._validate({
            "role": "assistant",
            "content": "hello",
            "reasoning_content": "some thought from another provider",
        }, self._model)
        assert "reasoning_content" not in result or result.get("reasoning_content") is None
        assert "thinking_blocks" not in result

    def test_assistant_without_reasoning_fields_validates(self):
        result: Final = self._validate({"role": "assistant", "content": "hi"}, self._model)
        assert result["role"] == "assistant"
        assert result.get("reasoning_content") is None

    def test_list_reasoning_content_passes_through(self):
        result: Final = self._validate({
            "role": "assistant",
            "content": "hi",
            "reasoning_content": [{"content": "thought", "signature": "s1"}],
        }, self._model)
        assert result["reasoning_content"] == ({"content": "thought", "signature": "s1"},)


def _stream_event(shape: str, delta: dict[str, object]) -> str:
    chunk: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gemini-3.5-flash",
        "choices": [{"index": 0, "delta": delta}],
    }
    events: Final = {
        "final_result": {"request_id": "r1", "final_result": chunk},
        "orchestration_result": {"request_id": "r1", "orchestration_result": chunk},
        "openai_chunk": chunk,
    }
    return "data: " + json.dumps(events[shape])


class TestStreamGeminiThoughtSignatures:
    @pytest.mark.parametrize("shape", ["final_result", "orchestration_result", "openai_chunk"])
    def test_list_shaped_reasoning_content_in_stream_delta(self, shape: str):
        from litellm.llms.sap.chat.handler import SAPStreamIterator

        lines: Final = [
            _stream_event(
                shape,
                {
                    "role": "assistant",
                    "content": "OPEN",
                    "reasoning_content": [
                        {"content": "Checking the ticket. ", "signature": "sig-one"},
                        {"content": "It is open.", "signature": "sig-two"},
                    ],
                },
            ),
            "data: [DONE]",
        ]

        chunks: Final = list(SAPStreamIterator(response=iter(lines)))

        assert len(chunks) == 1
        delta: Final = chunks[0].choices[0].delta
        assert delta.content == "OPEN"
        assert delta.reasoning_content == "Checking the ticket. \nIt is open."
        assert delta.thinking_blocks == [
            {"type": "thinking", "thinking": "Checking the ticket. ", "signature": "sig-one"},
            {"type": "thinking", "thinking": "It is open.", "signature": "sig-two"},
        ]

    def test_signature_only_block_in_stream_delta(self):
        from litellm.llms.sap.chat.handler import SAPStreamIterator

        lines: Final = [
            _stream_event(
                "final_result",
                {
                    "content": "OPEN",
                    "reasoning_content": [{"content": "", "signature": "CtMHAdHtim920NjKZTfLS9W/gDXBihg="}],
                },
            )
        ]

        delta: Final = next(SAPStreamIterator(response=iter(lines))).choices[0].delta

        assert delta.reasoning_content is None
        assert delta.thinking_blocks == [
            {"type": "thinking", "thinking": "", "signature": "CtMHAdHtim920NjKZTfLS9W/gDXBihg="}
        ]

    def test_string_reasoning_content_in_stream_delta_is_untouched(self):
        from litellm.llms.sap.chat.handler import SAPStreamIterator

        lines: Final = [_stream_event("final_result", {"content": "OPEN", "reasoning_content": "plain reasoning"})]

        delta: Final = next(SAPStreamIterator(response=iter(lines))).choices[0].delta

        assert delta.reasoning_content == "plain reasoning"
        assert getattr(delta, "thinking_blocks", None) is None

    def test_non_object_stream_line_is_skipped(self):
        from litellm.llms.sap.chat.handler import SAPStreamIterator

        lines: Final = ["data: [1, 2]", _stream_event("final_result", {"content": "OPEN"})]

        chunks: Final = list(SAPStreamIterator(response=iter(lines)))

        assert [chunk.choices[0].delta.content for chunk in chunks] == ["OPEN"]

    @pytest.mark.asyncio
    async def test_list_shaped_reasoning_content_in_async_stream_delta(self):
        from litellm.llms.sap.chat.handler import AsyncSAPStreamIterator

        async def lines():
            yield _stream_event(
                "final_result",
                {"content": "OPEN", "reasoning_content": [{"content": "It is open.", "signature": "sig-one"}]},
            )

        chunks: Final = [chunk async for chunk in AsyncSAPStreamIterator(response=lines())]

        delta: Final = chunks[0].choices[0].delta
        assert delta.reasoning_content == "It is open."
        assert delta.thinking_blocks == [{"type": "thinking", "thinking": "It is open.", "signature": "sig-one"}]

    @pytest.mark.parametrize(
        "result",
        [
            None,
            {"choices": None},
            {"choices": ["not a choice"]},
            {"choices": [{"index": 0}]},
            {"choices": [{"delta": "not a delta"}]},
        ],
    )
    def test_results_without_reasoning_blocks_pass_through(self, result: object):
        from litellm.llms.sap.chat.reasoning import normalize_reasoning_blocks

        assert normalize_reasoning_blocks(result, "delta") == result
