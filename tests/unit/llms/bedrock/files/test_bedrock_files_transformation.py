"""
Test bedrock files transformation functionality
"""

import json
import logging
import os
from collections.abc import Mapping
from contextlib import AsyncExitStack, closing
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Final
from unittest.mock import MagicMock, patch
from urllib.parse import unquote, urlparse

import httpx2 as httpx
import pytest
import respx
from botocore.auth import S3SigV4Auth, SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

import litellm
from litellm.constants import DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET
from litellm.llms.bedrock.common_utils import BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES
from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
from tests.unit.proxy.conftest import httpx_transport


class TestBedrockFilesTransformation:
    """Test bedrock files transformation"""

    def test_transform_openai_jsonl_content_to_bedrock_jsonl_content(self):
        """
        Test transformation of OpenAI JSONL format to Bedrock batch format.

        Validates that the transformation correctly converts OpenAI batch completion
        format to Bedrock's expected batch format with proper recordId and modelInput structure.
        """
        # Load input JSONL file
        input_file_path = os.path.join(os.path.dirname(__file__), "input_batch_completions.jsonl")

        # Read and parse the JSONL content
        openai_jsonl_content = []
        with open(input_file_path, "r") as f:
            for line in f:
                if line.strip():
                    openai_jsonl_content.append(json.loads(line))

        # Transform the content
        bedrock_jsonl_content: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            openai_jsonl_content
        )

        # Basic validation
        assert len(bedrock_jsonl_content) == len(openai_jsonl_content), "Should have same number of records"

        # Check structure of transformed records
        for i, record in enumerate(bedrock_jsonl_content):
            assert "recordId" in record, f"Record {i + 1} should have recordId"
            assert "modelInput" in record, f"Record {i + 1} should have modelInput"

            # Check recordId matches custom_id from input
            expected_custom_id = openai_jsonl_content[i].get("custom_id")
            assert record["recordId"] == expected_custom_id, f"Record {i + 1} recordId should match custom_id"

            # Check modelInput has expected structure
            model_input = record["modelInput"]
            assert isinstance(model_input, dict), f"Record {i + 1} modelInput should be a dictionary"

            # For Anthropic models, should have anthropic_version and messages
            if "anthropic.claude" in openai_jsonl_content[i]["body"]["model"]:
                assert "anthropic_version" in model_input, f"Record {i + 1} should have anthropic_version"
                assert "messages" in model_input, f"Record {i + 1} should have messages"
                assert "max_tokens" in model_input, f"Record {i + 1} should have max_tokens"

    def test_batch_keeps_an_internal_prefixed_key_out_of_the_bedrock_model_input(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "internal-key-1",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "anthropic.claude-3-5-sonnet-20240620-v1:0",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 10,
                        "_litellm_undeclared_sentinel": "internal",
                    },
                }
            ]
        )

        model_input: Final = json.dumps(result[0]["modelInput"])
        assert "_litellm_undeclared_sentinel" not in model_input, model_input
        assert result[0]["modelInput"]["max_tokens"] == 10

    @staticmethod
    def _nova_row(
        url: str = "/v1/chat/completions",
        model: str = "us.amazon.nova-pro-v1:0",
        body_params: Mapping[str, object] = MappingProxyType({}),
    ) -> Mapping[str, object]:
        prompt: Final = {"input": "hi"} if url == "/v1/responses" else {"messages": [{"role": "user", "content": "hi"}]}
        return {
            "custom_id": "nova-tier-1",
            "method": "POST",
            "url": url,
            "body": {"model": model, **prompt, **body_params},
        }

    @pytest.mark.parametrize("tier", [None, "auto", "AUTO"])
    def test_nova_row_with_null_or_auto_service_tier_sends_no_tier(self, tier: str | None):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(body_params={"service_tier": tier})]
        )

        assert "serviceTier" not in result[0]["modelInput"]

    @pytest.mark.parametrize("tier", ["ultrafast", "reserved", "priority", "standard_only"])
    @pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
    def test_nova_row_with_a_service_tier_fails_the_row_without_drop_params(self, url: str, tier: str):
        with pytest.raises(litellm.UnsupportedParamsError, match=f"service_tier='{tier}'"):
            BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [self._nova_row(url, body_params={"service_tier": tier})]
            )

    @pytest.mark.parametrize("tier", ["ultrafast", "reserved"])
    @pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
    def test_nova_row_level_drop_params_drops_the_service_tier(self, url: str, tier: str):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(url, body_params={"service_tier": tier, "drop_params": True})]
        )

        assert "serviceTier" not in result[0]["modelInput"]
        assert "drop_params" not in json.dumps(result[0]["modelInput"])

    def test_nova_row_service_tier_drops_under_global_drop_params(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(litellm, "drop_params", True)

        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(body_params={"service_tier": "reserved"})]
        )

        assert "serviceTier" not in result[0]["modelInput"]

    def test_nova_row_level_drop_params_sends_a_guarded_system_part_as_text(self):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                self._nova_row(
                    body_params={
                        "messages": [
                            {"role": "system", "content": [{"type": "guarded_text", "text": "be brief"}]},
                            {"role": "user", "content": "hi"},
                        ],
                        "drop_params": True,
                    }
                )
            ]
        )

        assert result[0]["modelInput"]["system"] == [{"text": "be brief"}]

    @pytest.mark.parametrize("tier", ["ultrafast", "reserved"])
    def test_deployment_drop_params_drops_the_service_tier_from_the_uploaded_nova_rows(self, tier: str):
        request: Final = BedrockFilesConfig().transform_create_file_request(
            model="us.amazon.nova-pro-v1:0",
            create_file_data={
                "file": (
                    "batch.jsonl",
                    json.dumps(self._nova_row(body_params={"service_tier": tier})).encode(),
                    "application/jsonl",
                ),
                "purpose": "batch",
            },
            optional_params={
                "aws_access_key_id": "test-key-id",
                "aws_secret_access_key": "test-secret",
                "aws_region_name": "us-west-2",
            },
            litellm_params={"s3_bucket_name": "litellm-batch-bucket", "drop_params": True},
        )

        assert isinstance(request, dict)
        uploaded_row: Final = json.loads(request["data"])
        assert uploaded_row["modelInput"]["messages"]
        assert "serviceTier" not in uploaded_row["modelInput"]

    @pytest.mark.parametrize("drop_params, drops", [(False, False), ("false", False), (True, True), ("true", True)])
    def test_deployment_drop_params_decides_whether_a_claude_row_tier_fails_or_drops(
        self, drop_params: bool | str, drops: bool
    ):
        claude_model: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        row: Final = {
            "custom_id": "claude-tier-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": claude_model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "service_tier": "ultrafast",
            },
        }

        def upload() -> Mapping[str, object]:
            request: Final = BedrockFilesConfig().transform_create_file_request(
                model=claude_model,
                create_file_data={
                    "file": ("batch.jsonl", json.dumps(row).encode(), "application/jsonl"),
                    "purpose": "batch",
                },
                optional_params={
                    "aws_access_key_id": "test-key-id",
                    "aws_secret_access_key": "test-secret",
                    "aws_region_name": "us-west-2",
                },
                litellm_params={"s3_bucket_name": "litellm-batch-bucket", "drop_params": drop_params},
            )
            assert isinstance(request, dict)
            return json.loads(request["data"])

        if not drops:
            with pytest.raises(litellm.UnsupportedParamsError, match="service_tier"):
                upload()
            return

        model_input: Final = upload()["modelInput"]
        assert model_input["messages"]
        assert "service_tier" not in json.dumps(model_input)
        assert "serviceTier" not in model_input

    def test_claude_row_drop_params_decides_whether_a_malformed_thinking_blocks_fails_the_file(self):
        messages: Final = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello", "thinking_blocks": "abc"},
            {"role": "user", "content": "Go on"},
        ]
        model: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

        with pytest.raises(Exception, match=r"messages\[1\]\.thinking_blocks"):
            BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [self._nova_row(model=model, body_params={"messages": messages, "max_tokens": 10})]
            )

        dropped: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(model=model, body_params={"messages": messages, "max_tokens": 10, "drop_params": True})]
        )
        assert dropped[0]["modelInput"]["messages"][1]["content"] == [{"type": "text", "text": "Hello"}]

    @pytest.mark.parametrize("tier", [None, "auto", "AUTO"])
    def test_claude_row_with_null_or_auto_service_tier_sends_no_tier(self, tier: str | None):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                self._nova_row(
                    model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
                    body_params={"service_tier": tier, "max_tokens": 10},
                )
            ]
        )

        assert result[0]["modelInput"]["messages"]
        assert "service_tier" not in json.dumps(result[0]["modelInput"])

    @pytest.mark.parametrize("drop_params, drops", [(True, True), ("true", True), (False, False), ("false", False)])
    @pytest.mark.parametrize(
        "model", ["us.anthropic.claude-haiku-4-5-20251001-v1:0", "openai.gpt-oss-120b-1:0", "us.amazon.nova-pro-v1:0"]
    )
    def test_row_level_drop_params_decides_whether_a_rejected_tier_fails_or_drops_for_every_row_format(
        self, model: str, drop_params: bool | str, drops: bool
    ):
        rows: Final = [
            self._nova_row(
                model=model, body_params={"service_tier": "ultrafast", "drop_params": drop_params, "max_tokens": 10}
            )
        ]

        if not drops:
            with pytest.raises(litellm.UnsupportedParamsError, match="service_tier='ultrafast'"):
                BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(rows)
            return

        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(rows)
        assert result[0]["modelInput"]["messages"]
        assert "ultrafast" not in json.dumps(result[0]["modelInput"])

    @pytest.mark.parametrize(
        "tier, bedrock_tier",
        [("priority", "priority"), ("Flex", "flex"), ("standard", "default"), ("default", "default")],
    )
    @pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
    def test_openai_format_row_forwards_a_tier_its_invoke_body_takes(self, url: str, tier: str, bedrock_tier: str):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(url, model="openai.gpt-oss-120b-1:0", body_params={"service_tier": tier})]
        )

        assert result[0]["modelInput"]["service_tier"] == bedrock_tier

    @pytest.mark.parametrize("tier", [None, "auto", "AUTO"])
    def test_openai_format_row_with_null_or_auto_service_tier_sends_no_tier(self, tier: str | None):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(model="openai.gpt-oss-120b-1:0", body_params={"service_tier": tier})]
        )

        assert "service_tier" not in result[0]["modelInput"]

    @pytest.mark.parametrize("tier", ["ultrafast", "reserved", "scale"])
    @pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
    def test_openai_format_row_with_a_tier_bedrock_rejects_fails_without_drop_params(self, url: str, tier: str):
        with pytest.raises(litellm.UnsupportedParamsError, match=f"service_tier='{tier}'"):
            BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [self._nova_row(url, model="openai.gpt-oss-120b-1:0", body_params={"service_tier": tier})]
            )

    @pytest.mark.parametrize("url", ["/v1/chat/completions", "/v1/responses"])
    def test_passthrough_row_keeps_row_level_drop_params_out_of_the_model_input(self, url: str):
        result: Final = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [self._nova_row(url, "openai.gpt-oss-120b-1:0", {"drop_params": True})]
        )

        assert "drop_params" not in result[0]["modelInput"]

    @pytest.mark.parametrize(
        "row_drop_params, deployment_drop_params, drops",
        [(True, False, True), ("true", False, True), (None, True, True), (None, False, False), ("false", False, False)],
    )
    def test_drop_params_decides_whether_a_param_nova_rejects_fails_or_drops_from_an_uploaded_nova_row(
        self, row_drop_params: bool | str | None, deployment_drop_params: bool, drops: bool
    ):
        tool: Final = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
        row_params: Final = {
            "tools": [tool],
            "tool_choice": "none",
            **({} if row_drop_params is None else {"drop_params": row_drop_params}),
        }
        row_bytes: Final = json.dumps(self._nova_row(body_params=row_params)).encode()

        def upload() -> Mapping[str, object]:
            request: Final = BedrockFilesConfig().transform_create_file_request(
                model="us.amazon.nova-pro-v1:0",
                create_file_data={"file": ("batch.jsonl", row_bytes, "application/jsonl"), "purpose": "batch"},
                optional_params={
                    "aws_access_key_id": "test-key-id",
                    "aws_secret_access_key": "test-secret",
                    "aws_region_name": "us-west-2",
                },
                litellm_params={"s3_bucket_name": "litellm-batch-bucket", "drop_params": deployment_drop_params},
            )
            assert isinstance(request, dict)
            return json.loads(request["data"])

        if not drops:
            with pytest.raises(litellm.UnsupportedParamsError, match="tool_choice"):
                upload()
            return

        tool_config: Final = upload()["modelInput"]["toolConfig"]
        assert tool_config["tools"]
        assert "toolChoice" not in tool_config

    def test_nova_text_only_uses_converse_format(self):
        """
        Test that Nova models produce Converse API format in batch modelInput.

        Verifies that:
        - max_tokens is wrapped inside inferenceConfig.maxTokens
        - messages use Converse content block format
        - No raw OpenAI keys (max_tokens, temperature) at the top level
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        openai_jsonl_content = [
            {
                "custom_id": "nova-text-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "us.amazon.nova-pro-v1:0",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                    "max_tokens": 50,
                    "temperature": 0.7,
                },
            }
        ]

        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl_content)

        assert len(result) == 1
        record = result[0]
        assert record["recordId"] == "nova-text-1"

        model_input = record["modelInput"]

        # Must have inferenceConfig with maxTokens, NOT top-level max_tokens
        assert "inferenceConfig" in model_input, "Nova modelInput must contain inferenceConfig"
        assert model_input["inferenceConfig"]["maxTokens"] == 50
        assert model_input["inferenceConfig"]["temperature"] == 0.7
        assert "max_tokens" not in model_input, "max_tokens must NOT be at the top level for Nova"
        assert "temperature" not in model_input, "temperature must NOT be at the top level for Nova"

        # Must have messages
        assert "messages" in model_input

        # Nova Pro rejects empty additionalModelRequestFields / system — they must be absent
        assert "additionalModelRequestFields" not in model_input, (
            "Nova: empty additionalModelRequestFields must be omitted, not serialized as {}"
        )
        assert "system" not in model_input, "Nova: empty system must be omitted, not serialized as []"

    def test_nova_batch_jsonl_omits_empty_converse_fields(self):
        """
        Regression test: Amazon Nova Pro returns 400 Malformed input request when
        additionalModelRequestFields or system are present but empty in the Converse
        API payload.  The proxy must strip these keys when they carry no data.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        openai_jsonl_content = [
            {
                "custom_id": "req-0",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "us.amazon.nova-pro-v1:0",
                    "messages": [
                        {
                            "role": "user",
                            "content": "What is 1 + 1? Answer with just the number.",
                        }
                    ],
                    "max_tokens": 16,
                },
            }
        ]

        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl_content)

        assert len(result) == 1
        model_input = result[0]["modelInput"]

        assert "additionalModelRequestFields" not in model_input or model_input["additionalModelRequestFields"], (
            "additionalModelRequestFields must be absent or non-empty — Nova rejects {}"
        )
        assert "system" not in model_input or model_input["system"], (
            "system must be absent or non-empty — Nova rejects []"
        )

        # Validate the exact shape AWS accepts
        assert model_input == {
            "messages": [
                {
                    "role": "user",
                    "content": [{"text": "What is 1 + 1? Answer with just the number."}],
                }
            ],
            "inferenceConfig": {"maxTokens": 16},
        }

    def test_nova_image_content_uses_converse_image_blocks(self):
        """
        Test that image_url content blocks are converted to Bedrock Converse
        image format for Nova models in batch.

        Verifies that:
        - image_url blocks are converted to {"image": {"format": ..., "source": {"bytes": ...}}}
        - text blocks are converted to {"text": "..."}
        - No raw OpenAI image_url type remains
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        # 1x1 transparent PNG
        img_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg=="

        openai_jsonl_content = [
            {
                "custom_id": "nova-img-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "us.amazon.nova-pro-v1:0",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe this image."},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64," + img_b64},
                                },
                            ],
                        }
                    ],
                    "max_tokens": 100,
                },
            }
        ]

        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl_content)

        assert len(result) == 1
        model_input = result[0]["modelInput"]

        # Check inferenceConfig
        assert "inferenceConfig" in model_input
        assert model_input["inferenceConfig"]["maxTokens"] == 100
        assert "max_tokens" not in model_input

        # Check messages structure
        messages = model_input["messages"]
        assert len(messages) == 1
        content_blocks = messages[0]["content"]

        # Should have text block and image block in Converse format
        has_text = False
        has_image = False
        for block in content_blocks:
            if "text" in block:
                has_text = True
            if "image" in block:
                has_image = True
                # Verify Converse image format
                assert "format" in block["image"], "Image block must have format field"
                assert "source" in block["image"], "Image block must have source field"
                assert "bytes" in block["image"]["source"], "Image source must have bytes field"
            # Must NOT have OpenAI-style image_url
            assert "image_url" not in block, "image_url must not appear in Converse format"
            assert block.get("type") != "image_url", "type=image_url must not appear in Converse format"

        assert has_text, "Should have a text content block"
        assert has_image, "Should have an image content block"

    def test_anthropic_still_works_after_nova_fix(self):
        """
        Regression test: ensure Anthropic models are still correctly
        transformed after the Converse API provider changes.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        openai_jsonl_content = [
            {
                "custom_id": "claude-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
                    "messages": [
                        {"role": "system", "content": "You are helpful."},
                        {"role": "user", "content": "Hello!"},
                    ],
                    "max_tokens": 10,
                },
            }
        ]

        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl_content)

        assert len(result) == 1
        model_input = result[0]["modelInput"]

        # Anthropic should have anthropic_version
        assert "anthropic_version" in model_input
        assert "messages" in model_input
        assert "max_tokens" in model_input

    def test_get_complete_file_url_respects_s3_region_name(self):
        """
        s3_region_name in litellm_params must be used when building the S3 URL.
        Previously the code fell back to us-west-2 even when s3_region_name was set,
        breaking GovCloud (us-gov-west-1) deployments.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        jsonl_content = json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "bedrock/amazon.nova-pro-v1:0",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 10,
                },
            }
        ).encode()

        create_file_data = {
            "file": ("batch.jsonl", jsonl_content, "application/jsonl"),
            "purpose": "batch",
        }

        litellm_params = {
            "s3_bucket_name": "litellm-batch-352026",
            "s3_region_name": "us-gov-west-1",
        }

        url = config.get_complete_file_url(
            api_base=None,
            api_key=None,
            model="amazon.nova-pro-v1:0",
            optional_params={},
            litellm_params=litellm_params,
            data=create_file_data,
        )

        assert "us-gov-west-1" in url, f"Expected us-gov-west-1 in URL but got: {url}"
        assert "us-west-2" not in url, f"us-west-2 must not appear when s3_region_name is set, got: {url}"
        assert "litellm-batch-352026" in url

    def test_get_complete_file_url_sanitizes_untrusted_filename(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        create_file_data = {
            "file": ("../../owned.jsonl?acl=public", b"hello", "application/jsonl"),
            "purpose": "assistants",
        }

        url = config.get_complete_file_url(
            api_base=None,
            api_key=None,
            model="amazon.nova-pro-v1:0",
            optional_params={"aws_region_name": "us-west-2"},
            litellm_params={"s3_bucket_name": "safe-bucket"},
            data=create_file_data,
        )

        parsed_url = urlparse(url)
        object_key = unquote(parsed_url.path).split("/safe-bucket/", 1)[1]
        assert object_key.startswith("litellm-bedrock-files/")
        assert object_key.endswith("-owned.jsonl_acl_public")
        assert ".." not in object_key
        assert parsed_url.query == ""

    def test_batch_object_name_sanitizes_model_path(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        object_name: Final = BedrockFilesConfig().get_object_name(
            {"content": json.dumps({"body": {"model": "bedrock/../../secret:model"}}).encode(), "filename": "b.jsonl"},
            purpose="batch",
        )

        assert object_name.startswith("litellm-bedrock-files-")
        assert object_name.endswith(".jsonl")
        assert "/" not in object_name
        assert ".." not in object_name

    def test_transform_create_file_request_injects_s3_region_for_signing(self):
        """
        When s3_region_name is provided, transform_create_file_request must pass
        that region to _sign_s3_request so SigV4 signatures use the correct region.
        """
        from unittest.mock import patch

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        jsonl_content = json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "bedrock/amazon.nova-pro-v1:0",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 10,
                },
            }
        ).encode()

        create_file_data = {
            "file": ("batch.jsonl", jsonl_content, "application/jsonl"),
            "purpose": "batch",
        }

        litellm_params = {
            "s3_bucket_name": "litellm-batch-352026",
            "s3_region_name": "us-gov-west-1",
        }

        captured_optional_params: dict = {}

        def fake_sign(content, api_base, optional_params, s3_encryption_key_id=None):
            captured_optional_params.update(optional_params)
            return {"Authorization": "fake"}, content

        with patch.object(config, "_sign_s3_request", side_effect=fake_sign):
            config.transform_create_file_request(
                model="amazon.nova-pro-v1:0",
                create_file_data=create_file_data,
                optional_params={},
                litellm_params=litellm_params,
            )

        assert captured_optional_params.get("aws_region_name") == "us-gov-west-1", (
            "s3_region_name must be forwarded as aws_region_name for SigV4 signing"
        )

    def test_s3_region_name_wins_over_aws_region_name_for_signing(self):
        """
        When both s3_region_name and aws_region_name are set to different values,
        s3_region_name must win for signing (same as for the URL). Otherwise the
        SigV4 signature would be computed against a different region than the URL,
        causing SignatureDoesNotMatch from AWS.
        """
        from unittest.mock import patch

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        jsonl_content = json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "bedrock/amazon.nova-pro-v1:0",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 10,
                },
            }
        ).encode()

        create_file_data = {
            "file": ("batch.jsonl", jsonl_content, "application/jsonl"),
            "purpose": "batch",
        }

        litellm_params = {
            "s3_bucket_name": "litellm-batch-352026",
            "s3_region_name": "us-gov-west-1",
        }
        # aws_region_name set to something different - s3_region_name must still win
        optional_params = {"aws_region_name": "us-east-1"}

        captured_optional_params: dict = {}

        def fake_sign(content, api_base, optional_params, s3_encryption_key_id=None):
            captured_optional_params.update(optional_params)
            return {"Authorization": "fake"}, content

        with patch.object(config, "_sign_s3_request", side_effect=fake_sign):
            config.transform_create_file_request(
                model="amazon.nova-pro-v1:0",
                create_file_data=create_file_data,
                optional_params=optional_params,
                litellm_params=litellm_params,
            )

        assert captured_optional_params.get("aws_region_name") == "us-gov-west-1", (
            "s3_region_name must override aws_region_name for SigV4 signing"
        )

    def _signed_upload_request(self, litellm_params: dict) -> dict:
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        jsonl_content = json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "bedrock/amazon.nova-pro-v1:0",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 10,
                },
            }
        ).encode()

        request = config.transform_create_file_request(
            model="amazon.nova-pro-v1:0",
            create_file_data={
                "file": ("batch.jsonl", jsonl_content, "application/jsonl"),
                "purpose": "batch",
            },
            optional_params={
                "aws_access_key_id": "test-key-id",
                "aws_secret_access_key": "test-secret",
                "aws_region_name": "us-west-2",
            },
            litellm_params={"s3_bucket_name": "litellm-batch-bucket", **litellm_params},
        )
        assert isinstance(request, dict)
        return request

    def test_upload_signs_sse_kms_headers_when_key_configured(self, monkeypatch):
        """
        Buckets whose policy requires SSE-KMS reject the batch input-file PutObject
        unless the upload carries the aws:kms encryption headers; they must also be
        covered by SigV4 SignedHeaders or S3 answers SignatureDoesNotMatch.
        """
        monkeypatch.delenv("AWS_S3_ENCRYPTION_KEY_ID", raising=False)
        kms_key = "arn:aws:kms:us-west-2:1234:key/abcd"

        request = self._signed_upload_request({"s3_encryption_key_id": kms_key})

        headers = {key.lower(): value for key, value in request["headers"].items()}
        assert headers["x-amz-server-side-encryption"] == "aws:kms"
        assert headers["x-amz-server-side-encryption-aws-kms-key-id"] == kms_key
        signed_headers = headers["authorization"].split("SignedHeaders=")[1].split(",")[0]
        assert "x-amz-server-side-encryption" in signed_headers
        assert "x-amz-server-side-encryption-aws-kms-key-id" in signed_headers

    def test_upload_reads_sse_kms_key_from_env(self, monkeypatch):
        monkeypatch.setenv("AWS_S3_ENCRYPTION_KEY_ID", "env-kms-key")

        request = self._signed_upload_request({})

        headers = {key.lower(): value for key, value in request["headers"].items()}
        assert headers["x-amz-server-side-encryption-aws-kms-key-id"] == "env-kms-key"

    def test_upload_omits_sse_headers_when_no_key_configured(self, monkeypatch):
        monkeypatch.delenv("AWS_S3_ENCRYPTION_KEY_ID", raising=False)

        request = self._signed_upload_request({})

        headers = {key.lower() for key in request["headers"]}
        assert "x-amz-server-side-encryption" not in headers
        assert "x-amz-server-side-encryption-aws-kms-key-id" not in headers

    def test_create_file_response_reports_uploaded_object_size(self):
        """
        S3 answers PutObject with an empty body, so the returned FileObject must report the
        size of the body that was uploaded instead of the response's Content-Length (always 0).
        """
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        litellm_params: dict = {"s3_bucket_name": "litellm-batch-bucket"}
        jsonl_content = json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "bedrock/amazon.nova-pro-v1:0",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 10,
                },
            }
        ).encode()

        request = config.transform_create_file_request(
            model="amazon.nova-pro-v1:0",
            create_file_data={
                "file": ("batch.jsonl", jsonl_content, "application/jsonl"),
                "purpose": "batch",
            },
            optional_params={
                "aws_access_key_id": "test-key-id",
                "aws_secret_access_key": "test-secret",
                "aws_region_name": "us-west-2",
            },
            litellm_params=litellm_params,
        )
        assert isinstance(request, dict)
        uploaded_size = len(request["data"].encode("utf-8"))
        assert uploaded_size > 0

        file_object = config.transform_create_file_response(
            model=None,
            raw_response=httpx.Response(
                status_code=200,
                headers={"Content-Length": "0", "ETag": '"abc123"'},
                content=b"",
            ),
            logging_obj=MagicMock(),
            litellm_params=litellm_params,
        )

        assert file_object.bytes == uploaded_size

    def test_openai_passthrough_still_works(self):
        """
        Regression test: ensure OpenAI-compatible models (e.g. gpt-oss)
        still use passthrough format.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()

        openai_jsonl_content = [
            {
                "custom_id": "openai-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "openai.gpt-oss-120b-1:0",
                    "messages": [
                        {"role": "user", "content": "Hello!"},
                    ],
                    "max_tokens": 10,
                },
            }
        ]

        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl_content)

        assert len(result) == 1
        model_input = result[0]["modelInput"]

        # OpenAI-compatible should use passthrough: max_tokens at top level
        assert "messages" in model_input
        assert "max_tokens" in model_input
        assert model_input["max_tokens"] == 10

    def test_resolves_model_alias_before_provider_mapping(self, monkeypatch):
        import litellm
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setitem(
            litellm.model_alias_map,
            "bedrock-batch",
            "bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
        )

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "req-1",
                    "body": {
                        "model": "bedrock-batch",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                    },
                }
            ]
        )

        assert result == [
            {
                "recordId": "req-1",
                "modelInput": {
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                    "max_tokens": 16,
                    "anthropic_version": "bedrock-2023-05-31",
                },
            }
        ]

    def test_resolves_model_alias_before_embedding_mapping(self, monkeypatch):
        import litellm
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setitem(
            litellm.model_alias_map,
            "bedrock-embedding-batch",
            "bedrock/amazon.titan-embed-text-v2:0",
        )

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "embedding-1",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "bedrock-embedding-batch",
                        "input": "hello",
                    },
                }
            ]
        )

        assert result == [
            {
                "recordId": "embedding-1",
                "modelInput": {"inputText": "hello"},
            }
        ]

    def test_unmapped_alias_falls_back_to_target_model(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "req-1",
                    "body": {
                        "model": "bedrock-batch",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                    },
                },
                {
                    "custom_id": "req-2",
                    "body": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16,
                    },
                },
            ],
            target_model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        )

        expected_model_input = {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "max_tokens": 16,
            "anthropic_version": "bedrock-2023-05-31",
        }
        assert result == [
            {"recordId": "req-1", "modelInput": expected_model_input},
            {"recordId": "req-2", "modelInput": expected_model_input},
        ]

    def test_record_provider_wins_over_target_model(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "openai-1",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "openai.gpt-oss-120b-1:0",
                        "messages": [{"role": "user", "content": "Hello!"}],
                        "max_tokens": 10,
                    },
                }
            ],
            target_model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        )

        assert result == [
            {
                "recordId": "openai-1",
                "modelInput": {
                    "messages": [{"role": "user", "content": "Hello!"}],
                    "max_tokens": 10,
                },
            }
        ]

    def test_embedding_alias_falls_back_to_target_model(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "embedding-1",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "bedrock-embedding-batch",
                        "input": "hello",
                    },
                }
            ],
            target_model="bedrock/amazon.titan-embed-text-v2:0",
        )

        assert result == [
            {
                "recordId": "embedding-1",
                "modelInput": {"inputText": "hello"},
            }
        ]

    def test_create_file_request_threads_deployment_model_to_alias_records(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        class CapturingSignConfig(BedrockFilesConfig):
            def __init__(self):
                super().__init__()
                self.signed_content: str | None = None

            def _sign_s3_request(self, content, api_base, optional_params, s3_encryption_key_id=None):
                self.signed_content = content
                return {"Authorization": "fake"}, content

        config = CapturingSignConfig()
        jsonl_content = json.dumps(
            {
                "custom_id": "req-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "bedrock-batch",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 10,
                },
            }
        ).encode()

        config.transform_create_file_request(
            model="",
            create_file_data={
                "file": ("batch.jsonl", jsonl_content, "application/jsonl"),
                "purpose": "batch",
            },
            optional_params={},
            litellm_params={
                "s3_bucket_name": "litellm-batch-352026",
                "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            },
        )

        assert config.signed_content is not None
        record = json.loads(config.signed_content)
        assert record["modelInput"]["anthropic_version"] == "bedrock-2023-05-31"
        assert "model" not in record["modelInput"]


class TestBedrockBatchApplicationInferenceProfileRecords:
    """An application inference profile ARN names no model, so the record shape comes from the model behind it."""

    REGION = "us-west-2"
    PROFILE_ARN = f"arn:aws:bedrock:{REGION}:123456789012:application-inference-profile/3oxno3nvbke8"
    PROFILE_URL = (
        f"https://bedrock.{REGION}.amazonaws.com/inference-profiles/"
        f"{PROFILE_ARN.replace(':', '%3A').replace('/', '%2F')}"
    )
    AWS_KEYS = MappingProxyType(
        {"aws_access_key_id": "test-key-id", "aws_secret_access_key": "test-secret", "aws_region_name": REGION}
    )

    @staticmethod
    def _profile(model_id: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "inferenceProfileArn": TestBedrockBatchApplicationInferenceProfileRecords.PROFILE_ARN,
                "models": [
                    {"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{model_id}"}
                    for region in ("us-east-1", "us-east-2", "us-west-2")
                ],
                "type": "APPLICATION",
                "status": "ACTIVE",
            },
        )

    def _uploaded_record(
        self, deployment: Mapping[str, object], body: Mapping[str, object] | None = None
    ) -> Mapping[str, object]:
        row: Final = {
            "custom_id": "req-001",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body
            or {
                "model": "opus-batch-profile",
                "messages": [{"role": "user", "content": "Reply with only the number 1."}],
                "max_tokens": 16,
            },
        }
        request: Final = BedrockFilesConfig().transform_create_file_request(
            model="",
            create_file_data={
                "file": ("batch.jsonl", json.dumps(row).encode(), "application/jsonl"),
                "purpose": "batch",
            },
            optional_params={},
            litellm_params={**self.AWS_KEYS, "s3_bucket_name": "litellm-batch-bucket", **deployment},
        )
        assert isinstance(request, dict)
        return json.loads(request["data"])

    @pytest.mark.parametrize("route", ["bedrock/", "bedrock/converse/", "bedrock/invoke/"])
    def test_profile_with_no_base_model_uploads_the_claude_record_shape_its_lookup_finds(self, route: str):
        with respx.mock(assert_all_called=False) as aws:
            lookup: Final = aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            record: Final = self._uploaded_record({"model": f"{route}{self.PROFILE_ARN}"})

        assert lookup.call_count == 1
        assert record["modelInput"] == {
            "anthropic_version": "bedrock-2023-05-31",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Reply with only the number 1."}]}],
            "max_tokens": 16,
        }

    @pytest.mark.parametrize(
        ("profile_model", "deployment", "anthropic_shape"),
        [
            ("openai.gpt-oss-120b-1:0", {"model_info": {"base_model": "anthropic.claude-opus-5"}}, False),
            ("openai.gpt-oss-120b-1:0", {"base_model": "bedrock/us.anthropic.claude-opus-5"}, False),
            ("anthropic.claude-opus-5", {"model_info": {"base_model": "openai.gpt-oss-120b-1:0"}}, True),
            (
                "anthropic.claude-opus-5",
                {"litellm_metadata": {"model_info": {"base_model": "us.anthropic.claude-opus-5"}}},
                True,
            ),
        ],
        ids=["gpt-oss-priced-as-claude", "gpt-oss-sdk-kwarg", "claude-priced-as-gpt-oss", "claude-litellm-metadata"],
    )
    def test_base_model_prices_the_deployment_but_the_lookup_alone_sets_the_record_shape(
        self, profile_model: str, deployment: Mapping[str, object], anthropic_shape: bool
    ):
        with respx.mock(assert_all_called=False) as aws:
            lookup: Final = aws.get(self.PROFILE_URL).mock(return_value=self._profile(profile_model))
            record: Final = self._uploaded_record({"model": f"bedrock/{self.PROFILE_ARN}", **deployment})

        assert lookup.call_count == 1
        assert ("anthropic_version" in record["modelInput"]) is anthropic_shape

    def test_profile_fronting_nova_uploads_the_converse_record_shape(self):
        with respx.mock(assert_all_called=False) as aws:
            aws.get(self.PROFILE_URL).mock(return_value=self._profile("amazon.nova-pro-v1:0"))
            record: Final = self._uploaded_record({"model": f"bedrock/{self.PROFILE_ARN}"})

        assert record["modelInput"]["messages"] == [
            {"role": "user", "content": [{"text": "Reply with only the number 1."}]}
        ]
        assert record["modelInput"]["inferenceConfig"] == {"maxTokens": 16}
        assert "anthropic_version" not in record["modelInput"]

    @pytest.mark.parametrize(
        ("profile_model", "native_line"),
        [
            (
                "anthropic.claude-opus-5",
                {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 16,
                    "top_k": 5,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                                },
                                {"type": "text", "text": "What is this?"},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [{"type": "tool_use", "id": "t1", "name": "look", "input": {}}],
                        },
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a cat"}]},
                    ],
                },
            ),
            (
                "amazon.nova-pro-v1:0",
                {"inferenceConfig": {"maxTokens": 16}, "messages": [{"role": "user", "content": [{"text": "Hi"}]}]},
            ),
            ("amazon.nova-pro-v1:0", {"messages": [{"role": "user", "content": [{"text": "Hi"}]}]}),
        ],
        ids=["anthropic-messages", "converse", "converse-without-inference-config"],
    )
    def test_profile_line_already_in_bedrocks_own_format_uploads_as_written(
        self, profile_model: str, native_line: Mapping[str, object]
    ):
        with respx.mock(assert_all_called=False) as aws:
            aws.get(self.PROFILE_URL).mock(return_value=self._profile(profile_model))
            record: Final = self._uploaded_record(
                {"model": f"bedrock/{self.PROFILE_ARN}"}, body={"model": "batch-profile", **native_line}
            )

        assert record["modelInput"] == native_line

    def _uploaded_records(self, profile_arn: str, rows: str) -> list[Mapping[str, object]]:
        request: Final = BedrockFilesConfig().transform_create_file_request(
            model="",
            create_file_data={"file": ("batch.jsonl", rows.encode(), "application/jsonl"), "purpose": "batch"},
            optional_params={},
            litellm_params={
                **self.AWS_KEYS,
                "s3_bucket_name": "litellm-batch-bucket",
                "model": f"bedrock/{profile_arn}",
            },
        )
        assert isinstance(request, dict)
        return [json.loads(line) for line in request["data"].splitlines()]

    def test_profile_line_that_cannot_be_converted_keeps_the_shape_it_had_before_beside_the_lines_that_can(
        self, caplog: pytest.LogCaptureFixture
    ):
        native_line: Final = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        }
        rows: Final = "\n".join(
            json.dumps(
                {"custom_id": custom_id, "method": "POST", "url": url, "body": {"model": "batch-profile", **body}}
            )
            for custom_id, url, body in (
                ("native", "/v1/chat/completions", native_line),
                (
                    "system-only-chat",
                    "/v1/chat/completions",
                    {"messages": [{"role": "system", "content": "Be brief."}], "max_tokens": 16},
                ),
                (
                    "system-only-responses",
                    "/v1/responses",
                    {"input": [{"role": "system", "content": "Be brief."}], "max_output_tokens": 16},
                ),
            )
        )
        denied_profile_arn: Final = self.PROFILE_ARN.replace("3oxno3nvbke8", "deniedlookup")
        with respx.mock(assert_all_called=False) as aws, caplog.at_level(logging.WARNING, logger="LiteLLM"):
            aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            aws.get(url__regex=r".*deniedlookup$").mock(
                return_value=httpx.Response(
                    403, json={"message": "not authorized to perform: bedrock:GetInferenceProfile"}
                )
            )
            records: Final = self._uploaded_records(self.PROFILE_ARN, rows)
            records_with_no_model_found: Final = self._uploaded_records(denied_profile_arn, rows)

        assert records == records_with_no_model_found
        assert records[0] == {"recordId": "native", "modelInput": native_line}
        assert "anthropic_version" not in records[1]["modelInput"]
        assert [
            line
            for line in (2, 3)
            if any(
                f"line {line} for application inference profile bedrock/{self.PROFILE_ARN} " in m
                for m in caplog.messages
            )
        ] == [2, 3]
        assert not any("Be brief." in m for m in caplog.messages)

    @staticmethod
    def _json_schema_body(field_count: int) -> Mapping[str, object]:
        fields: Final = tuple(f"field_{n}" for n in range(field_count))
        return {
            "model": "opus-batch-profile",
            "messages": [{"role": "user", "content": "Reply with the number 1 in every field."}],
            "max_tokens": 16,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "numbers",
                    "schema": {
                        "type": "object",
                        "properties": {field: {"type": "integer"} for field in fields},
                        "required": list(fields),
                        "additionalProperties": False,
                    },
                },
            },
        }

    @staticmethod
    def _json_schema_record(region: str, deployment_model: str, body: Mapping[str, object]) -> Mapping[str, object]:
        request: Final = BedrockFilesConfig().transform_create_file_request(
            model="",
            create_file_data={
                "file": (
                    "batch.jsonl",
                    json.dumps(
                        {"custom_id": "req-001", "method": "POST", "url": "/v1/chat/completions", "body": body}
                    ).encode(),
                    "application/jsonl",
                ),
                "purpose": "batch",
            },
            optional_params={},
            litellm_params={
                "aws_access_key_id": "test-key-id",
                "aws_secret_access_key": "test-secret",
                "aws_region_name": region,
                "s3_bucket_name": "litellm-batch-bucket",
                "model": deployment_model,
            },
        )
        assert isinstance(request, dict)
        return json.loads(request["data"])["modelInput"]

    @pytest.mark.parametrize("field_count", [2, 65], ids=["narrow-schema", "wide-schema"])
    @pytest.mark.parametrize(
        ("partition", "region", "model_behind_profile", "matching_deployment"),
        [
            ("aws", "us-west-2", "anthropic.claude-opus-5", "bedrock/us.anthropic.claude-opus-5"),
            ("aws", "us-west-2", "anthropic.claude-opus-4-7", "bedrock/us.anthropic.claude-opus-4-7"),
            ("aws", "eu-west-1", "anthropic.claude-opus-5", "bedrock/eu.anthropic.claude-opus-5"),
            ("aws-us-gov", "us-gov-west-1", "anthropic.claude-opus-5", "bedrock/us-gov-west-1/anthropic.claude-opus-5"),
        ],
        ids=["opus-5-us", "opus-4-7-us", "opus-5-eu", "opus-5-govcloud"],
    )
    def test_profile_json_schema_line_takes_the_structured_output_of_the_system_profile_it_was_copied_from(
        self, partition: str, region: str, model_behind_profile: str, matching_deployment: str, field_count: int
    ):
        profile_arn: Final = f"arn:{partition}:bedrock:{region}:123456789012:application-inference-profile/3oxno3nvbke8"
        lookup_url: Final = (
            f"https://bedrock.{region}.amazonaws.com/inference-profiles/"
            f"{profile_arn.replace(':', '%3A').replace('/', '%2F')}"
        )
        with respx.mock(assert_all_called=False) as aws:
            lookup: Final = aws.get(lookup_url).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "inferenceProfileArn": profile_arn,
                        "models": [
                            {"modelArn": f"arn:{partition}:bedrock:{region}::foundation-model/{model_behind_profile}"}
                        ],
                        "type": "APPLICATION",
                        "status": "ACTIVE",
                    },
                )
            )
            profile_record: Final = self._json_schema_record(
                region, f"bedrock/{profile_arn}", self._json_schema_body(field_count)
            )
        matching_record: Final = self._json_schema_record(
            region, matching_deployment, self._json_schema_body(field_count)
        )

        assert lookup.call_count == 1
        assert profile_record == matching_record

    @pytest.mark.parametrize(
        "deployment",
        [
            {"model": f"bedrock/{PROFILE_ARN}", "model_info": {"supports_native_structured_output": False}},
            {"model": "bedrock/anthropic.claude-opus-5"},
        ],
        ids=["profile-opted-out", "bare-model-id"],
    )
    def test_json_schema_line_keeps_the_json_tool_where_the_deployment_did_before(
        self, deployment: Mapping[str, object]
    ):
        with respx.mock(assert_all_called=False) as aws:
            aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            record: Final = self._uploaded_record(deployment, body=self._json_schema_body(2))

        assert "output_config" not in record["modelInput"]
        assert [tool["name"] for tool in record["modelInput"]["tools"]] == ["json_tool_call"]

    def test_bedrock_format_line_naming_a_model_is_translated_for_that_model_as_before(self):
        with respx.mock(assert_all_called=False) as aws:
            aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            record: Final = self._uploaded_record(
                {"model": f"bedrock/{self.PROFILE_ARN}", "drop_params": True},
                body={
                    "model": "anthropic.claude-opus-5",
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 16,
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": "Reply with only the number 1."}],
                },
            )

        assert record["modelInput"]["anthropic_version"] == "bedrock-2023-05-31"
        assert "temperature" not in record["modelInput"]

    def test_profile_arn_route_that_names_its_provider_is_shaped_as_before_with_no_lookup(
        self, caplog: pytest.LogCaptureFixture
    ):
        with respx.mock(assert_all_called=False) as aws, caplog.at_level(logging.DEBUG, logger="LiteLLM"):
            lookup: Final = aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            record: Final = self._uploaded_record({"model": f"bedrock/invoke/anthropic/{self.PROFILE_ARN}"})

        assert lookup.call_count == 0
        assert record["modelInput"]["anthropic_version"] == "bedrock-2023-05-31"
        assert not any("OpenAI record shape" in message for message in caplog.messages)

    def test_upload_logs_no_error_for_lines_that_name_a_model_group(self, caplog: pytest.LogCaptureFixture):
        with respx.mock(assert_all_called=False) as aws, caplog.at_level(logging.WARNING, logger="LiteLLM"):
            aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            self._uploaded_record({"model": f"bedrock/{self.PROFILE_ARN}"})

        assert [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR] == []

    @pytest.mark.parametrize(
        ("deployment", "lookups"),
        [
            ({}, 1),
            ({"model_info": {"base_model": "us.anthropic.claude-opus-5"}}, 1),
            ({"aws_bedrock_runtime_endpoint": f"https://bedrock-runtime.{REGION}.amazonaws.com"}, 0),
        ],
        ids=["lookup-denied", "lookup-denied-with-base-model", "own-runtime-endpoint"],
    )
    def test_profile_with_no_model_found_uploads_the_openai_record_shape_and_says_how_to_fix_it(
        self, deployment: Mapping[str, object], lookups: int, caplog: pytest.LogCaptureFixture
    ):
        with respx.mock(assert_all_called=False) as aws, caplog.at_level(logging.WARNING, logger="LiteLLM"):
            lookup: Final = aws.get(self.PROFILE_URL).mock(
                return_value=httpx.Response(
                    403,
                    headers={"x-amzn-errortype": "AccessDeniedException:"},
                    json={"message": "not authorized to perform: bedrock:GetInferenceProfile"},
                )
            )
            record: Final = self._uploaded_record({"model": f"bedrock/{self.PROFILE_ARN}", **deployment})

        assert lookup.call_count == lookups
        assert record["modelInput"] == {
            "messages": [{"role": "user", "content": "Reply with only the number 1."}],
            "max_tokens": 16,
        }
        assert any(
            self.PROFILE_ARN in message
            and "bedrock:GetInferenceProfile" in message
            and "OpenAI record shape" in message
            for message in caplog.messages
        )

    @pytest.mark.parametrize("route", ["", "bedrock/"])
    def test_upload_with_no_deployment_model_never_looks_up_a_profile_its_lines_name(self, route: str):
        rows: Final = "\n".join(
            json.dumps(
                {
                    "custom_id": f"req-{n}",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": f"{route}{self.PROFILE_ARN}",
                        "messages": [{"role": "user", "content": "Reply with only the number 1."}],
                        "max_tokens": 16,
                    },
                }
            )
            for n in (1, 2)
        )
        with respx.mock(assert_all_called=False) as aws:
            lookup: Final = aws.get(self.PROFILE_URL).mock(return_value=self._profile("anthropic.claude-opus-5"))
            request: Final = BedrockFilesConfig().transform_create_file_request(
                model="",
                create_file_data={"file": ("batch.jsonl", rows.encode(), "application/jsonl"), "purpose": "batch"},
                optional_params={},
                litellm_params={**self.AWS_KEYS, "s3_bucket_name": "litellm-batch-bucket"},
            )

        assert isinstance(request, dict)
        assert lookup.call_count == 0
        assert ["anthropic_version" in json.loads(line)["modelInput"] for line in request["data"].splitlines()] == [
            False,
            False,
        ]


class TestBedrockFilesEmbeddingTransformation:
    """
    Tests for routing OpenAI /v1/embeddings batch JSONL records through the
    Titan v2 transformer so AWS Bedrock's CreateModelInvocationJob receives
    a valid modelInput body.

    Scope is intentionally Titan v2 only - other embedding models will get
    their own follow-up PRs/tests so each schema is exercised in isolation.
    """

    def test_titan_v2_embedding_jsonl_matches_fixture(self):
        """Round-trip the input fixture against the expected Bedrock output."""
        import json
        import os

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        here = os.path.dirname(__file__)
        with open(os.path.join(here, "input_batch_embeddings.jsonl")) as f:
            openai_jsonl = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(here, "expected_bedrock_batch_embeddings.jsonl")) as f:
            expected = [json.loads(line) for line in f if line.strip()]

        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(openai_jsonl)

        assert result == expected

    def test_titan_v2_simple_string_input(self):
        """Single string `input` maps to `{"inputText": <str>}` with no extras."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "e1",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "bedrock/amazon.titan-embed-text-v2:0",
                        "input": "Hello",
                    },
                }
            ]
        )

        assert result == [{"recordId": "e1", "modelInput": {"inputText": "Hello"}}]

    def test_titan_v2_dimensions_and_encoding_format(self):
        """OpenAI `dimensions` / `encoding_format` map to Titan v2 schema."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "e1",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "bedrock/amazon.titan-embed-text-v2:0",
                        "input": "Hi",
                        "dimensions": 256,
                        "encoding_format": "float",
                    },
                }
            ]
        )

        model_input = result[0]["modelInput"]
        assert model_input["inputText"] == "Hi"
        assert model_input["dimensions"] == 256
        assert model_input["embeddingTypes"] == ["float"]

    def test_embedding_routing_falls_back_to_body_shape(self):
        """Records without `url` still route via `input` presence."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "e1",
                    "body": {
                        "model": "bedrock/amazon.titan-embed-text-v2:0",
                        "input": "Hello",
                    },
                }
            ]
        )

        assert result[0]["modelInput"] == {"inputText": "Hello"}

    def test_embedding_single_element_list_input_is_accepted(self):
        """A single-element list maps to the same shape as a bare string."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "e1",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "bedrock/amazon.titan-embed-text-v2:0",
                        "input": ["only one"],
                    },
                }
            ]
        )

        assert result[0]["modelInput"]["inputText"] == "only one"

    def test_embedding_multi_input_list_raises(self):
        """Multi-element `input` lists are rejected with a clear message."""
        import pytest

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        with pytest.raises(ValueError, match="one input per JSONL record"):
            config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [
                    {
                        "custom_id": "e1",
                        "method": "POST",
                        "url": "/v1/embeddings",
                        "body": {
                            "model": "bedrock/amazon.titan-embed-text-v2:0",
                            "input": ["a", "b"],
                        },
                    }
                ]
            )

    def test_embedding_missing_input_raises(self):
        """A record routed to /v1/embeddings without `input` is an error."""
        import pytest

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        with pytest.raises(ValueError, match="missing required `input`"):
            config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [
                    {
                        "custom_id": "e1",
                        "method": "POST",
                        "url": "/v1/embeddings",
                        "body": {"model": "bedrock/amazon.titan-embed-text-v2:0"},
                    }
                ]
            )

    def test_mixed_chat_and_embedding_in_same_batch(self):
        """Chat and embedding records in the same JSONL each take their path."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "chat-1",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                        "messages": [{"role": "user", "content": "Hi"}],
                        "max_tokens": 5,
                    },
                },
                {
                    "custom_id": "embed-1",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {
                        "model": "bedrock/amazon.titan-embed-text-v2:0",
                        "input": "Hi",
                    },
                },
            ]
        )

        assert result[0]["recordId"] == "chat-1"
        assert "messages" in result[0]["modelInput"]
        assert result[0]["modelInput"]["anthropic_version"] == "bedrock-2023-05-31"

        assert result[1]["recordId"] == "embed-1"
        assert result[1]["modelInput"] == {"inputText": "Hi"}

    def test_unsupported_embedding_model_raises_not_implemented(self):
        """Cohere/Nova/Titan-G1 embed get a clear NotImplementedError, not a corrupt body."""
        import pytest

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        for unsupported_model in (
            "bedrock/cohere.embed-english-v3",
            "bedrock/amazon.titan-embed-text-v1",
            "bedrock/amazon.titan-embed-image-v1",
            "bedrock/amazon.nova-2-multimodal-embeddings-v1:0",
        ):
            with pytest.raises(NotImplementedError, match="titan-embed-text-v2"):
                config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
                    [
                        {
                            "custom_id": "e1",
                            "method": "POST",
                            "url": "/v1/embeddings",
                            "body": {"model": unsupported_model, "input": "Hi"},
                        }
                    ]
                )

    def test_titan_v2_model_name_variants_route_correctly(self):
        """All common Titan v2 model id shapes route through the embedding path."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        for model_id in (
            "amazon.titan-embed-text-v2:0",
            "bedrock/amazon.titan-embed-text-v2:0",
            "us.amazon.titan-embed-text-v2:0",
            "bedrock/us.amazon.titan-embed-text-v2:0",
        ):
            result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [
                    {
                        "custom_id": "e1",
                        "method": "POST",
                        "url": "/v1/embeddings",
                        "body": {"model": model_id, "input": "Hi"},
                    }
                ]
            )
            assert result[0]["modelInput"] == {"inputText": "Hi"}, (
                f"model id {model_id} did not route to Titan v2 embedding path"
            )

    def test_pretokenized_input_list_of_ints_raises(self):
        """`input: List[int]` (pre-tokenized) is rejected, not silently mis-shaped."""
        import pytest

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        with pytest.raises((NotImplementedError, ValueError), match=r"pre-tokenized|one input per"):
            config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [
                    {
                        "custom_id": "e1",
                        "method": "POST",
                        "url": "/v1/embeddings",
                        "body": {
                            "model": "bedrock/amazon.titan-embed-text-v2:0",
                            "input": [1, 2, 3],
                        },
                    }
                ]
            )

    def test_pretokenized_single_wrapped_list_raises(self):
        """`input: List[List[int]]` with one element is rejected as pre-tokenized."""
        import pytest

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        with pytest.raises(NotImplementedError, match="pre-tokenized"):
            config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
                [
                    {
                        "custom_id": "e1",
                        "method": "POST",
                        "url": "/v1/embeddings",
                        "body": {
                            "model": "bedrock/amazon.titan-embed-text-v2:0",
                            "input": [[1, 2, 3]],
                        },
                    }
                ]
            )

    def test_record_with_both_input_and_messages_routes_to_chat(self):
        """If a record has both fields, chat wins (safer default - see helper docstring)."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "ambiguous-1",
                    "body": {
                        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                        "messages": [{"role": "user", "content": "Hi"}],
                        "input": "this should be ignored by chat path",
                        "max_tokens": 5,
                    },
                }
            ]
        )

        assert "messages" in result[0]["modelInput"]
        assert "inputText" not in result[0]["modelInput"]

    def test_titan_v2_marker_boundary_rejects_lookalikes(self):
        """The marker must end at `:`, `/`, or end-of-string to avoid false positives."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        # Look-alikes that must NOT route through the Titan v2 path
        for model in (
            "bedrock/amazon.titan-embed-text-v20:0",
            "bedrock/amazon.titan-embed-text-v2-experimental:0",
            "bedrock/amazon.titan-embed-text-v2foo",
        ):
            assert not BedrockFilesConfig._is_titan_v2_embed_model(model), (
                f"{model} unexpectedly matched the Titan v2 marker"
            )

        # Real Titan v2 ids that MUST match
        for model in (
            "amazon.titan-embed-text-v2:0",
            "bedrock/amazon.titan-embed-text-v2:0",
            "us.amazon.titan-embed-text-v2:0",
            "arn:aws:bedrock:us-east-1:123:foundation-model/amazon.titan-embed-text-v2:0",
        ):
            assert BedrockFilesConfig._is_titan_v2_embed_model(model), (
                f"{model} unexpectedly missed the Titan v2 marker"
            )

    def test_titan_v2_accepted_when_registry_schema_field_matches(self, mocker):
        """Registry-driven happy path: nested
        `provider_specific_entry.bedrock_invocation_schema == "titan_v2"`
        is the authoritative signal."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": {"bedrock_invocation_schema": "titan_v2"}},
        )
        assert BedrockFilesConfig._is_titan_v2_embed_model("amazon.titan-embed-text-v2:0")

    def test_titan_v2_rejected_when_registry_schema_field_differs(self, mocker):
        """Registry resolves with a different schema value (e.g. a hypothetical
        Cohere Embed entry) -> reject. Registry is authoritative; no substring
        second-chance for ids the registry knows."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": {"bedrock_invocation_schema": "cohere_v3"}},
        )
        # Even though the model id looks like Titan v2, the registry says
        # otherwise and we trust it.
        assert not BedrockFilesConfig._is_titan_v2_embed_model("amazon.titan-embed-text-v2:0")

    def test_titan_v2_falls_back_to_marker_when_registry_lacks_schema_field(self, mocker):
        """Registry resolves but the entry has no
        `provider_specific_entry.bedrock_invocation_schema` field yet (e.g.
        a stale local registry) -> fall through to substring."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        # No provider_specific_entry at all
        mocker.patch(
            "litellm.get_model_info",
            return_value={"mode": "embedding"},
        )
        assert BedrockFilesConfig._is_titan_v2_embed_model("amazon.titan-embed-text-v2:0")

        # provider_specific_entry present but missing the schema key
        mocker.patch(
            "litellm.get_model_info",
            return_value={
                "mode": "embedding",
                "provider_specific_entry": {"unrelated": "value"},
            },
        )
        assert BedrockFilesConfig._is_titan_v2_embed_model("amazon.titan-embed-text-v2:0")

    def test_titan_v2_accepted_when_registry_silent(self, mocker):
        """Marker-only match is fine for ids the registry can't resolve
        (cross-region profile prefixes, ARN forms)."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        mocker.patch("litellm.get_model_info", side_effect=Exception("not mapped"))
        assert BedrockFilesConfig._is_titan_v2_embed_model("us.amazon.titan-embed-text-v2:0")
        assert BedrockFilesConfig._is_titan_v2_embed_model(
            "arn:aws:bedrock:us-east-1:123:foundation-model/amazon.titan-embed-text-v2:0"
        )

    def test_lookup_provider_specific_field_helper(self, mocker):
        """Direct coverage of the nested registry field helper."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        # Happy path: returns the nested field's string value
        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": {"bedrock_invocation_schema": "titan_v2"}},
        )
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "bedrock_invocation_schema") == "titan_v2"

        # Registry raises -> None
        mocker.patch("litellm.get_model_info", side_effect=Exception("not mapped"))
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "any") is None

        # Registry returns non-dict -> None
        mocker.patch("litellm.get_model_info", return_value="not a dict")
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "any") is None

        # Registry returns dict without provider_specific_entry -> None
        mocker.patch("litellm.get_model_info", return_value={"mode": "embedding"})
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "bedrock_invocation_schema") is None

        # provider_specific_entry exists but isn't a dict -> None
        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": "not a dict"},
        )
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "bedrock_invocation_schema") is None

        # provider_specific_entry dict missing the requested field -> None
        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": {"unrelated": "x"}},
        )
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "bedrock_invocation_schema") is None

        # Non-string nested value -> None
        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": {"bedrock_invocation_schema": 42}},
        )
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "bedrock_invocation_schema") is None

        # Empty-string nested value -> None
        mocker.patch(
            "litellm.get_model_info",
            return_value={"provider_specific_entry": {"bedrock_invocation_schema": ""}},
        )
        assert BedrockFilesConfig._lookup_provider_specific_field("anything", "bedrock_invocation_schema") is None

    def test_classify_batch_record_helper(self):
        """Helper classifies by `url` first, then by body shape."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.llms.bedrock import BedrockBatchRecordKind

        assert (
            BedrockFilesConfig._classify_batch_record({"url": "/v1/embeddings", "body": {"input": "x"}})
            is BedrockBatchRecordKind.EMBEDDING
        )
        # body-only fallback
        assert BedrockFilesConfig._classify_batch_record({"body": {"input": "x"}}) is BedrockBatchRecordKind.EMBEDDING
        # chat shape
        assert (
            BedrockFilesConfig._classify_batch_record({"url": "/v1/chat/completions", "body": {"messages": []}})
            is BedrockBatchRecordKind.CHAT
        )
        # ambiguous body without any recognized key is treated as chat
        assert BedrockFilesConfig._classify_batch_record({"body": {}}) is BedrockBatchRecordKind.CHAT

    @pytest.mark.parametrize("body", ["not a mapping", ["messages"], 7, None], ids=["str", "list", "int", "missing"])
    def test_classify_batch_record_falls_back_to_chat_for_non_mapping_body(self, body):
        """A malformed body must not crash the whole upload during classification.

        Chat is the only kind whose transformer tolerates an unexpected shape and
        raises a readable error; routing a non-mapping body anywhere else would
        blow up on attribute access before the caller sees which record is bad.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.llms.bedrock import BedrockBatchRecordKind

        record = {"body": body} if body is not None else {}
        assert BedrockFilesConfig._classify_batch_record(record) is BedrockBatchRecordKind.CHAT

    def test_embedding_kind_is_rejected_by_the_chat_normalizer(self):
        """Embeddings have no chat equivalent, so the normalizer refuses them outright.

        The caller routes embeddings to the Titan transformer before ever getting
        here; this guard is what keeps a future caller from quietly shipping an
        embedding body through the chat path.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.llms.bedrock import BedrockBatchRecordKind

        with pytest.raises(ValueError, match="do not have a chat-completion equivalent"):
            BedrockFilesConfig._transform_batch_body_to_chat_body(
                {"model": "bedrock/amazon.titan-embed-text-v2:0", "input": "hi"},
                BedrockBatchRecordKind.EMBEDDING,
                drop_params=False,
            )

    def test_explicit_chat_url_with_input_body_short_circuits_to_chat(self):
        """Explicit url=/v1/chat/completions wins even if body looks like embedding.

        Without this short-circuit, a chat record whose body happens to carry
        `input` (and no `messages`) would be mis-routed to the embedding
        transformer, corrupting the modelInput.
        """
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.llms.bedrock import BedrockBatchRecordKind

        # Direct helper assertion
        assert (
            BedrockFilesConfig._classify_batch_record(
                {
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                        "input": "this would mis-route under the old precedence",
                    },
                }
            )
            is BedrockBatchRecordKind.CHAT
        )

        # End-to-end: a record like this routes through the chat path. We
        # just need to make sure we DON'T silently produce an inputText
        # body and call it a chat completion.
        config = BedrockFilesConfig()
        result = config.transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "explicit-chat-with-input",
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                        "messages": [{"role": "user", "content": "Hi"}],
                        "input": "should not become inputText",
                        "max_tokens": 5,
                    },
                }
            ]
        )

        model_input = result[0]["modelInput"]
        assert "inputText" not in model_input, "explicit chat URL must not produce an embedding-shaped modelInput"

    def test_coerce_embedding_input_helper_isolated(self):
        """Direct coverage of the extracted input-normalization helper."""
        import pytest

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        # Happy paths
        assert BedrockFilesConfig._coerce_embedding_input_to_string("hello") == "hello"
        assert BedrockFilesConfig._coerce_embedding_input_to_string(["hello"]) == "hello"

        # Error paths
        with pytest.raises(ValueError, match="missing required `input`"):
            BedrockFilesConfig._coerce_embedding_input_to_string(None, model="m")
        with pytest.raises(ValueError, match="one input per JSONL record"):
            BedrockFilesConfig._coerce_embedding_input_to_string(["a", "b"])
        # A multi-element list of ints is rejected as "one input per JSONL
        # record" too - we can't tell if it's pre-tokenized or "3 strings"
        # without more context, so the most-actionable error wins.
        with pytest.raises(ValueError, match="one input per JSONL record"):
            BedrockFilesConfig._coerce_embedding_input_to_string([1, 2, 3])
        # Single-element list wrapping a token list -> pre-tokenized error.
        with pytest.raises(NotImplementedError, match="pre-tokenized"):
            BedrockFilesConfig._coerce_embedding_input_to_string([[1, 2, 3]])
        # Single-element list wrapping a bare int -> pre-tokenized error.
        with pytest.raises(NotImplementedError, match="pre-tokenized"):
            BedrockFilesConfig._coerce_embedding_input_to_string([42])
        with pytest.raises(ValueError, match="must be a string"):
            BedrockFilesConfig._coerce_embedding_input_to_string({"unsupported": True})

    def test_other_non_embedding_urls_do_not_route_to_embeddings(self):
        """An `input` body only means "embedding" when the url says so."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.llms.bedrock import BedrockBatchRecordKind

        # /v1/completions (legacy completions endpoint)
        assert (
            BedrockFilesConfig._classify_batch_record({"url": "/v1/completions", "body": {"input": "x"}})
            is BedrockBatchRecordKind.TEXT_COMPLETION
        )
        assert (
            BedrockFilesConfig._classify_batch_record({"url": "/v1/responses", "body": {"input": "x"}})
            is BedrockBatchRecordKind.RESPONSES
        )
        # Arbitrary unknown url - caller's explicit signal still wins
        assert (
            BedrockFilesConfig._classify_batch_record({"url": "/v1/moderations", "body": {"input": "x"}})
            is BedrockBatchRecordKind.CHAT
        )


class TestBedrockBatchNonChatEndpointRecords:
    """`/v1/completions` and `/v1/responses` JSONL records (issue #35639).

    Bedrock batch `modelInput` is always the model's InvokeModel/Converse body,
    so a record shaped for another OpenAI endpoint has to be normalized to chat
    completions first. Before this normalization every record below either
    raised `BadRequestError` at `POST /v1/files` (Anthropic, Nova) or silently
    shipped an empty `messages` list to AWS (passthrough providers).
    """

    ANTHROPIC_MODEL = "bedrock/us.anthropic.claude-sonnet-4-6"
    NOVA_MODEL = "bedrock/us.amazon.nova-pro-v1:0"
    PASSTHROUGH_MODEL = "bedrock/openai.gpt-oss-120b-1:0"

    def _transform(self, record: dict) -> dict:
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content([record])
        assert len(result) == 1
        assert result[0]["recordId"] == record["custom_id"]
        return result[0]["modelInput"]

    def test_anthropic_text_completion_record_wraps_prompt(self):
        model_input = self._transform(
            {
                "custom_id": "1",
                "method": "POST",
                "url": "/v1/completions",
                "body": {
                    "model": self.ANTHROPIC_MODEL,
                    "prompt": "Summarize the following call transcript",
                    "max_tokens": 64,
                },
            }
        )

        assert model_input == {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Summarize the following call transcript"}],
                }
            ],
            "max_tokens": 64,
            "anthropic_version": "bedrock-2023-05-31",
        }

    def test_anthropic_text_completion_record_keeps_every_prompt_in_a_list(self):
        model_input = self._transform(
            {
                "custom_id": "2",
                "method": "POST",
                "url": "/v1/completions",
                "body": {
                    "model": self.ANTHROPIC_MODEL,
                    "prompt": ["first prompt", "second prompt"],
                    "max_tokens": 8,
                },
            }
        )

        # Consecutive user messages are merged by the Anthropic transform, the
        # same way they are on the real-time path.
        assert model_input["messages"] == [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first prompt"},
                    {"type": "text", "text": "second prompt"},
                ],
            }
        ]
        assert "prompt" not in model_input

    def test_anthropic_responses_record_wraps_string_input(self):
        model_input = self._transform(
            {
                "custom_id": "3",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": self.ANTHROPIC_MODEL,
                    "input": "hi",
                    "max_output_tokens": 16,
                },
            }
        )

        assert model_input == {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            "max_tokens": 16,
            "anthropic_version": "bedrock-2023-05-31",
        }
        assert "tools" not in model_input, "an empty tools array must not be shipped to Bedrock"

    def test_responses_record_refuses_a_message_without_a_role_like_real_time(self):
        from litellm.exceptions import MissingResponsesMessageRoleError

        with pytest.raises(MissingResponsesMessageRoleError) as refused:
            self._transform(
                {
                    "custom_id": "3",
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": {"model": self.ANTHROPIC_MODEL, "input": [{"content": "Say hi in two words."}]},
                }
            )

        assert refused.value.param == "input[0].role"

    def test_anthropic_responses_record_maps_instructions_and_input_items(self):
        """The Responses-specific params go through the same bridge as real time."""
        model_input = self._transform(
            {
                "custom_id": "4",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": self.ANTHROPIC_MODEL,
                    "instructions": "be terse",
                    "input": [
                        {"role": "user", "content": "what is 2+2?"},
                        {"role": "assistant", "content": "4"},
                        {"role": "user", "content": "and 3+3?"},
                    ],
                    "max_output_tokens": 32,
                    "temperature": 0.2,
                },
            }
        )

        assert model_input["system"] == [{"type": "text", "text": "be terse"}]
        assert model_input["max_tokens"] == 32
        assert model_input["temperature"] == 0.2
        assert [message["role"] for message in model_input["messages"]] == [
            "user",
            "assistant",
            "user",
        ]
        assert model_input["messages"][-1]["content"] == [{"type": "text", "text": "and 3+3?"}]
        assert "input" not in model_input
        assert "max_output_tokens" not in model_input

    def test_anthropic_responses_record_accepts_a_function_tool_without_strict(self):
        """Clients omit the SDK's required `strict`; the record is forwarded like real time, not validated."""
        parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
        model_input = self._transform(
            {
                "custom_id": "4a",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": self.ANTHROPIC_MODEL,
                    "input": "Weather in Paris?",
                    "tools": [{"type": "function", "name": "get_weather", "parameters": parameters}],
                },
            }
        )

        assert model_input["messages"][0]["content"] == [{"type": "text", "text": "Weather in Paris?"}]
        tool = model_input["tools"][0]
        function = tool.get("function", tool)
        assert (function["name"], function.get("parameters", function.get("input_schema"))) == (
            "get_weather",
            parameters,
        )

    @pytest.mark.parametrize(
        ("url", "body"),
        [
            (
                "/v1/responses",
                {"input": [{"role": "developer", "content": "be terse"}, {"role": "user", "content": "ping"}]},
            ),
            (
                "/v1/chat/completions",
                {"messages": [{"role": "developer", "content": "be terse"}, {"role": "user", "content": "ping"}]},
            ),
        ],
        ids=["responses", "chat"],
    )
    def test_anthropic_developer_role_becomes_the_system_prompt_like_real_time(self, url, body):
        model_input = self._transform(
            {"custom_id": "4c", "method": "POST", "url": url, "body": {"model": self.ANTHROPIC_MODEL, **body}}
        )

        assert model_input["system"] == [{"type": "text", "text": "be terse"}]
        assert [message["role"] for message in model_input["messages"]] == ["user"]

    def test_responses_record_keeps_metadata(self):
        """`metadata` reaches the bridge, which reads it as its own kwarg."""
        model_input = self._transform(
            {
                "custom_id": "4b",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": self.PASSTHROUGH_MODEL,
                    "input": "hi",
                    "metadata": {"tenant": "acct-1"},
                },
            }
        )

        assert model_input["metadata"] == {"tenant": "acct-1"}

    @pytest.mark.parametrize("model_attr", ["ANTHROPIC_MODEL", "NOVA_MODEL"], ids=["anthropic", "nova"])
    def test_modelled_providers_do_not_smuggle_metadata_into_the_bedrock_body(self, model_attr):
        """Providers with a real InvokeModel schema leave `metadata` out of `modelInput`.

        Batch `modelInput` has to match the model's own InvokeModel body, and
        neither the Anthropic messages body nor the Nova body has a field for
        arbitrary caller labels. Nova in particular answers `400 Malformed input
        request` for any key it does not recognize, so translating `metadata`
        into the Converse-level `requestMetadata` would fail the record rather
        than preserve the labels. The passthrough providers keep it because
        their body is the OpenAI request itself.
        """
        model_input = self._transform(
            {
                "custom_id": "4c",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": getattr(self, model_attr),
                    "input": "hi",
                    "max_output_tokens": 8,
                    "metadata": {"tenant": "acct-1"},
                },
            }
        )

        assert "metadata" not in model_input
        assert "requestMetadata" not in model_input

    def test_nova_record_request_metadata_stays_out_of_the_bedrock_body(self):
        model_input = self._transform(
            {
                "custom_id": "4d",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": self.NOVA_MODEL,
                    "messages": [{"role": "user", "content": "hi"}],
                    "requestMetadata": {"ticket": "b\u00a0c"},
                },
            }
        )

        assert "requestMetadata" not in model_input
        assert model_input["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]

    @pytest.mark.parametrize(
        "body",
        [
            {"prompt": "hi"},
            {"input": "hi"},
        ],
        ids=["prompt", "input"],
    )
    def test_nova_converse_record_wraps_prompt_and_input(self, body):
        url = "/v1/completions" if "prompt" in body else "/v1/responses"
        model_input = self._transform(
            {
                "custom_id": "5",
                "method": "POST",
                "url": url,
                "body": {"model": self.NOVA_MODEL, **body},
            }
        )

        assert model_input["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]

    @pytest.mark.parametrize(
        "body",
        [
            {"prompt": "hi"},
            {"input": "hi"},
        ],
        ids=["prompt", "input"],
    )
    def test_passthrough_provider_record_no_longer_emits_empty_messages(self, body):
        """The passthrough branch used to emit `{"messages": [], "prompt": ...}`.

        That shape is accepted by `POST /v1/files`, so the whole batch job was
        submitted to AWS and only failed there.
        """
        url = "/v1/completions" if "prompt" in body else "/v1/responses"
        model_input = self._transform(
            {
                "custom_id": "6",
                "method": "POST",
                "url": url,
                "body": {"model": self.PASSTHROUGH_MODEL, **body},
            }
        )

        # Asserted on the serialized form, since the passthrough branch hands
        # `messages` straight to S3 without a per-provider transform.
        assert json.loads(json.dumps(model_input)) == {"messages": [{"role": "user", "content": "hi"}]}

    def test_mixed_endpoints_in_one_file_keep_their_own_shapes(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [
                {
                    "custom_id": "chat",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": self.ANTHROPIC_MODEL,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                    },
                },
                {
                    "custom_id": "text",
                    "url": "/v1/completions",
                    "body": {"model": self.ANTHROPIC_MODEL, "prompt": "hi", "max_tokens": 4},
                },
                {
                    "custom_id": "responses",
                    "url": "/v1/responses",
                    "body": {"model": self.ANTHROPIC_MODEL, "input": "hi", "max_output_tokens": 4},
                },
                {
                    "custom_id": "embedding",
                    "url": "/v1/embeddings",
                    "body": {"model": "bedrock/amazon.titan-embed-text-v2:0", "input": "hi"},
                },
            ]
        )

        assert [record["recordId"] for record in result] == [
            "chat",
            "text",
            "responses",
            "embedding",
        ]
        for record in result[:3]:
            assert record["modelInput"]["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        assert result[3]["modelInput"] == {"inputText": "hi"}

    @pytest.mark.parametrize(
        ("url", "expected_message"),
        [
            ("/v1/completions", "missing required `prompt` field"),
            ("/v1/responses", "missing required `input` field"),
        ],
    )
    def test_missing_required_field_raises_actionable_error(self, url, expected_message):
        with pytest.raises(ValueError, match=expected_message):
            self._transform(
                {
                    "custom_id": "7",
                    "method": "POST",
                    "url": url,
                    "body": {"model": self.ANTHROPIC_MODEL, "max_tokens": 4},
                }
            )

    def test_prompt_body_without_url_is_still_wrapped(self):
        """A record can omit `url`; the body shape then decides."""
        model_input = self._transform(
            {
                "custom_id": "8",
                "body": {"model": self.ANTHROPIC_MODEL, "prompt": "hi", "max_tokens": 4},
            }
        )

        assert model_input["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]

    def test_messages_win_over_prompt_when_url_is_absent(self):
        model_input = self._transform(
            {
                "custom_id": "9",
                "body": {
                    "model": self.ANTHROPIC_MODEL,
                    "messages": [{"role": "user", "content": "from messages"}],
                    "prompt": "from prompt",
                    "max_tokens": 4,
                },
            }
        )

        assert model_input["messages"] == [{"role": "user", "content": [{"type": "text", "text": "from messages"}]}]


class TestBedrockBatchAnthropicRowParams:
    """Anthropic batch rows get the OpenAI-to-Anthropic param mapping a real-time request gets.

    Bedrock batch `modelInput` is the InvokeModel body, so a row's OpenAI params
    (`tools`, `reasoning_effort`, `max_tokens`, ...) have to be mapped the way
    `get_optional_params` maps them for `bedrock/invoke/...` at request time.
    Before that, the Anthropic branch wrote the row params into the body as
    sent, and Bedrock failed every record carrying a function tool
    (`tool type 'function' is not supported`) or a reasoning tier
    (`reasoning_effort: Extra inputs are not permitted`).
    """

    MODEL = "bedrock/us.anthropic.claude-sonnet-4-6"
    PARAMETERS = {"type": "object", "properties": {"city": {"type": "string"}}}

    def _transform(self, url: str, body: dict, model: str = MODEL, target_model: str = "") -> dict:
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        record = {"custom_id": "row-1", "method": "POST", "url": url, "body": {"model": model, **body}}
        result = BedrockFilesConfig().transform_openai_jsonl_content_to_bedrock_jsonl_content(
            [record], target_model=target_model
        )
        assert len(result) == 1
        return result[0]["modelInput"]

    @pytest.mark.parametrize(
        ("url", "body"),
        [
            (
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Weather in Paris?"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": PARAMETERS}}],
                },
            ),
            (
                "/v1/responses",
                {
                    "input": "Weather in Paris?",
                    "tools": [{"type": "function", "name": "get_weather", "parameters": PARAMETERS}],
                },
            ),
        ],
        ids=["chat", "responses"],
    )
    def test_function_tools_become_anthropic_tools(self, url, body):
        model_input = self._transform(url, body)

        (tool,) = model_input["tools"]
        assert (tool["name"], tool["input_schema"]) == ("get_weather", self.PARAMETERS)
        assert "function" not in tool
        assert tool.get("type") != "function"

    @pytest.mark.parametrize("route_prefix", ["converse/", "invoke/"])
    @pytest.mark.parametrize(
        "deployment_model",
        ["bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0", "bedrock/us.anthropic.claude-sonnet-4-6"],
        ids=["budget", "adaptive"],
    )
    def test_route_prefixed_deployment_maps_like_the_plain_one(self, route_prefix, deployment_model):
        body = {
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": self.PARAMETERS}}],
            "reasoning_effort": "low",
            "max_tokens": 2048,
        }
        prefixed_model = deployment_model.replace("bedrock/", f"bedrock/{route_prefix}", 1)

        plain = self._transform("/v1/chat/completions", body, model="claude-batch", target_model=deployment_model)
        prefixed = self._transform("/v1/chat/completions", body, model="claude-batch", target_model=prefixed_model)

        assert prefixed == plain
        assert "input_schema" in prefixed["tools"][0]
        assert "reasoning_effort" not in prefixed

    @pytest.mark.parametrize(
        ("url", "body"),
        [
            (
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "17 * 23?"}], "reasoning_effort": "low"},
            ),
            ("/v1/responses", {"input": "17 * 23?", "reasoning": {"effort": "low"}}),
        ],
        ids=["chat", "responses"],
    )
    @pytest.mark.parametrize(
        ("model", "expected_tier"),
        [
            (
                "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                {"thinking": {"type": "enabled", "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET}},
            ),
            ("bedrock/us.anthropic.claude-sonnet-4-6", {"output_config": {"effort": "low"}}),
        ],
        ids=["budget", "adaptive"],
    )
    def test_reasoning_effort_becomes_thinking(self, model, expected_tier, url, body):
        from litellm.utils import get_optional_params

        model_input = self._transform(url, body, model=model)
        real_time = get_optional_params(
            model=model.removeprefix("bedrock/"),
            custom_llm_provider="bedrock",
            messages=[{"role": "user", "content": "17 * 23?"}],
            reasoning_effort="low",
        )

        assert "reasoning_effort" not in model_input
        assert {k: model_input[k] for k in expected_tier} == expected_tier
        assert (model_input["thinking"], model_input.get("output_config")) == (
            real_time["thinking"],
            real_time.get("output_config"),
        )

    @pytest.mark.parametrize(
        "response_format",
        [
            {"type": "json_object"},
            {"type": "json_schema", "json_schema": {"name": "weather", "schema": PARAMETERS}},
        ],
        ids=["json_object", "json_schema"],
    )
    def test_response_format_rows_keep_json_mode_out_of_the_body(self, response_format):
        model_input = self._transform(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Weather in Paris?"}], "response_format": response_format},
        )

        assert "json_mode" not in model_input
        assert "response_format" not in model_input
        assert ("output_config" in model_input) == (response_format["type"] == "json_schema")

    @pytest.mark.parametrize(
        ("model", "native_output"),
        [("bedrock/us.anthropic.claude-sonnet-5-5", False), (MODEL, True)],
        ids=["opt_in_native_output_model", "native_output_model"],
    )
    def test_thinking_json_schema_rows_use_native_output_only_on_models_that_always_take_it(
        self, local_model_cost_map, model, native_output
    ):
        model_input: Final = self._transform(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "thinking": {"type": "adaptive"},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "weather", "schema": self.PARAMETERS},
                },
            },
            model=model,
        )
        tool_names: Final = frozenset(tool["name"] for tool in model_input.get("tools", []))

        assert ("format" in model_input.get("output_config", {})) is native_output
        assert (tool_names == {"json_tool_call"}) is not native_output

    @pytest.mark.parametrize(
        ("model", "native_over_the_limit"),
        [(MODEL, True), ("bedrock/us.anthropic.claude-opus-5-5", False), ("bedrock/anthropic.claude-mythos-5-2", True)],
        ids=["already_native_model", "native_by_default_model", "already_native_model_with_a_chat_only_default"],
    )
    @pytest.mark.parametrize("over_the_limit", [False, True], ids=["at_the_limit", "over_the_limit"])
    def test_only_native_by_default_models_send_json_schemas_wider_than_the_limit_through_the_json_tool(
        self, local_model_cost_map, model, native_over_the_limit, over_the_limit
    ):
        native_output: Final = native_over_the_limit or not over_the_limit
        field_names: Final = tuple(
            f"field_{index:03d}" for index in range(BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES + over_the_limit)
        )
        wide_schema: Final = {
            "type": "object",
            "properties": {name: {"type": "string"} for name in field_names},
            "required": list(field_names),
            "additionalProperties": False,
        }
        model_input: Final = self._transform(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Describe a ceramic coffee mug"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "wide", "schema": wide_schema}},
            },
            model=model,
        )
        tool_names: Final = frozenset(tool["name"] for tool in model_input.get("tools", []))

        assert ("format" in model_input.get("output_config", {})) is native_output
        assert (tool_names == {"json_tool_call"}) is not native_output

    @pytest.mark.parametrize(
        ("model", "native_output"),
        [("bedrock/us.anthropic.claude-opus-5", True), ("bedrock/anthropic.claude-opus-5", False)],
        ids=["profile_native_on_main", "bare_row_native_only_on_chat"],
    )
    def test_json_schema_rows_take_native_output_only_where_batch_already_did(
        self, local_model_cost_map, model, native_output
    ):
        model_input: Final = self._transform(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "weather", "schema": self.PARAMETERS},
                },
            },
            model=model,
        )
        tool_names: Final = frozenset(tool["name"] for tool in model_input.get("tools", []))

        assert ("format" in model_input.get("output_config", {})) is native_output
        assert (tool_names == {"json_tool_call"}) is not native_output

    def test_a_deployment_opt_out_sends_uploaded_json_schema_rows_through_the_json_tool(self, local_model_cost_map):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        record: Final = {
            "custom_id": "row-1",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": self.MODEL,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "weather", "schema": self.PARAMETERS},
                },
            },
        }
        request: Final = BedrockFilesConfig().transform_create_file_request(
            model=self.MODEL,
            create_file_data={
                "file": ("batch.jsonl", json.dumps(record).encode(), "application/jsonl"),
                "purpose": "batch",
            },
            optional_params={
                "aws_access_key_id": "test-key-id",
                "aws_secret_access_key": "test-secret",
                "aws_region_name": "us-west-2",
            },
            litellm_params={
                "s3_bucket_name": "litellm-batch-bucket",
                "litellm_metadata": {"model_info": {"supports_bedrock_native_structured_output": False}},
            },
        )
        assert isinstance(request, dict)
        model_input: Final = json.loads(request["data"].splitlines()[0])["modelInput"]

        assert "format" not in model_input.get("output_config", {})
        assert [tool["name"] for tool in model_input["tools"]] == ["json_tool_call"]

    def test_provider_native_params_still_pass_through(self):
        model_input = self._transform(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "top_k": 5},
        )

        assert (model_input["top_k"], model_input["max_tokens"]) == (5, 20)

    def test_unsupported_openai_param_fails_the_row_like_real_time(self):
        from litellm.exceptions import UnsupportedParamsError

        with pytest.raises(UnsupportedParamsError, match="logprobs"):
            self._transform("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "logprobs": True})

    def test_row_level_drop_params_drops_the_unsupported_param(self):
        model_input = self._transform(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "drop_params": True},
        )

        assert "logprobs" not in model_input
        assert "drop_params" not in model_input

    def test_row_level_allowed_openai_params_keeps_the_param(self):
        model_input = self._transform(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "allowed_openai_params": ["logprobs"]},
        )

        assert model_input["logprobs"] is True
        assert "allowed_openai_params" not in model_input

    def test_chat_record_metadata_stays_out_of_the_body(self):
        model_input = self._transform(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "metadata": {"tenant": "acct-1"}},
        )

        assert "metadata" not in model_input


class TestBedrockFileDeletion:
    S3_URI: Final = "s3://my-bucket/litellm-bedrock-files-model-abc.jsonl"
    URL: Final = "https://s3.us-west-2.amazonaws.com/my-bucket/litellm-bedrock-files-model-abc.jsonl"

    def test_interleaved_deletions_keep_their_own_file_ids(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        config: Final = BedrockFilesConfig()
        params: Final = {
            "aws_access_key_id": "AKIAEXAMPLE",
            "aws_secret_access_key": "test-secret",
            "aws_region_name": "us-west-2",
        }
        file_ids: Final = (self.S3_URI, "s3://my-bucket/litellm-bedrock-files-model-second.jsonl")
        for file_id in file_ids:
            config.transform_delete_file_request(file_id=file_id, optional_params={}, litellm_params=params)

        deleted: Final = tuple(
            config.transform_delete_file_response(
                raw_response=httpx.Response(204),
                logging_obj=MagicMock(model_call_details={"additional_args": {"file_id": file_id}}),
                litellm_params=params,
            ).id
            for file_id in file_ids
        )

        assert deleted == file_ids

    def test_delete_file_sends_signed_delete_and_returns_matching_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx2 as httpx
        import respx

        import litellm
        from litellm.llms.custom_httpx.http_handler import HTTPHandler

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        with respx.mock, closing(HTTPHandler()) as client:
            route: Final = respx.delete(self.URL).mock(return_value=httpx.Response(204))
            deleted: Final = litellm.file_delete(
                file_id=self.S3_URI,
                custom_llm_provider="bedrock",
                client=client,
                aws_access_key_id="AKIAEXAMPLE",
                aws_secret_access_key="test-secret",
                aws_region_name="us-west-2",
            )
        assert route.call_count == 1
        request: Final = route.calls[0].request
        assert request.content == b""
        signed: Final = AWSRequest(
            method="DELETE",
            url=self.URL,
            headers={
                "X-Amz-Date": request.headers["X-Amz-Date"],
                "X-Amz-Content-SHA256": request.headers["X-Amz-Content-SHA256"],
            },
        )
        signed.context["timestamp"] = request.headers["X-Amz-Date"]
        auth: Final = S3SigV4Auth(Credentials("AKIAEXAMPLE", "test-secret"), "s3", "us-west-2")
        signature: Final = auth.signature(auth.string_to_sign(signed, auth.canonical_request(signed)), signed)
        assert request.headers["Authorization"].endswith(f"Signature={signature}")
        assert deleted.id == self.S3_URI and deleted.deleted is True

    @pytest.mark.asyncio
    async def test_adelete_file_propagates_s3_errors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx2 as httpx
        import respx

        import litellm
        from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
        async with AsyncExitStack() as stack:
            client: Final = AsyncHTTPHandler()
            stack.push_async_callback(client.close)
            with respx.mock:
                route: Final = respx.delete(self.URL).mock(
                    return_value=httpx.Response(403, content=b"<Error><Code>AccessDenied</Code></Error>")
                )
                from litellm.llms.bedrock.common_utils import BedrockError

                with pytest.raises(BedrockError, match="AccessDenied"):
                    await litellm.afile_delete(
                        file_id=self.S3_URI,
                        custom_llm_provider="bedrock",
                        client=client,
                        aws_access_key_id="AKIAEXAMPLE",
                        aws_secret_access_key="test-secret",
                        aws_region_name="us-west-2",
                    )
        assert route.call_count == 1

    @pytest.mark.parametrize(
        "file_id, message",
        [
            ("s3://other-bucket/litellm-bedrock-files-model-abc.jsonl", "configured storage bucket"),
            ("s3://my-bucket/private/data.jsonl", "LiteLLM-managed"),
        ],
    )
    def test_delete_rejects_untrusted_objects_before_signing(
        self, file_id: str, message: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        with pytest.raises(BedrockError, match=message) as rejection:
            BedrockFilesConfig().transform_delete_file_request(file_id=file_id, optional_params={}, litellm_params={})
        assert rejection.value.status_code == 400


class TestBedrockFileContentTransformation:
    """SigV4-signed S3 GetObject retrieval of Bedrock batch output files."""

    S3_URI = "s3://my-bucket/litellm-batch-outputs/job-123/input.jsonl.out"
    EXPECTED_URL = "https://s3.us-west-2.amazonaws.com/my-bucket/litellm-batch-outputs/job-123/input.jsonl.out"

    def _litellm_params(self) -> dict:
        return {
            "aws_access_key_id": "AKIAEXAMPLE",
            "aws_secret_access_key": "secret",
            "aws_region_name": "us-west-2",
        }

    def test_transform_file_content_request_signs_s3_get(self, monkeypatch):
        """The request transform must produce the S3 object URL plus SigV4 GET headers."""
        import hashlib

        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()

        url, params = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": self.S3_URI},
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == self.EXPECTED_URL
        assert params == {}

        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        content_hashes = {value for name, value in signed_headers.items() if name.lower() == "x-amz-content-sha256"}
        assert content_hashes == {hashlib.sha256(b"").hexdigest()}, (
            "GET has no payload, so the content hash must be the empty-body hash."
            " The header name is matched case-insensitively because botocore picks"
            " its own casing and HTTP header names are case-insensitive"
        )
        authorization = signed_headers["Authorization"]
        assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE/")
        assert "/us-west-2/s3/aws4_request" in authorization
        assert "x-amz-content-sha256" in authorization
        assert "X-Amz-Date" in signed_headers

    def test_transform_retrieve_file_request_adds_unsigned_range(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        url, params = BedrockFilesConfig().transform_retrieve_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == self.EXPECTED_URL
        assert params == {}
        assert litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]["Range"] == "bytes=0-0"

    @pytest.mark.parametrize(
        ("file_id", "purpose"),
        [
            ("s3://my-bucket/litellm-batch-outputs/job-123/output.jsonl", "batch_output"),
            ("s3://my-bucket/litellm-bedrock-files-job-123/input.jsonl", "batch"),
        ],
    )
    def test_transform_retrieve_file_response_parses_metadata(
        self, file_id: str, purpose: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        BedrockFilesConfig().transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )
        response = BedrockFilesConfig().transform_retrieve_file_response(
            raw_response=httpx.Response(
                206,
                headers={
                    "Content-Range": "bytes 0-0/4321",
                    "Last-Modified": "Wed, 21 Oct 2015 07:28:00 GMT",
                },
                request=httpx.Request("GET", file_id),
            ),
            logging_obj=MagicMock(),
            litellm_params=litellm_params,
        )

        assert response.id == file_id
        assert response.bytes == 4321
        assert response.created_at == 1445412480
        assert response.filename == file_id.rsplit("/", 1)[-1]
        assert response.purpose == purpose
        assert response.status == "processed"
        assert response.object == "file"

    @pytest.mark.parametrize(
        ("file_id", "purpose"),
        [
            pytest.param(
                "s3://out-bucket/outpfx/litellm-batch-outputs/job-123/x.jsonl.out",
                "batch_output",
                id="output-bucket",
            ),
            pytest.param(
                "s3://in-bucket/pfx/litellm-bedrock-files/job-123/input.jsonl",
                "batch",
                id="input-bucket-upload",
            ),
            pytest.param(
                "s3://in-bucket/pfx/litellm-batch-outputs/job-123/x.jsonl.out",
                "batch_output",
                id="input-bucket-output",
            ),
        ],
    )
    def test_transform_retrieve_file_response_uses_the_retrieved_bucket_prefix(
        self, file_id: str, purpose: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
        litellm_params: Final = _deployment_bucket_params(
            s3_bucket_name="in-bucket/pfx",
            s3_output_bucket_name="out-bucket/outpfx",
        )
        config: Final = BedrockFilesConfig()
        config.transform_retrieve_file_request(
            file_id=file_id,
            optional_params={},
            litellm_params=litellm_params,
        )
        response: Final = config.transform_retrieve_file_response(
            raw_response=httpx.Response(
                206,
                headers={"Content-Range": "bytes 0-0/1"},
                request=httpx.Request("GET", file_id),
            ),
            logging_obj=MagicMock(),
            litellm_params=litellm_params,
        )

        assert response.purpose == purpose

    def test_transform_retrieve_file_response_accepts_verified_empty_object(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        BedrockFilesConfig().transform_retrieve_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=litellm_params,
        )
        response = BedrockFilesConfig().transform_retrieve_file_response(
            raw_response=httpx.Response(
                416,
                content=b"<Error><Code>InvalidRange</Code><ActualObjectSize>0</ActualObjectSize></Error>",
                request=httpx.Request("GET", self.S3_URI),
            ),
            logging_obj=MagicMock(),
            litellm_params=litellm_params,
        )

        assert response.bytes == 0
        assert response.filename == "input.jsonl.out"
        assert response.purpose == "batch_output"

    def test_transform_retrieve_file_response_rejects_unverified_empty_object(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        BedrockFilesConfig().transform_retrieve_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=litellm_params,
        )
        with pytest.raises(BedrockError):
            BedrockFilesConfig().transform_retrieve_file_response(
                raw_response=httpx.Response(
                    416,
                    content=b"<Error><Code>InvalidRange</Code></Error>",
                    request=httpx.Request("GET", self.S3_URI),
                ),
                logging_obj=MagicMock(),
                litellm_params=litellm_params,
            )

    def test_transform_retrieve_file_response_uses_content_length_when_range_is_ignored(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        BedrockFilesConfig().transform_retrieve_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=litellm_params,
        )
        response = BedrockFilesConfig().transform_retrieve_file_response(
            raw_response=httpx.Response(
                200,
                headers={"Content-Length": "4321"},
                request=httpx.Request("GET", self.S3_URI),
            ),
            logging_obj=MagicMock(),
            litellm_params=litellm_params,
        )

        assert response.bytes == 4321

    def test_transform_retrieve_file_response_raises_on_s3_error(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        BedrockFilesConfig().transform_retrieve_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=litellm_params,
        )

        with pytest.raises(BedrockError, match="AccessDenied"):
            BedrockFilesConfig().transform_retrieve_file_response(
                raw_response=httpx.Response(
                    403,
                    content=b"<Error><Code>AccessDenied</Code></Error>",
                    request=httpx.Request("GET", self.S3_URI),
                ),
                logging_obj=MagicMock(),
                litellm_params=litellm_params,
            )

    def test_transform_file_content_request_decodes_unified_file_id(self, monkeypatch):
        """Base64 unified ids carrying llm_output_file_id must resolve to their S3 object."""
        import base64

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.utils import SpecialEnums

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        unified_file_id = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
            "application/json", "unified-id", "", self.S3_URI, "model-id"
        )
        encoded_file_id = base64.urlsafe_b64encode(unified_file_id.encode()).decode().rstrip("=")

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": encoded_file_id},
            optional_params={},
            litellm_params=self._litellm_params(),
        )

        assert url == self.EXPECTED_URL

    def test_transform_file_content_request_rejects_foreign_bucket(self, monkeypatch):
        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with pytest.raises(BedrockError, match="configured storage bucket") as rejection:
            BedrockFilesConfig().transform_file_content_request(
                file_content_request={"file_id": "s3://other-bucket/litellm-batch-outputs/job/x.jsonl.out"},
                optional_params={},
                litellm_params=self._litellm_params(),
            )

        assert rejection.value.status_code == 400

    def test_transform_file_content_request_rejects_unmanaged_key(self, monkeypatch):
        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with pytest.raises(BedrockError, match="LiteLLM-managed") as rejection:
            BedrockFilesConfig().transform_file_content_request(
                file_content_request={"file_id": "s3://my-bucket/private/x.jsonl"},
                optional_params={},
                litellm_params=self._litellm_params(),
            )

        assert rejection.value.status_code == 400

    def test_extract_s3_uri_rejects_non_managed_file_id(self):
        """A file id that is neither an s3:// URI nor a unified id must be rejected."""
        from litellm.llms.bedrock.files.transformation import (
            extract_s3_uri_from_file_id,
        )

        with pytest.raises(ValueError, match="managed LiteLLM S3 file id"):
            extract_s3_uri_from_file_id("file-1234567890")

    def test_transform_file_content_request_requires_configured_bucket(self, monkeypatch):
        """Without a bucket (on the call or in env), the request must fail
        before any S3 call rather than guessing a bucket from the file id."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)

        with pytest.raises(ValueError, match="S3 bucket_name is required"):
            BedrockFilesConfig().transform_file_content_request(
                file_content_request={"file_id": self.S3_URI},
                optional_params={},
                litellm_params=self._litellm_params(),
            )

    def test_transform_file_content_request_requires_file_id(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with pytest.raises(ValueError, match="file_id is required"):
            BedrockFilesConfig().transform_file_content_request(
                file_content_request={},
                optional_params={},
                litellm_params=self._litellm_params(),
            )

    def _deployment_params(self, **deployment_litellm_params) -> dict:
        """Deployment litellm_params funneled through ``CredentialLiteLLMParams``
        (the strict allowlist ``get_deployment_credentials_with_provider`` applies)
        the way the proxy hands them to retrieval, so a bucket field dropped from
        that allowlist fails these tests."""
        from litellm.types.router import CredentialLiteLLMParams

        credentials = CredentialLiteLLMParams(**deployment_litellm_params).model_dump(exclude_none=True)
        return {**self._litellm_params(), **credentials}

    def test_retrieves_from_distinct_output_bucket(self, monkeypatch):
        """Batch outputs can land in a separate s3_output_bucket_name. Retrieval
        must validate the file id against the output bucket too, not just the
        input bucket, or the very outputs the feature serves are unreachable.
        The params go through the production credential filter, so this fails
        if s3_output_bucket_name is dropped from that allowlist."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": "s3://out-bucket/litellm-batch-outputs/job/in.jsonl.out"},
            optional_params={},
            litellm_params=self._deployment_params(s3_bucket_name="in-bucket", s3_output_bucket_name="out-bucket"),
        )

        assert url == "https://s3.us-west-2.amazonaws.com/out-bucket/litellm-batch-outputs/job/in.jsonl.out"

    def test_output_bucket_falls_back_to_env(self, monkeypatch):
        """The output bucket resolves from AWS_S3_OUTPUT_BUCKET_NAME when the
        call has none, mirroring the input-bucket env fallback."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "in-bucket")
        monkeypatch.setenv("AWS_S3_OUTPUT_BUCKET_NAME", "env-out-bucket")

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": "s3://env-out-bucket/litellm-batch-outputs/job/in.jsonl.out"},
            optional_params={},
            litellm_params=self._litellm_params(),
        )

        assert url == "https://s3.us-west-2.amazonaws.com/env-out-bucket/litellm-batch-outputs/job/in.jsonl.out"

    def test_input_bucket_still_validates_when_output_bucket_set(self, monkeypatch):
        """Adding output-bucket support must not break retrieval of input-bucket
        objects when both buckets are configured."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": "s3://in-bucket/litellm-batch-outputs/job/in.jsonl.out"},
            optional_params={},
            litellm_params=self._deployment_params(s3_bucket_name="in-bucket", s3_output_bucket_name="out-bucket"),
        )

        assert url == "https://s3.us-west-2.amazonaws.com/in-bucket/litellm-batch-outputs/job/in.jsonl.out"

    def test_rejects_bucket_outside_input_and_output(self, monkeypatch):
        """A file id whose bucket is neither the input nor the output bucket is
        still rejected (SSRF / bucket-confusion guard)."""
        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with pytest.raises(BedrockError, match="configured storage bucket") as rejection:
            BedrockFilesConfig().transform_file_content_request(
                file_content_request={"file_id": "s3://other-bucket/litellm-batch-outputs/job/x.jsonl.out"},
                optional_params={},
                litellm_params=self._deployment_params(s3_bucket_name="in-bucket", s3_output_bucket_name="out-bucket"),
            )

        assert rejection.value.status_code == 400

    def test_sign_request_without_botocore_raises_helpful_error(self, monkeypatch):
        """A missing botocore must surface an actionable 'install boto3' error
        rather than a raw import failure."""
        import sys

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        monkeypatch.setitem(sys.modules, "botocore.auth", None)

        with pytest.raises(ImportError, match="boto3"):
            BedrockFilesConfig().transform_file_content_request(
                file_content_request={"file_id": self.S3_URI},
                optional_params={},
                litellm_params=self._litellm_params(),
            )

    def test_bucket_resolved_from_call_s3_bucket_name(self, monkeypatch):
        """An s3_bucket_name on the call is honored without AWS_S3_BUCKET_NAME."""
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": self.S3_URI},
            optional_params={},
            litellm_params={**self._litellm_params(), "s3_bucket_name": "my-bucket"},
        )

        assert url == self.EXPECTED_URL

    def test_s3_region_name_wins_for_content_signing(self, monkeypatch):
        """s3_region_name must override aws_region_name for both the URL and the signature."""
        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = self._litellm_params()
        litellm_params["s3_region_name"] = "eu-west-1"

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": self.S3_URI},
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url.startswith("https://s3.eu-west-1.amazonaws.com/")
        authorization = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]["Authorization"]
        assert "/eu-west-1/s3/aws4_request" in authorization

    def test_s3_request_target_uses_configured_endpoint_url(self):
        from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        lp = get_litellm_params(
            aws_region_name="us-east-1",
            s3_endpoint_url="https://bucket.vpce-abc.s3.us-east-1.vpce.amazonaws.com",
        )

        assert (
            BedrockFilesConfig()._s3_request_target(optional_params={}, litellm_params=lp).endpoint_url
            == "https://bucket.vpce-abc.s3.us-east-1.vpce.amazonaws.com"
        )

    def test_validate_environment_merges_and_pops_signed_get_headers(self):
        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        litellm_params = {S3_SIGNED_REQUEST_HEADERS_PARAM: {"Authorization": "AWS4-HMAC-SHA256 test"}}

        headers = BedrockFilesConfig().validate_environment(
            headers={"x-custom": "kept"},
            model="",
            messages=[],
            optional_params={},
            litellm_params=litellm_params,
        )

        assert headers == {
            "x-custom": "kept",
            "Authorization": "AWS4-HMAC-SHA256 test",
        }
        assert S3_SIGNED_REQUEST_HEADERS_PARAM not in litellm_params

    def test_transform_file_content_response_wraps_binary_content(self):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.llms.openai import HttpxBinaryResponseContent

        raw_response = httpx.Response(
            status_code=200,
            content=b'{"recordId": "CALL0000001"}',
            request=httpx.Request("GET", self.EXPECTED_URL),
        )

        result = BedrockFilesConfig().transform_file_content_response(
            raw_response=raw_response,
            logging_obj=MagicMock(),
            litellm_params={},
        )

        assert isinstance(result, HttpxBinaryResponseContent)
        assert result.response.content == b'{"recordId": "CALL0000001"}'

    def test_transform_file_content_response_raises_on_s3_error(self):
        import httpx2 as httpx

        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        raw_response = httpx.Response(
            status_code=403,
            content=b"<Error><Code>AccessDenied</Code></Error>",
            request=httpx.Request("GET", self.EXPECTED_URL),
        )

        with pytest.raises(BedrockError, match="AccessDenied"):
            BedrockFilesConfig().transform_file_content_response(
                raw_response=raw_response,
                logging_obj=MagicMock(),
                litellm_params={},
            )

    def test_file_content_end_to_end_sends_signed_get(self, monkeypatch):
        """litellm.file_content must issue a SigV4-signed GET and return the S3 object bytes."""
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock:
            route = respx.get(self.EXPECTED_URL).mock(return_value=httpx.Response(200, content=b'{"recordId": "x"}'))

            response = litellm.file_content(
                file_id=self.S3_URI,
                custom_llm_provider="bedrock",
                **self._litellm_params(),
            )

        assert route.called
        request = route.calls[0].request
        assert request.headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert "x-amz-content-sha256" in request.headers
        assert response.content == b'{"recordId": "x"}'

    @pytest.mark.asyncio
    async def test_afile_content_end_to_end_sends_signed_get(self, monkeypatch):
        """Async variant: litellm.afile_content over the same signed GET path."""
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        # respx can only intercept httpx transports
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        with respx.mock:
            route = respx.get(self.EXPECTED_URL).mock(return_value=httpx.Response(200, content=b'{"recordId": "x"}'))

            response = await litellm.afile_content(
                file_id=self.S3_URI,
                custom_llm_provider="bedrock",
                **self._litellm_params(),
            )

        assert route.called
        assert route.calls[0].request.headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert response.content == b'{"recordId": "x"}'


class TestBedrockFileContentFromTheStoredBucket:
    TEAM_OUTPUT_URI: Final = "s3://team-a-bucket/litellm-batch-outputs/job-1/input.jsonl.out"
    TEAM_OUTPUT_URL: Final = (
        "https://s3.us-west-2.amazonaws.com/team-a-bucket/litellm-batch-outputs/job-1/input.jsonl.out"
    )
    CREDENTIALS: Final = {
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "secret",
        "aws_region_name": "us-west-2",
    }

    def test_file_in_another_bucket_is_refused_without_the_stored_bucket(self) -> None:
        with pytest.raises(Exception, match="does not match the configured storage bucket"):
            litellm.file_content(
                file_id=self.TEAM_OUTPUT_URI,
                custom_llm_provider="bedrock",
                s3_bucket_name="model-bucket",
                **self.CREDENTIALS,
            )

    def test_file_in_the_stored_bucket_is_read_from_that_bucket(self) -> None:
        import httpx2 as httpx
        import respx

        with respx.mock:
            route: Final = respx.get(self.TEAM_OUTPUT_URL).mock(return_value=httpx.Response(200, content=b"{}"))
            response: Final = litellm.file_content(
                file_id=self.TEAM_OUTPUT_URI,
                custom_llm_provider="bedrock",
                s3_bucket_name="model-bucket",
                stored_s3_bucket_name="team-a-bucket",
                **self.CREDENTIALS,
            )

        assert route.call_count == 1
        assert response.content == b"{}"

    @pytest.mark.parametrize(
        "stored_file_id",
        [
            "s3://team-a-bucket/tenant/litellm-batch-outputs/job-1/input.jsonl.out",
            "s3://team-a-bucket/tenant/litellm-bedrock-files-nova-1.jsonl",
            "s3://team-a-bucket/tenant/deeper/litellm-bedrock-files/nova-1.jsonl",
        ],
    )
    def test_file_written_under_a_prefixed_request_bucket_is_read_back_from_it(self, stored_file_id: str) -> None:
        import httpx2 as httpx
        import respx

        from litellm.litellm_core_utils.cloud_storage_security import stored_s3_bucket_kwargs

        url: Final = f"https://s3.us-west-2.amazonaws.com/{stored_file_id.removeprefix('s3://')}"
        with respx.mock:
            route: Final = respx.get(url).mock(return_value=httpx.Response(200, content=b"{}"))
            litellm.file_content(
                file_id=stored_file_id,
                custom_llm_provider="bedrock",
                s3_bucket_name="model-bucket",
                **stored_s3_bucket_kwargs(stored_file_id),
                **self.CREDENTIALS,
            )

        assert route.call_count == 1

    def test_file_under_the_model_bucket_prefix_keeps_its_url_when_a_stored_bucket_is_passed(self) -> None:
        import httpx2 as httpx
        import respx

        prefixed_url: Final = (
            "https://s3.us-west-2.amazonaws.com/model-bucket/tenant/litellm-batch-outputs/job-1/input.jsonl.out"
        )
        with respx.mock:
            route: Final = respx.get(prefixed_url).mock(return_value=httpx.Response(200, content=b"{}"))
            litellm.file_content(
                file_id="s3://model-bucket/tenant/litellm-batch-outputs/job-1/input.jsonl.out",
                custom_llm_provider="bedrock",
                s3_bucket_name="model-bucket/tenant",
                stored_s3_bucket_name="model-bucket",
                **self.CREDENTIALS,
            )

        assert route.call_count == 1


class TestBedrockFilesS3SignatureEncoding:
    """
    S3 rebuilds the canonical request from the wire path with single percent-encoding,
    which botocore models as S3SigV4Auth. Plain SigV4Auth quotes the already encoded
    path a second time, so an object key holding any character that percent-encodes
    (a configured bucket prefix with a space) is signed over %2520 while the request
    carries %20, and S3 answers 403 SignatureDoesNotMatch.
    """

    ACCESS_KEY = "AKIAIOSFODNN7EXAMPLE"
    SECRET_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    BUCKET_WITH_SPACED_PREFIX = "my-bucket/LLM AI Projects"
    REGION = "us-west-2"

    def _credential_params(self) -> dict[str, str]:
        return {
            "aws_access_key_id": self.ACCESS_KEY,
            "aws_secret_access_key": self.SECRET_KEY,
            "aws_region_name": self.REGION,
        }

    def _signature_under(
        self,
        signer_cls: type[SigV4Auth],
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> str:
        sent = {name.lower(): value for name, value in headers.items()}
        signed_names = sent["authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
        request = AWSRequest(
            method=method,
            url=url,
            data=body,
            headers={name: sent[name] for name in signed_names if name in sent},
        )
        request.context["timestamp"] = sent["x-amz-date"]
        signer = signer_cls(Credentials(self.ACCESS_KEY, self.SECRET_KEY), "s3", self.REGION)
        return signer.signature(signer.string_to_sign(request, signer.canonical_request(request)), request)

    def _assert_signed_the_way_s3_reads_it(
        self,
        method: str,
        url: str,
        body: bytes | None,
        headers: Mapping[str, str],
    ) -> None:
        assert "%20" in url, "the object key must reach the wire percent-encoded"
        sent_signature = headers["Authorization"].split("Signature=")[1].strip()
        assert sent_signature == self._signature_under(S3SigV4Auth, method, url, body, headers)
        assert sent_signature != self._signature_under(SigV4Auth, method, url, body, headers)

    def test_create_file_signs_spaced_object_key_the_way_s3_does(self) -> None:
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        content = json.dumps(
            {
                "custom_id": "1",
                "body": {
                    "model": "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            }
        )
        signed = BedrockFilesConfig().transform_create_file_request(
            model="bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
            create_file_data={
                "file": ("batch.jsonl", content.encode("utf-8"), "application/jsonl"),
                "purpose": "batch",
            },
            optional_params=self._credential_params(),
            litellm_params={
                "s3_bucket_name": self.BUCKET_WITH_SPACED_PREFIX,
                "s3_region_name": self.REGION,
            },
        )

        self._assert_signed_the_way_s3_reads_it(
            method="PUT",
            url=signed["url"],
            body=signed["data"].encode("utf-8"),
            headers=signed["headers"],
        )

    def test_file_content_signs_spaced_object_key_the_way_s3_does(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", self.BUCKET_WITH_SPACED_PREFIX)
        litellm_params = {
            "s3_bucket_name": self.BUCKET_WITH_SPACED_PREFIX,
            "s3_region_name": self.REGION,
            **self._credential_params(),
        }

        url, _ = BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": "s3://my-bucket/LLM AI Projects/litellm-bedrock-files-model-abc.jsonl"},
            optional_params={},
            litellm_params=litellm_params,
        )

        self._assert_signed_the_way_s3_reads_it(
            method="GET",
            url=url,
            body=None,
            headers=litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM],
        )


def test_sign_s3_request_assumes_role_with_external_id(monkeypatch):
    """A trust policy requiring sts:ExternalId must be satisfied when signing the S3 upload request."""
    import datetime
    from unittest.mock import patch

    import boto3
    from botocore.exceptions import ClientError

    from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

    monkeypatch.delenv("AWS_EXTERNAL_ID", raising=False)

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if params.get("ExternalId") != "external-id-files-put":
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:AssumeRole"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIAFILESPUTROLE",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    optional_params = {
        "aws_region_name": "us-east-1",
        "aws_access_key_id": "AKIAFILESPUTCALLER",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-files-put-role",
        "aws_session_name": "litellm-files-put-session",
        "aws_external_id": "external-id-files-put",
    }

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        signed_headers, _signed_body = BedrockFilesConfig()._sign_s3_request(
            content='{"custom_id": "req-1"}',
            api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
            optional_params=optional_params,
        )

    authorization = {key.lower(): value for key, value in signed_headers.items()}["authorization"]
    assert "ASIAFILESPUTROLE" in authorization


def test_sign_s3_request_without_body_assumes_role_with_external_id(monkeypatch):
    """A trust policy requiring sts:ExternalId must be satisfied when signing the S3 download request."""
    import datetime
    from unittest.mock import patch

    import boto3
    from botocore.exceptions import ClientError

    from litellm.llms.bedrock.files.transformation import (
        BedrockFilesConfig,
        _BedrockS3RequestParams,
    )

    monkeypatch.delenv("AWS_EXTERNAL_ID", raising=False)

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if params.get("ExternalId") != "external-id-files-get":
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:AssumeRole"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIAFILESGETROLE",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    request_params = _BedrockS3RequestParams.model_validate(
        {
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "AKIAFILESGETCALLER",
            "aws_secret_access_key": "pod-caller-secret",
            "aws_role_name": "arn:aws:iam::999999999999:role/litellm-files-get-role",
            "aws_session_name": "litellm-files-get-session",
            "aws_external_id": "external-id-files-get",
        }
    )
    assert request_params.aws_external_id == "external-id-files-get"

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        signed_headers = BedrockFilesConfig()._sign_s3_request_without_body(
            method="GET",
            api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
            aws_region_name="us-east-1",
            request_params=request_params,
        )

    authorization = {key.lower(): value for key, value in signed_headers.items()}["authorization"]
    assert "ASIAFILESGETROLE" in authorization


class _SessionTagGatedSTSClient:
    """Mimics a trust policy with an aws:RequestTag condition: assume_role only succeeds with the expected tags."""

    def __init__(self, expected_tags, access_key_id):
        self.expected_tags = expected_tags
        self.access_key_id = access_key_id

    def get_caller_identity(self):
        return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

    def assume_role(self, **params):
        import datetime

        from botocore.exceptions import ClientError

        if list(params.get("Tags") or ()) != self.expected_tags:
            raise ClientError(
                {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:TagSession"}},
                "AssumeRole",
            )
        return {
            "Credentials": {
                "AccessKeyId": self.access_key_id,
                "SecretAccessKey": "assumed-secret",
                "SessionToken": "assumed-session-token",
                "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
            }
        }


def test_sign_s3_request_assumes_role_with_session_tags():
    """The deployment's aws_session_tags must reach STS when signing the S3 upload, not only on chat calls."""
    from unittest.mock import patch

    import boto3

    from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

    expected_tags = [{"Key": "team", "Value": "genai"}]
    optional_params = {
        "aws_region_name": "us-east-1",
        "aws_access_key_id": "AKIAFILESPUTCALLER",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-files-put-role",
        "aws_session_name": "litellm-files-put-session",
        "aws_session_tags": [{"Key": "team", "Value": "genai"}],
    }

    with patch.object(boto3, "client", return_value=_SessionTagGatedSTSClient(expected_tags, "ASIAFILESPUTTAGGED")):
        signed_headers, _signed_body = BedrockFilesConfig()._sign_s3_request(
            content='{"custom_id": "req-1"}',
            api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
            optional_params=optional_params,
        )

    authorization = {key.lower(): value for key, value in signed_headers.items()}["authorization"]
    assert "ASIAFILESPUTTAGGED" in authorization


def test_sign_s3_request_without_body_assumes_role_with_session_tags():
    """The deployment's aws_session_tags must reach STS when signing the S3 download too."""
    from unittest.mock import patch

    import boto3

    from litellm.llms.bedrock.files.transformation import (
        BedrockFilesConfig,
        _BedrockS3RequestParams,
    )

    expected_tags = [{"Key": "team", "Value": "genai"}]
    request_params = _BedrockS3RequestParams.model_validate(
        {
            "aws_region_name": "us-east-1",
            "aws_access_key_id": "AKIAFILESGETCALLER",
            "aws_secret_access_key": "pod-caller-secret",
            "aws_role_name": "arn:aws:iam::999999999999:role/litellm-files-get-role",
            "aws_session_name": "litellm-files-get-session",
            "aws_session_tags": [{"Key": "team", "Value": "genai"}],
        }
    )

    with patch.object(boto3, "client", return_value=_SessionTagGatedSTSClient(expected_tags, "ASIAFILESGETTAGGED")):
        signed_headers = BedrockFilesConfig()._sign_s3_request_without_body(
            method="GET",
            api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
            aws_region_name="us-east-1",
            request_params=request_params,
        )

    authorization = {key.lower(): value for key, value in signed_headers.items()}["authorization"]
    assert "ASIAFILESGETTAGGED" in authorization


def _s3_signature_for(method: str, url: str, headers: Mapping[str, str]) -> str:
    sent = {name.lower(): value for name, value in headers.items()}
    signed_names = sent["authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
    request = AWSRequest(
        method=method,
        url=url,
        headers={name: sent[name] for name in signed_names if name in sent},
    )
    request.context["timestamp"] = sent["x-amz-date"]
    signer = S3SigV4Auth(Credentials("AKIAEXAMPLE", "secret"), "s3", "us-west-2")
    return signer.signature(signer.string_to_sign(request, signer.canonical_request(request)), request)


def _sent_signature(headers: Mapping[str, str]) -> str:
    authorization = {name.lower(): value for name, value in headers.items()}["authorization"]
    return authorization.split("Signature=")[1].strip()


def _bedrock_s3_params() -> dict:
    return {
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "secret",
        "aws_region_name": "us-west-2",
    }


def _deployment_bucket_params(**deployment_litellm_params: object) -> dict[str, object]:
    from litellm.types.router import CredentialLiteLLMParams

    credentials: Final = CredentialLiteLLMParams.model_validate(deployment_litellm_params).model_dump(exclude_none=True)
    return {**_bedrock_s3_params(), **credentials}


class TestBedrockFileDeletionTransformation:
    """SigV4-signed S3 DeleteObject for LiteLLM-managed Bedrock batch files."""

    S3_URI = "s3://my-bucket/litellm-bedrock-files/job-123/input.jsonl"
    EXPECTED_URL = "https://s3.us-west-2.amazonaws.com/my-bucket/litellm-bedrock-files/job-123/input.jsonl"

    def test_transform_delete_file_request_signs_s3_delete(self, monkeypatch):
        import hashlib

        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = _bedrock_s3_params()

        url, params = BedrockFilesConfig().transform_delete_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == self.EXPECTED_URL
        assert params == {}
        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        lowered = {name.lower(): value for name, value in signed_headers.items()}
        assert lowered["x-amz-content-sha256"] == hashlib.sha256(b"").hexdigest()
        assert "/us-west-2/s3/aws4_request" in lowered["authorization"]
        assert _sent_signature(signed_headers) == _s3_signature_for("DELETE", url, signed_headers)

    def test_transform_delete_file_request_decodes_unified_file_id(self, monkeypatch):
        import base64

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig
        from litellm.types.utils import SpecialEnums

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        unified_file_id = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
            "application/json", "unified-id", "", self.S3_URI, "model-id"
        )
        encoded_file_id = base64.urlsafe_b64encode(unified_file_id.encode()).decode().rstrip("=")
        litellm_params = _bedrock_s3_params()

        url, _ = BedrockFilesConfig().transform_delete_file_request(
            file_id=encoded_file_id,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == self.EXPECTED_URL

    def test_transform_delete_file_request_uses_call_bucket(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)

        url, _ = BedrockFilesConfig().transform_delete_file_request(
            file_id=self.S3_URI,
            optional_params={},
            litellm_params=_deployment_bucket_params(s3_bucket_name="my-bucket"),
        )

        assert url == self.EXPECTED_URL

    def test_transform_delete_file_request_rejects_foreign_bucket(self, monkeypatch):
        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with pytest.raises(BedrockError, match="configured storage bucket") as rejection:
            BedrockFilesConfig().transform_delete_file_request(
                file_id="s3://other-bucket/litellm-bedrock-files/job-123/input.jsonl",
                optional_params={},
                litellm_params=_bedrock_s3_params(),
            )

        assert rejection.value.status_code == 400

    def test_transform_delete_file_request_rejects_unmanaged_key(self, monkeypatch):
        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with pytest.raises(BedrockError, match="LiteLLM-managed") as rejection:
            BedrockFilesConfig().transform_delete_file_request(
                file_id="s3://my-bucket/private/x.jsonl",
                optional_params={},
                litellm_params=_bedrock_s3_params(),
            )

        assert rejection.value.status_code == 400

    def test_transform_delete_file_response_echoes_the_deleted_id(self):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        deleted = BedrockFilesConfig().transform_delete_file_response(
            raw_response=httpx.Response(204),
            logging_obj=MagicMock(model_call_details={"additional_args": {"file_id": self.S3_URI}}),
            litellm_params={},
        )

        assert deleted.id == self.S3_URI
        assert deleted.deleted is True
        assert deleted.object == "file"

    def test_transform_delete_file_response_raises_on_s3_error(self):
        import httpx2 as httpx

        from litellm.llms.bedrock.common_utils import BedrockError
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        with pytest.raises(BedrockError) as excinfo:
            BedrockFilesConfig().transform_delete_file_response(
                raw_response=httpx.Response(403, text="<Error><Code>AccessDenied</Code></Error>"),
                logging_obj=MagicMock(),
                litellm_params={},
            )

        assert excinfo.value.status_code == 403

    def test_file_delete_end_to_end_sends_signed_delete(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock:
            route = respx.delete(self.EXPECTED_URL).mock(return_value=httpx.Response(204))

            response = litellm.file_delete(
                file_id=self.S3_URI,
                custom_llm_provider="bedrock",
                **_bedrock_s3_params(),
            )

        assert route.called
        request = route.calls[0].request
        assert request.headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert _sent_signature(request.headers) == _s3_signature_for("DELETE", str(request.url), request.headers)
        assert response.id == self.S3_URI
        assert response.deleted is True

    @pytest.mark.asyncio
    async def test_afile_delete_end_to_end_sends_signed_delete(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        with respx.mock:
            route = respx.delete(self.EXPECTED_URL).mock(return_value=httpx.Response(204))

            response = await litellm.afile_delete(
                file_id=self.S3_URI,
                custom_llm_provider="bedrock",
                **_bedrock_s3_params(),
            )

        assert route.called
        request = route.calls[0].request
        assert _sent_signature(request.headers) == _s3_signature_for("DELETE", str(request.url), request.headers)
        assert response.id == self.S3_URI
        assert response.deleted is True

    def test_file_delete_end_to_end_answers_400_for_a_foreign_bucket(self, monkeypatch):
        import respx

        import litellm
        from litellm.llms.bedrock.common_utils import BedrockError

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock, pytest.raises(BedrockError) as rejection:
            litellm.file_delete(
                file_id="s3://other-bucket/litellm-bedrock-files/job-123/input.jsonl",
                custom_llm_provider="bedrock",
                **_bedrock_s3_params(),
            )

        assert rejection.value.status_code == 400
        assert "configured storage bucket" in rejection.value.message

    def test_file_delete_end_to_end_answers_400_for_a_non_managed_id(self, monkeypatch):
        import respx

        import litellm
        from litellm.llms.bedrock.common_utils import BedrockError

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock, pytest.raises(BedrockError) as rejection:
            litellm.file_delete(file_id="file-1234567890", custom_llm_provider="bedrock", **_bedrock_s3_params())

        assert rejection.value.status_code == 400
        assert "managed LiteLLM S3 file id" in rejection.value.message

    def test_file_delete_end_to_end_surfaces_the_s3_error_body(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm
        from litellm.llms.bedrock.common_utils import BedrockError

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock:
            respx.delete(self.EXPECTED_URL).mock(
                return_value=httpx.Response(403, text="<Error><Code>AccessDenied</Code></Error>")
            )
            with pytest.raises(BedrockError) as denied:
                litellm.file_delete(file_id=self.S3_URI, custom_llm_provider="bedrock", **_bedrock_s3_params())

        assert denied.value.status_code == 403
        assert "AccessDenied" in denied.value.message


class TestBedrockFileListTransformation:
    """SigV4-signed S3 ListObjectsV2 over the LiteLLM-managed key prefixes."""

    BUCKET_URL = "https://s3.us-west-2.amazonaws.com/my-bucket/"
    MANAGED_QUERY = {"list-type": "2", "prefix": "litellm-b"}
    BATCH_QUERY = {"list-type": "2", "prefix": "litellm-bedrock-files"}
    OUTPUT_QUERY = {"list-type": "2", "prefix": "litellm-batch-outputs/"}
    OUTPUT_BUCKET_URL = "https://s3.us-west-2.amazonaws.com/my-output-bucket/"
    OUTPUT_BUCKET_LISTING = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>my-output-bucket</Name>
  <Prefix>litellm-batch-outputs/</Prefix>
  <Contents>
    <Key>litellm-batch-outputs/job-9/input.jsonl.out</Key>
    <LastModified>2026-09-04T08:00:00.000Z</LastModified>
    <Size>70</Size>
  </Contents>
</ListBucketResult>"""
    OUTPUT_BUCKET_ID = "s3://my-output-bucket/litellm-batch-outputs/job-9/input.jsonl.out"
    LISTING = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>my-bucket</Name>
  <Prefix>litellm-b</Prefix>
  <KeyCount>4</KeyCount>
  <IsTruncated>false</IsTruncated>
  <Contents>
    <Key>litellm-bedrock-files-model-abc.jsonl</Key>
    <LastModified>2026-09-01T10:00:00.000Z</LastModified>
    <Size>120</Size>
  </Contents>
  <Contents>
    <Key>litellm-bedrock-files/job-123/input.jsonl</Key>
    <LastModified>2026-09-02T11:30:00.000Z</LastModified>
    <Size>340</Size>
  </Contents>
  <Contents>
    <Key>litellm-batch-outputs/job-123/input.jsonl.out</Key>
    <LastModified>2026-09-03T12:45:00.000Z</LastModified>
    <Size>560</Size>
  </Contents>
  <Contents>
    <Key>litellm-bogus/other.jsonl</Key>
    <LastModified>2026-09-03T12:45:00.000Z</LastModified>
    <Size>1</Size>
  </Contents>
</ListBucketResult>"""
    BATCH_IDS = (
        "s3://my-bucket/litellm-bedrock-files-model-abc.jsonl",
        "s3://my-bucket/litellm-bedrock-files/job-123/input.jsonl",
    )
    OUTPUT_ID = "s3://my-bucket/litellm-batch-outputs/job-123/input.jsonl.out"
    CONTINUATION_TOKEN = "1ueGcxLPRx1Tr/XYExHnhbYLgveDs2J/wm36Hy4vbOwM="
    FIRST_PAGE = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>my-bucket</Name>
  <Prefix>litellm-bedrock-files</Prefix>
  <KeyCount>1</KeyCount>
  <MaxKeys>1</MaxKeys>
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>1ueGcxLPRx1Tr/XYExHnhbYLgveDs2J/wm36Hy4vbOwM=</NextContinuationToken>
  <Contents>
    <Key>litellm-bedrock-files/job-1/input.jsonl</Key>
    <LastModified>2026-09-01T10:00:00.000Z</LastModified>
    <Size>10</Size>
  </Contents>
</ListBucketResult>"""
    LAST_PAGE = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>my-bucket</Name>
  <Prefix>litellm-bedrock-files</Prefix>
  <KeyCount>1</KeyCount>
  <MaxKeys>1</MaxKeys>
  <IsTruncated>false</IsTruncated>
  <ContinuationToken>1ueGcxLPRx1Tr/XYExHnhbYLgveDs2J/wm36Hy4vbOwM=</ContinuationToken>
  <Contents>
    <Key>litellm-bedrock-files/job-2/input.jsonl</Key>
    <LastModified>2026-09-02T10:00:00.000Z</LastModified>
    <Size>20</Size>
  </Contents>
</ListBucketResult>"""
    PAGED_IDS = (
        "s3://my-bucket/litellm-bedrock-files/job-1/input.jsonl",
        "s3://my-bucket/litellm-bedrock-files/job-2/input.jsonl",
    )

    def test_transform_list_files_request_signs_managed_prefix_listing(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import (
            LIST_FILES_PURPOSE_PARAM,
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = _bedrock_s3_params()

        url, params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch",
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == self.BUCKET_URL
        assert params == self.BATCH_QUERY
        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        assert _sent_signature(signed_headers) == _s3_signature_for(
            "GET", f"{url}?list-type=2&prefix=litellm-bedrock-files", signed_headers
        )
        assert litellm_params[LIST_FILES_PURPOSE_PARAM] == "batch"

    def test_transform_list_files_request_scopes_to_configured_prefix(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket/LLM AI Projects")
        litellm_params = _bedrock_s3_params()

        url, params = BedrockFilesConfig().transform_list_files_request(
            purpose=None,
            optional_params={},
            litellm_params=litellm_params,
        )

        assert url == self.BUCKET_URL
        assert params == {"list-type": "2", "prefix": "LLM AI Projects/litellm-b"}
        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        assert _sent_signature(signed_headers) == _s3_signature_for(
            "GET", f"{url}?list-type=2&prefix=LLM%20AI%20Projects%2Flitellm-b", signed_headers
        )

    def test_transform_list_files_request_uses_call_bucket(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)

        url, params = BedrockFilesConfig().transform_list_files_request(
            purpose=None,
            optional_params={},
            litellm_params=_deployment_bucket_params(s3_bucket_name="my-bucket"),
        )

        assert url == self.BUCKET_URL
        assert params == self.MANAGED_QUERY

    def _list_response(self, purpose: str | None, listing: bytes | None = None, status_code: int = 200):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import (
            LIST_FILES_PURPOSE_PARAM,
            BedrockFilesConfig,
        )

        return BedrockFilesConfig().transform_list_files_response(
            raw_response=httpx.Response(status_code, content=listing if listing is not None else self.LISTING),
            logging_obj=MagicMock(),
            litellm_params={**_bedrock_s3_params(), LIST_FILES_PURPOSE_PARAM: purpose},
        )

    def test_transform_list_files_response_maps_managed_objects(self, monkeypatch):
        from datetime import datetime, timezone

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        files = self._list_response(purpose=None)

        assert [file.id for file in files] == [*self.BATCH_IDS, self.OUTPUT_ID]
        assert [file.purpose for file in files] == ["batch", "batch", "batch_output"]
        assert [file.bytes for file in files] == [120, 340, 560]
        assert [file.filename for file in files] == [
            "litellm-bedrock-files-model-abc.jsonl",
            "input.jsonl",
            "input.jsonl.out",
        ]
        assert files[1].created_at == int(datetime(2026, 9, 2, 11, 30, tzinfo=timezone.utc).timestamp())
        assert {file.object for file in files} == {"file"}
        assert {file.status for file in files} == {"uploaded"}

    def test_transform_list_files_response_filters_by_purpose(self, monkeypatch):
        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        assert [file.id for file in self._list_response(purpose="batch")] == list(self.BATCH_IDS)
        assert [file.id for file in self._list_response(purpose="batch_output")] == [self.OUTPUT_ID]

    def test_transform_list_files_response_scopes_to_configured_prefix(self, monkeypatch):
        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket/team-a")
        listing = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>my-bucket</Name>
  <Contents><Key>team-a/litellm-bedrock-files/job-1/input.jsonl</Key><Size>10</Size></Contents>
  <Contents><Key>team-a/litellm-batch-outputs/job-1/input.jsonl.out</Key><Size>20</Size></Contents>
  <Contents><Key>litellm-bedrock-files/job-2/input.jsonl</Key><Size>30</Size></Contents>
</ListBucketResult>"""

        files = self._list_response(purpose=None, listing=listing)

        assert [(file.id, file.purpose) for file in files] == [
            ("s3://my-bucket/team-a/litellm-bedrock-files/job-1/input.jsonl", "batch"),
            ("s3://my-bucket/team-a/litellm-batch-outputs/job-1/input.jsonl.out", "batch_output"),
        ]

    def test_transform_list_files_response_raises_on_s3_error(self, monkeypatch):
        from litellm.llms.bedrock.common_utils import BedrockError

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with pytest.raises(BedrockError) as excinfo:
            self._list_response(purpose=None, listing=b"<Error><Code>AccessDenied</Code></Error>", status_code=403)

        assert excinfo.value.status_code == 403

    def test_file_list_end_to_end_sends_signed_listing(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock:
            route = respx.get(self.BUCKET_URL, params__contains=self.BATCH_QUERY).mock(
                return_value=httpx.Response(200, content=self.LISTING)
            )

            files = litellm.file_list(custom_llm_provider="bedrock", purpose="batch", **_bedrock_s3_params())

        assert route.called
        request = route.calls[0].request
        assert request.headers["Authorization"].startswith("AWS4-HMAC-SHA256")
        assert _sent_signature(request.headers) == _s3_signature_for("GET", str(request.url), request.headers)
        assert [file.id for file in files] == list(self.BATCH_IDS)

    def test_file_list_uses_call_bucket_without_env(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)

        with respx.mock:
            route = respx.get(self.BUCKET_URL, params__contains=self.MANAGED_QUERY).mock(
                return_value=httpx.Response(200, content=self.LISTING)
            )

            files = litellm.file_list(
                custom_llm_provider="bedrock",
                **_deployment_bucket_params(s3_bucket_name="my-bucket"),
            )

        assert route.called
        assert [file.id for file in files] == [*self.BATCH_IDS, self.OUTPUT_ID]

    @pytest.mark.asyncio
    async def test_afile_list_end_to_end_sends_signed_listing(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        with respx.mock:
            route = respx.get(self.BUCKET_URL, params__contains=self.OUTPUT_QUERY).mock(
                return_value=httpx.Response(200, content=self.LISTING)
            )

            files = await litellm.afile_list(
                custom_llm_provider="bedrock", purpose="batch_output", **_bedrock_s3_params()
            )

        assert route.called
        request = route.calls[0].request
        assert _sent_signature(request.headers) == _s3_signature_for("GET", str(request.url), request.headers)
        assert [file.id for file in files] == [self.OUTPUT_ID]

    def test_transform_list_files_request_narrows_prefix_to_requested_purpose(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        batch_url, batch_params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch", optional_params={}, litellm_params=_bedrock_s3_params()
        )
        output_url, output_params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch_output", optional_params={}, litellm_params=_bedrock_s3_params()
        )

        assert (batch_url, batch_params) == (self.BUCKET_URL, self.BATCH_QUERY)
        assert (output_url, output_params) == (self.BUCKET_URL, self.OUTPUT_QUERY)

    def test_transform_list_files_request_lists_configured_output_bucket_for_batch_output(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
        litellm_params = _deployment_bucket_params(
            s3_bucket_name="my-bucket", s3_output_bucket_name="my-output-bucket/team-a"
        )

        url, params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch_output", optional_params={}, litellm_params=litellm_params
        )
        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        input_url, input_params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch", optional_params={}, litellm_params=dict(litellm_params)
        )

        assert url == self.OUTPUT_BUCKET_URL
        assert params == {"list-type": "2", "prefix": "team-a/litellm-batch-outputs/"}
        assert _sent_signature(signed_headers) == _s3_signature_for(
            "GET", f"{url}?list-type=2&prefix=team-a%2Flitellm-batch-outputs%2F", signed_headers
        )
        assert (input_url, input_params) == (self.BUCKET_URL, self.BATCH_QUERY)

    def test_transform_list_files_request_reads_output_bucket_from_env(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        monkeypatch.setenv("AWS_S3_OUTPUT_BUCKET_NAME", "my-output-bucket")

        url, params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch_output", optional_params={}, litellm_params=_bedrock_s3_params()
        )

        assert (url, params) == (self.OUTPUT_BUCKET_URL, self.OUTPUT_QUERY)

    EMPTY_LISTING = b"""<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
  <Name>my-bucket</Name>
  <Prefix></Prefix>
  <KeyCount>0</KeyCount>
  <MaxKeys>0</MaxKeys>
  <IsTruncated>false</IsTruncated>
</ListBucketResult>"""
    NO_KEYS_QUERY = {"list-type": "2", "max-keys": "0"}

    def test_transform_list_files_request_asks_for_no_keys_when_bedrock_never_stores_the_purpose(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = _bedrock_s3_params()
        config = BedrockFilesConfig()

        url, params = config.transform_list_files_request(
            purpose="user_data", optional_params={}, litellm_params=litellm_params
        )
        next_request = config.transform_list_files_next_request(
            raw_response=httpx.Response(200, content=self.EMPTY_LISTING),
            optional_params={},
            litellm_params=litellm_params,
        )

        assert (url, params) == (self.BUCKET_URL, self.NO_KEYS_QUERY)
        assert next_request is None

    def test_file_list_never_walks_the_bucket_for_a_purpose_bedrock_never_stores(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock:
            route = respx.get(self.BUCKET_URL, params__contains=self.NO_KEYS_QUERY).mock(
                return_value=httpx.Response(200, content=self.EMPTY_LISTING)
            )

            files = litellm.file_list(custom_llm_provider="bedrock", purpose="user_data", **_bedrock_s3_params())

        assert route.call_count == 1
        assert "prefix" not in route.calls[0].request.url.params
        assert files == []

    def test_transform_list_files_request_lists_the_output_bucket_without_an_input_bucket(self, monkeypatch):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
        litellm_params = _deployment_bucket_params(s3_output_bucket_name="my-output-bucket")

        url, params = BedrockFilesConfig().transform_list_files_request(
            purpose="batch_output", optional_params={}, litellm_params=litellm_params
        )

        assert (url, params) == (self.OUTPUT_BUCKET_URL, self.OUTPUT_QUERY)
        with pytest.raises(ValueError, match="s3_bucket_name"):
            BedrockFilesConfig().transform_list_files_request(
                purpose="batch", optional_params={}, litellm_params=dict(litellm_params)
            )

    def test_transform_list_files_response_accepts_output_bucket_objects(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import (
            LIST_FILES_PURPOSE_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        files = BedrockFilesConfig().transform_list_files_response(
            raw_response=httpx.Response(200, content=self.OUTPUT_BUCKET_LISTING),
            logging_obj=MagicMock(),
            litellm_params={
                **_deployment_bucket_params(s3_bucket_name="my-bucket", s3_output_bucket_name="my-output-bucket"),
                LIST_FILES_PURPOSE_PARAM: "batch_output",
            },
        )

        assert [(file.id, file.purpose, file.bytes) for file in files] == [(self.OUTPUT_BUCKET_ID, "batch_output", 70)]

    def test_file_list_batch_output_end_to_end_lists_output_bucket(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with respx.mock:
            route = respx.get(self.OUTPUT_BUCKET_URL, params__contains=self.OUTPUT_QUERY).mock(
                return_value=httpx.Response(200, content=self.OUTPUT_BUCKET_LISTING)
            )

            files = litellm.file_list(
                custom_llm_provider="bedrock",
                purpose="batch_output",
                **_deployment_bucket_params(s3_bucket_name="my-bucket", s3_output_bucket_name="my-output-bucket"),
            )

        assert route.called
        request = route.calls[0].request
        assert _sent_signature(request.headers) == _s3_signature_for("GET", str(request.url), request.headers)
        assert [file.id for file in files] == [self.OUTPUT_BUCKET_ID]

    def test_file_list_without_purpose_also_walks_a_separate_output_bucket(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with respx.mock:
            input_route = respx.get(self.BUCKET_URL, params__contains=self.MANAGED_QUERY).mock(
                return_value=httpx.Response(200, content=self.LISTING)
            )
            output_route = respx.get(self.OUTPUT_BUCKET_URL, params__contains=self.OUTPUT_QUERY).mock(
                return_value=httpx.Response(200, content=self.OUTPUT_BUCKET_LISTING)
            )

            files = litellm.file_list(
                custom_llm_provider="bedrock",
                **_deployment_bucket_params(s3_bucket_name="my-bucket", s3_output_bucket_name="my-output-bucket"),
            )

        assert (input_route.call_count, output_route.call_count) == (1, 1)
        output_request = output_route.calls[0].request
        assert _sent_signature(output_request.headers) == _s3_signature_for(
            "GET", str(output_request.url), output_request.headers
        )
        assert [file.id for file in files] == [*self.BATCH_IDS, self.OUTPUT_ID, self.OUTPUT_BUCKET_ID]

    def test_file_list_without_purpose_walks_the_output_bucket_after_the_last_input_page(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with respx.mock:
            respx.get(self.BUCKET_URL, params__contains={"continuation-token": self.CONTINUATION_TOKEN}).mock(
                return_value=httpx.Response(200, content=self.LAST_PAGE)
            )
            respx.get(self.BUCKET_URL, params__contains=self.MANAGED_QUERY).mock(
                return_value=httpx.Response(200, content=self.FIRST_PAGE)
            )
            respx.get(self.OUTPUT_BUCKET_URL, params__contains=self.OUTPUT_QUERY).mock(
                return_value=httpx.Response(200, content=self.OUTPUT_BUCKET_LISTING)
            )

            files = litellm.file_list(
                custom_llm_provider="bedrock",
                **_deployment_bucket_params(s3_bucket_name="my-bucket", s3_output_bucket_name="my-output-bucket"),
            )
            requested_urls = [str(call.request.url) for call in respx.calls]

        assert requested_urls == [
            f"{self.BUCKET_URL}?list-type=2&prefix=litellm-b",
            f"{self.BUCKET_URL}?list-type=2&prefix=litellm-b"
            "&continuation-token=1ueGcxLPRx1Tr%2FXYExHnhbYLgveDs2J%2Fwm36Hy4vbOwM%3D",
            f"{self.OUTPUT_BUCKET_URL}?list-type=2&prefix=litellm-batch-outputs%2F",
        ]
        assert [file.id for file in files] == [*self.PAGED_IDS, self.OUTPUT_BUCKET_ID]

    @pytest.mark.parametrize(
        ("purpose", "bucket_params"),
        [
            pytest.param(None, {"s3_bucket_name": "my-bucket"}, id="outputs-share-the-input-bucket"),
            pytest.param(
                "batch",
                {"s3_bucket_name": "my-bucket", "s3_output_bucket_name": "my-output-bucket"},
                id="input-purpose-requested",
            ),
        ],
    )
    def test_file_list_leaves_the_output_bucket_alone_unless_an_unfiltered_list_needs_it(
        self, monkeypatch, purpose, bucket_params
    ):
        import httpx2 as httpx
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with respx.mock:
            input_route = respx.get(self.BUCKET_URL).mock(return_value=httpx.Response(200, content=self.LISTING))
            output_route = respx.get(self.OUTPUT_BUCKET_URL).mock(
                return_value=httpx.Response(200, content=self.OUTPUT_BUCKET_LISTING)
            )

            files = litellm.file_list(
                custom_llm_provider="bedrock", purpose=purpose, **_deployment_bucket_params(**bucket_params)
            )

        assert (input_route.call_count, output_route.call_count) == (1, 0)
        assert [file.id for file in files] == [*self.BATCH_IDS, *(() if purpose else (self.OUTPUT_ID,))]

    def test_transform_list_files_next_request_walks_an_output_prefix_inside_the_input_bucket(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
        litellm_params = _deployment_bucket_params(s3_bucket_name="my-bucket", s3_output_bucket_name="my-bucket/out")
        config = BedrockFilesConfig()
        config.transform_list_files_request(purpose=None, optional_params={}, litellm_params=litellm_params)
        litellm_params.pop(S3_SIGNED_REQUEST_HEADERS_PARAM)

        output_request = config.transform_list_files_next_request(
            raw_response=httpx.Response(200, content=self.LISTING), optional_params={}, litellm_params=litellm_params
        )
        after_output_request = config.transform_list_files_next_request(
            raw_response=httpx.Response(200, content=self.LISTING), optional_params={}, litellm_params=litellm_params
        )

        assert output_request == (self.BUCKET_URL, {"list-type": "2", "prefix": "out/litellm-batch-outputs/"})
        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        assert _sent_signature(signed_headers) == _s3_signature_for(
            "GET", f"{self.BUCKET_URL}?list-type=2&prefix=out%2Flitellm-batch-outputs%2F", signed_headers
        )
        assert after_output_request is None

    def test_transform_list_files_next_request_signs_the_continuation_page(self, monkeypatch):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = _bedrock_s3_params()
        config = BedrockFilesConfig()
        config.transform_list_files_request(purpose="batch", optional_params={}, litellm_params=litellm_params)
        first_signature = _sent_signature(litellm_params.pop(S3_SIGNED_REQUEST_HEADERS_PARAM))

        next_request = config.transform_list_files_next_request(
            raw_response=httpx.Response(200, content=self.FIRST_PAGE),
            optional_params={},
            litellm_params=litellm_params,
        )

        assert next_request == (self.BUCKET_URL, {**self.BATCH_QUERY, "continuation-token": self.CONTINUATION_TOKEN})
        signed_headers = litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]
        signed_url = (
            f"{self.BUCKET_URL}?list-type=2&prefix=litellm-bedrock-files"
            "&continuation-token=1ueGcxLPRx1Tr%2FXYExHnhbYLgveDs2J%2Fwm36Hy4vbOwM%3D"
        )
        assert _sent_signature(signed_headers) == _s3_signature_for("GET", signed_url, signed_headers)
        assert _sent_signature(signed_headers) != first_signature

    @pytest.mark.parametrize(
        ("status_code", "content"),
        [
            pytest.param(200, LAST_PAGE, id="last-page"),
            pytest.param(403, b"<Error><Code>AccessDenied</Code></Error>", id="error-page"),
        ],
    )
    def test_transform_list_files_next_request_stops_after_the_last_page(self, monkeypatch, status_code, content):
        import httpx2 as httpx

        from litellm.llms.bedrock.files.transformation import (
            S3_SIGNED_REQUEST_HEADERS_PARAM,
            BedrockFilesConfig,
        )

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")
        litellm_params = _bedrock_s3_params()

        next_request = BedrockFilesConfig().transform_list_files_next_request(
            raw_response=httpx.Response(status_code, content=content),
            optional_params={},
            litellm_params=litellm_params,
        )

        assert next_request is None
        assert S3_SIGNED_REQUEST_HEADERS_PARAM not in litellm_params

    def _mock_paged_listing(self, respx_module):
        import httpx2 as httpx

        last_page = respx_module.get(
            self.BUCKET_URL, params__contains={"continuation-token": self.CONTINUATION_TOKEN}
        ).mock(return_value=httpx.Response(200, content=self.LAST_PAGE))
        first_page = respx_module.get(self.BUCKET_URL, params__contains=self.BATCH_QUERY).mock(
            return_value=httpx.Response(200, content=self.FIRST_PAGE)
        )
        return first_page, last_page

    def _assert_paged_listing(self, first_page, last_page, files):
        assert (first_page.call_count, last_page.call_count) == (1, 1)
        read_timeouts = [call.request.extensions["timeout"]["read"] for call in (*first_page.calls, *last_page.calls)]
        assert read_timeouts == [12.0, 12.0]
        assert "continuation-token" not in str(first_page.calls[0].request.url)
        last_request = last_page.calls[0].request
        assert _sent_signature(last_request.headers) == _s3_signature_for(
            "GET", str(last_request.url), last_request.headers
        )
        assert [file.id for file in files] == list(self.PAGED_IDS)

    def test_file_list_follows_continuation_tokens_across_pages(self, monkeypatch):
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with respx.mock:
            first_page, last_page = self._mock_paged_listing(respx)
            files = litellm.file_list(
                custom_llm_provider="bedrock",
                purpose="batch",
                timeout=12,
                **_deployment_bucket_params(s3_bucket_name="my-bucket"),
            )

        self._assert_paged_listing(first_page, last_page, files)

    @pytest.mark.asyncio
    async def test_afile_list_follows_continuation_tokens_across_pages(self, monkeypatch):
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        with respx.mock:
            first_page, last_page = self._mock_paged_listing(respx)
            files = await litellm.afile_list(
                custom_llm_provider="bedrock",
                purpose="batch",
                timeout=12,
                **_deployment_bucket_params(s3_bucket_name="my-bucket"),
            )

        self._assert_paged_listing(first_page, last_page, files)

    OVERSIZED_PAGE_SIZE = 3000
    OVERSIZED_PAGE_COUNT = 6

    def _oversized_listing_page(self, page_index: int) -> bytes:
        contents = "".join(
            f"<Contents><Key>litellm-bedrock-files/page-{page_index}/obj-{index}.jsonl</Key>"
            "<LastModified>2026-09-01T10:00:00.000Z</LastModified><Size>1</Size></Contents>"
            for index in range(self.OVERSIZED_PAGE_SIZE)
        )
        continuation = (
            f"<IsTruncated>true</IsTruncated><NextContinuationToken>page-{page_index + 1}</NextContinuationToken>"
            if page_index < self.OVERSIZED_PAGE_COUNT - 1
            else "<IsTruncated>false</IsTruncated>"
        )
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"{continuation}{contents}</ListBucketResult>"
        ).encode()

    def _mock_oversized_listing(self, respx_module):
        import httpx2 as httpx

        def page_for(request):
            token = request.url.params.get("continuation-token", "page-0")
            return httpx.Response(200, content=self._oversized_listing_page(int(token.removeprefix("page-"))))

        return respx_module.get(self.BUCKET_URL, params__contains=self.BATCH_QUERY).mock(side_effect=page_for)

    def _assert_capped_listing(self, route, files):
        from litellm.constants import MAX_FILE_LIST_LIMIT

        pages_needed = -(-MAX_FILE_LIST_LIMIT // self.OVERSIZED_PAGE_SIZE)
        last_index = MAX_FILE_LIST_LIMIT - (pages_needed - 1) * self.OVERSIZED_PAGE_SIZE - 1
        assert pages_needed < self.OVERSIZED_PAGE_COUNT
        assert route.call_count == pages_needed
        assert len(files) == MAX_FILE_LIST_LIMIT
        assert files[-1].id == f"s3://my-bucket/litellm-bedrock-files/page-{pages_needed - 1}/obj-{last_index}.jsonl"

    def test_file_list_stops_at_the_openai_listing_ceiling(self, monkeypatch):
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)

        with respx.mock:
            route = self._mock_oversized_listing(respx)
            files = litellm.file_list(
                custom_llm_provider="bedrock",
                purpose="batch",
                **_deployment_bucket_params(s3_bucket_name="my-bucket"),
            )

        self._assert_capped_listing(route, files)

    @pytest.mark.asyncio
    async def test_afile_list_stops_at_the_openai_listing_ceiling(self, monkeypatch):
        import respx

        import litellm

        monkeypatch.delenv("AWS_S3_BUCKET_NAME", raising=False)
        monkeypatch.delenv("AWS_S3_OUTPUT_BUCKET_NAME", raising=False)
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        litellm.in_memory_llm_clients_cache.flush_cache()

        with respx.mock:
            route = self._mock_oversized_listing(respx)
            files = await litellm.afile_list(
                custom_llm_provider="bedrock",
                purpose="batch",
                **_deployment_bucket_params(s3_bucket_name="my-bucket"),
            )

        self._assert_capped_listing(route, files)

    def test_file_list_end_to_end_surfaces_the_s3_error_body(self, monkeypatch):
        import httpx2 as httpx
        import respx

        import litellm
        from litellm.llms.bedrock.common_utils import BedrockError

        monkeypatch.setenv("AWS_S3_BUCKET_NAME", "my-bucket")

        with respx.mock:
            respx.get(self.BUCKET_URL, params__contains=self.BATCH_QUERY).mock(
                return_value=httpx.Response(403, text="<Error><Code>AccessDenied</Code></Error>")
            )
            with pytest.raises(BedrockError) as denied:
                litellm.file_list(custom_llm_provider="bedrock", purpose="batch", **_bedrock_s3_params())

        assert denied.value.status_code == 403
        assert "AccessDenied" in denied.value.message


_SPLIT_IDENTITY_PARAMS: Final = {
    "aws_region_name": "us-east-1",
    "aws_access_key_id": "AKIABEDROCKONLY",
    "aws_secret_access_key": "bedrock-only-secret",
    "s3_access_key_id": "AKIAS3ONLY",
    "s3_secret_access_key": "s3-only-secret",
    "s3_bucket_name": "safe-bucket",
}


def _authorization(headers: Mapping[str, str]) -> str:
    return {key.lower(): value for key, value in headers.items()}["authorization"]


def test_sign_s3_request_uses_the_s3_pair_when_it_differs_from_the_aws_identity():
    from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

    signed_headers, _signed_body = BedrockFilesConfig()._sign_s3_request(
        content='{"custom_id": "req-1"}',
        api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
        optional_params=dict(_SPLIT_IDENTITY_PARAMS),
    )

    assert _authorization(signed_headers).startswith("AWS4-HMAC-SHA256 Credential=AKIAS3ONLY/"), (
        "the S3 PutObject must be signed by s3_access_key_id, not the Bedrock aws_access_key_id"
    )


def test_sign_s3_request_with_the_s3_pair_ignores_ambient_aws_session_token_role_and_profile(monkeypatch):
    from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

    monkeypatch.setenv("AWS_SESSION_TOKEN", "pod-token")
    monkeypatch.setenv("AWS_ROLE_NAME", "arn:aws:iam::123456789012:role/pod")
    monkeypatch.setenv("AWS_PROFILE_NAME", "pod-profile")
    signed_headers, _signed_body = BedrockFilesConfig()._sign_s3_request(
        content='{"custom_id": "req-1"}',
        api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
        optional_params=dict(_SPLIT_IDENTITY_PARAMS),
    )

    lowered: Final = {key.lower(): value for key, value in signed_headers.items()}
    assert lowered["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKIAS3ONLY/")
    assert "x-amz-security-token" not in lowered, "an ambient AWS_SESSION_TOKEN must not be mixed into the s3_* pair"


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_sign_s3_request_without_body_uses_the_s3_pair_when_it_differs_from_the_aws_identity(method):
    from litellm.llms.bedrock.files.transformation import BedrockFilesConfig, _BedrockS3RequestParams

    signed_headers = BedrockFilesConfig()._sign_s3_request_without_body(
        method=method,
        api_base="https://s3.us-east-1.amazonaws.com/safe-bucket/litellm-bedrock-files-model-id-abc.jsonl",
        aws_region_name="us-east-1",
        request_params=_BedrockS3RequestParams.model_validate(_SPLIT_IDENTITY_PARAMS),
    )

    assert _authorization(signed_headers).startswith("AWS4-HMAC-SHA256 Credential=AKIAS3ONLY/"), (
        f"the S3 {method} must be signed by s3_access_key_id, not the Bedrock aws_access_key_id"
    )


def test_file_download_identity_survives_the_typed_s3_params(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.llms.bedrock.files.transformation import S3_SIGNED_REQUEST_HEADERS_PARAM

    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", ["user_api_key_alias"])
    monkeypatch.setattr(litellm, "bedrock_session_name_fields", ["user_api_key_alias"])
    sts: Final = MagicMock()
    sts.assume_role.return_value = {
        "Credentials": {
            "AccessKeyId": "ASIAFILEIDENTITY",
            "SecretAccessKey": "secret",
            "SessionToken": "token",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        }
    }
    params: Final[dict[str, object]] = {
        "aws_access_key_id": "AKIACALLER",
        "aws_secret_access_key": "caller-secret",
        "aws_region_name": "us-east-1",
        "aws_role_name": "arn:aws:iam::123456789012:role/file-identity",
        "s3_bucket_name": "safe-bucket",
        "litellm_metadata": {"user_api_key_alias": "file-caller"},
    }
    with patch.dict(os.environ, {}, clear=True), patch("boto3.client", return_value=sts):
        BedrockFilesConfig().transform_file_content_request(
            file_content_request={"file_id": "s3://safe-bucket/litellm-bedrock-files-model-id-abc.jsonl"},
            optional_params={},
            litellm_params=params,
        )
    assert sts.assume_role.call_args.kwargs["Tags"] == ({"Key": "user_api_key_alias", "Value": "file-caller"},)
    assert sts.assume_role.call_args.kwargs["RoleSessionName"] == "file-caller"
    assert _authorization(params[S3_SIGNED_REQUEST_HEADERS_PARAM]).startswith(
        "AWS4-HMAC-SHA256 Credential=ASIAFILEIDENTITY/"
    )


def test_transform_file_content_request_signs_with_the_s3_pair_from_litellm_params():
    from litellm.llms.bedrock.files.transformation import S3_SIGNED_REQUEST_HEADERS_PARAM, BedrockFilesConfig

    litellm_params = {
        **_SPLIT_IDENTITY_PARAMS,
        "s3_bucket_name": "safe-bucket",
    }
    BedrockFilesConfig().transform_file_content_request(
        file_content_request={"file_id": "s3://safe-bucket/litellm-bedrock-files-model-id-abc.jsonl"},
        optional_params={},
        litellm_params=litellm_params,
    )

    assert _authorization(litellm_params[S3_SIGNED_REQUEST_HEADERS_PARAM]).startswith(
        "AWS4-HMAC-SHA256 Credential=AKIAS3ONLY/"
    )


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_async_create_file(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> None:
    signing_time: Final = datetime(2026, 10, 10, tzinfo=timezone.utc)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    monkeypatch.setattr("botocore.auth.get_current_datetime", lambda: signing_time)
    put_route: Final = respx_mock.put(
        url__regex=(
            r"https://s3\.us-west-2\.amazonaws\.com/"
            r"litellm-proxy-941277531214/.+\.jsonl$"
        )
    ).respond(status_code=200)

    class BatchFile(BytesIO):
        name: str = "bedrock_batch_completions.jsonl"

    file_obj: Final = await litellm.acreate_file(
        file=BatchFile((Path(__file__).parent / "input_batch_completions.jsonl").read_bytes()),
        purpose="batch",
        custom_llm_provider="bedrock",
        s3_bucket_name="litellm-proxy-941277531214",
    )

    request: Final = put_route.calls.last.request
    assert str(request.url).startswith("https://s3.us-west-2.amazonaws.com/litellm-proxy-941277531214/")
    assert "/litellm-bedrock-files-us.anthropic.claude-haiku-4-5-20251001-v1-0-" in str(request.url)
    assert str(request.url).endswith(".jsonl")
    assert request.headers["Authorization"].startswith("AWS4-HMAC-SHA256")
    assert b'"recordId"' in request.content
    assert file_obj.id.startswith("s3://litellm-proxy-941277531214/litellm-bedrock-files-")
    assert file_obj.filename.endswith(".jsonl")


_VALID_BATCH_LINE: Final = json.dumps(
    {
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "bedrock/amazon.nova-pro-v1:0",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 10,
        },
    }
)
_MALFORMED_BATCH_JSONL: Final = f"{_VALID_BATCH_LINE}\n\n{{not json\n".encode()


class TestMalformedBatchJsonl:
    """A malformed line in a batch input file is the client's mistake, so it must come back as a 400 that names the
    line, not escape as a JSONDecodeError the proxy reports as a 500 (#45060)."""

    def test_create_file_request_rejects_a_malformed_line_with_a_400(self):
        from litellm.llms.bedrock.files.transformation import BedrockFilesConfig

        with pytest.raises(litellm.BadRequestError) as exc_info:
            BedrockFilesConfig().transform_create_file_request(
                model="amazon.nova-pro-v1:0",
                create_file_data={
                    "file": ("batch.jsonl", _MALFORMED_BATCH_JSONL, "application/jsonl"),
                    "purpose": "batch",
                },
                optional_params={
                    "aws_access_key_id": "test-key-id",
                    "aws_secret_access_key": "test-secret",
                    "aws_region_name": "us-west-2",
                },
                litellm_params={"s3_bucket_name": "litellm-batch-bucket"},
            )
        assert exc_info.value.status_code == 400
        assert "line 3" in exc_info.value.message


    @pytest.mark.parametrize("content_type", ["application/jsonl", "application/x-jsonl"])
    @pytest.mark.parametrize(
        "file_content",
        [_MALFORMED_BATCH_JSONL, f"{_VALID_BATCH_LINE}\n\n[1, 2]\n".encode()],
        ids=["invalid-json", "array-line"],
    )
    def test_create_file_rejects_a_malformed_line_before_uploading(self, content_type: str, file_content: bytes):
        """application/x-jsonl is not on the batch MIME allowlist, so the upload skips conversion for it; the line
        check must still run so the broken file is rejected instead of landing in S3 unchanged."""
        with respx.mock as router:
            any_request: Final = router.route()
            with pytest.raises(litellm.BadRequestError) as exc_info:
                litellm.create_file(
                    file=("batch.jsonl", file_content, content_type),
                    purpose="batch",
                    custom_llm_provider="bedrock",
                    model="bedrock/amazon.nova-pro-v1:0",
                    s3_bucket_name="litellm-batch-bucket",
                    aws_region_name="us-west-2",
                    aws_access_key_id="test-key-id",
                    aws_secret_access_key="test-secret",
                )
        assert exc_info.value.status_code == 400
        assert "line 3" in exc_info.value.message
        assert not any_request.called


_VALID_BATCH_RECORD: Final = json.loads(_VALID_BATCH_LINE)




_CLAUDE_BODY_WITH_A_LIST_ROLE_BEFORE_A_SYSTEM_MESSAGE: Final = {
    "model": "bedrock/us.anthropic.claude-haiku-5-5",
    "max_tokens": 20,
    "messages": [
        {"role": "user", "content": "hi"},
        {"role": ["user"], "content": "ok"},
        {"role": "system", "content": "Be terse."},
    ],
}


def _batch_line(body: object) -> str:
    return json.dumps({**_VALID_BATCH_RECORD, "body": body})


def _batch_line_with_body(field: str, value: object) -> str:
    return _batch_line({**_VALID_BATCH_RECORD["body"], field: value})


_BATCH_S3_IMAGE: Final = "s3://media-bucket/dir/cat.png"
_BATCH_S3_MEDIA_REFUSAL: Final = (
    f"Batch input file line 2 has s3:// media URLs ({_BATCH_S3_IMAGE}). "
    "LiteLLM does not accept s3:// media URLs in Bedrock batch files, so send the media inline as base64 data"
)
_CHAT_BATCH_LINE_WITH_AN_S3_IMAGE: Final = _batch_line_with_body(
    "messages",
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _BATCH_S3_IMAGE}}]}],
)
_S3_IMAGE_PART: Final = {"type": "image_url", "image_url": {"url": _BATCH_S3_IMAGE}}
_CHAT_BATCH_LINE_WITH_THE_SAME_S3_IMAGE_TWICE: Final = _batch_line_with_body(
    "messages", [{"role": "user", "content": [_S3_IMAGE_PART, _S3_IMAGE_PART]}]
)
_RESPONSES_BATCH_LINE_WITH_AN_S3_IMAGE: Final = json.dumps(
    {
        "custom_id": "req-2",
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": "bedrock/amazon.nova-pro-v1:0",
            "input": [{"role": "user", "content": [{"type": "input_image", "image_url": _BATCH_S3_IMAGE}]}],
        },
    }
)


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("file_content", "expected_message"),
    [
        pytest.param(
            f"{_VALID_BATCH_LINE}\n[1, 2]\n".encode(), "Batch input file line 2 is not a JSON object", id="array-line"
        ),
        pytest.param(
            f"[1, 2]\n{_VALID_BATCH_LINE}\n".encode(), "Batch input file line 1 is not a JSON object", id="array-first"
        ),
        pytest.param(
            f"{_VALID_BATCH_LINE}\n{_batch_line(None)}\n".encode(),
            "Batch input file line 2 has a body that is missing or not a JSON object",
            id="null-body",
        ),
        pytest.param(
            f"{_batch_line('hello')}\n".encode(),
            "Batch input file line 1 has a body that is missing or not a JSON object",
            id="string-body",
        ),
        pytest.param(
            f"{_batch_line_with_body('model', 123)}\n".encode(),
            "Batch input file line 1 has a body.model that is not a string",
            id="int-model",
        ),
        pytest.param(
            f"{_batch_line_with_body('model', None)}\n".encode(),
            "Batch input file line 1 has a body.model that is not a string",
            id="null-model",
        ),
        pytest.param(
            f"{_VALID_BATCH_LINE}\n{_CHAT_BATCH_LINE_WITH_AN_S3_IMAGE}\n".encode(),
            _BATCH_S3_MEDIA_REFUSAL,
            id="chat-s3-image",
        ),
        pytest.param(
            f"{_VALID_BATCH_LINE}\n{_RESPONSES_BATCH_LINE_WITH_AN_S3_IMAGE}\n".encode(),
            _BATCH_S3_MEDIA_REFUSAL,
            id="responses-s3-image",
        ),
        pytest.param(
            f"{_VALID_BATCH_LINE}\n{_CHAT_BATCH_LINE_WITH_THE_SAME_S3_IMAGE_TWICE}\n".encode(),
            _BATCH_S3_MEDIA_REFUSAL,
            id="chat-repeated-s3-image",
        ),
        pytest.param(
            f"{_VALID_BATCH_LINE}\n{'[' * 1_000_000}{']' * 1_000_000}\n".encode(),
            "Batch input file line 2 could not be parsed",
            id="deep-nesting",
        ),
        pytest.param(
            f'{_VALID_BATCH_LINE}\n{{"custom_id": "req-2\n'.encode(),
            "Batch input file line 2 is not valid JSON: Unterminated string starting at column 15",
            id="unterminated-string",
        ),
        pytest.param(
            f"{_VALID_BATCH_LINE}\n".encode() + b'{"custom_id": "\xff"}\n',
            "Batch input file line 2 is not valid UTF-8",
            id="non-utf8",
        ),
    ],
)
async def test_create_file_rejects_a_malformed_batch_line_with_a_400_before_uploading(
    respx_mock: respx.MockRouter, file_content: bytes, expected_message: str
) -> None:
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await litellm.acreate_file(
            file=("batch.jsonl", file_content, "application/jsonl"),
            purpose="batch",
            custom_llm_provider="bedrock",
            s3_bucket_name="litellm-batch-bucket",
            aws_region_name="us-west-2",
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.message.startswith(expected_message)
    assert not put_route.called


async def _create_batch_file(file_content: str) -> None:
    await litellm.acreate_file(
        file=("batch.jsonl", file_content.encode(), "application/jsonl"),
        purpose="batch",
        custom_llm_provider="bedrock",
        s3_bucket_name="litellm-batch-bucket",
        aws_region_name="us-west-2",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
    )


_UNCONVERTIBLE_SECOND_LINE: Final = "Batch input file line 2 could not be converted to a Bedrock batch record: "
_CLAUDE_BATCH_MODEL: Final = "bedrock/us.anthropic.claude-haiku-5-5"


def _image_batch_line(model: str, image_url: str) -> str:
    content: Final = [{"type": "image_url", "image_url": {"url": image_url}}]
    return _batch_line({"model": model, "max_tokens": 10, "messages": [{"role": "user", "content": content}]})


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_create_file_keeps_the_unsupported_params_error_of_a_refused_row_and_names_its_line(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)
    refused_line: Final = _batch_line(
        {
            "model": _CLAUDE_BATCH_MODEL,
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": True,
        }
    )

    with pytest.raises(litellm.UnsupportedParamsError, match="logprobs") as exc_info:
        await _create_batch_file(f"{_VALID_BATCH_LINE}\n{refused_line}\n")

    assert exc_info.value.status_code == 400
    assert _UNCONVERTIBLE_SECOND_LINE in exc_info.value.message
    assert str(exc_info.value).startswith(f"{_UNCONVERTIBLE_SECOND_LINE}bedrock does not support parameters")
    assert not put_route.called


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unconvertible_line",
    [
        pytest.param(_batch_line_with_body("messages", "hi"), id="string-messages"),
        pytest.param(_batch_line(_CLAUDE_BODY_WITH_A_LIST_ROLE_BEFORE_A_SYSTEM_MESSAGE), id="claude-list-role"),
        pytest.param(
            json.dumps(
                {
                    "custom_id": "req-2",
                    "method": "POST",
                    "url": "/v1/embeddings",
                    "body": {"model": "bedrock/cohere.embed-english-v3", "input": "hi"},
                }
            ),
            id="unsupported-embedding-model",
        ),
    ],
)
async def test_create_file_refuses_an_unconvertible_row_with_a_bad_request_error_naming_its_line(
    respx_mock: respx.MockRouter, unconvertible_line: str
) -> None:
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _create_batch_file(f"{_VALID_BATCH_LINE}\n{unconvertible_line}\n")

    assert exc_info.value.status_code == 400
    assert str(exc_info.value).startswith(_UNCONVERTIBLE_SECOND_LINE)
    assert not put_route.called


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_create_file_keeps_the_param_and_code_of_a_refused_responses_row(respx_mock: respx.MockRouter) -> None:
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)
    roleless_line: Final = json.dumps(
        {
            "custom_id": "req-2",
            "method": "POST",
            "url": "/v1/responses",
            "body": {"model": _CLAUDE_BATCH_MODEL, "input": [{"type": "message", "content": "hi"}]},
        }
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _create_batch_file(f"{_VALID_BATCH_LINE}\n{roleless_line}\n")

    assert (exc_info.value.param, exc_info.value.code) == ("input[0].role", "invalid_value")
    assert str(exc_info.value).startswith(_UNCONVERTIBLE_SECOND_LINE)
    assert "litellm.BadRequestError" not in str(exc_info.value)
    assert not put_route.called


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "scheme"),
    [("bedrock/amazon.nova-pro-v1:0", "https"), (_CLAUDE_BATCH_MODEL, "http")],
    ids=["nova", "claude"],
)
@pytest.mark.parametrize(
    ("host", "fetch_outcome"),
    [
        pytest.param("images.example.com", httpx.Response(404), id="not-found"),
        pytest.param("images.example.com", httpx.ReadTimeout("timed out"), id="timeout"),
        pytest.param("images.example.com:port", httpx.Response(200), id="invalid-url"),
    ],
)
async def test_create_file_answers_a_failed_image_fetch_with_a_400_naming_the_line(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    scheme: str,
    host: str,
    fetch_outcome: httpx.Response | Exception,
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    respx_mock.get(f"{scheme}://images.example.com/cat.png").mock(side_effect=[fetch_outcome] * 3)
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _create_batch_file(f"{_VALID_BATCH_LINE}\n{_image_batch_line(model, f'{scheme}://{host}/cat.png')}\n")

    assert exc_info.value.status_code == 400
    assert _UNCONVERTIBLE_SECOND_LINE in exc_info.value.message
    assert not put_route.called


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_create_file_uploads_s3_values_that_no_converse_record_sends_as_an_s3_source(
    respx_mock: respx.MockRouter,
) -> None:
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)
    passthrough_messages: Final = [{"role": "user", "content": [_S3_IMAGE_PART]}]
    passthrough_line: Final = _batch_line(
        {"model": "bedrock/openai.gpt-oss-120b-1:0", "max_tokens": 10, "messages": passthrough_messages}
    )
    metadata_only_line: Final = _batch_line_with_body("metadata", {"url": _BATCH_S3_IMAGE})

    await litellm.acreate_file(
        file=("batch.jsonl", f"{passthrough_line}\n{metadata_only_line}\n".encode(), "application/jsonl"),
        purpose="batch",
        custom_llm_provider="bedrock",
        s3_bucket_name="litellm-batch-bucket",
        aws_region_name="us-west-2",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
    )

    passthrough_record, metadata_only_record = (
        json.loads(line) for line in put_route.calls.last.request.content.decode().split("\n")
    )
    assert passthrough_record["modelInput"]["messages"] == passthrough_messages
    assert metadata_only_record["recordId"] == _VALID_BATCH_RECORD["custom_id"]


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_create_file_accepts_a_batch_file_with_a_utf8_byte_order_mark(respx_mock: respx.MockRouter) -> None:
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)

    await litellm.acreate_file(
        file=("batch.jsonl", f"\ufeff{_VALID_BATCH_LINE}\n".encode(), "application/jsonl"),
        purpose="batch",
        custom_llm_provider="bedrock",
        s3_bucket_name="litellm-batch-bucket",
        aws_region_name="us-west-2",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
    )

    uploaded_record: Final = json.loads(put_route.calls.last.request.content)
    assert uploaded_record["recordId"] == _VALID_BATCH_RECORD["custom_id"]
    assert "/litellm-bedrock-files-amazon.nova-pro-v1-0-" in str(put_route.calls.last.request.url)


@pytest.mark.usefixtures(httpx_transport.__name__)
@pytest.mark.asyncio
async def test_create_file_uploads_a_bedrock_format_batch_file_unchanged_when_its_mime_type_skips_conversion(
    respx_mock: respx.MockRouter,
) -> None:
    put_route: Final = respx_mock.put(url__regex=r"https://s3\..+").respond(status_code=200)
    bedrock_line: Final = json.dumps(
        {"recordId": "req-1", "modelInput": {"messages": [{"role": "user", "content": [{"text": "Hello"}]}]}}
    )

    await litellm.acreate_file(
        file=("batch.jsonl", f"{bedrock_line}\n".encode(), "application/x-jsonl"),
        purpose="batch",
        custom_llm_provider="bedrock",
        s3_bucket_name="litellm-batch-bucket",
        aws_region_name="us-west-2",
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
    )

    assert put_route.calls.last.request.content == f"{bedrock_line}\n".encode()


_HOSTED_MCP_TOOL: Final = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}
_BATCH_MODELS: Final = (
    "bedrock/us.amazon.nova-pro-v1:0",
    "bedrock/us.anthropic.claude-sonnet-4-6",
    "bedrock/openai.gpt-oss-120b-1:0",
)


def _uploaded_row(
    model: str, url: str, body: Mapping[str, object], deployment_drop_params: bool | None
) -> Mapping[str, object]:
    upload: Final = BedrockFilesConfig().transform_create_file_request(
        model="",
        create_file_data={
            "file": (
                "batch.jsonl",
                json.dumps({"custom_id": "row-1", "method": "POST", "url": url, "body": body}).encode(),
                "application/jsonl",
            ),
            "purpose": "batch",
        },
        optional_params={
            "aws_access_key_id": "test-key-id",
            "aws_secret_access_key": "test-secret",
            "aws_region_name": "us-west-2",
        },
        litellm_params={
            "s3_bucket_name": "litellm-batch-bucket",
            "model": model,
            **({} if deployment_drop_params is None else {"drop_params": deployment_drop_params}),
        },
    )
    return json.loads(upload["data"])["modelInput"]


def _uploaded_hosted_mcp_row(
    model: str, row_drop_params: object, deployment_drop_params: bool | None
) -> Mapping[str, object]:
    body: Final = {
        "model": model,
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [_HOSTED_MCP_TOOL, _WEATHER_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "deepwiki"}},
        **({} if row_drop_params is None else {"drop_params": row_drop_params}),
    }
    return _uploaded_row(model, "/v1/chat/completions", body, deployment_drop_params)


@pytest.mark.parametrize("model", _BATCH_MODELS)
@pytest.mark.parametrize(
    ("row_drop_params", "deployment_drop_params"), [(None, True), (True, None)], ids=["deployment", "row"]
)
def test_batch_row_drops_a_hosted_mcp_tool_and_its_tool_choice_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, model: str, row_drop_params: bool | None, deployment_drop_params: bool | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    model_input: Final = _uploaded_hosted_mcp_row(model, row_drop_params, deployment_drop_params)

    assert "get_weather" in json.dumps(model_input)
    assert "deepwiki" not in json.dumps(model_input)
    assert "drop_params" not in model_input


_ROW_VALUE_KEEPS_DROPPING_OFF: Final = "this row sets `drop_params` to a value that does not turn dropping on"
_SET_DROP_PARAMS_ANYWHERE: Final = (
    "on the row, in `router_settings.default_litellm_params`, or on the deployment the upload names, to drop it."
)


@pytest.mark.parametrize("model", _BATCH_MODELS)
@pytest.mark.parametrize(
    ("row_drop_params", "deployment_drop_params", "advice", "misleading_advice"),
    [
        (None, None, _SET_DROP_PARAMS_ANYWHERE, "this row sets"),
        (False, True, _ROW_VALUE_KEEPS_DROPPING_OFF, "router_settings"),
        ("no", True, _ROW_VALUE_KEEPS_DROPPING_OFF, "drop_params: false"),
        (0, True, _ROW_VALUE_KEEPS_DROPPING_OFF, "drop_params: false"),
    ],
    ids=["unset", "row_false_wins", "row_no_wins", "row_zero_wins"],
)
def test_batch_row_with_a_hosted_mcp_tool_is_refused_with_advice_that_matches_why_it_was_refused(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    row_drop_params: object,
    deployment_drop_params: bool | None,
    advice: str,
    misleading_advice: str,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.UnsupportedParamsError) as exc_info:
        _uploaded_hosted_mcp_row(model, row_drop_params, deployment_drop_params)

    assert exc_info.value.status_code == 400
    assert "`deepwiki`" in exc_info.value.message
    assert advice in exc_info.value.message
    assert misleading_advice not in exc_info.value.message
    assert "litellm_proxy/mcp" not in exc_info.value.message


_RESPONSES_WEATHER_TOOL: Final = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {}},
}


@pytest.mark.parametrize("model", _BATCH_MODELS)
@pytest.mark.parametrize(
    ("row_drop_params", "deployment_drop_params"), [(None, True), (True, None)], ids=["deployment", "row"]
)
def test_batch_responses_row_drops_a_tool_choice_that_forces_the_dropped_hosted_mcp_server(
    monkeypatch: pytest.MonkeyPatch, model: str, row_drop_params: bool | None, deployment_drop_params: bool | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    body: Final = {
        "model": model,
        "input": "hi",
        "max_output_tokens": 10,
        "tools": [_HOSTED_MCP_TOOL, _RESPONSES_WEATHER_TOOL],
        "tool_choice": {"type": "mcp", "server_label": "deepwiki"},
        **({} if row_drop_params is None else {"drop_params": row_drop_params}),
    }

    model_input: Final = json.dumps(_uploaded_row(model, "/v1/responses", body, deployment_drop_params))

    assert "get_weather" in model_input
    assert "deepwiki" not in model_input
    assert "toolChoice" not in model_input
    assert "tool_choice" not in model_input
    assert "drop_params" not in model_input


_CHAT_ROW: Final = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10}
_FORCE_DEEPWIKI: Final = {"type": "mcp", "server_label": "deepwiki"}
_FORCE_DOCS: Final = {"type": "mcp", "server_label": "docs"}
_RESPONSES_ROW: Final = {"input": "hi", "max_output_tokens": 10}
_REAL_TIME_MCP_CHOICE_REFUSAL: Final = (
    "tool_choice type 'mcp' forces an OpenAI hosted tool and is only supported for azure, litellm_proxy, openai"
)
_REAL_TIME_CALLS: Final = MappingProxyType(
    {"/v1/chat/completions": litellm.completion, "/v1/responses": litellm.responses}
)


@pytest.mark.parametrize("model", _BATCH_MODELS)
@pytest.mark.parametrize(
    ("url", "body", "drop_params", "cause"),
    [
        pytest.param(
            "/v1/chat/completions",
            {**_CHAT_ROW, "tools": [_HOSTED_MCP_TOOL, _WEATHER_TOOL], "tool_choice": _FORCE_DOCS},
            True,
            "This request sends no hosted MCP tool with server_label `docs`. Send that tool or remove the tool_choice.",
            id="chat-another-server",
        ),
        pytest.param(
            "/v1/chat/completions",
            {**_CHAT_ROW, "tools": [_WEATHER_TOOL], "tool_choice": _FORCE_DEEPWIKI},
            True,
            "This request sends no hosted MCP tool with server_label `deepwiki`. "
            "Send that tool or remove the tool_choice.",
            id="chat-no-mcp-tool",
        ),
        pytest.param(
            "/v1/chat/completions",
            {**_CHAT_ROW, "tools": [_HOSTED_MCP_TOOL, _WEATHER_TOOL], "tool_choice": _FORCE_DEEPWIKI},
            False,
            "Set drop_params to true to drop this tool_choice together with the hosted MCP tool `deepwiki`, "
            "or remove both.",
            id="chat-drop-params-off",
        ),
        pytest.param(
            "/v1/responses",
            {**_RESPONSES_ROW, "tools": [_HOSTED_MCP_TOOL, _RESPONSES_WEATHER_TOOL], "tool_choice": _FORCE_DOCS},
            True,
            "This request sends no hosted MCP tool with server_label `docs`. Send that tool or remove the tool_choice.",
            id="responses-another-server",
        ),
        pytest.param(
            "/v1/responses",
            {**_RESPONSES_ROW, "tools": [_RESPONSES_WEATHER_TOOL], "tool_choice": _FORCE_DEEPWIKI},
            True,
            "This request sends no hosted MCP tool with server_label `deepwiki`. "
            "Send that tool or remove the tool_choice.",
            id="responses-no-mcp-tool",
        ),
    ],
)
def test_batch_row_is_refused_like_a_real_time_call_when_drop_params_cannot_drop_its_mcp_tool_choice(
    monkeypatch: pytest.MonkeyPatch, model: str, url: str, body: Mapping[str, object], drop_params: bool, cause: str
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError) as batch:
        _uploaded_row(model, url, {"model": model, **body}, drop_params)
    with pytest.raises(litellm.BadRequestError) as real_time:
        _REAL_TIME_CALLS[url](
            model=model, **body, drop_params=drop_params, api_key="test-bedrock-token", aws_region_name="us-west-2"
        )

    assert batch.value.status_code == 400
    assert _REAL_TIME_MCP_CHOICE_REFUSAL in batch.value.message
    assert batch.value.message.endswith(f"custom_llm_provider=bedrock. {cause}")
    assert real_time.value.message.endswith(f"custom_llm_provider=bedrock. {cause}")


@pytest.mark.parametrize("model", _BATCH_MODELS)
@pytest.mark.parametrize(
    ("url", "body"),
    [
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
                "tools": [_HOSTED_MCP_TOOL, _WEATHER_TOOL],
                "tool_choice": {"type": "function", "function": {"name": "deepwiki"}},
            },
        ),
        (
            "/v1/responses",
            {
                "input": "hi",
                "max_output_tokens": 10,
                "tools": [_HOSTED_MCP_TOOL, _RESPONSES_WEATHER_TOOL],
                "tool_choice": {"type": "mcp", "server_label": "deepwiki"},
            },
        ),
    ],
    ids=["chat", "responses"],
)
def test_batch_row_with_a_null_drop_params_takes_its_deployments_drop_params(
    monkeypatch: pytest.MonkeyPatch, model: str, url: str, body: Mapping[str, object]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    model_input: Final = json.dumps(_uploaded_row(model, url, {"model": model, **body, "drop_params": None}, True))

    assert "get_weather" in model_input
    assert "deepwiki" not in model_input
    assert "drop_params" not in model_input
