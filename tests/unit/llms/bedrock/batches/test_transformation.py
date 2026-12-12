"""
Regression tests for ``BedrockBatchesConfig`` (the BaseBatchesConfig
implementation for Bedrock model-invocation-job batches).

This file complements (does not duplicate):
  - ``test_batch_metadata_sanitization.py`` (covers
    ``_get_openai_compatible_batch_metadata`` exhaustively)
  - ``test_handler.py`` (covers the boto3-backed handler, not this transform)

Here we lock the pure transform logic in ``transformation.py``: request
construction (S3 input/output config, model id, job name, role ARN), the
AWS-JobStatus -> OpenAI-status mapping, timestamp parsing, retrieve-request
URL/ARN handling, and the error class. AWS auth/sigv4 is the only external seam
we mock; everything else runs for real.
"""

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

import litellm
from litellm.llms.bedrock.batches.transformation import BedrockBatchesConfig
from litellm.types.utils import LlmProviders

# AWS JobStatus -> OpenAI BatchJobStatus, exactly as encoded in transformation.py
# (both transform_create_batch_response and transform_retrieve_batch_response).
STATUS_MAP = {
    "Submitted": "validating",
    "Validating": "validating",
    "Scheduled": "in_progress",
    "InProgress": "in_progress",
    "PartiallyCompleted": "completed",
    "Completed": "completed",
    "Failed": "failed",
    "Stopping": "cancelling",
    "Stopped": "cancelled",
    "Expired": "expired",
}

ARN = "arn:aws:bedrock:us-west-2:123456789012:model-invocation-job/abc1234567"


@pytest.fixture
def config() -> BedrockBatchesConfig:
    return BedrockBatchesConfig()


def _raw(body: dict, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code=status_code, json=body)


# --------------------------------------------------------------------------- #
# get_complete_batch_url
# --------------------------------------------------------------------------- #


def test_get_complete_batch_url_uses_region(config):
    url = config.get_complete_batch_url(
        api_base=None,
        api_key=None,
        model="anthropic.claude-3",
        optional_params={"aws_region_name": "eu-central-1"},
        litellm_params={},
        data={"input_file_id": "s3://b/k"},
    )
    assert url == "https://bedrock.eu-central-1.amazonaws.com/model-invocation-job"


CONTROL_PLANE_ENDPOINT: Final = "https://vpce-0abc.bedrock.us-west-2.vpce.amazonaws.com/"


def test_get_complete_batch_url_uses_configured_control_plane_endpoint(config: BedrockBatchesConfig) -> None:
    url: Final = config.get_complete_batch_url(
        api_base=None,
        api_key=None,
        model="anthropic.claude-3",
        optional_params={"aws_region_name": "us-west-2"},
        litellm_params={"aws_bedrock_control_plane_endpoint": CONTROL_PLANE_ENDPOINT},
        data={"input_file_id": "s3://b/k"},
    )
    assert url == "https://vpce-0abc.bedrock.us-west-2.vpce.amazonaws.com/model-invocation-job"


def test_proxy_deployment_credentials_carry_the_control_plane_endpoint(config: BedrockBatchesConfig) -> None:
    from litellm import Router

    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-batch",
                "litellm_params": {
                    "model": "bedrock/anthropic.claude-3",
                    "aws_region_name": "us-west-2",
                    "aws_bedrock_control_plane_endpoint": CONTROL_PLANE_ENDPOINT,
                },
            }
        ]
    )
    credentials: Final = router.get_deployment_credentials_with_provider("claude-batch")

    url: Final = config.get_complete_batch_url(
        api_base=None,
        api_key=None,
        model="anthropic.claude-3",
        optional_params={},
        litellm_params=credentials,
        data={"input_file_id": "s3://b/k"},
    )
    assert url == "https://vpce-0abc.bedrock.us-west-2.vpce.amazonaws.com/model-invocation-job"


def test_get_complete_batch_url_ignores_runtime_api_base(config: BedrockBatchesConfig) -> None:
    url: Final = config.get_complete_batch_url(
        api_base="https://bedrock-runtime.us-west-2.amazonaws.com",
        api_key=None,
        model="anthropic.claude-3",
        optional_params={"aws_region_name": "us-west-2"},
        litellm_params={"api_base": "https://bedrock-runtime.us-west-2.amazonaws.com"},
        data={"input_file_id": "s3://b/k"},
    )
    assert url == "https://bedrock.us-west-2.amazonaws.com/model-invocation-job"


def test_create_request_sends_and_signs_for_configured_control_plane_endpoint(config: BedrockBatchesConfig) -> None:
    expected_url: Final = "https://vpce-0abc.bedrock.us-west-2.vpce.amazonaws.com/model-invocation-job"
    with patch("botocore.auth.get_current_datetime", return_value=datetime(2026, 1, 1, tzinfo=timezone.utc)):
        result: Final = config.transform_create_batch_request(
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            create_batch_data={
                "input_file_id": "s3://in-bucket/input.jsonl",
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            },
            optional_params={"aws_region_name": "us-west-2"},
            litellm_params={
                "aws_batch_role_arn": "arn:aws:iam::123:role/my-batch-role",
                "aws_bedrock_control_plane_endpoint": CONTROL_PLANE_ENDPOINT,
                "aws_access_key_id": "endpoint-test-key",
                "aws_secret_access_key": "endpoint-test-secret",
            },
        )
        expected_request: Final = AWSRequest(
            method="POST", url=expected_url, data=result["data"], headers={"Content-Type": "application/json"}
        )
        SigV4Auth(Credentials("endpoint-test-key", "endpoint-test-secret"), "bedrock", "us-west-2").add_auth(
            expected_request
        )

    assert result["url"] == expected_url
    assert result["headers"]["Authorization"] == expected_request.headers["Authorization"]


# --------------------------------------------------------------------------- #
# transform_create_batch_request - request construction (sign_aws_request mocked)
# --------------------------------------------------------------------------- #


def test_create_request_builds_s3_input_output_and_arn(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-deadbeef",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({"Authorization": "signed"}, b'{"x": 1}')
        result = config.transform_create_batch_request(
            model="anthropic.claude-3-5-sonnet",
            create_batch_data={
                "input_file_id": "s3://in-bucket/path/to/input.jsonl",
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            },
            optional_params={"aws_region_name": "us-west-2"},
            litellm_params={
                "s3_output_bucket_name": "out-bucket",
                "aws_batch_role_arn": "arn:aws:iam::123:role/my-batch-role",
            },
        )

    bedrock_request = mock_sign.call_args.kwargs["data"]
    assert bedrock_request["modelId"] == "anthropic.claude-3-5-sonnet"
    assert bedrock_request["jobName"] == "litellm-batch-deadbeef"
    assert bedrock_request["roleArn"] == "arn:aws:iam::123:role/my-batch-role"
    assert bedrock_request["inputDataConfig"]["s3InputDataConfig"]["s3Uri"] == "s3://in-bucket/path/to/input.jsonl"
    assert (
        bedrock_request["outputDataConfig"]["s3OutputDataConfig"]["s3Uri"]
        == "s3://out-bucket/litellm-batch-outputs/litellm-batch-deadbeef/"
    )
    # 24h completion window -> 24 hour timeout
    assert bedrock_request["timeoutDurationInHours"] == 24
    # signing was over the bedrock endpoint via POST
    assert mock_sign.call_args.kwargs["service_name"] == "bedrock"
    assert mock_sign.call_args.kwargs["method"] == "POST"
    assert mock_sign.call_args.kwargs["endpoint_url"] == (
        "https://bedrock.us-west-2.amazonaws.com/model-invocation-job"
    )
    # the transform returns the pre-signed envelope
    assert result["method"] == "POST"
    assert result["url"] == ("https://bedrock.us-west-2.amazonaws.com/model-invocation-job")
    assert result["headers"] == {"Authorization": "signed"}


def test_create_request_defaults_output_bucket_to_input_bucket(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-cafef00d",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://same-bucket/in.jsonl"},
            optional_params={},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )
    bedrock_request = mock_sign.call_args.kwargs["data"]
    assert (
        bedrock_request["outputDataConfig"]["s3OutputDataConfig"]["s3Uri"]
        == "s3://same-bucket/litellm-batch-outputs/litellm-batch-cafef00d/"
    )


def test_create_request_adds_kms_encryption_key_when_provided(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={
                "aws_batch_role_arn": "arn:aws:iam::1:role/r",
                "s3_encryption_key_id": "kms-key-123",
            },
        )
    s3out = mock_sign.call_args.kwargs["data"]["outputDataConfig"]["s3OutputDataConfig"]
    assert s3out["s3EncryptionKeyId"] == "kms-key-123"


def test_create_request_omits_kms_key_when_absent(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
        patch(
            "litellm.llms.bedrock.common_utils.get_secret_str",
            return_value=None,
        ),
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )
    s3out = mock_sign.call_args.kwargs["data"]["outputDataConfig"]["s3OutputDataConfig"]
    assert "s3EncryptionKeyId" not in s3out


def _signed_batch_request(config, litellm_params: dict, optional_params: dict) -> dict:
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://in-bucket/in.jsonl"},
            optional_params=optional_params,
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r", **litellm_params},
        )
    return mock_sign.call_args.kwargs["data"]


@pytest.mark.parametrize(
    ("litellm_params", "optional_params", "env_owner", "expected_owner"),
    [
        pytest.param({"s3_bucket_owner": "111111111111"}, {}, None, "111111111111", id="litellm_params"),
        pytest.param({}, {"s3_bucket_owner": "222222222222"}, None, "222222222222", id="optional_params"),
        pytest.param({}, {}, "333333333333", "333333333333", id="env"),
        pytest.param(
            {"s3_bucket_owner": "111111111111"},
            {"s3_bucket_owner": "222222222222"},
            "333333333333",
            "111111111111",
            id="litellm_params_wins",
        ),
        pytest.param(
            {}, {"s3_bucket_owner": "222222222222"}, "333333333333", "222222222222", id="optional_params_beats_env"
        ),
    ],
)
def test_create_request_sets_s3_bucket_owner_on_input_and_output(
    config, monkeypatch, litellm_params, optional_params, env_owner, expected_owner
):
    monkeypatch.delenv("AWS_S3_ENCRYPTION_KEY_ID", raising=False)
    if env_owner is None:
        monkeypatch.delenv("AWS_S3_BUCKET_OWNER", raising=False)
    else:
        monkeypatch.setenv("AWS_S3_BUCKET_OWNER", env_owner)

    bedrock_request = _signed_batch_request(config, litellm_params, optional_params)

    assert bedrock_request["inputDataConfig"] == {
        "s3InputDataConfig": {"s3Uri": "s3://in-bucket/in.jsonl", "s3BucketOwner": expected_owner}
    }
    assert bedrock_request["outputDataConfig"] == {
        "s3OutputDataConfig": {
            "s3Uri": "s3://in-bucket/litellm-batch-outputs/litellm-batch-1/",
            "s3BucketOwner": expected_owner,
        }
    }


def test_create_request_omits_s3_bucket_owner_when_unset(config, monkeypatch):
    monkeypatch.delenv("AWS_S3_BUCKET_OWNER", raising=False)
    monkeypatch.delenv("AWS_S3_ENCRYPTION_KEY_ID", raising=False)

    bedrock_request = _signed_batch_request(config, {}, {})

    assert bedrock_request["inputDataConfig"] == {"s3InputDataConfig": {"s3Uri": "s3://in-bucket/in.jsonl"}}
    assert bedrock_request["outputDataConfig"] == {
        "s3OutputDataConfig": {"s3Uri": "s3://in-bucket/litellm-batch-outputs/litellm-batch-1/"}
    }


def test_create_request_keeps_kms_key_alongside_s3_bucket_owner(config, monkeypatch):
    monkeypatch.delenv("AWS_S3_BUCKET_OWNER", raising=False)
    monkeypatch.delenv("AWS_S3_ENCRYPTION_KEY_ID", raising=False)

    bedrock_request = _signed_batch_request(
        config, {"s3_bucket_owner": "111111111111", "s3_encryption_key_id": "kms-key-123"}, {}
    )

    assert bedrock_request["outputDataConfig"] == {
        "s3OutputDataConfig": {
            "s3Uri": "s3://in-bucket/litellm-batch-outputs/litellm-batch-1/",
            "s3BucketOwner": "111111111111",
            "s3EncryptionKeyId": "kms-key-123",
        }
    }


def test_create_request_omits_kms_key_when_env_var_is_blank(config, monkeypatch):
    monkeypatch.setenv("AWS_S3_ENCRYPTION_KEY_ID", "")
    monkeypatch.delenv("AWS_S3_BUCKET_OWNER", raising=False)

    bedrock_request = _signed_batch_request(config, {}, {})

    assert bedrock_request["outputDataConfig"] == {
        "s3OutputDataConfig": {"s3Uri": "s3://in-bucket/litellm-batch-outputs/litellm-batch-1/"}
    }


def test_create_request_omits_s3_bucket_owner_when_env_var_is_blank(config, monkeypatch):
    monkeypatch.setenv("AWS_S3_BUCKET_OWNER", "")
    monkeypatch.delenv("AWS_S3_ENCRYPTION_KEY_ID", raising=False)

    bedrock_request = _signed_batch_request(config, {}, {})

    assert bedrock_request["inputDataConfig"] == {"s3InputDataConfig": {"s3Uri": "s3://in-bucket/in.jsonl"}}
    assert bedrock_request["outputDataConfig"] == {
        "s3OutputDataConfig": {"s3Uri": "s3://in-bucket/litellm-batch-outputs/litellm-batch-1/"}
    }


def test_create_request_emits_real_values_alongside_blank_sibling_env_var(config, monkeypatch):
    monkeypatch.setenv("AWS_S3_ENCRYPTION_KEY_ID", "kms-key-123")
    monkeypatch.setenv("AWS_S3_BUCKET_OWNER", "")

    bedrock_request = _signed_batch_request(config, {}, {})

    assert bedrock_request["inputDataConfig"] == {"s3InputDataConfig": {"s3Uri": "s3://in-bucket/in.jsonl"}}
    assert bedrock_request["outputDataConfig"] == {
        "s3OutputDataConfig": {
            "s3Uri": "s3://in-bucket/litellm-batch-outputs/litellm-batch-1/",
            "s3EncryptionKeyId": "kms-key-123",
        }
    }


def test_create_request_missing_input_file_id_raises(config):
    with pytest.raises(ValueError, match="input_file_id is required"):
        config.transform_create_batch_request(
            model="m",
            create_batch_data={},
            optional_params={},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )


def test_create_request_missing_role_arn_raises(config, monkeypatch):
    monkeypatch.delenv("AWS_BATCH_ROLE_ARN", raising=False)
    with pytest.raises(ValueError, match="IAM role ARN is required"):
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={},
        )


def test_create_request_role_arn_from_env(config, monkeypatch):
    monkeypatch.setenv("AWS_BATCH_ROLE_ARN", "arn:aws:iam::9:role/env-role")
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={},
        )
    assert mock_sign.call_args.kwargs["data"]["roleArn"] == "arn:aws:iam::9:role/env-role"


def test_create_request_missing_model_raises(config):
    with pytest.raises(ValueError, match="Could not determine Bedrock model ID"):
        config.transform_create_batch_request(
            model="",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )


def test_create_request_no_timeout_for_non_24h_window(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={
                "input_file_id": "s3://b/in.jsonl",
                "completion_window": "48h",
            },
            optional_params={},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )
    assert "timeoutDurationInHours" not in mock_sign.call_args.kwargs["data"]


def test_create_request_forwards_bedrock_tags_from_litellm_params(config):
    tags = [
        {"key": "application", "value": "genai-proxy"},
        {"key": "team", "value": "ml-platform"},
    ]
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={
                "aws_batch_role_arn": "arn:aws:iam::1:role/r",
                "bedrock_tags": tags,
            },
        )
    assert mock_sign.call_args.kwargs["data"]["tags"] == tags


def test_create_request_forwards_bedrock_tags_from_optional_params(config):
    tags = [{"key": "env", "value": "prod"}]
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={"bedrock_tags": tags},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )
    assert mock_sign.call_args.kwargs["data"]["tags"] == tags


def test_create_request_empty_litellm_params_tags_do_not_fall_through(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={"bedrock_tags": [{"key": "env", "value": "prod"}]},
            litellm_params={
                "aws_batch_role_arn": "arn:aws:iam::1:role/r",
                "bedrock_tags": [],
            },
        )
    assert mock_sign.call_args.kwargs["data"]["tags"] == []


def test_create_request_omits_tags_when_bedrock_tags_absent(config):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params={},
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r"},
        )
    assert "tags" not in mock_sign.call_args.kwargs["data"]


@pytest.mark.parametrize(
    "bad_tags",
    [
        ["application=genai-proxy"],
        [{"key": "application"}],
        [{"value": "genai-proxy"}],
        [{"key": "application", "value": 42}],
        {"key": "application", "value": "genai-proxy"},
        "application=genai-proxy",
    ],
)
def test_create_request_rejects_malformed_bedrock_tags(config, bad_tags):
    with (
        patch.object(
            config.common_utils,
            "generate_unique_job_name",
            return_value="litellm-batch-1",
        ),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        with pytest.raises(ValueError, match="Invalid 'bedrock_tags' value"):
            config.transform_create_batch_request(
                model="m",
                create_batch_data={"input_file_id": "s3://b/in.jsonl"},
                optional_params={},
                litellm_params={
                    "aws_batch_role_arn": "arn:aws:iam::1:role/r",
                    "bedrock_tags": bad_tags,
                },
            )
    mock_sign.assert_not_called()


VPC_CONFIG: Final = {"subnetIds": ["subnet-0a1b2c3d", "subnet-4e5f6a7b"], "securityGroupIds": ["sg-0123abcd"]}


def _sent_create_request(
    config: BedrockBatchesConfig, optional_params: dict[str, object], litellm_params: dict[str, object]
) -> dict[str, object]:
    with (
        patch.object(config.common_utils, "generate_unique_job_name", return_value="litellm-batch-1"),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        mock_sign.return_value = ({}, b"{}")
        config.transform_create_batch_request(
            model="m",
            create_batch_data={"input_file_id": "s3://b/in.jsonl"},
            optional_params=optional_params,
            litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r", **litellm_params},
        )
    return mock_sign.call_args.kwargs["data"]


def test_create_request_forwards_vpc_config_from_litellm_params(config: BedrockBatchesConfig) -> None:
    sent: Final = _sent_create_request(config, {}, {"bedrock_vpc_config": VPC_CONFIG})

    assert sent["vpcConfig"] == VPC_CONFIG


def test_create_request_forwards_vpc_config_from_optional_params(config: BedrockBatchesConfig) -> None:
    sent: Final = _sent_create_request(config, {"bedrock_vpc_config": VPC_CONFIG}, {})

    assert sent["vpcConfig"] == VPC_CONFIG


def test_create_request_deployment_vpc_config_wins_over_optional_params(config: BedrockBatchesConfig) -> None:
    other: Final = {"subnetIds": ["subnet-ffff0000"], "securityGroupIds": ["sg-ffff0000"]}

    sent: Final = _sent_create_request(config, {"bedrock_vpc_config": other}, {"bedrock_vpc_config": VPC_CONFIG})

    assert sent["vpcConfig"] == VPC_CONFIG


def test_create_request_omits_vpc_config_when_absent(config: BedrockBatchesConfig) -> None:
    sent: Final = _sent_create_request(config, {}, {})

    assert "vpcConfig" not in sent


@pytest.mark.parametrize(
    "bad_vpc_config",
    [
        {"subnetIds": ["subnet-0a1b2c3d"]},
        {"securityGroupIds": ["sg-0123abcd"]},
        {"subnetIds": "subnet-0a1b2c3d", "securityGroupIds": ["sg-0123abcd"]},
        {"subnetIds": ["subnet-0a1b2c3d"], "securityGroupIds": [123]},
        ["subnet-0a1b2c3d", "sg-0123abcd"],
    ],
)
def test_create_request_rejects_malformed_vpc_config(config: BedrockBatchesConfig, bad_vpc_config: object) -> None:
    with (
        patch.object(config.common_utils, "generate_unique_job_name", return_value="litellm-batch-1"),
        patch.object(config.common_utils, "sign_aws_request") as mock_sign,
    ):
        with pytest.raises(ValueError, match="Invalid 'bedrock_vpc_config' value"):
            config.transform_create_batch_request(
                model="m",
                create_batch_data={"input_file_id": "s3://b/in.jsonl"},
                optional_params={},
                litellm_params={"aws_batch_role_arn": "arn:aws:iam::1:role/r", "bedrock_vpc_config": bad_vpc_config},
            )
    mock_sign.assert_not_called()


# --------------------------------------------------------------------------- #
# transform_create_batch_response - status mapping + LiteLLMBatch shape
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bedrock_status,openai_status", list(STATUS_MAP.items()))
def test_create_response_status_mapping(config, bedrock_status, openai_status):
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": bedrock_status}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.status == openai_status
    assert out.id == ARN
    assert out.object == "batch"


def test_create_response_unknown_status_falls_back_to_validating(config):
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "SomeFutureStatus"}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.status == "validating"


def test_create_response_default_status_when_missing(config):
    # status defaults to "Submitted" -> "validating"
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.status == "validating"


def test_create_response_in_progress_sets_in_progress_at(config):
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "InProgress"}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.status == "in_progress"
    assert isinstance(out.in_progress_at, int)


def test_create_response_non_in_progress_leaves_in_progress_at_none(config):
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "Submitted"}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.in_progress_at is None


def test_create_response_uses_original_request_fields(config):
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "Submitted"}),
        logging_obj=MagicMock(),
        litellm_params={
            "original_batch_request": {
                "endpoint": "/v1/embeddings",
                "input_file_id": "s3://b/in.jsonl",
                "completion_window": "24h",
                "metadata": {"user": "alice"},
            }
        },
    )
    assert out.endpoint == "/v1/embeddings"
    assert out.input_file_id == "s3://b/in.jsonl"
    assert out.metadata == {"user": "alice"}


def test_create_response_default_endpoint_when_no_original_request(config):
    out = config.transform_create_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "Submitted"}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.endpoint == "/v1/chat/completions"
    assert out.completion_window == "24h"


def test_create_response_raises_on_unparseable_body(config):
    bad = httpx.Response(status_code=200, text="not-json")
    with pytest.raises(ValueError, match="Failed to parse Bedrock batch response"):
        config.transform_create_batch_response(
            model=None,
            raw_response=bad,
            logging_obj=MagicMock(),
            litellm_params={},
        )


# --------------------------------------------------------------------------- #
# transform_retrieve_batch_request - ARN validation + URL construction
# --------------------------------------------------------------------------- #


def test_retrieve_request_builds_encoded_arn_url(config):
    with patch.object(config.common_utils, "sign_aws_request") as mock_sign:
        mock_sign.return_value = ({"Authorization": "signed"}, b"")
        result = config.transform_retrieve_batch_request(batch_id=ARN, optional_params={}, litellm_params={})
    # ARN is URL-encoded (colons and slashes escaped) into the path
    assert result["method"] == "GET"
    assert result["data"] is None
    assert result["headers"] == {"Authorization": "signed"}
    assert result["url"].startswith("https://bedrock.us-west-2.amazonaws.com/model-invocation-job/")
    assert "%3A" in result["url"]  # colon encoded
    assert "%2F" in result["url"]  # slash encoded
    assert mock_sign.call_args.kwargs["method"] == "GET"
    assert mock_sign.call_args.kwargs["data"] == {}


def test_retrieve_request_sends_and_signs_for_configured_control_plane_endpoint(config: BedrockBatchesConfig) -> None:
    expected_url: Final = (
        "https://vpce-0abc.bedrock.us-west-2.vpce.amazonaws.com/model-invocation-job/"
        "arn%3Aaws%3Abedrock%3Aus-west-2%3A123456789012%3Amodel-invocation-job%2Fabc1234567"
    )
    with patch("botocore.auth.get_current_datetime", return_value=datetime(2026, 1, 1, tzinfo=timezone.utc)):
        result: Final = config.transform_retrieve_batch_request(
            batch_id=ARN,
            optional_params={},
            litellm_params={
                "aws_bedrock_control_plane_endpoint": CONTROL_PLANE_ENDPOINT,
                "aws_access_key_id": "endpoint-test-key",
                "aws_secret_access_key": "endpoint-test-secret",
            },
        )
        expected_request: Final = AWSRequest(method="GET", url=expected_url, data="", headers={})
        SigV4Auth(Credentials("endpoint-test-key", "endpoint-test-secret"), "bedrock", "us-west-2").add_auth(
            expected_request
        )

    assert result["url"] == expected_url
    assert result["headers"]["Authorization"] == expected_request.headers["Authorization"]


def test_retrieve_request_rejects_non_arn(config):
    with pytest.raises(ValueError, match="Expected ARN"):
        config.transform_retrieve_batch_request(batch_id="abc1234567", optional_params={}, litellm_params={})


def test_retrieve_request_rejects_short_arn(config):
    with pytest.raises(ValueError, match="Invalid ARN format"):
        config.transform_retrieve_batch_request(
            batch_id="arn:aws:bedrock:us-west-2", optional_params={}, litellm_params={}
        )


def test_retrieve_request_rejects_bad_region(config):
    bad = "arn:aws:bedrock:US_WEST:123:model-invocation-job/x"
    with pytest.raises(ValueError, match="Invalid region in ARN"):
        config.transform_retrieve_batch_request(batch_id=bad, optional_params={}, litellm_params={})


# --------------------------------------------------------------------------- #
# transform_retrieve_batch_response - status, timestamps, files, errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bedrock_status,openai_status", list(STATUS_MAP.items()))
def test_retrieve_response_status_mapping(config, bedrock_status, openai_status):
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": bedrock_status}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.status == openai_status


def test_retrieve_response_unknown_status_falls_back_to_validating(config):
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "NewStatus"}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.status == "validating"


def test_retrieve_response_extracts_file_configs(config):
    body = {
        "jobArn": ARN,
        "status": "Completed",
        "inputDataConfig": {"s3InputDataConfig": {"s3Uri": "s3://b/in.jsonl"}},
        "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://b/out/"}},
    }
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.input_file_id == "s3://b/in.jsonl"
    assert out.output_file_id == "s3://b/out/"


def test_retrieve_response_parses_timestamps_for_completed(config):
    body = {
        "jobArn": ARN,
        "status": "Completed",
        "submitTime": "2026-04-28T12:00:00Z",
        "endTime": "2026-04-28T12:30:00Z",
        "jobExpirationTime": "2026-05-28T12:00:00Z",
    }
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    import datetime

    expect_created = int(datetime.datetime.fromisoformat("2026-04-28T12:00:00+00:00").timestamp())
    expect_completed = int(datetime.datetime.fromisoformat("2026-04-28T12:30:00+00:00").timestamp())
    expect_expires = int(datetime.datetime.fromisoformat("2026-05-28T12:00:00+00:00").timestamp())
    assert out.created_at == expect_created
    assert out.completed_at == expect_completed
    assert out.expires_at == expect_expires
    # completed -> not failed/cancelled, no in_progress timestamp
    assert out.failed_at is None
    assert out.cancelled_at is None
    assert out.in_progress_at is None


def test_retrieve_response_failed_sets_failed_at_from_end_time(config):
    body = {
        "jobArn": ARN,
        "status": "Failed",
        "endTime": "2026-04-28T12:30:00Z",
    }
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    import datetime

    assert out.failed_at == int(datetime.datetime.fromisoformat("2026-04-28T12:30:00+00:00").timestamp())
    assert out.completed_at is None
    assert out.cancelled_at is None


def test_retrieve_response_stopped_sets_cancelled_at(config):
    body = {"jobArn": ARN, "status": "Stopped", "endTime": "2026-04-28T12:30:00Z"}
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    import datetime

    assert out.cancelled_at == int(datetime.datetime.fromisoformat("2026-04-28T12:30:00+00:00").timestamp())
    assert out.completed_at is None
    assert out.failed_at is None


def test_retrieve_response_in_progress_sets_in_progress_at_from_last_modified(config):
    body = {
        "jobArn": ARN,
        "status": "InProgress",
        "lastModifiedTime": "2026-04-28T12:15:00Z",
    }
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    import datetime

    assert out.in_progress_at == int(datetime.datetime.fromisoformat("2026-04-28T12:15:00+00:00").timestamp())


def test_retrieve_response_invalid_timestamp_becomes_none(config):
    body = {
        "jobArn": ARN,
        "status": "Completed",
        "submitTime": "not-a-timestamp",
        "endTime": "also-bad",
    }
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    # created_at falls back to int(time.time()) when submitTime unparseable
    assert isinstance(out.created_at, int)
    assert out.completed_at is None


def test_retrieve_response_builds_errors_from_message(config):
    body = {"jobArn": ARN, "status": "Failed", "message": "validation failed"}
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body, status_code=400),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.errors is not None
    assert out.errors.data[0].message == "validation failed"
    assert out.errors.data[0].code == "400"


def test_retrieve_response_no_errors_when_no_message(config):
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "Completed"}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.errors is None


@pytest.mark.parametrize(
    "job_model_id,expected_endpoint",
    [
        ("amazon.titan-embed-text-v2:0", "/v1/embeddings"),
        ("arn:aws:bedrock:us-west-2::foundation-model/amazon.titan-embed-text-v2:0", "/v1/embeddings"),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "/v1/chat/completions"),
        ("a-model-the-cost-map-does-not-list", "/v1/chat/completions"),
        (None, "/v1/chat/completions"),
    ],
)
def test_retrieve_response_endpoint_follows_the_job_models_mode(
    config: BedrockBatchesConfig, job_model_id: str | None, expected_endpoint: str
) -> None:
    out: Final = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "InProgress", "modelId": job_model_id}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.endpoint == expected_endpoint


def _is_bedrock_embedding_model(cost_map_entry: Mapping[str, object]) -> bool:
    return cost_map_entry.get("litellm_provider") == "bedrock" and cost_map_entry.get("mode") == "embedding"


def _with_batch_mode(entry: Mapping[str, object]) -> dict[str, object]:
    return {**entry, "mode": "batch"}


def _without_vector_size(entry: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in entry.items() if key != "output_vector_size"}


@pytest.mark.parametrize("edit_row", [_with_batch_mode, _without_vector_size])
@pytest.mark.parametrize(
    "job_model_id",
    sorted(model_id for model_id, entry in litellm.model_cost.items() if _is_bedrock_embedding_model(entry)),
)
def test_retrieve_response_endpoint_stays_embeddings_while_the_row_keeps_either_embedding_signal(
    config: BedrockBatchesConfig,
    monkeypatch: pytest.MonkeyPatch,
    job_model_id: str,
    edit_row: Callable[[Mapping[str, object]], dict[str, object]],
) -> None:
    monkeypatch.setitem(litellm.model_cost, job_model_id, edit_row(litellm.model_cost[job_model_id]))
    out: Final = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw({"jobArn": ARN, "status": "InProgress", "modelId": job_model_id}),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.endpoint == "/v1/embeddings"


def test_retrieve_response_enriches_metadata(config):
    body = {
        "jobArn": ARN,
        "status": "Completed",
        "jobName": "litellm-batch-1",
        "modelId": "anthropic.claude-3",
        "roleArn": "arn:aws:iam::1:role/r",
        "timeoutDurationInHours": 24,
        "vpcConfig": {"subnetIds": ["subnet-1"]},
        "clientRequestToken": None,
    }
    out = config.transform_retrieve_batch_response(
        model=None,
        raw_response=_raw(body),
        logging_obj=MagicMock(),
        litellm_params={},
    )
    assert out.metadata["jobName"] == "litellm-batch-1"
    assert out.metadata["modelId"] == "anthropic.claude-3"
    assert out.metadata["roleArn"] == "arn:aws:iam::1:role/r"
    # non-string scalar is stringified
    assert out.metadata["timeoutDurationInHours"] == "24"
    # dict/list serialized to JSON string
    assert out.metadata["vpcConfig"] == '{"subnetIds": ["subnet-1"]}'
    # None-valued fields dropped
    assert "clientRequestToken" not in out.metadata


def test_retrieve_response_raises_on_unparseable_body(config):
    bad = httpx.Response(status_code=200, text="<<<not json>>>")
    with pytest.raises(ValueError, match="Failed to parse Bedrock batch response"):
        config.transform_retrieve_batch_response(
            model=None,
            raw_response=bad,
            logging_obj=MagicMock(),
            litellm_params={},
        )


# --------------------------------------------------------------------------- #
# get_error_class + custom_llm_provider
# --------------------------------------------------------------------------- #


def test_get_error_class_returns_bedrock_error(config):
    err = config.get_error_class(error_message="throttled", status_code=429, headers={})
    assert isinstance(err, Exception)
    assert err.status_code == 429
    assert "throttled" in str(err)


def test_custom_llm_provider_is_bedrock(config):
    assert config.custom_llm_provider == LlmProviders.BEDROCK


def test_validate_environment_passes_headers_through(config):
    headers = {"X-Custom": "v"}
    out = config.validate_environment(
        headers=headers,
        model="m",
        messages=[],
        optional_params={},
        litellm_params={},
    )
    assert out == headers


# --------------------------------------------------------------------------- #
# Shared BaseBatchesConfig contract suite.
# --------------------------------------------------------------------------- #

from tests.unit.llms.base_llm.batches.base_batches_config_test import (  # noqa: E402
    BatchesConfigContractTests,
)


class TestBedrockBatchesContract(BatchesConfigContractTests):
    def make_config(self):
        return BedrockBatchesConfig()

    expected_provider = LlmProviders.BEDROCK
    # Bedrock builds a real create request (no NotImplementedError); the
    # bedrock-specific create tests above cover the request/response shape.
    supports_create = True
    # Retrieve responses are parsed in this transformation layer
    # (transform_retrieve_batch_response).
    supports_retrieve_response = True

    def sample_retrieve_response_body(self) -> dict:
        return {
            "jobArn": ARN,
            "status": "Completed",
            "submitTime": "2026-04-28T12:00:00Z",
            "endTime": "2026-04-28T12:30:00Z",
            "inputDataConfig": {"s3InputDataConfig": {"s3Uri": "s3://b/in.jsonl"}},
            "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://b/out/"}},
        }

    expected_retrieve_batch_id = ARN
    expected_retrieve_status = "completed"


def test_get_complete_batch_url_cn_partition(config: BedrockBatchesConfig) -> None:
    url = config.get_complete_batch_url(
        api_base=None,
        api_key=None,
        model="anthropic.claude-3",
        optional_params={"aws_region_name": "cn-north-1"},
        litellm_params={},
        data={"input_file_id": "s3://b/k"},
    )
    assert url == "https://bedrock.cn-north-1.amazonaws.com.cn/model-invocation-job"


@pytest.mark.parametrize(
    "arn,expected_prefix",
    [
        (
            "arn:aws-cn:bedrock:cn-north-1:123456789012:model-invocation-job/abc1234567",
            "https://bedrock.cn-north-1.amazonaws.com.cn/model-invocation-job/",
        ),
        (
            "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:model-invocation-job/abc1234567",
            "https://bedrock.us-gov-west-1.amazonaws.com/model-invocation-job/",
        ),
    ],
)
def test_retrieve_request_accepts_partition_arns(config: BedrockBatchesConfig, arn: str, expected_prefix: str) -> None:
    with patch.object(config.common_utils, "sign_aws_request") as mock_sign:
        mock_sign.return_value = ({"Authorization": "signed"}, b"")
        result = config.transform_retrieve_batch_request(batch_id=arn, optional_params={}, litellm_params={})
    assert result["url"].startswith(expected_prefix)
