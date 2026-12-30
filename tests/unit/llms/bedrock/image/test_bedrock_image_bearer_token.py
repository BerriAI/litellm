from unittest.mock import Mock


def test_image_generation_bearer_token_never_runs_the_sigv4_credential_chain(monkeypatch):
    """The host's AWS profile does not exist, so resolving SigV4 credentials
    raises; a bearer-token deployment must still sign the request with the
    bearer token alone."""
    from litellm.llms.bedrock.image_generation.image_handler import BedrockImageGeneration

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer-token-12345")
    monkeypatch.setenv("AWS_PROFILE_NAME", "litellm-no-such-aws-profile")

    request = BedrockImageGeneration()._prepare_request(
        model="stability.stable-image-core-v1:1",
        prompt="A cute baby sea otter",
        optional_params={"aws_region_name": "us-west-2"},
        api_base=None,
        extra_headers=None,
        api_key=None,
        logging_obj=Mock(),
    )

    assert request.prepped.headers["Authorization"] == "Bearer env-bearer-token-12345"


def test_image_generation_signs_with_the_call_s_own_aws_keys_over_the_env_bearer_token(monkeypatch):
    from litellm.llms.bedrock.image_generation.image_handler import BedrockImageGeneration

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer-token-12345")

    request = BedrockImageGeneration()._prepare_request(
        model="stability.stable-image-core-v1:1",
        prompt="A cute baby sea otter",
        optional_params={
            "aws_region_name": "us-west-2",
            "aws_access_key_id": "caller-key-id",
            "aws_secret_access_key": "caller-secret",
        },
        api_base=None,
        extra_headers=None,
        api_key=None,
        logging_obj=Mock(),
    )

    assert request.prepped.headers["Authorization"].startswith("AWS4-HMAC-SHA256 Credential=caller-key-id/")
