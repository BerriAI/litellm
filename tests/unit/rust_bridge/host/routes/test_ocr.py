import os
from pathlib import Path
from typing import Final

import pytest
from botocore.exceptions import NoCredentialsError, PartialCredentialsError, ProfileNotFound, SSOTokenLoadError

import litellm
from litellm.rust_bridge import _rust
from litellm.rust_bridge.host.routes.ocr import UpstreamFailure, map_failure
from litellm.rust_bridge.host.routes.ocr import response as build_ocr_response
from litellm.rust_bridge.public_call import NativeCall

REQUEST: Final = NativeCall(
    args=(),
    kwargs={"req_format": "markdown"},
    base={
        "model": "mistral/mistral-ocr-latest",
        "document": {"type": "document_url", "document_url": "https://example.com/file.pdf"},
        "api_key": "test-key",
        "api_base": None,
        "timeout": None,
        "custom_llm_provider": None,
        "extra_headers": None,
    },
)


class RustUpstreamError(Exception):
    def __init__(self, status: int, body: str, headers: tuple[tuple[str, str], ...]) -> None:
        super().__init__(status, body)
        self.headers: Final = list(headers)


class RustFormatError(Exception):
    ocr_request_format_error: Final = True


class RustAwsCredentialFailure(RuntimeError):
    def __init__(self, kind: str, missing_profile: str | None) -> None:
        super().__init__("provider authentication failed: could not load AWS profile credentials")
        self.ocr_aws_credential_failure: Final = kind
        self.ocr_missing_aws_profile: Final = missing_profile


AWS_CONFIG: Final = """\
[profile litellm-qa-region-only]
region = us-east-1

[profile litellm-qa-partial-keys]
region = us-east-1
aws_access_key_id = litellm-qa-access-key-id

[profile litellm-qa-sso-logged-out]
sso_start_url = https://litellm-qa-never-logged-in.awsapps.com/start
sso_region = us-east-1
sso_account_id = 123456789012
sso_role_name = LiteLLMQa
region = us-east-1

[profile litellm-qa-sso-session-logged-out]
sso_session = litellm-qa-never-logged-in
sso_account_id = 123456789012
sso_role_name = LiteLLMQa
region = us-east-1

[sso-session litellm-qa-never-logged-in]
sso_start_url = https://litellm-qa-never-logged-in.awsapps.com/start
sso_region = us-east-1

[profile litellm-qa-cred-process-fails]
credential_process = /bin/false
region = us-east-1

[profile litellm-qa-static-keys]
region = us-east-1
aws_access_key_id = litellm-qa-access-key-id
aws_secret_access_key = litellm-qa-secret-access-key
"""


@pytest.fixture
def aws_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(name)
    config: Final = tmp_path / "config"
    config.write_text(AWS_CONFIG)
    credentials: Final = tmp_path / "credentials"
    credentials.write_text("")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


def textract_request(aws_profile_name: str | None) -> NativeCall:
    return NativeCall(
        args=(),
        kwargs={"aws_profile_name": aws_profile_name, "aws_region_name": "us-east-1"},
        base={
            "model": "aws_textract/analyze-document",
            "document": {"type": "image_url", "image_url": "data:image/png;base64,iVBORw0KGgo="},
            "api_key": None,
            "api_base": None,
            "timeout": None,
            "custom_llm_provider": None,
            "extra_headers": None,
        },
    )


def test_rust_ocr_response_retains_provider_native_response():
    provider_response = {"status": "succeeded", "analyzeResult": {"content": "native"}}
    response = build_ocr_response(
        {
            "pages": [],
            "model": "prebuilt-layout",
            "document_annotation": None,
            "usage_info": {"pages_processed": 0},
            "object": "ocr",
            "provider_native_response": provider_response,
        }
    )

    assert response.get_provider_native_response() == provider_response
    assert response.model_dump().get("provider_native_response") is None


def test_map_failure_builds_public_error_from_upstream_status_and_headers() -> None:
    error: Final = RustUpstreamError(429, '{"message": "slow down"}', (("retry-after", "7"),))

    public_error: Final = map_failure(error, REQUEST.resolved, "mistral")

    assert isinstance(public_error, litellm.RateLimitError)
    assert public_error.status_code == 429
    assert public_error.response.headers["retry-after"] == "7"
    assert public_error.response.text == '{"message": "slow down"}'
    assert public_error.__context__ is error
    assert public_error.llm_provider == "mistral"


def test_map_failure_maps_upstream_401_to_authentication_error() -> None:
    error: Final = RustUpstreamError(401, '{"message": "Unauthorized"}', ())

    public_error: Final = map_failure(error, REQUEST.resolved, "mistral")

    assert isinstance(public_error, litellm.AuthenticationError)
    assert public_error.status_code == 401
    assert public_error.response.text == '{"message": "Unauthorized"}'
    assert public_error.__context__ is error


def test_map_failure_leaves_non_upstream_errors_unwrapped() -> None:
    error: Final = RuntimeError("bridge exploded")

    public_error: Final = map_failure(error, REQUEST.resolved, "mistral")

    assert not isinstance(public_error, UpstreamFailure)
    assert isinstance(public_error, litellm.APIConnectionError)
    assert "bridge exploded" in str(public_error)


def test_map_failure_reports_invalid_request_format_as_unsupported_params() -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="Invalid `req_format`: 'markdown'"):
        raise map_failure(RustFormatError(), REQUEST.resolved, "mistral")


def test_map_failure_reports_an_unreachable_document_as_the_callers_bad_request() -> None:
    error: Final = _rust.RustDocumentFetchError("media download failed: error sending request")

    public_error: Final = map_failure(error, REQUEST.resolved, "mistral")

    assert isinstance(public_error, litellm.DocumentFetchError)
    assert isinstance(public_error, litellm.BadRequestError)
    assert public_error.status_code == 400
    assert public_error.model == "mistral-ocr-latest"
    assert public_error.llm_provider == "mistral"
    assert public_error.message == "litellm.BadRequestError: media download failed: error sending request"
    assert "Model: mistral-ocr-latest" in (public_error.litellm_debug_info or "")
    assert public_error.__context__ is error


@pytest.mark.usefixtures("aws_config_file")
@pytest.mark.parametrize(
    ("aws_profile_name", "kind", "missing_profile", "botocore_error"),
    [
        ("litellm-qa-missing-profile", "profile_not_found", "litellm-qa-missing-profile", ProfileNotFound),
        ("litellm-qa-missing-profile", "replay", None, ProfileNotFound),
        (None, "no_credentials", None, NoCredentialsError),
        ("litellm-qa-region-only", "replay", None, NoCredentialsError),
        ("litellm-qa-partial-keys", "replay", None, PartialCredentialsError),
        ("litellm-qa-sso-logged-out", "replay", None, SSOTokenLoadError),
        ("litellm-qa-sso-session-logged-out", "replay", None, SSOTokenLoadError),
    ],
    ids=[
        "missing-profile-named-by-rust",
        "missing-profile-replayed",
        "empty-default-chain",
        "region-only",
        "partial-keys",
        "sso-logged-out",
        "sso-session-logged-out",
    ],
)
def test_map_failure_answers_401_for_textract_credentials_the_caller_must_fix(
    aws_profile_name: str | None, kind: str, missing_profile: str | None, botocore_error: type[Exception]
) -> None:
    public_error: Final = map_failure(
        RustAwsCredentialFailure(kind, missing_profile), textract_request(aws_profile_name).resolved, "aws_textract"
    )

    assert isinstance(public_error, litellm.AuthenticationError)
    assert public_error.status_code == 401
    assert public_error.llm_provider == "aws_textract"
    assert isinstance(public_error.__context__, botocore_error)
    assert f"Aws_textractException Invalid Authentication - {public_error.__context__}" in public_error.message


@pytest.mark.usefixtures("aws_config_file")
@pytest.mark.parametrize(
    ("kind", "public_error_type", "status"),
    [
        ("web_identity_reference", litellm.BadRequestError, 400),
        ("missing_web_identity_token", litellm.AuthenticationError, 401),
    ],
)
def test_map_failure_answers_a_textract_web_identity_failure_with_its_bedrock_status(
    kind: str, public_error_type: type[Exception], status: int
) -> None:
    public_error: Final = map_failure(
        RustAwsCredentialFailure(kind, None), textract_request(None).resolved, "aws_textract"
    )

    assert isinstance(public_error, public_error_type)
    assert getattr(public_error, "status_code") == status
    assert getattr(public_error, "llm_provider") == "aws_textract"


@pytest.mark.usefixtures("aws_config_file")
@pytest.mark.parametrize(
    "aws_profile_name",
    ["litellm-qa-cred-process-fails", "litellm-qa-static-keys"],
    ids=["credential-process-outage", "python-signs"],
)
def test_map_failure_keeps_the_rust_mapping_when_python_signing_raises_no_credential_error(
    aws_profile_name: str,
) -> None:
    error: Final = RustAwsCredentialFailure("replay", None)

    public_error: Final = map_failure(error, textract_request(aws_profile_name).resolved, "aws_textract")

    assert isinstance(public_error, litellm.APIConnectionError)
    assert public_error.status_code == 500
    assert public_error.__context__ is error
