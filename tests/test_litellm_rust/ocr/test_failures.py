import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from pydantic import JsonValue

import litellm
from tests.test_litellm_rust.ocr.data import (
    OCR_RESPONSE,
    call,
    call_aocr,
    call_ocr,
)
from tests.test_litellm_rust.support.callback_recorder import RecordingLogger
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec

pytestmark = pytest.mark.requires_rust_extension

TEXTRACT_MODEL: Final = "aws_textract/analyze-document"
TEXTRACT_DOCUMENT: Final = {"type": "image_url", "image_url": "data:image/png;base64,iVBORw0KGgo="}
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

[profile litellm-qa-role-sso-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = litellm-qa-sso-logged-out
region = us-east-1

[profile litellm-qa-role-partial-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = litellm-qa-partial-keys
region = us-east-1

[profile litellm-qa-process-with-stray-key]
credential_process = /bin/false
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile litellm-qa-imds-source-with-stray-key]
credential_source = Ec2InstanceMetadata
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile litellm-qa-role-imds-source-with-stray-key]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
credential_source = Ec2InstanceMetadata
aws_access_key_id = litellm-qa-access-key-id
region = us-east-1

[profile litellm-qa-role-imds-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
credential_source = Ec2InstanceMetadata
region = us-east-1

[profile litellm-qa-role-self-source]
role_arn = arn:aws:iam::123456789012:role/litellm-qa
source_profile = litellm-qa-role-self-source
region = us-east-1
"""
TEXTRACT_ROLE: Final = "arn:aws:iam::123456789012:role/litellm-qa"
NO_CREDENTIALS_FOUND: Final = (
    "no AWS credentials were found, none are set for the call, in the environment or in the AWS config files, "
    "and no container or instance metadata endpoint supplied any"
)
PARTIAL_ENVIRONMENT_KEYS: Final = (
    "the environment sets AWS_ACCESS_KEY_ID without AWS_SECRET_ACCESS_KEY, set both or neither"
)
SSO_START_URL: Final = "https://litellm-qa-never-logged-in.awsapps.com/start"
SSO_SESSION: Final = "litellm-qa-never-logged-in"
SSO_PORTAL_ERRORS: Final = {
    401: "UnauthorizedException",
    403: "ForbiddenException",
    429: "TooManyRequestsException",
    500: "InternalServerException",
}
UNUSABLE_AWS_PROFILES: Final = (
    (
        "litellm-qa-missing-profile",
        "the AWS profile litellm-qa-missing-profile is not in the AWS config or credentials files",
    ),
    (
        "litellm-qa-region-only",
        "the AWS profile litellm-qa-region-only has no credentials, add aws_access_key_id and "
        "aws_secret_access_key, an SSO login or another credential source to it",
    ),
    (
        "litellm-qa-partial-keys",
        "the AWS profile litellm-qa-partial-keys sets aws_access_key_id without aws_secret_access_key, "
        "set both keys or neither",
    ),
    (
        "litellm-qa-sso-logged-out",
        "the AWS profile litellm-qa-sso-logged-out uses AWS SSO and has no valid login, "
        "run `aws sso login --profile litellm-qa-sso-logged-out`",
    ),
    (
        "litellm-qa-sso-session-logged-out",
        "the AWS profile litellm-qa-sso-session-logged-out uses AWS SSO and has no valid login, "
        "run `aws sso login --profile litellm-qa-sso-session-logged-out`",
    ),
)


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


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_upstream_status(
    server: RecordingServer,
    asynchronous: bool,
) -> None:
    upstream: Final = ResponseSpec(body={"detail": "invalid provider option"}, status=422)
    server.enqueue(upstream)
    arguments: Final = {
        "model": "vertex_ai/mistral-ocr-latest",
        "vertex_project": "test-project",
        "vertex_location": "us-central1",
        "num_retries": 0,
    }
    with pytest.raises(litellm.BadRequestError) as caught:
        await call(server, asynchronous, **arguments)
    assert caught.value.status_code == upstream.status
    assert caught.value.response.status_code == upstream.status


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("preserved", ["body", "headers"])
async def test_ocr_contract_provider_error_details(
    server: RecordingServer,
    asynchronous: bool,
    preserved: str,
) -> None:
    payload: Final = {"message": "rate limited"}
    headers: Final = {"Retry-After": "17", "X-Request-ID": "ocr-request-123", "X-Future-Header": "retained"}
    server.enqueue(ResponseSpec(body=payload, status=429, headers=headers))
    with pytest.raises(litellm.RateLimitError) as caught:
        await call(server, asynchronous, num_retries=0)
    response: Final = caught.value.response
    assert isinstance(response, httpx.Response)
    if preserved == "body":
        assert response.content == json.dumps(payload).encode()
    else:
        for name, value in headers.items():
            assert response.headers.get(name.lower()) == value
            assert response.headers.get(name.upper()) == value


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_invalid_response_format(
    server: RecordingServer,
    asynchronous: bool,
) -> None:
    server.expected_requests = 0
    with pytest.raises(litellm.UnsupportedParamsError) as caught:
        await call(server, asynchronous, req_format="bogus", num_retries=0)
    assert caught.value.status_code == 400
    for value in ("req_format", "bogus", "native", "litellm"):
        assert value in str(caught.value)
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "document,field",
    [
        ([], "document"),
        ({"document_url": "https://example.com/a.pdf"}, "type"),
        ({"type": "text"}, "type"),
    ],
)
async def test_ocr_contract_malformed_document_is_actionable(
    server: RecordingServer,
    asynchronous: bool,
    document: JsonValue,
    field: str,
) -> None:
    server.expected_requests = None
    with pytest.raises(litellm.BadRequestError) as caught:
        await call(server, asynchronous, document=document, num_retries=0)
    assert caught.value.status_code == 400
    assert field.lower() in str(caught.value).lower()
    assert "NoneType: None" not in str(caught.value)
    assert "indices must be" not in str(caught.value)
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "option,value,field",
    [("pages", [-1], "pages"), ("features", [1], "features"), ("outputContentFormat", "html", "drop_params")],
)
async def test_ocr_contract_azure_invalid_options_are_bad_requests(
    server: RecordingServer,
    asynchronous: bool,
    option: str,
    value: JsonValue,
    field: str,
) -> None:
    server.expected_requests = 0
    arguments: Final = {"model": "azure_ai/doc-intelligence/prebuilt-read", option: value, "num_retries": 0}
    with pytest.raises(litellm.BadRequestError) as caught:
        await call(server, asynchronous, **arguments)
    assert caught.value.status_code == 400
    assert field in str(caught.value)
    assert server.requests == []


def test_native_ocr_maps_provider_400_with_public_provider_details(server: RecordingServer) -> None:
    server.enqueue(ResponseSpec(body={"message": "invalid OCR request"}, status=400))

    with pytest.raises(litellm.BadRequestError) as caught:
        call_ocr(server)

    assert caught.value.status_code == 400
    assert caught.value.model == "mistral-ocr-latest"
    assert caught.value.llm_provider == "mistral"
    assert "invalid OCR request" in str(caught.value)


class TokenAbort(BaseException):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("failure", ["ordinary", "abort"], ids=["value-error", "base-exception"])
async def test_native_azure_ocr_token_provider_failure_prevents_pre_call_callback_and_request(
    server: RecordingServer,
    isolated_azure_auth: None,
    asynchronous: bool,
    failure: str,
) -> None:
    server.expected_requests = 0
    calls: Final = []
    recorder: Final = RecordingLogger()
    original: Final = {"ordinary": ValueError("token unavailable"), "abort": TokenAbort("abort")}

    def token_provider() -> object:
        calls.append("token")
        raise original[failure]

    arguments: Final = {
        "model": "azure_ai/mistral-ocr-latest",
        "api_key": None,
        "azure_ad_token_provider": token_provider,
        "callbacks": [recorder],
    }
    expected: Final = TokenAbort if failure == "abort" else litellm.APIConnectionError
    with pytest.raises(expected) as caught:
        await call_aocr(server, **arguments) if asynchronous else call_ocr(server, **arguments)
    assert calls == ["token"]
    assert server.requests == []
    assert "log_pre_api_call" not in recorder.names
    if failure == "ordinary":
        assert "Failed to get Azure AD token: token unavailable" in str(caught.value)
        assert isinstance(caught.value.__context__, RuntimeError)
        assert caught.value.__context__.__cause__ is original[failure]
    else:
        assert caught.value is original[failure]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_native_file_preparation_preserves_reader_exception(server: RecordingServer, asynchronous: bool) -> None:
    server.expected_requests = 0
    failure: Final = RuntimeError("reader failed")

    class Reader:
        def read(self) -> bytes:
            raise failure

    document: Final = {"type": "file", "file": Reader()}
    with pytest.raises(litellm.APIConnectionError, match="reader failed") as caught:
        await call_aocr(server, document=document) if asynchronous else call_ocr(server, document=document)
    assert caught.value.__context__ is failure


COHERE_IMAGE: Final = {"type": "image_url", "image_url": "data:image/png;base64,YWJj"}


FILE_SIZE_LIMIT: Final = 50 * 1024 * 1024


class IntReader:
    def read(self) -> int:
        return 1


def oversized_file(tmp_path: Path) -> Path:
    path: Final = tmp_path / "large.pdf"
    with path.open("wb") as stream:
        stream.truncate(FILE_SIZE_LIMIT + 1)
    return path


def empty_token() -> str:
    return ""


def unused_token() -> str:
    raise AssertionError("the token provider must not run")


@dataclass(frozen=True, slots=True)
class PublicFailure:
    arguments: Callable[[Path], dict[str, object]]
    error: type[Exception]
    match: str
    provider_requests: int = 0
    response: ResponseSpec | None = None
    cause: type[BaseException] | None = None


PUBLIC_FAILURES: Final = {
    "unknown-req-format": PublicFailure(
        lambda _: {"req_format": "raw"}, litellm.BadRequestError, "Invalid `req_format`"
    ),
    "empty-file": PublicFailure(
        lambda _: {"document": {"type": "file", "file": BytesIO(b"")}}, litellm.BadRequestError, "File is empty"
    ),
    "oversized-file": PublicFailure(
        lambda tmp_path: {"document": {"type": "file", "file": oversized_file(tmp_path)}},
        litellm.BadRequestError,
        "exceeds the size limit",
    ),
    "missing-file": PublicFailure(
        lambda tmp_path: {"document": {"type": "file", "file": tmp_path / "missing.pdf"}},
        litellm.APIConnectionError,
        "File not found",
        cause=FileNotFoundError,
    ),
    "reader-returns-non-bytes": PublicFailure(
        lambda _: {"document": {"type": "file", "file": IntReader()}},
        litellm.APIConnectionError,
        "bytes or str",
        cause=TypeError,
    ),
    "cohere-non-image": PublicFailure(
        lambda _: {"model": "cohere/parse-v5.0"}, litellm.BadRequestError, "only accepts `image_url`"
    ),
    "cohere-unknown-format": PublicFailure(
        lambda _: {"model": "cohere/parse-v5.0", "document": COHERE_IMAGE, "output_format": "html"},
        litellm.BadRequestError,
        "output_format",
    ),
    "azure-missing-api-base": PublicFailure(
        lambda _: {
            "model": "azure_ai/mistral-ocr-latest",
            "api_key": None,
            "api_base": None,
            "azure_ad_token_provider": unused_token,
        },
        litellm.APIConnectionError,
        "Missing Azure AI API Base",
    ),
    "azure-empty-token": PublicFailure(
        lambda _: {
            "model": "azure_ai/mistral-ocr-latest",
            "api_key": None,
            "azure_ad_token": "static-token",
            "azure_ad_token_provider": empty_token,
        },
        litellm.APIConnectionError,
        "Missing Azure AI credentials",
    ),
    "upstream-500": PublicFailure(
        lambda _: {},
        litellm.InternalServerError,
        "provider unavailable",
        provider_requests=1,
        response=ResponseSpec(body={"message": "provider unavailable"}, status=500),
    ),
    "invalid-provider-response": PublicFailure(
        lambda _: {},
        litellm.APIConnectionError,
        "pages",
        provider_requests=1,
        response=ResponseSpec(body={"pages": "invalid"}),
    ),
    "response-over-limit": PublicFailure(
        lambda _: {"max_response_bytes": len(json.dumps(OCR_RESPONSE).encode()) - 1},
        litellm.APIConnectionError,
        "OCR response exceeds the size limit",
        provider_requests=1,
    ),
    "timeout": PublicFailure(
        lambda _: {"timeout": 0.01},
        litellm.Timeout,
        "",
        provider_requests=1,
        response=ResponseSpec(body=OCR_RESPONSE, delay=0.2),
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("failure", PUBLIC_FAILURES.values(), ids=PUBLIC_FAILURES.keys())
async def test_native_failures_raise_the_public_exception_class(
    server: RecordingServer,
    isolated_azure_auth: None,
    tmp_path: Path,
    asynchronous: bool,
    failure: PublicFailure,
) -> None:
    server.expected_requests = failure.provider_requests
    if failure.response is not None:
        server.enqueue(failure.response)

    with pytest.raises(failure.error, match=failure.match) as caught:
        await call(server, asynchronous, **failure.arguments(tmp_path))

    assert len(server.requests) == failure.provider_requests
    if failure.cause is not None:
        assert isinstance(caught.value.__context__, failure.cause)


@pytest.mark.asyncio
@pytest.mark.usefixtures("aws_config_file")
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("aws_profile_name", "cause"), UNUSABLE_AWS_PROFILES)
async def test_ocr_contract_unusable_textract_credentials_are_authentication_errors(
    server: RecordingServer, asynchronous: bool, aws_profile_name: str, cause: str
) -> None:
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call(
            server,
            asynchronous,
            model=TEXTRACT_MODEL,
            document=dict(TEXTRACT_DOCUMENT),
            aws_profile_name=aws_profile_name,
            aws_region_name="us-east-1",
            num_retries=0,
        )
    assert caught.value.status_code == 401
    assert caught.value.llm_provider == "aws_textract"
    assert cause in str(caught.value)
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_an_aws_profile_env_naming_a_logged_out_sso_profile_is_an_authentication_error(
    server: RecordingServer, asynchronous: bool, aws_config_file: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "litellm-qa-sso-session-logged-out")
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call(
            server,
            asynchronous,
            model=TEXTRACT_MODEL,
            document=dict(TEXTRACT_DOCUMENT),
            aws_region_name="us-east-1",
            num_retries=0,
        )
    assert caught.value.status_code == 401
    assert "run `aws sso login --profile litellm-qa-sso-session-logged-out`" in str(caught.value)
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("aws_config_file")
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_a_textract_credential_process_outage_stays_a_server_error(
    server: RecordingServer, asynchronous: bool
) -> None:
    server.expected_requests = 0
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call(
            server,
            asynchronous,
            model=TEXTRACT_MODEL,
            document=dict(TEXTRACT_DOCUMENT),
            aws_profile_name="litellm-qa-cred-process-fails",
            aws_region_name="us-east-1",
            num_retries=0,
        )
    assert caught.value.status_code == 500
    assert server.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("aws_config_file")
@pytest.mark.parametrize(
    ("aws_profile_name", "public_error_type", "status", "message"),
    [
        (
            "litellm-qa-sso-session-logged-out",
            litellm.AuthenticationError,
            401,
            "run `aws sso login --profile litellm-qa-sso-session-logged-out`",
        ),
        ("litellm-qa-cred-process-fails", litellm.APIConnectionError, 500, "could not load AWS profile credentials"),
    ],
    ids=["sso-logged-out", "credential-process-outage"],
)
async def test_ocr_contract_a_router_deployment_aws_profile_decides_the_credential_error(
    server: RecordingServer,
    aws_profile_name: str,
    public_error_type: type[litellm.APIConnectionError | litellm.AuthenticationError],
    status: int,
    message: str,
) -> None:
    server.expected_requests = 0
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "textract",
                "litellm_params": {
                    "model": TEXTRACT_MODEL,
                    "api_base": server.base_url,
                    "aws_profile_name": aws_profile_name,
                    "aws_region_name": "us-east-1",
                },
            }
        ],
        num_retries=0,
    )
    with pytest.raises(public_error_type) as caught:
        await router.aocr(model="textract", document=dict(TEXTRACT_DOCUMENT))
    assert caught.value.status_code == status
    assert caught.value.llm_provider == "aws_textract"
    assert message in str(caught.value)
    assert server.requests == []


def log_in_to_sso(home: Path) -> None:
    cache: Final = home / ".aws" / "sso" / "cache"
    cache.mkdir(parents=True)
    token: Final = {
        "startUrl": SSO_START_URL,
        "region": "us-east-1",
        "accessToken": "litellm-qa-sso-token",
        "expiresAt": "2099-01-01T00:00:00Z",
    }
    for identifier in (SSO_START_URL, SSO_SESSION):
        (cache / f"{hashlib.sha1(identifier.encode()).hexdigest()}.json").write_text(json.dumps(token))


def answer_with(server: RecordingServer, status: int) -> None:
    server.expected_requests = None
    server.default_response = ResponseSpec(
        body={"message": f"litellm-qa portal answered {status}"},
        status=status,
        headers={"x-amzn-errortype": SSO_PORTAL_ERRORS[status]},
    )


async def call_textract(server: RecordingServer, asynchronous: bool, **arguments: object) -> None:
    await call(
        server,
        asynchronous,
        model=TEXTRACT_MODEL,
        document=dict(TEXTRACT_DOCUMENT),
        aws_region_name="us-east-1",
        num_retries=0,
        **arguments,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("aws_profile_name", ["litellm-qa-sso-logged-out", "litellm-qa-sso-session-logged-out"])
@pytest.mark.parametrize("status", [500, 429, 403])
async def test_ocr_contract_an_sso_portal_failure_behind_a_valid_login_stays_a_server_error(
    server: RecordingServer,
    asynchronous: bool,
    aws_profile_name: str,
    status: int,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_in_to_sso(tmp_path)
    monkeypatch.setenv("AWS_ENDPOINT_URL_SSO", server.base_url)
    answer_with(server, status)
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(server, asynchronous, aws_profile_name=aws_profile_name)
    assert caught.value.status_code == 500
    assert "has no valid login" not in str(caught.value)
    assert {request.path.split("?")[0] for request in server.requests} == {"/federation/credentials"}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("aws_profile_name", ["litellm-qa-sso-logged-out", "litellm-qa-sso-session-logged-out"])
async def test_ocr_contract_an_sso_portal_that_rejects_the_login_is_an_authentication_error(
    server: RecordingServer,
    asynchronous: bool,
    aws_profile_name: str,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_in_to_sso(tmp_path)
    monkeypatch.setenv("AWS_ENDPOINT_URL_SSO", server.base_url)
    answer_with(server, 401)
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, aws_profile_name=aws_profile_name)
    assert caught.value.status_code == 401
    assert f"run `aws sso login --profile {aws_profile_name}`" in str(caught.value)
    assert {request.path.split("?")[0] for request in server.requests} == {"/federation/credentials"}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("status", [500, 403])
async def test_ocr_contract_a_container_credentials_failure_behind_a_region_only_aws_profile_stays_a_server_error(
    server: RecordingServer,
    asynchronous: bool,
    status: int,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "litellm-qa-region-only")
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", f"{server.base_url}/container-credentials")
    answer_with(server, status)
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name)
    assert caught.value.status_code == 500
    assert "has no credentials" not in str(caught.value)
    assert {request.path for request in server.requests} == {"/container-credentials"}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_a_default_profile_without_sso_login_is_an_authentication_error(
    server: RecordingServer,
    asynchronous: bool,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config: Final = tmp_path / "default-sso-config"
    config.write_text(
        f"[default]\nsso_start_url = {SSO_START_URL}\nsso_region = us-east-1\n"
        "sso_account_id = 123456789012\nsso_role_name = LiteLLMQa\nregion = us-east-1\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous)
    assert caught.value.status_code == 401
    assert "run `aws sso login --profile default`" in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("arguments", "aws_profile", "cause"),
    [
        (
            {"aws_profile_name": "litellm-qa-role-sso-source"},
            None,
            "run `aws sso login --profile litellm-qa-sso-logged-out`",
        ),
        (
            {"aws_profile_name": "litellm-qa-role-partial-source"},
            None,
            "the AWS profile litellm-qa-partial-keys sets aws_access_key_id without aws_secret_access_key",
        ),
        (
            {"aws_role_name": "arn:aws:iam::123456789012:role/litellm-qa"},
            "litellm-qa-sso-logged-out",
            "run `aws sso login --profile litellm-qa-sso-logged-out`",
        ),
    ],
    ids=["role-profile-sso-source", "role-profile-partial-source", "assumed-role-default-chain-sso-profile"],
)
async def test_ocr_contract_a_role_whose_source_credentials_the_caller_must_fix_is_an_authentication_error(
    server: RecordingServer,
    asynchronous: bool,
    arguments: dict[str, str],
    aws_profile: str | None,
    cause: str,
    aws_config_file: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if aws_profile is not None:
        monkeypatch.setenv("AWS_PROFILE", aws_profile)
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, **arguments)
    assert caught.value.status_code == 401
    assert cause in str(caught.value)


ENVIRONMENT_KEY_HALVES: Final = {
    "access-key-only": {"AWS_ACCESS_KEY_ID": "litellm-qa-environment-key"},
    "secret-only": {"AWS_SECRET_ACCESS_KEY": "litellm-qa-environment-key"},
    "blank-access-key": {"AWS_ACCESS_KEY_ID": " "},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("variables", "cause"),
    [
        (ENVIRONMENT_KEY_HALVES["access-key-only"], PARTIAL_ENVIRONMENT_KEYS),
        (ENVIRONMENT_KEY_HALVES["secret-only"], NO_CREDENTIALS_FOUND),
        (ENVIRONMENT_KEY_HALVES["blank-access-key"], NO_CREDENTIALS_FOUND),
    ],
    ids=["access-key-only", "secret-only", "blank-access-key"],
)
async def test_ocr_contract_only_an_access_key_without_its_secret_names_the_environment(
    server: RecordingServer,
    asynchronous: bool,
    variables: dict[str, str],
    cause: str,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name)
    assert caught.value.status_code == 401
    assert cause in str(caught.value)


LEFTOVER_SETTINGS: Final = {
    "environment-access-key-only": ({"AWS_ACCESS_KEY_ID": "litellm-qa-environment-key"}, {}),
    "environment-secret-only": ({"AWS_SECRET_ACCESS_KEY": "litellm-qa-environment-key"}, {}),
    "blank-environment-access-key": ({"AWS_ACCESS_KEY_ID": " "}, {}),
    "missing-aws-profile": ({"AWS_PROFILE": "litellm-qa-missing-profile"}, {}),
    "call-access-key-only": ({}, {"aws_access_key_id": "litellm-qa-call-key"}),
}
LEFTOVER_MESSAGES: Final = (
    PARTIAL_ENVIRONMENT_KEYS,
    "that AWS_PROFILE selects",
    "this call's AWS settings give",
    NO_CREDENTIALS_FOUND,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(("variables", "arguments"), LEFTOVER_SETTINGS.values(), ids=LEFTOVER_SETTINGS.keys())
@pytest.mark.parametrize("endpoint", ["container", "instance-metadata"])
async def test_ocr_contract_a_credentials_endpoint_outage_behind_a_leftover_setting_stays_a_server_error(
    server: RecordingServer,
    asynchronous: bool,
    variables: dict[str, str],
    arguments: dict[str, str],
    endpoint: str,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    if endpoint == "container":
        monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", f"{server.base_url}/container-credentials")
        answer_with(server, 500)
    else:
        serve_instance_metadata(server, monkeypatch, 500)
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert caught.value.status_code == 500
    assert not any(message in str(caught.value) for message in LEFTOVER_MESSAGES)
    assert server.requests != []


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "aws_profile_name",
    [
        "litellm-qa-process-with-stray-key",
        "litellm-qa-imds-source-with-stray-key",
        "litellm-qa-role-imds-source-with-stray-key",
    ],
)
async def test_ocr_contract_a_stray_access_key_does_not_hide_the_profile_credential_source(
    server: RecordingServer, asynchronous: bool, aws_profile_name: str, aws_config_file: None
) -> None:
    server.expected_requests = 0
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(server, asynchronous, aws_profile_name=aws_profile_name)
    assert caught.value.status_code == 500
    assert "set both keys or neither" not in str(caught.value)


def serve_instance_metadata(server: RecordingServer, monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    monkeypatch.delenv("AWS_EC2_METADATA_DISABLED")
    monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", server.base_url)
    server.expected_requests = None
    server.default_response = ResponseSpec(body=f"litellm-qa instance metadata answered {status}", status=status)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("status", "public_error_type", "public_status", "cause"),
    [
        (405, litellm.AuthenticationError, 401, NO_CREDENTIALS_FOUND),
        (404, litellm.AuthenticationError, 401, NO_CREDENTIALS_FOUND),
        (500, litellm.APIConnectionError, 500, "failed to load IMDS session token"),
    ],
    ids=["method-not-allowed", "not-found", "server-error"],
)
async def test_ocr_contract_an_instance_metadata_service_that_is_not_aws_s_means_no_credentials(
    server: RecordingServer,
    asynchronous: bool,
    status: int,
    public_error_type: type[litellm.APIConnectionError | litellm.AuthenticationError],
    public_status: int,
    cause: str,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_instance_metadata(server, monkeypatch, status)
    with pytest.raises(public_error_type) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name)
    assert caught.value.status_code == public_status
    assert cause in str(caught.value)
    assert {(request.method, request.path) for request in server.requests} == {("PUT", "/latest/api/token")}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_half_an_environment_key_pair_is_named_on_a_host_without_aws_instance_metadata(
    server: RecordingServer,
    asynchronous: bool,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_instance_metadata(server, monkeypatch, 405)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "litellm-qa-environment-key")
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name)
    assert caught.value.status_code == 401
    assert PARTIAL_ENVIRONMENT_KEYS in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_an_assumed_role_with_no_source_credentials_is_an_authentication_error(
    server: RecordingServer, asynchronous: bool, aws_config_file: None, tmp_path: Path
) -> None:
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(
            server,
            asynchronous,
            aws_role_name=TEXTRACT_ROLE,
            aws_session_name=tmp_path.name,
        )
    assert caught.value.status_code == 401
    assert NO_CREDENTIALS_FOUND in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("aws_profile", "arguments"),
    [
        ("litellm-qa-role-imds-source", {}),
        (None, {"aws_profile_name": "litellm-qa-role-imds-source"}),
        ("litellm-qa-role-imds-source", {"aws_role_name": TEXTRACT_ROLE}),
    ],
    ids=["aws-profile", "aws-profile-name", "aws-profile-role-source"],
)
@pytest.mark.parametrize("instance_metadata_status", [405, None], ids=["method-not-allowed", "disabled"])
async def test_ocr_contract_an_instance_metadata_failure_a_selected_profile_asked_for_stays_a_server_error(
    server: RecordingServer,
    asynchronous: bool,
    aws_profile: str | None,
    arguments: dict[str, str],
    instance_metadata_status: int | None,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server.expected_requests = 0
    if instance_metadata_status is not None:
        serve_instance_metadata(server, monkeypatch, instance_metadata_status)
    if aws_profile is not None:
        monkeypatch.setenv("AWS_PROFILE", aws_profile)
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert caught.value.status_code == 500
    assert NO_CREDENTIALS_FOUND not in str(caught.value)
    assert {(request.method, request.path) for request in server.requests} <= {("PUT", "/latest/api/token")}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("instance_metadata", ["disabled", "unreachable"])
@pytest.mark.parametrize("arguments", [{}, {"aws_role_name": TEXTRACT_ROLE}], ids=["default-chain", "role-source"])
async def test_ocr_contract_no_aws_credentials_anywhere_reads_the_same_on_every_host(
    server: RecordingServer,
    asynchronous: bool,
    instance_metadata: str,
    arguments: dict[str, str],
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if instance_metadata == "unreachable":
        monkeypatch.delenv("AWS_EC2_METADATA_DISABLED")
        monkeypatch.setenv("AWS_EC2_METADATA_SERVICE_ENDPOINT", "http://127.0.0.1:9")
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert caught.value.status_code == 401
    assert NO_CREDENTIALS_FOUND in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("instance_metadata_status", [None, 405], ids=["disabled", "method-not-allowed"])
@pytest.mark.parametrize("arguments", [{}, {"aws_role_name": TEXTRACT_ROLE}], ids=["default-chain", "role-source"])
async def test_ocr_contract_an_aws_profile_no_file_defines_is_named_when_the_lookup_found_nothing(
    server: RecordingServer,
    asynchronous: bool,
    instance_metadata_status: int | None,
    arguments: dict[str, str],
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "litellm-qa-missing-profile")
    server.expected_requests = 0
    if instance_metadata_status is not None:
        serve_instance_metadata(server, monkeypatch, instance_metadata_status)
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert caught.value.status_code == 401
    assert (
        "the AWS profile litellm-qa-missing-profile that AWS_PROFILE selects is not in the AWS config or "
        "credentials files"
    ) in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("arguments", "cause"),
    [
        (
            {"aws_access_key_id": "litellm-qa-call-key"},
            "this call's AWS settings give an access key ID without a secret access key, set both or neither",
        ),
        (
            {"aws_secret_access_key": "litellm-qa-call-secret"},
            "this call's AWS settings give a secret access key without an access key ID, set both or neither",
        ),
        (
            {"aws_access_key_id": "litellm-qa-call-key", "aws_role_name": TEXTRACT_ROLE},
            "this call's AWS settings give an access key ID without a secret access key, set both or neither",
        ),
    ],
    ids=["access-key-only", "secret-only", "access-key-only-role-source"],
)
async def test_ocr_contract_half_a_key_pair_the_call_set_is_named(
    server: RecordingServer,
    asynchronous: bool,
    arguments: dict[str, str],
    cause: str,
    aws_config_file: None,
    tmp_path: Path,
) -> None:
    server.expected_requests = 0
    with pytest.raises(litellm.AuthenticationError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert caught.value.status_code == 401
    assert cause in str(caught.value)
    assert NO_CREDENTIALS_FOUND not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_an_sts_refusal_behind_a_missing_aws_profile_keeps_sts_s_answer(
    server: RecordingServer,
    asynchronous: bool,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "litellm-qa-missing-profile")
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", f"{server.base_url}/container-credentials")
    container_credentials: Final = ResponseSpec(
        body={
            "AccessKeyId": "ASIALITELLMQACONTAINER",
            "SecretAccessKey": "litellm-qa-container-secret",
            "Token": "litellm-qa-container-token",
            "Expiration": "2099-01-01T00:00:00Z",
        }
    )
    refusal: Final = ResponseSpec(
        body=(
            b'<ErrorResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><Error><Type>Sender</Type>'
            b"<Code>AccessDenied</Code><Message>litellm-qa role refused</Message></Error>"
            b"<RequestId>litellm-qa</RequestId></ErrorResponse>"
        ),
        status=403,
        headers={"content-type": "text/xml"},
    )
    server.expected_requests = None
    for response in (container_credentials, refusal, container_credentials):
        server.enqueue(response)
    server.default_response = refusal
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(
            server,
            asynchronous,
            aws_role_name=TEXTRACT_ROLE,
            aws_sts_endpoint=server.base_url,
            aws_session_name=tmp_path.name,
        )
    assert caught.value.status_code == 500
    assert "AccessDenied" in str(caught.value)
    assert "that AWS_PROFILE selects" not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("aws_web_identity_token", "public_error_type", "status", "cause"),
    [
        (
            "litellm-qa-missing-web-identity-secret",
            litellm.AuthenticationError,
            401,
            "the AWS web identity token reference resolved to no token",
        ),
        (
            "os.environ/AWS_WEB_IDENTITY_TOKEN",
            litellm.BadRequestError,
            400,
            "the AWS web identity token must name a secret or an oidc/ provider, not an environment variable",
        ),
    ],
    ids=["missing-secret", "environment-reference"],
)
async def test_ocr_contract_a_web_identity_token_the_caller_must_fix_is_a_client_error(
    server: RecordingServer,
    asynchronous: bool,
    aws_web_identity_token: str,
    public_error_type: type[litellm.AuthenticationError | litellm.BadRequestError],
    status: int,
    cause: str,
    aws_config_file: None,
    tmp_path: Path,
) -> None:
    server.expected_requests = 0
    with pytest.raises(public_error_type) as caught:
        await call_textract(
            server,
            asynchronous,
            aws_role_name=TEXTRACT_ROLE,
            aws_web_identity_token=aws_web_identity_token,
            aws_session_name=tmp_path.name,
        )
    assert caught.value.status_code == status
    assert caught.value.llm_provider == "aws_textract"
    assert cause in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("aws_profile", "arguments"),
    [
        (None, {"aws_profile_name": "litellm-qa-role-self-source"}),
        ("litellm-qa-role-self-source", {}),
        ("litellm-qa-role-self-source", {"aws_role_name": TEXTRACT_ROLE}),
    ],
    ids=["aws-profile-name", "aws-profile", "aws-profile-role-source"],
)
async def test_ocr_contract_a_role_sourcing_itself_without_keys_stays_a_server_error(
    server: RecordingServer,
    asynchronous: bool,
    aws_profile: str | None,
    arguments: dict[str, str],
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if aws_profile is not None:
        monkeypatch.setenv("AWS_PROFILE", aws_profile)
    server.expected_requests = 0
    with pytest.raises(litellm.APIConnectionError) as caught:
        await call_textract(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert caught.value.status_code == 500


@dataclass(frozen=True, slots=True)
class TextractFailure:
    error_type: type[Exception]
    status_code: int | None
    message: str


async def textract_failure(server: RecordingServer, asynchronous: bool, **arguments: object) -> TextractFailure:
    with pytest.raises((litellm.AuthenticationError, litellm.APIConnectionError)) as caught:
        await call_textract(server, asynchronous, **arguments)
    return TextractFailure(type(caught.value), caught.value.status_code, str(caught.value))


MISSING_AWS_PROFILE: Final = (
    "the AWS profile litellm-qa-missing-profile that AWS_PROFILE selects is not in the AWS config or credentials files"
)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("arguments", "instance_metadata_status", "cause"),
    [
        ({}, None, MISSING_AWS_PROFILE),
        ({"aws_role_name": TEXTRACT_ROLE}, None, MISSING_AWS_PROFILE),
        ({}, 405, MISSING_AWS_PROFILE),
        (
            {"aws_access_key_id": "litellm-qa-call-key"},
            None,
            "this call's AWS settings give an access key ID without a secret access key, set both or neither",
        ),
    ],
    ids=["default-chain", "role-source", "instance-metadata-method-not-allowed", "call-access-key-only"],
)
async def test_ocr_contract_a_missing_aws_profile_is_named_on_every_call(
    server: RecordingServer,
    asynchronous: bool,
    arguments: dict[str, str],
    instance_metadata_status: int | None,
    cause: str,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_PROFILE", "litellm-qa-missing-profile")
    server.expected_requests = 0
    if instance_metadata_status is not None:
        serve_instance_metadata(server, monkeypatch, instance_metadata_status)
    first: Final = await textract_failure(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    second: Final = await textract_failure(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    third: Final = await textract_failure(server, asynchronous, aws_session_name=tmp_path.name, **arguments)
    assert (first.error_type, first.status_code) == (litellm.AuthenticationError, 401)
    assert cause in first.message
    assert second == first
    assert third == first


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_ocr_contract_a_role_whose_container_source_is_down_asks_it_no_more_after_the_first_call(
    server: RecordingServer,
    asynchronous: bool,
    aws_config_file: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", f"{server.base_url}/container-credentials")
    answer_with(server, 500)
    role: Final = f"arn:aws:iam::123456789012:role/litellm-qa-{tmp_path.name}"
    first: Final = await textract_failure(server, asynchronous, aws_role_name=role)
    after_first: Final = len(server.requests)
    second: Final = await textract_failure(server, asynchronous, aws_role_name=role)
    after_second: Final = len(server.requests)
    third: Final = await textract_failure(server, asynchronous, aws_role_name=role)
    after_third: Final = len(server.requests)
    assert (first.status_code, second.status_code, third.status_code) == (500, 500, 500)
    assert {request.path for request in server.requests} == {"/container-credentials"}
    assert after_third - after_second == after_second - after_first
    assert after_second - after_first < after_first
