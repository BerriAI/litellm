from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.bedrock_discovery import aws_environment_names
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 120)

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_DOCUMENT: Final[JsonValue] = {"type": "image_url", "image_url": "data:image/png;base64,iVBORw0KGgo="}
_AWS_CONFIG: Final = """\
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
"""


@pytest.fixture(scope="module")
def textract_proxy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[OwnedProxy]:
    directory: Final = tmp_path_factory.mktemp("ocr-aws-credentials")
    config: Final = directory / "aws-config"
    config.write_text(_AWS_CONFIG)
    credentials: Final = directory / "aws-credentials"
    credentials.write_text("")
    with (
        gateway_from_environment() as gateway,
        owned_proxy_process(
            gateway,
            directory,
            {
                "AWS_CONFIG_FILE": str(config),
                "AWS_SHARED_CREDENTIALS_FILE": str(credentials),
                "AWS_EC2_METADATA_DISABLED": "true",
            },
            remove_environment=aws_environment_names(),
            workers=1,
        ) as owned,
    ):
        yield owned


def _never_called(request: Request) -> Reply:
    raise AssertionError(f"OCR reached Textract without usable AWS credentials: {request.target}")


@pytest.mark.parametrize(
    ("aws_profile_name", "status", "error_type", "cause"),
    (
        (
            "litellm-qa-missing-profile",
            401,
            "authentication_error",
            "the AWS profile litellm-qa-missing-profile is not in the AWS config or credentials files",
        ),
        (
            "litellm-qa-sso-session-logged-out",
            401,
            "authentication_error",
            "run `aws sso login --profile litellm-qa-sso-session-logged-out`",
        ),
        ("litellm-qa-cred-process-fails", 500, "internal_server_error", "could not load AWS profile credentials"),
    ),
    ids=("missing-profile", "sso-logged-out", "credential-process-outage"),
)
def test_textract_ocr_answers_401_for_unusable_aws_credentials_and_500_for_a_credential_outage(
    textract_proxy: OwnedProxy, aws_profile_name: str, status: int, error_type: str, cause: str
) -> None:
    gateway: Final = textract_proxy.gateway
    with wire_server(_never_called) as textract, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="aws_textract/analyze-document",
            aws_region_name="us-east-1",
            aws_profile_name=aws_profile_name,
            api_base=textract.url,
            num_retries=0,
        )
        response: Final = gateway.request("POST", "/v1/ocr", {"model": model, "document": _DOCUMENT})
        error: Final = _JSON_OBJECT.validate_json(response.content)["error"]
        assert isinstance(error, dict), response.text
        assert (response.status_code, error["type"]) == (status, error_type), response.text
        assert cause in str(error["message"]), response.text
        assert textract.drain() == (), response.text
