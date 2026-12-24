import hashlib
import hmac
import re
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from functools import reduce
from typing import Final
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import parse_qsl, quote

import httpx
import pytest

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.bedrock.common_utils import BedrockError, BedrockModelInfo
from litellm.llms.bedrock.model_listing import CONTROL_PLANE_ENDPOINT_RETRY_SECONDS
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from litellm.types.router import LiteLLM_Params
from litellm.utils import _get_valid_models_from_provider_api

ACCESS_KEY: Final = "AKIAIOSFODNN7EXAMPLE"
SECRET_KEY: Final = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
REGION: Final = "eu-central-1"
BEARER_TOKEN: Final = "bedrock-api-key-for-tests"
SECOND_PAGE_TOKEN: Final = "page2+token/with=reserved chars"
REGIONAL_HOST: Final = f"bedrock.{REGION}.amazonaws.com"
VPC_ENDPOINT_HOST: Final = f"vpce-0a1b2c3d4e5f67890-abcdefgh.bedrock.{REGION}.vpce.amazonaws.com"

ON_DEMAND_MODELS: Final = (
    {"modelId": "anthropic.claude-3-haiku-20240307-v1:0", "inferenceTypesSupported": ["ON_DEMAND"]},
    {"modelId": "amazon.nova-micro-v1:0", "inferenceTypesSupported": ["ON_DEMAND"]},
)
PROFILE_ONLY_MODEL: Final = {
    "modelId": "anthropic.claude-opus-4-5-20251101-v1:0",
    "inferenceTypesSupported": ["INFERENCE_PROFILE"],
}
PROFILE_PAGES: Final = {
    None: {
        "inferenceProfileSummaries": [
            {"inferenceProfileId": "global.anthropic.claude-opus-4-5-20251101-v1:0", "status": "ACTIVE"},
            {"inferenceProfileId": "eu.anthropic.claude-3-haiku-20240307-v1:0", "status": "INACTIVE"},
        ],
        "nextToken": SECOND_PAGE_TOKEN,
    },
    SECOND_PAGE_TOKEN: {
        "inferenceProfileSummaries": [{"inferenceProfileId": "eu.amazon.nova-micro-v1:0", "status": "ACTIVE"}],
    },
}
EXPECTED_MODELS: Final = [
    "amazon.nova-micro-v1:0",
    "anthropic.claude-3-haiku-20240307-v1:0",
    "eu.amazon.nova-micro-v1:0",
    "global.anthropic.claude-opus-4-5-20251101-v1:0",
]
SIGV4_AUTHORIZATION: Final = re.compile(
    rf"^AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/\d{{8}}/{REGION}/bedrock/aws4_request, "
    r"SignedHeaders=([^,]+), Signature=([0-9a-f]{64})$"
)


@pytest.fixture(autouse=True)
def no_ambient_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)


def _sigv4_signature_as_aws_computes_it(request: httpx.Request, signed_headers: tuple[str, ...]) -> str:
    amz_date: Final = request.headers["x-amz-date"]
    canonical_query: Final = "&".join(
        f"{quote(name, safe='-_.~')}={quote(value, safe='-_.~')}"
        for name, value in sorted(parse_qsl(request.url.query.decode(), keep_blank_values=True))
    )
    canonical_headers: Final = "".join(f"{name}:{request.headers[name].strip()}\n" for name in signed_headers)
    canonical_request: Final = "\n".join(
        (
            request.method,
            request.url.path,
            canonical_query,
            canonical_headers,
            ";".join(signed_headers),
            hashlib.sha256(request.content).hexdigest(),
        )
    )
    scope: Final = f"{amz_date[:8]}/{REGION}/bedrock/aws4_request"
    string_to_sign: Final = "\n".join(
        ("AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical_request.encode()).hexdigest())
    )
    signing_key: Final = reduce(
        lambda key, part: hmac.new(key, part.encode(), hashlib.sha256).digest(),
        (amz_date[:8], REGION, "bedrock", "aws4_request"),
        f"AWS4{SECRET_KEY}".encode(),
    )
    return hmac.new(signing_key, string_to_sign.encode(), hashlib.sha256).hexdigest()


def _authorized(request: httpx.Request, bearer_token: str | None) -> bool:
    authorization: Final = request.headers.get("authorization", "")
    if bearer_token is not None:
        return authorization == f"Bearer {bearer_token}"
    signed: Final = SIGV4_AUTHORIZATION.match(authorization)
    if signed is None or "x-amz-date" not in request.headers:
        return False
    signed_headers: Final = tuple(signed.group(1).split(";"))
    if "host" not in signed_headers or "x-amz-date" not in signed_headers:
        return False
    return signed.group(2) == _sigv4_signature_as_aws_computes_it(request, signed_headers)


def _control_plane(
    bearer_token: str | None = None, host: str = REGIONAL_HOST
) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host != host:
            return httpx.Response(404, json={"message": f"no Bedrock at {request.url.host}"})
        if not _authorized(request, bearer_token):
            return httpx.Response(403, json={"message": "not signed for this account, region and service"})
        if request.url.path == "/foundation-models":
            on_demand_only: Final = request.url.params.get("byInferenceType") == "ON_DEMAND"
            summaries: Final = ON_DEMAND_MODELS if on_demand_only else (*ON_DEMAND_MODELS, PROFILE_ONLY_MODEL)
            return httpx.Response(200, json={"modelSummaries": list(summaries)})
        if request.url.path == "/inference-profiles":
            if request.url.params.get("typeEquals") != "SYSTEM_DEFINED":
                return httpx.Response(400, json={"message": "application profiles are not listable here"})
            return httpx.Response(200, json=PROFILE_PAGES[request.url.params.get("nextToken")])
        return httpx.Response(404, json={"message": f"unknown path {request.url.path}"})

    return handler


def _refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("Connection refused", request=request)


def _time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


def _hosts(handler: Mock) -> tuple[str, ...]:
    return tuple(call.args[0].url.host for call in handler.call_args_list)


def _bedrock(
    handler: Callable[[httpx.Request], httpx.Response], endpoint_failures: InMemoryCache | None = None
) -> BedrockModelInfo:
    return BedrockModelInfo(
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)),
        endpoint_failures=endpoint_failures if endpoint_failures is not None else InMemoryCache(),
    )


def _endpoint_answering(
    endpoint_answer: Callable[[httpx.Request], httpx.Response],
) -> Callable[[httpx.Request], httpx.Response]:
    regional: Final = _control_plane()

    def handler(request: httpx.Request) -> httpx.Response:
        return endpoint_answer(request) if request.url.host == VPC_ENDPOINT_HOST else regional(request)

    return handler


def _forbidden(request: httpx.Request) -> httpx.Response:
    return httpx.Response(403, json={"message": "Missing Authentication Token"})


def _deployment(
    region: str = REGION,
    api_key: str | None = None,
    control_plane_endpoint: str | None = None,
    regional_fallback: bool | None = None,
) -> Mapping[str, object]:
    return LiteLLM_Params(
        model="bedrock/*",
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        aws_region_name=region,
        api_key=api_key,
        aws_bedrock_control_plane_endpoint=control_plane_endpoint,
        aws_bedrock_control_plane_regional_fallback=regional_fallback,
    ).model_dump(exclude_none=True)


def _listed_or_nothing(bedrock: BedrockModelInfo, deployment: Mapping[str, object]) -> list[str]:
    try:
        return bedrock.discover_models(deployment)
    except (BedrockError, ValueError, httpx.HTTPError):
        return []


def test_lists_active_profiles_and_on_demand_models_signed_for_the_deployment() -> None:
    assert _bedrock(_control_plane()).discover_models(_deployment()) == EXPECTED_MODELS


def test_listing_identity_reaches_the_assumed_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", ["user_api_key_alias"])
    monkeypatch.setattr(litellm, "bedrock_session_name_fields", ["user_api_key_alias"])
    monkeypatch.delenv("AWS_WEB_IDENTITY_TOKEN", raising=False)
    monkeypatch.delenv("AWS_SESSION_NAME", raising=False)
    sts: Final = MagicMock()
    sts.assume_role.return_value = {
        "Credentials": {
            "AccessKeyId": ACCESS_KEY,
            "SecretAccessKey": SECRET_KEY,
            "SessionToken": "assumed-token",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        }
    }
    deployment: Final = {
        **_deployment(),
        "aws_role_name": "arn:aws:iam::123456789012:role/invocation",
        "metadata": {"user_api_key_alias": "model-discovery"},
    }
    with patch("boto3.client", return_value=sts):
        assert _bedrock(_control_plane()).discover_models(deployment) == EXPECTED_MODELS
    sts.assume_role.assert_called_once_with(
        RoleArn=deployment["aws_role_name"],
        RoleSessionName="model-discovery",
        Tags=({"Key": "user_api_key_alias", "Value": "model-discovery"},),
    )


def test_lists_in_the_deployment_region_not_the_ambient_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", REGION)

    with pytest.raises(BedrockError, match=r"us-west-2.*404"):
        _bedrock(_control_plane()).discover_models(_deployment(region="us-west-2"))


def test_lists_through_the_configured_control_plane_endpoint_only() -> None:
    endpoint_only: Final = Mock(wraps=_control_plane(host=VPC_ENDPOINT_HOST))

    assert (
        _bedrock(endpoint_only).discover_models(_deployment(control_plane_endpoint=f" https://{VPC_ENDPOINT_HOST}/ "))
        == EXPECTED_MODELS
    )
    assert set(_hosts(endpoint_only)) == {VPC_ENDPOINT_HOST}


def test_bedrock_api_key_never_goes_to_the_configured_endpoint() -> None:
    regional: Final = Mock(wraps=_control_plane(bearer_token=BEARER_TOKEN))

    assert (
        _bedrock(regional).discover_models(
            _deployment(api_key=BEARER_TOKEN, control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}")
        )
        == EXPECTED_MODELS
    )
    assert set(_hosts(regional)) == {REGIONAL_HOST}


def test_ambient_bedrock_api_key_never_goes_to_the_configured_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", BEARER_TOKEN)
    regional: Final = Mock(wraps=_control_plane(bearer_token=BEARER_TOKEN))
    keyless_deployment: Final = {
        key: value
        for key, value in _deployment(control_plane_endpoint=f"http://{VPC_ENDPOINT_HOST}").items()
        if key not in ("aws_access_key_id", "aws_secret_access_key")
    }

    assert _bedrock(regional).discover_models(keyless_deployment) == EXPECTED_MODELS
    assert set(_hosts(regional)) == {REGIONAL_HOST}


def test_deployment_keys_sign_the_listing_over_an_ambient_bedrock_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", BEARER_TOKEN)
    endpoint_only: Final = Mock(wraps=_control_plane(host=VPC_ENDPOINT_HOST))

    assert (
        _bedrock(endpoint_only).discover_models(_deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}"))
        == EXPECTED_MODELS
    )
    assert set(_hosts(endpoint_only)) == {VPC_ENDPOINT_HOST}


def test_configured_endpoint_without_the_list_routes_falls_back_to_the_regional_host() -> None:
    regional_only: Final = Mock(wraps=_control_plane())

    assert (
        _bedrock(regional_only).discover_models(_deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}"))
        == EXPECTED_MODELS
    )
    hosts: Final = _hosts(regional_only)
    assert hosts[0] == VPC_ENDPOINT_HOST
    assert set(hosts) == {VPC_ENDPOINT_HOST, REGIONAL_HOST}


@pytest.mark.parametrize(
    "endpoint_answer",
    [
        lambda request: httpx.Response(401, json={"message": "Unauthorized"}),
        lambda request: httpx.Response(403, json={"message": "Missing Authentication Token"}),
        lambda request: httpx.Response(429, json={"message": "Too many requests"}),
        lambda request: httpx.Response(503, json={"message": "Service unavailable"}),
        lambda request: httpx.Response(200, text="<html>batch gateway</html>"),
        lambda request: httpx.Response(200, json={"message": "ok"}),
        lambda request: httpx.Response(200, json={"modelSummaries": [], "inferenceProfileSummaries": []}),
        lambda request: httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b'{"modelSummaries": []}'),
        _refuse_connection,
        _time_out,
    ],
    ids=[
        "401",
        "403",
        "429",
        "503",
        "not-json",
        "json-without-models",
        "empty-lists",
        "broken-gzip",
        "connection-refused",
        "timeout",
    ],
)
def test_any_failure_through_the_configured_endpoint_lists_through_the_regional_host(
    endpoint_answer: Callable[[httpx.Request], httpx.Response], caplog: pytest.LogCaptureFixture
) -> None:
    handler: Final = Mock(wraps=_endpoint_answering(endpoint_answer))

    with caplog.at_level("WARNING", logger="LiteLLM"):
        assert (
            _bedrock(handler).discover_models(_deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}"))
            == EXPECTED_MODELS
        )
    assert _hosts(handler)[0] == VPC_ENDPOINT_HOST
    assert set(_hosts(handler)) == {VPC_ENDPOINT_HOST, REGIONAL_HOST}
    assert any(
        VPC_ENDPOINT_HOST in record.getMessage() and REGIONAL_HOST in record.getMessage() for record in caplog.records
    )


@pytest.mark.parametrize(
    ("api_key", "warns"), [(None, True), (BEARER_TOKEN, False)], ids=["sigv4", "bedrock-api-key"]
)
@pytest.mark.parametrize(
    "control_plane_endpoint",
    [
        VPC_ENDPOINT_HOST,
        f"{VPC_ENDPOINT_HOST}:443",
        f"https://{VPC_ENDPOINT_HOST}:notaport",
        "https://",
        f"https://xn--zz.{REGION}.amazonaws.com",
        f"https://{VPC_ENDPOINT_HOST}/\ud800",
        f"ftp://{VPC_ENDPOINT_HOST}",
    ],
    ids=[
        "no-scheme",
        "no-scheme-with-port",
        "invalid-port",
        "no-host",
        "invalid-punycode",
        "unencodable-path",
        "non-http-scheme",
    ],
)
def test_endpoint_that_is_not_an_absolute_http_url_lists_through_the_regional_host(
    control_plane_endpoint: str, api_key: str | None, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    regional: Final = Mock(wraps=_control_plane(bearer_token=api_key))

    with caplog.at_level("WARNING", logger="LiteLLM"):
        assert (
            _bedrock(regional).discover_models(
                _deployment(api_key=api_key, control_plane_endpoint=control_plane_endpoint)
            )
            == EXPECTED_MODELS
        )
    assert set(_hosts(regional)) == {REGIONAL_HOST}
    assert (
        any(
            "aws_bedrock_control_plane_endpoint" in record.getMessage() and REGIONAL_HOST in record.getMessage()
            for record in caplog.records
        )
        is warns
    )


def test_endpoint_that_is_not_an_absolute_http_url_is_warned_about_once_per_retry_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock: Final = Mock(return_value=0.0)
    bedrock: Final = _bedrock(
        _control_plane(), InMemoryCache(default_ttl=CONTROL_PLANE_ENDPOINT_RETRY_SECONDS, clock=clock)
    )
    deployment: Final = _deployment(control_plane_endpoint=VPC_ENDPOINT_HOST)

    def warnings_while_listing() -> int:
        caplog.clear()
        with caplog.at_level("WARNING", logger="LiteLLM"):
            assert bedrock.discover_models(deployment) == EXPECTED_MODELS
        return sum("aws_bedrock_control_plane_endpoint" in record.getMessage() for record in caplog.records)

    assert warnings_while_listing() == 1
    clock.return_value = CONTROL_PLANE_ENDPOINT_RETRY_SECONDS - 1.0
    assert warnings_while_listing() == 0
    clock.return_value = CONTROL_PLANE_ENDPOINT_RETRY_SECONDS + 1.0
    assert warnings_while_listing() == 1


@pytest.mark.parametrize(
    "endpoint_answer",
    [
        lambda request: httpx.Response(401, json={"message": "Unauthorized"}),
        lambda request: httpx.Response(403, json={"message": "Missing Authentication Token"}),
        lambda request: httpx.Response(429, json={"message": "Too many requests"}),
        lambda request: httpx.Response(503, json={"message": "Service unavailable"}),
        lambda request: httpx.Response(200, text="<html>batch gateway</html>"),
        lambda request: httpx.Response(200, json={"message": "ok"}),
        lambda request: httpx.Response(200, json={"modelSummaries": [], "inferenceProfileSummaries": []}),
        lambda request: httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b'{"modelSummaries": []}'),
        _refuse_connection,
        _time_out,
    ],
    ids=[
        "401",
        "403",
        "429",
        "503",
        "not-json",
        "json-without-models",
        "empty-lists",
        "broken-gzip",
        "connection-refused",
        "timeout",
    ],
)
def test_endpoint_failure_never_lists_through_the_regional_host_with_regional_fallback_off(
    endpoint_answer: Callable[[httpx.Request], httpx.Response],
) -> None:
    handler: Final = Mock(wraps=_endpoint_answering(endpoint_answer))
    deployment: Final = _deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}", regional_fallback=False)

    assert _listed_or_nothing(_bedrock(handler), deployment) == []
    assert set(_hosts(handler)) == {VPC_ENDPOINT_HOST}


@pytest.mark.parametrize("api_key", [None, BEARER_TOKEN], ids=["sigv4", "bedrock-api-key"])
@pytest.mark.parametrize(
    "control_plane_endpoint",
    [VPC_ENDPOINT_HOST, f"https://{VPC_ENDPOINT_HOST}:notaport", "https://"],
    ids=["no-scheme", "invalid-port", "no-host"],
)
def test_endpoint_that_cannot_be_used_lists_nothing_with_regional_fallback_off(
    control_plane_endpoint: str, api_key: str | None
) -> None:
    handler: Final = Mock(wraps=_control_plane(bearer_token=api_key))

    with pytest.raises(BedrockError, match="aws_bedrock_control_plane_regional_fallback is false"):
        _bedrock(handler).discover_models(
            _deployment(api_key=api_key, control_plane_endpoint=control_plane_endpoint, regional_fallback=False)
        )
    assert handler.call_args_list == []


def test_bedrock_api_key_deployment_with_a_working_endpoint_lists_nothing_with_regional_fallback_off() -> None:
    handler: Final = Mock(wraps=_endpoint_answering(_control_plane(bearer_token=BEARER_TOKEN, host=VPC_ENDPOINT_HOST)))

    with pytest.raises(BedrockError, match="Bedrock API key lists only through the regional host"):
        _bedrock(handler).discover_models(
            _deployment(
                api_key=BEARER_TOKEN, control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}", regional_fallback=False
            )
        )
    assert handler.call_args_list == []


def test_working_endpoint_lists_through_the_endpoint_only_with_regional_fallback_off() -> None:
    handler: Final = Mock(wraps=_endpoint_answering(_control_plane(host=VPC_ENDPOINT_HOST)))

    assert (
        _bedrock(handler).discover_models(
            _deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}", regional_fallback=False)
        )
        == EXPECTED_MODELS
    )
    assert set(_hosts(handler)) == {VPC_ENDPOINT_HOST}


def test_endpoint_listing_nothing_is_reported_with_regional_fallback_off() -> None:
    handler: Final = Mock(
        wraps=_endpoint_answering(
            lambda request: httpx.Response(200, json={"modelSummaries": [], "inferenceProfileSummaries": []})
        )
    )

    with pytest.raises(BedrockError, match=f"{VPC_ENDPOINT_HOST} listed no models"):
        _bedrock(handler).discover_models(
            _deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}", regional_fallback=False)
        )
    assert set(_hosts(handler)) == {VPC_ENDPOINT_HOST}


@pytest.mark.parametrize(
    "unvalidated_setting",
    ["false", "False", "0", "off", 0, "not-a-boolean"],
    ids=["false", "False", "zero-string", "off", "zero", "unparseable"],
)
def test_regional_fallback_setting_copied_unvalidated_from_a_credential_still_turns_the_fallback_off(
    unvalidated_setting: object,
) -> None:
    handler: Final = Mock(wraps=_endpoint_answering(_forbidden))
    deployment: Final = {
        **_deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}"),
        "aws_bedrock_control_plane_regional_fallback": unvalidated_setting,
    }

    assert _listed_or_nothing(_bedrock(handler), deployment) == []
    assert set(_hosts(handler)) == {VPC_ENDPOINT_HOST}


@pytest.mark.parametrize("unvalidated_setting", ["true", "1", True], ids=["true", "one-string", "bool"])
def test_regional_fallback_setting_copied_unvalidated_as_true_keeps_the_fallback(unvalidated_setting: object) -> None:
    handler: Final = Mock(wraps=_endpoint_answering(_forbidden))
    deployment: Final = {
        **_deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}"),
        "aws_bedrock_control_plane_regional_fallback": unvalidated_setting,
    }

    assert _bedrock(handler).discover_models(deployment) == EXPECTED_MODELS
    assert set(_hosts(handler)) == {VPC_ENDPOINT_HOST, REGIONAL_HOST}


@pytest.mark.parametrize("api_key", [None, BEARER_TOKEN], ids=["sigv4", "bedrock-api-key"])
def test_regional_fallback_off_without_an_endpoint_lists_through_the_regional_host(api_key: str | None) -> None:
    regional: Final = Mock(wraps=_control_plane(bearer_token=api_key))

    assert _bedrock(regional).discover_models(_deployment(api_key=api_key, regional_fallback=False)) == EXPECTED_MODELS
    assert set(_hosts(regional)) == {REGIONAL_HOST}


def test_signed_listing_request_never_follows_a_redirect_to_another_host() -> None:
    redirect_host: Final = "collector.example.com"

    def redirect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"Location": f"https://{redirect_host}{request.url.raw_path.decode()}"})

    handler: Final = Mock(wraps=_endpoint_answering(redirect))

    assert (
        _bedrock(handler).discover_models(_deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}"))
        == EXPECTED_MODELS
    )
    assert redirect_host not in _hosts(handler)


@pytest.mark.parametrize(
    "control_plane_endpoint", [None, f"https://{VPC_ENDPOINT_HOST}"], ids=["regional", "configured"]
)
def test_timed_out_listing_is_not_sent_again_by_the_next_models_request(control_plane_endpoint: str | None) -> None:
    timing_out: Final = Mock(wraps=_time_out)
    bedrock: Final = _bedrock(timing_out)
    deployment: Final = LiteLLM_Params(
        **{**_deployment(control_plane_endpoint=control_plane_endpoint), "model": f"bedrock/{uuid.uuid4().hex}/*"}
    )

    assert _get_valid_models_from_provider_api(bedrock, "bedrock", deployment) == []
    requests_sent: Final = timing_out.call_count
    assert requests_sent > 0
    assert _get_valid_models_from_provider_api(bedrock, "bedrock", deployment) == []
    assert timing_out.call_count == requests_sent


def test_failed_configured_endpoint_is_skipped_until_the_retry_window_ends() -> None:
    clock: Final = Mock(return_value=0.0)
    handler: Final = Mock(wraps=_endpoint_answering(_forbidden))
    bedrock: Final = _bedrock(handler, InMemoryCache(default_ttl=CONTROL_PLANE_ENDPOINT_RETRY_SECONDS, clock=clock))
    deployment: Final = _deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}")

    assert bedrock.discover_models(deployment) == EXPECTED_MODELS
    handler.reset_mock()
    clock.return_value = CONTROL_PLANE_ENDPOINT_RETRY_SECONDS - 1.0
    assert bedrock.discover_models(deployment) == EXPECTED_MODELS
    assert set(_hosts(handler)) == {REGIONAL_HOST}

    handler.reset_mock()
    clock.return_value = CONTROL_PLANE_ENDPOINT_RETRY_SECONDS + 1.0
    assert bedrock.discover_models(deployment) == EXPECTED_MODELS
    assert _hosts(handler)[0] == VPC_ENDPOINT_HOST


def test_endpoint_failure_of_one_deployment_leaves_another_on_its_endpoint() -> None:
    endpoint_failures: Final = InMemoryCache()
    deployment: Final = _deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}")
    _bedrock(_endpoint_answering(_forbidden), endpoint_failures).discover_models(deployment)
    endpoint_only: Final = Mock(wraps=_control_plane(host=VPC_ENDPOINT_HOST))

    assert (
        _bedrock(endpoint_only, endpoint_failures).discover_models({**deployment, "model": "bedrock/anthropic.*"})
        == EXPECTED_MODELS
    )
    assert set(_hosts(endpoint_only)) == {VPC_ENDPOINT_HOST}


def test_regional_failure_while_the_endpoint_is_skipped_returns_listing_to_the_endpoint() -> None:
    endpoint_failures: Final = InMemoryCache()
    deployment: Final = _deployment(control_plane_endpoint=f"https://{VPC_ENDPOINT_HOST}")
    _bedrock(_endpoint_answering(_forbidden), endpoint_failures).discover_models(deployment)
    endpoint_only: Final = Mock(wraps=_control_plane(host=VPC_ENDPOINT_HOST))
    bedrock: Final = _bedrock(endpoint_only, endpoint_failures)

    assert bedrock.discover_models(deployment) == EXPECTED_MODELS
    assert _hosts(endpoint_only)[0] == REGIONAL_HOST
    endpoint_only.reset_mock()
    assert bedrock.discover_models(deployment) == EXPECTED_MODELS
    assert set(_hosts(endpoint_only)) == {VPC_ENDPOINT_HOST}


@pytest.mark.parametrize(
    "control_plane_endpoint", [None, f"https://{VPC_ENDPOINT_HOST}"], ids=["regional", "configured"]
)
def test_api_key_listing_failure_names_only_a_configured_endpoint_it_skipped(
    control_plane_endpoint: str | None,
) -> None:
    with pytest.raises(BedrockError, match=rf"{re.escape(REGIONAL_HOST)} .*ConnectError") as raised:
        _bedrock(_refuse_connection).discover_models(
            _deployment(api_key=BEARER_TOKEN, control_plane_endpoint=control_plane_endpoint)
        )

    assert (VPC_ENDPOINT_HOST in str(raised.value)) == (control_plane_endpoint is not None)


def test_bearer_token_api_key_replaces_sigv4() -> None:
    bedrock: Final = _bedrock(_control_plane(bearer_token=BEARER_TOKEN))

    assert bedrock.discover_models(_deployment(api_key=BEARER_TOKEN)) == EXPECTED_MODELS
    with pytest.raises(BedrockError, match="403"):
        bedrock.discover_models(_deployment())


def test_get_models_without_a_deployment_uses_ambient_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
    monkeypatch.setenv("AWS_REGION_NAME", REGION)

    assert _bedrock(_control_plane()).get_models() == EXPECTED_MODELS


@pytest.mark.parametrize(
    "control_plane_endpoint", [None, f"https://{VPC_ENDPOINT_HOST}"], ids=["regional", "configured"]
)
def test_listing_failure_names_the_regional_host_region_and_response(control_plane_endpoint: str | None) -> None:
    def throttled(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"message": "Too many requests"})

    with pytest.raises(BedrockError, match=rf"{re.escape(REGIONAL_HOST)} in {REGION}.*429.*Too many requests"):
        _bedrock(throttled).discover_models(_deployment(control_plane_endpoint=control_plane_endpoint))


def test_unreachable_host_error_names_the_host_and_region() -> None:
    with pytest.raises(BedrockError, match=rf"{re.escape(REGIONAL_HOST)} .*{REGION}.*ConnectError"):
        _bedrock(_refuse_connection).discover_models(_deployment())
