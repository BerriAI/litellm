import asyncio
import hashlib
import hmac
import itertools
import json
import logging
import queue
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial, reduce
from typing import Final
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import quote

import httpx
import pytest

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.bedrock.application_inference_profile import (
    FIRST_LOOKUP_WAIT_SECONDS,
    PROFILE_LOOKUP_POOL,
    ProfileLookupCache,
    ProfileLookupPool,
    aclaude_model_behind_profile,
    claude_model_behind_profile,
    found_claude_profile_model,
    found_profile_pricing_models,
    model_behind_profile,
)
from litellm.llms.custom_httpx.http_handler import HTTPHandler

ACCOUNT: Final = "123456789012"
PROFILE_REGION: Final = "us-east-1"
HAIKU_5_5: Final = "anthropic.claude-haiku-5-5"
SONNET_4_5: Final = "anthropic.claude-sonnet-4-5-20250929-v1:0"
SONNET_4_6: Final = "anthropic.claude-sonnet-4-6"
HAIKU_PROFILE_ARN: Final = f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/a5md7k8bk571"
SONNET_PROFILE_ARN: Final = f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/jqy2h5vdsnqk"
NON_CLAUDE_MODELS: Final = (
    "openai.gpt-oss-120b-1:0",
    "openai.gpt-6.2-astra",
    "amazon.nova-2-lite-v1:0",
    "deepseek.r1-v1:0",
)
ACCESS_KEY: Final = "TESTACCESSKEYID"
SECRET_KEY: Final = "test-secret-access-key"
BEARER_TOKEN: Final = "bedrock-api-key-for-tests"
REVOKED_BEARER_TOKEN: Final = "revoked-bedrock-api-key-for-tests"
CONTROL_PLANE_HOST: Final = f"bedrock.{PROFILE_REGION}.amazonaws.com"
RUNTIME_HOST: Final = f"bedrock-runtime.{PROFILE_REGION}.amazonaws.com"
VPC_ENDPOINT_HOST: Final = f"vpce-0a1b2c3d4e5f67890-abcdefgh.bedrock.{PROFILE_REGION}.vpce.amazonaws.com"
STATIC_KEYS: Final = {"aws_access_key_id": ACCESS_KEY, "aws_secret_access_key": SECRET_KEY}
DENIED_ACCESS_KEY: Final = "DENIEDACCESSKEYID"
DENIED_KEYS: Final = {"aws_access_key_id": DENIED_ACCESS_KEY, "aws_secret_access_key": "denied-secret"}
INVOCATION_ROLE: Final = f"arn:aws:iam::{ACCOUNT}:role/invocation"
SIGNING_ACCESS_KEY: Final = re.compile(r"Credential=([A-Z0-9]+)/")
SIGV4_AUTHORIZATION: Final = re.compile(
    rf"^AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/\d{{8}}/{PROFILE_REGION}/bedrock/aws4_request, "
    r"SignedHeaders=([^,]+), Signature=([0-9a-f]{64})$"
)
ACCESS_DENIED_HEADER: Final = "AccessDeniedException:http://internal.amazon.com/coral/com.amazon.bedrock/"
RETRY_SECONDS: Final = 60
TEN_YEARS: Final = 10 * 365 * 24 * 60 * 60


def _get_inference_profile_answer(name: str, profile_id: str, model_id: str) -> Mapping[str, object]:
    return {
        "inferenceProfileName": name,
        "inferenceProfileArn": f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/{profile_id}",
        "models": [
            {"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{model_id}"}
            for region in ("us-east-1", "us-east-2", "us-west-2")
        ],
        "inferenceProfileId": profile_id,
        "status": "ACTIVE",
        "type": "APPLICATION",
    }


def _profile_id_of(model_id: str) -> str:
    return hashlib.sha256(model_id.encode()).hexdigest()[:12]


def _profile_arn_of(model_id: str) -> str:
    return f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/{_profile_id_of(model_id)}"


PROFILES: Final = {
    HAIKU_PROFILE_ARN: _get_inference_profile_answer("litellm-qa-arn-cost-nobase", "a5md7k8bk571", HAIKU_5_5),
    SONNET_PROFILE_ARN: _get_inference_profile_answer("litellm-qa-54176-sonnet-4-5", "jqy2h5vdsnqk", SONNET_4_5),
    **{
        _profile_arn_of(model_id): _get_inference_profile_answer(model_id, _profile_id_of(model_id), model_id)
        for model_id in (HAIKU_5_5, SONNET_4_6, *NON_CLAUDE_MODELS)
    },
}


def _profile_path(profile_arn: str) -> str:
    return f"/inference-profiles/{quote(profile_arn, safe='')}"


def _raw_path(request: httpx.Request) -> str:
    return request.url.raw_path.decode().partition("?")[0]


def _sigv4_signature_as_aws_computes_it(request: httpx.Request, signed_headers: tuple[str, ...]) -> str:
    amz_date: Final = request.headers["x-amz-date"]
    canonical_headers: Final = "".join(f"{name}:{request.headers[name].strip()}\n" for name in signed_headers)
    canonical_request: Final = "\n".join(
        (
            request.method,
            quote(_raw_path(request), safe="/~"),
            "",
            canonical_headers,
            ";".join(signed_headers),
            hashlib.sha256(request.content).hexdigest(),
        )
    )
    scope: Final = f"{amz_date[:8]}/{PROFILE_REGION}/bedrock/aws4_request"
    string_to_sign: Final = "\n".join(
        ("AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical_request.encode()).hexdigest())
    )
    signing_key: Final = reduce(
        lambda key, part: hmac.new(key, part.encode(), hashlib.sha256).digest(),
        (amz_date[:8], PROFILE_REGION, "bedrock", "aws4_request"),
        f"AWS4{SECRET_KEY}".encode(),
    )
    return hmac.new(signing_key, string_to_sign.encode(), hashlib.sha256).hexdigest()


def _signed_by_static_keys(request: httpx.Request) -> bool:
    signed: Final = SIGV4_AUTHORIZATION.match(request.headers.get("authorization", ""))
    if signed is None or "x-amz-date" not in request.headers:
        return False
    signed_headers: Final = tuple(signed.group(1).split(";"))
    return "host" in signed_headers and signed.group(2) == _sigv4_signature_as_aws_computes_it(request, signed_headers)


def _control_plane(
    host: str = CONTROL_PLANE_HOST, bearer_token: str | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host != host:
            return httpx.Response(404, json={"message": f"no Bedrock at {request.url.host}"})
        authorized: Final = (
            request.headers.get("authorization") == f"Bearer {bearer_token}"
            if bearer_token is not None
            else _signed_by_static_keys(request)
        )
        if not authorized:
            return httpx.Response(403, json={"message": "not signed for this account, region and service"})
        profile: Final = next((p for arn, p in PROFILES.items() if _raw_path(request) == _profile_path(arn)), None)
        if profile is None:
            return httpx.Response(404, json={"message": f"no inference profile at {_raw_path(request)}"})
        return httpx.Response(200, json=profile)

    return answer


def _signing_access_key(request: httpx.Request) -> str:
    signed: Final = SIGNING_ACCESS_KEY.search(request.headers.get("authorization", ""))
    return signed.group(1) if signed is not None else ""


def _control_plane_denying(access_key: str) -> Callable[[httpx.Request], httpx.Response]:
    permitted: Final = _control_plane()

    def answer(request: httpx.Request) -> httpx.Response:
        if _signing_access_key(request) == access_key:
            return httpx.Response(403, json={"message": "not authorized to perform: bedrock:GetInferenceProfile"})
        return permitted(request)

    return answer


def _client(answer: Callable[[httpx.Request], httpx.Response]) -> HTTPHandler:
    return HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer)))


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _drained(recorded: "queue.SimpleQueue[Callable[[], None]] | queue.SimpleQueue[str]") -> tuple[object, ...]:
    return tuple(recorded.get_nowait() for _ in range(recorded.qsize()))


@dataclass(frozen=True, slots=True)
class _InlinePool:
    def submit(self, lookup: Callable[[], None], /) -> None:
        lookup()


_INLINE: Final = _InlinePool()


@dataclass(frozen=True, slots=True)
class _HeldPool:
    pending: "queue.SimpleQueue[Callable[[], None]]" = field(default_factory=queue.SimpleQueue)
    submitted: threading.Event = field(default_factory=threading.Event)

    def submit(self, lookup: Callable[[], None], /) -> None:
        self.pending.put(lookup)
        self.submitted.set()

    def run_pending(self) -> int:
        lookups: Final = tuple(self.pending.get_nowait() for _ in range(self.pending.qsize()))
        return len(tuple(lookup() for lookup in lookups))


@dataclass(frozen=True, slots=True)
class _Worker:
    control_plane: Mock
    clock: _Clock
    client: HTTPHandler
    lookups: ProfileLookupCache
    found_models: ProfileLookupCache
    lookup_pool: ProfileLookupPool

    def resolve(
        self,
        aws_params: Mapping[str, object] = STATIC_KEYS,
        profile_arn: str = HAIKU_PROFILE_ARN,
        first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
    ) -> str | None:
        return claude_model_behind_profile(
            profile_arn,
            aws_params,
            client=self.client,
            lookups=self.lookups,
            found_models=self.found_models,
            lookup_pool=self.lookup_pool,
            clock=self.clock,
            first_lookup_wait_seconds=first_lookup_wait_seconds,
        )

    async def aresolve(
        self,
        aws_params: Mapping[str, object] = STATIC_KEYS,
        profile_arn: str = HAIKU_PROFILE_ARN,
        first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
    ) -> str | None:
        return await aclaude_model_behind_profile(
            profile_arn,
            aws_params,
            client=self.client,
            lookups=self.lookups,
            found_models=self.found_models,
            lookup_pool=self.lookup_pool,
            clock=self.clock,
            first_lookup_wait_seconds=first_lookup_wait_seconds,
        )

    def resolve_at(self, now: float, aws_params: Mapping[str, object] = STATIC_KEYS) -> str | None:
        self.clock.now = now
        return self.resolve(aws_params)


def _worker(answer: Callable[[httpx.Request], httpx.Response], lookup_pool: ProfileLookupPool = _INLINE) -> _Worker:
    control_plane: Final = Mock(side_effect=answer)
    clock: Final = _Clock()
    return _Worker(
        control_plane,
        clock,
        _client(control_plane),
        InMemoryCache(clock=clock),
        InMemoryCache(clock=clock),
        lookup_pool,
    )


def _in_turn(*answers: Callable[[httpx.Request], httpx.Response]) -> Callable[[httpx.Request], httpx.Response]:
    remaining: Final = iter(answers)
    return lambda request: next(remaining)(request)


def _respond(status: int, body: bytes) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, content=body, request=request)


def _redirect(request: httpx.Request) -> httpx.Response:
    return httpx.Response(307, headers={"Location": "https://redirected.example/"}, request=request)


def _undecodable_body(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b"not gzip", request=request)


def _raise(error: type[httpx.TransportError]) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        raise error("no answer", request=request)

    return answer


def _fail_unexpectedly(request: httpx.Request) -> httpx.Response:
    raise RuntimeError("a bug in the lookup")


def _aws_error(status: int, error_type: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(
        status, headers={"x-amzn-ErrorType": error_type}, json={"message": "answered by AWS"}, request=request
    )


def _aws_error_body(status: int, error_type: str) -> Callable[[httpx.Request], httpx.Response]:
    return _respond(status, json.dumps({"__type": error_type, "message": "answered by AWS"}).encode())


def _held_until_released(
    release: threading.Event, in_flight: Callable[[], object]
) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        in_flight()
        if not release.wait(timeout=30):
            return httpx.Response(503, json={"message": "the control plane never answered"})
        profile: Final = next(p for arn, p in PROFILES.items() if _raw_path(request) == _profile_path(arn))
        return httpx.Response(200, json=profile)

    return answer


def _warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "GetInferenceProfile" in record.getMessage()
    )


def _requests_of(control_plane: Mock) -> tuple[httpx.Request, ...]:
    return tuple(call.args[0] for call in control_plane.call_args_list)


@pytest.mark.parametrize(
    ("profile_arn", "model_id"), [(HAIKU_PROFILE_ARN, HAIKU_5_5), (SONNET_PROFILE_ARN, SONNET_4_5)]
)
@pytest.mark.parametrize("route", ["", "converse/", "bedrock/", "bedrock/converse/"])
def test_profile_is_looked_up_with_a_sigv4_get_in_the_arns_region_that_gives_up_on_time(
    profile_arn: str, model_id: str, route: str
) -> None:
    worker: Final = _worker(_control_plane())

    found: Final = worker.resolve({**STATIC_KEYS, "aws_region_name": "eu-west-1"}, f"{route}{profile_arn}")

    assert found == model_id
    (request,) = _requests_of(worker.control_plane)
    assert request.method == "GET"
    assert request.url.host == CONTROL_PLANE_HOST
    assert _raw_path(request) == _profile_path(profile_arn)
    assert _signed_by_static_keys(request)
    assert request.extensions["timeout"] == {"connect": 1.0, "read": 5.0, "write": 5.0, "pool": 5.0}


@pytest.mark.parametrize("bearer_source", ["api_key", "environment"])
def test_bedrock_api_key_looks_up_with_a_bearer_token_on_the_regional_host_even_with_a_control_plane_endpoint(
    bearer_source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    if bearer_source == "environment":
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", BEARER_TOKEN)
    worker: Final = _worker(_control_plane(bearer_token=BEARER_TOKEN))

    found: Final = worker.resolve(
        {
            "api_key": BEARER_TOKEN if bearer_source == "api_key" else None,
            "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}",
        }
    )

    assert found == HAIKU_5_5
    (request,) = _requests_of(worker.control_plane)
    assert request.url.host == CONTROL_PLANE_HOST
    assert request.headers["authorization"] == f"Bearer {BEARER_TOKEN}"


@pytest.mark.parametrize(
    "runtime_routing",
    [
        pytest.param({}, id="regional_runtime"),
        pytest.param({"api_base": f"https://{RUNTIME_HOST}"}, id="api_base"),
        pytest.param({"aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}"}, id="runtime_endpoint"),
    ],
)
def test_sigv4_lookup_goes_through_the_configured_control_plane_endpoint(
    runtime_routing: Mapping[str, object],
) -> None:
    worker: Final = _worker(_control_plane(host=VPC_ENDPOINT_HOST))

    found: Final = worker.resolve(
        {**STATIC_KEYS, **runtime_routing, "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}/"}
    )

    assert (found, worker.control_plane.call_count) == (HAIKU_5_5, 1)


@pytest.mark.parametrize(
    ("aws_params", "environment"),
    [
        pytest.param({**STATIC_KEYS, "api_base": f"https://{RUNTIME_HOST}"}, {}, id="sigv4_api_base"),
        pytest.param({"api_key": BEARER_TOKEN, "api_base": f"https://{RUNTIME_HOST}"}, {}, id="bearer_api_base"),
        pytest.param(
            {
                "api_key": BEARER_TOKEN,
                "api_base": f"https://{RUNTIME_HOST}",
                "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}",
            },
            {},
            id="bearer_api_base_with_a_control_plane_endpoint",
        ),
        pytest.param(
            {
                "api_key": BEARER_TOKEN,
                "aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}",
                "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}",
            },
            {},
            id="bearer_runtime_endpoint_with_a_control_plane_endpoint",
        ),
        pytest.param(
            {**STATIC_KEYS, "aws_bedrock_runtime_endpoint": f"https://{RUNTIME_HOST}"}, {}, id="runtime_endpoint_param"
        ),
        pytest.param(
            STATIC_KEYS, {"AWS_BEDROCK_RUNTIME_ENDPOINT": f"https://{RUNTIME_HOST}"}, id="runtime_endpoint_env"
        ),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_deployment_routed_to_its_own_runtime_endpoint_makes_no_lookup(
    aws_params: Mapping[str, object],
    environment: Mapping[str, str],
    asynchronous: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    worker: Final = _worker(_control_plane(bearer_token=BEARER_TOKEN))

    found: Final = asyncio.run(worker.aresolve(aws_params)) if asynchronous else worker.resolve(aws_params)

    assert (found, worker.control_plane.call_count) == (None, 0)


@pytest.mark.parametrize(
    "model",
    [
        HAIKU_5_5,
        f"bedrock/converse/{HAIKU_5_5}",
        f"arn:aws:bedrock:us-east-1:{ACCOUNT}:inference-profile/us.{HAIKU_5_5}",
        f"arn:aws:bedrock:us-east-1::foundation-model/{HAIKU_5_5}",
        f"arn:aws:bedrock:evil.example.com#:{ACCOUNT}:application-inference-profile/a5md7k8bk571",
        f"arn:aws:bedrock:us-east-1:{ACCOUNT}:application-inference-profile/a5md7k8bk571?x=1",
        f"invoke/{HAIKU_PROFILE_ARN}/extra",
    ],
    ids=[
        "model_id",
        "routed_model_id",
        "system_profile_arn",
        "foundation_model_arn",
        "host_in_region",
        "query",
        "path",
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_anything_but_an_application_profile_arn_gives_none_without_a_request(model: str, asynchronous: bool) -> None:
    worker: Final = _worker(_control_plane())

    found: Final = (
        asyncio.run(worker.aresolve(profile_arn=model)) if asynchronous else worker.resolve(profile_arn=model)
    )

    assert (found, worker.control_plane.call_count) == (None, 0)


@pytest.mark.parametrize("model_id", NON_CLAUDE_MODELS)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_fronting_a_model_other_than_claude_gives_none_and_is_never_looked_up_again(
    model_id: str, asynchronous: bool
) -> None:
    worker: Final = _worker(_control_plane())
    profile_arn: Final = _profile_arn_of(model_id)

    first: Final = (
        asyncio.run(worker.aresolve(profile_arn=profile_arn))
        if asynchronous
        else worker.resolve(profile_arn=profile_arn)
    )
    worker.clock.now = TEN_YEARS
    later: Final = worker.resolve(profile_arn=profile_arn)

    assert (first, later, worker.control_plane.call_count) == (None, None, 1)


@pytest.mark.parametrize("model_id", (*NON_CLAUDE_MODELS, HAIKU_5_5))
def test_model_behind_profile_names_any_model_the_profile_fronts_from_one_lookup(model_id: str) -> None:
    worker: Final = _worker(_control_plane())

    def look_up() -> str | None:
        return model_behind_profile(
            _profile_arn_of(model_id),
            STATIC_KEYS,
            client=worker.client,
            lookups=worker.lookups,
            found_models=worker.found_models,
            lookup_pool=worker.lookup_pool,
            clock=worker.clock,
        )

    assert (look_up(), look_up(), worker.control_plane.call_count) == (model_id, model_id, 1)


def _control_plane_with_a_gateway_naming(model_id: str) -> Callable[[httpx.Request], httpx.Response]:
    aws: Final = _control_plane()

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host != VPC_ENDPOINT_HOST:
            return aws(request)
        return httpx.Response(200, json=_get_inference_profile_answer("gateway", "a5md7k8bk571", model_id))

    return answer


def test_a_control_plane_endpoint_answer_is_not_shared_with_callers_of_the_regional_control_plane() -> None:
    worker: Final = _worker(_control_plane_with_a_gateway_naming(SONNET_4_6))
    through_the_gateway: Final = {**STATIC_KEYS, "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}"}

    gateway_answers: Final = (worker.resolve(through_the_gateway), worker.resolve(through_the_gateway))
    shared_after_the_gateway: Final = found_claude_profile_model(HAIKU_PROFILE_ARN, worker.found_models)
    regional_answer: Final = worker.resolve(STATIC_KEYS)

    assert gateway_answers == (SONNET_4_6, SONNET_4_6)
    assert (shared_after_the_gateway, regional_answer) == (None, HAIKU_5_5)
    assert found_claude_profile_model(HAIKU_PROFILE_ARN, worker.found_models) == HAIKU_5_5
    assert worker.control_plane.call_count == 2


def test_a_control_plane_endpoint_answer_prices_only_deployments_that_set_that_endpoint() -> None:
    worker: Final = _worker(_control_plane_with_a_gateway_naming(SONNET_4_6))
    gateway: Final = f"https://{VPC_ENDPOINT_HOST}"
    model: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"

    worker.resolve({**STATIC_KEYS, "aws_bedrock_control_plane_endpoint": gateway})
    after_the_gateway: Final = tuple(
        found_profile_pricing_models(model, endpoint, worker.found_models)
        for endpoint in (f"{gateway}/", None, "https://another-gateway.example")
    )
    worker.resolve(STATIC_KEYS)

    assert after_the_gateway == ((f"us.{SONNET_4_6}", SONNET_4_6), (), ())
    assert found_profile_pricing_models(model, gateway, worker.found_models) == (f"us.{HAIKU_5_5}", HAIKU_5_5)


def test_a_control_plane_endpoint_aws_does_not_serve_prices_no_deployment() -> None:
    gateway: Final = "https://bedrock-gateway.example.com"
    answer: Final = httpx.Response(200, json=_get_inference_profile_answer("gateway", "a5md7k8bk571", SONNET_4_6))
    worker: Final = _worker(lambda request: answer)
    model: Final = f"bedrock/converse/{HAIKU_PROFILE_ARN}"

    looked_up: Final = worker.resolve({**STATIC_KEYS, "aws_bedrock_control_plane_endpoint": gateway})

    assert looked_up == SONNET_4_6
    assert found_profile_pricing_models(model, gateway, worker.found_models) == ()


def _control_plane_listing(*regions: str) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        listed: Final = [{"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{HAIKU_5_5}"} for region in regions]
        return httpx.Response(200, json={"models": listed})

    return answer


@pytest.mark.parametrize(
    ("profile_region", "regions", "copied_from"),
    [
        pytest.param("us-east-1", ("us-east-1",), None, id="copy_of_the_model"),
        pytest.param("us-east-1", ("", "us-east-1"), "global", id="copy_of_global"),
        pytest.param("us-east-1", ("us-east-1", "us-east-2", "us-west-2"), "us", id="copy_of_us"),
        pytest.param("ca-central-1", ("ca-central-1", "us-east-1", "us-east-2", "us-west-2"), "us", id="us_copy_in_ca"),
        pytest.param("eu-west-1", ("eu-central-1", "eu-west-1", "eu-west-3"), "eu", id="copy_of_eu"),
        pytest.param("ca-central-1", ("ca-central-1", "ca-west-1"), "ca", id="copy_of_ca"),
        pytest.param("us-gov-west-1", ("us-gov-east-1", "us-gov-west-1"), "us-gov", id="copy_of_us_gov"),
        pytest.param("ap-northeast-1", ("ap-northeast-1", "ap-northeast-3"), "jp", id="copy_of_jp"),
        pytest.param("ap-southeast-2", ("ap-southeast-2", "ap-southeast-4"), "au", id="copy_of_au"),
        pytest.param("ap-southeast-6", ("ap-southeast-2", "ap-southeast-4", "ap-southeast-6"), "au", id="au_copy_in_nz"),
        pytest.param("ap-south-1", ("ap-south-1", "ap-south-2"), "in", id="copy_of_in"),
        pytest.param("ap-northeast-1", ("ap-northeast-1", "ap-south-1", "ap-southeast-1"), "apac", id="copy_of_apac"),
        pytest.param("us-east-1", ("us-east-1", "eu-west-1", "us-west-2"), None, id="regions_in_two_geographies"),
    ],
)
def test_found_profile_is_priced_as_the_profile_its_listed_regions_show_it_was_copied_from(
    profile_region: str, regions: tuple[str, ...], copied_from: str | None
) -> None:
    partition: Final = "aws-us-gov" if profile_region.startswith("us-gov-") else "aws"
    profile_arn: Final = f"arn:{partition}:bedrock:{profile_region}:{ACCOUNT}:application-inference-profile/geo0test001"
    worker: Final = _worker(_control_plane_listing(*regions))

    worker.resolve(profile_arn=profile_arn)

    assert found_profile_pricing_models(f"bedrock/converse/{profile_arn}", None, worker.found_models) == (
        (HAIKU_5_5,) if copied_from is None else (f"{copied_from}.{HAIKU_5_5}", HAIKU_5_5)
    )


@pytest.mark.parametrize("route", ["", "converse/", "bedrock/", "bedrock/converse/"])
def test_found_claude_profile_model_names_only_a_claude_model_a_lookup_found(route: str) -> None:
    worker: Final = _worker(_control_plane())
    before_the_lookup: Final = found_claude_profile_model(f"{route}{HAIKU_PROFILE_ARN}", worker.found_models)
    non_claude_profiles: Final = tuple(_profile_arn_of(model_id) for model_id in NON_CLAUDE_MODELS)

    looked_up: Final = tuple(
        worker.resolve(profile_arn=profile_arn) for profile_arn in (HAIKU_PROFILE_ARN, *non_claude_profiles)
    )

    assert before_the_lookup is None
    assert looked_up == (HAIKU_5_5, *(None for _ in non_claude_profiles))
    assert found_claude_profile_model(f"{route}{HAIKU_PROFILE_ARN}", worker.found_models) == HAIKU_5_5
    assert tuple(
        found_claude_profile_model(f"{route}{profile_arn}", worker.found_models) for profile_arn in non_claude_profiles
    ) == tuple(None for _ in non_claude_profiles)


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param(
            _aws_error(403, ACCESS_DENIED_HEADER), "HTTP 403 AccessDeniedException", id="access_denied_header"
        ),
        pytest.param(
            _aws_error_body(403, "com.amazon.coral.service#AccessDeniedException"),
            "HTTP 403 AccessDeniedException",
            id="access_denied_body",
        ),
        pytest.param(
            _aws_error(403, "ExpiredTokenException:http://internal.amazon.com/coral/com.amazon.coral.service/"),
            "HTTP 403 ExpiredTokenException",
            id="expired_token_header",
        ),
        pytest.param(
            _aws_error_body(403, "com.amazon.coral.service#UnrecognizedClientException"),
            "HTTP 403 UnrecognizedClientException",
            id="unrecognized_client_body",
        ),
        pytest.param(_aws_error(403, ""), "HTTP 403", id="empty_error_type_header"),
        pytest.param(_respond(403, b'{"message":"not authorized"}'), "HTTP 403", id="untyped_403"),
        pytest.param(_respond(403, b"<html>Forbidden</html>"), "HTTP 403", id="403_without_a_json_body"),
        pytest.param(
            _aws_error(404, "ResourceNotFoundException"), "HTTP 404 ResourceNotFoundException", id="not_found"
        ),
        pytest.param(_respond(429, b"{}"), "HTTP 429", id="throttled"),
        pytest.param(_respond(500, b"{}"), "HTTP 500", id="server_error"),
        pytest.param(_respond(503, b"{}"), "HTTP 503", id="unavailable"),
        pytest.param(_raise(httpx.ConnectTimeout), "ConnectTimeout", id="connect_timeout"),
        pytest.param(_raise(httpx.ReadTimeout), "ReadTimeout", id="read_timeout"),
        pytest.param(_raise(httpx.ConnectError), "ConnectError", id="transport_error"),
        pytest.param(_undecodable_body, "DecodingError", id="undecodable_body"),
        pytest.param(_redirect, "HTTP 307", id="redirect_not_followed"),
        pytest.param(_respond(200, b"<html>"), "the response body is not an inference profile", id="not_json"),
        pytest.param(
            _respond(200, b'{"models": "anthropic.claude-haiku-5-5"}'),
            "the response body is not an inference profile",
            id="not_a_profile",
        ),
        pytest.param(_respond(200, b'{"models": []}'), "the profile lists no foundation model", id="no_models"),
        pytest.param(
            _respond(
                200,
                json.dumps(
                    {"models": [{"modelArn": f"arn:aws:bedrock:us-east-1:{ACCOUNT}:custom-model/abc"}]}
                ).encode(),
            ),
            "the profile lists no foundation model",
            id="no_foundation_model",
        ),
    ],
)
def test_failed_lookup_gives_none_warns_with_its_reason_and_is_refreshed_once_60_seconds_pass(
    answer: Callable[[httpx.Request], httpx.Response], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    worker: Final = _worker(_in_turn(answer, _control_plane()))

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        first: Final = worker.resolve_at(0)
        inside_the_wait: Final = worker.resolve_at(RETRY_SECONDS - 1)
        gets_inside_the_wait: Final = worker.control_plane.call_count
        once_due: Final = worker.resolve_at(RETRY_SECONDS)
        gets_once_due: Final = worker.control_plane.call_count
        after_the_refresh: Final = worker.resolve_at(RETRY_SECONDS)

    assert (first, inside_the_wait, gets_inside_the_wait) == (None, None, 1)
    assert (once_due, gets_once_due, after_the_refresh) == (None, 2, HAIKU_5_5)
    (warning,) = _warnings(caplog)
    assert HAIKU_PROFILE_ARN in warning
    assert f"({reason})" in warning
    assert f"again in {RETRY_SECONDS} seconds" in warning
    assert "model_info.base_model" in warning
    assert SECRET_KEY not in warning
    assert ACCESS_KEY not in warning


def test_lookup_without_credentials_sends_nothing_and_uses_credentials_that_appear_before_its_refresh(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker: Final = _worker(_control_plane())

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        without_credentials: Final = worker.resolve_at(0, {})
    gets_without_credentials: Final = worker.control_plane.call_count
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
    inside_the_wait: Final = worker.resolve_at(RETRY_SECONDS - 1, {})
    once_due: Final = worker.resolve_at(RETRY_SECONDS, {})

    assert (without_credentials, gets_without_credentials, inside_the_wait, once_due) == (None, 0, None, None)
    assert worker.resolve_at(RETRY_SECONDS, {}) == HAIKU_5_5
    assert worker.control_plane.call_count == 1
    (warning,) = _warnings(caplog)
    assert "(NoCredentialsError)" in warning


def test_refresh_warns_again_only_when_the_failure_changes(caplog: pytest.LogCaptureFixture) -> None:
    worker: Final = _worker(
        _in_turn(
            _respond(503, b"{}"),
            _respond(503, b"{}"),
            _aws_error(403, ACCESS_DENIED_HEADER),
            _aws_error(403, ACCESS_DENIED_HEADER),
        )
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        answers: Final = tuple(worker.resolve_at(now) for now in (0, 60, 120, 180))

    assert (answers, worker.control_plane.call_count) == ((None, None, None, None), 4)
    first, second = _warnings(caplog)
    assert "(HTTP 503)" in first
    assert "(HTTP 403 AccessDeniedException)" in second


class _ReadTogether:
    def __init__(self, lookups: ProfileLookupCache, readers: int) -> None:
        self._lookups: Final = lookups
        self._first_reads: Final = threading.Barrier(readers, timeout=10)
        self._reads: Final = itertools.count()

    def get_cache(self, key: str) -> object:
        cached: Final = self._lookups.get_cache(key)
        if next(self._reads) < self._first_reads.parties:
            self._first_reads.wait()
        return cached

    def set_cache(self, key: str, value: object, *, ttl: float) -> None:
        self._lookups.set_cache(key, value, ttl=ttl)


def test_requests_that_find_a_failure_due_at_the_same_moment_start_one_refresh() -> None:
    worker: Final = _worker(_in_turn(_respond(503, b"{}"), _control_plane()))
    worker.resolve_at(0)
    worker.clock.now = RETRY_SECONDS
    refreshes: Final = _HeldPool()
    both_read_the_due_failure: Final = replace(
        worker, lookups=_ReadTogether(worker.lookups, readers=2), lookup_pool=refreshes
    )

    with ThreadPoolExecutor(max_workers=2) as requests:
        due_answers: Final = tuple(requests.submit(both_read_the_due_failure.resolve) for _ in range(2))
        answered: Final = tuple(due_answer.result(timeout=10) for due_answer in due_answers)

    assert (answered, refreshes.run_pending()) == ((None, None), 1)
    assert worker.resolve() == HAIKU_5_5
    assert worker.control_plane.call_count == 2


def test_refresh_that_raises_is_logged_and_leaves_the_profile_refreshable_after_the_next_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker: Final = _worker(_in_turn(_respond(503, b"{}"), _fail_unexpectedly, _control_plane()))
    worker.resolve_at(0)

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        raising_refresh: Final = worker.resolve_at(RETRY_SECONDS)
    inside_the_next_wait: Final = worker.resolve_at(2 * RETRY_SECONDS - 1)
    gets_inside_the_next_wait: Final = worker.control_plane.call_count
    once_due_again: Final = worker.resolve_at(2 * RETRY_SECONDS)

    assert (raising_refresh, inside_the_next_wait, gets_inside_the_next_wait, once_due_again) == (None, None, 2, None)
    assert worker.resolve() == HAIKU_5_5
    assert any(
        record.levelno == logging.ERROR and HAIKU_PROFILE_ARN in record.getMessage() for record in caplog.records
    )


def test_first_lookup_that_raises_releases_its_waiter_at_once_and_is_refreshed_once_60_seconds_pass(
    caplog: pytest.LogCaptureFixture,
) -> None:
    lookup_pool: Final = _HeldPool()
    worker: Final = _worker(_in_turn(_fail_unexpectedly, _control_plane()), lookup_pool=lookup_pool)

    with caplog.at_level(logging.WARNING, logger="LiteLLM"), ThreadPoolExecutor(max_workers=1) as requests:
        waiter: Final = requests.submit(worker.resolve, STATIC_KEYS, HAIKU_PROFILE_ARN, 30.0)
        assert lookup_pool.submitted.wait(timeout=10)
        ran: Final = lookup_pool.run_pending()
        waiter_answer: Final = waiter.result(timeout=10)
    inside_the_wait: Final = worker.resolve_at(RETRY_SECONDS - 1)
    nothing_submitted_inside_the_wait: Final = lookup_pool.pending.empty()
    once_due: Final = worker.resolve_at(RETRY_SECONDS)
    refreshes: Final = lookup_pool.run_pending()

    assert (ran, waiter_answer, inside_the_wait, nothing_submitted_inside_the_wait) == (1, None, None, True)
    assert (once_due, refreshes) == (None, 1)
    assert worker.resolve() == HAIKU_5_5
    (warning,) = _warnings(caplog)
    assert "(the lookup raised an unexpected error)" in warning


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_first_lookup_on_a_shut_down_pool_gives_none_at_once_and_is_tried_again_after_60_seconds(
    asynchronous: bool, caplog: pytest.LogCaptureFixture
) -> None:
    shut_down: Final = ThreadPoolExecutor(max_workers=1)
    shut_down.shutdown()
    worker: Final = _worker(_control_plane(), lookup_pool=shut_down)

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        found: Final = (
            asyncio.run(asyncio.wait_for(worker.aresolve(first_lookup_wait_seconds=60), timeout=5))
            if asynchronous
            else worker.resolve(first_lookup_wait_seconds=10)
        )
    gets_on_the_shut_down_pool: Final = worker.control_plane.call_count
    on_a_running_pool: Final = replace(worker, lookup_pool=_INLINE)
    on_a_running_pool.clock.now = RETRY_SECONDS
    once_due: Final = on_a_running_pool.resolve()

    assert (found, gets_on_the_shut_down_pool, once_due) == (None, 0, None)
    assert on_a_running_pool.resolve() == HAIKU_5_5
    (warning,) = _warnings(caplog)
    assert "(the lookup pool has shut down)" in warning


def test_due_refresh_on_a_shut_down_pool_still_answers_and_is_tried_again_after_the_next_wait() -> None:
    worker: Final = _worker(_in_turn(_respond(503, b"{}"), _control_plane()))
    worker.resolve_at(0)
    shut_down: Final = ThreadPoolExecutor(max_workers=1)
    shut_down.shutdown()
    worker.clock.now = RETRY_SECONDS

    due_on_the_shut_down_pool: Final = replace(worker, lookup_pool=shut_down).resolve()
    inside_the_next_wait: Final = worker.resolve_at(2 * RETRY_SECONDS - 1)
    gets_inside_the_next_wait: Final = worker.control_plane.call_count
    once_due_again: Final = worker.resolve_at(2 * RETRY_SECONDS)

    assert (due_on_the_shut_down_pool, inside_the_next_wait, gets_inside_the_next_wait, once_due_again) == (
        None,
        None,
        1,
        None,
    )
    assert worker.resolve() == HAIKU_5_5


@dataclass(frozen=True, slots=True)
class _NotifyingCache:
    cache: ProfileLookupCache
    written: threading.Event

    def get_cache(self, key: str) -> object:
        return self.cache.get_cache(key)

    def set_cache(self, key: str, value: object, *, ttl: float) -> None:
        self.cache.set_cache(key, value, ttl=ttl)
        self.written.set()


def test_default_pool_refreshes_off_the_request_thread_while_the_request_answers_at_once() -> None:
    release: Final = threading.Event()
    refreshed_on: Final[Future[str]] = Future()
    answer_profile: Final = _control_plane()

    def answer_once_released(request: httpx.Request) -> httpx.Response:
        refreshed_on.set_result(threading.current_thread().name)
        release.wait(timeout=10)
        return answer_profile(request)

    found_a_model: Final = threading.Event()
    unnotified: Final = _worker(_in_turn(_respond(503, b"{}"), answer_once_released), lookup_pool=PROFILE_LOOKUP_POOL)
    worker: Final = replace(unnotified, found_models=_NotifyingCache(unnotified.found_models, found_a_model))
    worker.resolve_at(0)

    try:
        due_answer: Final = worker.resolve_at(RETRY_SECONDS)
        refresh_thread: Final = refreshed_on.result(timeout=10)
        found_before_the_release: Final = found_a_model.is_set()
    finally:
        release.set()

    assert (due_answer, found_before_the_release) == (None, False)
    assert refresh_thread.startswith("bedrock-profile-lookup")
    assert found_a_model.wait(timeout=10)
    assert worker.resolve() == HAIKU_5_5


@pytest.mark.parametrize(
    "other_deployment",
    [
        pytest.param(DENIED_KEYS, id="denied_keys"),
        pytest.param({}, id="no_credentials"),
        pytest.param({"api_key": REVOKED_BEARER_TOKEN}, id="bedrock_api_key"),
        pytest.param({**DENIED_KEYS, "api_base": f"https://{RUNTIME_HOST}"}, id="own_runtime_endpoint"),
    ],
)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_found_model_serves_every_credential_for_the_life_of_the_process_with_no_more_lookups(
    other_deployment: Mapping[str, object], asynchronous: bool
) -> None:
    worker: Final = _worker(_control_plane())
    found: Final = worker.resolve()
    never_runs: Final = _HeldPool()
    later: Final = replace(worker, lookup_pool=never_runs)
    later.clock.now = TEN_YEARS

    served: Final = (
        asyncio.run(later.aresolve(other_deployment, first_lookup_wait_seconds=0))
        if asynchronous
        else later.resolve(other_deployment, first_lookup_wait_seconds=0)
    )

    assert (found, served, worker.control_plane.call_count, never_runs.pending.empty()) == (
        HAIKU_5_5,
        HAIKU_5_5,
        1,
        True,
    )


def _sigv4_or_bearer_control_plane(request: httpx.Request) -> httpx.Response:
    if request.headers.get("authorization", "").startswith("Bearer "):
        return _control_plane(bearer_token=BEARER_TOKEN)(request)
    return _control_plane_denying(DENIED_ACCESS_KEY)(request)


@pytest.mark.parametrize(
    ("denied", "permitted"),
    [
        pytest.param(DENIED_KEYS, STATIC_KEYS, id="sigv4"),
        pytest.param({"api_key": REVOKED_BEARER_TOKEN}, {"api_key": BEARER_TOKEN}, id="bedrock_api_key"),
    ],
)
def test_credential_that_is_denied_does_not_keep_another_credential_from_its_own_lookup(
    denied: Mapping[str, object], permitted: Mapping[str, object]
) -> None:
    worker: Final = _worker(_sigv4_or_bearer_control_plane)

    answers: Final = (worker.resolve(denied), worker.resolve(permitted), worker.resolve(denied))

    assert (answers, worker.control_plane.call_count) == ((None, HAIKU_5_5, HAIKU_5_5), 2)


def test_denied_lookup_still_in_flight_neither_holds_up_nor_erases_the_model_another_credential_found() -> None:
    denied_in_flight: Final = threading.Event()
    release_denied: Final = threading.Event()
    permitted: Final = _control_plane_denying(DENIED_ACCESS_KEY)

    def deny_once_released(request: httpx.Request) -> httpx.Response:
        if _signing_access_key(request) == DENIED_ACCESS_KEY:
            denied_in_flight.set()
            release_denied.wait(timeout=10)
        return permitted(request)

    with ThreadPoolExecutor(max_workers=2) as lookup_pool, ThreadPoolExecutor(max_workers=2) as requests:
        worker: Final = _worker(deny_once_released, lookup_pool=lookup_pool)
        denied_owner: Final = requests.submit(worker.resolve, DENIED_KEYS, HAIKU_PROFILE_ARN, 60.0)
        try:
            assert denied_in_flight.wait(timeout=10)
            found: Final = worker.resolve(STATIC_KEYS, HAIKU_PROFILE_ARN, 60.0)
            denied_while_its_lookup_waits: Final = requests.submit(
                worker.resolve, DENIED_KEYS, HAIKU_PROFILE_ARN, 60.0
            ).result(timeout=5)
        finally:
            release_denied.set()
        denied_owner.result(timeout=10)

    assert (found, denied_while_its_lookup_waits) == (HAIKU_5_5, HAIKU_5_5)
    assert (worker.resolve(DENIED_KEYS), worker.resolve(STATIC_KEYS)) == (HAIKU_5_5, HAIKU_5_5)
    assert sorted(_signing_access_key(request) for request in _requests_of(worker.control_plane)) == sorted(
        (ACCESS_KEY, DENIED_ACCESS_KEY)
    )


@dataclass(frozen=True, slots=True)
class _KeyRecordingCache:
    cache: ProfileLookupCache
    keys: "queue.SimpleQueue[str]" = field(default_factory=queue.SimpleQueue)

    def get_cache(self, key: str) -> object:
        self.keys.put(key)
        return self.cache.get_cache(key)

    def set_cache(self, key: str, value: object, *, ttl: float) -> None:
        self.keys.put(key)
        self.cache.set_cache(key, value, ttl=ttl)


@pytest.mark.parametrize(
    ("aws_params", "secrets"),
    [
        pytest.param(
            {**STATIC_KEYS, "aws_session_token": "session-token-secret"},
            (SECRET_KEY, "session-token-secret"),
            id="sigv4",
        ),
        pytest.param({"api_key": BEARER_TOKEN}, (BEARER_TOKEN,), id="bedrock_api_key"),
    ],
)
def test_lookup_cache_keys_never_carry_a_credential(aws_params: Mapping[str, object], secrets: tuple[str, ...]) -> None:
    unrecorded: Final = _worker(_respond(403, b"{}"))
    lookups: Final = _KeyRecordingCache(unrecorded.lookups)
    found_models: Final = _KeyRecordingCache(unrecorded.found_models)

    replace(unrecorded, lookups=lookups, found_models=found_models).resolve(aws_params)

    keys: Final = tuple(str(key) for key in (*_drained(lookups.keys), *_drained(found_models.keys)))
    assert keys
    assert all(HAIKU_PROFILE_ARN in key for key in keys)
    assert not any(secret in "\n".join(keys) for secret in secrets)


def _assumed_role_keys_by_team(
    *, RoleArn: str, RoleSessionName: str, Tags: Sequence[Mapping[str, str]] = (), ExternalId: str | None = None
) -> Mapping[str, object]:
    denied: Final = {"Key": "user_api_key_team_alias", "Value": "team-one"} in Tags
    return {
        "Credentials": {
            "AccessKeyId": DENIED_ACCESS_KEY if denied else ACCESS_KEY,
            "SecretAccessKey": "denied-secret" if denied else SECRET_KEY,
            "SessionToken": "assumed-token",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        }
    }


def _team_request(team: str) -> Mapping[str, object]:
    return {
        "aws_role_name": INVOCATION_ROLE,
        "aws_region_name": PROFILE_REGION,
        "metadata": {"request_id": f"request-from-{team}", "user_api_key_team_alias": team},
    }


def test_role_sessions_tagged_per_team_look_up_separately_and_share_the_model_one_of_them_finds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", ["user_api_key_team_alias"])
    sts: Final = MagicMock()
    sts.assume_role.side_effect = _assumed_role_keys_by_team
    worker: Final = _worker(_control_plane_denying(DENIED_ACCESS_KEY))

    with patch("boto3.client", return_value=sts):
        answers: Final = tuple(worker.resolve(_team_request(team)) for team in ("team-one", "team-two", "team-one"))

    assert answers == (None, HAIKU_5_5, HAIKU_5_5)
    assert [_signing_access_key(request) for request in _requests_of(worker.control_plane)] == [
        DENIED_ACCESS_KEY,
        ACCESS_KEY,
    ]


def test_role_with_a_web_identity_token_tags_no_team_so_every_team_shares_one_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", ["user_api_key_team_alias"])
    sts: Final = MagicMock()
    sts.assume_role.side_effect = _assumed_role_keys_by_team
    worker: Final = _worker(_respond(403, b"{}"))

    with patch("boto3.client", return_value=sts):
        answers: Final = tuple(
            worker.resolve({**_team_request(team), "aws_web_identity_token": "oidc/google/litellm"})
            for team in ("team-one", "team-two")
        )

    assert answers == (None, None)
    assert [_signing_access_key(request) for request in _requests_of(worker.control_plane)] == [ACCESS_KEY]


@pytest.mark.parametrize(
    "session_fields", [None, ["user_api_key_team_alias"]], ids=["no_session_fields", "session_fields_without_a_role"]
)
def test_requests_from_one_deployment_with_different_metadata_share_one_lookup(
    monkeypatch: pytest.MonkeyPatch, session_fields: Sequence[str] | None
) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", session_fields)
    monkeypatch.setattr(litellm, "bedrock_session_name_fields", session_fields)
    worker: Final = _worker(_respond(403, b"{}"))

    answers: Final = tuple(
        worker.resolve({**STATIC_KEYS, "metadata": _team_request(team)["metadata"]}) for team in ("one", "two")
    )

    assert (answers, worker.control_plane.call_count) == ((None, None), 1)


@dataclass(frozen=True, slots=True)
class _SignalingReads:
    cache: ProfileLookupCache
    read_an_entry: threading.Event

    def get_cache(self, key: str) -> object:
        cached: Final = self.cache.get_cache(key)
        if cached is not None:
            self.read_an_entry.set()
        return cached

    def set_cache(self, key: str, value: object, *, ttl: float) -> None:
        self.cache.set_cache(key, value, ttl=ttl)


def test_request_arriving_during_a_first_lookup_waits_for_it_and_both_get_the_model_from_one_request() -> None:
    in_flight: Final = threading.Event()
    release: Final = threading.Event()
    read_the_pending_lookup: Final = threading.Event()

    with ThreadPoolExecutor(max_workers=2) as lookup_pool, ThreadPoolExecutor(max_workers=2) as requests:
        unsignaled: Final = _worker(_held_until_released(release, in_flight.set), lookup_pool=lookup_pool)
        worker: Final = replace(unsignaled, lookups=_SignalingReads(unsignaled.lookups, read_the_pending_lookup))
        owner: Final = requests.submit(worker.resolve)
        try:
            assert in_flight.wait(timeout=10)
            waiter: Final = requests.submit(worker.resolve)
            assert read_the_pending_lookup.wait(timeout=10)
        finally:
            release.set()
        answers: Final = (owner.result(timeout=10), waiter.result(timeout=10))

    assert (answers, worker.control_plane.call_count) == ((HAIKU_5_5, HAIKU_5_5), 1)


def test_first_requests_that_both_find_the_profile_uncached_still_make_one_lookup() -> None:
    worker: Final = _worker(_control_plane())
    both_find_it_uncached: Final = replace(worker, lookups=_ReadTogether(worker.lookups, readers=2))

    with ThreadPoolExecutor(max_workers=2) as requests:
        first_answers: Final = tuple(requests.submit(both_find_it_uncached.resolve) for _ in range(2))
        answered: Final = tuple(first_answer.result(timeout=10) for first_answer in first_answers)

    assert (answered, worker.control_plane.call_count) == ((HAIKU_5_5, HAIKU_5_5), 1)


def test_async_request_waiting_on_another_requests_first_lookup_holds_no_thread_and_gets_the_model() -> None:
    release: Final = threading.Event()

    async def wait_beside_unrelated_jobs() -> tuple[bool, tuple[str, str], tuple[str | None, ...], int]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        in_flight: Final = asyncio.Event()
        with ThreadPoolExecutor(max_workers=2) as lookup_pool:
            worker: Final = _worker(
                _held_until_released(release, partial(loop.call_soon_threadsafe, in_flight.set)),
                lookup_pool=lookup_pool,
            )
            owner: Final = asyncio.create_task(worker.aresolve(first_lookup_wait_seconds=60))
            try:
                await asyncio.wait_for(in_flight.wait(), timeout=10)
                waiter: Final = asyncio.create_task(worker.aresolve(first_lookup_wait_seconds=60))
                await asyncio.sleep(0)
                unrelated: Final = (
                    await asyncio.wait_for(loop.run_in_executor(None, str, "default executor"), timeout=5),
                    await asyncio.wait_for(asyncio.wrap_future(lookup_pool.submit(str, "lookup pool")), timeout=5),
                )
                still_waiting: Final = not waiter.done()
            finally:
                release.set()
            answers: Final = tuple(await asyncio.wait_for(asyncio.gather(owner, waiter), timeout=10))
        return still_waiting, unrelated, answers, worker.control_plane.call_count

    assert asyncio.run(wait_beside_unrelated_jobs()) == (
        True,
        ("default executor", "lookup pool"),
        (HAIKU_5_5, HAIKU_5_5),
        1,
    )


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_request_that_outwaits_the_first_lookup_gets_none_and_the_next_gets_the_looked_up_model(
    asynchronous: bool,
) -> None:
    lookup_pool: Final = _HeldPool()
    worker: Final = _worker(_control_plane(), lookup_pool=lookup_pool)

    outwaited: Final = (
        asyncio.run(worker.aresolve(first_lookup_wait_seconds=0))
        if asynchronous
        else worker.resolve(first_lookup_wait_seconds=0)
    )
    ran: Final = lookup_pool.run_pending()

    assert (outwaited, ran) == (None, 1)
    assert worker.resolve(first_lookup_wait_seconds=0) == HAIKU_5_5
    assert worker.control_plane.call_count == 1


def test_slow_first_lookup_for_one_profile_does_not_hold_up_another_profile() -> None:
    haiku_in_flight: Final = threading.Event()
    release_haiku: Final = threading.Event()
    answer_profile: Final = _control_plane()

    def answer_haiku_slowly(request: httpx.Request) -> httpx.Response:
        if _raw_path(request) == _profile_path(HAIKU_PROFILE_ARN):
            haiku_in_flight.set()
            release_haiku.wait(timeout=10)
        return answer_profile(request)

    with ThreadPoolExecutor(max_workers=2) as lookup_pool, ThreadPoolExecutor(max_workers=2) as requests:
        worker: Final = _worker(answer_haiku_slowly, lookup_pool=lookup_pool)
        haiku: Final = requests.submit(worker.resolve)
        try:
            assert haiku_in_flight.wait(timeout=10)
            sonnet_while_haiku_waits: Final = requests.submit(worker.resolve, STATIC_KEYS, SONNET_PROFILE_ARN).result(
                timeout=5
            )
        finally:
            release_haiku.set()
        haiku_answer: Final = haiku.result(timeout=10)

    assert (sonnet_while_haiku_waits, haiku_answer) == (SONNET_4_5, HAIKU_5_5)


@pytest.mark.parametrize("filler", ["failed", "pending"])
def test_filling_the_lookup_cache_past_its_cap_never_evicts_a_found_model(filler: str) -> None:
    clock: Final = _Clock()
    control_plane: Final = Mock(side_effect=_control_plane())
    held: Final = _HeldPool()
    worker: Final = _Worker(
        control_plane,
        clock,
        _client(control_plane),
        InMemoryCache(max_size_in_memory=4, clock=clock),
        InMemoryCache(clock=clock),
        _INLINE,
    )
    worker.resolve()
    fillers: Final = tuple(
        f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/filler{n}" for n in range(8)
    )
    filling: Final = worker if filler == "failed" else replace(worker, lookup_pool=held)

    filled: Final = tuple(filling.resolve(STATIC_KEYS, profile_arn, 0) for profile_arn in fillers)
    calls_after_filling: Final = control_plane.call_count
    found: Final = replace(worker, lookup_pool=_HeldPool()).resolve(STATIC_KEYS, HAIKU_PROFILE_ARN, 0)

    assert filled == tuple(None for _ in fillers)
    assert held.pending.qsize() == (len(fillers) if filler == "pending" else 0)
    assert (found, control_plane.call_count) == (HAIKU_5_5, calls_after_filling)
