import asyncio
import binascii
import contextvars
import hashlib
import hmac
import itertools
import json
import logging
import re
import struct
import threading
import zlib
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial, reduce
from typing import Final
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import quote

import httpx
import pytest
import respx

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.bedrock.application_inference_profile import (
    FIRST_LOOKUP_WAIT_SECONDS,
    ApplicationInferenceProfileLookup,
    ProfileLookupCache,
    ProfileLookupPool,
    await_first_profile_lookup,
    foundation_model_behind_profile,
    mark_first_lookup_awaited,
    needs_application_profile_lookup,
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
ACCESS_KEY: Final = "AKIAIOSFODNN7EXAMPLE"
SECRET_KEY: Final = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
BEARER_TOKEN: Final = "bedrock-api-key-for-tests"
CONTROL_PLANE_HOST: Final = f"bedrock.{PROFILE_REGION}.amazonaws.com"
RUNTIME_HOST: Final = f"bedrock-runtime.{PROFILE_REGION}.amazonaws.com"
VPC_ENDPOINT_HOST: Final = f"vpce-0a1b2c3d4e5f67890-abcdefgh.bedrock.{PROFILE_REGION}.vpce.amazonaws.com"
STATIC_KEYS: Final = {"aws_access_key_id": ACCESS_KEY, "aws_secret_access_key": SECRET_KEY}
DENIED_ACCESS_KEY: Final = "AKIADENIEDEXAMPLE000"
DENIED_KEYS: Final = {"aws_access_key_id": DENIED_ACCESS_KEY, "aws_secret_access_key": "denied-secret"}
INVOCATION_ROLE: Final = f"arn:aws:iam::{ACCOUNT}:role/invocation"
SIGNING_ACCESS_KEY: Final = re.compile(r"Credential=([A-Z0-9]+)/")
SIGV4_AUTHORIZATION: Final = re.compile(
    rf"^AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/\d{{8}}/{PROFILE_REGION}/bedrock/aws4_request, "
    r"SignedHeaders=([^,]+), Signature=([0-9a-f]{64})$"
)
REJECTED_THINKING_TYPE: Final = {HAIKU_5_5: "enabled", SONNET_4_5: "adaptive"}
CONVERSE_ANSWER: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    "metrics": {"latencyMs": 1},
}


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


def _warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "GetInferenceProfile" in record.getMessage()
    )


@pytest.mark.parametrize(
    ("profile_arn", "model_id"), [(HAIKU_PROFILE_ARN, HAIKU_5_5), (SONNET_PROFILE_ARN, SONNET_4_5)]
)
def test_profile_resolves_to_its_foundation_model_with_a_sigv4_get_in_the_arns_region(
    profile_arn: str, model_id: str
) -> None:
    control_plane: Final = Mock(side_effect=_control_plane())

    resolved: Final = foundation_model_behind_profile(
        f"converse/{profile_arn}",
        {**STATIC_KEYS, "aws_region_name": "eu-west-1"},
        client=_client(control_plane),
        lookups=InMemoryCache(),
    )

    assert resolved == model_id
    (request,) = (call.args[0] for call in control_plane.call_args_list)
    assert request.method == "GET"
    assert request.url.host == CONTROL_PLANE_HOST
    assert _raw_path(request) == _profile_path(profile_arn)
    assert _signed_by_static_keys(request)


@pytest.mark.parametrize("bearer_source", ["api_key", "environment"])
def test_bedrock_api_key_looks_up_with_a_bearer_token_on_the_regional_host_only(
    bearer_source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    if bearer_source == "environment":
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", BEARER_TOKEN)
    control_plane: Final = Mock(side_effect=_control_plane(bearer_token=BEARER_TOKEN))

    resolved: Final = foundation_model_behind_profile(
        HAIKU_PROFILE_ARN,
        {
            "api_key": BEARER_TOKEN if bearer_source == "api_key" else None,
            "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}",
        },
        client=_client(control_plane),
        lookups=InMemoryCache(),
    )

    assert resolved == HAIKU_5_5
    (request,) = (call.args[0] for call in control_plane.call_args_list)
    assert request.url.host == CONTROL_PLANE_HOST
    assert request.headers["authorization"] == f"Bearer {BEARER_TOKEN}"


def test_sigv4_lookup_goes_through_the_configured_control_plane_endpoint() -> None:
    control_plane: Final = Mock(side_effect=_control_plane(host=VPC_ENDPOINT_HOST))

    resolved: Final = foundation_model_behind_profile(
        HAIKU_PROFILE_ARN,
        {**STATIC_KEYS, "aws_bedrock_control_plane_endpoint": f"https://{VPC_ENDPOINT_HOST}/"},
        client=_client(control_plane),
        lookups=InMemoryCache(),
    )

    assert resolved == HAIKU_5_5
    assert control_plane.call_count == 1


def _respond(status: int, body: bytes) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(status, content=body, request=request)


def _undecodable_body(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=b"not gzip", request=request)


def _raise(error: type[httpx.TransportError]) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        raise error("no answer", request=request)

    return answer


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        pytest.param(_respond(403, b'{"message":"AccessDeniedException"}'), "HTTP 403", id="access_denied"),
        pytest.param(_respond(500, b"{}"), "HTTP 500", id="server_error"),
        pytest.param(_raise(httpx.ReadTimeout), "ReadTimeout", id="timeout"),
        pytest.param(_raise(httpx.ConnectError), "ConnectError", id="transport_error"),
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
def test_failed_lookup_resolves_nothing_warns_once_and_is_not_repeated(
    answer: Callable[[httpx.Request], httpx.Response], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    control_plane: Final = Mock(side_effect=answer)
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache()

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        first: Final = foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups)
        second: Final = foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups)

    assert (first, second) == (None, None)
    assert control_plane.call_count == 1
    (warning,) = _warnings(caplog)
    assert HAIKU_PROFILE_ARN in warning
    assert f"({reason})" in warning
    assert "model_info.base_model" in warning
    assert SECRET_KEY not in warning
    assert ACCESS_KEY not in warning


def test_lookup_without_credentials_warns_and_sends_nothing(caplog: pytest.LogCaptureFixture) -> None:
    control_plane: Final = Mock(side_effect=_control_plane())

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        resolved: Final = foundation_model_behind_profile(
            HAIKU_PROFILE_ARN, {}, client=_client(control_plane), lookups=InMemoryCache()
        )

    assert resolved is None
    assert control_plane.call_count == 0
    (warning,) = _warnings(caplog)
    assert "(NoCredentialsError)" in warning


class _Refreshes:
    def __init__(self) -> None:
        self.pending: Final[list[Callable[[], None]]] = []  # mutable-ok: records each submitted refresh

    def submit(self, refresh: Callable[[], None], /) -> None:
        self.pending.append(refresh)

    def run_pending(self) -> None:
        while self.pending:
            self.pending.pop(0)()


@dataclass(frozen=True, slots=True)
class _Worker:
    control_plane: Mock
    clock: _Clock
    refreshes: _Refreshes
    client: HTTPHandler
    lookups: ProfileLookupCache

    def resolve(
        self, profile_arn: str = HAIKU_PROFILE_ARN, first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS
    ) -> str | None:
        return foundation_model_behind_profile(
            profile_arn,
            STATIC_KEYS,
            client=self.client,
            lookups=self.lookups,
            refreshes=self.refreshes,
            clock=self.clock,
            first_lookup_wait_seconds=first_lookup_wait_seconds,
        )

    def resolve_at(self, now: float) -> str | None:
        self.clock.now = now
        return self.resolve()


def _in_turn(*answers: Callable[[httpx.Request], httpx.Response]) -> Callable[[httpx.Request], httpx.Response]:
    remaining: Final = iter(answers)
    return lambda request: next(remaining)(request)


def _worker(*answers: Callable[[httpx.Request], httpx.Response]) -> _Worker:
    control_plane: Final = Mock(side_effect=_in_turn(*answers))
    clock: Final = _Clock()
    return _Worker(control_plane, clock, _Refreshes(), _client(control_plane), InMemoryCache(clock=clock))


def _fail_unexpectedly(request: httpx.Request) -> httpx.Response:
    raise RuntimeError("a bug in the lookup")


def _aws_error(status: int, error_type: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(
        status, headers={"x-amzn-ErrorType": error_type}, json={"message": "answered by AWS"}, request=request
    )


def _aws_error_body(status: int, error_type: str) -> Callable[[httpx.Request], httpx.Response]:
    return _respond(status, json.dumps({"__type": error_type, "message": "answered by AWS"}).encode())


ACCESS_DENIED_HEADER: Final = "AccessDeniedException:http://internal.amazon.com/coral/com.amazon.bedrock/"
TEN_YEARS: Final = 10 * 365 * 24 * 60 * 60


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param(_raise(httpx.ReadTimeout), id="timeout"),
        pytest.param(_raise(httpx.ConnectError), id="transport_error"),
        pytest.param(_undecodable_body, id="undecodable_body"),
        pytest.param(_respond(408, b"{}"), id="request_timeout"),
        pytest.param(_respond(429, b"{}"), id="throttled"),
        pytest.param(_respond(500, b"{}"), id="server_error"),
        pytest.param(_respond(503, b"{}"), id="unavailable"),
        pytest.param(
            _aws_error(403, "ExpiredTokenException:http://internal.amazon.com/coral/com.amazon.coral.service/"),
            id="expired_token_header",
        ),
        pytest.param(
            _aws_error_body(403, "com.amazon.coral.service#UnrecognizedClientException"),
            id="unrecognized_client_body",
        ),
        pytest.param(_aws_error(403, "InvalidSignatureException"), id="invalid_signature_header"),
    ],
)
def test_failed_lookup_is_refreshed_in_the_background_once_its_wait_is_up_and_not_before(
    answer: Callable[[httpx.Request], httpx.Response], caplog: pytest.LogCaptureFixture
) -> None:
    worker: Final = _worker(answer, _control_plane())

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        worker.resolve()
    inside_the_wait: Final = worker.resolve_at(59)
    submitted_inside_the_wait: Final = len(worker.refreshes.pending)
    once_due: Final = worker.resolve_at(61)
    submitted_once_due: Final = len(worker.refreshes.pending)
    gets_on_request_threads: Final = worker.control_plane.call_count
    worker.refreshes.run_pending()

    assert (inside_the_wait, submitted_inside_the_wait) == (None, 0)
    assert (once_due, submitted_once_due, gets_on_request_threads) == (None, 1, 1)
    assert worker.resolve() == HAIKU_5_5
    assert worker.control_plane.call_count == 2
    (warning,) = _warnings(caplog)
    assert "again in 60 seconds" in warning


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
        pytest.param(_respond(403, b'{"message":"not authorized"}'), "HTTP 403", id="untyped_403"),
        pytest.param(_respond(403, b"<html>Forbidden</html>"), "HTTP 403", id="403_without_a_json_body"),
        pytest.param(
            _aws_error(404, "ResourceNotFoundException"), "HTTP 404 ResourceNotFoundException", id="not_found"
        ),
        pytest.param(_aws_error(400, "ValidationException"), "HTTP 400 ValidationException", id="malformed_arn"),
        pytest.param(_respond(200, b"<html>"), "the response body is not an inference profile", id="not_a_profile"),
        pytest.param(_respond(200, b'{"models": []}'), "the profile lists no foundation model", id="no_models"),
    ],
)
def test_lookup_whose_answer_a_retry_cannot_change_is_made_once_and_never_again(
    answer: Callable[[httpx.Request], httpx.Response], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    worker: Final = _worker(answer, _control_plane())

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        answers: Final = tuple(worker.resolve_at(now) for now in (0, 61, 301, TEN_YEARS))

    assert answers == (None, None, None, None)
    assert (worker.control_plane.call_count, worker.refreshes.pending) == (1, [])
    (warning,) = _warnings(caplog)
    assert f"({reason})" in warning
    assert "until the proxy restarts" in warning


def test_lookup_that_could_not_resolve_credentials_is_retried_once_the_transient_wait_is_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker: Final = _worker(_control_plane())

    def resolve_at(now: float) -> str | None:
        worker.clock.now = now
        return foundation_model_behind_profile(
            HAIKU_PROFILE_ARN,
            {},
            client=worker.client,
            lookups=worker.lookups,
            refreshes=worker.refreshes,
            clock=worker.clock,
        )

    without_credentials: Final = resolve_at(0)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
    inside_the_wait: Final = resolve_at(59)
    submitted_inside_the_wait: Final = len(worker.refreshes.pending)
    once_due: Final = resolve_at(61)
    submitted_once_due: Final = len(worker.refreshes.pending)
    worker.refreshes.run_pending()

    assert (without_credentials, inside_the_wait, submitted_inside_the_wait) == (None, None, 0)
    assert (once_due, submitted_once_due) == (None, 1)
    assert resolve_at(62) == HAIKU_5_5
    assert worker.control_plane.call_count == 1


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


def test_concurrent_due_requests_answer_at_once_and_start_one_refresh_that_brings_the_model_in() -> None:
    worker: Final = _worker(_respond(503, b"{}"), _control_plane())
    worker.resolve()
    worker.clock.now = 61
    both_read_the_due_failure: Final = replace(worker, lookups=_ReadTogether(worker.lookups, readers=2))

    with ThreadPoolExecutor(max_workers=2) as requests:
        due_answers: Final = tuple(requests.submit(both_read_the_due_failure.resolve) for _ in range(2))
        answered: Final = tuple(due_answer.result(timeout=10) for due_answer in due_answers)
    submitted: Final = len(worker.refreshes.pending)
    gets_on_request_threads: Final = worker.control_plane.call_count
    worker.refreshes.run_pending()

    assert (answered, submitted, gets_on_request_threads) == ((None, None), 1, 1)
    assert worker.resolve() == HAIKU_5_5
    assert worker.control_plane.call_count == 2


def test_refresh_that_raises_leaves_the_profile_refreshable_after_the_next_wait() -> None:
    worker: Final = _worker(_respond(503, b"{}"), _fail_unexpectedly, _control_plane())
    worker.resolve()
    worker.resolve_at(61)
    worker.refreshes.run_pending()

    inside_the_next_wait: Final = worker.resolve_at(61 + 59)
    submitted_inside_the_next_wait: Final = len(worker.refreshes.pending)
    worker.resolve_at(61 + 61)
    submitted_after_the_next_wait: Final = len(worker.refreshes.pending)
    worker.refreshes.run_pending()

    assert (inside_the_next_wait, submitted_inside_the_next_wait, submitted_after_the_next_wait) == (None, 0, 1)
    assert worker.resolve() == HAIKU_5_5


def test_first_lookup_that_raises_answers_its_waiters_and_is_refreshed_once_the_transient_wait_is_up() -> None:
    in_flight: Final = threading.Event()
    release: Final = threading.Event()

    def fail_once_released(request: httpx.Request) -> httpx.Response:
        in_flight.set()
        release.wait(timeout=10)
        return _fail_unexpectedly(request)

    worker: Final = _worker(fail_once_released, _control_plane())

    with ThreadPoolExecutor(max_workers=2) as requests:
        owner: Final = requests.submit(worker.resolve)
        try:
            assert in_flight.wait(timeout=10)
            waiter: Final = requests.submit(worker.resolve, HAIKU_PROFILE_ARN, 30.0)
            still_waiting_while_the_owner_looks_up: Final = not wait((waiter,), timeout=0.2).done
        finally:
            release.set()
        waiter_answer: Final = waiter.result(timeout=10)
        with pytest.raises(RuntimeError, match="a bug in the lookup"):
            owner.result(timeout=10)
    inside_the_wait: Final = worker.resolve_at(59)
    submitted_inside_the_wait: Final = len(worker.refreshes.pending)
    once_due: Final = worker.resolve_at(61)
    submitted_once_due: Final = len(worker.refreshes.pending)
    gets_on_request_threads: Final = worker.control_plane.call_count
    worker.refreshes.run_pending()

    assert (still_waiting_while_the_owner_looks_up, waiter_answer) == (True, None)
    assert (inside_the_wait, submitted_inside_the_wait, once_due, submitted_once_due) == (None, 0, None, 1)
    assert gets_on_request_threads == 1
    assert worker.resolve() == HAIKU_5_5


def test_refresh_warns_again_only_when_the_failure_changes(caplog: pytest.LogCaptureFixture) -> None:
    worker: Final = _worker(_respond(503, b"{}"), _respond(503, b"{}"), _respond(403, b"{}"))

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        worker.resolve()
        for due_at in (61, 122, TEN_YEARS):
            worker.resolve_at(due_at)
            worker.refreshes.run_pending()

    assert worker.control_plane.call_count == 3
    first, second = _warnings(caplog)
    assert "(HTTP 503)" in first
    assert "again in 60 seconds" in first
    assert "(HTTP 403)" in second
    assert "until the proxy restarts" in second


def test_due_request_still_answers_once_the_refresh_pool_has_shut_down() -> None:
    worker: Final = _worker(_respond(503, b"{}"))
    worker.resolve()
    worker.clock.now = 61
    shut_down: Final = ThreadPoolExecutor(max_workers=1)
    shut_down.shutdown()

    resolved: Final = foundation_model_behind_profile(
        HAIKU_PROFILE_ARN,
        STATIC_KEYS,
        client=worker.client,
        lookups=worker.lookups,
        refreshes=shut_down,
        clock=worker.clock,
    )

    assert resolved is None
    assert worker.control_plane.call_count == 1


def test_default_refresh_runs_off_the_request_thread_on_its_own_pool() -> None:
    refreshed_on: Final[Future[str]] = Future()
    answer_profile: Final = _control_plane()

    def answer_and_record_the_thread(request: httpx.Request) -> httpx.Response:
        refreshed_on.set_result(threading.current_thread().name)
        return answer_profile(request)

    client: Final = _client(Mock(side_effect=_in_turn(_respond(503, b"{}"), answer_and_record_the_thread)))
    clock: Final = _Clock()
    lookups: Final = InMemoryCache(clock=clock)
    foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups, clock=clock)
    clock.now = 61

    due_answer: Final = foundation_model_behind_profile(
        HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups, clock=clock
    )

    assert due_answer is None
    assert refreshed_on.result(timeout=10).startswith("bedrock-profile-lookup")


def test_lookup_gives_up_connecting_after_one_second_and_waits_five_seconds_for_the_rest() -> None:
    control_plane: Final = Mock(side_effect=_control_plane())

    foundation_model_behind_profile(
        HAIKU_PROFILE_ARN, STATIC_KEYS, client=_client(control_plane), lookups=InMemoryCache()
    )

    (request,) = (call.args[0] for call in control_plane.call_args_list)
    assert request.extensions["timeout"] == {"connect": 1.0, "read": 5.0, "write": 5.0, "pool": 5.0}


class _RecordingCache:
    def __init__(self) -> None:
        self.entries: Final[dict[str, object]] = {}  # mutable-ok: stands in for the process cache

    def get_cache(self, key: str) -> object:
        return self.entries.get(key)

    def set_cache(self, key: str, value: object, *, ttl: float) -> None:
        self.entries[key] = value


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
    lookups: Final = _RecordingCache()

    foundation_model_behind_profile(
        HAIKU_PROFILE_ARN, aws_params, client=_client(_respond(403, b"{}")), lookups=lookups
    )

    (key,) = lookups.entries
    assert HAIKU_PROFILE_ARN in key
    assert not any(secret in key for secret in secrets)


def test_resolved_model_is_kept_for_the_life_of_the_process() -> None:
    clock: Final = _Clock()
    control_plane: Final = Mock(side_effect=_control_plane())
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache(clock=clock)

    foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups)
    clock.now = 10 * 365 * 24 * 3600
    resolved: Final = foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups)

    assert resolved == HAIKU_5_5
    assert control_plane.call_count == 1


def test_concurrent_first_requests_for_a_profile_share_one_lookup() -> None:
    in_flight: Final = threading.Event()
    release: Final = threading.Event()
    answer_profile: Final = _control_plane()

    def slow_answer(request: httpx.Request) -> httpx.Response:
        in_flight.set()
        release.wait(timeout=10)
        return answer_profile(request)

    control_plane: Final = Mock(side_effect=slow_answer)
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache()
    resolved: Final[list[str | None]] = []  # mutable-ok: collects each thread's answer

    def resolve() -> None:
        resolved.append(foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups))

    first: Final = threading.Thread(target=resolve)
    second: Final = threading.Thread(target=resolve)
    first.start()
    assert in_flight.wait(timeout=10)
    second.start()
    second.join(timeout=0.2)
    release.set()
    first.join(timeout=10)
    second.join(timeout=10)

    assert resolved == [HAIKU_5_5, HAIKU_5_5]
    assert control_plane.call_count == 1


def test_first_requests_that_both_find_the_profile_uncached_still_make_one_lookup() -> None:
    worker: Final = _worker(_control_plane(), _control_plane())
    both_find_it_uncached: Final = replace(worker, lookups=_ReadTogether(worker.lookups, readers=2))

    with ThreadPoolExecutor(max_workers=2) as requests:
        first_answers: Final = tuple(requests.submit(both_find_it_uncached.resolve) for _ in range(2))
        answered: Final = tuple(first_answer.result(timeout=10) for first_answer in first_answers)

    assert (answered, worker.control_plane.call_count) == ((HAIKU_5_5, HAIKU_5_5), 1)


def test_request_that_outwaits_the_first_lookup_resolves_nothing_and_the_next_gets_the_looked_up_model() -> None:
    in_flight: Final = threading.Event()
    release: Final = threading.Event()
    answer_profile: Final = _control_plane()

    def slow_answer(request: httpx.Request) -> httpx.Response:
        in_flight.set()
        release.wait(timeout=10)
        return answer_profile(request)

    control_plane: Final = Mock(side_effect=slow_answer)
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache()

    def resolve(first_lookup_wait_seconds: float) -> str | None:
        return foundation_model_behind_profile(
            HAIKU_PROFILE_ARN,
            STATIC_KEYS,
            client=client,
            lookups=lookups,
            first_lookup_wait_seconds=first_lookup_wait_seconds,
        )

    with ThreadPoolExecutor(max_workers=2) as requests:
        owner: Final = requests.submit(resolve, FIRST_LOOKUP_WAIT_SECONDS)
        try:
            assert in_flight.wait(timeout=10)
            outwaited: Final = requests.submit(resolve, 0.0).result(timeout=5)
        finally:
            release.set()
        owner_answer: Final = owner.result(timeout=10)

    assert (outwaited, owner_answer) == (None, HAIKU_5_5)
    assert resolve(FIRST_LOOKUP_WAIT_SECONDS) == HAIKU_5_5
    assert control_plane.call_count == 1


def test_slow_first_lookup_for_one_profile_does_not_hold_up_another_profile() -> None:
    haiku_in_flight: Final = threading.Event()
    release_haiku: Final = threading.Event()
    answer_profile: Final = _control_plane()

    def answer_haiku_slowly(request: httpx.Request) -> httpx.Response:
        if _raw_path(request) == _profile_path(HAIKU_PROFILE_ARN):
            haiku_in_flight.set()
            release_haiku.wait(timeout=10)
        return answer_profile(request)

    client: Final = _client(Mock(side_effect=answer_haiku_slowly))
    lookups: Final = InMemoryCache()

    def resolve(profile_arn: str) -> str | None:
        return foundation_model_behind_profile(profile_arn, STATIC_KEYS, client=client, lookups=lookups)

    with ThreadPoolExecutor(max_workers=2) as requests:
        haiku: Final = requests.submit(resolve, HAIKU_PROFILE_ARN)
        try:
            assert haiku_in_flight.wait(timeout=10)
            sonnet_while_haiku_waits: Final = requests.submit(resolve, SONNET_PROFILE_ARN).result(timeout=5)
        finally:
            release_haiku.set()

    assert (sonnet_while_haiku_waits, haiku.result(timeout=10)) == (SONNET_4_5, HAIKU_5_5)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_model_one_credential_finds_serves_another_credential_at_once_with_no_lookup(asynchronous: bool) -> None:
    control_plane: Final = Mock(side_effect=_control_plane_denying(DENIED_ACCESS_KEY))
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache()
    never_runs: Final = _Refreshes()
    foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups)

    resolved: Final = (
        asyncio.run(
            asyncio.wait_for(
                _resolve_after_awaiting_the_first_lookup(
                    DENIED_KEYS,
                    client=client,
                    lookups=lookups,
                    lookup_pool=never_runs,
                    first_lookup_wait_seconds=60,
                    sync_wait_seconds=60,
                ),
                timeout=5,
            )
        )
        if asynchronous
        else foundation_model_behind_profile(
            HAIKU_PROFILE_ARN, DENIED_KEYS, client=client, lookups=lookups, refreshes=never_runs
        )
    )

    assert (resolved, control_plane.call_count, never_runs.pending) == (HAIKU_5_5, 1, [])


def test_denied_lookup_still_in_flight_neither_holds_up_nor_erases_the_model_another_credential_found() -> None:
    denied_in_flight: Final = threading.Event()
    release_denied: Final = threading.Event()
    permitted: Final = _control_plane_denying(DENIED_ACCESS_KEY)

    def deny_once_released(request: httpx.Request) -> httpx.Response:
        if _signing_access_key(request) == DENIED_ACCESS_KEY:
            denied_in_flight.set()
            release_denied.wait(timeout=10)
        return permitted(request)

    control_plane: Final = Mock(side_effect=deny_once_released)
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache()

    def resolve(credentials: Mapping[str, object]) -> str | None:
        return foundation_model_behind_profile(
            HAIKU_PROFILE_ARN, credentials, client=client, lookups=lookups, first_lookup_wait_seconds=60
        )

    with ThreadPoolExecutor(max_workers=2) as requests:
        denied_owner: Final = requests.submit(resolve, DENIED_KEYS)
        try:
            assert denied_in_flight.wait(timeout=10)
            found: Final = resolve(STATIC_KEYS)
            denied_while_its_lookup_waits: Final = requests.submit(resolve, DENIED_KEYS).result(timeout=5)
        finally:
            release_denied.set()
        denied_owner_answer: Final = denied_owner.result(timeout=10)

    assert (found, denied_while_its_lookup_waits, denied_owner_answer) == (HAIKU_5_5, HAIKU_5_5, None)
    assert (resolve(DENIED_KEYS), resolve(STATIC_KEYS)) == (HAIKU_5_5, HAIKU_5_5)
    assert sorted(_signing_access_key(call.args[0]) for call in control_plane.call_args_list) == sorted(
        (ACCESS_KEY, DENIED_ACCESS_KEY)
    )


def _answers_by_access_key(
    answers: Mapping[str, tuple[Callable[[httpx.Request], httpx.Response], ...]],
) -> Callable[[httpx.Request], httpx.Response]:
    remaining: Final = {access_key: iter(in_turn) for access_key, in_turn in answers.items()}
    return lambda request: next(remaining[_signing_access_key(request)])(request)


def test_each_credential_keeps_its_own_retry_schedule_until_one_of_them_finds_the_model() -> None:
    profile: Final = _respond(200, json.dumps(PROFILES[HAIKU_PROFILE_ARN]).encode())
    control_plane: Final = Mock(
        side_effect=_answers_by_access_key(
            {
                DENIED_ACCESS_KEY: (_aws_error(403, ACCESS_DENIED_HEADER),),
                ACCESS_KEY: (_respond(503, b"{}"), _respond(503, b"{}"), profile),
            }
        )
    )
    client: Final = _client(control_plane)
    clock: Final = _Clock()
    lookups: Final = InMemoryCache(clock=clock)
    refreshes: Final = _Refreshes()

    def resolve_at(now: float, credentials: Mapping[str, object]) -> str | None:
        clock.now = now
        return foundation_model_behind_profile(
            HAIKU_PROFILE_ARN, credentials, client=client, lookups=lookups, refreshes=refreshes, clock=clock
        )

    def refreshes_started_at(now: float) -> int:
        answers: Final = (resolve_at(now, DENIED_KEYS), resolve_at(now, STATIC_KEYS))
        assert answers == (None, None)
        started: Final = len(refreshes.pending)
        refreshes.run_pending()
        return started

    first_answers: Final = (resolve_at(0, DENIED_KEYS), resolve_at(0, STATIC_KEYS))
    started_by_due_time: Final = tuple(refreshes_started_at(now) for now in (59, 61, 119, TEN_YEARS))

    assert first_answers == (None, None)
    assert started_by_due_time == (0, 1, 0, 1)
    assert (resolve_at(TEN_YEARS, STATIC_KEYS), resolve_at(TEN_YEARS, DENIED_KEYS), refreshes.pending) == (
        HAIKU_5_5,
        HAIKU_5_5,
        [],
    )
    assert [_signing_access_key(call.args[0]) for call in control_plane.call_args_list] == [
        DENIED_ACCESS_KEY,
        ACCESS_KEY,
        ACCESS_KEY,
        ACCESS_KEY,
    ]


def test_denied_credentials_past_the_old_cache_cap_are_each_looked_up_once_and_never_again() -> None:
    control_plane: Final = Mock(side_effect=_aws_error(403, ACCESS_DENIED_HEADER))
    client: Final = _client(control_plane)
    clock: Final = _Clock()
    refreshes: Final = _Refreshes()
    per_user_credentials: Final = tuple(
        {"aws_access_key_id": f"AKIAUSER{user:012d}", "aws_secret_access_key": SECRET_KEY} for user in range(250)
    )

    def pass_at(now: float) -> tuple[str | None, ...]:
        clock.now = now
        return tuple(
            foundation_model_behind_profile(
                HAIKU_PROFILE_ARN, credentials, client=client, refreshes=refreshes, clock=clock
            )
            for credentials in per_user_credentials
        )

    first_pass: Final = pass_at(0)
    lookups_in_the_first_pass: Final = control_plane.call_count
    second_pass: Final = pass_at(TEN_YEARS)

    assert first_pass == second_pass == (None,) * len(per_user_credentials)
    assert (lookups_in_the_first_pass, control_plane.call_count, refreshes.pending) == (
        len(per_user_credentials),
        len(per_user_credentials),
        [],
    )


@pytest.mark.parametrize("filler", ["failed", "pending"])
def test_filling_the_lookup_cache_past_its_cap_never_evicts_a_found_model(filler: str) -> None:
    control_plane: Final = Mock(side_effect=_control_plane())
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache(max_size_in_memory=4)
    never_runs: Final = _Refreshes()
    foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups)
    fillers: Final = tuple(
        f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/filler{n}" for n in range(8)
    )

    async def leave_pending(profile_arn: str) -> None:
        await await_first_profile_lookup(
            profile_arn,
            STATIC_KEYS,
            client=client,
            lookups=lookups,
            lookup_pool=never_runs,
            first_lookup_wait_seconds=0,
        )

    for profile_arn in fillers:
        if filler == "failed":
            assert foundation_model_behind_profile(profile_arn, STATIC_KEYS, client=client, lookups=lookups) is None
        else:
            asyncio.run(leave_pending(profile_arn))
    calls_after_filling: Final = control_plane.call_count

    resolved: Final = foundation_model_behind_profile(
        HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups, refreshes=never_runs
    )

    assert len(never_runs.pending) == (len(fillers) if filler == "pending" else 0)
    assert (resolved, control_plane.call_count) == (HAIKU_5_5, calls_after_filling)


def _crc32_stripe_of_64(profile_arn: str, client: HTTPHandler) -> int:
    cache_key: Final = ApplicationInferenceProfileLookup(profile_arn, PROFILE_REGION, STATIC_KEYS, client).cache_key
    return zlib.crc32(cache_key.encode()) % 64


def test_slow_first_lookup_does_not_hold_up_a_profile_whose_cache_key_lands_on_the_same_crc32_stripe() -> None:
    haiku_in_flight: Final = threading.Event()
    release_haiku: Final = threading.Event()
    answer_profile: Final = _control_plane()

    def answer_haiku_slowly(request: httpx.Request) -> httpx.Response:
        if _raw_path(request) != _profile_path(HAIKU_PROFILE_ARN):
            return httpx.Response(200, json=PROFILES[SONNET_PROFILE_ARN])
        haiku_in_flight.set()
        release_haiku.wait(timeout=10)
        return answer_profile(request)

    client: Final = _client(Mock(side_effect=answer_haiku_slowly))
    lookups: Final = InMemoryCache()
    haiku_stripe: Final = _crc32_stripe_of_64(HAIKU_PROFILE_ARN, client)
    candidates: Final = (
        f"arn:aws:bedrock:{PROFILE_REGION}:{ACCOUNT}:application-inference-profile/stripe{n:07d}"
        for n in itertools.count()
    )
    same_stripe_arn: Final = next(arn for arn in candidates if _crc32_stripe_of_64(arn, client) == haiku_stripe)
    assert _crc32_stripe_of_64(same_stripe_arn, client) == _crc32_stripe_of_64(HAIKU_PROFILE_ARN, client)

    def resolve(profile_arn: str) -> str | None:
        return foundation_model_behind_profile(profile_arn, STATIC_KEYS, client=client, lookups=lookups)

    with ThreadPoolExecutor(max_workers=2) as requests:
        haiku: Final = requests.submit(resolve, HAIKU_PROFILE_ARN)
        try:
            assert haiku_in_flight.wait(timeout=10)
            same_stripe_while_haiku_waits: Final = requests.submit(resolve, same_stripe_arn).result(timeout=5)
        finally:
            release_haiku.set()

    assert (same_stripe_while_haiku_waits, haiku.result(timeout=10)) == (SONNET_4_5, HAIKU_5_5)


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


async def _resolve_after_awaiting_the_first_lookup(
    aws_params: Mapping[str, object],
    *,
    client: HTTPHandler,
    lookups: ProfileLookupCache,
    lookup_pool: ProfileLookupPool,
    first_lookup_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
    sync_wait_seconds: float = FIRST_LOOKUP_WAIT_SECONDS,
) -> str | None:
    awaited: Final = await await_first_profile_lookup(
        HAIKU_PROFILE_ARN,
        aws_params,
        client=client,
        lookups=lookups,
        lookup_pool=lookup_pool,
        first_lookup_wait_seconds=first_lookup_wait_seconds,
    )
    request_context: Final = contextvars.copy_context()
    if awaited is not None:
        request_context.run(mark_first_lookup_awaited, awaited)
    return await asyncio.get_running_loop().run_in_executor(
        None,
        partial(
            request_context.run,
            foundation_model_behind_profile,
            HAIKU_PROFILE_ARN,
            aws_params,
            client=client,
            lookups=lookups,
            refreshes=lookup_pool,
            first_lookup_wait_seconds=sync_wait_seconds,
        ),
    )


def test_async_first_lookups_for_cold_profile_keys_leave_the_default_executor_free_while_they_wait() -> None:
    release: Final = threading.Event()
    deployments: Final = tuple({"api_key": f"{BEARER_TOKEN}-{n}"} for n in range(3))

    async def look_up_beside_an_unrelated_job() -> tuple[str, tuple[str | None, ...]]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        in_flight: Final[asyncio.Queue[None]] = asyncio.Queue()
        client: Final = _client(
            _held_until_released(release, partial(loop.call_soon_threadsafe, in_flight.put_nowait, None))
        )
        lookups: Final = InMemoryCache()
        with ThreadPoolExecutor(max_workers=len(deployments)) as lookup_pool:
            requests: Final = tuple(
                asyncio.create_task(
                    _resolve_after_awaiting_the_first_lookup(
                        aws_params, client=client, lookups=lookups, lookup_pool=lookup_pool
                    )
                )
                for aws_params in deployments
            )
            try:
                for _ in deployments:
                    await asyncio.wait_for(in_flight.get(), timeout=10)
                unrelated: Final = await asyncio.wait_for(loop.run_in_executor(None, str, "unrelated"), timeout=5)
            finally:
                release.set()
            return unrelated, tuple(await asyncio.wait_for(asyncio.gather(*requests), timeout=10))

    assert asyncio.run(look_up_beside_an_unrelated_job()) == ("unrelated", (HAIKU_5_5, HAIKU_5_5, HAIKU_5_5))


def test_async_request_waiting_on_another_requests_first_lookup_holds_no_thread_and_gets_the_model() -> None:
    release: Final = threading.Event()

    async def wait_beside_unrelated_jobs() -> tuple[bool, tuple[str, str], tuple[str | None, ...], int]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        in_flight: Final = asyncio.Event()
        control_plane: Final = Mock(
            side_effect=_held_until_released(release, partial(loop.call_soon_threadsafe, in_flight.set))
        )
        with ThreadPoolExecutor(max_workers=2) as lookup_pool:
            resolve: Final = partial(
                _resolve_after_awaiting_the_first_lookup,
                STATIC_KEYS,
                client=_client(control_plane),
                lookups=InMemoryCache(),
                lookup_pool=lookup_pool,
                first_lookup_wait_seconds=60,
            )
            owner: Final = asyncio.create_task(resolve())
            try:
                await asyncio.wait_for(in_flight.wait(), timeout=10)
                waiter: Final = asyncio.create_task(resolve())
                await asyncio.sleep(0)
                unrelated: Final = (
                    await asyncio.wait_for(loop.run_in_executor(None, str, "default executor"), timeout=5),
                    await asyncio.wait_for(asyncio.wrap_future(lookup_pool.submit(str, "lookup pool")), timeout=5),
                )
                still_waiting: Final = not waiter.done()
            finally:
                release.set()
            answers: Final = tuple(await asyncio.wait_for(asyncio.gather(owner, waiter), timeout=10))
        return still_waiting, unrelated, answers, control_plane.call_count

    assert asyncio.run(wait_beside_unrelated_jobs()) == (
        True,
        ("default executor", "lookup pool"),
        (HAIKU_5_5, HAIKU_5_5),
        1,
    )


def test_sync_step_after_an_async_wait_that_ran_out_answers_at_once_and_the_next_request_gets_the_model() -> None:
    release: Final = threading.Event()
    control_plane: Final = Mock(side_effect=_held_until_released(release, lambda: None))
    client: Final = _client(control_plane)
    lookups: Final = InMemoryCache()

    async def outwait_the_first_lookup() -> str | None:
        with ThreadPoolExecutor(max_workers=1) as lookup_pool:
            try:
                return await asyncio.wait_for(
                    _resolve_after_awaiting_the_first_lookup(
                        STATIC_KEYS,
                        client=client,
                        lookups=lookups,
                        lookup_pool=lookup_pool,
                        first_lookup_wait_seconds=0.0,
                        sync_wait_seconds=60,
                    ),
                    timeout=5,
                )
            finally:
                release.set()

    assert asyncio.run(outwait_the_first_lookup()) is None
    assert foundation_model_behind_profile(HAIKU_PROFILE_ARN, STATIC_KEYS, client=client, lookups=lookups) == HAIKU_5_5
    assert control_plane.call_count == 1


def test_async_first_lookup_answers_at_once_once_the_lookup_pool_has_shut_down() -> None:
    control_plane: Final = Mock(side_effect=_control_plane())
    shut_down: Final = ThreadPoolExecutor(max_workers=1)
    shut_down.shutdown()

    resolved: Final = asyncio.run(
        asyncio.wait_for(
            _resolve_after_awaiting_the_first_lookup(
                STATIC_KEYS,
                client=_client(control_plane),
                lookups=InMemoryCache(),
                lookup_pool=shut_down,
                sync_wait_seconds=60,
            ),
            timeout=5,
        )
    )

    assert resolved is None
    assert control_plane.call_count == 0


@pytest.mark.parametrize(
    "model",
    [
        HAIKU_5_5,
        f"arn:aws:bedrock:us-east-1:{ACCOUNT}:inference-profile/us.{HAIKU_5_5}",
        f"arn:aws:bedrock:us-east-1::foundation-model/{HAIKU_5_5}",
        f"arn:aws:bedrock:evil.example.com#:{ACCOUNT}:application-inference-profile/a5md7k8bk571",
        f"arn:aws:bedrock:us-east-1:{ACCOUNT}:application-inference-profile/a5md7k8bk571?x=1",
    ],
    ids=["model_id", "system_profile_arn", "foundation_model_arn", "host_in_region", "query_in_id"],
)
def test_anything_but_an_application_profile_arn_resolves_nothing_without_a_request(model: str) -> None:
    control_plane: Final = Mock(side_effect=_control_plane())

    resolved: Final = foundation_model_behind_profile(
        model, STATIC_KEYS, client=_client(control_plane), lookups=InMemoryCache()
    )
    awaited: Final = asyncio.run(
        await_first_profile_lookup(model, STATIC_KEYS, client=_client(control_plane), lookups=InMemoryCache())
    )

    assert (resolved, awaited) == (None, None)
    assert control_plane.call_count == 0


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "base_model", "asks_for_thinking_or_effort", "looks_up"),
    [
        (f"converse/{HAIKU_PROFILE_ARN}", "bedrock", None, True, True),
        (HAIKU_PROFILE_ARN, "bedrock", None, True, True),
        (HAIKU_PROFILE_ARN, "bedrock", "", True, True),
        (f"converse_like/{HAIKU_PROFILE_ARN}", "bedrock", None, True, False),
        (f"invoke/{HAIKU_PROFILE_ARN}", "bedrock", None, True, False),
        (f"converse/{HAIKU_5_5}", "bedrock", None, True, False),
        (f"converse/{HAIKU_PROFILE_ARN}", "bedrock", HAIKU_5_5, True, False),
        (f"converse/{HAIKU_PROFILE_ARN}", "bedrock", None, False, False),
        (HAIKU_PROFILE_ARN, "bedrock_mantle", None, True, False),
    ],
    ids=[
        "converse_route",
        "bare_arn_defaults_to_converse",
        "empty_base_model",
        "converse_like_route",
        "invoke_route",
        "named_model",
        "configured_base_model",
        "no_thinking_asked",
        "other_provider",
    ],
)
def test_only_a_converse_profile_arn_without_base_model_that_asks_for_thinking_or_effort_is_looked_up(
    model: str, custom_llm_provider: str, base_model: str | None, asks_for_thinking_or_effort: bool, looks_up: bool
) -> None:
    assert (
        needs_application_profile_lookup(
            model,
            custom_llm_provider=custom_llm_provider,
            base_model=base_model,
            asks_for_thinking_or_effort=asks_for_thinking_or_effort,
        )
        is looks_up
    )


def _event_stream_frame(event_type: str, payload: Mapping[str, object]) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    frame_headers: Final = {":event-type": event_type, ":content-type": "application/json", ":message-type": "event"}
    headers: Final = b"".join(header(name, value) for name, value in frame_headers.items())
    body_bytes: Final = json.dumps(payload).encode()
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(body_bytes) + 4, len(headers))
    frame: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + body_bytes
    return frame + struct.pack(">I", binascii.crc32(frame))


CONVERSE_STREAM_ANSWER: Final = b"".join(
    (
        _event_stream_frame("messageStart", {"role": "assistant"}),
        _event_stream_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "hi"}}),
        _event_stream_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _event_stream_frame("messageStop", {"stopReason": "end_turn"}),
        _event_stream_frame(
            "metadata", {"usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
        ),
    )
)


def _converse(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/converse-stream"):
        return httpx.Response(
            200, content=CONVERSE_STREAM_ANSWER, headers={"content-type": "application/vnd.amazon.eventstream"}
        )
    return httpx.Response(200, json=CONVERSE_ANSWER)


@dataclass(frozen=True, slots=True)
class _Bedrock:
    lookups: respx.Route
    converse: respx.Route

    def converse_bodies(self) -> tuple[Mapping[str, object], ...]:
        return tuple(json.loads(call.request.content) for call in self.converse.calls)


def _bedrock(router: respx.MockRouter, lookup_answer: Callable[[httpx.Request], httpx.Response]) -> _Bedrock:
    return _Bedrock(
        lookups=router.get(host__regex=r"^bedrock\.").mock(side_effect=lookup_answer),
        converse=router.post(host=RUNTIME_HOST).mock(side_effect=_converse),
    )


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> Iterator[respx.MockRouter]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    with respx.mock(assert_all_called=False) as mocked:
        yield mocked


def _complete(model: str, *, asynchronous: bool = False, stream: bool = False, **params: object) -> None:
    request: Final = {
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
        "stream": stream,
        "aws_region_name": PROFILE_REGION,
        **STATIC_KEYS,
        **params,
    }
    if not asynchronous:
        response: Final = litellm.completion(**request)
        if stream:
            assert "".join(chunk.choices[0].delta.content or "" for chunk in response) == "hi"
        return

    async def complete() -> None:
        async_response: Final = await litellm.acompletion(**request)
        if stream:
            assert "".join([chunk.choices[0].delta.content or "" async for chunk in async_response]) == "hi"

    asyncio.run(complete())


def _thinking_type(body: Mapping[str, object]) -> object:
    fields: Final = body.get("additionalModelRequestFields")
    thinking: Final = fields.get("thinking") if isinstance(fields, dict) else None
    return thinking.get("type") if isinstance(thinking, dict) else None


TARGETS: Final = [
    pytest.param(HAIKU_PROFILE_ARN, HAIKU_5_5, id="haiku_5_5"),
    pytest.param(SONNET_PROFILE_ARN, SONNET_4_5, id="sonnet_4_5"),
]


@pytest.mark.parametrize(("profile_arn", "model_id"), TARGETS)
@pytest.mark.parametrize(
    "thinking_params",
    [
        *(pytest.param({"reasoning_effort": effort}, id=effort) for effort in ("none", "low", "medium", "high")),
        *(pytest.param({"reasoning_effort": effort}, id=effort) for effort in ("xhigh", "max")),
        pytest.param({"thinking": {"type": "adaptive"}}, id="adaptive"),
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 2048}}, id="enabled_2048"),
        pytest.param({"thinking": {"type": "disabled"}}, id="disabled"),
    ],
)
def test_profile_arn_gets_the_converse_body_of_the_model_it_fronts(
    router: respx.MockRouter, profile_arn: str, model_id: str, thinking_params: Mapping[str, object]
) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    _complete(f"bedrock/converse/{profile_arn}", **thinking_params)
    _complete(f"bedrock/converse/{model_id}", **thinking_params)

    through_profile, through_model = bedrock.converse_bodies()
    assert through_profile == through_model
    assert _thinking_type(through_profile) != REJECTED_THINKING_TYPE[model_id]
    (lookup,) = bedrock.lookups.calls
    assert lookup.request.url.host == CONTROL_PLANE_HOST
    assert _raw_path(lookup.request) == _profile_path(profile_arn)
    assert SIGV4_AUTHORIZATION.match(lookup.request.headers["authorization"])


@pytest.mark.parametrize(("profile_arn", "model_id"), TARGETS)
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_arn_thinking_shape_holds_sync_async_and_streamed(
    router: respx.MockRouter, profile_arn: str, model_id: str, asynchronous: bool, stream: bool
) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    _complete(f"bedrock/{profile_arn}", asynchronous=asynchronous, stream=stream, reasoning_effort="high")
    _complete(f"bedrock/converse/{model_id}", asynchronous=asynchronous, stream=stream, reasoning_effort="high")

    through_profile, through_model = bedrock.converse_bodies()
    assert through_profile == through_model
    assert _thinking_type(through_profile) != REJECTED_THINKING_TYPE[model_id]
    assert bedrock.lookups.call_count == 1


def _thinking_fields(body: Mapping[str, object]) -> tuple[object, object]:
    return body.get("additionalModelRequestFields"), body.get("inferenceConfig")


PROFILE_THINKING_PARAMS: Final = [
    pytest.param({"reasoning_effort": "none"}, id="reasoning_effort_none"),
    pytest.param({"reasoning_effort": "high"}, id="reasoning_effort_high"),
    pytest.param({"thinking": {"type": "enabled", "budget_tokens": 2048}}, id="thinking_enabled_2048"),
    pytest.param({"thinking": {"type": "adaptive"}}, id="thinking_adaptive"),
    pytest.param({"output_config": {"effort": "high"}}, id="output_config_effort"),
    pytest.param({"output_config": {"effort": "high"}, "drop_params": True}, id="output_config_effort_drop_params"),
]


@pytest.mark.parametrize("model_id", NON_CLAUDE_MODELS)
@pytest.mark.parametrize("thinking_params", PROFILE_THINKING_PARAMS)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_fronting_a_model_other_than_claude_gets_the_body_it_gets_when_the_lookup_finds_nothing(
    router: respx.MockRouter, model_id: str, thinking_params: Mapping[str, object], asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, _control_plane_denying(DENIED_ACCESS_KEY))
    profile: Final = f"bedrock/converse/{_profile_arn_of(model_id)}"

    _complete(profile, asynchronous=asynchronous, **thinking_params, **DENIED_KEYS)
    _complete(profile, asynchronous=asynchronous, **thinking_params)

    found_nothing, found_the_model = bedrock.converse_bodies()
    assert found_the_model == found_nothing
    assert [call.response.status_code for call in bedrock.lookups.calls] == [403, 200]


@pytest.mark.parametrize("model_id", [HAIKU_5_5, SONNET_4_6])
@pytest.mark.parametrize("thinking_params", PROFILE_THINKING_PARAMS)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_profile_fronting_claude_gets_the_body_of_the_claude_model_it_fronts(
    router: respx.MockRouter, model_id: str, thinking_params: Mapping[str, object], asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    _complete(f"bedrock/converse/{_profile_arn_of(model_id)}", asynchronous=asynchronous, **thinking_params)
    _complete(f"bedrock/converse/{model_id}", asynchronous=asynchronous, **thinking_params)

    through_profile, through_model = bedrock.converse_bodies()
    assert _thinking_fields(through_profile) == _thinking_fields(through_model)
    assert bedrock.lookups.call_count == 1


@pytest.mark.parametrize(
    "thinking_params",
    [
        pytest.param({"reasoning_effort": "high"}, id="reasoning_effort"),
        pytest.param({"output_config": {"effort": "high"}}, id="output_config_effort"),
        pytest.param({"extra_body": {"output_config": {"effort": "high"}}}, id="extra_body_output_config_effort"),
    ],
)
def test_async_completion_looks_up_a_profile_off_the_request_threads_and_sends_the_fields_of_the_model_it_fronts(
    router: respx.MockRouter, thinking_params: Mapping[str, object]
) -> None:
    release: Final = threading.Event()

    async def complete_beside_an_unrelated_job() -> _Bedrock:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        in_flight: Final = asyncio.Event()
        bedrock: Final = _bedrock(
            router, _held_until_released(release, partial(loop.call_soon_threadsafe, in_flight.set))
        )
        completing: Final = asyncio.create_task(
            litellm.acompletion(
                model=f"bedrock/{HAIKU_PROFILE_ARN}",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=4096,
                aws_region_name=PROFILE_REGION,
                **thinking_params,
                **STATIC_KEYS,
            )
        )
        try:
            await asyncio.wait_for(in_flight.wait(), timeout=10)
            await asyncio.wait_for(loop.run_in_executor(None, release.set), timeout=5)
        finally:
            release.set()
        _ = await asyncio.wait_for(completing, timeout=10)
        return bedrock

    bedrock: Final = asyncio.run(complete_beside_an_unrelated_job())
    _complete(f"bedrock/converse/{HAIKU_5_5}", asynchronous=True, **thinking_params)

    through_profile, through_model = bedrock.converse_bodies()
    assert through_profile["additionalModelRequestFields"] == through_model["additionalModelRequestFields"]
    assert _thinking_type(through_profile) != REJECTED_THINKING_TYPE[HAIKU_5_5]
    assert bedrock.lookups.call_count == 1


@pytest.mark.parametrize("mock_response", ["hi", ""], ids=["text", "empty_text"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_mocked_request_on_a_profile_arn_returns_the_mock_without_calling_aws(
    router: respx.MockRouter, asynchronous: bool, mock_response: str
) -> None:
    bedrock: Final = _bedrock(router, _control_plane())
    request: Final = {
        "model": f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
        "aws_region_name": PROFILE_REGION,
        "reasoning_effort": "high",
        "mock_response": mock_response,
        **STATIC_KEYS,
    }

    response: Final = asyncio.run(litellm.acompletion(**request)) if asynchronous else litellm.completion(**request)

    assert response.choices[0].message.content == mock_response
    assert (bedrock.lookups.call_count, bedrock.converse.call_count) == (0, 0)


def test_async_request_with_an_invalid_provider_param_gets_the_sync_error_and_makes_no_lookup(
    router: respx.MockRouter,
) -> None:
    bedrock: Final = _bedrock(router, _control_plane())
    rejected: Final = {"custom_llm_provider": "bedrock", "aws_region_name": 5, "reasoning_effort": "high"}

    with pytest.raises(litellm.BadRequestError) as sync_error:
        _complete(HAIKU_PROFILE_ARN, **rejected)
    with pytest.raises(litellm.BadRequestError) as async_error:
        _complete(HAIKU_PROFILE_ARN, asynchronous=True, **rejected)

    assert str(async_error.value) == str(sync_error.value)
    assert "aws_region_name" in str(async_error.value)
    assert bedrock.lookups.call_count == 0


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_second_request_on_a_profile_reuses_the_first_lookup(router: respx.MockRouter, asynchronous: bool) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", asynchronous=asynchronous, reasoning_effort="high")
    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", asynchronous=asynchronous, thinking={"type": "adaptive"})

    assert bedrock.lookups.call_count == 1
    assert [_thinking_type(body) for body in bedrock.converse_bodies()] == ["adaptive", "adaptive"]


def test_bedrock_api_key_deployment_looks_up_with_its_bearer_token(router: respx.MockRouter) -> None:
    bedrock: Final = _bedrock(router, _control_plane(bearer_token=BEARER_TOKEN))

    _complete(
        f"bedrock/converse/{HAIKU_PROFILE_ARN}",
        api_key=BEARER_TOKEN,
        aws_access_key_id=None,
        aws_secret_access_key=None,
        reasoning_effort="high",
    )

    (lookup,) = bedrock.lookups.calls
    assert lookup.request.headers["authorization"] == f"Bearer {BEARER_TOKEN}"
    assert [_thinking_type(body) for body in bedrock.converse_bodies()] == ["adaptive"]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_denied_lookup_keeps_the_budget_shape_and_warns_once_across_requests(
    router: respx.MockRouter, caplog: pytest.LogCaptureFixture, asynchronous: bool
) -> None:
    bedrock: Final = _bedrock(router, _respond(403, b'{"message":"AccessDeniedException"}'))

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", asynchronous=asynchronous, reasoning_effort="high")
        _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", asynchronous=asynchronous, reasoning_effort="high")

    assert bedrock.lookups.call_count == 1
    assert [_thinking_type(body) for body in bedrock.converse_bodies()] == ["enabled", "enabled"]
    (warning,) = _warnings(caplog)
    assert "(HTTP 403)" in warning


def _thinking_shape(body: Mapping[str, object]) -> tuple[object, object]:
    fields: Final = body.get("additionalModelRequestFields")
    output_config: Final = fields.get("output_config") if isinstance(fields, dict) else None
    return _thinking_type(body), output_config.get("effort") if isinstance(output_config, dict) else None


@pytest.mark.parametrize(
    ("deployments", "shapes", "looked_up_with"),
    [
        pytest.param(
            (DENIED_KEYS, STATIC_KEYS),
            [("enabled", None), ("adaptive", "high"), ("adaptive", "high"), ("adaptive", "high")],
            [DENIED_ACCESS_KEY, ACCESS_KEY],
            id="denied_first",
        ),
        pytest.param((STATIC_KEYS, DENIED_KEYS), [("adaptive", "high")] * 4, [ACCESS_KEY], id="permitted_first"),
    ],
)
def test_deployments_sharing_a_profile_arn_all_get_the_model_once_one_deployments_credentials_find_it(
    router: respx.MockRouter,
    deployments: tuple[Mapping[str, object], ...],
    shapes: list[tuple[object, object]],
    looked_up_with: list[str],
) -> None:
    bedrock: Final = _bedrock(router, _control_plane_denying(DENIED_ACCESS_KEY))

    for credentials in (*deployments, *deployments):
        _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", reasoning_effort="high", **credentials)

    assert [_thinking_shape(body) for body in bedrock.converse_bodies()] == shapes
    assert [_signing_access_key(call.request) for call in bedrock.lookups.calls] == looked_up_with


@pytest.mark.parametrize(
    "session_fields", [None, ["user_api_key_team_alias"]], ids=["no_session_fields", "session_fields_without_a_role"]
)
def test_requests_from_one_deployment_with_different_metadata_share_one_lookup(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, session_fields: list[str] | None
) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", session_fields)
    monkeypatch.setattr(litellm, "bedrock_session_name_fields", session_fields)
    bedrock: Final = _bedrock(router, _control_plane())

    for request_id, team in (("request-one", "team-one"), ("request-two", "team-two")):
        _complete(
            f"bedrock/converse/{HAIKU_PROFILE_ARN}",
            reasoning_effort="high",
            metadata={"request_id": request_id, "tags": [team], "user_api_key_team_alias": team},
        )

    assert bedrock.lookups.call_count == 1
    assert [_thinking_type(body) for body in bedrock.converse_bodies()] == ["adaptive", "adaptive"]


def _assumed_role_keys_by_team(**assume_role: object) -> Mapping[str, object]:
    denied: Final = assume_role.get("Tags") == ({"Key": "user_api_key_team_alias", "Value": "team-one"},)
    return {
        "Credentials": {
            "AccessKeyId": DENIED_ACCESS_KEY if denied else ACCESS_KEY,
            "SecretAccessKey": "denied-secret" if denied else SECRET_KEY,
            "SessionToken": "assumed-token",
            "Expiration": datetime(2099, 1, 1, tzinfo=timezone.utc),
        }
    }


def test_role_sessions_tagged_from_the_caller_share_the_model_the_first_permitted_session_finds(
    router: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "bedrock_session_tag_fields", ["user_api_key_team_alias"])
    sts: Final = MagicMock()
    sts.assume_role.side_effect = _assumed_role_keys_by_team
    bedrock: Final = _bedrock(router, _control_plane_denying(DENIED_ACCESS_KEY))

    with patch("boto3.client", return_value=sts):
        for request_id, team in (
            ("one", "team-one"),
            ("two", "team-two"),
            ("three", "team-three"),
            ("four", "team-one"),
        ):
            _complete(
                f"bedrock/converse/{HAIKU_PROFILE_ARN}",
                reasoning_effort="high",
                aws_role_name=INVOCATION_ROLE,
                metadata={"request_id": request_id, "user_api_key_team_alias": team},
            )

    assert [_thinking_type(body) for body in bedrock.converse_bodies()] == [
        "enabled",
        "adaptive",
        "adaptive",
        "adaptive",
    ]
    assert [_signing_access_key(call.request) for call in bedrock.lookups.calls] == [DENIED_ACCESS_KEY, ACCESS_KEY]


_JSON_OUTPUT_FORMAT: Final = {
    "type": "json_schema",
    "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
}


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="no_thinking_asked"),
        pytest.param({"output_config": {"format": _JSON_OUTPUT_FORMAT}}, id="output_config_without_effort"),
        pytest.param({"base_model": HAIKU_5_5, "reasoning_effort": "high"}, id="configured_base_model"),
        pytest.param(
            {"model_info": {"base_model": HAIKU_5_5}, "reasoning_effort": "high"}, id="model_info_base_model"
        ),
    ],
)
def test_request_that_needs_no_lookup_makes_none(router: respx.MockRouter, params: Mapping[str, object]) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    _complete(f"bedrock/converse/{HAIKU_PROFILE_ARN}", **params)

    assert bedrock.lookups.call_count == 0
    (body,) = bedrock.converse_bodies()
    assert _thinking_type(body) == ("adaptive" if "reasoning_effort" in params else None)


@pytest.mark.parametrize("route", ["converse/", ""], ids=["converse_route", "bare_arn"])
@pytest.mark.parametrize(
    "thinking",
    [{"type": "adaptive"}, {"type": "enabled", "budget_tokens": 2048}],
    ids=["adaptive", "enabled_2048"],
)
def test_anthropic_messages_on_a_profile_arn_sends_the_body_of_the_model_it_fronts(
    router: respx.MockRouter, route: str, thinking: Mapping[str, object]
) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    async def send(model: str) -> None:
        await litellm.anthropic_messages(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=4096,
            thinking=thinking,
            aws_region_name=PROFILE_REGION,
            litellm_router=litellm.Router(),
            **STATIC_KEYS,
        )

    asyncio.run(send(f"bedrock/{route}{HAIKU_PROFILE_ARN}"))
    asyncio.run(send(f"bedrock/converse/{HAIKU_5_5}"))

    through_profile, through_model = bedrock.converse_bodies()
    assert through_profile == through_model
    assert _thinking_type(through_profile) == "adaptive"
    assert bedrock.lookups.call_count == 1


def test_responses_api_on_a_profile_arn_sends_the_body_of_the_model_it_fronts(router: respx.MockRouter) -> None:
    bedrock: Final = _bedrock(router, _control_plane())

    for model in (f"bedrock/converse/{HAIKU_PROFILE_ARN}", f"bedrock/converse/{HAIKU_5_5}"):
        litellm.responses(
            model=model,
            input="hi",
            reasoning={"effort": "high"},
            max_output_tokens=4096,
            aws_region_name=PROFILE_REGION,
            **STATIC_KEYS,
        )

    through_profile, through_model = bedrock.converse_bodies()
    assert through_profile == through_model
    assert _thinking_type(through_profile) == "adaptive"
    assert bedrock.lookups.call_count == 1
