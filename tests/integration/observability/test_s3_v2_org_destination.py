import hashlib
import itertools
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, quote

import psycopg
import pytest
from _s3_v2_support import BUCKET, PREFIX, s3_config, surface_reply
from integration._support.client import (
    Gateway,
    JsonValue,
    Scenario,
    eventually,
    gateway_from_environment,
    object_value,
)
from integration._support.database import read_rows, write_rows
from integration._support.mcp import INITIALIZE, McpCaller, echo_tool, register_mcp, scripted_peer
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from psycopg.types.json import Jsonb

UPSTREAM_FAILURE: Final = "upstream-failure"
UPSTREAM_ABORT: Final = "upstream-abort"
USE_A_TOOL: Final = "use-a-tool"
MEET_THE_OTHERS: Final = "meet-the-others"
ANSWER_WITH: Final = "answer-with-"
CALLERS_WHO_MEET: Final = threading.Barrier(3, timeout=60)
UNREACHABLE_BUCKET: Final = "unreachable-bucket"
PROXY_KMS_KEY: Final = "arn:aws:kms:us-east-1:123456789012:key/proxy-wide"
ORG_ROLE: Final = "arn:aws:iam::123456789012:role/org-logs"
SHORT_LIVED_ROLE: Final = "arn:aws:iam::123456789012:role/short-lived"
DENIED_ROLE: Final = "arn:aws:iam::123456789012:role/denied"
ASSUMED_KEY_PREFIX: Final = "EXAMPLE-ASSUMED-"
DESTINATION_CACHE_SECONDS: Final = 3
FAL_MODEL: Final = "tripo3d/h3.1/text-to-3d"
FAL_JOBS: Final = "/tripo3d/h3.1/requests"
STILL_RUNNING: Final = "still-running"
LONGER_THAN_THE_TESTS_SECONDS: Final = "3600"


@dataclass(frozen=True, slots=True)
class StoredLog:
    path: str
    authorization: str
    encryption: tuple[str | None, str | None]
    payload: Mapping[str, JsonValue]


@dataclass(slots=True)
class BucketSink:
    """Keeps every accepted PUT and serves it back, and answers 403 for ``UNREACHABLE_BUCKET``.

    ``PROXY_KMS_KEY`` only works for the proxy-wide bucket, as S3 refuses a key from another region."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    stored: list[StoredLog] = field(default_factory=list)  # mutable-ok: appended under lock
    refused: list[str] = field(default_factory=list)  # mutable-ok: appended under lock
    reads: list[str] = field(default_factory=list)  # mutable-ok: appended under lock

    def respond(self, request: Request) -> Reply:
        path: Final = request.target.lstrip("/")
        if request.method == "GET":
            with self.lock:
                self.reads.append(path)
                found: Final = next((log for log in self.stored if log.path == path), None)
            return Reply(status=404) if found is None else Reply(body=json.dumps(found.payload).encode())
        headers: Final = {name.lower(): value for name, value in request.headers.items()}
        kms_key: Final = headers.get("x-amz-server-side-encryption-aws-kms-key-id")
        with self.lock:
            if path.startswith(f"{UNREACHABLE_BUCKET}/"):
                self.refused.append(request.body.decode())
                return Reply(
                    status=403, body=b"<Error><Code>AccessDenied</Code></Error>", content_type="application/xml"
                )
            if kms_key is not None and not path.startswith(f"{BUCKET}/"):
                self.refused.append(request.body.decode())
                return Reply(
                    status=400,
                    body=b"<Error><Code>KMS.NotFoundException</Code></Error>",
                    content_type="application/xml",
                )
            encryption: Final = (headers.get("x-amz-server-side-encryption"), kms_key)
            self.stored.extend(
                StoredLog(path, headers["authorization"], encryption, object_value(json.loads(line)))
                for line in request.body.splitlines()
            )
        return Reply()

    def logs_of(self, marker: str) -> tuple[StoredLog, ...]:
        with self.lock:
            return tuple(log for log in self.stored if marker in json.dumps(log.payload))

    def logs_in(self, bucket: str) -> tuple[StoredLog, ...]:
        with self.lock:
            return tuple(log for log in self.stored if log.path.startswith(f"{bucket}/"))

    def buckets_of(self, marker: str) -> tuple[str, ...]:
        return tuple(log.path.split("/", 1)[0] for log in self.logs_of(marker))

    def refused_with(self, marker: str) -> bool:
        with self.lock:
            return any(marker in body for body in self.refused)


@dataclass(slots=True)
class RoleSts:
    """Assumes every role except ``DENIED_ROLE`` with new keys each time, and keeps each request's form."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    forms: list[Mapping[str, list[str]]] = field(default_factory=list)  # mutable-ok: appended under lock

    def respond(self, request: Request) -> Reply:
        form: Final = parse_qs(request.body.decode())
        with self.lock:
            self.forms.append(form)
            key_id: Final = f"{ASSUMED_KEY_PREFIX}{len(self.forms)}"
        if form["RoleArn"] == [DENIED_ROLE]:
            return Reply(
                status=403,
                body=b"<ErrorResponse><Error><Code>AccessDenied</Code></Error></ErrorResponse>",
                content_type="text/xml",
            )
        lifetime: Final = timedelta(seconds=2) if form["RoleArn"] == [SHORT_LIVED_ROLE] else timedelta(hours=1)
        expiration: Final = (datetime.now(timezone.utc) + lifetime).strftime("%Y-%m-%dT%H:%M:%SZ")
        return Reply(
            body=(
                '<AssumeRoleResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><AssumeRoleResult><Credentials>'
                f"<AccessKeyId>{key_id}</AccessKeyId><SecretAccessKey>assumed</SecretAccessKey>"
                f"<SessionToken>assumed</SessionToken><Expiration>{expiration}</Expiration></Credentials>"
                f"<AssumedRoleUser><Arn>{ORG_ROLE}</Arn><AssumedRoleId>AROA:org</AssumedRoleId></AssumedRoleUser>"
                "</AssumeRoleResult></AssumeRoleResponse>"
            ).encode(),
            content_type="text/xml",
        )

    def sessions_of(self, role: str) -> tuple[str, ...]:
        with self.lock:
            return tuple(form["RoleSessionName"][0] for form in self.forms if form["RoleArn"] == [role])


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: BucketSink
    sts: RoleSts
    provider: Wire
    config: Path

    @property
    def provider_url(self) -> str:
        return self.provider.url

    def asked_with(self, marker: str) -> str:
        """The body of the one request with ``marker`` that reached the provider."""
        (body,) = (sent.body.decode() for sent in self.provider.drain() if marker.encode() in sent.body)
        return body

    def lands_only_in(self, bucket: str, marker: str) -> StoredLog:
        landed: Final = eventually(lambda: self.sink.logs_of(marker), bool, seconds=60)
        assert [log.path.split("/", 1)[0] for log in landed] == [bucket], landed
        return landed[0]


def _tool_call(name: JsonValue, text: str, *, stream: bool) -> Reply:
    """A chat completion that asks for one call of ``name``, with ``text`` as its argument."""
    call: Final = {
        "index": 0,
        "id": f"call-{uuid.uuid4().hex}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps({"question": text})},
    }
    choice: Final = {"index": 0, "finish_reason": "tool_calls"}
    message: Final = {"role": "assistant", "content": None, "tool_calls": [call]}
    answer: Final = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": 1, "model": "gpt-4o-mini"}
    if not stream:
        whole: Final = {**answer, "object": "chat.completion", "choices": [{**choice, "message": message}]}
        return Reply(body=json.dumps(whole).encode())
    chunk: Final = {**answer, "object": "chat.completion.chunk", "choices": [{**choice, "delta": message}]}
    return Reply(
        content_type="text/event-stream", chunks=(f"data: {json.dumps(chunk)}\n\n".encode(), b"data: [DONE]\n\n")
    )


def _answer(text: str) -> Reply:
    """A chat completion that says ``text`` and, unlike ``surface_reply``, does not repeat the prompt in its id."""
    choice: Final = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
    answer: Final = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": 1, "model": "gpt-4o-mini"}
    usage: Final = {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
    return Reply(
        body=json.dumps({**answer, "object": "chat.completion", "choices": [choice], "usage": usage}).encode()
    )


def _provider(request: Request) -> Reply:
    if UPSTREAM_FAILURE.encode() in request.body:
        return Reply(status=503, body=b'{"error": {"message": "synthetic upstream failure"}}')
    body: Final = object_value(json.loads(request.body))
    messages: Final = body["messages"]
    assert isinstance(messages, list), body
    tools: Final = body.get("tools")
    if isinstance(tools, list) and USE_A_TOOL.encode() in request.body and b'"tool_call_id"' not in request.body:
        function: Final = object_value(object_value(tools[0])["function"])
        return _tool_call(function["name"], request.body.decode(), stream=body.get("stream") is True)
    if tools is None and MEET_THE_OTHERS.encode() in request.body:
        _ = CALLERS_WHO_MEET.wait()
    asked_for: Final = re.search(rf"{ANSWER_WITH}\w+", request.body.decode())
    if asked_for is not None:
        return _answer(asked_for.group())
    reply: Final = surface_reply(replace(request, body=json.dumps({**body, "messages": messages[-1:]}).encode()))
    return replace(reply, abort_after=1) if UPSTREAM_ABORT.encode() in request.body else reply


def _fal(request: Request) -> Reply:
    """A job queue where every job is named by its prompt, and a ``STILL_RUNNING`` one never says it has finished."""
    if request.method == "POST":
        job: Final = object_value(json.loads(request.body))["prompt"]
        return Reply(body=json.dumps({"request_id": job, "status": "IN_QUEUE"}).encode())
    if request.target.endswith("/status"):
        status: Final = "IN_PROGRESS" if STILL_RUNNING in request.target else "COMPLETED"
        return Reply(body=json.dumps({"status": status}).encode())
    return Reply(
        body=json.dumps({"model_mesh": {"url": "https://fal.media/model.glb"}}).encode(),
        headers={"x-fal-billable-units": "10"},
    )


def _background(request: Request) -> Reply:
    """A provider of ``/v1/responses`` and Gemini interactions that run in the background and finish by the first read.

    Each one is named by its input and says that name in its answer."""
    asked: Final = object_value(json.loads(request.body)).get("input") if request.method == "POST" else None
    name: Final = str(asked) if asked is not None else request.target.split("?", 1)[0].rsplit("/", 1)[1]
    if request.method == "DELETE":
        return Reply(body=json.dumps({"id": name, "object": "response", "deleted": True}).encode())
    done: Final = asked is None
    if "/interactions" in request.target:
        steps: Final = [{"type": "content", "content": {"type": "text", "text": name}}]
        usage: Final = {"total_input_tokens": 1000, "total_output_tokens": 500, "total_tokens": 1500}
        interaction: Final = {"id": name, "object": "interaction", "model": "gemini-2.5-flash"}
        finished: Final = {"status": "completed", "steps": steps, "usage": usage}
        return Reply(body=json.dumps({**interaction, **(finished if done else {"status": "in_progress"})}).encode())
    message: Final = {"id": f"msg_{name}", "type": "message", "status": "completed", "role": "assistant"}
    response: Final = {
        "id": name,
        "object": "response",
        "created_at": 1,
        "background": True,
        "model": "gpt-4o-mini",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "status": "completed" if done else "queued",
        "output": [{**message, "content": [{"type": "output_text", "text": name, "annotations": []}]}] if done else [],
        "usage": {"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500} if done else None,
    }
    return Reply(body=json.dumps(response).encode())


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("org-s3")
    sink: Final = BucketSink()
    sts: Final = RoleSts()
    with (
        gateway_from_environment() as shared,
        wire_server(_provider) as provider,
        wire_server(_fal) as fal,
        wire_server(sink.respond) as store,
        wire_server(sts.respond) as sts_server,
    ):
        config: Final = s3_config(
            directory,
            store.url,
            {"s3_aws_sts_endpoint": sts_server.url, "s3_sse_kms_key_id": PROXY_KMS_KEY},
            {"cold_storage_custom_logger": "s3_v2"},
            {"user_api_key_cache_ttl": DESTINATION_CACHE_SECONDS},
        )
        environment: Final = {
            "DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "1",
            "S3_TEST_PREFIX": "resolved-prefix",
            "FAL_AI_QUEUE_API_BASE": fal.url,
            "FAL_AI_API_KEY": "synthetic-fal-key",
            "BACKGROUND_INTERACTION_COST_POLL_INITIAL_INTERVAL_SECONDS": LONGER_THAN_THE_TESTS_SECONDS,
        }
        with owned_proxy(shared, directory, environment, config=config) as proxy:
            yield Rig(proxy=proxy, sink=sink, sts=sts, provider=provider, config=config)


def _s3_entry(bucket: str, callback_type: str = "success_and_failure", **callback_vars: str) -> dict[str, JsonValue]:
    return {
        "callback_name": "s3_v2",
        "callback_type": callback_type,
        "callback_vars": {"s3_bucket_name": bucket, "s3_region_name": "us-east-1", **callback_vars},
    }


def _chat(rig: Rig, model: str, key: str, marker: str, *, stream: bool = False, **extra: JsonValue) -> tuple[int, str]:
    response: Final = rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": marker}],
            "stream": stream,
            "cache": {"no-cache": True},
            **extra,
        },
        key=key,
    )
    return response.status_code, response.text


@dataclass(frozen=True, slots=True)
class Turn:
    response_id: str
    row_id: str


def _turn(
    rig: Rig,
    model: str,
    key: str | None,
    text: str,
    *,
    previous: str | None = None,
    stream: bool = False,
    **extra: JsonValue,
) -> Turn:
    """One ``/v1/responses`` turn, returned once its spend log row exists."""

    def rows() -> tuple[str, ...]:
        found: Final = rig.proxy.rows(
            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE model_group = %s AND call_type = %s ORDER BY "startTime"',
            (model, "aresponses"),
        )
        return tuple(str(row["request_id"]) for row in found)

    turns_before: Final = len(rows())
    response: Final = rig.proxy.request(
        "POST",
        "/v1/responses",
        {"model": model, "input": text, "stream": stream, "previous_response_id": previous, **extra},
        key=key,
    )
    assert response.status_code == 200, response.text
    logged: Final = eventually(rows, lambda found: len(found) > turns_before, seconds=70)
    events: Final = tuple(line for line in response.text.splitlines() if line.startswith("data: {"))
    answer: Final = json.loads(events[-1].removeprefix("data: "))["response"] if stream else response.json()
    return Turn(answer["id"], logged[-1])


def _logs_page(rig: Rig, row_id: str, key: str | None = None) -> tuple[int, str]:
    since: Final = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    response: Final = rig.proxy.request(
        "GET", f"/spend/logs/ui/{quote(row_id, safe='')}", params={"start_date": since}, key=key
    )
    return response.status_code, response.text


def _logged_prompt(rig: Rig, turn: Turn) -> str:
    status, shown = _logs_page(rig, turn.row_id)
    assert status == 200, shown
    return str(json.loads(shown)["messages"])


def _chat_model(rig: Rig, scenario: Scenario) -> str:
    """A model whose ``/v1/responses`` chats are continued by the proxy, from its own logs."""
    return scenario.model(
        api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key", use_chat_completions_api=True
    )


def _marker() -> str:
    return "orgs3" + uuid.uuid4().hex


@pytest.mark.parametrize("stream", (False, True), ids=("unary", "stream"))
def test_each_organization_logs_only_to_its_own_bucket(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        orgs: Final = {
            bucket: scenario.organization(models=[model], metadata={"logging": [_s3_entry(bucket)]})
            for bucket in ("org-a-bucket", "org-b-bucket")
        }
        team: Final = scenario.team(organization_id=orgs["org-b-bucket"], models=[model])
        keys: Final = {
            "org-a-bucket": scenario.key(organization_id=orgs["org-a-bucket"], models=[model]),
            "org-b-bucket": scenario.key(team_id=team, models=[model]),
            BUCKET: scenario.key(models=[model]),
        }
        for bucket, key in keys.items():
            status, text = _chat(rig, model, key, f"{marker}-{bucket}", stream=stream)
            assert status == 200, text
        for bucket in keys:
            _ = rig.lands_only_in(bucket, f"{marker}-{bucket}")


@pytest.mark.parametrize("callback_type", ("success", "failure", "success_and_failure"))
def test_an_organizations_bucket_gets_every_event_the_proxy_wide_one_would(rig: Rig, callback_type: str) -> None:
    marker: Final = _marker()
    bucket: Final = f"org-{callback_type.replace('_', '-')}-bucket"
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(
            api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key", num_retries=0
        )
        org: Final = scenario.organization(models=[model], metadata={"logging": [_s3_entry(bucket, callback_type)]})
        key: Final = scenario.key(organization_id=org, models=[model])
        assert _chat(rig, model, key, f"{marker}-answered")[0] == 200
        assert _chat(rig, model, key, f"{marker}-failed {UPSTREAM_FAILURE}")[0] == 503
        assert _chat(rig, model, key, f"{marker}-stream-failed {UPSTREAM_FAILURE}", stream=True)[0] == 503
        _ = _chat(rig, model, key, f"{marker}-stream-aborted {UPSTREAM_ABORT}", stream=True)
        assert _chat(rig, "a-model-this-key-cannot-call", key, f"{marker}-refused")[0] in {401, 403}
        for event in ("answered", "failed", "stream-failed", "stream-aborted", "refused"):
            _ = rig.lands_only_in(bucket, f"{marker}-{event}")


def test_the_proxys_kms_key_encrypts_only_the_proxy_wide_bucket(rig: Rig) -> None:
    marker: Final = _marker()
    entry: Final = _s3_entry("org-other-region-bucket", s3_region_name="eu-west-1")
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model], metadata={"logging": [entry]})
        assert _chat(rig, model, scenario.key(organization_id=org, models=[model]), f"{marker}-org")[0] == 200
        assert _chat(rig, model, scenario.key(models=[model]), f"{marker}-shared")[0] == 200
        assert rig.lands_only_in(BUCKET, f"{marker}-shared").encryption == ("aws:kms", PROXY_KMS_KEY)
        assert rig.lands_only_in("org-other-region-bucket", f"{marker}-org").encryption == (None, None)


def test_an_organizations_role_is_assumed_to_write_its_logs(rig: Rig) -> None:
    marker: Final = _marker()
    entry: Final = _s3_entry("org-role-bucket", s3_aws_role_name=ORG_ROLE, s3_aws_session_name="org-session")
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model], metadata={"logging": [entry]})
        assert _chat(rig, model, scenario.key(organization_id=org, models=[model]), marker)[0] == 200
        log: Final = rig.lands_only_in("org-role-bucket", marker)
        assert f"Credential={ASSUMED_KEY_PREFIX}" in log.authorization, log.authorization
        assert rig.sts.sessions_of(ORG_ROLE)[0] == "org-session"


def test_an_organizations_role_credentials_are_renewed(rig: Rig) -> None:
    entry: Final = _s3_entry("org-role-bucket", s3_aws_role_name=SHORT_LIVED_ROLE)
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model], metadata={"logging": [entry]})
        key: Final = scenario.key(organization_id=org, models=[model])

        def signing_key_of_a_new_log() -> str:
            marker: Final = _marker()
            assert _chat(rig, model, key, marker)[0] == 200
            authorization: Final = rig.lands_only_in("org-role-bucket", marker).authorization
            return authorization.split("Credential=", 1)[1].split("/", 1)[0]

        first: Final = signing_key_of_a_new_log()
        _ = eventually(signing_key_of_a_new_log, lambda key_id: key_id != first, seconds=60)


@pytest.mark.parametrize("unreachable", ("bucket", "role"))
def test_a_request_succeeds_when_its_organizations_log_cannot_be_written(rig: Rig, unreachable: str) -> None:
    marker: Final = _marker()
    entry: Final = {
        "bucket": _s3_entry(UNREACHABLE_BUCKET),
        "role": _s3_entry("org-denied-bucket", s3_aws_role_name=DENIED_ROLE),
    }[unreachable]
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model], metadata={"logging": [entry]})
        key: Final = scenario.key(organization_id=org, models=[model])
        control: Final = scenario.key(models=[model])
        status, text = _chat(rig, model, key, f"{marker}-org")
        assert status == 200, text
        eventually(
            lambda: rig.sink.refused_with(f"{marker}-org") or bool(rig.sts.sessions_of(DENIED_ROLE)), bool, seconds=60
        )
        assert _chat(rig, model, control, f"{marker}-control")[0] == 200
        _ = rig.lands_only_in(BUCKET, f"{marker}-control")
        assert rig.sink.buckets_of(f"{marker}-org") == ()


def test_changing_and_removing_a_destination_reaches_a_running_proxy(rig: Rig) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        metadata: Final[dict[str, JsonValue]] = {"cost_center": "cc-1"}
        org: Final = scenario.organization(
            models=[model], metadata={**metadata, "logging": [_s3_entry("org-first-bucket")]}
        )
        key: Final = scenario.key(organization_id=org, models=[model])

        def next_bucket(label: str) -> Callable[[], str]:
            def send() -> str:
                identity: Final = f"{marker}-{label}-{uuid.uuid4().hex}"
                status, text = _chat(rig, model, key, identity)
                assert status == 200, text
                landed: Final = eventually(lambda: rig.sink.buckets_of(identity), bool, seconds=60)
                assert len(landed) == 1, landed
                return landed[0]

            return send

        def update(logging: list[JsonValue]) -> None:
            response: Final = rig.proxy.request(
                "PATCH",
                "/organization/update",
                {"organization_id": org, "metadata": {**metadata, "logging": logging}},
            )
            assert response.status_code == 200, response.text

        assert next_bucket("first")() == "org-first-bucket"
        update([_s3_entry("org-second-bucket")])
        eventually(next_bucket("second"), lambda bucket: bucket == "org-second-bucket", seconds=60)
        update([])
        eventually(next_bucket("removed"), lambda bucket: bucket == BUCKET, seconds=60)
        stored: Final = object_value(rig.proxy.get("/organization/info", {"organization_id": org})["metadata"])
        assert stored["cost_center"] == "cc-1", stored


@pytest.mark.parametrize("stream", (False, True), ids=("unary", "stream"))
def test_a_chat_and_the_logs_page_read_the_organizations_own_bucket(rig: Rig, stream: bool) -> None:
    marker: Final = _marker()
    entry: Final = _s3_entry("org-history-bucket", s3_path="org-history")
    with rig.proxy.scenario() as scenario:
        model: Final = _chat_model(rig, scenario)
        org: Final = scenario.organization(models=[model], metadata={"logging": [entry]})
        key: Final = scenario.key(team_id=scenario.team(organization_id=org, models=[model]), models=[model])
        first: Final = _turn(rig, model, key, f"{marker}-first", stream=stream)
        log: Final = rig.lands_only_in("org-history-bucket", f"{marker}-first")
        assert log.path.startswith("org-history-bucket/org-history/"), log.path
        _ = _turn(rig, model, key, f"{marker}-second", previous=first.response_id, stream=stream)
        assert f"{marker}-first" in rig.asked_with(f"{marker}-second")
        assert f"{marker}-first" in _logged_prompt(rig, first)
        assert json.loads(_logs_page(rig, first.row_id)[1])["response"]


@pytest.mark.parametrize(
    "logging", ([], [_s3_entry("os.environ/S3_TEST_PREFIX")]), ids=("no destination yet", "unusable value")
)
def test_a_chat_goes_on_when_its_organization_gets_a_destination(rig: Rig, logging: list[JsonValue]) -> None:
    marker: Final = _marker()
    entry: Final = _s3_entry("org-later-bucket", s3_path="org-later")
    with rig.proxy.scenario() as scenario:
        model: Final = _chat_model(rig, scenario)
        org: Final = scenario.organization(models=[model])
        write_rows(
            'UPDATE "LiteLLM_OrganizationTable" SET metadata = %s::jsonb WHERE organization_id = %s',
            (json.dumps({"logging": logging}), org),
            database_url=rig.proxy.database_url,
        )
        key: Final = scenario.key(organization_id=org, models=[model])
        first: Final = _turn(rig, model, key, f"{marker}-first")
        _ = rig.lands_only_in(BUCKET, f"{marker}-first")
        second: Final = _turn(rig, model, key, f"{marker}-second", previous=first.response_id)
        assert f"{marker}-first" in rig.asked_with(f"{marker}-second")
        saved: Final = rig.proxy.request(
            "PATCH", "/organization/update", {"organization_id": org, "metadata": {"logging": [entry]}}
        )
        assert saved.status_code == 200, saved.text

        def next_bucket() -> str:
            identity: Final = _marker()
            assert _chat(rig, model, key, identity)[0] == 200
            return eventually(lambda: rig.sink.buckets_of(identity), bool, seconds=60)[0]

        _ = eventually(next_bucket, lambda bucket: bucket == "org-later-bucket", seconds=60)
        third: Final = _turn(rig, model, key, f"{marker}-third", previous=second.response_id)
        _ = rig.lands_only_in("org-later-bucket", f"{marker}-third")
        _ = eventually(lambda: _logged_prompt(rig, third), lambda shown: f"{marker}-third" in shown, seconds=30)
        assert f"{marker}-first" in _logged_prompt(rig, first)
        _ = _turn(rig, model, key, f"{marker}-fourth", previous=third.response_id)
        asked: Final = rig.asked_with(f"{marker}-fourth")
        assert all(f"{marker}-{turn}" in asked for turn in ("first", "second", "third")), asked


def test_a_stored_log_is_read_for_its_own_organization_whoever_asks(rig: Rig) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        model: Final = _chat_model(rig, scenario)
        owner, other = (
            scenario.organization(models=[model], metadata={"logging": [_s3_entry(bucket)]})
            for bucket in ("org-owner-bucket", "org-other-bucket")
        )
        key: Final = scenario.key(organization_id=owner, models=[model])
        outsider: Final = scenario.key(
            organization_id=other, user_id=scenario.org_member(other, "internal_user"), models=[model]
        )
        first: Final = _turn(rig, model, key, f"{marker}-first")
        path: Final = rig.lands_only_in("org-owner-bucket", f"{marker}-first").path
        refused: Final = rig.proxy.request(
            "POST",
            "/v1/responses",
            {"model": model, "input": marker, "previous_response_id": first.response_id},
            key=outsider,
        )
        assert refused.status_code == 403, refused.text
        assert _logs_page(rig, first.row_id, outsider)[0] == 403
        assert path not in rig.sink.reads
        _ = _turn(
            rig,
            model,
            None,
            f"{marker}-second",
            previous=first.response_id,
            organization_id=other,
            litellm_trusted_callback_vars={"s3_bucket_name": "org-other-bucket"},
            metadata={"user_api_key_org_id": other, "logging": [_s3_entry("org-other-bucket")]},
        )
        assert f"{marker}-first" in rig.asked_with(f"{marker}-second")
        object_key: Final = path.split("/", 1)[1]
        assert {read.split("/", 1)[0] for read in rig.sink.reads if read.endswith(object_key)} == {"org-owner-bucket"}


@pytest.mark.parametrize(
    "stored",
    (
        {
            "callback_settings": {
                "success_callback": ["s3_v2"],
                "failure_callback": [],
                "callback_vars": {"s3_bucket_name": "team-bucket", "s3_path": "os.environ/S3_TEST_PREFIX"},
            }
        },
        {"logging": [_s3_entry("team-bucket")]},
    ),
    ids=("callback_settings", "logging"),
)
def test_s3_destination_fields_are_only_read_from_an_organization_entry(
    rig: Rig, stored: Mapping[str, JsonValue]
) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model])
        team: Final = scenario.team(organization_id=org, models=[model])
        write_rows(
            'UPDATE "LiteLLM_TeamTable" SET metadata = metadata || %s::jsonb WHERE team_id = %s',
            (json.dumps(stored), team),
            database_url=rig.proxy.database_url,
        )
        key: Final = scenario.key(team_id=team, models=[model])
        status, text = _chat(
            rig,
            model,
            key,
            marker,
            callback_vars={"s3_bucket_name": "caller-bucket"},
            litellm_trusted_callback_vars={"s3_bucket_name": "caller-bucket"},
            metadata={"logging": [_s3_entry("caller-bucket")]},
        )
        assert status == 200, text
        log: Final = rig.lands_only_in(BUCKET, marker)
        assert log.path.startswith(f"{BUCKET}/{PREFIX}/"), log.path


def test_team_and_key_writes_refuse_s3_destination_fields(rig: Rig) -> None:
    entry: Final = _s3_entry("team-bucket")
    settings: Final[dict[str, JsonValue]] = {
        "success_callback": ["s3_v2"],
        "callback_vars": {"s3_bucket_name": "team-bucket"},
    }
    with rig.proxy.scenario() as scenario:
        org: Final = scenario.organization()
        team: Final = scenario.team(organization_id=org)
        key: Final = scenario.key(organization_id=org)
        refused: Final = (
            ("/team/new", {"metadata": {"logging": [entry]}}),
            ("/team/new", {"metadata": {"callback_settings": settings}}),
            ("/team/new", {"metadata": {"callback_settings": {"callback_vars": {"s3_path": "logs"}}}}),
            ("/team/update", {"team_id": team, "metadata": {"logging": [entry]}}),
            ("/team/update", {"team_id": team, "metadata": {"callback_settings": settings}}),
            (f"/team/{team}/callback", entry),
            ("/key/generate", {"metadata": {"logging": [entry]}}),
            ("/key/update", {"key": key, "metadata": {"logging": [entry]}}),
        )
        statuses: Final = {
            f"{path} {sorted(body.get('metadata') or body)}": rig.proxy.request("POST", path, body).status_code
            for path, body in refused
        }
        assert set(statuses.values()) <= {400, 422}, statuses


def test_a_team_or_key_that_already_has_s3_destination_fields_can_still_be_edited(rig: Rig) -> None:
    def fields(bucket: str) -> dict[str, JsonValue]:
        settings: Final[JsonValue] = {"success_callback": ["s3_v2"], "callback_vars": {"s3_bucket_name": bucket}}
        return {"logging": [_s3_entry(bucket)], "callback_settings": settings}

    langfuse: Final[JsonValue] = {
        "callback_name": "langfuse",
        "callback_type": "success",
        "callback_vars": {"langfuse_host": "http://127.0.0.1:1"},
    }
    with rig.proxy.scenario() as scenario:
        team: Final = scenario.team()
        key: Final = scenario.key()
        stored: Final = json.dumps({"cost_center": "cc-1", **fields("own-bucket")})
        write_rows(
            'UPDATE "LiteLLM_TeamTable" SET metadata = %s::jsonb WHERE team_id = %s',
            (stored, team),
            database_url=rig.proxy.database_url,
        )
        write_rows(
            'UPDATE "LiteLLM_VerificationToken" SET metadata = %s::jsonb WHERE token = %s',
            (stored, hashlib.sha256(key.encode()).hexdigest()),
            database_url=rig.proxy.database_url,
        )
        for path, target, read in (
            ("/team/update", {"team_id": team}, lambda: rig.proxy.get("/team/info", {"team_id": team})["team_info"]),
            ("/key/update", {"key": key}, lambda: rig.proxy.get("/key/info", {"key": key})["info"]),
        ):
            shown: Final = object_value(object_value(read())["metadata"])
            edited: Final = rig.proxy.request("POST", path, {**target, "metadata": {**shown, "cost_center": "cc-2"}})
            assert edited.status_code == 200, edited.text
            saved: Final = object_value(object_value(read())["metadata"])
            assert saved == {**shown, "cost_center": "cc-2"}, saved
            joined: Final = rig.proxy.request(
                "POST", path, {**target, "metadata": {**saved, "logging": [langfuse, _s3_entry("own-bucket")]}}
            )
            assert joined.status_code == 200, joined.text
            moved: Final = rig.proxy.request("POST", path, {**target, "metadata": {**saved, **fields("other-bucket")}})
            assert moved.status_code == 400, moved.text


def test_an_organization_entry_is_checked_when_it_is_saved(rig: Rig) -> None:
    entry: Final = _s3_entry("org-bucket")
    with rig.proxy.scenario() as scenario:
        org: Final = scenario.organization(metadata={"logging": [entry]})
        refused: Final[tuple[list[JsonValue], ...]] = (
            [{**entry, "callback_vars": {"s3_region_name": "us-east-1"}}],
            [{**entry, "callback_vars": {"s3_bucket_name": "org-bucket", "s3_path": "os.environ/S3_TEST_PREFIX"}}],
            [{**entry, "callback_vars": {"s3_bucket_name": "org-bucket", "s3_endpoint_url": "http://127.0.0.1:1"}}],
            [{**entry, "callback_name": "langfuse"}],
            [entry, _s3_entry("another-bucket")],
        )
        for logging in refused:
            metadata: Final[dict[str, JsonValue]] = {"logging": logging}  # rebind-ok: one body per loop pass
            statuses: Final = (  # rebind-ok: one set of answers per loop pass
                rig.proxy.request("POST", "/organization/new", {"organization_alias": _marker(), "metadata": metadata}),
                rig.proxy.request("PATCH", "/organization/update", {"organization_id": org, "metadata": metadata}),
                rig.proxy.request("PATCH", f"/v2/organization/{org}", {"metadata": metadata}),
            )
            assert [response.status_code for response in statuses] == [400, 400, 422], (logging, statuses)
        stored: Final = object_value(rig.proxy.get("/organization/info", {"organization_id": org})["metadata"])
        assert stored["logging"] == [entry], stored


def test_an_organizations_own_data_under_logging_stays_saveable_and_is_not_a_destination(rig: Rig) -> None:
    marker: Final = _marker()
    own: Final[dict[str, JsonValue]] = {"level": "debug", "owner": "platform"}
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model])
        write_rows(
            'UPDATE "LiteLLM_OrganizationTable" SET metadata = %s::jsonb WHERE organization_id = %s',
            (json.dumps({"cost_center": "cc-0", "logging": own}), org),
            database_url=rig.proxy.database_url,
        )
        for cost_center, path, body in (
            ("cc-1", "/organization/update", {"organization_id": org}),
            ("cc-2", f"/v2/organization/{org}", {}),
        ):
            metadata: Final = {"cost_center": cost_center, "logging": own}
            response: Final = rig.proxy.request("PATCH", path, {**body, "metadata": metadata})
            assert response.status_code == 200, response.text
            assert rig.proxy.get("/organization/info", {"organization_id": org})["metadata"] == metadata
        assert _chat(rig, model, scenario.key(organization_id=org, models=[model]), marker)[0] == 200
        _ = rig.lands_only_in(BUCKET, marker)


def _save_metadata(
    rig: Rig, route: str, org: str, metadata: dict[str, JsonValue], key: str | None = None
) -> tuple[int, str]:
    replaces: Final = route != "/organization/update"
    response: Final = rig.proxy.request(
        "PATCH",
        f"/v2/organization/{org}" if replaces else route,
        {"metadata": metadata} if replaces else {"organization_id": org, "metadata": metadata},
        key=key,
    )
    return response.status_code, response.text


@pytest.mark.parametrize("route", ("/organization/update", "/v2/organization/*"))
def test_only_a_proxy_admin_changes_an_organizations_destination(rig: Rig, route: str) -> None:
    first: Final = _s3_entry("org-bucket")
    second: Final = _s3_entry("another-bucket")
    with rig.proxy.scenario() as scenario:
        org: Final = scenario.organization()
        org_admin: Final = scenario.key(
            user_id=scenario.org_member(org, "org_admin"), allowed_routes=[route, "/organization/new"]
        )

        def save(metadata: dict[str, JsonValue], key: str | None = None) -> tuple[int, str]:
            return _save_metadata(rig, route, org, metadata, key)

        def stored() -> JsonValue:
            return rig.proxy.get("/organization/info", {"organization_id": org})["metadata"]

        def only_a_proxy_admin_saves(metadata: dict[str, JsonValue]) -> None:
            before: Final = stored()
            status, answer = save(metadata, key=org_admin)
            assert (status, "Only a proxy admin" in answer) == (403, True), answer
            assert stored() == before
            assert save(metadata)[0] == 200
            assert stored() == metadata

        only_a_proxy_admin_saves({"cost_center": "cc-1", "logging": [first]})
        assert save({"cost_center": "cc-2", "logging": [first]}, key=org_admin)[0] == 200
        assert stored() == {"cost_center": "cc-2", "logging": [first]}
        only_a_proxy_admin_saves({"cost_center": "cc-2", "logging": [second]})
        only_a_proxy_admin_saves({"cost_center": "cc-2", "logging": []})
        assert save({"cost_center": "cc-3", "logging": []}, key=org_admin)[0] == 200
        assert stored() == {"cost_center": "cc-3", "logging": []}

        another: Final[dict[str, JsonValue]] = {"organization_alias": _marker(), "metadata": {"logging": [first]}}
        created: Final = rig.proxy.request("POST", "/organization/new", another, key=org_admin)
        assert (created.status_code, "Only proxy admins can create" in created.text) == (401, True), created.text


@pytest.mark.parametrize("route", ("/organization/update", "/v2/organization/*"))
@pytest.mark.parametrize("buckets", (("another-bucket",), ()), ids=("changed", "removed"))
def test_an_org_admins_save_does_not_undo_a_destination_change_made_meanwhile(
    rig: Rig, route: str, buckets: tuple[str, ...]
) -> None:
    first: Final = _s3_entry("org-bucket")
    meanwhile: Final[dict[str, JsonValue]] = {"logging": [_s3_entry(bucket) for bucket in buckets]}
    with rig.proxy.scenario() as scenario:
        org: Final = scenario.organization(metadata={"cost_center": "cc-1", "logging": [first]})
        org_admin: Final = scenario.key(user_id=scenario.org_member(org, "org_admin"), allowed_routes=[route])
        with ThreadPoolExecutor(max_workers=1) as saver:
            with psycopg.connect(rig.proxy.database_url or os.environ["DATABASE_URL"]) as uncommitted:
                (holder,) = uncommitted.execute(
                    'UPDATE "LiteLLM_OrganizationTable" SET metadata = %s WHERE organization_id = %s '
                    "RETURNING pg_backend_pid()::text",
                    (Jsonb({"cost_center": "cc-1", **meanwhile}), org),
                ).fetchall()[0]
                save: Final = saver.submit(
                    _save_metadata, rig, route, org, {"cost_center": "cc-2", "logging": [first]}, org_admin
                )
                _ = eventually(
                    lambda: read_rows(
                        "SELECT count(*) AS waiting FROM pg_stat_activity "
                        "WHERE %s::int = ANY(pg_blocking_pids(pid)) AND query LIKE %s",
                        (holder, "%LiteLLM_OrganizationTable%"),
                        database_url=rig.proxy.database_url,
                    ),
                    lambda rows: rows[0]["waiting"] == 1,
                )
            status, answer = save.result()
        assert status == 200, answer
        stored: Final = rig.proxy.get("/organization/info", {"organization_id": org})["metadata"]
        assert stored == {"cost_center": "cc-2", **meanwhile}


@pytest.mark.parametrize("organization_from", ("key", "team"))
@pytest.mark.parametrize(
    "refused_for, refusal", (("model", 403), ("blocked", 401), ("expired", 401), ("over budget", 422))
)
def test_a_refused_request_logs_to_the_bucket_of_the_organization_its_log_names(
    rig: Rig, organization_from: str, refused_for: str, refusal: int
) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model], metadata={"logging": [_s3_entry("org-bucket")]})
        team: Final = scenario.team(models=[model])
        limits: Final[dict[str, JsonValue]] = {
            **({"duration": "1s"} if refused_for == "expired" else {}),
            **({"max_budget": 0.5} if refused_for == "over budget" else {}),
        }
        key: Final = (
            scenario.key(organization_id=org, models=[model], **limits)
            if organization_from == "key"
            else scenario.key(team_id=team, models=[model], **limits)
        )
        joined: Final = rig.proxy.request("POST", "/team/update", {"team_id": team, "organization_id": org})
        assert joined.status_code == 200, joined.text
        match refused_for:
            case "blocked":
                _ = rig.proxy.post("/key/block", {"key": key})
            case "expired":
                time.sleep(2)
            case "over budget":
                write_rows(
                    'UPDATE "LiteLLM_VerificationToken" SET spend = 5 WHERE token = %s',
                    (hashlib.sha256(key.encode()).hexdigest(),),
                    database_url=rig.proxy.database_url,
                )
        status, answer = _chat(rig, "another-model" if refused_for == "model" else model, key, marker)
        assert status == refusal, answer
        log: Final = rig.lands_only_in("org-bucket", marker)
        assert object_value(log.payload["metadata"])["user_api_key_org_id"] == org


@pytest.mark.parametrize("settled_by", ("the proxy's poll", "another organization's read"))
def test_the_bill_of_a_background_job_logs_to_the_bucket_of_its_submitters_organization(
    rig: Rig, settled_by: str
) -> None:
    routes: Final[dict[str, JsonValue]] = {"allowed_passthrough_routes": ["/fal_ai"]}
    with rig.proxy.scenario() as scenario:
        owner, other = (
            scenario.organization(metadata={"logging": [_s3_entry(bucket)]})
            for bucket in ("org-owner-bucket", "org-other-bucket")
        )
        team: Final = scenario.team()
        submitters: Final = (
            ("org-owner-bucket", scenario.key(organization_id=owner, **routes)),
            ("org-owner-bucket", scenario.key(team_id=team, **routes)),
            (BUCKET, scenario.key(**routes)),
        )
        joined: Final = rig.proxy.request("POST", "/team/update", {"team_id": team, "organization_id": owner})
        assert joined.status_code == 200, joined.text
        reader: Final = scenario.key(organization_id=other, **routes)
        read: Final = settled_by == "another organization's read"

        def submitted(key: str) -> str:
            job: Final = f"{_marker()}-{STILL_RUNNING}" if read else _marker()
            answer: Final = rig.proxy.request(
                "POST", f"/fal_ai/{FAL_MODEL}", {"prompt": job, "texture": False}, key=key
            )
            assert answer.status_code == 200, answer.text
            if read:
                result: Final = rig.proxy.request("GET", f"/fal_ai{FAL_JOBS}/{job}", key=reader)
                assert result.status_code == 200, result.text
            return answer.headers["x-litellm-call-id"]

        def bill_of(call: str) -> float:
            (row,) = eventually(
                lambda: rig.proxy.rows(
                    'SELECT spend FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (f"{call}_background_cost",)
                ),
                bool,
                seconds=90,
            )
            return float(str(row["spend"]))

        def logs_of(call: str) -> tuple[tuple[str, JsonValue], ...]:
            found: Final = eventually(lambda: rig.sink.logs_of(call), lambda logs: len(logs) == 2, seconds=30)
            return tuple((log.path.split("/", 1)[0], log.payload["response_cost"]) for log in found)

        for bucket, call in tuple((bucket, submitted(key)) for bucket, key in submitters):
            bill = bill_of(call)
            assert bill > 0
            assert sorted(logs_of(call)) == [(bucket, 0), (bucket, pytest.approx(bill))]


def _buckets_by_key(rig: Rig, marker: str, awaited: frozenset[str]) -> Mapping[str, frozenset[str]]:
    """Where the logs with ``marker`` are, by the hashed key each one names, once every ``awaited`` key has one."""

    def found() -> Mapping[str, frozenset[str]]:
        named: Final = tuple(
            (str(object_value(log.payload["metadata"]).get("user_api_key_hash")), log.path.split("/", 1)[0])
            for log in rig.sink.logs_of(marker)
        )
        return {owner: frozenset(bucket for key, bucket in named if key == owner) for owner, _ in named}

    return eventually(found, lambda buckets: awaited <= buckets.keys(), seconds=60)


def _hashed(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _bill(rig: Rig, marker: str) -> StoredLog:
    (bill,) = eventually(
        lambda: tuple(log for log in rig.sink.logs_of(marker) if log.payload["response_cost"]), bool, seconds=60
    )
    return bill


@pytest.mark.parametrize("settled_by", ("GET", "DELETE"))
def test_the_bill_of_a_background_response_logs_to_the_bucket_of_its_creators_organization(
    rig: Rig, settled_by: str
) -> None:
    with rig.proxy.scenario() as scenario, wire_server(_background) as provider:
        model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
        user: Final = scenario.user(user_role="proxy_admin")
        owner, other = (
            scenario.organization(models=[model], metadata={"logging": [_s3_entry(bucket)]})
            for bucket in ("org-owner-bucket", "org-other-bucket")
        )
        reader: Final = scenario.key(organization_id=other, user_id=user)
        read: Final = {_hashed(reader): {"org-other-bucket"}} if settled_by == "GET" else {}
        for bucket, creator in (
            ("org-owner-bucket", scenario.key(organization_id=owner, user_id=user)),
            (BUCKET, scenario.key(user_id=user)),
        ):
            marker: Final = _marker()  # rebind-ok: one response per loop pass
            created: Final = rig.proxy.request(  # rebind-ok: one response per loop pass
                "POST", "/v1/responses", {"model": model, "input": marker, "background": True}, key=creator
            )
            assert created.status_code == 200, created.text
            settled: Final = rig.proxy.request(  # rebind-ok: one response per loop pass
                settled_by, f"/v1/responses/{created.json()['id']}", key=reader
            )
            assert settled.status_code == 200, settled.text
            bill: Final = _bill(rig, marker)  # rebind-ok: one response per loop pass
            assert object_value(bill.payload["metadata"])["user_api_key_hash"] == _hashed(creator)
            landed: Final = _buckets_by_key(rig, marker, frozenset(read))  # rebind-ok: one response per loop pass
            assert landed == {**{key: {bucket} for key in landed}, **read}


def test_background_calls_settled_after_a_restart_log_only_to_the_bucket_of_their_creators_organization(
    rig: Rig, tmp_path: Path
) -> None:
    with rig.proxy.scenario() as scenario, wire_server(_background) as provider:
        gemini: Final[dict[str, JsonValue]] = {"api_base": provider.url, "api_key": "synthetic-provider-key"}
        calls: Final = {
            "/v1beta/interactions": scenario.model(model="gemini/gemini-2.5-flash", **gemini),
            "/v1/responses": scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key"),
        }
        models: Final[list[JsonValue]] = list(calls.values())
        org: Final = scenario.organization(models=models, metadata={"logging": [_s3_entry("org-owner-bucket")]})
        keys: Final = {
            "org-owner-bucket": scenario.key(organization_id=org, models=models),
            BUCKET: scenario.key(models=models),
        }
        created: Final = {(path, bucket): _marker() for path, bucket in itertools.product(calls, keys)}
        for (path, bucket), marker in created.items():
            answer: Final = rig.proxy.request(  # rebind-ok: one call per loop pass
                "POST", path, {"model": calls[path], "input": marker, "background": True}, key=keys[bucket]
            )
            assert (answer.status_code, answer.json()["status"]) in ((200, "in_progress"), (200, "queued")), answer.text
        restarted: Final = {
            "DATABASE_URL": str(rig.proxy.database_url),
            "DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "1",
            "BACKGROUND_INTERACTION_COST_POLL_INITIAL_INTERVAL_SECONDS": "1",
            "PROXY_BATCH_POLLING_INTERVAL": "1",
            "GEMINI_API_BASE": provider.url,
            "GEMINI_API_KEY": "synthetic-provider-key",
        }
        with owned_proxy(rig.proxy, tmp_path, restarted, config=rig.config):
            for (path, bucket), marker in created.items():
                bill: Final = _bill(rig, marker)  # rebind-ok: one call per loop pass
                assert object_value(bill.payload["metadata"])["user_api_key_hash"] == _hashed(keys[bucket])
                landed: Final = _buckets_by_key(rig, marker, frozenset())  # rebind-ok: one call per loop pass
                assert landed == {key: {bucket} for key in landed}
            status_reads: Final = eventually(
                lambda: tuple(
                    (log.path.split("/", 1)[0], json.dumps(log.payload))
                    for log in rig.sink.logs_of(provider.url)
                    if object_value(log.payload["metadata"]).get("user_api_key_hash") is None
                ),
                lambda reads: {bucket for bucket, _ in reads} == keys.keys(),
                seconds=60,
            )
            answers: Final = {
                (bucket, marker)
                for (bucket, log), marker in itertools.product(status_reads, created.values())
                if json.dumps(marker) in log
            }
            assert answers == {(BUCKET, created["/v1/responses", BUCKET])}


def test_a_replayed_log_goes_to_the_bucket_of_the_organization_it_names(rig: Rig) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        owner, other = (
            scenario.organization(metadata={"logging": [_s3_entry(bucket)]})
            for bucket in ("org-owner-bucket", "org-other-bucket")
        )
        admin: Final = scenario.key(organization_id=other, user_id=scenario.user(user_role="proxy_admin"))
        owners: Final[Mapping[str, dict[str, JsonValue]]] = {
            "org-owner-bucket": {"user_api_key_org_id": owner},
            "org-other-bucket": {"user_api_key_org_id": other},
            BUCKET: {"user_api_key_org_id": None},
        }
        payloads: Final[tuple[dict[str, JsonValue], ...]] = tuple(
            {
                "id": f"{marker}-{bucket}",
                "model": "gpt-realtime",
                "call_type": "_arealtime",
                "startTime": time.time(),
                "endTime": time.time(),
                "response_cost": 0.01,
                "metadata": {"user_api_key_hash": "a-key-of-the-owner", **metadata},
            }
            for bucket, metadata in owners.items()
        )
        replayed: Final = rig.proxy.request(
            "POST",
            "/v1/rust_control_plane/logs",
            {"records": [{"status": "success", "standard_logging_payload": payload} for payload in payloads]},
            key=admin,
        )
        assert (replayed.status_code, replayed.json().get("processed")) == (200, len(owners)), replayed.text
        for bucket in owners:
            _ = rig.lands_only_in(bucket, f"{marker}-{bucket}")


def test_a_health_check_logs_to_the_proxy_wide_bucket_whoever_asks_for_it(rig: Rig) -> None:
    probed: Final = f"openai/{_marker()}"
    with rig.proxy.scenario() as scenario:
        org: Final = scenario.organization(metadata={"logging": [_s3_entry("org-bucket")]})
        admin: Final = scenario.key(organization_id=org, user_id=scenario.user(user_role="proxy_admin"))
        params: Final[dict[str, JsonValue]] = {
            "model": probed,
            "api_base": rig.provider_url + "/v1",
            "api_key": "synthetic-provider-key",
        }
        answer: Final = rig.proxy.request(
            "POST", "/health/test_connection", {"litellm_params": params, "mode": "chat"}, key=admin
        )
        assert (answer.status_code, answer.json().get("status")) == (200, "success"), answer.text
        _ = rig.lands_only_in(BUCKET, probed.removeprefix("openai/"))


def _advised(rig: Rig, executor: str, advisor: str, key: str, text: str, **extra: JsonValue) -> int:
    """A ``/v1/messages`` request whose model asks an advisor, a second model call the proxy makes itself."""
    tool: Final[dict[str, JsonValue]] = {"type": "advisor_20260301", "name": "advisor", "model": advisor}
    body: Final[dict[str, JsonValue]] = {
        "model": executor,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": text}],
        "tools": [tool],
        **extra,
    }
    return rig.proxy.request("POST", "/v1/messages", body, key=key).status_code


@pytest.mark.parametrize("forged", (False, True), ids=("plain", "naming another organization"))
def test_calls_made_inside_simultaneous_requests_log_to_each_callers_own_bucket(rig: Rig, forged: bool) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        provider: Final[dict[str, JsonValue]] = {"api_base": rig.provider_url + "/v1", "api_key": "synthetic-key"}
        executor: Final = scenario.model(model="hosted_vllm/gpt-4o-mini", **provider)
        advisor: Final = scenario.model(model="hosted_vllm/gpt-4o-mini", **provider)
        orgs: Final = {
            bucket: scenario.organization(models=[executor, advisor], metadata={"logging": [_s3_entry(bucket)]})
            for bucket in ("org-a-bucket", "org-b-bucket")
        }
        keys: Final = {
            **{bucket: scenario.key(organization_id=org, models=[executor, advisor]) for bucket, org in orgs.items()},
            BUCKET: scenario.key(models=[executor, advisor]),
        }
        another: Final = scenario.organization(metadata={"logging": [_s3_entry("another-bucket")]})
        claims: Final[dict[str, JsonValue]] = {
            "user_api_key_org_id": another,
            "user_api_key_auth": {
                "org_id": another,
                "organization_metadata": {"logging": [_s3_entry("another-bucket")]},
            },
            "litellm_trusted_callback_vars": {"s3_bucket_name": "another-bucket"},
        }
        extra: Final = {**claims, "metadata": claims, "litellm_metadata": claims} if forged else {}
        with ThreadPoolExecutor(max_workers=len(keys)) as pool:
            answered: Final = tuple(
                pool.map(
                    lambda caller: _advised(
                        rig,
                        executor,
                        advisor,
                        caller[1],
                        f"{marker}-{caller[0]} {USE_A_TOOL} {MEET_THE_OTHERS}",
                        **extra,
                    ),
                    keys.items(),
                )
            )
        assert answered == (200, 200, 200)

        def logged(marked: str) -> tuple[StoredLog, ...]:
            return eventually(lambda: rig.sink.logs_of(marked), lambda logs: len(logs) >= 2, seconds=60)

        for bucket in keys:
            assert {log.payload["model_group"] for log in logged(f"{marker}-{bucket}")} == {executor, advisor}
            assert rig.sink.buckets_of(f"{marker}-{bucket}") == (bucket, bucket)


@pytest.mark.parametrize("set_on", ("key", "team"))
def test_calls_made_while_serving_a_request_follow_the_callers_message_logging_setting(rig: Rig, set_on: str) -> None:
    with rig.proxy.scenario() as scenario:
        provider: Final[dict[str, JsonValue]] = {"api_base": rig.provider_url + "/v1", "api_key": "synthetic-key"}
        executor: Final = scenario.model(model="hosted_vllm/gpt-4o-mini", **provider)
        advisor: Final = scenario.model(model="hosted_vllm/gpt-4o-mini", **provider)
        models: Final[list[JsonValue]] = [executor, advisor]

        def logged(turned_off: str) -> frozenset[tuple[JsonValue, bool]]:
            """The model of each call logged for one request, and if that log holds the prompt or the answer."""
            marker: Final = _marker()
            bucket: Final = f"bucket-{uuid.uuid4().hex}"
            org: Final = scenario.organization(models=models, metadata={"logging": [_s3_entry(bucket)]})
            setting: Final[dict[str, JsonValue]] = {
                "callback_name": "s3_v2",
                "callback_type": "success_and_failure",
                "callback_vars": {"turn_off_message_logging": turned_off},
            }
            chosen: Final[dict[str, JsonValue]] = {"metadata": {"logging": [setting]}}
            key: Final = (
                scenario.key(organization_id=org, models=models, **chosen)
                if set_on == "key"
                else scenario.key(team_id=scenario.team(organization_id=org, models=models, **chosen), models=models)
            )
            text: Final = f"{marker} {USE_A_TOOL} {ANSWER_WITH}{marker}"
            assert _advised(rig, executor, advisor, key, text) == 200
            logs: Final = eventually(
                lambda: rig.sink.logs_in(bucket),
                lambda found: {log.payload["model_group"] for log in found} == {executor, advisor},
                seconds=60,
            )
            return frozenset((log.payload["model_group"], marker in json.dumps(log.payload)) for log in logs)

        assert logged("False") == {(executor, True), (advisor, True)}
        assert logged("True") == {(executor, False), (advisor, False)}


@pytest.mark.parametrize("stream", (False, True), ids=("unary", "stream"))
def test_mcp_calls_made_inside_a_request_are_logged_and_read_back_from_the_organizations_bucket(
    rig: Rig, stream: bool
) -> None:
    marker: Final = _marker()
    bucket: Final = "org-mcp-bucket"
    with rig.proxy.scenario() as scenario, scripted_peer(echo_tool("lookup")) as peer:
        server: Final = register_mcp(scenario, peer, f"orgs3{uuid.uuid4().hex[:8]}")
        model: Final = scenario.model(
            model="custom_openai/gpt-4o-mini", api_base=rig.provider_url + "/v1", api_key="synthetic-key"
        )
        org: Final = scenario.organization(
            models=[model], metadata={"logging": [_s3_entry(bucket, s3_path="org-logs")]}
        )
        key: Final = scenario.key(organization_id=org, models=[model], object_permission={"mcp_servers": [server]})
        tools: Final[list[JsonValue]] = [
            {"type": "mcp", "server_label": "litellm", "server_url": "litellm_proxy", "require_approval": "never"}
        ]
        _ = _turn(rig, model, key, f"{marker} {USE_A_TOOL}", stream=stream, tools=tools)

        def rows() -> Mapping[str, tuple[str, str]]:
            found: Final = rig.proxy.rows(
                "SELECT request_id, call_type, metadata->>'cold_storage_object_key' AS object_key "
                'FROM "LiteLLM_SpendLogs" WHERE organization_id = %s',
                (org,),
            )
            return {str(row["call_type"]): (str(row["request_id"]), str(row["object_key"])) for row in found}

        logged: Final = eventually(rows, lambda found: len(found) == 3, seconds=70)
        assert set(logged) == {"aresponses", "list_mcp_tools", "call_mcp_tool"}, logged
        written: Final = eventually(lambda: rig.sink.logs_of(org), lambda logs: len(logs) >= 3, seconds=60)
        assert {log.path for log in written} == {f"{bucket}/{object_key}" for _, object_key in logged.values()}
        status, shown = _logs_page(rig, logged["call_mcp_tool"][0])
        assert status == 200 and marker in shown, shown


def test_an_open_mcp_session_follows_its_organizations_current_destination(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario, scripted_peer(echo_tool("lookup")) as peer:
        server: Final = register_mcp(scenario, peer, f"orgs3{uuid.uuid4().hex[:8]}")
        org: Final = scenario.organization(metadata={"logging": [_s3_entry("mcp-first-bucket")]})
        key: Final = scenario.key(organization_id=org, object_permission={"mcp_servers": [server]})
        opened: Final = McpCaller(rig.proxy, key, "mcp").rpc("initialize", INITIALIZE)
        session: Final = opened.headers["mcp-session-id"]
        caller: Final = McpCaller(rig.proxy, key, "mcp", headers={"mcp-session-id": session})

        def lists_into(bucket: str) -> bool:
            assert caller.list_tools().ok
            return bucket in rig.sink.buckets_of(org)

        assert eventually(lambda: lists_into("mcp-first-bucket"), bool, seconds=60)
        assert rig.sink.buckets_of(org) == ("mcp-first-bucket",) * len(rig.sink.buckets_of(org))
        moved: Final = {"organization_id": org, "metadata": {"logging": [_s3_entry("mcp-second-bucket")]}}
        assert rig.proxy.request("PATCH", "/organization/update", moved).status_code == 200
        assert eventually(lambda: lists_into("mcp-second-bucket"), bool, seconds=60)


def test_an_open_mcp_session_logs_to_the_proxy_wide_bucket_once_its_key_has_left_the_organization(rig: Rig) -> None:
    with rig.proxy.scenario() as scenario, scripted_peer(echo_tool("lookup")) as peer:
        alias: Final = f"orgs3{uuid.uuid4().hex[:8]}"
        server: Final = register_mcp(scenario, peer, alias)
        org: Final = scenario.organization(metadata={"logging": [_s3_entry("mcp-left-bucket")]})
        key: Final = scenario.key(organization_id=org, object_permission={"mcp_servers": [server]})
        opened: Final = McpCaller(rig.proxy, key, "mcp").rpc("initialize", INITIALIZE)
        caller: Final = McpCaller(rig.proxy, key, "mcp", headers={"mcp-session-id": opened.headers["mcp-session-id"]})
        hashed: Final = hashlib.sha256(key.encode()).hexdigest()

        def calls_into(bucket: str) -> bool:
            assert caller.call(f"{alias}-lookup", {}).ok
            return bucket in rig.sink.buckets_of(hashed)

        assert eventually(lambda: calls_into("mcp-left-bucket"), bool, seconds=60)
        assert BUCKET not in rig.sink.buckets_of(hashed)
        left: Final = rig.proxy.request("POST", "/key/update", {"key": key, "organization_id": None})
        assert left.status_code == 200, left.text
        assert eventually(lambda: calls_into(BUCKET), bool, seconds=60)
        assert {
            log.path.split("/", 1)[0] for log in rig.sink.logs_of(hashed) if org not in json.dumps(log.payload)
        } == {BUCKET}
