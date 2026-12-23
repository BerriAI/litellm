import hashlib
import json
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Final
from urllib.parse import parse_qs

import pytest
from _s3_v2_support import BUCKET, PREFIX, s3_config, surface_reply
from integration._support.client import Gateway, JsonValue, eventually, gateway_from_environment, object_value
from integration._support.database import write_rows
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

UPSTREAM_FAILURE: Final = "upstream-failure"
UPSTREAM_ABORT: Final = "upstream-abort"
UNREACHABLE_BUCKET: Final = "unreachable-bucket"
ORG_ROLE: Final = "arn:aws:iam::123456789012:role/org-logs"
SHORT_LIVED_ROLE: Final = "arn:aws:iam::123456789012:role/short-lived"
DENIED_ROLE: Final = "arn:aws:iam::123456789012:role/denied"
ASSUMED_KEY_PREFIX: Final = "EXAMPLE-ASSUMED-"
DESTINATION_CACHE_SECONDS: Final = 3


@dataclass(frozen=True, slots=True)
class StoredLog:
    path: str
    authorization: str
    payload: Mapping[str, JsonValue]


@dataclass(slots=True)
class BucketSink:
    """Keeps every accepted PUT, and answers 403 for ``UNREACHABLE_BUCKET``."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    stored: list[StoredLog] = field(default_factory=list)  # mutable-ok: appended under lock
    refused: list[str] = field(default_factory=list)  # mutable-ok: appended under lock

    def respond(self, request: Request) -> Reply:
        if request.method != "PUT":
            return Reply(status=404)
        path: Final = request.target.lstrip("/")
        authorization: Final = {name.lower(): value for name, value in request.headers.items()}["authorization"]
        with self.lock:
            if path.startswith(f"{UNREACHABLE_BUCKET}/"):
                self.refused.append(request.body.decode())
                return Reply(
                    status=403, body=b"<Error><Code>AccessDenied</Code></Error>", content_type="application/xml"
                )
            self.stored.extend(
                StoredLog(path, authorization, object_value(json.loads(line))) for line in request.body.splitlines()
            )
        return Reply()

    def logs_of(self, marker: str) -> tuple[StoredLog, ...]:
        with self.lock:
            return tuple(log for log in self.stored if marker in json.dumps(log.payload))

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
    provider_url: str

    def lands_only_in(self, bucket: str, marker: str) -> StoredLog:
        landed: Final = eventually(lambda: self.sink.logs_of(marker), bool, seconds=60)
        assert [log.path.split("/", 1)[0] for log in landed] == [bucket], landed
        return landed[0]


def _provider(request: Request) -> Reply:
    if UPSTREAM_FAILURE.encode() in request.body:
        return Reply(status=503, body=b'{"error": {"message": "synthetic upstream failure"}}')
    reply: Final = surface_reply(request)
    return replace(reply, abort_after=1) if UPSTREAM_ABORT.encode() in request.body else reply


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("org-s3")
    sink: Final = BucketSink()
    sts: Final = RoleSts()
    overrides: Final = {
        "DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "1",
        "DEFAULT_MANAGEMENT_OBJECT_IN_MEMORY_CACHE_TTL": str(DESTINATION_CACHE_SECONDS),
        "S3_TEST_PREFIX": "resolved-prefix",
    }
    with (
        gateway_from_environment() as shared,
        wire_server(_provider) as provider,
        wire_server(sink.respond) as store,
        wire_server(sts.respond) as sts_server,
        owned_proxy(
            shared,
            directory,
            overrides,
            config=s3_config(directory, store.url, {"s3_aws_sts_endpoint": sts_server.url}),
        ) as proxy,
    ):
        yield Rig(proxy=proxy, sink=sink, sts=sts, provider_url=provider.url)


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


def test_an_org_admin_cannot_set_the_destination_of_their_organization(rig: Rig) -> None:
    entry: Final = _s3_entry("org-bucket")
    metadata: Final[dict[str, JsonValue]] = {"logging": [_s3_entry("another-bucket")]}
    with rig.proxy.scenario() as scenario:
        org: Final = scenario.organization(metadata={"logging": [entry]})
        key: Final = scenario.key(user_id=scenario.org_member(org, "org_admin"))
        answers: Final = (
            rig.proxy.request("PATCH", f"/v2/organization/{org}", {"metadata": metadata}, key=key),
            rig.proxy.request("PATCH", "/organization/update", {"organization_id": org, "metadata": metadata}, key=key),
            rig.proxy.request("POST", "/organization/new", {"organization_id": org, "metadata": metadata}, key=key),
        )
        assert {response.status_code for response in answers} <= {401, 403}, answers
        stored: Final = object_value(rig.proxy.get("/organization/info", {"organization_id": org})["metadata"])
        assert stored["logging"] == [entry], stored
