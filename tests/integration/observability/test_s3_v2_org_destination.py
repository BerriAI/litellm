import json
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Final

import pytest
from _s3_v2_support import BUCKET, PREFIX, s3_config, surface_reply
from integration._support.client import Gateway, JsonValue, eventually, gateway_from_environment, object_value
from integration._support.database import write_rows
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, wire_server

UPSTREAM_FAILURE: Final = "upstream-failure"
UPSTREAM_ABORT: Final = "upstream-abort"
UNREACHABLE_BUCKET: Final = "unreachable-bucket"
DESTINATION_CACHE_SECONDS: Final = 3


@dataclass(slots=True)
class BucketSink:
    """Keeps every accepted PUT as (object path, payload), and answers 403 for ``UNREACHABLE_BUCKET``."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    stored: list[tuple[str, dict[str, JsonValue]]] = field(default_factory=list)  # mutable-ok: appended under lock
    refused: list[str] = field(default_factory=list)  # mutable-ok: appended under lock

    def respond(self, request: Request) -> Reply:
        if request.method != "PUT":
            return Reply(status=404)
        path: Final = request.target.lstrip("/")
        with self.lock:
            if path.startswith(f"{UNREACHABLE_BUCKET}/"):
                self.refused.append(request.body.decode())
                return Reply(status=403, body=b"<Error><Code>AccessDenied</Code></Error>", content_type="application/xml")
            self.stored.extend((path, object_value(json.loads(line))) for line in request.body.splitlines())
        return Reply()

    def paths_of(self, marker: str) -> tuple[str, ...]:
        with self.lock:
            return tuple(path for path, payload in self.stored if marker in json.dumps(payload))

    def buckets_of(self, marker: str) -> tuple[str, ...]:
        return tuple(path.split("/", 1)[0] for path in self.paths_of(marker))

    def refused_with(self, marker: str) -> bool:
        with self.lock:
            return any(marker in body for body in self.refused)


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: BucketSink
    provider_url: str

    def lands_only_in(self, bucket: str, marker: str) -> None:
        landed: Final = eventually(lambda: self.sink.buckets_of(marker), bool, seconds=60)
        assert landed == (bucket,), landed


def _provider(request: Request) -> Reply:
    if UPSTREAM_FAILURE.encode() in request.body:
        return Reply(status=503, body=b'{"error": {"message": "synthetic upstream failure"}}')
    reply: Final = surface_reply(request)
    return replace(reply, abort_after=1) if UPSTREAM_ABORT.encode() in request.body else reply


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("org-s3")
    sink: Final = BucketSink()
    overrides: Final = {
        "DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "1",
        "DEFAULT_MANAGEMENT_OBJECT_IN_MEMORY_CACHE_TTL": str(DESTINATION_CACHE_SECONDS),
        "S3_TEST_PREFIX": "resolved-prefix",
    }
    with (
        gateway_from_environment() as shared,
        wire_server(_provider) as provider,
        wire_server(sink.respond) as store,
        owned_proxy(shared, directory, overrides, config=s3_config(directory, store.url, {})) as proxy,
    ):
        yield Rig(proxy=proxy, sink=sink, provider_url=provider.url)


def _s3_entry(bucket: str, callback_type: str = "success_and_failure") -> dict[str, JsonValue]:
    return {
        "callback_name": "s3_v2",
        "callback_type": callback_type,
        "callback_vars": {"s3_bucket_name": bucket, "s3_region_name": "us-east-1"},
    }


def _chat(
    rig: Rig, model: str, key: str, marker: str, *, stream: bool = False, **extra: JsonValue
) -> tuple[int, str]:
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
            rig.lands_only_in(bucket, f"{marker}-{bucket}")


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
            rig.lands_only_in(bucket, f"{marker}-{event}")


def test_a_request_succeeds_when_its_organizations_bucket_refuses_the_log(rig: Rig) -> None:
    marker: Final = _marker()
    with rig.proxy.scenario() as scenario:
        model: Final = scenario.model(api_base=rig.provider_url + "/v1", api_key="synthetic-provider-key")
        org: Final = scenario.organization(models=[model], metadata={"logging": [_s3_entry(UNREACHABLE_BUCKET)]})
        key: Final = scenario.key(organization_id=org, models=[model])
        control: Final = scenario.key(models=[model])
        status, text = _chat(rig, model, key, f"{marker}-org")
        assert status == 200, text
        eventually(lambda: rig.sink.refused_with(f"{marker}-org"), bool, seconds=60)
        assert _chat(rig, model, control, f"{marker}-control")[0] == 200
        rig.lands_only_in(BUCKET, f"{marker}-control")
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
                "callback_vars": {"s3_bucket_name": "team-bucket", "s3_region_name": "us-east-1"},
            }
        },
        {
            "callback_settings": {
                "success_callback": ["s3_v2"],
                "callback_vars": {"s3_path": "os.environ/S3_TEST_PREFIX"},
            }
        },
        {"logging": [_s3_entry("team-bucket")]},
    ),
    ids=("callback_settings", "callback_settings_prefix", "logging"),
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
            s3_bucket_name="caller-bucket",
            callback_vars={"s3_bucket_name": "caller-bucket"},
            litellm_trusted_callback_vars={"s3_bucket_name": "caller-bucket"},
            metadata={"logging": [_s3_entry("caller-bucket")]},
        )
        assert status == 200, text
        rig.lands_only_in(BUCKET, marker)
        assert rig.sink.paths_of(marker)[0].startswith(f"{BUCKET}/{PREFIX}/"), rig.sink.paths_of(marker)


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
        assert set(statuses.values()) == {400}, statuses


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
