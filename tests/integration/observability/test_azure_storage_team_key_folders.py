import hashlib
import json
import re
import uuid
from collections.abc import Iterator, Mapping
from itertools import chain, product
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Final
from urllib.parse import quote

import pytest

from _azure_storage_support import (
    SINK_HOSTS,
    RecordingDataLakeSink,
    azure_storage_config,
    azure_storage_environment,
    managed_identity_reply,
)
from _s3_v2_support import SURFACES, call_surface, mixed_burst, surface_reply
from integration._support.client import (
    Gateway,
    JsonValue,
    Scenario,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from integration._support.process import owned_proxy
from integration.spend._background_responses import (
    ONE_POLL_SECONDS,
    background_routes,
    create_background_response,
    scripted_upstream,
)
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, wire_server

WORKERS: Final = 2
AUTH_MODES: Final = ("account-key", "entra")
MANAGED_IDENTITY_TOKEN: Final = "synthetic-managed-identity-token"
BOTH_FOLDERS: Final = {"AZURE_STORAGE_USE_TEAM_PREFIX": "true", "AZURE_STORAGE_USE_KEY_PREFIX": "true"}
TEAM_FOLDER_ONLY: Final = {"AZURE_STORAGE_USE_TEAM_PREFIX": "true", "AZURE_STORAGE_USE_KEY_PREFIX": "yes"}
KEY_FOLDER_ONLY: Final = {"AZURE_STORAGE_USE_TEAM_PREFIX": "1", "AZURE_STORAGE_USE_KEY_PREFIX": "TRUE"}
AUDIT_LOGS: Final[dict[str, JsonValue]] = {"store_audit_logs": True, "audit_log_callbacks": ["azure_storage"]}
METADATA_EXCLUDED: Final[dict[str, JsonValue]] = {"standard_logging_payload_excluded_fields": ["metadata"]}
SDK_FIRST_RETRY_CEILING_SECONDS: Final = 15 + 3 + 3
COLD_STORAGE: Final[dict[str, JsonValue]] = {"cold_storage_custom_logger": "azure_storage"}
INHERITED_AZURE_SETTINGS: Final = (
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_TENANT_ID",
    "AZURE_STORAGE_CLIENT_ID",
    "AZURE_STORAGE_CLIENT_SECRET",
    "AZURE_STORAGE_USE_TEAM_PREFIX",
    "AZURE_STORAGE_USE_KEY_PREFIX",
    "AZURE_CLIENT_ID",
    "AZURE_TENANT_ID",
    "AZURE_CLIENT_SECRET",
    "AZURE_FEDERATED_TOKEN_FILE",
)


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    sink: RecordingDataLakeSink
    scenario: Scenario
    model: str
    anthropic_model: str
    provider_url: str


@dataclass(frozen=True, slots=True)
class Logged:
    marker: str
    path: str
    request_id: str
    dates: frozenset[str]


def _rig(
    root: Path, auth: str, folders: Mapping[str, str], litellm_settings: dict[str, JsonValue] | None = None
) -> Iterator[Rig]:
    """A proxy logging to the Data Lake sink with an account key, or under Entra ID with a managed identity token
    from the App Service identity endpoint, the credential chain's path when no service principal is set."""
    sink: Final = RecordingDataLakeSink(bearer_token=MANAGED_IDENTITY_TOKEN if auth == "entra" else "")
    cert, cert_key = write_self_signed_cert(root, SINK_HOSTS)
    with (
        gateway_from_environment() as gateway,
        wire_server(surface_reply) as provider,
        wire_server(sink.respond, tls=server_context(cert, cert_key), keep_alive=True) as store,
        wire_server(managed_identity_reply(MANAGED_IDENTITY_TOKEN)) as identity,
    ):
        storage: Final = {
            name: value
            for name, value in azure_storage_environment(store.url, cert).items()
            if auth == "account-key" or name != "AZURE_STORAGE_ACCOUNT_KEY"
        }
        managed_identity: Final = (
            {"IDENTITY_ENDPOINT": f"{identity.url}/msi/token", "IDENTITY_HEADER": "synthetic-identity-header"}
            if auth == "entra"
            else {}
        )
        environment: Final = {**storage, **managed_identity, **folders, "DEFAULT_FLUSH_INTERVAL_SECONDS": "1"}
        with (
            owned_proxy(
                gateway,
                root,
                environment,
                config=azure_storage_config(root, litellm_settings),
                remove_environment=INHERITED_AZURE_SETTINGS,
                workers=WORKERS,
            ) as candidate,
            candidate.scenario() as scenario,
        ):
            yield Rig(
                gateway=candidate,
                sink=sink,
                scenario=scenario,
                model=scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key"),
                anthropic_model=scenario.model(
                    model="anthropic/claude-sonnet-4-5-20250929",
                    api_base=provider.url,
                    api_key="synthetic-provider-key",
                ),
                provider_url=provider.url,
            )


@pytest.fixture(scope="module", params=AUTH_MODES)
def folders_rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(tmp_path_factory.mktemp(f"azure-folders-{request.param}"), request.param, BOTH_FOLDERS, AUDIT_LOGS)


@pytest.fixture(scope="module", params=AUTH_MODES)
def cold_storage_rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(
        tmp_path_factory.mktemp(f"azure-folders-cold-{request.param}"), request.param, BOTH_FOLDERS, COLD_STORAGE
    )


@pytest.fixture(scope="module", params=AUTH_MODES)
def no_folders_rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(tmp_path_factory.mktemp(f"azure-no-folders-{request.param}"), request.param, {})


@pytest.fixture(scope="module")
def team_folder_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(tmp_path_factory.mktemp("azure-team-folder"), "account-key", TEAM_FOLDER_ONLY)


@pytest.fixture(scope="module")
def key_folder_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(tmp_path_factory.mktemp("azure-key-folder"), "entra", KEY_FOLDER_ONLY)


@pytest.fixture(scope="module")
def metadata_excluded_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(
        tmp_path_factory.mktemp("azure-folders-metadata-excluded"), "account-key", BOTH_FOLDERS, METADATA_EXCLUDED
    )


def _key(rig: Rig, team_alias: str | None, key_alias: str | None, model: str | None = None) -> str:
    team: Final = {} if team_alias is None else {"team_id": rig.scenario.team(team_alias=team_alias)}
    alias: Final = {} if key_alias is None else {"key_alias": key_alias}
    return rig.scenario.key(models=[model or rig.model, rig.anthropic_model], **team, **alias)


def _key_in_a_team(rig: Rig, team_alias: str | None, key_alias: str | None) -> str:
    """A key that belongs to a team either side of it may leave unnamed."""
    alias: Final = {} if key_alias is None else {"key_alias": key_alias}
    return rig.scenario.key(models=[rig.model], team_id=rig.scenario.team(team_alias=team_alias), **alias)


def _day(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d")


def _written(rig: Rig, marker: str, before: datetime) -> Logged:
    """The one file the callback wrote for the request carrying `marker`."""
    written: Final = eventually(
        lambda: tuple(
            (path, payload) for path, payload in rig.sink.payloads().items() if marker in json.dumps(payload)
        ),
        lambda found: len(found) == 1,
        seconds=60,
    )
    path, payload = written[0]
    return Logged(
        marker=marker,
        path=path.removeprefix("/litellm-logs/"),
        request_id=string_value(payload["id"]),
        dates=frozenset({_day(before), _day(datetime.now())}),
    )


def _log(rig: Rig, key: str, *, model: str | None = None, status: int = 200) -> Logged:
    """Send one chat completion and return the file the callback wrote for it, found by the prompt it carries."""
    marker: Final = f"azure-folders-{uuid.uuid4().hex[:12]}"
    before: Final = datetime.now()
    response: Final = rig.gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model or rig.model, "messages": [{"role": "user", "content": marker}], "num_retries": 0},
        key=key,
    )
    assert response.status_code == status, response.text
    return _written(rig, marker, before)


def _assert_written_under(logged: Logged, *folders: str) -> None:
    expected: Final = {"/".join((*folders, day, f"{logged.request_id}.json")) for day in logged.dates}
    assert logged.path in expected, (logged.path, sorted(expected))


def test_log_is_written_under_its_team_and_key_folders(folders_rig: Rig) -> None:
    """With both settings on, the file sits in a folder named after the key's team and one named after the key,
    then a date folder, in both auth modes, matching S3 logging's team and key prefixes."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(folders_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    _assert_written_under(_log(folders_rig, key), f"analytics-{suffix}", f"svc-{suffix}")


def test_log_of_a_key_with_no_team_or_alias_skips_both_folders(folders_rig: Rig) -> None:
    """A key with no team and no alias has nothing to name those folders after, so only the date folder is left,
    and its log is still written."""
    _assert_written_under(_log(folders_rig, _key(folders_rig, team_alias=None, key_alias=None)))


def test_folder_names_drop_what_the_data_lake_rejects(folders_rig: Rig) -> None:
    """A `=` is dropped and a `/` becomes `_`, so each alias stays one folder. A space is kept and sent
    percent-encoded."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(folders_rig, team_alias=f"Data Science=EU/West {suffix}", key_alias=f"svc/prod-{suffix}")
    _assert_written_under(_log(folders_rig, key), f"Data ScienceEU_West {suffix}", f"svc_prod-{suffix}")


def _rejecting_provider(request: Request) -> Reply:
    assert request.method == "POST" and request.target.endswith("/chat/completions"), request.target
    return Reply(status=400, body=json.dumps({"error": {"message": "the provider rejected this request"}}).encode())


def test_failure_log_is_written_under_the_same_folders(folders_rig: Rig) -> None:
    suffix: Final = uuid.uuid4().hex[:8]
    with wire_server(_rejecting_provider) as provider:
        model: Final = folders_rig.scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
        key: Final = _key(folders_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}", model=model)
        logged: Final = _log(folders_rig, key, model=model, status=400)
    _assert_written_under(logged, f"analytics-{suffix}", f"svc-{suffix}")


def test_team_setting_alone_adds_only_the_team_folder(team_folder_rig: Rig) -> None:
    """The key setting here reads `yes`, which is not `true`, so it stays off."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(team_folder_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    _assert_written_under(_log(team_folder_rig, key), f"analytics-{suffix}")


def test_without_the_settings_each_auth_mode_keeps_its_path(no_folders_rig: Rig) -> None:
    """With neither setting, nothing moves for a key that has a team and an alias: account key logs keep their
    date folder and Entra ID logs stay at the top of the container."""
    suffix: Final = uuid.uuid4().hex[:8]
    logged: Final = _log(
        no_folders_rig, _key(no_folders_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    )
    if no_folders_rig.sink.bearer_token:
        assert logged.path == f"{logged.request_id}.json", logged
        return
    _assert_written_under(logged)


@pytest.mark.parametrize(
    ("team_alias", "team_folder"),
    [("analytics-{suffix}", "analytics-{suffix}"), ("Eng {suffix}..", "Eng {suffix}")],
    ids=["named-team", "team-alias-ending-in-dots"],
)
def test_logs_drawer_reads_the_body_from_the_team_and_key_folders(
    cold_storage_rig: Rig, team_alias: str, team_folder: str
) -> None:
    """When the Data Lake is the cold storage the Logs page reads from, the spend log row names the file inside the
    team and key folders, the callback writes it there, and opening the row returns its request. Trailing dots,
    which the service drops from a folder name, are left out of both."""
    rig: Final = cold_storage_rig
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(rig, team_alias=team_alias.format(suffix=suffix), key_alias=f"svc-{suffix}")
    logged: Final = _log(rig, key)
    rows: Final = eventually(
        lambda: rig.gateway.rows(
            'SELECT request_id, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s',
            (hashlib.sha256(key.encode()).hexdigest(),),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    metadata: Final = rows[0]["metadata"]
    object_key: Final = string_value(
        object_value(json.loads(metadata) if isinstance(metadata, str) else metadata)["cold_storage_object_key"]
    )
    assert object_key.startswith(f"{team_folder.format(suffix=suffix)}/svc-{suffix}/"), object_key
    assert logged.path == object_key.replace("=", ""), (logged.path, object_key)
    page_start: Final = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    response: Final = rig.gateway.request(
        "GET",
        f"/spend/logs/ui/{quote(string_value(rows[0]['request_id']), safe='')}",
        params={"start_date": page_start},
    )
    assert response.status_code == 200, response.text
    detail: Final = object_value(response.json())
    assert logged.marker in json.dumps(detail.get("messages")), detail


def test_key_setting_alone_adds_only_the_key_folder(key_folder_rig: Rig) -> None:
    """Under Entra ID, the key setting reads `TRUE` and turns on, and the team setting reads `1`, which is not
    `true`, so only the key folder and the date folder come before the file."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(key_folder_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    _assert_written_under(_log(key_folder_rig, key), f"svc-{suffix}")


@pytest.mark.parametrize("surface", SURFACES)
def test_every_endpoint_writes_under_the_team_and_key_folders(folders_rig: Rig, surface: str) -> None:
    """Chat completions, Anthropic messages and Responses, each streamed and not, through the OpenAI and Anthropic
    SDKs, all write their log inside the key's team and key folders."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(folders_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    marker: Final = f"azure-folders-{surface}-{uuid.uuid4().hex[:12]}"
    before: Final = datetime.now()
    call_surface(folders_rig.gateway, surface, folders_rig.model, folders_rig.anthropic_model, key, marker)
    logged: Final = _written(folders_rig, marker, before)
    assert re.fullmatch(rf"analytics-{suffix}/svc-{suffix}/\d{{4}}-\d{{2}}-\d{{2}}/[^/]+\.json", logged.path), logged


@pytest.mark.parametrize(
    ("team_alias", "key_alias", "folder"),
    [(None, "svc", "svc"), ("analytics", None, "analytics")],
    ids=["team-without-an-alias", "key-without-an-alias"],
)
def test_an_unnamed_team_or_key_skips_only_its_own_folder(
    folders_rig: Rig, team_alias: str | None, key_alias: str | None, folder: str
) -> None:
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key_in_a_team(
        folders_rig,
        team_alias=None if team_alias is None else f"{team_alias}-{suffix}",
        key_alias=None if key_alias is None else f"{key_alias}-{suffix}",
    )
    _assert_written_under(_log(folders_rig, key), f"{folder}-{suffix}")


def test_control_characters_and_overlong_aliases_are_cleaned_into_one_folder_each(folders_rig: Rig) -> None:
    """Azure refuses some C1 control characters in a path even percent-encoded, so control characters become `_`,
    and an alias past 255 bytes is cut there."""
    suffix: Final = uuid.uuid4().hex[:8]
    key_alias: Final = f"svc-{suffix}-" + "k" * 300
    key: Final = _key(folders_rig, team_alias=f"Ops\x81EU\x9f\t{suffix}", key_alias=key_alias)
    _assert_written_under(_log(folders_rig, key), f"Ops_EU__{suffix}", key_alias[:255])


def test_a_team_alias_ending_in_dots_and_a_blank_key_alias_still_write_the_log(folders_rig: Rig) -> None:
    """The service drops trailing dots from a folder name and refuses one that is only whitespace, so the dots are
    left out and the blank key alias names no folder, and the log is still written."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(folders_rig, team_alias=f"Eng {suffix}...", key_alias="   ")
    _assert_written_under(_log(folders_rig, key), f"Eng {suffix}")


@pytest.mark.timeout(300)
def test_renaming_the_key_moves_its_later_logs_to_the_new_folder(folders_rig: Rig) -> None:
    """After the key alias changes, the next logs go in the new key folder once every worker has the renamed key."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(folders_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}-old")
    _assert_written_under(_log(folders_rig, key), f"analytics-{suffix}", f"svc-{suffix}-old")
    folders_rig.gateway.post("/key/update", {"key": key, "key_alias": f"svc-{suffix}-new"})
    renamed: Final = eventually(
        lambda: _log(folders_rig, key),
        lambda logged: logged.path.startswith(f"analytics-{suffix}/svc-{suffix}-new/"),
        seconds=120,
    )
    _assert_written_under(renamed, f"analytics-{suffix}", f"svc-{suffix}-new")


def test_audit_logs_stay_under_audit_logs_with_the_folder_settings_on(folders_rig: Rig) -> None:
    """Creating a key in a named team writes its audit log under `audit_logs/<date>/`, with no team or key folder."""
    rig: Final = folders_rig
    suffix: Final = uuid.uuid4().hex[:8]
    created: Final = rig.gateway.post(
        "/key/generate",
        {"key_alias": f"svc-{suffix}", "team_id": rig.scenario.team(team_alias=f"analytics-{suffix}")},
    )
    rig.scenario.cleanups.callback(rig.scenario.delete_key, string_value(created["key"]))
    token_id: Final = string_value(created["token_id"])
    audits: Final = eventually(
        lambda: {
            path.removeprefix("/litellm-logs/"): payload
            for path, payload in rig.sink.payloads().items()
            if "table_name" in payload
        },
        lambda found: any(payload.get("object_id") == token_id for payload in found.values()),
        seconds=60,
    )
    paths: Final = [path for path, payload in audits.items() if payload.get("object_id") == token_id]
    assert len(paths) == 1, paths
    assert re.fullmatch(r"audit_logs/\d{4}-\d{2}-\d{2}/\d{2}-\d{2}-\d{2}_[^/]+\.json", paths[0]), paths


def _paths_naming(stored: tuple[tuple[str, str], ...], identity: str) -> tuple[str, ...]:
    return tuple(path for path, text in stored if identity in text)


def test_a_burst_on_every_endpoint_lands_each_request_once_under_its_folders(folders_rig: Rig) -> None:
    """Concurrent requests on every endpoint, spread over both workers, each leave exactly one file, all in the
    key's team and key folders."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(folders_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    marker: Final = f"azure-burst-{uuid.uuid4().hex[:12]}"
    mixed_burst(folders_rig.gateway, folders_rig.model, folders_rig.anthropic_model, key, marker, per_surface=3)
    identities: Final = tuple(f"{marker}-{surface}-{index}" for surface, index in product(SURFACES, range(3)))

    def landed() -> dict[str, tuple[str, ...]]:
        stored: Final = tuple((path, json.dumps(payload)) for path, payload in folders_rig.sink.payloads().items())
        return {identity: _paths_naming(stored, identity) for identity in identities}

    files: Final = eventually(landed, lambda found: all(len(paths) >= 1 for paths in found.values()), seconds=90)
    assert {identity: len(paths) for identity, paths in files.items() if len(paths) != 1} == {}, files
    outside: Final = [
        path
        for path in chain.from_iterable(files.values())
        if not path.startswith(f"/litellm-logs/analytics-{suffix}/svc-{suffix}/")
    ]
    assert outside == [], outside
    assert folders_rig.sink.duplicated() == (), folders_rig.sink.duplicated()


@pytest.mark.timeout(400)
def test_a_data_lake_outage_mid_burst_loses_at_most_the_outage_window_and_recovers_under_the_folders(
    folders_rig: Rig,
) -> None:
    """While the Data Lake answers 503 callers keep getting answers and the proxy stays ready. Once it is back,
    every request sent outside the outage lands once inside the team and key folders. A worker uploads its queue
    one file at a time, and the account key SDK waits up to 21 seconds before retrying a file that got a 503, so
    the tail can wait that long behind each outage file on its worker."""
    rig: Final = folders_rig
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    marker: Final = f"azure-outage-{uuid.uuid4().hex[:12]}"
    folder: Final = f"/litellm-logs/analytics-{suffix}/svc-{suffix}/"

    def written_for(phase: str) -> tuple[str, ...]:
        return tuple(
            path for path, payload in rig.sink.payloads().items() if f"{marker}-{phase}-" in json.dumps(payload)
        )

    mixed_burst(rig.gateway, rig.model, rig.anthropic_model, key, f"{marker}-first", per_surface=1)
    first: Final = eventually(lambda: written_for("first"), lambda paths: len(paths) == len(SURFACES), seconds=60)
    attempts_before_outage: Final = rig.sink.attempts()
    rig.sink.fail_status = 503
    try:
        mixed_burst(rig.gateway, rig.model, rig.anthropic_model, key, f"{marker}-outage", per_surface=1)
        eventually(rig.sink.attempts, lambda count: count > attempts_before_outage, seconds=30)
        readiness: Final = rig.gateway.request("GET", "/health/readiness")
        assert readiness.status_code == 200, readiness.text
    finally:
        rig.sink.fail_status = 0
    mixed_burst(rig.gateway, rig.model, rig.anthropic_model, key, f"{marker}-tail", per_surface=1)
    tail: Final = eventually(
        lambda: written_for("tail"),
        lambda paths: len(paths) == len(SURFACES),
        seconds=len(SURFACES) * SDK_FIRST_RETRY_CEILING_SECONDS + 60,
    )
    outage: Final = written_for("outage")
    assert len(outage) <= len(SURFACES), outage
    assert [path for path in (*first, *tail, *outage) if not path.startswith(folder)] == [], (first, tail, outage)
    assert rig.sink.duplicated() == (), rig.sink.duplicated()


@pytest.mark.timeout(300)
def test_a_background_response_cost_log_keeps_its_own_file_in_the_folders(folders_rig: Rig) -> None:
    """The cost of a background Responses call is settled later by the proxy's poll, and that log keeps its own
    `_background_cost` file next to the create call's, both inside the team and key folders."""
    rig: Final = folders_rig
    suffix: Final = uuid.uuid4().hex[:8]
    upstream: Final = scripted_upstream(rig.scenario, background_routes("completed"))
    key: Final = _key(rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}", model=upstream.model)
    create_background_response(rig.scenario, key, upstream.model)
    folder: Final = f"/litellm-logs/analytics-{suffix}/svc-{suffix}/"
    files: Final = eventually(
        lambda: tuple(path for path in rig.sink.stored() if path.startswith(folder)),
        lambda paths: any(path.endswith("_background_cost.json") for path in paths) and len(paths) >= 2,
        seconds=ONE_POLL_SECONDS + 30,
    )
    assert len([path for path in files if path.endswith("_background_cost.json")]) == 1, files


def test_with_metadata_left_out_of_logged_payloads_logs_skip_the_folders(metadata_excluded_rig: Rig) -> None:
    """With `standard_logging_payload_excluded_fields` dropping `metadata`, the logger has no aliases to name the
    folders after, so the file stays in the date folder, as S3 logging does."""
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(metadata_excluded_rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
    _assert_written_under(_log(metadata_excluded_rig, key))
