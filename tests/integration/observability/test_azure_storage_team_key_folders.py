import hashlib
import json
import uuid
from collections.abc import Iterator, Mapping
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
from _s3_v2_support import surface_reply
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
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, wire_server

WORKERS: Final = 2
AUTH_MODES: Final = ("account-key", "entra")
MANAGED_IDENTITY_TOKEN: Final = "synthetic-managed-identity-token"
BOTH_FOLDERS: Final = {"AZURE_STORAGE_USE_TEAM_PREFIX": "true", "AZURE_STORAGE_USE_KEY_PREFIX": "true"}
TEAM_FOLDER_ONLY: Final = {"AZURE_STORAGE_USE_TEAM_PREFIX": "true"}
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
                provider_url=provider.url,
            )


@pytest.fixture(scope="module", params=AUTH_MODES)
def folders_rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    yield from _rig(tmp_path_factory.mktemp(f"azure-folders-{request.param}"), request.param, BOTH_FOLDERS)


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


def _key(rig: Rig, team_alias: str | None, key_alias: str | None, model: str | None = None) -> str:
    team: Final = {} if team_alias is None else {"team_id": rig.scenario.team(team_alias=team_alias)}
    alias: Final = {} if key_alias is None else {"key_alias": key_alias}
    return rig.scenario.key(models=[model or rig.model], **team, **alias)


def _day(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d")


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


def test_logs_drawer_reads_the_body_from_the_team_and_key_folders(cold_storage_rig: Rig) -> None:
    """When the Data Lake is the cold storage the Logs page reads from, the spend log row names the file inside the
    team and key folders, the callback writes it there, and opening the row returns its request."""
    rig: Final = cold_storage_rig
    suffix: Final = uuid.uuid4().hex[:8]
    key: Final = _key(rig, team_alias=f"analytics-{suffix}", key_alias=f"svc-{suffix}")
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
    assert object_key.startswith(f"analytics-{suffix}/svc-{suffix}/"), object_key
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
