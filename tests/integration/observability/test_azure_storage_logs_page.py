import hashlib
import json
import threading
import uuid
from collections.abc import Iterator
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
)
from _s3_v2_support import call_surface, surface_reply
from integration._support.client import (
    Gateway,
    JsonValue,
    Scenario,
    eventually,
    gateway_from_environment,
    string_value,
)
from integration._support.process import owned_proxy
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, wire_server
from litellm.constants import _DEFAULT_TTL_FOR_HTTPX_CLIENTS

WORKERS: Final = 2
SURFACES: Final = ("chat", "chat_stream", "messages", "messages_stream", "responses", "responses_stream")
NO_BODIES: Final = {"messages": {}, "response": {}, "proxy_server_request": {}}


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    sink: RecordingDataLakeSink
    scenario: Scenario
    openai_model: str
    anthropic_model: str


@dataclass(frozen=True, slots=True)
class LoggedRequest:
    request_id: str
    marker: str
    key: str


COLD_STORAGE: Final[dict[str, JsonValue]] = {"cold_storage_custom_logger": "azure_storage"}


def _rig(
    root: Path,
    general_settings: dict[str, JsonValue] | None = None,
    litellm_settings: dict[str, JsonValue] | None = COLD_STORAGE,
    *,
    workers: int = WORKERS,
    extra_environment: dict[str, str] | None = None,
) -> Iterator[Rig]:
    sink: Final = RecordingDataLakeSink()
    cert, cert_key = write_self_signed_cert(root, SINK_HOSTS)
    with (
        gateway_from_environment() as gateway,
        wire_server(surface_reply) as provider,
        wire_server(sink.respond, tls=server_context(cert, cert_key), keep_alive=True) as store,
    ):
        environment: Final = {
            **azure_storage_environment(store.url, cert),
            "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
            **(extra_environment or {}),
        }
        config: Final = azure_storage_config(root, litellm_settings, general_settings=general_settings)
        with (
            owned_proxy(gateway, root, environment, config=config, workers=workers) as candidate,
            candidate.scenario() as scenario,
        ):
            yield Rig(
                gateway=candidate,
                sink=sink,
                scenario=scenario,
                openai_model=scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key"),
                anthropic_model=scenario.model(
                    model="anthropic/claude-sonnet-4-5-20250929",
                    api_base=provider.url,
                    api_key="synthetic-provider-key",
                ),
            )


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    """Bodies go to the Data Lake container only, and `cold_storage_custom_logger` names that container as the
    place the Logs page reads them from."""
    yield from _rig(tmp_path_factory.mktemp("azure-storage-logs-page"))


def _send(rig: Rig, surface: str, **key_fields: JsonValue) -> LoggedRequest:
    """One request under its own key, returned once its spend log row and its Data Lake file both exist."""
    marker: Final = f"logs-page-{uuid.uuid4().hex[:10]}"
    key: Final = rig.scenario.key(models=[rig.openai_model, rig.anthropic_model], **key_fields)
    stored_before: Final = len(rig.sink.stored())
    call_surface(rig.gateway, surface, rig.openai_model, rig.anthropic_model, key, marker)
    rows: Final = eventually(
        lambda: rig.gateway.rows(
            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE api_key = %s',
            (hashlib.sha256(key.encode()).hexdigest(),),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    eventually(lambda: len(rig.sink.stored()), lambda total: total > stored_before, seconds=60)
    return LoggedRequest(request_id=string_value(rows[0]["request_id"]), marker=marker, key=key)


def _open_drawer(rig: Rig, request_id: str, *, key: str | None = None) -> tuple[int, JsonValue]:
    """The Logs page asks for one row's bodies and sends the start of its time filter, here the last 7 days."""
    page_start: Final = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
    response: Final = rig.gateway.request(
        "GET", f"/spend/logs/ui/{quote(request_id, safe='')}", key=key, params={"start_date": page_start}
    )
    return response.status_code, response.json()


def _rejecting_provider(request: Request) -> Reply:
    assert request.method == "POST" and request.target.endswith("/chat/completions"), request.target
    return Reply(status=400, body=json.dumps({"error": {"message": "the provider rejected this request"}}).encode())


def _bodies(detail: JsonValue) -> str:
    assert isinstance(detail, dict), detail
    return json.dumps({"messages": detail.get("messages"), "response": detail.get("response")})


@pytest.mark.parametrize("surface", SURFACES)
def test_logs_drawer_shows_the_request_and_response_kept_only_in_the_data_lake(rig: Rig, surface: str) -> None:
    """With prompts kept out of Postgres, opening a row on the Logs page loads its request and response from the
    file its spend log row names, which is the file the azure_storage callback wrote for it."""
    logged: Final = _send(rig, surface)
    status, detail = _open_drawer(rig, logged.request_id)
    assert status == 200, detail
    assert logged.marker in _bodies(detail), detail
    assert isinstance(detail, dict) and sorted(detail) == ["messages", "proxy_server_request", "response"], detail


def test_logs_drawer_shows_the_error_of_a_failed_request(rig: Rig) -> None:
    """A request the provider rejects still leaves a file, and the drawer shows what was sent. The error itself is
    already on the spend log row."""
    marker: Final = f"logs-page-{uuid.uuid4().hex[:10]}"
    stored_before: Final = len(rig.sink.stored())
    with wire_server(_rejecting_provider) as provider:
        model: Final = rig.scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
        key: Final = rig.scenario.key(models=[model])
        failed: Final = rig.gateway.request(
            "POST",
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": marker}], "num_retries": 0},
            key=key,
        )
        assert failed.status_code == 400, failed.text
        rows: Final = eventually(
            lambda: rig.gateway.rows(
                'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE api_key = %s',
                (hashlib.sha256(key.encode()).hexdigest(),),
            ),
            lambda found: len(found) == 1,
            seconds=70,
        )
        eventually(lambda: len(rig.sink.stored()), lambda total: total > stored_before, seconds=60)
    status, detail = _open_drawer(rig, string_value(rows[0]["request_id"]))
    assert status == 200, detail
    assert isinstance(detail, dict) and marker in json.dumps(detail.get("messages")), detail
    assert sorted(detail) == ["messages", "proxy_server_request", "response"], detail


def test_logs_drawer_reports_no_bodies_for_a_row_whose_file_is_gone(rig: Rig) -> None:
    """A row whose file was deleted from the container opens with the empty placeholders, not an error."""
    logged: Final = _send(rig, "chat")
    with rig.sink.lock:
        rig.sink.files.clear()
    status, detail = _open_drawer(rig, logged.request_id)
    assert (status, detail) == (200, NO_BODIES)


def test_logs_drawer_reports_no_bodies_while_the_storage_account_is_down(rig: Rig) -> None:
    """A storage outage leaves the drawer answering with the empty placeholders, and the bodies come back with it."""
    logged: Final = _send(rig, "chat")
    rig.sink.fail_status = 503
    try:
        outage: Final = _open_drawer(rig, logged.request_id)
    finally:
        rig.sink.fail_status = 0
    assert outage == (200, NO_BODIES)
    status, detail = _open_drawer(rig, logged.request_id)
    assert status == 200 and logged.marker in _bodies(detail), detail


def test_internal_user_reads_their_own_bodies_and_not_another_users(rig: Rig) -> None:
    """A non-admin opens their own row and gets its bodies; someone else's row stays forbidden."""
    owner: Final = rig.scenario.user(user_role="internal_user")
    stranger: Final = rig.scenario.user(user_role="internal_user")
    logged: Final = _send(rig, "chat", user_id=owner)
    stranger_key: Final = rig.scenario.key(user_id=stranger)
    status, detail = _open_drawer(rig, logged.request_id, key=logged.key)
    assert status == 200 and logged.marker in _bodies(detail), detail
    refused_status, refused = _open_drawer(rig, logged.request_id, key=stranger_key)
    assert refused_status == 403, refused
    assert isinstance(refused, dict) and sorted(refused) == ["detail"], refused


@pytest.fixture
def stored_prompts_rig(tmp_path: Path) -> Iterator[Rig]:
    yield from _rig(tmp_path, {"store_prompts_in_spend_logs": True})


def test_logs_drawer_keeps_serving_postgres_bodies_without_reading_the_data_lake(stored_prompts_rig: Rig) -> None:
    """With prompts stored in Postgres the drawer answers from the row, as it did before the container could be
    read, and never asks the storage account."""
    logged: Final = _send(stored_prompts_rig, "chat")
    status, detail = _open_drawer(stored_prompts_rig, logged.request_id)
    assert status == 200, detail
    assert isinstance(detail, dict) and sorted(detail) == ["messages", "proxy_server_request", "response"], detail
    assert logged.marker in _bodies(detail), detail
    assert stored_prompts_rig.sink.downloaded() == ()


@pytest.fixture
def callback_only_rig(tmp_path: Path) -> Iterator[Rig]:
    yield from _rig(tmp_path, litellm_settings=None)


def test_logs_drawer_stays_empty_and_reads_nothing_without_the_cold_storage_setting(callback_only_rig: Rig) -> None:
    """`azure_storage` as a callback alone keeps its file names and the drawer keeps the empty placeholders."""
    logged: Final = _send(callback_only_rig, "chat")
    assert _open_drawer(callback_only_rig, logged.request_id) == (200, NO_BODIES)
    assert callback_only_rig.sink.downloaded() == ()
    assert [path.rpartition("/")[2] for path in callback_only_rig.sink.stored()] == [f"{logged.request_id}.json"]


@dataclass(frozen=True, slots=True)
class ClockRig:
    rig: Rig
    clock_offset_file: Path


@pytest.fixture(scope="module")
def clock_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ClockRig]:
    """One worker, so the row open and the upload go through that worker's one logger, with a clock the test can
    move past the hour the logger keeps its upload client."""
    directory: Final = tmp_path_factory.mktemp("azure-storage-clock")
    clock_offset_file: Final = directory / "clock-offset-seconds"
    for rig in _rig(
        directory,
        litellm_settings={**COLD_STORAGE, "callbacks": ["integration._support.azure_storage_clock.logger"]},
        workers=1,
        extra_environment={"AZURE_STORAGE_CLOCK_OFFSET_FILE": str(clock_offset_file)},
    ):
        yield ClockRig(rig=rig, clock_offset_file=clock_offset_file)


def test_opening_a_row_once_the_storage_client_is_an_hour_old_keeps_the_upload_in_flight(clock_rig: ClockRig) -> None:
    """A worker replaces its Data Lake client once the client is an hour old. A row opened on the Logs page at that
    moment, while the callback is still uploading another request's log, shows its bodies and the other log still
    lands."""
    rig: Final = clock_rig.rig
    opened: Final = _send(rig, "chat")
    in_flight_marker: Final = f"logs-page-{uuid.uuid4().hex[:10]}"
    in_flight_key: Final = rig.scenario.key(models=[rig.openai_model, rig.anthropic_model])
    released: Final = threading.Event()
    rig.sink.appends_released = released
    try:
        call_surface(rig.gateway, "chat", rig.openai_model, rig.anthropic_model, in_flight_key, in_flight_marker)
        held: Final = eventually(rig.sink.held_appends, lambda paths: len(paths) == 1, seconds=60)
        clock_rig.clock_offset_file.write_text(str(_DEFAULT_TTL_FOR_HTTPX_CLIENTS + 60))

        status, detail = _open_drawer(rig, opened.request_id)

        assert status == 200 and opened.marker in _bodies(detail), detail
        assert rig.sink.held_appends() == held and held[0] not in rig.sink.stored(), "the upload was not in flight"
    finally:
        released.set()
    eventually(
        lambda: tuple(rig.sink.stored().values()),
        lambda stored: any(in_flight_marker.encode() in body for body in stored),
        seconds=60,
    )
