import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

import httpx
from _azure_storage_support import (
    SINK_HOSTS,
    RecordingDataLakeSink,
    azure_storage_config,
    azure_storage_environment,
    collect_files,
    managed_identity_reply,
)
from _s3_v2_support import matched_ids, mixed_burst, surface_reply
from integration._support.budget import readiness_seconds
from integration._support.client import Gateway, JsonValue, eventually, gateway_from_environment
from integration._support.process import graceful_stop_seconds, group_members, owned_proxy, owned_proxy_process
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import wire_server

WORKERS: Final = 2
FLUSH_SECONDS: Final = "1"
MANAGED_IDENTITY_TOKEN: Final = "synthetic-managed-identity-token"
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


def _readiness_ok(candidate: Gateway) -> bool:
    try:
        return candidate.request("GET", "/health/readiness").status_code == 200
    except httpx.TransportError:
        return False


def _present_count(payloads: tuple[dict[str, JsonValue], ...], answered: tuple[tuple[str, str | None], ...]) -> int:
    response_ids: Final = frozenset(response_id for response_id, _ in answered)
    call_ids: Final = frozenset(call_id for _, call_id in answered if call_id is not None)
    return sum(1 for payload in payloads if payload["id"] in response_ids or payload["litellm_call_id"] in call_ids)


def test_sink_outage_mid_burst_loses_only_the_outage_window_and_recovers_exactly_once(
    gateway: Gateway, tmp_path: Path
) -> None:
    marker: Final = f"azure-{uuid.uuid4().hex[:8]}"
    sink: Final = RecordingDataLakeSink()
    cert, key = write_self_signed_cert(tmp_path, SINK_HOSTS)
    with (
        wire_server(surface_reply) as provider,
        wire_server(sink.respond, tls=server_context(cert, key), keep_alive=True) as store,
    ):
        environment: Final = {
            **azure_storage_environment(store.url, cert),
            "DEFAULT_FLUSH_INTERVAL_SECONDS": FLUSH_SECONDS,
        }
        config: Final = azure_storage_config(tmp_path)
        with (
            owned_proxy_process(gateway, tmp_path, environment, config=config, workers=WORKERS) as owned,
            owned.gateway.scenario() as scenario,
        ):
            candidate: Final = owned.gateway
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            first: Final = mixed_burst(candidate, openai_model, anthropic_model, key, f"{marker}-first", per_surface=2)
            collect_files(sink, len(first))
            attempts_before_outage: Final = sink.attempts()
            sink.fail_status = 503
            outage: Final = mixed_burst(
                candidate, openai_model, anthropic_model, key, f"{marker}-outage", per_surface=1
            )
            eventually(sink.attempts, lambda count: count > attempts_before_outage, seconds=30)
            readiness: Final = candidate.request("GET", "/health/readiness")
            assert readiness.status_code == 200, readiness.text
            sink.fail_status = 0
            tail: Final = mixed_burst(candidate, openai_model, anthropic_model, key, f"{marker}-tail", per_surface=1)
            answered: Final = first + outage + tail
            payloads: Final = eventually(
                lambda: tuple(sink.payloads().values()),
                lambda stored: _present_count(stored, tail) == len(tail),
                seconds=60,
            )
            landed: Final = matched_ids(payloads, answered)
            assert sink.duplicated() == (), sink.duplicated()
            assert len(sink.stored()) == len(landed), f"{len(sink.stored())} files for {len(landed)} matched ids"
            assert len(landed) >= len(first) + len(tail), (
                f"lost {len(answered) - len(landed)} of {len(answered)} payloads, "
                f"expected at most the {len(outage)} sent during the outage"
            )
            assert len(answered) - len(landed) <= len(outage)


def test_slow_sink_lands_every_id_once_without_deadlock(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = f"azure-{uuid.uuid4().hex[:8]}"
    sink: Final = RecordingDataLakeSink(delay_seconds=0.3)
    cert, key = write_self_signed_cert(tmp_path, SINK_HOSTS)
    with (
        wire_server(surface_reply) as provider,
        wire_server(sink.respond, tls=server_context(cert, key), keep_alive=True) as store,
    ):
        environment: Final = {
            **azure_storage_environment(store.url, cert),
            "DEFAULT_FLUSH_INTERVAL_SECONDS": FLUSH_SECONDS,
        }
        config: Final = azure_storage_config(tmp_path)
        with (
            owned_proxy_process(gateway, tmp_path, environment, config=config, workers=WORKERS) as owned,
            owned.gateway.scenario() as scenario,
        ):
            candidate: Final = owned.gateway
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            answered: Final = mixed_burst(candidate, openai_model, anthropic_model, key, marker, per_surface=6)
            payloads: Final = collect_files(sink, len(answered), seconds=70)
            assert len(matched_ids(payloads, answered)) == len(answered), tuple(sink.stored())
            assert len(sink.stored()) == len(answered)
            assert sink.duplicated() == (), sink.duplicated()
            assert sink.peak >= 1
            assert store.connections() <= 2 * WORKERS, (
                f"{store.connections()} sink connections for {len(answered)} uploads"
            )


def test_killing_one_worker_keeps_the_other_serving_and_uploading(gateway: Gateway, tmp_path: Path) -> None:
    marker: Final = f"azure-{uuid.uuid4().hex[:8]}"
    sink: Final = RecordingDataLakeSink()
    cert, key = write_self_signed_cert(tmp_path, SINK_HOSTS)
    with (
        wire_server(surface_reply) as provider,
        wire_server(sink.respond, tls=server_context(cert, key), keep_alive=True) as store,
    ):
        environment: Final = {
            **azure_storage_environment(store.url, cert),
            "DEFAULT_FLUSH_INTERVAL_SECONDS": FLUSH_SECONDS,
        }
        config: Final = azure_storage_config(tmp_path)
        with (
            owned_proxy_process(gateway, tmp_path, environment, config=config, workers=WORKERS) as owned,
            owned.gateway.scenario() as scenario,
        ):
            candidate: Final = owned.gateway
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            key: Final = scenario.key(models=[openai_model, anthropic_model])
            first: Final = mixed_burst(candidate, openai_model, anthropic_model, key, f"{marker}-first", per_surface=2)
            collect_files(sink, len(first))
            workers: Final = owned.worker_pids()
            assert workers, "no uvicorn workers in the owned proxy process group"
            with owned.replacing_worker(min(workers)) as kill:
                kill()
                eventually(lambda: _readiness_ok(candidate), lambda ok: ok, seconds=30)
                rest: Final = mixed_burst(
                    candidate, openai_model, anthropic_model, key, f"{marker}-rest", per_surface=4
                )
            payloads: Final = eventually(
                lambda: tuple(sink.payloads().values()),
                lambda stored: _present_count(stored, rest) == len(rest),
                seconds=60,
            )
            members_after: Final = eventually(
                lambda: len(group_members(owned.process.pid)),
                lambda count: count >= 1 + WORKERS,
                seconds=30,
                return_last_on_timeout=True,
            )
            landed: Final = matched_ids(payloads, first + rest)
            assert sink.duplicated() == (), sink.duplicated()
            assert len(landed) >= len(rest), f"only {len(landed)} payloads landed for {len(rest)} post-kill requests"
            assert _present_count(payloads, rest) == len(rest), (
                f"lost {len(rest) - _present_count(payloads, rest)} post-kill payloads; "
                f"process group holds {members_after - 1} workers after the kill"
            )


@pytest.mark.timeout(2 * readiness_seconds(WORKERS) + 2 * graceful_stop_seconds() + 120)
def test_restarting_the_proxy_before_the_queue_flushes_bounds_the_loss_to_the_unflushed_queue_and_recovers(
    gateway: Gateway, tmp_path: Path
) -> None:
    marker: Final = f"azure-{uuid.uuid4().hex[:8]}"
    sink: Final = RecordingDataLakeSink()
    cert, key = write_self_signed_cert(tmp_path, SINK_HOSTS)
    with (
        wire_server(surface_reply) as provider,
        wire_server(sink.respond, tls=server_context(cert, key), keep_alive=True) as store,
    ):
        environment: Final = {
            **azure_storage_environment(store.url, cert),
            "DEFAULT_FLUSH_INTERVAL_SECONDS": FLUSH_SECONDS,
        }
        config: Final = azure_storage_config(tmp_path)
        with owned_proxy_process(gateway, tmp_path, environment, config=config, workers=WORKERS) as first_owned:
            with first_owned.gateway.scenario() as scenario:
                openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
                anthropic_model: Final = scenario.model(
                    model="anthropic/claude-sonnet-4-5-20250929",
                    api_base=provider.url,
                    api_key="synthetic-provider-key",
                )
                first_key: Final = scenario.key(models=[openai_model, anthropic_model])
                first: Final = mixed_burst(
                    first_owned.gateway, openai_model, anthropic_model, first_key, f"{marker}-first", per_surface=2
                )
                collect_files(sink, len(first))
                cut: Final = mixed_burst(
                    first_owned.gateway, openai_model, anthropic_model, first_key, f"{marker}-cut", per_surface=2
                )
        with owned_proxy_process(gateway, tmp_path, environment, config=config, workers=WORKERS) as second_owned:
            with second_owned.gateway.scenario() as scenario:
                second_openai: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
                second_anthropic: Final = scenario.model(
                    model="anthropic/claude-sonnet-4-5-20250929",
                    api_base=provider.url,
                    api_key="synthetic-provider-key",
                )
                second_key: Final = scenario.key(models=[second_openai, second_anthropic])
                tail: Final = mixed_burst(
                    second_owned.gateway, second_openai, second_anthropic, second_key, f"{marker}-tail", per_surface=2
                )
                payloads: Final = eventually(
                    lambda: tuple(sink.payloads().values()),
                    lambda stored: _present_count(stored, tail) == len(tail),
                    seconds=60,
                )
        answered: Final = first + cut + tail
        landed: Final = matched_ids(payloads, answered)
        assert sink.duplicated() == (), sink.duplicated()
        assert len(sink.stored()) == len(landed), f"{len(sink.stored())} files for {len(landed)} matched ids"
        assert _present_count(payloads, first) == len(first)
        assert _present_count(payloads, tail) == len(tail)
        assert len(answered) - len(landed) <= len(cut), (
            f"lost {len(answered) - len(landed)} of {len(answered)} payloads; the in-memory queue is dropped on "
            f"restart by design, so at most the {len(cut)} pre-restart unflushed requests may be lost"
        )


@dataclass(frozen=True, slots=True)
class RetryRig:
    gateway: Gateway
    sink: RecordingDataLakeSink
    openai_model: str
    anthropic_model: str
    key: str


@pytest.fixture(scope="module", params=("account-key", "entra"))
def retry_rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[RetryRig]:
    """A proxy logging to the Data Lake sink with an account key, or under Entra ID with a managed identity token."""
    entra: Final = request.param == "entra"
    root: Final = tmp_path_factory.mktemp(f"azure-retry-{request.param}")
    sink: Final = RecordingDataLakeSink(bearer_token=MANAGED_IDENTITY_TOKEN if entra else "")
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
            if not entra or name != "AZURE_STORAGE_ACCOUNT_KEY"
        }
        managed_identity: Final = (
            {"IDENTITY_ENDPOINT": f"{identity.url}/msi/token", "IDENTITY_HEADER": "synthetic-identity-header"}
            if entra
            else {}
        )
        with (
            owned_proxy(
                gateway,
                root,
                {**storage, **managed_identity, "DEFAULT_FLUSH_INTERVAL_SECONDS": FLUSH_SECONDS},
                config=azure_storage_config(root),
                remove_environment=INHERITED_AZURE_SETTINGS,
                workers=WORKERS,
            ) as candidate,
            candidate.scenario() as scenario,
        ):
            openai_model: Final = scenario.model(api_base=provider.url + "/v1", api_key="synthetic-provider-key")
            anthropic_model: Final = scenario.model(
                model="anthropic/claude-sonnet-4-5-20250929", api_base=provider.url, api_key="synthetic-provider-key"
            )
            yield RetryRig(
                gateway=candidate,
                sink=sink,
                openai_model=openai_model,
                anthropic_model=anthropic_model,
                key=scenario.key(models=[openai_model, anthropic_model]),
            )


@pytest.mark.parametrize("step", ("file", "append", "flush"))
def test_log_whose_upload_fails_once_is_uploaded_once_by_a_later_flush_with_the_rest_of_its_batch(
    retry_rig: RetryRig, step: str
) -> None:
    marker: Final = f"azure-{uuid.uuid4().hex[:8]}"
    rig: Final = retry_rig
    warm: Final = mixed_burst(
        rig.gateway, rig.openai_model, rig.anthropic_model, rig.key, f"{marker}-warm", per_surface=1
    )
    eventually(
        lambda: tuple(rig.sink.payloads().values()),
        lambda stored: _present_count(stored, warm) == len(warm),
        seconds=60,
    )
    files_before: Final = len(rig.sink.stored())
    rig.sink.throttle_once(step)
    burst: Final = mixed_burst(
        rig.gateway, rig.openai_model, rig.anthropic_model, rig.key, f"{marker}-burst", per_surface=2
    )
    payloads: Final = eventually(
        lambda: tuple(rig.sink.payloads().values()),
        lambda stored: _present_count(stored, burst) == len(burst),
        seconds=30,
        return_last_on_timeout=True,
    )
    assert rig.sink.still_throttled() == (), f"no upload reached the {step} step, so none was failed"
    assert _present_count(payloads, burst) == len(burst), (
        f"lost {len(burst) - _present_count(payloads, burst)} of {len(burst)} logs after one {step} request "
        f"was answered 429"
    )
    assert rig.sink.duplicated() == (), rig.sink.duplicated()
    assert len(rig.sink.stored()) - files_before == len(burst), "a retried log must not land under a second name"
