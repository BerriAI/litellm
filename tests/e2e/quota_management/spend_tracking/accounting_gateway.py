"""A source-built proxy whose detailed spend logging the test sets, on the stack's own database.

`disable_spend_logs` is process-wide, so each logging mode boots its own gateway instead of reconfiguring the
shared proxy other suites are driving. Every request and cleanup goes through the returned client. It runs two
uvicorn workers without reload that share router state, counters and the pod lock through the rig's existing
Redis, named by E2E_ACCOUNTING_REDIS_HOST, E2E_ACCOUNTING_REDIS_PORT and, when it needs one,
E2E_ACCOUNTING_REDIS_PASSWORD, which only ever reaches the config as an os.environ reference.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from e2e_config import INHERITED_ENV_PREFIXES, available_port
from e2e_http import NoBody
from e2e_metadata import step
from idp import stop_process_group
from proxy_client import Converged, await_converged, build_proxy_client
from accounting_ledger import LedgerDatabase
from spend_e2e_client import SpendClient

BATCH_WRITE_SECONDS: Final = 5
CONFIG_RELOAD_SECONDS: Final = 5
WORKERS: Final = 2
STARTUP_TIMEOUT_SECONDS: Final = 120
REDIS_PASSWORD_ENV: Final = "E2E_ACCOUNTING_REDIS_PASSWORD"


@dataclass(frozen=True, slots=True)
class AccountingGateway:
    client: SpendClient
    database: LedgerDatabase
    logs_enabled: bool


def _config(*, logs_enabled: bool, redis_host: str, redis_port: int, redis_password: bool) -> str:
    password: Final = f"os.environ/{REDIS_PASSWORD_ENV}" if redis_password else "null"
    return (
        "general_settings:\n"
        "  master_key: os.environ/LITELLM_MASTER_KEY\n"
        "  database_url: os.environ/DATABASE_URL\n"
        f"  proxy_batch_write_at: {BATCH_WRITE_SECONDS}\n"
        f"  proxy_config_reload_interval_seconds: {CONFIG_RELOAD_SECONDS}\n"
        f"  disable_spend_logs: {'false' if logs_enabled else 'true'}\n"
        "  coordination_redis:\n"
        f"    host: {redis_host}\n"
        f"    port: {redis_port}\n"
        f"    password: {password}\n"
        "router_settings:\n"
        f"  redis_host: {redis_host}\n"
        f"  redis_port: {redis_port}\n"
        f"  redis_password: {password}\n"
    )


@step("Boot a dedicated source-built proxy with detailed spend logs enabled={logs_enabled}")
@contextmanager
def accounting_gateway(directory: Path, *, logs_enabled: bool) -> Generator[AccountingGateway]:
    database_url: Final = os.environ.get("DATABASE_URL")
    master_key: Final = os.environ.get("LITELLM_MASTER_KEY")
    redis_host: Final = os.environ.get("E2E_ACCOUNTING_REDIS_HOST")
    redis_port: Final = os.environ.get("E2E_ACCOUNTING_REDIS_PORT", "")
    assert database_url and master_key, "the accounting gateway needs DATABASE_URL and LITELLM_MASTER_KEY"
    assert redis_host and redis_port.isdigit(), (
        "the accounting gateway's two workers share the rig's Redis: set E2E_ACCOUNTING_REDIS_HOST and "
        "E2E_ACCOUNTING_REDIS_PORT (and E2E_ACCOUNTING_REDIS_PASSWORD when it needs one)"
    )
    port: Final = available_port()
    base_url: Final = f"http://127.0.0.1:{port}"
    config: Final = directory / "accounting-gateway.yaml"
    _ = config.write_text(
        _config(
            logs_enabled=logs_enabled,
            redis_host=redis_host,
            redis_port=int(redis_port),
            redis_password=bool(os.environ.get(REDIS_PASSWORD_ENV)),
        )
    )
    log_path: Final = directory / "accounting-gateway.log"
    environment: Final = MappingProxyType(
        {
            **{key: value for key, value in os.environ.items() if not key.startswith(INHERITED_ENV_PREFIXES)},
            "DISABLE_SCHEMA_UPDATE": "true",
            "STORE_MODEL_IN_DB": "True",
            "PYTHONPATH": str(Path(__file__).resolve().parents[4]),
        }
    )
    with log_path.open("ab") as log:
        child: Final = subprocess.Popen(
            (
                sys.executable,
                "-P",
                "-m",
                "litellm.proxy.proxy_cli",
                "--config",
                str(config),
                "--port",
                str(port),
                "--num_workers",
                str(WORKERS),
            ),
            env=environment,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    try:
        proxy: Final = build_proxy_client(
            base_url=base_url, control_plane_base_url=base_url, replica_urls=(base_url,), master_key=master_key
        )
        outcome: Final = await_converged(
            lambda: (child.poll(), proxy.transport.probe("/health/liveliness", params=NoBody()).status_code),
            converged=lambda state: state[0] is not None or state[1] == 200,
            timeout=STARTUP_TIMEOUT_SECONDS,
            interval=0.5,
            now=time.monotonic,
            sleep=time.sleep,
        )
        exit_code, status = outcome.result if isinstance(outcome, Converged) else outcome.last_result
        assert exit_code is None and status == 200, (
            f"accounting gateway is not live (exit code {exit_code}, liveness {status}); see {log_path}"
        )
        client: Final = SpendClient(proxy=proxy)
        assert client.proxy.general_setting_enabled("disable_spend_logs") is not logs_enabled, (
            f"accounting gateway does not report disable_spend_logs={not logs_enabled}; see {log_path}"
        )
        yield AccountingGateway(client=client, database=LedgerDatabase(url=database_url), logs_enabled=logs_enabled)
    finally:
        stop_process_group(child)
