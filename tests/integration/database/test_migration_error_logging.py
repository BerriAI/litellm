from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import traceback
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast
from urllib.parse import quote, urlsplit, urlunsplit

import psycopg
import pytest
from litellm_proxy_extras.migration_lock import migration_lock
from litellm_proxy_extras.utils import ProxyExtrasDBManager
from psycopg import sql

from tests.integration._support.ports import allocate_port

REPO_ROOT: Final = Path(__file__).resolve().parents[3]
MIGRATIONS_DIR: Final = REPO_ROOT / "litellm" / "proxy-extras" / "litellm_proxy_extras" / "migrations"
pytestmark: Final = pytest.mark.timeout(300)
PASSWORD: Final = "wr ong'pw9"
UNREACHABLE: Final = "could not reach the migration database"
FRAGMENTS: Final = ("wr ong", "wr+ong", "ong'pw9", "wr%20ong", "ong%27pw9", "pw9")
SHIPPED_MIGRATIONS: Final = tuple(
    sorted(path.name for path in MIGRATIONS_DIR.iterdir() if path.is_dir() and path.name != "0_init")
)
LOG_PREFIX: Final = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - [^\n]+ - "
LOG_RECORD_START: Final = rf"{LOG_PREFIX}(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) - "
ERROR_RECORD: Final = re.compile(rf"(?ms)^({LOG_PREFIX}ERROR - .*?)(?={LOG_RECORD_START}|\Z)")
FRAGMENT_PATTERN: Final = re.compile(
    "|".join(re.escape(fragment) for fragment in sorted(FRAGMENTS, key=len, reverse=True))
)


@dataclass(frozen=True, slots=True)
class MigrationResult:
    returncode: int
    output: str


def _migration_log_path(test_name: str, tmp_path: Path) -> Path:
    log_directory: Final = (
        Path(os.environ["INTEGRATION_RESULTS_DIR"]) if "INTEGRATION_RESULTS_DIR" in os.environ else tmp_path
    )
    log_path: Final = log_directory / f"migration-{test_name}-{uuid.uuid4().hex[:8]}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return log_path


def _database_url(
    admin_url: str,
    role: str,
    password: str,
    database: str,
    *,
    encode_password: bool = True,
) -> str:
    parsed: Final = urlsplit(admin_url)
    authority: Final = parsed.netloc.rsplit("@", 1)[-1]
    encoded_password: Final = quote(password, safe="") if encode_password else password
    netloc: Final = f"{quote(role, safe='')}:{encoded_password}@{authority}"
    return urlunsplit(parsed._replace(netloc=netloc, path=f"/{database}"))


def _replace_port(database_url: str, port: int, hostname: str | None = None) -> str:
    parsed: Final = urlsplit(database_url)
    target_host: Final = hostname or parsed.hostname
    assert target_host is not None
    host: Final = f"[{target_host}]" if ":" in target_host else target_host
    userinfo: Final = parsed.netloc.rsplit("@", 1)[0]
    return urlunsplit(parsed._replace(netloc=f"{userinfo}@{host}:{port}"))


def _unreachable_database_url(database_url: str) -> str:
    parsed: Final = urlsplit(database_url)
    url: Final = _database_url(
        database_url,
        parsed.username or "",
        PASSWORD,
        parsed.path.lstrip("/"),
        encode_password=False,
    )
    return _replace_port(url, allocate_port())


@contextmanager
def owned_database(password: str) -> Iterator[str]:
    admin_url: Final = os.environ["DATABASE_URL"]
    role: Final = f"migration_{uuid.uuid4().hex}"
    database: Final = f"migration_{uuid.uuid4().hex}"
    database_url: Final = _database_url(admin_url, role, password, database)
    try:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(
                sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {}").format(sql.Identifier(role), sql.Literal(password))
            )
            admin.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(database), sql.Identifier(role)))
        yield database_url
    finally:
        with psycopg.connect(admin_url, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(database)))
            admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))


def _migration_environment(database_url: str | None, extra_env: Mapping[str, str]) -> dict[str, str]:
    excluded_variables: Final = (
        ("DIRECT_URL", "USE_V2_MIGRATION_RESOLVER")
        if database_url is not None
        else ("DATABASE_URL", "DIRECT_URL", "USE_V2_MIGRATION_RESOLVER")
    )
    inherited_environment: Final = {key: value for key, value in os.environ.items() if key not in excluded_variables}
    database_environment: Final = {"DATABASE_URL": database_url} if database_url is not None else {}
    return {
        **inherited_environment,
        **database_environment,
        "LITELLM_LOG": "ERROR",
        **extra_env,
    }


def _migration_invocation(
    database_url: str | None, tmp_path: Path, extra_env: Mapping[str, str]
) -> tuple[tuple[str, ...], dict[str, str]]:
    config_path: Final = tmp_path / "config.yaml"
    config_path.write_text(
        "model_list:\n  - model_name: integration-fake\n    litellm_params:\n      model: openai/integration-fake\n"
    )
    command: Final = (
        sys.executable,
        "-I",
        "-m",
        "litellm.proxy.proxy_cli",
        "--config",
        str(config_path),
        "--skip_server_startup",
    )
    environment: Final = _migration_environment(database_url, extra_env)
    return command, environment


def run_migrations(
    database_url: str | None, tmp_path: Path, extra_env: Mapping[str, str], test_name: str
) -> MigrationResult:
    command, environment = _migration_invocation(database_url, tmp_path, extra_env)
    output_path: Final = _migration_log_path(test_name, tmp_path)
    with output_path.open("w") as output_file:
        completed: Final = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=environment,
            stdout=output_file,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=240,
        )
    output: Final = output_path.read_text()
    return MigrationResult(completed.returncode, output)


def error_lines(output: str) -> tuple[str, ...]:
    return tuple(match.group(1) for match in ERROR_RECORD.finditer(output))


def _json_error_records(output: str) -> tuple[dict[str, object], ...]:
    records: Final = tuple(_parse_json_record(line, output) for line in output.splitlines() if line.startswith("{"))
    return tuple(record for record in records if record.get("level") == "ERROR")


def _parse_json_record(line: str, output: str) -> dict[str, object]:
    try:
        record: Final = json.loads(line)
    except json.JSONDecodeError:
        pytest.fail(_safe_output(output))
    assert isinstance(record, dict), _safe_output(output)
    return cast(dict[str, object], record)


def _safe_output(output: str) -> str:
    return FRAGMENT_PATTERN.sub("[REDACTED]", output)


def _assert_no_password_fragments(output: str) -> None:
    assert [fragment for fragment in FRAGMENTS if fragment in output] == [], _safe_output(output)


def _applied_migrations(database_url: str) -> tuple[str, ...]:
    with psycopg.connect(database_url) as connection:
        rows: Final = connection.execute(
            'SELECT migration_name FROM "_prisma_migrations" '
            "WHERE finished_at IS NOT NULL AND rolled_back_at IS NULL ORDER BY migration_name"
        ).fetchall()
    return tuple(str(row[0]) for row in rows)


def _duplicate_migrations(database_url: str) -> tuple[tuple[str, int], ...]:
    with psycopg.connect(database_url) as connection:
        rows: Final = connection.execute(
            'SELECT migration_name, COUNT(*) FROM "_prisma_migrations" '
            "GROUP BY migration_name HAVING COUNT(*) > 1 ORDER BY migration_name"
        ).fetchall()
    return tuple((str(row[0]), int(row[1])) for row in rows)


def test_unreachable_database_keeps_password_masked_when_shape_redaction_is_disabled(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    with owned_database(PASSWORD) as database_url:
        unreachable_url: Final = _unreachable_database_url(database_url)
        completed: Final = run_migrations(
            unreachable_url, tmp_path, {"LITELLM_DISABLE_REDACT_SECRETS": "true"}, request.node.name
        )
        output: Final = completed.output
        assert completed.returncode == 2, _safe_output(output)
        assert UNREACHABLE in output, _safe_output(output)
        _assert_no_password_fragments(output)


def test_component_database_env_vars_with_wrong_password_exit_2_without_password_fragments(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    correct_password: Final = f"correct-{uuid.uuid4().hex}"
    with owned_database(correct_password) as database_url:
        parsed: Final = urlsplit(database_url)
        host: Final = parsed.hostname
        port: Final = parsed.port
        username: Final = parsed.username
        assert host is not None and port is not None and username is not None
        extra_env: Final = {
            "DATABASE_HOST": f"{host}:{port}",
            "DATABASE_USERNAME": username,
            "DATABASE_PASSWORD": PASSWORD,
            "DATABASE_NAME": parsed.path.lstrip("/"),
        }
        completed: Final = run_migrations(None, tmp_path, extra_env, request.node.name)
        output: Final = completed.output
        assert completed.returncode == 2, _safe_output(output)
        assert "password authentication failed" in output, _safe_output(output)
        _assert_no_password_fragments(output)


def test_json_logs_keep_the_unreachable_database_error_free_of_password_fragments(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    with owned_database(PASSWORD) as database_url:
        unreachable_url: Final = _unreachable_database_url(database_url)
        completed: Final = run_migrations(unreachable_url, tmp_path, {"JSON_LOGS": "true"}, request.node.name)
        output: Final = completed.output
        assert completed.returncode == 2, _safe_output(output)
        assert UNREACHABLE in output, _safe_output(output)
        assert error_lines(output) == (), _safe_output(output)
        _assert_no_password_fragments(output)


def test_migration_job_entrypoint_fails_on_an_unreachable_database_without_password_fragments(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    with owned_database(PASSWORD) as database_url:
        unreachable_url: Final = _unreachable_database_url(database_url)
        command: Final = (sys.executable, "-I", "-m", "litellm.proxy.prisma_migration")
        environment: Final = _migration_environment(unreachable_url, {})
        output_path: Final = _migration_log_path(request.node.name, tmp_path)
        with output_path.open("w") as output_file:
            completed: Final = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=output_file,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=240,
            )
        output: Final = output_path.read_text()
        assert completed.returncode != 0, _safe_output(output)
        assert UNREACHABLE in output, _safe_output(output)
        _assert_no_password_fragments(output)


def test_unreachable_database_exits_2_and_says_it_could_not_reach_it(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    with owned_database(PASSWORD) as database_url:
        unreachable_url: Final = _unreachable_database_url(database_url)
        completed: Final = run_migrations(unreachable_url, tmp_path, {}, request.node.name)
        output: Final = completed.output
        assert completed.returncode == 2, _safe_output(output)
        assert UNREACHABLE in output, _safe_output(output)
        assert error_lines(output) == (), _safe_output(output)
        _assert_no_password_fragments(output)


def test_migration_lock_unreachable_database_names_p1001_and_redacts_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port: Final = int(listener.getsockname()[1])
    database_url: Final = f"postgresql://u:{PASSWORD}@127.0.0.1:{port}/litellm"
    monkeypatch.setenv("DATABASE_URL", database_url)
    lock_url: Final = ProxyExtrasDBManager._strip_prisma_query_params(database_url)
    prefix: Final = "Lost or could not establish v2 migration coordination with the database: "

    with pytest.raises(RuntimeError) as error:
        with migration_lock(lock_url):
            pytest.fail("the closed database port unexpectedly connected")

    message: Final = str(error.value)
    assert message.startswith(prefix)
    assert "P1001" in message
    assert f"127.0.0.1:{port}" in message
    assert [fragment for fragment in ("wr ong'pw9", "wr ong", "ong'pw9") if fragment in message] == []

    with pytest.raises(RuntimeError) as raw_error:
        with migration_lock(database_url):
            pytest.fail("the raw password URL unexpectedly connected")

    raw_message: Final = str(raw_error.value)
    assert [fragment for fragment in ("wr ong'pw9", "wr ong", "ong'pw9") if fragment in raw_message] == []
    raw_traceback: Final = "".join(traceback.format_exception(raw_error.value))
    assert [fragment for fragment in ("wr ong'pw9", "wr ong", "ong'pw9") if fragment in raw_traceback] == []


def test_migrations_apply_with_an_unencoded_password(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    with owned_database(PASSWORD) as encoded_url:
        parsed: Final = urlsplit(encoded_url)
        unencoded_url: Final = _database_url(
            encoded_url,
            parsed.username or "",
            PASSWORD,
            parsed.path.lstrip("/"),
            encode_password=False,
        )
        completed: Final = run_migrations(unencoded_url, tmp_path, {}, request.node.name)
        output: Final = completed.output
        assert completed.returncode == 0, _safe_output(output)
        assert error_lines(output) == (), _safe_output(output)
        assert _applied_migrations(encoded_url) == SHIPPED_MIGRATIONS, _safe_output(output)
        _assert_no_password_fragments(output)


def test_wrong_unencoded_password_exits_2_naming_the_failed_login_without_password_fragments(
    tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    correct_password: Final = f"correct-{uuid.uuid4().hex}"
    with owned_database(correct_password) as encoded_url:
        parsed: Final = urlsplit(encoded_url)
        wrong_url: Final = _database_url(
            encoded_url,
            parsed.username or "",
            PASSWORD,
            parsed.path.lstrip("/"),
            encode_password=False,
        )
        completed: Final = run_migrations(wrong_url, tmp_path, {}, request.node.name)
        output: Final = completed.output
        assert completed.returncode == 2, _safe_output(output)
        assert "password authentication failed" in output, _safe_output(output)
        _assert_no_password_fragments(output)


def test_clean_database_applies_exactly_the_shipped_migrations(tmp_path: Path, request: pytest.FixtureRequest) -> None:
    with owned_database(PASSWORD) as database_url:
        completed: Final = run_migrations(database_url, tmp_path, {}, request.node.name)
        output: Final = completed.output
        assert completed.returncode == 0, _safe_output(output)
        assert error_lines(output) == (), _safe_output(output)
        assert _applied_migrations(database_url) == SHIPPED_MIGRATIONS, _safe_output(output)
        _assert_no_password_fragments(output)


def test_replicas_create_one_missing_database_and_apply_the_shipped_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_url: Final = os.environ["DATABASE_URL"]
    name: Final = quote(f"missing {uuid.uuid4().hex}")
    with owned_database(PASSWORD) as role_url, psycopg.connect(admin_url, autocommit=True) as admin:
        parsed: Final = urlsplit(role_url)
        assert parsed.username
        admin.execute(sql.SQL("ALTER ROLE {} CREATEDB").format(sql.Identifier(parsed.username)))
        monkeypatch.setenv("DATABASE_URL", _database_url(admin_url, parsed.username, PASSWORD, name))
        monkeypatch.delenv("DIRECT_URL", raising=False)
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                boots: Final = tuple(workers.submit(ProxyExtrasDBManager.setup_database) for _ in range(2))
                assert all(boot.result() for boot in boots)
            database_url: Final = _database_url(admin_url, parsed.username, PASSWORD, quote(name))
            assert _applied_migrations(database_url) == SHIPPED_MIGRATIONS
            assert _duplicate_migrations(database_url) == ()
        finally:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))


def test_a_missing_database_without_createdb_stops_startup_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin_url: Final = os.environ["DATABASE_URL"]
    name: Final = f"missing_{uuid.uuid4().hex}"
    with owned_database(PASSWORD) as role_url, psycopg.connect(admin_url) as admin:
        parsed: Final = urlsplit(role_url)
        assert parsed.username
        monkeypatch.setenv("DATABASE_URL", _database_url(admin_url, parsed.username, PASSWORD, name))
        monkeypatch.delenv("DIRECT_URL", raising=False)
        with pytest.raises(RuntimeError, match="permission denied to create database"):
            ProxyExtrasDBManager.setup_database()
        assert admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone() is None
