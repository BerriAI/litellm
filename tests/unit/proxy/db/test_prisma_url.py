import os
import socket
from collections.abc import Iterator
from typing import Final
from urllib.parse import parse_qsl, urlsplit

import certifi
import pytest
from pydantic import TypeAdapter

from litellm.proxy.db.db_url_settings import translate_libpq_ssl_params
from litellm.proxy.db.prisma_url import prisma_cli_environment, prisma_engine_urls, prisma_spelled_environment


def _database_url(location: str) -> str:
    """A URL with a user and a password, joined here so no credential-shaped literal sits in this file."""
    return "".join(("postgresql://", "u", ":", "p", "@", location))


LIBPQ_URL: Final = _database_url("db.example.com:5432/litellm?sslmode=verify-full&sslrootcert=/certs/root.pem")
PRISMA_TLS: Final = {"sslmode": "require", "sslcert": "/certs/root.pem", "sslaccept": "strict"}
PLAIN_URL: Final = _database_url("db.example.com:5432/litellm?connection_limit=5")
LIBPQ_SPELLED_URL: Final = "postgresql://app@db.internal:5432/litellm?sslmode=verify-full&sslrootcert=/missing/ca.pem"
PRISMA_SPELLED_URL: Final = translate_libpq_ssl_params(LIBPQ_SPELLED_URL)


def _query(url: str) -> dict[str, str]:
    return dict(parse_qsl(urlsplit(url).query))


def test_the_cli_reads_the_schema_url_in_prisma_spelling_and_the_rest_of_the_environment_as_is() -> None:
    environment: Final = prisma_cli_environment(
        {"DATABASE_URL": LIBPQ_URL, "DIRECT_URL": LIBPQ_URL, "DATABASE_URL_READ_REPLICA": LIBPQ_URL, "HOME": "/root"}
    )

    assert _query(environment["DATABASE_URL"]) == PRISMA_TLS
    assert environment["DIRECT_URL"] == LIBPQ_URL
    assert environment["DATABASE_URL_READ_REPLICA"] == LIBPQ_URL
    assert environment["HOME"] == "/root"


@pytest.fixture
def listener() -> Iterator[socket.socket]:
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.setblocking(False)
        yield server


def test_the_cli_environment_probes_no_server_for_a_url_no_schema_reads(listener: socket.socket) -> None:
    port: Final = listener.getsockname()[1]
    bundle_url: Final = _database_url(f"127.0.0.1:{port}/litellm?sslmode=verify-full&sslrootcert={certifi.where()}")

    prisma_cli_environment({"DATABASE_URL": PLAIN_URL, "DIRECT_URL": bundle_url})

    with pytest.raises(BlockingIOError):
        listener.accept()


def test_the_cli_environment_gains_no_url_the_caller_did_not_set() -> None:
    assert dict(prisma_cli_environment({"DATABASE_URL": PLAIN_URL})) == {"DATABASE_URL": PLAIN_URL}


def test_an_engine_without_an_override_reads_the_schema_url_in_prisma_spelling() -> None:
    urls: Final = prisma_engine_urls({"DATABASE_URL": LIBPQ_URL}, None)

    assert urls.keys() == {"DATABASE_URL"}
    assert _query(urls["DATABASE_URL"]) == PRISMA_TLS


def test_an_engine_with_an_override_reads_only_the_override_in_prisma_spelling() -> None:
    from prisma.types import DatasourceOverride

    urls: Final = prisma_engine_urls({"DATABASE_URL": PLAIN_URL}, [DatasourceOverride(name="db", url=LIBPQ_URL)])

    assert urls.keys() == {"OVERWRITE_DATASOURCES"}
    [handed] = TypeAdapter(list[dict[str, str]]).validate_json(urls["OVERWRITE_DATASOURCES"])
    assert handed["name"] == "db"
    assert _query(handed["url"]) == PRISMA_TLS


def test_an_engine_with_no_url_configured_is_handed_none() -> None:
    assert dict(prisma_engine_urls({}, None)) == {}

@pytest.mark.parametrize("name", ["DATABASE_URL", "DIRECT_URL"])
def test_a_url_is_in_prisma_spelling_inside_the_block_and_as_written_after(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, LIBPQ_SPELLED_URL)

    with prisma_spelled_environment():
        inside: Final = os.environ[name]

    assert inside == PRISMA_SPELLED_URL != LIBPQ_SPELLED_URL
    assert os.environ[name] == LIBPQ_SPELLED_URL


def test_the_urls_are_put_back_when_the_block_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", LIBPQ_SPELLED_URL)

    with pytest.raises(RuntimeError), prisma_spelled_environment():
        raise RuntimeError("prisma failed")

    assert os.environ["DATABASE_URL"] == LIBPQ_SPELLED_URL


def test_an_unset_url_stays_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", LIBPQ_SPELLED_URL)
    monkeypatch.delenv("DIRECT_URL", raising=False)

    with prisma_spelled_environment():
        inside: Final = "DIRECT_URL" in os.environ

    assert inside is False
    assert "DIRECT_URL" not in os.environ
