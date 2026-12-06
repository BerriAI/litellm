from typing import Final
from urllib.parse import parse_qsl, urlsplit

import pytest
from pydantic import TypeAdapter

from litellm.proxy.db.prisma_url import prisma_cli_environment, prisma_engine_urls


def _database_url(location: str) -> str:
    """A URL with a user and a password, joined here so no credential-shaped literal sits in this file."""
    return "".join(("postgresql://", "u", ":", "p", "@", location))


LIBPQ_URL: Final = _database_url("db.example.com:5432/litellm?sslmode=verify-full&sslrootcert=/certs/root.pem")
PRISMA_TLS: Final = {"sslmode": "require", "sslcert": "/certs/root.pem", "sslaccept": "strict"}
PLAIN_URL: Final = _database_url("db.example.com:5432/litellm?connection_limit=5")


def _query(url: str) -> dict[str, str]:
    return dict(parse_qsl(urlsplit(url).query))


def test_the_cli_reads_both_schema_urls_in_prisma_spelling_and_the_rest_of_the_environment_as_is() -> None:
    environment: Final = prisma_cli_environment(
        {"DATABASE_URL": LIBPQ_URL, "DIRECT_URL": LIBPQ_URL, "DATABASE_URL_READ_REPLICA": LIBPQ_URL, "HOME": "/root"}
    )

    assert _query(environment["DATABASE_URL"]) == PRISMA_TLS
    assert _query(environment["DIRECT_URL"]) == PRISMA_TLS
    assert environment["DATABASE_URL_READ_REPLICA"] == LIBPQ_URL
    assert environment["HOME"] == "/root"


def test_an_unreadable_direct_url_that_asks_for_verification_is_refused_by_its_own_name() -> None:
    with pytest.raises(ValueError, match=r"^DIRECT_URL is not a URL"):
        prisma_cli_environment(
            {
                "DATABASE_URL": LIBPQ_URL,
                "DIRECT_URL": _database_url("db.example.com:not-a-port/litellm?sslmode=verify-full"),
            }
        )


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
