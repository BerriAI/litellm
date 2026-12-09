import os
from typing import Final

import pytest

from litellm.proxy.db.db_url_settings import translate_libpq_ssl_params
from litellm.proxy.db.prisma_url import prisma_spelled_environment

LIBPQ_SPELLED_URL: Final = "postgresql://app@db.internal:5432/litellm?sslmode=verify-full&sslrootcert=/missing/ca.pem"
PRISMA_SPELLED_URL: Final = translate_libpq_ssl_params(LIBPQ_SPELLED_URL)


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
