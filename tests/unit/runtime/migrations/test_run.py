import os
from collections.abc import Mapping
from typing import Final
from urllib.parse import parse_qsl, urlsplit

import pytest

from litellm.runtime.migrations.run import main

PRISMA_TLS: Final = {"sslmode": "require", "sslcert": "/missing/ca.pem", "sslaccept": "strict"}


def _tls(url: str) -> Mapping[str, str]:
    return {key: value for key, value in parse_qsl(urlsplit(url).query) if key.startswith("ssl")}


def test_the_migration_job_hands_proxy_extras_the_urls_in_prisma_spelling(monkeypatch: pytest.MonkeyPatch) -> None:
    """litellm-proxy-extras ships on its own schedule and hands Prisma the URLs exactly as it finds them in
    the environment, and Prisma skips the certificate check on libpq's spelling."""
    written: Final = "postgresql://app@db.internal:5432/litellm?sslmode=verify-full&sslrootcert=/missing/ca.pem"
    monkeypatch.setenv("DATABASE_URL", written)
    monkeypatch.setenv("DIRECT_URL", written)

    def run_migration_job(use_migrate: bool, use_v2_resolver: bool) -> bool:
        return _tls(os.environ["DATABASE_URL"]) == _tls(os.environ["DIRECT_URL"]) == PRISMA_TLS

    assert main(run_migration_job) == 0
    assert _tls(os.environ["DATABASE_URL"]) == {"sslmode": "verify-full", "sslrootcert": "/missing/ca.pem"}
