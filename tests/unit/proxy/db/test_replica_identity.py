from typing import NoReturn

import psycopg
import pytest

from litellm_proxy_extras.replica_identity import apply_replica_identity_full
from litellm_proxy_extras.utils import ProxyExtrasDBManager


@pytest.mark.parametrize(
    "failure",
    (
        psycopg.errors.InsufficientPrivilege("must be owner of table"),
        psycopg.errors.QueryCanceled("statement timed out"),
        psycopg.OperationalError("database unavailable"),
    ),
)
def test_a_database_failure_in_the_optional_replication_step_does_not_block_startup(failure: psycopg.Error) -> None:
    def execute(statement: str) -> NoReturn:
        raise failure

    assert apply_replica_identity_full(execute) is False


def test_setup_database_applies_after_a_successful_migration_run(monkeypatch):
    applied = []
    monkeypatch.setattr(
        ProxyExtrasDBManager, "_run_migrations", staticmethod(lambda **kwargs: True)
    )
    monkeypatch.setattr(
        ProxyExtrasDBManager,
        "apply_replica_identity_full_if_requested",
        staticmethod(lambda: applied.append(True)),
    )

    assert ProxyExtrasDBManager.setup_database(use_migrate=True) is True
    assert applied == [True]


def test_setup_database_skips_replica_identity_when_migrations_fail(monkeypatch):
    applied = []
    monkeypatch.setattr(
        ProxyExtrasDBManager, "_run_migrations", staticmethod(lambda **kwargs: False)
    )
    monkeypatch.setattr(
        ProxyExtrasDBManager,
        "apply_replica_identity_full_if_requested",
        staticmethod(lambda: applied.append(True)),
    )

    assert ProxyExtrasDBManager.setup_database(use_migrate=True) is False
    assert applied == []
