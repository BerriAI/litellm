"""Tests for the proxy model repository the Rust queries stand behind."""

import json
from datetime import datetime, timezone
from typing import Final

import pytest

from litellm.repositories.proxy_model_repository import ProxyModelRepository
from tests.unit.proxy.rust_auth_stores import RustAuthStores, install_rust_auth_stores, proxy_model_row


@pytest.fixture
def stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


@pytest.mark.asyncio
async def test_a_row_reads_as_stored_and_dumps_the_json_prisma_dumped(stores: RustAuthStores) -> None:
    stores.proxy_model.rows.append(
        proxy_model_row("m-1", "模型", litellm_params={"model": "ciphertext"}, model_info={"team_id": "t"})
    )

    [row] = await ProxyModelRepository().find_all(prefer_writer=True)

    assert row.created_at == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert json.loads(row.model_dump_json()) == {
        "model_id": "m-1",
        "model_name": "模型",
        "litellm_params": {"model": "ciphertext"},
        "model_info": {"team_id": "t"},
        "blocked": False,
        "created_at": "2026-01-01T00:00:00Z",
        "created_by": "admin",
        "updated_at": "2026-01-01T00:00:00Z",
        "updated_by": "admin",
    }


@pytest.mark.asyncio
async def test_a_row_with_unreadable_params_does_not_stop_the_others_from_loading(stores: RustAuthStores) -> None:
    stores.proxy_model.rows.extend((proxy_model_row("bad", litellm_params="not an object"), proxy_model_row("good")))

    rows: Final = await ProxyModelRepository().find_all(prefer_writer=True)

    assert [(row.model_id, row.litellm_params) for row in rows] == [
        ("bad", "not an object"),
        ("good", {"model": "openai/gpt-4o"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("prefer_writer", "expected"), [(True, ["fresh"]), (False, ["lagging"])])
async def test_only_a_caller_that_prefers_the_writer_skips_the_replica(
    stores: RustAuthStores, prefer_writer: bool, expected: list[str]
) -> None:
    stores.proxy_model.rows = [proxy_model_row("fresh")]
    stores.proxy_model.replica = [proxy_model_row("lagging")]

    rows: Final = await ProxyModelRepository().find_all(prefer_writer=prefer_writer)

    assert [row.model_id for row in rows] == expected
