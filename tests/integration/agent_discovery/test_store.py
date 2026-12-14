import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.store import Store


@pytest.fixture
def storage() -> Iterator[Store]:
    if os.environ.get("DISCOVERY_TEST_DB") != "disposable":
        pytest.skip("requires the isolated database in check_db.sh")
    if (
        os.environ["DISCOVERY_DATABASE_URL"]
        != f"postgresql://discovery_demo@localhost:56347/discovery_test?host={os.environ['PGHOST']}"
    ):
        raise RuntimeError("Requires the isolated discovery database")
    db = Store.from_env()
    db.install()
    try:
        yield db
    finally:
        with db.connection() as conn:
            conn.execute("TRUNCATE discovery.installation, discovery.source CASCADE")
        db.close()


def test_source_write_returns_its_own_definition(storage: Store) -> None:
    source = Source(provider="vertex_ai", project="example-project", region="us-east1")
    saved = storage.put("blue", source)
    later = storage.put("blue", source.model_copy(update={"interval_seconds": 120}))
    assert storage.sources("blue") == [later]
    assert saved["definition"] == source.model_dump()
    assert later["definition"]["interval_seconds"] == 120


def test_concurrent_writers_receive_their_own_result(storage: Store) -> None:
    source = Source(provider="aws_agentcore", region="us-east-1")
    barrier = Barrier(4, timeout=10)

    def write(actor: int) -> None:
        for step in range(16):
            expected = source.model_copy(update={"interval_seconds": 60 + 4 * step + actor})
            barrier.wait()
            assert storage.put("blue", expected)["definition"] == expected.model_dump()

    with ThreadPoolExecutor(max_workers=4) as pool:
        tuple(pool.map(write, range(4)))
    assert len(storage.sources()) == 1


def test_conflicting_installation_rolls_back_entire_reconciliation(storage: Store) -> None:
    source = Source(provider="vertex_ai", project="example-project", region="us-east1")
    owner = uuid4()
    storage.reconcile({"beta": source}, owner, 3)
    original = storage.sources()
    with pytest.raises(ValueError, match=r"configuration owner"):
        storage.reconcile({"alpha": source, "beta": source}, uuid4(), 4)
    storage.reconcile({}, owner, 4)
    assert storage.sources() == original
    storage.set_retired("beta", owner, 3, True)
    assert storage.sources("beta")[0]["retired"]
    with pytest.raises(ValueError, match=r"revision conflict"):
        storage.set_retired("beta", owner, 3, False)
    storage.set_retired("beta", owner, 4, False)
    assert not storage.sources("beta")[0]["retired"]


def test_restarted_manifest_cannot_resurrect_a_retirement_or_block_another_source(storage: Store) -> None:
    source = Source(provider="vertex_ai", project="example-project", region="us-east1")
    owner = uuid4()
    storage.reconcile({"beta": source}, owner, 1)
    storage.set_retired("beta", owner, 1, True)
    before = storage.sources("beta")
    for revision in (1, 2, 3):
        storage.reconcile({"beta": source, "gamma": source}, owner, revision)
        assert storage.sources("beta") == before
        assert storage.sources("gamma")[0]["revision"] == revision
    storage.set_retired("beta", owner, 2, False)
    storage.reconcile({"beta": source}, owner, 1)
    assert storage.sources("beta")[0]["revision"] == 3
    assert not storage.sources("beta")[0]["retired"]


def test_helm_revision_is_independent_of_retirement_and_recovery(storage: Store) -> None:
    owner = uuid4()
    source = Source(provider="vertex_ai", project="example-project", region="us-east1")
    storage.reconcile({"beta": source}, owner, 3)
    storage.reconcile({}, owner, 4)
    storage.set_retired("beta", owner, 3, True)
    storage.set_retired("beta", owner, 4, False)
    update = source.model_copy(update={"interval_seconds": 120})
    storage.reconcile({"beta": update}, owner, 5)
    current = storage.sources("beta")[0]
    assert current["definition"] == update.model_dump()
    assert current["revision"] > 5
    with pytest.raises(ValueError, match=r"revision conflict"):
        storage.set_retired("beta", owner, 5, True)
    storage.reconcile({"beta": source}, owner, 3)
    storage.reconcile({"beta": update}, owner, 5)
    assert storage.sources("beta")[0] == current
    with pytest.raises(ValueError, match=r"conflicting source revision"):
        storage.reconcile({"beta": source}, owner, 5)


def test_older_manifest_cannot_add_a_source_after_a_partial_rollout(storage: Store) -> None:
    owner = uuid4()
    source = Source(provider="aws_agentcore", region="us-east-1")
    storage.reconcile({"blue": source}, owner, 3)
    storage.reconcile({}, owner, 5)
    storage.reconcile({"green": source}, owner, 4)
    assert [row["name"] for row in storage.sources()] == ["blue"]
    storage.reconcile({"green": source}, uuid4(), 1)
    assert [row["name"] for row in storage.sources()] == ["blue", "green"]


def test_restoration_respects_a_newer_disabled_manifest(storage: Store) -> None:
    owner = uuid4()
    source = Source(provider="aws_agentcore", region="us-east-1")
    storage.reconcile({"blue": source}, owner, 1)
    storage.set_retired("blue", owner, 1, True)
    storage.reconcile({"blue": source.model_copy(update={"enabled": False})}, owner, 10)
    current = storage.sources("blue")[0]
    assert current["retired"]
    with pytest.raises(ValueError, match="revision conflict"):
        storage.set_retired("blue", owner, 2, False)
    storage.set_retired("blue", owner, current["revision"], False)
    storage.reconcile({"blue": source}, owner, 5)
    assert storage.sources("blue")[0]["definition"]["enabled"] is False


def test_revision_leaves_room_for_retirement_and_restore(storage: Store) -> None:
    owner = uuid4()
    desired = {"blue": Source(provider="aws_agentcore", region="us-east-1")}
    maximum = 2**53 - 1
    for invalid in (maximum + 1, 2**63 - 1):
        with pytest.raises(ValueError, match="revision"):
            storage.reconcile(desired, owner, invalid)
        assert not storage.sources("blue")
    storage.reconcile(desired, owner, maximum)
    storage.set_retired("blue", owner, maximum, True)
    storage.set_retired("blue", owner, maximum + 1, False)
    row = storage.sources("blue")[0]
    assert row["revision"] == maximum + 2
    assert not row["retired"]


def test_change_of_publication_invalidates_a_resource_traversal(storage: Store) -> None:
    storage.put("blue", Source(provider="vertex_ai", project="example-project", region="us-east1"))
    generation, _ = storage.resource_page(1, 0, None)
    with storage.connection() as conn:
        conn.execute("UPDATE discovery.source SET published_at = clock_timestamp() WHERE name = 'blue'")
    with pytest.raises(ValueError, match="inventory changed"):
        storage.resource_page(1, 1, generation)


def test_stale_revision_cannot_delete_recreated_source(storage: Store) -> None:
    source = Source(provider="aws_agentcore", region="us-west-2")
    original = storage.put("blue", source)
    storage.delete("blue", original["revision"])
    current = storage.put("blue", source)
    with pytest.raises(ValueError, match="revision conflict"):
        storage.delete("blue", original["revision"])
    assert storage.sources("blue") == [current]


def test_other_installation_cannot_schedule_edit_or_delete(storage: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    source = Source(provider="vertex_ai", project="example-project", region="us-east1")
    storage.put("manual", source)
    storage.reconcile({"managed": source}, uuid4(), 1)
    monkeypatch.setenv("DISCOVERY_INSTALLATION", str(uuid4()))
    other = Store.from_env()
    try:
        for name in ["manual", "managed"]:
            with pytest.raises(ValueError, match="source missing, disabled, busy or cooling down"):
                other.sync(name)
            with pytest.raises(ValueError, match="source belongs to another configuration owner"):
                other.put(name, source)
            with pytest.raises(ValueError, match="source missing or managed by Helm"):
                other.delete(name)
    finally:
        other.close()
    storage.sync("manual")
