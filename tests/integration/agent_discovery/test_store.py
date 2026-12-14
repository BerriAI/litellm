import os
from uuid import uuid4

import pytest

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.store import Store


@pytest.fixture
def storage():
    if os.environ.get("DISCOVERY_TEST_DB") != "disposable":
        pytest.skip("requires the isolated database in check_db.sh")
    if os.environ["DISCOVERY_DATABASE_URL"] != "postgresql://discovery_demo@127.0.0.1:56347/discovery_test":
        raise RuntimeError("Requires the isolated discovery database")
    db = Store.from_env()
    db.install()
    try:
        yield db
    finally:
        with db.connection() as conn:
            conn.execute("TRUNCATE discovery.source CASCADE")
        db.close()


def test_source_write_returns_its_own_definition(storage):
    source = Source(provider="vertex_ai", project="example-project", region="us-east1")
    saved = storage.put("blue", source)
    later = storage.put("blue", source.model_copy(update={"interval_seconds": 120}))
    assert storage.sources("blue") == [later]
    assert saved["definition"] == source.model_dump()
    assert later["definition"]["interval_seconds"] == 120


def test_conflicting_installation_rolls_back_entire_reconciliation(storage):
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


def test_restarted_manifest_cannot_resurrect_a_retirement_or_block_another_source(storage):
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


def test_helm_revision_is_independent_of_retirement_and_recovery(storage):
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
