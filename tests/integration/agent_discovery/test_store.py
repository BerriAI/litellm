import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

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


def test_change_of_publication_invalidates_a_resource_traversal(storage: Store) -> None:
    storage.put("blue", Source(provider="vertex_ai", project="example-project", region="us-east1"))
    generation, _ = storage.resource_page(1, 0, None)
    with storage.connection() as conn:
        conn.execute("UPDATE discovery.source SET published_at = clock_timestamp() WHERE name = 'blue'")
    with pytest.raises(ValueError, match="inventory changed"):
        storage.resource_page(1, 1, generation)
