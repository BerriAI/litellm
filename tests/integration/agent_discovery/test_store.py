import os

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
