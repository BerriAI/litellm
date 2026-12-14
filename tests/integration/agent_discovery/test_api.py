import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from litellm.proxy.agent_discovery.api import create_app
from litellm.proxy.agent_discovery.inventory import Inventory

pytestmark = pytest.mark.skipif(
    os.environ.get("DISCOVERY_TEST_DB") != "disposable",
    reason="requires the isolated database in check_db.sh",
)

ROOT = "/v1/discovery"
TOKEN = "a" * 48
BODY = {"provider": "vertex_ai", "project": "demo-project", "region": "us-central1"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    if (
        os.environ["DISCOVERY_DATABASE_URL"]
        != f"postgresql://discovery_demo@localhost:56347/discovery_test?host={os.environ['PGHOST']}"
    ):
        raise RuntimeError("Requires the isolated discovery database")
    db = Inventory.from_env()
    with db.connection() as conn:
        assert conn.execute("SELECT current_database()").fetchone()["current_database"] == "discovery_test"
    db.install()
    with TestClient(create_app(db, TOKEN)) as client:
        yield client
    with db.connection() as conn:
        conn.execute("TRUNCATE discovery.installation, discovery.source CASCADE")
    db.close()


@pytest.mark.parametrize(
    "method,route",
    [
        ("GET", "/resources"),
        ("GET", "/sources"),
        ("PUT", "/sources/a"),
        ("POST", "/sources/a/sync"),
        ("DELETE", "/sources/a"),
        ("GET", "/sources/a/runs"),
    ],
)
@pytest.mark.parametrize("auth", ["", "Bearer wrong"])
def test_discovery_requires_its_own_administrator(client: TestClient, method: str, route: str, auth: str) -> None:
    response = client.request(method, ROOT + route, headers={"Authorization": auth}, json=BODY)
    assert response.status_code in (401, 403), response.text


def test_declarative_source_and_read_only_inventory(client: TestClient) -> None:
    client.headers["Authorization"] = "Bearer " + TOKEN
    path = ROOT + "/sources/support"
    assert client.put(path, json={**BODY, "url": "http://127.0.0.1"}).status_code == 422
    for _ in range(2):
        assert client.put(path, json=BODY).status_code == 200
    assert len(client.get(ROOT + "/sources").json()["data"]) == 1
    assert client.put(path, json={**BODY, "project": "moved"}).status_code == 409
    assert client.post(path + "/sync").status_code == 202
    assert client.get(path + "/runs").json() == {"data": []}
    assert client.get(ROOT + "/resources").json()["data"] == []
    assert client.post(ROOT + "/resources", json={}).status_code == 405
    assert client.get("/v1/agents").status_code == 404
    rev = client.get(path).json()["revision"]
    assert client.put(path, params={"expected_revision": rev}, json={**BODY, "enabled": False}).status_code == 200
    assert client.put(path, json=BODY).status_code == 409
    assert not client.get(path).json()["definition"]["enabled"]
    assert client.post(path + "/sync").status_code == 409
    assert client.delete(path).status_code == 422
    revision = client.get(path).json()["revision"]
    assert client.delete(path, params={"expected_revision": revision}).status_code == 200
    assert client.get(path).status_code == 404


def test_write_response_belongs_to_its_writer(client: TestClient) -> None:
    path = ROOT + "/sources/support"
    client.headers["Authorization"] = "Bearer " + TOKEN
    barrier = Barrier(4, timeout=10)

    def put(interval: int) -> int:
        barrier.wait()
        for _ in range(4):
            current = client.get(path)
            params = {"expected_revision": current.json()["revision"]} if current.is_success else {}
            response = client.put(path, json={**BODY, "interval_seconds": interval}, params=params)
            if response.status_code == 200:
                return response.json()["definition"]["interval_seconds"]
            assert response.status_code == 409
        pytest.fail("Each other writer can invalidate at most one observation")

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(put, range(120, 124))) == [120, 121, 122, 123]
    assert client.get(path).json()["definition"]["interval_seconds"] in range(120, 124)


def test_inventory_reader_cannot_change_sources_or_invoke_agents(client: TestClient) -> None:
    admin = {"Authorization": "Bearer " + TOKEN}
    token = "b" * 48
    reader = {"Authorization": "Bearer " + token}
    path = ROOT + "/inventory?source=support"
    source = ROOT + "/sources/support"
    assert client.get(path, headers=reader).status_code == 404
    assert client.put(source, json=BODY, headers=admin).status_code == 200
    db = Inventory.from_env()
    with pytest.raises(ValueError, match=r"independent discovery viewer"):
        create_app(db, TOKEN, TOKEN)
    with TestClient(create_app(db, TOKEN, token), headers=reader) as view:
        assert view.get(path, headers=admin).status_code == 401
        assert view.get(ROOT + "/sources").status_code == 401
        assert view.post(source + "/sync").status_code == 401
        assert view.delete(source).status_code == 401
        assert view.get(ROOT + "/inventory?source=absent").status_code == 404
        assert view.get(path + "&offset=-1").status_code == 422
        assert view.get("/v1/agents").status_code == 404
        response = view.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        pending = response.json()
        assert pending["active_scan"] is None and pending["agents"] == []
        assert "role_arn" not in response.text
        assert pending["project"] == BODY["project"]
        from litellm.proxy.agent_discovery.contracts import Page

        assert db.commit(db.claim(), Page(agents=()))
        published = view.get(path).json()["active_scan"]
        assert view.get(path + "&offset=25").status_code == 409
        next_page = path + "&offset=25&generation=" + published
        assert view.get(next_page).status_code == 200
        db.sync("support")
        assert db.commit(db.claim(), Page(agents=()))
        assert view.get(next_page).status_code == 409
        assert view.get(path + "&generation=" + published).status_code == 200


def test_snapshot_only_exposes_published_rows_from_one_source(client: TestClient) -> None:
    from litellm.proxy.agent_discovery.contracts import Agent, Page

    client.headers["Authorization"] = "Bearer " + TOKEN
    db = Inventory.from_env()
    assert client.put(ROOT + "/sources/support", json=BODY).status_code == 200
    first = db.claim()
    assert first is not None
    db.commit(first, Page(agents=()))
    empty = db.snapshot("support", 0)
    assert empty["active_scan"] == first.scan and empty["total"] == 0
    db.sync("support")
    second = db.claim()
    assert second is not None
    agents = tuple(Agent(external_id=f"r{i:02}", name=f"agent-{i}") for i in range(26))
    db.commit(second, Page(agents=agents, cursor="next"))
    assert db.snapshot("support", 0)["agents"] == []
    last = db.claim()
    assert last is not None
    db.commit(last, Page(agents=()))
    page = db.snapshot("support", 0)
    assert page["active_scan"] == second.scan and page["total"] == 26
    assert len(page["agents"]) == 25
    assert db.snapshot("support", 25)["agents"] == [{"id": "r25", "name": "agent-25", "version": None}]
    assert db.snapshot("other", 0) is None


def test_source_list_is_bounded_and_ordered(client: TestClient) -> None:
    client.headers.update({"Authorization": "Bearer " + TOKEN})
    for name in ("blue", "azure", "coding"):
        assert client.put(ROOT + "/sources/" + name, json=BODY).is_success
    generation = client.get(ROOT + "/sources?limit=1").json()["generation"]
    path = ROOT + "/sources?limit=1&offset=1"
    assert client.get(path).status_code == 409
    result = client.get(path + "&generation=" + generation)
    assert [row["name"] for row in result.json()["data"]] == ["blue"]
    assert client.get(ROOT + "/sources?limit=101").status_code == 422
    azure = ROOT + "/sources/azure"
    revision = client.get(azure).json()["revision"]
    assert client.delete(azure, params={"expected_revision": revision}).status_code == 200
    assert client.get(path + "&generation=" + generation).status_code == 409
    first = client.get(ROOT + "/sources?limit=1&generation=" + generation).json()
    assert first["generation"] != generation
    assert first["data"][0]["name"] == "blue"


def test_viewer_can_distinguish_foundry_accounts(client: TestClient) -> None:
    client.headers["Authorization"] = "Bearer " + TOKEN
    payload = {"provider": "azure_foundry", "project": "support"}
    for account in ("east", "west"):
        assert client.put(ROOT + "/sources/" + account, json={**payload, "account": account}).is_success
    db = Inventory.from_env()
    try:
        for account in ("east", "west"):
            snapshot = db.snapshot(account, 0)
            assert snapshot["account"] == account
            assert snapshot["project"] == "support"
    finally:
        db.close()


def test_reconcile_rejects_names_that_named_endpoints_cannot_read(client: TestClient) -> None:
    from litellm.proxy.agent_discovery.contracts import Source

    db = Inventory.from_env()
    try:
        source = Source.model_validate(BODY)
        db.reconcile({"support": source}, uuid4(), 1)
        with pytest.raises(ValueError, match=r"validation error"):
            db.reconcile({"Finance_US": source}, uuid4(), 1)
        assert [row["name"] for row in db.sources()] == ["support"]
    finally:
        db.close()


def test_readiness_requires_a_recent_completed_batch(client: TestClient) -> None:
    db = Inventory.from_env()
    try:
        with db.connection() as conn:
            conn.execute("TRUNCATE discovery.worker_progress")
        assert client.get("/ready").status_code == 503
        db.collect()
        assert client.get("/ready").status_code == 200
        with db.connection() as conn:
            conn.execute("UPDATE discovery.worker_progress SET completed_at = now() - interval '61 seconds'")
        assert client.get("/ready").status_code == 503
    finally:
        db.close()


def test_resource_traversal_restarts_on_publication_or_deletion(client: TestClient) -> None:
    from litellm.proxy.agent_discovery.contracts import Agent, Page

    client.headers["Authorization"] = "Bearer " + TOKEN
    assert client.put(ROOT + "/sources/support", json=BODY).is_success
    db = Inventory.from_env()
    try:
        path = ROOT + "/resources"
        initial = client.get(path).json()["generation"]
        assert client.get(path + "?offset=1").status_code == 409
        assert db.commit(db.claim(), Page(agents=(Agent(external_id="a", name="agent"),)))
        assert client.get(path + "?offset=1&generation=" + initial).status_code == 409
        fresh = client.get(path).json()["generation"]
        continuation = path + "?offset=1000101&generation=" + fresh
        assert client.get(continuation).json() == {"data": [], "generation": fresh}
        db.delete("support")
        assert client.get(continuation).status_code == 409
    finally:
        db.close()


def test_revision_and_failed_refresh_restart_traversal(client: TestClient) -> None:
    from litellm.proxy.agent_discovery.contracts import Page, Source

    client.headers["Authorization"] = "Bearer " + TOKEN
    db = Inventory.from_env()
    try:
        owner = uuid4()
        desired = {"managed": Source.model_validate(BODY)}
        db.reconcile(desired, owner, 1)
        sources = ROOT + "/sources"
        revision = client.get(sources).json()["generation"]
        db.reconcile(desired, owner, 2)
        assert client.get(sources + "?offset=1&generation=" + revision).status_code == 409

        db.put("local", Source.model_validate(BODY))
        assert db.commit(db.claim(), Page(agents=()))
        db.sync("local")
        claim = db.claim()
        path = ROOT + "/resources"
        fresh = client.get(path).json()["generation"]
        assert db.fail(claim, "invalid_page")
        assert client.get(path + "?offset=1&generation=" + fresh).status_code == 409
    finally:
        db.close()


def test_manual_revisions_fence_stale_put_and_recreation(client: TestClient) -> None:
    client.headers["Authorization"] = "Bearer " + TOKEN
    path = ROOT + "/sources/blue"
    revision = client.put(path, json=BODY).json()["revision"]
    conditional = f"{path}?expected_revision={revision}"
    update = {**BODY, "interval_seconds": 120}
    assert client.put(conditional, json=update).status_code == 200
    assert client.put(conditional, json=BODY).status_code == 409
    assert client.delete(conditional).status_code == 409
    current = client.get(path).json()["revision"]
    assert client.delete(path, params={"expected_revision": current}).status_code == 200
    assert client.put(path, json=BODY).is_success
    assert client.put(conditional, json=update).status_code == 409
    assert client.delete(path, params={"expected_revision": current}).status_code == 409
    assert client.get(path).status_code == 200
